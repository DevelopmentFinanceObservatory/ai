"""`get_data` on a stored dataset through dfo-apis' `/v2` version routes.

With `Settings.get_data_reads_v2_versions` on, a call that asks for the dataset as it
stands (`serves`) reads the latest version in two API calls when it is stored: the
version request (`POST /v2/datasets/{id}/versions`, route 8) answers the version's
facts, which link its Parquet file, and the rows route
(`GET /v2/datasets/{id}/versions/{cv}/data?format=parquet`, route 11) answers 302 to a
signed storage URL, whose GET is not a dfo-apis call. The facts carry the sentence,
coverage and citation the digest names, so the call reads them in the same two calls
and never asks route 8 for a `format=` redirect, which answers without them.

A version request that outlasts its `Prefer: wait` answers 202 with a job, which this
module follows through the job read (route 12) until it succeeds, fails, or reaches the
call's post-mint reserve, where it refuses `operation_still_processing` as a v1 mint
operation does. A succeeded job names the version, whose facts the version read
(route 10) gives. A dataset id of identity version 1 that dfo-apis maps answers 308 to
the same route on its identity version 2 dataset, which this module follows once.

A problem maps by its `action` onto the refusals `get_data` already gives
(`refusal_for_problem`). The Parquet file is the version's canonical frame, which is
registered in the materialisation store under `{dataset, cv}` after its rows hash to
the facts' `rows_sha256`.

A call that asks for `place_types` reads the version's CSV file beside the Parquet file
(route 11 `format=csv`, a third API call). The CSV holds the same rows in the same order,
then per role its `_label` and `_code` and the enrichment columns a v1 mint's
`options.enrichment: "default"` gave: `{role}_type`, and on a flow party role
`{role}_party_kind`, `{role}_party_class` and `{role}_party_whole`. `with_place_types`
adds those enrichment columns to the canonical frame as role keys, an empty cell written
`UNTYPED`, and the frame is registered as a rendering of the version, named by its
columns and the CSV's digest (`frame_ref_for`).
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import math
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import httpx2
import pyarrow as pa
import pyarrow.csv as pa_csv
from common.materialisation.frame_codec import frame_from_verified_parquet_bytes
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import DIGEST_LIST_LINES_META_KEY, FRAME_REF_META_KEY
from common.mcp.refusal import shape_mismatch_detail, unparsed_detail
from common.service.call_limit import CallDeadline
from common.service.row_budget import RowBudgetExhausted, row_budget
from dfo_analysis_engine.vocabulary.place_type import UNTYPED, enrichment_role
from dfo_frame_grammar import (
    STATUS_COLUMN,
    Frame,
    FrameError,
    array_kernel,
    build_frame_from_arrow,
    frame_sha256,
    mint_content_version,
)
from fastmcp.tools import ToolResult
from mcp.types import TextContent
from pydantic import ValidationError

from data_mcp.frames.fetch import parquet_footer
from data_mcp.frames.parse import observed_shape
from data_mcp.get_data.models import Breakdown, GetDataScope
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import DEADLINE_RETRY_AFTER_S, current_call_budget
from data_mcp.upstream.errors import UpstreamError, UpstreamTransportError

VERSIONS_ROUTE = "/v2/datasets/{id}/versions"
VERSION_ROUTE = "/v2/datasets/{id}/versions/{cv}"
ROWS_ROUTE = "/v2/datasets/{id}/versions/{cv}/data"
JOB_ROUTE = "/v2/jobs/{id}"
_DATASETS_PATH = "/v2/datasets/"

# The longest `Prefer: wait` the version request and the job read take (RFC 7240 `wait`).
_MAX_WAIT_S = 60

# The problem codes that say dfo-apis holds no dataset under the id, which `get_data`
# refuses `definition_not_held` as it refuses an id neither store holds.
_NOT_HELD_CODES = frozenset({"dataset_unknown", "not_found", "dataset_not_carried_over"})

# A `/v2` problem's `action`: retry the same request, fix it, or stop.
_ACTIONS = frozenset({"retry", "fix", "stop"})

# Seconds the storage GET may take at most, within what the call's deadline leaves.
_STORAGE_GET_TIMEOUT_S = 30.0

# Seconds of the call's deadline the store write leaves for rendering the result.
_AFTER_WRITE_RESERVE_S = 1.0

# The transport of the signed storage URL's GET, `None` for the network. Tests replace it.
storage_transport: httpx2.AsyncBaseTransport | None = None

# The wait between job reads when dfo-apis did not apply `Prefer: wait`. Tests replace it.
sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


class _Refused(Exception):  # noqa: N818 -- carries a refusal, not an error of this module
    """Ends the version read with `refusal`."""

    def __init__(self, refusal: ToolRefusal) -> None:
        super().__init__(refusal.message)
        self.refusal = refusal


def serves(
    *,
    scope: GetDataScope | None,
    stat_vars: str,
    breakdown: Breakdown | None,
    without_party_totals: bool,
    background: bool,
) -> bool:
    """Whether a `get_data` call asks for the stored dataset as it stands, the one
    request the `/v2` version routes answer: no scope, one series per StatVar, no
    breakdown, no party-total cut, and a foreground call. The places' types, which the
    version's CSV file holds, are read on this path too. Every other call mints through
    `/api/datasets`."""
    return (
        scope is None
        and stat_vars == "separate"
        and breakdown is None
        and not without_party_totals
        and not background
    )


def refusal_for_problem(
    *,
    dataset_id: str,
    code: str | None,
    action: object,
    status: int | None,
    detail: str | None,
    retry_after_s: float | None,
    trace_id: str | None = None,
) -> ToolRefusal:
    """The `get_data` refusal of a `/v2` problem, by its `action`.

    A code that says dfo-apis holds no such dataset refuses `definition_not_held`.
    `retry` refuses `service_unavailable` with the problem's wait, or
    `DEADLINE_RETRY_AFTER_S` when it names none. `fix` and `stop` refuse
    `upstream_error` with no wait, marked a service failure for a 5xx as a v1 failure
    is (`from_upstream_error`).
    """
    if code in _NOT_HELD_CODES:
        return ToolRefusal.definition_not_held(definition_id=dataset_id, trace_id=trace_id)
    if action == "retry":
        return ToolRefusal.service_unavailable(
            service="dfo-apis",
            detail=detail or code,
            retry_after_s=retry_after_s if retry_after_s is not None else DEADLINE_RETRY_AFTER_S,
            trace_id=trace_id,
        )
    return ToolRefusal.upstream_error(
        upstream_code=code,
        detail=detail,
        retry_after_s=None,
        service_failure=status is None or status >= 500,
        trace_id=trace_id,
    )


def _problem_of(exc: UpstreamError) -> Mapping[str, Any] | None:
    """The `/v2` problem `exc` answered: a JSON object with a string `code` and an
    `action`, read off its body. `UpstreamClient` parses only problems that carry
    `retryable`, which a `/v2` problem has no member for, so it leaves this one's
    `code` unset."""
    try:
        problem = json.loads(exc.body)
    except ValueError:
        return None
    if not isinstance(problem, dict) or not isinstance(problem.get("code"), str):
        return None
    return problem if problem.get("action") in _ACTIONS else None


def _refusal_from(
    problem: Mapping[str, Any], *, dataset_id: str, status: int | None
) -> ToolRefusal:
    retry_after = problem.get("retry_after")
    trace_id = problem.get("trace_id")
    detail = problem.get("detail")
    return refusal_for_problem(
        dataset_id=dataset_id,
        code=problem["code"],
        action=problem["action"],
        status=status,
        detail=detail if isinstance(detail, str) else None,
        retry_after_s=float(retry_after) if type(retry_after) is int else None,
        trace_id=trace_id if isinstance(trace_id, str) else None,
    )


def _refusal_for_error(exc: UpstreamError, *, dataset_id: str) -> ToolRefusal:
    """`refusal_for_problem` of a problem dfo-apis answered, or `from_upstream_error`'s
    refusal of a call no `/v2` problem answered."""
    problem = None if isinstance(exc, UpstreamTransportError) else _problem_of(exc)
    if problem is None:
        return from_upstream_error(exc, tool="get_data")
    return _refusal_from(problem, dataset_id=dataset_id, status=exc.status)


def _unusable(detail: str) -> _Refused:
    return _Refused(ToolRefusal.upstream_response_unusable(detail=detail))


def _json_object(response: httpx2.Response, *, what: str) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError as exc:
        raise _unusable(unparsed_detail(what, exc)) from exc
    if not isinstance(body, dict):
        raise _unusable(f"the {what} is not a JSON object")
    return body


def _location(response: httpx2.Response, *, what: str) -> str:
    location = response.headers.get("Location")
    if not location:
        raise _unusable(f"the {what} answered {response.status_code} with no Location")
    return location


def _api_path(location: str, *, what: str) -> str:
    """`location`, a dfo-apis `/v2/datasets/` path a redirect or a link named, or a
    refusal for one elsewhere, so no call follows a link off the dfo-apis origin."""
    if not location.startswith(_DATASETS_PATH):
        raise _unusable(f"the {what} named {location!r}, outside {_DATASETS_PATH}")
    return location


def _wait_s(deadline: CallDeadline) -> int:
    """The whole seconds of `Prefer: wait` a request can ask for and still answer
    before `deadline`, one second kept back for the answer itself."""
    return max(0, min(_MAX_WAIT_S, math.floor(deadline.remaining() - 1.0)))


async def _request_version(
    client: UpstreamClient, dataset_id: str, *, deadline: CallDeadline
) -> dict[str, Any]:
    """The facts of the dataset's latest version: the version request's own when it
    answers 200 or 201, else those of the version its job built. Follows one 308."""
    path = VERSIONS_ROUTE.format(id=dataset_id)
    for _ in range(2):
        response = await client.request(
            "POST",
            path,
            route=VERSIONS_ROUTE,
            json={},
            headers={"Prefer": f"wait={_wait_s(deadline)}"},
            retry=False,
            deadline=deadline,
            redirects=True,
        )
        if response.status_code == 308:
            path = _api_path(_location(response, what="version request"), what="version request")
            continue
        if response.status_code in (200, 201):
            return _json_object(response, what="version facts")
        if response.status_code == 202:
            job = _json_object(response, what="version request's job")
            cv, dataset = await _follow_job(client, job, dataset_id=dataset_id, deadline=deadline)
            return await _read_version(client, dataset, cv, deadline=deadline)
        raise _unusable(f"the version request answered {response.status_code}")
    raise _unusable("the version request redirected twice")


async def _follow_job(
    client: UpstreamClient, job: Mapping[str, Any], *, dataset_id: str, deadline: CallDeadline
) -> tuple[str, str]:
    """The `(cv, dataset)` of the version `job` built, read through the job route
    until it ends or `deadline` passes, when the call refuses
    `operation_still_processing` naming the job. A job read that fails is read again
    while time is left, and names its failure in that refusal."""
    started = deadline.clock()
    last_error: str | None = None
    while True:
        job_id, status = job.get("id"), job.get("status")
        if not isinstance(job_id, str):
            raise _unusable("the job names no id")
        if status == "succeeded":
            result = job.get("result")
            cv = result.get("version") if isinstance(result, Mapping) else None
            if not isinstance(cv, str):
                raise _unusable(f"the succeeded job {job_id} names no version")
            dataset = job.get("dataset")
            return cv, dataset if isinstance(dataset, str) else dataset_id
        if status == "failed":
            problem = job.get("problem")
            if not isinstance(problem, Mapping) or not isinstance(problem.get("code"), str):
                raise _unusable(f"the failed job {job_id} names no problem")
            status_code = problem.get("status")
            raise _Refused(
                _refusal_from(
                    problem,
                    dataset_id=dataset_id,
                    status=status_code if type(status_code) is int else None,
                )
            )
        if status not in ("queued", "running"):
            raise _unusable(f"the job {job_id} reports status {status!r}")
        wait = _wait_s(deadline)
        if wait < 1:
            raise _Refused(
                ToolRefusal.operation_still_processing(
                    operation_id=job_id,
                    last_status=str(status),
                    last_poll_error=last_error,
                    elapsed_s=deadline.clock() - started,
                    retry_after_s=DEADLINE_RETRY_AFTER_S,
                )
            )
        try:
            response = await client.request(
                "GET",
                JOB_ROUTE.format(id=job_id),
                route=JOB_ROUTE,
                headers={"Prefer": f"wait={wait}"},
                retry=False,
                deadline=deadline,
            )
        except UpstreamError as exc:
            problem = None if isinstance(exc, UpstreamTransportError) else _problem_of(exc)
            if problem is not None and problem["action"] != "retry":
                raise _Refused(_refusal_for_error(exc, dataset_id=dataset_id)) from exc
            last_error = problem["code"] if problem is not None else "a transport error"
            await _pause(deadline)
            continue
        last_error = None
        if "Preference-Applied" not in response.headers:
            # dfo-apis answered at once, so the next read waits here instead.
            await _pause(deadline)
        job = {**_json_object(response, what="job"), "id": job_id}


async def _pause(deadline: CallDeadline) -> None:
    """Wait between two job reads dfo-apis did not hold, at most `DEADLINE_RETRY_AFTER_S`
    and never past the last second of `deadline`."""
    await sleep(min(DEADLINE_RETRY_AFTER_S, max(deadline.remaining() - 1.0, 0.0)))


async def _read_version(
    client: UpstreamClient, dataset: str, cv: str, *, deadline: CallDeadline
) -> dict[str, Any]:
    response = await client.request(
        "GET", VERSION_ROUTE.format(id=dataset, cv=cv), route=VERSION_ROUTE, deadline=deadline
    )
    return _json_object(response, what="version facts")


def _file_link(facts: Mapping[str, Any], file_format: str, *, dataset: str, cv: str) -> str:
    """The rows route of the version's file in `file_format` (`parquet`, `csv`): the
    link its facts name, or the route itself when they name none."""
    files = facts.get("files")
    entry = files.get(file_format) if isinstance(files, Mapping) else None
    href = entry.get("href") if isinstance(entry, Mapping) else None
    if isinstance(href, str):
        return _api_path(href, what=f"version facts' {file_format} link")
    return f"{ROWS_ROUTE.format(id=dataset, cv=cv)}?format={file_format}"


async def _fetch_file(
    client: UpstreamClient, link: str, *, deadline: CallDeadline, what: str = "Parquet file"
) -> bytes:
    """The bytes of the version's file `what` names: the rows route answers 302 to a
    signed storage URL, which is read with no dfo-apis credential."""
    response = await client.request(
        "GET", link, route=ROWS_ROUTE, retry=False, deadline=deadline, redirects=True
    )
    if response.status_code != 302:
        raise _unusable(f"the rows route answered {response.status_code}, not a file redirect")
    url = httpx2.URL(_location(response, what="rows route"))
    if url.scheme not in ("http", "https") or not url.host:
        raise _unusable(f"the rows route redirected to {str(url)!r}, not a storage URL")
    timeout = min(_STORAGE_GET_TIMEOUT_S, max(deadline.remaining(), 0.0))
    try:
        async with httpx2.AsyncClient(
            transport=storage_transport, timeout=httpx2.Timeout(timeout)
        ) as storage:
            stored = await storage.get(url)
    except httpx2.HTTPError as exc:
        raise _Refused(
            ToolRefusal.service_unavailable(
                service="the file store",
                detail=f"the version's {what} could not be read: {exc}",
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            )
        ) from exc
    if not stored.is_success:
        raise _Refused(
            ToolRefusal.service_unavailable(
                service="the file store",
                detail=f"the version's {what} answered {stored.status_code}",
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            )
        )
    return stored.content


def _checked_against_facts(
    data: bytes, facts: Mapping[str, Any], *, file_format: str = "parquet"
) -> None:
    files = facts.get("files")
    entry = files.get(file_format) if isinstance(files, Mapping) else None
    sha256 = entry.get("sha256") if isinstance(entry, Mapping) else None
    if isinstance(sha256, str) and hashlib.sha256(data).hexdigest() != sha256:
        raise _unusable(f"the {file_format} file does not hash to the sha256 its version names")


def with_place_types(frame: Frame, data: bytes) -> tuple[Frame, tuple[str, ...]]:
    """`frame`, a version's canonical frame, with the enrichment columns of its roles
    the version's CSV file `data` holds (`enrichment_role`), and those columns' names.

    The CSV holds the canonical frame's rows in its order, so each enrichment cell joins
    the row at its position, once every role cell of the CSV equals the frame's. An
    empty cell, which apis writes for a place with no type or a party with no kind, is
    `UNTYPED`, as `data_mcp.frames.parse` reads a v1 artifact's.

    Raises:
        _Refused: `upstream_response_unusable` when the CSV does not parse, or its rows
            do not line up with the frame's.
    """
    roles = list(observed_shape(frame)[0])
    try:
        header = next(csv.reader([data.split(b"\n", 1)[0].decode("utf-8").rstrip("\r")]))
    except (StopIteration, UnicodeDecodeError, csv.Error) as exc:
        raise _unusable(f"the CSV file's header did not parse: {exc}") from exc
    columns = tuple(name for name in header if enrichment_role(name, roles=roles) is not None)
    if not columns:
        return frame, ()
    read = [*roles, *columns]
    try:
        table = pa_csv.read_csv(
            io.BytesIO(data),
            convert_options=pa_csv.ConvertOptions(
                include_columns=read,
                column_types=dict.fromkeys(read, pa.string()),
                strings_can_be_null=False,
                quoted_strings_can_be_null=False,
            ),
        )
    except pa.ArrowException as exc:
        raise _unusable(f"the CSV file did not parse: {exc}") from exc
    if table.num_rows != frame.num_rows:
        raise _unusable(
            f"the CSV file holds {table.num_rows} rows, not the {frame.num_rows} of the frame"
        )
    for role in roles:
        held = frame.table.column(role).combine_chunks().cast(pa.string())
        if not table.column(role).combine_chunks().equals(held):
            raise _unusable(f"the CSV file's {role} cells do not line up with the frame's rows")
    enriched = frame.table.drop_columns(STATUS_COLUMN)
    for name in columns:
        cells = table.column(name).combine_chunks()
        empty = array_kernel("equal", cells, pa.scalar("", pa.string()))
        enriched = enriched.append_column(
            name, array_kernel("if_else", empty, pa.scalar(UNTYPED, pa.string()), cells)
        )
    try:
        return build_frame_from_arrow(enriched, role_keys=read), columns
    except FrameError as exc:
        raise _unusable(f"the CSV file's place types did not form a frame: {exc}") from exc


async def _register(
    data: bytes,
    *,
    ref: FrameRef,
    facts: Mapping[str, Any],
    settings: Settings,
    writer: str,
    deadline: CallDeadline,
    csv_data: bytes | None = None,
) -> tuple[FrameRef, tuple[str, ...], int]:
    """Register the canonical frame `data` holds under `ref`, once its rows hash to the
    facts' `rows_sha256`, and return the pair it is held under, its role keys and its
    distinct StatVar count. With `csv_data`, the version's CSV file, the frame holds the
    places' types (`with_place_types`) and is held as a rendering of `ref`, under the
    pair its columns and the CSV's digest name (`frame_ref_for`)."""
    try:
        row_count, _ = parquet_footer(data)
    except pa.ArrowException as exc:
        raise _unusable(f"the Parquet file did not parse: {exc}") from exc
    if row_count > settings.max_frame_rows:
        raise _Refused(
            ToolRefusal.over_ceiling(
                detail=f"the data holds {row_count:,} rows, over the "
                f"{settings.max_frame_rows:,} this service reads"
            )
        )
    try:
        claim = row_budget().claim(row_count)
    except RowBudgetExhausted as exc:
        raise _Refused(
            ToolRefusal.row_budget_full(
                requested=exc.requested, free=exc.free, max_rows=exc.max_rows
            )
        ) from exc
    with claim:
        try:
            frame = frame_from_verified_parquet_bytes(data)
            rows_sha256 = frame_sha256(frame)
        except (FrameError, pa.ArrowException, KeyError) as exc:
            raise _unusable(f"the Parquet file did not parse into a valid frame: {exc}") from exc
        if facts.get("rows_sha256") != rows_sha256:
            raise _unusable(
                f"the frame's rows hash to {rows_sha256!r}, not to the version's rows_sha256"
            )
        dataset = ref
        options: dict[str, Any] = {}
        artifact_digest = None
        if csv_data is not None:
            frame, columns = with_place_types(frame, csv_data)
            if columns:
                options = {"columns": list(columns)}
                artifact_digest = hashlib.sha256(csv_data).hexdigest()
                ref = frame_ref_for(
                    spec_id=dataset.spec_id,
                    content_version=dataset.content_version,
                    columns=columns,
                    artifact_digest=artifact_digest,
                )
                rows_sha256 = frame_sha256(frame)
        trace = MaterialisationTrace(
            upstream_trace=dict(facts.get("trace") or {}),
            spec_id=ref.spec_id,
            content_version=ref.content_version,
            options=options,
            artifact_digest=artifact_digest,
            dataset_content_version=dataset.content_version,
            # A `/v2` cv_ hashes the dataset beside the rows, so the frame's own
            # frame-grammar cv_ is recorded for the store's content-version check.
            rendered_content_version=mint_content_version(frame_sha256=rows_sha256),
        )
        try:
            async with asyncio.timeout(
                max(deadline.reserving(_AFTER_WRITE_RESERVE_S).remaining(), 0.0)
            ):
                await claim.hold_through(
                    get_store().put(ref, frame=frame, trace=trace, writer=writer)
                )
        except TimeoutError as exc:
            raise _Refused(
                ToolRefusal.service_unavailable(
                    service="the frame store",
                    detail=f"the frame of {ref.spec_id} was not stored inside this call's deadline",
                    retry_after_s=DEADLINE_RETRY_AFTER_S,
                )
            ) from exc
        return (ref, *observed_shape(frame))


def _digest(facts: Mapping[str, Any], *, ref: FrameRef) -> str:
    """The digest of a version read from its facts: its sentence, coverage and sources."""
    lines = [str(facts.get("sentence") or f"Retrieved dataset {ref.spec_id}.")]
    coverage = facts.get("coverage")
    if isinstance(coverage, Mapping):
        parts = []
        if (places := coverage.get("places")) is not None:
            parts.append(f"{places} places")
        start, end = coverage.get("from"), coverage.get("to")
        if start is not None and end is not None:
            parts.append(f"{start} to {end}" if start != end else str(start))
        if (series := coverage.get("series")) is not None:
            parts.append(f"{series} series")
        if (rows := coverage.get("rows")) is not None:
            parts.append(f"{rows} rows")
        if parts:
            lines.append("Coverage: " + ", ".join(parts) + ".")
    citation = facts.get("citation")
    if isinstance(citation, list):
        sources = [
            str(entry["source"])
            for entry in citation
            if isinstance(entry, Mapping) and entry.get("source")
        ]
        if sources:
            lines.append("Source: " + "; ".join(dict.fromkeys(sources)) + ".")
    return "\n".join(lines)


async def read_stored_version(
    *,
    client: UpstreamClient,
    dataset_id: str,
    settings: Settings,
    writer: str,
    deadline: CallDeadline,
    place_types: bool = False,
) -> ToolResult:
    """`get_data`'s result for the latest version of `dataset_id`, read through the
    `/v2` version routes, or its refusal. `place_types` reads the version's CSV file too
    and adds the places' types to the frame (`with_place_types`).

    The version request and the job read wait until the call's post-mint reserve
    (`CallBudget.post_mint_reserve_s`), which the version read, the file read, the
    parse and the store write share. The result's text is the digest (`_digest`), its
    `_meta` names the frame's pair under `FRAME_REF_META_KEY`, and its structured
    content holds the version's facts as `version`, the pair as `frame_ref`, the
    frame's `role_keys` and `stat_var_count`, and an empty `entity_labels`.
    """
    waits_until = deadline.reserving(current_call_budget().post_mint_reserve_s)
    try:
        facts = await _request_version(client, dataset_id, deadline=waits_until)
        try:
            ref = FrameRef.model_validate(
                {"spec_id": facts.get("dataset"), "content_version": facts.get("id")}
            )
        except ValidationError as exc:
            raise _unusable(shape_mismatch_detail("version facts", exc)) from exc
        link = _file_link(facts, "parquet", dataset=ref.spec_id, cv=ref.content_version)
        data = await _fetch_file(client, link, deadline=deadline)
        _checked_against_facts(data, facts)
        csv_data = None
        if place_types:
            link = _file_link(facts, "csv", dataset=ref.spec_id, cv=ref.content_version)
            csv_data = await _fetch_file(client, link, deadline=deadline, what="CSV file")
            _checked_against_facts(csv_data, facts, file_format="csv")
        ref, role_keys, stat_var_count = await _register(
            data,
            ref=ref,
            facts=facts,
            settings=settings,
            writer=writer,
            deadline=deadline,
            csv_data=csv_data,
        )
    except _Refused as refused:
        return to_tool_result(refused.refusal)
    except UpstreamError as exc:
        return to_tool_result(_refusal_for_error(exc, dataset_id=dataset_id))
    pair = ref.model_dump(mode="json")
    return ToolResult(
        content=[TextContent(type="text", text=_digest(facts, ref=ref))],
        structured_content={
            "version": dict(facts),
            "frame_ref": pair,
            "role_keys": list(role_keys),
            "stat_var_count": stat_var_count,
            "entity_labels": {},
        },
        is_error=False,
        meta={FRAME_REF_META_KEY: pair, DIGEST_LIST_LINES_META_KEY: []},
    )
