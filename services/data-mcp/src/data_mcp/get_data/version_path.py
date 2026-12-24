"""`get_data` on a stored dataset through dfo-apis' `/v2` version routes.

A call that asks for the dataset as it stands, one `derived_asks` finds nothing in,
reads the latest version in two API calls when it is stored: the
version request (`POST /v2/datasets/{id}/versions`, route 8) answers the version's
facts, which link its canonical Parquet file, and the rows route
(`GET /v2/datasets/{id}/versions/{cv}/data?format=`, route 11) answers 302 to a
signed storage URL, whose GET is not a dfo-apis call. The facts carry the sentence,
coverage, series figures, citation and warnings the digest names, so the call reads them
in the same two calls and never asks route 8 for a `format=` redirect, which answers
without them. The result carries the frame's moves as a mint's does (`frame_moves_meta`),
read from its row count alone, since the facts state no move facts.

A version request that outlasts its `Prefer: wait` answers 202 with a job, which this
module follows through the job read (route 12) until it succeeds, fails, or reaches the
call's post-mint reserve, where it refuses `operation_still_processing` as a v1 mint
operation does. A succeeded job links the version it built (`result.href`), whose
facts the version read (route 10) gives. A dataset id of identity version 1 that dfo-apis maps answers 308 to
the same route on its identity version 2 dataset, which this module follows once.

A problem refuses as the v1 problem of the same code does
(`data_mcp.refusals.v2_problem`). A code that says dfo-apis holds no such dataset
refuses `definition_not_held` only when the version request (route 8, after its one
308 too) answers it; the same code from a failed job, the job, version or rows route
refuses with that code. The canonical file is the facts' `files.frame` when they list
one, else their `files.parquet` (`_canonical_format`). It
registers through `data_mcp.frames.register.register_canonical`, the registration a v1
mint of the canonical frame uses, under `{dataset, cv}`: a pair the store already holds
is read back with no file request, a fetched file registers once its rows hash to the
facts' `rows_sha256`. No read writes a mint record: the frame's trace names the
version (`MaterialisationTrace.dataset_content_version`) and marks it a `/v2` version
(`MaterialisationTrace.v2_version`), so a reader of the pair finds
a `/v2` frame (`common.materialisation.stores.holder.stored_version`), which no version 1
route serves.

A call that asks for `place_types` reads the version's CSV file beside the canonical file
(route 11 `format=csv`, a third API call), the two fetched at once. The CSV holds the same rows in the same order,
then per role its `_label` and `_code` and the enrichment columns a v1 mint's
`options.enrichment: "default"` gave: `{role}_type`, and on a flow party role
`{role}_party_kind`, `{role}_party_class` and `{role}_party_whole`. `with_place_types`
adds those enrichment columns to the canonical frame as role keys, an empty cell written
`UNTYPED`, and the frame is registered as a rendering of the version, named by its
columns and the CSV's digest (`frame_ref_for`, `data_mcp.frames.register.register_rendering`).
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import logging
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

import httpx2
import pyarrow as pa
import pyarrow.csv as pa_csv
from common.apis.move_facts import MoveFacts
from common.apis.parsers import dataset_ref_id, segment
from common.apis.v2_problem import v2_problem
from common.materialisation.frame_name import KIND_COLUMNS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import DIGEST_LIST_LINES_META_KEY, FRAME_REF_META_KEY
from common.mcp.refusal import shape_mismatch_detail, unparsed_detail
from common.mcp.warning_audience import for_model
from common.moves.rules import FrameFacts, moves_meta
from common.reading.figures import SeriesPoint, UnitReading, series_summary
from common.reading.lists import joined
from common.service.call_limit import CallDeadline
from common.service.caller import current_writer
from common.service.logging import JSON_FIELDS
from dfo_analysis_engine.vocabulary.place_type import (
    TYPED_ROLES,
    UNTYPED,
    enrichment_role,
    type_column,
)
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

from data_mcp.definitions.writes import SPEC_ID_PATTERN
from data_mcp.frames.fetch import FLOW_PARTY_ROLE_COLUMNS, kind_columns_refusal
from data_mcp.frames.parse import observed_shape
from data_mcp.frames.register import (
    DegradedReason,
    MaterialisationOutcome,
    register_canonical,
    register_rendering,
)
from data_mcp.get_data.admission import background_result
from data_mcp.get_data.digest import (
    STATISTICS_SERIES_CAP,
    budgeted_notes,
    citation_line,
    split_coverage_warnings,
    split_line,
)
from data_mcp.get_data.manifest import (
    CitationModel,
    CitationSource,
    CoverageDimension,
    CoverageModel,
    WarningModel,
)
from data_mcp.get_data.models import Breakdown, GetDataScope
from data_mcp.get_data.statistics_digest import SECTION_BREAK, GetDataDigest, series_runs
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.refusals.v2_problem import problem_of, refusal_for_v2_error, refusal_for_v2_problem
from data_mcp.settings import Settings
from data_mcp.settings import settings as current_settings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import DEADLINE_RETRY_AFTER_S, current_call_budget
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)

# The warning a fault while building a result's moves logs (`frame_moves_meta`).
NEXT_LINE_FAILED = "next_line_failed"

VERSIONS_ROUTE = "/v2/datasets/{id}/versions"
VERSION_ROUTE = "/v2/datasets/{id}/versions/{cv}"
ROWS_ROUTE = "/v2/datasets/{id}/versions/{cv}/data"
JOB_ROUTE = "/v2/jobs/{id}"
_DATASETS_PATH = "/v2/datasets/"

# The longest `Prefer: wait` the version request and the job read take (RFC 7240 `wait`).
_MAX_WAIT_S = 60

# Seconds a read that asked dfo-apis to hold it `wait` seconds waits for the answer past
# that wait, so the hold never outlasts the read's own timeout (`_answer_timeout_s`).
_ANSWER_MARGIN_S = 5.0

# The problem codes that say dfo-apis holds no dataset under the id when the version
# request answers them, which `get_data` refuses `definition_not_held` as it refuses an
# id neither store holds. A `not_found` names a job, version or code the route does not
# hold, not the dataset.
_NOT_HELD_CODES = frozenset({"dataset_unknown", "dataset_not_carried_over"})

# Seconds the storage GET may take at most, within what the call's deadline leaves.
_STORAGE_GET_TIMEOUT_S = 30.0

# Seconds of the call's deadline the store write leaves for rendering the result.
_AFTER_WRITE_RESERVE_S = 1.0

# The transport of the signed storage URL's GET, `None` for the network. Tests replace it.
storage_transport: httpx2.AsyncBaseTransport | None = None

# The wait between job reads when dfo-apis did not apply `Prefer: wait`. Tests replace it.
sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


class Refused(Exception):  # noqa: N818 -- carries a refusal, not an error of this module
    """Ends the version read with `refusal`."""

    def __init__(self, refusal: ToolRefusal) -> None:
        super().__init__(refusal.message)
        self.refusal = refusal


def derived_asks(
    *, scope: GetDataScope | None, stat_vars: str, breakdown: Breakdown | None
) -> list[str]:
    """The arguments of a `get_data` call that ask for a derived dataset, in argument
    order: a `scope` that sets a member, `stat_vars` other than one series per StatVar,
    and a `breakdown`. Empty for a call that asks for the stored dataset as it stands,
    the one request the `/v2` version routes answer. A member set to `{}`, such as
    `entities` clearing the definition's entities, is set."""
    asks: list[str] = []
    if scope is not None and any(
        getattr(scope, name) is not None for name in GetDataScope.model_fields
    ):
        asks.append("scope")
    if stat_vars != "separate":
        asks.append("stat_vars")
    if breakdown is not None:
        asks.append("breakdown")
    return asks


def _refuse_not_held(exc: UpstreamError, *, dataset_id: str) -> None:
    """Refuse `definition_not_held` where the version request's failure `exc` states a
    code that says dfo-apis holds no such dataset; else return, and the caller re-raises.

    Raises:
        Refused: The version request answered a code in `_NOT_HELD_CODES`.
    """
    problem = problem_of(exc)
    if problem is None or problem.code not in _NOT_HELD_CODES:
        return
    raise Refused(
        ToolRefusal.definition_not_held(definition_id=dataset_id, trace_id=problem.trace_id)
    ) from exc


def _unusable(detail: str) -> Refused:
    return Refused(ToolRefusal.upstream_response_unusable(detail=detail))


def json_object(response: httpx2.Response, *, what: str) -> dict[str, Any]:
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


def api_path(location: str, *, what: str) -> str:
    """`location`, a dfo-apis `/v2/datasets/` path a redirect or a link named, or a
    refusal for one elsewhere, so no call follows a link off the dfo-apis origin."""
    if not location.startswith(_DATASETS_PATH):
        raise _unusable(f"the {what} named {location!r}, outside {_DATASETS_PATH}")
    return location


def _wait_s(deadline: CallDeadline) -> int:
    """The whole seconds of `Prefer: wait` a request can ask for and still answer
    before `deadline`, one second kept back for the answer itself."""
    return max(0, min(_MAX_WAIT_S, math.floor(deadline.remaining() - 1.0)))


def _answer_timeout_s(client: UpstreamClient, wait_s: int) -> float:
    """The read timeout of a request that asks dfo-apis to hold it `wait_s` seconds:
    the client's own, or the wait and `_ANSWER_MARGIN_S` when that is longer, so a hold
    dfo-apis keeps to the end still answers inside the timeout."""
    return max(client.read_timeout_s, wait_s + _ANSWER_MARGIN_S)


@dataclass(frozen=True, kw_only=True)
class VersionPending:
    """A version request dfo-apis answered with a job that had not ended: `job_id`, its
    last `status`, and the wait its `Retry-After` named, else `DEADLINE_RETRY_AFTER_S`.
    The same request sent again answers the same job, or the version once it is built."""

    job_id: str
    status: str
    retry_after_s: float


class _Pending(Exception):  # noqa: N818 -- carries a pending job, not an error of this module
    def __init__(self, pending: VersionPending) -> None:
        super().__init__(pending.job_id)
        self.pending = pending


async def _post_version_request(
    client: UpstreamClient,
    dataset_id: str,
    *,
    wait_s: int,
    deadline: CallDeadline,
    background: bool = False,
) -> httpx2.Response:
    """The answer of the version request for `dataset_id` with `Prefer: wait=wait_s`:
    200, 201 or 202. With `background` its body asks for `priority: "background"`, and
    otherwise names no priority. Follows one 308."""
    path = VERSIONS_ROUTE.format(id=segment(dataset_id))
    for _ in range(2):
        response = await client.request(
            "POST",
            path,
            route=VERSIONS_ROUTE,
            json={"priority": "background"} if background else {},
            headers={"Prefer": f"wait={wait_s}"},
            timeout=_answer_timeout_s(client, wait_s),
            retry=False,
            deadline=deadline,
            redirects=True,
        )
        if response.status_code == 308:
            path = api_path(_location(response, what="version request"), what="version request")
            continue
        if response.status_code in (200, 201, 202):
            return response
        raise _unusable(f"the version request answered {response.status_code}")
    raise _unusable("the version request redirected twice")


def _retry_after_s(response: httpx2.Response) -> float:
    header = response.headers.get("Retry-After")
    return float(header) if header is not None and header.isdigit() else DEADLINE_RETRY_AFTER_S


async def request_version(
    client: UpstreamClient, dataset_id: str, *, deadline: CallDeadline, follow_job: bool = True
) -> dict[str, Any]:
    """The facts of the dataset's latest version: the version request's own when it
    answers 200 or 201, else those of the version its job built, read at the link the
    job's `result.href` names. Follows one 308.

    Raises:
        _Pending: With `follow_job` false, the request answered a job that had not
            ended.
    """
    response = await _post_version_request(
        client, dataset_id, wait_s=_wait_s(deadline), deadline=deadline
    )
    return await _version_answered(client, response, deadline=deadline, follow_job=follow_job)


async def _version_answered(
    client: UpstreamClient,
    response: httpx2.Response,
    *,
    deadline: CallDeadline,
    follow_job: bool,
) -> dict[str, Any]:
    """The facts the version request's `response` gives: its own on 200 or 201, else
    those of the version its job built (`request_version`).

    Raises:
        _Pending: With `follow_job` false, the request answered a job that had not
            ended.
    """
    if response.status_code in (200, 201):
        return _answered_facts(response)
    job = json_object(response, what="version request's job")
    if not follow_job and job.get("done") is False:
        job_id = job.get("id")
        if not isinstance(job_id, str):
            raise _unusable("the job names no id")
        raise _Pending(
            VersionPending(
                job_id=job_id, status=str(job["status"]), retry_after_s=_retry_after_s(response)
            )
        )
    link = await _follow_job(client, job, deadline=deadline)
    return await read_version_at(client, link, deadline=deadline)


def _ended_job_link(job: Mapping[str, Any], *, job_id: str) -> str:
    """The version route of the version an ended `job` built: its `result.href`.

    Raises:
        Refused: The job's own refusal when it states a `problem` and no `result`, or
            `upstream_response_unusable` when it states neither, a result of another
            `kind` than `version`, or a result with no link.
    """
    result = job.get("result")
    if isinstance(result, Mapping):
        if (kind := result.get("kind")) != "version":
            raise _unusable(f"the ended job {job_id} built a {kind}, not a version")
        href = result.get("href")
        if not isinstance(href, str):
            raise _unusable(f"the ended job {job_id} links no version")
        return api_path(href, what=f"ended job {job_id}")
    if job.get("problem") is None:
        raise _unusable(f"the ended job {job_id} states no result or problem")
    problem = v2_problem(job.get("problem"))
    if problem is None:
        raise _unusable(f"the ended job {job_id} states a problem that is not one")
    raise Refused(refusal_for_v2_problem(problem, tool="get_data"))


async def _follow_job(
    client: UpstreamClient, job: Mapping[str, Any], *, deadline: CallDeadline
) -> str:
    """The version route of the version `job` built (`_ended_job_link`), read through
    the job route until its `done` is true or `deadline` passes, when the call refuses
    `operation_still_processing` naming the job. A job read that fails is read again
    while time is left, and names its failure in that refusal. One that asks for a wait
    longer than `_pause_s` is not read again: the call refuses at once with that wait. One
    no repeat can mend, such as a 4xx other than 408 and 429, refuses as itself.
    A job dfo-apis no longer holds (`not_found`) refuses `service_unavailable`, since the
    same call asks for the version again."""
    started = deadline.clock()
    last_error: str | None = None

    def still_processing(job_id: str, status: object, *, retry_after_s: float) -> Refused:
        return Refused(
            ToolRefusal.operation_still_processing(
                operation_id=job_id,
                last_status=str(status),
                last_poll_error=last_error,
                elapsed_s=deadline.clock() - started,
                retry_after_s=retry_after_s,
            )
        )

    while True:
        job_id, status, done = job.get("id"), job.get("status"), job.get("done")
        if not isinstance(job_id, str):
            raise _unusable("the job names no id")
        # A job is read by `done`, whatever its status: a status this client does not
        # list (`cancelled`, or one added later) ends or waits as `done` says.
        if done is True:
            return _ended_job_link(job, job_id=job_id)
        if done is not False:
            raise _unusable(f"the job {job_id} states no done")
        wait = _wait_s(deadline)
        if wait < 1:
            raise still_processing(job_id, status, retry_after_s=DEADLINE_RETRY_AFTER_S)
        try:
            response = await client.request(
                "GET",
                JOB_ROUTE.format(id=segment(job_id)),
                route=JOB_ROUTE,
                headers={"Prefer": f"wait={wait}"},
                timeout=_answer_timeout_s(client, wait),
                retry=False,
                deadline=deadline,
            )
        except UpstreamError as exc:
            problem = problem_of(exc)
            if problem is not None and problem.code == "not_found":
                raise Refused(
                    ToolRefusal.service_unavailable(
                        service="dfo-apis",
                        detail=f"the build job {job_id} is no longer held; the same call "
                        "asks for the version again",
                        retry_after_s=DEADLINE_RETRY_AFTER_S,
                    )
                ) from exc
            if not (exc.retryable if problem is None else problem.retryable):
                raise Refused(refusal_for_v2_error(exc, tool="get_data")) from exc
            if problem is not None:
                last_error = problem.code
            elif exc.status is None:
                last_error = "a transport error"
            else:
                last_error = f"status {exc.status}"
            stated_s = exc.retry_after_s
            if stated_s is not None and stated_s > _pause_s(deadline):
                raise still_processing(job_id, status, retry_after_s=stated_s) from exc
            await _pause(deadline)
            continue
        last_error = None
        if "Preference-Applied" not in response.headers:
            # dfo-apis answered at once, so the next read waits here instead.
            await _pause(deadline)
        job = {**json_object(response, what="job"), "id": job_id}


def _pause_s(deadline: CallDeadline) -> float:
    """The wait between two job reads dfo-apis did not hold, at most `DEADLINE_RETRY_AFTER_S`
    and never past the last second of `deadline`."""
    return min(DEADLINE_RETRY_AFTER_S, max(deadline.remaining() - 1.0, 0.0))


async def _pause(deadline: CallDeadline) -> None:
    await sleep(_pause_s(deadline))


async def read_version(
    client: UpstreamClient, dataset: str, cv: str, *, deadline: CallDeadline
) -> dict[str, Any]:
    """The facts of the version `cv` of `dataset` (route 10, `read_version_at`)."""
    return await read_version_at(
        client, VERSION_ROUTE.format(id=segment(dataset), cv=segment(cv)), deadline=deadline
    )


async def read_version_at(
    client: UpstreamClient, path: str, *, deadline: CallDeadline
) -> dict[str, Any]:
    """The facts of the version route `path` names. A pinned version's `cv_` answers 308
    to its kept version under that version's own dataset, which is followed once."""
    response = await get_following(client, path, route=VERSION_ROUTE, deadline=deadline)
    return _answered_facts(response)


def _answered_facts(response: httpx2.Response) -> dict[str, Any]:
    """The version facts `response` holds, once they name the pair of the route that
    answered them: the dataset of the version request's route (route 8), or the dataset
    and version of the version route (route 10). That route is the one asked for, or the
    one a 308 named, dfo-apis' mapping of an identity version 1 id or a pinned version.

    Raises:
        Refused: `upstream_response_unusable` when the facts name another pair.
    """
    facts = json_object(response, what="version facts")
    segments = [
        unquote(part) for part in response.request.url.path.removeprefix(_DATASETS_PATH).split("/")
    ]
    asked = {"dataset": segments[0]}
    if len(segments) == 3:
        asked["id"] = segments[2]
    answered = {"dataset": dataset_ref_id(facts.get("dataset"))}
    if "id" in asked:
        answered["id"] = facts.get("id")
    if answered != asked:
        raise _unusable(
            f"the version facts name {answered}, not the {asked} of the route that answered"
        )
    return facts


async def get_following(
    client: UpstreamClient,
    path: str,
    *,
    route: str,
    deadline: CallDeadline,
    params: Mapping[str, str] | None = None,
) -> httpx2.Response:
    """The 2xx answer of `GET path`, following one 308 to another `/v2/datasets/` path,
    as routes 9 and 10 answer for an identity version 1 id or a pinned version."""
    for _ in range(2):
        response = await client.request(
            "GET", path, route=route, params=params, deadline=deadline, redirects=True
        )
        if response.status_code == 308:
            path = api_path(_location(response, what=route), what=route)
            continue
        if response.is_success:
            return response
        raise _unusable(f"{route} answered {response.status_code}")
    raise _unusable(f"{route} redirected twice")


def _canonical_format(facts: Mapping[str, Any]) -> str:
    """The format of the file that holds the version's canonical frame: `frame` when the
    facts list it, where `parquet` has names and extra columns and does not hash to
    `rows_sha256`, else `parquet`."""
    files = facts.get("files")
    return "frame" if isinstance(files, Mapping) and "frame" in files else "parquet"


def _file_link(facts: Mapping[str, Any], file_format: str, *, dataset: str, cv: str) -> str:
    """The rows route of the version's file in `file_format` (`frame`, `parquet`, `csv`): the
    link its facts name, or the route itself when they name none."""
    files = facts.get("files")
    entry = files.get(file_format) if isinstance(files, Mapping) else None
    href = entry.get("href") if isinstance(entry, Mapping) else None
    if isinstance(href, str):
        return api_path(href, what=f"version facts' {file_format} link")
    return f"{ROWS_ROUTE.format(id=dataset, cv=cv)}?format={file_format}"


async def _fetch_file(
    client: UpstreamClient,
    link: str,
    *,
    deadline: CallDeadline,
    what: str = "Parquet file",
    budget_s: float | None = None,
) -> bytes:
    """The bytes of the version's file `what` names: the rows route answers 302 to a
    signed storage URL, which is read with no dfo-apis credential. The whole read ends
    within `_STORAGE_GET_TIMEOUT_S`, `budget_s` where given, and what `deadline` leaves,
    whichever is least, or refuses `service_unavailable`."""
    response = await client.request(
        "GET", link, route=ROWS_ROUTE, retry=False, deadline=deadline, redirects=True
    )
    if response.status_code != 302:
        raise _unusable(f"the rows route answered {response.status_code}, not a file redirect")
    url = httpx2.URL(_location(response, what="rows route"))
    if url.scheme not in ("http", "https") or not url.host:
        raise _unusable(f"the rows route redirected to {str(url)!r}, not a storage URL")
    timeout = min(
        _STORAGE_GET_TIMEOUT_S,
        budget_s if budget_s is not None else _STORAGE_GET_TIMEOUT_S,
        max(deadline.remaining(), 0.0),
    )
    try:
        # `asyncio.timeout` bounds the whole GET, the body's stream included, where
        # `httpx2.Timeout` bounds each connect or read alone.
        async with (
            asyncio.timeout(timeout),
            httpx2.AsyncClient(
                transport=storage_transport, timeout=httpx2.Timeout(timeout)
            ) as storage,
        ):
            stored = await storage.get(url)
    except TimeoutError as exc:
        raise Refused(
            ToolRefusal.service_unavailable(
                service="the file store",
                detail=f"the version's {what} was not read within {timeout:.1f} s",
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            )
        ) from exc
    except httpx2.HTTPError as exc:
        raise Refused(
            ToolRefusal.service_unavailable(
                service="the file store",
                detail=f"the version's {what} could not be read: {exc}",
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            )
        ) from exc
    if not stored.is_success:
        raise Refused(
            ToolRefusal.service_unavailable(
                service="the file store",
                detail=f"the version's {what} answered {stored.status_code}",
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            )
        )
    return stored.content


def _checked_against_facts(data: bytes, facts: Mapping[str, Any], *, file_format: str) -> None:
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
        Refused: `upstream_response_unusable` when the CSV does not parse, lacks
            required type or kind columns for populated roles, or its rows do not line up
            with the frame's.
    """
    roles = list(observed_shape(frame)[0])
    try:
        header = next(csv.reader([data.split(b"\n", 1)[0].decode("utf-8").rstrip("\r")]))
    except (StopIteration, UnicodeDecodeError, csv.Error) as exc:
        raise _unusable(f"the CSV file's header did not parse: {exc}") from exc
    columns = tuple(name for name in header if enrichment_role(name, roles=roles) is not None)
    if frame.num_rows:
        required_types = {
            type_column(role)
            for role in roles
            if role in TYPED_ROLES or role in FLOW_PARTY_ROLE_COLUMNS
        }
        missing_types = sorted(required_types.difference(columns))
        if missing_types:
            raise _unusable(
                f"the version's CSV lacks place type columns: {', '.join(missing_types)}"
            )
        if refusal := kind_columns_refusal((*roles, *columns), frame="the version's CSV"):
            raise Refused(refusal)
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


def _checked_against_ceiling(row_count: int, *, settings: Settings) -> None:
    if row_count > settings.max_frame_rows:
        raise Refused(
            ToolRefusal.over_ceiling(
                detail=f"the data holds {row_count:,} rows, over the "
                f"{settings.max_frame_rows:,} this service reads"
            )
        )


async def _register(
    client: UpstreamClient,
    *,
    ref: FrameRef,
    facts: Mapping[str, Any],
    settings: Settings,
    writer: str,
    deadline: CallDeadline,
    csv_fetch: asyncio.Task[bytes] | None = None,
) -> tuple[FrameRef, tuple[str, ...], int]:
    """Register the version's canonical frame under `ref` through `register_canonical`,
    and return the pair the frame read is held under, its role keys and its distinct
    StatVar count.

    A pair the store holds is read back with no file request. Otherwise the canonical file
    is fetched (`_fetch_file`), checked against the facts' `sha256`, and registered once
    its rows hash to their `rows_sha256`. No mint record is written: the trace names the
    version. With `csv_fetch`,
    the running fetch of the version's CSV file, the frame read holds the places' types
    (`with_place_types`) and is held as a rendering of `ref`, under the pair its columns
    and the CSV's digest name (`frame_ref_for`, `register_rendering`). The CSV downloads
    while the store is read and the canonical file fetched, and is awaited once
    `register_canonical` returns: outside the store read's timeout, with no row claim
    held across the download. `register_rendering` claims the rows again for its write.

    Raises:
        Refused: A refusal, or a degrade that leaves no registered frame.
    """
    file_format = _canonical_format(facts)
    link = _file_link(facts, file_format, dataset=ref.spec_id, cv=ref.content_version)

    async def load(budget_s: float, _failure_reason: DegradedReason) -> bytes:
        data = await _fetch_file(client, link, deadline=deadline, budget_s=budget_s)
        _checked_against_facts(data, facts, file_format=file_format)
        return data

    def verify(rows_sha256: str) -> ToolRefusal | None:
        if facts.get("rows_sha256") == rows_sha256:
            return None
        return ToolRefusal.upstream_response_unusable(
            detail=f"the frame's rows hash to {rows_sha256!r}, not to the version's rows_sha256"
        )

    def trace(rows_sha256: str) -> MaterialisationTrace:
        return _trace(facts, ref=ref, dataset=ref, rows_sha256=rows_sha256)

    read: list[Frame] = []
    outcome = await register_canonical(
        ref,
        load_bytes=load,
        verify=verify,
        trace=trace,
        settings=settings,
        writer=writer,
        deadline=deadline,
        on_frame=read.append,
    )
    _registered_or_refused(outcome, ref=ref)
    assert outcome.role_keys is not None  # a registered outcome read the frame
    assert outcome.stat_var_count is not None
    if csv_fetch is None or not read:
        return ref, outcome.role_keys, outcome.stat_var_count
    csv_data = await csv_fetch
    frame, columns = with_place_types(read[-1], csv_data)
    if not columns:
        return ref, outcome.role_keys, outcome.stat_var_count
    rendering = frame_ref_for(
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        columns=columns,
        artifact_digest=hashlib.sha256(csv_data).hexdigest(),
    )
    stored = await register_rendering(
        frame,
        ref=rendering,
        trace=_trace(
            facts,
            ref=rendering,
            dataset=ref,
            rows_sha256=frame_sha256(frame),
            columns=columns,
            artifact_digest=hashlib.sha256(csv_data).hexdigest(),
        ),
        writer=writer,
        deadline=deadline,
    )
    _registered_or_refused(stored, ref=rendering)
    assert stored.role_keys is not None
    assert stored.stat_var_count is not None
    return rendering, stored.role_keys, stored.stat_var_count


def _trace(
    facts: Mapping[str, Any],
    *,
    ref: FrameRef,
    dataset: FrameRef,
    rows_sha256: str,
    columns: tuple[str, ...] = (),
    artifact_digest: str | None = None,
) -> MaterialisationTrace:
    """The trace the frame held under `ref`, read from the version `dataset`, is stored
    with: the canonical frame with no options, a rendering with its `columns` and the
    digest of the CSV file they came from."""
    return MaterialisationTrace(
        upstream_trace=dict(facts.get("trace") or {}),
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options={"columns": list(columns)} if columns else {},
        artifact_digest=artifact_digest,
        dataset_content_version=dataset.content_version,
        v2_version=True,
        # A `/v2` cv_ hashes the dataset beside the rows, so the frame's own
        # frame-grammar cv_ is recorded for the store's content-version check.
        rendered_content_version=mint_content_version(frame_sha256=rows_sha256),
    )


def _registered_or_refused(outcome: MaterialisationOutcome, *, ref: FrameRef) -> None:
    """Raise `Refused` unless `outcome` registered the frame held under `ref`: its own
    refusal, else `service_unavailable` for a degrade that leaves no registered frame."""
    if outcome.refusal is not None:
        raise Refused(outcome.refusal)
    if outcome.status != "registered":
        raise Refused(
            ToolRefusal.service_unavailable(
                service="the frame store",
                detail=f"the frame of {ref.spec_id} was not stored inside this call's deadline",
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            )
        )


def _digest(facts: Mapping[str, Any], *, ref: FrameRef, stat_var_count: int) -> GetDataDigest:
    """The digest of a version read from its facts, in the order the mint digest
    (`compose_get_data_digest`) prints the same parts: the sentence, the coverage, the
    warnings that qualify it, one line per series of a version within
    `STATISTICS_SERIES_CAP` series (`_series_lines`) or what a wider one is split by
    (`split_line`), the source, the years held back, the group totals left out, and the
    other warnings a model reads, all within `budgeted_notes`' budgets."""
    lines = [str(facts.get("sentence") or f"Retrieved dataset {ref.spec_id}.")]
    coverage = facts.get("coverage")
    coverage = coverage if isinstance(coverage, Mapping) else {}
    if (coverage_text := _coverage_line(coverage)) is not None:
        lines.append(coverage_text)
    coverage_warnings, other_warnings = split_coverage_warnings(for_model(_warnings(facts)))
    notes = budgeted_notes(coverage=coverage_warnings, caveats=[], summed=[], other=other_warnings)
    lines.extend(notes.coverage)
    series = _series_lines(facts)
    if series and (unit := _shared_unit(facts)) is not None:
        lines.append(f"Values in {unit}.")
    series_at = len(lines)
    if series:
        lines.append("\n".join(series))
    elif (split := _split_line(facts, stat_var_count=stat_var_count)) is not None:
        lines.append(split)
    if (source := source_line(facts)) is not None:
        lines.append(source)
    held_back = coverage.get("held_back")
    if isinstance(held_back, list) and held_back:
        lines.append(f"Held back from the frame: {joined([str(run) for run in held_back])}.")
    if (left_out := _left_out_line(facts)) is not None:
        lines.append(left_out)
    lines.extend(notes.other)
    if notes.rest is not None:
        lines.append(notes.rest)
    return GetDataDigest(
        text=SECTION_BREAK.join(lines), list_lines=series_runs(lines, series_at, series)
    )


def _coverage_line(coverage: Mapping[str, Any]) -> str | None:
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
    return "Coverage: " + ", ".join(parts) + "." if parts else None


def _warnings(facts: Mapping[str, Any]) -> list[WarningModel]:
    """The facts' warnings that state a `detail`, as the mint digest reads a manifest's."""
    stated = facts.get("warnings")
    entries = stated if isinstance(stated, list) else []
    return [
        WarningModel(code=entry["code"], severity=str(entry.get("severity")), message=detail)
        for entry in entries
        if isinstance(entry, Mapping)
        and isinstance(entry.get("code"), str)
        and isinstance(detail := entry.get("detail"), str)
        and detail
    ]


type _Points = tuple[SeriesPoint, SeriesPoint, SeriesPoint, SeriesPoint]


def _listed_series(facts: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], _Points]]:
    """The facts' series the digest lists one line each, with each one's first, latest,
    lowest and highest points: all of them, when the version holds at most
    `STATISTICS_SERIES_CAP` and the facts state each one's points."""
    series = facts.get("series")
    if not isinstance(series, list) or not 0 < len(series) <= STATISTICS_SERIES_CAP:
        return []
    if facts.get("series_total") != len(series):
        return []
    listed = []
    for entry in series:
        points = _points(entry) if isinstance(entry, Mapping) else None
        if points is None:
            return []
        listed.append((entry, points))
    return listed


def _points(entry: Mapping[str, Any]) -> _Points | None:
    """A series' first, latest, lowest and highest points, `None` when one is missing."""
    points = []
    for key in ("first", "latest", "lowest", "highest"):
        point = entry.get(key)
        if not isinstance(point, Mapping):
            return None
        period, value = point.get("period"), point.get("value")
        if not isinstance(period, str) or type(value) not in (int, float):
            return None
        points.append(SeriesPoint(period, float(value)))
    first, latest, lowest, highest = points
    return first, latest, lowest, highest


def _series_lines(facts: Mapping[str, Any]) -> list[str]:
    """One line per listed series (`_listed_series`) through
    `common.reading.figures.series_summary`, headed by its label when the version holds
    several, with its unit when the units differ (a unit every series shares is stated
    once, `_shared_unit`). A lone series starts "First"."""
    listed = _listed_series(facts)
    several_units = len({entry.get("unit") for entry, _ in listed}) > 1
    lines = []
    for entry, (first, latest, lowest, highest) in listed:
        unit = entry.get("unit")
        label = str(entry.get("label") or "")
        if several_units and isinstance(unit, str):
            label = f"{label}, {unit}" if label else unit
        text = series_summary(
            first=first,
            latest=latest,
            lowest=lowest,
            highest=highest,
            # The facts state a unit by its label alone, which prints no symbol or scale.
            unit=UnitReading(kind="other", label=unit) if isinstance(unit, str) else _NO_UNIT,
            label=label if len(listed) > 1 and label else None,
        )
        lines.append(text if len(listed) > 1 else text[:1].upper() + text[1:])
    return lines


def _shared_unit(facts: Mapping[str, Any]) -> str | None:
    """The unit every listed series states, `None` when they differ or state none."""
    units = {entry.get("unit") for entry, _ in _listed_series(facts)}
    unit = units.pop() if len(units) == 1 else None
    return unit if isinstance(unit, str) else None


_NO_UNIT = UnitReading(kind="none", label="")


def _split_line(facts: Mapping[str, Any], *, stat_var_count: int) -> str | None:
    """What a version too wide to list is split by (`split_line`), read off the facts'
    `dimensions`, `None` for a version listed series by series or with no series."""
    total = facts.get("series_total")
    if type(total) is not int or not total or _listed_series(facts):
        return None
    coverage = facts.get("coverage")
    stated = facts.get("dimensions")
    entries = stated if isinstance(stated, list) else []
    dimensions = [
        CoverageDimension.model_validate({**entry, "label": entry["name"]})
        for entry in entries
        if isinstance(entry, Mapping)
        and isinstance(entry.get("name"), str)
        and type(entry.get("count")) is int
    ]
    rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
    return split_line(
        CoverageModel(rows=rows if type(rows) is int else 0, dimensions=dimensions),
        series_count=total,
        measures=stat_var_count,
    )


def source_line(facts: Mapping[str, Any]) -> str | None:
    """The facts' cited sources as the mint digest's Source line (`citation_line`)."""
    citation = facts.get("citation")
    entries = citation if isinstance(citation, list) else []
    sources = [
        CitationSource(ref=str(entry["source"]), label=str(entry["source"]))
        for entry in entries
        if isinstance(entry, Mapping) and entry.get("source")
    ]
    if not sources:
        return None
    unique = list({source.label: source for source in sources}.values())
    return citation_line(CitationModel(text="", sources=unique))


def _left_out_line(facts: Mapping[str, Any]) -> str | None:
    """The group totals a definition that leaves party totals out left out of the frame,
    by label, counted alone past `_LEFT_OUT_TOTALS_CAP`."""
    stated = facts.get("party_totals_left_out")
    if not isinstance(stated, list) or not stated:
        return None
    totals = [
        str(entry.get("label") or entry.get("id"))
        for entry in stated
        if isinstance(entry, Mapping) and (entry.get("label") or entry.get("id"))
    ]
    if not totals:
        return None
    noun = "group total" if len(totals) == 1 else "group totals"
    names = f" ({joined(totals)})" if len(totals) <= _LEFT_OUT_TOTALS_CAP else ""
    return f"Left out of the frame: {len(totals)} {noun}{names}."


# At most this many left-out group totals are named; past it they are only counted.
_LEFT_OUT_TOTALS_CAP = 10


async def _read_frame(
    client: UpstreamClient,
    dataset_id: str,
    *,
    settings: Settings,
    writer: str,
    deadline: CallDeadline,
    place_types: bool,
    follow_job: bool = True,
    background: bool = False,
    content_version: str | None = None,
    fixed_inputs: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], FrameRef, tuple[str, ...], int]:
    """The facts of the latest version of `dataset_id`, or of its stored version
    `content_version` (route 10, `read_version`) where given, and the pair, role keys
    and StatVar count its frame is registered under (`_register`), read with the
    places' types when `place_types` is set. The version request and the job read wait
    until the call's post-mint reserve (`CallBudget.post_mint_reserve_s`), which the
    version read, the file read, the parse and the store write share. With
    `background` the version request asks for a background build and sends
    `Prefer: wait=0`.

    Raises:
        Refused: The read refused.
        _Pending: With `follow_job` false, the version request answered a job that had
            not ended.
        UpstreamError: A dfo-apis call failed.
    """
    waits_until = deadline.reserving(current_call_budget().post_mint_reserve_s)
    if content_version is not None:
        facts = await read_version(client, dataset_id, content_version, deadline=waits_until)
    else:
        try:
            response = await _post_version_request(
                client,
                dataset_id,
                wait_s=0 if background else _wait_s(waits_until),
                deadline=waits_until,
                background=background,
            )
        except UpstreamError as exc:
            _refuse_not_held(exc, dataset_id=dataset_id)
            raise
        facts = await _version_answered(
            client, response, deadline=waits_until, follow_job=follow_job
        )
    try:
        ref = FrameRef.model_validate(
            {"spec_id": dataset_ref_id(facts.get("dataset")), "content_version": facts.get("id")}
        )
    except ValidationError as exc:
        raise _unusable(shape_mismatch_detail("version facts", exc)) from exc
    if fixed_inputs is not None and (
        ref.spec_id != dataset_id
        or not ref.content_version.startswith("cv_")
        or facts.get("inputs") != fixed_inputs
    ):
        raise _unusable("the built version does not match the derived dataset and fixed inputs")
    coverage = facts.get("coverage")
    rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
    if type(rows) is int:
        # Refused before any file is read, so a version past the ceiling stays out of
        # memory. The Parquet footer's count is checked again once the file is read.
        _checked_against_ceiling(rows, settings=settings)
    csv_fetch = None
    if place_types:
        link = _file_link(facts, "csv", dataset=ref.spec_id, cv=ref.content_version)
        csv_fetch = asyncio.create_task(_fetch_csv(client, link, facts=facts, deadline=deadline))
    try:
        registered, role_keys, stat_var_count = await _register(
            client,
            ref=ref,
            facts=facts,
            settings=settings,
            writer=writer,
            deadline=deadline,
            csv_fetch=csv_fetch,
        )
    finally:
        if csv_fetch is not None:
            csv_fetch.cancel()
            await asyncio.gather(csv_fetch, return_exceptions=True)
    return facts, registered, role_keys, stat_var_count


async def _fetch_csv(
    client: UpstreamClient, link: str, *, facts: Mapping[str, Any], deadline: CallDeadline
) -> bytes:
    """The version's CSV file, checked against the sha256 its facts name."""
    data = await _fetch_file(client, link, deadline=deadline, what="CSV file")
    _checked_against_facts(data, facts, file_format="csv")
    return data


@dataclass(frozen=True, kw_only=True)
class DerivedDatasetRead:
    """The registered version of a derived dataset and its upstream facts."""

    ref: FrameRef
    facts: Mapping[str, Any]
    role_keys: tuple[str, ...]
    stat_var_count: int


def _fixed_versions(derive: Mapping[str, Any]) -> dict[str, str]:
    """Reject floating inputs before they can select a newer source version."""
    inputs = derive.get("inputs")
    if not isinstance(inputs, Mapping) or not inputs:
        raise _unusable("analysis requires fixed inputs")
    versions: dict[str, str] = {}
    for name, binding in inputs.items():
        if not isinstance(binding, Mapping):
            raise _unusable("analysis requires a dataset and a version for each input")
        try:
            ref = FrameRef(spec_id=binding.get("dataset"), content_version=binding.get("version"))
        except ValidationError as exc:
            raise _unusable(shape_mismatch_detail("analysis input", exc)) from exc
        if not ref.spec_id.startswith("spec_") or not ref.content_version.startswith("cv_"):
            raise _unusable("analysis requires v2 dataset versions")
        versions[name] = ref.content_version
    return versions


async def read_derived_dataset(
    *, derive: Mapping[str, Any], deadline: CallDeadline
) -> DerivedDatasetRead | ToolResult:
    """Store a fixed derivation with explicit step defaults and register its verified output."""
    try:
        versions = _fixed_versions(derive)
        client = get_client()
        response = await client.request(
            "POST",
            "/v2/datasets",
            route="/v2/datasets",
            json={"derive": derive},
            retry=False,
            deadline=deadline.reserving(current_call_budget().post_mint_reserve_s),
        )
        dataset = json_object(response, what="derived dataset")
        dataset_id = dataset.get("id")
        definition = dataset.get("definition")
        if (
            response.status_code not in (200, 201)
            or not isinstance(dataset_id, str)
            or not re.fullmatch(SPEC_ID_PATTERN, dataset_id)
            or dataset.get("kind") != "derived"
            or not isinstance(definition, Mapping)
            or definition.get("identity_version") != 2
            or definition.get("inputs") != derive["inputs"]
            or definition.get("steps") != derive.get("steps")
        ):
            raise _unusable("the stored derivation differs from the requested inputs or steps")
        facts, ref, role_keys, stat_var_count = await _read_frame(
            client,
            dataset_id,
            settings=current_settings(),
            writer=current_writer(),
            deadline=deadline,
            place_types=False,
            fixed_inputs=versions,
        )
    except Refused as refused:
        return to_tool_result(refused.refusal)
    except UpstreamError as exc:
        return to_tool_result(refusal_for_v2_error(exc, tool="run_steps"))
    return DerivedDatasetRead(
        ref=ref, facts=facts, role_keys=role_keys, stat_var_count=stat_var_count
    )


async def read_stored_version(
    *,
    client: UpstreamClient,
    dataset_id: str,
    settings: Settings,
    writer: str,
    deadline: CallDeadline,
    place_types: bool = False,
    background: bool = False,
) -> ToolResult:
    """`get_data`'s result for the latest version of `dataset_id`, read through the
    `/v2` version routes, or its refusal. `place_types` reads the version's CSV file too
    and adds the places' types to the frame (`with_place_types`).

    The version request and the job read wait as `_read_frame` says. With `background`
    neither waits: dfo-apis queues the build of a version it does not store as a
    background job, and the call refuses `operation_still_processing` at once, which
    leaves the next request for the dataset to join that job. `Prefer: wait=0` keeps the
    request from waiting on a build it joins.

    The result's text is the digest (`_digest`), and
    its `_meta` names the frame's pair under `FRAME_REF_META_KEY`, the digest's series
    lines under `DIGEST_LIST_LINES_META_KEY`, and the frame's moves (`frame_moves_meta`),
    which the combined server renders as the digest's `Next:` line, as a mint's. Its structured
    content holds the version's facts as `version`, the pair as `frame_ref`, the
    frame's `role_keys` and `stat_var_count`, and an empty `entity_labels`.
    """
    try:
        facts, ref, role_keys, stat_var_count = await _read_frame(
            client,
            dataset_id,
            settings=settings,
            writer=writer,
            deadline=deadline,
            place_types=place_types,
            follow_job=not background,
            background=background,
        )
    except _Pending as pending:
        return to_tool_result(
            ToolRefusal.operation_still_processing(
                operation_id=pending.pending.job_id,
                last_status=pending.pending.status,
                last_poll_error=None,
                elapsed_s=0.0,
                retry_after_s=pending.pending.retry_after_s,
            )
        )
    except Refused as refused:
        return to_tool_result(refused.refusal)
    except UpstreamError as exc:
        return to_tool_result(refusal_for_v2_error(exc, tool="get_data"))
    pair = ref.model_dump(mode="json")
    digest = _digest(facts, ref=ref, stat_var_count=stat_var_count)
    coverage = facts.get("coverage")
    rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
    # The facts state no move facts, so the moves are those the frame's rows allow.
    # Jev reads the result's text, which no label read follows.
    moves = frame_moves_meta(
        ref,
        rows=rows if type(rows) is int else 0,
        move_facts=None,
        digest=None,
        summarised=bool(_listed_series(facts)),
    )
    return ToolResult(
        content=[TextContent(type="text", text=digest.text)],
        structured_content={
            "version": dict(facts),
            "frame_ref": pair,
            "role_keys": list(role_keys),
            "stat_var_count": stat_var_count,
            "entity_labels": {},
        },
        is_error=False,
        meta={
            **(moves or {}),
            FRAME_REF_META_KEY: pair,
            DIGEST_LIST_LINES_META_KEY: [list(span) for span in digest.list_lines],
        },
    )


async def read_typed_version(
    *, dataset_id: str, content_version: str, deadline: CallDeadline
) -> ToolResult:
    """The stored version `content_version` of `dataset_id`, read through route 10 with
    the places' types (`with_place_types`) and registered, as the result
    `read_version_types` returns: structured content holding the registered frame's
    pair as `frame_ref`; or its refusal."""
    try:
        _, ref, _, _ = await _read_frame(
            get_client(),
            dataset_id,
            settings=current_settings(),
            writer=current_writer(),
            deadline=deadline,
            place_types=True,
            content_version=content_version,
        )
    except Refused as refused:
        return to_tool_result(refused.refusal)
    except UpstreamError as exc:
        return to_tool_result(refusal_for_v2_error(exc, tool="get_data"))
    pair = ref.model_dump(mode="json")
    return ToolResult(
        content=[TextContent(type="text", text=f"Read {dataset_id} {content_version} with types.")],
        structured_content={"frame_ref": pair},
        is_error=False,
        meta={FRAME_REF_META_KEY: pair},
    )


def frame_moves_meta(
    frame_ref: FrameRef,
    *,
    rows: int,
    move_facts: MoveFacts | None,
    digest: str | None,
    summarised: bool = False,
) -> dict[str, Any] | None:
    """The `_meta` entry naming the moves of the registered frame held under `frame_ref`
    (`common.moves.rules.moves_meta`), which the combined server renders as the digest's
    `Next:` line, with `digest`, the label-free digest Jev reads, or `None` when Jev
    reads the result's text. The moves come from the frame's `rows` and `move_facts`,
    the move facts dfo-apis states over it, `None` when it states none, which leaves the
    moves the rows allow. `summarised` says the digest lists every series' figures
    (`FrameFacts.summarised`).

    The moves are advice on a call that already succeeded, so a fault while building
    them gives no entry and one `NEXT_LINE_FAILED` warning, and the call answers as it
    would without one."""
    try:
        return moves_meta(
            FrameFacts(
                frame_ref=frame_ref, rows=rows, move_facts=move_facts, summarised=summarised
            ),
            digest=digest,
        )
    except Exception as exc:
        logger.warning(
            NEXT_LINE_FAILED,
            extra={
                JSON_FIELDS: {
                    "spec_id": frame_ref.spec_id,
                    "content_version": frame_ref.content_version,
                    "error": type(exc).__name__,
                }
            },
            exc_info=exc,
        )
        return None


async def request_in_background(
    *, client: UpstreamClient, dataset_id: str, deadline: CallDeadline
) -> ToolResult:
    """A background call's answer: the version request for `dataset_id` sent with
    `Prefer: wait=0`, so dfo-apis starts building a version it does not store and
    answers at once. Outcome `"minted"` when it stores the latest version (200 or 201),
    `"queued"` when a job builds it (202), a refusal otherwise. dfo-apis runs the job
    whether or not anyone waits on it, and answers a later request for the same dataset
    from that job or the version it built. Reads no file and registers no frame."""
    try:
        try:
            response = await _post_version_request(client, dataset_id, wait_s=0, deadline=deadline)
        except UpstreamError as exc:
            _refuse_not_held(exc, dataset_id=dataset_id)
            raise
    except Refused as refused:
        return to_tool_result(refused.refusal)
    except UpstreamError as exc:
        return to_tool_result(refusal_for_v2_error(exc, tool="get_data"))
    return background_result(
        spec_id=dataset_id, outcome="queued" if response.status_code == 202 else "minted"
    )


@dataclass(frozen=True, kw_only=True)
class RootRead:
    """A recorded root's current frame, which `read_recorded_root` registered in the
    materialisation store: `frame` is the pair the store holds it under, and `dataset`
    the version pair dfo-apis names it by."""

    frame: FrameRef
    dataset: FrameRef


def recorded_asks(record: MintRecord) -> list[str]:
    """What `record` asks of its dataset beyond its stored version: a `scope`, a sum
    (`stat_vars`, from an `options.groupby`), a cut of party totals
    (`without_party_totals`, the recorded option), and `columns` for recorded columns
    other than the places' types. Empty for a root the latest
    stored version, read with the places' types where it records them, stands for."""
    asks: list[str] = []
    if record.scope:
        asks.append("scope")
    if record.options.get("groupby") is not None:
        asks.append("stat_vars")
    if record.options.get("without_party_totals"):
        asks.append("without_party_totals")
    columns = record.options.get("columns") or ()
    if not all(_is_type_column(str(name)) for name in columns):
        asks.append("columns")
    return asks


# The column tokens and suffixes of the places' types and party cells a version's CSV
# file holds (`with_place_types`).
_TYPE_TOKENS = frozenset({"type", *KIND_COLUMNS})
_TYPE_SUFFIXES = ("_type", "_party_kind", "_party_class", "_party_whole")


def _is_type_column(name: str) -> bool:
    return name in _TYPE_TOKENS or name.endswith(_TYPE_SUFFIXES)


async def read_recorded_root(
    record: MintRecord, *, deadline: CallDeadline
) -> RootRead | VersionPending | ToolResult:
    """Read the latest stored version of the dataset `record` names and register its
    frame, with the places' types when `record` lists type columns, for a refresh or a
    rolling replay of a card drawn from it.

    A record that asks for more than the stored version (`recorded_asks`) refuses
    `derived_dataset_unavailable` before any request. The version request waits as a
    `get_data` call's does, and a job that has not ended by then answers
    `VersionPending` without waiting further: the same read sent again later answers
    from that job. A dataset dfo-apis has moved on answers under the dataset it names,
    and the caller decides what a `RootRead.dataset` other than the record's means.
    """
    if asks := recorded_asks(record):
        return to_tool_result(ToolRefusal.derived_dataset_unavailable(asks=asks))
    dataset_id = record.dataset.spec_id
    try:
        facts, ref, _, _ = await _read_frame(
            get_client(),
            dataset_id,
            settings=current_settings(),
            writer=current_writer(),
            deadline=deadline,
            place_types=bool(record.options.get("columns") or record.options.get("enrichment")),
            follow_job=False,
        )
    except _Pending as pending:
        return pending.pending
    except Refused as refused:
        return to_tool_result(refused.refusal)
    except UpstreamError as exc:
        return to_tool_result(refusal_for_v2_error(exc, tool="get_data"))
    return RootRead(
        frame=ref,
        dataset=FrameRef(spec_id=str(facts["dataset"]["id"]), content_version=str(facts["id"])),
    )
