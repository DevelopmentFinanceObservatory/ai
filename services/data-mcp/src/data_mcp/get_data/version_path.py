"""`get_data` on a stored dataset through dfo-apis' `/v2` version routes.

A stored version is read in two API calls: the version request (route 8), whose facts have
everything the digest names, and the rows route (route 11). The request never asks for a `format=`
redirect, which answers without the facts.

No read writes a mint record: the frame's trace names the version and marks it a `/v2` version,
which no version 1 route serves. A frame with `place_types` is registered as a rendering of the
version, named by its columns and the CSV's digest.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import logging
from collections.abc import Awaitable, Callable, Coroutine, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import httpx2
import pyarrow as pa
import pyarrow.csv as pa_csv
from common.apis import versions
from common.apis.derive import BuildTimedOut, derivation_of
from common.apis.held_back import held_back_runs_of, within_read
from common.apis.parsers import dataset_ref_id
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import DIGEST_LIST_LINES_META_KEY, FRAME_REF_META_KEY
from common.mcp.refusal import shape_mismatch_detail
from common.mcp.warning_audience import for_model
from common.mcp.warning_text import model_detail
from common.moves.rules import FrameFacts, moves_meta
from common.reading.held_note import held_fact_line
from common.reading.lists import joined
from common.reading.share_amounts import stated_amounts, stated_unit
from common.reading.version_notes import listed_series, series_lines, version_heading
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
    UNIT_COLUMN,
    Frame,
    FrameError,
    UnitCell,
    array_kernel,
    build_frame_from_arrow,
    frame_sha256,
    mint_content_version,
    unit_cells,
    unit_codes,
)
from fastmcp.tools import ToolResult
from mcp.types import TextContent
from pydantic import ValidationError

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

NEXT_LINE_FAILED = "next_line_failed"

# The codes that say dfo-apis has no such dataset or version when the version request answers them.
# A `not_found` names a job or code the route does not have, so it is not one of them.
NOT_HELD_CODES = frozenset({"dataset_unknown", "version_unknown", "dataset_not_carried_over"})

_AFTER_WRITE_RESERVE_S = 1.0

# `None` for the network. Tests replace it.
storage_transport: httpx2.AsyncBaseTransport | None = None

# The wait between job reads when dfo-apis did not apply `Prefer: wait`. Tests replace it.
sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


class Refused(Exception):  # noqa: N818 -- carries a refusal, not an error of this module
    """Ends the version read with `refusal`."""

    def __init__(self, refusal: ToolRefusal) -> None:
        super().__init__(refusal.message)
        self.refusal = refusal


def _refuse_not_held(exc: UpstreamError, *, dataset_id: str) -> None:
    """Return when `exc` states another code, and the caller re-raises. Use it for the version
    request alone: the same code from a job, version or rows route refuses with that code.

    Raises:
        Refused: The version request answered a code in `NOT_HELD_CODES`.
    """
    problem = problem_of(exc)
    if problem is None or problem.code not in NOT_HELD_CODES:
        return
    raise Refused(
        ToolRefusal.definition_not_held(definition_id=dataset_id, trace_id=problem.trace_id)
    ) from exc


def _unusable(detail: str) -> Refused:
    return Refused(ToolRefusal.upstream_response_unusable(detail=detail))


def _refusal_of(unread: versions.VersionUnread) -> ToolRefusal:
    match unread:
        case versions.BuildFailed(problem=problem):
            return refusal_for_v2_problem(problem, tool="get_data")
        case versions.StillBuilding():
            return ToolRefusal.operation_still_processing(
                operation_id=unread.job_id,
                last_status=unread.status,
                last_poll_error=unread.last_error,
                elapsed_s=unread.elapsed_s,
                retry_after_s=unread.retry_after_s,
            )
        case versions.JobLost() | versions.FileUnread() | BuildTimedOut():
            return ToolRefusal.service_unavailable(
                service="the file store" if isinstance(unread, versions.FileUnread) else "dfo-apis",
                detail=unread.detail,
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            )
    return ToolRefusal.upstream_response_unusable(detail=unread.detail)


@contextmanager
def refusing() -> Generator[None]:
    try:
        yield
    except versions.VersionUnread as unread:
        raise Refused(_refusal_of(unread)) from unread


def api_path(location: str, *, what: str) -> str:
    with refusing():
        return versions.api_path(location, what=what)


@dataclass(frozen=True, kw_only=True)
class VersionPending:
    """A version request dfo-apis answered with a job that had not ended. The same request sent
    again answers the same job, or the version once it is built.
    """

    job_id: str
    status: str
    retry_after_s: float


class _Pending(Exception):  # noqa: N818 -- carries a pending job, not an error of this module
    def __init__(self, pending: VersionPending) -> None:
        super().__init__(pending.job_id)
        self.pending = pending


async def _version_answered(
    client: UpstreamClient,
    response: httpx2.Response,
    *,
    deadline: CallDeadline,
    follow_job: bool,
) -> dict[str, Any]:
    """Raises `_Pending` when `follow_job` is false and the request answered a job that had not
    ended.
    """
    with refusing():
        try:
            return await versions.version_answered(
                client,
                response,
                deadline=deadline,
                follow_job=follow_job,
                sleep=sleep,
            )
        except versions.StillBuilding as building:
            if follow_job:
                raise
            raise _Pending(
                VersionPending(
                    job_id=building.job_id,
                    status=building.status,
                    retry_after_s=building.retry_after_s,
                )
            ) from building


async def read_version(
    client: UpstreamClient, dataset: str, cv: str, *, deadline: CallDeadline, exact: bool = False
) -> dict[str, Any]:
    with refusing():
        facts = await versions.read_version(
            client, dataset, cv, deadline=deadline, allow_redirect=not exact
        )
    if exact and (dataset_ref_id(facts.get("dataset")), facts.get("id")) != (dataset, cv):
        raise _unusable("The version response named a different frame.")
    return facts


async def _fetch_file(
    client: UpstreamClient,
    facts: Mapping[str, Any],
    file_format: str,
    *,
    ref: FrameRef,
    deadline: CallDeadline,
    what: str = "Parquet file",
    budget_s: float | None = None,
) -> bytes:
    with refusing():
        data = await versions.fetch_file(
            client,
            versions.file_link(facts, file_format, dataset=ref.spec_id, cv=ref.content_version),
            deadline=deadline,
            what=what,
            budget_s=budget_s,
            storage=storage_transport,
        )
        versions.check_file(data, facts, file_format=file_format)
        return data


def with_place_types(frame: Frame, data: bytes) -> tuple[Frame, tuple[str, ...]]:
    """`frame` with the enrichment columns of its roles from the version's CSV file, and those
    columns' names.

    The CSV has the frame's rows in its order, so cells join by position, once every role cell of
    the CSV equals the frame's. apis writes an empty cell for a place with no type or a party with
    no kind, which becomes `UNTYPED`.

    Raises `Refused` when the CSV does not parse, lacks required type or kind columns for populated
    roles, or its rows do not line up with the frame's.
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


@dataclass(frozen=True, kw_only=True)
class RegisteredFrame:
    """`alone` has the value of each role column whose rows all have the same one."""

    ref: FrameRef
    columns: tuple[str, ...]
    role_keys: tuple[str, ...]
    stat_var_count: int
    units: tuple[UnitCell | None, ...]
    alone: Mapping[str, str]


def _registered(frame: Frame, *, ref: FrameRef) -> RegisteredFrame:
    role_keys, stat_var_count = observed_shape(frame)
    unit = frame.table.column(UNIT_COLUMN)
    return RegisteredFrame(
        ref=ref,
        columns=tuple(frame.columns),
        role_keys=role_keys,
        stat_var_count=stat_var_count,
        units=tuple(unit_cells(unit, unit_codes(unit))),
        alone=_values_alone(frame, role_keys),
    )


def _values_alone(frame: Frame, role_keys: Sequence[str]) -> dict[str, str]:
    values = {key: frame.table.column(key).unique().to_pylist() for key in role_keys}
    return {
        key: held[0] for key, held in values.items() if len(held) == 1 and isinstance(held[0], str)
    }


async def _register(
    client: UpstreamClient,
    *,
    ref: FrameRef,
    facts: Mapping[str, Any],
    settings: Settings,
    writer: str,
    deadline: CallDeadline,
    csv_fetch: asyncio.Task[bytes] | None = None,
) -> RegisteredFrame:
    """Register the version's canonical frame under `ref` and return the frame read. With
    `csv_fetch`, the running fetch of the CSV file, the frame has the places' types and is a
    rendering of `ref`.

    `csv_fetch` is awaited once `register_canonical` returns: outside the store read's timeout, and
    with no row claim kept across the download. `register_rendering` claims the rows again for its
    write.

    Raises:
        Refused: A refusal, or a degrade that leaves no registered frame.
    """

    async def load(budget_s: float, _failure_reason: DegradedReason) -> bytes:
        return await _fetch_file(
            client,
            facts,
            versions.canonical_format(facts),
            ref=ref,
            deadline=deadline,
            budget_s=budget_s,
        )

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
    # A registered outcome read the frame.
    if csv_fetch is None:
        return _registered(read[-1], ref=ref)
    csv_data = await csv_fetch
    frame, columns = with_place_types(read[-1], csv_data)
    if not columns:
        return _registered(read[-1], ref=ref)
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
    return _registered(frame, ref=rendering)


def _trace(
    facts: Mapping[str, Any],
    *,
    ref: FrameRef,
    dataset: FrameRef,
    rows_sha256: str,
    columns: tuple[str, ...] = (),
    artifact_digest: str | None = None,
) -> MaterialisationTrace:
    """A rendering is stored with its `columns` and the digest of the CSV file they came from."""
    return MaterialisationTrace(
        upstream_trace=dict(facts.get("trace") or {}),
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options={"columns": list(columns)} if columns else {},
        artifact_digest=artifact_digest,
        dataset_content_version=dataset.content_version,
        v2_version=True,
        derivation=derivation_of(facts),
        # A `/v2` cv_ hashes the dataset beside the rows, so the frame-grammar cv_ is recorded for
        # the store's content-version check.
        rendered_content_version=mint_content_version(frame_sha256=rows_sha256),
    )


def _registered_or_refused(outcome: MaterialisationOutcome, *, ref: FrameRef) -> None:
    """A degrade that leaves no registered frame raises `service_unavailable`."""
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


def _digest(
    facts: Mapping[str, Any], *, ref: FrameRef, stat_var_count: int, notes: Sequence[str] = ()
) -> GetDataDigest:
    """`notes` are on what the call itself changed."""
    lines = [*(version_heading(facts) or [f"Retrieved dataset {ref.spec_id}."]), *notes]
    coverage = facts.get("coverage")
    coverage = coverage if isinstance(coverage, Mapping) else {}
    if (coverage_text := _coverage_line(coverage)) is not None:
        lines.append(coverage_text)
    coverage_warnings, other_warnings = split_coverage_warnings(for_model(_warnings(facts)))
    budgeted = budgeted_notes(
        coverage=coverage_warnings, caveats=[], summed=[], other=other_warnings
    )
    lines.extend(budgeted.coverage)
    series = _series_lines(facts)
    if series and (unit := _unit_line(facts)) is not None:
        lines.append(unit)
    if series and (amounts := stated_amounts(facts)) is not None and amounts.whole:
        lines.extend(note for note in [amounts.unit_note] if note)
    series_at = len(lines)
    if series:
        lines.append("\n".join(series))
    elif (split := _split_line(facts, stat_var_count=stat_var_count)) is not None:
        lines.append(split)
    if (source := source_line(facts)) is not None:
        lines.append(source)
    lines.extend(_held_lines(coverage))
    if (left_out := _left_out_line(facts)) is not None:
        lines.append(left_out)
    lines.extend(budgeted.other)
    if budgeted.rest is not None:
        lines.append(budgeted.rest)
    return GetDataDigest(
        text=SECTION_BREAK.join(lines), list_lines=series_runs(lines, series_at, series)
    )


def _held_lines(coverage: Mapping[str, Any]) -> list[str]:
    """One line for each run of partial or projected years the version reaches, then the other
    counts of `held_back`, which states every run first and in other words.
    """
    runs = coverage.get("held_back_runs")
    stated = coverage.get("held_back")
    others = (stated if isinstance(stated, list) else [])[len(runs) if runs else 0 :]
    last = coverage.get("to")
    reached = within_read(
        held_back_runs_of(coverage), last_year=last if isinstance(last, int) else None
    )
    lines = [held_fact_line(run) for run in reached]
    if others:
        lines.append(f"Held back from the frame: {joined([str(each) for each in others])}.")
    return lines


def _coverage_line(coverage: Mapping[str, Any]) -> str | None:
    parts = []
    if (places := coverage.get("places")) is not None:
        parts.append(f"{places} {'place' if places == 1 else 'places'}")
    start, end = coverage.get("from"), coverage.get("to")
    if start is not None and end is not None:
        parts.append(f"{start} to {end}" if start != end else str(start))
    if (series := coverage.get("series")) is not None:
        parts.append(f"{series} series")
    if (rows := coverage.get("rows")) is not None:
        parts.append(f"{rows} {'row' if rows == 1 else 'rows'}")
    return "Coverage: " + ", ".join(parts) + "." if parts else None


def _warnings(facts: Mapping[str, Any]) -> list[WarningModel]:
    stated = facts.get("warnings")
    entries = stated if isinstance(stated, list) else []
    return [
        WarningModel(code=entry["code"], severity=str(entry.get("severity")), message=detail)
        for entry in entries
        if isinstance(entry, Mapping)
        and isinstance(entry.get("code"), str)
        and (detail := model_detail(entry)) is not None
    ]


def _series_lines(facts: Mapping[str, Any]) -> list[str]:
    """A lone series has no label, which the sentence states, and starts "First". A change has no
    percentage, since the facts do not say whether the values are differences.
    """
    lines = series_lines(
        facts,
        cap=STATISTICS_SERIES_CAP,
        names_one=False,
        relative=False,
        amounts=stated_amounts(facts),
    )
    return lines if len(lines) > 1 else [line[:1].upper() + line[1:] for line in lines]


def _unit_line(facts: Mapping[str, Any]) -> str | None:
    """`None` when the listed series state several units or none. The lines print a value stored in
    millions as "US$845.5 million", so a reader of a unit that names its scale would apply it again.
    """
    units = {entry.get("unit") for entry, _ in listed_series(facts, cap=STATISTICS_SERIES_CAP)}
    unit = units.pop() if len(units) == 1 else None
    if not isinstance(unit, str):
        return None
    reading = stated_unit(facts.get("unit"))
    if reading is None or reading.scale == 1:
        return f"Values in {unit}."
    return f"The source's unit is {unit}. The values below have that scale applied."


def _split_line(facts: Mapping[str, Any], *, stat_var_count: int) -> str | None:
    """`None` for a version listed series by series or with no series."""
    total = facts.get("series_total")
    if type(total) is not int or not total or listed_series(facts, cap=STATISTICS_SERIES_CAP):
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
    """By label, counted alone past `_LEFT_OUT_TOTALS_CAP`."""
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
    exact: bool = False,
    beside: Callable[[Mapping[str, Any]], Coroutine[Any, Any, None]] | None = None,
) -> tuple[dict[str, Any], RegisteredFrame]:
    """The facts of the latest version, or of `content_version`, and its registered frame.

    The version request and the job read stop at the call's `CallBudget.post_mint_reserve_s`, which
    the version read, the file read, the parse and the store write share. A failure of `beside` is
    raised once the frame is stored.

    Raises:
        Refused: The read refused.
        _Pending: With `follow_job` false, the request answered a job that had not ended.
        UpstreamError: A dfo-apis call failed.
    """
    waits_until = deadline.reserving(current_call_budget().post_mint_reserve_s)
    if content_version is not None:
        facts = await read_version(
            client, dataset_id, content_version, deadline=waits_until, exact=exact
        )
    else:
        try:
            with refusing():
                if background:
                    response = await versions.start_version(
                        client, dataset_id, deadline=waits_until, background=True
                    )
                else:
                    response = await versions.post_version_request(
                        client,
                        dataset_id,
                        wait=versions.wait_s(waits_until),
                        deadline=waits_until,
                    )
        except UpstreamError as exc:
            _refuse_not_held(exc, dataset_id=dataset_id)
            raise
        facts = await _version_answered(
            client, response, deadline=waits_until, follow_job=follow_job
        )
    with_facts = None if beside is None else asyncio.create_task(beside(facts))
    try:
        frame = await _read_facts(
            client,
            facts,
            settings=settings,
            writer=writer,
            deadline=deadline,
            place_types=place_types,
        )
        if with_facts is not None:
            await with_facts
        return facts, frame
    finally:
        if with_facts is not None:
            with_facts.cancel()
            await asyncio.gather(with_facts, return_exceptions=True)


async def _read_facts(
    client: UpstreamClient,
    facts: Mapping[str, Any],
    *,
    settings: Settings,
    writer: str,
    deadline: CallDeadline,
    place_types: bool,
) -> RegisteredFrame:
    try:
        ref = FrameRef.model_validate(
            {"spec_id": dataset_ref_id(facts.get("dataset")), "content_version": facts.get("id")}
        )
    except ValidationError as exc:
        raise _unusable(shape_mismatch_detail("version facts", exc)) from exc
    coverage = facts.get("coverage")
    rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
    if type(rows) is int:
        # Refused before any file is read, so a version past the ceiling stays out of memory. The
        # Parquet footer's count is checked again once the file is read.
        _checked_against_ceiling(rows, settings=settings)
    csv_fetch = None
    if place_types:
        csv_fetch = asyncio.create_task(
            _fetch_file(client, facts, "csv", ref=ref, deadline=deadline, what="CSV file")
        )
    try:
        return await _register(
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


async def read_registered(
    *,
    client: UpstreamClient,
    dataset_id: str,
    settings: Settings,
    writer: str,
    deadline: CallDeadline,
    place_types: bool,
    background: bool,
    beside: Callable[[Mapping[str, Any]], Coroutine[Any, Any, None]] | None = None,
) -> tuple[dict[str, Any], RegisteredFrame]:
    """`beside` runs with the facts while the frame is read. With `background` no request waits:
    dfo-apis starts the build, and the call refuses `operation_still_processing` at once, which
    leaves the next request for the dataset to join that job.

    Raises:
        Refused: The read refused.
        UpstreamError: A dfo-apis call failed.
    """
    try:
        return await _read_frame(
            client,
            dataset_id,
            settings=settings,
            writer=writer,
            deadline=deadline,
            place_types=place_types,
            follow_job=not background,
            background=background,
            beside=beside,
        )
    except _Pending as pending:
        raise Refused(
            ToolRefusal.operation_still_processing(
                operation_id=pending.pending.job_id,
                last_status=pending.pending.status,
                last_poll_error=None,
                elapsed_s=0.0,
                retry_after_s=pending.pending.retry_after_s,
            )
        ) from pending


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
    try:
        facts, frame = await read_registered(
            client=client,
            dataset_id=dataset_id,
            settings=settings,
            writer=writer,
            deadline=deadline,
            place_types=place_types,
            background=background,
        )
    except Refused as refused:
        return to_tool_result(refused.refusal)
    except UpstreamError as exc:
        return to_tool_result(refusal_for_v2_error(exc, tool="get_data"))
    return version_result(facts, frame)


def version_result(
    facts: Mapping[str, Any],
    frame: RegisteredFrame,
    *,
    told: Mapping[str, Any] | None = None,
    notes: Sequence[str] = (),
    breakdown_note: str | None = None,
    entity_labels: Mapping[str, str] | None = None,
    derived: Mapping[str, Any] | None = None,
) -> ToolResult:
    """`told` is what the digest reads, `facts` unless given. `entity_labels`, `derived` and
    `breakdown_note` are in the structured content for a reader that shows no digest. `derived`
    is what a calculation was made from, and `breakdown_note` why a breakdown has one group.
    """
    pair = frame.ref.model_dump(mode="json")
    digest = _digest(
        facts if told is None else told,
        ref=frame.ref,
        stat_var_count=frame.stat_var_count,
        notes=notes if breakdown_note is None else [*notes, breakdown_note],
    )
    coverage = facts.get("coverage")
    rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
    moves = frame_moves_meta(frame.ref, rows=rows if type(rows) is int else 0)
    return ToolResult(
        content=[TextContent(type="text", text=digest.text)],
        structured_content={
            "version": dict(facts),
            "frame_ref": pair,
            "role_keys": list(frame.role_keys),
            "stat_var_count": frame.stat_var_count,
            "entity_labels": dict(entity_labels or {}),
            **({"derived": dict(derived)} if derived is not None else {}),
            **({"breakdown_note": breakdown_note} if breakdown_note is not None else {}),
        },
        is_error=False,
        meta={
            **(moves or {}),
            FRAME_REF_META_KEY: pair,
            DIGEST_LIST_LINES_META_KEY: [list(span) for span in digest.list_lines],
        },
    )


async def read_typed_version(
    *,
    dataset_id: str,
    content_version: str,
    deadline: CallDeadline,
    exact: bool = False,
    place_types: bool = True,
) -> ToolResult:
    """The stored version, registered, as the result `read_version_types` returns. `exact` refuses a
    version-route redirect before registration.
    """
    try:
        _, frame = await _read_frame(
            get_client(),
            dataset_id,
            settings=current_settings(),
            writer=current_writer(),
            deadline=deadline,
            place_types=place_types,
            content_version=content_version,
            exact=exact,
        )
    except Refused as refused:
        return to_tool_result(refused.refusal)
    except UpstreamError as exc:
        return to_tool_result(refusal_for_v2_error(exc, tool="get_data"))
    pair = frame.ref.model_dump(mode="json")
    return ToolResult(
        content=[
            TextContent(
                type="text",
                text=f"Read {dataset_id} {content_version}{' with types' if place_types else ''}.",
            )
        ],
        structured_content={"frame_ref": pair},
        is_error=False,
        meta={FRAME_REF_META_KEY: pair},
    )


def frame_moves_meta(frame_ref: FrameRef, *, rows: int) -> dict[str, Any] | None:
    """The moves are advice on a call that already succeeded, so a fault while building them gives
    no entry and one `NEXT_LINE_FAILED` warning.
    """
    try:
        return moves_meta(FrameFacts(frame_ref=frame_ref, rows=rows))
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
    """Start the build of `dataset_id` without waiting for it: `"minted"` when dfo-apis stores the
    latest version (200 or 201), `"queued"` when a job builds it (202). dfo-apis runs the job
    whether or not anyone waits. Registers no frame.
    """
    try:
        try:
            with refusing():
                response = await versions.start_version(client, dataset_id, deadline=deadline)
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
