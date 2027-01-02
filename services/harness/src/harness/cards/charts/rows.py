"""The rows of a frame a chart is placed from, read once under a claim on the process's row budget,
and the facts a placement takes from them.

A cut of a typed role (a provider, recipient or place column) ranks by kind or type cells. A dataset
frame fetched without them has its stored version read again with them. A derived frame never has:
dfo-apis' analysis engine keeps its roots' cells through each verb.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import time
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pyarrow as pa
from analysis_mcp.frames.resolution import read_derived_marker
from analysis_mcp.opspec.identity import OP_SPEC_HASH_PREFIX
from common.apis.errors import ApisCallError, LiveApisError
from common.apis.frame_reference import certified_saved_frame, read_saved_frame
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import record_lookup_client
from common.materialisation.records.record_verdict import frame_verdict
from common.materialisation.store import PERMANENT_STORE_ERRORS, FrameExpired
from common.materialisation.stores.holder import StoreUnread, stored_dataset
from common.materialisation.stores.holder import get_store as get_frame_store
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline, current_call_deadline
from common.service.row_budget import RowBudgetExhausted, RowClaim, row_budget
from common.telemetry.tracing import work_span
from data_mcp.get_data.saved_rows import read_saved_rows
from data_mcp.settings import settings as data_settings
from data_mcp.upstream.holder import get_client as data_client
from dfo_analysis_engine.definition.lines import column_word
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, kind_column, type_column
from dfo_frame_grammar import FrameError, array_kernel
from dfo_frame_grammar.grammar import UNIT_COLUMN, VALUE_COLUMN
from dfo_frame_grammar.rolling import RollingError
from presentation_mcp.assembler.contract import ChartLimits
from pydantic import ValidationError

from harness.cards.charts.binding import (
    FrameColumns,
    MembersUnkinded,
    SeriesCount,
    TopMembers,
    Within,
    chart_draws,
    count_series,
    cut_dimension_of,
    distinct_count,
    enriched_member,
    frame_covers_every_row,
    frame_latest_shared_period,
    frame_ranking_rows,
    is_facet,
    kept_points,
    member_cells,
    member_series,
    over_limits,
    period_inside,
    selection_anchor,
    series_key,
    top_members,
    unsplit_facets,
    window_periods,
)
from harness.cards.charts.cuts import RankedMembers
from harness.cards.frames.ranking import Direction, PlanRanking, plan_ranking

logger = logging.getLogger(__name__)

FRAME_READ_SPAN = "frame.read"


@dataclass(frozen=True, kw_only=True)
class FrameRows:
    """`rank_positions` is None when what the values mean is unknown."""

    frame: FrameColumns
    rank_positions: bool | None


# `skipped` is a pair that failed for good earlier inside `frame_reads_once`, and `uncounted` a
# stored frame that states no row count.
type UnreadReason = Literal["skipped", "not_held", "uncounted", "no_budget", "undecoded", "failed"]


@dataclass(frozen=True, kw_only=True)
class FrameUnread:
    """`passes` says whether reading the frame again may pass."""

    reason: UnreadReason
    passes: bool = False
    upstream_code: str | None = None


@dataclass(frozen=True, kw_only=True)
class _Readable:
    """A frame found and not yet decoded. A claim covers `num_rows` before `load` decodes it."""

    num_rows: int
    load: Callable[[], Awaitable[tuple[FrameColumns, bool | None]]]


# The frame pairs one `frame_reads_once` block cannot read, None outside a block.
_unread: ContextVar[set[tuple[str, str]] | None] = ContextVar("unread", default=None)


# The answers of `frame_ranking` in one `frame_reads_once` block, without any a later read could
# mend.
_rankings: ContextVar[dict[tuple[str, str], RankedMembers | None] | None] = ContextVar(
    "rankings", default=None
)

# The same file fails the same way again. Running out of memory does not, so `pa.ArrowMemoryError`
# is left out.
_UNDECODABLE = (FrameError, pa.ArrowException, KeyError)


class _Undecoded(Exception):  # noqa: N818 -- named for the outcome, as `DerivedUnread` is
    """A frame read whole whose columns do not decode."""


# The derived pairs whose read failed once for a cause that may pass. The next pass asks dfo-apis
# once more, and a second failure leaves the pair unread for the block.
_derived_retried: ContextVar[set[tuple[str, str]] | None] = ContextVar(
    "derived_retried", default=None
)


@contextmanager
def frame_reads_once() -> Generator[None]:
    """Inside the block, read each plan's ranking once, and each frame pair that fails for good
    once.
    """
    unread_token = _unread.set(set())
    retried_token = _derived_retried.set(set())
    rankings_token = _rankings.set({})
    try:
        yield
    finally:
        _rankings.reset(rankings_token)
        _derived_retried.reset(retried_token)
        _unread.reset(unread_token)


def _pair(ref: Mapping[str, Any]) -> tuple[str, str]:
    return str(ref["spec_id"]), str(ref["content_version"])


def _fails_again(error: Exception) -> bool:
    """Running out of memory may pass, so the same stored pair can be read again."""
    if isinstance(error, pa.ArrowMemoryError):
        return False
    return isinstance(
        error, (*PERMANENT_STORE_ERRORS, FrameExpired, FrameError, pa.ArrowException, _Undecoded)
    )


async def _decoded(decode: Callable[[], FrameColumns]) -> FrameColumns:
    try:
        return await asyncio.to_thread(decode)
    except pa.ArrowMemoryError:
        raise
    except _UNDECODABLE as error:
        raise _Undecoded(str(error)) from error


def _keep_failed(ref: Mapping[str, Any], error: Exception) -> None:
    unread = _unread.get()
    if unread is not None and _fails_again(error):
        unread.add(_pair(ref))


async def frame_work[T](ref: Mapping[str, Any], work: Callable[[FrameRows], T]) -> T | None:
    done = await read_frame(ref, work)
    return None if isinstance(done, FrameUnread) else done


async def read_frame[T](
    ref: Mapping[str, Any],
    work: Callable[[FrameRows], T],
    *,
    required_columns: Sequence[str] = (),
) -> T | FrameUnread:
    """Run `work` on the frame's rows, off the event loop, while they count against the row budget,
    which covers work that outlasts its caller.
    """
    pair = _pair(ref)
    canonical = certified_saved_frame(*pair)
    derived = pair[0].startswith(OP_SPEC_HASH_PREFIX)
    if canonical is not None:
        claimed = await _read_certified(canonical, required_columns=required_columns)
    elif derived:
        claimed = await _read_archived_rows(pair, required_columns=required_columns)
    else:
        claimed = await _read_span(ref, _open_stored, kind="stored")
        if isinstance(claimed, FrameUnread) and claimed.reason == "not_held":
            record = await frame_verdict(*pair, logger=logger)
            if record.needs_saved_reference:
                claimed = await _read_archived_rows(pair, required_columns=required_columns)
    if isinstance(claimed, FrameUnread):
        return claimed
    claim, rows = claimed
    with claim:
        return await claim.hold_through(asyncio.to_thread(work, rows))


async def _read_archived_rows(
    pair: tuple[str, str], *, required_columns: Sequence[str]
) -> tuple[RowClaim, FrameRows] | FrameUnread:
    try:
        frame = FrameRef(spec_id=pair[0], content_version=pair[1])
        canonical = await read_saved_frame(data_client(), frame)
    except ValidationError:
        return FrameUnread(reason="not_held")
    except ApisCallError as exc:
        reason = "not_held" if exc.code == "version_unknown" else "failed"
        return FrameUnread(reason=reason, passes=exc.retryable, upstream_code=exc.code)
    return await _read_certified(canonical, required_columns=required_columns)


async def _read_certified(
    canonical: FrameRef, *, required_columns: Sequence[str]
) -> tuple[RowClaim, FrameRows] | FrameUnread:
    open_certified = functools.partial(_open_stored, certified=True)
    held = await _read_span(canonical.model_dump(), open_certified, kind="stored")
    if isinstance(held, FrameUnread):
        if held.reason != "not_held":
            return held
    else:
        claim, rows = held
        if set(required_columns) <= set(rows.frame.columns):
            return held
        claim.release()

    served = await _fetch_certified(canonical)
    if isinstance(served, FrameUnread):
        return served
    read = await _read_span(served.model_dump(), open_certified, kind="stored")
    if not isinstance(read, FrameUnread) and not set(required_columns) <= set(
        read[1].frame.columns
    ):
        read[0].release()
        return FrameUnread(reason="undecoded")
    return read


async def _fetch_certified(canonical: FrameRef) -> FrameRef | FrameUnread:
    fetched = await read_saved_rows(
        canonical,
        deadline=current_call_deadline()
        or CallDeadline.after(data_settings().artifact_fetch_budget_s),
    )
    if fetched.is_error:
        refusal = (fetched.meta or {}).get(REFUSAL_META_KEY) or fetched.structured_content or {}
        return FrameUnread(
            reason="failed",
            passes=refusal.get("retry_mode") == RetryMode.RETRY_AFTER_DELAY,
            upstream_code=refusal.get("upstream_code") or refusal.get("code"),
        )
    try:
        served = FrameRef.model_validate((fetched.structured_content or {}).get("frame_ref"))
    except ValidationError:
        return FrameUnread(reason="undecoded")
    return served if served.spec_id == canonical.spec_id else FrameUnread(reason="not_held")


async def _read_span(
    ref: Mapping[str, Any],
    find: Callable[[Mapping[str, Any]], Awaitable[_Readable | FrameUnread]],
    *,
    kind: Literal["stored", "derived"],
) -> tuple[RowClaim, FrameRows] | FrameUnread:
    with work_span(FRAME_READ_SPAN, {"dfo.frame.kind": kind}) as note:
        started = time.perf_counter()
        claimed = await _claimed_read(ref, find)
        read = not isinstance(claimed, FrameUnread)
        note(
            {
                "dfo.frame.rows": claimed[1].frame.num_rows if read else 0,
                "dfo.frame.outcome": "read" if read else claimed.reason,
                "dfo.frame.read_s": round(time.perf_counter() - started, 3),
            }
        )
    return claimed


async def _claimed_read(
    ref: Mapping[str, Any],
    find: Callable[[Mapping[str, Any]], Awaitable[_Readable | FrameUnread]],
) -> tuple[RowClaim, FrameRows] | FrameUnread:
    """The columns of the frame, decoded under a claim on their rows, which the caller releases."""
    unread = _unread.get()
    if unread is not None and _pair(ref) in unread:
        return FrameUnread(reason="skipped")
    readable = await find(ref)
    if isinstance(readable, FrameUnread):
        return readable
    try:
        claim = row_budget().claim(readable.num_rows)
    except RowBudgetExhausted as error:
        logger.warning("make_charts: no row budget left for %s", ref, exc_info=True)
        # A frame larger than the whole budget fails on every repeat.
        return FrameUnread(reason="no_budget", passes=error.requested <= error.max_rows)
    try:
        frame, rank_positions = await claim.hold_through(readable.load())
    except BaseException as error:
        claim.release()
        if not isinstance(error, Exception):
            raise
        if isinstance(error, _Undecoded):
            _undecoded(ref)
        else:
            logger.warning("make_charts: could not read %s", ref, exc_info=True)
        _keep_failed(ref, error)
        if isinstance(error, _Undecoded):
            return FrameUnread(reason="undecoded")
        return FrameUnread(reason="failed", passes=not _fails_again(error))
    return claim, FrameRows(frame=frame, rank_positions=rank_positions)


async def _open_stored(
    ref: Mapping[str, Any], *, certified: bool = False
) -> _Readable | FrameUnread:
    pair = _pair(ref)
    try:
        held = await get_frame_store().open(FrameRef(spec_id=pair[0], content_version=pair[1]))
    except Exception as error:
        logger.warning("make_charts: could not read %s", ref, exc_info=True)
        _keep_failed(ref, error)
        return FrameUnread(reason="failed", passes=not _fails_again(error))
    if held is None:
        logger.warning("make_charts: the store holds no frame under %s", ref)
        return FrameUnread(reason="not_held")
    num_rows = held.num_rows
    if num_rows is None:
        logger.warning("make_charts: the frame under %s states no row count", ref)
        # An insert-only object never gains a row count.
        if (unread := _unread.get()) is not None:
            unread.add(pair)
        return FrameUnread(reason="uncounted")

    async def load() -> tuple[FrameColumns, bool | None]:
        frame, trace = await held.read(max_rows=num_rows)
        marker = read_derived_marker(trace)
        columns = await _decoded(functools.partial(FrameColumns, frame))
        rank_positions = marker.ordinal if marker is not None else (None if certified else False)
        return columns, rank_positions

    return _Readable(num_rows=num_rows, load=load)


def _undecoded(ref: Mapping[str, Any]) -> None:
    """Log a frame file this harness cannot decode, a defect here or on the side that wrote it."""
    logger.error(
        "make_charts: could not decode the frame %s/%s",
        ref["spec_id"],
        ref["content_version"],
        exc_info=True,
    )


def covering_selects(held: FrameRows, *, selects: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Those of `selects` that bind only dimensions every row has a value on."""
    return [select for select in selects if frame_covers_every_row(select, held.frame)]


def drawn_period(
    held: FrameRows,
    *,
    select: dict[str, Any],
    view: Mapping[str, Any],
    within: Within | None = None,
) -> str | None:
    columns = series_key(held.frame, select=select, view=view)
    return frame_latest_shared_period(held.frame, select=select, columns=columns, within=within)


def drawn_span(
    held: FrameRows, *, select: dict[str, Any], within: Within | None = None
) -> tuple[str, str] | None:
    """Periods of one frame share a grain, so text order is period order."""
    valued = array_kernel("is_valid", held.frame.column(VALUE_COLUMN))
    rows = array_kernel("indices_nonzero", array_kernel("and", valued, held.frame.matching(select)))
    periods = held.frame.periods()
    codes = array_kernel("unique", array_kernel("take", periods.codes, rows)).to_pylist()
    labels = [str(periods.cells[code]) for code in codes]
    inside = [label for label in labels if period_inside(label, within)]
    return (min(inside), max(inside)) if inside else None


def series_values(held: FrameRows, *, select: dict[str, Any]) -> dict[str, float]:
    """Empty when two valued rows share a period."""
    positions = array_kernel("indices_nonzero", held.frame.matching(select))
    periods = held.frame.periods()
    labels = array_kernel("take", periods.codes, positions).to_pylist()
    values = array_kernel("take", held.frame.column(VALUE_COLUMN), positions).to_pylist()
    found: dict[str, float] = {}
    for code, value in zip(labels, values, strict=True):
        if value is None:
            continue
        period = str(periods.cells[code])
        if period in found:
            return {}
        found[period] = float(value)
    return found


@dataclass(frozen=True)
class HeldUnit:
    """`ref` is None when the rows have no unit, several, or one no ref names."""

    ref: str | None


def series_unit_ref(held: FrameRows, *, select: dict[str, Any]) -> HeldUnit:
    if UNIT_COLUMN not in held.frame.columns:
        return HeldUnit(None)
    valued = array_kernel("is_valid", held.frame.column(VALUE_COLUMN))
    rows = array_kernel("and", held.frame.matching(select), valued)
    positions = array_kernel("indices_nonzero", rows)
    coded = held.frame.cells(UNIT_COLUMN)
    codes = set(array_kernel("take", coded.codes, positions).to_pylist())
    if len(codes) != 1:
        return HeldUnit(None)
    cell = coded.cells[codes.pop()]
    return HeldUnit(cell if isinstance(cell, str) else None)


@dataclass(frozen=True)
class Unranked:
    """Why no members were picked. The frame's kind read may settle `kinds_needed`."""

    reason: Literal["kinds_needed", "not_ranked", "values_unknown"]


@dataclass(frozen=True)
class Narrowed:
    """A select whose multiplying dimension lists members in rank order, and the cut, if it is one."""

    select: dict[str, Any]
    cut: TopMembers | None


def _counted_dimension(count: SeriesCount, *, select: Mapping[str, Any]) -> tuple[str, int] | None:
    """Replaces the view's answer, which cannot tell a column each member determines, such as its
    region, from one that multiplies the series. None for several or a facet.
    """
    multiplying = {
        name: values
        for name, values in count.multiplying.items()
        if name in select or enriched_member(name) is None
    }
    if len(multiplying) != 1:
        return None
    name, values = next(iter(multiplying.items()))
    return None if is_facet(name) else (name, values)


def plan_cut(
    held: FrameRows,
    *,
    type_: str,
    select: dict[str, Any],
    dimension: str,
    view: dict[str, Any],
    kinds: Mapping[str, str] | None,
    limits: ChartLimits,
    periods: int | None,
    within: Within | None = None,
    kept: Mapping[str, Any] | None = None,
    direction: Direction | None = None,
    ranked: RankedMembers | None = None,
) -> Narrowed | Unranked:
    """`select` cut to the members of `dimension` that rank first and fit the chart's limits, or why
    its rows give no cut.

    A place or flow party dimension compares only the members one ranking compares, so a member with
    no kind or type cell, here or in `kinds`, gives `kinds_needed`. A facet that splits a series
    unbound is kept in the key, so values in two units or by two methods give no ranking.

    Members are counted by their series, as one keyed by two cells counts as two, and with `kept` by
    the points a table keeps over that window.
    """
    if held.rank_positions is not False:
        return Unranked("values_unknown" if held.rank_positions is None else "not_ranked")
    cells: Mapping[str, str] | None = None
    if dimension in TYPED_ROLES:
        cells = {**(kinds or {}), **member_cells(held.frame, dimension)}
        if not cells:
            return Unranked("kinds_needed")
    frame = held.frame
    unsplit = unsplit_facets(view)
    key = series_key(frame, select=select, view=view, first=dimension)
    columns = list(
        dict.fromkeys(
            [
                dimension,
                *(name for name in key if name in select or enriched_member(name) is None),
                *(name for name in select if name in frame.columns),
                *(name for name in frame.columns if is_facet(name) and name not in unsplit),
            ]
        )
    )
    rows = frame_ranking_rows(held.frame, select=select, dimension=dimension, columns=columns)
    draws = chart_draws(type_=type_, periods=periods, limits=limits)
    if within is not None:
        rows = [row for row in rows if period_inside(str(row["time_period"]), within)]
    try:
        top = top_members(
            rows=rows,
            select=held.frame.bound(select),
            dimension=dimension,
            limit=draws,
            cells=cells,
            direction=direction,
            ranked=ranked
            if ranked is not None and ranked.column == column_word(dimension)
            else None,
        )
    except RollingError:
        return Unranked("not_ranked")
    except MembersUnkinded:
        return Unranked("kinds_needed")
    if top is None or not top.members:
        return Unranked("not_ranked")
    top = _fitting(
        held,
        top,
        select=select,
        dimension=dimension,
        view=view,
        draws=draws,
        kept=kept,
        limits=limits,
    )
    return narrowed(select, dimension=dimension, top=top)


def _fitting(
    held: FrameRows,
    top: TopMembers,
    *,
    select: dict[str, Any],
    dimension: str,
    view: dict[str, Any],
    draws: int,
    kept: Mapping[str, Any] | None,
    limits: ChartLimits,
) -> TopMembers:
    """The first stays when none fits, and the chart's count then refuses it."""
    series = member_series(held.frame, select=select, view=view, by=dimension)
    points = (
        None
        if kept is None
        else kept_points(held.frame, select=select, view=view, window=kept, by=dimension)
    )
    members, drawn, rows = [], 0, 0
    for member in top.members:
        drawn += series.get(member, 0)
        rows += 0 if points is None else points.get(member, 0)
        if drawn > draws or rows > limits.table_rows:
            break
        members.append(member)
    return replace(top, members=members or top.members[:1])


def _one_values(select: dict[str, Any]) -> dict[str, Any]:
    """apis reads a one-value list as its value, but refuses a second dimension listed beside the
    one a chart lists.
    """
    return {
        name: value[0] if isinstance(value, list) and distinct_count(value) == 1 else value
        for name, value in select.items()
    }


def narrowed(select: dict[str, Any], *, dimension: str, top: TopMembers) -> Narrowed:
    """A cut that leaves out no member is drawn as a list, with no cut to state."""
    members = top.members
    whole = len(top.members) == top.holding and not top.unvalued and not top.other_kinds
    return Narrowed(
        select={**_one_values(select), dimension: members},
        cut=None if whole else top,
    )


@dataclass(frozen=True, kw_only=True)
class PlacementQuery:
    """What a chart's placement asks of its frame's rows.

    `candidates` are for an empty select, tried in order. `cuts` is False when the chart's period
    moves with the data. `limits` is None for a chart whose series are not counted, and
    `table_periods` for one whose rows are not. `kept_window` is for a table on a frame keeping a
    selection in each period, and empty for its whole coverage. `recount` is a window whose periods
    the view cannot count. `title_only` says the card is drawn without the rows where they are not
    read.
    """

    type: str
    select: dict[str, Any]
    view: dict[str, Any]
    candidates: tuple[dict[str, Any], ...] | None = None
    cuts: bool = True
    kinds: Mapping[str, Mapping[str, str]] | None = None
    periods: bool = False
    window: Within | None = None
    values: bool = False
    compare: str | None = None
    direction: Direction | None = None
    ranked: RankedMembers | None = None
    limits: ChartLimits | None = None
    table_periods: int | None = None
    kept_window: dict[str, Any] | None = None
    recount: dict[str, Any] | None = None
    title_only: bool = False


@dataclass(frozen=True, kw_only=True)
class PlacementFacts:
    """`select` is the one placed before any cut, None when no candidate covers every row, and then
    nothing else is read. `observed` is empty without a `recount`.
    """

    select: dict[str, Any] | None
    dimension: tuple[str, int] | None = None
    cut: Narrowed | Unranked | None = None
    periods: Mapping[str, str | None] = field(default_factory=dict)
    spans: Mapping[str, tuple[str, str] | None] = field(default_factory=dict)
    values: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    units: Mapping[str, HeldUnit] = field(default_factory=dict)
    counts: Mapping[str, SeriesCount] = field(default_factory=dict)
    observed: frozenset[str] = frozenset()

    def period_at(self, select: Mapping[str, Any]) -> str | None:
        return self.periods.get(_select_key(select))

    def span_at(self, select: Mapping[str, Any]) -> tuple[str, str] | None:
        return self.spans.get(_select_key(select))

    def values_at(self, select: Mapping[str, Any]) -> Mapping[str, float]:
        return self.values.get(_select_key(select), {})

    def unit_at(self, select: Mapping[str, Any]) -> HeldUnit | None:
        return self.units.get(_select_key(select))

    def count_at(self, select: Mapping[str, Any]) -> SeriesCount | None:
        return self.counts.get(_select_key(select))

    @property
    def series(self) -> int | None:
        count = None if self.select is None else self.count_at(self.select)
        return None if count is None else count.series

    @property
    def rows(self) -> int | None:
        count = None if self.select is None else self.count_at(self.select)
        return None if count is None else count.rows


def drawn_at_one(type_: str, select: Mapping[str, Any]) -> bool:
    """Whether the card draws one period: a stat card, or a bar chart whose select lists a
    dimension.
    """
    return type_ == "stat_card" or (
        type_ == "bar_chart" and any(isinstance(value, list) for value in select.values())
    )


def _select_key(select: Mapping[str, Any]) -> str:
    return json.dumps(select, sort_keys=True)


async def placement_facts(
    ref: Mapping[str, Any], query: PlacementQuery
) -> PlacementFacts | FrameUnread:
    """Place the frame's rows, verifying what their values mean when a cut would rank them."""
    placed = await read_frame(ref, functools.partial(_placement, query=query))
    if isinstance(placed, FrameUnread) or placed.cut != Unranked("values_unknown"):
        return placed
    canonical = certified_saved_frame(*_pair(ref))
    if canonical is None:
        return placed
    positions = await _dataset_rank_positions(canonical)
    if positions is None:
        return placed
    if positions:
        return replace(placed, cut=Unranked("not_ranked"))

    def place_figures(held: FrameRows) -> PlacementFacts:
        if held.rank_positions is None:
            held = replace(held, rank_positions=False)
        return _placement(held, query=query)

    return await read_frame(ref, place_figures)


async def frame_ranking(ref: Mapping[str, Any]) -> RankedMembers | FrameUnread | None:
    """How the plan behind the frame ranks its members, None for no one ranking to follow.

    Where the frame has other values than those ranked, the order is read from the version that has
    them. If that read would fail again, the direction alone is left.
    """
    pair, held = _pair(ref), _rankings.get()
    if held is not None and pair in held:
        return held[pair]
    try:
        plan = await plan_ranking(FrameRef(spec_id=pair[0], content_version=pair[1]))
    except ValidationError:
        plan = None
    except ApisCallError as error:
        logger.warning("could not read the ranking of %s", ref, exc_info=True)
        if error.retryable:
            return FrameUnread(reason="failed", passes=True, upstream_code=error.code)
        plan = None
    ranked = None
    if plan is not None:
        ranked = RankedMembers(column=plan.column, direction=plan.direction)
        if plan.ranked_frame is not None:
            order = await _members_ranked(plan.ranked_frame, plan)
            if isinstance(order, FrameUnread) and order.passes:
                return order
            if not isinstance(order, FrameUnread):
                ranked = replace(ranked, members=order)
    if held is not None:
        held[pair] = ranked
    return ranked


async def _members_ranked(
    ranked_frame: FrameRef, plan: PlanRanking
) -> tuple[str, ...] | FrameUnread | None:
    claimed = await _read_certified(ranked_frame, required_columns=())
    if isinstance(claimed, FrameUnread):
        return claimed
    claim, rows = claimed
    with claim:
        return await claim.hold_through(asyncio.to_thread(_in_order, rows, plan=plan))


def _in_order(held: FrameRows, *, plan: PlanRanking) -> tuple[str, ...] | None:
    """By value in the plan's direction, a tie by name. None without the column it ranked."""
    ranked = [name for name in held.frame.columns if column_word(name) == plan.ranked_column]
    if not ranked:
        return None
    names = held.frame.texts(ranked[0])
    sign = 1 if plan.direction == "ascending" else -1
    places = sorted(
        (sign * value, str(names.cells[code]))
        for code, value in zip(
            names.codes.to_pylist(), held.frame.column(VALUE_COLUMN).to_pylist(), strict=True
        )
        if value is not None and names.cells[code] is not None
    )
    return tuple(dict.fromkeys(member for _, member in places))


async def _dataset_rank_positions(canonical: FrameRef) -> bool | None:
    """Read from the immutable definition, without following an alias."""
    client = record_lookup_client()
    if client is None or client.is_closed:
        return None
    try:
        dataset = await client.read_dataset(dataset_id=canonical.spec_id, follow_redirects=False)
    except LiveApisError:
        return None
    stated = dataset.get("as_input")
    values = stated.get("values") if isinstance(stated, Mapping) else None
    if values in ("positions", "position_changes"):
        return True
    if values in ("figures", "shares", "rates", "relative_changes"):
        return False
    return None


def _counted(
    held: FrameRows,
    *,
    select: dict[str, Any],
    query: PlacementQuery,
    observed: frozenset[str] = frozenset(),
) -> SeriesCount:
    """A window whose ends cannot be read leaves the rows uncounted."""
    count = count_series(held.frame, select=select, view=query.view)
    periods = query.table_periods
    if query.recount is not None:
        periods = _recounted(held, select=select, query=query, observed=observed)
        count = replace(count, periods=periods)
    if query.type != "table":
        return count
    if query.kept_window is not None:
        kept = kept_points(held.frame, select=select, view=query.view, window=query.kept_window)
        return count if kept is None else replace(count, rows=sum(kept.values()))
    if periods is None:
        return count
    return replace(count, rows=count.series * periods)


def _recounted(
    held: FrameRows,
    *,
    select: dict[str, Any],
    query: PlacementQuery,
    observed: frozenset[str],
) -> int | None:
    window = query.recount or {}
    relative = [isinstance(end, Mapping) for end in window.values()]
    anchor = (
        selection_anchor(held.frame, select=select, view=query.view)
        if any(relative) and not all(relative)
        else None
    )
    return window_periods(window, query.view, observed=observed, anchor=anchor)


def _placement(held: FrameRows, *, query: PlacementQuery) -> PlacementFacts:
    observed: frozenset[str] = frozenset()
    if query.recount is not None:
        observed = frozenset(str(cell) for cell in held.frame.periods().cells if cell is not None)
    select = query.select
    if query.candidates is not None:
        covering = covering_selects(held, selects=query.candidates)
        if not covering:
            return PlacementFacts(select=None, observed=observed)
        select = covering[0]
    dimension = (
        cut_dimension_of(select=select, view=query.view, compare=query.compare)
        if query.cuts
        else None
    )
    # Only a stated window limits the cut and the periods.
    window = query.window
    counts: dict[str, SeriesCount] = {}
    cut = None
    if query.limits is not None:
        count = counts[_select_key(select)] = _counted(
            held, select=select, query=query, observed=observed
        )
        if query.cuts and query.compare is None:
            dimension = _counted_dimension(count, select=select)
        if dimension is not None and over_limits(query.type, count, query.limits) is not None:
            kinds = None if query.kinds is None else query.kinds.get(dimension[0])
            cut = plan_cut(
                held,
                type_=query.type,
                select=select,
                dimension=dimension[0],
                view=query.view,
                kinds=kinds,
                limits=query.limits,
                periods=count.periods if query.recount is not None else query.table_periods,
                within=window,
                kept=query.kept_window,
                direction=query.direction,
                ranked=query.ranked,
            )
        if isinstance(cut, Narrowed):
            counts[_select_key(cut.select)] = _counted(
                held, select=cut.select, query=query, observed=observed
            )
    periods: dict[str, str | None] = {}
    spans: dict[str, tuple[str, str] | None] = {}
    values: dict[str, dict[str, float]] = {}
    units: dict[str, HeldUnit] = {}
    if query.periods:
        uncut = [select]
        if isinstance(cut, Narrowed) and cut.cut is None:
            uncut.append(cut.select)
        for one in [*uncut, cut.select] if isinstance(cut, Narrowed) else uncut:
            if not drawn_at_one(query.type, one):
                spans[_select_key(one)] = drawn_span(held, select=one, within=window)
        for one in uncut:
            key = _select_key(one)
            if key not in periods and drawn_at_one(query.type, one):
                periods[key] = drawn_period(held, select=one, view=query.view, within=window)
                if query.values:
                    values[key] = series_values(held, select=one)
    if query.type == "stat_card":
        # A card's change is stated in the unit of its series whatever its basis, so the unit is
        # always read.
        units[_select_key(select)] = series_unit_ref(held, select=select)
    return PlacementFacts(
        select=select,
        dimension=dimension,
        cut=cut,
        periods=periods,
        spans=spans,
        values=values,
        units=units,
        counts=counts,
        observed=observed,
    )


class KindsUnread(Exception):  # noqa: N818 -- named for the state, as `FrameUnread` is
    """A failed read that may succeed if repeated, after `retry_after_s` where one was stated."""

    def __init__(self, why: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(why)
        self.retry_after_s = retry_after_s


# Must match `data_mcp.get_data.version_types_tool`.
VERSION_TYPES_TOOL = "read_version_types"


@dataclass(frozen=True, slots=True)
class KindAsk:
    tool: str
    arguments: dict[str, Any]


# The store pairs of the frames served, or None when refused for good. Raises `KindsUnread` for a
# refusal to repeat.
type KindRead = Callable[[KindAsk], Awaitable[Sequence[Mapping[str, Any]] | None]]


def role_cells(held: FrameRows) -> dict[str, dict[str, str]]:
    by_role = {role: member_cells(held.frame, role) for role in TYPED_ROLES}
    return {role: cells for role, cells in by_role.items() if cells}


def kind_read_arguments(ref: Mapping[str, Any]) -> KindAsk | None:
    """The kinds read of a stored frame's version, None for a derived (`ops_`) frame. A version is
    immutable, so the kinds are those of the members the frame has, whatever version is latest.
    """
    spec_id = str(ref.get("spec_id", ""))
    if spec_id.startswith(OP_SPEC_HASH_PREFIX):
        return None
    pair = {"spec_id": spec_id, "content_version": str(ref.get("content_version", ""))}
    return KindAsk(VERSION_TYPES_TOOL, {"frame_ref": pair})


async def _version_kind_read(ref: Mapping[str, Any]) -> KindAsk | None:
    """Read for the version the store's trace names, since a rendering's pair is no version route 10
    serves. Raises `KindsUnread` when the trace could not be read for now.
    """
    arguments = kind_read_arguments(ref)
    if arguments is None:
        return None
    pair = arguments.arguments["frame_ref"]
    version = await stored_dataset(pair["spec_id"], pair["content_version"], logger=logger)
    if isinstance(version, StoreUnread):
        raise KindsUnread(f"the stored frame {pair} could not be read")
    if version is None:
        return arguments
    held = {"spec_id": version.spec_id, "content_version": version.content_version}
    return KindAsk(VERSION_TYPES_TOOL, {"frame_ref": held})


def _views_kinds(view: Mapping[str, Any]) -> bool:
    names = {str(dim.get("name")) for dim in view.get("dimensions") or [] if isinstance(dim, dict)}
    return all(
        kind_column(role) in names or type_column(role) in names
        for role in names & set(TYPED_ROLES)
    )


def kinds_known(ref: Mapping[str, Any], view: Mapping[str, Any]) -> bool | None:
    """`reads_kinds` where the view alone answers it, None for a dataset frame whose view does not."""
    if _views_kinds(view):
        return True
    if str(ref.get("spec_id", "")).startswith(OP_SPEC_HASH_PREFIX):
        return False
    return None


async def reads_kinds(ref: Mapping[str, Any], view: Mapping[str, Any]) -> bool:
    """Whether a cut of a typed role can rank by kinds, from the view's columns or a kinds read."""
    if (known := kinds_known(ref, view)) is not None:
        return known
    return kind_read_arguments(ref) is not None


async def member_kinds(
    ref: Mapping[str, Any], read: KindRead, *, arguments: KindAsk | None = None
) -> dict[str, dict[str, str]] | None:
    """None when there is no read to send, or it failed for good. Raises `KindsUnread` when the
    trace, the call or a served frame's read failed for now.
    """
    if arguments is None:
        arguments = await _version_kind_read(ref)
    if arguments is None:
        return None
    served = await read(arguments)
    if served is None:
        return None
    kinds: dict[str, dict[str, str]] = {}
    for pair in served:
        cells = await read_frame(pair, role_cells)
        if isinstance(cells, FrameUnread):
            if cells.passes:
                raise KindsUnread(f"the served frame {pair} could not be read: {cells.reason}")
            return None
        for role, members in cells.items():
            kinds.setdefault(role, {}).update(members)
    return kinds
