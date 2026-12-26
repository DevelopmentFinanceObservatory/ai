"""The rows of a frame a chart is placed from, read once under a claim on the
process's row budget, and the facts a chart's placement takes from them.

`frame_work` and `read_frame` run a pass over one frame's rows: a stored frame
from the frame store, a derived (`ops_`) frame from the file dfo-apis'
analysis runner stored (`harness.cards.frames.derived`). Each read runs inside a
`frame.read` span stating the frame's kind, the rows read and how the read
ended (`_read_span`). Inside `frame_reads_once` a derived file is asked of
dfo-apis once and a frame that fails for good is not read again.

`placement_facts` reads a frame once and gives what a chart's placement needs
of its rows (`PlacementFacts`): the select that names every series, the cut to
the largest members of the one dimension that multiplies, and the latest
period every series of each select the chart may write holds. Studio's
`make_charts` places each chart through it (`harness.tools.charts`).

A cut of a typed role (a provider, recipient or place column) ranks by the kind or
type cells of the charted frame's own rows. A dataset frame fetched without them has
its own retrieval minted again with them (`member_kinds`); Studio and `/mcp` both
read kinds through it, so a cut compares the same members on either surface. A
derived frame carries the cells its roots were read with, which dfo-apis' analysis
engine keeps through each verb, and has none read for it.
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
from analysis_mcp.runner.derived import DerivedUnread
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_verdict import Verdict, frame_verdict
from common.materialisation.store import PERMANENT_STORE_ERRORS, FrameExpired
from common.materialisation.stores.holder import get_store as get_frame_store
from common.service.row_budget import RowBudgetExhausted, RowClaim, row_budget
from common.telemetry.tracing import work_span
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, kind_column, type_column
from dfo_frame_grammar import FrameError, array_kernel
from dfo_frame_grammar.grammar import UNIT_COLUMN, VALUE_COLUMN
from dfo_frame_grammar.rolling import RollingError
from presentation_mcp.assembler.contract import ChartLimits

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
from harness.cards.frames.arguments import frame_arguments
from harness.cards.frames.derived import (
    DerivedFile,
    Direction,
    PlanRanking,
    derived_file,
    derived_ranking,
)

logger = logging.getLogger(__name__)

# The name of the span each frame read runs inside (`_read_span`).
FRAME_READ_SPAN = "frame.read"


@dataclass(frozen=True, kw_only=True)
class FrameRows:
    """A frame's rows, read column by column, whether its values are rank positions, and
    the one ranking of the plan behind a derived frame, None for none."""

    frame: FrameColumns
    rank_positions: bool
    ranking: PlanRanking | None = None


# Why a frame's rows were not read: its pair failed for good earlier inside
# `frame_reads_once` (`skipped`), the store holds no frame under it
# (`not_held`), the stored frame states no row count (`uncounted`), the row
# budget had no room for it (`no_budget`), its columns do not decode
# (`undecoded`), or the store or dfo-apis failed to serve it (`failed`).
type UnreadReason = Literal["skipped", "not_held", "uncounted", "no_budget", "undecoded", "failed"]


@dataclass(frozen=True, kw_only=True)
class FrameUnread:
    """A frame whose rows were not read, why, and whether reading it again may pass
    (`passes`): a row budget with no room, or a failure that would not fail again
    (`_fails_again`)."""

    reason: UnreadReason
    passes: bool = False


@dataclass(frozen=True, kw_only=True)
class _Readable:
    """A frame found and not yet decoded: its row count, which a claim covers
    before `load` decodes it, and `load`, which gives its columns and whether
    its values are rank positions. `ranking` is the one ranking of the plan behind a
    derived frame, None for none."""

    num_rows: int
    load: Callable[[], Awaitable[tuple[FrameColumns, bool]]]
    ranking: PlanRanking | None = None


# The frame pairs one `frame_reads_once` block cannot read: a stored frame that
# would fail again (`_fails_again`), a derived frame dfo-apis did not serve, or
# a frame whose columns do not decode, or no set outside a block. Every other
# pass claims its frame's rows, reads and decodes the frame, runs and gives the
# rows back, as a read outside a block does.
_unread: ContextVar[set[tuple[str, str]] | None] = ContextVar("unread", default=None)

# The derived files one `frame_reads_once` block has read from dfo-apis, by
# frame pair, or no mapping outside a block, so each pass decodes a derived
# frame's file without asking dfo-apis again. The compressed Parquet bytes sit
# outside the row budget, which counts decoded rows: a 250,000-row file is
# about 3 MB.
_derived_files: ContextVar[dict[tuple[str, str], DerivedFile] | None] = ContextVar(
    "derived_files", default=None
)

# The rankings one `frame_reads_once` block has read from derived frames' manifests
# (`frame_ranking`), by frame pair, a read that would fail again included, or no mapping
# outside a block.
_rankings: ContextVar[dict[tuple[str, str], PlanRanking | FrameUnread | None] | None] = ContextVar(
    "rankings", default=None
)

# The failures of decoding a frame's columns: the same file fails the same way
# again. Running out of memory does not, so `pa.ArrowMemoryError` is left out.
_UNDECODABLE = (FrameError, pa.ArrowException, KeyError)


class _Undecoded(Exception):  # noqa: N818 -- named for the outcome, as `DerivedUnread` is
    """A frame read whole whose columns do not decode (`_UNDECODABLE`)."""


# The derived frame pairs whose read failed once for a cause that may pass (a
# timeout, a transport error, a retryable refusal): the next pass asks dfo-apis
# once more, and a second failure leaves the pair unread for the block.
_derived_retried: ContextVar[set[tuple[str, str]] | None] = ContextVar(
    "derived_retried", default=None
)


@contextmanager
def frame_reads_once() -> Generator[None]:
    """Inside the block, read each derived file and each ranking from dfo-apis once, and
    each frame pair that fails for good once, or for a cause that may pass twice."""
    unread_token = _unread.set(set())
    files_token = _derived_files.set({})
    retried_token = _derived_retried.set(set())
    rankings_token = _rankings.set({})
    try:
        yield
    finally:
        _rankings.reset(rankings_token)
        _derived_retried.reset(retried_token)
        _derived_files.reset(files_token)
        _unread.reset(unread_token)


def _pair(ref: Mapping[str, Any]) -> tuple[str, str]:
    return str(ref["spec_id"]), str(ref["content_version"])


def _fails_again(error: Exception) -> bool:
    """Whether reading the same stored frame pair again meets `error` again: one
    of the store's permanent errors (`PERMANENT_STORE_ERRORS`), an expired
    object (`FrameExpired`), a frame the store's own decode refuses (`FrameError`
    or an Arrow error), or columns that do not decode. Running out of memory
    (`pa.ArrowMemoryError`) may pass."""
    if isinstance(error, pa.ArrowMemoryError):
        return False
    return isinstance(
        error, (*PERMANENT_STORE_ERRORS, FrameExpired, FrameError, pa.ArrowException, _Undecoded)
    )


async def _decoded(decode: Callable[[], FrameColumns]) -> FrameColumns:
    """`decode` in a worker thread, its decode failures raised as `_Undecoded`."""
    try:
        return await asyncio.to_thread(decode)
    except pa.ArrowMemoryError:
        raise
    except _UNDECODABLE as error:
        raise _Undecoded(str(error)) from error


def _keep_failed(ref: Mapping[str, Any], error: Exception) -> None:
    """Keep the pair `ref` names as unread for the block when `error` fails again."""
    unread = _unread.get()
    if unread is not None and _fails_again(error):
        unread.add(_pair(ref))


async def frame_work[T](ref: Mapping[str, Any], work: Callable[[FrameRows], T]) -> T | None:
    """What `work` makes of the rows of the frame `ref` names, or None when they
    cannot be read (`read_frame`)."""
    done = await read_frame(ref, work)
    return None if isinstance(done, FrameUnread) else done


async def read_frame[T](ref: Mapping[str, Any], work: Callable[[FrameRows], T]) -> T | FrameUnread:
    """What `work` makes of the rows of the frame `ref` names, or why they
    cannot be read. The store holds a frame `get_data` fetched. A derived
    (`ops_`) frame is read from dfo-apis' analysis runner, which stored it
    (`harness.cards.frames.derived`), once inside `frame_reads_once`
    (`_derived_files`). dfo-apis is the authority for a derived frame, so the
    store is not read for one: a bucket copy that dfo-apis revoked or never
    published charts no rows, and a card on such a pair shows its select as
    written. A copy that has expired is served again once a refresh restores it
    from the recipe dfo-apis holds. Each pass claims the frame's rows on the
    process's row budget, decodes them and runs `work` in a worker thread, off
    the event loop, and the rows stay claimed until that thread returns, also
    when the task awaiting it is cancelled first or the process shuts down
    (`RowClaim.hold_through`). Anything `work` raises propagates."""
    derived = _pair(ref)[0].startswith(OP_SPEC_HASH_PREFIX)
    find = _open_derived if derived else _open_stored
    claimed = await _read_span(ref, find, kind="derived" if derived else "stored")
    if isinstance(claimed, FrameUnread):
        return claimed
    claim, rows = claimed
    with claim:
        return await claim.hold_through(asyncio.to_thread(work, rows))


async def _read_span(
    ref: Mapping[str, Any],
    find: Callable[[Mapping[str, Any]], Awaitable[_Readable | FrameUnread]],
    *,
    kind: Literal["stored", "derived"],
) -> tuple[RowClaim, FrameRows] | FrameUnread:
    """`_claimed_read` inside a `FRAME_READ_SPAN` span, which states the
    frame's `kind`, the rows read, how the read ended (`read` or an
    `UnreadReason`) and its seconds; the span's own duration is the read's."""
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
    """The columns of the frame `find` finds for `ref`, decoded under a claim
    on their rows, with the claim, which the caller releases. A pair left
    unread inside `frame_reads_once` is not read again. A read or a decode that
    fails is logged and answers why."""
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
        # A ranking leaves the select as the model wrote it when its frame is
        # unread, and an empty select is refused.
        if isinstance(error, _Undecoded):
            _undecoded(ref)
        else:
            logger.warning("make_charts: could not read %s", ref, exc_info=True)
        _keep_failed(ref, error)
        if isinstance(error, _Undecoded):
            return FrameUnread(reason="undecoded")
        return FrameUnread(reason="failed", passes=not _fails_again(error))
    return claim, FrameRows(frame=frame, rank_positions=rank_positions, ranking=readable.ranking)


async def _open_stored(ref: Mapping[str, Any]) -> _Readable | FrameUnread:
    """The stored frame `ref` names as the store opens it, before any byte of
    it is read, or why the store holds none or it cannot be opened."""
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

    async def load() -> tuple[FrameColumns, bool]:
        frame, trace = await held.read(max_rows=num_rows)
        marker = read_derived_marker(trace)
        columns = await _decoded(functools.partial(FrameColumns, frame))
        return columns, marker is not None and marker.ordinal

    return _Readable(num_rows=num_rows, load=load)


async def _open_derived(ref: Mapping[str, Any]) -> _Readable | FrameUnread:
    """The derived frame `ref` names as dfo-apis serves its file, read once
    inside `frame_reads_once` (`_derived_files`), or why it could not be read.

    dfo-apis alone decides whether the frame exists, as `read_frame` says. A
    read that recurs (`DerivedUnread` not retryable, or a file that does not
    decode) leaves the pair unread for the block; a timeout, a transport error
    or a retryable refusal is asked once more on the next pass, and a second
    failure leaves the pair unread for the block."""
    pair, files = _pair(ref), _derived_files.get()
    derived = None if files is None else files.get(pair)
    if derived is None:
        try:
            derived = await derived_file(FrameRef(spec_id=pair[0], content_version=pair[1]))
        except Exception as error:
            # As an unread stored frame: the select stays as written. A refusal
            # that recurs is kept for the block. A timeout, a transport error or
            # a retryable refusal is asked again once, on the next pass.
            unread, retried = _unread.get(), _derived_retried.get()
            reason: UnreadReason = "failed"
            passes = False
            if isinstance(error, pa.ArrowException) and not isinstance(error, pa.ArrowMemoryError):
                # `derived_file` reads the file's footer: a file that does not
                # parse fails the same way again.
                _undecoded(ref)
                reason, recurs = "undecoded", True
            else:
                logger.warning("make_charts: could not read %s from dfo-apis", ref, exc_info=True)
                if isinstance(error, DerivedUnread) and not error.retryable:
                    recurs = True
                else:
                    recurs = retried is not None and pair in retried
                    passes = True
                    if retried is not None:
                        retried.add(pair)
            if unread is not None and recurs:
                unread.add(pair)
            return FrameUnread(reason=reason, passes=passes)
        if files is not None:
            files[pair] = derived

    async def load() -> tuple[FrameColumns, bool]:
        return await _decoded(lambda: FrameColumns(derived.frame())), derived.rank_positions

    return _Readable(num_rows=derived.num_rows, load=load, ranking=derived.ranking)


def _undecoded(ref: Mapping[str, Any]) -> None:
    """Log a frame file this harness cannot decode, a defect on the side that
    wrote it or on this one. The select stays as written, as for an unread frame."""
    logger.error(
        "make_charts: could not decode the frame %s/%s",
        ref["spec_id"],
        ref["content_version"],
        exc_info=True,
    )


def covering_selects(held: FrameRows, *, selects: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Those of `selects` that bind only dimensions every row of a stored
    frame holds a value on (`frame_covers_every_row`), in their order."""
    return [select for select in selects if frame_covers_every_row(select, held.frame)]


def drawn_period(
    held: FrameRows,
    *,
    select: dict[str, Any],
    view: Mapping[str, Any],
    within: Within | None = None,
) -> str | None:
    """`frame_latest_shared_period` over a stored frame, its series keyed as
    dfo-apis keys them (`series_key`), among the periods inside `within`."""
    columns = series_key(held.frame, select=select, view=view)
    return frame_latest_shared_period(held.frame, select=select, columns=columns, within=within)


def series_values(held: FrameRows, *, select: dict[str, Any]) -> dict[str, float]:
    """The value at each period of the one series of a stored frame `select`
    names, for a card drawing one series. Rows with no value are left out.
    Empty when the rows give no such series: none match, or two valued rows
    match at one period."""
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
    """The unit the valued rows of one series hold, read with its values: the unit
    ref of the one `unit` cell they share, None when they hold no unit, several, or
    a converted or composed unit no ref names."""

    ref: str | None


def series_unit_ref(held: FrameRows, *, select: dict[str, Any]) -> HeldUnit:
    """The `HeldUnit` of the rows of a stored frame `select` names that hold a value,
    the rows `series_values` reads."""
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
    """Why a select's largest members were not picked: a cut of a typed role
    whose cells hold no kind or type for a member they rank, which the frame's
    kind read may settle (`kinds_needed`), or anything else (`not_ranked`)."""

    reason: Literal["kinds_needed", "not_ranked"]


@dataclass(frozen=True)
class Narrowed:
    """A select with its one multiplying dimension listing members in rank
    order, and for a select cut to what its chart draws, the cut, which a card
    draws in the direction of its ranking."""

    select: dict[str, Any]
    cut: TopMembers | None


def _counted_dimension(count: SeriesCount, *, select: Mapping[str, Any]) -> tuple[str, int] | None:
    """The one dimension the rows show multiplying a select's series, with its
    values, when exactly one does and it is not a facet (`is_facet`); None
    otherwise. An enrichment column the select leaves unbound is not among
    them, as the view's rule leaves it out (`cut_dimension_of`): a cut lists
    the members it describes, and the cut's recount judges the rest. Once the
    rows are counted it names the cut dimension in place of the view's, which
    cannot tell a column each member determines, such as its region, from one
    that multiplies the series."""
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
    ranked: RankedMembers | None = None,
    direction: Direction | None = None,
) -> Narrowed | Unranked:
    """`select` cut to the largest members of `dimension`, the smallest for an ascending
    `direction`, or the first of the plan's ranking `ranked` when it ranks that dimension,
    that a `type_` chart draws under `limits` over the `periods` its window draws (`chart_draws`)
    among a stored frame's rows, or why its rows give no cut: `not_ranked` for a
    plan's rank positions, rows that give no ranking and members with no anchor
    period; and for a place or flow party dimension, `kinds_needed` when neither its
    rows' own kind or type cells nor `kinds`, which fills the members the rows hold
    no cell for, give a cell for each member of the rows ranked, after the select and
    `within`. Such a dimension compares only the members one ranking compares, an
    `untyped` member counting as another kind. Any other dimension compares every
    member.

    Rows are ranked by their series key with `dimension` first (`series_key`),
    so a column the members determine, such as their region, and a column the
    view lists no dimension for are left out, and without an enrichment
    column the select leaves unbound. Each facet the select leaves unbound and
    the view finds splitting a series (`unsplit_facets`) is kept, so values in
    two units or by two methods give no ranking. Rows count at the periods
    inside `within`, so the members drawn are the largest of the periods a
    stated window shows. The members drawn are the largest whose series
    (`member_series`) fit the series the chart draws, a member keyed by two
    cells of a column the key keeps counting as two. With `kept`, the window
    a table on a frame keeping a selection in each period counts its rows
    over, they are also the largest whose kept points (`kept_points`) fit the
    table's rows."""
    if held.rank_positions:
        return Unranked("not_ranked")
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
            ranked=ranked if ranked is not None and ranked.column == dimension else None,
            direction=direction,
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
    """`top` with its members, in rank order, as many as resolve to at most
    `draws` series (`member_series`) and, with `kept`, keep at most a table's
    rows of points over that window (`kept_points`). The first member stays
    when none fits, and the chart's count then refuses it."""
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
    """`select` with each one-value list written as its value: apis reads a
    one-value list as its one value, and refuses a second dimension listed
    beside the one a chart lists."""
    return {
        name: value[0] if isinstance(value, list) and distinct_count(value) == 1 else value
        for name, value in select.items()
    }


def narrowed(select: dict[str, Any], *, dimension: str, top: TopMembers) -> Narrowed:
    """`select` with `dimension` listing `top`'s members in rank order, only
    those with a value at its period. Every other one-value list is written as
    its value (`_one_values`). A cut that leaves out no member the rows hold is
    drawn as a list, with no cut to state."""
    members = top.members
    whole = len(top.members) == top.holding and not top.unvalued and not top.other_kinds
    return Narrowed(
        select={**_one_values(select), dimension: members},
        cut=None if whole else top,
    )


@dataclass(frozen=True, kw_only=True)
class PlacementQuery:
    """What a chart's placement asks of its frame's rows.

    `select` is the chart's own select. `candidates`, given for an empty
    select, are the selects that may name every series (`every_series_selects`),
    tried in order. `cuts` is False when the chart's period moves with the data
    (`harness.cards.charts.intent._moves`), so no cut lists members. `kinds` holds
    each typed role's member cells from a kind read, for a cut of a role whose rows carry
    none. `periods` asks for the period a card states of each select it may
    write uncut and draws at one period (`drawn_at_one`): the select placed and
    the select of a cut that lists every member (`PlacementFacts.periods`).
    `window` keeps the cut and those periods to the periods a stated window
    draws. `values` asks, beside each such period, for the values of the one
    series a stat card draws (`PlacementFacts.values`). `compare` is the
    chart's named compare, the dimension a cut lists (`cut_dimension_of`), None
    for a select that names none. `follows_plan` asks for the one
    ranking of the plan behind the frame, by which a cut then keeps its members.
    `direction` is the order by value the request states, by which a cut keeps its members,
    None for a request that states none. `limits`, given for a chart whose series are
    counted, asks for the count of each select it may write uncut
    (`PlacementFacts.counts`), and a cut is planned only for a select over
    them; `table_periods` is the periods a table's window draws, by which its
    rows are counted, None for a chart whose rows are not, which sizes a cut
    (`chart_draws`). `kept_window`, given for a table on a frame keeping a
    selection in each period (`selects_per_period`), is the window its rows
    are counted over as the points kept (`kept_points`), empty for the
    frame's whole coverage, which sizes its cut. `recount`, given for a
    window whose periods the view cannot count, is the window the chart
    draws: on a frame of day grain, where a day the calendar lacks counts
    only when the frame holds it, and for a window with one end counted from
    the latest, which dfo-apis anchors at the selected series. Each count
    then states the periods it draws (`SeriesCount.periods`, `window_periods`
    over the frame's periods and the select's anchor, `selection_anchor`),
    which size a table's rows and its cut.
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
    follows_plan: bool = False
    direction: Direction | None = None
    limits: ChartLimits | None = None
    table_periods: int | None = None
    kept_window: dict[str, Any] | None = None
    recount: dict[str, Any] | None = None


@dataclass(frozen=True, kw_only=True)
class PlacementFacts:
    """What one read of a frame gives a chart's placement.

    `select` is the select placed before any cut: the first of the query's
    `candidates` every row holds a value on (`covering_selects`), or the
    query's select when it gives none; None when no candidate covers every
    row, and then nothing else is read. `dimension` is the one dimension that
    multiplies its series, with how many members it counts
    (`cut_dimension_of`). `counts` holds, when the query gives `limits`, the
    series of `select` and of the select of its cut (`count_series`), and a
    table's rows over its window. `cut` is `select` cut to the members of that
    dimension the chart draws (`plan_cut`), planned when a cut may list members
    and the count of `select` passes the limits (`over_limits`), and None
    otherwise; a cut states the period it ranked at. `observed` holds the
    frame's periods when the query asks for a `recount`, and is empty otherwise.
    `periods` holds, for each select the query's `periods` names, the latest
    period every series of it holds (`drawn_period`), and
    `values`, when the query asks, the value of its one series at each period
    (`series_values`), and `units` the unit the valued rows of a stat card's
    select hold (`series_unit_ref`), read with any rows. `ranking` is the one
    ranking of the plan behind the frame when the query's `follows_plan` asks for it, None
    for none.
    """

    select: dict[str, Any] | None
    dimension: tuple[str, int] | None = None
    cut: Narrowed | Unranked | None = None
    periods: Mapping[str, str | None] = field(default_factory=dict)
    values: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    units: Mapping[str, HeldUnit] = field(default_factory=dict)
    counts: Mapping[str, SeriesCount] = field(default_factory=dict)
    observed: frozenset[str] = frozenset()
    ranking: PlanRanking | None = None

    def period_at(self, select: Mapping[str, Any]) -> str | None:
        """The period `periods` holds for `select`, None when it holds none."""
        return self.periods.get(_select_key(select))

    def values_at(self, select: Mapping[str, Any]) -> Mapping[str, float]:
        """The values `values` holds for `select`, empty when it holds none."""
        return self.values.get(_select_key(select), {})

    def unit_at(self, select: Mapping[str, Any]) -> HeldUnit | None:
        """The unit `units` holds for `select`, None when its rows were not read."""
        return self.units.get(_select_key(select))

    def count_at(self, select: Mapping[str, Any]) -> SeriesCount | None:
        """The count `counts` holds for `select`, None when it was not counted."""
        return self.counts.get(_select_key(select))

    @property
    def series(self) -> int | None:
        """The series the placed select resolves to, None when uncounted."""
        count = None if self.select is None else self.count_at(self.select)
        return None if count is None else count.series

    @property
    def rows(self) -> int | None:
        """The rows a table of the placed select draws, None when uncounted."""
        count = None if self.select is None else self.count_at(self.select)
        return None if count is None else count.rows


def drawn_at_one(type_: str, select: Mapping[str, Any]) -> bool:
    """Whether a card of `type_` drawing `select` draws one period: a stat
    card, or a bar chart whose select lists a dimension."""
    return type_ == "stat_card" or (
        type_ == "bar_chart" and any(isinstance(value, list) for value in select.values())
    )


def _select_key(select: Mapping[str, Any]) -> str:
    return json.dumps(select, sort_keys=True)


async def placement_facts(
    ref: Mapping[str, Any], query: PlacementQuery
) -> PlacementFacts | FrameUnread:
    """The `PlacementFacts` of `query` from one read of the frame `ref` names
    (`read_frame`), or why its rows could not be read. With `query.follows_plan`, a chart
    whose series are counted, so that it may be cut, reads the frame the plan's ranking
    gave too (`_plan_order`), and a frame whose ranked members could not be read is unread,
    since a cut of it would keep other members."""
    ranked = None
    if query.follows_plan and query.cuts and query.limits is not None:
        ranked = await _plan_order(ref)
        if isinstance(ranked, FrameUnread):
            return ranked
    return await read_frame(ref, functools.partial(_placement, query=query, ranked=ranked))


async def frame_ranking(ref: Mapping[str, Any]) -> PlanRanking | FrameUnread | None:
    """The one ranking of the plan behind the derived frame `ref`, None for none, or why it
    could not be read: from its manifest, or from its file where `frame_reads_once` holds
    it. No row is read."""
    pair, files, rankings = _pair(ref), _derived_files.get(), _rankings.get()
    if files is not None and pair in files:
        return files[pair].ranking
    if rankings is not None and pair in rankings:
        return rankings[pair]
    try:
        ranking = await derived_ranking(FrameRef(spec_id=pair[0], content_version=pair[1]))
    except Exception as error:
        logger.warning("could not read the ranking of %s from dfo-apis", ref, exc_info=True)
        passes = not isinstance(error, DerivedUnread) or error.retryable
        unread = FrameUnread(reason="failed", passes=passes)
        if rankings is not None and not passes:
            rankings[pair] = unread
        return unread
    if rankings is not None:
        rankings[pair] = ranking
    return ranking


async def _plan_order(ref: Mapping[str, Any]) -> RankedMembers | FrameUnread | None:
    """The members the plan behind the derived frame `ref` ranks, in the order of its one
    ranking (`harness.cards.frames.derived.plan_ranking`), read from the frame that
    ranking gave; None for a plan holding none, or why a frame could not be read."""
    unread = _unread.get()
    if unread is not None and _pair(ref) in unread:
        return FrameUnread(reason="skipped")
    found = await _open_derived(ref)
    if isinstance(found, FrameUnread):
        return found
    if found.ranking is None:
        return None
    return await read_frame(
        found.ranking.ranked_frame.model_dump(), functools.partial(_in_order, ranking=found.ranking)
    )


def _in_order(held: FrameRows, *, ranking: PlanRanking) -> RankedMembers:
    """The members of `held`, the frame `ranking` gave, by value in its direction, a tie
    by name."""
    names = held.frame.texts(ranking.ranked_column)
    sign = 1 if ranking.direction == "ascending" else -1
    places = sorted(
        (sign * value, str(names.cells[code]))
        for code, value in zip(
            names.codes.to_pylist(), held.frame.column(VALUE_COLUMN).to_pylist(), strict=True
        )
        if value is not None and names.cells[code] is not None
    )
    return RankedMembers(
        column=ranking.column,
        direction=ranking.direction,
        members=tuple(dict.fromkeys(member for _, member in places)),
    )


def _counted(
    held: FrameRows,
    *,
    select: dict[str, Any],
    query: PlacementQuery,
    observed: frozenset[str] = frozenset(),
) -> SeriesCount:
    """`count_series` of `select`, with the periods its window draws over the
    frame's `observed` periods when the query asks for a `recount`
    (`_recounted`), and a table's rows: the points it keeps over
    `kept_window` (`kept_points`) on a frame keeping a selection in each
    period, else its series times its periods (`table_periods`, or the
    recount). A window whose ends cannot be read leaves the rows uncounted."""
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
    """The periods the query's `recount` window draws for `select`
    (`window_periods`): over the frame's `observed` periods, an end counted
    from the latest moved from the select's anchor (`selection_anchor`)."""
    window = query.recount or {}
    relative = [isinstance(end, Mapping) for end in window.values()]
    anchor = (
        selection_anchor(held.frame, select=select, view=query.view)
        if any(relative) and not all(relative)
        else None
    )
    return window_periods(window, query.view, observed=observed, anchor=anchor)


def _placed_by(held: FrameRows, ranked: RankedMembers | None) -> RankedMembers | None:
    """`ranked` when the rows hold a member it places, else None."""
    if ranked is None or ranked.column not in held.frame.columns:
        return None
    members = held.frame.texts(ranked.column).cells
    return None if set(members).isdisjoint(ranked.members) else ranked


def _placement(
    held: FrameRows, *, query: PlacementQuery, ranked: RankedMembers | None = None
) -> PlacementFacts:
    ranked = _placed_by(held, ranked)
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
    # Only a stated window keeps the cut and the periods to the periods it draws.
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
                ranked=ranked,
                direction=query.direction,
            )
        if isinstance(cut, Narrowed):
            counts[_select_key(cut.select)] = _counted(
                held, select=cut.select, query=query, observed=observed
            )
    periods: dict[str, str | None] = {}
    values: dict[str, dict[str, float]] = {}
    units: dict[str, HeldUnit] = {}
    if query.periods:
        uncut = [select]
        if isinstance(cut, Narrowed) and cut.cut is None:
            uncut.append(cut.select)
        for one in uncut:
            key = _select_key(one)
            if key not in periods and drawn_at_one(query.type, one):
                periods[key] = drawn_period(held, select=one, view=query.view, within=window)
                if query.values:
                    values[key] = series_values(held, select=one)
    if query.type == "stat_card":
        # A card's change is stated in the unit of the series it binds, whatever its
        # basis, so the unit is read wherever its rows are.
        units[_select_key(select)] = series_unit_ref(held, select=select)
    return PlacementFacts(
        select=select,
        dimension=dimension,
        cut=cut,
        periods=periods,
        values=values,
        units=units,
        counts=counts,
        observed=observed,
        ranking=held.ranking if query.follows_plan else None,
    )


class KindsUnread(Exception):  # noqa: N818 -- named for the state, as `FrameUnread` is
    """A kinds read that failed for now and may give the kinds when repeated: the
    frame's mint record could not be read just now, `get_data` refused the read for
    now or it ran out of time, or the served frame could not be read for the row
    budget or a store failure. `retry_after_s` is the wait a refusal stated, if any."""

    def __init__(self, why: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(why)
        self.retry_after_s = retry_after_s


# A surface's `get_data` call for a kinds read: given the arguments, the store pairs
# of the frames it served, or None when the call was refused for good. It raises
# `KindsUnread` for a refusal to repeat.
type KindRead = Callable[[dict[str, Any]], Awaitable[Sequence[Mapping[str, Any]] | None]]


def role_cells(held: FrameRows) -> dict[str, dict[str, str]]:
    """Each typed role's members' kind or type cells among a frame's rows
    (`member_cells`), the roles it carries no enrichment column for left out."""
    by_role = {role: member_cells(held.frame, role) for role in TYPED_ROLES}
    return {role: cells for role, cells in by_role.items() if cells}


def _kind_read_arguments(record: MintRecord) -> dict[str, Any] | None:
    """The `get_data` arguments that mint the frame `record` describes again with its
    members' kinds: its dataset's spec, the scope and the frame-shaping arguments it
    was minted with (`harness.cards.frames.arguments.frame_arguments` of its options), and
    `place_types`. None for options no `get_data` call sends.

    `get_data` takes no content version, so the read is served the dataset's current
    one; a member the frame holds that the current version lacks then has no kind, and
    its cut is refused `kinds_needed` (`plan_cut`)."""
    shaping = frame_arguments(record.options)
    if shaping is None:
        return None
    arguments: dict[str, Any] = {"spec_id": record.dataset.spec_id}
    if record.scope:
        arguments["scope"] = dict(record.scope)
    return {**arguments, **shaping, "place_types": True}


async def kind_read_arguments(ref: Mapping[str, Any]) -> dict[str, Any] | None:
    """The `get_data` arguments of the kinds read of the frame stored under the pair
    `ref` (`_kind_read_arguments` of its mint record), None for none: a derived
    (`ops_`) frame, which dfo-apis' analysis runner computed from roots it read itself,
    a frame with no record, or one minted with options no call sends.

    Raises:
        KindsUnread: The record could not be read just now (`Verdict.RETRY`).
    """
    spec_id = str(ref.get("spec_id", ""))
    if spec_id.startswith(OP_SPEC_HASH_PREFIX):
        return None
    read = await frame_verdict(spec_id, str(ref.get("content_version")), logger=logger)
    if read.record is not None:
        return _kind_read_arguments(read.record)
    if read.verdict == Verdict.RETRY:
        raise KindsUnread(f"the mint record of {spec_id} could not be read just now")
    return None


def _views_kinds(view: Mapping[str, Any]) -> bool:
    """Whether `view` lists a kind or type column beside each typed role it lists, so a
    cut of any of them ranks by the rows' own cells."""
    names = {str(dim.get("name")) for dim in view.get("dimensions") or [] if isinstance(dim, dict)}
    return all(
        kind_column(role) in names or type_column(role) in names
        for role in names & set(TYPED_ROLES)
    )


def follows_plan(ref: Mapping[str, Any]) -> bool:
    """Whether the frame stored under the pair `ref` can hold a plan's ranking for its
    charts to follow (`harness.cards.charts.facts.ChartFacts.follows_plan`): dfo-apis'
    analysis runner computed it, so its manifest holds the plan."""
    return _derived(ref)


def _derived(ref: Mapping[str, Any]) -> bool:
    """Whether dfo-apis' analysis runner computed the frame stored under the pair `ref`."""
    return str(ref.get("spec_id", "")).startswith(OP_SPEC_HASH_PREFIX)


def kinds_known(ref: Mapping[str, Any], view: Mapping[str, Any]) -> bool | None:
    """`reads_kinds` of the frame stored under the pair `ref`, which `view` describes,
    where it reads no mint record: True when the view lists each typed role's kind or
    type column, False for a derived (`ops_`) frame whose view does not, which reads
    none, and None for a dataset frame, whose answer its record gives."""
    if _views_kinds(view):
        return True
    return False if _derived(ref) else None


async def reads_kinds(ref: Mapping[str, Any], view: Mapping[str, Any]) -> bool:
    """Whether a cut of a typed role of the frame stored under the pair `ref`, which
    `view` describes, can rank by kinds: its view lists the role's kind or type
    column, or a kinds read can be sent (`kind_read_arguments`), or its record could
    not be read just now and a repeat may send one. A derived frame whose view lists
    none reads none. `harness.cards.charts.intent` offers a cut only where this holds
    (`ChartFacts.reads_kinds`)."""
    if (known := kinds_known(ref, view)) is not None:
        return known
    try:
        return await kind_read_arguments(ref) is not None
    except KindsUnread:
        return True


async def member_kinds(
    ref: Mapping[str, Any], read: KindRead, *, arguments: dict[str, Any] | None = None
) -> dict[str, dict[str, str]] | None:
    """Each typed role's members' kind or type cells, for a cut of the dataset frame
    stored under the pair `ref` whose rows carry none: its own retrieval minted again
    with `place_types` through `read` (`kind_read_arguments`), or the `arguments` a
    surface states in place of a record it cannot reach, and the served frame's rows
    read (`role_cells`). Studio and `/mcp` both read kinds through it.

    None when there is no read to send, the call is refused for good, or a served
    frame cannot be read and would not be on a repeat. A member of the frame the read
    gave no kind refuses its cut (`plan_cut`).

    Raises:
        KindsUnread: The read failed for now: its record read (`kind_read_arguments`),
            its `get_data` call (`read`), or a served frame's read that may pass when
            repeated (`FrameUnread.passes`).
    """
    if arguments is None:
        arguments = await kind_read_arguments(ref)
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
