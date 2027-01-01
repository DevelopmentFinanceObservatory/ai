"""What a chart is decided from and gives, and the readers of periods, change bases and units."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from dfo_frame_grammar.grammar import TimeGrain
from dfo_spec_kit.units import Percent, RelativeChange, parse_unit

from harness.cards.charts.binding import (
    TopMembers,
    dimension_count,
    distinct_count,
    frame_span,
    held_period,
)
from harness.cards.charts.cuts import RankedMembers
from harness.cards.charts.rows import FrameUnread, PlacementFacts, PlacementQuery, drawn_at_one
from harness.cards.frames.ranking import Direction

logger = logging.getLogger(__name__)

type ChartType = Literal["line_chart", "bar_chart", "stat_card", "table"]


@dataclass(frozen=True)
class Order:
    """An order by value. `direction` is None for no order, and `period` None for the platform's
    choice. `chosen` is False for an order DFO gives, which does not decide the members a cut
    lists.
    """

    direction: Direction | None
    period: str | None = None
    chosen: bool = field(default=True, compare=False)


# For a caller who asked for no order.
UNORDERED = Order(None)


@dataclass(frozen=True, kw_only=True)
class ChartRequest:
    """A chart as its caller asks for it.

    A request names a compare or a select, not both. Only a dimension `select` leaves unbound is
    cut; a list of more members than the chart draws is refused, unless `lists_every` marks it as
    standing for every value. A repeated value is kept once, since the platform resolves repeats to
    one series and the caps must judge the same count.
    """

    type: ChartType
    select: dict[str, Any] = field(default_factory=dict)
    compare: str | None = None
    show: tuple[str, ...] | None = None
    lists_every: bool = False
    window: dict[str, Any] | None = None
    order: Order | None = None
    change: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.show is not None:
            object.__setattr__(self, "show", tuple(_once(list(self.show))))
        # `select_binding_ok` refuses a select of another shape.
        if isinstance(self.select, Mapping) and any(
            isinstance(value, list) for value in self.select.values()
        ):
            select = {
                name: _once(value) if isinstance(value, list) else value
                for name, value in self.select.items()
            }
            object.__setattr__(self, "select", select)

    @property
    def stated_direction(self) -> Direction | None:
        """The direction the caller chose. An order DFO gave is drawn only where the plan has no
        ranking.
        """
        return self.order.direction if self.order is not None and self.order.chosen else None

    @property
    def unordered(self) -> bool:
        """A cut chart still keeps the members its plan's ranking puts first."""
        return self.order is not None and self.order.chosen and self.order.direction is None

    @property
    def relative(self) -> bool:
        return self.window is not None and any(
            isinstance(end, Mapping) for end in self.window.values()
        )

    @property
    def fixed_window(self) -> tuple[str | None, str | None] | None:
        """None for no window or one counted from the latest."""
        if self.window is None or self.relative:
            return None
        start, end = self.window.get("start"), self.window.get("end")
        return (None if start is None else str(start), None if end is None else str(end))


def _once(values: list[Any]) -> list[Any]:
    """Two values are the same when their JSON is, as `distinct_count` counts."""
    seen: dict[str, Any] = {}
    for value in values:
        seen.setdefault(json.dumps(value, sort_keys=True), value)
    return list(seen.values())


@dataclass(frozen=True, kw_only=True)
class ChartFacts:
    """What is known of a chart's frame without its rows. `rolls` and `reads_kinds` are None when
    only a read `decide` asks for tells them.

    Kinds cannot be read on a frame dfo-apis' analysis runner computed, or where the frame's
    retrieval cannot be minted again. `titles_periods` says the surface writes the card's periods in
    its title.
    """

    rolls: bool | None = None
    reads_kinds: bool | None = True
    follows_plan: bool = False
    titles_periods: bool = False


@dataclass(frozen=True, kw_only=True)
class Placement:
    """What the reads of a chart's frame gave so far. A cut that still lacks kinds once
    `kinds_tried` gives none. `ranking` is None both before its read and where there is none to
    follow; `ranking_read` tells them apart.
    """

    facts: PlacementFacts | None = None
    read: bool = False
    kinds_tried: bool = False
    rolls: bool | None = None
    reads_kinds: bool | None = None
    ranking: RankedMembers | FrameUnread | None = None
    ranking_read: bool = False


@dataclass(frozen=True, kw_only=True)
class Reads:
    query: PlacementQuery
    kinds: bool = False


@dataclass(frozen=True, kw_only=True)
class ReadsRolls:
    """`fallback` is the refusal when the read is withheld or runs out."""

    fallback: ChartRefusal | None = None


@dataclass(frozen=True, kw_only=True)
class ReadsRanking:
    """Asked only of a chart that follows its plan's ranking."""


@dataclass(frozen=True, kw_only=True)
class ReadsKinds:
    """`fallback` is the refusal without the offer to leave out an overlong list."""

    fallback: ChartRefusal


@dataclass(frozen=True, kw_only=True)
class ChartIntent:
    """The card to write. `period` is None when none can be stated or a cut's suffix states it.

    `asked_change` is kept when the change is dropped, so that a revise over unread rows keeps its
    derivation. `unchanged_window` is the window of the same card without its change, which can
    widen `window` to its basis.
    """

    select: dict[str, Any]
    window: dict[str, Any] | None
    order: dict[str, str] | None
    change: dict[str, Any] | None
    period: str | None
    cut: TopMembers | None
    members: Members = "every"
    asked_change: dict[str, Any] | None = None
    change_dropped: ChangeDropped | None = None
    window_dropped: WindowDropped | None = None
    unchanged_window: dict[str, Any] | None = None


type Members = Literal["every", "listed", "cut"]


# `not_positive` is a first value a percent change cannot divide by.
type ChangeDropped = Literal[
    "no_earlier_period", "one_period", "unread", "not_held", "not_positive"
]


# Every row covers one span inside the window, so the card draws that span.
type WindowDropped = Literal["one_span"]


@dataclass(frozen=True, kw_only=True)
class ChartRefusal:
    """A request no card is written for. `cuts_without_show` says the request may be cut without its
    list, though a cut that needs the members' kinds may still give none.
    """

    refusal: dict[str, Any]
    rule: RefusalRule
    cuts_without_show: bool = False


# A later attempt may not meet `placement_transient`, such as memory running short. A repeat in the
# same turn meets `turn_time_spent` again.
type RefusalRule = Literal[
    "placement_fault",
    "placement_transient",
    "turn_time_spent",
    "headline_unshown",
    "compare_unbindable",
    "select_shape",
    "listed_over_cap",
    "moving_over_cap",
    "uncut_over_cap",
    "over_limit",
    "points_over_limit",
    "matches_no_row",
    "no_covering_select",
    "rows_unread",
    "ranking_unread",
    "reads_exhausted",
    "one_span",
]


class _RollsUnread(Exception):  # noqa: N818 -- named for the state, as `FrameUnread` is
    """A rule needed whether the frame rolls before it was read."""

    def __init__(self, fallback: ChartRefusal | None = None) -> None:
        super().__init__("rolls unread")
        self.fallback = fallback


class _KindsUnknown(Exception):  # noqa: N818 -- named for the state, as `_RollsUnread` is
    """A rule needed whether the frame's kinds can be read before it was known."""

    def __init__(self, fallback: ChartRefusal | None = None) -> None:
        super().__init__("kinds readability unread")
        self.fallback = fallback


@dataclass(frozen=True, kw_only=True)
class Known:
    """Reading a value before it is known raises, so no rule acts on an unread one."""

    known_reads_kinds: bool | None
    known_rolls: bool | None
    follows_plan: bool = False
    titles_periods: bool = False

    @property
    def reads_kinds(self) -> bool:
        if self.known_reads_kinds is None:
            raise _KindsUnknown
        return self.known_reads_kinds

    @property
    def rolls(self) -> bool:
        if self.known_rolls is None:
            raise _RollsUnread
        return self.known_rolls


def latest_window(periods: int) -> dict[str, dict[str, Any]]:
    """Relative periods, which the platform resolves each time the card is drawn."""
    return {
        "start": {"anchor": "latest", "offset": 1 - periods},
        "end": {"anchor": "latest", "offset": 0},
    }


def _period_text(label: str) -> str:
    return " to ".join(label.split("/"))


def _latest_text(periods: int, view: Mapping[str, Any]) -> str:
    grain = view.get("period_grain")
    grain = grain if grain in get_args(TimeGrain) else "period"
    return f"latest {grain}" if periods == 1 else f"last {periods} {grain}s"


def _covered_range(view: Mapping[str, Any], *, rolls: bool) -> tuple[str, bool] | None:
    """None for a frame that `rolls`, whose years move on."""
    coverage = [str(label) for label in view.get("coverage") or []]
    if rolls or len(coverage) != 2:
        return None
    first, last = coverage
    return _range_text(first, last), first != last


def _range_text(first: str, last: str) -> str:
    return _period_text(first) if first == last else f"{first} to {last}"


def _stated_text(request: ChartRequest, view: Mapping[str, Any]) -> str | None:
    window = request.window or {}
    if (fixed := request.fixed_window) is not None:
        start, end = fixed
        return None if start is None or end is None else _range_text(start, end)
    start, end = window.get("start"), window.get("end")
    if not (isinstance(start, Mapping) and isinstance(end, Mapping)):
        return None
    if end.get("offset", 0) != 0 or not isinstance(offset := start.get("offset", 0), int):
        return None
    return _latest_text(1 - offset, view) if offset <= 0 else None


def period_unread(request: ChartRequest, view: Mapping[str, Any]) -> str | None:
    """The period a title states where the frame's rows are not read."""
    if request.window is not None:
        return _stated_text(request, view)
    return (_covered_range(view, rolls=bool(view.get("rolling"))) or (None,))[0]


def stated_period(
    request: ChartRequest,
    *,
    view: Mapping[str, Any],
    select: Mapping[str, Any],
    drawn: str | None,
    span: tuple[str, str] | None,
    cut: TopMembers | None,
) -> tuple[str | None, dict[str, Any]]:
    """The period a card with a stated `window` states, and the window it is written with. A card
    drawn at one period states that period, so its title and value agree. A cut one is pinned at
    the cut's period, where its bars were ranked.
    """
    assert request.window is not None
    at_one = drawn_at_one(request.type, select)
    if at_one and not request.relative:
        if cut is not None:
            return None, {"start": cut.period, "end": cut.period}
        return drawn, dict(request.window)
    text = _stated_text(request, view)
    if at_one and text is not None:
        text = _latest_text(1, view)
    if span is not None:
        text = _range_text(*span)
    return text, dict(request.window)


def card_period(
    request: ChartRequest,
    *,
    view: Mapping[str, Any],
    facts: Known,
    select: dict[str, Any],
    cut: TopMembers | None,
    drawn: str | None,
    span: tuple[str, str] | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """The period a card's title states, if any, and the window its intent names.

    A bar chart of several members is pinned at the latest period they all have a value at, since
    without a window it moves when the frame gains a newer period. apis draws a bar chart whose
    select lists no dimension as one bar a period, so it states its range as a line chart does.
    """
    at_one = drawn_at_one(request.type, select)
    if cut is not None and at_one:
        return None, {"start": cut.period, "end": cut.period}
    covered = _covered_range(view, rolls=facts.rolls)
    if covered is None:
        return None, None
    text, several = covered
    if cut is not None and not several:
        return None, None
    if span is not None:
        return _range_text(*span), None
    if not (at_one and several):
        return text, None
    pinned = drawn is not None and request.type == "bar_chart"
    return drawn, {"start": drawn, "end": drawn} if pinned else None


def reads_period(
    request: ChartRequest, select: Mapping[str, Any], view: Mapping[str, Any], *, facts: Known
) -> bool:
    return drawn_at_one(request.type, select) and reads_periods(request, view, facts=facts)


def titles_period(
    request: ChartRequest, select: Mapping[str, Any], view: Mapping[str, Any], *, facts: Known
) -> bool:
    """Whether only the rows give the periods: a series can start later or end earlier."""
    if not facts.titles_periods or not reads_periods(request, view, facts=facts):
        return False
    return request.window is not None or any(
        isinstance(dim, Mapping)
        and (bound := select.get(str(dim.get("name")))) is not None
        and dimension_count(dim) > (distinct_count(bound) if isinstance(bound, list) else 1)
        for dim in view.get("dimensions") or []
    )


def reads_periods(request: ChartRequest, view: Mapping[str, Any], *, facts: Known) -> bool:
    if request.relative:
        return False
    covered = _covered_range(view, rolls=facts.rolls)
    return covered is not None and covered[1]


def previous_period(period: str) -> str | None:
    """None for a spelling that is no year, quarter or month."""
    if len(period) == 4 and period.isdigit():
        return str(int(period) - 1)
    if match := _QUARTER.fullmatch(period):
        year, quarter = int(match[1]), int(match[2])
        return f"{year}-Q{quarter - 1}" if quarter > 1 else f"{year - 1}-Q4"
    if match := _MONTH.fullmatch(period):
        year, month = int(match[1]), int(match[2])
        return f"{year}-{month - 1:02d}" if month > 1 else f"{year - 1}-12"
    return None


_QUARTER = re.compile(r"(\d{4})-Q([1-4])")
_MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])")


@dataclass(frozen=True, kw_only=True)
class _Relative:
    """An end counted from the latest, written as asked for the platform to judge."""

    ends: list[Any]


@dataclass(frozen=True, kw_only=True)
class _Labels:
    """Two period labels, checked against the series' values before the write."""

    labels: list[str]


@dataclass(frozen=True, kw_only=True)
class _Drawn:
    """The period the card draws and the one before it, both read from the rows."""


@dataclass(frozen=True, kw_only=True)
class _Dropped:
    reason: ChangeDropped


type Basis = _Relative | _Labels | _Drawn | _Dropped


def _latest_ends() -> list[dict[str, Any]]:
    return [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}]


def basis_of(request: ChartRequest, view: Mapping[str, Any], facts: Known) -> Basis | None:
    """The basis of a stat card's change: the one asked, else the window's ends, else the last two
    periods. A frame of one period or one span drops any basis, rolling or not, since it has no
    earlier period.
    """
    if request.type != "stat_card" or request.change is None:
        return None
    covered = _covered_range(view, rolls=False)
    if frame_span(view) is not None or (covered is not None and not covered[1]):
        return _Dropped(reason="one_period")
    ends = request.change.get("basis")
    if ends is None and request.window is not None:
        ends = [
            request.window.get("start") or _latest_ends()[0],
            request.window.get("end") or _latest_ends()[1],
        ]
    if ends is None and facts.rolls:
        ends = _latest_ends()
    if ends is not None and any(isinstance(end, Mapping) for end in ends):
        return _Dropped(reason="one_period") if ends[0] == ends[1] else _Relative(ends=list(ends))
    if ends is None:
        return _Drawn()
    return _Labels(labels=[str(end) for end in ends])


def reads_values(basis: Basis | None) -> bool:
    return isinstance(basis, _Labels | _Drawn)


def asked_change(
    request: ChartRequest,
    basis: Basis | None,
    view: Mapping[str, Any],
    select: Mapping[str, Any],
    read: PlacementFacts | None,
) -> dict[str, Any] | None:
    """The change asked for, in the unit its read rows have, or the view's where they were not read."""
    asked = request.change
    if basis is None or asked is None:
        return asked
    held = None if read is None else read.unit_at(select)
    unit = series_unit(view, select) if held is None else held.ref
    if unit is None:
        logger.debug("headline change on a series of no known unit: %s", asked)
    return stated_change(asked, unit)


def headline_change(
    asked: dict[str, Any] | None,
    basis: Basis | None,
    select: Mapping[str, Any],
    read: PlacementFacts | None,
    window: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, ChangeDropped | None]:
    """The change over the `basis` the card is written with, and why it is dropped."""
    if basis is None or asked is None:
        return asked, window, None
    if isinstance(basis, _Dropped):
        return None, window, basis.reason
    if isinstance(basis, _Relative):
        return {**asked, "basis": list(basis.ends)}, window, None
    if isinstance(basis, _Labels):
        labels, drawn_over = basis.labels, window
    else:
        drawn = _drawn_basis(select, read)
        if isinstance(drawn, str):
            return None, window, drawn
        labels, drawn_over = drawn, {"start": drawn[0], "end": drawn[1]}
    values = {} if read is None else read.values_at(select)
    if (dropped := _basis_dropped(labels, values, asked.get("derivation"))) is not None:
        return None, window, dropped
    return {**asked, "basis": labels}, drawn_over, None


def _drawn_basis(
    select: Mapping[str, Any], read: PlacementFacts | None
) -> list[str] | ChangeDropped:
    drawn = None if read is None else read.period_at(select)
    if drawn is None:
        return "unread"
    before = previous_period(drawn)
    if before is None:
        return "no_earlier_period"
    return [before, drawn]


def _basis_dropped(
    labels: list[str], values: Mapping[str, float], derivation: Any
) -> ChangeDropped | None:
    """Why a basis is dropped, or None. A `percent_change` divides by the first value, so that must
    be positive. An absent derivation means `difference`, which any first value allows.
    """
    if not values:
        return "unread"
    first, last = (held_period(label, values) for label in labels)
    if first is None or last is None:
        return "not_held"
    if first == last:
        return "one_period"
    if derivation != "percent_change" or values[first] > 0:
        return None
    return "not_positive"


def series_unit(view: Mapping[str, Any], select: Mapping[str, Any]) -> str | None:
    """None where rows have no unit (`holds_null`), which dfo-apis counts outside `values`."""
    named = select.get("unit")
    if isinstance(named, list) and len(named) == 1:
        named = named[0]
    if isinstance(named, str):
        return named
    for dim in view.get("dimensions") or []:
        if not isinstance(dim, Mapping) or dim.get("name") != "unit":
            continue
        values = dim.get("values")
        if dim.get("truncated") or dim.get("holds_null") or dimension_count(dim) != 1:
            return None
        if isinstance(values, list) and len(values) == 1 and isinstance(values[0], str):
            return values[0]
        return None
    return None


def ratio_unit(unit: str | None) -> bool:
    """`RelativeChange` is the unit a growth writes."""
    if unit is None:
        return False
    return isinstance(parse_unit(unit.removeprefix("dcid:")), Percent | RelativeChange)


def stated_change(change: Mapping[str, Any] | None, unit: str | None) -> dict[str, Any] | None:
    """`change` with a `percent_change` on a ratio unit made a `difference`, since a percent change
    of a share misreads a move of the share itself. A write that bypasses `decide` has to apply
    this too.
    """
    if change is None:
        return None
    if ratio_unit(unit) and change.get("derivation") == "percent_change":
        return {**change, "derivation": "difference"}
    return dict(change)


def summary_unit(fact_summary: Any) -> str | None:
    """None when the summary lists several series or only some."""
    if not isinstance(fact_summary, Mapping) or fact_summary.get("series_truncated"):
        return None
    series = fact_summary.get("series")
    if not isinstance(series, list) or len(series) != 1 or not isinstance(series[0], Mapping):
        return None
    coordinates = series[0].get("coordinates")
    unit = coordinates.get("unit") if isinstance(coordinates, Mapping) else None
    return unit if isinstance(unit, str) and unit else None


def stored_stated_change(stored: Mapping[str, Any], fact_summary: Any) -> dict[str, Any] | None:
    """Reads no frame, so a title-only edit cannot be refused by a frame read."""
    change = stored.get("change")
    if not isinstance(change, Mapping):
        return None
    select = stored.get("select")
    unit = series_unit({}, select if isinstance(select, Mapping) else {})
    stated = stated_change(change, unit or summary_unit(fact_summary))
    return None if stated == change else stated
