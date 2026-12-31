"""The chart request, the facts and placement a decision reads, its intent and refusal types, and the period, basis and unit readers."""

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
    """An order of a chart's members by value: its `direction`, None for no order
    (`UNORDERED`), and the `period` it ranks at, None for the platform's own choice.
    `chosen` is False for an order DFO gives a chart whose request names none, which does
    not decide the members a cut lists (`ChartRequest.stated_direction`)."""

    direction: Direction | None
    period: str | None = None
    chosen: bool = field(default=True, compare=False)


# The order of a chart whose caller asked for its members to be drawn in none.
UNORDERED = Order(None)


@dataclass(frozen=True, kw_only=True)
class ChartRequest:
    """A chart as its caller asks for it.

    `select` binds the frame's dimensions: a dimension it leaves unbound is
    compared across every member, one it lists across those members, and `{}`
    asks for every series. Only an unbound dimension is cut to its largest
    members; a select listing more members than the chart draws is refused.
    `compare` and `show` ask instead for the members of one dimension: those
    `show` names, else every one, or past what the chart draws the largest
    (`bound_select`), which `decide` binds into `select` before anything else;
    a request names a compare or a select, not both. `lists_every` marks a
    select whose list names every member of its dimension the frame holds,
    standing for every value rather than a caller's choice.
    `window` states the periods drawn, each end a period label or a period
    counted back from the latest (`{"anchor": "latest", "offset": -1}`), and
    is written as stated; a chart of the latest N periods names
    `latest_window(N)`. `order` ranks the members by value, in its direction and at its
    period when it names one (`_card_order`); None draws them unranked unless a cut
    ranks them. `change` is the change a headline states beside its value; one
    with no `basis` compares the window's ends, on a frame that rolls the period before the latest
    and the latest, or else the period the card draws and the one before it
    (`basis_of`).

    A value `show` or a `select` list repeats is held once, at its first place: the
    platform stores a select's lists without repeats and resolves a repeated value to
    one series (`harness.cards.charts.binding.distinct_count`), so the count the caps judge and
    the items the platform's schema bounds are the same.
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
        # A select of another shape, such as a Studio `select_json` that is no object,
        # is left for `select_binding_ok` to refuse.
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
        """The direction the caller chose for the chart's `order`. A chart that states none
        follows the one ranking of the plan behind its frame (`Placement.ranking`), and an
        order DFO gave it is drawn only where the plan holds no such ranking."""
        return self.order.direction if self.order is not None and self.order.chosen else None

    @property
    def unordered(self) -> bool:
        """Whether the caller asked for the members to be drawn in no order. A cut chart
        still keeps the members its plan's ranking puts first."""
        return self.order is not None and self.order.chosen and self.order.direction is None

    @property
    def relative(self) -> bool:
        """Whether the chart counts its periods from the latest data: a
        `window` with an end counted from the latest."""
        return self.window is not None and any(
            isinstance(end, Mapping) for end in self.window.values()
        )

    @property
    def fixed_window(self) -> tuple[str | None, str | None] | None:
        """The first and last period of a `window` of period labels, an end it
        leaves out None; None for no window or one counted from the latest."""
        if self.window is None or self.relative:
            return None
        start, end = self.window.get("start"), self.window.get("end")
        return (None if start is None else str(start), None if end is None else str(end))


def _once(values: list[Any]) -> list[Any]:
    """`values` with each repeat dropped, in the order each first appears; two values
    are the same when their JSON is (`harness.cards.charts.binding.distinct_count`)."""
    seen: dict[str, Any] = {}
    for value in values:
        seen.setdefault(json.dumps(value, sort_keys=True), value)
    return list(seen.values())


@dataclass(frozen=True, kw_only=True)
class ChartFacts:
    """What is known of a chart's frame without its rows: whether its periods
    move with the data (`rolls`), None when that is known only from a read
    `decide` asks for (`ReadsRolls`), and whether a cut of a typed role whose rows
    carry no kinds can read them (`reads_kinds`, `harness.cards.charts.rows.reads_kinds`):
    not on a frame dfo-apis' analysis runner computed, nor on a dataset frame whose
    own retrieval cannot be minted again. None when that is known only from a read
    `decide` asks for (`ReadsKinds`), as a surface states it whose answer reads the
    frame's mint record. `follows_plan` says a chart that states no direction
    (`ChartRequest.stated_direction`) keeps and orders its members by the one ranking of
    the plan behind the frame, which `decide` asks for (`ReadsRanking`).
    `titles_periods` says the surface writes the card's periods in its title, so they are
    read from the rows wherever the view alone could name others (`titles_period`)."""

    rolls: bool | None = None
    reads_kinds: bool | None = True
    follows_plan: bool = False
    titles_periods: bool = False


@dataclass(frozen=True, kw_only=True)
class Placement:
    """What the reads of a chart's frame gave so far: the facts of the latest
    read, None when none ran or it failed; whether a read ran; and whether the
    members' kinds were asked for, so a cut that still lacks them gives none;
    and whether the frame rolls, as a `ReadsRolls` read answered it, and whether its
    members' kinds can be read, as a `ReadsKinds` read answered it, each None
    before. `ranking` is how the plan behind the frame ranks its members, as a
    `ReadsRanking` read answered it: None for no ranking to follow or before that read, and
    why where it could not be read (`FrameUnread`). `ranking_read` says the read ran."""

    facts: PlacementFacts | None = None
    read: bool = False
    kinds_tried: bool = False
    rolls: bool | None = None
    reads_kinds: bool | None = None
    ranking: RankedMembers | FrameUnread | None = None
    ranking_read: bool = False


@dataclass(frozen=True, kw_only=True)
class Reads:
    """The read `decide` needs before it decides: the frame's rows under
    `query`, after a read of the members' kinds when `kinds`."""

    query: PlacementQuery
    kinds: bool = False


@dataclass(frozen=True, kw_only=True)
class ReadsRolls:
    """The read of whether the frame rolls, which `decide` needs before it
    decides. `fallback` is the refusal to give when the read is withheld or
    runs out, for a request refused whatever the answer, whose wording alone
    depends on it; None for a read whose refusal stands."""

    fallback: ChartRefusal | None = None


@dataclass(frozen=True, kw_only=True)
class ReadsRanking:
    """The read of how the plan behind the frame ranks its members
    (`harness.cards.charts.rows.frame_ranking`), which `decide` needs before it reads a
    row, asked only of a chart that follows it (`ChartFacts.follows_plan`)."""


@dataclass(frozen=True, kw_only=True)
class ReadsKinds:
    """The read of whether a cut of the frame's typed roles can read its members'
    kinds (`ChartFacts.reads_kinds`), which `decide` needs before it decides, asked
    only of a chart listing more members of a typed role than it draws, whose offer
    to leave the list out depends on it. `fallback` is the refusal without that
    offer."""

    fallback: ChartRefusal


@dataclass(frozen=True, kw_only=True)
class ChartIntent:
    """The card to write: its select, window, order and change as the intent
    names them, the period its title states (None when none can, or a cut's
    suffix states it), and the cut its select draws, None for none, with why
    its members are what they are (`members`). A stat card asked for a change
    and written without one states why (`change_dropped`), and a card asked for a
    window it was written without states why (`window_dropped`). `asked_change` is
    the change asked for in the derivation the series' unit states it in
    (`stated_change`), kept when the change is dropped, so a revise that keeps a
    stored change over unread rows keeps it in that derivation (`revise_patch`).
    `unchanged_window` is the window of the same card with no change: a change of
    the period drawn widens `window` to its basis (`headline_change`), and the card
    written without that change is drawn over this window."""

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


# Why a card draws the members it draws: every member of its dimension, the
# select leaving it unbound or listing each (`ChartRequest.lists_every`); the
# members its select lists as asked; or those that rank first, cut to what it draws.
type Members = Literal["every", "listed", "cut"]


# Why a stat card asked for a change states none: the period it draws has no
# period before it at its grain (`no_earlier_period`), the frame covers one
# period or the basis ends name one (`one_period`), its rows were not read
# (`unread`), the series holds no value at either basis end (`not_held`), or it
# states a percent change and its value at the basis's first end is not
# positive, which a percent change cannot divide by (`not_positive`).
type ChangeDropped = Literal[
    "no_earlier_period", "one_period", "unread", "not_held", "not_positive"
]


# Why a card asked for a window is written with none: every row of its frame covers
# one span, which the window holds whole (`_held_window`), so the card draws that span.
type WindowDropped = Literal["one_span"]


@dataclass(frozen=True, kw_only=True)
class ChartRefusal:
    """A request no card is written for: the refusal's body, and the rule
    that refuses it (`RefusalRule`), which a caller words it by. For a list over
    what the chart draws, `cuts_without_show` says whether the same request with
    its list left out may be cut to the members that rank first (`_cuts_without_list`);
    a cut that needs the members' kinds may still give none."""

    refusal: dict[str, Any]
    rule: RefusalRule
    cuts_without_show: bool = False


# The rule a request is refused by: a stat card naming no one member of its
# compare; a compare past what the chart draws with no dimension of one value
# to bind beside it (`bound_select`); a select of a shape the platform refuses
# (`select_binding_ok`); a list of more members than the chart draws; a chart
# counted over its limits whose period moves with the data; one counted over
# them on one dimension left unbound that no cut narrows (`uncut_over_cap`);
# one counted over them on several dimensions, or on a facet (`over_limit`); a
# window of more periods than one series draws (`points_over_limit`); an empty
# select no select names every series of, or whose rows could not be read to
# find one; a chart whose order follows a plan's ranking that could not be read for now
# (`ranking_unread`);
# a decision that asked for more reads than its caller runs; and a fault
# raised while placing the chart, which its caller refuses by
# (`placement_fault`), or one a later attempt may not meet, such as memory
# running short (`placement_transient`); a read the turn had no time left for,
# which a repeat in the same turn meets again (`turn_time_spent`); and a chart a
# frame of one span cannot draw, by its type or its window (`one_span`).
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
    """A rule needed whether the frame rolls before it was read; `decide`
    answers with `ReadsRolls(fallback=fallback)`."""

    def __init__(self, fallback: ChartRefusal | None = None) -> None:
        super().__init__("rolls unread")
        self.fallback = fallback


class _KindsUnknown(Exception):  # noqa: N818 -- named for the state, as `_RollsUnread` is
    """A rule needed whether the frame's kinds can be read before it was read;
    `decide` answers with `ReadsKinds(fallback=fallback)`."""

    def __init__(self, fallback: ChartRefusal | None = None) -> None:
        super().__init__("kinds readability unread")
        self.fallback = fallback


@dataclass(frozen=True, kw_only=True)
class Known:
    """What `decide` knows of the frame: whether its charts follow its plan's ranking
    (`ChartFacts.follows_plan`) and state their periods (`ChartFacts.titles_periods`), and
    whether its members' kinds can be read and
    whether it rolls, each as `ChartFacts` states it or else as a `ReadsKinds` or
    `ReadsRolls` read answered it (`Placement`). Reading either before it is known
    raises `_KindsUnknown` or `_RollsUnread`, so no rule acts on an unread value."""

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
    """The intent window of the `periods` most recent periods: relative periods,
    which the platform resolves against the latest data each time the card is drawn."""
    return {
        "start": {"anchor": "latest", "offset": 1 - periods},
        "end": {"anchor": "latest", "offset": 0},
    }


def _period_text(label: str) -> str:
    """A period label as a title states it, a span `2020/2024` as `2020 to 2024`."""
    return " to ".join(label.split("/"))


def _latest_text(periods: int, view: Mapping[str, Any]) -> str:
    """The period of a card counting `periods` back from the latest data, in
    the frame's grain (`TimeGrain`): `latest year`, `last 5 years`."""
    grain = view.get("period_grain")
    grain = grain if grain in get_args(TimeGrain) else "period"
    return f"latest {grain}" if periods == 1 else f"last {periods} {grain}s"


def _covered_range(view: Mapping[str, Any], *, rolls: bool) -> tuple[str, bool] | None:
    """The periods a frame's coverage names, as a title states them, and
    whether they are several: its one period, or its first and last. None for
    a frame that `rolls`, whose years were worked out from the latest data and move
    on (`harness.cards.rolling.cards`), and for a view that states no coverage."""
    coverage = [str(label) for label in view.get("coverage") or []]
    if rolls or len(coverage) != 2:
        return None
    first, last = coverage
    return _range_text(first, last), first != last


def _range_text(first: str, last: str) -> str:
    """The periods from `first` to `last` as a title states them."""
    return _period_text(first) if first == last else f"{first} to {last}"


def _stated_text(request: ChartRequest, view: Mapping[str, Any]) -> str | None:
    """The periods a stated `window` names, as a title states them: its first
    and last label, or the periods back from the latest it counts when it ends
    at the latest; None for any other window, one with a single end
    included."""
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
    """The period the title of a card drawing `request` states where its frame's rows are not
    read: that of its window, or else the frame's."""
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
    """The period a card with a stated `window` states, and the window it is
    written with. A card drawn at one period inside a window of period labels
    states that period (`drawn`, the latest every series holds inside the
    window), whatever span the window names, so its title and its value agree;
    a cut one is pinned at the cut's period, which its suffix states, as
    `card_period` pins it, so its bars are drawn at the period they were
    ranked at. One drawn at one period inside a window counted from the latest
    states the latest period, however many the window counts, since its value is
    that period's and moves with the data. Any other card states the periods it draws
    inside a window of period labels (`span`), or else the window's own (`_stated_text`),
    and is written with the window as stated."""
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
    """The period a card's title states, None when nothing can or a cut bar
    chart's suffix states it, and the window its intent names, None for none.

    A card drawing several periods states the first and the last its series hold a value
    at (`span`), or where the rows were not read those its frame covers (`_covered_range`):
    a line chart, a table, and a bar chart whose select lists no dimension,
    which apis draws as one bar a period. A bar chart whose select lists one is drawn at one period,
    the latest every selected series holds inside its window, and a stat card states the period of
    its value; on a frame of several periods both are read from the frame's rows
    (`drawn`, `harness.cards.charts.rows.PlacementFacts.period_at`, None when they
    were not read) and the bar chart is pinned there, since without a window
    it moves when the frame gains a newer period. A cut bar chart is pinned at
    the cut's period, which its suffix states, and a cut line chart or table
    states the periods it draws beside it, none on a frame of one period."""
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
    """Whether an uncut card drawing `select` states the period read from its
    frame's rows (`card_period`), or a headline's change is checked against
    them (`headline_change`)."""
    return drawn_at_one(request.type, select) and reads_periods(request, view, facts=facts)


def titles_period(
    request: ChartRequest, select: Mapping[str, Any], view: Mapping[str, Any], *, facts: Known
) -> bool:
    """Whether only the rows of its frame give the periods a title states of a card drawing
    `select` over several periods: one inside a window or drawing part of the frame's series,
    which can start later or end earlier than the frame. The card is drawn the same without
    them."""
    if not facts.titles_periods or not reads_periods(request, view, facts=facts):
        return False
    return request.window is not None or any(
        isinstance(dim, Mapping)
        and (bound := select.get(str(dim.get("name")))) is not None
        and dimension_count(dim) > (distinct_count(bound) if isinstance(bound, list) else 1)
        for dim in view.get("dimensions") or []
    )


def reads_periods(request: ChartRequest, view: Mapping[str, Any], *, facts: Known) -> bool:
    """Whether a card's periods are read from its frame's rows: on a frame of
    several periods, for a chart whose periods do not count from the latest."""
    if request.relative:
        return False
    covered = _covered_range(view, rolls=facts.rolls)
    return covered is not None and covered[1]


def previous_period(period: str) -> str | None:
    """The period before `period`, a year, a quarter (`2022-Q4`) or a month
    (`2022-12`), in its own grain; None for any other spelling, a span
    included."""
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
    """A change basis with an end counted from the latest, which moves with the
    data and is written as asked, for the platform to judge."""

    ends: list[Any]


@dataclass(frozen=True, kw_only=True)
class _Labels:
    """A change basis of two period labels, checked against the series' values
    before the write (`_basis_dropped`)."""

    labels: list[str]


@dataclass(frozen=True, kw_only=True)
class _Drawn:
    """A change from the period before the one the card draws to that period,
    both read from the frame's rows (`_drawn_basis`)."""


@dataclass(frozen=True, kw_only=True)
class _Dropped:
    """A change dropped before any read, and why."""

    reason: ChangeDropped


type Basis = _Relative | _Labels | _Drawn | _Dropped


def _latest_ends() -> list[dict[str, Any]]:
    """The period before the latest and the latest, counted from the latest."""
    return [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}]


def basis_of(request: ChartRequest, view: Mapping[str, Any], facts: Known) -> Basis | None:
    """The basis of the change a stat card states, chosen once before any read,
    which decides what is read for it (`_query`); None for a card asked for no
    change. The basis is the one asked, else the ends of the stated window, an
    end it leaves out counted from the latest, else on a frame that rolls the
    period before the latest and the latest, else the period the card draws and
    the one before it. A basis counted from the latest is written as asked, and
    dropped when its two ends are one period, as the window of the latest period
    alone gives; one of period labels, or of the period drawn, is checked against
    the series' values. On a frame covering one period, or of one span (`frame_span`),
    any basis is dropped whether or not the frame rolls: a frame of the latest year
    holds no year before it, and nothing counts from a span."""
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
    """Whether a stat card's values are read from its frame's rows to check the
    change its `basis` states."""
    return isinstance(basis, _Labels | _Drawn)


def asked_change(
    request: ChartRequest,
    basis: Basis | None,
    view: Mapping[str, Any],
    select: Mapping[str, Any],
    read: PlacementFacts | None,
) -> dict[str, Any] | None:
    """The change a stat card asks for, stated in the unit of the series it binds
    (`stated_change`): the unit its read rows hold (`PlacementFacts.unit_at`), else,
    where the rows were not read, the unit the view gives for `select`
    (`series_unit`). A card with no `basis` asks the request's change as it is."""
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
    """The change a card `asked` for (`asked_change`) states over its `basis`
    (`basis_of`), the window it is written with, and why the change is dropped
    (`ChangeDropped`), None when it is not. A basis of period labels, or of the
    period drawn, is checked against the rows before the write (`_basis_dropped`); a
    basis that fails is dropped and the card states its value alone. A card drawn
    over the period before the one it draws is written with that window."""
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
    """The period a stat card draws and the one before it, or why it has none."""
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
    """Why a basis of period `labels` is dropped against the series' `values`
    by period, None when it holds: each end read at the series' grain
    (`held_period`), at two periods, and for a `percent_change` with a positive
    value at the first, which it divides by. A `difference`, the derivation an
    absent one means, holds from any first value, zero included."""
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
    """The unit ref of the series `select` binds, read from the frame's `view` before
    any read: the unit `select` names, else the one value of the view's `unit`
    dimension. None when the view lists no unit, or several, or cuts the list short,
    or marks rows of no unit (`holds_null`), which dfo-apis counts outside `values`.
    A converted or composed unit arrives as the text the view renders it as."""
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
    """Whether values in `unit` are ratios, whose change states a `difference` in
    percentage points: a unit the spec-kit unit registry (`parse_unit`) reads as
    `Percent`, `SDG_PERCENT` included, or as `RelativeChange`, the unit a growth
    writes. A `dcid:` prefix is dropped first; None is no ratio."""
    if unit is None:
        return False
    return isinstance(parse_unit(unit.removeprefix("dcid:")), Percent | RelativeChange)


def stated_change(change: Mapping[str, Any] | None, unit: str | None) -> dict[str, Any] | None:
    """`change` as a card on a series in `unit` states it: a `percent_change` on a ratio
    unit (`ratio_unit`) becomes a `difference`, read in percentage points, since a
    percent change of a share misreads a move of the share itself; any other change is
    as it is, one naming no derivation included, which the platform reads as a
    difference. None for no change. `decide` states every change it writes so, from the
    unit of the rows it read or the view's (`series_unit`); a write that bypasses
    `decide` states its change so from the frame it writes (`stored_stated_change`,
    `harness.studio.edit`)."""
    if change is None:
        return None
    if ratio_unit(unit) and change.get("derivation") == "percent_change":
        return {**change, "derivation": "difference"}
    return dict(change)


def summary_unit(fact_summary: Any) -> str | None:
    """The unit ref of the one series a stored card's `fact_summary` lists, the summary
    presentation-mcp's `describe_component` reply carries beside the stored intent:
    `coordinates.unit` of that series. None when it lists no series, several, or only
    some (`series_truncated`), or names no unit ref."""
    if not isinstance(fact_summary, Mapping) or fact_summary.get("series_truncated"):
        return None
    series = fact_summary.get("series")
    if not isinstance(series, list) or len(series) != 1 or not isinstance(series[0], Mapping):
        return None
    coordinates = series[0].get("coordinates")
    unit = coordinates.get("unit") if isinstance(coordinates, Mapping) else None
    return unit if isinstance(unit, str) and unit else None


def stored_stated_change(stored: Mapping[str, Any], fact_summary: Any) -> dict[str, Any] | None:
    """The `stored` card's change as its series' unit states it (`stated_change`), for
    a write that reads no frame, such as a new title alone; None when the stored change
    is so stated already, or there is none. The unit is the one the stored select names
    (`series_unit` with no view), else the one series the stored card's `fact_summary`
    lists (`summary_unit`), so the write needs no frame read that could refuse it.
    `/mcp`'s `chart` and Studio's Edit Card both state a title-only edit's change here."""
    change = stored.get("change")
    if not isinstance(change, Mapping):
        return None
    select = stored.get("select")
    unit = series_unit({}, select if isinstance(select, Mapping) else {})
    stated = stated_change(change, unit or summary_unit(fact_summary))
    return None if stated == change else stated
