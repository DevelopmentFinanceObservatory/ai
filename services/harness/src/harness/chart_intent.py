"""Every chart choice a card is written with, decided by one pure function.

`decide` takes what a caller asks (`ChartRequest`), the frame's view, what is
known of the frame (`ChartFacts`) and what its rows gave (`Placement`, the
`harness.frame_rows.PlacementFacts` of each read), and gives the card to write
(`ChartIntent`), the refusal of the request (`ChartRefusal`), or the read it
needs first (`Reads`). It decides the select, the cut to the largest members,
the window and the period the title states, the order and the change, and
refuses with one code per rule before any write. Studio's `make_charts` and
`/mcp`'s `chart` (`harness.public_mcp.chart`) both place their cards through
it. It reads no rows itself: the caller runs each `Reads`
(`harness.frame_rows.placement_facts`, and the members' kinds where a cut
needs them) and asks again with what it gave.

A card the platform refuses for a limit a cut meets is decided once more, with
the refusal (`decide`'s `refused`), so the cut after a refusal is the same
function's choice. The caller words the result: titles, notes and which card
on the canvas already draws it stay with it.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, get_args

from dfo_analysis_engine.place_type import TYPED_ROLES, enrichment_role
from dfo_frame_grammar.grammar import TimeGrain

from harness.chart_binding import (
    TopMembers,
    chart_draws,
    cut_dimension_of,
    dimension_count,
    distinct_count,
    empty_select_refusal,
    every_series_selects,
    held_period,
    over_draws,
    over_series_limit,
    pick_is_unfollowed,
    select_binding_ok,
)
from harness.frame_rows import (
    Narrowed,
    PlacementFacts,
    PlacementQuery,
    Unranked,
    drawn_at_one,
)
from harness.tool_contracts import HarnessCode, harness_refusal

logger = logging.getLogger(__name__)

type ChartType = Literal["line_chart", "bar_chart", "stat_card", "table"]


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
    `latest_periods` counts periods back from the latest data. `window` states
    the periods drawn, each end a period label or a period counted back from
    the latest (`{"anchor": "latest", "offset": -1}`), and is written as
    stated. `order_by_value` draws the members largest first. `change` is the
    change a headline states beside its value; one with no `basis` compares
    the window's ends, on a frame that rolls the period before the latest and
    the latest, or else the period the card draws and the one before it
    (`_headline_change`).
    """

    type: ChartType
    select: dict[str, Any] = field(default_factory=dict)
    compare: str | None = None
    show: tuple[str, ...] | None = None
    lists_every: bool = False
    latest_periods: int | None = None
    window: dict[str, Any] | None = None
    order_by_value: bool = False
    change: dict[str, Any] | None = None

    @property
    def relative(self) -> bool:
        """Whether the chart counts its periods from the latest data:
        `latest_periods`, or a `window` with an end counted from the latest."""
        return self.latest_periods is not None or (
            self.window is not None
            and any(isinstance(end, Mapping) for end in self.window.values())
        )

    @property
    def fixed_window(self) -> tuple[str | None, str | None] | None:
        """The first and last period of a `window` of period labels, an end it
        leaves out None; None for no window or one counted from the latest."""
        if self.window is None or self.relative:
            return None
        start, end = self.window.get("start"), self.window.get("end")
        return (None if start is None else str(start), None if end is None else str(end))


@dataclass(frozen=True, kw_only=True)
class ChartFacts:
    """What is known of a chart's frame without its rows: whether its periods
    move with the data (`rolls`), None when that is known only from a read
    `decide` asks for (`ReadsRolls`), and whether dfo-apis' analysis runner
    computed it (`derived`), whose members' kinds are not read."""

    rolls: bool | None = None
    derived: bool = False


@dataclass(frozen=True, kw_only=True)
class Placement:
    """What the reads of a chart's frame gave so far: the facts of the latest
    read, None when none ran or it failed; whether a read ran; and whether the
    members' kinds were asked for, so a cut that still lacks them gives none;
    and whether the frame rolls, as a `ReadsRolls` read answered it, None
    before."""

    facts: PlacementFacts | None = None
    read: bool = False
    kinds_tried: bool = False
    rolls: bool | None = None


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
class ChartIntent:
    """The card to write: its select, window, order and change as the intent
    names them, the period its title states (None when none can, or a cut's
    suffix states it), and the cut its select draws, None for none, with why
    its members are what they are (`members`). A stat card asked for a change
    and written without one states why (`change_dropped`)."""

    select: dict[str, Any]
    window: dict[str, Any] | None
    order: dict[str, str] | None
    change: dict[str, Any] | None
    period: str | None
    cut: TopMembers | None
    members: Members = "every"
    change_dropped: ChangeDropped | None = None


# Why a card draws the members it draws: every member of its dimension, the
# select leaving it unbound or listing each (`ChartRequest.lists_every`); the
# members its select lists as asked; or the largest, cut to what it draws.
type Members = Literal["every", "listed", "cut"]


# Why a stat card asked for a change states none: the period it draws has no
# period before it at its grain (`no_earlier_period`), the frame covers one
# period or the basis ends name one (`one_period`), its rows were not read
# (`unread`), the series holds no value at either basis end (`not_held`), or its
# value at the basis's first end is not positive, which a percent change
# cannot divide by (`not_positive`).
type ChangeDropped = Literal[
    "no_earlier_period", "one_period", "unread", "not_held", "not_positive"
]


@dataclass(frozen=True, kw_only=True)
class ChartRefusal:
    """A request no card is written for: the refusal's body, and the rule
    that refuses it (`RefusalRule`), which a caller words it by. For a list over
    what the chart draws, `cuts_without_show` says whether the same request with
    its list left out may be cut to the largest members (`_cuts_without_list`);
    a cut that needs the members' kinds may still give none."""

    refusal: dict[str, Any]
    rule: RefusalRule
    cuts_without_show: bool = False


# The rule a request is refused by: a stat card naming no one member of its
# compare; a compare past what the chart draws with no dimension of one value
# to bind beside it (`bound_select`); a select of a shape the platform refuses
# (`select_binding_ok`); a list of more members than the chart draws; a chart
# over what it draws whose period moves with the data; an empty select no
# select names every series of, or whose rows could not be read to find one;
# a decision that asked for more reads than its caller runs; and a fault
# raised while placing the chart, which its caller refuses by
# (`placement_fault`), or one a later attempt may not meet, such as memory
# running short (`placement_transient`).
type RefusalRule = Literal[
    "placement_fault",
    "placement_transient",
    "headline_unshown",
    "compare_unbindable",
    "select_shape",
    "listed_over_cap",
    "moving_over_cap",
    "no_covering_select",
    "rows_unread",
    "reads_exhausted",
]


# The platform limits, by chart type, whose refusal of a write is met by
# cutting the chart to its largest members (`cut_refused`). The series estimate
# (`MAX_SERIES_PER_COMPONENT`) bounds every component type, `stat_card`
# included, but a `stat_card` draws one series, so a cut cannot meet it and it
# has no entry.
_CUT_LIMITS = {
    "line_chart": frozenset({"MAX_LINE_CHART_SERIES", "MAX_SERIES_PER_COMPONENT"}),
    "table": frozenset({"MAX_TABLE_ROWS", "MAX_SERIES_PER_COMPONENT"}),
}


class _RollsUnread(Exception):  # noqa: N818 -- named for the state, as `FrameUnread` is
    """A rule needed whether the frame rolls before it was read; `decide`
    answers with `ReadsRolls(fallback=fallback)`."""

    def __init__(self, fallback: ChartRefusal | None = None) -> None:
        super().__init__("rolls unread")
        self.fallback = fallback


@dataclass(frozen=True, kw_only=True)
class _Known:
    """What `decide` knows of the frame: whether it is derived, and whether it
    rolls, as `ChartFacts` states it or else as a `ReadsRolls` read answered
    it (`Placement.rolls`). Reading `rolls` before either raises `_RollsUnread`,
    so no rule acts on an unread value."""

    derived: bool
    known_rolls: bool | None

    @property
    def rolls(self) -> bool:
        if self.known_rolls is None:
            raise _RollsUnread
        return self.known_rolls


def _moves(request: ChartRequest, facts: _Known) -> bool:
    """Whether the chart's period moves with the data: it counts from the
    latest, or its frame rolls, read only when the request does not decide it
    (`pick_is_unfollowed`)."""
    return request.relative or pick_is_unfollowed(rolling=facts.rolls)


def _cut_along(
    request: ChartRequest, select: dict[str, Any], view: dict[str, Any], facts: _Known
) -> tuple[str, int] | None:
    """The one dimension whose members a cut of `select` lists, with how many
    members it lists (`cut_dimension_of`). None when the chart's period moves
    with the data (`_moves`), since a list picked today would not follow it,
    whether the frame rolls read only when the request does not decide it, or
    when no one dimension multiplies."""
    if _moves(request, facts):
        return None
    return cut_dimension_of(select=select, view=view, compare=request.compare)


def cut_refused(type_: str, refusal: Mapping[str, Any]) -> bool:
    """Whether the platform's `refusal` of a write is the `resource_exhausted`
    limit on the series or rows a `type_` chart draws, which a cut to the
    largest members meets. apis raises `MAX_SERIES_PER_COMPONENT` from the
    estimate of the select's shape alone, so a write not cut first meets it
    when the harness's estimate (`over_series_limit`) and apis' disagree, or
    when the cut before the write found no ranking."""
    return refusal.get("code") == "resource_exhausted" and refusal.get(
        "limit_name"
    ) in _CUT_LIMITS.get(type_, ())


# The refusal of a chart listing more members than it draws, and of one whose
# period moves that leaves a dimension unbound over that count. `fix` names the
# dimension and the most members the chart draws, and for a list, how many it
# lists.
def _over_cap(
    request: ChartRequest,
    view: Mapping[str, Any],
    *,
    dimension: str,
    listed: int | None,
    cuts: bool = False,
    cap: int | None = None,
) -> ChartRefusal:
    cap = chart_draws(type_=request.type, view=view) if cap is None else cap
    fix: dict[str, Any] = {"dimension": dimension, "cap": cap}
    if listed is not None:
        fix["listed"] = listed
        message = (
            f"The select lists {listed} members of {dimension}, and a {request.type} draws "
            f"at most {cap}. List fewer"
            + (f", or leave {dimension} unbound to draw the largest." if cuts else ".")
        )
    else:
        message = (
            f"This chart's period moves with the latest data, so a list of the largest "
            f"{dimension} chosen today would not follow it. List at most {cap} of them."
        )
    return ChartRefusal(
        refusal=harness_refusal(code=HarnessCode.SHOW_OVER_CAP, message=message, fix=fix),
        rule="moving_over_cap" if listed is None else "listed_over_cap",
        cuts_without_show=cuts,
    )


def _refused_as_asked(
    request: ChartRequest, view: dict[str, Any], *, facts: _Known
) -> ChartRefusal | None:
    """The refusal of a select of a shape the platform refuses
    (`select_binding_ok`), or of one listing more distinct members of a
    dimension than the chart draws (`chart_draws`); None for any other."""
    issue = select_binding_ok(type_=request.type, select=request.select, view=view)
    if issue is not None:
        return ChartRefusal(refusal=issue, rule="select_shape")
    cap = chart_draws(type_=request.type, view=view)
    for name, value in request.select.items():
        if isinstance(value, list) and (listed := distinct_count(value)) > cap:
            try:
                cuts = _cuts_without_list(request, view, dimension=name, facts=facts)
            except _RollsUnread:
                # The refusal stands whatever the frame does; only its offer to
                # leave the list out depends on it, so it is withheld unread.
                fallback = _over_cap(request, view, dimension=name, listed=listed)
                raise _RollsUnread(fallback) from None
            return _over_cap(request, view, dimension=name, listed=listed, cuts=cuts)
    return None


def _cuts_without_list(
    request: ChartRequest, view: dict[str, Any], *, dimension: str, facts: _Known
) -> bool:
    """Whether `request` with its list of `dimension` left out, its `show` dropped
    or the dimension left unbound, may be cut to the largest members: its period
    does not move (`pick_is_unfollowed`), the cut resolver names a dimension for
    the select it binds (`cut_dimension_of`), and, on a derived frame, whose cut
    reads no kinds (`ChartFacts.derived`), a typed role's members carry their own
    enrichment columns (`_enriched`)."""
    if facts.derived and dimension in TYPED_ROLES and not _enriched(view, dimension):
        return False
    if request.show is not None:
        bound = _bound(replace(request, select={}, show=None, lists_every=False), view)
    else:
        select = {name: value for name, value in request.select.items() if name != dimension}
        bound = replace(request, select=select)
    if isinstance(bound, ChartRefusal):
        return False
    if cut_dimension_of(select=bound.select, view=view, compare=bound.compare) is None:
        return False
    # Last, so whether the frame rolls is read only when it decides the answer.
    return not _moves(request, facts)


def _enriched(view: Mapping[str, Any], role: str) -> bool:
    """Whether `view` lists an enrichment column of `role` (`enrichment_role`),
    whose cells a cut of that role ranks by without a kinds read."""
    return any(
        isinstance(dim, dict) and enrichment_role(str(dim.get("name")), roles=TYPED_ROLES) == role
        for dim in view.get("dimensions") or []
    )


def bound_select(
    request: ChartRequest, view: Mapping[str, Any]
) -> tuple[dict[str, Any], bool] | ChartRefusal:
    """The select a request naming a `compare` asks for, and whether its list names
    every member (`ChartRequest.lists_every`), or its refusal. In order:

    1. `show` given: the members it names, as one value for a stat card.
    2. A stat card naming no one member: refused (`headline_unshown`), or for
       several, as a list over the one it draws (`listed_over_cap`).
    3. A compare the view lists whole that the chart draws whole: every member
       listed, so the stored select names them.
    4. Otherwise the compare left unbound for the cut, beside one dimension of
       one value, the StatVar first, so the select is no empty one.
    5. With no such dimension: refused (`compare_unbindable`).
    """
    compare = str(request.compare)
    dims = {
        str(dim.get("name")): dim for dim in view.get("dimensions") or [] if isinstance(dim, dict)
    }
    show = request.show
    if request.type == "stat_card":
        return _headline_select(request, view)
    if show is not None:
        return {compare: list(show)}, False
    dim = dims.get(compare) or {}
    values = list(dim.get("values") or [])
    total = dimension_count(dim)
    if (
        not dim.get("truncated")
        and len(values) == total
        and total <= chart_draws(type_=request.type, view=view)
    ):
        return {compare: values}, True
    single = sorted(
        (
            name
            for name, other in dims.items()
            if name != compare and dimension_count(other) == 1 and other.get("values")
        ),
        key=lambda name: name != "stat_var",
    )
    if not single:
        cap = chart_draws(type_=request.type, view=view)
        message = (
            f"{compare} holds {total} members, more than a {request.type} draws, and no "
            f"other dimension holds one value to draw them beside. List at most {cap}."
        )
        return ChartRefusal(
            refusal=harness_refusal(
                code=HarnessCode.SHOW_OVER_CAP,
                message=message,
                fix={"dimension": compare, "cap": cap},
            ),
            rule="compare_unbindable",
        )
    return {single[0]: dims[single[0]]["values"][0]}, False


def _headline_select(
    request: ChartRequest, view: Mapping[str, Any]
) -> tuple[dict[str, Any], bool] | ChartRefusal:
    """A stat card's select: the one member of its compare its `show` names, or
    the refusal of a show naming none (`headline_unshown`) or several, as a list
    over the one member it draws (`listed_over_cap`)."""
    compare, show = str(request.compare), request.show
    if not show:
        message = f"A stat card draws one series; name one member of {compare}."
        return ChartRefusal(
            refusal=harness_refusal(
                code=HarnessCode.SELECT_INVALID, message=message, fix={"dimension": compare}
            ),
            rule="headline_unshown",
        )
    if (listed := distinct_count(list(show))) > 1:
        return _over_cap(request, view, dimension=compare, listed=listed, cap=1)
    return {compare: show[0]}, False


def _bound(request: ChartRequest, view: Mapping[str, Any]) -> ChartRequest | ChartRefusal:
    """`request` with the select its `compare` and `show` ask for bound in
    (`bound_select`), or its refusal; a request naming no compare as it is."""
    if request.compare is None:
        return request
    if request.select:
        raise ValueError("a chart request names a compare or a select, not both")
    bound = bound_select(request, view)
    if isinstance(bound, ChartRefusal):
        return bound
    select, every = bound
    return replace(request, select=select, lists_every=every)


def _asked(
    request: ChartRequest, view: dict[str, Any], *, facts: _Known
) -> ChartRequest | ChartRefusal:
    """`request` with its compare and show bound into its select (`_bound`), or the
    refusal of what it asks (`_refused_as_asked`)."""
    bound = _bound(request, view)
    if isinstance(bound, ChartRefusal):
        return bound
    return _refused_as_asked(bound, view, facts=facts) or bound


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
    on (`harness.rolling_cards`), and for a view that states no coverage."""
    coverage = [str(label) for label in view.get("coverage") or []]
    if rolls or len(coverage) != 2:
        return None
    first, last = coverage
    if first == last or "/" in first:
        return _period_text(first), False
    return f"{first} to {last}", True


def _stated_text(request: ChartRequest, view: Mapping[str, Any]) -> str | None:
    """The periods a stated `window` names, as a title states them: its first
    and last label, or the periods back from the latest it counts when it ends
    at the latest; None for any other window, one with a single end
    included."""
    window = request.window or {}
    if (fixed := request.fixed_window) is not None:
        start, end = fixed
        if start is None or end is None:
            return None
        return _period_text(start) if start == end else f"{start} to {end}"
    start, end = window.get("start"), window.get("end")
    if not (isinstance(start, Mapping) and isinstance(end, Mapping)):
        return None
    if end.get("offset", 0) != 0 or not isinstance(offset := start.get("offset", 0), int):
        return None
    return _latest_text(1 - offset, view) if offset <= 0 else None


def _stated_period(
    request: ChartRequest,
    *,
    view: Mapping[str, Any],
    select: Mapping[str, Any],
    drawn: str | None,
    cut: TopMembers | None,
) -> tuple[str | None, dict[str, Any]]:
    """The period a card with a stated `window` states, and the window it is
    written with. A card drawn at one period inside a window of period labels
    states that period (`drawn`, the latest every series holds inside the
    window), whatever span the window names, so its title and its value agree;
    a cut one is pinned at the cut's period, which its suffix states, as
    `_card_period` pins it, so its bars are drawn at the period they were
    ranked at. Any other card states the window's periods (`_stated_text`),
    and is written with the window as stated."""
    assert request.window is not None
    at_one = drawn_at_one(request.type, select) and not request.relative
    if at_one and cut is not None:
        return None, {"start": cut.period, "end": cut.period}
    return (drawn if at_one else _stated_text(request, view)), dict(request.window)


def _card_period(
    request: ChartRequest,
    *,
    view: Mapping[str, Any],
    facts: _Known,
    select: dict[str, Any],
    cut: TopMembers | None,
    drawn: str | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """The period a card's title states, None when nothing can or a cut bar
    chart's suffix states it, and the window its intent names, None for none.

    A card counting `latest_periods` back states them as relative periods. A
    card drawing every period its frame covers states them (`_covered_range`):
    a line chart, a table, and a bar chart whose select lists no dimension,
    which apis draws as one bar a period. A bar chart
    whose select lists one is drawn at one period, the latest every selected
    series holds inside its window, and a stat card states the period of its
    value; on a frame of several periods both are read from the frame's rows
    (`drawn`, `harness.frame_rows.PlacementFacts.period_at`, None when they
    were not read) and the bar chart is pinned there, since without a window
    it moves when the frame gains a newer period. A cut bar chart is pinned at
    the cut's period, which its suffix states, and a cut line chart or table
    states its frame's periods beside it."""
    at_one = drawn_at_one(request.type, select)
    if request.latest_periods is not None:
        return _latest_text(request.latest_periods, view), latest_window(request.latest_periods)
    if cut is not None and at_one:
        return None, {"start": cut.period, "end": cut.period}
    covered = _covered_range(view, rolls=facts.rolls)
    if covered is None:
        return None, None
    text, several = covered
    if cut is not None:
        # The suffix states a frame of one period, the period the cut ranked at.
        return text if several else None, None
    if not (at_one and several):
        return text, None
    pinned = drawn is not None and request.type == "bar_chart"
    return drawn, {"start": drawn, "end": drawn} if pinned else None


def _reads_period(
    request: ChartRequest, select: Mapping[str, Any], view: Mapping[str, Any], *, facts: _Known
) -> bool:
    """Whether an uncut card drawing `select` states the period read from its
    frame's rows (`_card_period`), or a headline's change is checked against
    them (`_headline_change`)."""
    return drawn_at_one(request.type, select) and _reads_periods(request, view, facts=facts)


def _reads_values(request: ChartRequest, view: Mapping[str, Any], *, facts: _Known) -> bool:
    """Whether a stat card's values are read from its frame's rows, to check
    the change it states: one asked for a change whose basis is of period
    labels (`_label_basis`), on a frame of several periods."""
    if request.type != "stat_card" or request.change is None:
        return False
    covered = _covered_range(view, rolls=False)
    several = covered is None or covered[1]
    return several and _label_basis(request, facts=facts)


def _label_basis(request: ChartRequest, *, facts: _Known) -> bool:
    """Whether a stat card's change basis is of period labels (`_basis`): the one
    asked, the stated window's ends, or with neither, on a frame that does not
    roll, the period the card draws and the one before."""
    basis = (request.change or {}).get("basis")
    if basis is None and request.window is not None:
        # An end the window leaves out is counted from the latest.
        basis = [request.window.get("start"), request.window.get("end")]
    if basis is None:
        return not facts.rolls
    return not any(end is None or isinstance(end, Mapping) for end in basis)


def _reads_periods(request: ChartRequest, view: Mapping[str, Any], *, facts: _Known) -> bool:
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


def _headline_change(
    request: ChartRequest,
    select: Mapping[str, Any],
    read: PlacementFacts | None,
    window: dict[str, Any] | None,
    *,
    view: Mapping[str, Any],
    facts: _Known,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, ChangeDropped | None]:
    """The change a card states, the window it is written with, and why a
    change asked for is dropped (`ChangeDropped`), None when it is not.

    Only a stat card asked for a change states one, over the basis `_basis`
    gives. A basis of period labels is checked against the rows before the
    write (`_basis_dropped`); a basis that fails is dropped and the card
    states its value alone. A basis counted from the latest moves with the
    data and is written as asked, for the platform to judge."""
    asked = request.change
    if asked is None or request.type != "stat_card":
        return asked, window, None
    based = _basis(request, select, read, window, view=view, facts=facts)
    if isinstance(based, str):
        return None, window, based
    basis, drawn_over = based
    if any(isinstance(end, Mapping) for end in basis):
        return {**asked, "basis": list(basis)}, drawn_over, None
    labels = [str(end) for end in basis]
    covered = _covered_range(view, rolls=False)
    if covered is not None and not covered[1]:
        return None, window, "one_period"
    values = {} if read is None else read.values_at(select)
    if (dropped := _basis_dropped(labels, values)) is not None:
        return None, window, dropped
    return {**asked, "basis": labels}, drawn_over, None


def _basis(
    request: ChartRequest,
    select: Mapping[str, Any],
    read: PlacementFacts | None,
    window: dict[str, Any] | None,
    *,
    view: Mapping[str, Any],
    facts: _Known,
) -> tuple[list[Any], dict[str, Any] | None] | ChangeDropped:
    """A stat card's change basis and the window it is drawn over, or why it
    has none. The basis is the one asked, else the ends of the stated window,
    else on a frame that rolls the period before the latest and the latest,
    counted from the latest as the frame's periods are and with no window,
    else the period the card draws and the one before it, which the card is
    then drawn over."""
    asked = (request.change or {}).get("basis")
    if asked is not None:
        return list(asked), window
    if request.window is not None:
        return [
            request.window.get("start") or {"anchor": "latest", "offset": -1},
            request.window.get("end") or {"anchor": "latest", "offset": 0},
        ], window
    if facts.rolls:
        return [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}], window
    return _drawn_basis(select, read, view=view)


def _drawn_basis(
    select: Mapping[str, Any], read: PlacementFacts | None, *, view: Mapping[str, Any]
) -> tuple[list[Any], dict[str, Any] | None] | ChangeDropped:
    """The period a stat card draws and the one before it, as its basis and
    the window it is drawn over, or why it has none."""
    covered = _covered_range(view, rolls=False)
    if covered is not None and not covered[1]:
        return "one_period"
    drawn = None if read is None else read.period_at(select)
    if drawn is None:
        return "unread"
    before = previous_period(drawn)
    if before is None:
        return "no_earlier_period"
    return [before, drawn], {"start": before, "end": drawn}


def _basis_dropped(labels: list[str], values: Mapping[str, float]) -> ChangeDropped | None:
    """Why a basis of period `labels` is dropped against the series' `values`
    by period, None when it holds: each end read at the series' grain
    (`held_period`), at two periods, with a positive value at the first, which
    a percent change divides by."""
    if not values:
        return "unread"
    first, last = (held_period(label, values) for label in labels)
    if first is None or last is None:
        return "not_held"
    if first == last:
        return "one_period"
    return None if values[first] > 0 else "not_positive"


def _card_order(request: ChartRequest, cut: TopMembers | None) -> dict[str, str] | None:
    """The `order` a card's intent names: largest first on a chart cut to its
    largest members and on one asked to be ordered by value, and None on any
    other chart and on a stat card, which draws one value. A cut line chart or
    table ranks at the period the cut ranked at, the one its title names, since
    the platform's own choice among the drawn members can fall on another. A
    bar chart takes no period: a cut one is pinned to the cut's period by its
    window. An uncut chart names none, as neither its select nor its window
    fixes one period, and the platform ranks at the period where the most drawn
    series hold a value, the later on a tie."""
    if request.type == "stat_card" or (cut is None and not request.order_by_value):
        return None
    order = {"by": "value", "direction": "descending"}
    if cut is not None and request.type in {"line_chart", "table"}:
        order["period"] = cut.period
    return order


def _intent(
    request: ChartRequest,
    view: Mapping[str, Any],
    facts: _Known,
    *,
    select: dict[str, Any],
    cut: TopMembers | None,
    read: PlacementFacts | None,
) -> ChartIntent:
    drawn = None if read is None else read.period_at(select)
    if request.window is not None:
        period, window = _stated_period(request, view=view, select=select, drawn=drawn, cut=cut)
    else:
        period, window = _card_period(
            request, view=view, facts=facts, select=select, cut=cut, drawn=drawn
        )
    change, window, dropped = _headline_change(
        request, select, read, window, view=view, facts=facts
    )
    return ChartIntent(
        select=select,
        window=window,
        order=_card_order(request, cut),
        change=change,
        period=period,
        cut=cut,
        members=_members(request, cut),
        change_dropped=dropped,
    )


def _members(request: ChartRequest, cut: TopMembers | None) -> Members:
    """Why a card draws its members (`Members`), from the request's bound select
    before any narrowing: a cut; every member, the select leaving the dimension
    unbound or listing each (`lists_every`); else the members it lists, which a
    narrowing that reorders them keeps listed."""
    if cut is not None:
        return "cut"
    if request.lists_every:
        return "every"
    listed = any(isinstance(value, list) for value in request.select.values())
    return "listed" if listed else "every"


def _query(
    request: ChartRequest,
    view: dict[str, Any],
    facts: _Known,
    *,
    select: dict[str, Any],
    candidates: tuple[dict[str, Any], ...] | None,
) -> PlacementQuery:
    return PlacementQuery(
        type=request.type,
        select=select,
        view=view,
        candidates=candidates,
        cuts=not _moves(request, facts),
        periods=_reads_periods(request, view, facts=facts)
        or _reads_values(request, view, facts=facts),
        window=request.fixed_window,
        values=_reads_values(request, view, facts=facts),
        compare=request.compare,
    )


def _cut_of(placed: Placement, facts: _Known, query: PlacementQuery) -> Narrowed | Reads | None:
    """The cut `placed` gives, the read of the members' kinds it needs first,
    or None when it gives none."""
    read = placed.facts
    if read is None:
        return None
    if read.cut == Unranked("kinds_needed") and not facts.derived and not placed.kinds_tried:
        return Reads(query=query, kinds=True)
    return read.cut if isinstance(read.cut, Narrowed) else None


def decide(
    request: ChartRequest,
    view: dict[str, Any],
    facts: ChartFacts,
    placement: Placement,
    *,
    refused: Mapping[str, Any] | None = None,
    recut: Placement | None = None,
) -> ChartIntent | ChartRefusal | Reads | ReadsRolls | None:
    """The card `request` writes on a frame with `view`, its refusal, or the
    read it needs first; with `refused`, the platform's refusal of that card's
    write, the card to write in its place, or None to keep the refusal.

    A select of a shape the platform refuses is refused, and so is one listing
    more members of a dimension than the chart draws (`show_over_cap`): only an
    unbound dimension is cut. The platform refuses
    an empty select, so one that names every series is written for it, the
    first the frame's rows hold a value on throughout; a frame that cannot be
    read confirms none, and its refusal says so, and a view that states no
    dimensions gives nothing to write one from. A select dfo-apis certainly
    refuses for its series (`over_series_limit`) is cut to the largest members
    of its one multiplying dimension before the write; one no cut narrows is
    written as asked, since the platform judges only the asked select or a cut.
    A chart whose period moves with the data and whose one multiplying
    dimension counts more members than it draws is refused `show_over_cap`
    before the write, since no list of the largest follows the period. The
    cut ranks inside a stated window. The rows are read only when the card
    needs them: for the select written for `{}`, for that cut, for the period
    an uncut card states, or for a headline's change.

    After a refusal for a limit a cut meets (`cut_refused`), a card whose select
    was not cut is cut once to the largest members its frame ranks and written
    again, from the cut the first read planned or else from a read of its own
    (`recut`). A select listing no more distinct members of the dimension than
    the chart draws, or leaving it unbound where the view counts no more, is not
    cut, nor is a facet column, a chart whose period moves with the data, or a
    select with no one dimension that multiplies.

    Whether the frame rolls is read only when a rule needs it: `ChartFacts.rolls`,
    else `placement.rolls`, which a `ReadsRolls` read answers. A decision after the
    platform's refusal reads it from `placement`, the first write's reads, never
    from `recut`.
    """
    known = _Known(
        derived=facts.derived,
        known_rolls=facts.rolls if facts.rolls is not None else placement.rolls,
    )
    try:
        return _decide(request, view, known, placement, refused=refused, recut=recut)
    except _RollsUnread as unread:
        return ReadsRolls(fallback=unread.fallback)


def _decide(
    request: ChartRequest,
    view: dict[str, Any],
    facts: _Known,
    placement: Placement,
    *,
    refused: Mapping[str, Any] | None,
    recut: Placement | None,
) -> ChartIntent | ChartRefusal | Reads | None:
    asked = _asked(request, view, facts=facts)
    if isinstance(asked, ChartRefusal):
        return asked
    request = asked
    own = request.select
    candidates = None
    if own == {} and view.get("dimensions"):
        # `every_series_selects` keeps only selects whose shape passes
        # `select_binding_ok`.
        candidates = tuple(every_series_selects(type_=request.type, view=view))
        if not candidates:
            return ChartRefusal(
                refusal=empty_select_refusal(type_=request.type, view=view, unread=False),
                rule="no_covering_select",
            )
    query = _query(request, view, facts, select=own, candidates=candidates)
    over = functools.partial(over_series_limit, type_=request.type, view=view)
    if not placement.read and (
        candidates is not None
        or (over(select=own) and _cut_along(request, own, view, facts) is not None)
        or _reads_period(request, own, view, facts=facts)
        or _reads_values(request, view, facts=facts)
    ):
        return Reads(query=query)
    read = placement.facts
    base = own
    if read is not None and read.select is not None:
        base = read.select
    elif candidates is not None:
        return ChartRefusal(
            refusal=empty_select_refusal(type_=request.type, view=view, unread=read is None),
            rule="rows_unread" if read is None else "no_covering_select",
        )
    if refused is None:
        return _first_write(request, view, facts, placement, query=query, base=base)
    return _after_refusal(
        request, view, facts, placement, query=query, base=base, refused=refused, recut=recut
    )


def _moving_over_cap(
    request: ChartRequest, select: dict[str, Any], view: dict[str, Any], *, facts: _Known
) -> ChartRefusal | None:
    """The refusal of a chart whose period moves with the data (`pick_is_unfollowed`)
    and whose one multiplying dimension counts more members than it draws: the
    platform refuses the series, and no list of the largest follows the period, so it
    is refused before the write. None for any other chart."""
    if not _moves(request, facts):
        return None
    dimension = cut_dimension_of(select=select, view=view, compare=request.compare)
    if dimension is None or not over_draws(
        type_=request.type, select=select, view=view, dimension=dimension
    ):
        return None
    return _over_cap(request, view, dimension=dimension[0], listed=None)


def _first_write(
    request: ChartRequest,
    view: dict[str, Any],
    facts: _Known,
    placement: Placement,
    *,
    query: PlacementQuery,
    base: dict[str, Any],
) -> ChartIntent | ChartRefusal | Reads:
    """The card first written for `request`, whose select before any cut is
    `base`, or the read of the members' kinds its cut needs (`decide`)."""
    over = functools.partial(over_series_limit, type_=request.type, view=view)
    select, cut = base, None
    if (moving := _moving_over_cap(request, base, view, facts=facts)) is not None:
        return moving
    if over(select=base):
        narrowed = _cut_of(placement, facts, query)
        if isinstance(narrowed, Reads):
            return narrowed
        if narrowed is not None:
            select, cut = narrowed.select, narrowed.cut
        elif over(select=select):
            select = request.select
    return _intent(request, view, facts, select=select, cut=cut, read=placement.facts)


def _after_refusal(
    request: ChartRequest,
    view: dict[str, Any],
    facts: _Known,
    placement: Placement,
    *,
    query: PlacementQuery,
    base: dict[str, Any],
    refused: Mapping[str, Any],
    recut: Placement | None,
) -> ChartIntent | Reads | None:
    """The card written after the platform `refused` the first, or None to keep
    the refusal (`decide`)."""
    read = placement.facts
    dimension = read.dimension if read is not None else _cut_along(request, base, view, facts)
    if (
        dimension is None
        or over_series_limit(type_=request.type, select=base, view=view)
        or not cut_refused(request.type, refused)
        or dimension[1] <= chart_draws(type_=request.type, view=view)
    ):
        return None
    source, source_query = placement, query
    if recut is not None:
        source, source_query = recut, replace(query, select=base, candidates=None)
    elif read is None or read.cut is None:
        return Reads(query=replace(query, select=base, candidates=None))
    narrowed = _cut_of(source, facts, source_query)
    if narrowed is None or isinstance(narrowed, Reads):
        return narrowed
    return _intent(
        request, view, facts, select=narrowed.select, cut=narrowed.cut, read=source.facts
    )


# The most reads one decision asks for: the frame's rows, then the members'
# kinds with the rows once more.
MOST_READS = 2

# The refusal body of a decision that asked for more reads than `MOST_READS`, a
# fault inside DFO. It is written for Studio's model, which tells the user; `/mcp`
# words the refusal in its own sentence.
PLACEMENT_FAULT = (
    "DFO could not place this chart on its frame. This is a fault inside DFO, not "
    "in the call's arguments: drawing this chart again meets the same fault. Do not "
    "replace it with other data; tell the user this chart could not be shown."
)


class RowReader(Protocol):
    """How a surface reads a chart's frame for `decide_with_reads`: its rows under a
    `PlacementQuery` and its members' kind cells, each None when the read fails or
    runs out, and whether it rolls, which raises the surface's own refusal when that
    cannot be known."""

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None: ...

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None: ...

    async def rolls(self) -> bool: ...

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        """The exception types by which `rolls` refuses: a read withheld, or one
        that ran out of time. Any other exception is a fault."""
        ...


async def decide_with_reads(
    request: ChartRequest,
    view: dict[str, Any],
    facts: ChartFacts,
    placement: Placement,
    *,
    reader: RowReader,
    frame_ref: Mapping[str, Any],
    refused: Mapping[str, Any] | None = None,
) -> tuple[ChartIntent | ChartRefusal | None, Placement]:
    """`decide` of `request`, running each read it asks for through `reader`
    (`_placed`), with the reads' `Placement` the first write's decision gave,
    which a decision after the platform's `refused` starts from, the reads after
    it kept apart (`recut`). Both Studio's `make_charts` and `/mcp`'s `chart`
    decide through it.

    Whether the frame rolls is read once (`ReadsRolls`), kept on `placement`, and
    counts against no other bound. A read the reader refuses (`RowReader.refusals`)
    gives the ask's fallback when it has one, and otherwise its refusal goes up to the
    caller; any other exception is logged as a fault and raised. A decision that asks
    for more than `MOST_READS` row reads, or for the rolls read a second time, is a
    fault in `decide`: it is logged at ERROR, naming `frame_ref`, and refused
    `chart_not_drawn` (`reads_exhausted`)."""
    recut = None
    reads = 0
    rolls_read = placement.rolls is not None
    while True:
        decided = decide(request, view, facts, placement, refused=refused, recut=recut)
        if isinstance(decided, ReadsRolls):
            if rolls_read:
                logger.error(
                    "decide asked again whether %s rolls for a %s", frame_ref, request.type
                )
                return _reads_exhausted(), placement
            rolls_read = True
            try:
                answer = await reader.rolls()
            except reader.refusals:
                if decided.fallback is None:
                    raise
                return decided.fallback, placement
            except Exception:
                logger.exception("reading whether %s rolls failed", frame_ref)
                raise
            placement = replace(placement, rolls=answer)
            if recut is not None:
                recut = replace(recut, rolls=answer)
            continue
        if not isinstance(decided, Reads):
            return decided, placement
        if reads == MOST_READS:
            break
        reads += 1
        if refused is None:
            placement = await _placed(decided, placement, reader)
        else:
            recut = await _placed(decided, placement if recut is None else recut, reader)
    logger.error(
        "decide asked for more than %d reads of %s for a %s", MOST_READS, frame_ref, request.type
    )
    return _reads_exhausted(), placement


def _reads_exhausted() -> ChartRefusal:
    """The refusal of a decision that asked for more reads than it is given."""
    refusal = harness_refusal(code=HarnessCode.CHART_NOT_DRAWN, message=PLACEMENT_FAULT)
    return ChartRefusal(refusal=refusal, rule="reads_exhausted")


async def _placed(reads: Reads, prior: Placement, reader: RowReader) -> Placement:
    """What `reads` gives: one read of the frame's rows, or the members' kinds and
    one read with them, kept beside what `prior` already holds, whether the frame
    rolls included. A kind read, or the read after it, that fails leaves `prior`'s
    facts, marked as having asked."""
    if not reads.kinds:
        return replace(prior, facts=await reader.rows(reads.query), read=True)
    tried = replace(prior, kinds_tried=True)
    kinds = await reader.kinds()
    if kinds is None:
        return tried
    facts = await reader.rows(replace(reads.query, kinds=kinds))
    if facts is None:
        return tried
    return replace(prior, facts=facts, read=True, kinds_tried=True)
