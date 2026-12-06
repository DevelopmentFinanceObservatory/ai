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

Every card whose rows it counted is held within the chart limits it is given
(`harness.chart_binding.ChartLimits`): a chart over them is cut to its largest
members, or refused before the write. The caller words the result: titles,
notes and which card on the canvas already draws it stay with it.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Literal, Protocol, get_args

from common.reading.lists import joined
from dfo_analysis_engine.place_type import TYPED_ROLES, kind_column, type_column
from dfo_frame_grammar import FrameError, count_periods
from dfo_frame_grammar.grammar import TimeGrain, parse_time_period
from dfo_spec_kit.units import Percent, RelativeChange, parse_unit

from harness.cards.charts.binding import (
    ChartLimits,
    Over,
    SeriesCount,
    TopMembers,
    chart_draws,
    compares_members,
    cut_dimension_of,
    dimension_count,
    distinct_count,
    empty_select_refusal,
    every_series_selects,
    frame_span,
    held_period,
    is_facet,
    over_limits,
    period_inside,
    pick_is_unfollowed,
    select_binding_ok,
    series_bound,
    window_period_bound,
    window_periods,
)
from harness.cards.frames.rows import (
    Narrowed,
    PlacementFacts,
    PlacementQuery,
    Unranked,
    drawn_at_one,
)
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.wire.frames import ErrorCode

logger = logging.getLogger(__name__)

type ChartType = Literal["line_chart", "bar_chart", "stat_card", "table"]


@dataclass(frozen=True)
class Order:
    """An order of a chart's members by value: its `direction`, and the `period` it
    ranks at, None for the platform's own choice."""

    direction: Literal["ascending", "descending"]
    period: str | None = None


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
    ranks them. `change` is the change a headline states beside its value; one with no `basis` compares
    the window's ends, on a frame that rolls the period before the latest and
    the latest, or else the period the card draws and the one before it
    (`_basis_of`).

    A value `show` or a `select` list repeats is held once, at its first place: the
    platform stores a select's lists without repeats and resolves a repeated value to
    one series (`harness.chart_binding.distinct_count`), so the count the caps judge and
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
    are the same when their JSON is (`harness.chart_binding.distinct_count`)."""
    seen: dict[str, Any] = {}
    for value in values:
        seen.setdefault(json.dumps(value, sort_keys=True), value)
    return list(seen.values())


@dataclass(frozen=True, kw_only=True)
class ChartFacts:
    """What is known of a chart's frame without its rows: whether its periods
    move with the data (`rolls`), None when that is known only from a read
    `decide` asks for (`ReadsRolls`), and whether a cut of a typed role whose rows
    carry no kinds can read them (`reads_kinds`, `harness.frame_rows.reads_kinds`):
    not on a frame dfo-apis' analysis runner computed, nor on a dataset frame whose
    own retrieval cannot be minted again. None when that is known only from a read
    `decide` asks for (`ReadsKinds`), as a surface states it whose answer reads the
    frame's mint record."""

    rolls: bool | None = None
    reads_kinds: bool | None = True


@dataclass(frozen=True, kw_only=True)
class Placement:
    """What the reads of a chart's frame gave so far: the facts of the latest
    read, None when none ran or it failed; whether a read ran; and whether the
    members' kinds were asked for, so a cut that still lacks them gives none;
    and whether the frame rolls, as a `ReadsRolls` read answered it, and whether its
    members' kinds can be read, as a `ReadsKinds` read answered it, each None
    before."""

    facts: PlacementFacts | None = None
    read: bool = False
    kinds_tried: bool = False
    rolls: bool | None = None
    reads_kinds: bool | None = None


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
    the period drawn widens `window` to its basis (`_headline_change`), and the card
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
# members its select lists as asked; or the largest, cut to what it draws.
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
    its list left out may be cut to the largest members (`_cuts_without_list`);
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
# find one;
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
class _Known:
    """What `decide` knows of the frame: whether its members' kinds can be read and
    whether it rolls, each as `ChartFacts` states it or else as a `ReadsKinds` or
    `ReadsRolls` read answered it (`Placement`). Reading either before it is known
    raises `_KindsUnknown` or `_RollsUnread`, so no rule acts on an unread value."""

    known_reads_kinds: bool | None
    known_rolls: bool | None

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


def _moves(request: ChartRequest, facts: _Known) -> bool:
    """Whether the chart's period moves with the data: it counts from the
    latest, or its frame rolls, read only when the request does not decide it
    (`pick_is_unfollowed`)."""
    return request.relative or pick_is_unfollowed(rolling=facts.rolls)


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
    limits: ChartLimits,
    cuts: bool = False,
    cap: int | None = None,
    counted: SeriesCount | None = None,
) -> ChartRefusal:
    cap = _draws(request, view, limits=limits, counted=counted) if cap is None else cap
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
    request: ChartRequest,
    view: dict[str, Any],
    *,
    facts: _Known,
    limits: ChartLimits,
    check_lists: bool = True,
    counted: SeriesCount | None = None,
) -> ChartRefusal | None:
    """The refusal of a select of a shape the platform refuses
    (`select_binding_ok`), or, with `check_lists`, of one listing more
    distinct members of a dimension than the chart draws (`_draws`, over the
    periods `counted` read once the rows are read); None for any other."""
    issue = select_binding_ok(type_=request.type, select=request.select, view=view)
    if issue is not None:
        return ChartRefusal(refusal=issue, rule="select_shape")
    if not check_lists:
        return None
    cap = _draws(request, view, limits=limits, counted=counted)
    for name, value in request.select.items():
        if isinstance(value, list) and (listed := distinct_count(value)) > cap:
            try:
                cuts = _cuts_without_list(request, view, dimension=name, facts=facts, limits=limits)
            except (_RollsUnread, _KindsUnknown) as unread:
                # The refusal stands whatever the frame does; only its offer to
                # leave the list out depends on it, so it is withheld unread.
                fallback = _over_cap(
                    request, view, dimension=name, listed=listed, limits=limits, counted=counted
                )
                raise type(unread)(fallback) from None
            return _over_cap(
                request,
                view,
                dimension=name,
                listed=listed,
                limits=limits,
                cuts=cuts,
                counted=counted,
            )
    return None


def _cuts_without_list(
    request: ChartRequest,
    view: dict[str, Any],
    *,
    dimension: str,
    facts: _Known,
    limits: ChartLimits,
) -> bool:
    """Whether `request` with its list of `dimension` left out, its `show` dropped
    or the dimension left unbound, may be cut to the largest members: its period
    does not move (`pick_is_unfollowed`), the cut resolver names a dimension for
    the select it binds (`cut_dimension_of`), and, on a frame whose members' kinds
    cannot be read (`ChartFacts.reads_kinds`), the view lists the kind or type column
    of that dimension when it is a typed role (`_typed`), so `plan_cut` would not refuse
    the cut `kinds_needed`."""
    if request.show is not None:
        bound = _bound(
            replace(request, select={}, show=None, lists_every=False), view, limits=limits
        )
    else:
        select = {name: value for name, value in request.select.items() if name != dimension}
        bound = replace(request, select=select)
    if isinstance(bound, ChartRefusal):
        return False
    cut = cut_dimension_of(select=bound.select, view=view, compare=bound.compare)
    if cut is None:
        return False
    # Whether the kinds can be read is asked only of a typed role whose view lists
    # no kind or type column, the one cut it decides.
    if cut[0] in TYPED_ROLES and not _typed(view, cut[0]) and not facts.reads_kinds:
        return False
    # Last, so whether the frame rolls is read only when it decides the answer.
    return not _moves(request, facts)


def _typed(view: Mapping[str, Any], role: str) -> bool:
    """Whether `view` lists the kind or type column of `role`, whose cells a cut of
    that role ranks by without a kinds read (`harness.chart_binding.member_cells`)."""
    names = {kind_column(role), type_column(role)}
    return any(
        isinstance(dim, dict) and dim.get("name") in names for dim in view.get("dimensions") or []
    )


def bound_select(
    request: ChartRequest, view: Mapping[str, Any], *, limits: ChartLimits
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
        return _headline_select(request, view, limits=limits)
    if show is not None:
        return {compare: list(show)}, False
    dim = dims.get(compare) or {}
    values = list(dim.get("values") or [])
    total = dimension_count(dim)
    if (
        not dim.get("truncated")
        and len(values) == total
        and total <= _draws(request, view, limits=limits)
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
        cap = _draws(request, view, limits=limits)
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
    request: ChartRequest, view: Mapping[str, Any], *, limits: ChartLimits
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
        return _over_cap(request, view, dimension=compare, listed=listed, limits=limits, cap=1)
    return {compare: show[0]}, False


def _bound(
    request: ChartRequest, view: Mapping[str, Any], *, limits: ChartLimits
) -> ChartRequest | ChartRefusal:
    """`request` with the select its `compare` and `show` ask for bound in
    (`bound_select`), or its refusal; a request naming no compare as it is."""
    if request.compare is None:
        return request
    if request.select:
        raise ValueError("a chart request names a compare or a select, not both")
    bound = bound_select(request, view, limits=limits)
    if isinstance(bound, ChartRefusal):
        return bound
    select, every = bound
    return replace(request, select=select, lists_every=every)


def _asked(
    request: ChartRequest,
    view: dict[str, Any],
    *,
    facts: _Known,
    limits: ChartLimits,
    check_lists: bool = True,
) -> ChartRequest | ChartRefusal:
    """`request` with its compare and show bound into its select (`_bound`), or the
    refusal of what it asks (`_refused_as_asked`), its lists checked against
    the cap only with `check_lists`."""
    bound = _bound(request, view, limits=limits)
    if isinstance(bound, ChartRefusal):
        return bound
    if (settled := _bar_settled_refusal(bound, view)) is not None:
        return settled
    refused = _refused_as_asked(bound, view, facts=facts, limits=limits, check_lists=check_lists)
    return refused or bound


def _bar_settled_refusal(bound: ChartRequest, view: dict[str, Any]) -> ChartRefusal | None:
    """The refusal of a `bound` request (`_bound`) for a bar chart of one series on a
    frame of one span, when the view's bound on its series settles it with no rows read
    (`_one_span_bar`)."""
    if (
        _one_span_bar(bound, bound.select, view)
        and series_bound(select=bound.select, view=view) == 1
    ):
        return _span_type_refusal(bound.type, view=view)
    return None


def _deferred_list_check(request: ChartRequest, view: Mapping[str, Any]) -> bool:
    """Whether a table's lists are checked against its cap only once its rows
    are read: a table whose periods the rows count again (`_recount_window`),
    so its cap is sized over the periods dfo-apis counts and a list cut to it
    passes."""
    return (
        request.type == "table"
        and not view.get("selects_per_period")
        and _recount_window(request, view) is not None
    )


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
    if first == last:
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

    A card drawing every period its frame covers states them (`_covered_range`):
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


type _Basis = _Relative | _Labels | _Drawn | _Dropped


def _latest_ends() -> list[dict[str, Any]]:
    """The period before the latest and the latest, counted from the latest."""
    return [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}]


def _basis_of(request: ChartRequest, view: Mapping[str, Any], facts: _Known) -> _Basis | None:
    """The basis of the change a stat card states, chosen once before any read,
    which decides what is read for it (`_query`); None for a card asked for no
    change. The basis is the one asked, else the ends of the stated window, an
    end it leaves out counted from the latest, else on a frame that rolls the
    period before the latest and the latest, else the period the card draws and
    the one before it. A basis counted from the latest is written as asked, and
    dropped when its two ends are one period, as the window of the latest period
    alone gives; one of period labels, or of the period drawn, is checked against
    the series' values, and dropped outright on a frame covering one period. On a frame of
    one span (`frame_span`) any basis is dropped before whether the frame rolls
    is read: nothing counts from the span and no period comes before it."""
    if request.type != "stat_card" or request.change is None:
        return None
    if frame_span(view) is not None:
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
    covered = _covered_range(view, rolls=False)
    if covered is not None and not covered[1]:
        return _Dropped(reason="one_period")
    if ends is None:
        return _Drawn()
    return _Labels(labels=[str(end) for end in ends])


def _reads_values(basis: _Basis | None) -> bool:
    """Whether a stat card's values are read from its frame's rows to check the
    change its `basis` states."""
    return isinstance(basis, _Labels | _Drawn)


def _asked_change(
    request: ChartRequest,
    basis: _Basis | None,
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


def _headline_change(
    asked: dict[str, Any] | None,
    basis: _Basis | None,
    select: Mapping[str, Any],
    read: PlacementFacts | None,
    window: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, ChangeDropped | None]:
    """The change a card `asked` for (`_asked_change`) states over its `basis`
    (`_basis_of`), the window it is written with, and why the change is dropped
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
    `harness.studio_edit`)."""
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


def _card_order(
    request: ChartRequest, cut: TopMembers | None, view: Mapping[str, Any]
) -> dict[str, str] | None:
    """The `order` a card's intent names: None on a stat card, which draws one value.
    A chart cut to its largest members is ranked largest first, whatever the request
    asks; a cut line chart or table ranks at the period the cut ranked at, the one its
    title names, since the platform's own choice among the drawn members can fall on
    another. Any other chart is ranked as `request.order` asks, at its period on a line
    chart or table; None names no order. A bar chart takes no period: a cut or pinned
    one is held at its period by its window. Without a period the platform ranks at
    the period where the most drawn series hold a value, the later on a tie; on a
    frame of one span (`frame_span`) that is the span, so an order's period is
    dropped there, since any other refuses."""
    if request.type == "stat_card":
        return None
    at_period = request.type in {"line_chart", "table"}
    if cut is not None:
        order = {"by": "value", "direction": "descending"}
        if at_period:
            order["period"] = cut.period
        return order
    if request.order is None:
        return None
    order = {"by": "value", "direction": request.order.direction}
    if at_period and request.order.period is not None and frame_span(view) is None:
        order["period"] = request.order.period
    return order


def _intent(
    request: ChartRequest,
    view: Mapping[str, Any],
    facts: _Known,
    *,
    basis: _Basis | None,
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
    asked = _asked_change(request, basis, view, select, read)
    change, changed_window, dropped = _headline_change(asked, basis, select, read, window)
    return ChartIntent(
        select=select,
        window=changed_window,
        order=_card_order(request, cut, view),
        change=change,
        period=period,
        cut=cut,
        members=_members(request, cut),
        asked_change=asked,
        change_dropped=dropped,
        unchanged_window=window,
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


def _periods(request: ChartRequest, view: Mapping[str, Any]) -> int | None:
    """The periods each series of `request` draws (`window_periods`) by the
    view alone: over its stated window, or else every period its frame
    covers. None when the view cannot count them: a window with one end
    counted from the latest, whose anchor the rows give. On a day frame it is
    the least the window can count (`_period_range`)."""
    return window_periods(_drawn_window(request), view)


def _period_range(request: ChartRequest, view: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """The least and the most periods `request`'s window can draw before its
    frame's rows are read: the view's count (`_periods`), and its upper bound
    (`window_period_bound`), above it on a day frame, which may hold days the
    calendar lacks, and for a window with one end counted from the latest.
    Either is None when it cannot be counted."""
    return _periods(request, view), window_period_bound(_drawn_window(request), view)


def _recount_window(request: ChartRequest, view: Mapping[str, Any]) -> dict[str, Any] | None:
    """The window the rows' read counts again (`PlacementQuery.recount`): the
    window `request` draws when its periods are not the view's count, on a
    day frame or with one end counted from the latest. None for any other,
    and for a window with both ends counted from the latest, whose periods
    are its offsets' span whatever the frame holds."""
    window = _drawn_window(request)
    relative = [isinstance(end, Mapping) for end in window.values()]
    if any(relative):
        return window if not all(relative) or len(relative) == 1 else None
    if view.get("period_grain") != "day":
        return None
    least, most = _period_range(request, view)
    return window if least is not None and most is not None and least != most else None


def _drawn_window(request: ChartRequest) -> dict[str, Any]:
    """The window `request` draws: its stated window, or empty for every
    period its frame covers."""
    return dict(request.window or {})


def _draws(
    request: ChartRequest,
    view: Mapping[str, Any],
    *,
    limits: ChartLimits,
    counted: SeriesCount | None = None,
) -> int:
    """The most series `request` draws under `limits` over the periods its
    table's rows are counted by (`_table_periods`, the `counted` periods once
    its rows are read), which sizes its cut and every cap its refusals
    state."""
    return chart_draws(
        type_=request.type,
        periods=_table_periods(request, view, counted=counted),
        limits=limits,
    )


def _table_periods(
    request: ChartRequest, view: Mapping[str, Any], *, counted: SeriesCount | None = None
) -> int | None:
    """The periods a table of `request` draws for each series, by which its rows
    are counted: the periods `counted` read from the frame's rows, else the
    most its window can draw before the read (`_period_range`), so a cap sized
    by them passes. None for any other chart, and for a table on a frame
    whose view states it keeps a selection in each period
    (`selects_per_period`), whose rows dfo-apis counts by the points that
    selection kept (`_kept_window`), so no series count sizes its rows."""
    if request.type != "table" or view.get("selects_per_period"):
        return None
    if counted is not None and counted.periods is not None:
        return counted.periods
    return _period_range(request, view)[1]


def _query(
    request: ChartRequest,
    view: dict[str, Any],
    facts: _Known,
    *,
    basis: _Basis | None,
    select: dict[str, Any],
    candidates: tuple[dict[str, Any], ...] | None,
    limits: ChartLimits | None,
    table_periods: int | None,
) -> PlacementQuery:
    return PlacementQuery(
        type=request.type,
        select=select,
        view=view,
        candidates=candidates,
        cuts=not _moves(request, facts),
        periods=_reads_periods(request, view, facts=facts) or _reads_values(basis),
        window=request.fixed_window,
        values=_reads_values(basis),
        compare=request.compare,
        limits=limits,
        table_periods=table_periods,
        kept_window=_kept_window(request, view),
        recount=_recount_window(request, view) if limits is not None else None,
    )


def _kept_window(request: ChartRequest, view: Mapping[str, Any]) -> dict[str, Any] | None:
    """The window a table's rows are counted over as the points kept, on a
    frame whose view states it keeps a selection in each period
    (`selects_per_period`): the window the card is written with
    (`_drawn_window`), empty for the frame's whole coverage. None for any
    other chart."""
    if request.type != "table" or not view.get("selects_per_period"):
        return None
    return _drawn_window(request)


def _cut_of(placed: Placement, facts: _Known, query: PlacementQuery) -> Narrowed | Reads | None:
    """The cut `placed` gives, the read of the members' kinds it needs first,
    or None when it gives none."""
    read = placed.facts
    if read is None:
        return None
    # A frame not yet known to read kinds is asked for them: the read finds out.
    reads = facts.known_reads_kinds is not False
    if read.cut == Unranked("kinds_needed") and reads and not placed.kinds_tried:
        return Reads(query=query, kinds=True)
    return read.cut if isinstance(read.cut, Narrowed) else None


def _over_limits(type_: str, count: SeriesCount | None, limits: ChartLimits) -> Over | None:
    """The chart limit a `type_` chart whose rows gave `count` passes
    (`harness.chart_binding.over_limits`), the one test of a chart's series
    and rows against its limits: the read-skip bound before a read, the exact
    count after it. None within them, or with no count."""
    return over_limits(type_, count, limits)


def _counted(request: ChartRequest, facts: _Known) -> bool:
    """Whether the series of `request` are counted from its frame's rows. A
    window counted from the latest on a frame that rolls is resolved by
    dfo-apis against the frame's anchor, which may drop listed values from the
    select it resolves, so such a chart is written as asked."""
    return not (request.relative and facts.rolls)


def _bound_passes(
    request: ChartRequest,
    selects: tuple[dict[str, Any], ...],
    view: Mapping[str, Any],
    *,
    limits: ChartLimits,
    table_periods: int | None,
) -> bool:
    """Whether the bound on the series of any of `selects` (`series_bound`), and
    a table's rows by it, passes a limit, so the chart's rows are counted."""
    for select in selects:
        bound = series_bound(select=select, view=view)
        rows = None if table_periods is None else bound * table_periods
        if _over_limits(request.type, SeriesCount(series=bound, rows=rows), limits) is not None:
            return True
    return False


def decide(
    request: ChartRequest,
    view: dict[str, Any],
    facts: ChartFacts,
    placement: Placement,
    *,
    limits: ChartLimits,
) -> ChartIntent | ChartRefusal | Reads | ReadsRolls | ReadsKinds | None:
    """The card `request` writes on a frame with `view`, its refusal, or the
    read it needs first.

    A select of a shape the platform refuses is refused, and so is one listing
    more members of a dimension than the chart draws (`show_over_cap`): only an
    unbound dimension is cut. The platform refuses an empty select, so one that
    names every series is written for it, the first the frame's rows hold a
    value on throughout; a frame that cannot be read confirms none, and its
    refusal says so, and a view that states no dimensions gives nothing to write
    one from.

    The series of a select, and a table's rows over its window, are counted
    from the frame's rows as dfo-apis resolves them (`count_series`) when the
    view's bound on them passes a limit of `limits` (`series_bound`). A chart
    counted over its limits (`_over_limits`) is cut to the largest members of
    its one multiplying dimension before the write, inside a stated window, or
    refused when no cut narrows it (`_over_limit_refusal`); a select the rows
    hold no row of is refused (`matches_no_row`). A chart whose rows
    were not read, or whose window counted from the latest falls on a frame that
    rolls (`_counted`), is written as asked. A window of more periods than one
    series draws is refused (`points_over_limit`). The rows are read only when
    the card needs them: for the select written for `{}`, for that count, for
    the period an uncut card states, or for a headline's change. A window
    whose periods the view cannot count (`_recount_window`), on a day frame
    that may hold days the calendar lacks or with one end counted from the
    latest, is counted from the rows only when the most periods it can draw
    could pass a limit (`_period_range`); a table's lists are then checked
    against the cap those periods give (`_deferred_list_check`), and a window
    refused unread states the least it can draw.

    A frame whose rows all cover one span (`frame_span`) holds one period, and every
    rule reads it so: a line chart, and a bar chart listing no dimension that draws
    one series, are refused (`one_span`), the latter from its rows' count unless the
    view's bound settles it; a window holding the whole span is written as none and
    marked dropped (`_held_window`), and one holding only part of it, or none, is refused; a
    headline's change is dropped (`one_period`); and an order states no period.

    Whether the frame rolls is read only when a rule needs it: `ChartFacts.rolls`,
    else `placement.rolls`, which a `ReadsRolls` read answers. Whether its members'
    kinds can be read likewise: `ChartFacts.reads_kinds`, else
    `placement.reads_kinds`, which a `ReadsKinds` read answers; a cut that needs the
    kinds before that is known asks for them, and the read finds out.
    """
    held = _held_window(request, view)
    if isinstance(held, ChartRefusal):
        # A bar chart its view's bound settles as one series is refused for its type
        # before its window, so one retry mends both.
        bound = _bound(request, view, limits=limits)
        if isinstance(bound, ChartRefusal):
            return bound
        return _bar_settled_refusal(bound, view) or held
    request, window_dropped = held
    known = _Known(
        known_reads_kinds=(
            facts.reads_kinds if facts.reads_kinds is not None else placement.reads_kinds
        ),
        known_rolls=facts.rolls if facts.rolls is not None else placement.rolls,
    )
    try:
        decided = _decide(request, view, known, placement, limits=limits)
    except _RollsUnread as unread:
        return ReadsRolls(fallback=unread.fallback)
    except _KindsUnknown as unknown:
        assert unknown.fallback is not None  # raised only through a cut offer, which carries it
        return ReadsKinds(fallback=unknown.fallback)
    if isinstance(decided, ChartIntent) and window_dropped is not None:
        return replace(decided, window_dropped=window_dropped)
    return decided


def _decide(
    request: ChartRequest,
    view: dict[str, Any],
    facts: _Known,
    placement: Placement,
    *,
    limits: ChartLimits,
) -> ChartIntent | ChartRefusal | Reads | None:
    # A table whose periods the rows count again states the members it lists
    # over the cap those periods give only once they are read.
    deferred = _deferred_list_check(request, view)
    asked = _asked(request, view, facts=facts, limits=limits, check_lists=not deferred)
    if isinstance(asked, ChartRefusal):
        return asked
    request = asked
    own = request.select
    # A bar chart listing no dimension on a span frame whose view's bound leaves it
    # more than one series is refused only once its rows count one (`_first_write`).
    span_bar = _one_span_bar(request, own, view)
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
    table_periods = _table_periods(request, view)
    least, most = _period_range(request, view)
    # A table's rows are at most its series times the most periods its window
    # can draw, on a frame keeping a selection in each period too.
    bound_periods = most if request.type == "table" else None
    # The rows are read for a window's periods only when the view cannot count
    # them (`_recount_window`) and the most they can be could pass the points
    # one series draws, while the least the view counts does not.
    points_unsure = _recount_window(request, view) is not None and (
        most is None
        or (
            most > limits.points_per_series and (least is None or least <= limits.points_per_series)
        )
    )
    # Whether the frame rolls is read last, only for a chart one of those
    # bounds sends to a count.
    counts = (
        points_unsure
        or span_bar
        or _bound_passes(
            request, candidates or (own,), view, limits=limits, table_periods=bound_periods
        )
    ) and _counted(request, facts)
    basis = _basis_of(request, view, facts)
    query = _query(
        request,
        view,
        facts,
        basis=basis,
        select=own,
        candidates=candidates,
        limits=limits if counts else None,
        table_periods=table_periods,
    )
    if not placement.read and (
        candidates is not None
        or counts
        or _reads_period(request, own, view, facts=facts)
        or _reads_values(basis)
    ):
        return Reads(query=query)
    read = placement.facts
    if deferred and read is not None:
        refused = _refused_as_asked(
            request, view, facts=facts, limits=limits, counted=read.count_at(own)
        )
        if refused is not None:
            return refused
    base = own
    if read is not None and read.select is not None:
        base = read.select
    elif candidates is not None:
        return ChartRefusal(
            refusal=empty_select_refusal(type_=request.type, view=view, unread=read is None),
            rule="rows_unread" if read is None else "no_covering_select",
        )
    return _first_write(
        request, view, facts, placement, query=query, basis=basis, base=base, limits=limits
    )


def _first_write(
    request: ChartRequest,
    view: dict[str, Any],
    facts: _Known,
    placement: Placement,
    *,
    query: PlacementQuery,
    basis: _Basis | None,
    base: dict[str, Any],
    limits: ChartLimits,
) -> ChartIntent | ChartRefusal | Reads:
    """The card first written for `request`, whose select before any cut is
    `base`, its refusal, or the read of the members' kinds its cut needs
    (`decide`). The select it writes, cut or not, is counted once more, and
    the limits are checked in dfo-apis' order (`candidate._draw` in
    dfo-data-tools): the series, the periods of each series, then a table's
    rows."""
    read = placement.facts
    select, cut = base, None
    count = None if read is None else read.count_at(base)
    if (refused := _count_refused(request, view, base=base, count=count)) is not None:
        return refused
    if (over := _over_limits(request.type, count, limits)) is not None:
        narrowed = _cut_of(placement, facts, query)
        if isinstance(narrowed, Reads):
            return narrowed
        if narrowed is not None:
            assert read is not None
            select, cut = narrowed.select, narrowed.cut
            count = read.count_at(select)
            over = _over_limits(request.type, count, limits)
    if over is not None and over.limit != "MAX_TABLE_ROWS":
        assert count is not None
        return _over_limit_refusal(
            request,
            view,
            facts,
            count=count,
            over=over,
            query=query,
            limits=limits,
        )
    intent = _intent(request, view, facts, basis=basis, select=select, cut=cut, read=read)
    points, at_least = _drawn_points(request, intent, view, read=read, count=count)
    if points is not None and points > limits.points_per_series:
        return _points_refusal(points, limits=limits, at_least=at_least)
    if over is not None:
        assert count is not None
        return _over_limit_refusal(
            request,
            view,
            facts,
            count=count,
            over=over,
            query=query,
            limits=limits,
        )
    return intent


def _drawn_points(
    request: ChartRequest,
    intent: ChartIntent,
    view: Mapping[str, Any],
    *,
    read: PlacementFacts | None,
    count: SeriesCount | None,
) -> tuple[int | None, bool]:
    """The periods each series of the card `intent` writes draws, and whether
    that is only the least they can be. A count from the frame's rows states
    them for the window `request` draws (`SeriesCount.periods`); otherwise
    the intent's window is counted over the frame's periods when read, or by
    the view (`window_periods`), the least a window the rows would count
    again can draw (`_recount_window`)."""
    if count is not None and count.periods is not None and intent.window == _written(request):
        return count.periods, False
    observed = frozenset() if read is None else read.observed
    points = window_periods(intent.window, view, observed=observed)
    unsure = not observed and _recount_window(request, view) is not None
    return points, unsure


def _written(request: ChartRequest) -> dict[str, Any] | None:
    """The window `request` is written with as asked: its stated window, None
    for none."""
    return None if request.window is None else dict(request.window)


def _multiplying_advice(counts: Mapping[str, int], *, listed: int, kept: str | None) -> str:
    """What brings a chart within `listed` series, given each multiplying
    dimension's count of series values (`counts`), as dfo-apis words it
    (`multiplying_advice` in dfo-data-tools' `assembler/resolve.py`): every
    other multiplying dimension bound to one value, and `kept`, the one
    dimension the chart lists, to at most `listed` values when it holds more.
    With no list, two or more multiplying dimensions are told to bind all but
    one. With none, fewer series are named. Dimensions are named with their
    counts, fewest first."""
    multiplying = sorted(
        ((name, count) for name, count in counts.items() if count > 1),
        key=lambda factor: (factor[1], factor[0]),
    )
    named = {name: f"{name} ({count} values)" for name, count in multiplying}
    if not named:
        return f"name at most {listed} series"
    if kept in named:
        others = [text for name, text in named.items() if name != kept]
        if not others:
            return f"{named[kept]} is the series dimension; bind it to at most {listed} values"
        trim = f", and list at most {listed} of its values" if counts[kept] > listed else ""
        return f"bind {joined(others)} to one value, keeping {named[kept]} as the series{trim}"
    if len(named) == 1:
        (only,) = named.values()
        return f"{only} is the series dimension; bind it to at most {listed} values"
    return (
        f"{joined(list(named.values()))} multiply; bind all but one of them to one value, and "
        f"the other to at most {listed} values"
    )


def _over_limit_refusal(
    request: ChartRequest,
    view: dict[str, Any],
    facts: _Known,
    *,
    count: SeriesCount,
    over: Over,
    query: PlacementQuery,
    limits: ChartLimits,
) -> ChartRefusal:
    """The refusal of a chart counted `over` a limit that no cut narrows, before
    the write. Every cap it states is sized over the periods `count` read
    from the frame's rows, so a chart rewritten to the cap passes. Its one multiplying dimension, as its rows count them: listed by
    the caller, `listed_over_cap`; left unbound on a period that moves with the
    data, `moving_over_cap`; left unbound otherwise, `uncut_over_cap`, each
    `show_over_cap`. Several multiplying dimensions, or a facet, `over_limit`,
    `chart_over_limit`, with each multiplying dimension's count and the one
    kept as the series (`kept`): the caller's compare when it multiplies, else
    the one dimension it lists, worded as dfo-apis words its advice. A
    table's rows are told the series or the periods that fit, as dfo-apis'
    `_check_table_rows` words them; on a frame keeping a selection in each
    period, where the rows are the points kept, to bind fewer series or
    narrow the window, `over_limit` whatever multiplies."""
    multiplying = count.multiplying
    listed = (
        []
        if request.lists_every
        else [
            name
            for name, value in request.select.items()
            if isinstance(value, list) and distinct_count(value) > 1
        ]
    )
    kept_rows = over.limit == "MAX_TABLE_ROWS" and query.table_periods is None
    if len(multiplying) == 1 and not kept_rows and not is_facet(name := next(iter(multiplying))):
        if name in listed:
            return _over_cap(
                request,
                view,
                dimension=name,
                listed=distinct_count(request.select[name]),
                limits=limits,
                counted=count,
            )
        uncut = _uncut_over_cap(
            request,
            view,
            dimension=name,
            members=multiplying[name],
            limits=limits,
            counted=count,
        )
        try:
            moves = _moves(request, facts)
        except _RollsUnread:
            raise _RollsUnread(uncut) from None
        if moves:
            return _over_cap(
                request, view, dimension=name, listed=None, limits=limits, counted=count
            )
        return uncut
    if request.compare in multiplying:
        kept = request.compare
    else:
        kept = listed[0] if len(listed) == 1 else None
    fit = _draws(request, view, limits=limits, counted=count)
    advice = _multiplying_advice(multiplying, listed=fit, kept=kept)
    if kept_rows:
        drawn = (
            f"A table of this selection keeps {over.count} rows over {count.series} series, "
            f"more than the {over.cap} it draws at most"
        )
        advice = "bind fewer series or narrow the window"
    elif over.limit == "MAX_TABLE_ROWS":
        periods = max(1, over.cap // count.series)
        drawn = (
            f"A table of this selection draws {count.series} series over "
            f"{_table_periods(request, view, counted=count)} periods, {over.count} rows, "
            f"more than the {over.cap} it "
            "draws at most"
        )
        advice = (
            f"bind the select to at most {fit} series over these periods, or narrow the "
            f"window to at most {periods} periods"
            if len(multiplying) < 2
            else f"{advice}, or narrow the window to at most {periods} periods"
        )
    else:
        drawn = (
            f"A {request.type} of this selection draws {over.count} series, more than the "
            f"{over.cap} it draws at most"
        )
    fix = {
        "limit": over.limit,
        "count": over.count,
        "cap": over.cap,
        "dimensions": multiplying,
        "kept": kept,
    }
    return ChartRefusal(
        refusal=harness_refusal(
            code=HarnessCode.CHART_OVER_LIMIT,
            message=f"{drawn}. To draw it, {advice}.",
            fix=fix,
        ),
        rule="over_limit",
    )


def _uncut_over_cap(
    request: ChartRequest,
    view: Mapping[str, Any],
    *,
    dimension: str,
    members: int,
    limits: ChartLimits,
    counted: SeriesCount | None = None,
) -> ChartRefusal:
    """The refusal of a chart counted over its limits on one dimension left
    unbound, whose members no cut narrows: its rows give no ranking of them.
    Its cap is sized over the periods `counted` read."""
    cap = _draws(request, view, limits=limits, counted=counted)
    message = (
        f"This {request.type} would draw {members} members of {dimension}, more than the "
        f"{cap} it draws, and its rows give no ranking to draw the largest of them by. "
        f"Name at most {cap} of them."
    )
    return ChartRefusal(
        refusal=harness_refusal(
            code=HarnessCode.SHOW_OVER_CAP,
            message=message,
            fix={"dimension": dimension, "cap": cap},
        ),
        rule="uncut_over_cap",
    )


def _matches_no_row(view: Mapping[str, Any]) -> ChartRefusal:
    """The refusal, before the write, of a select its frame's rows hold no row
    for, which dfo-apis refuses too (`binding_invalid`). A count of none is
    never written: the count and dfo-apis would disagree on it. `fix` names
    the frame's dimensions."""
    dimensions = [
        str(dim.get("name")) for dim in view.get("dimensions") or [] if isinstance(dim, dict)
    ]
    message = (
        "No row of this frame holds every value the select binds. Bind values the "
        "frame's dimensions hold."
    )
    return ChartRefusal(
        refusal=harness_refusal(
            code=HarnessCode.SELECT_INVALID, message=message, fix={"dimensions": dimensions}
        ),
        rule="matches_no_row",
    )


def _count_refused(
    request: ChartRequest,
    view: dict[str, Any],
    *,
    base: dict[str, Any],
    count: SeriesCount | None,
) -> ChartRefusal | None:
    """The refusal of `request`, whose select before any cut is `base`, by its rows'
    `count`, which dfo-apis refuses too: a select no row holds (`_matches_no_row`), and
    a bar chart listing no dimension that draws one series on a frame of one span
    (`_one_span_bar`). None for any other, and for an uncounted select."""
    if count is None:
        return None
    if count.series == 0 and base:
        return _matches_no_row(view)
    if count.series == 1 and _one_span_bar(request, base, view):
        return _span_type_refusal(request.type, view=view)
    return None


def _one_span_bar(
    request: ChartRequest, select: Mapping[str, Any], view: Mapping[str, Any]
) -> bool:
    """Whether `request` is a bar chart listing no dimension of `select` on a frame of
    one span (`frame_span`), which dfo-apis draws one bar a period when the select
    resolves to one series and so refuses there (`_check_period_bar_chart` in
    dfo-data-tools' `assembler/pipeline/candidate.py`). Several series draw one bar
    each."""
    return (
        request.type == "bar_chart"
        and frame_span(view) is not None
        and not drawn_at_one(request.type, select)
    )


def _held_window(
    request: ChartRequest, view: dict[str, Any]
) -> tuple[ChartRequest, WindowDropped | None] | ChartRefusal:
    """`request` with the window a frame with `view` holds, and why a window it asks
    for is dropped, or the refusal of a window that frame holds nothing of.

    A frame of points holds any window, kept as asked. A frame of one span
    (`frame_span`) holds one period, so a window holds the whole span or none of it.
    An end counted from the latest reaches the span, its latest period, when a start
    counts back from it or an end forward (an offset of 0 or below, of 0 or above),
    an end left out reaches it, and a labelled end is judged by dfo-apis' own rule
    (`count_periods`), which takes a window covering the span at its grain and
    refuses any other. A window every end of which reaches the span is written as
    none, so the card draws the span, states it in its title and, on a frame that
    rolls, moves with it; it is dropped as `one_span` unless its ends name the span
    or its latest period alone. Any other window is refused (`_span_window_refusal`), and a line chart, with
    no run of periods to draw, is refused before its window is read
    (`_span_type_refusal`)."""
    span = frame_span(view)
    if span is None:
        return request, None
    if request.type == "line_chart":
        return _span_type_refusal(request.type, view=view)
    window = window_of(request.window)
    if window is None:
        return replace(request, window=None), None
    if (refused := _span_window_refusal_of(window, span)) is not None:
        return refused
    named_span = all(_names_span(end, span) for end in window.values())
    return replace(request, window=None), None if named_span else "one_span"


def _span_window_refusal_of(window: Mapping[str, Any], span: str) -> ChartRefusal | None:
    """The refusal of a `window` that does not hold the whole of the one `span` of its
    frame, None for one that does (`_held_window`)."""
    labels: dict[str, str] = {}
    for side in ("start", "end"):
        end = window.get(side, span)
        if isinstance(end, Mapping):
            if not _reaches_latest(end, start=side == "start"):
                return _span_window_refusal(span)
            end = span
        labels[side] = str(end)
    try:
        count_periods(
            start=labels["start"],
            end=labels["end"],
            grain=parse_time_period(span).grain,
            span=span,
        )
    except (ValueError, FrameError):
        return _span_window_refusal(span)
    return None


def window_held_whole(window: Mapping[str, Any] | None, span: str) -> bool:
    """Whether a stored `window` holds the whole of the one `span` of its frame, so
    `decide` writes the card with none (`_held_window`)."""
    ends = window_of(window)
    return ends is not None and _span_window_refusal_of(ends, span) is None


def _names_span(end: Any, span: str) -> bool:
    """Whether a window `end` names the one `span` of a frame: its label, or the latest
    period (an offset of 0), which on that frame is the span."""
    if isinstance(end, Mapping):
        return end.get("anchor") == "latest" and end.get("offset", 0) == 0
    return end == span


def _reaches_latest(end: Mapping[str, Any], *, start: bool) -> bool:
    """Whether `end`, a window end counted from the latest, reaches the latest
    period: a start counting back from it or an end counting forward."""
    offset = end.get("offset", 0)
    if end.get("anchor") != "latest" or not isinstance(offset, int) or isinstance(offset, bool):
        return False
    return offset <= 0 if start else offset >= 0


def _span_type_refusal(type_: str, *, view: dict[str, Any]) -> ChartRefusal:
    """The refusal of a `type_` chart a frame of one span (`frame_span`) cannot draw,
    before the write, as dfo-apis refuses it (`_refuse_span_frame` in dfo-data-tools'
    `assembler/pipeline/candidate.py`): a line chart, with no run of periods to draw,
    and a bar chart of one series, which draws one bar. `fix.types` names the types
    that draw the frame, never `type_` itself: a bar chart only when the view holds a
    dimension of several members to compare (`compares_members`), then a table and a
    stat card."""
    span = frame_span(view)
    assert span is not None  # refused only on a span frame
    drawn = (
        "a line chart has no run of periods to draw"
        if type_ == "line_chart"
        else "a bar chart of one series draws one bar"
    )
    types = [
        one
        for one in (*(["bar_chart"] if compares_members(view) else []), "table", "stat_card")
        if one != type_
    ]
    words = {
        "bar_chart": "a bar chart listing the members to compare in select",
        "table": "a table",
        "stat_card": "a stat card",
    }
    named = [words[one] for one in types]
    shown = joined(named, conjunction="or")
    message = (
        f"Every row of this frame covers the one period {span}, so {drawn}. Draw it as {shown}."
    )
    return ChartRefusal(
        refusal=harness_refusal(
            code=HarnessCode.FRAME_HOLDS_ONE_SPAN,
            message=message,
            fix={"argument": "type", "span": span, "types": types},
        ),
        rule="one_span",
    )


def _span_window_refusal(span: str) -> ChartRefusal:
    """The refusal of a window holding none of the one `span` its frame's rows cover,
    or only part of it, before the write: dfo-apis refuses it `binding_invalid`."""
    first, _, last = span.partition("/")
    message = (
        f"Every row of this frame covers the one period {span}, so a window must hold "
        f"all of it. Leave the window out, or state one starting in {first} or earlier "
        f"and ending in {last} or later."
    )
    return ChartRefusal(
        refusal=harness_refusal(
            code=HarnessCode.FRAME_HOLDS_ONE_SPAN,
            message=message,
            fix={"argument": "window", "span": span},
        ),
        rule="one_span",
    )


def _points_refusal(points: int, *, limits: ChartLimits, at_least: bool = False) -> ChartRefusal:
    """The refusal of a chart whose window spans more periods than one series
    draws (`MAX_POINTS_PER_SERIES`), before the write. `points` is the count
    dfo-apis gives, or with `at_least`, the least it can be when the frame's
    rows were not read for the days the calendar lacks that it holds."""
    cap = limits.points_per_series
    spans = f"at least {points}" if at_least else str(points)
    message = (
        f"This chart's window spans {spans} periods, and a chart draws at most {cap} "
        f"periods of each series. Draw at most {cap} periods."
    )
    return ChartRefusal(
        refusal=harness_refusal(
            code=HarnessCode.CHART_OVER_LIMIT,
            message=message,
            fix={"limit": "MAX_POINTS_PER_SERIES", "count": points, "cap": cap},
        ),
        rule="points_over_limit",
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
    runs out; whether it rolls, which raises the surface's own refusal when that
    cannot be known; and whether its members' kinds can be read
    (`ChartFacts.reads_kinds`), which raises the surface's refusal of a read that
    failed for now."""

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None: ...

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None: ...

    async def rolls(self) -> bool: ...

    async def reads_kinds(self) -> bool: ...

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
    limits: ChartLimits,
) -> tuple[ChartIntent | ChartRefusal | None, Placement]:
    """`decide` of `request` under `limits`, running each read it asks for
    through `reader` (`_placed`), with the reads' `Placement` the decision gave.
    Both Studio's `make_charts` and `/mcp`'s `chart` decide through it.

    Whether the frame rolls is read once (`ReadsRolls`), kept on `placement`, and
    counts against no other bound; so is whether its members' kinds can be read
    (`ReadsKinds`), whose refusal goes up to the caller. A rolls read the reader
    refuses (`RowReader.refusals`) gives the ask's fallback when it has one, and
    otherwise its refusal goes up to the caller; any other exception is logged as a
    fault and raised. A decision that asks for more than `MOST_READS` row reads, or for
    the rolls read or the `ReadsKinds` read a second time, is a fault in `decide`: it
    is logged at ERROR, naming `frame_ref`, and refused `chart_not_drawn`
    (`reads_exhausted`)."""
    reads = 0
    rolls_read = placement.rolls is not None
    kinds_known = placement.reads_kinds is not None
    while True:
        decided = decide(request, view, facts, placement, limits=limits)
        if isinstance(decided, ReadsKinds):
            if kinds_known:
                logger.error(
                    "decide asked again whether %s reads kinds for a %s", frame_ref, request.type
                )
                return _reads_exhausted(), placement
            kinds_known = True
            placement = replace(placement, reads_kinds=await reader.reads_kinds())
            continue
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
            continue
        if not isinstance(decided, Reads):
            return decided, placement
        if reads == MOST_READS:
            break
        reads += 1
        placement = await _placed(decided, placement, reader)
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


# ----------------------------------------------------------------------------
# Revises


class Cleared(Enum):
    """The state of an edit's field the caller cleared (`CLEARED`), beside a value it
    sets and None for a field it does not name."""

    CLEARED = "cleared"


CLEARED = Cleared.CLEARED

# A field of an `Edit`: a value the caller sets, `CLEARED` when it clears the field,
# or None when it does not name it.
type Named[T] = T | Literal[Cleared.CLEARED] | None

# Columns a frame derives from a role, and columns that name no series: neither is a
# chart's compare.
DERIVED_SUFFIXES = ("_type", "_party_class", "_party_kind", "_party_whole", "_party_total")
NON_SERIES = frozenset({"provenance", "measurementMethod"})


@dataclass(frozen=True, kw_only=True)
class Edit:
    """What a revise names of a stored chart, in terms each surface maps its own to.

    `select`, `window` and `order` each say one of three things: None, not named, so
    the stored one stays; `CLEARED`, cleared (every series, no window, no order); or a
    value, which replaces the stored one whole. `type` is a type other than the
    stored one, None for the stored one. `new_frame` says the chart is drawn on
    another frame than the stored one. Either makes the revise a create
    (`revised_request`).

    `compare` and `show` name members as `/mcp` does; an edit naming them and a
    `select` raises `ValueError` in `revised_request`. In place, a `compare` with no
    `show` leaves that dimension unbound, so `decide` cuts it or lists every member
    afresh, and a `show` lists members of the `compare`, else of the stored compare
    (`stored_compare`), beside every other key of the stored select (`shown_select`). On a create,
    `compare` is the dimension the surface bound as the series, the stored one
    unless the caller named another. `show` may be a ranked frame (a mapping) a
    surface resolves to its members before `revised_request`, which raises
    `ValueError` on one still unresolved."""

    type: ChartType | None = None
    select: Named[dict[str, Any]] = None
    compare: str | None = None
    show: tuple[str, ...] | Mapping[str, Any] | None = None
    window: Named[dict[str, Any]] = None
    order: Named[Order] = None
    new_frame: bool = False

    @property
    def draws(self) -> bool:
        """Whether the edit names anything the chart draws: a type, a select, members,
        a window, an order or a new frame. One naming none, such as a new title
        alone, reads no frame."""
        named = (self.type, self.select, self.compare, self.show, self.window, self.order)
        return self.new_frame or any(value is not None for value in named)


def same_select(stored: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    """Whether `new`, a `select`, selects what `stored` does. The platform stores a
    dimension's list of values sorted with its repeats dropped (dfo-apis
    `canonical_select`), so lists compare in that form."""

    def canonical(select: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: sorted(set(map(str, value))) if isinstance(value, list) else value
            for key, value in select.items()
        }

    return canonical(stored) == canonical(new)


def stored_compare(stored: Mapping[str, Any], view: Mapping[str, Any]) -> str | None:
    """The compare dimension of a stored chart: the `select` key whose value is a list,
    or, for a stat card, which `decide` binds to one value of its compare
    (`bound_select`), the key binding a dimension the frame's `view` holds several
    values of, the StatVar included, neither derived from a role nor naming no series
    (`DERIVED_SUFFIXES`, `NON_SERIES`). A one-series chart binds no such dimension and
    has none."""
    select = stored.get("select") or {}
    for key, value in select.items():
        if isinstance(value, list):
            return key
    if stored.get("type") != "stat_card":
        return None
    plural = {
        str(dim.get("name"))
        for dim in view.get("dimensions") or []
        if isinstance(dim, Mapping)
        and dimension_count(dim) > 1
        and not str(dim.get("name")).endswith(DERIVED_SUFFIXES)
        and dim.get("name") not in NON_SERIES
    }
    return next((key for key, value in select.items() if key in plural and value), None)


def window_of(window: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`window` with the ends it leaves null dropped, None for no window or one naming
    neither end, which bounds nothing: a chart drawn with no window. dfo-apis reads
    `{}` as a stated window over the frame's coverage on some paths and as none on
    others, so no card is written with one."""
    ends = {key: end for key, end in (window or {}).items() if end is not None}
    return ends or None


def stored_order(stored: Mapping[str, Any]) -> Order | None:
    """The order a stored intent names, None for none and for one an `Order` cannot
    state: one by anything but value, or with no direction. A surface keeps such an
    order as stored when its edit names none."""
    order = stored.get("order")
    if not isinstance(order, Mapping) or order.get("by", "value") != "value":
        return None
    direction = order.get("direction")
    if direction not in ("ascending", "descending"):
        return None
    period = order.get("period")
    return Order(direction, None if period is None else str(period))


# The change a headline built new states unless its request names one: the percent
# change between the window's ends, or with no window from the period before the one it
# draws (`ChartRequest.change`). `decide` states a difference instead on a series in a
# ratio unit (`stated_change`).
HEADLINE_CHANGE: Mapping[str, Any] = {"derivation": "percent_change"}


def new_headline_change(asked: Named[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The change a headline built new asks `decide` for, by a create or by a revise
    that changes a chart's type to a headline: `asked`, the change its request names;
    none when it clears the change (`CLEARED`), asking for the value alone; else, when
    it names none, `HEADLINE_CHANGE`. A revise of a headline, to another frame
    included, asks `revised_change` instead, which keeps what is stored. Studio's Edit
    Card, both its decided and its drafted writes, and `/mcp`'s `chart`, its creates
    and revises, all ask it."""
    if asked is CLEARED:
        return None
    return dict(asked) if isinstance(asked, Mapping) else dict(HEADLINE_CHANGE)


def pointer_root(pointer: str | None) -> str | None:
    """The first segment of the RFC 6901 JSON Pointer `pointer`, unescaped; `None` for no
    pointer, for `""`, which names the whole document, and for `"/"`, which names the
    member `""` no payload's top level holds."""
    if not pointer or not pointer.startswith("/") or pointer == "/":
        return None
    return pointer[1:].split("/", 1)[0].replace("~1", "/").replace("~0", "~")


def change_refused(
    *, code: str | None, pointer_root: str | None, window: Mapping[str, Any] | None
) -> bool:
    """Whether the platform's refusal of a headline written with a change, its `code`
    and the root of its pointer into the intent (`pointer_root`), is a verdict on that
    change, so the headline is written once more without it. It is when the pointer's
    root is `change`, as for `stat_change_basis_observed` at `/change/basis`, and for
    `relative_period_on_closed_window` when the card's `window` holds no end counted
    from the latest, which leaves the change's basis the only one. With such a window
    the second write is refused the same way. Any other refusal stands: a change the
    schema refuses (`schema_invalid`), which is DFO's own fault, and a window the
    platform could not read just now."""
    if pointer_root == "change":
        return code != ErrorCode.SCHEMA_INVALID
    relative = any(isinstance(end, Mapping) for end in (window or {}).values())
    return code == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW and not relative


def frame_moves_periods(
    stored: Mapping[str, Any],
    view: Mapping[str, Any],
    *,
    window: Mapping[str, Any] | None,
    new_frame: bool,
) -> bool:
    """Whether a chart stored as `stored`, drawn again on the frame `view` describes
    under `window`, the window the request writes, states a period that frame may not
    hold. On a new frame (`new_frame`) a `window` other than the stored one
    (`window_of`) moves every period: the stored basis was worked out over the stored
    window, so it stands only where that window stands. A request naming no window
    moves a basis of fixed periods too, since the new frame draws its own latest
    period; a basis counted from the latest stays. Otherwise a period moves when
    it lies outside the view's coverage (`harness.chart_binding.period_inside`): a
    period its change's basis compares, an end of its window, or the period its order
    ranks at. An end counted from the latest moves with the frame and is held. A view
    that states no coverage holds none of them, so a chart stating any is moved and
    never keeps a basis the new frame may lack. Studio's card changes and `/mcp`'s
    `chart` both ask it before `revised_change`."""
    change = stored.get("change")
    basis = change.get("basis") if isinstance(change, Mapping) else None
    if new_frame:
        asked = window_of(window)
        if asked != window_of(stored.get("window")):
            return True
        fixed = isinstance(basis, list) and any(isinstance(end, str | int) for end in basis)
        if asked is None and fixed:
            return True
    window = window_of(stored.get("window")) or {}
    order = stored.get("order")
    stated = [
        *(basis if isinstance(basis, list) else []),
        window.get("start"),
        window.get("end"),
        order.get("period") if isinstance(order, Mapping) else None,
    ]
    labels = [str(period) for period in stated if isinstance(period, str | int)]
    if not labels:
        return False
    coverage = [str(label) for label in view.get("coverage") or []]
    if len(coverage) != 2:
        return True
    first, last = coverage
    return not all(period_inside(label, (first, last)) for label in labels)


def revised_change(
    change: Mapping[str, Any] | None,
    *,
    stored: Mapping[str, Any],
    window: Any,
    periods_moved: bool = False,
) -> dict[str, Any] | None:
    """The change a revise of the `stored` chart asks `decide` for, keeping `change`
    (the stored one, or one the caller restated with the stored basis): its derivation
    and basis as stated, the basis dropped when the revise states another `window`
    (`window_of`), so `decide` works it out again over the new window's ends. A cleared
    window (None) states no new ends, so the basis stays, unless `periods_moved` says
    the chart is drawn on a frame whose coverage may not hold the periods it states
    (`frame_moves_periods`): then the basis drops whatever the window. None for no
    change, since a revise adds no change the request did not ask for. Studio's Edit
    Card and card changes and `/mcp`'s `chart` all ask it (`harness.studio_edit`,
    `harness.public_mcp.chart`).

    A change kept over rows that were not read, as a headline moved to another member
    with its window kept, is not checked against the new member (`revise_patch` keeps
    it where `decide` dropped it as `unread`): whether the new member holds a positive
    value at the basis's first end is a fact of the rows that went unread, and a read
    that failed for now must not delete a change the edit did not touch. The check the
    change passed was against the member it was written for."""
    if not isinstance(change, Mapping):
        return None
    if not periods_moved and (
        window is None or window_of(window) == window_of(stored.get("window"))
    ):
        return dict(change)
    return {key: value for key, value in change.items() if key != "basis"}


def members_order(stored: Mapping[str, Any], *, type_: ChartType) -> Named[Order]:
    """The order an edit naming other members of the `stored` chart, and naming no
    order, gives a `type_` chart. An order that ranks at no period orders any members
    alike (by value at the platform's own period, or by label), so it stays (None, not
    named). One that ranks at a period ranked the old members there, and none stored
    is none chosen; either takes the order a create of the members takes: largest
    first on a bar chart, none on any other. Studio's Edit Card and `/mcp`'s `chart`
    both name it (`harness.studio_edit`, `harness.public_mcp.chart`)."""
    order = stored.get("order")
    if isinstance(order, Mapping) and order.get("period") is None:
        return None
    return Order("descending") if type_ == "bar_chart" else CLEARED


# The fields of a stored intent a revise patches by value; a select is patched when it
# draws other series (`same_select`).
_REVISED = ("title", "window", "order", "change")


def revise_patch(
    intent: Mapping[str, Any],
    stored: Mapping[str, Any],
    *,
    order_named: bool,
    asked_change: Mapping[str, Any] | None,
    change_dropped: ChangeDropped | None,
    periods_moved: bool = False,
    span: str | None = None,
) -> dict[str, Any]:
    """The patch a revise writes to move the `stored` intent to `intent`, the one
    `decide` gave: each of `_REVISED` that differs, null for one `intent` lacks, which
    the platform reads as clearing it, a window compared as the periods it bounds
    (`window_of`), and the select when it draws other series (`same_select`).

    Two stored fields stay when the revise could not state or read them. An order an
    `Order` cannot state (`stored_order` None) stays unless the revise names an order
    (`order_named`). A change `decide` dropped only because the rows went unread
    (`change_dropped` "unread") stays when `intent` keeps the stored window and the
    change asked for (`asked_change`) names no basis or the stored one, whatever
    members it draws: an edit of the members does not touch the change, the platform
    checked that change when it was written, and a read that failed for now must not
    delete it. It keeps the derivation `asked_change` states, which on a series in a
    ratio unit is a `difference` (`ChartIntent.asked_change`, `stated_change`). A revise on a frame whose coverage may not hold the periods the stored
    chart states (`periods_moved`, `frame_moves_periods`) keeps no such change, since
    the change it would keep compares periods the frame may lack, and keeps an order
    `Order` cannot state without the period it ranks at.

    On a frame of the one `span` (`frame_span`), a stored window holding the whole span
    and a stored order period equal to it are what `decide` leaves out
    (`_held_window`, `_card_order`), so they make no revision alone: with nothing else
    to patch the patch is empty, and beside another change they are patched null."""
    changes = _revise_changes(
        intent,
        stored,
        order_named=order_named,
        asked_change=asked_change,
        change_dropped=change_dropped,
        periods_moved=periods_moved,
    )
    if span is not None and not _revise_changes(
        intent,
        _as_decided_on_span(stored, span),
        order_named=order_named,
        asked_change=asked_change,
        change_dropped=change_dropped,
        periods_moved=periods_moved,
    ):
        return {}
    return changes


def _as_decided_on_span(stored: Mapping[str, Any], span: str) -> dict[str, Any]:
    """The `stored` intent as `decide` writes it on a frame of the one `span`: a window
    holding the whole span is none, and an order's period equal to the span is none,
    since the platform ranks there anyway."""
    held = dict(stored)
    if window_held_whole(stored.get("window"), span):
        held["window"] = None
    order = stored.get("order")
    if isinstance(order, Mapping) and str(order.get("period")) == span:
        held["order"] = {key: value for key, value in order.items() if key != "period"}
    return held


def _revise_changes(
    intent: Mapping[str, Any],
    stored: Mapping[str, Any],
    *,
    order_named: bool,
    asked_change: Mapping[str, Any] | None,
    change_dropped: ChangeDropped | None,
    periods_moved: bool,
) -> dict[str, Any]:
    """The fields `revise_patch` patches between `stored` and `intent`."""
    patch = {key: intent.get(key) for key in _REVISED if intent.get(key) != stored.get(key)}
    if window_of(intent.get("window")) == window_of(stored.get("window")):
        patch.pop("window", None)
    kept_select = same_select(stored.get("select") or {}, intent.get("select") or {})
    if not kept_select:
        patch["select"] = intent.get("select") or {}
    if not order_named and "order" not in intent and stored_order(stored) is None:
        patch.pop("order", None)
        held = stored.get("order")
        if periods_moved and isinstance(held, Mapping) and "period" in held:
            patch["order"] = {key: value for key, value in held.items() if key != "period"}
    stored_change = stored.get("change")
    stored_basis = stored_change.get("basis") if isinstance(stored_change, Mapping) else None
    asked_basis = None if asked_change is None else asked_change.get("basis")
    if (
        change_dropped == "unread"
        and not periods_moved
        and "window" not in patch
        and asked_change is not None
        and asked_basis in (None, stored_basis)
    ):
        patch.pop("change", None)
        # An absent derivation reads as a difference, so only a derivation that
        # differs in meaning patches the stored change.
        derivation = asked_change.get("derivation")
        if (
            isinstance(stored_change, Mapping)
            and derivation is not None
            and (stored_change.get("derivation") or "difference") != derivation
        ):
            patch["change"] = {**stored_change, "derivation": derivation}
    return patch


def revised_request(
    stored: Mapping[str, Any], edit: Edit, view: Mapping[str, Any]
) -> ChartRequest | None:
    """The request a revise of the `stored` intent (as the platform returns it) by
    `edit` asks `decide` for, on the frame `view` describes; None when the edit names
    nothing the chart draws (`Edit.draws`) or only the stored type, so a title revise
    reads no frame.

    In place, the request's type, select, window and order are the stored ones with
    the edit's applied: a field not named stays, a cleared one is gone (`{}` for the
    select, every series), and a set one replaces the stored one whole. A window edit
    alone keeps the stored select, so a cut card keeps the members ranked in the old
    window; a `compare` with no `show` leaves its dimension to be cut or listed
    afresh. A stored window naming neither end reads as none (`window_of`). The
    request's `lists_every` is False, so a stored list of every member is a listed
    select to `decide`, and `ChartIntent.members` after a revise says `listed`.

    A type other than the stored one, or a new frame, is a create from the stored
    compare and the edit: the edit's select, else its compare (or the stored one) and
    its show, and its window and order; nothing else of the stored intent.

    The order's period is the stored one only when the request's select, window and
    frame are the stored ones and no `compare` is named without a `show`; otherwise it
    drops, and the platform ranks at its own period. A new type keeps it, since the
    series ranked and the period labels they hold are the same. A period the edit
    names afresh stands; one equal to the stored period counts as stored.

    `change` is None: each surface sets a headline's change from its own recipe.

    Raises:
        ValueError: The edit names a select beside a compare or a show, a show of a
            frame not yet resolved to its members, or a show on a chart with no
            compare to list it of.
    """
    members_named = edit.compare is not None or edit.show is not None
    if edit.select is not None and members_named:
        raise ValueError("an edit names a select or members, not both")
    if isinstance(edit.show, Mapping):
        raise ValueError("an edit's show frame is resolved to its members first")
    stored_type = stored.get("type")
    retyped = edit.type is not None and edit.type != stored_type
    if not (retyped or replace(edit, type=None).draws):
        return None
    creates = retyped or edit.new_frame
    type_: ChartType = stored["type"] if edit.type is None else edit.type
    stored_select = dict(stored.get("select") or {})
    stored_window = window_of(stored.get("window"))
    stored_order_ = stored_order(stored)

    select: dict[str, Any] = {}
    compare: str | None = None
    show: tuple[str, ...] | None = None
    if edit.select is not None:
        select = {} if edit.select is CLEARED else dict(edit.select)
    elif members_named or creates:
        compare = edit.compare if edit.compare is not None else stored_compare(stored, view)
        show = None if edit.show is None else tuple(edit.show)
        if show is not None and compare is None:
            raise ValueError("an edit's show names members of a compare the chart has none of")
        shown = None
        if show is not None and compare is not None and not creates:
            shown = shown_select(stored, compare=compare, show=show, view=view, type_=type_)
        if shown is not None:
            select, compare, show = shown, None, None
    else:
        select = stored_select

    if edit.window is CLEARED:
        window = None
    elif edit.window is not None:
        window = window_of(edit.window)
    else:
        window = None if creates else stored_window

    if edit.order is CLEARED:
        order = None
    elif edit.order is not None:
        order = edit.order
    else:
        order = None if creates else stored_order_

    if order is not None and order.period is not None:
        fresh = isinstance(edit.order, Order) and (
            stored_order_ is None or edit.order.period != stored_order_.period
        )
        ranked = (
            not edit.new_frame
            and window == stored_window
            and (drawn := _revised_select(type_, select, compare, show)) is not None
            and same_select(stored_select, drawn)
        )
        if not (fresh or ranked):
            order = replace(order, period=None)

    return ChartRequest(
        type=type_, select=select, compare=compare, show=show, window=window, order=order
    )


def _revised_select(
    type_: str, select: dict[str, Any], compare: str | None, show: tuple[str, ...] | None
) -> dict[str, Any] | None:
    """The select a revised request draws as far as it is known before `decide`: its
    select, or the members its `show` lists; None for a compare left unbound, whose
    members `decide` chooses."""
    if compare is None:
        return select
    if show is None:
        return None
    return {compare: show[0] if type_ == "stat_card" and len(show) == 1 else list(show)}


def shown_select(
    stored: Mapping[str, Any],
    *,
    compare: str,
    show: tuple[str, ...],
    view: Mapping[str, Any],
    type_: str,
) -> dict[str, Any] | None:
    """The select an in-place `show` of `compare` draws on the `stored` chart: every
    key of the stored select but `compare` and the stored compare
    (`stored_compare`), with `compare` bound to the members `show` names, one value
    on a stat card. None for a stat card shown more or fewer than one member, which
    `bound_select` refuses as a create would."""
    if type_ == "stat_card" and len(show) != 1:
        return None
    dropped = {compare, stored_compare(stored, view)}
    kept = {key: value for key, value in (stored.get("select") or {}).items() if key not in dropped}
    return {**kept, compare: show[0] if type_ == "stat_card" else list(show)}
