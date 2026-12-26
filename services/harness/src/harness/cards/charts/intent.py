"""Every chart choice a card is written with, decided by one pure function.

`decide` takes what a caller asks (`ChartRequest`), the frame's view, what is
known of the frame (`ChartFacts`) and what its rows gave (`Placement`, the
`harness.cards.charts.rows.PlacementFacts` of each read), and gives the card to write
(`ChartIntent`), the refusal of the request (`ChartRefusal`), or the read it
needs first (`Reads`). It decides the select, the cut to the largest members,
the window and the period the title states, the order and the change, and
refuses with one code per rule before any write. Studio's `make_charts` and
`/mcp`'s `chart` (`harness.public_mcp.tools.chart`) both place their cards through
it. It reads no rows itself: the caller runs each `Reads`
(`harness.cards.charts.rows.placement_facts`, and the members' kinds where a cut
needs them) and asks again with what it gave.

Every card whose rows it counted is held within the chart limits it is given
(`presentation_mcp.assembler.contract.ChartLimits`): a chart over them is cut to its largest
members, or refused before the write. The caller words the result: titles,
notes and which card on the canvas already draws it stay with it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from common.reading.lists import joined
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, kind_column, type_column
from dfo_frame_grammar import FrameError, count_periods
from dfo_frame_grammar.grammar import parse_time_period
from presentation_mcp.assembler.contract import ChartLimits

from harness.cards.charts.binding import (
    Over,
    SeriesCount,
    TopMembers,
    chart_draws,
    compares_members,
    compares_only,
    cut_dimension_of,
    dimension_count,
    distinct_count,
    empty_select_refusal,
    every_series_selects,
    frame_span,
    is_facet,
    over_cap_dimension,
    over_limits,
    pick_is_unfollowed,
    select_binding_ok,
    series_bound,
    window_period_bound,
    window_periods,
)
from harness.cards.charts.facts import (
    Basis,
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Known,
    Members,
    Placement,
    Reads,
    ReadsKinds,
    ReadsRanking,
    ReadsRolls,
    WindowDropped,
    _KindsUnknown,
    _RollsUnread,
    asked_change,
    basis_of,
    card_period,
    headline_change,
    reads_period,
    reads_periods,
    reads_values,
    stated_period,
)
from harness.cards.charts.rows import (
    FrameUnread,
    Narrowed,
    PlacementFacts,
    PlacementQuery,
    Unranked,
    drawn_at_one,
)
from harness.cards.frames.derived import PlanRanking
from harness.pipeline.contracts import HarnessCode, RetryMode, harness_refusal


def _moves(request: ChartRequest, facts: Known) -> bool:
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
    facts: Known,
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
    facts: Known,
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
    that role ranks by without a kinds read (`harness.cards.charts.binding.member_cells`)."""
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
    facts: Known,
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


def _follows_plan(request: ChartRequest, facts: Known) -> bool:
    """Whether the members of `request` are kept and ordered by its frame's plan: on a
    frame whose charts follow it (`Known.follows_plan`), a chart of several members the
    request states no direction for."""
    return facts.follows_plan and request.stated_direction is None and request.type != "stat_card"


def _plan_ranking(
    request: ChartRequest,
    view: dict[str, Any],
    facts: Known,
    placement: Placement,
    *,
    select: dict[str, Any],
) -> PlanRanking | ReadsRanking | ChartRefusal | None:
    """The ranking of its frame's plan that `request`, drawing `select`, follows, None for
    none: the one its rows' read gave, else the one read alone, or that read when a chart
    of the members of one dimension needs its direction. A ranking that could not be read
    for now refuses the chart (`rows_unread`), to be drawn again. Where a later
    read would fail too (`FrameUnread.passes`), as for a frame whose manifest is gone, the
    chart is drawn as one of a frame with no ranking."""
    if not _follows_plan(request, facts):
        return None
    if placement.facts is not None:
        return placement.facts.ranking
    compared = over_cap_dimension(select=select, view=view)
    if (
        request.unordered
        or compared is None
        or not compares_only(select=select, view=view, dimension=compared[0])
    ):
        return None
    if not placement.ranking_read:
        return ReadsRanking()
    if isinstance(placement.ranking, FrameUnread) and placement.ranking.passes:
        refusal = harness_refusal(
            code=HarnessCode.TRANSIENT_UNAVAILABLE,
            message="The ranking this chart takes its order from could not be read just now. "
            "Draw it again.",
            retry_mode=RetryMode.RETRY_AFTER_DELAY,
        )
        return ChartRefusal(refusal=refusal, rule="rows_unread")
    return None if isinstance(placement.ranking, FrameUnread) else placement.ranking


def _card_order(
    request: ChartRequest,
    cut: TopMembers | None,
    view: dict[str, Any],
    *,
    select: dict[str, Any],
    ranking: PlanRanking | None,
) -> dict[str, str] | None:
    """The `order` a card's intent names: None on a stat card, which draws one value.
    A chart cut to the members that rank first is drawn in the direction of that ranking
    (`TopMembers.ranking`), which is the one the request states, if any
    (`ChartRequest.stated_direction`). Any other chart takes the direction the request
    states, or with none stated that of the plan's `ranking` (`_plan_ranking`), when the
    members ranked are all it compares (`compares_only`). A chart neither gives a direction
    keeps the order DFO gave it, or names none. One asked for in no order
    (`ChartRequest.unordered`) names none, unless it is cut on a frame with no such ranking,
    whose cut orders it. A cut line chart or table ranks at the period the cut ranked at, the one
    its title names, since the platform's own choice among the drawn members can fall on
    another; any other ranks at the period of `request.order`. A bar chart takes no
    period: a cut or pinned one is held at its period by its window. Without a period
    the platform ranks at the period where the most drawn series hold a value, the later
    on a tie; on a frame of one span (`frame_span`) that is the span, so an order's
    period is dropped there, since any other refuses."""
    if request.type == "stat_card":
        return None
    asked = request.order
    if request.unordered and (cut is None or ranking is not None):
        return None
    direction = None if asked is None else asked.direction
    if cut is not None:
        direction = cut.ranking.direction
    elif ranking is not None and compares_only(select=select, view=view, dimension=ranking.column):
        direction = ranking.direction
    if direction is None:
        return None
    order: dict[str, str] = {"by": "value", "direction": direction}
    if request.type not in {"line_chart", "table"}:
        return order
    if cut is not None:
        order["period"] = cut.period
    elif asked is not None and asked.period is not None and frame_span(view) is None:
        order["period"] = asked.period
    return order


def _intent(
    request: ChartRequest,
    view: dict[str, Any],
    facts: Known,
    *,
    basis: Basis | None,
    select: dict[str, Any],
    cut: TopMembers | None,
    read: PlacementFacts | None,
    ranking: PlanRanking | None,
) -> ChartIntent:
    drawn = None if read is None else read.period_at(select)
    if request.window is not None:
        period, window = stated_period(request, view=view, select=select, drawn=drawn, cut=cut)
    else:
        period, window = card_period(
            request, view=view, facts=facts, select=select, cut=cut, drawn=drawn
        )
    asked = asked_change(request, basis, view, select, read)
    change, changed_window, dropped = headline_change(asked, basis, select, read, window)
    return ChartIntent(
        select=select,
        window=changed_window,
        order=_card_order(request, cut, view, select=select, ranking=ranking),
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
    facts: Known,
    *,
    basis: Basis | None,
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
        periods=reads_periods(request, view, facts=facts) or reads_values(basis),
        window=request.fixed_window,
        values=reads_values(basis),
        compare=request.compare,
        follows_plan=_follows_plan(request, facts),
        direction=request.stated_direction,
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


def _cut_of(placed: Placement, facts: Known, query: PlacementQuery) -> Narrowed | Reads | None:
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
    (`harness.cards.charts.binding.over_limits`), the one test of a chart's series
    and rows against its limits: the read-skip bound before a read, the exact
    count after it. None within them, or with no count."""
    return over_limits(type_, count, limits)


def _counted(request: ChartRequest, facts: Known) -> bool:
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
) -> ChartIntent | ChartRefusal | Reads | ReadsRolls | ReadsKinds | ReadsRanking | None:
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
    the period an uncut card states, or for a headline's change. A chart that follows the
    ranking of the plan behind its frame (`_follows_plan`) and reads no rows asks for that
    ranking alone (`ReadsRanking`), and one whose ranking could not be read is refused
    (`_plan_ranking`). A window whose periods the view cannot count (`_recount_window`),
    on a day frame that may hold days the calendar lacks or with one end counted from
    the latest, is counted from the rows only when the most periods it can draw could
    pass a limit (`_period_range`); a table's lists are then checked against the cap
    those periods give (`_deferred_list_check`), and a window refused unread states the
    least it can draw.

    A frame whose rows all cover one span (`frame_span`) holds one period, and every
    rule reads it so: a line chart, and a bar chart listing no dimension that draws
    one series, are refused (`one_span`), the latter from its rows' count unless the
    view's bound settles it; a window holding the whole span is written as none and
    marked dropped (`_held_window`), and one holding only part of it, or none, is
    refused; a headline's change is dropped (`one_period`); and an order states no period.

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
    known = Known(
        known_reads_kinds=(
            facts.reads_kinds if facts.reads_kinds is not None else placement.reads_kinds
        ),
        known_rolls=facts.rolls if facts.rolls is not None else placement.rolls,
        follows_plan=facts.follows_plan,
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
    facts: Known,
    placement: Placement,
    *,
    limits: ChartLimits,
) -> ChartIntent | ChartRefusal | Reads | ReadsRanking | None:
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
    basis = basis_of(request, view, facts)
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
        or reads_period(request, own, view, facts=facts)
        or reads_values(basis)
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


# Each limit, read and refusal below ends the decision on its own, hence PLR0911.
def _first_write(  # noqa: PLR0911
    request: ChartRequest,
    view: dict[str, Any],
    facts: Known,
    placement: Placement,
    *,
    query: PlacementQuery,
    basis: Basis | None,
    base: dict[str, Any],
    limits: ChartLimits,
) -> ChartIntent | ChartRefusal | Reads | ReadsRanking:
    """The card first written for `request`, whose select before any cut is
    `base`, its refusal, the read of the members' kinds its cut needs, or
    that of the ranking it follows (`decide`). The select it writes, cut or not, is
    counted once more, and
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
    ranking = _plan_ranking(request, view, facts, placement, select=select)
    if isinstance(ranking, ReadsRanking | ChartRefusal):
        return ranking
    intent = _intent(
        request, view, facts, basis=basis, select=select, cut=cut, read=read, ranking=ranking
    )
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
    facts: Known,
    *,
    count: SeriesCount,
    over: Over,
    query: PlacementQuery,
    limits: ChartLimits,
) -> ChartRefusal:
    """The refusal of a chart counted `over` a limit that no cut narrows, before
    the write. Every cap it states is sized over the periods `count` read
    from the frame's rows, so a chart rewritten to the cap passes. Its one
    multiplying dimension, as its rows count them: listed by the caller, `listed_over_cap`; left
    unbound on a period that moves with the data, `moving_over_cap`; left unbound otherwise,
    `uncut_over_cap`, each `show_over_cap`. Several multiplying dimensions, or a facet,
    `over_limit`, `chart_over_limit`, with each multiplying dimension's count and the one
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
    or its latest period alone. Any other window is refused
    (`_span_window_refusal`), and a line chart, with no run of periods to draw, is
    refused before its window is read (`_span_type_refusal`)."""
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


def window_of(window: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`window` with the ends it leaves null dropped, None for no window or one naming
    neither end, which bounds nothing: a chart drawn with no window. dfo-apis reads
    `{}` as a stated window over the frame's coverage on some paths and as none on
    others, so no card is written with one."""
    ends = {key: end for key, end in (window or {}).items() if end is not None}
    return ends or None
