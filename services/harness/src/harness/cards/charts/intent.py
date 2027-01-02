"""Every chart choice a card is written with, decided by one pure function.

`decide` reads no rows itself: it returns the read it needs, and the caller runs it and asks again
with what it gave. Studio's `make_charts` and `/mcp`'s `chart` both place their cards through it,
and each words the result.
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
    over_limits,
    pick_is_unfollowed,
    select_binding_ok,
    series_bound,
    window_period_bound,
    window_periods,
)
from harness.cards.charts.cuts import RankedMembers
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
    titles_period,
)
from harness.cards.charts.rows import (
    FrameUnread,
    Narrowed,
    PlacementFacts,
    PlacementQuery,
    Unranked,
    drawn_at_one,
)
from harness.pipeline.contracts import HarnessCode, RetryMode, harness_refusal


def _moves(request: ChartRequest, facts: Known) -> bool:
    """The frame is asked only when the request does not decide it."""
    return request.relative or pick_is_unfollowed(rolling=facts.rolls)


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
            + (f", or leave {dimension} unbound to draw those that rank first." if cuts else ".")
        )
    else:
        message = (
            f"This chart's period moves with the latest data, so a list of {dimension} "
            f"ranked today would not follow it. List at most {cap} of them."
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
    """Refuse a select of a shape the platform refuses or, with `check_lists`, one listing more
    members than the chart draws over the periods `counted` read.
    """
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
                # The refusal stands whatever the frame does, so only its offer to leave the list
                # out is withheld unread.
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
    """Must agree with `plan_cut`, which refuses a cut of a typed role with no kinds
    (`kinds_needed`).
    """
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
    # Asked only here, the one cut it decides.
    if cut[0] in TYPED_ROLES and not _typed(view, cut[0]) and not facts.reads_kinds:
        return False
    # Last, so whether the frame rolls is read only when it decides the answer.
    return not _moves(request, facts)


def _typed(view: Mapping[str, Any], role: str) -> bool:
    """Whether a cut of `role` can rank by the frame's cells, without a kinds read."""
    names = {kind_column(role), type_column(role)}
    return any(
        isinstance(dim, dict) and dim.get("name") in names for dim in view.get("dimensions") or []
    )


def bound_select(
    request: ChartRequest, view: Mapping[str, Any], *, limits: ChartLimits
) -> tuple[dict[str, Any], bool] | ChartRefusal:
    """A compare left unbound for the cut is bound beside one dimension of one value, the StatVar
    first, since the platform refuses an empty select.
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
    bound = _bound(request, view, limits=limits)
    if isinstance(bound, ChartRefusal):
        return bound
    if (settled := _bar_settled_refusal(bound, view)) is not None:
        return settled
    refused = _refused_as_asked(bound, view, facts=facts, limits=limits, check_lists=check_lists)
    return refused or bound


def _bar_settled_refusal(bound: ChartRequest, view: dict[str, Any]) -> ChartRefusal | None:
    """Refuses a one-series bar chart of a one-span frame when the view alone settles it."""
    if (
        _one_span_bar(bound, bound.select, view)
        and series_bound(select=bound.select, view=view) == 1
    ):
        return _span_type_refusal(bound.type, view=view)
    return None


def _deferred_list_check(request: ChartRequest, view: Mapping[str, Any]) -> bool:
    """A table's cap is sized over the periods dfo-apis counts in its rows."""
    return (
        request.type == "table"
        and not view.get("selects_per_period")
        and _recount_window(request, view) is not None
    )


def _follows_plan(request: ChartRequest, view: Mapping[str, Any], facts: Known) -> bool:
    """Whether several series may be drawn with no direction stated, on a frame with a plan."""
    return (
        facts.follows_plan
        and request.type != "stat_card"
        and request.stated_direction is None
        and series_bound(select=request.select, view=view) > 1
    )


def _ranking_unread() -> ChartRefusal:
    refusal = harness_refusal(
        code=HarnessCode.TRANSIENT_UNAVAILABLE,
        message="The ranking this chart takes its order from could not be read just now. "
        "Draw it again.",
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
    )
    return ChartRefusal(refusal=refusal, rule="ranking_unread")


def _card_order(
    request: ChartRequest,
    cut: TopMembers | None,
    view: dict[str, Any],
    *,
    select: dict[str, Any],
    ranked: RankedMembers | None,
) -> dict[str, str] | None:
    """The `order` a card's intent names. A cut chart is drawn in the order of its cut.

    A cut line chart or table ranks at the cut's period, since the platform's choice among the drawn
    members can fall on another. A bar chart takes no period, as its window pins it. On a frame of
    one span the platform ranks at the span and refuses any other period, so an order's is dropped.
    """
    if request.type == "stat_card":
        return None
    asked = request.order
    if request.unordered and (cut is None or ranked is not None):
        return None
    if cut is not None:
        direction = cut.ranking.direction
    elif ranked is not None and compares_only(select=select, view=view, word=ranked.column):
        direction = ranked.direction
    else:
        direction = None if asked is None else asked.direction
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
    ranked: RankedMembers | None,
) -> ChartIntent:
    drawn = None if read is None else read.period_at(select)
    span = None if read is None else read.span_at(select)
    if request.window is not None:
        period, window = stated_period(
            request, view=view, select=select, drawn=drawn, span=span, cut=cut
        )
    else:
        period, window = card_period(
            request, view=view, facts=facts, select=select, cut=cut, drawn=drawn, span=span
        )
    asked = asked_change(request, basis, view, select, read)
    change, changed_window, dropped = headline_change(asked, basis, select, read, window)
    return ChartIntent(
        select=select,
        window=changed_window,
        order=_card_order(request, cut, view, select=select, ranked=ranked),
        change=change,
        period=period,
        cut=cut,
        members=_members(request, cut),
        asked_change=asked,
        change_dropped=dropped,
        unchanged_window=window,
    )


def _members(request: ChartRequest, cut: TopMembers | None) -> Members:
    if cut is not None:
        return "cut"
    if request.lists_every:
        return "every"
    listed = any(isinstance(value, list) for value in request.select.values())
    return "listed" if listed else "every"


def _periods(request: ChartRequest, view: Mapping[str, Any]) -> int | None:
    """The periods each series draws, by the view alone: on a day frame the least its window can
    count, and None for a window with one end counted from the latest.
    """
    return window_periods(_drawn_window(request), view)


def _period_range(request: ChartRequest, view: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """The least and the most periods the window can draw before the rows are read. They differ on a
    day frame, which may have days the calendar lacks, and with one end counted from the latest.
    """
    return _periods(request, view), window_period_bound(_drawn_window(request), view)


def _recount_window(request: ChartRequest, view: Mapping[str, Any]) -> dict[str, Any] | None:
    """The window whose periods only the rows can count: on a day frame, or with one end counted
    from the latest. Both ends counted from the latest span their offsets, whatever the frame
    has.
    """
    window = _drawn_window(request)
    relative = [isinstance(end, Mapping) for end in window.values()]
    if any(relative):
        return window if not all(relative) or len(relative) == 1 else None
    if view.get("period_grain") != "day":
        return None
    least, most = _period_range(request, view)
    return window if least is not None and most is not None and least != most else None


def _drawn_window(request: ChartRequest) -> dict[str, Any]:
    return dict(request.window or {})


def _draws(
    request: ChartRequest,
    view: Mapping[str, Any],
    *,
    limits: ChartLimits,
    counted: SeriesCount | None = None,
) -> int:
    """The most series the chart draws, which sizes its cut and every cap its refusals state."""
    return chart_draws(
        type_=request.type,
        periods=_table_periods(request, view, counted=counted),
        limits=limits,
    )


def _table_periods(
    request: ChartRequest, view: Mapping[str, Any], *, counted: SeriesCount | None = None
) -> int | None:
    """The periods by which a table's rows are counted: those `counted` read, else the most its
    window can draw, so a cap sized by them passes. None on a frame that keeps a selection in
    each period, whose rows dfo-apis counts by the points kept.
    """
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
    ranked: RankedMembers | None,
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
        direction=request.stated_direction,
        ranked=ranked,
        limits=limits,
        table_periods=table_periods,
        kept_window=_kept_window(request, view),
        recount=_recount_window(request, view) if limits is not None else None,
    )


def _kept_window(request: ChartRequest, view: Mapping[str, Any]) -> dict[str, Any] | None:
    """The window whose kept points are a table's rows, where each period keeps a selection."""
    if request.type != "table" or not view.get("selects_per_period"):
        return None
    return _drawn_window(request)


def _cut_of(placed: Placement, facts: Known, query: PlacementQuery) -> Narrowed | Reads | None:
    read = placed.facts
    if read is None:
        return None
    # A frame not yet known to read kinds is asked for them: the read finds out.
    reads = facts.known_reads_kinds is not False
    if read.cut == Unranked("kinds_needed") and reads and not placed.kinds_tried:
        return Reads(query=query, kinds=True)
    return read.cut if isinstance(read.cut, Narrowed) else None


def _over_limits(type_: str, count: SeriesCount | None, limits: ChartLimits) -> Over | None:
    return over_limits(type_, count, limits)


def _counted(request: ChartRequest, facts: Known) -> bool:
    """Not for a window counted from the latest on a frame that rolls: dfo-apis resolves it against
    the frame's anchor, which may drop listed values from the select.
    """
    return not (request.relative and facts.rolls)


def _bound_passes(
    request: ChartRequest,
    selects: tuple[dict[str, Any], ...],
    view: Mapping[str, Any],
    *,
    limits: ChartLimits,
    table_periods: int | None,
) -> bool:
    """Whether the bound on any of `selects` passes a limit, so that the chart's rows are counted."""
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
    """The card `request` writes on a frame with `view`, its refusal, or the read it needs first.

    Rows are read only when the card needs them: for an empty select, a count the view's bound
    cannot settle, a period the card states, or a headline's change. Whether the frame rolls and
    whether kinds can be read are asked only when a rule needs them.

    Only an unbound dimension is cut. The platform refuses an empty select, so one that names every
    series is written for it.
    """
    held = _held_window(request, view)
    if isinstance(held, ChartRefusal):
        # Refused for its type before its window, so one retry mends both.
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
        titles_periods=facts.titles_periods,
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


def _decide(  # noqa: PLR0911 -- one return per refusal or read, in the order they are made
    request: ChartRequest,
    view: dict[str, Any],
    facts: Known,
    placement: Placement,
    *,
    limits: ChartLimits,
) -> ChartIntent | ChartRefusal | Reads | ReadsRanking | None:
    deferred = _deferred_list_check(request, view)
    asked = _asked(request, view, facts=facts, limits=limits, check_lists=not deferred)
    if isinstance(asked, ChartRefusal):
        return asked
    request = asked
    own = request.select
    # A bar chart listing no dimension on a one-span frame, which is refused for drawing one series.
    # Where the view's bound allows it more, that waits for its rows to count one.
    span_bar = _one_span_bar(request, own, view)
    candidates = None
    if own == {} and view.get("dimensions"):
        candidates = tuple(every_series_selects(type_=request.type, view=view))
        if not candidates:
            return ChartRefusal(
                refusal=empty_select_refusal(type_=request.type, view=view, unread=False),
                rule="no_covering_select",
            )
    ranked = None
    if _follows_plan(request, view, facts):
        if not placement.ranking_read:
            return ReadsRanking()
        if isinstance(placement.ranking, FrameUnread):
            return _ranking_unread()
        ranked = placement.ranking
    table_periods = _table_periods(request, view)
    least, most = _period_range(request, view)
    # True on a frame keeping a selection in each period too.
    bound_periods = most if request.type == "table" else None
    # The rows are read only when the most the periods can be passes the limit and the least does
    # not.
    points_unsure = _recount_window(request, view) is not None and (
        most is None
        or (
            most > limits.points_per_series and (least is None or least <= limits.points_per_series)
        )
    )
    # Whether the frame rolls is read last, only for a chart one of those bounds sends to a count.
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
        ranked=ranked,
    )
    if not placement.read:
        if (
            candidates is not None
            or counts
            or reads_period(request, own, view, facts=facts)
            or reads_values(basis)
        ):
            return Reads(query=query)
        if titles_period(request, own, view, facts=facts):
            return Reads(query=replace(query, title_only=True))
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
    facts: Known,
    placement: Placement,
    *,
    query: PlacementQuery,
    basis: Basis | None,
    base: dict[str, Any],
    limits: ChartLimits,
) -> ChartIntent | ChartRefusal | Reads:
    """The card first written for `request`, its refusal, or the kinds read its cut needs. The
    limits are checked in dfo-apis' order (`candidate._draw` in dfo-data-tools): series, periods
    of each series, a table's rows.
    """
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
    intent = _intent(
        request,
        view,
        facts,
        basis=basis,
        select=select,
        cut=cut,
        read=read,
        ranked=query.ranked,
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
    """The periods each series draws, and whether that is only the least they can be."""
    if count is not None and count.periods is not None and intent.window == _written(request):
        return count.periods, False
    observed = frozenset() if read is None else read.observed
    points = window_periods(intent.window, view, observed=observed)
    unsure = not observed and _recount_window(request, view) is not None
    return points, unsure


def _written(request: ChartRequest) -> dict[str, Any] | None:
    return None if request.window is None else dict(request.window)


def _multiplying_advice(counts: Mapping[str, int], *, listed: int, kept: str | None) -> str:
    """Must match `multiplying_advice` in dfo-data-tools' `assembler/resolve.py`."""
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
    """Refuse a chart counted `over` a limit that no cut narrows. Every cap is sized over the
    periods `count` read, so a chart rewritten to the cap passes. A table's rows are worded as
    dfo-apis' `_check_table_rows` words them.
    """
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
    """Refuse a chart over its limits on one unbound dimension that its rows give no ranking of."""
    cap = _draws(request, view, limits=limits, counted=counted)
    message = (
        f"This {request.type} would draw {members} members of {dimension}, more than the "
        f"{cap} it draws, and its rows give no ranking to choose them by. "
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
    """Refuse a select no row matches. dfo-apis refuses it too, so a count of none is never written."""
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
    """Refuses a select no row matches, and a one-span bar chart of one series."""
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
    """Whether this is a bar chart listing no dimension on a one-span frame, which dfo-apis refuses
    when it has one series (`_check_period_bar_chart`).
    """
    return (
        request.type == "bar_chart"
        and frame_span(view) is not None
        and not drawn_at_one(request.type, select)
    )


def _held_window(
    request: ChartRequest, view: dict[str, Any]
) -> tuple[ChartRequest, WindowDropped | None] | ChartRefusal:
    """`request` with the window the frame has, and why its window is dropped, or a refusal.

    A frame of one span has one period, so a window covers the whole span or none of it. A window
    covering it is written as none, so that the card states the span and moves with a frame that
    rolls. It counts as dropped unless its ends name the span or its latest period alone.
    """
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
    """Whether `decide` writes a card with this stored `window` with none."""
    ends = window_of(window)
    return ends is not None and _span_window_refusal_of(ends, span) is None


def _names_span(end: Any, span: str) -> bool:
    """An offset of 0 from the latest is the span on that frame."""
    if isinstance(end, Mapping):
        return end.get("anchor") == "latest" and end.get("offset", 0) == 0
    return end == span


def _reaches_latest(end: Mapping[str, Any], *, start: bool) -> bool:
    """Whether a start counts back from the latest, or an end forward."""
    offset = end.get("offset", 0)
    if end.get("anchor") != "latest" or not isinstance(offset, int) or isinstance(offset, bool):
        return False
    return offset <= 0 if start else offset >= 0


def _span_type_refusal(type_: str, *, view: dict[str, Any]) -> ChartRefusal:
    """Mirrors `_refuse_span_frame` in dfo-data-tools. `fix.types` never names `type_` itself."""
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
    """With `at_least`, `points` is the least the count can be, as the rows were not read."""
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
    """`window` without null ends, None when it names neither. dfo-apis reads `{}` as a stated
    window on some paths and as none on others, so no card is written with one.
    """
    ends = {key: end for key, end in (window or {}).items() if end is not None}
    return ends or None
