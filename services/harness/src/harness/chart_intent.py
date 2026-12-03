"""Every chart choice a card is written with, decided by one pure function.

`decide` takes what a caller asks (`ChartRequest`), the frame's view, what is
known of the frame (`ChartFacts`) and what its rows gave (`Placement`, the
`harness.frame_rows.PlacementFacts` of each read), and gives the card to write
(`ChartIntent`), the refusal of the request (`ChartRefusal`), or the read it
needs first (`Reads`). It decides the select, the cut to the largest members,
the window and the period the title states, the order and the change. It reads
no rows itself: the caller runs each `Reads` (`harness.frame_rows.placement_facts`,
and the members' kinds where a cut needs them) and asks again with what it gave.

A card the platform refuses for a limit a cut meets is decided once more, with
the refusal (`decide`'s `refused`), so the cut after a refusal is the same
function's choice. The caller words the result: titles, notes and which card
on the canvas already draws it stay with it.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

from dfo_frame_grammar.grammar import TimeGrain

from harness.chart_binding import (
    TopMembers,
    chart_draws,
    empty_select_refusal,
    every_series_selects,
    over_cap_dimension,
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

type ChartType = Literal["line_chart", "bar_chart", "stat_card", "table"]


@dataclass(frozen=True, kw_only=True)
class ChartRequest:
    """A chart as its caller asks for it.

    `select` binds the frame's dimensions: a dimension it leaves unbound is
    compared across every member, one it lists across those members, and `{}`
    asks for every series. `latest_periods` counts periods back from the
    latest data. `order_by_value` draws the members largest first. `change` is the change
    a headline states beside its value.
    """

    type: ChartType
    select: dict[str, Any]
    latest_periods: int | None = None
    order_by_value: bool = False
    change: dict[str, Any] | None = None


@dataclass(frozen=True, kw_only=True)
class ChartFacts:
    """What is known of a chart's frame without its rows: whether its periods
    move with the data (`rolls`), and whether dfo-apis' analysis runner
    computed it (`derived`), whose members' kinds are not read."""

    rolls: bool
    derived: bool = False


@dataclass(frozen=True, kw_only=True)
class Placement:
    """What the reads of a chart's frame gave so far: the facts of the latest
    read, None when none ran or it failed; whether a read ran; and whether the
    members' kinds were asked for, so a cut that still lacks them gives none."""

    facts: PlacementFacts | None = None
    read: bool = False
    kinds_tried: bool = False


@dataclass(frozen=True, kw_only=True)
class Reads:
    """The read `decide` needs before it decides: the frame's rows under
    `query`, after a read of the members' kinds when `kinds`."""

    query: PlacementQuery
    kinds: bool = False


@dataclass(frozen=True, kw_only=True)
class ChartIntent:
    """The card to write: its select, window, order and change as the intent
    names them, the period its title states (None when none can, or a cut's
    suffix states it), and the cut its select draws, None for none."""

    select: dict[str, Any]
    window: dict[str, Any] | None
    order: dict[str, str] | None
    change: dict[str, Any] | None
    period: str | None
    cut: TopMembers | None


@dataclass(frozen=True, kw_only=True)
class ChartRefusal:
    """A request no card is written for, with the refusal's body."""

    refusal: dict[str, Any]


# The platform limits, by chart type, whose refusal of a write is met by
# cutting the chart to its largest members (`cut_refused`). The series estimate
# (`MAX_SERIES_PER_COMPONENT`) bounds every component type, `stat_card`
# included, but a `stat_card` draws one series, so a cut cannot meet it and it
# has no entry.
_CUT_LIMITS = {
    "line_chart": frozenset({"MAX_LINE_CHART_SERIES", "MAX_SERIES_PER_COMPONENT"}),
    "table": frozenset({"MAX_TABLE_ROWS", "MAX_SERIES_PER_COMPONENT"}),
}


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


def cut_dimension(
    request: ChartRequest, select: dict[str, Any], view: dict[str, Any], *, rolls: bool
) -> tuple[str, int] | None:
    """The one dimension whose members a cut of `select` lists, with how many
    distinct members it lists, or leaves unbound where the view counts them.
    None when the chart's period moves with the data (`request.latest_periods`
    set, or a frame that `rolls`), since a list picked today would not follow
    it, or when no one dimension multiplies."""
    if pick_is_unfollowed(rolling=rolls, latest_periods=request.latest_periods is not None):
        return None
    return over_cap_dimension(select=select, view=view)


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


def _card_period(
    request: ChartRequest,
    *,
    view: Mapping[str, Any],
    rolls: bool,
    select: dict[str, Any],
    cut: TopMembers | None,
    drawn: str | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """The period a card's title states, None when nothing can or a cut bar
    chart's suffix states it, and the window its intent names, None for none.

    A card counting `latest_periods` back states them as relative
    periods. A card drawing every period its frame covers states them
    (`_covered_range`): a line chart, a table, and a bar chart whose select
    lists no dimension, which apis draws as one bar a period. A bar chart
    whose select lists one is drawn at one period, the latest every selected
    series holds inside its window, and a stat card states the period of its
    value; on a frame of several periods both are read from the frame's rows
    (`drawn`, `harness.frame_rows.PlacementFacts.period_at`, None when they
    were not read) and the bar chart is pinned there, since without a window
    it moves when the frame gains a newer period. A cut bar chart is pinned at
    the cut's period, which its suffix states, and a cut line chart or table
    states its frame's periods beside it."""
    if request.latest_periods is not None:
        return _latest_text(request.latest_periods, view), latest_window(request.latest_periods)
    at_one = drawn_at_one(request.type, select)
    if cut is not None and at_one:
        return None, {"start": cut.period, "end": cut.period}
    covered = _covered_range(view, rolls=rolls)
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
    request: ChartRequest, select: Mapping[str, Any], view: Mapping[str, Any], *, rolls: bool
) -> bool:
    """Whether an uncut card drawing `select` states the period read from its
    frame's rows (`_card_period`)."""
    covered = _covered_range(view, rolls=rolls)
    return (
        request.latest_periods is None
        and covered is not None
        and covered[1]
        and drawn_at_one(request.type, select)
    )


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
    facts: ChartFacts,
    *,
    select: dict[str, Any],
    cut: TopMembers | None,
    drawn: str | None,
) -> ChartIntent:
    period, window = _card_period(
        request, view=view, rolls=facts.rolls, select=select, cut=cut, drawn=drawn
    )
    return ChartIntent(
        select=select,
        window=window,
        order=_card_order(request, cut),
        change=request.change,
        period=period,
        cut=cut,
    )


def _query(
    request: ChartRequest,
    view: dict[str, Any],
    facts: ChartFacts,
    *,
    select: dict[str, Any],
    candidates: tuple[dict[str, Any], ...] | None,
) -> PlacementQuery:
    covered = _covered_range(view, rolls=facts.rolls)
    return PlacementQuery(
        type=request.type,
        select=select,
        view=view,
        candidates=candidates,
        cuts=not pick_is_unfollowed(
            rolling=facts.rolls, latest_periods=request.latest_periods is not None
        ),
        periods=request.latest_periods is None and covered is not None and covered[1],
    )


def _cut_of(placed: Placement, facts: ChartFacts, query: PlacementQuery) -> Narrowed | Reads | None:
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
) -> ChartIntent | ChartRefusal | Reads | None:
    """The card `request` writes on a frame with `view`, its refusal, or the
    read it needs first; with `refused`, the platform's refusal of that card's
    write, the card to write in its place, or None to keep the refusal.

    A select of a shape the platform refuses is refused. The platform refuses
    an empty select, so one that names every series is written for it, the
    first the frame's rows hold a value on throughout; a frame that cannot be
    read confirms none, and its refusal says so, and a view that states no
    dimensions gives nothing to write one from. A select dfo-apis certainly
    refuses for its series (`over_series_limit`) is cut to the largest members
    of its one multiplying dimension before the write; one no cut narrows is
    written as asked, since the platform judges only the asked select or a cut.
    The rows are read only when the card needs them: for the select written
    for `{}`, for that cut, or for the period an uncut card states.

    After a refusal for a limit a cut meets (`cut_refused`), a card whose select
    was not cut is cut once to the largest members its frame ranks and written
    again, from the cut the first read planned or else from a read of its own
    (`recut`). A select listing no more distinct members of the dimension than
    the chart draws, or leaving it unbound where the view counts no more, is not
    cut, nor is a facet column, a chart whose period moves with the data, or a
    select with no one dimension that multiplies.
    """
    own = request.select
    if (issue := select_binding_ok(type_=request.type, select=own, view=view)) is not None:
        return ChartRefusal(refusal=issue)
    candidates = None
    if own == {} and view.get("dimensions"):
        # `every_series_selects` keeps only selects whose shape passes
        # `select_binding_ok`.
        candidates = tuple(every_series_selects(type_=request.type, view=view))
        if not candidates:
            return ChartRefusal(
                refusal=empty_select_refusal(type_=request.type, view=view, unread=False)
            )
    query = _query(request, view, facts, select=own, candidates=candidates)
    over = functools.partial(over_series_limit, type_=request.type, view=view)
    if not placement.read and (
        candidates is not None
        or (over(select=own) and cut_dimension(request, own, view, rolls=facts.rolls) is not None)
        or _reads_period(request, own, view, rolls=facts.rolls)
    ):
        return Reads(query=query)
    read = placement.facts
    base = own
    if read is not None and read.select is not None:
        base = read.select
    elif candidates is not None:
        return ChartRefusal(
            refusal=empty_select_refusal(type_=request.type, view=view, unread=read is None)
        )
    if refused is None:
        return _first_write(request, view, facts, placement, query=query, base=base)
    return _after_refusal(
        request, view, facts, placement, query=query, base=base, refused=refused, recut=recut
    )


def _first_write(
    request: ChartRequest,
    view: dict[str, Any],
    facts: ChartFacts,
    placement: Placement,
    *,
    query: PlacementQuery,
    base: dict[str, Any],
) -> ChartIntent | Reads:
    """The card first written for `request`, whose select before any cut is
    `base`, or the read of the members' kinds its cut needs (`decide`)."""
    over = functools.partial(over_series_limit, type_=request.type, view=view)
    select, cut = base, None
    if over(select=base):
        narrowed = _cut_of(placement, facts, query)
        if isinstance(narrowed, Reads):
            return narrowed
        if narrowed is not None:
            select, cut = narrowed.select, narrowed.cut
        elif over(select=select):
            select = request.select
    read = placement.facts
    drawn = None if read is None else read.period_at(select)
    return _intent(request, view, facts, select=select, cut=cut, drawn=drawn)


def _after_refusal(
    request: ChartRequest,
    view: dict[str, Any],
    facts: ChartFacts,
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
    dimension = (
        read.dimension
        if read is not None
        else cut_dimension(request, base, view, rolls=facts.rolls)
    )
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
    drawn = None if source.facts is None else source.facts.period_at(narrowed.select)
    return _intent(request, view, facts, select=narrowed.select, cut=narrowed.cut, drawn=drawn)
