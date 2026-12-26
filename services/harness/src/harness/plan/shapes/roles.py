"""The frame-shape algebra: what a step's output looks like, and what may read it.

A retrieval and every calculation verb downstream of it produces a frame with
a shape -- which role columns it keeps one row per, how many measures it
carries, what kind of number its `value` column holds, whether its rows are
real observations or a collapsed span, whether a rank limit kept only some
entities and cut rows out of it, whether its places mix levels, and which
retrievals it ultimately rests on. `FrameShape`
states that shape as a value; the ten transforms below compute one verb's
output shape from its input's; `rejects` states, for one verb reading one
shape, the reason it may not -- reader-facing prose, or `None` when it may.

This module imports no requirement or operation class. Every transform and
every `rejects` rule takes primitives -- `FrameShape`, `RoleDimension`,
`Period`, plain strings and enums -- which is what lets both `harness.plan.model.plan`
(driving it from requirements) and `harness.pipeline.compilation.shapes` (driving it from
operations, through a wrapper that resolves each role to a source column)
share one rule set with no import cycle between them.

`rejects` is the single place a verb's *in* rule is written. A caller that
wants to know whether a step may run calls it before building the step;
nothing here raises -- a `FrameShape` and a `RoleDimension` are themselves
unconditionally constructible, since it is `rejects`, not construction, that
carries every rule a legal plan has to satisfy.

`roles_named` is the single place a role phrase is matched to a role
dimension: an `axis`, a `denominator_axis`, and the compiler's lookup of the
column behind either.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import Final, Protocol

from harness.plan.shapes.rules import (
    FIXED,
    EndDrift,
    FrameShape,
    MeasureCount,
    MovingYear,
    NamedRole,
    PeriodDrift,
    RoleDimension,
    SideRole,
    StartDrift,
    TimeLabel,
    ValueKind,
    YearFilter,
    Years,
    first_year,
    join_key_pairs,
    last_year,
    named_rule,
    one_figure_remedy,
    paired_years,
    role_named,
    roles_named,
    select_role,
    shape_spans_years,
    sides_kept,
    spans_years,
    stays,
)
from harness.plan.terms.parties import across_party
from harness.plan.terms.records import (
    DenominatorScope,
    GrowthChange,
    Identifier,
    MemberIn,
    Period,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    Predicate,
    Reduction,
    RollingWindow,
    ValueThreshold,
)

# The measure count of a family read separately whose source lists none of its
# StatVars, or one of a capped list: more than one, how many unstated.
SEVERAL: Final = "several"


class LevelRole(NamedRole, Protocol):
    """What `level_filter` reads of a role dimension: a `RoleDimension`, or the compiler's wrapper of one."""

    @property
    def requirement_id(self) -> Identifier: ...

    @property
    def open(self) -> bool: ...

    @property
    def level_filterable(self) -> bool: ...


def pooling_remedy(*, one_figure: bool, each_side: bool = False) -> str:
    """How a refusal tells a side holding several members to pool them, as its reader takes them.

    Per year always: an aggregate whose `group_by` keeps `period`. One
    figure (`one_figure_remedy`) only where `one_figure` says the reader
    takes one: never for a keyed side, which keeps one series per key, nor
    for a `compare` or a `sum_of`, which pair yearly series.
    """
    per_year = "pool the members per year with an `aggregate` whose `group_by` keeps `period`"
    if not one_figure:
        return per_year
    return f"{per_year}, or, {one_figure_remedy(each_side=each_side)}"


def open_on_whole_side[R: SideRole](roles: Sequence[R], *, keyed: str | None) -> R | None:
    """The first open dimension a side naming no entity reads whole, or `None` when it reads none.

    A two-sided step reads such a side as one series on every dimension but
    the one it is keyed by (`keyed`, the role phrase of a keyed `share_of`
    or `quotient_of` side). An open dimension holds every member of a party
    nobody named, so the side cannot say which it reads. A breakdown's codes
    are left to the reading verb. `harness.plan.model.plan` refuses the plan and
    `harness.pipeline.compilation.compile` the operation on this one rule
    (`open_whole_side_reason`).
    """
    key = role_named(roles, keyed) if keyed is not None else None
    return next(
        (role for role in roles if role.open and not role.breakdown and role is not key), None
    )


def open_whole_side_reason(role: SideRole, *, one_figure: bool, keyable: bool = False) -> str:
    """Why a side reading `role` (`open_on_whole_side`) whole is refused, and every way to fix it.

    `one_figure` is whether the reader takes one figure from each side, an
    un-keyed `share_of` or `quotient_of` (`pooling_remedy`). `keyable` is
    whether the side is that reader's numerator, which the reader keys on
    `role` once it states `axis`, giving one figure per member. That is the
    repair for "ODA per person in each country".
    """
    key = f"key the step on {role.role!r} with `axis`, one figure per member, " if keyable else ""
    return (
        f"whose requirement covers every {role.role!r} and names none of them, so the side "
        f"cannot say which it reads; {key}name them in the requirement's `entities`, or "
        f"{pooling_remedy(one_figure=one_figure, each_side=True)}"
    )


def place_role(role: str | None) -> bool:
    """Whether a dimension under `role` holds the places the measure is about.

    `role` is the role its entities state, `None` for entities stating none,
    or the requirement's `across`. A breakdown's dimension is never one.
    """
    return role is None or across_party(role) == "place"


def windowed(
    shape: FrameShape, window: Period | None, rolling: RollingWindow | None = None
) -> tuple[Period | None, PeriodDrift]:
    """Return the years of `shape` that a rank or growth `window` keeps, and how newer data moves them.

    Either side unbounded leaves the other. `rolling` names the window's
    ends that follow the newest data. The years are `None` only when both
    are unbounded, or when the window keeps none of them:
    `_rejects_rank_window` refuses a window that shares no year with a
    bounded period before any caller reads this.
    """
    if window is None:
        return shape.period, shape.drift
    period = shape.period if shape.period is not None else window
    years = Years.of(period, shape.drift)
    start = rolling.window_start if rolling is not None else None
    years = years.from_year(
        window.start,
        moves=StartDrift.FIXED if start is None else StartDrift.ANCHOR,
        offset=None if start is None else start.offset,
    )
    end = rolling.window_end if rolling is not None else None
    years = years.to_year(
        window.end,
        moves=EndDrift.FIXED if end is None else EndDrift.ANCHOR,
        offset=None if end is None else end.offset,
    )
    return years.held()


@named_rule
def years_run_out(shape: FrameShape) -> str | None:
    """Why newer data leaves `shape` no year, or `None` when it keeps some.

    A bound that follows the anchor sets the first year, or will once it
    passes a fixed one (`StartDrift.TRAILS`), and a fixed bound caps
    the last year: the end is fixed, or a moving end stops at `until`. Each
    new year moves the first year a year closer to that cap, whichever step
    states either bound, until the frame keeps none (`stays`). A window or
    a filter keeping one year on the anchor over years a fixed bound caps
    runs out the same way. `harness.plan.model.plan` and `harness.pipeline.compilation.shapes` read
    this on every step's output, so a first year that follows the newest data is
    refused against a fixed last year in the same filter or window as in a
    step it reads, or on the other side of a two-sided verb.
    """
    drift = shape.drift
    if stays(first_year(drift), last_year(drift), after=False):
        return None
    return (
        f"its first year follows the newest data and {_fixed_cap(shape)} caps the years it "
        "reads, here or in a step it reads, so each new year moves the first year toward "
        "that last year until no year is left; have the last year follow the newest data "
        "too, or fix the first year"
    )


def anchor_year_stays(drift: PeriodDrift) -> bool:
    """Whether a year on the anchor stays inside the years of a frame moving as `drift` says.

    A fixed bound that caps the last year, a fixed end or a moving end that
    stops at `until`, leaves it behind (`stays`).
    """
    return stays(MovingYear(moves=EndDrift.ANCHOR), last_year(drift), after=False)


def _fixed_cap(shape: FrameShape) -> str:
    """The fixed last year that caps `shape`'s years, as a refusal names it."""
    until = shape.drift.until
    cap = until if until is not None else shape.period.end if shape.period else None
    return "a fixed last year" if cap is None else f"a fixed last year, {cap},"


def growth_endpoint_leaves(
    shape: FrameShape, window: Period, rolling: RollingWindow | None
) -> str | None:
    """Why newer data takes a growth window's first or last year out of `shape`, or `None`.

    `run_growth` reads each entity's values in exactly those two years and
    leaves out an entity missing either (`endpoint_missing`), so each has to
    stay a year the input holds, where a rank window keeps reading whatever
    years it shares with the input (`windowed`). An endpoint that
    follows the newest data leaves an input whose last year a fixed bound
    caps: the end is fixed, or a moving end stops at `until`. A fixed
    endpoint leaves an input whose first year rises with the newest data,
    or will once it passes a fixed one (`StartDrift.TRAILS`). An
    endpoint that follows the newest data over a first year doing the same
    moves with it (`stays`). `harness.plan.model.plan` and `harness.pipeline.compilation.shapes`
    read this on every growth.
    """
    first, last = first_year(shape.drift), last_year(shape.drift)
    for name, year, relative in (
        ("first", window.start, rolling.window_start if rolling is not None else None),
        ("last", window.end, rolling.window_end if rolling is not None else None),
    ):
        endpoint = (
            MovingYear()
            if relative is None
            else MovingYear(moves=EndDrift.ANCHOR, offset=relative.offset)
        )
        if not stays(endpoint, last, after=False):
            return (
                f"a growth reads each entity's values in its window's first and last years, and "
                f"its {name} year follows the newest data while {_fixed_cap(shape)} caps this "
                "input, so "
                "newer data moves that year past the input's years and leaves out every "
                "entity; have the input's last year follow the newest data too, or fix the "
                "window's years"
            )
        if not stays(endpoint, first, after=True):
            return (
                f"a growth reads each entity's values in its window's first and last years, and "
                f"its {name} year, {year}, is fixed while this input's first year follows the "
                "newest data, so newer data moves the input's first year past it and leaves out "
                "every entity; have that window year follow the newest data too, or fix the "
                "input's first year"
            )
    return None


def window_outside(shape: FrameShape, window: Period) -> str | None:
    """Why a growth `window` reaches a year outside the years `shape` holds, or `None`.

    A retrieval's years start at its dataset's first year on record for a
    read of its whole history, and at the stated start otherwise
    (`harness.plan.model.plan.retrieved_period`), so a window starting before the
    stated start fits a whole-history read. A shape with no period holds no
    years for a window to fall outside. `harness.plan.model.plan` and
    `harness.pipeline.compilation.compile` read this on every growth.
    """
    held = shape.period
    if held is None or held.covers(window):
        return None
    return (
        f"growth window ({window.start}-{window.end}) falls outside its input's period "
        f"({held.start}-{held.end})"
    )


@named_rule
def anchor_misses(sides: Sequence[FrameShape], anchored: Collection[str]) -> str | None:
    """Why a two-sided step's open side can lack the years its other side follows, or `None`.

    `anchored` is the retrievals the run resolves the step's newest year
    over (`harness.plan.model.text.anchored_over`). A side whose first or last year
    follows that year keeps years counted from it as newer data arrives. A
    side whose last year is each series' own newest (`EndDrift.DATA`)
    reaches the year only when it is resolved over that side's retrievals
    too: otherwise the side's dataset can lag the other's, and the two
    share no year once the other reports one it lacks. A rolling bound on a
    step reading both sides resolves the year over both. `stays` takes a
    last year on each series' own newest as reaching the newest year, which
    this rule makes true. `harness.plan.model.plan` and `harness.pipeline.compilation.shapes` read
    it on every step with two sides.
    """
    if not any(_follows_the_anchor(side.drift) for side in sides):
        return None
    missed = sorted(
        {
            root
            for side in sides
            if side.drift.end is EndDrift.DATA
            for root in side.roots
            if root not in anchored
        }
    )
    if not missed:
        return None
    return (
        f"one side's years follow the newest year, read over {sorted(anchored)!r}, and the "
        f"other ends at each series' own newest year over {missed!r}, which that newest year "
        "is not read over, so once one dataset reports a year the other lacks the sides "
        "share no year; state the rolling bound on a step that reads both sides, where the "
        "newest year is read over both, or fix the years"
    )


def _follows_the_anchor(drift: PeriodDrift) -> bool:
    """Whether a bound on the anchor sets, or will set, a frame's first or last year."""
    return drift.end is EndDrift.ANCHOR or first_year(drift).rises


def _merged_time(left: FrameShape, right: FrameShape) -> TimeLabel:
    """The period label a two-sided verb's output carries: a `SPAN`, else `PICKED`, else `OBSERVATION`.

    Both sides match on the period label, so `_rejects_paired_periods` lets a
    span on one side through only against the same span on the other, and a
    picked frame only against a series covering its years, whose rows it matches on
    each entity's picked year. The output keeps the narrower label.
    """
    times = (left.time, right.time)
    if TimeLabel.SPAN in times:
        return TimeLabel.SPAN
    if TimeLabel.PICKED in times:
        return TimeLabel.PICKED
    return TimeLabel.OBSERVATION


def _merged_span_of(left: FrameShape, right: FrameShape) -> Identifier | None:
    """The step a two-sided verb's output span is named for: the one both sides name, else `None`."""
    return left.span_of if left.span_of == right.span_of else None


def _merged_roots(
    left: tuple[Identifier, ...], right: tuple[Identifier, ...]
) -> tuple[Identifier, ...]:
    """Return the sorted union of two sides' retrieval roots."""
    return tuple(sorted(set(left) | set(right)))


def _without_level_filterability(roles: Sequence[RoleDimension]) -> tuple[RoleDimension, ...]:
    """Roles after a calculation that no longer proves their type columns survived."""
    return tuple(replace(role, level_filterable=False) for role in roles)


def _role_key(role: RoleDimension) -> tuple[Identifier, str | None]:
    """Return the stable identity used to carry a role through a filter."""
    return (role.requirement_id, role.role)


# --- The ten transforms ----------------------------------------------------


def retrieved(
    *,
    requirement_id: Identifier,
    roles: Sequence[RoleDimension],
    period: Period,
    measures: MeasureCount,
    unsummable_axes: tuple[str, ...] | None = None,
    binds_unsummable_axis: bool = False,
    sum_unstated: bool = False,
    end_open: bool = False,
) -> FrameShape:
    """The shape a fresh `get_data` retrieval carries.

    `roles` names every role column the selected source resolves that
    `requirement_id`'s entities resolve under, the column its `across`
    covers, and the column its breakdown's codes sit in; each is re-stamped
    with this requirement's own id and `narrowed=False`, since nothing has
    filtered the retrieval yet. The caller's own `role` and `breakdown`
    values are kept, and this function states which requirement a role
    belongs to and whether it is narrowed.
    `measures`, `unsummable_axes`, `binds_unsummable_axis` and `sum_unstated` are
    the caller's (see `FrameShape`).
    Each role states whether a place-level filter may read it
    (`level_filterable`) and whether it holds places at every level
    (`mixed_levels`). The plan marks every open role filterable and none
    mixed, since it cannot know which axis an `across` word covers. The
    compiler states both from the selected source: only a source that leaves
    `observationAbout` open over several places mixes levels
    (`harness.pipeline.evidence.entities.opens_place_axis`).

    `end_open` says the retrieval states no end year (`period_end_open`), so
    newer data adds years after `period`, up to each series' own newest
    (`EndDrift.DATA`).
    """
    return FrameShape(
        roles=tuple(replace(role, requirement_id=requirement_id, narrowed=False) for role in roles),
        measures=measures,
        retrieval=True,
        value=ValueKind.MEASURED,
        time=TimeLabel.OBSERVATION,
        period=period,
        one_row_per_entity=False,
        cut_per_period=False,
        limited=False,
        roots=(requirement_id,),
        unsummable_axes=unsummable_axes,
        binds_unsummable_axis=binds_unsummable_axis,
        sum_unstated=sum_unstated,
        drift=PeriodDrift(end=EndDrift.DATA if end_open else EndDrift.FIXED),
    )


def _read_measures(shape: FrameShape) -> MeasureCount:
    """The measures a verb other than `filter` reads of `shape`: one when the runner
    sums it on read (`FrameShape.summed_on_read`), else its own count."""
    return 1 if shape.summed_on_read else shape.measures


def aggregated(
    shape: FrameShape,
    *,
    reduction: Reduction,
    by_entity: bool,
    by_period: bool,
    by_breakdown: bool = False,
    by: str | None = None,
    kept_open: Collection[str] = (),
    left_out_of: Collection[str] = (),
    step_id: Identifier | None,
) -> FrameShape:
    """The shape `aggregate` produces, reducing `shape` by `reduction` per entity and/or period.

    Role dimensions survive only when the group keeps entity apart, except
    the breakdown's, which a group by breakdown keeps alone. A group by
    entity keeps the parties the requirement names and sums an open
    dimension away, as it sums the periods a group without period. The frame
    becomes one row per entity exactly when the group does not keep
    period apart. `measures` is the input's as the runner reads it
    (`_read_measures`), and `value`, `period` and its `drift` carry through
    unchanged, since aggregate reduces rows and leaves what they measure
    alone. `cut_per_period` survives
    only a group by both entity and period, which keeps the gaps; a group by
    period alone totals each period's kept rows, and any group without
    period is refused over a cut frame. Mixed levels survive only a group by
    entity that sums no open dimension. A group summing the open place
    dimension is refused over them. A group that keeps period apart keeps
    the input's own period labels, a `SPAN` included. Any other group
    labels each row with the period that supplied its value under a `max`
    or `min`, as analysis-mcp does: over a series
    of years that is one `PICKED` year per row (a single year when the
    period holds one and newer data adds none, `spans_years`), and over a
    `SPAN` it is the span itself. A `sum` or
    `mean` over any other group collapses the periods into a `SPAN`. Over a
    `PICKED` input analysis-mcp labels that span with the picked years the
    rows hold, which only the data decides, so its `period` is `None`. A
    span the aggregate writes is named for `step_id`, and one it keeps
    keeps its name (`FrameShape.span_of`).

    `sides_kept` says which dimensions a group by entity keeps, from the one
    side `by` states, the open ones `kept_open` names, and the sides
    `left_out_of` names, whose members the sum leaves some of out.
    """
    period = shape.period
    if by_period:
        time = shape.time
    elif reduction in (Reduction.MAX, Reduction.MIN) and shape.time is not TimeLabel.SPAN:
        time = TimeLabel.PICKED if shape_spans_years(shape) else TimeLabel.OBSERVATION
    else:
        time = TimeLabel.SPAN
        if shape.time is TimeLabel.PICKED:
            period = None
    drift = shape.drift if period is not None else FIXED
    if by_entity:
        roles = sides_kept(shape.roles, by=by, kept_open=kept_open, left_out_of=left_out_of)
    elif by_breakdown:
        roles = tuple(role for role in shape.roles if role.breakdown)
    else:
        roles = ()
    roles = _without_level_filterability(roles)
    return FrameShape(
        roles=roles,
        measures=_read_measures(shape),
        value=shape.value,
        time=time,
        period=period,
        one_row_per_entity=not by_period,
        cut_per_period=shape.cut_per_period and by_entity and by_period,
        limited=shape.limited,
        roots=shape.roots,
        unsummable_axes=shape.unsummable_axes,
        binds_unsummable_axis=shape.binds_unsummable_axis,
        sum_unstated=shape.sum_unstated,
        composed_unit=shape.composed_unit,
        drift=drift,
        span_of=_span_of(time, shape, step_id),
    )


def _span_of(time: TimeLabel, shape: FrameShape, step_id: Identifier | None) -> Identifier | None:
    """The step a step's output span is named for: its input's when it keeps the input's span, else `step_id`."""
    if time is not TimeLabel.SPAN:
        return None
    return shape.span_of if shape.time is TimeLabel.SPAN else step_id


def grown(
    shape: FrameShape,
    *,
    change: GrowthChange,
    window: Period,
    rolling: RollingWindow | None = None,
    step_id: Identifier | None,
) -> FrameShape:
    """The shape `growth` produces over `window`, read as `change` says.

    Every row is labelled with `window` itself, the interval
    `window_start/window_end`, as `run_growth` labels its output, so the
    frame is a `SPAN` over `window`. A relative change reads as a
    dimensionless `RATIO`; an absolute change reads as a `DIFFERENCE` in the input's own unit, or in percentage
    points when the input was a `RATIO`. An absolute change over an
    `ORDINAL` input is a count of places and stays `ORDINAL`.
    An absolute change stays in its input's unit, a composed one included;
    a relative change is a fraction in `RELATIVE_CHANGE_UNIT`. `rolling` names
    the window's ends that follow the newest data, and the frame moves as the years of `shape` the
    window keeps do (`windowed`), though the window, and so the label, is
    stated whatever years the data leaves. The span is named for `step_id`.
    """
    if change is GrowthChange.RELATIVE:
        value = ValueKind.RATIO
    elif shape.value is ValueKind.ORDINAL:
        value = ValueKind.ORDINAL
    else:
        value = ValueKind.DIFFERENCE
    roles = _without_level_filterability(shape.roles)
    return FrameShape(
        roles=roles,
        measures=_read_measures(shape),
        value=value,
        time=TimeLabel.SPAN,
        period=window,
        one_row_per_entity=True,
        cut_per_period=False,
        limited=shape.limited,
        roots=shape.roots,
        unsummable_axes=shape.unsummable_axes,
        binds_unsummable_axis=shape.binds_unsummable_axis,
        sum_unstated=shape.sum_unstated,
        composed_unit=shape.composed_unit and change is GrowthChange.ABSOLUTE,
        drift=replace(windowed(shape, window, rolling)[1], decided_by_data=False),
        span_of=step_id,
    )


def ranked(
    shape: FrameShape,
    *,
    axis: str | None,
    window: Period | None,
    per_period: bool,
    limit: int | None,
    rolling: RollingWindow | None = None,
    step_id: Identifier | None,
) -> FrameShape:
    """The shape `rank` produces, in its collapsing or per-period mode.

    `axis` selects which of `shape`'s role dimensions the output keeps;
    `None` with a single input role picks that lone role. Collapse mode
    (`per_period=False`) carries the entity's own measured `value`, labelled
    a `SPAN`. Per-period mode keeps one row per entity per period of its
    input, with the input's own period labels, and carries the axis role's
    own `narrowed` flag forward unchanged, since that flag is what the
    population/axis rules and the per-period growth rule both read
    afterwards. Its `value` is the rank position itself, an
    `ORDINAL`, unless `limit` is set: a limited ranking keeps each period's
    top entities with their measured values, as `run_rank` writes them, and
    marks the frame `cut_per_period` when it spans, or newer data makes it
    span, more than one real period. A `SPAN` input holds one period, so has no gap to leave. A
    per-period rank over a frame already cut keeps its gaps. Either mode
    marks the frame `limited` when `limit` is set.

    The output's `period` is the years of the input's period the window
    keeps: `run_rank` labels a collapsed row with the extent of the periods
    it ranked, so a 2010-2025 window over 2018-2022 labels each row
    `2018/2022`. Over a `SPAN`, `_rejects_rank` admits only a window that
    contains it, so the period stays the span's own. `rolling` names the
    window's ends that follow the newest data, which move the years it
    keeps (`windowed`). A span the rank writes is named for `step_id`. A
    per-period rank keeps its input's span and its name, and so does a
    collapsing rank over a span with no window (`FrameShape.span_of`).
    """
    axis_role = select_role(shape.roles, axis)
    roles = _without_level_filterability((axis_role,) if axis_role is not None else ())
    period, drift = windowed(shape, window, rolling)
    limited = limit is not None or shape.limited
    if per_period:
        return FrameShape(
            roles=roles,
            measures=1,
            value=ValueKind.ORDINAL if limit is None else shape.value,
            time=shape.time,
            period=period,
            one_row_per_entity=False,
            cut_per_period=(limit is not None or shape.cut_per_period)
            and shape.time is TimeLabel.OBSERVATION
            and spans_years(period, drift),
            limited=limited,
            roots=shape.roots,
            composed_unit=shape.composed_unit and limit is not None,
            drift=drift,
            span_of=shape.span_of,
        )
    return FrameShape(
        roles=roles,
        measures=_read_measures(shape),
        value=shape.value,
        time=TimeLabel.SPAN,
        period=period,
        one_row_per_entity=True,
        cut_per_period=False,
        limited=limited,
        roots=shape.roots,
        unsummable_axes=shape.unsummable_axes,
        binds_unsummable_axis=shape.binds_unsummable_axis,
        sum_unstated=shape.sum_unstated,
        composed_unit=shape.composed_unit,
        drift=drift,
        span_of=_span_of(TimeLabel.SPAN, shape, step_id) if window is None else step_id,
    )


type _ThresholdEnd = tuple[int, int | None]


def _threshold_ends(
    threshold: PeriodThreshold,
) -> tuple[_ThresholdEnd | None, _ThresholdEnd | None]:
    """The first and the last year `threshold` keeps, each `None` where it bounds no such end.

    Each end is a year today and its offset on the anchor, `None` for a
    fixed threshold. `gte`, `lte` and `eq` close on their own year, `gt` on
    the year after and `lt` on the year before. `ne` bounds neither end.
    """
    rolling = threshold.rolling
    first = last = None
    if threshold.op in ("gt", "gte", "eq"):
        after = 1 if threshold.op == "gt" else 0
        first = (threshold.year + after, None if rolling is None else rolling.offset + after)
    if threshold.op in ("lt", "lte", "eq"):
        before = 1 if threshold.op == "lt" else 0
        last = (threshold.year - before, None if rolling is None else rolling.offset - before)
    return first, last


def _listed_thresholds(listed: PeriodIn) -> list[PeriodThreshold]:
    """The fixed thresholds that keep `listed`'s years: its first and last year as bounds, and an `ne` on each year between it does not list."""
    first, last = listed.years[0], listed.years[-1]
    between = sorted(set(range(first + 1, last)) - set(listed.years))
    return [
        PeriodThreshold(op="gte", year=first),
        PeriodThreshold(op="lte", year=last),
        *(PeriodThreshold(op="ne", year=year) for year in between),
    ]


def _kept_years(
    thresholds: Sequence[PeriodThreshold],
) -> tuple[MovingYear | None, MovingYear | None]:
    """The first and the last year `thresholds` keep, today and as newer data moves them.

    The latest first year and the earliest last year any threshold sets
    hold. A threshold stated with `rolling` sets a year on the anchor at its
    offset (one more for `gt`, one less for `lt`), and a fixed one a fixed
    year. A first year on the anchor behind a fixed one trails it, and a
    last year on the anchor before a fixed one stops at it (`until`). One
    that a fixed year bounds the other way today does not pass it.
    """
    ends = [_threshold_ends(threshold) for threshold in thresholds]
    firsts = [first for first, _ in ends if first is not None]
    lasts = [last for _, last in ends if last is not None]
    return _kept_year(firsts, first=True), _kept_year(lasts, first=False)


def _kept_year(ends: Sequence[_ThresholdEnd], *, first: bool) -> MovingYear | None:
    """The first year, when `first`, or the last year that `ends` keep together (`_kept_years`).

    Each end is a year today and its offset on the anchor (`_threshold_ends`).
    """
    pick = max if first else min
    fixed = pick((year for year, offset in ends if offset is None), default=None)
    rolling = pick(((year, offset) for year, offset in ends if offset is not None), default=None)
    if rolling is None:
        return None if fixed is None else MovingYear(today=fixed)
    year, offset = rolling
    if fixed is None or (year >= fixed if first else year < fixed):
        until = None if first else fixed
        return MovingYear(moves=EndDrift.ANCHOR, offset=offset, until=until, today=year)
    return MovingYear(trails=first, offset=offset if first else None, today=fixed)


def year_filter(
    period: Period | None, predicates: Sequence[Predicate], *, drift: PeriodDrift = FIXED
) -> YearFilter | str:
    """Read the `PeriodThreshold` predicates in `predicates` against `period`, moving as `drift` says.

    `eq` leaves one year, `_threshold_ends` closes the others on a bound, and
    `ne` removes its year, which moves an end only when that year is the
    first or the last left. `year != 2020` over 2020-2021 is therefore 2021
    alone, and `year != 2021` over 2020-2022 leaves 2020-2022. The frame
    keeps the years an `ne` removes as removed (`PeriodDrift.excluded`),
    here and in every later step, so a later bound or window ending on one
    of them ends on the year beyond it. An `ne` names a fixed year over
    years that newer data does not move, since `harness.plan.model.plan` refuses any
    other (`RollingIssue.EXCLUSION_ROLLS`). A filter
    with no year predicate leaves `period` as it is and leaves no one year,
    whatever `period` spans. An unbounded `period` stays unbounded, and one
    year stands over it only where an `eq` or a pair of meeting bounds names
    it. A `PeriodIn` keeps its years: it bounds the first and the last at its
    first and last year and removes each year between that it does not list
    (`_listed_thresholds`). Predicates that leave no year of `period` return
    the refusal reason: bounds that cross, an `eq` year outside `period` or
    its bounds, two different `eq` years, `ne` years that remove every year
    left, or a `PeriodIn` year that `period` does not hold.

    A threshold stated with `rolling` follows the newest data. A first year
    such a threshold sets moves with it, a last year it sets follows the
    anchor at the offset of that year (`EndDrift.ANCHOR`), the threshold's
    own for `lte` and `eq` and one less for `lt`, and a fixed last year
    stops a `period` that newer data widens there. `year >= 2024`
    over 2024 with no end year leaves 2024 today and 2025 with it
    once 2025 arrives, so it leaves no one year. A first year that follows
    the newest data below a fixed last year leaves years today, and newer
    data none (`years_run_out`).
    """
    listed = [p for p in predicates if isinstance(p, PeriodIn)]
    thresholds = [p for p in predicates if isinstance(p, PeriodThreshold)] + [
        threshold for one in listed for threshold in _listed_thresholds(one)
    ]
    by_value = any(isinstance(p, ValueThreshold) for p in predicates)
    first_kept, last_kept = _kept_years(thresholds)
    if period is None:
        named = any(p.op == "eq" for p in thresholds) or (
            first_kept is not None and last_kept is not None and first_kept.today == last_kept.today
        )
        return YearFilter(
            period=None,
            leaves_one_year=named,
            drift=drift,
            first_kept=first_kept,
            last_kept=last_kept,
            by_value=by_value,
        )
    years = Years.of(period, drift)
    unheld = sorted(
        year
        for one in listed
        for year in one.years
        if not period.start <= year <= period.end or year in drift.excluded
    )
    if unheld:
        return (
            f"the year filter keeps {', '.join(map(str, unheld))}, which "
            f"{period.start}-{period.end} does not hold"
        )
    for threshold in thresholds:
        first, last = _threshold_ends(threshold)
        if first is not None:
            year, offset = first
            moves = StartDrift.FIXED if offset is None else StartDrift.ANCHOR
            years = years.from_year(year, moves=moves, offset=offset)
        if last is not None:
            year, offset = last
            years = years.to_year(
                year, moves=EndDrift.FIXED if offset is None else EndDrift.ANCHOR, offset=offset
            )
    removed = years.drift.excluded | {t.year for t in thresholds if t.op == "ne"}
    if set(range(years.start, years.end + 1)) <= removed:
        return f"the year filter leaves no year of {period.start}-{period.end}"
    narrowed, left = replace(years, drift=replace(years.drift, excluded=removed)).held()
    assert narrowed is not None, years
    return YearFilter(
        period=narrowed,
        leaves_one_year=bool(thresholds) and not spans_years(narrowed, left),
        drift=left,
        first_kept=first_kept,
        last_kept=last_kept,
        by_value=by_value,
    )


@dataclass(frozen=True, slots=True)
class LevelFilter:
    """What a filter's `PlaceLevel` predicates keep at one level.

    `role_keys` names, as `(requirement_id, role)`, each role a predicate
    targets (`level_roles`), in predicate order. `available` is whether there
    is one and each carries the place-type column a level reads
    (`RoleDimension.level_filterable`).
    """

    role_keys: tuple[tuple[Identifier, str | None], ...] = ()
    available: bool = False


def level_roles[R: LevelRole](predicate: PlaceLevel, roles: Sequence[R]) -> tuple[R, ...]:
    """The roles of `roles` a `PlaceLevel` keeps one level of.

    A predicate stating its `role` targets the dimensions that phrase names
    (`roles_named`). One stating none targets every place dimension, else
    the one open role, such as a flow side, and nothing when several are
    open. One result is a selection. None, or several, is a refusal each
    caller words.
    """
    if predicate.role is not None:
        return roles_named(roles, predicate.role)
    places = tuple(role for role in roles if role.place)
    if places:
        return places
    open_roles = tuple(role for role in roles if role.open)
    return open_roles if len(open_roles) == 1 else ()


def level_filter(roles: Sequence[LevelRole], predicates: Sequence[Predicate]) -> LevelFilter | str:
    """Read the `PlaceLevel` predicates in `predicates` against `roles`.

    Each predicate keeps one level of the role it targets (`level_roles`).
    A predicate targeting several roles returns the refusal reason. One
    targeting none levels nothing, and a filter with no levelled role, or
    one whose role lost its place-type column, reads a level only where the
    frame is `place_typed` (`rejects`).
    """
    keys: dict[tuple[Identifier, str | None], None] = {}
    for predicate in predicates:
        if not isinstance(predicate, PlaceLevel):
            continue
        targets = level_roles(predicate, roles)
        if len(targets) > 1:
            named = predicate.role or "an omitted role"
            return (
                f"a place_level filter names {named!r}, which resolves to {len(targets)} "
                "roles; state one role"
            )
        for target in targets:
            keys[(target.requirement_id, target.role)] = None
    available = bool(keys) and all(
        role.level_filterable for role in roles if (role.requirement_id, role.role) in keys
    )
    return LevelFilter(role_keys=tuple(keys), available=available)


def filtered(
    shape: FrameShape,
    *,
    narrowed_roles: Sequence[str | None],
    years: YearFilter,
    levelled_role_keys: Sequence[tuple[Identifier, str | None]] = (),
    members: Sequence[MemberIn] = (),
) -> FrameShape:
    """The shape `filter` produces: everything `shape` carries, plus what got narrowed.

    `narrowed_roles` names the role phrases an `EntityIn` predicate matched.
    An unqualified predicate -- no `role` stated -- carries `None`, and
    since the primitives here cannot tell which single dimension it
    resolved against, it narrows every role dimension the input carries;
    `EntityIn.role` is what disambiguates when a shape carries more than
    one, and stating it narrows the dimension it names (`roles_named`)
    alone, a place word naming the place dimension. Each matching
    dimension is marked `narrowed=True` and every other field is kept.
    `years` is `year_filter`'s reading of the filter's predicates against
    `shape`'s years, which the output holds. A filter that leaves one year
    holds one row per entity. A filter keeps `cut_per_period` only while
    the years span, or newer data makes them span, more than one
    (`spans_years`), since a single period has no gap between periods, and
    always keeps `limited`. A `PICKED` frame narrowed to one year is a
    plain `OBSERVATION`: every row left is in that year. A filter leaves
    the roles of `levelled_role_keys` (`level_filter`) at one level. Each of
    `members` keeps parties it names of an open dimension, which is a named
    one from there on, holding one value where it keeps one party. Every
    filter keeps the place-type column its input carries. A
    value threshold over rows labelled with their own years leaves years
    only the data decides (`PeriodDrift.decided_by_data`). Over a span it
    keeps rows whose one label a step has already written.
    """
    narrows_every_role = None in narrowed_roles
    named = [
        role
        for phrase in narrowed_roles
        if phrase is not None
        for role in roles_named(shape.roles, phrase)
    ]
    levelled = set(levelled_role_keys)
    kept = {_role_key(role): one for one in members for role in roles_named(shape.roles, one.role)}
    roles = tuple(
        replace(
            role,
            narrowed=role.narrowed
            or narrows_every_role
            or role in named
            or _role_key(role) in kept,
            open=role.open and _role_key(role) not in kept,
            single=role.single
            or (_role_key(role) in kept and len(kept[_role_key(role)].members) == 1),
            levelled=role.levelled or _role_key(role) in levelled,
            mixed_levels=False if _role_key(role) in levelled else role.mixed_levels,
        )
        for role in shape.roles
    )
    several = spans_years(years.period, years.drift)
    picked_one_year = shape.time is TimeLabel.PICKED and not several
    drift = years.drift
    if years.by_value and shape.time is not TimeLabel.SPAN:
        drift = replace(drift, decided_by_data=True)
    return FrameShape(
        roles=roles,
        measures=shape.measures,
        value=shape.value,
        time=TimeLabel.OBSERVATION if picked_one_year else shape.time,
        period=years.period,
        one_row_per_entity=shape.one_row_per_entity or years.leaves_one_year,
        cut_per_period=shape.cut_per_period and not years.leaves_one_year and several,
        limited=shape.limited,
        roots=shape.roots,
        unsummable_axes=shape.unsummable_axes,
        binds_unsummable_axis=shape.binds_unsummable_axis,
        sum_unstated=shape.sum_unstated,
        composed_unit=shape.composed_unit,
        drift=drift,
        span_of=shape.span_of,
    )


def shared(
    numerator: FrameShape,
    denominator: FrameShape,
    *,
    axis: str | None,
    scope: DenominatorScope | None,
) -> FrameShape:
    """The shape `share_of` produces, a `RATIO` in per cent with the numerator's own axis role alone.

    Only the numerator's side decides the output's role dimension -- the one
    narrow-lineage rule every non-terminal verb here follows, so which
    requirement stands behind the output column is always answerable.
    analysis-mcp's `run_share_of` writes one row per numerator key per
    period it shares with its denominator. It drops a key the denominator
    has no group for, or one sharing no period with its group, and says so
    in its result, as `quotiented` describes for `run_quotient_of`, which
    does not make the output `limited`: a pooled denominator divides every
    entity by one total per period, and `rejects` refuses a per-axis share
    over a limited denominator. So the output is `limited` exactly when the
    numerator is, and it holds one row per entity whenever the numerator
    does: a share of each
    entity's total over 2018-2022 is one ratio per entity, which a rank
    reads with no reduction. It can also hold one row per entity when only
    the denominator does, such as a yearly series over a denominator
    filtered to one year; `one_row_per_entity` reads the numerator alone,
    and `period`, the years both sides hold (`paired_years`), then names
    the one year. `scope` takes no part in this shape. It is accepted for
    symmetry with `rejects`, which does read it.
    """
    axis_role = select_role(numerator.roles, axis) if axis is not None else None
    roles = _without_level_filterability((axis_role,) if axis_role is not None else ())
    period, drift = paired_years(numerator, denominator)
    return FrameShape(
        roles=roles,
        measures=1,
        value=ValueKind.RATIO,
        time=_merged_time(numerator, denominator),
        period=period,
        one_row_per_entity=numerator.one_row_per_entity,
        cut_per_period=False,
        limited=numerator.limited,
        roots=_merged_roots(numerator.roots, denominator.roots),
        drift=drift,
        span_of=_merged_span_of(numerator, denominator),
    )


def quotiented(
    numerator: FrameShape,
    denominator: FrameShape,
    *,
    axis: str | None,
    denominator_axis: str | None,
) -> FrameShape:
    """The shape `quotient_of` produces: the numerator's own axis role alone, in a composed unit.

    Only the numerator's side decides the output's role dimension, under the
    numerator's own phrase, as for `shared`; the denominator's phrase names
    no column of the result. analysis-mcp's `run_quotient_of` writes one row
    per numerator key per period both sides report, so the output holds one
    row per entity when either side does, and its period is the years both
    hold (`paired_years`). It drops a key the denominator has no group for and says so in
    its result, which does not make the output `limited`: only a rank
    `limit` upstream does, on the numerator, or on a denominator keyed by
    `denominator_axis`, whose missing entities take their numerator rows
    with them. A side a per-period limit cut leaves the same gaps in each
    quotient's series.
    """
    axis_role = select_role(numerator.roles, axis) if axis is not None else None
    roles = _without_level_filterability((axis_role,) if axis_role is not None else ())
    period, drift = paired_years(numerator, denominator)
    return FrameShape(
        roles=roles,
        measures=1,
        value=ValueKind.MEASURED,
        time=_merged_time(numerator, denominator),
        period=period,
        one_row_per_entity=numerator.one_row_per_entity or denominator.one_row_per_entity,
        cut_per_period=(numerator.cut_per_period or denominator.cut_per_period)
        and spans_years(period, drift),
        limited=numerator.limited or (denominator_axis is not None and denominator.limited),
        roots=_merged_roots(numerator.roots, denominator.roots),
        composed_unit=True,
        drift=drift,
        span_of=_merged_span_of(numerator, denominator),
    )


def compared(left: FrameShape, right: FrameShape) -> FrameShape:
    """The shape `compare` produces. Terminal by contract; stated for completeness.

    The difference is in the two sides' one unit, composed when theirs is.
    """
    period, drift = paired_years(left, right)
    return FrameShape(
        roles=(),
        measures=1,
        value=ValueKind.DIFFERENCE,
        time=_merged_time(left, right),
        period=period,
        one_row_per_entity=True,
        cut_per_period=False,
        limited=left.limited or right.limited,
        roots=_merged_roots(left.roots, right.roots),
        composed_unit=left.composed_unit and right.composed_unit,
        drift=drift,
        span_of=_merged_span_of(left, right),
    )


def summed_sides(left: FrameShape, right: FrameShape) -> FrameShape:
    """The shape `sum_of` produces: one series, no role dimension, over the years both sides cover.

    analysis-mcp's `run_sum_of` writes one row per period both sides report,
    under its own StatVar, with no role column, so no role dimension carries
    through to name a requirement behind it. `rejects` admits only two sides
    holding the same kind of value, which the sum keeps.
    """
    period, drift = paired_years(left, right)
    return FrameShape(
        roles=(),
        measures=1,
        value=left.value,
        time=_merged_time(left, right),
        period=period,
        one_row_per_entity=True,
        cut_per_period=False,
        limited=left.limited or right.limited,
        roots=_merged_roots(left.roots, right.roots),
        drift=drift,
        span_of=_merged_span_of(left, right),
    )


def joined(left: FrameShape, right: FrameShape) -> FrameShape:
    """The shape `join` produces: `left`'s dimension of each key pair, two measures.

    Terminal by contract, so nothing downstream reads this shape and the
    one-side lineage rule does not apply to it -- a joined frame's role
    dimensions may, unlike every non-terminal verb's, name more than one
    requirement. `left`'s own `RoleDimension` is kept for each pair
    (`join_key_pairs`), as analysis-mcp names each key column by the left
    side's, sorted by role name for a deterministic result.
    """
    shared_roles = tuple(
        sorted(
            _without_level_filterability(
                tuple(role for role, _ in join_key_pairs(left.roles, right.roles))
            ),
            key=lambda role: role.role or "",
        )
    )
    period, drift = paired_years(left, right)
    return FrameShape(
        roles=shared_roles,
        measures=2,
        value=ValueKind.MEASURED,
        time=_merged_time(left, right),
        period=period,
        one_row_per_entity=False,
        cut_per_period=False,
        limited=left.limited or right.limited,
        roots=_merged_roots(left.roots, right.roots),
        drift=drift,
        span_of=_merged_span_of(left, right),
    )
