"""The frame-shape algebra: each transform computes a verb's output shape from its inputs' shapes.

No requirement or operation class is imported, so the plan model and the compiler share one rule set
with no import cycle. Nothing here raises for an illegal plan: a caller asks `rejects` before
building the step.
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
    roles_keyed,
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
    KeyPhrases,
    MemberIn,
    Period,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    Predicate,
    Reduction,
    RollingWindow,
    ValueThreshold,
    key_phrases,
)

SEVERAL: Final = "several"


class LevelRole(NamedRole, Protocol):
    @property
    def requirement_id(self) -> Identifier: ...

    @property
    def open(self) -> bool: ...

    @property
    def level_filterable(self) -> bool: ...


def pooling_remedy(*, one_figure: bool, each_side: bool = False) -> str:
    """How a refusal tells a side with several members to pool them.

    `one_figure` is wrong for a keyed side, and for a `compare` or `sum_of`, which pair yearly
    series.
    """
    per_year = "pool the members per year with an `aggregate` whose `group_by` keeps `period`"
    if not one_figure:
        return per_year
    return f"{per_year}, or, {one_figure_remedy(each_side=each_side)}"


def open_on_whole_side[R: SideRole](roles: Sequence[R], *, keyed: Sequence[str] = ()) -> R | None:
    """The first open dimension a side naming no entity reads whole, or `None` when it reads none."""
    keys = roles_keyed(roles, keyed)
    return next(
        (
            role
            for role in roles
            if role.open and not role.breakdown and all(role is not key for key in keys)
        ),
        None,
    )


def open_whole_side_reason(role: SideRole, *, one_figure: bool, keyable: bool = False) -> str:
    """Why a side reading `role` whole is refused, and every way to fix it.

    `keyable` is whether stating `axis` would key the side on `role`.
    """
    key = f"key the step on {role.role!r} with `axis`, one figure per member, " if keyable else ""
    return (
        f"whose requirement covers every {role.role!r} and names none of them, so the side "
        f"cannot say which it reads; {key}name them in the requirement's `entities`, or "
        f"{pooling_remedy(one_figure=one_figure, each_side=True)}"
    )


def place_role(role: str | None) -> bool:
    """Whether a dimension under `role` has the places the measure is about, as no role also does.

    A breakdown's dimension never does.
    """
    return role is None or across_party(role) == "place"


def windowed(
    shape: FrameShape, window: Period | None, rolling: RollingWindow | None = None
) -> tuple[Period | None, PeriodDrift]:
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

    A first year that follows the anchor gets closer each year to a fixed cap on the last one.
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
    return stays(MovingYear(moves=EndDrift.ANCHOR), last_year(drift), after=False)


def _fixed_cap(shape: FrameShape) -> str:
    until = shape.drift.until
    cap = until if until is not None else shape.period.end if shape.period else None
    return "a fixed last year" if cap is None else f"a fixed last year, {cap},"


def growth_endpoint_leaves(
    shape: FrameShape, window: Period, rolling: RollingWindow | None
) -> str | None:
    """Why newer data takes a growth window's first or last year out of `shape`, or `None`.

    `run_growth` leaves out an entity missing either year, so each has to stay a year the input has.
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
    """Why a growth `window` reaches a year outside the years `shape` has, or `None`.

    A whole-history read starts at the dataset's first year on record, so a window starting before
    the stated start fits it.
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

    `anchored` is the retrievals the step's newest year is resolved over. An open side outside them
    can lag the other, and the two then share no year. `stays` assumes this rule was checked.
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
    return drift.end is EndDrift.ANCHOR or first_year(drift).rises


def _merged_time(left: FrameShape, right: FrameShape) -> TimeLabel:
    """The output's period label: the narrower of the two.

    `_rejects_paired_periods` admits it only against one it matches, so it is true of the output.
    """
    times = (left.time, right.time)
    if TimeLabel.SPAN in times:
        return TimeLabel.SPAN
    if TimeLabel.PICKED in times:
        return TimeLabel.PICKED
    return TimeLabel.OBSERVATION


def _merged_span_of(left: FrameShape, right: FrameShape) -> Identifier | None:
    return left.span_of if left.span_of == right.span_of else None


def _merged_roots(
    left: tuple[Identifier, ...], right: tuple[Identifier, ...]
) -> tuple[Identifier, ...]:
    return tuple(sorted(set(left) | set(right)))


def _without_level_filterability(roles: Sequence[RoleDimension]) -> tuple[RoleDimension, ...]:
    return tuple(replace(role, level_filterable=False) for role in roles)


def _role_key(role: RoleDimension) -> tuple[Identifier, str | None]:
    return (role.requirement_id, role.role)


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
    """The shape a fresh `get_data` retrieval has.

    The plan marks every open role `level_filterable` and none `mixed_levels`, since it cannot know
    which axis an `across` word covers. The compiler states both from the source.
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
    """The shape `aggregate` produces.

    A `max` or `min` over years labels each row with the year that supplied its value, so the rows
    are `PICKED`. A `sum` or `mean` makes a `SPAN`, whose `period` is `None` over a `PICKED` input,
    since only the data decides its years.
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
    """The shape `growth` produces, a `SPAN` over `window`.

    An absolute change of a `RATIO` is in percentage points, and one of an `ORDINAL` stays
    `ORDINAL`.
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

    The `value` is the rank position only in per-period mode with no `limit`. A limit leaves gaps in
    an entity's series over several years (`cut_per_period`). `run_rank` labels a collapsed row with
    the years it ranked, not its window.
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
    """The first and the last year `threshold` keeps, each as its year today and offset on the
    anchor.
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
    """The fixed thresholds that keep `listed`'s years."""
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

    A first year on the anchor behind a fixed one trails it, and a last one before a fixed one stops
    at it.
    """
    ends = [_threshold_ends(threshold) for threshold in thresholds]
    firsts = [first for first, _ in ends if first is not None]
    lasts = [last for _, last in ends if last is not None]
    return _kept_year(firsts, first=True), _kept_year(lasts, first=False)


def _kept_year(ends: Sequence[_ThresholdEnd], *, first: bool) -> MovingYear | None:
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
    """Read the year predicates in `predicates` against `period`, moving as `drift` says.

    Returns the refusal reason when they leave no year. An `ne` moves an end only when its year is
    the first or last left, and it stays in `PeriodDrift.excluded`, so a later bound ending on it
    ends on the year beyond. A rolling `year >= 2024` with no end year leaves more years later, so
    it leaves no one year.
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
    role_keys: tuple[tuple[Identifier, str | None], ...] = ()
    available: bool = False


def level_roles[R: LevelRole](predicate: PlaceLevel, roles: Sequence[R]) -> tuple[R, ...]:
    """The roles of `roles` a `PlaceLevel` keeps one level of: with no `role`, every place
    dimension, else the one open role.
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

    A predicate targeting several roles returns the refusal reason, and one targeting none levels
    nothing.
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
    """The shape `filter` produces: everything `shape` has, with what got narrowed.

    An `EntityIn` with no `role` narrows every dimension, since nothing here tells which it resolved
    against. A value threshold leaves years only the data decides, except over a span, whose label
    is already written.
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
    axis: KeyPhrases | None,
    scope: DenominatorScope | None,
) -> FrameShape:
    """The shape `share_of` produces, a `RATIO` in per cent with the numerator's axis roles alone.

    `run_share_of` drops a key with no denominator and says so, which does not make the output
    `limited`. Where only the denominator has one year, `period` names it.
    """
    roles = _without_level_filterability(roles_keyed(numerator.roles, key_phrases(axis)))
    period, drift = paired_years(numerator, denominator)
    return FrameShape(
        roles=roles,
        measures=1,
        value=ValueKind.RATIO,
        time=_merged_time(numerator, denominator),
        period=period,
        one_row_per_entity=numerator.one_row_per_entity,
        cut_per_period=False,
        limited=numerator.limited or (scope is DenominatorScope.PER_AXIS and denominator.limited),
        roots=_merged_roots(numerator.roots, denominator.roots),
        drift=drift,
        span_of=_merged_span_of(numerator, denominator),
    )


def quotiented(
    numerator: FrameShape,
    denominator: FrameShape,
    *,
    axis: KeyPhrases | None,
    denominator_axis: KeyPhrases | None,
) -> FrameShape:
    """The shape `quotient_of` produces: the numerator's axis roles alone, in a composed unit.

    A `limited` denominator keyed by `denominator_axis` makes it `limited`, since missing entities
    take their numerator rows with them.
    """
    roles = _without_level_filterability(roles_keyed(numerator.roles, key_phrases(axis)))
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
    """The shape `compare` produces. It is terminal."""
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
    """The shape `sum_of` produces: one series, with no role dimension."""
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
    """The shape `join` produces. Its dimensions may name more than one requirement.

    analysis-mcp names each key column by the left side's.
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
