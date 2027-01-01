"""Frame shapes, role names and the rules that reject a plan whose shape cannot hold."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import wraps
from types import FunctionType
from typing import Final, Literal, Protocol

from harness.plan.terms.parties import across_party, flow_side
from harness.plan.terms.records import (
    DenominatorScope,
    GrowthChange,
    Identifier,
    KeyPhrases,
    Period,
    RankAmong,
    Reduction,
    RollingWindow,
    key_phrases,
    share_denominator_axis,
)


class ValueKind(StrEnum):
    """What kind of number a frame's `value` column holds.

    `MEASURED` is a value in a unit: the source's own, or for a quotient of
    two measures the unit the two compose (`FrameShape.composed_unit`).
    `RATIO` is a ratio of two values, either a share, in per cent
    (`dfo_analysis_engine.vocabulary.unit_refs.PERCENT_UNIT`), or a relative growth, a fraction of
    the start value (`RELATIVE_CHANGE_UNIT`).
    `DIFFERENCE` is a change in the input's
    unit -- an absolute growth. `ORDINAL` is a rank position, or a change in
    one counted in places: no unit, no zero, no ratio. It matches
    analysis-mcp's `DerivedMarker.ordinal`, which every verb carries onward,
    so `rank`, `share_of`, `quotient_of` and a relative `growth` refuse it
    here as analysis-mcp does.
    """

    MEASURED = "measured"
    RATIO = "ratio"
    DIFFERENCE = "difference"
    ORDINAL = "ordinal"


class TimeLabel(StrEnum):
    """What a frame's `time_period` names: a series of years, one picked year, or a span.

    `OBSERVATION` is a real period each row was actually observed in, a
    series of years per entity.

    `SPAN` marks a value that collapsed more than one period into one row,
    which analysis-mcp labels with one ISO 8601 interval such as
    `2018/2022` (or the point, when the collapse covered one period).
    `growth` refuses a span; `rank`, `share_of`, `quotient_of`, `compare` and
    `join` read it as one period, matched by its label; `filter` refuses a year
    threshold over a span labelled with an interval.

    `PICKED` marks one observed year per entity, picked by a `max` or `min`
    over several years: analysis-mcp labels each entity's row with the year
    its extreme fell in, the earliest among ties, so entities carry
    different years. Each row's year is real, so a year threshold `filter`
    reads it, and `compare`, `quotient_of` and `join` match it on each
    entity's own year against a series of years whose period covers the
    picked frame's, now and as newer data arrives. Every
    reader that sets entities side by side within one year, or follows one
    entity across years, refuses it: `growth`, `rank` in either mode (its
    coverage counts every year of the window, and each entity holds one),
    an `aggregate` by period, `share_of` (`_rejects_picked_share`), and a
    `compare`, `quotient_of` or `join` against another
    picked frame, a span, or a series that misses some of the picked years. A `sum` or
    `mean` over it is a `SPAN` whose years are known only at run time. A
    frame over a single year is never `PICKED`: its one year is every
    entity's.
    """

    OBSERVATION = "observation"
    SPAN = "span"
    PICKED = "picked"


class ShapeVerb(StrEnum):
    """The nine calculation verbs `rejects` states an *in* rule for.

    `get_data` is not among them: it reads nothing upstream, so it has no
    *in* rule to state.
    """

    AGGREGATE = "aggregate"
    GROWTH = "growth"
    RANK = "rank"
    FILTER = "filter"
    SHARE_OF = "share_of"
    QUOTIENT_OF = "quotient_of"
    COMPARE = "compare"
    SUM_OF = "sum_of"
    JOIN = "join"


@dataclass(frozen=True, slots=True)
class RoleDimension:
    """One role a frame keeps one row per value of, from exactly one dataset requirement.

    `role` is `None` for an entity named with none. `open` marks an `across` party, which an
    aggregate sums away. `place` marks the places the measure is about. `single` marks one value, so
    a rank over another role reads one row per entity.
    """

    role: str | None
    requirement_id: Identifier
    narrowed: bool = False
    breakdown: bool = False
    open: bool = False
    place: bool = False
    single: bool = False
    mixed_levels: bool = False
    levelled: bool = False
    level_filterable: bool = False


type MeasureCount = int | Literal["several"] | None


class EndDrift(StrEnum):
    """What sets a frame's last year once newer data arrives.

    `FIXED` is a fixed year: a fixed bound, or the end a retrieval states.
    `ANCHOR` is a bound that follows the newest data. At run time it is the
    anchor, the newest year at least half the series hold, moved by the bound's
    offset. The steps computed as one calculation count from one anchor
    (`harness.pipeline.compilation.rolling.calculations`). That anchor is the plan's
    stated newest year or later.
    Translation states the rolling years from the anchor it reads, and the
    run refuses an earlier one (`harness.pipeline.execution.run.Run._behind_plan`). `DATA`
    is each series' own newest year, which a retrieval stating no end year
    holds, so a series reporting past the anchor holds years after it.
    """

    FIXED = "fixed"
    ANCHOR = "anchor"
    DATA = "data"


class StartDrift(StrEnum):
    """What sets a frame's first year once newer data arrives.

    `FIXED` is a fixed year. `ANCHOR` is a bound that follows the newest
    data, at the anchor moved by its offset (`EndDrift.ANCHOR`). `TRAILS`
    is a fixed year that sets the start today with a bound on the anchor
    behind it, which passes it once the anchor has moved far enough, and
    sets the start from then on. A start that follows has nothing trailing
    it, since the bound setting it today stays ahead of every bound behind
    it.
    """

    FIXED = "fixed"
    ANCHOR = "anchor"
    TRAILS = "trails"


@dataclass(frozen=True, slots=True)
class PeriodDrift:
    """How newer data moves the years a frame has, from the `period` it states today.

    `until` is the last year a fixed bound lets a moving end reach. `excluded` is every fixed year
    an upstream `ne` removed, so a later bound ending on one keeps the year beyond it.
    `decided_by_data` says a value threshold kept rows anywhere in these years, so a span over them
    has a label no plan knows.
    """

    start: StartDrift = StartDrift.FIXED
    start_offset: int | None = None
    end: EndDrift = EndDrift.FIXED
    end_offset: int | None = None
    until: int | None = None
    excluded: frozenset[int] = frozenset()
    decided_by_data: bool = False

    def __post_init__(self) -> None:
        assert (self.end is EndDrift.ANCHOR) == (self.end_offset is not None), self
        assert (self.start is not StartDrift.FIXED) == (self.start_offset is not None), self

    @property
    def widens(self) -> bool:
        return self.end is not EndDrift.FIXED and not (
            self.start is StartDrift.ANCHOR and self.end is EndDrift.ANCHOR
        )


FIXED: Final = PeriodDrift()


@dataclass(frozen=True, slots=True)
class FrameShape:
    """What one step's output frame looks like, in plan vocabulary. Every frame is annual.

    `measures` and `unsummable_axes` are `None` where nothing states them. A `limited` frame has
    neither the named entities nor the population, so no later rank can state a true `among`.
    `cut_per_period` implies it, and an entity's series then misses years. `composed_unit` values,
    such as dollars per person, neither add up nor divide again. `span_of` names the step that first
    wrote the span's label, so two frames naming one step keep one label.
    """

    roles: tuple[RoleDimension, ...]
    measures: MeasureCount
    value: ValueKind
    time: TimeLabel
    period: Period | None
    one_row_per_entity: bool
    cut_per_period: bool
    limited: bool
    roots: tuple[Identifier, ...]
    unsummable_axes: tuple[str, ...] | None = None
    binds_unsummable_axis: bool = False
    sum_unstated: bool = False
    retrieval: bool = False
    composed_unit: bool = False
    drift: PeriodDrift = FIXED
    span_of: Identifier | None = None

    @property
    def summed_on_read(self) -> bool:
        """Whether the analysis runner sums this frame into one measure.

        It does so only for a retrieval no step has read, of a family apis may sum over every axis.
        """
        return self.retrieval and self.measures != 1 and self.unsummable_axes == ()

    @property
    def mixed_levels(self) -> bool:
        return any(role.mixed_levels for role in self.roles)

    @property
    def place_typed(self) -> bool:
        return any(role.level_filterable for role in self.roles)


class NamedRole(Protocol):
    @property
    def role(self) -> str | None: ...

    @property
    def place(self) -> bool: ...


class SideRole(NamedRole, Protocol):
    @property
    def open(self) -> bool: ...

    @property
    def breakdown(self) -> bool: ...


PLACE_PHRASE: Final = "country"


def one_figure_remedy(*, each_side: bool = False) -> str:
    """How a refusal offers one figure over every row: an aggregate with an empty `group_by`.

    It combines the years, so it answers only an ask across years.
    """
    sides = " on each side" if each_side else ""
    return (
        f"only for an ask marked (across years), one figure{sides} with an `aggregate` whose "
        "`group_by` is []"
    )


def _join_name(role: SideRole) -> str | None:
    """The name `join_key_pairs` matches `role` under on the other side, `None` for none.

    Place words share one name, since the plan marks "countries" a place and the compiler may not. A
    flow party is named by its side, since "donor" and "creditor" are both in `origin`.
    """
    if role.place or (role.role is not None and across_party(role.role) == "place"):
        return PLACE_PHRASE
    if role.role is None:
        return None
    return flow_side(role.role) or role.role


def _named_once(names: Sequence[str | None]) -> dict[str, int]:
    return {
        name: at for at, name in enumerate(names) if name is not None and names.count(name) == 1
    }


def join_key_pairs[R: SideRole](left: Sequence[R], right: Sequence[R]) -> tuple[tuple[R, R], ...]:
    """The pairs of role dimensions `join` matches the two sides' rows on, empty for none.

    Failing a shared name, the lone entity dimension of each side is a pair, such as WHO's
    `observationAbout` and CRS's `destination`. A side keeping both parties of a flow has none,
    since only the question says which one the other side's place stands for.
    """
    left_names = [_join_name(role) for role in left]
    right_names = [_join_name(role) for role in right]
    left_at, right_at = _named_once(left_names), _named_once(right_names)
    pairs = [(left_at[name], right_at[name]) for name in left_at if name in right_at]
    if all(left[at].breakdown for at, _ in pairs):
        left_rest = [at for at, role in enumerate(left) if not role.breakdown]
        right_rest = [at for at, role in enumerate(right) if not role.breakdown]
        if len(left_rest) == 1 and len(right_rest) == 1:
            pairs.append((left_rest[0], right_rest[0]))
    return tuple((left[at], right[other]) for at, other in pairs)


def roles_named[R: NamedRole](roles: Sequence[R], phrase: str) -> tuple[R, ...]:
    """Every dimension of `roles` that `phrase` names, by its role or as a place word."""
    place_word = across_party(phrase) == "place"
    return tuple(role for role in roles if role.role == phrase or (place_word and role.place))


def sides_kept[R: SideRole](
    roles: Sequence[R],
    *,
    by: str | None = None,
    kept_open: Collection[str] = (),
    left_out_of: Collection[str] = (),
) -> tuple[R, ...]:
    """The dimensions of `roles` an aggregate grouping by entity keeps apart. It sums the rest."""
    if by is not None:
        return roles_named(roles, by)
    summed = [role for word in left_out_of for role in roles_named(roles, word)]
    return tuple(
        role
        for role in roles
        if (not role.open or role.role in kept_open) and all(role is not one for one in summed)
    )


def role_named[R: NamedRole](roles: Sequence[R], phrase: str) -> R | None:
    named = roles_named(roles, phrase)
    return named[0] if len(named) == 1 else None


def roles_keyed[R: NamedRole](roles: Sequence[R], phrases: Sequence[str]) -> tuple[R, ...]:
    named = (role_named(roles, phrase) for phrase in phrases)
    return tuple(role for role in named if role is not None)


def axis_phrases(roles: Sequence[NamedRole]) -> list[str]:
    return sorted({PLACE_PHRASE if role.role is None else role.role for role in roles})


def _names_no_role(
    field: str, phrase: str, side: str, roles: Sequence[RoleDimension]
) -> str | None:
    named = roles_named(roles, phrase)
    if len(named) == 1:
        return None
    if not named:
        return (
            f"{field} {phrase!r} does not name a role {side} carries; roles are "
            f"{axis_phrases(roles)!r}"
        )
    held = " and ".join(
        "the places named with no role" if role.role is None else repr(role.role) for role in named
    )
    return (
        f"{field} {phrase!r} names more than one dimension {side} carries, {held}; name "
        "that side's places one way, all with no role or all in `across`"
    )


def _keys_no_role(
    field: str, axis: KeyPhrases | None, side: str, roles: Sequence[RoleDimension]
) -> str | None:
    reasons = (_names_no_role(field, phrase, side, roles) for phrase in key_phrases(axis))
    return next((reason for reason in reasons if reason is not None), None)


def select_role(roles: Sequence[RoleDimension], axis: str | None) -> RoleDimension | None:
    """The dimension `axis` names, or the lone one when it is `None`. `None` for none or several."""
    if axis is None:
        return roles[0] if len(roles) == 1 else None
    return role_named(roles, axis)


def _intersection(left: Period | None, right: Period | None) -> Period | None:
    """The years both cover. `None` when they share none, since `Period` has no empty range."""
    if left is None or right is None:
        return None
    start, end = max(left.start, right.start), min(left.end, right.end)
    return Period(start=start, end=end) if end >= start else None


@dataclass(frozen=True, slots=True)
class Years:
    """The years a frame has today and how newer data moves them.

    `end` may be before `start`, and either may name a removed year.
    """

    start: int
    end: int
    drift: PeriodDrift

    @classmethod
    def of(cls, period: Period, drift: PeriodDrift) -> Years:
        return cls(start=period.start, end=period.end, drift=drift)

    def held(self) -> tuple[Period | None, PeriodDrift]:
        """The first to the last year these have, skipping removed ones, and how newer data moves
        them.

        `until` moves back past removed years too, and an end with no later year to reach is fixed.
        """
        drift = self.drift
        start, end = self.start, self.end
        while start in drift.excluded:
            start += 1
        while end in drift.excluded:
            end -= 1
        if drift.until is not None:
            until = drift.until
            while until > end and until in drift.excluded:
                until -= 1
            if until <= end:
                drift = replace(drift, end=EndDrift.FIXED, end_offset=None, until=None)
            else:
                drift = replace(drift, until=until)
        return (Period(start=start, end=end) if end >= start else None), drift

    def from_year(
        self, first: int, *, moves: StartDrift = StartDrift.FIXED, offset: int | None = None
    ) -> Years:
        """These years once a first year `first`, moving as `moves` says, bounds them.

        The later start wins. A following start that a later fixed bound overtakes trails it: it is
        fixed today and moves once the anchor passes.
        """
        assert (moves is not StartDrift.FIXED) == (offset is not None), (moves, offset)
        if moves is StartDrift.TRAILS:
            assert offset is not None
            return self.from_year(first).trail(offset)
        drift = self.drift
        if first <= self.start:
            if offset is None:
                return self
            if first < self.start:
                return self.trail(offset)
        if offset is not None:
            moved = replace(drift, start=StartDrift.ANCHOR, start_offset=offset)
            return replace(self, start=first, drift=moved)
        trails = drift.start is not StartDrift.FIXED
        moved = replace(
            drift,
            start=StartDrift.TRAILS if trails else StartDrift.FIXED,
            start_offset=drift.start_offset if trails else None,
        )
        return replace(self, start=first, drift=moved)

    def trail(self, offset: int) -> Years:
        """These years once a bound on the anchor at `offset` is behind their first year today.

        The trailing bound at the latest offset passes a fixed first year first.
        """
        drift = self.drift
        if drift.start is StartDrift.ANCHOR or (
            drift.start_offset is not None and drift.start_offset >= offset
        ):
            return self
        return replace(self, drift=replace(drift, start=StartDrift.TRAILS, start_offset=offset))

    def to_year(self, last: int, *, moves: EndDrift, offset: int | None = None) -> Years:
        """These years once a bound keeps `last` and earlier, moving as `moves` says.

        The earlier end wins, and a moving bound before a fixed end moves as far as that end. Over
        an end open to the data, the anchor becomes the end, which `anchor_misses` refuses where the
        newest year can be earlier.
        """
        drift = self.drift
        if moves is not EndDrift.FIXED:
            if last < self.end:
                until = drift.until if drift.end is not EndDrift.FIXED else self.end
                moved = replace(drift, end=moves, end_offset=offset, until=until)
                return Years(start=self.start, end=last, drift=moved)
            if last == self.end and moves is EndDrift.ANCHOR and drift.end is EndDrift.DATA:
                moved = replace(drift, end=EndDrift.ANCHOR, end_offset=offset)
                return replace(self, drift=moved)
            return self
        end = min(self.end, last)
        if drift.end is EndDrift.FIXED:
            return replace(self, end=end)
        until = last if drift.until is None else min(drift.until, last)
        if until <= end:
            fixed = replace(drift, end=EndDrift.FIXED, end_offset=None, until=None)
            return replace(self, end=end, drift=fixed)
        return replace(self, end=end, drift=replace(drift, until=until))

    def within(self, other: Period, drift: PeriodDrift) -> Years:
        """The years these and `other` both have, whichever the side order."""
        years = replace(
            self,
            drift=replace(
                self.drift,
                excluded=self.drift.excluded | drift.excluded,
                decided_by_data=self.drift.decided_by_data or drift.decided_by_data,
            ),
        )
        years = years.from_year(other.start, moves=drift.start, offset=drift.start_offset)
        years = years.to_year(other.end, moves=drift.end, offset=drift.end_offset)
        if drift.until is not None:
            years = years.to_year(drift.until, moves=EndDrift.FIXED)
        return years


def paired_years(left: FrameShape, right: FrameShape) -> tuple[Period | None, PeriodDrift]:
    if left.period is None or right.period is None:
        return None, FIXED
    return Years.of(left.period, left.drift).within(right.period, right.drift).held()


@dataclass(frozen=True, slots=True)
class MovingYear:
    """How newer data moves one year: a frame's first or last year, or a step's window year.

    `DATA` is each series' newest year, which only a last year is. `trails` is a first year a fixed
    year sets until the anchor passes it. `until` is the year a moving last year stops at. `stays`
    needs `today` to compare an `until`.
    """

    moves: EndDrift = EndDrift.FIXED
    trails: bool = False
    offset: int | None = None
    until: int | None = None
    today: int | None = None

    @property
    def rises(self) -> bool:
        return self.moves is not EndDrift.FIXED or self.trails


def first_year(drift: PeriodDrift) -> MovingYear:
    moves = EndDrift.ANCHOR if drift.start is StartDrift.ANCHOR else EndDrift.FIXED
    return MovingYear(
        moves=moves, trails=drift.start is StartDrift.TRAILS, offset=drift.start_offset
    )


def last_year(drift: PeriodDrift, today: int | None = None) -> MovingYear:
    return MovingYear(moves=drift.end, offset=drift.end_offset, until=drift.until, today=today)


def stays(year: MovingYear, bound: MovingYear, *, after: bool, same_series: bool = False) -> bool:
    """Whether `year` stays on its side of `bound` as newer data arrives: at or after it when
    `after`.

    A year moves only later, and both count from one newest year, as one step reading both makes
    them.

    After a rising first year, only a year on the anchor, or trailing it, at no earlier offset
    stays. Before a last year, a fixed year stays, as does one whose `until` is at or before the
    bound today. Another moving year needs a bound that moves with no earlier stop. One on each
    series' newest also needs such a bound over the same series (`same_series`).
    """
    if (
        year.today is not None
        and bound.today is not None
        and (year.today < bound.today if after else year.today > bound.today)
    ):
        return False
    if after:
        follows = year.moves is EndDrift.ANCHOR or year.trails
        if follows and bound.rises:
            assert year.offset is not None and bound.offset is not None, (year, bound)
            follows = year.offset >= bound.offset
        return not bound.rises or follows
    if not year.rises:
        return True
    if year.until is not None and bound.today is not None and year.until <= bound.today:
        return True
    if bound.moves is EndDrift.FIXED or (
        bound.until is not None and (year.until is None or year.until > bound.until)
    ):
        return False
    return year.moves is not EndDrift.DATA or (bound.moves is EndDrift.DATA and same_series)


def spans_years(period: Period | None, drift: PeriodDrift = FIXED) -> bool:
    return period is None or period.end > period.start or drift.widens


def shape_spans_years(shape: FrameShape) -> bool:
    return spans_years(shape.period, shape.drift)


@dataclass(frozen=True, slots=True)
class YearFilter:
    """What a filter's year predicates leave of a frame's years.

    `leaves_one_year` also says newer data adds none. `by_value` says only the data decides which
    years are left.
    """

    period: Period | None
    leaves_one_year: bool
    drift: PeriodDrift = FIXED
    first_kept: MovingYear | None = None
    last_kept: MovingYear | None = None
    by_value: bool = False


class ShapeRefusal(str):
    rule: str


def named_rule[**P](check: Callable[P, str | None]) -> Callable[P, str | None]:
    """`check`, with its name as the `rule` of a reason that has none."""

    assert isinstance(check, FunctionType)
    rule = check.__name__.strip("_").removeprefix("rejects_")

    @wraps(check)
    def checked(*args: P.args, **kwargs: P.kwargs) -> str | None:
        reason = check(*args, **kwargs)
        if reason is None or isinstance(reason, ShapeRefusal):
            return reason
        refusal = ShapeRefusal(reason)
        refusal.rule = rule
        return refusal

    return checked


# Each rule appends the order that works.
_CUT_PER_PERIOD = (
    "a per-period rank with a limit keeps an entity only in the periods it made the cut, "
    "so its series misses years its source holds"
)


_PICKED = "this input holds each entity's max or min at the year it fell in, one year per entity"


@named_rule
def _mixed_levels(step: str, shape: FrameShape) -> str | None:
    if not shape.mixed_levels:
        return None
    return (
        "the input names no place, so it holds every place with data at every level, the "
        f"world, regions, World Bank groups, countries and their subdivisions, and {step} "
        "would set a place beside the places inside it; add a filter with a place_level "
        "predicate, such as level 'Country', reading that requirement before this step"
    )


@named_rule
def _several_measures(verb: str, shape: FrameShape) -> str | None:
    """Why `verb`, which reads one measure, refuses `shape`, or `None` when it does not.

    An uncounted shape is not refused, since the compiler counts it later. A family a filter
    computed is, since the runner reads a stored recipe unsummed.
    """
    if shape.measures is None or shape.measures == 1 or shape.summed_on_read:
        return None
    reason = (
        f"{verb} reads a single measure; got {shape.measures}, one per StatVar of a family "
        "read separately"
    )
    if shape.sum_unstated:
        return (
            f"{reason}; its source states no axis its StatVars vary along and no sum of its "
            "components, so they cannot be summed either; read a measure whose source binds "
            "one StatVar"
        )
    axes = shape.unsummable_axes
    if axes is None:
        return (
            f"{reason}; read the family summed (stat_vars='sum') to give it one if it can be "
            "summed over every axis it varies along, otherwise set the requirement's "
            "`source_code` to the code of one series of the family"
        )
    if not axes:
        return f"{reason}; read the family summed (stat_vars='sum') to give it one"
    repair = (
        f"{reason}; it cannot be summed over {', '.join(axes)}, so read one series: set the "
        "requirement's `source_code` to the code of one series of the family"
    )
    if shape.binds_unsummable_axis:
        return repair
    one_value = "one value for it" if len(axes) == 1 else "one value for each"
    return f"{repair}, or ask the user for {one_value}"


@named_rule
def _missing_group_roles(
    shape: FrameShape,
    *,
    by_entity: bool,
    by_breakdown: bool,
    by: str | None = None,
    kept_open: Collection[str] = (),
) -> str | None:
    """Why `shape` has no role an aggregate's group by entity or breakdown keeps, or `None`.

    With no role dimension, a frame over several retrievals is one series, and one over a single
    retrieval is refused, since an empty group is the one figure it would mean.
    """
    if by_entity and not shape.roles and len(shape.roots) < 2:
        return (
            "aggregate cannot group by entity over a frame with no role dimension; group by "
            f"entity in the step that collapsed the roles, or, {one_figure_remedy()}"
        )
    if by_entity and by is not None:
        return _names_no_role("by", by, "this input", shape.roles)
    open_roles = [role.role for role in shape.roles if role.open]
    keeps_none = all(role.breakdown for role in sides_kept(shape.roles, kept_open=kept_open))
    if by_entity and open_roles and keeps_none:
        return (
            "aggregate grouping by entity keeps the parties the requirement names apart and "
            f"sums its open {open_roles!r} away, and this input names no entity, so the group "
            "keeps nothing; state `by` with one of those sides for a total per member of it, "
            "group by period alone to total every member per year, or rank "
            "the members to set each one's figure beside the others: over one year with "
            "window_start and window_end on that year, or, only for an ask marked (across "
            "years), with a reduction over the years taken together"
        )
    if by_breakdown and not any(role.breakdown for role in shape.roles):
        return (
            "aggregate cannot group by breakdown over a frame that carries none; state "
            "breakdown on the dataset requirement it reads"
        )
    return None


@named_rule
def _rejects_summed_rate(step: str, shape: FrameShape, reduction: Reduction | None) -> str | None:
    """Why `step` may not reduce `shape` by `reduction`, or `None` when it may.

    Values in a composed unit do not add up, yet analysis-mcp would write their total under that
    unit.
    """
    if reduction is not Reduction.SUM or not shape.composed_unit:
        return None
    return (
        f"{step} with reduction 'sum' adds values in one unit, and this input's are per-unit "
        "figures from a quotient_of, which add up to no figure in that unit; take a mean, "
        "max or min, or for one figure pooled across entities total each measure across "
        "them first and divide the two totals"
    )


@named_rule
def _rejects_aggregate(
    shape: FrameShape,
    *,
    by_entity: bool,
    by_period: bool = False,
    by_breakdown: bool = False,
    reduction: Reduction | None = None,
    by: str | None = None,
    kept_open: Collection[str] = (),
) -> str | None:
    several = _several_measures("aggregate", shape) or _rejects_summed_rate(
        "an aggregate", shape, reduction
    )
    if several is not None:
        return several
    if missing := _missing_group_roles(
        shape, by_entity=by_entity, by_breakdown=by_breakdown, by=by, kept_open=kept_open
    ):
        return missing
    kept = sides_kept(shape.roles, by=by) if by_entity and by is not None else ()
    sums_open = not by_entity or any(role.open and role not in kept for role in shape.roles)
    if sums_open and (mixed := _mixed_levels("a total or an average across places", shape)):
        return mixed
    if by_period and shape.time is TimeLabel.PICKED:
        return (
            f"an aggregate by period reduces each year's rows, and {_PICKED}, so each year "
            "would hold only the entities whose value fell in it; group by entity alone, or "
            "aggregate the source by period before the max or min"
        )
    if shape.cut_per_period and not by_period:
        return (
            "an aggregate without period totals each series over its years, and "
            f"{_CUT_PER_PERIOD}; rank the source once with the limit and per_period=false "
            "instead, over one year with window_start and window_end on that year, or, only "
            "for an ask marked (across years), with the reduction, which reduces each "
            "entity's whole series before the limit applies"
        )
    return None


@named_rule
def _rejects_growth_time(shape: FrameShape) -> str | None:
    if shape.time is TimeLabel.PICKED:
        return (
            f"growth reads each entity's series over several years, and {_PICKED}; compute the "
            "growth over the source's series, then take the max or min of its result"
        )
    if shape.time is not TimeLabel.OBSERVATION:
        return (
            "growth reads a real per-period series, not a span already collapsed by "
            "aggregate, rank or growth"
        )
    return None


@named_rule
def _rejects_growth_window(shape: FrameShape, window: Period | None) -> str | None:
    """Why `window` leaves a growth no endpoint, or `None` when it keeps both.

    `growth` leaves out an entity missing either end year, so a removed end year leaves out
    every one.
    """
    if window is None:
        return None
    removed = sorted({window.start, window.end} & shape.drift.excluded)
    if not removed:
        return None
    years = " and ".join(str(year) for year in removed)
    return (
        f"a growth reads each entity's values in its window's first and last years, and a "
        f"filter removed {years} from this input, so no entity has both; set the window on "
        "years the input holds, less the years a filter removed"
    )


@named_rule
def _rejects_growth(
    shape: FrameShape, *, change: GrowthChange, window: Period | None = None
) -> str | None:
    reason = (
        _several_measures("growth", shape)
        or _rejects_growth_time(shape)
        or _rejects_growth_window(shape, window)
    )
    if reason is not None:
        return reason
    if shape.cut_per_period:
        return (
            f"growth reads each entity's endpoint years, and {_CUT_PER_PERIOD}, so its "
            "endpoints say whether it made the cut, not how it grew; compute the growth "
            "first, then rank its result with the limit"
        )
    unnarrowed = (
        [role.role for role in shape.roles if not role.narrowed]
        if shape.value is ValueKind.ORDINAL
        else []
    )
    if unnarrowed:
        # A place depends on which entities reported that year, so a change in place across a
        # population mixes movement with reporting.
        absolute = " and state change='absolute'" if change is GrowthChange.RELATIVE else ""
        return (
            "a change in rank is for one entity alone; leave this step out and answer with the "
            "yearly ranking, which holds every place each year, so the moves are read from it; "
            "for one entity's move, add a filter narrowing "
            f"{unnarrowed!r} before this growth{absolute}"
        )
    if change is GrowthChange.RELATIVE and shape.value in (ValueKind.RATIO, ValueKind.ORDINAL):
        return f"a relative growth misreads a {shape.value.value} input; state change='absolute'"
    return None


@named_rule
def _rejects_rank_axis(shape: FrameShape, axis: str | None) -> str | None:
    if not shape.roles:
        return "rank needs at least one role dimension to rank entities on"
    if axis is None:
        if len(shape.roles) > 1:
            return (
                "rank over more than one role needs axis naming which one; roles are "
                f"{axis_phrases(shape.roles)!r}"
            )
        return None
    return _names_no_role("axis", axis, "this input", shape.roles)


@named_rule
def _rejects_rank_rows(shape: FrameShape) -> str | None:
    if shape.value is ValueKind.ORDINAL:
        return (
            "rank orders entities by a measured value, and this input holds a rank position "
            "or a change in one, which a per-period rank with no limit writes in place of the "
            "measure; rank the source once with the limit the question needs"
        )
    if shape.limited:
        return (
            "a rank with a limit keeps only its top or bottom entities, so a rank over its "
            "result ranks neither the entities named nor every entity the source holds; rank "
            "the source once with the limit the question needs"
        )
    return None


@named_rule
def _rejects_rank_picked(shape: FrameShape) -> str | None:
    """Why a rank refuses a `PICKED` input.

    `run_rank` refuses coverage below half the window's years, and a picked frame has one row per
    entity. Ranking the source with the same reduction gives the same order.
    """
    if shape.time is not TimeLabel.PICKED:
        return None
    return (
        f"a rank counts every year of its window for each entity, and {_PICKED}, so most "
        "years have no row; rank the source with reduction 'max' or 'min', which orders "
        "each entity by the same value"
    )


def _covers(outer: Period | None, inner: Period | None) -> bool:
    return outer is not None and inner is not None and outer.covers(inner)


def span_end_leaves(
    span: FrameShape, window: Period, moves: PeriodDrift, *, same_series: bool = False
) -> Literal["first", "last"] | None:
    """Which year of `span` newer data moves out of `window`, or `None` when both stay inside.

    Two last years on each series' newest stay in step only over the same series (`same_series`),
    since a picked row's year is its series' year.
    """
    drift = span.drift
    if not stays(first_year(drift), first_year(moves), after=True):
        return "first"
    last = last_year(moves, today=window.end)
    return None if stays(last_year(drift), last, after=False, same_series=same_series) else "last"


def _window_drift(rolling: RollingWindow | None) -> PeriodDrift:
    if rolling is None:
        return FIXED
    end = rolling.window_end
    start = rolling.window_start
    return PeriodDrift(
        start=StartDrift.FIXED if start is None else StartDrift.ANCHOR,
        start_offset=None if start is None else start.offset,
        end=EndDrift.FIXED if end is None else EndDrift.ANCHOR,
        end_offset=None if end is None else end.offset,
    )


@named_rule
def _rejects_rank_window(
    shape: FrameShape, window: Period | None, rolling: RollingWindow | None = None
) -> str | None:
    """Why `window` leaves a rank no row of `shape`, or `None` when it keeps some.

    analysis-mcp keeps a span row only when the window has both its start and end years. A span of
    unknown years fits no window.
    """
    if window is None:
        return None
    kept = _intersection(shape.period, window)
    if shape.period is not None and (
        kept is None or set(range(kept.start, kept.end + 1)) <= shape.drift.excluded
    ):
        years = _years_text(shape.period)
        removed = "" if kept is None else " less the years a filter removed"
        return (
            f"this input holds {years}{removed}, which a {window.start}-{window.end} rank window "
            f"misses, so no row is left to rank; set the window inside {years}{removed}, or "
            "drop it"
        )
    if shape.time is not TimeLabel.SPAN:
        return None
    span = shape.period
    if _covers(window, span):
        return _rejects_moving_span(shape, window, rolling)
    if span is None:
        return (
            "a rank window keeps a row only when it covers every year the row's period does, "
            "and this input's rows carry one span whose years only the data decides; drop "
            "the window"
        )
    return (
        f"a rank window keeps a row only when it covers every year the row's period does, and "
        f"this input's rows carry one span over {span.start}-{span.end}, which a "
        f"{window.start}-{window.end} window cuts; widen the window to cover "
        f"{span.start}-{span.end}, or drop it"
    )


@named_rule
def _rejects_moving_span(
    shape: FrameShape, window: Period, rolling: RollingWindow | None
) -> str | None:
    leaves = span_end_leaves(shape, window, _window_drift(rolling))
    if leaves is None or shape.period is None:
        return None
    return (
        f"a rank window keeps a row only when it covers every year the row's period does, "
        f"and this input's rows carry one span over {_years_text(shape.period)}, whose "
        f"{leaves} year newer data moves out of the {window.start}-{window.end} window, so "
        f"the window then keeps no row; drop the window, or have its {leaves} year follow "
        "the newest data as the span's does"
    )


@named_rule
def _rejects_rank(
    shape: FrameShape,
    *,
    axis: str | None,
    among: RankAmong | None = None,
    window: Period | None = None,
    per_period: bool = False,
    reduction: Reduction | None = None,
    rolling: RollingWindow | None = None,
) -> str | None:
    reason = (
        _several_measures("rank", shape)
        or _rejects_summed_rate("a rank", shape, reduction)
        or _mixed_levels("a rank", shape)
        or _rejects_rank_rows(shape)
        or _rejects_rank_axis(shape, axis)
        or _rejects_rank_picked(shape)
        or _rejects_rank_window(shape, window, rolling)
    )
    if reason is not None:
        return reason
    if among is RankAmong.POPULATION:
        axis_role = select_role(shape.roles, axis)
        if axis_role is not None and axis_role.narrowed:
            return (
                f"a population rank over axis {axis_role.role!r} ranks only the named entities "
                "once a filter has already narrowed that axis; state among='named' to match "
                "what the filter did, or rank before narrowing"
            )
    return None


@named_rule
def _rejects_filter(
    shape: FrameShape,
    *,
    place_level: bool = False,
    place_level_available: bool = False,
    period_threshold: bool = False,
    years: YearFilter | None = None,
) -> str | None:
    """Why a filter refuses `shape`, or `None` when it may read it.

    Over a `PICKED` frame, a year threshold has to keep each entity as newer data moves the year its
    max or min fell in, or that entity drops out.
    """
    if period_threshold and _labels_a_span(shape):
        return (
            "a year filter compares each row's year, and this input's rows carry one span of "
            "years, such as 2018/2022, that no year orders against; filter the years before "
            "the step that collapsed them, or drop the year predicate"
        )
    if shape.time is TimeLabel.PICKED and years is not None and years.period is not None:
        leaves = _picked_year_leaves(shape, years)
        if leaves is not None:
            return (
                "a year filter compares each row's year, and this input holds each entity's "
                f"max or min at the year it fell in, which newer data can move past the "
                f"{leaves} year the filter keeps, {_years_text(years.period)} today, so the "
                "filter then drops that entity; filter the years before the max or min, or "
                "drop the year predicate"
            )
    if place_level and not (shape.place_typed or place_level_available):
        return (
            "a place_level filter reads a requirement that names no place, directly or through "
            "other filters: a named place has no level to choose, and every other step drops "
            "the type each place carries"
        )
    return None


def _picked_year_leaves(shape: FrameShape, years: YearFilter) -> Literal["first", "last"] | None:
    """Which year a filter keeps, `years`, newer data moves a picked row of `shape` past, or `None`.

    A picked year moves only later, so it never passes a fixed first year.
    """
    assert shape.period is not None, shape
    first = first_year(shape.drift)
    last = last_year(shape.drift, today=shape.period.end)
    if years.first_kept is not None and not stays(first, years.first_kept, after=True):
        return "first"
    moves = first.rises or last.rises
    if moves and years.last_kept is not None and not stays(last, years.last_kept, after=False):
        return "last"
    return None


YEARS_APART_RULE: Final = "years_apart"

# The rows of the years one side lacks drop out of any join of the two.
_LEFT_UNJOINED = (
    "leave the two unjoined; for an amount's change use change_over on a read of both years, "
    "for places moved rank all with per_period"
)


@named_rule
def _rejects_years_apart(verb: str, shape: FrameShape, other: FrameShape) -> str | None:
    """Why `verb`'s two bounded sides cover different years, or `None` when it can match them.

    Two spans match only over the same years.
    """
    if shape.period is None or other.period is None:
        return None
    if paired_years(shape, other)[0] is None:
        removed = (
            ", less the years a filter removed"
            if shape.drift.excluded or other.drift.excluded
            else ""
        )
        remedy = _LEFT_UNJOINED if verb == "join" else "read both sides over years they both hold"
        return (
            f"{verb} matches the two sides on their periods, and one side holds "
            f"{_years_text(shape.period)} while the other holds {_years_text(other.period)}"
            f"{removed}, so they share no year today; {remedy}"
        )
    spans = _labels_a_span(shape) and _labels_a_span(other)
    if not spans or shape.drift.decided_by_data or other.drift.decided_by_data:
        return None
    if shape.period == other.period or (
        shape.span_of is not None and shape.span_of == other.span_of
    ):
        return None
    remedy = (
        _LEFT_UNJOINED
        if verb == "join"
        else _paired_spans_remedy(verb, "collapse both sides over the same years")
    )
    return (
        f"{verb} matches the two sides on their periods, and the two sides carry spans "
        f"over different years ({shape.period.start}-{shape.period.end} against "
        f"{other.period.start}-{other.period.end}), so no period matches; {remedy}"
    )


@named_rule
def _rejects_paired_periods(verb: str, shape: FrameShape, other: FrameShape | None) -> str | None:
    """Why `verb`'s two sides share no period label, or `None` when they may.

    Rows match on the `time_period` string, so a span matches only the same span. One of unknown
    years matches none.
    """
    if other is None:
        return None
    if (reason := _rejects_years_apart(verb, shape, other)) is not None:
        return reason
    if TimeLabel.PICKED in (shape.time, other.time):
        return _rejects_paired_picked(verb, shape, other)
    if _labels_a_span(shape) is not _labels_a_span(other):
        if (shape if _labels_a_span(shape) else other).drift.decided_by_data:
            return _value_kept_span_pairs(verb)
        remedy = _paired_spans_remedy(verb, "collapse both sides over the same years, or neither")
        return (
            f"{verb} matches the two sides on their periods, and one side's rows carry one "
            "span of years, such as 2018/2022, while the other's carry single years, so no "
            f"period matches; {remedy}"
        )
    return _rejects_paired_spans(verb, shape, other) if _labels_a_span(shape) else None


def _paired_spans_remedy(verb: str, remedy: str) -> str:
    """What to do about two sides whose spans do not match.

    `sum_of` names each year one side lacks, so a total of two sources over a span sums the yearly
    series first and then totals the sum.
    """
    if verb != "sum_of":
        return remedy
    return (
        "add the two yearly series with the sum_of first, both over the period the question "
        "asks about, then total the sum with an aggregate grouped by entity; the sum_of "
        "names any year one side lacks"
    )


@named_rule
def _rejects_paired_spans(verb: str, shape: FrameShape, other: FrameShape) -> str | None:
    """Why two spans have different labels, today or once newer data arrives, or `None` when equal.

    Spans named for one step always share its label. Otherwise both labels have to be known, equal
    today and move together.
    """
    if shape.span_of is not None and shape.span_of == other.span_of:
        return None
    if shape.drift.decided_by_data or other.drift.decided_by_data:
        return _value_kept_span_pairs(verb)
    if shape.period is None or other.period is None:
        return (
            f"{verb} matches the two sides on their periods, and a side's rows carry a span "
            "whose years only the data decides, such as a total of each entity's max or min, "
            "so no other span is known to match it; "
            f"{_paired_spans_remedy(verb, 'collapse both sides over the same stated years')}"
        )
    if not _spans_move_together(shape, other):
        return (
            f"{verb} matches the two sides on their periods, and both carry a span over "
            f"{_years_text(shape.period)} today, but newer data moves the two spans' years "
            "apart, so once either side's dataset reports a newer year no period matches; "
            + _paired_spans_remedy(
                verb,
                "fix the years both sides collapse, or have both follow the newest data alike",
            )
        )
    return None


VALUE_KEPT_SPAN_PAIRS: Final = (
    "a span over the rows a value filter kept pairs only with a span the same step wrote"
)


def _value_kept_span_pairs(verb: str) -> str:
    """Why `verb` cannot pair a span over the rows a value filter kept with another step's result.

    Only the data decides that label. No change gives an admitted plan, so the refusal offers none.
    """
    return (
        f"{verb} matches the two sides on their periods, and one side collapses the rows a "
        "value filter kept into one span, labelled with the years those rows fall in, which "
        f"only the data decides; {VALUE_KEPT_SPAN_PAIRS}, such as a total of it by period, so "
        f"no plan states this {verb} of it and another step's result"
    )


def _spans_move_together(shape: FrameShape, other: FrameShape) -> bool:
    for span, held in ((shape, other), (other, shape)):
        assert held.period is not None, held
        if span_end_leaves(span, held.period, held.drift):
            return False
    return True


@named_rule
def _rejects_paired_picked(verb: str, shape: FrameShape, other: FrameShape) -> str | None:
    """Why a `PICKED` side cannot pair with `other`, or `None` when `other` covers it.

    Each entity's picked year may be any year of the period, so `other` has to have single years and
    cover it all, today and later. Another picked side meets it only by chance.
    """
    if shape.time is other.time:
        return (
            f"{verb} matches the two sides on their years, and both sides hold each "
            "entity's max or min at the year it fell in, so they meet only where both "
            "fell in the same year; read one side as a yearly series"
        )
    picked, series = (shape, other) if shape.time is TimeLabel.PICKED else (other, shape)
    unmatched = _picked_counterpart_misses(verb, series)
    if unmatched is not None:
        return unmatched
    if (
        series.period is not None
        and picked.period is not None
        and series.period.covers(picked.period)
    ):
        return _picked_years_leave(verb, picked, series, picked.period, series.period)
    if picked.period is None:
        return (
            f"{verb} matches the two sides on their years, and one side holds each entity's "
            "max or min at the year it fell in, over years no requirement bounds; bound that "
            "side's requirement to the years the other side covers"
        )
    years = _years_text(picked.period)
    held = "unbounded years" if series.period is None else _years_text(series.period)
    return (
        f"{verb} matches the two sides on their years, and one side holds each entity's max "
        f"or min at the year it fell in, any year of {years}, while the other side holds "
        f"{held}, so an entity whose value fell outside it has no year to match; read the "
        f"other side over {years}"
    )


def _picked_counterpart_misses(verb: str, series: FrameShape) -> str | None:
    if series.drift.decided_by_data:
        return (
            f"{verb} matches the two sides on their years, and one side holds each entity's "
            "max or min at the year it fell in while a value filter kept only the other "
            "side's rows whose values pass, so an entity whose year the filter left out has "
            "no year to match; no plan pairs a max or min with the rows a value filter kept"
        )
    if _labels_a_span(series):
        return (
            f"{verb} matches the two sides on their periods, and one side holds each "
            "entity's max or min at the year it fell in while the other collapsed its "
            "years into one span, so no row's year matches it; read the other side as a "
            "yearly series"
        )
    return None


def _picked_years_leave(
    verb: str, picked: FrameShape, series: FrameShape, period: Period, held: Period
) -> str | None:
    """Why `series`, which covers `picked` today, misses a year a picked row can have, or `None`."""
    removed = sorted(
        year
        for year in series.drift.excluded - picked.drift.excluded
        if period.start <= year <= period.end
    )
    if removed:
        return (
            f"{verb} matches the two sides on their years, and one side holds each entity's "
            f"max or min at the year it fell in, any year of {_years_text(period)}, while a "
            f"filter removed {' and '.join(map(str, removed))} from the other side, so an "
            "entity whose value fell there has no year to match; remove the same years "
            "from both sides, or from neither"
        )
    leaves = span_end_leaves(picked, held, series.drift, same_series=picked.roots == series.roots)
    if leaves is None:
        return None
    return (
        f"{verb} matches the two sides on their years, and one side holds each entity's "
        f"max or min at the year it fell in, any year of {_years_text(period)}, "
        f"which the other side's {_years_text(held)} cover today, but newer data "
        f"moves the {leaves} year a max or min may fall in out of the other side's years, "
        "so an entity whose value falls there has no year to match; read both sides over "
        "the same fixed years, or have both follow the newest data alike"
    )


def _years_text(period: Period) -> str:
    return str(period.start) if period.start == period.end else f"{period.start}-{period.end}"


def _labels_a_span(shape: FrameShape) -> bool:
    """A `SPAN` over one year is labelled with that year's point, which matches single years."""
    return shape.time is TimeLabel.SPAN and shape_spans_years(shape)


@named_rule
def _rejects_one_sided_rate(verb: str, shape: FrameShape, other: FrameShape | None) -> str | None:
    """Why `verb` may not pair a side in a composed unit with one that is not.

    analysis-mcp pairs only equal units, and a composed unit equals no source's.
    """
    if other is None or shape.composed_unit is other.composed_unit:
        return None
    return (
        f"{verb} pairs two sides in one unit, and one side's values come from a quotient_of, "
        "whose composed unit pairs only with another quotient in the same unit; read both "
        "sides from the quotient, or neither"
    )


@named_rule
def _rejects_pooled_rate(
    shape: FrameShape,
    *,
    axis: KeyPhrases | None,
    denominator_axis: KeyPhrases | None,
    other: FrameShape,
) -> str | None:
    """Why a share_of adds per-unit figures on one of its sides, or `None` when it adds none.

    analysis-mcp refuses a composed unit whose sum reads several rows per key and period. Named
    entities left un-keyed are the compiler's to count.
    """
    sides = (
        ("numerator", shape, axis),
        ("denominator", other, denominator_axis),
    )
    for side, side_shape, keyed in sides:
        if not side_shape.composed_unit:
            continue
        keys = roles_keyed(side_shape.roles, key_phrases(keyed))
        summed = [
            role
            for role in side_shape.roles
            if all(role is not key for key in keys) and (role.open or role.breakdown)
        ]
        if summed:
            return (
                f"share_of sums each side per period, and its {side} holds one per-unit "
                f"figure from a quotient_of per {axis_phrases(summed)!r}, which add up to no "
                "figure in that unit; key the share on that role with a per-axis denominator, "
                "take their mean, max or min with an aggregate first, or for one figure pooled "
                "across them total each measure first and divide the two totals"
            )
    return None


@named_rule
def _rejects_picked_share(shape: FrameShape, other: FrameShape | None) -> str | None:
    """Why `share_of` refuses a `PICKED` side, or `None` when neither is.

    It would answer another question: the share in the year the measure peaked, not the largest
    share.
    """
    if TimeLabel.PICKED not in (shape.time, other.time if other is not None else None):
        return None
    return (
        "share_of divides each entity by the other side in the same year, and one side holds "
        "each entity's max or min at the year it fell in, one year per entity, so the share "
        "would be the one in that year, not the largest or smallest share; compute the "
        "share_of over every year, then take the max or min of the shares"
    )


@named_rule
def _rejects_share_of(
    shape: FrameShape,
    *,
    axis: KeyPhrases | None,
    denominator_axis: KeyPhrases | None = None,
    scope: DenominatorScope | None = None,
    other: FrameShape | None = None,
    entity: str | None = None,
) -> str | None:
    reason = (
        _several_measures("share_of", shape)
        or _mixed_levels("a share", shape)
        or _rejects_picked_share(shape, other)
        or _rejects_paired_periods("share_of", shape, other)
        or _rejects_one_sided_rate("share_of", shape, other)
    )
    if reason is not None:
        return reason
    if (held := _NO_QUOTIENT_PART.get(shape.value)) is not None:
        return (
            f"share_of divides one measured value by another, and this side holds {held}; "
            "divide the measured series it was computed from"
        )
    per_entity_cut = shape.cut_per_period and (axis is not None or entity is not None)
    per_axis_cut = scope is DenominatorScope.PER_AXIS and other is not None and other.cut_per_period
    # A pooled share divides a period's entities by one total, so ranking the shares keeps the
    # measure's order. A per-axis share does not.
    by_share = (
        ", which keeps the top entities by share, not by the measure the limit ranked"
        if scope is DenominatorScope.PER_AXIS
        else ""
    )
    if per_entity_cut or per_axis_cut:
        # A share narrowed to an entity reads it from the frame the limited rank reads, which has
        # every year.
        order = (
            f"compute the share_of first, then rank the shares per period with the limit{by_share}"
            if axis is not None
            else "read the share_of's side from the frame that rank reads, keeping its entity"
        )
        return (
            "a share_of per entity divides each entity over the periods both sides report, and "
            f"{_CUT_PER_PERIOD}, so its shares would cover only the periods it made the cut; "
            f"{order}"
        )
    # A limited denominator with its own axis, as aid over the largest economies' GDP, is allowed,
    # since it keeps the members asked for.
    per_axis = scope is DenominatorScope.PER_AXIS
    if per_axis and denominator_axis is None and other is not None and other.limited:
        return (
            "a per-axis share_of divides each entity by its own denominator group, and a rank "
            "limit kept only some entities on the denominator side, so analysis-mcp leaves out "
            "every numerator entity the limit dropped; compute the share_of over the unlimited "
            f"denominator, then rank the shares with the limit{by_share}"
        )
    keyed = share_denominator_axis(axis, denominator_axis, scope)
    reason = _rejects_key_axes(shape, axis=axis, denominator_axis=keyed, other=other)
    if reason is None and other is not None:
        reason = _rejects_pooled_rate(shape, axis=axis, denominator_axis=keyed, other=other)
    return reason


# analysis-mcp refuses each as a quotient_of side, and a share of a rank position. A share of a
# share or of a relative growth is refused here alone.
_NO_QUOTIENT_PART: Final = {
    ValueKind.RATIO: "a share or a relative growth, a ratio already",
    ValueKind.ORDINAL: "a rank position, which has no unit",
}


def _no_quotient_part(shape: FrameShape) -> str | None:
    if shape.composed_unit:
        return "a quotient already, or a figure computed from one, in a unit two measures compose"
    return _NO_QUOTIENT_PART.get(shape.value)


@named_rule
def _rejects_key_axes(
    shape: FrameShape,
    *,
    axis: KeyPhrases | None,
    denominator_axis: KeyPhrases | None,
    other: FrameShape | None,
) -> str | None:
    """Why a share_of's or quotient_of's keys name no role of its sides, or `None` when they do."""
    reason = _keys_no_role("axis", axis, "the numerator", shape.roles)
    if reason is None and other is not None:
        reason = _keys_no_role("denominator_axis", denominator_axis, "the denominator", other.roles)
        if reason is not None:
            return f"{reason}, so no key has a counterpart to divide by"
    return reason


@named_rule
def _rejects_quotient_of(
    shape: FrameShape,
    *,
    axis: KeyPhrases | None = None,
    denominator_axis: KeyPhrases | None = None,
    other: FrameShape | None = None,
) -> str | None:
    reason = (
        _several_measures("quotient_of", shape)
        or _mixed_levels("a quotient", shape)
        or _rejects_paired_periods("quotient_of", shape, other)
    )
    if reason is not None:
        return reason
    if (held := _no_quotient_part(shape)) is not None:
        return (
            "quotient_of divides one measured value by another, and this side holds "
            f"{held}; divide the measured series it was computed from"
        )
    return _rejects_key_axes(shape, axis=axis, denominator_axis=denominator_axis, other=other)


@named_rule
def _rejects_compare(shape: FrameShape, *, other: FrameShape | None = None) -> str | None:
    return (
        _several_measures("compare", shape)
        or _rejects_paired_periods("compare", shape, other)
        or _rejects_one_sided_rate("compare", shape, other)
    )


@named_rule
def _rejects_sum_of(shape: FrameShape, *, other: FrameShape | None = None) -> str | None:
    reason = _several_measures("sum_of", shape) or _rejects_paired_periods("sum_of", shape, other)
    if reason is not None:
        return reason
    if shape.composed_unit or shape.value in (ValueKind.RATIO, ValueKind.ORDINAL):
        held = "per-unit figure from a quotient_of" if shape.composed_unit else shape.value.value
        return (
            f"sum_of adds two values in one unit, and this side holds a {held}, "
            "which does not add up; sum the measured series first, then compute on the total"
        )
    if other is not None and other.value is not shape.value:
        return (
            f"sum_of adds two values of one kind, and one side holds a {shape.value.value} "
            f"while the other holds a {other.value.value}; read both sides the same way"
        )
    return None


@named_rule
def _rejects_join_keys(shape: FrameShape, other: FrameShape | None) -> str | None:
    """Why `join` cannot match `shape`'s rows one to one with `other`'s, or `None` when it can.

    analysis-mcp refuses several rows per key as ambiguous.
    """
    if other is None:
        return None
    pairs = join_key_pairs(shape.roles, other.roles)
    if not pairs:
        kept, other_kept = (
            axis_phrases([role for role in side.roles if not role.breakdown])
            for side in (shape, other)
        )
        return (
            "join matches the two sides' rows on an entity role both carry, or on the one "
            f"entity role each side keeps, and one side keeps {kept!r} while the other keeps "
            f"{other_kept!r}; keep one entity role on each side, summing an `across` party "
            "away with an `aggregate` or leaving a named party out of its requirement's "
            "`entities`, or name the shared entity under one role on both requirements; or "
            "compare them instead"
        )
    paired = [role for role, _ in pairs]
    extra = next(
        (
            role
            for role in shape.roles
            if (role.breakdown or role.open) and all(role is not key for key in paired)
        ),
        None,
    )
    if extra is None:
        return None
    held = (
        f"the breakdown by {extra.role!r}, one row per code"
        if extra.breakdown
        else f"every {extra.role!r}, a party nobody named"
    )
    return (
        f"join matches one row on each side per key, and {extra.requirement_id!r} keeps "
        f"{held}, beyond the keys it shares with the other side, so each key holds several "
        "rows; sum it away first with an `aggregate` whose `group_by` leaves it out, or "
        "state the same on the other side's requirement so the two match on it"
    )


@named_rule
def _rejects_join(shape: FrameShape, *, other: FrameShape | None = None) -> str | None:
    return (
        _several_measures("join", shape)
        or _rejects_paired_periods("join", shape, other)
        or _rejects_join_keys(shape, other)
    )


_REJECT_RULES: dict[ShapeVerb, Callable[..., str | None]] = {
    ShapeVerb.AGGREGATE: _rejects_aggregate,
    ShapeVerb.GROWTH: _rejects_growth,
    ShapeVerb.RANK: _rejects_rank,
    ShapeVerb.FILTER: _rejects_filter,
    ShapeVerb.SHARE_OF: _rejects_share_of,
    ShapeVerb.QUOTIENT_OF: _rejects_quotient_of,
    ShapeVerb.COMPARE: _rejects_compare,
    ShapeVerb.SUM_OF: _rejects_sum_of,
    ShapeVerb.JOIN: _rejects_join,
}


def rejects(verb: ShapeVerb, shape: FrameShape, **options: object) -> str | None:
    """Why `verb` may not read `shape`, as reader-facing prose, or `None` when it may.

    A two-sided verb is called once per side, with the counterpart as `other`. The `axis` of a
    `share_of` or `quotient_of` is stated on the numerator's call only. `entity` is the one the side
    narrows to.
    """
    return _REJECT_RULES[verb](shape, **options)
