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
    """One role a frame keeps one row per value of.

    `role` is the plan's role phrase (`"donor"`, `"recipient"`): a named
    entity's role, or the requirement's `across`. It is `None` when the
    requirement names an entity with no role. `requirement_id` is the dataset
    requirement this dimension's values come from -- always
    exactly one, by construction: every transform below either carries a
    `RoleDimension` through unchanged or selects one from a single side, so
    a role dimension never merges two requirements' entities into one.
    `narrowed` is whether a filter has already kept only named entities on
    this dimension. `breakdown` marks the dimension a requirement's
    breakdown adds, whose values are codes of a classification rather than
    entities, and which an aggregate grouping by breakdown keeps alone.
    `open` marks the dimension a requirement's `across` adds, which holds
    every member of a party nobody named. An aggregate sums it away whatever
    it groups by, and every other verb carries it as it does a named role.
    `place` marks the dimension holding the places the measure is about:
    entities named with no role, or an `across` of the place party
    (`place_role`). A place word names it (`roles_named`). `single` marks a
    role holding one value, so a rank over another role reads one row per
    entity. In a plan it is a role one entity is named under, not as a set's
    members. In a compiled shape it is a column its source binds one party on.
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
    """How the years a frame holds differ from the `period` it states today, and how newer data moves them.

    `start` says what sets the first year as newer data arrives, and
    `start_offset` is the offset on the anchor of the bound that sets it,
    or trails it, set exactly when `start` is not `FIXED`. `end`
    says what sets the last year as newer data arrives, and `end_offset` is
    the offset of the bound that sets it on the anchor, set exactly when
    `end` is `ANCHOR`. `until` is the last year a fixed bound lets a moving
    end reach, `None` when nothing stops it. `until` is always later than
    the end, and `None` when the end is fixed. A frame whose start follows
    and whose end follows the anchor keeps as many years as it holds today.
    One whose end is open to the data holds every year from its start to
    each series' newest, which can lie past the anchor. One whose first year
    rises with the anchor below a fixed last year runs out of years
    (`years_run_out`). `excluded` is every fixed year a filter's `ne` removed
    upstream, which the frame does not hold, so a later bound that
    makes one of them its first or last year keeps the year beyond it
    (`Years.held`). `decided_by_data` says which of these years the rows
    hold, first to last, only the data decides: a `ValueThreshold` upstream
    kept the rows whose values pass, over rows labelled with their own
    years, so the years left lie anywhere inside these. A span written over
    such rows carries a label inside these years that no plan knows
    (`_value_kept_span_pairs`), so a reader asking only whether a window
    holds the label (`_rejects_rank_window`) reads these years alone.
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
        """Whether newer data adds years after the end that no moving start takes away.

        The end moves, and the start does not follow the same anchor: either
        it stays put, or the end is open to each series' own newest year.
        """
        return self.end is not EndDrift.FIXED and not (
            self.start is StartDrift.ANCHOR and self.end is EndDrift.ANCHOR
        )


# The drift of a frame over fixed years.
FIXED: Final = PeriodDrift()


@dataclass(frozen=True, slots=True)
class FrameShape:
    """What one step's output frame looks like, in plan vocabulary.

    `roles` is one entry per role the frame keeps one row per value of.
    `measures` is how many measures the frame carries, the count `rejects`
    reads for a verb's single-measure rule. A retrieval carries one, except
    one reading a family of StatVars separately, which carries one per
    member StatVar its source lists, `SEVERAL` where that list is empty or
    is capped at one, or `None` (uncounted) where no source is known to
    count them from: a separate reading of a source binding one StatVar
    carries one, so the single-measure rule refuses only a count it knows to
    be several; a `join` carries two. The executor bounds each
    step's declared StatVar count by the frames it reads
    (`harness.pipeline.surface.frame_columns.bound_stat_var_count`). `value` and `time`
    state what kind of number and what kind of period label the frame's own
    columns carry. `period` is the years the
    frame can carry today, `None` only when no dataset requirement bounds
    it, and `drift` how newer data moves them. `one_row_per_entity` is
    whether the frame holds one value per entity, and keeps holding one as
    newer data arrives, so a rank over it needs no reduction.
    `cut_per_period` is whether a per-period rank `limit` removed rows from
    a frame spanning, or coming to span, more than one year. An entity keeps
    only the periods it made the cut in, so its series misses years its source holds. A reader that follows
    one entity across periods refuses such a frame. `limited` is whether a
    rank `limit` upstream kept only some entities, in either mode and over
    any period: the frame holds neither the entities a filter named nor the
    source's population, so no rank over it can state a true `among`.
    `cut_per_period` implies `limited`. `roots` is the
    retrievals the frame ultimately rests on, sorted -- used for
    degenerate-side detection. `unsummable_axes` is, for a frame carrying a
    family read separately, the axes the family varies along that apis
    may not sum over (empty when it may sum over every one), or `None` where
    no source is known to say; a single-measure verb's refusal reads it to
    say whether summing the family would give it one measure.
    `binds_unsummable_axis` is whether the source's definition binds one of them
    (`harness.pipeline.compilation.shapes.binds_unsummable_axis`), so the refusal
    asks the user for no value of it.
    `sum_unstated` is whether that family's source states nothing apis may
    sum it over, no axis and no declared sum of its components
    (`harness.pipeline.compilation.shapes.sum_unstated`), so no reading gives it one measure.

    `mixed_levels` is whether the frame holds places at more than one level:
    a retrieval that names no place holds every place with data, the world,
    regions, countries and their subdivisions alike, until a place-level
    filter keeps one. `place_typed` is whether a place-level filter may read
    the frame: a retrieval's open role, read through filters only, since
    every other verb drops the place-type column the compiler asks
    `get_data` for. Both read the roles (`RoleDimension.mixed_levels` and
    `level_filterable`).

    `retrieval` is whether the frame is a `get_data` retrieval no step has
    read yet. dfo-apis' analysis runner reads such a frame summed over its
    StatVars when a verb other than `filter` reads it and names no
    `stat_var` (dfo-apis conformance C121a), so a single-measure verb takes
    it whole when apis may sum it (`summed_on_read`). A frame a step
    computed is a stored recipe the runner reads as it was stored, unsummed.

    `composed_unit` is whether the frame's values are in a unit two measures
    compose, dollars per person: a `quotient_of`'s result, and whatever a
    later step computes in that same unit, such as an average of it or its
    absolute change. A step whose result is a share (in per cent), a relative
    growth (a fraction in `RELATIVE_CHANGE_UNIT`) or has no unit (a rank position)
    clears it. Such a value
    ranks, grows, averages and compares as any value in a unit does. It neither adds up,
    in a `sum_of`, under a `sum` reduction or on a `share_of` side summing
    several rows, nor divides again in a `quotient_of`, and a `compare` or
    a `share_of` pairs it only with another value in a composed unit.

    `span_of` names the step whose output first carried the frame's `SPAN`
    label, `None` when the frame carries no span or its step is not named.
    analysis-mcp writes one label for every row of a step that collapses
    periods: a `sum` or `mean` aggregate labels each row with every period
    it collapsed, across all groups, a growth its window and a collapsing
    rank the years its window kept. A step that keeps its input's labels
    keeps the name: a filter, an aggregate or rank over a span, and a
    two-sided step whose two sides name the same step. So two frames
    naming the same step carry the same label as newer data arrives,
    whatever rows a filter later kept of either (`_spans_move_together`).

    Time grain is not a field here: every frame this algebra describes is
    annual, and a derived frame inherits its input's grain unchanged.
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
        """Whether the analysis runner reads this frame summed into one measure: a
        retrieval no step has read, holding several StatVars of a family apis may sum
        over every axis it varies along (`unsummable_axes` empty). A family with an
        unsummable axis, or one varying along no axis a source states (`None`), has
        no sum apis can take: it refuses `rollup_not_summable` and the runner reads
        the family unsummed."""
        return self.retrieval and self.measures != 1 and self.unsummable_axes == ()

    @property
    def mixed_levels(self) -> bool:
        """Whether any role holds places at more than one level."""
        return any(role.mixed_levels for role in self.roles)

    @property
    def place_typed(self) -> bool:
        """Whether any role carries the place-type column a place-level filter reads."""
        return any(role.level_filterable for role in self.roles)


class NamedRole(Protocol):
    """What `roles_named` reads of a role dimension: a `RoleDimension`, or the compiler's wrapper of one."""

    @property
    def role(self) -> str | None: ...

    @property
    def place(self) -> bool: ...


class SideRole(NamedRole, Protocol):
    """What `open_on_whole_side` and `join_key_pairs` read of a role dimension: a `RoleDimension`, or the compiler's wrapper of one."""

    @property
    def open(self) -> bool: ...

    @property
    def breakdown(self) -> bool: ...


# The phrase a refusal tells the planner to write for a place dimension whose
# entities state no role.
PLACE_PHRASE: Final = "country"


def one_figure_remedy(*, each_side: bool = False) -> str:
    """How a refusal offers one figure over every row: an aggregate with an empty `group_by`.

    The figure combines the years, so it answers only an ask marked
    (across years). `each_side` names it for both sides of an un-keyed
    share or quotient, which pairs one figure only with another.
    """
    sides = " on each side" if each_side else ""
    return (
        f"only for an ask marked (across years), one figure{sides} with an `aggregate` whose "
        "`group_by` is []"
    )


def _join_name(role: SideRole) -> str | None:
    """The name `join_key_pairs` matches `role` under on the other side, `None` for none.

    Every place dimension is one name, whatever word states it, and so is
    every dimension a place word states (`across_party`). The plan marks an
    `across` of "countries" a place, while the compiler, which knows the
    axis it covers, keeps a flow axis's party unmarked under the same word.
    A flow party is named by its side of the flow
    (`harness.plan.terms.parties.flow_side`), since "donor" and "creditor" both sit in
    the giving column (`origin`). Any other dimension, a breakdown's above
    all, is named by its role.
    """
    if role.place or (role.role is not None and across_party(role.role) == "place"):
        return PLACE_PHRASE
    if role.role is None:
        return None
    return flow_side(role.role) or role.role


def _named_once(names: Sequence[str | None]) -> dict[str, int]:
    """The position of each name `names` holds exactly once."""
    return {
        name: at for at, name in enumerate(names) if name is not None and names.count(name) == 1
    }


def join_key_pairs[R: SideRole](left: Sequence[R], right: Sequence[R]) -> tuple[tuple[R, R], ...]:
    """The pairs of role dimensions `join` matches `left`'s rows to `right`'s on, empty for none.

    A pair is a dimension each side carries under one name (`_join_name`),
    in `left`'s order. Where the two share no entity dimension and each
    keeps exactly one entity dimension, those two are one more pair: one
    place each, read on different columns, such as WHO's `observationAbout`
    against CRS's `destination`, matched by value. A side keeping both
    parties of a flow leaves no such pair, since only the question says
    which party the other side's place stands for. An entity dimension is
    any but a breakdown's. `harness.plan.model.plan` and `harness.pipeline.compilation.shapes`
    refuse a join with no pair (`rejects`), and `harness.pipeline.compilation.compile` writes each
    pair's columns as the join's keys.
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
    """Every dimension of `roles` that `phrase` names.

    A phrase names the dimension whose role it equals, and a place word
    (`harness.plan.terms.parties.across_party`: "country", "countries", "place") names
    a side's place dimension, which states no role for a phrase to equal.
    One result is a selection. None, or several, is a refusal each caller
    words for its own side (`_names_no_role`).
    """
    place_word = across_party(phrase) == "place"
    return tuple(role for role in roles if role.role == phrase or (place_word and role.place))


def sides_kept[R: SideRole](
    roles: Sequence[R],
    *,
    by: str | None = None,
    kept_open: Collection[str] = (),
    left_out_of: Collection[str] = (),
) -> tuple[R, ...]:
    """The dimensions of `roles` an aggregate grouping by entity keeps apart; it sums the rest.

    With `by`, the one side the aggregate states it totals by, open or named, that side
    alone, whoever the sum leaves out of it. Without, every named side, and the open ones
    `kept_open` names by role, as the aggregate summing a whole's open side keeps each party
    its part leaves open (`harness.plan.checks.references.WholeSum`), less each side
    `left_out_of` names, whose members the sum leaves some of out.
    """
    if by is not None:
        return roles_named(roles, by)
    summed = [role for word in left_out_of for role in roles_named(roles, word)]
    return tuple(
        role
        for role in roles
        if (not role.open or role.role in kept_open) and all(role is not one for one in summed)
    )


def role_named[R: NamedRole](roles: Sequence[R], phrase: str) -> R | None:
    """The one dimension of `roles` that `phrase` names, or `None` when it names none or several."""
    named = roles_named(roles, phrase)
    return named[0] if len(named) == 1 else None


def roles_keyed[R: NamedRole](roles: Sequence[R], phrases: Sequence[str]) -> tuple[R, ...]:
    """The one dimension of `roles` each of `phrases` names (`role_named`), less a phrase naming
    none or several."""
    named = (role_named(roles, phrase) for phrase in phrases)
    return tuple(role for role in named if role is not None)


def axis_phrases(roles: Sequence[NamedRole]) -> list[str]:
    """The phrases that name each of `roles`, for a refusal to list: its role, or the place word."""
    return sorted({PLACE_PHRASE if role.role is None else role.role for role in roles})


def _names_no_role(
    field: str, phrase: str, side: str, roles: Sequence[RoleDimension]
) -> str | None:
    """Why `phrase`, stated as `field`, selects no one dimension of `side`'s `roles`, or `None`."""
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
    """Why a phrase of `axis`, stated as `field`, selects no one dimension of `side`'s `roles`
    (`_names_no_role`), or `None`."""
    reasons = (_names_no_role(field, phrase, side, roles) for phrase in key_phrases(axis))
    return next((reason for reason in reasons if reason is not None), None)


def select_role(roles: Sequence[RoleDimension], axis: str | None) -> RoleDimension | None:
    """Return the role dimension `axis` names, or the lone one when `axis` is `None` and `roles` has one.

    Returns `None` when `axis` names no one dimension of `roles`
    (`role_named`), or when `axis` is `None` and `roles` holds more than one
    dimension -- either way, the caller's own `rejects` check is what turns
    that into a refusal; this helper only resolves the selection once a
    caller already knows it is legal.
    """
    if axis is None:
        return roles[0] if len(roles) == 1 else None
    return role_named(roles, axis)


def _intersection(left: Period | None, right: Period | None) -> Period | None:
    """Return the years both `left` and `right` cover.

    `None` when either is unbounded, or when they share no year: `Period`
    cannot represent an empty range, and a disjoint pair is exactly what
    `harness.pipeline.compilation.compile`'s own `PERIODS_DISJOINT` reports from the
    requirements themselves, not from this shape -- this only has to avoid
    raising while that check runs.
    """
    if left is None or right is None:
        return None
    start, end = max(left.start, right.start), min(left.end, right.end)
    return Period(start=start, end=end) if end >= start else None


@dataclass(frozen=True, slots=True)
class Years:
    """The years a frame holds today, `start` to `end`, and how newer data moves them.

    `end` may fall before `start`, which a bound leaving no year does. The
    caller refuses or drops such years (`held`). `start` and `end` are the
    bounds, and may name a year a filter removed (`PeriodDrift.excluded`).
    """

    start: int
    end: int
    drift: PeriodDrift

    @classmethod
    def of(cls, period: Period, drift: PeriodDrift) -> Years:
        return cls(start=period.start, end=period.end, drift=drift)

    def held(self) -> tuple[Period | None, PeriodDrift]:
        """The years these hold, first to last, `None` when they hold none, and how newer data moves them.

        A year a filter removed (`PeriodDrift.excluded`) is skipped as a
        first or last year held. Such a year is fixed, removed from fixed years
        (`harness.plan.model.requirements.check_exclusions_fixed`), so only the other side of
        a two-sided verb moves an end past it, and only as far as the fixed
        `until` that side's years set: `until` moves back past removed years
        too, and an end with no later year left to reach is fixed.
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
        """These years once a first year `first`, moving with newer data as `moves` says, bounds them.

        `offset` is the offset on the anchor of the bound that sets that
        first year or trails it, set exactly when `moves` is not `FIXED`.
        The later start holds, and a following bound on the same year makes
        the start follow. A following bound behind the start that holds, and
        a following start a later fixed bound overtakes, trail it (`trail`).
        A first year that trails is fixed today, with its bound on the
        anchor trailing it.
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
        """These years once a bound on the anchor at `offset` sits behind their first year today.

        Behind a fixed first year it trails (`StartDrift.TRAILS`), and of
        several the one at the latest offset passes it first. Behind a start
        that follows the anchor it stays behind, and changes nothing.
        """
        drift = self.drift
        if drift.start is StartDrift.ANCHOR or (
            drift.start_offset is not None and drift.start_offset >= offset
        ):
            return self
        return replace(self, drift=replace(drift, start=StartDrift.TRAILS, start_offset=offset))

    def to_year(self, last: int, *, moves: EndDrift, offset: int | None = None) -> Years:
        """These years once a bound keeps `last` and earlier, moving with newer data as `moves` says.

        `offset` is the bound's own offset from the anchor, for a bound on
        the anchor. The earlier end holds, and a moving bound before a fixed
        end lets the end move as far as that end. A bound on the anchor at an
        end open to the data makes the anchor the end, since the frame's
        newest year is at least as late as an anchor resolved over the
        frame's own retrievals, as every rolling step's anchor is. A
        two-sided step pairing an open side with a side on an anchor
        resolved without it is refused (`anchor_misses`). A fixed bound stops a moving end there.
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
        """The years these and `other`, moving as `drift` says, both hold.

        The first year of `other` bounds these as it moves (`from_year`),
        so either side order gives the same years. A year either side
        removed is removed from both, and years the data decides on either
        side are decided by the data on both.
        """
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
    """The years a two-sided verb's output holds: those both sides hold, and how they move.

    `None` with the drift of fixed years when either side is unbounded, and
    `None` when bounded sides share no year, which `_rejects_paired_periods`
    refuses before any transform reads these.
    """
    if left.period is None or right.period is None:
        return None, FIXED
    return Years.of(left.period, left.drift).within(right.period, right.drift).held()


@dataclass(frozen=True, slots=True)
class MovingYear:
    """How newer data moves one year: a frame's first or last year, or a step's window year.

    `moves` is `EndDrift.FIXED`, `ANCHOR` for a year on the anchor at an
    offset, or `DATA` for each series' own newest year, which only a last
    year is. `trails` is a first year a fixed year sets today, behind which
    a bound on the anchor sits until the anchor has moved far enough to
    pass it (`StartDrift.TRAILS`). `offset` is the offset on the anchor of
    a year on it, or of the bound a trailing year trails. Every year on the
    anchor or trailing that `stays` compares after a first year carries
    one.
    `until` is the fixed year a moving last year stops at. `today` is the
    year today, where the caller states it: a bound's, which `stays`
    compares a stopped year's `until` against, and both years', whose
    order today `stays` then checks too.
    """

    moves: EndDrift = EndDrift.FIXED
    trails: bool = False
    offset: int | None = None
    until: int | None = None
    today: int | None = None

    @property
    def rises(self) -> bool:
        """Whether newer data moves the year later: it moves, or a bound on the anchor will move it."""
        return self.moves is not EndDrift.FIXED or self.trails


def first_year(drift: PeriodDrift) -> MovingYear:
    """How newer data moves the first year of a frame moving as `drift` says."""
    moves = EndDrift.ANCHOR if drift.start is StartDrift.ANCHOR else EndDrift.FIXED
    return MovingYear(
        moves=moves, trails=drift.start is StartDrift.TRAILS, offset=drift.start_offset
    )


def last_year(drift: PeriodDrift, today: int | None = None) -> MovingYear:
    """How newer data moves the last year of a frame moving as `drift` says, `today` today."""
    return MovingYear(moves=drift.end, offset=drift.end_offset, until=drift.until, today=today)


def stays(year: MovingYear, bound: MovingYear, *, after: bool, same_series: bool = False) -> bool:
    """Whether `year`, at or after `bound` today when `after` and at or before it otherwise, stays so as newer data arrives.

    This is the one place the rule is written, for every reader asking
    whether a year stays inside years that move: `years_run_out`,
    `anchor_year_stays`, `growth_endpoint_leaves`, `span_end_leaves` and
    `_picked_year_leaves`. Where both years state `today`, `year` has to
    stand there today too. Every other reader has checked that already. A
    year moves only later, since translation states a plan's rolling years
    from the newest year its run will read (`harness.agents.planner.translate.tool`) and the run
    refuses a newest year before the stated one
    (`harness.pipeline.execution.run.Run._behind_plan`). Every rolling year of one
    group counts from one newest year (`harness.plan.model.requirements.check_rolling_years_agree`),
    and the years compared here always fall in one group, since a step reading both
    merges their groups. So the years held today order two years that both
    follow it as long as both do.

    After a first year, a year stays when the bound is fixed, and against
    a bound that rises only when the year follows the anchor itself, or
    trails a bound on it, at an offset no earlier than the bound's
    (`offset`). Against a trailing bound, a year on the anchor stays, since
    the bound's offset sits behind a fixed year the year holds today.

    Before a last year, a year stays when it is fixed and so does not
    rise, or when a fixed bound stops it (`until`) at or before the bound's
    year today. Otherwise it leaves a fixed bound, and a moving one a
    fixed bound stops before the year's own stop. A year on the anchor
    stays before a bound moving with no such stop: one ending on each
    series' own newest reaches the newest year read over its retrievals
    (`anchor_misses`). One ending on each series' own newest stays only
    before such a bound over the same series, entity by entity
    (`same_series`).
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
    """Whether `period` covers, or newer data makes it cover, more than one year; an unbounded one may.

    It comes to cover more when newer data adds years at its end that no
    moving start takes away (`PeriodDrift.widens`).
    """
    return period is None or period.end > period.start or drift.widens


def shape_spans_years(shape: FrameShape) -> bool:
    """Whether `shape`'s years are, or newer data makes them, more than one (`spans_years`)."""
    return spans_years(shape.period, shape.drift)


@dataclass(frozen=True, slots=True)
class YearFilter:
    """What a filter's `PeriodThreshold` predicates leave of a frame's years.

    `period` is the frame's period narrowed to the first and the last year
    left, `None` for an unbounded one, and `drift` how newer data moves
    them. `leaves_one_year` is whether the predicates leave exactly one
    year standing, and newer data adds none (`spans_years`). `first_kept`
    and `last_kept` are the first and the last year the predicates
    themselves keep, whatever the frame holds, `None` for an end none
    bounds (`_kept_years`). `by_value` is whether a `ValueThreshold` among
    the predicates keeps only the rows whose values pass, so only the data
    decides which of these years the rows hold.
    """

    period: Period | None
    leaves_one_year: bool
    drift: PeriodDrift = FIXED
    first_kept: MovingYear | None = None
    last_kept: MovingYear | None = None
    by_value: bool = False


# --- rejects: the single place a verb's *in* rule is written ---------------


class ShapeRefusal(str):
    """A reader-facing reason a frame shape is refused. `rule` names the check that gave
    it (`named_rule`), which a log line can state where the reason may quote the plan."""

    rule: str


def named_rule[**P](check: Callable[P, str | None]) -> Callable[P, str | None]:
    """`check`, its reason stating the check's own name as its `rule`. A reason a
    named check inside it gave keeps the inner name."""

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


# Why a reader that follows one entity across periods refuses a
# `cut_per_period` frame; each rule appends the order that works.
_CUT_PER_PERIOD = (
    "a per-period rank with a limit keeps an entity only in the periods it made the cut, "
    "so its series misses years its source holds"
)


# What a `PICKED` input holds, for the reason each reader that refuses it gives.
_PICKED = "this input holds each entity's max or min at the year it fell in, one year per entity"


@named_rule
def _mixed_levels(step: str, shape: FrameShape) -> str | None:
    """Why `step`, which sets places side by side, refuses `shape`, or `None` when it does not."""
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

    Only a retrieval reading a family of StatVars separately carries more
    than one measure into a verb (a `join`'s two feed nothing). A retrieval
    no step has read yet reaches the verb summed into one by the analysis
    runner when apis may sum it (`FrameShape.summed_on_read`), so this refuses
    a frame a step such as a filter computed, whose stored recipe the runner
    reads unsummed, and a family apis may not sum. Only a count the source
    states is refused: an uncounted shape (`None`) may rest
    on a source binding one StatVar, and the compiler counts it once the
    source is known. The reason states the count, or "several" for a family
    whose source lists none of its StatVars or one of a capped list (`SEVERAL`). It advises reading the family summed where
    apis may sum it over every axis it varies along
    (`FrameShape.unsummable_axes`), names the axes it may not sum over
    otherwise, and puts the advice as a condition where neither is known. A
    family whose source states nothing to sum it over (`FrameShape.sum_unstated`)
    is pointed at a measure whose source binds one StatVar, since a sum of it is
    refused too.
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

    A frame with no role dimension that rests on two retrievals, a
    `sum_of`'s or an unkeyed `share_of`'s or `quotient_of`'s, holds one series, so a group by
    entity reduces that series whole: a total over a span of two sources'
    yearly sum. Over one retrieval's frame it is refused, and an empty
    group is the one figure it would mean. A group by entity keeps only the
    parties a requirement names, so over a frame whose every party is open
    it would keep none, unless it keeps open ones apart (`kept_open`) or states
    the side it totals by (`by`), which the frame then has to hold.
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

    A sum of values in a composed unit is no value in it: two countries'
    dollars per person, or two years' of one country, add up to no
    per-person figure, and analysis-mcp would write the total under the
    composed unit all the same. A `mean`, a `max` and a `min` each stay a
    figure in that unit. One figure pooled across entities divides the two
    measures' totals across them; nothing pools across periods, since a
    population summed over years is no population.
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
    """Return why `shape`'s periods are no series for growth to read, or `None` when they are."""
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
    """Return why `window` leaves a growth no endpoint, or `None` when it keeps both.

    `run_growth` reads each entity's values in the window's first and last
    years and leaves out an entity missing either (`endpoint_missing`), so a
    window ending on a year a filter removed (`PeriodDrift.excluded`) leaves
    out every entity. A rank window is held to the same removed years
    (`_rejects_rank_window`).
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
    """Return why `axis` cannot select a role dimension of `shape`, or `None` when it can."""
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
    """Return why the rows `shape` holds give a rank nothing true to order, or `None` when they do."""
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
    """Return why a rank refuses a `PICKED` input, in either mode, or `None` for any other.

    analysis-mcp's `run_rank` measures coverage against every year in the
    window and refuses `coverage_insufficient` below half. A picked frame
    holds one row per entity spread over its picked years, so a collapsing
    rank fails once those fall in three or more years, and a per-period rank
    ranks each year's few entities. Ranking the source with the same
    reduction orders the entities by the same values.
    """
    if shape.time is not TimeLabel.PICKED:
        return None
    return (
        f"a rank counts every year of its window for each entity, and {_PICKED}, so most "
        "years have no row; rank the source with reduction 'max' or 'min', which orders "
        "each entity by the same value"
    )


def _covers(outer: Period | None, inner: Period | None) -> bool:
    """Whether `outer` holds every year of `inner`; an unknown period on either side holds none known."""
    return outer is not None and inner is not None and outer.covers(inner)


def span_end_leaves(
    span: FrameShape, window: Period, moves: PeriodDrift, *, same_series: bool = False
) -> Literal["first", "last"] | None:
    """Which year of `span`'s years newer data moves out of `window`, or `None` when they stay inside.

    `span` is a frame whose years a reader matches as one, by its first and
    last year. analysis-mcp labels a span with the years it collapsed: an
    aggregate with every year its input held, across all its rows, a growth
    with its window's two years and a rank with the years its window kept.
    A picked frame's rows carry any year of its period. So those years move
    as `span.drift` says. `window` is years that hold them today, a rank
    window or the other side of a two-sided step, and `moves` says how newer
    data moves it.

    The span's first year has to stay at or after the window's, and its
    last year at or before the window's (`stays`). The last years of a
    span and a window that both end on each series' own newest stay in step
    only over the same series (`same_series`), since the years a picked
    frame's row may carry are its own series' years. A span read from its dataset's
    first year is taken at the first year it states.

    A rank window over a span
    (`_rejects_rank_window`), two spans a two-sided step matches on their
    labels (`_rejects_paired_spans`), and a series a picked side matches on
    each entity's year (`_rejects_paired_picked`) read it, in `harness.plan.model.plan`
    and `harness.pipeline.compilation.shapes` alike.
    """
    drift = span.drift
    if not stays(first_year(drift), first_year(moves), after=True):
        return "first"
    last = last_year(moves, today=window.end)
    return None if stays(last_year(drift), last, after=False, same_series=same_series) else "last"


def _window_drift(rolling: RollingWindow | None) -> PeriodDrift:
    """How a rank window moves with newer data: its ends that follow the newest data, as `rolling` names them."""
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
    """Return why `window` leaves a rank no row of `shape`, or `None` when it keeps some.

    A window sharing no year with the input's period keeps no row, and
    `run_rank` refuses `RankNoRowsInWindowError` in either mode, as it does
    for a window keeping only years a filter removed (`PeriodDrift.excluded`).
    analysis-mcp keeps a span row only when the window holds both the
    span's start and end years, so a window that cuts the span leaves no
    row and the rank refuses, today or once newer data moves the span's
    years out of it (`span_end_leaves`, with `rolling` the window's ends
    that follow the newest data). A span whose years are unknown here is
    known to fit no window, so any window over it is refused.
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
    """Why newer data moves the span of `shape`, which `window` covers today, out of it (`span_end_leaves`), or `None`."""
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
    """Return why a filter refuses `shape`, or `None` when it may read it.

    A year threshold refuses rows labelled with an interval. A `PICKED`
    frame's rows each carry a real year, so a threshold keeps the entities
    whose value fell in the years it leaves, `years` (`year_filter`). It
    has to keep them as newer data moves the year a max or min falls in
    (`_picked_year_leaves`), or the entity whose max or min moves past a
    year the threshold keeps drops out. An unbounded picked frame leaves
    nothing known to check.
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

    A picked row's year moves only later, and only while the years of
    `shape` move. So a fixed first year the filter's thresholds keep is
    not passed, and one on the anchor stays behind every row only while
    the first year of `shape` follows the anchor at least as far ahead. A
    last year they keep stays after every row only while the last year of
    `shape` sits at or before it today and stays there, unless the years of
    `shape` do not move at all. Both compare the years today and as they
    move (`stays`). A filter with no year threshold keeps every entity it
    keeps today.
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


# The rule of a refusal of two sides over different years (`_rejects_years_apart`).
YEARS_APART_RULE: Final = "years_apart"

# What to do about two results over different years a join would match on their years: the
# rows of the years one side lacks drop out of any join of them.
_LEFT_UNJOINED = (
    "leave the two unjoined; for an amount's change use change_over on a read of both years, "
    "for places moved rank all with per_period"
)


@named_rule
def _rejects_years_apart(verb: str, shape: FrameShape, other: FrameShape) -> str | None:
    """Return why `verb`'s two bounded sides cover different years, or `None` when it can match them.

    Two sides that share no year, or share only years a filter removed from
    either (`paired_years`), match no period today, so analysis-mcp writes no
    row, and a step reading the result has no years to be checked against.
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
    """Return why `verb`'s two sides share no period label, or `None` when they may.

    `share_of`, `quotient_of`, `compare` and `join` match rows on the `time_period` string,
    so a span such as `2018/2022` matches only the same span. Against single
    years, or against a span over other years, no key shares a period, so
    analysis-mcp refuses (`share_of_grain_mismatch`,
    `comparison_periods_disjoint`) or, for a join, matches no row. A span whose years are unknown here (`period` is
    `None`) is known to match no span. A `PICKED` side is read by
    `_rejects_paired_picked`, and two bounded sides over different years by
    `_rejects_years_apart`.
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
    """What to do about two sides whose spans do not match: `remedy`, or for `sum_of` the sum first.

    `sum_of` adds two yearly series over the years both report and names
    each year one side lacks, so a total of two sources over a span sums
    the series first, over the period the question asked about, and then
    totals the sum.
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
    """Return why two sides labelled with intervals carry different spans, today or once newer data arrives, or `None` when equal.

    Two spans over different years today are read by `_rejects_years_apart` first.

    Two spans named for the same step carry its one label in every future
    (`FrameShape.span_of`). Otherwise both labels have to be known and
    equal today, and stay equal: both years of each are fixed or follow the
    newest data alike (`_spans_move_together`). A span over the rows a
    value filter kept carries a label only the data decides
    (`_value_kept_span_pairs`), and so does a total of picked years, which
    carries no `period`. A span ending at each series' own newest year
    matches no span another step wrote once newer data reaches one side's
    dataset first.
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


# What a span over the rows a value filter kept pairs with, which is the
# whole of `_value_kept_span_pairs`' refusal. It names no change.
VALUE_KEPT_SPAN_PAIRS: Final = (
    "a span over the rows a value filter kept pairs only with a span the same step wrote"
)


def _value_kept_span_pairs(verb: str) -> str:
    """Why `verb` cannot pair a span over the rows a value filter kept with another step's result.

    analysis-mcp labels the span with the years the kept rows fall in,
    which only the data decides (`PeriodDrift.decided_by_data`). No change
    gives an admitted plan computing that pairing, so the refusal says what
    the plan cannot state and offers none.
    """
    return (
        f"{verb} matches the two sides on their periods, and one side collapses the rows a "
        "value filter kept into one span, labelled with the years those rows fall in, which "
        f"only the data decides; {VALUE_KEPT_SPAN_PAIRS}, such as a total of it by period, so "
        f"no plan states this {verb} of it and another step's result"
    )


def _spans_move_together(shape: FrameShape, other: FrameShape) -> bool:
    """Whether two spans of different steps over the same years today keep the same years as newer data arrives.

    Each holds the other's years as a window that moves as the other
    span's years do (`span_end_leaves`).
    """
    for span, held in ((shape, other), (other, shape)):
        assert held.period is not None, held
        if span_end_leaves(span, held.period, held.drift):
            return False
    return True


@named_rule
def _rejects_paired_picked(verb: str, shape: FrameShape, other: FrameShape) -> str | None:
    """Return why a `PICKED` side cannot pair with `other`, or `None` when `other` covers it.

    The picked side matches the other side's rows on each entity's own
    year, which may be any year of its period. Another picked side meets it
    only where both values fell in the same year, and a span labelled with
    an interval matches no single year, so both are refused. So is a side
    whose years a value filter decided (`PeriodDrift.decided_by_data`),
    which can lack the year an entity's value fell in. Any other side, a
    series or a span over one year (labelled with that year's point), has
    to cover every year of the picked period, less the years a filter
    removed from the picked side, today and as newer data moves both
    (`span_end_leaves`). An unknown period on either side covers none known.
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
    """Why `series`'s rows can match no picked row whatever years it covers, or `None`.

    A value filter can leave out the year an entity's max or min fell in
    (`PeriodDrift.decided_by_data`), which no yearly reading of the rows fixes,
    so it is tested before a span labelled with an interval, which matches no
    single year.
    """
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
    """Why `series`, whose `held` years cover `picked`'s `period` today, misses a year a picked row can carry, or `None`.

    A filter removed the year from `series` alone, or newer data moves one
    of `period`'s years out of `held` (`span_end_leaves`).
    """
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
    """Whether `shape`'s rows carry an interval label. A `SPAN` over one year
    is labelled with that year's point, which matches single years."""
    return shape.time is TimeLabel.SPAN and shape_spans_years(shape)


@named_rule
def _rejects_one_sided_rate(verb: str, shape: FrameShape, other: FrameShape | None) -> str | None:
    """Why `verb` may not pair a side in a composed unit with one that is not, or `None` when it may.

    analysis-mcp pairs two sides only when their units are equal
    (`cross_frame_unit_mismatch`), and a composed unit equals no source's
    own unit, no share's per cent, no growth rate's `RELATIVE_CHANGE_UNIT` and no
    unit-less side.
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
    scope: DenominatorScope | None,
    other: FrameShape,
) -> str | None:
    """Why a share_of adds per-unit figures on one of its sides, or `None` when it adds none.

    `shape` is the numerator, keyed by `axis`, and `other` the denominator,
    keyed by `axis` too when `scope` divides per axis. analysis-mcp sums
    each side's rows per key and period and refuses a side in a composed
    unit whose sum reads more than one row
    (`composed_unit_sum_unsupported`). A side reads one row where it is
    keyed by its role dimension or carries none. Left un-keyed, the members
    of an open dimension or the codes of a breakdown are summed, and no
    `entity` narrows either. A dimension of named entities left un-keyed is
    the compiler's to count (`entity_required`, `share_axis_required`).
    """
    sides = (
        ("numerator", shape, axis),
        ("denominator", other, axis if scope is DenominatorScope.PER_AXIS else None),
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
def _rejects_share_of_axis(
    shape: FrameShape,
    *,
    axis: KeyPhrases | None,
    scope: DenominatorScope | None,
    other: FrameShape | None,
) -> str | None:
    """Return why `axis` cannot key a share_of reading `shape` (paired with `other`), or `None`."""
    reason = _keys_no_role("axis", axis, "this side", shape.roles)
    if reason is None and scope is DenominatorScope.PER_AXIS and other is not None:
        reason = _keys_no_role("axis", axis, "the other side", other.roles)
        if reason is not None:
            return f"{reason}, so a per-axis share has no counterpart to divide by"
    return reason


@named_rule
def _rejects_picked_share(shape: FrameShape, other: FrameShape | None) -> str | None:
    """Return why `share_of` refuses a `PICKED` side, either one, or `None` when neither is.

    analysis-mcp's `run_share_of` divides each key over the periods both
    sides report, so a picked side would run, and the result would answer
    another question. A side summed across entities (a pooled denominator,
    an un-keyed numerator) adds each entity's value at the year its own max
    or min fell in, so a year's total holds only the entities whose extreme
    fell there. A keyed share gives each entity's share in the year its
    measure peaked, which is not its largest share. The max or min of the
    shares over every year answers both readings, so every picked side is
    refused with that order.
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
    # A pooled share divides every entity in a period by one total, so ranking
    # the shares keeps the entities the measure ranked first; a per-axis share
    # divides each by its own total, so ranking the shares answers another
    # question, and the advice says so.
    by_share = (
        ", which keeps the top entities by share, not by the measure the limit ranked"
        if scope is DenominatorScope.PER_AXIS
        else ""
    )
    if per_entity_cut or per_axis_cut:
        # A share keyed by an axis keeps that role for a rank to read; one
        # narrowed to an entity keeps none, so it reads its entity from the
        # frame the limited rank reads, which holds every year.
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
    # Only a numerator descending from the same limited frame is sure to hold
    # nothing the limit dropped, and it would divide each entity's value by
    # itself, so every per-axis share over a limited denominator is refused.
    # analysis-mcp leaves out each numerator entity the limit dropped.
    if scope is DenominatorScope.PER_AXIS and other is not None and other.limited:
        return (
            "a per-axis share_of divides each entity by its own denominator group, and a rank "
            "limit kept only some entities on the denominator side, so analysis-mcp leaves out "
            "every numerator entity the limit dropped; compute the share_of over the unlimited "
            f"denominator, then rank the shares with the limit{by_share}"
        )
    reason = _rejects_share_of_axis(shape, axis=axis, scope=scope, other=other)
    if reason is None and other is not None:
        reason = _rejects_pooled_rate(shape, axis=axis, scope=scope, other=other)
    return reason


# What a side `quotient_of` or `share_of` refuses holds, by its value kind:
# none is an amount in a unit of its own to divide. analysis-mcp refuses each
# as a quotient_of side (`quotient_of_side_unit_unsupported`,
# `derived_input_ordinal`), and a quotient_of side in a composed unit with them
# (`_no_quotient_part`). A share of a rank position is refused there too
# (`derived_input_ordinal`). A share of a share or of a relative growth is
# refused by this module alone, so a plan divides the measured series the
# ratio was computed from.
_NO_QUOTIENT_PART: Final = {
    ValueKind.RATIO: "a share or a relative growth, a ratio already",
    ValueKind.ORDINAL: "a rank position, which has no unit",
}


def _no_quotient_part(shape: FrameShape) -> str | None:
    """What `shape` holds that no `quotient_of` divides, or `None` when it has a unit of its own."""
    if shape.composed_unit:
        return "a quotient already, or a figure computed from one, in a unit two measures compose"
    return _NO_QUOTIENT_PART.get(shape.value)


@named_rule
def _rejects_quotient_of_axis(
    shape: FrameShape,
    *,
    axis: KeyPhrases | None,
    denominator_axis: KeyPhrases | None,
    other: FrameShape | None,
) -> str | None:
    """Return why a quotient_of's keys name no role of its sides, or `None` when they do.

    `shape` is the numerator, looked up under `axis`, and `other` the
    denominator, looked up under `denominator_axis`, its own phrase for the
    same entities. With `axis` alone every key divides by the denominator's
    one total, and the denominator's roles are not read.
    """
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
    return _rejects_quotient_of_axis(
        shape, axis=axis, denominator_axis=denominator_axis, other=other
    )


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

    With no pair (`join_key_pairs`) nothing says which rows match. A
    breakdown or an open party `shape` keeps outside its pairs holds several
    rows for each key, which analysis-mcp refuses as an ambiguous key: the
    open party holds every member of a party nobody named, at least two,
    and a breakdown every code.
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
    """Return why `verb` may not read `shape`, or `None` when it may.

    The single place every verb's *in* rule is written, so `harness.plan.model.plan`
    and `harness.pipeline.compilation.shapes` share one answer to "may this step read that
    shape". A two-sided verb (`share_of`, `quotient_of`, `compare`, `sum_of`,
    `join`) is called once per side, with that side as `shape`; its
    cross-side checks take the counterpart as the `other` keyword. The
    period labels both sides match on read the same regardless of which
    side is passed as which; the axis of a `share_of` or a `quotient_of` is
    stated on the numerator's call, with the denominator as `other`.

    Args:
        verb: Which verb's rule to check.
        shape: The candidate input shape.
        options: The verb's own options -- see each rule function for which
            it reads (`by_entity`/`by_period`/`by_breakdown`/`by`/`reduction` for aggregate,
            `change`/`window` for growth, `axis`/`among`/`window`/`rolling`/`per_period`/`reduction` for rank,
            `axis`/`scope`/`other`/`entity` for share_of, where `entity` is
            the one entity the side passed as `shape` narrows to,
            `axis`/`denominator_axis`/`other` for quotient_of, and
            `other` for compare, sum_of and join), and `place_level`,
            `period_threshold` and `years` for filter, whether it states a
            `PlaceLevel` and a `PeriodThreshold`, and the years those
            leave (`year_filter`).

    Returns:
        A reader-facing reason `verb` refuses `shape`, or `None` when it
        does not.
    """
    return _REJECT_RULES[verb](shape, **options)
