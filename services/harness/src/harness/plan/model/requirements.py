"""The evidence requirement models, the asks and declines a plan holds, and the checks and readers over requirements."""

from __future__ import annotations

import functools
import itertools
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal, NamedTuple, get_args

from common.canonical import canonical_digest
from common.reading.lists import listed_first
from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET
from pydantic import Field, field_validator, model_validator

from harness.plan.checks.references import (
    AnswerMode,
    AsksUnaccountedError,
    DecisionsUncitedError,
    WholeSum,
    sum_origins,
)
from harness.plan.search.groups import open_side_column
from harness.plan.search.scope_choices import WholeAxis
from harness.plan.shapes.roles import (
    anchor_year_stays,
    compared,
    grown,
    growth_endpoint_leaves,
    open_on_whole_side,
    open_whole_side_reason,
    quotiented,
    ranked,
    shared,
    summed_sides,
    window_outside,
    windowed,
)
from harness.plan.shapes.rules import (
    YEARS_APART_RULE,
    EndDrift,
    FrameShape,
    PeriodDrift,
    RoleDimension,
    ShapeRefusal,
    ShapeVerb,
    TimeLabel,
    role_named,
    roles_named,
)
from harness.plan.shapes.rules import rejects as shape_rejects
from harness.plan.terms.parties import (
    PARTY_ROLES,
    Party,
    PartyRole,
    across_party,
    flow_side,
    role_party,
    same_party,
    singular,
)
from harness.plan.terms.records import (
    MAX_ENTITIES,
    MAX_ENTITY_NAME_CHARS,
    MAX_ENTITY_ROLE_CHARS,
    Breakdown,
    DenominatorScope,
    EntityIn,
    GroupBy,
    GrowthChange,
    Identifier,
    KeyPhrases,
    LeftOut,
    MemberIn,
    OpenPeriodFault,
    Period,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    Predicate,
    RankAmong,
    RankDirection,
    RankLimit,
    Reduction,
    RelativePeriod,
    RequirementRefusedError,
    RollingIssue,
    RollingPlanError,
    RollingWindow,
    SideReadWholeError,
    SpecId,
    StatVarReading,
    StrictModel,
    TaggedModel,
    TitlelessEnum,
    Year,
    check_denominator_axis,
    check_rolling_window,
    key_phrases,
)
from harness.plan.terms.workflow import SelectedSource

MAX_PLAN_DECISIONS = 24

# Room for about twice the dataset requirements `DISCOVERY_CALL_BUDGET` pays for, with their
# calculations, so a plan at the cap is refused for its size.
MAX_PLAN_REQUIREMENTS = 24

MAX_PLAN_ASKS = 6
MAX_MEASURE_CHARS = 200
# The limit `search` sets on a source's wording, so a plan never has a source `search` would refuse.
MAX_SOURCE_CHARS = 120
MAX_SOURCE_CODE_CHARS = 64
MAX_PREDICATES = 8
MAX_GROUP_BY = 2


# A requirement states each party once, so it has at most one word per `Party`.
AcrossWord = Annotated[str, Field(min_length=1, max_length=MAX_ENTITY_ROLE_CHARS)]
MAX_ACROSS_WORDS = len(get_args(Party))


# `propose_plan` refuses a `role` outside `PARTY_ROLES`. A plan read back from session state is not
# checked, so one recorded with an older role word still loads.
class Entity(StrictModel):
    """Who or where a requirement is about, in the words of the question."""

    name: str = Field(
        min_length=1,
        max_length=MAX_ENTITY_NAME_CHARS,
    )
    # Unset for a place a measure is about, and unless the question or measure identifies it.
    role: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        json_schema_extra={"enum": list(PARTY_ROLES)},
    )
    # Set when the question asks about the members of the set `name` one by one.
    members: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
        exclude_if=lambda members: not members,
    )
    dcid: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=200,
        exclude_if=lambda dcid: dcid is None,
    )


class BaseYearUnstatedError(ValueError):
    """A `Unit` states constant prices with no `base_year`.

    Typed so `propose_plan` can answer with the base year the requirement's source states, where one
    does.
    """


# The fields follow the frame grammar, so a retrieved frame's unit compares field by field.
class Unit(StrictModel):
    """The unit an acceptable result is stated in."""

    currency: str = Field(
        pattern=r"^[A-Z]{3}$",
    )
    prices: Literal["current", "constant"]
    base_year: Year | None = Field(
        default=None,
    )

    @model_validator(mode="after")
    def _base_year_goes_with_constant_prices(self) -> Unit:
        if self.prices == "constant" and self.base_year is None:
            raise BaseYearUnstatedError("constant prices need a base_year")
        if self.prices == "current" and self.base_year is not None:
            raise ValueError("current prices take no base_year")
        return self


class SearchUnit(StrictModel):
    """A unit in the words of a search, whose prices nobody chose."""

    currency: str = Field(
        pattern=r"^[A-Z]{3}$",
    )
    prices: Literal["current", "constant"]
    base_year: Year | None = Field(
        default=None,
    )


class Coverage(StrictModel):
    """What an acceptable result does when its evidence cannot be confirmed."""

    on_missing: Literal["report_gaps", "fail"] = Field(
        default="report_gaps",
    )


# One per provider scope Search publishes, as `harness.plan.search.scope_choices.ProviderScope`.
ProviderOptionId = Literal[
    "flow_scope:bilateral",
    "flow_scope:inclusive",
    "flow_scope:contributions",
    "flow_scope:multilateral",
]


# "flow_scope" opens no side, though `role_party` reads it as the giving side.
_WHOLE_SIDE_AXES = frozenset({"donor", "recipient"})


def whole_side(axis: str) -> Party | None:
    """The side of the flow a whole over every `axis` opens, `None` where it keeps the part's
    parties.
    """
    return role_party(axis) if axis in _WHOLE_SIDE_AXES else None


class WholeOf(StrictModel):
    """The part a dataset requirement is the whole of: that part's figure with one axis widened.

    `propose_plan` asks Search for the part's whole on `axis`
    (`harness.agents.planner.reads.source_reads.compile_whole`), which holds every other choice of
    the part, and pins the requirement to Search's answer
    (`harness.agents.planner.submit.alignment.bases.declared_wholes`).
    """

    part: Identifier
    axis: WholeAxis


class DatasetRequirement(TaggedModel):
    """The series one part of the plan rests on, in fields a retrieved frame is checked against."""

    kind: Literal["dataset"] = Field(default="dataset")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    measure: str = Field(
        min_length=1,
        max_length=MAX_MEASURE_CHARS,
    )
    entities: tuple[Entity, ...] = Field(
        default=(),
        max_length=MAX_ENTITIES,
    )
    # Parties the question ranks or totals over and names none of. No stand-in such as 'World' is
    # named.
    across: Annotated[tuple[AcrossWord, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_ACROSS_WORDS,
    )
    period: Period
    # The dataset is retrieved with no end year. `period` still states the years.
    period_end_open: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
    )
    # The pinned dataset is itself the latest year: it is read as it is, and its year moves with the
    # data.
    period_latest: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
        exclude_if=lambda latest: not latest,
    )
    frequency: Literal["annual"] = Field(
        default="annual",
    )
    # Unset unless the question names a currency or price basis.
    unit: Unit | None = Field(
        default=None,
    )
    search_unit: Annotated[SearchUnit | None, HASHED_WHEN_SET] = Field(
        default=None,
        exclude_if=lambda unit: unit is None,
    )
    source: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SOURCE_CHARS,
    )
    source_ref: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=200,
    )
    source_exclude: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
    )
    source_code: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=MAX_SOURCE_CODE_CHARS,
    )
    source_spec_id: SpecId | None = Field(
        default=None,
    )
    coverage: Coverage = Field(
        default=Coverage(),
    )
    # Unset lets the source's summable axes decide. A summed flow keeps one row per entity on an
    # open side.
    stat_vars: StatVarReading | None = Field(
        default=None,
    )
    # Needs `stat_vars` 'separate'.
    breakdown: Annotated[Breakdown | None, HASHED_WHEN_SET] = Field(
        default=None,
    )
    whole_of: Annotated[WholeOf | None, HASHED_WHEN_SET] = Field(
        default=None,
        exclude_if=lambda whole_of: whole_of is None,
    )
    # The provider option the user's words ask this figure to count.
    scope_options: Annotated[tuple[ProviderOptionId, ...], HASHED_WHEN_SET] = Field(
        default=(), max_length=1, exclude_if=lambda options: not options
    )

    @property
    def provider_option(self) -> str | None:
        return self.scope_options[0] if self.scope_options else None

    @field_validator("source_code", mode="before")
    @classmethod
    def _source_code_is_normalised(cls, code: object) -> object:
        return code.strip().upper() if isinstance(code, str) else code

    @model_validator(mode="after")
    def _source_modifiers_name_a_source(self) -> DatasetRequirement:
        if self.source is None and (self.source_ref is not None or self.source_exclude):
            raise ValueError("source_ref and source_exclude require source wording")
        return self

    @model_validator(mode="after")
    def _latest_year_is_one_year(self) -> DatasetRequirement:
        if self.period_latest and (self.period_end_open or self.period.start != self.period.end):
            raise ValueError("period_latest takes a period of one year and no period_end_open")
        return self

    @property
    def follows_newest(self) -> bool:
        return self.period_end_open or self.period_latest

    @model_validator(mode="after")
    def _entities_are_unique(self) -> DatasetRequirement:
        counts = Counter((entity.name, entity.role, entity.dcid) for entity in self.entities)
        repeated = sorted(
            {"/".join(part for part in key if part) for key, n in counts.items() if n > 1}
        )
        if repeated:
            raise ValueError(
                f"every entity must be unique by name, role and node; repeated: {repeated!r}"
            )
        return self

    @model_validator(mode="after")
    def _nodes_are_unique(self) -> DatasetRequirement:
        """Search reads rows pinning one node as one entity, so the second would lose its role."""
        dcids = [entity.dcid for entity in self.entities if entity.dcid is not None]
        if repeated := sorted({dcid for dcid in dcids if dcids.count(dcid) > 1}):
            raise ValueError(f"each entity's dcid must be its own node; repeated: {repeated!r}")
        return self

    @model_validator(mode="after")
    def _breakdown_is_its_own_role(self) -> DatasetRequirement:
        """Reject a breakdown read summed, which has no code left, or one named like a stated role."""
        if self.breakdown is None:
            return self
        if self.stat_vars is StatVarReading.SUM:
            raise ValueError(
                "a breakdown splits the family by its codes, and stat_vars='sum' totals it "
                "into one series; state stat_vars='separate'"
            )
        role = self.breakdown.dimension.value
        if role in self.across or any(entity.role == role for entity in self.entities):
            raise ValueError(
                f"breakdown {role!r} names the role its own codes take, so no entity role or "
                f"`across` may also be {role!r}"
            )
        return self

    @model_validator(mode="after")
    def _states_who_it_covers(self) -> DatasetRequirement:
        """Reject a requirement about nobody, or whose `across` repeats a party or covers an
        entity's.

        An entity with no role is in `across=('country',)`. A whole covers what its part covers, so
        it may name nobody. `open_axes_for` refuses a word outside the party vocabulary.
        """
        if not self.across:
            if not self.entities and self.whole_of is None:
                raise ValueError(
                    "a dataset requirement names at least one entity, or states in `across` "
                    "the parties whose every member it covers"
                )
            return self
        parties = [across_party(word) for word in self.across]
        stated = [
            party or word.casefold() for word, party in zip(self.across, parties, strict=True)
        ]
        if repeated := sorted(
            word for word, key in zip(self.across, stated, strict=True) if stated.count(key) > 1
        ):
            raise ValueError(
                f"`across` states each party once, and {repeated!r} name the same one; keep one "
                "word for it"
            )
        for word, party in zip(self.across, parties, strict=True):
            self._names_none_of(word, party)
        return self

    def _names_none_of(self, word: str, party: Party | None) -> None:
        every = f"across word {word!r} covers every {singular(word)}"
        named_in_across = sorted(
            entity.name
            for entity in self.entities
            if entity.role is not None
            and (
                entity.role.casefold() == word.casefold()
                or (party is not None and role_party(entity.role) == party)
            )
        )
        if named_in_across:
            raise ValueError(
                f"{every}, so no entity may also be named in that party; named: "
                f"{named_in_across!r}. Drop them to cover every member, or drop the word from "
                "`across` and name every entity the answer needs"
            )
        unplaced = sorted(entity.name for entity in self.entities if entity.role is None)
        if party == "place" and unplaced:
            raise ValueError(
                f"{every}, and {unplaced!r} carry no `role`, so each names one of them and "
                "leaves no population open. To rank every member, drop them; to rank them "
                "against every member, drop the word from `across` and state the rank's "
                "among='population'"
            )


class RequirementSide(StrictModel):
    """One side of a two-sided calculation.

    It names which requirement's result it reads, narrowed to one entity when
    it reads a single row of that result.
    """

    input_id: Identifier
    entity: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_NAME_CHARS,
    )


class AggregateRequirement(TaggedModel):
    """Collapse `input_id`'s rows into one figure per group."""

    kind: Literal["aggregate"] = Field(default="aggregate")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    input_id: Identifier
    reduction: Reduction
    # Without period the years reduce to one figure per group. Empty reduces every row to one
    # figure.
    group_by: tuple[GroupBy, ...] = Field(
        max_length=MAX_GROUP_BY,
    )
    # The one side a group by `entity` keeps apart. Unset, the group keeps each side the requirement
    # names and sums the open ones. Left out of dumps while unset, so a saved requirement keeps its
    # serialised form.
    by: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        exclude_if=lambda by: by is None,
    )
    # Left out of dumps while empty, so a saved requirement keeps its serialised form.
    without: Annotated[tuple[LeftOut, ...], HASHED_WHEN_SET] = Field(
        default=(), max_length=MAX_ENTITIES, exclude_if=lambda names: not names
    )

    @field_validator("group_by")
    @classmethod
    def _each_column_once(cls, group_by: tuple[GroupBy, ...]) -> tuple[GroupBy, ...]:
        reject_repeats(group_by, what="`group_by` column")
        return group_by

    @model_validator(mode="after")
    def _only_a_sum_leaves_members_out(self) -> AggregateRequirement:
        if self.without and self.reduction is not Reduction.SUM:
            raise ValueError(
                f"`without` leaves members out of a sum, and this step takes the {self.reduction.value}"
            )
        reject_repeats(
            [f"{one.role} {one.name} {one.dcid or ''}".rstrip() for one in self.without],
            what="`without` member",
        )
        return self

    @model_validator(mode="after")
    def _a_side_kept_is_grouped_by(self) -> AggregateRequirement:
        if self.by is not None and GroupBy.ENTITY not in self.group_by:
            raise ValueError("`by` names the side a group by `entity` keeps apart")
        return self


def _years_disagree(requirement_id: str, fault: str) -> RollingPlanError:
    return RollingPlanError(
        RollingIssue.YEARS_DISAGREE,
        f"{requirement_id!r}: {fault}",
        requirement_ids=[requirement_id],
    )


class GrowthRequirement(TaggedModel):
    """The growth of `input_id`'s value from `window_start` to `window_end`."""

    kind: Literal["growth"] = Field(default="growth")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    input_id: Identifier
    window_start: Year
    window_end: Year
    # 'relative' is the difference over the start value: 0.316 for +31.6%.
    change: GrowthChange = Field(
        default=GrowthChange.RELATIVE,
    )
    # Needs `period_end_open` on the dataset requirement read. `window_start` and `window_end` still
    # state the years.
    rolling: Annotated[RollingWindow | None, HASHED_WHEN_SET] = Field(default=None)

    @model_validator(mode="after")
    def _window_ends_after_it_starts(self) -> GrowthRequirement:
        if self.window_end <= self.window_start:
            raise ValueError(
                f"growth window must end after it starts; got {self.window_start}-{self.window_end}"
            )
        return self

    @model_validator(mode="after")
    def _rolling_agrees_with_the_years(self) -> GrowthRequirement:
        check_rolling_window(
            self.rolling,
            window_start=self.window_start,
            window_end=self.window_end,
            error=functools.partial(_years_disagree, self.id),
        )
        return self


class _ProviderAligned(TaggedModel):
    """A calculation whose inputs alignment counts on one provider scope.

    A stored plan, or a proposal resent from one, can carry
    `accept_provider_difference`, a field these calculations do not have; it is
    dropped on read, so such a plan validates and its turn amends it.
    """

    @model_validator(mode="before")
    @classmethod
    def _drop_accept_provider_difference(cls, data: Any) -> Any:
        if isinstance(data, dict) and "accept_provider_difference" in data:
            return {
                key: value for key, value in data.items() if key != "accept_provider_difference"
            }
        return data


class ComparisonRequirement(_ProviderAligned):
    """The difference between two requirements' results, at each common period.

    A comparison answers the question and feeds nothing further, so no other
    requirement may read one.
    """

    kind: Literal["comparison"] = Field(default="comparison")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    # The result is `minuend` minus `subtrahend`.
    minuend: RequirementSide
    subtrahend: RequirementSide

    @model_validator(mode="after")
    def _sides_differ(self) -> ComparisonRequirement:
        if (self.minuend.input_id, self.minuend.entity) == (
            self.subtrahend.input_id,
            self.subtrahend.entity,
        ):
            raise ValueError("a comparison's minuend and subtrahend must differ")
        return self


class SumOfRequirement(_ProviderAligned):
    """Two single-series results added together, at each period both report.

    Each side reads one series: one entity's, or a result holding one. A
    period only one side reports is left out of the sum, never counted as
    zero.
    """

    kind: Literal["sum_of"] = Field(default="sum_of")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    left: RequirementSide
    right: RequirementSide

    @model_validator(mode="after")
    def _sides_read_different_requirements(self) -> SumOfRequirement:
        if self.left.input_id == self.right.input_id:
            raise ValueError(
                "a sum_of adds two different sources, so its sides read different "
                f"requirements; both read {self.left.input_id!r}. To total several entities "
                "of one series, aggregate it"
            )
        return self


class RankRequirement(TaggedModel):
    """Rank `input_id`'s entities against each other.

    Entities tied on value share a rank.
    """

    kind: Literal["rank"] = Field(default="rank")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    input_id: Identifier
    direction: RankDirection
    # Unset takes the one the input admits.
    among: RankAmong | None = Field(
        default=None,
    )
    # Required once the input has more than one role dimension.
    axis: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
    )
    reduction: Reduction | None = Field(
        default=None,
    )
    window_start: Year | None = Field(
        default=None,
    )
    window_end: Year | None = Field(
        default=None,
    )
    per_period: bool = Field(
        default=False,
    )
    # A tie at the last place keeps every entity in it. Under `per_period` it applies per period.
    limit: Annotated[RankLimit | None, HASHED_WHEN_SET] = Field(
        default=None,
    )
    rolling: Annotated[RollingWindow | None, HASHED_WHEN_SET] = Field(default=None)

    @model_validator(mode="after")
    def _window_is_paired_and_ordered(self) -> RankRequirement:
        if (self.window_start is None) != (self.window_end is None):
            raise ValueError("a rank window needs both window_start and window_end, or neither")
        if (
            self.window_start is not None
            and self.window_end is not None
            and self.window_end < self.window_start
        ):
            raise ValueError(
                f"rank window ends before it starts; got {self.window_start}-{self.window_end}"
            )
        return self

    @model_validator(mode="after")
    def _rolling_agrees_with_the_years(self) -> RankRequirement:
        check_rolling_window(
            self.rolling,
            window_start=self.window_start,
            window_end=self.window_end,
            error=functools.partial(_years_disagree, self.id),
        )
        return self


class ShareOfRequirement(_ProviderAligned):
    """The share `numerator` holds of `denominator`, at each period.

    Both sides cover the same years, because a period only one side covers
    has no defined share. Each member's share of all of them, as each donor's
    share of all ODA to one recipient, reads one side as both, keyed by `axis`
    and 'pooled', from a frame keeping that role open, which an aggregate by
    entity sums away. One named member's share divides that member's series
    by every member's total per period.
    """

    kind: Literal["share_of"] = Field(default="share_of")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    numerator: RequirementSide
    denominator: RequirementSide
    axis: KeyPhrases | None = None
    denominator_scope: DenominatorScope | None = Field(
        default=None,
    )
    # Stated where the denominator names a dimension differently, as `country` for the `recipient`
    # of aid over GDP.
    denominator_axis: Annotated[KeyPhrases | None, HASHED_WHEN_SET] = None
    # The parties the denominator totals across, empty for a share by measure. Unset states nothing,
    # which admission refuses where the ask totals across no party and the share has no `axis`.
    over: Annotated[tuple[PartyRole, ...] | None, HASHED_WHEN_SET] = Field(
        default=None,
        max_length=len(PARTY_ROLES),
    )

    @property
    def pools_its_own_axis(self) -> bool:
        """Whether the share is each `axis` member's share of their total."""
        return self.numerator == self.denominator

    @model_validator(mode="after")
    def _sides_differ(self) -> ShareOfRequirement:
        # Read any other way, one side as numerator and denominator divides a series by itself.
        if self.pools_its_own_axis and self.denominator_scope is not DenominatorScope.POOLED:
            raise ValueError(
                "a share_of's numerator and denominator must differ, unless it keys that one "
                "side by `axis` with denominator_scope 'pooled', each member's share of the "
                "total across them"
            )
        return self

    @model_validator(mode="after")
    def _denominator_scope_needs_an_axis(self) -> ShareOfRequirement:
        if (self.axis is None) != (self.denominator_scope is None):
            raise ValueError(
                "denominator_scope is stated exactly when axis is: an un-keyed share has one "
                "denominator value and the question does not arise, a keyed share must state it"
            )
        check_denominator_axis(
            self.axis,
            self.denominator_axis,
            matched=self.denominator_scope is DenominatorScope.PER_AXIS,
        )
        return self


class QuotientRequirement(_ProviderAligned):
    """One measure divided by another, at each period both report.

    For a per-head, per-capita or "divide one by the other" figure, in the
    unit the two compose.
    """

    kind: Literal["quotient_of"] = Field(default="quotient_of")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    numerator: RequirementSide
    denominator: RequirementSide
    # Without `denominator_axis`, every entity divides by the denominator's one total.
    axis: KeyPhrases | None = None
    denominator_axis: KeyPhrases | None = None
    over: Annotated[tuple[PartyRole, ...] | None, HASHED_WHEN_SET] = Field(
        default=None,
        max_length=len(PARTY_ROLES),
    )

    @model_validator(mode="after")
    def _sides_differ(self) -> QuotientRequirement:
        if (self.numerator.input_id, self.numerator.entity) == (
            self.denominator.input_id,
            self.denominator.entity,
        ):
            raise ValueError("a quotient_of's numerator and denominator must differ")
        return self

    @model_validator(mode="after")
    def _denominator_axis_needs_an_axis(self) -> QuotientRequirement:
        check_denominator_axis(self.axis, self.denominator_axis)
        return self


# analysis-mcp inner-joins on `time_period` and the role pairs `join_key_pairs` finds.
class JoinRequirement(TaggedModel):
    """Join two requirements' results into one frame.

    Only the period and the entities both sides carry survive, so the two
    requirements' periods and entities have to overlap for the join to hold
    anything. A join answers the question and feeds nothing further, so no
    other requirement may read one.
    """

    kind: Literal["join"] = Field(default="join")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    left_id: Identifier
    right_id: Identifier

    @model_validator(mode="after")
    def _ids_are_distinct(self) -> JoinRequirement:
        if self.left_id == self.right_id:
            raise ValueError(
                f"a join's left_id and right_id must differ; both are {self.left_id!r}"
            )
        return self


class FilterRequirement(TaggedModel):
    """Keep only `input_id`'s rows that satisfy every one of `predicates`."""

    kind: Literal["filter"] = Field(default="filter")
    id: Identifier
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
    )
    input_id: Identifier
    predicates: tuple[Predicate, ...] = Field(
        min_length=1,
        max_length=MAX_PREDICATES,
    )

    @model_validator(mode="after")
    def _keeps_at_most_one_level(self) -> FilterRequirement:
        levels = [p.level.value for p in self.predicates if isinstance(p, PlaceLevel)]
        if len(levels) > 1:
            raise ValueError(
                f"a filter keeps one level of place, so it states one place_level; got {levels!r}"
            )
        return self

    @model_validator(mode="after")
    def _states_each_predicate_once(self) -> FilterRequirement:
        """analysis-mcp refuses a repeated predicate, comparing them with names sorted.

        Only the sources show that two names resolve to one entity, so the compiler refuses those.
        """
        reject_repeats((predicate_key(p) for p in self.predicates), what="predicate")
        return self


def predicate_key(predicate: Predicate) -> str:
    if isinstance(predicate, EntityIn):
        predicate = predicate.model_copy(update={"names": tuple(sorted(set(predicate.names)))})
    elif isinstance(predicate, MemberIn):
        members = tuple(sorted(predicate.members, key=lambda one: (one.name, one.dcid or "")))
        predicate = predicate.model_copy(update={"members": members})
    return predicate.model_dump_json()


DerivedRequirement = (
    AggregateRequirement
    | GrowthRequirement
    | ComparisonRequirement
    | SumOfRequirement
    | RankRequirement
    | ShareOfRequirement
    | QuotientRequirement
    | JoinRequirement
    | FilterRequirement
)

# Pydantic does not discriminate on a default, so JSON input has to state `kind` explicitly.
EvidenceRequirement = Annotated[
    DatasetRequirement | DerivedRequirement, Field(discriminator="kind")
]


def is_dataset(requirement: EvidenceRequirement) -> bool:
    return isinstance(requirement, DatasetRequirement)


def answer_mode_of(requirements: Sequence[EvidenceRequirement]) -> AnswerMode:
    read = {input_id for requirement in requirements for input_id in inputs_of(requirement)}
    unread = any(is_dataset(r) and r.id not in read for r in requirements)
    return AnswerMode.SERIES if unread else AnswerMode.COMPUTED


def inputs_of(requirement: EvidenceRequirement) -> tuple[Identifier, ...]:
    if isinstance(requirement, DatasetRequirement):
        return ()
    if isinstance(requirement, ComparisonRequirement):
        return (requirement.minuend.input_id, requirement.subtrahend.input_id)
    if isinstance(requirement, SumOfRequirement):
        return (requirement.left.input_id, requirement.right.input_id)
    if isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        return (requirement.numerator.input_id, requirement.denominator.input_id)
    if isinstance(requirement, JoinRequirement):
        return (requirement.left_id, requirement.right_id)
    return (requirement.input_id,)


def _find_cycle(requirements_by_id: Mapping[str, EvidenceRequirement]) -> tuple[str, ...] | None:
    """One cycle of requirement ids, if any."""
    white, gray, black = 0, 1, 2
    color: dict[str, int] = dict.fromkeys(requirements_by_id, white)
    path: list[str] = []

    def visit(requirement_id: str) -> tuple[str, ...] | None:
        color[requirement_id] = gray
        path.append(requirement_id)
        for input_id in inputs_of(requirements_by_id[requirement_id]):
            if color.get(input_id) == gray:
                return tuple(path[path.index(input_id) :])
            if color.get(input_id) == white:
                found = visit(input_id)
                if found is not None:
                    return found
        path.pop()
        color[requirement_id] = black
        return None

    for requirement_id in requirements_by_id:
        if color[requirement_id] == white:
            found = visit(requirement_id)
            if found is not None:
                return found
    return None


TERMINAL_REQUIREMENTS: tuple[type, ...] = (ComparisonRequirement, JoinRequirement)

MAX_DECLINE_ASK_CHARS = 300


class UnsupportedOperation(TitlelessEnum):
    """An ask the system cannot answer, as an `unsupported` answer names it.

    `propose_plan` names one in `detail.operation`; its `translation` names
    one as the `kind` of a referral whose outcome is `unsupported`.
    """

    # `comparison` and `join` results are terminal, so nothing reads either.
    CALCULATION_OVER_COMBINED = "calculation_over_combined"
    NO_OPERATION_COVERS = "no_operation_covers"
    UNSUPPORTED_ASK = "unsupported_ask"
    # No source the ask's answer pins has more of the parties it breaks down by than the answer
    # keeps.
    BREAKDOWN_NOT_KEPT = "breakdown_not_kept"


# One per code for the question as a whole and one per code for each ask.
MAX_DECLINES = len(UnsupportedOperation) * (MAX_PLAN_ASKS + 1)


class YearsApartError(RequirementRefusedError):
    """A share or quotient sets sides over different years against each other."""


def _ratio_refused(requirement_id: str, reason: str) -> RequirementRefusedError:
    years_apart = isinstance(reason, ShapeRefusal) and reason.rule == YEARS_APART_RULE
    error = YearsApartError if years_apart else RequirementRefusedError
    return error(f"{requirement_id!r}: {reason}", requirement_ids=[requirement_id])


class UnsupportedPlanError(ValueError):
    """A calculation the system cannot carry out.

    No reshaping of the plan states it, so the plan has to decline `operation`.
    """

    def __init__(
        self, operation: UnsupportedOperation, message: str, *, requirement_ids: Sequence[str]
    ) -> None:
        super().__init__(message)
        self.operation = operation
        self.requirement_ids = tuple(requirement_ids)


class Decline(StrictModel):
    """A part of the question the plan leaves unanswered."""

    ask: str = Field(
        min_length=1,
        max_length=MAX_DECLINE_ASK_CHARS,
    )
    code: UnsupportedOperation
    ask_ref: Annotated[int | None, HASHED_WHEN_SET] = Field(
        default=None,
        ge=0,
        lt=MAX_PLAN_ASKS,
    )

    @property
    def key(self) -> str:
        return self.code.value if self.ask_ref is None else f"{self.code.value}@{self.ask_ref}"


class AskAnswer(StrictModel):
    """The requirements whose results answer one ask the brief lists."""

    ask: int = Field(ge=0, lt=MAX_PLAN_ASKS)
    outputs: tuple[Identifier, ...] = Field(
        min_length=1,
        max_length=MAX_PLAN_REQUIREMENTS,
    )


class PeriodLicence(StrictModel):
    """A step the user's own words asked to combine its years, as `propose_plan` granted it.

    `propose_plan` writes it, never the model (`period_licences`), and it
    holds while the step keeps this id and `step_kind` and combines its
    years with this `reduction`, over however many years, or is a `rank`
    stating no `reduction` (`period_licences_held`).
    """

    step_id: Identifier
    step_kind: Literal["aggregate", "rank"]
    reduction: Reduction


class RollingCopy(StrictModel):
    """A requirement `whole_history_split` added, as a copy of one the model wrote.

    `propose_plan` writes it, never the model (`Plan.rolling_copies`).
    """

    copy_id: Identifier
    origin_id: Identifier


class PartyTotalsCopy(StrictModel):
    """A dataset requirement `party_totals_split` added, as a copy of one that steps read
    both across its parties and for one entity's row.

    Only `propose_plan` writes it (`Plan.party_copies`).
    """

    copy_id: Identifier
    origin_id: Identifier


class ShareCopy(StrictModel):
    """A requirement `share_split` added, as a copy of one that a share is worked out from and
    that is shown, or read, beside it.

    Only pricing writes it (`Plan.share_copies`).
    """

    copy_id: Identifier
    origin_id: Identifier


class MoneyShare(StrictModel):
    """A share of money, or a ratio of two amounts of money, as pricing settled it: worked out
    `in_current` prices, or in others because not all of its amounts have current ones.

    Only pricing writes it (`Plan.money_shares`), and for none that divides a change over time
    (`divides_change`), which is in the prices of that change.
    """

    requirement_id: Identifier
    in_current: bool


class FirstYear(StrictModel):
    """The first year on record of the dataset a dataset requirement pins, as `propose_plan` read it.

    `propose_plan` writes it, never the model (`Plan.first_years`). It keys
    on the model's requirement id, which a windowed pin never moves, and a
    copy of the requirement reads its origin's entry.
    """

    requirement_id: Identifier
    year: Year


def check_asks_accounted(
    asks: Sequence[str],
    answered: Sequence[AskAnswer],
    declined: Sequence[Decline],
    dropped: Sequence[int],
    requirements: Sequence[EvidenceRequirement],
) -> None:
    """Reject a plan that leaves an ask unaccounted for, or answers or declines one twice.

    An ask may have both an answer and a decline, which names the part not computed. An ask the
    user's amendment removed (`dropped`) takes neither.
    """
    answer_numbers = [answer.ask for answer in answered]
    decline_numbers = [decline.ask_ref for decline in declined if decline.ask_ref is not None]
    numbers = answer_numbers + decline_numbers + list(dropped)
    unlisted = sorted(set(numbers) - set(range(len(asks))))
    if unlisted:
        listed = f"numbered 0 to {len(asks) - 1}" if asks else "none"
        raise ValueError(f"the brief lists {len(asks)} asks ({listed}); no ask {unlisted!r}")
    ids = {requirement.id for requirement in requirements}
    outputs = {output for answer in answered for output in answer.outputs}
    if unknown := sorted(outputs - ids):
        raise ValueError(
            f"an ask is answered by requirements this plan does not state: {unknown!r}"
        )
    uncovered = [number for number in range(len(asks)) if number not in numbers]
    repeated = [
        number
        for number in range(len(asks))
        if answer_numbers.count(number) > 1
        or decline_numbers.count(number) > 1
        or (number in dropped and numbers.count(number) > 1)
    ]
    if uncovered or repeated:
        raise AsksUnaccountedError(asks=asks, uncovered=uncovered, repeated=repeated)


def side_entities(
    requirements_by_id: Mapping[str, EvidenceRequirement], side: RequirementSide
) -> tuple[Entity, ...]:
    """The entities `side` names: the one it narrows to, else those of the dataset it reads."""
    dataset = side_dataset(requirements_by_id, side.input_id)
    entities = () if dataset is None else dataset.entities
    if side.entity is None:
        return entities
    return tuple(entity for entity in entities if entity.name == side.entity) or (
        Entity(name=side.entity),
    )


def side_dataset(
    requirements_by_id: Mapping[str, EvidenceRequirement], input_id: str
) -> DatasetRequirement | None:
    """The dataset requirement `input_id` reads, through steps that leave its parties as they are."""
    item = requirements_by_id[input_id]
    while isinstance(item, AggregateRequirement) or (
        isinstance(item, FilterRequirement) and keeps_years_alone(item)
    ):
        item = requirements_by_id[item.input_id]
    return item if isinstance(item, DatasetRequirement) else None


def keeps_years_alone(requirement: FilterRequirement) -> bool:
    return all(isinstance(p, PeriodThreshold | PeriodIn) for p in requirement.predicates)


def no_refs(_dataset: DatasetRequirement | None, _entity: Entity) -> frozenset[str]:
    """No graph ref, so the entity is compared by its name."""
    return frozenset()


def pools_across(requirement: ShareOfRequirement | QuotientRequirement, word: str) -> bool:
    return (
        isinstance(requirement, ShareOfRequirement)
        and requirement.denominator_scope is DenominatorScope.POOLED
        and any(same_party(axis, word) for axis in key_phrases(requirement.axis))
    )


def among_members(
    resolved: tuple[Entity, frozenset[str]], part: Sequence[tuple[Entity, frozenset[str]]]
) -> bool:
    """Whether an entity of a whole is among the members `part` names, by ref where both resolve."""
    entity, found = resolved
    if found and found <= {ref for _, theirs in part for ref in theirs}:
        return True
    return any(one.name == entity.name for one, theirs in part if not (found and theirs))


def on_side(entities: Iterable[Entity], word: str) -> tuple[Entity, ...]:
    return tuple(
        entity for entity in entities if entity.role is not None and same_party(entity.role, word)
    )


def check_references(
    requirements: Sequence[EvidenceRequirement],
    *,
    slots: Sequence[str],
    declines: Iterable[str],
    made: Collection[str] | None,
) -> None:
    """Reject a plan's parts that do not name each other once each.

    `made` is `None` when the slots cited cannot be checked. No rule reads a pin, so a draft can be
    checked before any Search read.
    """
    reject_repeats(slots, what="decision slot")
    reject_repeats(declines, what="decline")
    reject_repeats([requirement.id for requirement in requirements], what="evidence requirement id")
    cited = {
        decision_id for requirement in requirements for decision_id in requirement.decision_ids
    }
    if made is not None:
        unknown = sorted(cited - set(made))
        if unknown:
            raise ValueError(
                f"evidence requirements cite decisions the plan does not make: {unknown!r}"
            )
    if requirements:
        uncited = set(slots) - cited
        if uncited:
            raise DecisionsUncitedError(uncited)
    _check_reads_resolve({r.id: r for r in requirements})


def _check_reads_resolve(requirements_by_id: Mapping[str, EvidenceRequirement]) -> None:
    read_ids = {
        input_id
        for requirement in requirements_by_id.values()
        for input_id in inputs_of(requirement)
    }
    unknown_inputs = sorted(read_ids - set(requirements_by_id))
    if unknown_inputs:
        raise ValueError(
            f"evidence requirements read requirements this plan does not state: {unknown_inputs!r}"
        )
    check_acyclic(requirements_by_id)


def check_acyclic(requirements_by_id: Mapping[str, EvidenceRequirement]) -> None:
    """Reject a cycle, so a walk down what each reads ends."""
    cycle = _find_cycle(requirements_by_id)
    if cycle is not None:
        raise ValueError(f"evidence requirements do not form a DAG; cycle: {list(cycle)!r}")


def check_wholes_name_their_parts(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> None:
    for requirement in requirements_by_id.values():
        if isinstance(requirement, DatasetRequirement) and (
            fault := whole_of_fault(requirement, requirements_by_id)
        ):
            raise RequirementRefusedError(fault, requirement_ids=[requirement.id])


def whole_of_fault(
    whole: DatasetRequirement, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> str | None:
    """Why `whole` cannot be compiled from its part, `None` when it can.

    It follows its part wherever that is counted, so it may only be the denominator of a share or
    quotient of that part.
    """
    if whole.whole_of is None:
        return None
    part_id = whole.whole_of.part
    part = requirements_by_id.get(part_id)
    if not isinstance(part, DatasetRequirement) or part_id == whole.id:
        return (
            f"{whole.id!r} states whole_of part {part_id!r}, which is not another dataset "
            "requirement of this plan"
        )
    if part.whole_of is not None:
        return (
            f"{whole.id!r} states whole_of part {part_id!r}, which is a whole itself; name the "
            "part both are counted from"
        )
    if fault := _opened_side_fault(whole, part, whole.whole_of.axis):
        return fault
    return _whole_read_fault(whole, part_id, requirements_by_id)


def _opened_side_fault(
    whole: DatasetRequirement, part: DatasetRequirement, axis: str
) -> str | None:
    side = whole_side(axis)
    if side is None:
        return None
    if _sitting_on(part.entities, side):
        return None
    if roleless := [e.name for e in part.entities if e.role is None]:
        return (
            f"{whole.id!r} is the whole of {part.id!r} over every {axis}, and the side of "
            f"{part.id!r}'s entities ({', '.join(sorted(roleless))}) is not stated; state each "
            "entity's role, donor or recipient"
        )
    return (
        f"{whole.id!r} is the whole of {part.id!r} over every {axis}, and {part.id!r} names "
        f"no {axis} to leave open; state the whole over another axis, or a total of its own "
        "without `whole_of`"
    )


def _sits_on(entity: Entity, side: Party) -> bool:
    return entity.role is not None and role_party(entity.role) == side


def _sitting_on(entities: Iterable[Entity], side: Party) -> list[Entity]:
    return [e for e in entities if _sits_on(e, side)]


def stated_coverage_fault(whole: DatasetRequirement) -> str | None:
    """Why `whole` states who it covers though that is derived from its part.

    A stored plan may still have it, and a proposal is refused.
    """
    if whole.whole_of is None:
        return None
    stated = [field for field in ("entities", "across") if getattr(whole, field)]
    if not stated:
        return None
    return (
        f"{whole.id!r} states `whole_of`, so it covers what Search derives from its part "
        f"{whole.whole_of.part!r}, its total over every {whole.whole_of.axis}; drop its "
        f"{' and '.join(f'`{field}`' for field in stated)}"
    )


def without_stated_coverage(requirement: EvidenceRequirement) -> EvidenceRequirement:
    """`requirement` without the `entities` and `across` it states where it is a whole.

    A stored plan keeps them, since they feed the revision its user approved.
    """
    if (
        not isinstance(requirement, DatasetRequirement)
        or requirement.whole_of is None
        or not (requirement.entities or requirement.across)
    ):
        return requirement
    return requirement.model_copy(update={"entities": (), "across": ()})


def whole_read(whole: DatasetRequirement, part: DatasetRequirement) -> DatasetRequirement:
    """`whole` with its part's entities and `across` words, less those on the side it opens."""
    side = whole_side(whole.whole_of.axis) if whole.whole_of is not None else None
    return whole.model_copy(
        update={
            "entities": tuple(e for e in part.entities if side is None or not _sits_on(e, side)),
            "across": tuple(w for w in part.across if side is None or across_party(w) != side),
        }
    )


def opened_role(whole: DatasetRequirement, part: DatasetRequirement) -> str | None:
    if whole.whole_of is None or (side := whole_side(whole.whole_of.axis)) is None:
        return None
    named = _sitting_on(part.entities, side)
    return named[0].role if named else None


def whole_on_source(
    whole: DatasetRequirement,
    part: DatasetRequirement,
    source: SelectedSource | None,
    *,
    summed: bool,
    part_source: SelectedSource | None = None,
) -> DatasetRequirement:
    """`whole` covering what it reads on `source`, which is `None` before compile.

    On the side it opens, a source leaving it open gives one row per party. On another side, the
    source's parties replace the part's only where it binds some other than `part_source` does, as
    DAC2a's provider whole binds all recipients for a part to developing countries.
    """
    read = whole_read(whole, part)
    role = opened_role(whole, part)
    if source is None or source.open_entity_axes is None:
        open_side = summed
    else:
        open_side = open_side_column(source.open_entity_axes, role or "") is not None
    if source is not None and part_source is not None:
        opened = role_party(role) if role is not None else None
        for axis in sorted(_WHOLE_SIDE_AXES):
            side = role_party(axis)
            bound = _refs_on(source, side)
            if side != opened and bound and bound != _refs_on(part_source, side):
                read = _side_on_source(read, part, source, axis)
    if role is None:
        return read
    if open_side:
        return read.model_copy(update={"across": (*read.across, role)})
    side = flow_side(role)
    held = [
        Entity(name=entity.label, role=role, dcid=entity.ref)
        for entity in (source.entities if source is not None else ())
        if flow_side(entity.role) == side
    ]
    return read.model_copy(update={"entities": (*read.entities, *held)})


def _refs_on(source: SelectedSource, side: Party | None) -> set[str]:
    """The refs of the parties `source` binds on `side`.

    The `/v2` roles are read too, since an answer to an identity names no entities there.
    """
    roles = (source.identity or {}).get("roles") if source.identity is not None else None
    defined = {
        party
        for role, parties in (roles.items() if isinstance(roles, Mapping) else ())
        if role_party(role) == side and isinstance(parties, list)
        for party in parties
        if isinstance(party, str)
    }
    return {entity.ref for entity in source.entities if role_party(entity.role) == side} | defined


def _side_on_source(
    read: DatasetRequirement, part: DatasetRequirement, source: SelectedSource, axis: str
) -> DatasetRequirement:
    """`read` with the parties `source` binds on the side `axis` names in place of those it has
    there.
    """
    side = role_party(axis)
    if side is None:
        return read
    named = _sitting_on(part.entities, side)
    role = named[0].role if named else axis
    held = [
        Entity(name=entity.label, role=role, dcid=entity.ref)
        for entity in source.entities
        if role_party(entity.role) == side
    ]
    return read.model_copy(
        update={
            "entities": (*(e for e in read.entities if not _sits_on(e, side)), *held),
            "across": tuple(w for w in read.across if across_party(w) != side),
        }
    )


def wholes_as_read(
    requirements_by_id: Mapping[str, EvidenceRequirement], *, summed: Collection[str] = ()
) -> dict[str, EvidenceRequirement]:
    """Each whole as it reads before compile, its side open where `summed` names it."""
    read: dict[str, EvidenceRequirement] = dict(requirements_by_id)
    for requirement_id, requirement in requirements_by_id.items():
        if not isinstance(requirement, DatasetRequirement) or requirement.whole_of is None:
            continue
        part = requirements_by_id.get(requirement.whole_of.part)
        if not isinstance(part, DatasetRequirement) or part.whole_of is not None:
            continue
        read[requirement_id] = whole_on_source(
            requirement, part, None, summed=requirement_id in summed
        )
    return read


def whole_and_part(
    requirements_by_id: Mapping[str, EvidenceRequirement], whole_id: str
) -> tuple[DatasetRequirement, DatasetRequirement] | None:
    whole = requirements_by_id.get(whole_id)
    if not isinstance(whole, DatasetRequirement) or whole.whole_of is None:
        return None
    part = requirements_by_id.get(whole.whole_of.part)
    return (whole, part) if isinstance(part, DatasetRequirement) else None


def whole_sum(
    whole: DatasetRequirement, part: DatasetRequirement, entry: WholeSum
) -> AggregateRequirement:
    """Sums the side `whole` opens, keeping the years, its other sides and its breakdown's codes."""
    read = whole_read(whole, part)
    group_by: tuple[GroupBy, ...] = (GroupBy.PERIOD,)
    if read.entities or read.across:
        group_by = (GroupBy.PERIOD, GroupBy.ENTITY)
    elif read.breakdown is not None:
        group_by = (GroupBy.PERIOD, GroupBy.BREAKDOWN)
    return AggregateRequirement(
        id=entry.sum_id, input_id=whole.id, reduction=Reduction.SUM, group_by=group_by
    )


def whole_sums_made(
    requirements: Sequence[EvidenceRequirement], sums: Iterable[WholeSum]
) -> tuple[WholeSum, ...]:
    by_id = {requirement.id: requirement for requirement in requirements}
    return tuple(entry for entry in sums if whole_and_part(by_id, entry.whole_id) is not None)


def with_whole_sums(
    requirements: Sequence[EvidenceRequirement], sums: Iterable[WholeSum]
) -> list[EvidenceRequirement]:
    """`requirements` with each of `sums` after its whole, and the whole's readers moved to it."""
    by_id = {requirement.id: requirement for requirement in requirements}
    made: dict[str, AggregateRequirement] = {
        entry.whole_id: whole_sum(*pair, entry)
        for entry in sums
        if (pair := whole_and_part(by_id, entry.whole_id)) is not None
    }
    renamed = {whole_id: aggregate.id for whole_id, aggregate in made.items()}
    summed: list[EvidenceRequirement] = []
    for requirement in requirements:
        summed.append(reading(requirement, renamed))
        if requirement.id in made:
            summed.append(made[requirement.id])
    return summed


def without_whole_sums(
    requirements: Sequence[EvidenceRequirement], sums: Iterable[WholeSum]
) -> list[EvidenceRequirement]:
    wholes = sum_origins(sums)
    return [
        reading(requirement, wholes) for requirement in requirements if requirement.id not in wholes
    ]


def _dataset_reach(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> Callable[[str], set[str]]:
    reads: dict[str, Sequence[str]] = {
        input_id: ()
        for requirement in requirements_by_id.values()
        for input_id in inputs_of(requirement)
    }
    reads |= {rid: inputs_of(requirement) for rid, requirement in requirements_by_id.items()}

    def datasets(node: str) -> set[str]:
        return {
            rid
            for rid in reached(node, reads)
            if isinstance(requirements_by_id.get(rid), DatasetRequirement)
        }

    return datasets


def requirements_over(
    whole_id: str, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> set[str]:
    datasets = _dataset_reach(requirements_by_id)
    return {rid for rid in requirements_by_id if datasets(rid) == {whole_id}}


def _whole_read_fault(
    whole: DatasetRequirement,
    part_id: str,
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> str | None:
    datasets = _dataset_reach(requirements_by_id)
    over_whole = requirements_over(whole.id, requirements_by_id)
    readers: dict[str, list[EvidenceRequirement]] = {rid: [] for rid in over_whole}
    for reader in requirements_by_id.values():
        for input_id in inputs_of(reader):
            if input_id in readers:
                readers[input_id].append(reader)
    rule = (
        f"{whole.id!r} states `whole_of`, so it is read only as the denominator of a "
        f"share_of or quotient_of whose numerator is its part {part_id!r}"
    )
    for read_id in sorted(over_whole):
        if not readers[read_id]:
            return (
                f"{rule}, and nothing reads {read_id!r}. For a total of its own, state a "
                "plain total: another dataset requirement without `whole_of`"
            )
        for reader in readers[read_id]:
            if reader.id in over_whole or (
                isinstance(reader, ShareOfRequirement | QuotientRequirement)
                and reader.denominator.input_id == read_id
                and datasets(reader.numerator.input_id) == {part_id}
            ):
                continue
            return (
                f"{rule}, and {reader.id!r} reads {read_id!r} otherwise. For "
                f"{reader.id!r}, state a plain total: another dataset requirement without "
                "`whole_of`, read in its place"
            )
    return None


def rolls(requirement: EvidenceRequirement) -> bool:
    if isinstance(requirement, GrowthRequirement | RankRequirement):
        return requirement.rolling is not None
    if isinstance(requirement, FilterRequirement):
        return any(
            isinstance(predicate, PeriodThreshold) and predicate.rolling is not None
            for predicate in requirement.predicates
        )
    return False


# The comparisons under which a threshold's year is the earliest year kept.
_LOWER_BOUND_OPS = frozenset({"gt", "gte", "eq"})


def rolls_from_its_start(requirement: EvidenceRequirement) -> bool:
    """Whether the earliest year `requirement` reads follows the newest data.

    It can then read a year before its stated period, when the newest year is behind the plan's.
    """
    if isinstance(requirement, GrowthRequirement | RankRequirement):
        return requirement.rolling is not None and requirement.rolling.window_start is not None
    if isinstance(requirement, FilterRequirement):
        return any(
            isinstance(predicate, PeriodThreshold)
            and predicate.rolling is not None
            and predicate.op in _LOWER_BOUND_OPS
            for predicate in requirement.predicates
        )
    return False


def dataset_roots(
    requirements_by_id: Mapping[str, EvidenceRequirement], requirement_id: str
) -> frozenset[str]:
    requirement = requirements_by_id[requirement_id]
    if isinstance(requirement, DatasetRequirement):
        return frozenset({requirement_id})
    return frozenset().union(
        *(dataset_roots(requirements_by_id, input_id) for input_id in inputs_of(requirement))
    )


def reached(node: str, reads: Mapping[str, Iterable[str]]) -> set[str]:
    found: set[str] = set()
    pending = [node]
    while pending:
        current = pending.pop()
        if current not in found:
            found.add(current)
            pending.extend(reads[current])
    return found


def rolling_groups(
    reads: Mapping[str, Iterable[str]], *, rolling: Sequence[str]
) -> list[list[str]]:
    """`rolling` split into the groups that count from one newest year, in order.

    Nodes some node reads together share a group, transitively. A plan and its workflow both group
    by this, so a run resolves by the rule its plan was checked against.
    """
    group_of = {node: {node} for node in rolling}
    for node in reads:
        below = reached(node, reads)
        together = [member for member in rolling if member in below]
        merged = set().union(*(group_of[member] for member in together))
        for member in merged:
            group_of[member] = merged
    return [
        [member for member in rolling if member in group_of[node]]
        for node in rolling
        if node == min(group_of[node], key=rolling.index)
    ]


def rolling_reads(
    requirements_by_id: Mapping[str, EvidenceRequirement], *, joining: str | None = None
) -> tuple[dict[str, tuple[Identifier, ...]], list[str]]:
    reads = {
        requirement_id: inputs_of(requirement)
        for requirement_id, requirement in requirements_by_id.items()
    }
    rolling = [
        requirement_id
        for requirement_id, requirement in requirements_by_id.items()
        if rolls(requirement) or requirement_id == joining
    ]
    return reads, rolling


def passes_observation_years(
    requirements_by_id: Mapping[str, EvidenceRequirement], reader_id: str, dataset_id: str
) -> bool:
    """Whether `reader_id` reads `dataset_id` through steps that keep its years.

    Above a collapse, a rolling start bounds the years the collapse picked, not those the dataset
    has.
    """
    return any(
        dataset_id in dataset_roots(requirements_by_id, input_id)
        and _keeps_observation_years(requirements_by_id, input_id)
        for input_id in inputs_of(requirements_by_id[reader_id])
    )


def _keeps_observation_years(
    requirements_by_id: Mapping[str, EvidenceRequirement], step_id: str
) -> bool:
    step = requirements_by_id[step_id]
    if isinstance(step, DatasetRequirement):
        return True
    if isinstance(step, GrowthRequirement) or licence_for(step) is not None:
        return False
    return all(
        _keeps_observation_years(requirements_by_id, input_id) for input_id in inputs_of(step)
    )


class HistorySplit(NamedTuple):
    """A plan's requirements once a dataset's whole history serves only its rolling-start readers.

    `first_year_unknown` has the requirements the plan has no first year for. `kept_open` has the
    parties each of `sums` keeps open. `party` maps each copy made for readers across parties, or
    for a share, to its origin.
    """

    requirements: tuple[EvidenceRequirement, ...]
    copies: tuple[RollingCopy, ...]
    whole_history: dict[str, int]
    first_years_read: tuple[str, ...]
    first_year_unknown: tuple[str, ...]
    summed: frozenset[str] = frozenset()
    sums: tuple[WholeSum, ...] = ()
    kept_open: Mapping[str, tuple[str, ...]] = {}
    party: Mapping[str, str] = {}

    def origins(self) -> dict[str, str]:
        """Each clone's id mapped to its origin's, through `party` to the origin's origin."""
        rolling = copy_origins(self.copies)
        return rolling | {copy: rolling.get(origin, origin) for copy, origin in self.party.items()}

    def names(self) -> dict[str, str]:
        wholes = sum_origins(self.sums)
        clones = {copy: wholes.get(origin, origin) for copy, origin in self.origins().items()}
        return clones | wholes

    def summing(self) -> frozenset[str]:
        wholes = sum_origins(self.sums)
        return frozenset(wholes) | {
            copy for copy, origin in self.origins().items() if origin in wholes
        }


def copy_origins(copies: Iterable[RollingCopy]) -> dict[str, str]:
    return {copy.copy_id: copy.origin_id for copy in copies}


def origin_of(split: HistorySplit, step_id: str) -> str:
    return split.names().get(step_id, step_id)


def whole_history_split(
    requirements: Sequence[EvidenceRequirement],
    *,
    answering: Collection[str],
    first_years: Iterable[FirstYear],
    copies: Iterable[RollingCopy],
    aliases: Mapping[str, str] = {},
) -> HistorySplit:
    """`requirements` split so a dataset read from its first year serves only its rolling-start
    readers.

    Steps between the two that something else reads, or that answer the plan, are copied with all
    they rest on, so the originals keep their stated years. Splitting the output with its `copies`
    changes nothing.
    """
    years = {entry.requirement_id: entry.year for entry in first_years}
    made = list(copies)
    origins = copy_origins(made)
    split = list(requirements)
    whole: dict[str, int] = {}
    read: list[str] = []
    unknown: list[str] = []
    datasets = [r for r in requirements if isinstance(r, DatasetRequirement) and r.period_end_open]
    for dataset in datasets:
        by_id = {requirement.id: requirement for requirement in split}
        readers = {
            reader.id
            for reader in split
            if rolls_from_its_start(reader)
            and passes_observation_years(by_id, reader.id, dataset.id)
        }
        if not readers:
            continue
        alias = aliases.get(dataset.id, dataset.id)
        origin = origins.get(alias, alias)
        read.append(origin)
        first_year = years.get(origin)
        if first_year is None:
            unknown.append(origin)
            continue
        if first_year >= dataset.period.start:
            continue
        cloned, rerouted = _history_copies(by_id, dataset.id, readers=readers, answering=answering)
        if not cloned:
            whole[dataset.id] = first_year
            continue
        split = _with_copies(split, cloned, rerouted=rerouted)
        made.extend(RollingCopy(copy_id=copy_id, origin_id=step_id) for step_id, copy_id in cloned)
        whole[dict(cloned)[dataset.id]] = first_year
    return HistorySplit(
        requirements=tuple(split),
        copies=tuple(made),
        whole_history=whole,
        first_years_read=tuple(read),
        first_year_unknown=tuple(unknown),
    )


def _history_copies(
    requirements_by_id: Mapping[str, EvidenceRequirement],
    dataset_id: str,
    *,
    readers: Collection[str],
    answering: Collection[str],
) -> tuple[list[tuple[str, str]], set[str]]:
    reads_of: dict[str, list[str]] = {step_id: [] for step_id in requirements_by_id}
    for requirement in requirements_by_id.values():
        for input_id in inputs_of(requirement):
            reads_of[input_id].append(requirement.id)
    between = {
        step_id
        for reader in readers
        for step_id in upstream(reader, requirements_by_id)
        if step_id not in readers and dataset_id in upstream(step_id, requirements_by_id)
    }
    shared = {
        step_id
        for step_id in between
        if step_id in answering
        or any(user not in between and user not in readers for user in reads_of[step_id])
    }
    if not shared:
        return [], set()
    copied = between & set().union(*(upstream(step_id, requirements_by_id) for step_id in shared))
    taken = set(requirements_by_id)
    cloned = [
        (step_id, _copy_id(step_id, taken)) for step_id in requirements_by_id if step_id in copied
    ]
    return cloned, (between - copied) | set(readers)


def _copy_id(origin_id: str, taken: set[str], *, kind: str = "history") -> str:
    stem = origin_id[:52]
    copy_id = next(
        candidate
        for candidate in itertools.chain(
            (f"{stem}_{kind}",), (f"{stem}_{kind}_{n}" for n in itertools.count(2))
        )
        if candidate not in taken
    )
    taken.add(copy_id)
    return copy_id


def _with_copies(
    requirements: Sequence[EvidenceRequirement],
    cloned: Sequence[tuple[str, str]],
    *,
    rerouted: Collection[str],
) -> list[EvidenceRequirement]:
    renamed = dict(cloned)
    split: list[EvidenceRequirement] = []
    for requirement in requirements:
        if requirement.id in rerouted:
            split.append(reading(requirement, renamed))
            continue
        split.append(requirement)
        if requirement.id in renamed:
            copy = reading(requirement, renamed).model_copy(update={"id": renamed[requirement.id]})
            split.append(copy)
    return split


def reading(requirement: EvidenceRequirement, renamed: Mapping[str, str]) -> EvidenceRequirement:
    if isinstance(requirement, DatasetRequirement) or renamed.keys().isdisjoint(
        inputs_of(requirement)
    ):
        return requirement

    def side(read: RequirementSide) -> RequirementSide:
        return read.model_copy(update={"input_id": renamed.get(read.input_id, read.input_id)})

    if isinstance(requirement, ComparisonRequirement):
        update: dict[str, object] = {
            "minuend": side(requirement.minuend),
            "subtrahend": side(requirement.subtrahend),
        }
    elif isinstance(requirement, SumOfRequirement):
        update = {"left": side(requirement.left), "right": side(requirement.right)}
    elif isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        update = {
            "numerator": side(requirement.numerator),
            "denominator": side(requirement.denominator),
        }
    elif isinstance(requirement, JoinRequirement):
        update = {
            "left_id": renamed.get(requirement.left_id, requirement.left_id),
            "right_id": renamed.get(requirement.right_id, requirement.right_id),
        }
    else:
        update = {"input_id": renamed.get(requirement.input_id, requirement.input_id)}
    return requirement.model_copy(update=update)


_TWO_SIDED = (ComparisonRequirement, SumOfRequirement, ShareOfRequirement, QuotientRequirement)


def _reads(requirement: EvidenceRequirement) -> tuple[tuple[str, str, str | None], ...]:
    """Each read `requirement` makes: the field, the requirement read, and the one entity it narrows
    to.
    """
    if isinstance(requirement, DatasetRequirement):
        return ()
    if isinstance(requirement, ComparisonRequirement):
        sides = {"minuend": requirement.minuend, "subtrahend": requirement.subtrahend}
    elif isinstance(requirement, SumOfRequirement):
        sides = {"left": requirement.left, "right": requirement.right}
    elif isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        sides = {"numerator": requirement.numerator, "denominator": requirement.denominator}
    elif isinstance(requirement, JoinRequirement):
        return (("left_id", requirement.left_id, None), ("right_id", requirement.right_id, None))
    else:
        return (("input_id", requirement.input_id, None),)
    return tuple((name, side.input_id, side.entity) for name, side in sides.items())


def across_party_reads(
    requirements: Sequence[EvidenceRequirement],
) -> frozenset[tuple[str, str]]:
    by_id = {requirement.id: requirement for requirement in requirements}
    found: set[tuple[str, str]] = set()
    seen: set[str] = set()
    stack = [
        requirement.id
        for requirement in requirements
        if isinstance(
            requirement,
            RankRequirement | AggregateRequirement | ShareOfRequirement | QuotientRequirement,
        )
    ]
    while stack:
        step_id = stack.pop()
        if step_id in seen or (step := by_id.get(step_id)) is None:
            continue
        seen.add(step_id)
        for name, input_id, entity in _reads(step):
            if entity is not None and isinstance(step, _TWO_SIDED):
                continue
            found.add((step_id, name))
            stack.append(input_id)
    return frozenset(found)


def read_across_parties(requirements: Sequence[EvidenceRequirement]) -> frozenset[str]:
    by_id = {requirement.id: requirement for requirement in requirements}
    return frozenset(
        input_id
        for step_id, name in across_party_reads(requirements)
        for field, input_id, _ in _reads(by_id[step_id])
        if field == name
    )


def named_party_reads(requirements: Sequence[EvidenceRequirement]) -> frozenset[str]:
    return frozenset(
        input_id
        for requirement in requirements
        if isinstance(requirement, _TWO_SIDED)
        for _, input_id, entity in _reads(requirement)
        if entity is not None
    )


def _rerouted(
    requirement: EvidenceRequirement, fields: Collection[str], *, origin: str, copy: str
) -> EvidenceRequirement:
    update: dict[str, object] = {}
    for name, input_id, _ in _reads(requirement):
        if name not in fields or input_id != origin:
            continue
        value = getattr(requirement, name)
        update[name] = (
            value.model_copy(update={"input_id": copy})
            if isinstance(value, RequirementSide)
            else copy
        )
    return requirement.model_copy(update=update) if update else requirement


def party_totals_split(
    requirements: Sequence[EvidenceRequirement], origins: Sequence[str]
) -> tuple[list[EvidenceRequirement], tuple[PartyTotalsCopy, ...]]:
    """`requirements` with each dataset requirement of `origins` copied for its readers across
    parties.

    The copy can then be pinned to a dataset leaving group totals out, while the original keeps the
    row a side naming one entity reads. Splitting the output less its copies gives it again.
    """
    split = list(requirements)
    taken = {requirement.id for requirement in split}
    made: list[PartyTotalsCopy] = []
    for origin in origins:
        by_id = {requirement.id: requirement for requirement in split}
        moved: dict[str, set[str]] = {}
        for step_id, name in across_party_reads(split):
            if any(f == name and i == origin for f, i, _ in _reads(by_id[step_id])):
                moved.setdefault(step_id, set()).add(name)
        copy_id = _copy_id(origin, taken, kind="parties")
        rebuilt: list[EvidenceRequirement] = []
        for requirement in split:
            fields = moved.get(requirement.id, set())
            rebuilt.append(_rerouted(requirement, fields, origin=origin, copy=copy_id))
            if requirement.id == origin:
                rebuilt.append(requirement.model_copy(update={"id": copy_id}))
        split = rebuilt
        made.append(PartyTotalsCopy(copy_id=copy_id, origin_id=origin))
    return split, tuple(made)


def party_totals_unsplit(
    requirements: Sequence[EvidenceRequirement], copies: Iterable[PartyTotalsCopy]
) -> list[EvidenceRequirement]:
    origins = {copy.copy_id: copy.origin_id for copy in copies}
    return [
        reading(requirement, origins)
        for requirement in requirements
        if requirement.id not in origins
    ]


def _under_shares(
    requirements_by_id: Mapping[str, EvidenceRequirement],
    shares: Collection[str],
    answering: Collection[str],
) -> tuple[set[str], set[str]]:
    """The steps under `shares`, and those something else or the answer also rests on."""
    under = {
        step_id
        for share in shares
        for input_id in inputs_of(requirements_by_id[share])
        for step_id in upstream(input_id, requirements_by_id)
    } - set(shares)
    beside = {step_id for step_id in under if step_id in answering} | {
        input_id
        for reader_id, reader in requirements_by_id.items()
        if reader_id not in under and reader_id not in shares
        for input_id in inputs_of(reader)
        if input_id in under
    }
    amounts: set[str] = set()
    pending = list(beside)
    while pending:
        step_id = pending.pop()
        if step_id not in amounts and step_id not in shares:
            amounts.add(step_id)
            pending.extend(inputs_of(requirements_by_id[step_id]))
    return under, amounts & under


def divides_change(requirements_by_id: Mapping[str, EvidenceRequirement], divided: str) -> bool:
    """Whether a side of `divided` is a change over time or is worked out from one."""
    return any(
        isinstance(requirements_by_id[step_id], GrowthRequirement)
        for step_id in upstream(divided, requirements_by_id)
    )


def share_amounts(
    requirements: Sequence[EvidenceRequirement],
    *,
    shares: Collection[str],
    answering: Collection[str],
) -> frozenset[str]:
    by_id = {requirement.id: requirement for requirement in requirements}
    under, amounts = _under_shares(by_id, shares, answering)
    return frozenset(
        step_id for step_id in under - amounts if isinstance(by_id[step_id], DatasetRequirement)
    )


def share_split(
    requirements: Sequence[EvidenceRequirement],
    datasets: Collection[str],
    *,
    shares: Collection[str],
    answering: Collection[str],
) -> tuple[list[EvidenceRequirement], tuple[ShareCopy, ...]]:
    """`requirements` with each dataset requirement a share and something else read copied.

    So a share can be read in current prices while the amounts beside it keep theirs. A whole the
    share divides by becomes the whole of the part's copy.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    under, amounts = _under_shares(by_id, shares, answering)
    copied = {
        step_id
        for step_id in amounts
        if not upstream(step_id, by_id).isdisjoint(set(datasets) & amounts)
    }
    if not copied:
        return list(requirements), ()
    taken = set(by_id)
    cloned = [
        (step_id, _copy_id(step_id, taken, kind="share")) for step_id in by_id if step_id in copied
    ]
    for_shares = (under - amounts) | set(shares)
    copies = {copy for _, copy in cloned}
    split = [
        whole_reading(requirement, dict(cloned))
        if requirement.id in for_shares or requirement.id in copies
        else requirement
        for requirement in _with_copies(requirements, cloned, rerouted=for_shares)
    ]
    return split, tuple(ShareCopy(copy_id=copy, origin_id=origin) for origin, copy in cloned)


def whole_reading(
    requirement: EvidenceRequirement, renamed: Mapping[str, str]
) -> EvidenceRequirement:
    if (
        not isinstance(requirement, DatasetRequirement)
        or requirement.whole_of is None
        or requirement.whole_of.part not in renamed
    ):
        return requirement
    part = renamed[requirement.whole_of.part]
    return requirement.model_copy(
        update={"whole_of": requirement.whole_of.model_copy(update={"part": part})}
    )


def share_unsplit(
    requirements: Sequence[EvidenceRequirement], copies: Iterable[ShareCopy]
) -> list[EvidenceRequirement]:
    origins = {copy.copy_id: copy.origin_id for copy in copies}
    return [
        whole_reading(reading(requirement, origins), origins)
        for requirement in requirements
        if requirement.id not in origins
    ]


def check_rolling_reads_open_periods(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> None:
    """Reject a period that follows the newest data over a dataset retrieved with a closed end.

    Such a dataset never has a later year, so the period would stop moving.
    """
    fixed_end = {
        requirement.id
        for requirement in requirements_by_id.values()
        if isinstance(requirement, DatasetRequirement) and not requirement.period_end_open
    }
    closed: set[str] = set()
    readers: list[str] = []
    for requirement in requirements_by_id.values():
        if not rolls(requirement):
            continue
        unopened = dataset_roots(requirements_by_id, requirement.id) & fixed_end
        if unopened:
            closed |= unopened
            readers.append(requirement.id)
    if closed:
        raise RollingPlanError(
            RollingIssue.NEEDS_OPEN_PERIOD,
            f"{sorted(readers)!r} state a period that follows the newest data, over "
            f"{sorted(closed)!r}, retrieved with a fixed end year; state `period_end_open` "
            "on those dataset requirements, or drop `rolling` for fixed years",
            requirement_ids=sorted(closed),
            fault=OpenPeriodFault.DATASET_CLOSED,
        )


def rolling_years(requirement: EvidenceRequirement) -> list[tuple[int, RelativePeriod]]:
    if isinstance(requirement, GrowthRequirement | RankRequirement):
        rolling = requirement.rolling
        if rolling is None:
            return []
        bounds = (
            (requirement.window_start, rolling.window_start),
            (requirement.window_end, rolling.window_end),
        )
        return [
            (year, period) for year, period in bounds if year is not None and period is not None
        ]
    if isinstance(requirement, FilterRequirement):
        return [
            (predicate.year, predicate.rolling)
            for predicate in requirement.predicates
            if isinstance(predicate, PeriodThreshold) and predicate.rolling is not None
        ]
    return []


def check_rolling_years_agree(requirements_by_id: Mapping[str, EvidenceRequirement]) -> None:
    """Reject rolling years that imply different newest years in one group, or one the data lacks.

    An earlier newest year than the data's is allowed, since translation restates a group from the
    newest year at least half its series have.
    """
    reads, rolling = rolling_reads(requirements_by_id)
    for members in rolling_groups(reads, rolling=rolling):
        implied = {
            member: sorted(
                {
                    period.latest_implied_by(year)
                    for year, period in rolling_years(requirements_by_id[member])
                }
            )
            for member in members
        }
        newest = {year for years in implied.values() for year in years}
        if len(newest) > 1:
            stated = "; ".join(f"{member!r} {years!r}" for member, years in implied.items())
            raise RollingPlanError(
                RollingIssue.YEARS_DISAGREE,
                f"{members!r} count from one newest year, and their rolling years, less their "
                f"offsets, give different ones ({stated}); state each rolling year as the "
                "newest year the data holds today moved by its offset",
                requirement_ids=members,
            )
        held = min(
            root.period.end
            for member in members
            for root_id in dataset_roots(requirements_by_id, member)
            if isinstance(root := requirements_by_id[root_id], DatasetRequirement)
        )
        if any(year > held for year in newest):
            raise RollingPlanError(
                RollingIssue.YEARS_DISAGREE,
                f"{members!r} state rolling years, less their offsets, as newest year {min(newest)}, "
                f"after {held}, the last year the datasets they read hold; state each rolling "
                "year as the newest year the data holds today moved by its offset",
                requirement_ids=members,
            )


def check_exclusions_fixed(requirements_by_id: Mapping[str, EvidenceRequirement]) -> None:
    """Reject a filter's `ne` that follows the newest data, or that reads years newer data moves.

    The year a fixed `ne` removes can become the newest year, or one a rolling bound names, which
    then has no row.
    """
    open_ends = {
        requirement.id
        for requirement in requirements_by_id.values()
        if isinstance(requirement, DatasetRequirement) and requirement.period_end_open
    }
    refused = sorted(
        requirement.id
        for requirement in requirements_by_id.values()
        if isinstance(requirement, FilterRequirement)
        and any(
            isinstance(predicate, PeriodThreshold)
            and predicate.op == "ne"
            and (
                predicate.rolling is not None
                or not open_ends.isdisjoint(dataset_roots(requirements_by_id, requirement.id))
            )
            for predicate in requirement.predicates
        )
    )
    if refused:
        raise RollingPlanError(
            RollingIssue.EXCLUSION_ROLLS,
            f"{refused!r} remove a year with `ne` that follows the newest data, or from a "
            "dataset retrieved with `period_end_open`, so newer data can make the removed year "
            "the one a step reads; state `ne` on a fixed "
            "year over datasets retrieved without `period_end_open`, and to leave out the "
            "newest year keep the years up to the one before it with op `lte` and `rolling` "
            "at offset -1",
            requirement_ids=refused,
        )


def growth_shape(requirement: GrowthRequirement, input_shape: FrameShape) -> FrameShape:
    window = Period(start=requirement.window_start, end=requirement.window_end)
    reason = shape_rejects(ShapeVerb.GROWTH, input_shape, change=requirement.change, window=window)
    if reason is not None:
        raise RequirementRefusedError(
            f"{requirement.id!r}: {reason}", requirement_ids=[requirement.id]
        )
    outside = window_outside(input_shape, window)
    if outside is not None:
        raise RequirementRefusedError(
            f"{requirement.id!r}'s {outside}", requirement_ids=[requirement.id]
        )
    leaves = growth_endpoint_leaves(input_shape, window, requirement.rolling)
    if leaves is not None:
        raise RollingPlanError(
            RollingIssue.YEARS_RUN_OUT,
            f"{requirement.id!r}: {leaves}",
            requirement_ids=[requirement.id],
        )
    return grown(
        input_shape,
        change=requirement.change,
        window=window,
        rolling=requirement.rolling,
        step_id=requirement.id,
    )


def _selected_role(roles: Sequence[RoleDimension], axis: str | None) -> RoleDimension:
    """Call it only once `shapes.rejects` has confirmed that `axis`, or the lone role, resolves."""
    selected = roles[0] if axis is None else role_named(roles, axis)
    assert selected is not None
    return selected


def rank_shape(requirement: RankRequirement, input_shape: FrameShape) -> FrameShape:
    window = (
        Period(start=requirement.window_start, end=requirement.window_end)
        if requirement.window_start is not None and requirement.window_end is not None
        else None
    )
    reason = shape_rejects(
        ShapeVerb.RANK,
        input_shape,
        axis=requirement.axis,
        among=requirement.among,
        window=window,
        per_period=requirement.per_period,
        reduction=requirement.reduction,
        rolling=requirement.rolling,
    )
    if reason is not None:
        raise RequirementRefusedError(
            f"{requirement.id!r}: {reason}", requirement_ids=[requirement.id]
        )
    axis_role = _selected_role(input_shape.roles, requirement.axis)
    if requirement.among is None:
        raise RequirementRefusedError(
            f"{requirement.id!r} states no `among`, and axis {axis_role.role!r} admits only "
            f"among={admitted_among(axis_role).value!r}; state it",
            requirement_ids=[requirement.id],
        )
    if requirement.among is RankAmong.NAMED and not axis_role.narrowed:
        raise RequirementRefusedError(
            f"{requirement.id!r} states among='named', but axis {axis_role.role!r} carries no "
            "narrowing filter; a named rank needs a visible FilterRequirement with an EntityIn "
            "on that role, or state among='population' instead",
            requirement_ids=[requirement.id],
        )
    reduction_reason = _rank_reduction_reason(requirement, input_shape)
    if reduction_reason is not None:
        raise RequirementRefusedError(reduction_reason, requirement_ids=[requirement.id])
    return ranked(
        input_shape,
        axis=requirement.axis,
        window=window,
        per_period=requirement.per_period,
        limit=requirement.limit,
        rolling=requirement.rolling,
        step_id=requirement.id,
    )


def admitted_among(axis_role: RoleDimension) -> RankAmong:
    """A filter that narrowed the axis to named entities leaves only them to rank."""
    return RankAmong.NAMED if axis_role.narrowed else RankAmong.POPULATION


def _other_roles_single(requirement: RankRequirement, input_shape: FrameShape) -> bool:
    axis_role = (
        None if requirement.axis is None else role_named(input_shape.roles, requirement.axis)
    )
    return axis_role is not None and all(
        role.single for role in input_shape.roles if role is not axis_role
    )


def _rank_reduction_reason(requirement: RankRequirement, input_shape: FrameShape) -> str | None:
    """Why `requirement` needs a reduction it does not state, or `None` when it has enough.

    A rank orders entities by one value each, so several rows per entity need one. One year today is
    two once newer data arrives when only the window's end follows it, or nothing fixes the last
    year.
    """
    if requirement.reduction is not None:
        return None
    if len(input_shape.roles) > 1 and not _other_roles_single(requirement, input_shape):
        return (
            f"{requirement.id!r} ranks by axis {requirement.axis!r} over an input carrying more "
            "than one role, which needs a reduction to collapse the other role's rows to one "
            "value per axis entity"
        )
    if requirement.per_period or input_shape.one_row_per_entity:
        return None
    held = _years_read(requirement, input_shape)
    if held is None or not held.several:
        return None
    if not held.follows_newest:
        return (
            f"{requirement.id!r} ranks entities over {held.phrase()} with no reduction, so no "
            "entity has a single value to rank on; to rank one year set window_start and "
            "window_end to that year, or, only for an ask marked (across years), state a "
            "reduction to combine the years"
        )
    return (
        f"{requirement.id!r} ranks entities over {held.phrase()} with no reduction, so no "
        "entity keeps a single value to rank on; to rank one year state window_start and "
        "window_end on that year, with `rolling` unset for a fixed year or naming both at "
        "one offset for a year that follows the newest data, or, only for an ask marked "
        "(across years), state a reduction to combine the years"
    )


def requirements_behind(
    shape: FrameShape, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> list[DatasetRequirement]:
    ids = list(dict.fromkeys(role.requirement_id for role in shape.roles))
    if not ids and len(shape.roots) == 1:
        ids = list(shape.roots)
    return [
        requirement
        for requirement_id in ids
        if isinstance(requirement := requirements_by_id[requirement_id], DatasetRequirement)
    ]


def _check_side_entity_is_named(
    requirement_id: str,
    field: str,
    side: RequirementSide,
    side_shape: FrameShape,
    requirements_by_id: dict[str, EvidenceRequirement],
    *,
    keyed: Sequence[str] = (),
    one_figure: bool = False,
    keyable: bool = False,
) -> None:
    """Reject `side` narrowed to an entity its requirements do not name, or read whole over an open
    party.

    `one_figure` is whether the reader takes one figure from each side, and `keyable` whether `axis`
    would key `side`.
    """
    if side.entity is None:
        role = open_on_whole_side(side_shape.roles, keyed=keyed)
        if role is not None:
            assert role.role is not None, "an open dimension is one `across` word"
            raise SideReadWholeError(
                f"{requirement_id!r} reads its {field} ({side.input_id!r}) whole, "
                f"{open_whole_side_reason(role, one_figure=one_figure, keyable=keyable)}",
                requirement_ids=[requirement_id],
                party=role.role,
                dataset_id=role.requirement_id,
            )
        return
    names: set[str] = set()
    for role in side_shape.roles:
        dataset = requirements_by_id[role.requirement_id]
        assert isinstance(dataset, DatasetRequirement)
        names.update(entity.name for entity in dataset.entities)
    if not names:
        raise RequirementRefusedError(
            f"{requirement_id!r} narrows its {field} ({side.input_id!r}) to entity "
            f"{side.entity!r}, but that input carries no entity: it is a total, so the side "
            "names none",
            requirement_ids=[requirement_id],
        )
    if side.entity not in names:
        raise RequirementRefusedError(
            f"{requirement_id!r} narrows its {field} ({side.input_id!r}) to entity "
            f"{side.entity!r}, which is not one of {listed_first(sorted(names))}",
            requirement_ids=[requirement_id],
        )


def _pools_one_member(
    requirement: ShareOfRequirement,
    shape: FrameShape,
    requirements_by_id: dict[str, EvidenceRequirement],
) -> str | None:
    """Why a share pooling its axis divides one member by itself, 100% every period, if it does."""
    reasons = [
        _holds_one_member(requirement, axis, shape, requirements_by_id)
        for axis in key_phrases(requirement.axis)
    ]
    held = [reason for reason in reasons if reason is not None]
    if len(held) < len(reasons):
        return None
    return (
        f"{requirement.id!r} reads one side as both numerator and denominator, and that side "
        f"{' and '.join(held)}, so the share divides the member by itself; for a named member's "
        "share, divide that member's series by every member's total per period"
    )


def _holds_one_member(
    requirement: ShareOfRequirement,
    axis: str,
    shape: FrameShape,
    requirements_by_id: dict[str, EvidenceRequirement],
) -> str | None:
    role = role_named(shape.roles, axis)
    if role is None or role.open:
        return None
    dataset = requirements_by_id[role.requirement_id]
    assert isinstance(dataset, DatasetRequirement)
    members = [entity.name for entity in dataset.entities if entity.role == role.role]
    if requirement.numerator.entity in members:
        return f"narrows to {requirement.numerator.entity!r} on {axis!r}"
    if not members and not role.single:
        return None
    return f"names {members!r} alone on {axis!r}" if len(members) < 2 else None


def share_of_shape(
    requirement: ShareOfRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
) -> FrameShape:
    numerator_shape = shapes_by_id[requirement.numerator.input_id]
    denominator_shape = shapes_by_id[requirement.denominator.input_id]
    one_figure = requirement.axis is None
    # A per-axis denominator, or one pooling its axis, reads the members its numerator keeps apart.
    keys_denominator = (
        requirement.denominator_scope is DenominatorScope.PER_AXIS or requirement.pools_its_own_axis
    )
    _check_side_entity_is_named(
        requirement.id,
        "numerator",
        requirement.numerator,
        numerator_shape,
        requirements_by_id,
        keyed=key_phrases(requirement.axis),
        one_figure=one_figure,
        keyable=one_figure,
    )
    _check_side_entity_is_named(
        requirement.id,
        "denominator",
        requirement.denominator,
        denominator_shape,
        requirements_by_id,
        keyed=key_phrases(requirement.denominator_axis or requirement.axis)
        if keys_denominator
        else (),
        one_figure=one_figure,
    )
    if requirement.pools_its_own_axis:
        reason = _pools_one_member(requirement, numerator_shape, requirements_by_id)
        if reason is not None:
            raise RequirementRefusedError(reason, requirement_ids=[requirement.id])
    # Checked with no axis: only the numerator's call states the real one, with the denominator as
    # `other`.
    reason = shape_rejects(
        ShapeVerb.SHARE_OF,
        denominator_shape,
        axis=None,
        entity=requirement.denominator.entity,
    )
    if reason is not None:
        raise RequirementRefusedError(
            f"{requirement.id!r}: {reason}", requirement_ids=[requirement.id]
        )
    reason = shape_rejects(
        ShapeVerb.SHARE_OF,
        numerator_shape,
        axis=requirement.axis,
        denominator_axis=requirement.denominator_axis,
        scope=requirement.denominator_scope,
        other=denominator_shape,
        entity=requirement.numerator.entity,
    )
    if reason is not None:
        raise _ratio_refused(requirement.id, reason)
    return shared(
        numerator_shape,
        denominator_shape,
        axis=requirement.axis,
        scope=requirement.denominator_scope,
    )


def quotient_of_shape(
    requirement: QuotientRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
) -> FrameShape:
    numerator_shape = shapes_by_id[requirement.numerator.input_id]
    denominator_shape = shapes_by_id[requirement.denominator.input_id]
    one_figure = requirement.axis is None
    _check_side_entity_is_named(
        requirement.id,
        "numerator",
        requirement.numerator,
        numerator_shape,
        requirements_by_id,
        keyed=key_phrases(requirement.axis),
        one_figure=one_figure,
        keyable=one_figure,
    )
    _check_side_entity_is_named(
        requirement.id,
        "denominator",
        requirement.denominator,
        denominator_shape,
        requirements_by_id,
        keyed=key_phrases(requirement.denominator_axis),
        one_figure=one_figure,
    )
    # As for a share_of, only the numerator's call states the axes.
    reason = shape_rejects(ShapeVerb.QUOTIENT_OF, denominator_shape)
    if reason is not None:
        raise RequirementRefusedError(
            f"{requirement.id!r}: {reason}", requirement_ids=[requirement.id]
        )
    reason = shape_rejects(
        ShapeVerb.QUOTIENT_OF,
        numerator_shape,
        axis=requirement.axis,
        denominator_axis=requirement.denominator_axis,
        other=denominator_shape,
    )
    if reason is not None:
        raise _ratio_refused(requirement.id, reason)
    return quotiented(
        numerator_shape,
        denominator_shape,
        axis=requirement.axis,
        denominator_axis=requirement.denominator_axis,
    )


def comparison_shape(
    requirement: ComparisonRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
) -> FrameShape:
    minuend_shape = shapes_by_id[requirement.minuend.input_id]
    subtrahend_shape = shapes_by_id[requirement.subtrahend.input_id]
    _check_side_entity_is_named(
        requirement.id, "minuend", requirement.minuend, minuend_shape, requirements_by_id
    )
    _check_side_entity_is_named(
        requirement.id, "subtrahend", requirement.subtrahend, subtrahend_shape, requirements_by_id
    )
    for shape, other in ((minuend_shape, subtrahend_shape), (subtrahend_shape, minuend_shape)):
        reason = shape_rejects(ShapeVerb.COMPARE, shape, other=other)
        if reason is not None:
            raise RequirementRefusedError(
                f"{requirement.id!r}: {reason}", requirement_ids=[requirement.id]
            )
    return compared(minuend_shape, subtrahend_shape)


def sum_of_shape(
    requirement: SumOfRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
) -> FrameShape:
    left_shape = shapes_by_id[requirement.left.input_id]
    right_shape = shapes_by_id[requirement.right.input_id]
    _check_side_entity_is_named(
        requirement.id, "left", requirement.left, left_shape, requirements_by_id
    )
    _check_side_entity_is_named(
        requirement.id, "right", requirement.right, right_shape, requirements_by_id
    )
    for shape, other in ((left_shape, right_shape), (right_shape, left_shape)):
        reason = shape_rejects(ShapeVerb.SUM_OF, shape, other=other)
        if reason is not None:
            raise RequirementRefusedError(
                f"{requirement.id!r}: {reason}", requirement_ids=[requirement.id]
            )
    return summed_sides(left_shape, right_shape)


# An empty `group_by` is a value: one figure over every row. Other empty tuples state nothing.
_EMPTY_STATED = frozenset({"group_by"})


_NESTED_FIXES = {"prices": ("unit", "prices")}


def held(requirement: EvidenceRequirement, field: str) -> Any:
    if field not in _NESTED_FIXES:
        return getattr(requirement, field)
    outer, inner = _NESTED_FIXES[field]
    value = getattr(requirement, outer)
    return getattr(value, inner) if value is not None else None


def declares(requirement: EvidenceRequirement, field: str) -> bool:
    return _NESTED_FIXES.get(field, (field,))[0] in type(requirement).model_fields


def stated(requirement: EvidenceRequirement, field: str) -> Any:
    value = held(requirement, field)
    return None if value == () and field not in _EMPTY_STATED else value


def same(first: Any, second: Any) -> bool:
    if isinstance(first, tuple) and isinstance(second, tuple):
        return set(first) == set(second)
    return first == second


# Code writes `source_spec_id` on the decisions a pin states, and a draft cannot name it.
UNCHECKED_FIXES = frozenset({"source_spec_id"})


def stated_newest(requirement: EvidenceRequirement) -> int:
    """Call it only on a requirement of a validated plan."""
    (year,) = {period.latest_implied_by(year) for year, period in rolling_years(requirement)}
    return year


class ResultScopeGap(NamedTuple):
    """A result given per member of a party nobody named, with no decision saying it should be.

    `listed_at` is the aggregate whose `by` lists that party for an ask that totals across it.
    """

    output_id: str
    ask: int | None
    role: str
    dataset_id: str
    listed_at: str | None = None


class PeriodReductionGap(NamedTuple):
    """A step that turns several years into one figure for a result no ask across years asks for.

    `asked_across` says another result computed from the step answers such an ask. `together_with`
    names the steps whose one-year changes have to be made with this one.
    """

    step_id: str
    output_id: str
    asks: tuple[int, ...]
    held: YearsHeld
    asked_across: bool
    together_with: tuple[str, ...] = ()


def one_year_followed(
    requirements: Sequence[EvidenceRequirement], step_id: str, read: OneYearRead
) -> list[EvidenceRequirement]:
    """`requirements` once `step_id` reads one year, the change a `period_reduction_unstated`
    refusal offers.
    """
    rolling = None if read.offset is None else RelativePeriod(offset=read.offset)
    (index,) = [i for i, step in enumerate(requirements) if step.id == step_id]
    step = requirements[index]
    followed = list(requirements)
    if isinstance(step, RankRequirement):
        window = (
            None if rolling is None else RollingWindow(window_start=rolling, window_end=rolling)
        )
        followed[index] = step.model_copy(
            update={"window_start": read.year, "window_end": read.year, "rolling": window}
        )
        return followed
    assert isinstance(step, AggregateRequirement), step
    taken = {requirement.id for requirement in requirements}
    filter_id = next(
        candidate
        for candidate in itertools.chain(
            ("one_year",), (f"one_year_{n}" for n in itertools.count(2))
        )
        if candidate not in taken
    )
    one_year = FilterRequirement(
        id=filter_id,
        input_id=step.input_id,
        predicates=(PeriodThreshold(op="eq", year=read.year, rolling=rolling),),
    )
    followed[index : index + 1] = [one_year, step.model_copy(update={"input_id": filter_id})]
    return followed


def keeps_licence(step: EvidenceRequirement | None, licence: PeriodLicence) -> bool:
    """Whether `step` keeps `licence`. A `rank` stating no `reduction` reads one year, so it keeps
    it.
    """
    if step is None or step.kind != licence.step_kind:
        return False
    if isinstance(step, RankRequirement) and step.reduction is None:
        return not step.per_period
    return licence_for(step) == licence


def licence_for(step: EvidenceRequirement | None) -> PeriodLicence | None:
    if isinstance(step, AggregateRequirement):
        if GroupBy.PERIOD in step.group_by:
            return None
    elif isinstance(step, RankRequirement):
        if step.reduction is None or step.per_period:
            return None
    else:
        return None
    return PeriodLicence(step_id=step.id, step_kind=step.kind, reduction=step.reduction)


class OneYearRead(NamedTuple):
    """The one year a step can read in place of the years it has.

    `offset` is where a bound following the newest data keeps it, `None` for a fixed year.
    """

    year: int
    offset: int | None


class YearsHeld(NamedTuple):
    """The years a step reads per entity.

    `until` is the last year a fixed bound lets newer data reach. `one_year` is a year the step can
    read alone and keep as newer data arrives.
    """

    years: Period
    follows_newest: bool
    until: int | None
    one_year: OneYearRead | None
    dataset_id: str

    @property
    def several(self) -> bool:
        return self.years.end > self.years.start or self.follows_newest

    def phrase(self) -> str:
        start, end = self.years.start, self.years.end
        stops = "" if self.until is None else f", as far as {self.until},"
        if self.follows_newest:
            return f"the years from {start} to the newest{stops}"
        return f"{start}-{end}"


def years_reduced(
    requirement: EvidenceRequirement, shapes_by_id: Mapping[str, FrameShape]
) -> YearsHeld | None:
    if licence_for(requirement) is None:
        return None
    assert isinstance(requirement, AggregateRequirement | RankRequirement)
    held = _years_held(requirement, shapes_by_id[requirement.input_id])
    return held if held is not None and held.several else None


def _years_held(
    requirement: AggregateRequirement | RankRequirement, input_shape: FrameShape
) -> YearsHeld | None:
    if input_shape.time is not TimeLabel.OBSERVATION:
        return None
    return _years_read(requirement, input_shape)


def _years_read(
    requirement: AggregateRequirement | RankRequirement, input_shape: FrameShape
) -> YearsHeld | None:
    """The years of `input_shape` `requirement` reads, `None` when no dataset requirement bounds
    them.

    A first year on the anchor with an end open to the data keeps every later year, so it is not one
    year.
    """
    window: Period | None = None
    if (
        isinstance(requirement, RankRequirement)
        and requirement.window_start is not None
        and requirement.window_end is not None
    ):
        window = Period(start=requirement.window_start, end=requirement.window_end)
    rolling = requirement.rolling if isinstance(requirement, RankRequirement) else None
    years, drift = windowed(input_shape, window, rolling)
    if years is None:
        return None
    return YearsHeld(
        years=years,
        follows_newest=drift.widens,
        until=drift.until if drift.widens else None,
        one_year=_one_year_read(years, drift),
        dataset_id=input_shape.roots[0],
    )


def _one_year_read(years: Period, drift: PeriodDrift) -> OneYearRead:
    """The last year held today, as a year the step keeps having when newer data arrives.

    It follows the anchor where the end is open, and is fixed where a bound caps it, since a year on
    the anchor would run out.
    """
    if not anchor_year_stays(drift):
        return OneYearRead(year=years.end, offset=None)
    if drift.end is EndDrift.DATA:
        return OneYearRead(year=years.end, offset=0)
    return OneYearRead(year=years.end, offset=drift.end_offset)


def upstream(
    requirement_id: str, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> set[str]:
    seen: set[str] = set()
    pending = [requirement_id]
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(inputs_of(requirements_by_id[current]))
    return seen


def operand_roles(
    requirement: EvidenceRequirement, shapes_by_id: Mapping[str, FrameShape]
) -> set[tuple[str | None, str]]:
    """The role dimensions `requirement` operates over by name, with the dataset requirement of
    each.

    A predicate naming no role counts only over an input with one dimension, since its names may be
    in any of several.
    """
    selected: list[RoleDimension] = []
    if isinstance(requirement, RankRequirement):
        selected.append(_selected_role(shapes_by_id[requirement.input_id].roles, requirement.axis))
    elif isinstance(requirement, AggregateRequirement):
        if requirement.by is not None:
            selected.extend(roles_named(shapes_by_id[requirement.input_id].roles, requirement.by))
    elif isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        roles = shapes_by_id[requirement.numerator.input_id].roles
        for axis in key_phrases(requirement.axis):
            selected.extend(roles_named(roles, axis))
    elif isinstance(requirement, FilterRequirement):
        roles = shapes_by_id[requirement.input_id].roles
        for predicate in requirement.predicates:
            if isinstance(predicate, EntityIn | MemberIn):
                if predicate.role is not None:
                    selected.extend(roles_named(roles, predicate.role))
                elif len(roles) == 1:
                    selected.extend(roles)
            elif isinstance(predicate, PlaceLevel):
                if predicate.role is not None:
                    selected.extend(roles_named(roles, predicate.role))
                else:
                    selected.extend(role for role in roles if role.place)
    return {(role.role, role.requirement_id) for role in selected}


def reject_repeats(names: Iterable[str], *, what: str) -> None:
    repeated = sorted(name for name, n in Counter(names).items() if n > 1)
    if repeated:
        raise ValueError(f"every {what} must be unique; repeated: {repeated!r}")


def open_window(start_year: int) -> dict[str, object]:
    return {"kind": "range", "start_year": start_year}


class AlignedInput(StrictModel):
    """A dataset requirement admission pinned to the compiled pin `spec_id` in place of the pin it states.

    `harness.agents.planner.submit.alignment.derivations.aligned_bases` derives it on every
    proposal, from the requirement as the planner states it and the pins compiled so far,
    as `key` names the compile (`AlignedPin.key`). The recorded plan pins
    `spec_id`. `stated_pin` and the source fields are the requirement's as
    stated, which the pin to `spec_id` cleared (`repinned`), so the
    requirement reads as stated again (`unaligned_requirement`).
    """

    requirement_id: str
    spec_id: SpecId
    origin: str
    option_ids: tuple[str, ...] = ()
    whole_axis: str | None = None
    stated_pin: SpecId | None
    source: str | None = None
    source_ref: str | None = None
    source_exclude: bool = False
    source_code: str | None = None

    @property
    def key(self) -> tuple[str, tuple[str, ...], str | None]:
        return self.origin, self.option_ids, self.whole_axis


def aligned_entry(
    requirement: EvidenceRequirement, held: Mapping[str, AlignedInput]
) -> AlignedInput | None:
    """The record whose compiled pin `requirement` has, `None` where its pin is the planner's."""
    entry = held.get(requirement.id)
    if (
        entry is None
        or not isinstance(requirement, DatasetRequirement)
        or requirement.source_spec_id != entry.spec_id
        or (entry.whole_axis is not None and requirement.whole_of is None)
    ):
        return None
    return entry


def unaligned_requirement(
    requirement: EvidenceRequirement, held: Mapping[str, AlignedInput]
) -> EvidenceRequirement:
    """`requirement` with its stated pin and source fields back where `held` pins it to a compiled
    pin.
    """
    entry = aligned_entry(requirement, held)
    if entry is None:
        return requirement
    return requirement.model_copy(
        update={
            "source_spec_id": entry.stated_pin,
            "source": entry.source,
            "source_ref": entry.source_ref,
            "source_exclude": entry.source_exclude,
            "source_code": entry.source_code,
        }
    )


def requirement_roots(requirements: Sequence[EvidenceRequirement]) -> list[EvidenceRequirement]:
    read = {input_id for requirement in requirements for input_id in inputs_of(requirement)}
    return [requirement for requirement in requirements if requirement.id not in read]


def members_named(step: EvidenceRequirement) -> tuple[LeftOut, ...]:
    if isinstance(step, AggregateRequirement):
        return step.without
    if isinstance(step, FilterRequirement):
        kept = [one for one in step.predicates if isinstance(one, MemberIn)]
        return tuple(member for one in kept for member in one.members)
    return ()


def _members_left_out(step: EvidenceRequirement) -> tuple[LeftOut, ...]:
    return step.without if isinstance(step, AggregateRequirement) else ()


def left_out_beneath(
    requirements: Iterable[EvidenceRequirement],
) -> dict[Identifier, tuple[LeftOut, ...]]:
    return _beneath(requirements, _members_left_out)


def members_beneath(
    requirements: Iterable[EvidenceRequirement],
) -> dict[Identifier, tuple[LeftOut, ...]]:
    return _beneath(requirements, members_named)


def _beneath(
    requirements: Iterable[EvidenceRequirement],
    names: Callable[[EvidenceRequirement], tuple[LeftOut, ...]],
) -> dict[Identifier, tuple[LeftOut, ...]]:
    by_id = {requirement.id: requirement for requirement in requirements}
    found: dict[Identifier, dict[LeftOut, None]] = {}
    for step in by_id.values():
        if not (named := names(step)):
            continue
        pending, seen = list(inputs_of(step)), set[str]()
        while pending:
            input_id = pending.pop()
            if input_id in seen or (read := by_id.get(input_id)) is None:
                continue
            seen.add(input_id)
            if isinstance(read, DatasetRequirement):
                found.setdefault(input_id, {}).update(dict.fromkeys(named))
            else:
                pending.extend(inputs_of(read))
    return {requirement_id: tuple(names) for requirement_id, names in found.items()}


def requirement_digest(requirement: EvidenceRequirement, *, code_written: Collection[str]) -> str:
    """The `content_digest` of `requirement` less its citations of decisions admission derives
    itself.
    """
    content = requirement.model_dump(mode="json")
    content["decision_ids"] = [
        slot for slot in requirement.decision_ids if slot not in code_written
    ]
    return canonical_digest(content)


def requirement_readings(requirements: Sequence[EvidenceRequirement]) -> dict[str, str]:
    """The digest of what each of `requirements` reads, by id. They must not read in a cycle.

    Each input stands for its reading, and `id` and `decision_ids` are left out, so renaming a
    requirement moves no digest.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    digests: dict[str, str] = {}

    def digest(requirement: EvidenceRequirement) -> str:
        if requirement.id not in digests:
            read = reading(
                requirement,
                {
                    input_id: digest(by_id[input_id])
                    for input_id in inputs_of(requirement)
                    if input_id in by_id
                },
            )
            digests[requirement.id] = canonical_digest(
                read.model_dump(mode="json", exclude={"id", "decision_ids"})
            )
        return digests[requirement.id]

    return {requirement.id: digest(requirement) for requirement in requirements}
