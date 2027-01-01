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

# The most decisions one plan may state. A plan is something a person approves
# from a card, and a decision is only recorded where the planner genuinely
# weighed alternatives; the largest plan any fixture in this repository builds
# states three, and `harness.pipeline.translation.discovery.discover_source`'s own budget comment records typical
# plans as carrying one to three requirements. The cap leaves that headroom by
# an order of magnitude and still bounds what a single model call can draft.
MAX_PLAN_DECISIONS = 24

# The most evidence requirements one plan may state. A plan that spends
# `harness.pipeline.translation.discovery.discover_source.DISCOVERY_CALL_BUDGET` (8, one search per dataset
# requirement) carries about eight dataset requirements and about as many
# calculations over them; the realistic upper end the planner brief is sized
# from is nine requirements in total. Sixteen dataset requirements with their
# calculations is roughly twice the budget, so a plan at the cap is refused
# for its size rather than for a discovery budget it can never spend.
MAX_PLAN_REQUIREMENTS = 24

# The most asks one brief may list, and the longest each may run. An ask is a
# short line naming one output the user asked for, such as a chart or a
# figure.
MAX_PLAN_ASKS = 6
MAX_MEASURE_CHARS = 200
# The most characters `search` takes for one source's wording, so a plan never
# holds a source `search` would refuse.
MAX_SOURCE_CHARS = 120
# The most characters `search` takes for a publisher's series code.
MAX_SOURCE_CODE_CHARS = 64
MAX_PREDICATES = 8
MAX_GROUP_BY = 2


# One word of a requirement's `across`, a party as the party word alone. A
# requirement states each party once, so it holds at most one word per
# `harness.plan.terms.parties.Party`.
AcrossWord = Annotated[str, Field(min_length=1, max_length=MAX_ENTITY_ROLE_CHARS)]
MAX_ACROSS_WORDS = len(get_args(Party))


# `role` is one of `PARTY_ROLES` in what a model writes: `propose_plan`
# refuses any other word. A plan read back from session state is not held to
# it, so one recorded with an older role word still loads.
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
    # Left out of every dump while unset, so a plan naming no set's members
    # keeps its serialised form, rendering and size against
    # `MAX_PLAN_RECORD_CHARS`.
    # Set when `name` is a set (a region, a group of countries or donors) whose members the question
    # asks about one by one; unset, a set named alone is one entity.
    members: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
        exclude_if=lambda members: not members,
    )
    # The graph node this entity is, as a referral or repair names it.
    dcid: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=200,
        exclude_if=lambda dcid: dcid is None,
    )


class BaseYearUnstatedError(ValueError):
    """A `Unit` states constant prices with no `base_year`.

    Typed so `propose_plan` answers it with the base year the requirement's
    source states, where one does (`harness.pipeline.prices.base_year_refusal`).
    """


# Stated in the frame grammar's own `currency`, `prices` and `base_year`,
# `current` or `constant`, so a retrieved frame's unit compares to a
# requirement field by field.
class Unit(StrictModel):
    """The unit an acceptable result is stated in."""

    # Three-letter currency code the result is denominated in.
    currency: str = Field(
        pattern=r"^[A-Z]{3}$",
    )
    # 'current' prices, or 'constant' prices with inflation removed to `base_year`.
    prices: Literal["current", "constant"]
    # Reference year of constant prices; unset for current prices.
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
    # Unset where the words name constant prices of no year.
    base_year: Year | None = Field(
        default=None,
    )


class Coverage(StrictModel):
    """What an acceptable result does when its evidence cannot be confirmed."""

    # 'report_gaps' accepts the result and records the gap; 'fail' refuses it.
    on_missing: Literal["report_gaps", "fail"] = Field(
        default="report_gaps",
    )


# The provider options a dataset requirement may declare
# (`DatasetRequirement.scope_options`): one per provider scope the harness reads
# (`harness.plan.search.scope_choices.ProviderScope`), which is every scope Search publishes.
ProviderOptionId = Literal[
    "flow_scope:bilateral",
    "flow_scope:inclusive",
    "flow_scope:contributions",
    "flow_scope:multilateral",
]


# The whole axes that open a side of the flow (`whole_side`). "flow_scope" names none,
# though `role_party` reads it as the giving side.
_WHOLE_SIDE_AXES = frozenset({"donor", "recipient"})


def whole_side(axis: str) -> Party | None:
    """The side of the flow a whole over every `axis` opens (`WholeOf.axis`): the
    giving side for "donor", the receiving one for "recipient", `None` for
    "flow_scope", whose whole keeps the part's parties."""
    return role_party(axis) if axis in _WHOLE_SIDE_AXES else None


class WholeOf(StrictModel):
    """The part a dataset requirement is the whole of: that part's figure with one axis widened.

    `propose_plan` asks Search for the part's whole on `axis`
    (`harness.agents.planner.reads.source_reads.compile_whole`), which holds every other choice of
    the part, and pins the requirement to Search's answer
    (`harness.agents.planner.submit.alignment.bases.declared_wholes`).
    """

    part: Identifier
    # What the whole widens: every provider, donor, or recipient.
    axis: WholeAxis


# The compiler writes a pinned requirement's retrieval, and which column a
# retrieved frame carries for an entity is learnt only when data is found.
class DatasetRequirement(TaggedModel):
    """The series one part of the plan rests on, in fields a retrieved frame is checked against."""

    kind: Literal["dataset"] = Field(default="dataset")
    # Unique within a plan, so a calculation can cite it.
    id: Identifier
    # Decisions that fixed this requirement's fields; empty when the question states them outright.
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
    # Parties whose every member this requirement covers, as the party word alone ('donor',
    # 'recipient', 'country'), when the question ranks them or answers with their total and names
    # none; one word per party. No stand-in entity such as 'World' is named for them; a narrower
    # population is an entity in `entities` instead (see `members`).
    across: Annotated[tuple[AcrossWord, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_ACROSS_WORDS,
    )
    period: Period
    # Set when the period follows the newest data: the dataset is retrieved with no end year.
    # `period` still states the years; needs a pinned `source_spec_id`.
    period_end_open: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
    )
    # Set when the pinned dataset is itself the latest year, which `period` states as it stands
    # today: the dataset is read as it is, and its year moves with the data.
    period_latest: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
        exclude_if=lambda latest: not latest,
    )
    # Annual is the only frequency a plan states.
    frequency: Literal["annual"] = Field(
        default="annual",
    )
    # Unit and price basis the result must be stated in; unset unless the question names a currency
    # or price basis.
    unit: Unit | None = Field(
        default=None,
    )
    # The unit to search the data in where nobody chose its prices: with no `unit`, the plan
    # settles them, and the data found has to be in this currency only.
    search_unit: Annotated[SearchUnit | None, HASHED_WHEN_SET] = Field(
        default=None,
        exclude_if=lambda unit: unit is None,
    )
    # Source the question names, in its own words.
    source: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SOURCE_CHARS,
    )
    # Source reference the user chose among Search's source ambiguity candidates.
    source_ref: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=200,
    )
    # Set when the question excludes the named source.
    source_exclude: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
    )
    # A publisher's own series code, such as 'DT.TDS.DEGG.CD', that Search finds the series by;
    # `measure` keeps the question's words.
    source_code: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=MAX_SOURCE_CODE_CHARS,
    )
    # Dataset definition discovery has to use.
    source_spec_id: SpecId | None = Field(
        default=None,
    )
    # What to do when this requirement's evidence cannot be confirmed.
    coverage: Coverage = Field(
        default=Coverage(),
    )
    # How to read a source binding a family of StatVars: 'sum' totals the family into one series,
    # 'separate' keeps one per StatVar; unset lets the source's summable axes decide. No effect on a
    # source binding one StatVar. A summed flow keeps one row per entity on a side the question
    # leaves open.
    stat_vars: StatVarReading | None = Field(
        default=None,
    )
    # Classification to split the total by, at one level of its hierarchy. Adds a role named for the
    # dimension, which a rank's axis or an aggregate's group_by 'breakdown' reads; needs stat_vars
    # 'separate'.
    breakdown: Annotated[Breakdown | None, HASHED_WHEN_SET] = Field(
        default=None,
    )
    # Left out of every dump while unset, as `Entity.members` is.
    # The total a share_of or quotient_of divides its part by, derived by Search over every
    # provider, donor or recipient; states no `entities` or `across`. Read only as that denominator.
    whole_of: Annotated[WholeOf | None, HASHED_WHEN_SET] = Field(
        default=None,
        exclude_if=lambda whole_of: whole_of is None,
    )
    # The provider option the user's words ask this figure to count, which admission
    # counts its pin on (`harness.agents.planner.submit.alignment.bases.declared_claims`).
    scope_options: Annotated[tuple[ProviderOptionId, ...], HASHED_WHEN_SET] = Field(
        default=(), max_length=1, exclude_if=lambda options: not options
    )

    @property
    def provider_option(self) -> str | None:
        """The provider option this requirement declares (`scope_options`), `None`
        where it declares none."""
        return self.scope_options[0] if self.scope_options else None

    @field_validator("source_code", mode="before")
    @classmethod
    def _source_code_is_normalised(cls, code: object) -> object:
        """Strip and upper-case a series code, as Search reads it."""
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
        """Whether the years this requirement reads move with the newest data. dfo-apis leaves
        held-back years out of such a read."""
        return self.period_end_open or self.period_latest

    @model_validator(mode="after")
    def _entities_are_unique(self) -> DatasetRequirement:
        """Reject a requirement naming the same entity, role and node more than once."""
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
        """Reject two entities stating one `dcid`: Search reads rows pinning one node
        as one entity, so the second would lose its role or name the first again."""
        dcids = [entity.dcid for entity in self.entities if entity.dcid is not None]
        if repeated := sorted({dcid for dcid in dcids if dcids.count(dcid) > 1}):
            raise ValueError(f"each entity's dcid must be its own node; repeated: {repeated!r}")
        return self

    @model_validator(mode="after")
    def _breakdown_is_its_own_role(self) -> DatasetRequirement:
        """Reject a breakdown read summed, or one named like a role the requirement states.

        A summed family is one series with no code left to break down by, and
        the breakdown's role is the dimension's name, which a rank's `axis`
        could not tell apart from an entity role or `across` of the same name.
        """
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
        """Reject a requirement about nobody, one stating a party twice in `across`, or one
        naming an entity in a party `across` covers whole.

        Parties are compared by what they name, so `role='donors'` sits in
        `across=('donor',)`, an entity with no role or a place role sits in
        `across=('country',)`, and 'donor' and 'provider' state one party. A
        word outside the party vocabulary is left for
        `harness.pipeline.evidence.entities.open_axes_for` to refuse. A whole (`whole_of`)
        covers what its part covers (`whole_read`), so it may name nobody.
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
        """Reject an entity named in the party the `across` word covers whole."""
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


# --- Calculation vocabulary -----------------------------------------------
#
# Every calculation a plan needs beyond "retrieve this series" is a typed
# derived requirement below. Each states what analysis-mcp computes and what
# analysis-mcp fixes on its own -- the actual column names, the join keys --
# so the plan states only what a reviewer has to check.


class RequirementSide(StrictModel):
    """One side of a two-sided calculation.

    It names which requirement's result it reads, narrowed to one entity when
    it reads a single row of that result.
    """

    # Requirement whose result this side reads.
    input_id: Identifier
    # The one entity from `input_id`'s requirement this side narrows to; unset takes the whole
    # frame.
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
    # Columns to group by before reducing; without period the years reduce to one figure per group;
    # empty reduces every row to one figure.
    group_by: tuple[GroupBy, ...] = Field(
        max_length=MAX_GROUP_BY,
    )
    # The one side a group by `entity` keeps apart, open or named, every other summed. Unset, the
    # group keeps each side the requirement names and sums the open ones. Left out of every dump
    # while unset, so a requirement saved without it keeps its serialised form.
    by: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        exclude_if=lambda by: by is None,
    )
    # The members a sum leaves out of a side its input holds member by member, one it adds
    # across or the one `by` keeps, whose others stay apart. Left out of every dump while empty,
    # so a requirement saved without it keeps its serialised form.
    without: Annotated[tuple[LeftOut, ...], HASHED_WHEN_SET] = Field(
        default=(), max_length=MAX_ENTITIES, exclude_if=lambda names: not names
    )

    @field_validator("group_by")
    @classmethod
    def _each_column_once(cls, group_by: tuple[GroupBy, ...]) -> tuple[GroupBy, ...]:
        """Reject a column named twice, which groups by nothing more than naming it once."""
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
    """`RollingIssue.YEARS_DISAGREE` for `fault`, naming the requirement."""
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
    # 'relative' is the difference over the start value (0.316 for +31.6%); 'absolute' is the
    # difference in the input's own unit.
    change: GrowthChange = Field(
        default=GrowthChange.RELATIVE,
    )
    # Set when the window follows the newest data; `window_start` and `window_end` still state the
    # years. Needs `period_end_open` on the dataset requirement read.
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
    # 'named' ranks exactly the entities a filter narrowed to; 'population' every entity the
    # retrieved definition holds. Unset takes the one the input admits.
    among: RankAmong | None = Field(
        default=None,
    )
    # Required once the input carries more than one role dimension.
    axis: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
    )
    # How to collapse an entity's rows to one value first.
    reduction: Reduction | None = Field(
        default=None,
    )
    # Year the window starts, when windowed; equal to `window_end` ranks that one year.
    window_start: Year | None = Field(
        default=None,
    )
    # Year the window ends, when windowed; equal to `window_start` ranks that one year.
    window_end: Year | None = Field(
        default=None,
    )
    # Orders each period on its own rather than collapsing the window into one value per entity.
    per_period: bool = Field(
        default=False,
    )
    # Keep the entities ranked at this place or better; a tie at the last place keeps every entity
    # in it. Under per_period it applies within each period. Unset keeps every entity ranked.
    limit: Annotated[RankLimit | None, HASHED_WHEN_SET] = Field(
        default=None,
    )
    # Set when the window follows the newest data; `window_start` and `window_end` still state the
    # years. Needs `period_end_open` on the dataset requirement read.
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
    # Role dimensions to compute one share per entity, or per pair of them, on; unset gives one
    # figure overall.
    axis: KeyPhrases | None = None
    # 'per_axis' divides each entity by its own total; 'pooled' by one total summed across the
    # population.
    denominator_scope: DenominatorScope | None = Field(
        default=None,
    )
    # The denominator's name for each of those dimensions, in order, where it is not `axis`, as
    # `country` for the `recipient` of aid over GDP.
    denominator_axis: Annotated[KeyPhrases | None, HASHED_WHEN_SET] = None
    # The parties the denominator's whole totals across, as donor for the United States' share of
    # ODA to Kenya; empty for a share by measure, as health ODA within all ODA to Kenya. Unset
    # states nothing, which admission refuses where the ask it answers totals across no party
    # and the share has no `axis` (`harness.plan.model.plan.check_shares_state_their_whole`).
    over: Annotated[tuple[PartyRole, ...] | None, HASHED_WHEN_SET] = Field(
        default=None,
        max_length=len(PARTY_ROLES),
    )

    @property
    def pools_its_own_axis(self) -> bool:
        """Whether one side is both numerator and denominator, each `axis` member's share of their total."""
        return self.numerator == self.denominator

    @model_validator(mode="after")
    def _sides_differ(self) -> ShareOfRequirement:
        # Keyed by `axis` and pooled across it, one side divides each member by
        # the members' total; read any other way it divides a series by itself.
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
    # Numerator role dimensions to compute one quotient per entity, or per pair of them, on; alone,
    # every entity divides by the denominator's one total.
    axis: KeyPhrases | None = None
    # The denominator's name for each of those dimensions, in order, so each entity divides by its
    # own counterpart.
    denominator_axis: KeyPhrases | None = None
    # The parties the denominator totals across, as `ShareOfRequirement.over` states them.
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


# analysis-mcp inner-joins on `time_period` and the keys the compiler writes,
# the role pairs `harness.plan.shapes.rules.join_key_pairs` finds. `join_shape` refuses
# a join with none.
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
    # Conditions a row has to satisfy, all of them, to survive.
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
        """Reject a predicate stated twice, which analysis-mcp's filter op spec refuses.

        analysis-mcp compares predicates by their canonical form
        (`analysis_mcp.opspec.identity._sorted_unique_predicates`), which sorts an
        entity list, and two predicates equal here compile to one form
        (`harness.pipeline.compilation.program.arguments.ArgumentWriter._filter_arguments`). So do
        two whose names resolve to one entity, which only the sources show, and the
        compiler refuses those (`harness.pipeline.surface.arguments.op_spec_errors`).
        """
        reject_repeats((predicate_key(p) for p in self.predicates), what="predicate")
        return self


def predicate_key(predicate: Predicate) -> str:
    """`predicate` in a form two statements of it share, its names in any order."""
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

# Pydantic does not discriminate on a default: JSON input has to carry
# `kind` explicitly. Constructing a concrete class from Python still gets
# the field's default, since the discriminator only governs how the union
# picks a member from an already-parsed mapping.
EvidenceRequirement = Annotated[
    DatasetRequirement | DerivedRequirement, Field(discriminator="kind")
]


def is_dataset(requirement: EvidenceRequirement) -> bool:
    """Return whether `requirement` is a `DatasetRequirement`."""
    return isinstance(requirement, DatasetRequirement)


def answer_mode_of(requirements: Sequence[EvidenceRequirement]) -> AnswerMode:
    """The one `AnswerMode` `requirements` validate under as its definition reads.

    `series` where a dataset requirement is unread by every other one, which
    is then the answer and which `computed` refuses; `computed` where every
    dataset requirement feeds a calculation, whose result is the answer.
    """
    read = {input_id for requirement in requirements for input_id in inputs_of(requirement)}
    unread = any(is_dataset(r) and r.id not in read for r in requirements)
    return AnswerMode.SERIES if unread else AnswerMode.COMPUTED


def inputs_of(requirement: EvidenceRequirement) -> tuple[Identifier, ...]:
    """Return the requirement ids `requirement` reads.

    Empty for a dataset requirement, which reads nothing upstream. A
    comparison, sum_of, share_of or quotient_of reads both its sides, a
    comparison's minuend first; a join reads its left and right id; every
    other derived requirement reads its one `input_id`.
    """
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
    """Return one cycle of requirement ids, if the requirements do not form a DAG.

    A depth-first search with a coloring scheme: white is unvisited, gray is
    on the current path, black is fully explored. Finding a gray node again
    while walking `inputs_of` means the path back to it is a cycle. An input
    `requirements_by_id` does not hold reads nothing, so it closes no cycle.
    """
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


# `harness.pipeline.translation.referral.OUTCOME_OF` maps a referral `kind` to its outcome.
class UnsupportedOperation(TitlelessEnum):
    """An ask the system cannot answer, as an `unsupported` answer names it.

    `propose_plan` names one in `detail.operation`; its `translation` names
    one as the `kind` of a referral whose outcome is `unsupported`.
    """

    # Any calculation over a `comparison` or `join` result: both are terminal,
    # so nothing reads either.
    CALCULATION_OVER_COMBINED = "calculation_over_combined"
    # A requirement no operation the translator builds carries out.
    NO_OPERATION_COVERS = "no_operation_covers"
    # An ask search found the data cannot answer as stated.
    UNSUPPORTED_ASK = "unsupported_ask"
    # The parties an ask breaks its answer down by, where no source the ask's
    # own answer pins holds more of them than the answer keeps
    # (`harness.agents.planner.submit.chain`).
    BREAKDOWN_NOT_KEPT = "breakdown_not_kept"


# The most declines one plan may carry: one per code for the question as a
# whole and one per code for each ask.
MAX_DECLINES = len(UnsupportedOperation) * (MAX_PLAN_ASKS + 1)


class YearsApartError(RequirementRefusedError):
    """A share or quotient sets sides over different years against each other.

    `requirement_ids` holds the one share or quotient, whose sides
    `harness.plan.shapes.rules._rejects_years_apart` refuses. Typed so an ask declined after
    it keeps the reason (`harness.plan.state.plan_slots.YEARS_APART_REASON`).
    """


def _ratio_refused(requirement_id: str, reason: str) -> RequirementRefusedError:
    """The error for a share or quotient whose sides a shape rule refuses for `reason`."""
    years_apart = isinstance(reason, ShapeRefusal) and reason.rule == YEARS_APART_RULE
    error = YearsApartError if years_apart else RequirementRefusedError
    return error(f"{requirement_id!r}: {reason}", requirement_ids=[requirement_id])


class UnsupportedPlanError(ValueError):
    """A plan rule refused a calculation the system cannot carry out.

    Distinct from a malformed draft. No reshaping of the plan states the
    calculation, so `propose_plan` (`harness.agents.planner.tools.propose`) answers with the
    `unsupported` outcome and requires a `Decline` naming `operation`.
    `requirement_ids` are the requirements that ask for it.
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
    # Code of the answer that earned this decline: its `detail.operation`, its referral `kind`, or a
    # replan's code.
    code: UnsupportedOperation
    # Number of the ask this declines, when the brief lists asks.
    ask_ref: Annotated[int | None, HASHED_WHEN_SET] = Field(
        default=None,
        ge=0,
        lt=MAX_PLAN_ASKS,
    )

    @property
    def key(self) -> str:
        """What a plan holds one decline per: its code, and the ask it names if any."""
        return self.code.value if self.ask_ref is None else f"{self.code.value}@{self.ask_ref}"


class AskAnswer(StrictModel):
    """The requirements whose results answer one ask the brief lists."""

    ask: int = Field(ge=0, lt=MAX_PLAN_ASKS)
    # Requirements whose result answers the ask.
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

    Each ask the brief lists is answered by one `AskAnswer`, declined by one
    `Decline` whose `ask_ref` names it, or both: an answer for the part the
    plan computes and a decline naming, in `Decline.ask`, the part it does
    not. An ask the user's amendment removed (`dropped`) is accounted for
    by that alone, and an answer or decline of it is a repeat. An answer
    names any requirement the plan states, one another requirement reads
    included. `harness.pipeline.translation.mechanical.build_translation`
    makes each a terminal, so its result reaches the answer. A number past
    the asks listed is a malformed draft. A gap, two answers or two declines
    is `AsksUnaccountedError`.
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
    """The entities a calculation's `side` names, its requirements looked up in `requirements_by_id`.

    A side names the entities of the dataset requirement it reads, directly
    or through aggregates and filters keeping years alone; narrowed to one
    `entity`, it names the entities of that name alone, or that name with no
    role when it reads no dataset requirement naming it. A side reading through any other kind names none.
    """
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
    """The dataset requirement `input_id` reads, directly or through aggregates and filters keeping
    years alone, which leave its parties as they are; `None` through any other kind."""
    item = requirements_by_id[input_id]
    while isinstance(item, AggregateRequirement) or (
        isinstance(item, FilterRequirement) and keeps_years_alone(item)
    ):
        item = requirements_by_id[item.input_id]
    return item if isinstance(item, DatasetRequirement) else None


def keeps_years_alone(requirement: FilterRequirement) -> bool:
    """Whether every predicate of `requirement` is on the year, so it keeps its input's parties."""
    return all(isinstance(p, PeriodThreshold | PeriodIn) for p in requirement.predicates)


def no_refs(_dataset: DatasetRequirement | None, _entity: Entity) -> frozenset[str]:
    """No graph ref, so the entity is compared by its name (`check_wholes_span_their_totals`)."""
    return frozenset()


def pools_across(requirement: ShareOfRequirement | QuotientRequirement, word: str) -> bool:
    """Whether `requirement` is a share keyed by the party `word` names and pooled across it."""
    return (
        isinstance(requirement, ShareOfRequirement)
        and requirement.denominator_scope is DenominatorScope.POOLED
        and any(same_party(axis, word) for axis in key_phrases(requirement.axis))
    )


def among_members(
    resolved: tuple[Entity, frozenset[str]], part: Sequence[tuple[Entity, frozenset[str]]]
) -> bool:
    """Whether an entity of a whole, with the refs it resolves to, is among the members `part` names.

    By ref, when every ref it resolves to is one `part`'s entities resolve
    to, so a group the part names stands for each of its members; by name,
    against an entity of `part` with the same name where either of the two
    resolves no ref.
    """
    entity, found = resolved
    if found and found <= {ref for _, theirs in part for ref in theirs}:
        return True
    return any(one.name == entity.name for one, theirs in part if not (found and theirs))


def on_side(entities: Iterable[Entity], word: str) -> tuple[Entity, ...]:
    """The entities of `entities` whose role names the party `word` names
    (`harness.plan.terms.parties.same_party`)."""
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

    Slots (`slots`), declines by key (`declines`) and requirement ids are
    unique, so a citation is unambiguous. When `made`, every slot the plan
    makes, is given, every citation names one of them. Once `requirements`
    holds any, a requirement cites each of `slots` (`DecisionsUncitedError`),
    and every input a requirement reads names one of `requirements`, with no
    cycle.

    `Plan` validation passes every decision as both `slots` and `made`.
    `propose_plan` checks the model's drafts the same way before any Search
    read the plan waits on (`harness.agents.planner.submit.chain._draft_unreferenced`), since
    none of these rules reads a pin.

    Raises:
        DecisionsUncitedError: If a decision of `slots` is cited by none of
            `requirements`.
        ValueError: If any other rule is broken.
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
    """Reject requirements reading one the plan does not state, or reading in a cycle."""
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
    """Reject requirements reading in a cycle (`_find_cycle`), so a walk down what each
    reads ends. An input `requirements_by_id` does not hold is left for
    `_check_reads_resolve` to refuse.
    """
    cycle = _find_cycle(requirements_by_id)
    if cycle is not None:
        raise ValueError(f"evidence requirements do not form a DAG; cycle: {list(cycle)!r}")


def check_wholes_name_their_parts(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> None:
    """Reject a `whole_of` that cannot be compiled from its part (`whole_of_fault`)."""
    for requirement in requirements_by_id.values():
        if isinstance(requirement, DatasetRequirement) and (
            fault := whole_of_fault(requirement, requirements_by_id)
        ):
            raise RequirementRefusedError(fault, requirement_ids=[requirement.id])


def whole_of_fault(
    whole: DatasetRequirement, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> str | None:
    """Why the `whole_of` `whole` states cannot be compiled from its part, `None` when
    it can or `whole` states none.

    The whole is the total Search derives from the part's pin on one axis,
    so the part is another dataset requirement, itself no whole.
    A whole over every donor or recipient opens the side the part names a
    party on (`_opened_side_fault`). The whole covers the part's parties
    with that side one total (`whole_read`). It
    follows its part wherever the part is counted, so it is read only as
    the denominator of a share or quotient of its part (`_whole_read_fault`).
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
    """Why `part` names no party on the side of the flow `whole` opens over every
    `axis`, `None` when it does or `axis` opens no side (`whole_side`)."""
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
    """Whether `entity`'s role names the party `side`."""
    return entity.role is not None and role_party(entity.role) == side


def _sitting_on(entities: Iterable[Entity], side: Party) -> list[Entity]:
    """The entities of `entities` whose role names the party `side`."""
    return [e for e in entities if _sits_on(e, side)]


def stated_coverage_fault(whole: DatasetRequirement) -> str | None:
    """Why `whole` states who it covers though its `whole_of` derives it, `None` when it
    states nothing or is no whole.

    A whole covers what its part covers, widened on its axis (`whole_read`),
    so `entities` or `across` on it could only disagree with that. A proposal
    stating either is refused (`harness.agents.planner.submit.chain._Patch`). A plan stored with
    them keeps them and reads them as derived (`without_stated_coverage`).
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
    """`requirement` without the `entities` and `across` it states where it is a whole
    (`stated_coverage_fault`).

    A proposal stating them is refused (`harness.agents.planner.submit.chain._Patch`), and a stored
    plan can still hold them. The stored plan keeps them, since they feed the
    revision its user approved (`plan_revision`), and every reader of the whole's
    coverage derives it from the part (`whole_read`). The planner's view of the
    plan drops them (`harness.agents.host.switch_outcome.as_authored`), so an amendment
    repeating what it was shown is not refused.
    """
    if (
        not isinstance(requirement, DatasetRequirement)
        or requirement.whole_of is None
        or not (requirement.entities or requirement.across)
    ):
        return requirement
    return requirement.model_copy(update={"entities": (), "across": ()})


def whole_read(whole: DatasetRequirement, part: DatasetRequirement) -> DatasetRequirement:
    """`whole` covering what its part `part` covers, less the side it opens.

    The whole states no `entities` or `across` of its own. It keeps the part's
    entities and `across` words on every role but the side of the flow its
    `WholeOf.axis` opens, which it reads as one total (`opened_role`). A
    provider whole opens no side and covers the part's parties exactly.
    """
    side = whole_side(whole.whole_of.axis) if whole.whole_of is not None else None
    return whole.model_copy(
        update={
            "entities": tuple(e for e in part.entities if side is None or not _sits_on(e, side)),
            "across": tuple(w for w in part.across if side is None or across_party(w) != side),
        }
    )


def opened_role(whole: DatasetRequirement, part: DatasetRequirement) -> str | None:
    """The role phrase of the party `part` names on the side `whole` opens, the
    role the whole reads that side's one total under; `None` for a provider whole."""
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
    """`whole`, the whole of `part`, covering what it reads on `source`, the source
    compile retrieves it from, `None` before compile.

    It covers its part's parties less the side it opens (`whole_read`), and on
    that side what the source serves there. Where the source leaves that side
    open (`harness.plan.search.groups.open_side_column`), that is the side's word in
    `across`, one row per party there, which the aggregate `propose_plan` added
    sums (`WholeSum`). Otherwise it is the parties the source binds there, as
    entities by their refs, the total Search counts the side as. With no
    source, or a source whose open axes were never read, the side reads open
    where `summed`, as admission read Search's answer for the whole, and as
    `whole_read` reads it otherwise. A provider whole opens no side. On a side
    the whole does not open, the source's parties replace the part's where it
    binds parties other than those `part_source`, the source the part is
    retrieved from, binds there, as DAC2a's provider whole binds all recipients
    for a part to developing countries; where it binds none there, or the
    same, or the part's source is unknown, the part's stay as the part names
    them.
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
    """The refs of the parties `source` binds on the side of the flow `side`: its
    entities, and the parties its `/v2` definition's roles bind there, which hold where
    an answer to the definition names none, as an answer to an identity does not."""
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
    """`read` covering on the side of the flow `axis` names ("recipient") the parties
    `source` binds there, as entities by their refs under the role phrase `part` names
    that side by, else `axis`, in place of the entities and `across` words it held
    there. An axis naming no side leaves `read` as it is."""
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
    """`requirements_by_id` with each whole whose part it holds read before compile
    (`whole_on_source`), the side it opens open, one row per party there, where
    `summed` names it, one an aggregate sums the open side of (`WholeSum`)."""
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
    """The whole `whole_id` names and its part, both dataset requirements of
    `requirements_by_id`; `None` where either is not."""
    whole = requirements_by_id.get(whole_id)
    if not isinstance(whole, DatasetRequirement) or whole.whole_of is None:
        return None
    part = requirements_by_id.get(whole.whole_of.part)
    return (whole, part) if isinstance(part, DatasetRequirement) else None


def whole_sum(
    whole: DatasetRequirement, part: DatasetRequirement, entry: WholeSum
) -> AggregateRequirement:
    """The aggregate `entry` names, summing the side `whole`, the whole of `part`, opens.

    It sums by period, keeping every party the whole names on its other
    sides and each party it leaves open there (`whole_read`), and its
    breakdown's codes, so its result is the whole as the plan reads it,
    that side one total.
    """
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
    """The entries of `sums` whose aggregate `with_whole_sums` adds to `requirements`:
    each naming a whole `requirements` states with its part."""
    by_id = {requirement.id: requirement for requirement in requirements}
    return tuple(entry for entry in sums if whole_and_part(by_id, entry.whole_id) is not None)


def with_whole_sums(
    requirements: Sequence[EvidenceRequirement], sums: Iterable[WholeSum]
) -> list[EvidenceRequirement]:
    """`requirements` with the aggregate each of `sums` names (`whole_sum`) placed after
    its whole, and every other requirement reading the whole reading the aggregate.

    A planner's aggregate over the whole reads the added one too. A sum whose
    whole `requirements` does not state, or states without its part, is left
    out.
    """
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
    """`requirements` without the aggregates `sums` names, each reader of one reading its
    whole again: the inverse of `with_whole_sums`."""
    wholes = sum_origins(sums)
    return [
        reading(requirement, wholes) for requirement in requirements if requirement.id not in wholes
    ]


def _dataset_reach(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> Callable[[str], set[str]]:
    """The dataset requirements a requirement or input reads, directly or through
    the calculations between, by its id."""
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
    """The ids of the whole `whole_id` and of every calculation over it alone, such as
    the whole summed by year: the reads that end in a divisor of the part."""
    datasets = _dataset_reach(requirements_by_id)
    return {rid for rid in requirements_by_id if datasets(rid) == {whole_id}}


def _whole_read_fault(
    whole: DatasetRequirement,
    part_id: str,
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> str | None:
    """Why `whole`, the whole of `part_id`, is read other than as the denominator of a
    share or quotient of its part, `None` when it is read only so.

    The whole is read directly or through calculations over it alone, such
    as the whole summed by year. Each such read ends in a share or quotient
    whose denominator reads it and whose numerator reads no dataset but the
    part, directly or summed the same way. Anything else reading it, and a
    read that ends unread, takes a plain total of its own.
    """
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
    """Whether a period `requirement` states follows the newest data."""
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

    A growth or a rank whose `rolling` names `window_start`, and a filter
    whose rolling threshold keeps the years at or after it. Such a
    requirement can read a year earlier than its dataset's stated period,
    once the newest year the data holds sits behind the one the plan read.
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
    """The ids of the dataset requirements `requirement_id`'s result rests on, itself included."""
    requirement = requirements_by_id[requirement_id]
    if isinstance(requirement, DatasetRequirement):
        return frozenset({requirement_id})
    return frozenset().union(
        *(dataset_roots(requirements_by_id, input_id) for input_id in inputs_of(requirement))
    )


def reached(node: str, reads: Mapping[str, Iterable[str]]) -> set[str]:
    """`node` and every node it reads under `reads`, directly or through others."""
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
    """`rolling` split into the groups that count from one newest year.

    Two nodes share a group when some node of `reads` reads both, directly
    or through others, and the relation is transitive. Each group and the
    list of them keep the order of `rolling`. A plan's requirements and a
    workflow's steps group alike (`harness.pipeline.compilation.rolling.anchor_groups`), so the
    rule a plan is held to is the one its run resolves by.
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
    """What each requirement reads, and the requirements that roll, `joining` among them when named."""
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
    """Whether `reader_id` reads dataset requirement `dataset_id` through steps that keep its years.

    Every step on the way, `dataset_id` included and `reader_id` left out,
    has to pass the years each row was observed in up to the next: a growth
    does not, nor does a step that combines the years it reads
    (`licence_for`), and a two-sided step does only when both its sides
    do. A start that follows the newest data, read through such steps,
    bounds the years the dataset holds; read above a collapse, it bounds
    the years the collapse picked or summed, and the dataset keeps its
    stated period (`whole_history_split`).
    """
    return any(
        dataset_id in dataset_roots(requirements_by_id, input_id)
        and _keeps_observation_years(requirements_by_id, input_id)
        for input_id in inputs_of(requirements_by_id[reader_id])
    )


def _keeps_observation_years(
    requirements_by_id: Mapping[str, EvidenceRequirement], step_id: str
) -> bool:
    """Whether `step_id` and every step it is computed from pass their input's years on (`passes_observation_years`)."""
    step = requirements_by_id[step_id]
    if isinstance(step, DatasetRequirement):
        return True
    if isinstance(step, GrowthRequirement) or licence_for(step) is not None:
        return False
    return all(
        _keeps_observation_years(requirements_by_id, input_id) for input_id in inputs_of(step)
    )


class HistorySplit(NamedTuple):
    """A plan's requirements once every read of a dataset's whole history serves only its rolling-start readers.

    `requirements` are the requirements as split, `copies` each clone with
    its origin (the plan's own `rolling_copies` first), and `whole_history`
    each dataset requirement read from its first year on record, by id,
    with that year, the year its shape starts at (`_build_shapes`).
    `first_years_read` names the model's dataset requirements whose first
    year the split reads, and `first_year_unknown` those of them the plan's
    `first_years` holds no year for (`whole_history_split`). `summed` names
    each whole an aggregate sums the open side of (`Plan.whole_sums`), a copy
    of one included, `sums` those aggregates, and `kept_open` maps each such
    aggregate, a copy of one included, to the parties it keeps open, read off
    its whole's part (`whole_sum`, `split_of`). `party` maps each copy the plan made
    for the readers across a requirement's parties, or for a share, to the requirement it
    copies (`Plan.party_copies`, `Plan.share_copies`).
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
        """Each clone's id mapped to its origin's, a copy for the readers across parties or
        for a share (`party`) to its origin's origin."""
        rolling = copy_origins(self.copies)
        return rolling | {copy: rolling.get(origin, origin) for copy, origin in self.party.items()}

    def names(self) -> dict[str, str]:
        """Each id the model did not write mapped to the requirement outward text names
        in its place: a clone's to its origin's, an added aggregate's to its whole's,
        and a clone of an added aggregate to that aggregate's whole."""
        wholes = sum_origins(self.sums)
        clones = {copy: wholes.get(origin, origin) for copy, origin in self.origins().items()}
        return clones | wholes

    def summing(self) -> frozenset[str]:
        """The ids `names` maps to a whole because they sum it: each added aggregate
        and each clone of one (`authored_text`'s `sums`)."""
        wholes = sum_origins(self.sums)
        return frozenset(wholes) | {
            copy for copy, origin in self.origins().items() if origin in wholes
        }


def copy_origins(copies: Iterable[RollingCopy]) -> dict[str, str]:
    """Each copy's id in `copies` mapped to the id of the requirement it copies."""
    return {copy.copy_id: copy.origin_id for copy in copies}


def origin_of(split: HistorySplit, step_id: str) -> str:
    """The id of the model's requirement `step_id` copies, or the whole an added
    aggregate sums (`WholeSum`), or `step_id` itself where it is neither.

    Outward text names a step by it: a refusal's requirement ids and the
    dataset requirement a period-reduction gap reads.
    """
    return split.names().get(step_id, step_id)


def whole_history_split(
    requirements: Sequence[EvidenceRequirement],
    *,
    answering: Collection[str],
    first_years: Iterable[FirstYear],
    copies: Iterable[RollingCopy],
    aliases: Mapping[str, str] = {},
) -> HistorySplit:
    """`requirements` split so a dataset read from its first year serves only its rolling-start readers.

    A dataset requirement D stating `period_end_open` is read from its first
    year on record by its rolling-start readers R: each requirement
    `rolls_from_its_start` holds for that reads D through steps keeping its
    years (`passes_observation_years`). Its first year is the one
    `first_years` holds for D, or for the origin `copies` names when D is a
    clone, D read through `aliases` first: a requirement `aliases` maps to the one
    it copies (`party_totals_split`) reads that one's year. Where that year is at
    or after D's stated start, the whole history and the stated period hold the
    same rows and nothing splits.

    Otherwise let H be the steps on R's paths from D, D included and R left
    out, and O those of H that a step outside H and R reads or that answer
    the plan (`answering`). With O empty, D itself is the whole-history
    read. Else O and every step of H a step of O is computed from are each
    copied under the first free id of `{stem}_history`, `{stem}_history_2`
    and on (`stem` the origin's first 52 characters), placed after the
    origin, with each input among them naming its copy, and every other
    step of H and every reader in R reading a step among them reads its
    copy instead. The copy of D is the whole-history read, and the
    originals keep their stated years for every other reader. Nothing is
    dropped, so no origin is left unread.

    On its own output, with its `copies`, it changes nothing, since every
    whole-history read is then read only by its rolling-start readers and
    the steps between.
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
    """The steps `whole_history_split` copies for `dataset_id`, each with its copy's id, and the steps to read the copies.

    The copies are in plan order, and none where no step between the
    dataset and its rolling-start `readers` is read by anything else or
    answers the plan. The steps to read them are the `readers` and the
    steps between left uncopied.
    """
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
    """The first free id of `{stem}_{kind}`, `{stem}_{kind}_2` and on, which it then takes."""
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
    """`requirements` with each step of `cloned` followed by its copy, and each step `rerouted` reading the copies."""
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
    """`requirement` reading, for each input `renamed` names, the requirement it maps to."""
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
    """Each read `requirement` makes: the field holding it, the requirement it reads, and
    the one entity it narrows that requirement to, if one."""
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
    """Each read among `requirements` that reads across its input's parties, as the
    reading step's id and the field holding the read, directly or through other steps.

    A rank orders its input's parties against each other, an aggregate sums them, and a
    share or a quotient divides by the total of each side that names no one entity
    (`RequirementSide.entity`). A step such a read reaches reads its own inputs across
    their parties too, except through a side naming one entity, which reads that
    party's own series and no other party's total.
    """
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
    """The ids among `requirements` a read across parties reads (`across_party_reads`)."""
    by_id = {requirement.id: requirement for requirement in requirements}
    return frozenset(
        input_id
        for step_id, name in across_party_reads(requirements)
        for field, input_id, _ in _reads(by_id[step_id])
        if field == name
    )


def named_party_reads(requirements: Sequence[EvidenceRequirement]) -> frozenset[str]:
    """The ids among `requirements` a side naming one entity reads directly."""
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
    """`requirement` with each read in `fields` that reads `origin` reading `copy`."""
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
    """`requirements` with each dataset requirement of `origins` copied for its readers across parties.

    The copy of a dataset requirement D takes the first free id of `{stem}_parties`,
    `{stem}_parties_2` and on (`stem` D's first 52 characters), is placed after D and
    states what D states. Every read of D across its parties (`across_party_reads`)
    reads the copy, and every other read of D, a side naming one entity among them,
    keeps reading D. So the copy can be pinned to a dataset leaving group totals out
    while D keeps the pin holding the row each such side names.

    The split of its own output less the copies (`party_totals_unsplit`) under the
    same `origins` is that output again.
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
    """`requirements` without the copies `copies` names, every read of one reading its origin."""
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
    """The steps `shares` are worked out from, and those of them that something
    else reads or that answer the plan (`answering`), with every step these are worked out
    from."""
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
    """Whether a side of `divided`, a share or a ratio, is a change over time or is worked out
    from one. A growth is the only such step another can read, since a comparison ends its
    plan's chain (`TERMINAL_REQUIREMENTS`)."""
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
    """The dataset requirements only `shares` are worked out from: no other result of
    `answering` shows them or an amount calculated from them."""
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
    """`requirements` with each dataset requirement of `datasets` that one of `shares` and
    something else both read copied for the share, with the steps between them that something else reads.

    So a share can be read in current prices while the amounts beside it keep theirs. A copy
    takes the first free id of `{stem}_share`, `{stem}_share_2` and on, is placed after its
    origin and states what it states. The whole of a part (`WholeOf`) that a share divides by
    is the whole of the part's copy. The split of its own output less the copies
    (`share_unsplit`) under the same `datasets` is that output again.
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
    """`requirement`, a whole of a part `renamed` names being the whole of the one it maps to."""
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
    """`requirements` without the copies `copies` names, every read of one reading its origin
    and every whole of one the whole of its origin."""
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

    A dataset retrieved over fixed years never holds a later one, so a
    relative period over it would stop moving at the plan's own end year.

    Raises:
        RollingPlanError: `RollingIssue.NEEDS_OPEN_PERIOD`, naming the dataset
            requirements to state `period_end_open` on.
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
    """Each year `requirement` states that follows the newest data, with its relative period."""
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
    """Reject rolling years that stand for different newest years where a run reads one, or for one the data lacks.

    The run finds one newest year for each group of rolling requirements
    (`rolling_groups`, as `harness.pipeline.compilation.rolling.anchor_groups` groups their
    steps) and counts every rolling year of the group from that year by
    its offset (`harness.pipeline.compilation.rolling.relative_arguments`). Every rule here
    reads the years a plan states, so all of a group's rolling years state
    one newest year (`RelativePeriod.latest_implied_by`): within one filter
    or window, and across the steps one result reads. That year is one the
    datasets the group rests on hold today: no later than the last year of
    any of their periods, the years Search found them over. A newest year
    before it stays, since translation restates a group's rolling years from
    the newest year at least half its series hold where that is earlier than
    the last year Search states (`restated_to_anchors`).

    Raises:
        RollingPlanError: `RollingIssue.YEARS_DISAGREE`, naming the group's
            requirements.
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

    A rolling `ne` removes another year each time newer data arrives. Over
    a dataset retrieved with `period_end_open`, a year a fixed `ne` removes
    can become the newest year, or the year a later bound that follows the
    newest data names, which then holds no row. So an `ne` names a fixed
    year over datasets of fixed years alone.

    Raises:
        RollingPlanError: `RollingIssue.EXCLUSION_ROLLS`, naming the filters.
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
    """Return the role dimension `axis` selects, once `shapes.rejects` has confirmed it may.

    `shapes.rejects` is what proves `axis` (or the lone role, when `axis` is
    `None`) resolves to exactly one dimension of `roles`; this only repeats
    that resolution (`shapes.role_named`), to read a field off the one it
    finds.
    """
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
    """The one `among` a rank over `axis_role` may state.

    A filter that narrowed the axis to named entities leaves only them to
    rank, so the rank is 'named', and `rank_shape` refuses 'named' over an
    axis no filter narrowed. Over any other axis the rank is 'population',
    which `harness.plan.shapes.rules.rejects` refuses over a narrowed one.
    """
    return RankAmong.NAMED if axis_role.narrowed else RankAmong.POPULATION


def _other_roles_single(requirement: RankRequirement, input_shape: FrameShape) -> bool:
    """Whether every role of `input_shape` but the one `requirement` ranks by is `single`."""
    axis_role = (
        None if requirement.axis is None else role_named(input_shape.roles, requirement.axis)
    )
    return axis_role is not None and all(
        role.single for role in input_shape.roles if role is not axis_role
    )


def _rank_reduction_reason(requirement: RankRequirement, input_shape: FrameShape) -> str | None:
    """Return why `requirement` needs a reduction it does not state, or `None` when it has enough.

    A rank orders entities by one value each. An axis over an input carrying
    more than one role needs a reduction, in either mode, to collapse the
    other roles' rows to one value per axis entity per (period, in
    per-period mode), unless each other role is `single` and so holds one
    row per axis entity already. Short of that, `per_period=True` ranks each period on
    its own and never needs a reduction just to collapse years together;
    `per_period=False` needs one unless its input holds one row per entity,
    or the years of its input its window keeps (`_years_read`) are one and
    newer data adds none: a 2020-2025 window over 2015-2020 ranks each
    entity's 2020 row. 2024 alone today is 2024 and 2025 once 2025 arrives
    when the window's end alone follows the newest data, or when nothing
    fixes the last year of a dataset retrieved with no end year. A window
    stays one year with both ends fixed on it, or both following the newest
    data at one offset.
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
    """The dataset requirements whose entities `shape`'s role dimensions hold, each once.

    A frame with no role dimension resting on one retrieval answers with
    that retrieval's requirement; one resting on several holds one series
    and no entity to name.
    """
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
    """Reject `side` narrowed to an entity none of its shape's role dimensions' requirements name,
    or read whole over a dimension nobody named.

    A side naming no entity is one series on every dimension but those
    `keyed` names, so an open dimension left on it is refused
    (`harness.plan.shapes.roles.open_on_whole_side`), as the compiler refuses it.
    `one_figure` is whether the reader takes one figure from each side, and
    `keyable` whether `side` is an un-keyed reader's numerator, which `axis`
    would key (`harness.plan.shapes.roles.open_whole_side_reason`).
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
    """Why a share pooling its own axis divides one member by itself, or `None` when it does not.

    Its key holds every member of an open dimension, or the entities its
    requirement names on that dimension less any the side narrows to. One
    member is the whole of its own total, 100% every period.
    """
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
    """How the numerator of `requirement` holds one member of the dimension `axis` names, or
    `None` when it holds several."""
    role = role_named(shape.roles, axis)
    if role is None or role.open:
        return None
    dataset = requirements_by_id[role.requirement_id]
    assert isinstance(dataset, DatasetRequirement)
    members = [entity.name for entity in dataset.entities if entity.role == role.role]
    if requirement.numerator.entity in members:
        return f"narrows to {requirement.numerator.entity!r} on {axis!r}"
    if not members and not role.single:
        # A filter kept several members of a side no entity names (`MemberIn`).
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
    # A per-axis denominator reads one series per member, and one pooling its
    # own axis sums exactly the members its numerator keeps apart.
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
    # The denominator's own *in* rule (measures, time, not ordinal) is
    # checked with no axis: the numerator's side alone gives the output its
    # role lineage, so only the numerator's call states the real axis, with
    # the denominator passed as `other` for the per-axis cross-check.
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
    # As for a share_of, the denominator's own *in* rule is checked with no
    # axis, and the numerator's call states both, with the denominator passed
    # as `other` for the periods and for `denominator_axis`.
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


# The fields whose empty value is a value stated: an empty `group_by` is one
# figure over every row. Every other empty tuple states nothing, as `entities`
# and `across` leave it.
_EMPTY_STATED = frozenset({"group_by"})


# A `DecisionFixes` field a requirement states inside one of its own fields:
# the price basis of its `unit`.
_NESTED_FIXES = {"prices": ("unit", "prices")}


def held(requirement: EvidenceRequirement, field: str) -> Any:
    """The value `requirement` holds for `field`, read inside its own field for a `_NESTED_FIXES` one."""
    if field not in _NESTED_FIXES:
        return getattr(requirement, field)
    outer, inner = _NESTED_FIXES[field]
    value = getattr(requirement, outer)
    return getattr(value, inner) if value is not None else None


def declares(requirement: EvidenceRequirement, field: str) -> bool:
    """Whether `requirement`'s kind states `field`, a `_NESTED_FIXES` one inside its own field."""
    return _NESTED_FIXES.get(field, (field,))[0] in type(requirement).model_fields


def stated(requirement: EvidenceRequirement, field: str) -> Any:
    """The value `requirement` states for `field`, a field its kind declares, or `None`."""
    value = held(requirement, field)
    return None if value == () and field not in _EMPTY_STATED else value


def same(first: Any, second: Any) -> bool:
    """Whether two stated values agree, tuples (`entities`, `group_by`, `predicates`) as sets."""
    if isinstance(first, tuple) and isinstance(second, tuple):
        return set(first) == set(second)
    return first == second


# The `DecisionFixes` field no requirement is held to. Code writes
# `source_spec_id` on the decisions a pin states and moves it with the pin
# (`harness.agents.planner.submit.chain._measure_decisions` and `_scope_decisions`,
# `harness.agents.planner.submit.pins.repinned_decisions`);
# a draft cannot name it.
UNCHECKED_FIXES = frozenset({"source_spec_id"})


def stated_newest(requirement: EvidenceRequirement) -> int:
    """The one newest year a rolling `requirement` of a validated plan states."""
    (year,) = {period.latest_implied_by(year) for year, period in rolling_years(requirement)}
    return year


class ResultScopeGap(NamedTuple):
    """A result given per member of a party nobody named, with no decision saying it should be.

    `output_id` is the requirement whose result answers, `ask` the number of
    the ask it answers (`None` for a terminal of a computed plan no ask
    names), `role` the `across` word of the party it keeps one figure per
    member of, and
    `dataset_id` the dataset requirement whose `across` opened that role.
    `listed_at` is the aggregate whose `by` lists that party for an ask that
    totals across it (`AskBreakdown.over`), `None` where no step names it.
    """

    output_id: str
    ask: int | None
    role: str
    dataset_id: str
    listed_at: str | None = None


class PeriodReductionGap(NamedTuple):
    """A step that turns several years into one figure for a result no ask across years asks for.

    `step_id` is the reducing step and `held` the years it reduces
    (`YearsHeld`), with the dataset requirement it rests on.
    `output_id` is the first answering result computed from it
    (`answering_results`) that answers an ask `plan.asks_across_years` does
    not number, or answers no ask, and `asks` the numbers of those asks,
    empty when it answers none. `asked_across` says another answering
    result computed from the step answers an ask across years, so the step
    itself is asked for. `together_with` names the other steps whose
    one-year changes the plan has to make with this one for
    `held.one_year` to be admitted, empty where it is admitted alone
    (`_one_year_offered`).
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
    """`requirements` once the step `step_id` reads the one year `read` names, and nothing else changes.

    This is the change a `period_reduction_unstated` refusal offers
    (`harness.agents.planner.submit.pins.OneYear`). A rank sets its own window on the year,
    both ends rolling at `read.offset` where it follows the newest data. An
    aggregate reads its own input through a new filter keeping the year with
    op `eq`, rolling at that offset, under the first free id of `one_year`,
    `one_year_2` and on.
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
    """Whether `step`, of the licence's id, keeps `licence`.

    It keeps it while it combines its years with the licensed reduction, or
    is a `rank` of that kind stating no `reduction`, which reads one year.
    An `aggregate` grouping by `period` and a `rank` set `per_period` state
    a figure for each year, which drops it.
    """
    if step is None or step.kind != licence.step_kind:
        return False
    if isinstance(step, RankRequirement) and step.reduction is None:
        return not step.per_period
    return licence_for(step) == licence


def licence_for(step: EvidenceRequirement | None) -> PeriodLicence | None:
    """The licence `step` needs to combine its years; `None` when it keeps them.

    An `aggregate` whose `group_by` lacks `period`, and a `rank` with a
    `reduction` and `per_period` false, combine the years they read.
    """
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
    """The one year a step can read in place of the years it holds, and how newer data moves it.

    `year` is the year it reads today, and `offset` the offset from the
    anchor at which a bound following the newest data keeps it, `None` for
    a fixed year.
    """

    year: int
    offset: int | None


class YearsHeld(NamedTuple):
    """The years a step reads from its input, one row per entity for each (`_years_held`).

    `years` are the years it holds today. `follows_newest` says newer data
    adds later years, and `until` the last year a fixed bound lets them
    reach, `None` when nothing stops them. `one_year` is the year the step
    can read alone and every series keeps holding as newer data arrives
    (`_one_year_read`). A refusal offers one the plan reading it is admitted
    with, `None` where no year is (`_one_year_offered`).
    """

    years: Period
    follows_newest: bool
    until: int | None
    one_year: OneYearRead | None
    dataset_id: str

    @property
    def several(self) -> bool:
        """Whether they are, or newer data makes them, more than one year."""
        return self.years.end > self.years.start or self.follows_newest

    def phrase(self) -> str:
        """The years as a refusal names them."""
        start, end = self.years.start, self.years.end
        stops = "" if self.until is None else f", as far as {self.until},"
        if self.follows_newest:
            return f"the years from {start} to the newest{stops}"
        return f"{start}-{end}"


def years_reduced(
    requirement: EvidenceRequirement, shapes_by_id: Mapping[str, FrameShape]
) -> YearsHeld | None:
    """The years `requirement` turns into one figure per entity; `None` when it reduces none.

    A step that combines the years it reads (`licence_for`) reduces the
    years its input holds (`_years_held`) when they are several
    (`YearsHeld.several`). An `aggregate` that groups by `period`, and a
    `rank` that is `per_period` or states no `reduction`, keep them.
    """
    if licence_for(requirement) is None:
        return None
    assert isinstance(requirement, AggregateRequirement | RankRequirement)
    held = _years_held(requirement, shapes_by_id[requirement.input_id])
    return held if held is not None and held.several else None


def _years_held(
    requirement: AggregateRequirement | RankRequirement, input_shape: FrameShape
) -> YearsHeld | None:
    """The years `requirement` reads per entity from `input_shape`; `None` when it holds no series of years.

    The input holds years per entity when its rows are labelled with the
    years they were observed in (`TimeLabel.OBSERVATION`). Every
    `harness.plan.shapes` transform keeps that reading: a step that collapses the
    years labels its rows a `SPAN`, one that picks a year per entity labels
    them `PICKED`, each two-sided verb takes the narrower label of its sides
    and the years both hold, and a filter or a window that leaves one year
    narrows `period` to it. The years are those `_years_read` finds.
    """
    if input_shape.time is not TimeLabel.OBSERVATION:
        return None
    return _years_read(requirement, input_shape)


def _years_read(
    requirement: AggregateRequirement | RankRequirement, input_shape: FrameShape
) -> YearsHeld | None:
    """The years of `input_shape` `requirement` reads; `None` when no dataset requirement bounds them.

    They are the input's `period` and its `drift` once a rank's own window
    is applied (`shapes.windowed`). Each `harness.plan.shapes` transform states
    how newer data moves them: a dataset retrieved with no end year adds
    each newer year until a fixed bound stops it. They stay one year when
    the last year is fixed there, or when the first year and the last both
    follow the anchor, which a window does with both ends at one offset. A
    first year that follows the anchor ahead of an end open to the data
    keeps every later year a series reports (`PeriodDrift.widens`).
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
    """The one year of `years`, moving as `drift` says, that a step can read and keep holding.

    It is the last year held today. A last year that newer data moves
    follows the anchor at the offset of the bound that sets it, or at 0
    where it is open to each series' newest, which at offset 0 the anchor
    marks for half the series at least. A fixed last year, and one a fixed
    bound stops (`until`), give a fixed year, since a year on the anchor
    over years a fixed bound caps runs out (`harness.plan.shapes.roles.anchor_year_stays`).
    """
    if not anchor_year_stays(drift):
        return OneYearRead(year=years.end, offset=None)
    if drift.end is EndDrift.DATA:
        return OneYearRead(year=years.end, offset=0)
    return OneYearRead(year=years.end, offset=drift.end_offset)


def upstream(
    requirement_id: str, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> set[str]:
    """`requirement_id` and every requirement its result is computed from."""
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
    """The role dimensions `requirement` operates over by name, each as its role and dataset requirement.

    A rank orders the dimension its `axis` selects, the lone one when it
    states none. A share_of or quotient_of states `axis` to give one figure
    per member of the numerator's dimension it names. An aggregate keeps the
    dimension its `by` names. A filter narrows the
    dimensions its `EntityIn` and `MemberIn` predicates name, and a predicate naming no
    role counts only over an input with one dimension, since its names may
    sit in any of several. An `EntityIn` names only what the requirements
    state (`unknown_names`), so it reaches an open dimension only where a
    named one shares its role phrase. A `PlaceLevel` keeps one level of the place
    dimension. Each is resolved against its input's shape the way the
    shape transform resolves it (`harness.plan.shapes.rules.roles_named`).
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
    """The `requested_window` from `start_year` with no end year."""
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
        """The compile the requirement is pinned to (`AlignedPin.key`)."""
        return self.origin, self.option_ids, self.whole_axis


def aligned_entry(
    requirement: EvidenceRequirement, held: Mapping[str, AlignedInput]
) -> AlignedInput | None:
    """The record of `held` pinning `requirement` to a compiled pin, when the
    requirement pins that compile. `None` where its pin is the planner's own,
    as for a declared whole restated on its compile without `whole_of`, which
    is a plain requirement the planner pins to that compile directly."""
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
    """`requirement` as the planner states it: one `held` pins to a compiled pin
    (`aligned_entry`) reads its stated pin and source fields again; any other
    pin is the planner's own."""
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
    """Each of `requirements` that no other of them reads (`inputs_of`): the figures they end in."""
    read = {input_id for requirement in requirements for input_id in inputs_of(requirement)}
    return [requirement for requirement in requirements if requirement.id not in read]


def members_named(step: EvidenceRequirement) -> tuple[LeftOut, ...]:
    """The members of a side read member by member that `step` names itself: those a sum
    leaves out, and those a filter keeps (`MemberIn`)."""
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
    """The members the sums of `requirements` leave out, by each dataset requirement a sum
    reads, directly or through other steps."""
    return _beneath(requirements, _members_left_out)


def members_beneath(
    requirements: Iterable[EvidenceRequirement],
) -> dict[Identifier, tuple[LeftOut, ...]]:
    """The members the steps of `requirements` name themselves (`members_named`), by each
    dataset requirement such a step reads, directly or through other steps."""
    return _beneath(requirements, members_named)


def _beneath(
    requirements: Iterable[EvidenceRequirement],
    names: Callable[[EvidenceRequirement], tuple[LeftOut, ...]],
) -> dict[Identifier, tuple[LeftOut, ...]]:
    """The members `names` gives of each of `requirements`, by each dataset requirement it
    reads, directly or through other steps."""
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
    """The `content_digest` of `requirement` less its citations of the decisions
    under `code_written`, which admission derives itself."""
    content = requirement.model_dump(mode="json")
    content["decision_ids"] = [
        slot for slot in requirement.decision_ids if slot not in code_written
    ]
    return canonical_digest(content)


def requirement_readings(requirements: Sequence[EvidenceRequirement]) -> dict[str, str]:
    """The digest of what each of `requirements` reads, by id.

    Each requirement enters as its content less `id` and `decision_ids`,
    with every input it reads (`inputs_of`) standing for that input's own
    reading. So a digest moves only when the requirement, or one under it,
    reads something else: renaming one or citing other decisions from it
    leaves it as it was. `requirements` must not read one another in a
    cycle. Canonical JSON (RFC 8785) under SHA-256, as `plan_revision`.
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
