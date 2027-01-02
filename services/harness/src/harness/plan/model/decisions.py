from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Any, Literal, NamedTuple, get_args

from common.canonical import canonical_digest
from data_mcp.search.scope import ChoiceProvenance, ScopeAxis
from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET
from pydantic import Field, model_validator

from harness.plan.model.requirements import (
    MAX_ACROSS_WORDS,
    MAX_GROUP_BY,
    MAX_MEASURE_CHARS,
    MAX_PREDICATES,
    UNCHECKED_FIXES,
    AcrossWord,
    Entity,
    EvidenceRequirement,
    ShareOfRequirement,
    Unit,
    declares,
    held,
    reject_repeats,
    same,
    stated,
)
from harness.plan.model.text import MAX_SCOPE_MENTIONS
from harness.plan.shapes.rules import FrameShape, roles_keyed
from harness.plan.terms.records import (
    MAX_ENTITIES,
    MAX_ENTITY_ROLE_CHARS,
    DenominatorScope,
    GroupBy,
    GrowthChange,
    Identifier,
    OptionStatus,
    Period,
    Predicate,
    RankAmong,
    RankDirection,
    RankLimit,
    Reduction,
    RequirementRefusedError,
    SpecId,
    StatVarReading,
    StrictModel,
    TitlelessEnum,
    Year,
    key_phrases,
)

MAX_DECISION_DESCRIPTION_CHARS = 500
MAX_DECISION_RATIONALE_CHARS = 800
# A decision lists every candidate the planner weighed, each one a referral offers included.
MAX_DECISION_OPTIONS = 24
MAX_OPTION_CHARS = 200


class ResolvedBy(TitlelessEnum):
    """Who settled a `Decision`."""

    USER = "user"
    PLANNER_DEFAULT = "planner_default"


class DecisionFixes(StrictModel):
    """The requirement fields a `Decision` fixes, with their values.

    `settle_decisions` writes it from the field names a `DecisionDraft`
    lists, reading each value off the requirements that cite the decision.
    `propose_plan` sets `source_spec_id` on the measure and scope decisions
    it writes for a pin (`harness.agents.planner.submit.chain._measure_decisions`,
    `_scope_decisions`) and moves it with the pin
    (`harness.plan.model.plan.repinned`). Every requirement citing a decision
    states each value it fixes, `source_spec_id` aside (`fix_disagreements`).
    """

    period: Period | None = Field(default=None)
    unit: Unit | None = Field(default=None)
    entities: tuple[Entity, ...] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITIES,
    )
    across: Annotated[tuple[AcrossWord, ...] | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=MAX_ACROSS_WORDS,
    )
    measure: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_MEASURE_CHARS,
    )
    source_spec_id: SpecId | None = Field(
        default=None,
    )
    # 'sum' reads a family of StatVars as one series, 'separate' as one series per StatVar.
    stat_vars: StatVarReading | None = Field(
        default=None,
    )
    reduction: Reduction | None = Field(
        default=None,
    )
    # Empty for one figure over every row.
    group_by: tuple[GroupBy, ...] | None = Field(
        default=None,
        max_length=MAX_GROUP_BY,
    )
    window_start: Year | None = Field(default=None)
    window_end: Year | None = Field(default=None)
    direction: RankDirection | None = Field(
        default=None,
    )
    predicates: tuple[Predicate, ...] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_PREDICATES,
    )
    among: RankAmong | None = Field(
        default=None,
    )
    axis: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
    )
    # Whether a share_of divides per axis key or by one pooled total.
    denominator_scope: DenominatorScope | None = Field(
        default=None,
    )
    # Whether a growth reads a relative ratio or an absolute difference.
    change: GrowthChange | None = Field(
        default=None,
    )
    per_period: bool | None = Field(
        default=None,
    )
    limit: Annotated[RankLimit | None, HASHED_WHEN_SET] = Field(
        default=None,
    )
    # Set only on the decision `propose_plan` writes for the prices the user chose for a part. It
    # fixes the price basis alone, so each requirement keeps its currency and base year. It is no
    # `FixedField`, so a draft cannot name it.
    prices: Annotated[Literal["current", "constant"] | None, HASHED_WHEN_SET] = Field(
        default=None,
        exclude_if=lambda prices: prices is None,
    )


class _Choice(StrictModel):
    """What a `Decision` and a `DecisionDraft` share: the choice, its alternatives and its reason."""

    slot: Identifier
    description: str = Field(
        min_length=1,
        max_length=MAX_DECISION_DESCRIPTION_CHARS,
    )
    options: tuple[Annotated[str, Field(max_length=MAX_OPTION_CHARS)], ...] = Field(
        max_length=MAX_DECISION_OPTIONS,
    )
    chosen: str = Field(
        min_length=1,
        max_length=MAX_OPTION_CHARS,
    )
    resolved_by: ResolvedBy
    # For a user's choice, saying so is enough.
    rationale: str = Field(
        min_length=1,
        max_length=MAX_DECISION_RATIONALE_CHARS,
    )

    @model_validator(mode="after")
    def _options_are_a_real_alternative(self) -> _Choice:
        """Reject fewer than two distinct options. The message says what to do, since a caller
        retrying past it tends to invent a second option nobody weighed, which is worse than
        recording no decision.
        """
        if len(self.options) < 2:
            raise ValueError(
                f"a decision states at least two options to choose between; got {list(self.options)!r}. "
                "If nothing else was genuinely weighed, delete this decision rather than inventing a "
                "second option to pass this check -- a value the question already states outright is "
                "not a decision at all and needs no `Decision` entry."
            )
        reject_repeats(self.options, what="decision option")
        return self

    @model_validator(mode="after")
    def _chosen_is_an_option(self) -> _Choice:
        """Reject a `chosen` that is not exactly one of `options`. Normalising case or whitespace
        would hide the mistake this catches.
        """
        if self.chosen not in self.options:
            raise ValueError(
                f"chosen {self.chosen!r} is not one of the stated options {list(self.options)!r}"
            )
        return self


# A choice id is a `spec_id` and an axis, 51 characters at most. An option id is an axis and a value
# such as `sector:120+130`.
MAX_SCOPE_ID_CHARS = 200
MAX_SCOPE_YEAR_SPANS = 50


class ScopeOptionState(StrictModel):
    """One option of a scope choice as Search offered it for the pinned part:
    its id, whether it can be served, the years a partial option covers and
    the reason code of a partial or unavailable one."""

    option_id: str = Field(max_length=MAX_SCOPE_ID_CHARS)
    status: OptionStatus
    years: tuple[tuple[int, int], ...] | None = Field(default=None, max_length=MAX_SCOPE_YEAR_SPANS)
    code: str | None = Field(default=None, max_length=MAX_SCOPE_ID_CHARS)


class DecisionScope(StrictModel):
    """The scope choice a scope decision states (`harness.plan.search.alternatives.AxisAlternatives`).

    `choice_id` names the choice and `axis` the axis it settles. `options`
    holds one state per `Decision.options` label, in the same order.
    `provenance` is how the choice came to hold its option, `"default"` when
    Search's default settled it, and `None` on a decision recorded without it.
    `line` says the decision's rationale is the plan card's line where the option
    a figure is counted on and the user's words part
    (`harness.agents.planner.submit.chain._provider_line`); the card shows it on the row.
    """

    choice_id: str = Field(max_length=MAX_SCOPE_ID_CHARS)
    axis: ScopeAxis
    options: tuple[ScopeOptionState, ...] = Field(max_length=MAX_DECISION_OPTIONS)
    provenance: Annotated[ChoiceProvenance | None, HASHED_WHEN_SET] = None
    line: Annotated[bool, HASHED_WHEN_SET] = Field(default=False, exclude_if=lambda line: not line)


# One caveat per aligned axis on which a calculation's inputs differ.
DifferenceCaveat = Literal["providers_differ", "bases_differ"]

# `derived_whole` is a whole compiled from its part. `scope_unpublished` is a figure counted
# otherwise than the user's words ask, because its dataset does not publish it that way.
DecisionCaveat = Literal[DifferenceCaveat, "derived_whole", "scope_unpublished"]

# A calculation states at most one caveat per axis its inputs differ on. A dataset requirement
# states one: `derived_whole` on a whole, `scope_unpublished` on any other.
MAX_REQUIREMENT_CAVEATS = len(get_args(DifferenceCaveat))


class Decision(_Choice):
    """One methodological choice the plan makes explicit."""

    fixes: DecisionFixes | None = Field(
        default=None,
    )
    # Set only on a decision `propose_plan` writes for a scope choice of a pinned source.
    scope: Annotated[DecisionScope | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda scope: scope is None
    )
    # Set only by `propose_plan`, and absent from `DecisionDraft`, so the planner cannot set it.
    # `rationale` says how the choice qualifies the answer.
    caveat: Annotated[DecisionCaveat | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda caveat: caveat is None
    )

    @model_validator(mode="after")
    def _scope_states_each_option(self) -> Decision:
        if self.scope is not None and len(self.scope.options) != len(self.options):
            raise ValueError(
                f"a scope decision states {len(self.scope.options)} option states for "
                f"{len(self.options)} options"
            )
        return self

    @property
    def active_option_id(self) -> str | None:
        if self.scope is None:
            return None
        return self.scope.options[self.options.index(self.chosen)].option_id


def search_pin_slot(spec_id: str) -> str:
    """The slot of the decision `propose_plan` writes for a pin of `spec_id`. Two pins never
    collide.
    """
    return f"source_{spec_id}"


def is_search_pin(decision: Decision) -> bool:
    fixes = decision.fixes
    return (
        fixes is not None
        and fixes.source_spec_id is not None
        and decision.slot == search_pin_slot(fixes.source_spec_id)
    )


def scope_choice_slot(spec_id: str, axis: ScopeAxis) -> str:
    """The slot of the decision `propose_plan` writes for the scope choice on `axis` of a pin of
    `spec_id`.
    """
    return f"scope_{axis}_{spec_id}"


def is_scope_choice(decision: Decision) -> bool:
    fixes = decision.fixes
    return (
        decision.scope is not None
        and fixes is not None
        and fixes.source_spec_id is not None
        and decision.slot == scope_choice_slot(fixes.source_spec_id, decision.scope.axis)
    )


def pin_slot_moves(origin: str, target: str) -> dict[str, str]:
    """Each slot `propose_plan` may write for a pin of `origin`, mapped to the one a pin of `target`
    takes, so a moved pin renames every decision code wrote for it.
    """
    moves = {search_pin_slot(origin): search_pin_slot(target)}
    for axis in get_args(ScopeAxis):
        moves[scope_choice_slot(origin, axis)] = scope_choice_slot(target, axis)
    return moves


# `source_spec_id` is absent: a pin needs no decision, and `propose_plan` writes the one a measure
# pin states.
FixedField = Literal[
    "period",
    "unit",
    "entities",
    "across",
    "measure",
    "stat_vars",
    "reduction",
    "group_by",
    "window_start",
    "window_end",
    "direction",
    "predicates",
    "axis",
    "denominator_scope",
    "change",
    "per_period",
    "limit",
]


# A decision fixing one of these alone chooses between the enum's values, each worded on the plan
# card by `FIXED_VALUE_WORDS`.
ENUM_FIXED_FIELDS: Mapping[str, type[StrEnum]] = {
    "stat_vars": StatVarReading,
    "reduction": Reduction,
    "direction": RankDirection,
    "denominator_scope": DenominatorScope,
    "change": GrowthChange,
}


class DecisionDraft(_Choice):
    """One methodological choice, as a proposal states it: the fields it fixes, by name."""

    # Empty for a rationale only.
    fixes: tuple[FixedField, ...] | None = Field(
        default=None,
        max_length=len(get_args(FixedField)),
    )

    @model_validator(mode="after")
    def _options_are_the_fields_values(self) -> DecisionDraft:
        """Reject an option that is no value of the one enum field this decision fixes, since the
        card has no words for it.
        """
        if self.fixes is None or len(self.fixes) != 1 or self.fixes[0] not in ENUM_FIXED_FIELDS:
            return self
        (field,) = self.fixes
        values = [value.value for value in ENUM_FIXED_FIELDS[field]]
        if unknown := [option for option in self.options if option not in values]:
            raise ValueError(
                f"decision {self.slot!r} fixes `{field}` alone, so each option is one of its "
                f"values {values!r}; replace {unknown!r}"
            )
        return self


def check_population_claims_are_cited(
    requirements: Iterable[EvidenceRequirement],
    decisions_by_slot: dict[str, Decision],
    shapes: Mapping[str, FrameShape],
) -> None:
    """Reject a pooled share that no cited decision fixes as 'pooled', where each member's figure
    could divide it instead.

    A share with no such figure, as of one country's GDP or of its rows, has no other scope to
    choose. A rank's `among` is not checked, since its input admits one value.
    """
    for requirement in requirements:
        if not (
            isinstance(requirement, ShareOfRequirement)
            and requirement.denominator_scope is DenominatorScope.POOLED
            and not requirement.pools_its_own_axis
        ):
            continue
        axes = key_phrases(requirement.axis)
        held = roles_keyed(shapes[requirement.denominator.input_id].roles, axes)
        if len(held) < len(axes) or any(role.single for role in held):
            continue
        cited = (decisions_by_slot[slot] for slot in requirement.decision_ids)
        if not any(
            decision.fixes is not None
            and decision.fixes.denominator_scope is DenominatorScope.POOLED
            for decision in cited
        ):
            raise RequirementRefusedError(
                f"{requirement.id!r} holds denominator_scope='pooled', a total over entities "
                "nobody named, but cites no decision whose `fixes` names `denominator_scope`; "
                "cite one",
                requirement_ids=[requirement.id],
            )


class FixDisagreement(NamedTuple):
    field: str
    fixed: Any
    stated: Any


def bound_fixes(requirement: EvidenceRequirement, decision: Decision) -> dict[str, Any]:
    """The values `decision` fixes that `requirement`, citing it, is held to. A field the
    requirement's kind does not declare is left out, and so is `source_spec_id`.
    """
    if decision.fixes is None:
        return {}
    return {
        field: fixed
        for field, fixed in decision.fixes
        if fixed is not None and declares(requirement, field) and field not in UNCHECKED_FIXES
    }


def fix_disagreements(
    requirement: EvidenceRequirement, decision: Decision
) -> list[FixDisagreement]:
    return [
        FixDisagreement(field, fixed, held(requirement, field))
        for field, fixed in bound_fixes(requirement, decision).items()
        if not same(fixed, stated(requirement, field))
    ]


def fixes_changes(
    before: DecisionFixes | None, after: DecisionFixes | None
) -> list[FixDisagreement]:
    """Each field `after` states differently from `before`: `fixed` is the value in `before`,
    `stated` the one in `after`.
    """
    empty = DecisionFixes()
    first, second = before or empty, after or empty
    return [
        FixDisagreement(field, getattr(first, field), getattr(second, field))
        for field in DecisionFixes.model_fields
        if not same(getattr(first, field), getattr(second, field))
    ]


def check_requirements_honour_their_decisions(
    requirements: Iterable[EvidenceRequirement], decisions_by_slot: Mapping[str, Decision]
) -> None:
    """Reject a requirement stating a value a decision it cites fixes otherwise."""
    for requirement in requirements:
        for slot in requirement.decision_ids:
            disagreements = fix_disagreements(requirement, decisions_by_slot[slot])
            if disagreements:
                field, fixed, stated = disagreements[0]
                raise RequirementRefusedError(
                    f"{requirement.id!r} states {field} {stated!r}, but the decision "
                    f"{slot!r} it cites fixes {fixed!r}",
                    requirement_ids=[requirement.id],
                )


def settle_decisions(
    drafts: Iterable[DecisionDraft], requirements: Sequence[EvidenceRequirement]
) -> list[Decision]:
    """Build each `Decision` from its draft, reading the fields it fixes off the requirements citing
    it, so the model never restates a value and the two cannot disagree.

    A field that no citing requirement states, or that they state differently, is dropped. The plan
    card then uses its default wording.
    """
    return [
        Decision(
            **draft.model_dump(exclude={"fixes"}),
            fixes=read_fixes(requirements, slot=draft.slot, fields=draft.fixes or ()),
        )
        for draft in drafts
    ]


def read_fixes(
    requirements: Sequence[EvidenceRequirement], *, slot: str, fields: Iterable[str]
) -> DecisionFixes | None:
    """The value of each of `fields` that the requirements citing `slot` agree on, or `None` when
    they agree on none.
    """
    citing = [requirement for requirement in requirements if slot in requirement.decision_ids]
    fixed: dict[str, Any] = {}
    for field in dict.fromkeys(fields):
        claimed = [stated(r, field) for r in citing if field in type(r).model_fields]
        if claimed and claimed[0] is not None and all(same(claimed[0], v) for v in claimed):
            fixed[field] = claimed[0]
    return DecisionFixes(**fixed) if fixed else None


class PlanStatus(TitlelessEnum):
    """Where a plan sits in the plan-approve-execute cycle.

    `DRAFT` is a plan whose decisions and requirements are recorded and whose
    workflow is not. `PENDING_APPROVAL` carries that workflow and awaits the
    user. `APPROVED` records the user's answer. No code sets `REJECTED`, which
    plans stored by earlier planners can carry; `harness.agents.planner.tools.declare_ready`
    refuses a plan holding it. `EXECUTING`,
    `COMPLETED` and `FAILED` belong to the run an approved plan starts: it
    completes when every step succeeds and every requirement is met, and fails
    when one is not.
    """

    DRAFT = "draft"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"


class ScopeWords(StrictModel):
    """The provider options the user's words name, as Search read the latest turn whose
    words name one (`harness.pipeline.stated_scope.TextReading.mentions`), which the plan card's
    lines are judged against (`harness.agents.planner.submit.alignment.bases.provider_records`).

    `summing` is the option Search read where those words sum the bilateral and
    multilateral lines (`harness.pipeline.stated_scope.StatedOption.sums_providers`), which a
    dataset reads as its own option counting core contributions; `None` otherwise.

    `total` is set where those words ask for a total (`TextReading.total`, "total US
    ODA"), which names a dataset's option counting core contributions as the figure's
    denominator, though Search reads no option from it.
    """

    mentions: tuple[Annotated[str, Field(max_length=MAX_SCOPE_ID_CHARS)], ...] = Field(
        default=(), max_length=MAX_SCOPE_MENTIONS
    )
    summing: str | None = Field(default=None, max_length=MAX_SCOPE_ID_CHARS)
    total: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False, exclude_if=lambda total: not total
    )


def is_code_written(decision: Decision) -> bool:
    """Whether `propose_plan` wrote `decision` itself. Admission rewrites these on every proposal."""
    return (
        decision.scope is not None
        or decision.caveat is not None
        or is_search_pin(decision)
        or (decision.fixes is not None and decision.fixes.prices is not None)
    )


def content_digest(item: StrictModel) -> str:
    """The digest of `item`'s whole content: canonical JSON (RFC 8785) under SHA-256."""
    return canonical_digest(item.model_dump(mode="json"))


class UnreadablePickError(ValueError):
    """A pick stored in a shape this release does not read. Read as no pick, it would let the replan
    change the plan unchecked, so every reader refuses it.
    """
