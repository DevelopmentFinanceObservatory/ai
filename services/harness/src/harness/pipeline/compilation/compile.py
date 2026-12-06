"""Compile a plan's translation into the workflow that runs it.

`compile_plan` is code, not judgement. It proves that every requirement the
plan states is carried out, exactly once, by an operation that repeats its
calculation fields (`planner.proof.mismatches`); checks each retrieval names
the source discovery selected for its own requirement; maps each operation to
a tool through the capability table; writes every tool argument itself -- a
column name from the frame grammar, an entity binding from the source's own
roles and values, a frame reference as a `Binding` -- and validates the
result against the live tool surface. It reports every issue it finds in one
pass, so a failed attempt comes back with all of them, and it returns a
`Workflow` only when it found none.

A retrieval is a legal terminal when its frame answers a question that asks
to see a level or a trend for named entities, carrying one series per entity
for a chart to draw: under `planner.plan.AnswerMode.SERIES` whether or not a
calculation reads it, and under `AnswerMode.COMPUTED` only when one does and
an ask names it in `Plan.answered`. Any terminal may also be read by another
operation. Those gates are the plan's own. `Plan._references_resolve`
rejects an unread dataset requirement under `AnswerMode.COMPUTED` before a
translation naming it as terminal ever reaches here, so this module states no
`answer_mode` check of its own, and its operation graph mirrors the requirement
graph the plan already validated. Nothing here reads a claim.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Any, Literal, NamedTuple

from dfo_analysis_engine.place_type import type_column
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.rolling import (
    PairingKeysUnstatedError,
    PopulationEmptyError,
    PopulationLevelColumnMissingError,
)
from dfo_analysis_engine.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, VALUE_COLUMN, normalize_role_keys
from pydantic import JsonValue, ValidationError, model_validator

from harness.pipeline.compilation.rolling import (
    GroupPopulation,
    OpSpecUnbuiltError,
    Root,
    anchor_groups,
    group_populations,
    rolling_ref,
    step_groups,
    window_overlay,
    with_population,
)
from harness.pipeline.compilation.shapes import (
    BREAKDOWN_CODE_SYSTEMS,
    ResolvedRole,
    ResolvedShape,
    breakdown_level,
    operation_inputs,
    retrieved_with_a_fixed_end,
    rolls,
    shapes_for,
    sum_unstated,
    unsummable_axes,
)
from harness.pipeline.compilation.unit_pairs import (
    Carried,
    Composed,
    DerivedUnit,
    Retrieved,
    frame_unit_source,
    paired_sides,
)
from harness.pipeline.evidence.check import (
    EvidenceIssue,
    UnitReading,
    check_evidence,
    errors,
    evidence_from_source,
    named_by_column,
    named_members,
    read_source_unit,
    read_unit_dcid,
)
from harness.pipeline.surface.arguments import (
    literal_argument_errors,
    op_spec_errors,
    undeclared_parameters,
    unusable_schema_reason,
    with_bound_population,
)
from harness.pipeline.surface.capabilities import (
    CAPABILITIES,
    SchemaDrift,
    ToolCapability,
    capabilities_for,
    schema_drift,
)
from harness.pipeline.surface.frame_columns import ROLLING_PARAMETER
from harness.pipeline.surface.tool_surface import ToolSchema, schema_hash_error
from harness.plan.model.plan import (
    Plan,
    entities_named,
    keeps_one_level,
    split_of,
    stated_names,
    stated_under,
    unknown_names,
)
from harness.plan.model.proof import mismatches
from harness.plan.model.requirements import (
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    Unit,
    opened_role,
    whole_on_source,
    whole_side,
)
from harness.plan.search.families import (
    FamilyOverlap,
    bound_codes,
    countries_apart,
    cuts_party_totals,
    entity_scopes_disjoint,
    family_overlap,
    pinned_stat_var,
    stat_var_reading,
)
from harness.plan.search.groups import (
    WHOLE_COLUMNS,
    WholeSide,
    named_by_part,
    open_side_column,
    parties_outside,
    party_class,
    source_whole_side,
)
from harness.plan.shapes.roles import (
    level_roles,
    open_on_whole_side,
    open_whole_side_reason,
    pooling_remedy,
    window_outside,
)
from harness.plan.shapes.rules import (
    PLACE_PHRASE,
    ValueKind,
    join_key_pairs,
    role_named,
    roles_named,
)
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    FilterOperation,
    GroupBy,
    GrowthOperation,
    JoinOperation,
    Operation,
    QuotientOfOperation,
    RankOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
    Translation,
)
from harness.plan.terms.records import (
    DenominatorScope,
    EntityIn,
    EvidenceIssueCode,
    GrowthChange,
    Period,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    RankAmong,
    RankDirection,
    Reduction,
    StatVarReading,
    StrictModel,
    ValueThreshold,
)
from harness.plan.terms.workflow import (
    ArtifactKind,
    Binding,
    EvidenceBinding,
    OpenEntityAxis,
    ResolvedEntity,
    SelectedSource,
    ToolId,
    Workflow,
    WorkflowStep,
)

logger = logging.getLogger(__name__)


class CompileIssueCode(StrEnum):
    """What stopped a translation from compiling."""

    DUPLICATE_ID = "duplicate_id"
    REQUIREMENT_UNKNOWN = "requirement_unknown"
    REQUIREMENT_UNSATISFIED = "requirement_unsatisfied"
    DUPLICATE_SATISFACTION = "duplicate_satisfaction"
    KIND_MISMATCH = "kind_mismatch"
    OPERATION_MISMATCH = "operation_mismatch"
    DANGLING_INPUT = "dangling_input"
    INPUT_IS_TERMINAL = "input_is_terminal"
    INPUT_SHAPE_UNSUPPORTED = "input_shape_unsupported"
    RANK_AXIS_REQUIRED = "rank_axis_required"
    # A rank stating no reduction over a retrieval that leaves a party open
    # which the rank neither keeps nor names, so each entity holds several
    # rows a period (`_Build._check_rank`).
    RANK_REDUCTION_REQUIRED = "rank_reduction_required"
    SHARE_AXIS_REQUIRED = "share_axis_required"
    SHARE_KEY_UNKNOWN = "share_key_unknown"
    QUOTIENT_AXIS_REQUIRED = "quotient_axis_required"
    QUOTIENT_KEY_UNKNOWN = "quotient_key_unknown"
    KEYS_DISJOINT = "keys_disjoint"
    CYCLE = "cycle"
    UNKNOWN_TERMINAL = "unknown_terminal"
    OPERATION_UNREACHABLE = "operation_unreachable"
    SOURCE_UNSELECTED = "source_unselected"
    SOURCE_NOT_DISCOVERED_FOR_REQUIREMENT = "source_not_discovered_for_requirement"
    SOURCE_PIN_VIOLATED = "source_pin_violated"
    SOURCE_UNUSABLE = "source_unusable"
    # A dataset requirement asks for a set's members and its source binds the
    # name as one entity or as the set's published total (`_MEMBERS_NOT_READ`),
    # which the planner repairs by naming the members or stating `across`.
    MEMBERS_NOT_READ = "members_not_read"
    SOURCE_WIDER_THAN_REQUIREMENT = "source_wider_than_requirement"
    WINDOW_OUTSIDE_PERIOD = "window_outside_period"
    ROLLING_NEEDS_OPEN_PERIOD = "rolling_needs_open_period"
    ROLLING_POPULATION_UNUSABLE = "rolling_population_unusable"
    # The newest year the data holds for a group of rolling steps is before the
    # one the plan's rolling years state, and the plan stated from it is
    # refused (`translator.tool`, which reads the newest year before approval).
    ROLLING_ANCHOR_BEHIND = "rolling_anchor_behind"
    ENTITY_REQUIRED = "entity_required"
    UNKNOWN_ENTITY = "unknown_entity"
    ENTITY_AMBIGUOUS = "entity_ambiguous"
    ENTITY_UNRESOLVED = "entity_unresolved"
    ENTITY_NOT_ON_FRAME = "entity_not_on_frame"
    DEGENERATE_SIDES = "degenerate_sides"
    SUM_SIDES_OVERLAP = "sum_sides_overlap"
    SUM_OVERLAP_UNDECIDED = "sum_overlap_undecided"
    FAMILY_UNSUMMABLE = "family_unsummable"
    SUM_UNITS_DIFFER = "sum_units_differ"
    SHARE_UNITS_DIFFER = "share_units_differ"
    # A share whose denominator shows it does not hold a party its numerator
    # names on a donor or recipient side (`_Build._check_share_holds_part`).
    SHARE_PART_OUTSIDE_WHOLE = "share_part_outside_whole"
    # A whole whose source Search derived summed over the side it opens with no sum
    # over it in the plan, or as one total with one (`_Build._check_whole_sum`).
    WHOLE_SUM_UNMATCHED = "whole_sum_unmatched"
    FRAME_UNITS_DIFFER = "frame_units_differ"
    FRAME_UNIT_UNBOUND = "frame_unit_unbound"
    FRAME_UNIT_FORMS_DIFFER = "frame_unit_forms_differ"
    FRAME_PRICE_BASES_DIFFER = "frame_price_bases_differ"
    FRAME_UNITS_IRRECONCILABLE = "frame_units_irreconcilable"
    PERIODS_DISJOINT = "periods_disjoint"
    NO_CAPABILITY = "no_capability"
    AMBIGUOUS_CAPABILITY = "ambiguous_capability"
    UNKNOWN_TOOL = "unknown_tool"
    BAD_TOOL_SCHEMA = "bad_tool_schema"
    CAPABILITY_SCHEMA_DRIFT = "capability_schema_drift"
    CAPABILITY_UNPINNED = "capability_unpinned"
    ARTIFACT_MISMATCH = "artifact_mismatch"
    # The engine refused rolling steps the compiler wrote itself (`_Build._populations`).
    ROLLING_STEPS_REFUSED = "rolling_steps_refused"
    BAD_ARGS = "bad_args"


class CompileIssue(StrictModel):
    """One reason a translation does not compile, and what it is about.

    `finding` is the evidence finding a `SOURCE_UNUSABLE` or `MEMBERS_NOT_READ`
    issue reports, when `check_evidence` found it.
    """

    code: CompileIssueCode
    reason: str
    operation_id: str | None = None
    requirement_id: str | None = None
    tool: ToolId | None = None
    finding: EvidenceIssueCode | None = None


# The evidence findings on a name asked for member by member that its source
# binds as one figure. The plan asked for the wrong reading, so on a requirement
# stating its own entities they compile to `MEMBERS_NOT_READ`, a repair the
# planner makes; on a whole, and for every other blocking finding, to
# `SOURCE_UNUSABLE`.
_MEMBERS_NOT_READ = frozenset(
    {EvidenceIssueCode.GROUP_READ_AS_ENTITY, EvidenceIssueCode.GROUP_READ_AS_TOTAL}
)


def _unusable_findings(
    findings: Sequence[EvidenceIssue],
) -> list[tuple[EvidenceIssueCode, str]]:
    """Each blocking evidence finding of one requirement as the code and detail
    of a `SOURCE_UNUSABLE` issue, in order. Every `ENTITY_MISSING` finding is
    joined into one at the place of the first, so the referral that closes on
    it names every entity the source lacks and one amendment can fix them all.
    """
    missing = [f.detail for f in findings if f.code is EvidenceIssueCode.ENTITY_MISSING]
    joined: list[tuple[EvidenceIssueCode, str]] = []
    for finding in findings:
        if finding.code is not EvidenceIssueCode.ENTITY_MISSING:
            joined.append((finding.code, finding.detail))
        elif missing:
            joined.append((finding.code, "; ".join(missing)))
            missing = []
    return joined


class CompileResult(StrictModel):
    """A workflow, or every issue that stopped one being built.

    `warnings` are evidence findings that do not block compiling -- a
    requirement the source could not confirm -- for the approval summary to
    carry.
    """

    workflow: Workflow | None = None
    issues: tuple[CompileIssue, ...] = ()
    warnings: tuple[EvidenceIssue, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether a workflow was built."""
        return self.workflow is not None

    @model_validator(mode="after")
    def _a_workflow_or_issues(self) -> CompileResult:
        if (self.workflow is None) == (not self.issues):
            raise ValueError("a compile result carries a workflow or issues, and exactly one")
        return self


def compile_plan(
    *,
    plan: Plan,
    translation: Translation,
    schemas: Mapping[str, ToolSchema],
    discovered: Mapping[str, SelectedSource],
    capabilities: Sequence[ToolCapability] = CAPABILITIES,
) -> CompileResult:
    """Compile `translation` against `plan`, the live `schemas`, and the discovered sources.

    Args:
        plan: The plan whose requirements the translation resolves.
        translation: The translator's proposal.
        schemas: The live tool surface, keyed by tool name.
        discovered: The source discovery recorded for this plan, keyed by
            *requirement id* -- the one source discovery selected for that
            requirement's retrieval.
        capabilities: The mapping table; the module default in production.

    Returns:
        A `CompileResult` carrying the workflow, or every issue found.
    """
    build = _Build(plan, translation, schemas, discovered, capabilities)
    build.run()
    # Sorted, like the steps, so that two translations naming the same
    # operations compile to the same workflow and so the same revision.
    warnings = tuple(sorted(build.warnings, key=_warning_key))
    if build.issues:
        return CompileResult(issues=tuple(build.issues), warnings=warnings)
    unbuilt = sorted(set(build.order) - set(build.steps))
    if unbuilt:
        # Every path that skips a step reports an issue first; reaching here
        # means one did not, which is a fault in this module.
        raise RuntimeError(f"no step was built for {unbuilt!r} and no issue explains why")
    workflow = build.workflow(warnings)
    # One population is written on every rolling step of a group. A group whose
    # steps disagree is a fault in this module, so it is raised here and not reported.
    anchor_groups(workflow)
    return CompileResult(workflow=workflow, warnings=warnings)


# What `_Build` writes for one step: its literal arguments and its bindings.
Arguments = tuple[dict[str, JsonValue], dict[str, Binding]]

# What a single-input chain rests on: the source discovery selected for its
# retrieval, and the dataset requirement that retrieval carries out.
Upstream = tuple[SelectedSource, DatasetRequirement]

# What a `population` rank does with the parties a column folds into each entity it
# ranks, by its reduction (`_Build._check_source_width`).
_RANK_FOLDS: Mapping[Reduction, str] = {
    Reduction.SUM: "sums them into",
    Reduction.MEAN: "averages them into",
    Reduction.MAX: "takes the largest of them for",
    Reduction.MIN: "takes the smallest of them for",
}

# Operations that read exactly one other operation, and so can be walked
# through to find the dataset requirement (or source) a chain rests on.
_SINGLE_INPUT = (AggregateOperation, GrowthOperation, RankOperation, FilterOperation)


class _Parties(NamedTuple):
    """The parties a frame still holds on the donor and recipient columns
    (`_Build._parties_behind`).

    `sources` is the source of each dataset requirement the frame rests on, by its
    id. `kept` holds, for each such requirement and donor or recipient column its
    source resolves entities on, the refs of those entities still on the frame.
    """

    sources: Mapping[str, SelectedSource]
    kept: Mapping[tuple[str, str], frozenset[str]]


def _wholes_and_parts(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> Iterator[tuple[DatasetRequirement, DatasetRequirement]]:
    """Each whole of `requirements_by_id` with its part, where it holds the part and
    the part is no whole itself; the one pairing every whole reader walks."""
    for whole in requirements_by_id.values():
        if not isinstance(whole, DatasetRequirement) or whole.whole_of is None:
            continue
        part = requirements_by_id.get(whole.whole_of.part)
        if isinstance(part, DatasetRequirement) and part.whole_of is None:
            yield whole, part


def wholes_on_their_sources(
    requirements_by_id: Mapping[str, EvidenceRequirement],
    discovered: Mapping[str, SelectedSource],
    *,
    summed: Collection[str],
) -> dict[str, DatasetRequirement]:
    """Each whole of `requirements_by_id` whose part it holds, read on the source
    `discovered` holds for it, by requirement id (`planner.plan.whole_on_source`).

    A whole with no source yet reads the side it opens open where `summed`
    names it, as the plan reads it.
    """
    return {
        whole.id: whole_on_source(
            whole,
            part,
            discovered.get(whole.id),
            summed=whole.id in summed,
            part_source=discovered.get(part.id),
        )
        for whole, part in _wholes_and_parts(requirements_by_id)
    }


def sources_named_by_parts(
    requirements_by_id: Mapping[str, EvidenceRequirement],
    sources: Mapping[str, SelectedSource],
) -> dict[str, SelectedSource]:
    """`sources`, by requirement id, with each whole's source viewed with its part's
    name facts (`compiler.sources.named_by_part`), so the whole reads the names it
    keeps from its part as the part's search bound them. A whole or part with no
    source stays as it is, and its names read on the whole's own source."""
    named = dict(sources)
    for whole, part in _wholes_and_parts(requirements_by_id):
        whole_source, part_source = sources.get(whole.id), sources.get(part.id)
        if whole_source is not None and part_source is not None and whole.whole_of is not None:
            named[whole.id] = named_by_part(
                whole_source, part_source, opened=whole_side(whole.whole_of.axis)
            )
    return named


class _Ratio(Enum):
    """The ratio a frame holds (`_Build._ratio_held`): a share, in `PERCENT_UNIT`; a
    relative growth, a fraction in `RELATIVE_CHANGE_UNIT`, or a change of one; or a rank
    position, which has no unit."""

    SHARE = "share"
    CHANGE = "change"
    UNITLESS = "unitless"


class _PerRowUnit(Enum):
    """A frame whose unit `_frame_unit` cannot know ahead: one per row or per series."""

    PER_ROW = "per_row"


@dataclass(frozen=True, slots=True)
class _StatVarPart:
    """The part of a composed unit a side declaring no unit gives: its StatVar."""

    stat_var: str


@dataclass(frozen=True, slots=True)
class _ComposedUnit:
    """The unit of a `quotient_of` result: each side's unit, or its StatVar when it declares none.

    A part is never `None`.
    """

    numerator: JsonValue | _StatVarPart
    denominator: JsonValue | _StatVarPart


# The unit cells of a frame, as `_frame_unit` reads them ahead of the fetch:
# one value, `None` when its source declares no unit, or a unit per row.
type FrameUnit = JsonValue | Literal[_PerRowUnit.PER_ROW]


class _Build:
    """One compilation's working state: what has been checked and what was built."""

    def __init__(
        self,
        plan: Plan,
        translation: Translation,
        schemas: Mapping[str, ToolSchema],
        discovered: Mapping[str, SelectedSource],
        capabilities: Sequence[ToolCapability],
    ) -> None:
        self.translation = translation
        self.schemas = schemas
        self.discovered = discovered
        self.capabilities = capabilities
        split = split_of(plan)
        # The wholes an aggregate `propose_plan` added sums the open side of, and the
        # parties each such aggregate keeps open, by its requirement id.
        self.summed = split.summed
        self.kept_open = split.kept_open
        # The wholes whose source and the plan's sum over it disagree (`_check_whole_sum`).
        self.unmatched: set[str] = set()
        stated = {r.id: r for r in plan.evidence_requirements}
        # The requirements as the plan states them, before each whole reads its part's
        # coverage (`_check_whole_sum`).
        self.plan_requirements = stated
        self.requirements: dict[str, EvidenceRequirement] = stated | wholes_on_their_sources(
            stated, discovered, summed=self.summed
        )
        # The sources the requirements' names are read on: a whole's viewed with its
        # part's name facts (`sources_named_by_parts`), stored as discovered (`workflow`).
        self.named = sources_named_by_parts(stated, discovered)
        self.whole_history = split.whole_history
        self.issues: list[CompileIssue] = []
        self.warnings: list[EvidenceIssue] = []
        self.operations: dict[str, Operation] = {}
        self.order: list[str] = []
        self.satisfied_by: dict[str, str] = {}
        self.sources: dict[str, SelectedSource] = {}
        self.shapes: dict[str, ResolvedShape] = {}
        self._retrieve_by_requirement: dict[str, str] = {}
        self._parties: dict[str, _Parties | None] = {}
        self.tools: dict[str, tuple[ToolCapability, ToolSchema]] = {}
        self.steps: dict[str, WorkflowStep] = {}

    def run(self) -> None:
        self._index_operations()
        self._check_requirements_satisfied()
        self._check_graph()
        self._check_sources()
        self._build_shapes()
        self._check_operations()
        self._check_source_width()
        self._check_capabilities()
        self._build_steps()
        # A whole whose source and sum disagree is proposed again before anything
        # reading it is judged (`_check_whole_sum`), so only its own issue stands.
        self.issues = [
            issue
            for issue in self.issues
            if issue.code is CompileIssueCode.WHOLE_SUM_UNMATCHED
            or issue.operation_id is None
            or not self._reads_unmatched(issue.operation_id)
        ]

    def workflow(self, warnings: tuple[EvidenceIssue, ...]) -> Workflow:
        """Build the workflow, every sequence of it in the canonical order `self.order` fixes."""
        retrieves = [
            op
            for op_id in self.order
            if isinstance(op := self.operations[op_id], RetrieveOperation)
        ]
        terminal = set(self.translation.terminal)
        return Workflow(
            steps=tuple(self.steps[op_id] for op_id in self.order),
            sources=tuple(self._stored_source(op) for op in retrieves),
            evidence_bindings=tuple(
                EvidenceBinding(
                    requirement_id=op.requirement_id,
                    step_id=op.id,
                    spec_id=self.sources[op.id].spec_id,
                )
                for op in retrieves
            ),
            terminal_steps=tuple(op_id for op_id in self.order if op_id in terminal),
            warnings=warnings,
        )

    def _stored_source(self, op: RetrieveOperation) -> SelectedSource:
        """The source the workflow stores for `op`: the one compile read, with a whole's
        name facts as discovery found them, since the view of its part's
        (`sources_named_by_parts`) is derived again by every reader."""
        source = self.sources[op.id]
        found = self.discovered.get(op.requirement_id)
        if found is None or self.named.get(op.requirement_id) is found:
            return source
        return source.model_copy(
            update={"bound_refs": found.bound_refs, "entity_refs": found.entity_refs}
        )

    # -- checks ------------------------------------------------------------------

    def _index_operations(self) -> None:
        """Index the operations by id, in canonical order rather than the translator's.

        Everything downstream that walks `self.operations` -- the topological
        sort above all -- inherits this order, so two translations naming the
        same operations in a different order compile to the same `Workflow`,
        and so to the same approved revision.
        """
        for operation in self.translation.operations:
            if operation.id in self.operations:
                self._issue(
                    CompileIssueCode.DUPLICATE_ID,
                    f"operation id {operation.id!r} is used more than once",
                    operation_id=operation.id,
                )
                continue
            self.operations[operation.id] = operation
        self.operations = dict(
            sorted(self.operations.items(), key=lambda item: _canonical_key(item[1]))
        )

    def _check_requirements_satisfied(self) -> None:
        """Reject a translation where a requirement is not carried out exactly once, rightly.

        Buckets every operation (not only retrievals) by the requirement it
        names: one named by no operation this plan's requirements admit is
        `requirement_unknown`; a requirement no operation names is
        `requirement_unsatisfied`; one named by several is
        `duplicate_satisfaction`. `self.satisfied_by` then maps each
        requirement carried out exactly once to that operation, and
        `planner.proof.mismatches` checks the two agree: a kind that does not
        correspond is `kind_mismatch`, any other disagreement is
        `operation_mismatch`, naming the differing fields.
        """
        satisfied: dict[str, list[str]] = {rid: [] for rid in self.requirements}
        for operation in self.operations.values():
            if operation.requirement_id not in self.requirements:
                self._issue(
                    CompileIssueCode.REQUIREMENT_UNKNOWN,
                    f"operation {operation.id!r} carries out {operation.requirement_id!r}, "
                    "which is not a requirement of this plan",
                    operation_id=operation.id,
                    requirement_id=operation.requirement_id,
                )
                continue
            satisfied[operation.requirement_id].append(operation.id)

        self.satisfied_by = {
            rid: op_ids[0] for rid, op_ids in satisfied.items() if len(op_ids) == 1
        }
        for rid, op_ids in satisfied.items():
            if not op_ids:
                self._issue(
                    CompileIssueCode.REQUIREMENT_UNSATISFIED,
                    f"no operation carries out requirement {rid!r}",
                    requirement_id=rid,
                )
            elif len(op_ids) > 1:
                self._issue(
                    CompileIssueCode.DUPLICATE_SATISFACTION,
                    f"requirement {rid!r} is carried out by {op_ids!r}; exactly one operation "
                    "carries out each requirement",
                    requirement_id=rid,
                )

        for rid, op_id in self.satisfied_by.items():
            requirement = self.requirements[rid]
            operation = self.operations[op_id]
            problems = mismatches(requirement, operation, self.satisfied_by)
            if problems == ["kind"]:
                self._issue(
                    CompileIssueCode.KIND_MISMATCH,
                    f"operation {op_id!r} is a {operation.kind.value!r}, which does not carry "
                    f"out requirement {rid!r}",
                    operation_id=op_id,
                    requirement_id=rid,
                )
            elif problems:
                self._issue(
                    CompileIssueCode.OPERATION_MISMATCH,
                    f"operation {op_id!r} disagrees with requirement {rid!r} on {problems!r}",
                    operation_id=op_id,
                    requirement_id=rid,
                )

    def _check_graph(self) -> None:
        for operation in self.operations.values():
            for input_id in operation_inputs(operation):
                if input_id not in self.operations:
                    self._issue(
                        CompileIssueCode.DANGLING_INPUT,
                        f"operation {operation.id!r} reads {input_id!r}, which is not an operation",
                        operation_id=operation.id,
                    )
                elif isinstance(self.operations[input_id], CompareOperation | JoinOperation):
                    # A comparison or a join is terminal by contract: each
                    # rests on two requirements, so no single requirement or
                    # source stands behind it for a reader to be checked
                    # against, and a join's own downstream need -- a per-key
                    # ratio -- is keyed share_of, not a further read of the join.
                    kind = self.operations[input_id].kind.value
                    self._issue(
                        CompileIssueCode.INPUT_IS_TERMINAL,
                        f"operation {operation.id!r} reads the {kind} {input_id!r}; a {kind} "
                        "answers the question and feeds no further operation",
                        operation_id=operation.id,
                    )
        self.order = self._topological_order()
        known = set(self.operations)
        # A terminal another operation reads is legal, since an ask the plan
        # answers with that requirement's result (`Plan.answered`) gets it.
        for terminal in self.translation.terminal:
            if terminal not in known:
                self._issue(
                    CompileIssueCode.UNKNOWN_TERMINAL,
                    f"terminal {terminal!r} is not an operation",
                    operation_id=terminal,
                )
        reachable = self._reachable_from_terminals()
        for op_id in self.operations:
            if op_id not in reachable:
                self._issue(
                    CompileIssueCode.OPERATION_UNREACHABLE,
                    f"operation {op_id!r} feeds none of the terminal operations",
                    operation_id=op_id,
                )

    def _check_sources(self) -> None:
        for operation in self._retrieves():
            requirement = self.requirements.get(operation.requirement_id)
            if operation.spec_id is None:
                self._issue(
                    CompileIssueCode.SOURCE_UNSELECTED,
                    f"operation {operation.id!r} names no spec_id; discover a source first",
                    operation_id=operation.id,
                    requirement_id=operation.requirement_id,
                )
                continue
            source = self.named.get(operation.requirement_id)
            if source is None or source.spec_id != operation.spec_id:
                self._issue(
                    CompileIssueCode.SOURCE_NOT_DISCOVERED_FOR_REQUIREMENT,
                    f"operation {operation.id!r} names spec_id {operation.spec_id!r} for "
                    f"requirement {operation.requirement_id!r}, which discovery did not record "
                    "for it",
                    operation_id=operation.id,
                    requirement_id=operation.requirement_id,
                )
                continue
            if (
                isinstance(requirement, DatasetRequirement)
                and requirement.source_spec_id is not None
                and requirement.source_spec_id != operation.spec_id
            ):
                self._issue(
                    CompileIssueCode.SOURCE_PIN_VIOLATED,
                    f"requirement {requirement.id!r} pins source {requirement.source_spec_id!r}, "
                    f"but operation {operation.id!r} names {operation.spec_id!r}",
                    operation_id=operation.id,
                    requirement_id=requirement.id,
                )
                continue
            if not isinstance(requirement, DatasetRequirement):
                # A retrieval of a derived requirement is already `kind_mismatch`.
                self.sources[operation.id] = source
                continue
            # The reading is settled here, before shapes count measures from it
            # and before the retrieval's arguments are written, so the
            # approved workflow's source states it and who set it. A breakdown
            # is read separately: `get_data` refuses it beside a summed family.
            requested = (
                StatVarReading.SEPARATE
                if requirement.breakdown is not None
                else requirement.stat_vars
            )
            source = stat_var_reading(source, requested)
            self.sources[operation.id] = source
            self._check_summable(operation, requirement, source)
            self._check_breakdown(operation, requirement, source)
            self._check_whole_sum(operation, requirement, source)
            findings = check_evidence(requirement, evidence_from_source(source))
            stated = self.plan_requirements.get(requirement.id)
            # A whole's entities are its part's (`harness.plan.model.plan.whole_read`), so
            # the planner has no entities on it to repair.
            own_entities = not (isinstance(stated, DatasetRequirement) and stated.whole_of)
            for code, detail in _unusable_findings(errors(findings)):
                served = f"source {source.spec_id} cannot serve requirement {requirement.id!r}"
                if code in _MEMBERS_NOT_READ and own_entities:
                    # The finding names the entity first, so a reader cutting the
                    # reason keeps which name failed.
                    self._issue(
                        CompileIssueCode.MEMBERS_NOT_READ,
                        f"{detail}, so {served}",
                        operation_id=operation.id,
                        requirement_id=requirement.id,
                        finding=code,
                    )
                    continue
                self._issue(
                    CompileIssueCode.SOURCE_UNUSABLE,
                    f"{served}: {detail}",
                    operation_id=operation.id,
                    requirement_id=requirement.id,
                    finding=code,
                )
            self.warnings.extend(f for f in findings if f not in errors(findings))

    def _check_whole_sum(
        self, operation: RetrieveOperation, requirement: DatasetRequirement, source: SelectedSource
    ) -> None:
        """Report a whole whose source and the plan's sum over it disagree.

        `propose_plan` adds an aggregate summing the side a whole opens exactly
        where Search's compile of the whole leaves that side open
        (`planner.plan.WholeSum`), and the source states the same in its open
        entity axes (`compiler.sources.open_side_column`), which every answer for
        the whole's spec_id carries. A source leaving the side open with no sum
        would hand every reader one row per party there, and a sum over a source
        binding the side would read a plan admitted against another source. A
        source whose axes were never read says neither, so it is refused too.
        Proposing the plan again derives the sum from the source, so every
        other issue on a step reading the whole waits for that
        (`_reads_unmatched`).
        """
        stated = self.plan_requirements.get(requirement.id)
        if not isinstance(stated, DatasetRequirement) or stated.whole_of is None:
            return
        part = self.plan_requirements.get(stated.whole_of.part)
        if not isinstance(part, DatasetRequirement):
            return
        role = opened_role(stated, part)
        if role is None:
            return
        unread = source.open_entity_axes is None
        open_side = open_side_column(source.open_entity_axes, role) is not None
        summed = requirement.id in self.summed
        if open_side == summed and not unread:
            return
        held = (
            "states no open entity axes"
            if unread
            else "leaves every party open"
            if open_side
            else "binds one total"
        )
        plan = "a sum over it" if summed else "no sum over it"
        self.unmatched.add(requirement.id)
        self._issue(
            CompileIssueCode.WHOLE_SUM_UNMATCHED,
            f"whole {requirement.id!r} reads source {source.spec_id}, which {held} on the "
            f"{role} side it opens, and the plan holds {plan}; propose the plan again so the "
            "whole is read as its source serves it",
            operation_id=operation.id,
            requirement_id=requirement.id,
        )

    def _check_summable(
        self, operation: RetrieveOperation, requirement: DatasetRequirement, source: SelectedSource
    ) -> None:
        """Report a family read summed over an axis apis may not sum over.

        `stat_var_reading` reads a family summed by the rule only when every
        open axis is summable, but the plan may ask for `sum` over any family;
        `get_data` would refuse that retrieval `rollup_not_summable`. A family
        with no open axis is summable only where its source states the mint
        adds its components (`sum_unstated`), so one stating neither is refused
        too.
        """
        if source.stat_var_reading is not StatVarReading.SUM:
            return
        if sum_unstated(source):
            self._issue(
                CompileIssueCode.FAMILY_UNSUMMABLE,
                f"requirement {requirement.id!r} reads source {source.spec_id}'s family summed "
                "(stat_vars='sum'), but the source states no axis its StatVars vary along and "
                "no sum of its components, so they cannot be summed; read a measure whose "
                "source binds one StatVar, or read this one separately (stat_vars='separate')",
                operation_id=operation.id,
                requirement_id=requirement.id,
            )
            return
        axes = unsummable_axes(source)
        if not axes:
            return
        one_value = "one value for it" if len(axes) == 1 else "one value for each"
        self._issue(
            CompileIssueCode.FAMILY_UNSUMMABLE,
            f"requirement {requirement.id!r} reads source {source.spec_id}'s family summed "
            f"(stat_vars='sum'), but it cannot be summed over {', '.join(axes)}; read it "
            f"separately (stat_vars='separate') or have the question name {one_value}",
            operation_id=operation.id,
            requirement_id=requirement.id,
        )

    def _check_breakdown(
        self, operation: RetrieveOperation, requirement: DatasetRequirement, source: SelectedSource
    ) -> None:
        """Report a breakdown by a code system the source's family does not vary along,
        or one whose level the named codes' paths do not settle.

        `get_data` sums the family within each code of the breakdown's code
        system, so a source whose members state no value on it has no codes
        to break its total down by. The level read is set by the codes the
        source names (`compiler.shapes.breakdown_level`), so a named code
        the graph holds no path to leaves no level to retrieve at. A read
        of the hierarchy that failed never reaches compile:
        `propose_operations` answers it `surface_unavailable`.
        """
        if requirement.breakdown is None:
            return
        code_system = BREAKDOWN_CODE_SYSTEMS[requirement.breakdown.dimension]
        if not any(axis.property == code_system for axis in source.open_axes):
            detail = (
                f"its StatVars do not vary by {requirement.breakdown.dimension.value} "
                f"({code_system}), so it has no breakdown by it"
            )
        elif breakdown_level(requirement.breakdown, source) is None:
            unread = [
                code for code in bound_codes(source, code_system) if not source.code_paths.get(code)
            ]
            detail = (
                f"the {code_system} hierarchy holds no path to {', '.join(unread)}, "
                "so no level of its breakdown is known"
            )
        else:
            return
        self._issue(
            CompileIssueCode.SOURCE_UNUSABLE,
            f"source {source.spec_id} cannot serve requirement {requirement.id!r}: {detail}",
            operation_id=operation.id,
            requirement_id=requirement.id,
        )

    def _build_shapes(self) -> None:
        """Resolve one `ResolvedShape` per operation, reporting `INPUT_SHAPE_UNSUPPORTED` on a refusal.

        Drives `compiler.shapes.shapes_for` over `self.operations` in
        `self.order`, with `self.sources` for the source behind each
        retrieval. Also indexes `self._retrieve_by_requirement`, which every
        `_upstream`-family lookup below uses to walk from a shape's own
        `roots` back to the retrieval that produced it.
        """
        self._retrieve_by_requirement = {op.requirement_id: op.id for op in self._retrieves()}
        self.shapes, reasons = shapes_for(
            self.operations,
            requirements=self.requirements,
            sources=self.sources,
            order=self.order,
            whole_history=self.whole_history,
            kept_open=self.kept_open,
        )
        for reason in reasons:
            operation_id, _, detail = reason.partition(": ")
            self._issue(CompileIssueCode.INPUT_SHAPE_UNSUPPORTED, detail, operation_id=operation_id)

    def _check_operations(self) -> None:
        for operation in self.operations.values():
            if isinstance(operation, RetrieveOperation):
                continue
            if isinstance(operation, AggregateOperation):
                self._check_aggregate(operation)
            elif isinstance(operation, GrowthOperation):
                self._check_growth(operation)
            elif isinstance(operation, CompareOperation):
                self._check_two_sided(
                    operation.id,
                    operation.left,
                    operation.right,
                    any_units=paired_sides(operation) is None,
                )
            elif isinstance(operation, SumOfOperation):
                self._check_two_sided(
                    operation.id,
                    operation.left,
                    operation.right,
                    any_units=paired_sides(operation) is None,
                )
                self._check_sum_of(operation)
            elif isinstance(operation, RankOperation):
                self._check_rank(operation)
            elif isinstance(operation, ShareOfOperation):
                self._check_two_sided(
                    operation.id,
                    operation.numerator,
                    operation.denominator,
                    keyed=_keyed_axes(operation),
                    any_units=paired_sides(operation) is None,
                )
                self._check_key_axes(operation)
                self._check_share_holds_part(operation)
                self._check_ratio_sides(operation)
            elif isinstance(operation, QuotientOfOperation):
                self._check_two_sided(
                    operation.id,
                    operation.numerator,
                    operation.denominator,
                    keyed=_keyed_axes(operation),
                    any_units=paired_sides(operation) is None,
                )
                self._check_key_axes(operation)
                self._check_quotient_parts(operation)
                self._check_ratio_sides(operation)
            elif isinstance(operation, JoinOperation):
                self._check_join_keys_overlap(operation)
                self._check_join_keys_unique(operation)
            else:
                self._check_filter(operation)
            self._check_rolling_reads_open_periods(operation)

    def _check_rolling_reads_open_periods(self, operation: Operation) -> None:
        """Report `ROLLING_NEEDS_OPEN_PERIOD` for a rolling operation over a dataset with a fixed end.

        A dataset retrieved over fixed years never holds a later one, so a
        period that follows the newest data would stop at the plan's own end
        year. `planner.plan` refuses such a plan. This check covers a translation
        whose operation rolls where its requirement does not, and an
        approved source whose identity's `requested_window` states an end
        year, as Search may answer "since 2015" with one. A window of kind
        `all`, or a range with no end year, reaches every later year.
        """
        if not rolls(operation):
            return
        for requirement_id in sorted(self._root_requirement_ids(operation.id)):
            requirement = self.requirements.get(requirement_id)
            if not isinstance(requirement, DatasetRequirement):
                continue
            if not retrieved_with_a_fixed_end(requirement, self._source_of(requirement_id)):
                continue
            self._issue(
                CompileIssueCode.ROLLING_NEEDS_OPEN_PERIOD,
                f"operation {operation.id!r} states a period that follows the newest data, "
                f"over requirement {requirement.id!r}, retrieved with a fixed end year",
                operation_id=operation.id,
                requirement_id=requirement.id,
            )

    def _check_growth(self, operation: GrowthOperation) -> None:
        """Report `WINDOW_OUTSIDE_PERIOD` for a window reaching past the years its input holds.

        The input's shape holds them. A retrieval's years start at its
        dataset's first year on record for a whole-history read, as the plan's
        shape rule reads it (`planner.shapes.window_outside`).
        """
        requirement = self._requirement_upstream(operation.input)
        upstream = self.shapes.get(operation.input)
        if requirement is None or upstream is None:
            return
        window = Period(start=operation.window_start, end=operation.window_end)
        outside = window_outside(upstream.shape, window)
        if outside is not None:
            self._issue(
                CompileIssueCode.WINDOW_OUTSIDE_PERIOD,
                f"operation {operation.id!r}'s {outside}",
                operation_id=operation.id,
                requirement_id=requirement.id,
            )

    def _check_aggregate(self, operation: AggregateOperation) -> None:
        if GroupBy.ENTITY not in operation.group_by:
            return
        source = self._source_upstream(operation.input)
        if source is not None and not source.entities and not self._states_across(operation.input):
            self._issue(
                CompileIssueCode.ENTITY_UNRESOLVED,
                f"operation {operation.id!r} groups by entity, but source {source.spec_id} "
                "resolves no entity columns to group by",
                operation_id=operation.id,
            )

    def _check_sum_of(self, operation: SumOfOperation) -> None:
        """Report a sum whose sides could count one flow twice, or add different units.

        Each side is read as the full set of retrievals its shape rests on,
        so a side that is itself a sum is checked through to its sources.
        `SUM_SIDES_OVERLAP` when a source behind one side reads the same
        definition as a source behind the other, they elected a StatVar
        in common, or one's StatVar family holds the other's, and the
        entities they bind do not keep their rows apart: the sum would add
        some values to themselves. `SUM_OVERLAP_UNDECIDED` when a side
        lists no members and the two identities cannot show the families
        apart (`compiler.sources.family_overlap`). Whether two
        distinct sources are additive is a methodological fact the plan's
        decisions state, not one code can check. `SUM_UNITS_DIFFER` when the
        dataset requirements behind the sum do not all state the same unit,
        including one stating a unit and another not: the currency and price
        basis sit in the StatVar's identity, where analysis-mcp's own unit
        check does not see them.
        """
        left_roots = self._root_requirement_ids(operation.left.input)
        right_roots = self._root_requirement_ids(operation.right.input)
        found = {
            overlap
            for left_id in left_roots
            for right_id in right_roots
            if (overlap := self._sources_overlap(left_id, right_id)) is not None
        }
        if overlaps := sorted(
            what for code, what in found if code is CompileIssueCode.SUM_SIDES_OVERLAP
        ):
            self._issue(
                CompileIssueCode.SUM_SIDES_OVERLAP,
                f"operation {operation.id!r} adds two sides that both read "
                f"{'; '.join(overlaps)}, so the sum would count those values twice",
                operation_id=operation.id,
            )
        if undecided := sorted(
            what for code, what in found if code is CompileIssueCode.SUM_OVERLAP_UNDECIDED
        ):
            self._issue(
                CompileIssueCode.SUM_OVERLAP_UNDECIDED,
                f"operation {operation.id!r} adds {'; '.join(undecided)}, and the search "
                "results cannot rule out a StatVar both families hold, so the sum could count "
                "those values twice",
                operation_id=operation.id,
            )
        roots = [
            requirement
            for requirement_id in sorted({*left_roots, *right_roots})
            if isinstance(requirement := self.requirements.get(requirement_id), DatasetRequirement)
        ]
        if len({requirement.unit for requirement in roots}) > 1:
            stated = ", ".join(
                f"requirement {requirement.id!r} ({_unit_words(requirement)})"
                for requirement in roots
            )
            self._issue(
                CompileIssueCode.SUM_UNITS_DIFFER,
                f"operation {operation.id!r} adds {stated}; a sum needs every side in one "
                "currency and price basis",
                operation_id=operation.id,
            )

    def _sources_overlap(self, left_id: str, right_id: str) -> tuple[CompileIssueCode, str] | None:
        """What the sources two requirements' retrievals selected read in common, if anything.

        Nothing when the entities they bind keep their rows apart
        (`compiler.sources.entity_scopes_disjoint`), whatever StatVars they share.

        `SUM_SIDES_OVERLAP` with what both read when they share a definition
        or a member digest, or one family holds the other, decided from the
        two identities (`compiler.sources.family_overlap`):
        `SUM_OVERLAP_UNDECIDED`, with the two definitions, when they cannot
        show the families apart.
        """
        left = self._source_of(left_id)
        right = self._source_of(right_id)
        if left is None or right is None or entity_scopes_disjoint(left, right):
            return None
        if left.spec_id == right.spec_id:
            return CompileIssueCode.SUM_SIDES_OVERLAP, f"definition {left.spec_id}"
        if left.shape_member_digest is not None and (
            left.shape_member_digest == right.shape_member_digest
        ):
            return (
                CompileIssueCode.SUM_SIDES_OVERLAP,
                f"StatVar family with member digest {left.shape_member_digest}",
            )
        return _family_overlap_issue(left, right)

    def _check_rank(self, operation: RankOperation) -> None:
        source = self._source_upstream(operation.input)
        if source is not None and not source.entities and not self._states_across(operation.input):
            self._issue(
                CompileIssueCode.ENTITY_UNRESOLVED,
                f"operation {operation.id!r} ranks entities, but source {source.spec_id} "
                "resolves no entity columns to rank by",
                operation_id=operation.id,
            )
        upstream = self.shapes.get(operation.input)
        if upstream is not None and operation.axis is None and len(upstream.shape.roles) > 1:
            names = _axis_phrases(upstream.columns)
            self._issue(
                CompileIssueCode.RANK_AXIS_REQUIRED,
                f"operation {operation.id!r} ranks a frame carrying several roles {names!r} and "
                "names no axis; say which one to rank on",
                operation_id=operation.id,
            )
        if operation.reduction is not None or upstream is None:
            return
        several = _roles_several(operation, upstream)
        if several:
            self._issue(
                CompileIssueCode.RANK_REDUCTION_REQUIRED,
                f"operation {operation.id!r} ranks {operation.input!r}, whose "
                f"{', '.join(map(repr, several))} also holds several parties; each entity holds "
                "one row per party there in each period, so it has no single value to rank on "
                "without a reduction",
                operation_id=operation.id,
                requirement_id=operation.requirement_id,
            )
            return
        unkept = self._open_axes_unkept(operation.input, upstream)
        if unkept:
            columns = ", ".join(repr(axis.column) for axis in unkept)
            self._issue(
                CompileIssueCode.RANK_REDUCTION_REQUIRED,
                f"operation {operation.id!r} ranks {operation.input!r}, whose source also "
                f"leaves {columns} open over several members, a party the plan neither names "
                "nor states in `across`; each entity holds one row per member of it in each "
                "period, so it has no single value to rank on without a reduction",
                operation_id=operation.id,
                requirement_id=operation.requirement_id,
            )

    def _open_axes_unkept(self, op_id: str, read: ResolvedShape) -> list[OpenEntityAxis]:
        """The open axes of the retrieval `op_id` reads through filters that `read` keeps no column of.

        A retrieval returns a row for each member of every axis its source
        leaves open, while its shape keeps only the columns its requirement
        names or covers with `across` (`compiler.shapes`). An open axis
        outside those, holding several members or an uncounted number,
        repeats each kept entity once per member of it. Empty when `op_id`
        reads no retrieval through filters alone, since an aggregate, a growth
        or a two-sided step leaves one row per key.
        """
        retrieve_id = self._through_filters(op_id)
        source = self.sources.get(retrieve_id)
        if not isinstance(self.operations.get(retrieve_id), RetrieveOperation) or source is None:
            return []
        kept = {role.column for role in read.columns}
        return [
            axis
            for axis in source.open_entity_axes or ()
            if axis.column not in kept and axis.member_count != 1
        ]

    def _check_key_axes(self, operation: ShareOfOperation | QuotientOfOperation) -> None:
        """Report a side whose key cannot resolve to a literal column.

        `SHARE_KEY_UNKNOWN` for a share, `QUOTIENT_KEY_UNKNOWN` for a quotient.

        Each side is looked up under the phrase `_keyed_axes` keys it by.
        `planner.shapes.rejects` refuses the same fact at the shape level
        (`INPUT_SHAPE_UNSUPPORTED`, by plan-vocabulary role phrase); this
        states it at the column-resolution level `_key_arguments` depends
        on.

        With no `axis` at all, `_check_needs_axis` takes over: an un-keyed
        division still has to make sense on its own terms. With both sides
        keyed, `_check_keys_overlap` reads the members the two keys hold.
        """
        if operation.axis is None:
            self._check_needs_axis(operation)
            return
        self._check_keys_overlap(operation)
        sides = (("numerator", operation.numerator), ("denominator", operation.denominator))
        for (name, side), axis in zip(sides, _keyed_axes(operation), strict=True):
            resolved = self.shapes.get(side.input)
            if axis is None or resolved is None:
                continue
            if role_named(resolved.columns, axis) is not None:
                continue
            roles = _axis_phrases(resolved.columns)
            self._issue(
                CompileIssueCode.SHARE_KEY_UNKNOWN
                if isinstance(operation, ShareOfOperation)
                else CompileIssueCode.QUOTIENT_KEY_UNKNOWN,
                f"operation {operation.id!r} keys its {name} by {axis!r}, which the {name}'s "
                f"own frame does not carry; its roles are {roles!r}",
                operation_id=operation.id,
            )

    def _check_keys_overlap(self, operation: ShareOfOperation | QuotientOfOperation) -> None:
        """Report `KEYS_DISJOINT` when two keyed sides hold no entity in common.

        A division keyed on both sides pairs each numerator key with the
        denominator's entry for the same entity, so two key columns sharing
        none pair nothing (`quotient_of_no_key_matched`). Each side's members
        are the refs its source resolves under its key column that still
        reach the side (`_key_members`). A side whose key column is open, or
        whose members cannot be read, is left to analysis-mcp.
        """
        numerator_axis, denominator_axis = _keyed_axes(operation)
        if numerator_axis is None or denominator_axis is None:
            return
        numerator = self._key_members(operation.numerator, numerator_axis)
        denominator = self._key_members(operation.denominator, denominator_axis)
        if not numerator or not denominator or numerator.keys() & denominator.keys():
            return
        self._issue(
            CompileIssueCode.KEYS_DISJOINT,
            f"operation {operation.id!r} divides key by key, and its numerator holds "
            f"{sorted(numerator.values())!r} under {numerator_axis!r} while its denominator "
            f"holds {sorted(denominator.values())!r} under {denominator_axis!r}: no entity is "
            "on both sides, so nothing would be divided",
            operation_id=operation.id,
        )

    def _key_members(self, side: Side, axis: str) -> dict[str, str]:
        """The label of each entity `side` holds under the column `axis` keys it by, by ref.

        Empty when the key resolves to no column, the column is open, or its
        source is missing. The members are those the column's source
        resolves, narrowed by any upstream filter (`_retained_labels`) and by
        the entity the side itself names.
        """
        role = self._key_column(side, axis)
        return {} if role is None else self._column_members(side.input, role, side=side)

    def _column_members(
        self, op_id: str, role: ResolvedRole, *, side: Side | None = None
    ) -> dict[str, str]:
        """The label of each entity the frame at `op_id` holds under `role`'s column, by ref.

        Empty when the column is open or its source is missing. The members
        are those the column's source resolves, narrowed by any upstream
        filter (`_retained_labels`) and by the entity `side`, when given,
        names.
        """
        source = self._role_source(role)
        if role.open or source is None:
            return {}
        retained = self._retained_labels(op_id, role)
        if side is not None:
            retained = _narrowed_by_side(side, role, source, retained)
        return {
            entity.ref: entity.label
            for entity in source.entities
            if entity.role == role.column and entity.label.casefold() in retained
        }

    def _check_join_keys_overlap(self, operation: JoinOperation) -> None:
        """Report `KEYS_DISJOINT` when a join key's two columns hold no entity in common.

        analysis-mcp matches a key pair by value (`planner.shapes.join_key_pairs`),
        so WHO's Kenya on `observationAbout` against CRS's Uganda on
        `destination` matches no row. Each side's members are the refs its
        source resolves under the key column that still reach the join
        (`_column_members`). An open column, or one whose members cannot be
        read, is left to analysis-mcp.
        """
        left = self.shapes.get(operation.left)
        right = self.shapes.get(operation.right)
        if left is None or right is None:
            return
        for left_role, right_role in join_key_pairs(left.columns, right.columns):
            if left_role.breakdown:
                continue
            held = self._column_members(operation.left, left_role)
            other = self._column_members(operation.right, right_role)
            if not held or not other or held.keys() & other.keys():
                continue
            self._issue(
                CompileIssueCode.KEYS_DISJOINT,
                f"operation {operation.id!r} joins key by key, and its left side holds "
                f"{sorted(held.values())!r} under {left_role.column!r} while its right side "
                f"holds {sorted(other.values())!r} under {right_role.column!r}: no entity is on "
                "both sides, so the join would match no row",
                operation_id=operation.id,
            )
            return

    def _check_join_keys_unique(self, operation: JoinOperation) -> None:
        """Report `INPUT_SHAPE_UNSUPPORTED` when a side holds several entities on a column outside its keys.

        analysis-mcp joins one row per key on each side, and refuses a key
        that repeats (`role_ambiguous`). `planner.shapes.rejects` refuses a
        breakdown or an open party outside the keys. It cannot refuse a named
        role, since the plan does not count the entities it names. Here the
        resolved members do (`_column_members`): Germany and France as
        donors beside Kenya as recipient, joined on the recipient alone,
        repeat each key twice.
        """
        left = self.shapes.get(operation.left)
        right = self.shapes.get(operation.right)
        if left is None or right is None:
            return
        pairs = join_key_pairs(left.columns, right.columns)
        if not pairs:
            return
        sides = (
            (operation.left, left, [key for key, _ in pairs]),
            (operation.right, right, [key for _, key in pairs]),
        )
        for op_id, resolved, keys in sides:
            for role in resolved.columns:
                if role.breakdown or role.open or any(role is key for key in keys):
                    continue
                members = self._column_members(op_id, role)
                if len(members) < 2:
                    continue
                self._issue(
                    CompileIssueCode.INPUT_SHAPE_UNSUPPORTED,
                    f"operation {operation.id!r} joins one row per key on each side, and "
                    f"{op_id!r} holds {sorted(members.values())!r} under {role.column!r} beside "
                    "its keys, so each key repeats once per member; keep one of them, with a "
                    "`filter` or in its requirement's `entities`, or name the same entities "
                    "under that role on the other side's requirement so the join keys on it too",
                    operation_id=operation.id,
                )
                return

    def _check_needs_axis(self, operation: ShareOfOperation | QuotientOfOperation) -> None:
        """Report an un-keyed numerator that still carries several members.

        `SHARE_AXIS_REQUIRED` for a share, `QUOTIENT_AXIS_REQUIRED` for a
        quotient.

        `numerator.entity` narrows a whole side to one series by itself, so
        this reads only a numerator left unnarrowed that way. It counts the
        members the numerator's own chain still carries under each role
        (`_retained_member_count`), after any upstream filter, and not the
        role dimensions: a numerator can carry one column, `observationAbout`
        say, and still hold several members under it. A numerator filtered
        down to one entity needs no axis.

        Left with more than one, an un-keyed division sums every member into
        one figure for nobody in particular. Over an equally un-keyed
        denominator of the same members a share is 1 at every period. Naming
        an axis lets the numerator answer for each member.
        """
        if operation.numerator.entity is not None:
            return
        numerator = self.shapes.get(operation.numerator.input)
        if numerator is None:
            return
        pooled = [
            role
            for role in numerator.columns
            if self._retained_member_count(operation.numerator.input, role) > 1
        ]
        if not pooled:
            return
        roles = _axis_phrases(pooled)
        code, verb, noun = (
            (CompileIssueCode.SHARE_AXIS_REQUIRED, "shares", "share")
            if isinstance(operation, ShareOfOperation)
            else (CompileIssueCode.QUOTIENT_AXIS_REQUIRED, "divides", "quotient")
        )
        self._issue(
            code,
            f"operation {operation.id!r} {verb} a frame with no axis, but its numerator still "
            f"carries several members under {roles!r}; name one to key the {noun} on",
            operation_id=operation.id,
        )

    def _check_ratio_sides(self, operation: ShareOfOperation | QuotientOfOperation) -> None:
        """Report `FRAME_UNIT_UNBOUND` for the first side of a `share_of` or `quotient_of`
        that holds a ratio already (`_ratio_held`): a share, or a relative growth in
        `RELATIVE_CHANGE_UNIT` or a change of one. Neither is an amount to
        divide, so analysis-mcp refuses it as a `quotient_of` side
        (`quotient_of_side_unit_unsupported`), the harness refuses it as a `share_of`
        side, and no operation computes the share or quotient from it. A source that
        publishes its values in per cent is an amount here, as analysis-mcp reads it.

        A side whose value kind is `ValueKind.RATIO`, a share or a relative growth,
        is refused by its shape already (`planner.shapes.rejects`), so this reports
        the sides the shape does not show to hold a ratio: an absolute change of a
        share or of a growth rate, or a sum with such a side (`_ratio_held`).
        """
        sides = (("numerator", operation.numerator), ("denominator", operation.denominator))
        for name, side in sides:
            resolved = self.shapes.get(side.input)
            if resolved is None or resolved.shape.value is ValueKind.RATIO:
                continue
            ratio = self._ratio_held(side.input)
            if ratio not in (_Ratio.SHARE, _Ratio.CHANGE):
                continue
            unit = self._side_unit(side.input)
            # A ratio is read from its unit (`_ratio_held`), so it has one.
            assert not isinstance(unit, _ComposedUnit | _PerRowUnit)
            tool = operation.kind.value
            self._issue(
                CompileIssueCode.FRAME_UNIT_UNBOUND,
                f"operation {operation.id!r} takes its {name} from {side.input!r}, in "
                f"{self._unit_words(side.input, unit)}, a ratio already. {tool} divides an "
                "amount, so no operation computes this from that side; divide the measured "
                "series it was computed from",
                operation_id=operation.id,
            )
            return

    def _check_quotient_parts(self, operation: QuotientOfOperation) -> None:
        """Report `FRAME_UNIT_UNBOUND` for a side that has no part in a composed unit.

        A quotient's unit names each side by its unit or, for a side that
        declares none, by its StatVar. A `sum_of` result carries a StatVar of
        its own that no graph node or stored definition names, so a sum of
        two unit-less sources has neither, and analysis-mcp refuses it
        (`quotient_of_side_unit_unsupported`). The sum is found through any
        single-input chain the side reads it by, and is unit-less when every
        source behind it declares no unit (`_frame_unit`). A sum whose
        sources declare a unit, or whose unit cannot be known ahead, is left
        to analysis-mcp.

        The other sides with no part, a share, a relative growth, a quotient
        and a rank position, are refused by their value kind
        (`planner.shapes.rejects`).
        """
        sides = (("numerator", operation.numerator), ("denominator", operation.denominator))
        for name, side in sides:
            summed = self._sum_behind(side.input)
            if summed is None:
                continue
            sources = [self._source_of(root) for root in self._root_requirement_ids(summed)]
            if not sources or any(
                source is None or _frame_unit(source) is not None for source in sources
            ):
                continue
            self._issue(
                CompileIssueCode.FRAME_UNIT_UNBOUND,
                f"operation {operation.id!r} takes its {name} from the sum {summed!r}, whose "
                "sources declare no unit. quotient_of names a unit-less side by its StatVar, "
                "and a sum has none a reader could name, so no operation computes this from "
                "these sources",
                operation_id=operation.id,
            )

    def _sum_behind(self, op_id: str) -> str | None:
        """The `sum_of` whose result `op_id` reads, itself or through single-input operations."""
        return self._behind(op_id, SumOfOperation)

    def _behind(self, op_id: str, kind: type[Operation]) -> str | None:
        """The operation of `kind` whose result `op_id` reads, itself or through single-input operations."""
        seen: set[str] = set()
        while op_id not in seen:
            seen.add(op_id)
            operation = self.operations.get(op_id)
            if isinstance(operation, kind):
                return op_id
            if not isinstance(operation, _SINGLE_INPUT):
                return None
            op_id = operation.input
        return None

    def _retained_member_count(self, op_id: str, role: ResolvedRole) -> int:
        """How many distinct members of `role` still reach `op_id`, after any upstream filter.

        Starts from every label `role`'s own source resolves under its
        column, then walks the chain back to its retrieval, through each
        single-input operation and from a `share_of` or `quotient_of` to its
        numerator, whose key column the result carries. It narrows
        that set by the entity a dividing verb's numerator names and by the
        tightest `EntityIn` predicate any
        `FilterOperation` along the way names for it -- by the predicate's
        own `role` phrase, or, unqualified, by resolving each of its names
        against `role`'s source the way `compiler.shapes.
        _resolved_narrowed_roles` does. A predicate that still leaves
        several labels standing pools exactly as meaninglessly as no filter
        at all, so this counts what remains rather than trusting a filter's
        mere presence.

        An open entity axis counts the members its source states, which
        `compiler.evidence.open_axes_for` admits only when counted. No
        filter narrows one: an `EntityIn` may only name the requirement's
        own entities, and none sits on an open axis.
        """
        open_axis = self._open_axis_of(role)
        if open_axis is not None:
            return open_axis.member_count or 0
        return len(self._retained_labels(op_id, role))

    def _retained_labels(self, op_id: str, role: ResolvedRole) -> set[str]:
        """The case-folded labels of `role` that still reach `op_id`; see `_retained_member_count`."""
        source = self._role_source(role)
        if source is None:
            return set()
        retained = {e.label.casefold() for e in source.entities if e.role == role.column}
        seen: set[str] = set()
        while op_id in self.operations and op_id not in seen:
            seen.add(op_id)
            operation = self.operations[op_id]
            if isinstance(operation, RetrieveOperation):
                break
            if isinstance(operation, FilterOperation):
                retained = _narrowed_by_filter(operation, role, source, retained)
            if isinstance(operation, ShareOfOperation | QuotientOfOperation):
                # A dividing verb's result carries its numerator's key column.
                retained = _narrowed_by_side(operation.numerator, role, source, retained)
                op_id = operation.numerator.input
                continue
            if not isinstance(operation, _SINGLE_INPUT):
                break
            op_id = operation.input
        return retained

    def _states_across(self, op_id: str) -> bool:
        """Whether the dataset requirement `op_id`'s chain rests on states `across`."""
        requirement = self._requirement_upstream(op_id)
        return requirement is not None and bool(requirement.across)

    def _role_source(self, role: ResolvedRole) -> SelectedSource | None:
        """The source the retrieval of `role`'s own requirement selected."""
        retrieve_id = self._retrieve_by_requirement.get(role.requirement_id)
        return self.sources.get(retrieve_id) if retrieve_id is not None else None

    def _role_upstream(self, role: ResolvedRole) -> Upstream | None:
        """The source and dataset requirement `role`'s column came from, or `None` if either is missing."""
        source = self._role_source(role)
        requirement = self.requirements.get(role.requirement_id)
        if source is None or not isinstance(requirement, DatasetRequirement):
            return None
        return source, requirement

    def _named_behind(self, op_id: str) -> list[Upstream] | None:
        """The source and dataset requirement behind the entities the frame at `op_id` holds, each once.

        A frame holds entities under the role columns of its own resolved
        shape, and each column carries the requirement it came from
        (`ResolvedRole.requirement_id`). So a keyed `share_of` or
        `quotient_of` result, which rests on two retrievals, answers with its
        numerator's, the side its key column came from. A frame with no role
        column that rests on one retrieval answers with that retrieval's, so
        a name its source does not resolve is still reported against it.
        Empty for a frame with no role column resting on several retrievals:
        it is one series and holds no entity to name.

        `None` when `op_id` has no shape, or a source or dataset requirement
        behind it is missing, each of which an issue already reports.
        """
        resolved = self.shapes.get(op_id)
        if resolved is None:
            return None
        requirement_ids = list(dict.fromkeys(role.requirement_id for role in resolved.columns))
        if not requirement_ids and len(resolved.shape.roots) == 1:
            requirement_ids = list(resolved.shape.roots)
        behind: list[Upstream] = []
        for requirement_id in requirement_ids:
            source = self._source_of(requirement_id)
            requirement = self.requirements.get(requirement_id)
            if source is None or not isinstance(requirement, DatasetRequirement):
                return None
            behind.append((source, requirement))
        return behind

    def _check_names_known(
        self, op_id: str, input_id: str, names: Sequence[str], *, role: str | None = None
    ) -> bool:
        """Report `UNKNOWN_ENTITY` for each of `names` no requirement behind `input_id`'s frame states.

        `role` is the role phrase the names are stated under, when the
        operation gives one: a name the requirement states under another
        role is as unknown as one it does not state. Returns whether every
        name is known, `False` too when the frame's requirements cannot be
        read (`_named_behind`).
        """
        behind = self._named_behind(input_id)
        if behind is None:
            return False
        unknown = unknown_names(names, role, [requirement for _, requirement in behind])
        if not unknown:
            return True
        stated = stated_names([requirement for _, requirement in behind], role)
        under = f" under role {role!r}" if role is not None else ""
        self._issue(
            CompileIssueCode.UNKNOWN_ENTITY,
            f"operation {op_id!r} names {unknown!r}{under}, and the frame it reads from "
            f"{input_id!r} holds none by that name; the entities its requirements state"
            f"{under} are {stated!r}",
            operation_id=op_id,
            requirement_id=behind[0][1].id if len(behind) == 1 else None,
        )
        return False

    def _open_axis_of(self, role: ResolvedRole) -> OpenEntityAxis | None:
        """The open entity axis of `role`'s source on `role`'s column, or `None` when it is not open."""
        source = self._role_source(role)
        if source is None:
            return None
        open_entity_axes = source.open_entity_axes or ()
        return next((axis for axis in open_entity_axes if axis.column == role.column), None)

    def _check_filter(self, operation: FilterOperation) -> None:
        for predicate in operation.predicates:
            if not isinstance(predicate, EntityIn):
                continue
            if not self._check_names_known(
                operation.id, operation.input, predicate.names, role=predicate.role
            ):
                continue
            for name in predicate.names:
                found = self._frame_entity(operation.id, operation.input, name, role=predicate.role)
                if isinstance(found, CompileIssue):
                    self.issues.append(found)

    def _check_two_sided(
        self,
        op_id: str,
        left: Side,
        right: Side,
        *,
        keyed: tuple[str | None, str | None] = (None, None),
        any_units: bool = False,
    ) -> None:
        """Check the two sides of `op_id` against each other.

        `keyed` is the role phrase each side is keyed by (`_keyed_axes`),
        `None` for a side read whole. `any_units` is for a verb that pairs
        sides in any two units, which skips `_check_frame_units`.

        Two sides over the same rows set a series against itself, unless
        exactly one is keyed and its key holds other than one member
        (`_key_members`, empty for an open column): the keyed side then
        keeps each member apart and the other pools them. One side read both
        ways is each member's share of their total
        (`planner.plan.ShareOfRequirement.pools_its_own_axis`), whose pooled
        reading sums exactly the members the keyed reading keeps, so that
        side is checked once, as the keyed side.
        """
        left_req = self._check_side(op_id, left, keyed=keyed[0])
        right_req = left_req if left == right else self._check_side(op_id, right, keyed=keyed[1])
        left_identity, right_identity = (self._side_identity(side) for side in (left, right))
        keyed_sides = [
            (side, axis)
            for side, axis in zip((left, right), keyed, strict=True)
            if axis is not None
        ]
        pools_apart = len(keyed_sides) == 1 and len(self._key_members(*keyed_sides[0])) != 1
        if left_identity == right_identity and not pools_apart:
            frame, by_role = left_identity
            names = sorted({name for _, kept in by_role for name in kept})
            kept = repr(names[0]) if len(names) == 1 else repr(names)
            about = f"{kept} of {frame!r}" if names else f"the whole of {frame!r}"
            self._issue(
                CompileIssueCode.DEGENERATE_SIDES,
                f"operation {op_id!r} sets one side against itself: both sides are {about}",
                operation_id=op_id,
            )
            return
        if left.input == right.input:
            # One requirement behind both sides: its period overlaps itself.
            return
        if (
            left_req is not None
            and right_req is not None
            and not left_req.period.overlaps(right_req.period)
        ):
            self._issue(
                CompileIssueCode.PERIODS_DISJOINT,
                f"operation {op_id!r} sets sides against each other whose periods share no year",
                operation_id=op_id,
            )
        if not any_units:
            self._check_frame_units(op_id, left, right)

    def _check_frame_units(self, op_id: str, left: Side, right: Side) -> None:
        """Report two sides whose frames declare their units differently.

        analysis-mcp pairs two slices only when their `unit` cells are equal
        (`cross_frame_unit_mismatch`), and each side's unit is read ahead as
        its source declares it (`_frame_unit`): the request object for a
        definition bound to a unit by request, the source's unit ref for any
        other. A converted frame's cells add whose prices deflated a
        constant-price amount (`deflation_basis`), which no request states, so
        two sides bound to one request compile and analysis-mcp refuses them
        at run time when their bases differ.
        A frame downstream of a `quotient_of` declares the composed pair of
        its two sides' units, one holding a `share_of` result declares
        `PERCENT_UNIT`, a relative `growth` declares `RELATIVE_CHANGE_UNIT`, and a
        `sum_of` its sides' one unit (`_side_unit`). A side whose unit cannot be
        known ahead is left to analysis-mcp.

        A pair of sides each holding the unit of its one upstream source
        (`_source_held`) is reported by what those sources declare
        (`_report_source_units`), and its repairs name the requirement whose
        source to change. Any other pair (`_report_derived_units`) names a
        requirement only where a change to it clears the pair.

        `FRAME_UNIT_UNBOUND` when exactly one side's source declares no unit:
        `compare`, `share_of` and `sum_of` each refuse that pair
        (`cross_frame_unit_unbound`), and neither `compare` nor `sum_of` has
        another operation that sets a unit-less count against a value in a
        unit. Two unit-less sides pair.

        `FRAME_UNIT_FORMS_DIFFER` when both denote one currency and price
        basis (`_denoted_unit`) and only the form differs, a ref against a
        request: every requirement behind a side in a ref is named, with what
        to change so it is retrieved by request too (`_report_unit_forms`).

        A requirement may ask for current prices or for constant prices of
        one base year, and a pinned side is always served in its source's own
        unit. `FRAME_UNITS_IRRECONCILABLE` when a side's requirement pins a
        source in constant prices and no requirement change states the other
        side in that unit, because the pinned unit states no base year by
        request or unit id or the other side is pinned too
        (`_report_irreconcilable_units`); the issue names the pinned side's
        requirement. `FRAME_PRICE_BASES_DIFFER` when either side states
        constant prices otherwise, whose repair is one unit on both sides,
        in current prices or in constant prices of one base year. Both read
        a pair of source-held sides only.
        `FRAME_UNITS_DIFFER` for any other pair.

        A `share_of` reports `SHARE_UNITS_DIFFER` in place of
        `FRAME_UNIT_UNBOUND` and `FRAME_UNITS_DIFFER`: `quotient_of` divides
        the same two sides and states the result in a composed unit. A pair
        with a composed side is `FRAME_UNITS_DIFFER` for every verb, a share
        included, since a quotient is not divided again by `quotient_of`.

        A side holding a ratio (`_ratio_held`) is read too. A share is in
        `PERCENT_UNIT`, a relative growth in `RELATIVE_CHANGE_UNIT`, an absolute
        change of either in its input's unit, and a rank position has no
        unit. A pair holding a ratio whose two units differ, a growth rate
        against a share among them, is `FRAME_UNIT_UNBOUND` for every verb
        (`_report_ratio_side_units`). analysis-mcp refuses it
        (`cross_frame_unit_unbound`, `cross_frame_unit_mismatch`), and
        `quotient_of` divides no ratio, so no operation computes it.
        """
        shares = isinstance(self.operations[op_id], ShareOfOperation)
        if shares and any(
            self._ratio_held(side.input) in (_Ratio.SHARE, _Ratio.CHANGE) for side in (left, right)
        ):
            # `_check_ratio_sides` reports a share of a ratio.
            return
        units: list[JsonValue | _ComposedUnit] = []
        ratios: list[_Ratio | None] = []
        for side in (left, right):
            resolved = self.shapes.get(side.input)
            if resolved is None:
                return
            ratio = self._ratio_held(side.input)
            ratios.append(ratio)
            if ratio is _Ratio.UNITLESS:
                units.append(None)
                continue
            if (
                ratio is None
                and resolved.shape.value not in (ValueKind.MEASURED, ValueKind.DIFFERENCE)
            ) or (unit := self._side_unit(side.input)) is _PerRowUnit.PER_ROW:
                return
            units.append(unit)
        if units[0] == units[1]:
            return
        if any(ratio is not None for ratio in ratios):
            self._report_ratio_side_units(
                op_id, list(zip((left, right), ratios, units, strict=True))
            )
            return
        held = [
            self._source_held(side.input, unit)
            for side, unit in zip((left, right), units, strict=True)
        ]
        if all(held):
            self._report_source_units(op_id, left, right, shares=shares)
            return
        self._report_derived_units(op_id, (left, right), units, held, shares=shares)

    def _source_held(self, op_id: str, unit: JsonValue | _ComposedUnit) -> bool:
        """Whether `unit`, the frame unit at `op_id` (`_side_unit`), is the one its single
        upstream source declares (`_frame_unit`), so a change to that source's
        requirement changes it."""
        source = self._source_upstream(op_id)
        return (
            source is not None
            and not isinstance(unit, _ComposedUnit)
            and _frame_unit(source) == unit
        )

    def _report_derived_units(
        self,
        op_id: str,
        sides: tuple[Side, Side],
        units: list[JsonValue | _ComposedUnit],
        held: list[bool],
        *,
        shares: bool,
    ) -> None:
        """Report two sides in different `units`, for `_check_frame_units`, when a side's
        unit is not its one source's (`_source_held`, which `held` gives for each):
        it is in a composed unit, or rests on more than one source, as a `sum_of`
        of two requirements does.

        A composed side is `FRAME_UNITS_DIFFER` for every verb. Two units that
        denote one currency and price basis (`_side_denoted`) are
        `FRAME_UNIT_FORMS_DIFFER` (`_report_unit_forms`). Otherwise a share reports
        `SHARE_UNITS_DIFFER`, a unit-less side against one in a unit
        `FRAME_UNIT_UNBOUND`, and any other pair `FRAME_UNITS_DIFFER`. Only a
        source-held unit-less side names its requirement as one a source in the
        other side's unit would clear; no one source states another side's unit.
        """
        left, right = sides
        left_words, right_words = (
            self._unit_words(side.input, unit) for side, unit in zip(sides, units, strict=True)
        )
        if not any(isinstance(unit, _ComposedUnit) for unit in units):
            if None in units and not shares:
                (unbound, unbound_held), (bound, bound_unit) = (
                    ((left, held[0]), (right, units[1]))
                    if units[0] is None
                    else ((right, held[1]), (left, units[0]))
                )
                assert not isinstance(bound_unit, _ComposedUnit)
                bound_denoted = self._side_denoted(bound.input, bound_unit)
                self._report_unit_unbound(
                    op_id,
                    unbound=self._requirement_upstream(unbound.input) if unbound_held else None,
                    bound=self._requirement_upstream(bound.input),
                    # A unit requested by role is named as one; any other exactly.
                    bound_unit=(
                        _unit_cell(bound_unit, bound_denoted)
                        if isinstance(bound_unit, dict)
                        else _bound_unit_words(bound_unit, bound_denoted)
                    ),
                )
                return
            denoted = [
                self._side_denoted(side.input, unit)
                for side, unit in zip(sides, units, strict=True)
            ]
            if (
                denoted[0] is not None
                and denoted[0] == denoted[1]
                and self._report_unit_forms(op_id, denoted[0], sides, units)
            ):
                return
            if shares:
                self._report_share_units(op_id, left_words, right_words)
                return
        self._issue(
            CompileIssueCode.FRAME_UNITS_DIFFER,
            f"operation {op_id!r} pairs a side in {left_words} with one in {right_words}, "
            "and two frames in different units cannot be set against each other",
            operation_id=op_id,
        )

    def _side_denoted(self, op_id: str, unit: JsonValue | _ComposedUnit) -> Unit | None:
        """What `unit`, the frame unit at `op_id` (`_side_unit`), denotes (`_denoted_unit`),
        read through every source the frame rests on; `None` for a composed unit, or
        when the sources read it differently or none is known."""
        if isinstance(unit, _ComposedUnit):
            return None
        readings = [
            _denoted_unit(source, unit)
            for root in self._root_requirement_ids(op_id)
            if (source := self._source_of(root)) is not None
        ]
        if not readings or any(reading != readings[0] for reading in readings):
            return None
        return readings[0]

    def _report_unit_forms(
        self,
        op_id: str,
        denoted: Unit,
        sides: tuple[Side, Side],
        units: Sequence[JsonValue | _ComposedUnit],
    ) -> bool:
        """Report `FRAME_UNIT_FORMS_DIFFER` for two sides whose units both denote
        `denoted` in different forms, a ref against a request.

        Names every dataset requirement behind a side in a ref, whose source
        binds no unit by request, with what to change so it is retrieved by
        request too: stating `denoted` on each turns its frame, and a sum of
        them, into the request object. apis writes a natively satisfied request
        as the request object and an unbound definition as its ref. Returns
        whether it reported, which it does not when no side holds a ref.
        """
        unbound = [
            requirement
            for side, unit in zip(sides, units, strict=True)
            if not isinstance(unit, dict)
            for root in self._root_requirement_ids(side.input)
            if isinstance(requirement := self.requirements.get(root), DatasetRequirement)
        ]
        if not unbound:
            return False
        subject = (
            f"requirement {unbound[0].id!r}"
            if len(unbound) == 1
            else "requirements " + " and ".join(repr(req.id) for req in unbound)
        )
        self._issue(
            CompileIssueCode.FRAME_UNIT_FORMS_DIFFER,
            f"operation {op_id!r} pairs two sides in {_denoted_words(denoted)}, but "
            f"the unit of {subject} is not bound by request, so the frames state it "
            "differently and the two are not paired; state unit "
            f"{denoted.model_dump_json(exclude_none=True)} on {subject} and leave "
            "source_spec_id unset, so the search runs again and retrieves the data bound "
            "to that unit",
            operation_id=op_id,
            requirement_id=unbound[0].id,
        )
        return True

    def _report_ratio_side_units(
        self, op_id: str, sides: list[tuple[Side, _Ratio | None, JsonValue | _ComposedUnit]]
    ) -> None:
        """Report `FRAME_UNIT_UNBOUND` for two sides in different units, one holding a ratio.

        `sides` holds each side with the ratio it holds (`_ratio_held`) and
        its unit. The issue is about the side holding no ratio, when there is
        one. Against a share or a rank position, a source for that side's
        requirement in the ratio side's unit would pair, such as a published
        share in `PERCENT_UNIT` against a computed share, so the issue names
        the requirement. A relative growth's `RELATIVE_CHANGE_UNIT` is one only
        `growth` writes, so no source clears a pair with one and the issue
        names no requirement.
        """
        (ratio_side, ratio, ratio_unit), (other, other_ratio, other_unit) = (
            sides if sides[0][1] is not None else sides[::-1]
        )
        held = (
            "a rank position, which has no unit"
            if ratio is _Ratio.UNITLESS
            else f"in {self._unit_words(ratio_side.input, ratio_unit)}"
        )
        tool = self.operations[op_id].kind.value
        requirement = (
            self._requirement_upstream(other.input)
            if other_ratio is None and ratio is not _Ratio.CHANGE
            else None
        )
        other_side = (
            f"requirement {requirement.id!r}" if requirement is not None else repr(other.input)
        )
        clears = (
            f"; a source for {other_side} that declares "
            f"{'no unit' if ratio is _Ratio.UNITLESS else ratio_unit} would also clear it"
            if requirement is not None
            else ""
        )
        self._issue(
            CompileIssueCode.FRAME_UNIT_UNBOUND,
            f"operation {op_id!r} sets {other_side}, in "
            f"{self._unit_words(other.input, other_unit)}, against {ratio_side.input!r}, "
            f"{held}. {tool} pairs two sides in one unit or two with none, and quotient_of "
            f"divides no share, growth rate or rank position, so no operation computes "
            f"this from these sources{clears}",
            operation_id=op_id,
            requirement_id=requirement.id if requirement is not None else None,
        )

    def _ratio_held(self, op_id: str) -> _Ratio | None:
        """The ratio the frame at `op_id` holds, or `None` when it holds none.

        `_Ratio.UNITLESS` for a rank position. `_Ratio.CHANGE` for a frame in
        `RELATIVE_CHANGE_UNIT`, a relative growth or an absolute change of one, and
        `_Ratio.SHARE` for one in `PERCENT_UNIT` that reads a `share_of`
        (`_reads_share`).
        """
        resolved = self.shapes.get(op_id)
        if resolved is None:
            return None
        if resolved.shape.value is ValueKind.ORDINAL:
            return _Ratio.UNITLESS
        unit = self._side_unit(op_id)
        if unit == RELATIVE_CHANGE_UNIT:
            return _Ratio.CHANGE
        if unit == PERCENT_UNIT and self._reads_share(op_id, seen=frozenset()):
            return _Ratio.SHARE
        return None

    def _reads_share(self, op_id: str, *, seen: frozenset[str]) -> bool:
        """Whether the frame at `op_id` reads a `share_of` result, through single-input
        operations and either side of a `sum_of`.

        analysis-mcp marks a share's result as a ratio already and carries the
        mark through every later verb, a sum taking it from either side
        (`dfo_analysis_engine.calls`), and `quotient_of` refuses a side so marked
        (`quotient_of_side_unit_unsupported`).
        """
        while op_id not in seen:
            seen |= {op_id}
            operation = self.operations.get(op_id)
            if isinstance(operation, ShareOfOperation):
                return True
            if isinstance(operation, SumOfOperation):
                return any(
                    self._reads_share(side.input, seen=seen)
                    for side in (operation.left, operation.right)
                )
            if not isinstance(operation, _SINGLE_INPUT):
                return False
            op_id = operation.input
        return False

    def _report_source_units(self, op_id: str, left: Side, right: Side, *, shares: bool) -> None:
        """Report two sides whose sources declare different units, for `_check_frame_units`.

        Each side reads one retrieval through single-input operations, and
        the two units differ.
        """
        read: list[_SideUnit] = []
        for side in (left, right):
            source = self._source_upstream(side.input)
            assert source is not None
            unit = _frame_unit(source)
            assert unit is not _PerRowUnit.PER_ROW
            denoted = _denoted_unit(source, unit)
            read.append(
                _SideUnit(
                    source=source,
                    unit=unit,
                    denoted=denoted,
                    reading=_unit_reading(source, denoted),
                    requirement=self._requirement_upstream(side.input),
                )
            )
        left_unit, left_denoted, left_req = read[0].unit, read[0].denoted, read[0].requirement
        right_unit, right_denoted, right_req = read[1].unit, read[1].denoted, read[1].requirement
        if shares and (left_unit is None or right_unit is None):
            self._report_share_units(
                op_id,
                *(
                    "no unit" if unit is None else _bound_unit_words(unit, denoted)
                    for unit, denoted in ((left_unit, left_denoted), (right_unit, right_denoted))
                ),
            )
            return
        if left_unit is None or right_unit is None:
            unbound, bound, bound_unit, bound_denoted = (
                (left_req, right_req, right_unit, right_denoted)
                if left_unit is None
                else (right_req, left_req, left_unit, left_denoted)
            )
            self._report_unit_unbound(
                op_id,
                unbound=unbound,
                bound=bound,
                bound_unit=_bound_unit_words(bound_unit, bound_denoted),
            )
            return
        if (
            left_denoted is not None
            and left_denoted == right_denoted
            and self._report_unit_forms(op_id, left_denoted, (left, right), (left_unit, right_unit))
        ):
            return
        if shares:
            self._report_share_units(
                op_id,
                _unit_cell(left_unit, left_denoted),
                _unit_cell(right_unit, right_denoted),
            )
            return
        if self._report_irreconcilable_units(op_id, read[0], read[1]):
            return
        constant = any(side.reading.prices == "constant" for side in read)
        self._issue(
            CompileIssueCode.FRAME_PRICE_BASES_DIFFER
            if constant
            else CompileIssueCode.FRAME_UNITS_DIFFER,
            f"operation {op_id!r} pairs a side in {read[0].words()} with one in "
            f"{read[1].words()}, and two frames in different units cannot be set against "
            "each other",
            operation_id=op_id,
        )

    def _report_irreconcilable_units(self, op_id: str, left: _SideUnit, right: _SideUnit) -> bool:
        """Report `FRAME_UNITS_IRRECONCILABLE` for a pinned side in constant prices no other side can match.

        A pinned requirement is always served in its source's own unit: the
        request object when its definition binds one by request, else its
        unit ref. A side in constant prices (`_SideUnit.reading`) cannot be
        restated in current prices, so the other side has to be retrieved in
        that same unit. A requirement may ask for constant prices only of a
        base year the source's unit id or request states (`check_evidence`),
        which `_SideUnit.denoted` reads. So the pair is irreconcilable when
        the pinned side denotes no such unit, or when the other side is
        pinned too and keeps a unit of its own. Returns whether it reported.
        """
        for pinned, other in ((left, right), (right, left)):
            requirement = pinned.requirement
            if (
                requirement is None
                or requirement.source_spec_id is None
                or pinned.reading.prices != "constant"
            ):
                continue
            other_pin = other.requirement
            if other_pin is not None and other_pin.source_spec_id is not None:
                why = f"requirement {other_pin.id!r} pins its source too"
            elif pinned.denoted is None:
                why = (
                    "its unit states no base year by unit id or by request, so no "
                    "requirement can ask for those prices"
                )
            else:
                continue
            self._issue(
                CompileIssueCode.FRAME_UNITS_IRRECONCILABLE,
                f"operation {op_id!r} pairs requirement {requirement.id!r}, whose pinned source "
                f"{pinned.source.spec_id} serves {pinned.words()}, with a side in "
                f"{other.words()}. No operation restates a series in other prices and "
                f"{why}, so the two sides can never be stated in one unit",
                operation_id=op_id,
                requirement_id=requirement.id,
            )
            return True
        return False

    def _side_unit(  # noqa: PLR0911 -- one branch per operation kind
        self, op_id: str, *, seen: frozenset[str] = frozenset()
    ) -> FrameUnit | _ComposedUnit:
        """The unit the frame at `op_id` declares in its `unit` cells, as far as it is known ahead.

        Where the unit comes from is `compiler.unit_pairs.frame_unit_source`'s,
        which plan pricing reads too (`compiler.unit_pairs.unit_groups`). A
        retrieval declares its source's unit (`_frame_unit`), and an aggregate,
        a filter or a rank keeps its input's. A `share_of` result declares
        `PERCENT_UNIT`. A relative `growth` declares `RELATIVE_CHANGE_UNIT`, a
        fraction of the start value, and an absolute one its input's unit, as the
        runner writes them. A `quotient_of` result declares the composed pair of its
        two sides' units (`_composed_part`), and a `sum_of` result its two sides'
        one unit (`_summed_unit`).
        `_PerRowUnit.PER_ROW` when no reading applies, as for a cycle (`seen`), or a
        part of the pair cannot be named. So is a `compare` or `join` result: each
        is terminal, as plan validation refuses a calculation over either
        (`UnsupportedOperation.CALCULATION_OVER_COMBINED`) and `_check_graph` an
        operation reading one (`INPUT_IS_TERMINAL`), so no reader pairs or divides
        its unit.
        """
        operation = None if op_id in seen else self.operations.get(op_id)
        if operation is None:
            return _PerRowUnit.PER_ROW
        walked = seen | {op_id}
        source = frame_unit_source(operation)
        if isinstance(source, Retrieved):
            upstream = self._source_upstream(op_id)
            return _frame_unit(upstream) if upstream is not None else _PerRowUnit.PER_ROW
        if isinstance(source, Carried):
            if isinstance(operation, SumOfOperation):
                return self._summed_unit(operation, seen=walked)
            (input_id,) = source.inputs
            return self._side_unit(input_id, seen=walked)
        if source is DerivedUnit.PERCENT:
            return PERCENT_UNIT
        if source is DerivedUnit.RELATIVE_CHANGE:
            return RELATIVE_CHANGE_UNIT
        if isinstance(source, Composed):
            assert isinstance(operation, QuotientOfOperation)
            return self._quotient_unit(operation)
        return _PerRowUnit.PER_ROW

    def _summed_unit(
        self, operation: SumOfOperation, *, seen: frozenset[str]
    ) -> FrameUnit | _ComposedUnit:
        """The unit of `operation`'s result, read from its two sides' units.

        `sum_of` writes its left side's unit and refuses two sides whose units
        differ (`cross_frame_unit_mismatch`), so two sides in one unit give the
        result that unit. Two sides in different units, or a side whose unit
        cannot be known ahead, give `_PerRowUnit.PER_ROW`.
        """
        left, right = (
            self._side_unit(side.input, seen=seen) for side in (operation.left, operation.right)
        )
        return left if left == right else _PerRowUnit.PER_ROW

    def _quotient_unit(self, operation: QuotientOfOperation) -> _ComposedUnit | _PerRowUnit:
        """The composed unit of `operation`'s result, `_PerRowUnit.PER_ROW` when a part of
        it cannot be named (`_composed_part`)."""
        numerator = self._composed_part(operation.numerator.input)
        denominator = self._composed_part(operation.denominator.input)
        if numerator is None or denominator is None:
            return _PerRowUnit.PER_ROW
        return _ComposedUnit(numerator=numerator, denominator=denominator)

    def _composed_part(self, op_id: str) -> JsonValue | _StatVarPart:
        """What a quotient names the side read from `op_id` by: its unit, or its StatVar when it declares none.

        `None` when the side has no shape, its unit cannot be known ahead, it
        is itself in a composed unit, or it declares no unit and its source
        pins no one StatVar. analysis-mcp decides each of those.
        """
        if op_id not in self.shapes:
            return None
        unit = self._side_unit(op_id)
        if unit is _PerRowUnit.PER_ROW or isinstance(unit, _ComposedUnit):
            return None
        if unit is not None:
            return unit
        source = self._source_upstream(op_id)
        stat_var = pinned_stat_var(source.identity) if source is not None else None
        return _StatVarPart(stat_var) if stat_var is not None else None

    def _unit_words(self, op_id: str, unit: JsonValue | _ComposedUnit) -> str:
        """`unit`, the unit of the frame at `op_id`, in words for an issue's reason."""
        if isinstance(unit, _ComposedUnit):
            return f"{_part_words(unit.numerator)} per {_part_words(unit.denominator)}"
        if unit is None:
            return "no unit"
        if unit == RELATIVE_CHANGE_UNIT:
            resolved = self.shapes.get(op_id)
            if resolved is not None and resolved.shape.value is ValueKind.DIFFERENCE:
                return (
                    "a difference of two growth rates, each a fraction of the start value, "
                    "read in percentage points"
                )
            return "a fraction of the start value, as a relative growth"
        if self._ratio_held(op_id) is _Ratio.SHARE:
            return "per cent, as a share"
        return _unit_cell(unit, self._side_denoted(op_id, unit))

    def _derived_whole_of(self, part: Mapping[str, object], whole: Mapping[str, object]) -> bool:
        """Whether a requirement of `whole`, the requirement ids a denominator rests
        on, is the declared whole (`planner.plan.WholeOf`) of one of `part`'s, the
        requirement ids its numerator rests on. A plan reads a whole only as the
        denominator of a share or quotient whose denominator rests on that whole
        alone and whose numerator rests on its part alone (`planner.plan._whole_read_fault`),
        so one such requirement settles both operands."""
        return any(
            isinstance(stated := self.plan_requirements.get(requirement_id), DatasetRequirement)
            and stated.whole_of is not None
            and stated.whole_of.part in part
            for requirement_id in whole
        )

    def _check_share_holds_part(self, operation: ShareOfOperation) -> None:
        """Report `SHARE_PART_OUTSIDE_WHOLE` for a share whose denominator shows it
        does not hold a party its numerator keeps.

        A share is a part over its whole, so on each donor or recipient side
        (`compiler.sources.WHOLE_COLUMNS`) the denominator holds every party the
        numerator keeps there, by `compiler.sources.parties_outside`, read against
        every source the denominator rests on together. Each operand keeps the
        parties `_side_parties` folds through its operations: a numerator filtered
        to Kenya from a source resolving Kenya and the United States keeps Kenya,
        and a denominator naming the United States from that source holds the
        United States alone. A numerator's parties on a column its source resolves
        no entity on are those its identity binds. A denominator holds its
        identity's parties and named set until the plan narrows it; narrowed, it
        holds the parties it keeps, its named set only while the set's total is
        among them, and no country it does not keep
        (`compiler.sources.countries_apart`). A column the denominator is keyed by
        pairs its rows key by key and is not checked here: `_check_keys_overlap`
        refuses two key columns sharing no entity, and analysis-mcp reports a
        numerator key the denominator lacks as `unmatched_key`.

        Nothing is checked where either operand's parties are unknown, whether or
        not it names an entity, where either keeps no party on a column, where the
        denominator rests on a whole Search derived from a requirement the numerator
        rests on (`planner.plan.WholeOf`) and keeps every party it reads, since
        Search refuses a whole that does not hold its part (`part_outside_whole`),
        where the
        denominator's key column does not resolve, or where both rest on the same
        sources and the denominator narrows none; each skip is logged. A party
        nothing shows is inside or outside is not refused. The refusal names
        `quotient_of` for a party found outside on a column the plan narrowed the
        denominator on, since a figure the plan chose to divide by makes a ratio,
        and `whole_of` for one found outside a column the denominator's sources
        hold whole, since they hold another population.
        """
        part = self._side_parties(operation.id, operation.numerator)
        whole = self._side_parties(operation.id, operation.denominator)
        if part is None or whole is None:
            logger.info(
                "share %r: the parties an operand keeps are unknown, so its numerator's "
                "are not checked",
                operation.id,
            )
            return
        if not all(part.kept.values()) or not all(whole.kept.values()):
            logger.info(
                "share %r: an operand keeps no party on a column, so its numerator's "
                "parties are not checked",
                operation.id,
            )
            return
        keyed_axis = _keyed_axes(operation)[1]
        keyed = (
            self._key_column(operation.denominator, keyed_axis) if keyed_axis is not None else None
        )
        if keyed_axis is not None and keyed is None:
            logger.info(
                "share %r: the denominator's key column %r does not resolve, so its "
                "numerator's parties are not checked",
                operation.id,
                keyed_axis,
            )
            return
        narrowed = {
            key
            for key, kept in whole.kept.items()
            if kept != _resolved_refs(whole.sources[key[0]], key[1])
        }
        if not narrowed and self._derived_whole_of(part.sources, whole.sources):
            logger.info(
                "share %r: its denominator is the whole Search derived from its numerator, "
                "which Search found holds it",
                operation.id,
            )
            return
        if not narrowed and {source.spec_id for source in part.sources.values()} == {
            source.spec_id for source in whole.sources.values()
        }:
            return
        narrowed_columns = {column for _, column in narrowed}
        # Each party found outside, in words, with the column it is found on.
        outside: dict[str, str] = {}
        for axis, column in WHOLE_COLUMNS.items():
            if keyed is not None and keyed.column == column:
                continue
            held = [
                side
                for requirement_id in whole.sources
                if (side := _held_side(whole, requirement_id, column, narrowed)) is not None
            ]
            held_by_whole = [party for side in held for party in side.bound]
            for requirement_id, source in part.sources.items():
                named = source_whole_side(source, column)
                if named is None:
                    continue
                kept = part.kept.get((requirement_id, column))
                labels = {entity.ref: entity.label for entity in source.entities}
                for party in sorted(kept) if kept is not None else named.bound:
                    found = parties_outside(
                        (party,),
                        held,
                        part_group=named.group,
                        part_readable=named.group is not None or party_class(party) is not None,
                        bound_is_exact=False,
                    )
                    # A whole narrowed to countries alone holds no other country.
                    unheld = (
                        *found.outside,
                        *(
                            party
                            for party in found.unshown
                            if column in narrowed_columns
                            and countries_apart((party,), held_by_whole)
                        ),
                    )
                    outside |= {
                        f"{axis} {labels.get(party, party)} ({party})": column for party in unheld
                    }
        if not outside:
            return
        requirement = self._requirement_upstream(operation.numerator.input)
        repairs = []
        if requirement is None:
            repairs.append(
                "for a part of its whole, state `whole_of` with the numerator's dataset "
                "requirement as its part; to divide by a figure that does not hold the "
                "numerator, use quotient_of"
            )
        else:
            if set(outside.values()) - narrowed_columns:
                repairs.append(
                    f"for a part of its whole, state `whole_of` with part {requirement.id!r} "
                    "on the denominator's dataset requirement"
                )
            if set(outside.values()) & narrowed_columns:
                repairs.append(
                    "to divide by a figure that does not hold the numerator, such as each "
                    "donor's aid over one donor's total, use quotient_of"
                )
        self._issue(
            CompileIssueCode.SHARE_PART_OUTSIDE_WHOLE,
            f"operation {operation.id!r} divides by a denominator that does not hold "
            f"{', '.join(outside)}, which its numerator names, so the share would not be "
            f"a part of its whole; {'; '.join(repairs)}",
            operation_id=operation.id,
        )

    def _side_parties(self, op_id: str, side: Side) -> _Parties | None:
        """The parties `side` of the two-sided operation `op_id` keeps: those of its
        input (`_parties_behind`), narrowed to the entity it names. `None` where they
        are unknown, whether or not the side names an entity, or where the name does
        not resolve on the side's frame (`_frame_entity`), which the side check
        reports."""
        parties = self._parties_behind(side.input)
        if parties is None or side.entity is None:
            return parties
        if not isinstance(self._frame_entity(op_id, side.input, side.entity), tuple):
            return None
        return self._narrowed_parties(side.input, parties, side=side)

    def _parties_behind(self, op_id: str) -> _Parties | None:
        """The parties the frame at `op_id` still holds on the donor and recipient
        columns, folded once per operation over the operations it rests on; `None`
        where they are unknown.

        A retrieval keeps every entity its source resolves on each donor or
        recipient column its frame carries, and is unknown where its source states
        no identity. A filter of entities and periods narrows each column its frame
        still carries to the members left there (`_column_members`); one keeping
        rows by their values or place level is unknown. A `sum` aggregate keeps the
        parties it adds, whatever it groups by. A `sum_of` keeps the parties of
        both its sides (`_side_parties`), and is unknown where either side's are.
        Every other operation is unknown.
        """
        if op_id not in self._parties:
            # Seeded first, so an operation reading itself is unknown.
            self._parties[op_id] = None
            self._parties[op_id] = self._fold_parties(op_id)
        return self._parties[op_id]

    def _fold_parties(self, op_id: str) -> _Parties | None:
        """`_parties_behind` for one operation, from the parties of its inputs."""
        match self.operations.get(op_id):
            case RetrieveOperation() as operation:
                return self._retrieved_parties(operation)
            case FilterOperation(input=input_id, predicates=predicates) if all(
                isinstance(predicate, EntityIn | PeriodIn | PeriodThreshold)
                for predicate in predicates
            ):
                parties = self._parties_behind(input_id)
                return None if parties is None else self._narrowed_parties(op_id, parties)
            case AggregateOperation(input=input_id, reduction=Reduction.SUM):
                return self._parties_behind(input_id)
            case SumOfOperation(left=left, right=right):
                left_parties = self._side_parties(op_id, left)
                right_parties = self._side_parties(op_id, right)
                if left_parties is None or right_parties is None:
                    return None
                kept = dict(left_parties.kept)
                for key, refs in right_parties.kept.items():
                    kept[key] = kept.get(key, frozenset()) | refs
                return _Parties({**left_parties.sources, **right_parties.sources}, kept)
            case _:
                return None

    def _retrieved_parties(self, operation: RetrieveOperation) -> _Parties | None:
        """`_parties_behind` for a retrieval: every entity its source resolves on each
        donor or recipient column its frame carries and does not leave open."""
        source = self.sources.get(operation.id)
        resolved = self.shapes.get(operation.id)
        if source is None or resolved is None or source.identity is None:
            return None
        kept = {
            (role.requirement_id, role.column): refs
            for role in resolved.columns
            if role.column in WHOLE_COLUMNS.values()
            and not role.open
            and (refs := _resolved_refs(source, role.column))
        }
        return _Parties({operation.requirement_id: source}, kept)

    def _narrowed_parties(
        self, op_id: str, parties: _Parties, *, side: Side | None = None
    ) -> _Parties:
        """`parties`, each column the frame at `op_id` carries narrowed to the members
        still there and, when `side` is given, to the entity it names
        (`_column_members`)."""
        resolved = self.shapes.get(op_id)
        kept = dict(parties.kept)
        for role in resolved.columns if resolved is not None else ():
            key = (role.requirement_id, role.column)
            if key in kept:
                kept[key] = frozenset(self._column_members(op_id, role, side=side))
        return parties._replace(kept=kept)

    def _report_share_units(self, op_id: str, numerator: str, denominator: str) -> None:
        self._issue(
            CompileIssueCode.SHARE_UNITS_DIFFER,
            f"operation {op_id!r} takes a share of a numerator in {numerator} over a "
            f"denominator in {denominator}. share_of divides two sides in one unit or two "
            "with none; quotient_of divides one measure by another in any two units",
            operation_id=op_id,
        )

    def _report_unit_unbound(
        self,
        op_id: str,
        *,
        unbound: DatasetRequirement | None,
        bound: DatasetRequirement | None,
        bound_unit: str,
    ) -> None:
        """Report `FRAME_UNIT_UNBOUND` for a side declaring no unit against one in `bound_unit`.

        `unbound` is the requirement whose one source states the unit-less
        side's unit, and the issue names it as one a source declaring
        `bound_unit` would clear. `None` when no one source does, as for a sum
        of two unit-less sources, and the issue names no requirement change.
        """
        tool = self.operations[op_id].kind.value
        unbound_side = (
            f"requirement {unbound.id!r}, whose source declares no unit,"
            if unbound is not None
            else "one side, which declares no unit,"
        )
        bound_side = f"requirement {bound.id!r}" if bound is not None else "the other"
        clears = (
            f"; a source for requirement {unbound.id!r} that declares {bound_unit} would also "
            "clear it"
            if unbound is not None
            else ""
        )
        self._issue(
            CompileIssueCode.FRAME_UNIT_UNBOUND,
            f"operation {op_id!r} sets {unbound_side} against {bound_side} in {bound_unit}. "
            f"{tool} pairs two sides in one unit or two with none, so no operation computes "
            f"this from these sources{clears}",
            operation_id=op_id,
            requirement_id=unbound.id if unbound is not None else None,
        )

    def _check_side(
        self, op_id: str, side: Side, *, keyed: str | None = None
    ) -> DatasetRequirement | None:
        """Check what `side` reads, and return the one dataset requirement it rests on, if one."""
        if side.entity is None:
            self._check_whole_side(op_id, side, keyed=keyed)
        else:
            self._check_names_known(op_id, side.input, [side.entity])
        return self._requirement_upstream(side.input)

    def _check_whole_side(self, op_id: str, side: Side, *, keyed: str | None) -> None:
        """Report `ENTITY_REQUIRED` when a side naming no entity still holds several series.

        A side keyed by an axis (`_keyed_axes`) reads one series per member
        of the column `keyed` names, so that column is left out and every
        other column is held to the rule.

        Reads the side's own resolved shape, the frame at `side.input`, as
        `planner.plan._check_side_entity_is_named` reads the plan's. A role
        column an aggregate or a rank collapsed is gone. A filter's narrowed
        flag says only that it named entities, so each column reads the
        labels still reaching the side (`_retained_labels`): a filter keeping
        one leaves one series, a filter keeping two leaves two, and the issue
        names those two. A breakdown's column holds codes and is left to the
        operation. Each column is read against the requirement and source it
        came from (`_role_upstream`), so a side reading a keyed `share_of`
        or `quotient_of` result, which rests on two retrievals, is held to
        the rule on that result's key column. One surviving column makes the
        side ambiguous, checked in this order: a column on which several of
        the entities its requirement names still reach the side, an open
        column, whose members nobody named (`planner.shapes.open_on_whole_side`,
        which the plan refuses on too), or a column on which several of
        the labels its source resolves still reach it.
        """
        resolved = self.shapes.get(side.input)
        if resolved is None:
            return
        key = role_named(resolved.columns, keyed) if keyed is not None else None
        columns = [
            (column, upstream)
            for column in resolved.columns
            if not column.breakdown
            and column is not key
            and (upstream := self._role_upstream(column)) is not None
        ]
        held = [
            (column, upstream, self._retained_labels(side.input, column))
            for column, upstream in columns
            if not column.open
        ]
        pooled = [
            (requirement, names)
            for column, (source, requirement), kept in held
            if len(names := _names_on_column(requirement, source, column.column, kept)) > 1
        ]
        labels = [
            (source, requirement, column_labels)
            for column, (source, requirement), kept in held
            if len(column_labels := _labels_on_column(source, column.column, kept)) > 1
        ]
        upstreams = dict(columns)
        # `columns` already leaves out the key and the breakdown.
        open_column = open_on_whole_side(list(upstreams), keyed=None)
        # Only an un-keyed share or quotient takes one figure on each side,
        # and `axis` would key its numerator.
        reader = self.operations.get(op_id)
        one_figure = (
            isinstance(reader, ShareOfOperation | QuotientOfOperation) and reader.axis is None
        )
        keyable = one_figure and side == reader.numerator
        pool = pooling_remedy(one_figure=one_figure, each_side=True)
        if pooled:
            names = [name for _, column_names in pooled for name in column_names]
            self._issue(
                CompileIssueCode.ENTITY_REQUIRED,
                f"operation {op_id!r} takes a whole side from {side.input!r}, whose "
                f"requirement names several entities on one side of the flow {names!r}; "
                f"say which, or {pool}",
                operation_id=op_id,
                requirement_id=pooled[0][0].id,
            )
        elif open_column is not None:
            # A side can name only an entity its requirement names, so it has no
            # way to say which open members it reads.
            _, requirement = upstreams[open_column]
            self._issue(
                CompileIssueCode.ENTITY_REQUIRED,
                f"operation {op_id!r} takes a whole side from {side.input!r}, "
                f"{open_whole_side_reason(open_column, one_figure=one_figure, keyable=keyable)}",
                operation_id=op_id,
                requirement_id=requirement.id,
            )
        elif labels:
            source, requirement, _ = labels[0]
            resolved_labels = [label for _, _, column_labels in labels for label in column_labels]
            self._issue(
                CompileIssueCode.ENTITY_REQUIRED,
                f"operation {op_id!r} takes a whole side from {side.input!r}, whose source "
                f"{source.spec_id} resolves several entities {resolved_labels!r}; say which",
                operation_id=op_id,
                requirement_id=requirement.id,
            )

    def _check_source_width(self) -> None:
        """Report a source resolving entities the requirement never named, folded in or ranked alongside.

        A retrieval writes no `scope` (see `_retrieve_arguments`), so the
        frame carries every entity the definition holds. A surplus role
        column (the source binds a party there the requirement does not name
        on it, `compiler.evidence.binds_unnamed`) that no filter has narrowed
        to the named ones carries those flags through every step
        (`compiler.shapes._carry_columns`), so a reader only reads its own
        input's shape. Three readers report, each once:

        - an aggregate grouped by no entity, or a whole side of a two-sided
          step (`_pooled_sides`), whose figure folds the column in;
        - a `named` rank, which claims to rank exactly the entities a filter
          kept on its axis, so a column elsewhere on the frame leaks an
          uninvited entity into the ranking it reduces over;
        - a `population` rank over a column other than its axis on which the
          requirement names a party, since its reduction folds the unnamed
          parties there into each entity it ranks. Its axis is the wider
          field it states, and a column the requirement names nobody on is one
          no filter could narrow.

        A `population` rank whose axis names no one column of its input, or
        that states no reduction, is left to `RANK_AXIS_REQUIRED`,
        `INPUT_SHAPE_UNSUPPORTED` or `RANK_REDUCTION_REQUIRED`, which report it
        already. The reason names the column by its role. Where the requirement
        names a party on the column (`_names_a_party_on`), the repair is the
        filter to add, under the one role a filter on the read would accept
        for that column (`_filter_role`), or with no role where none would;
        elsewhere it is to name on the read the parties the question asks for.

        A growth, an aggregate by entity, a filter and a join keep one row per
        entity, so the unnamed parties stay rows of their own and none of them
        is reported.
        """
        for operation in self.operations.values():
            if not isinstance(operation, RankOperation):
                self._report_source_width(
                    operation.id,
                    _pooled_sides(operation),
                    verb="pools them with the entities it does",
                )
                continue
            if operation.among is RankAmong.NAMED:
                self._report_source_width(
                    operation.id,
                    ((operation.input, None),),
                    verb="ranks them alongside the entities it names",
                )
                continue
            resolved = self.shapes.get(operation.input)
            axis = _axis_column(resolved.columns, operation.axis) if resolved else None
            if axis is None or operation.reduction is None:
                # `RANK_AXIS_REQUIRED`, `INPUT_SHAPE_UNSUPPORTED` or
                # `RANK_REDUCTION_REQUIRED` reports the rank first.
                continue
            self._report_source_width(
                operation.id,
                ((operation.input, None),),
                verb=f"{_RANK_FOLDS[operation.reduction]} each entity it ranks",
                named_only=True,
                skip=axis,
            )

    def _report_source_width(
        self,
        operation_id: str,
        sides: Sequence[tuple[str, str | None]],
        *,
        verb: str,
        named_only: bool = False,
        skip: ResolvedRole | None = None,
    ) -> None:
        """Report `operation_id` if `_first_unnarrowed_surplus_role` finds a column among `sides`."""
        role = self._first_unnarrowed_surplus_role(sides, named_only=named_only, skip=skip)
        if role is None:
            return
        requirement = self.requirements.get(role.requirement_id)
        source = self._source_of(role.requirement_id)
        if not isinstance(requirement, DatasetRequirement) or source is None:
            return
        surplus = _surplus_labels(requirement, source, role.column)
        phrase_of_column = (
            PLACE_PHRASE if role.place and role.role in (None, role.column) else role.role
        )
        # A filter keeps named parties, so it is the repair only on a column the
        # requirement names one on; on any other, the read names the ones the
        # question asks for first.
        repair = (
            f"name on {requirement.id!r} the parties on {phrase_of_column!r} the question asks for"
        )
        if self._names_a_party_on(role):
            read = self.shapes.get(self._retrieve_by_requirement.get(requirement.id, ""))
            phrase = _filter_role(
                requirement, source, role.column, read.columns if read is not None else ()
            )
            on = f" on {phrase!r}" if phrase is not None else ""
            repair = f"filter {requirement.id!r}{on} to the parties it names before that step"
        self._issue(
            CompileIssueCode.SOURCE_WIDER_THAN_REQUIREMENT,
            f"source {source.spec_id} resolves {surplus!r} on {phrase_of_column!r}, which "
            f"requirement {requirement.id!r} does not name there, and operation "
            f"{operation_id!r} {verb}; {repair}",
            operation_id=operation_id,
            requirement_id=requirement.id,
        )

    def _first_unnarrowed_surplus_role(
        self,
        sides: Sequence[tuple[str, str | None]],
        *,
        named_only: bool = False,
        skip: ResolvedRole | None = None,
    ) -> ResolvedRole | None:
        """The first surplus column no filter has narrowed that a reader pools among `sides`'
        own shapes.

        Each of `sides` is an input and the role phrase its reader keys it
        by (`_pooled_sides`): the reader keeps one series per member of that
        column, so a surplus member there stays a row of its own. With
        `named_only`, the population rank's reading, only a column the
        requirement names a party on counts (`_names_a_party_on`), and `skip`,
        a population rank's axis, is the field the rank states. An open axis
        and a breakdown's codes bind no entity, so neither is ever surplus
        (`compiler.shapes._retrieve_resolved`). Reads
        `self.shapes[input_id].columns` directly, in the order `sides` names
        them -- deterministic, and enough for one issue naming one
        requirement, since a pooling operation with several surplus sides
        still gets exactly one.
        """
        for input_id, keyed in sides:
            resolved = self.shapes.get(input_id)
            if resolved is None:
                continue
            key = role_named(resolved.columns, keyed) if keyed is not None else None
            for role in resolved.columns:
                if not role.surplus or role.narrowed or role is key or role is skip:
                    continue
                if not named_only or self._names_a_party_on(role):
                    return role
        return None

    def _names_a_party_on(self, role: ResolvedRole) -> bool:
        """Whether `role`'s requirement names a party its source binds on `role`'s column
        (`compiler.evidence.named_by_column`)."""
        requirement = self.requirements.get(role.requirement_id)
        source = self._source_of(role.requirement_id)
        if not isinstance(requirement, DatasetRequirement) or source is None:
            return False
        return role.column in named_by_column(requirement, source)

    def _check_capabilities(self) -> None:
        drift_by_tool: dict[ToolId, list[SchemaDrift]] = {}
        for d in schema_drift(self.capabilities, self.schemas):
            drift_by_tool.setdefault(d.tool, []).append(d)
        for operation in self.operations.values():
            candidates = capabilities_for(operation.kind, self.capabilities)
            if not candidates:
                self._issue(
                    CompileIssueCode.NO_CAPABILITY,
                    f"no tool implements {operation.kind.value!r} operations",
                    operation_id=operation.id,
                )
                continue
            if len(candidates) > 1:
                self._issue(
                    CompileIssueCode.AMBIGUOUS_CAPABILITY,
                    f"{len(candidates)} tools implement {operation.kind.value!r} operations",
                    operation_id=operation.id,
                )
                continue
            (capability,) = candidates
            schema = self.schemas.get(capability.tool.name)
            if schema is None or schema.server != capability.tool.server:
                self._issue(
                    CompileIssueCode.UNKNOWN_TOOL,
                    f"{capability.tool.server} serves no tool named {capability.tool.name!r}",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            unusable = unusable_schema_reason(schema.parameters)
            if unusable is not None:
                self._issue(
                    CompileIssueCode.BAD_TOOL_SCHEMA,
                    f"{capability.tool.name!r} declares an unusable argument schema: {unusable}",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            hash_error = schema_hash_error(schema.parameters) or schema_hash_error(
                schema.output_schema
            )
            if hash_error is not None:
                self._issue(
                    CompileIssueCode.BAD_TOOL_SCHEMA,
                    f"{capability.tool.name!r} declares a schema that cannot be hashed: "
                    f"{hash_error}",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            tool_drift = drift_by_tool.get(capability.tool, [])
            drifted = [d for d in tool_drift if d.pinned is not None]
            unpinned = [d for d in tool_drift if d.pinned is None]
            if drifted:
                d = drifted[0]
                self._issue(
                    CompileIssueCode.CAPABILITY_SCHEMA_DRIFT,
                    f"{capability.tool.name!r} no longer matches its capability row's {d.field} "
                    f"(pinned {d.pinned}, live {d.live}); the row needs re-pinning",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            if unpinned:
                d = unpinned[0]
                self._issue(
                    CompileIssueCode.CAPABILITY_UNPINNED,
                    f"{capability.tool.name!r} declares a {d.field} its capability row does not "
                    f"pin (live {d.live}); the row needs pinning",
                    operation_id=operation.id,
                    tool=capability.tool,
                )
                continue
            self.tools[operation.id] = (capability, schema)

    # -- building --------------------------------------------------------------------

    def _build_steps(self) -> None:
        """Build a step for each operation whose arguments can be written.

        A rolling step's arguments name the population the newest period is
        taken over, which rests on what the steps above and below it keep, so
        the rolling steps are completed once every step's arguments are
        written. Every other step's arguments are checked first. A rolling step's
        are checked before the walk with a placeholder population
        (`compiler.arguments.with_bound_population`), which tells the walk the steps
        it is to pass over (`_populations`). When the walk states the step's
        population, the step is checked with it instead, as the tool reads it, and a
        population that breaks a rule of the tool's, such as the length of an
        entity ref, is refused with the rest. Otherwise the placeholder check's
        refusals are reported and the step is left unbuilt. Either way a rolling
        step is checked, and reports `BAD_ARGS`, once.

        A walk that passed over a refused step's chains states a part of the
        group's population, and a rule it breaks the whole population breaks too.
        So each rolling step of the group the placeholder check passed is checked
        with that part and left unbuilt, and a refusal only the chains passed over
        would show waits until the refused step is repaired.
        """
        written: dict[str, Arguments] = {}
        unchecked: dict[str, list[str]] = {}
        for op_id in self.order:
            operation = self.operations[op_id]
            if op_id not in self.tools:
                continue
            capability, schema = self.tools[op_id]
            built = self._arguments(operation)
            if built is None:
                continue
            written[op_id] = built
            self._check_bindings(operation, capability, built[1])
            if ROLLING_PARAMETER in built[0]:
                unchecked[op_id] = self._argument_errors(
                    operation, capability, schema, with_bound_population(built[0]), built[1]
                )
                continue
            self._check_arguments(operation, capability, schema, *built)
            self._build_step(op_id, *built)
        if not unchecked:
            return
        populations = self._populations(
            written, refused={op_id for op_id, errors in unchecked.items() if errors}
        )
        for op_id, placeholder_errors in unchecked.items():
            operation = self.operations[op_id]
            capability, schema = self.tools[op_id]
            walked = populations.get(op_id)
            if walked is None or (
                walked.skipped is not None and (placeholder_errors or not walked.population)
            ):
                self._report_bad_args(operation, capability, placeholder_errors)
                continue
            args, bindings = written[op_id]
            completed = with_population(args, walked.population)
            self._check_arguments(operation, capability, schema, completed, bindings)
            if walked.skipped is None:
                self._build_step(op_id, completed, bindings)

    def _build_step(
        self, op_id: str, args: dict[str, JsonValue], bindings: dict[str, Binding]
    ) -> None:
        capability, schema = self.tools[op_id]
        self.steps[op_id] = WorkflowStep(
            id=op_id,
            operation_id=op_id,
            tool=capability.tool,
            args=args,
            bindings=bindings,
            implementation_version=capability.implementation_version,
            input_schema_hash=schema.input_schema_hash,
            output_schema_hash=schema.output_schema_hash,
            expected_role_keys=self._expected_role_keys(op_id),
        )

    def _populations(
        self, written: Mapping[str, Arguments], *, refused: Collection[str]
    ) -> dict[str, GroupPopulation]:
        """The population each rolling step carries, by step id, for the groups whose
        population can be built, in whole or in part.

        The steps that stand on one newest period form a group and carry one
        population: one entry for each chain from a terminal step, through one of
        them, down to a retrieval (`compiler.rolling.group_populations`). Each group
        is walked alone, over the chains through it, so a step on none of them is
        never read. No group is walked when a step has no arguments, which an issue
        already explains.

        A step refused as `BAD_ARGS`, or a rolling step of `refused`, whose
        arguments form no op-spec ends the walk of its terminal's tree; the
        group's other trees are still walked, so their faults are reported, and
        the group's population is the part they state, naming that step as
        `skipped`. Any other step whose arguments form no op-spec
        (`OpSpecUnbuiltError`) passed the argument check, which builds it as the
        walk does, so the two builds disagree. That, an engine refusal to walk the steps
        (`AnalysisRefused`), or a pairing that states no keys is the compiler's own
        fault, which no revision of the plan repairs: it is logged and reported as
        `ROLLING_STEPS_REFUSED` on the group's first rolling step. A group whose
        chains keep no series of a retrieval is reported as
        `ROLLING_POPULATION_UNUSABLE` on that retrieval. A retrieval or step that
        two groups share reports each fault once.
        """
        if set(written) != set(self.order):
            return {}
        refused = {
            *refused,
            *(
                issue.operation_id
                for issue in self.issues
                if issue.code is CompileIssueCode.BAD_ARGS and issue.operation_id is not None
            ),
        }
        roots = {
            op_id: self._root(operation, written[op_id][0])
            for op_id in self.order
            if isinstance(operation := self.operations[op_id], RetrieveOperation)
        }
        frame_slots = {
            op_id: [
                declared.parameter
                for declared in self.tools[op_id][0].inputs
                if declared.artifact is ArtifactKind.FRAME_REF
            ]
            for op_id in self.order
            if op_id not in roots
        }
        verbs = {op_id: self.tools[op_id][0].tool.name for op_id in frame_slots}
        terminal = set(self.translation.terminal)
        populations: dict[str, GroupPopulation] = {}
        reported: set[tuple[CompileIssueCode, str]] = set()
        for members in step_groups(written):
            try:
                group = group_populations(
                    written,
                    members=members,
                    terminal=[op_id for op_id in self.order if op_id in terminal],
                    roots=roots,
                    verbs=verbs,
                    frame_slots=frame_slots,
                    refused=refused,
                )
            except (PopulationEmptyError, PopulationLevelColumnMissingError) as exc:
                named = next(
                    self.operations[op_id]
                    for op_id, root in roots.items()
                    if root.spec_id == exc.spec_id
                )
                code = CompileIssueCode.ROLLING_POPULATION_UNUSABLE
                reason = f"a period of this plan follows the newest data, and {exc}"
            except (OpSpecUnbuiltError, AnalysisRefused, PairingKeysUnstatedError):
                # The compiler writes every argument the walk reads, the verb of every
                # step included, and checked each step the walk builds, so a step it
                # cannot build or a refusal is its own fault. It names no retrieval,
                # so the issue names the group's first rolling step.
                logger.exception("the populations walk refused the compiled rolling steps")
                named = self.operations[members[0]]
                code = CompileIssueCode.ROLLING_STEPS_REFUSED
                reason = (
                    "a period of this plan follows the newest data, and the compiler wrote "
                    "steps whose population it cannot state"
                )
            else:
                populations.update(dict.fromkeys(members, group))
                continue
            if (code, named.id) not in reported:
                reported.add((code, named.id))
                self._issue(
                    code,
                    reason,
                    operation_id=named.id,
                    requirement_id=named.requirement_id,
                )
        return populations

    def _root(self, operation: RetrieveOperation, args: Mapping[str, JsonValue]) -> Root:
        """`operation`'s retrieval as a population reads it.

        Its columns are the ones a binding the compiler writes may name, which
        are every role the source resolves an entity under, the columns of the
        retrieval's own shape, and the place-type column when the retrieval
        asks for one. The frame's own spelling of them is known once it is
        retrieved (`compiler.frame_columns`).
        """
        source = self.sources[operation.id]
        requirement = self.requirements.get(operation.requirement_id)
        columns = {entity.role for entity in source.entities}
        columns.update(self._columns_of(operation.id) or ())
        if self._read_by_level_filter(operation.id):
            columns.update(type_column(column) for column in self._columns_of(operation.id) or ())
        named: dict[str, tuple[str, ...]] = {}
        if isinstance(requirement, DatasetRequirement):
            for entity in requirement.entities:
                for member in named_members(entity, source):
                    if member.ref not in named.get(member.role, ()):
                        named[member.role] = (*named.get(member.role, ()), member.ref)
        return Root(spec_id=source.spec_id, columns=frozenset(columns), named=named)

    def _expected_role_keys(self, op_id: str) -> tuple[str, ...]:
        """The prediction frozen onto `op_id`'s step: its own resolved shape's role columns.

        Sorted the way `Frame.build` sorts them, through
        `grammar.normalize_role_keys` -- an unsorted prediction would fail
        against a correct frame, which is exactly the drift the executor's
        `SHAPE_MISMATCH` check exists to catch. The default (`()`) applies
        to an operation with no resolved shape, which `_arguments` has
        already refused to build a step for unless an issue explains why.
        """
        resolved = self.shapes.get(op_id)
        if resolved is None:
            return ()
        return normalize_role_keys(role.column for role in resolved.columns)

    def _arguments(self, operation: Operation) -> Arguments | None:
        """Write the tool arguments for `operation`, or `None` if a dependency was refused."""
        writers: dict[type, Callable[[Any], Arguments | None]] = {
            RetrieveOperation: self._retrieve_arguments,
            AggregateOperation: self._aggregate_arguments,
            GrowthOperation: self._growth_arguments,
            CompareOperation: self._compare_arguments,
            SumOfOperation: self._sum_of_arguments,
            RankOperation: self._rank_arguments,
            ShareOfOperation: self._divided_arguments,
            QuotientOfOperation: self._quotient_of_arguments,
            JoinOperation: self._join_arguments,
            FilterOperation: self._filter_arguments,
        }
        return writers[type(operation)](operation)

    def _retrieve_arguments(self, operation: RetrieveOperation) -> Arguments | None:
        """Write `spec_id` and `stat_vars` for a family.

        `stat_vars` is the source's `stat_var_reading`: `sum` asks apis
        to sum the family's members into one series, `separate` keeps one
        per member. It sits outside the definition's identity, so it
        re-mints nothing.

        `breakdown` is the requirement's code system at the level
        `compiler.shapes.breakdown_level` sets from the codes the source
        names: apis sums the family within each code rolled up to that level,
        so the frame carries one series per code under the family's own ref.

        `place_types` is written for a retrieval a place-level filter reads
        (`_read_by_level_filter`): it adds the type column for the role that
        filter keeps at one level. A flow rendering includes both parties'
        type columns and their kinds. Rendering only, so it re-mints nothing
        either.

        `without_party_totals` is written for every flow retrieval (a source
        with a flow role column among its stated or open entity axes). A flow
        side its source leaves open holds single parties and group totals of
        them, so the frame of a flow retrieval holds each open side's parties
        without their group totals, for every verb that reads it. It names a
        frame of its own, and re-mints no definition.

        No `scope` is written, even when the source resolves more entities
        than the requirement names. `get_data`'s contract is that any scope
        re-mints the definition under a new identity, and the executor's
        drift check refuses a manifest whose identity differs from the
        approved source's -- so a scoped retrieval would fail its own
        approval on every run. A source wider than its requirement is
        instead reported by `_check_source_width` where an operation would
        pool the surplus.
        """
        source = self.sources.get(operation.id)
        if source is None:
            return None
        args: dict[str, JsonValue] = {"spec_id": source.spec_id}
        if source.stat_var_reading is not None:
            args["stat_vars"] = source.stat_var_reading.value
        requirement = self.requirements.get(operation.requirement_id)
        if isinstance(requirement, DatasetRequirement) and requirement.breakdown is not None:
            # `_check_breakdown` refuses a source whose level is unknown.
            level = breakdown_level(requirement.breakdown, source)
            args["breakdown"] = {
                "code_system": BREAKDOWN_CODE_SYSTEMS[requirement.breakdown.dimension],
                "level": requirement.breakdown.level if level is None else level,
            }
        if self._read_by_level_filter(operation.id):
            args["place_types"] = True
        if cuts_party_totals(source):
            args["without_party_totals"] = True
        return args, {}

    def _read_by_level_filter(self, retrieve_id: str) -> bool:
        """Whether a filter keeping one level of place reads `retrieve_id`, directly or through other filters."""
        return any(
            isinstance(operation, FilterOperation)
            and keeps_one_level(operation.predicates)
            and self._through_filters(operation.input) == retrieve_id
            for operation in self.operations.values()
        )

    def _through_filters(self, op_id: str) -> str:
        """The operation `op_id` reads through filters alone: `op_id` itself when it is no filter."""
        seen = set[str]()
        while isinstance(read := self.operations.get(op_id), FilterOperation) and op_id not in seen:
            seen.add(op_id)
            op_id = read.input
        return op_id

    def _aggregate_arguments(self, operation: AggregateOperation) -> Arguments | None:
        """An aggregate's arguments: its `group_by` as literal columns (`_group_columns`),
        each open column the aggregate summing a whole's open side keeps apart
        (`planner.plan.HistorySplit.kept_open`) among them."""
        resolved = self.shapes.get(operation.input)
        if resolved is None:
            return None
        group_by = _group_columns(
            operation.group_by,
            resolved.columns,
            kept_open=self.kept_open.get(operation.requirement_id, ()),
        )
        args: dict[str, JsonValue] = {
            "aggregation": operation.reduction.value,
            "group_by": list(group_by),
        }
        return args, {"frame_ref": _frame_from(operation.input)}

    def _growth_arguments(self, operation: GrowthOperation) -> Arguments | None:
        columns = self._columns_of(operation.input)
        if columns is None:
            return None
        args: dict[str, JsonValue] = {
            "window_start": str(operation.window_start),
            "window_end": str(operation.window_end),
            "entity_by": list(columns),
        }
        if operation.change is not GrowthChange.RELATIVE:
            args["change"] = operation.change.value
        if operation.rolling is not None:
            args[ROLLING_PARAMETER] = window_overlay(operation.rolling)
        return args, {"frame_ref": _frame_from(operation.input)}

    def _compare_arguments(self, operation: CompareOperation) -> Arguments | None:
        return self._two_sided_arguments(operation.id, operation.left, operation.right)

    def _two_sided_arguments(self, op_id: str, left: Side, right: Side) -> Arguments | None:
        """The frames and entity bindings of a two-slice verb, `compare` or `sum_of`."""
        args: dict[str, JsonValue] = {}
        bindings = {"frame_ref": _frame_from(left.input)}
        if right.input != left.input:
            bindings["right_frame_ref"] = _frame_from(right.input)
        for parameter, side in (("left_entity", left), ("right_entity", right)):
            if side.entity is None:
                continue
            resolved = self._side_entity(op_id, side)
            if resolved is None:
                return None
            args[parameter] = {resolved.role: resolved.ref}
        return args, bindings

    def _sum_of_arguments(self, operation: SumOfOperation) -> Arguments | None:
        """`_compare_arguments`' sides, plus each side's unit pin (`_unit_pins`).

        analysis-mcp checks the two resolved units agree whether or not a
        side is pinned.
        """
        built = self._two_sided_arguments(operation.id, operation.left, operation.right)
        if built is None:
            return None
        args, bindings = built
        args.update(
            self._unit_pins((("left_unit", operation.left), ("right_unit", operation.right)))
        )
        return args, bindings

    def _unit_pins(self, sides: Sequence[tuple[str, Side]]) -> dict[str, JsonValue]:
        """Each side's unit parameter, pinned to the unit ref its fetched frame declares (`_frame_unit`).

        A pin narrows a side to the rows in that unit, so a frame holding
        several units is read in the one its source resolved, and only a unit
        ref says that ahead. A side bound to a unit by request is left
        unpinned. Its frame is converted to one unit, which its cells state
        with whose prices deflated it (`deflation_basis`), a fact of the
        conversion the request does not carry. So is a side whose source
        declares no unit, whose frame unit cannot be known ahead, or whose
        frame is in a composed unit. analysis-mcp pairs the units each side
        resolves to either way (`cross_frame_unit_mismatch`).
        """
        pins: dict[str, JsonValue] = {}
        for parameter, side in sides:
            unit = self._side_unit(side.input)
            if isinstance(unit, str):
                pins[parameter] = unit
        return pins

    def _divided_arguments(
        self, operation: ShareOfOperation | QuotientOfOperation
    ) -> Arguments | None:
        """The frames, entity bindings and keys of a dividing verb, `share_of` or `quotient_of`."""
        args: dict[str, JsonValue] = {}
        bindings = {"frame_ref": _frame_from(operation.numerator.input)}
        if operation.denominator.input != operation.numerator.input:
            bindings["denominator_frame_ref"] = _frame_from(operation.denominator.input)
        for parameter, side in (
            ("numerator_entity", operation.numerator),
            ("denominator_entity", operation.denominator),
        ):
            if side.entity is None:
                continue
            resolved = self._side_entity(operation.id, side)
            if resolved is None:
                return None
            args[parameter] = {resolved.role: resolved.ref}
        keyed = self._key_arguments(operation)
        if keyed is None:
            return None
        args.update(keyed)
        return args, bindings

    def _quotient_of_arguments(self, operation: QuotientOfOperation) -> Arguments | None:
        """`_divided_arguments`, plus each side's unit pin (`_unit_pins`).

        The two pins may differ: a quotient takes any pair of units and
        composes the result's from them.
        """
        built = self._divided_arguments(operation)
        if built is None:
            return None
        args, bindings = built
        args.update(
            self._unit_pins(
                (
                    ("numerator_unit", operation.numerator),
                    ("denominator_unit", operation.denominator),
                )
            )
        )
        return args, bindings

    def _key_arguments(
        self, operation: ShareOfOperation | QuotientOfOperation
    ) -> dict[str, JsonValue] | None:
        """`numerator_by`/`denominator_by`, keyed by name so canonicalisation cannot mispair them.

        Resolves the literal column each side's key (`_keyed_axes`) names
        from that side's own resolved shape; `None` when a lookup fails,
        which `_check_key_axes` has already reported as `SHARE_KEY_UNKNOWN`.
        An un-keyed numerator writes neither argument. A denominator read
        whole writes no `denominator_by`, so every key divides by its one
        total, the engine's own default.
        """
        numerator_axis, denominator_axis = _keyed_axes(operation)
        if numerator_axis is None:
            return {}
        numerator_role = self._key_column(operation.numerator, numerator_axis)
        if numerator_role is None:
            return None
        keyed: dict[str, JsonValue] = {"numerator_by": [numerator_role.column]}
        if denominator_axis is not None:
            denominator_role = self._key_column(operation.denominator, denominator_axis)
            if denominator_role is None:
                return None
            keyed["denominator_by"] = {numerator_role.column: denominator_role.column}
        return keyed

    def _key_column(self, side: Side, axis: str) -> ResolvedRole | None:
        """The column of `side`'s own frame that `axis` names, or `None` when it carries none."""
        resolved = self.shapes.get(side.input)
        return None if resolved is None else role_named(resolved.columns, axis)

    def _side_entity(self, op_id: str, side: Side) -> ResolvedEntity | None:
        """Resolve `side.entity` on the frame the side reads, or `None` if no argument can be built for it.

        Only called once `side.entity is not None`. Reports the issue that
        stops it (`_frame_entity`); a name no requirement behind the frame
        states is already `unknown_entity` from `_check_side`.
        """
        assert side.entity is not None
        found = self._frame_entity(op_id, side.input, side.entity)
        if isinstance(found, CompileIssue):
            self.issues.append(found)
            return None
        if found is None:
            return None
        if len(found) > 1:
            self._issue(
                CompileIssueCode.ENTITY_AMBIGUOUS,
                f"operation {op_id!r} names {side.entity!r} on a side, a set whose members "
                f"{[member.label for member in found]!r} are each a series of their own, and "
                "a side reads one; filter the frame to the set and aggregate it by period "
                "first",
                operation_id=op_id,
            )
            return None
        return found[0]

    def _rank_arguments(self, operation: RankOperation) -> Arguments | None:
        upstream = self.shapes.get(operation.input)
        if upstream is None:
            return None
        axis_column = _axis_column(upstream.columns, operation.axis)
        if axis_column is None:
            # Already reported: `RANK_AXIS_REQUIRED` (several roles, none
            # named) or `INPUT_SHAPE_UNSUPPORTED` (an axis naming nothing
            # the input carries).
            return None
        args: dict[str, JsonValue] = {
            "rank_by": [axis_column.column],
            "ascending": operation.direction is RankDirection.LOWEST_FIRST,
        }
        if operation.reduction is not None:
            args["aggregation"] = operation.reduction.value
        if operation.window_start is not None:
            args["window_start"] = str(operation.window_start)
        if operation.window_end is not None:
            args["window_end"] = str(operation.window_end)
        if operation.per_period:
            args["per_period"] = True
        if operation.limit is not None:
            args["limit"] = operation.limit
        if operation.rolling is not None:
            args[ROLLING_PARAMETER] = window_overlay(operation.rolling)
        return args, {"frame_ref": _frame_from(operation.input)}

    def _join_arguments(self, operation: JoinOperation) -> Arguments | None:
        """Write every key explicitly, as `join_keys` in the left frame's names and `right_keys` mapping each to the right's.

        One key per `planner.shapes.join_key_pairs` pair of the two sides'
        resolved roles, the rule `compiler.shapes` refuses a join with none
        on. Written for a same-name key too, so analysis-mcp matches exactly
        the pairs that rule checked.
        """
        left = self.shapes.get(operation.left)
        right = self.shapes.get(operation.right)
        if left is None or right is None:
            return None
        columns = [
            (left_role.column, right_role.column)
            for left_role, right_role in join_key_pairs(left.columns, right.columns)
        ]
        if not columns:
            # Already reported: `INPUT_SHAPE_UNSUPPORTED` from the same rule.
            return None
        args: dict[str, JsonValue] = {
            "join_keys": [left for left, _ in columns],
            "right_keys": dict(columns),
        }
        bindings = {
            "frame_ref": _frame_from(operation.left),
            "right_frame_ref": _frame_from(operation.right),
        }
        return args, bindings

    def _filter_arguments(self, operation: FilterOperation) -> Arguments | None:
        predicates: list[JsonValue] = []
        for predicate in operation.predicates:
            if isinstance(predicate, ValueThreshold):
                predicates.append(
                    {
                        "kind": "ordered_threshold",
                        "column": VALUE_COLUMN,
                        "op": predicate.op,
                        "value": predicate.value,
                    }
                )
            elif isinstance(predicate, PeriodThreshold):
                threshold: dict[str, JsonValue] = {
                    "kind": "ordered_threshold",
                    "column": TIME_PERIOD_COLUMN,
                    "op": predicate.op,
                    "value": str(predicate.year),
                }
                if predicate.rolling is not None:
                    threshold[ROLLING_PARAMETER] = rolling_ref(predicate.rolling)
                predicates.append(threshold)
            elif isinstance(predicate, PeriodIn):
                # An annual frame labels each row with its year as `YYYY`.
                predicates.append(
                    {
                        "kind": "category_match",
                        "column": TIME_PERIOD_COLUMN,
                        "values": [str(year) for year in predicate.years],
                    }
                )
            elif isinstance(predicate, PlaceLevel):
                column = self._place_level_column(operation, predicate)
                if column is None:
                    return None
                predicates.append(
                    {
                        "kind": "place_level",
                        "column": type_column(column),
                        "level": predicate.level.value,
                        **({"strict": True} if predicate.strict else {}),
                    }
                )
            else:
                written = self._entity_in_argument(operation, predicate)
                if written is None:
                    return None
                predicates.append(written)
        args: dict[str, JsonValue] = {"predicates": predicates}
        if rolls(operation):
            # The population every rolling step carries is written in `_build_steps`.
            args[ROLLING_PARAMETER] = {}
        return args, {"frame_ref": _frame_from(operation.input)}

    def _place_level_column(self, operation: FilterOperation, predicate: PlaceLevel) -> str | None:
        """The input role whose type column a place-level predicate reads (`level_roles`)."""
        resolved = self.shapes.get(operation.input)
        if resolved is None:
            return None
        candidates = level_roles(predicate, resolved.columns)
        if len(candidates) != 1:
            named = predicate.role or "an omitted role"
            self._issue(
                CompileIssueCode.INPUT_SHAPE_UNSUPPORTED,
                f"operation {operation.id!r} has a place_level filter for {named!r}, which "
                f"resolves to {len(candidates)} role columns; state one role",
                operation_id=operation.id,
            )
            return None
        return candidates[0].column

    def _entity_in_argument(
        self, operation: FilterOperation, predicate: EntityIn
    ) -> dict[str, JsonValue] | None:
        columns: set[str] = set()
        refs: list[JsonValue] = []
        for name in predicate.names:
            found = self._frame_entity(operation.id, operation.input, name, role=predicate.role)
            if not isinstance(found, tuple):
                # Unknown, ambiguous, unresolved or on no column of the
                # frame -- already reported by `_check_filter`.
                return None
            for member in found:
                columns.add(member.role)
                if member.ref not in refs:
                    refs.append(member.ref)
        if len(columns) > 1:
            self._issue(
                CompileIssueCode.ENTITY_AMBIGUOUS,
                f"operation {operation.id!r} names entities resolving to different role columns "
                f"{sorted(columns)!r}",
                operation_id=operation.id,
            )
            return None
        (column,) = columns
        return {"kind": "category_match", "column": column, "values": refs}

    def _frame_entity(
        self, op_id: str, input_id: str, name: str, *, role: str | None = None
    ) -> tuple[ResolvedEntity, ...] | CompileIssue | None:
        """Resolve `name` to the entities it names on the frame at `input_id`, one role column.

        Each requirement behind the frame's role columns that states `name`
        (`_named_behind`), under `role` when the operation gives one,
        resolves it against its own source (`_stated_entity`): one entity,
        or a named set's members. So a name on a keyed `share_of`
        or `quotient_of` result resolves on that result's key column, through
        the requirement and source the column came from.

        Returns the issue that stops it, for the caller to report once:
        `entity_ambiguous` when a requirement states `name` under several
        roles and `role` does not narrow it to one, or two requirements
        resolve it differently; `entity_unresolved` when the source does not
        resolve it; `entity_not_on_frame` when it resolves under a column the
        frame does not carry, as a donor does on a result keyed by recipient.
        `None` when no requirement behind the frame states `name`, which
        `_check_names_known` reports as `unknown_entity`, or when the frame's
        requirements cannot be read.
        """
        resolved = self.shapes.get(input_id)
        found: dict[tuple[tuple[str, str], ...], tuple[ResolvedEntity, ...]] = {}
        for source, requirement in self._named_behind(input_id) or ():
            members = self._stated_entity(op_id, name, role, source, requirement)
            if isinstance(members, CompileIssue):
                return members
            if members is not None:
                found[tuple(sorted((one.role, one.ref) for one in members))] = members
        if resolved is None or not found:
            return None
        if len(found) > 1:
            return CompileIssue(
                code=CompileIssueCode.ENTITY_AMBIGUOUS,
                reason=f"operation {op_id!r} names entity {name!r}, which the requirements "
                f"behind {input_id!r} resolve differently {sorted(found)!r}; say which",
                operation_id=op_id,
            )
        (members,) = found.values()
        column = members[0].role
        carried = [one.column for one in resolved.columns]
        if column not in carried:
            return CompileIssue(
                code=CompileIssueCode.ENTITY_NOT_ON_FRAME,
                reason=f"operation {op_id!r} names entity {name!r}, which its source holds "
                f"under column {column!r}, and the frame it reads from {input_id!r} "
                f"carries {carried!r}: that frame holds no series per {column!r} to "
                "pick one from",
                operation_id=op_id,
            )
        return members

    def _stated_entity(
        self,
        op_id: str,
        name: str,
        role: str | None,
        source: SelectedSource,
        requirement: DatasetRequirement,
    ) -> tuple[ResolvedEntity, ...] | CompileIssue | None:
        """The entities of `source` that the entity `requirement` states as `name` names, for `_frame_entity`.

        One entity, or a named set's members on its role column
        (`compiler.evidence.named_members`). `None` when `requirement`
        states no such entity, under `role` when one is given.
        """
        candidates = entities_named(requirement, name, role)
        if not candidates:
            return None
        if len(candidates) > 1:
            return CompileIssue(
                code=CompileIssueCode.ENTITY_AMBIGUOUS,
                reason=f"operation {op_id!r} names entity {name!r}, which requirement "
                f"{requirement.id!r} names under several roles "
                f"{[c.role for c in candidates]!r}; say which",
                operation_id=op_id,
                requirement_id=requirement.id,
            )
        members = named_members(candidates[0], source)
        if not members:
            return CompileIssue(
                code=CompileIssueCode.ENTITY_UNRESOLVED,
                reason=f"operation {op_id!r} names entity {name!r}, which source "
                f"{source.spec_id} does not resolve, so no entity argument can be written",
                operation_id=op_id,
            )
        return members

    def _check_bindings(
        self, operation: Operation, capability: ToolCapability, bindings: Mapping[str, Binding]
    ) -> None:
        declared = {i.parameter: i.artifact for i in capability.inputs}
        for parameter, binding in bindings.items():
            producer = self.tools.get(binding.from_step)
            produced = {o.artifact for o in producer[0].outputs} if producer else set()
            expected = declared.get(parameter)
            if expected is not binding.output or (producer and binding.output not in produced):
                self._issue(
                    CompileIssueCode.ARTIFACT_MISMATCH,
                    f"operation {operation.id!r} binds {parameter!r} to a {binding.output.value} "
                    f"from {binding.from_step!r}; the tool takes {expected and expected.value!r} "
                    f"there and the producer yields {sorted(a.value for a in produced)!r}",
                    operation_id=operation.id,
                    tool=capability.tool,
                )

    def _check_arguments(
        self,
        operation: Operation,
        capability: ToolCapability,
        schema: ToolSchema,
        args: Mapping[str, JsonValue],
        bindings: Mapping[str, Binding],
    ) -> None:
        """Report `BAD_ARGS` for each refusal `_argument_errors` finds."""
        self._report_bad_args(
            operation,
            capability,
            self._argument_errors(operation, capability, schema, args, bindings),
        )

    def _argument_errors(
        self,
        operation: Operation,
        capability: ToolCapability,
        schema: ToolSchema,
        args: Mapping[str, JsonValue],
        bindings: Mapping[str, Binding],
    ) -> list[str]:
        """Why the tool refuses the arguments, one message per refusal.

        A binding the tool does not declare is refused first. The arguments are
        checked against the tool's JSON Schema and, once they fit it, for an
        analysis-mcp verb, against the verb's own op-spec checks
        (`compiler.arguments.op_spec_errors`). Two entity filters naming one
        entity, one under its role and one under none, both write the same
        `category_match`, which analysis-mcp refuses as a predicate stated twice.
        """
        undeclared = [
            f"{capability.tool.name!r} takes no argument named {name!r}"
            for name in undeclared_parameters(bindings, schema.parameters)
        ]
        messages = literal_argument_errors(arguments=args, schema=schema.parameters, bound=bindings)
        if not (undeclared or messages) and capability.tool.server == "analysis-mcp":
            messages = [
                f"operation {operation.id!r} writes arguments {capability.tool.name!r} refuses: "
                f"{message}"
                for message in op_spec_errors(
                    tool=capability.tool.name, arguments=args, bound=bindings
                )
            ]
        return [*undeclared, *messages]

    def _report_bad_args(
        self, operation: Operation, capability: ToolCapability, messages: Sequence[str]
    ) -> None:
        for message in messages:
            self._issue(
                CompileIssueCode.BAD_ARGS, message, operation_id=operation.id, tool=capability.tool
            )

    # -- helpers ---------------------------------------------------------------------

    def _issue(
        self,
        code: CompileIssueCode,
        reason: str,
        *,
        operation_id: str | None = None,
        requirement_id: str | None = None,
        tool: ToolId | None = None,
        finding: EvidenceIssueCode | None = None,
    ) -> None:
        self.issues.append(
            CompileIssue(
                code=code,
                reason=reason,
                operation_id=operation_id,
                requirement_id=requirement_id,
                tool=tool,
                finding=finding,
            )
        )

    def _retrieves(self) -> Iterator[RetrieveOperation]:
        return (op for op in self.operations.values() if isinstance(op, RetrieveOperation))

    def _root_requirement_id(self, op_id: str) -> str | None:
        """The one dataset requirement `op_id`'s shape ultimately rests on, or `None` if it rests on more than one.

        Reads `self.shapes[op_id].shape.roots`, which every transform in
        `planner.shapes` carries or merges forward, so this resolves for a
        single-input chain and for a two-sided operation whose sides happen
        to rest on the one retrieval.
        """
        resolved = self.shapes.get(op_id)
        if resolved is None or len(resolved.shape.roots) != 1:
            return None
        (requirement_id,) = resolved.shape.roots
        return requirement_id

    def _requirement_upstream(self, op_id: str) -> DatasetRequirement | None:
        requirement_id = self._root_requirement_id(op_id)
        if requirement_id is None:
            return None
        requirement = self.requirements.get(requirement_id)
        return requirement if isinstance(requirement, DatasetRequirement) else None

    def _source_upstream(self, op_id: str) -> SelectedSource | None:
        requirement_id = self._root_requirement_id(op_id)
        return self._source_of(requirement_id) if requirement_id is not None else None

    def _reads_unmatched(self, op_id: str) -> bool:
        """Whether operation `op_id` reads, directly or through other steps, a whole
        `_check_whole_sum` found its sum unmatched for, other than retrieving it."""
        if not self.unmatched:
            return False
        seen: set[str] = set()
        pending = list(operation_inputs(self.operations[op_id])) if op_id in self.operations else []
        while pending:
            input_id = pending.pop()
            if input_id in seen or (operation := self.operations.get(input_id)) is None:
                continue
            seen.add(input_id)
            if isinstance(operation, RetrieveOperation):
                if operation.requirement_id in self.unmatched:
                    return True
                continue
            pending.extend(operation_inputs(operation))
        return False

    def _root_requirement_ids(self, op_id: str) -> tuple[str, ...]:
        """Every dataset requirement `op_id`'s shape rests on, or none if it has no shape."""
        resolved = self.shapes.get(op_id)
        return resolved.shape.roots if resolved is not None else ()

    def _source_of(self, requirement_id: str) -> SelectedSource | None:
        retrieve_id = self._retrieve_by_requirement.get(requirement_id)
        return self.sources.get(retrieve_id) if retrieve_id is not None else None

    def _upstream(self, op_id: str) -> Upstream | None:
        """The source and dataset requirement a chain rests on, or `None` if either is missing.

        Either can be missing only once an issue has been reported for it:
        the retrieval was refused a source, the requirement it carries out
        is not a dataset one, or `op_id`'s shape rests on more than one
        retrieval (a compare, sum_of, share_of, quotient_of or join reading two sides
        that do not coincide).
        """
        source = self._source_upstream(op_id)
        requirement = self._requirement_upstream(op_id)
        if source is None or requirement is None:
            return None
        return source, requirement

    def _columns_of(self, op_id: str) -> list[str] | None:
        """The literal columns `op_id`'s own resolved shape carries, or `None` when it has none.

        Reads `self.shapes[op_id].columns` directly -- the operation's own
        immediate shape, not walked back to a root retrieval -- so a rank or
        a growth reading a keyed `share_of` writes that share's own columns
        rather than failing for want of a single retrieval behind it.
        """
        resolved = self.shapes.get(op_id)
        return None if resolved is None else [role.column for role in resolved.columns]

    def _side_identity(self, side: Side) -> tuple[str, SideNames]:
        """What a side is really of: the retrieval its chain rests on, and the names it keeps per column.

        Two sides with the same identity set a series against itself however
        their inputs are named -- `retrieve_a` against `filter(retrieve_a)`.
        Each column the requirement's entities resolve on starts with their
        names, and every `EntityIn` on the side's single-input chain, then
        the side's own entity, narrows the columns its names resolve on
        (`_kept_names`). So two filters of one retrieval keeping Kenya and
        Uganda are two series, as are France to Kenya and Germany to Uganda.
        A chain resting on no single retrieval identifies by its input alone.
        """
        requirement_id = self._root_requirement_id(side.input)
        retrieve_id = (
            self._retrieve_by_requirement.get(requirement_id)
            if requirement_id is not None
            else None
        )
        requirement = self.requirements.get(requirement_id) if requirement_id else None
        if retrieve_id is None or not isinstance(requirement, DatasetRequirement):
            return side.input, (("", (side.entity,)),) if side.entity is not None else ()
        return retrieve_id, self._kept_names(side, requirement, self.sources.get(retrieve_id))

    def _kept_names(
        self, side: Side, requirement: DatasetRequirement, source: SelectedSource | None
    ) -> SideNames:
        """The entity names `side` keeps of `requirement`, per column, sorted by column.

        Walks from the side's input back through filters, aggregates,
        growths and ranks to the retrieval. Each `EntityIn`, and the side's
        own entity last, narrows only the columns its names resolve on
        (`_entity_columns`): France as donor narrows the donors and leaves
        the recipients, and Kenya as `country` narrows the column Ghana as
        `economy` sits on too. A name the requirement does not state
        narrows nothing; `unknown_entity` reports it.
        """
        kept: dict[str, set[str]] = {}
        for entity in requirement.entities:
            for column in _entity_columns(entity, source):
                kept.setdefault(column, set()).add(entity.name)
        narrowings: list[tuple[Sequence[str], str | None]] = []
        operation = self.operations.get(side.input)
        while isinstance(
            operation, FilterOperation | AggregateOperation | GrowthOperation | RankOperation
        ):
            if isinstance(operation, FilterOperation):
                narrowings += [
                    (predicate.names, predicate.role)
                    for predicate in operation.predicates
                    if isinstance(predicate, EntityIn)
                ]
            operation = self.operations.get(operation.input)
        if side.entity is not None:
            narrowings.append(((side.entity,), None))
        for names, role in narrowings:
            by_column: dict[str, set[str]] = {}
            for name in names:
                for entity in entities_named(requirement, name, role):
                    for column in _entity_columns(entity, source):
                        by_column.setdefault(column, set()).add(name)
            for column, named in by_column.items():
                kept[column] &= named
        return tuple(sorted((column, tuple(sorted(names))) for column, names in kept.items()))

    def _topological_order(self) -> list[str]:
        """Order operations so every input precedes its reader, reporting any cycle once.

        A post-order walk driven, and tie-broken, by the canonical order
        `_index_operations` fixed, so the result depends on which operations
        the translation names and not on the order it listed them in.
        """
        order: list[str] = []
        state: dict[str, int] = {}  # 1 = on the current path, 2 = placed

        def visit(op_id: str, path: list[str]) -> None:
            if state.get(op_id) == 2:
                return
            if state.get(op_id) == 1:
                self._issue(
                    CompileIssueCode.CYCLE,
                    f"operations read each other in a cycle: {[*path, op_id]!r}",
                    operation_id=op_id,
                )
                return
            state[op_id] = 1
            inputs = [i for i in operation_inputs(self.operations[op_id]) if i in self.operations]
            for input_id in sorted(inputs, key=lambda i: _canonical_key(self.operations[i])):
                visit(input_id, [*path, op_id])
            state[op_id] = 2
            order.append(op_id)

        for op_id in self.operations:
            visit(op_id, [])
        return order

    def _reachable_from_terminals(self) -> set[str]:
        reachable: set[str] = set()
        pending = [t for t in self.translation.terminal if t in self.operations]
        while pending:
            op_id = pending.pop()
            if op_id in reachable:
                continue
            reachable.add(op_id)
            pending.extend(
                i for i in operation_inputs(self.operations[op_id]) if i in self.operations
            )
        return reachable


def _roles_several(operation: RankOperation, read: ResolvedShape) -> list[str]:
    """The columns of `read` other than the one `operation` ranks by that hold several parties.

    Empty for a frame of one role. A rank naming no axis over several roles
    is `RANK_AXIS_REQUIRED`'s, so it gives none here.
    """
    if len(read.shape.roles) < 2 or operation.axis is None:
        return []
    axis = role_named(read.shape.roles, operation.axis)
    if axis is None:
        return []
    return [
        column.column
        for role, column in zip(read.shape.roles, read.columns, strict=True)
        if role is not axis and not role.single
    ]


def _axis_phrases(columns: Sequence[ResolvedRole]) -> list[str]:
    """The phrase the plan writes to name each of `columns`, sorted, for an issue's reason.

    A column's phrase is its role. A place column whose entities state no
    role carries its literal column as `role`, which `Plan` refuses as an
    axis, so it reads as `PLACE_PHRASE`.
    """
    return sorted(
        {
            PLACE_PHRASE if column.place and column.role == column.column else column.role
            for column in columns
            if column.role is not None
        }
    )


def _part_words(part: JsonValue | _StatVarPart) -> str:
    """One part of a composed unit, in words for an issue's reason."""
    if isinstance(part, _StatVarPart):
        return f"StatVar {part.stat_var!r}"
    return f"unit {part!r}"


# The entity names a two-sided step's side keeps, per column the
# requirement's entities resolve on, sorted by column (`_Build._kept_names`).
type SideNames = tuple[tuple[str, tuple[str, ...]], ...]


def _entity_columns(entity: Entity, source: SelectedSource | None) -> tuple[str, ...]:
    """The columns `entity` resolves on in `source`, as `compiler.shapes` reads a requirement's columns.

    A name resolving on nothing, or a source not yet selected, keeps its
    role phrase, so it narrows only names stated under that phrase; the
    compile reports it apart (`entity_unresolved`, `source_unusable`).
    """
    columns = sorted({member.role for member in named_members(entity, source)}) if source else []
    return tuple(columns) or (f"role:{entity.role or ''}",)


def _keyed_axes(
    operation: ShareOfOperation | QuotientOfOperation,
) -> tuple[str | None, str | None]:
    """The role phrase each side of a dividing verb is keyed by: the numerator's, then the denominator's.

    A keyed side holds one series per member of the column its phrase names
    and divides member by member, so it reads every member of that column and
    pools none of them: several named entities there, an open axis, or
    members the requirement does not name are each one row of the result. On
    every other column the side is a whole side like any other. `None` is a
    side read whole on every column, which has to be one series.

    Both verbs key the numerator by `axis`. A quotient keys its denominator
    by `denominator_axis`, the denominator's own phrase for the same
    entities; without one, every key divides by the denominator's one total.
    A share keys its denominator by `axis` when it divides `per_axis`; a
    `pooled` share divides every key by one total.
    """
    if isinstance(operation, QuotientOfOperation):
        return operation.axis, operation.denominator_axis
    per_axis = operation.denominator_scope is DenominatorScope.PER_AXIS
    return operation.axis, operation.axis if per_axis else None


def _frame_unit(source: SelectedSource) -> FrameUnit:
    """The unit a frame fetched from `source` declares, as far as it is known ahead.

    A definition that binds its unit by request (`facets.unit.request` in its
    identity) is converted on fetch, so its frame denotes that request
    object; its cells extend it at constant prices with whose prices deflated
    the amount (`deflation_basis`), so it pins no side (`_unit_pins`). A
    definition whose request names its currency by entity role resolves a
    currency per row, which no single pin covers, so it is
    `_PerRowUnit.PER_ROW`, as is a source whose unit varies per series
    (`unit_per_series`): analysis-mcp reads each side's unit from its own rows
    once sliced. Any other definition serves its source's own unit ref, `None`
    when the source declares no unit.
    """
    facets = (source.identity or {}).get("facets")
    unit = facets.get("unit") if isinstance(facets, dict) else None
    if not isinstance(unit, dict) or "request" not in unit:
        return _PerRowUnit.PER_ROW if source.unit_per_series else source.unit_ref
    try:
        converted = Unit.model_validate(unit["request"])
    except ValidationError:
        return _PerRowUnit.PER_ROW
    return converted.model_dump(exclude_none=True)


def _denoted_unit(source: SelectedSource, unit: JsonValue) -> Unit | None:
    """The currency and price basis a frame unit `_frame_unit` returns denotes; `None` when unknown.

    A request object states both. A unit ref states its currency by its
    structure (`compiler.evidence.read_unit_dcid`), and its price basis
    either the same way or, for a bare currency such as `CurrencyUSD`,
    through the StatVar shape's `measurement_qualifier`: `Nominal` is
    current prices, which is how apis decides a request for current
    prices is natively satisfied.
    """
    if isinstance(unit, dict):
        try:
            return Unit.model_validate(unit)
        except ValidationError:
            return None
    if not isinstance(unit, str):
        return None
    reading = read_unit_dcid(unit)
    prices, base_year = reading.prices, reading.base_year
    if prices is None:
        shape = (source.identity or {}).get("shape")
        qualifier = shape.get("measurement_qualifier") if isinstance(shape, dict) else None
        prices = "current" if qualifier == "Nominal" else None
    if reading.currency is None or prices is None:
        return None
    try:
        return Unit(currency=reading.currency, prices=prices, base_year=base_year)
    except ValidationError:
        return None


class _SideUnit(NamedTuple):
    """One side of a pair, as `_report_source_units` reads its unit."""

    source: SelectedSource
    unit: JsonValue
    denoted: Unit | None
    reading: UnitReading
    requirement: DatasetRequirement | None

    def words(self) -> str:
        """The side's unit in words for an issue's reason: what it denotes, else
        what its source's unit states, else `_unit_cell`'s words for it."""
        if self.denoted is None and self.reading.prices is not None:
            return _reading_words(self.reading)
        return _unit_cell(self.unit, self.denoted)


def _unit_reading(source: SelectedSource, denoted: Unit | None) -> UnitReading:
    """What a side's frame unit states: what it denotes (`_denoted_unit`), else what
    `source`'s own unit states, as `check_evidence` reads it."""
    if denoted is not None:
        return UnitReading(denoted.currency, denoted.prices, denoted.base_year)
    return read_source_unit(source)


def _reading_words(reading: UnitReading) -> str:
    """A unit reading that states a price basis, in words for an issue's reason."""
    currency = reading.currency or "an unstated currency"
    if reading.prices == "current":
        return f"{currency} at current prices"
    if reading.base_year is not None:
        return f"{currency} at constant {reading.base_year} prices"
    return f"{currency} at constant prices of an unstated base year"


def _denoted_words(unit: Unit) -> str:
    """`unit` in words for an issue's reason."""
    if unit.base_year is not None:
        return f"{unit.currency} at constant {unit.base_year} prices"
    return f"{unit.currency} at {unit.prices} prices"


def _bound_unit_words(unit: JsonValue, denoted: Unit | None) -> str:
    """A bound frame unit `_frame_unit` returns, named exactly, for an issue's reason."""
    return _denoted_words(denoted) if denoted is not None else f"unit {unit!r}"


def _unit_cell(unit: JsonValue, denoted: Unit | None) -> str:
    """A frame unit `_frame_unit` returns, in words for an issue's reason."""
    if denoted is not None:
        return _denoted_words(denoted)
    if isinstance(unit, dict):
        return "a unit requested by role"
    return "its source's own unit, whose price basis the source does not state"


def _family_overlap_issue(
    left: SelectedSource, right: SelectedSource
) -> tuple[CompileIssueCode, str] | None:
    """The sum issue two StatVar families raise, judged from their identities alone."""
    definitions = f"the StatVar families of definitions {left.spec_id} and {right.spec_id}"
    match family_overlap(left, right):
        case FamilyOverlap.DISJOINT:
            return None
        case FamilyOverlap.NESTED:
            return (
                CompileIssueCode.SUM_SIDES_OVERLAP,
                f"{definitions}, one of which holds the other",
            )
        case FamilyOverlap.UNDECIDED:
            return CompileIssueCode.SUM_OVERLAP_UNDECIDED, definitions


def _unit_words(requirement: DatasetRequirement) -> str:
    unit = requirement.unit
    if unit is None:
        return "no unit stated"
    if unit.base_year is None:
        return f"{unit.prices} {unit.currency}"
    return f"constant {unit.base_year} {unit.currency}"


def _frame_from(op_id: str) -> Binding:
    return Binding(from_step=op_id, output=ArtifactKind.FRAME_REF)


def _canonical_key(operation: Operation) -> tuple[str, str]:
    """The order operations compile in: by requirement, then by id, which is unique once indexed."""
    return operation.requirement_id, operation.id


def _warning_key(warning: EvidenceIssue) -> tuple[str, str, str, str]:
    return warning.requirement_id, warning.code.value, warning.detail, warning.model_dump_json()


def _names_on_column(
    requirement: DatasetRequirement, source: SelectedSource, column: str, kept: set[str]
) -> list[str]:
    """The names `requirement` states that name a member under `column` with a label in `kept`.

    `kept` holds the case-folded labels still reaching the reader. One
    entity per role column, a donor and its recipient say, is one series,
    which a whole side reads as it is. Two on one column are two series a
    whole side would pool. A set's name counts once
    (`compiler.evidence.named_members`); its members still reaching the
    reader are `_labels_on_column`'s to count.
    """
    return [
        entity.name
        for entity in requirement.entities
        if any(
            member.role == column and member.label.casefold() in kept
            for member in named_members(entity, source)
        )
    ]


def _labels_on_column(source: SelectedSource, column: str, kept: set[str]) -> list[str]:
    """The labels `source` resolves under `column` that are in case-folded `kept`, duplicates once."""
    labels: dict[str, str] = {}
    for entity in source.entities:
        if entity.role == column and entity.label.casefold() in kept:
            labels.setdefault(entity.label.casefold(), entity.label)
    return list(labels.values())


def _filter_role(
    requirement: DatasetRequirement,
    source: SelectedSource,
    column: str,
    roles: Sequence[ResolvedRole],
) -> str | None:
    """The `role` a filter on `requirement`'s read, whose columns are `roles`, keeps its
    parties on `column` by; `None` when no one phrase passes the filter's own checks.

    The phrase is the role every entity of `requirement` on `column` states, or
    `PLACE_PHRASE` when none states one. It has to be one each of those
    entities is stated under (`planner.plan.stated_under`, as
    `planner.plan.unknown_names` reads a filter's names) and to name `column`
    alone among `roles` (`planner.shapes.role_named`, as a filter's role is
    resolved).
    """
    on_column = [
        entity
        for entity in requirement.entities
        if any(member.role == column for member in named_members(entity, source))
    ]
    stated = {entity.role for entity in on_column}
    if len(stated) != 1:
        return None
    (phrase,) = stated
    phrase = PLACE_PHRASE if phrase is None else phrase
    if not all(stated_under(entity, phrase) for entity in on_column):
        return None
    named = role_named(roles, phrase)
    return phrase if named is not None and named.column == column else None


def _surplus_labels(
    requirement: DatasetRequirement, source: SelectedSource, column: str
) -> list[str]:
    """The labels of the parties `source` binds on the role `column` that `requirement` does not name there.

    Named is per column, as `surplus` is set (`compiler.evidence.named_by_column`,
    which reads a named set as every party it binds on its column), so the
    labels are those of the one column a step folds. Distinct case-folded, in
    the source's order.
    """
    named = named_by_column(requirement, source).get(column, frozenset())
    labels: dict[str, str] = {}
    for entity in source.entities:
        if entity.role == column and entity.ref not in named:
            labels.setdefault(entity.label.casefold(), entity.label)
    return list(labels.values())


def _pooled_sides(operation: Operation) -> tuple[tuple[str, str | None], ...]:
    """Each input `operation` folds into one figure, with the role phrase it keys that input by.

    An aggregate grouped by no entity pools its one input, and a two-sided operation
    whichever of its sides takes no `entity`. A side of a dividing verb keyed
    by an axis (`_keyed_axes`) keeps one row per member of that column and
    pools the rest, so its phrase rides along; `None` pools every column.

    A growth writes the requirement's role columns as `entity_by`, an
    aggregate grouping by entity writes them as `group_by`, and a filter and
    a join keep the rows: each leaves one row per entity, so a surplus entity
    stays visible to the reader and none of them is listed. A pooled total
    hides it behind a figure presented as the asked entity's. A rank keeps
    only its axis, and `_Build._check_source_width` reports it on its own.
    """
    if isinstance(operation, AggregateOperation):
        return ((operation.input, None),) if GroupBy.ENTITY not in operation.group_by else ()
    if isinstance(operation, CompareOperation | SumOfOperation):
        sides = ((operation.left, None), (operation.right, None))
    elif isinstance(operation, ShareOfOperation | QuotientOfOperation):
        numerator_axis, denominator_axis = _keyed_axes(operation)
        sides = ((operation.numerator, numerator_axis), (operation.denominator, denominator_axis))
    else:
        return ()
    return tuple((side.input, keyed) for side, keyed in sides if side.entity is None)


def _narrowed_by_filter(
    operation: FilterOperation, role: ResolvedRole, source: SelectedSource, retained: set[str]
) -> set[str]:
    """`retained`, narrowed by `operation`'s own `EntityIn` predicates that name `role`.

    A predicate stating its own `role` narrows `retained` only when that
    phrase names `role` (`planner.shapes.roles_named`); an unqualified one narrows it only for the names
    that resolve onto `role.column` -- a column-for-column mirror of
    `compiler.shapes._resolved_narrowed_roles`, which only proves *that* a
    predicate narrows a column, not *by how much*. A predicate naming
    nothing that resolves here leaves `retained` untouched.
    """
    for predicate in operation.predicates:
        if not isinstance(predicate, EntityIn):
            continue
        if predicate.role is not None:
            if not roles_named((role,), predicate.role):
                continue
            named = {name.casefold() for name in predicate.names} | _member_labels(
                predicate.names, predicate.role, role, source
            )
        else:
            named = _member_labels(predicate.names, None, role, source)
            if not named:
                continue
        retained = retained & named
    return retained


def _member_labels(
    names: Sequence[str], phrase: str | None, role: ResolvedRole, source: SelectedSource
) -> set[str]:
    """The case-folded labels of the members `names` name on `role`'s column (`named_members`)."""
    return {
        member.label.casefold()
        for name in names
        for member in named_members(Entity(name=name, role=phrase), source)
        if member.role == role.column
    }


def _narrowed_by_side(
    side: Side, role: ResolvedRole, source: SelectedSource, retained: set[str]
) -> set[str]:
    """`retained`, narrowed to the entity `side` names when `source` resolves it onto `role`'s column."""
    if side.entity is None:
        return retained
    named = _member_labels((side.entity,), None, role, source)
    return retained & named if named else retained


def _resolved_refs(source: SelectedSource, column: str) -> frozenset[str]:
    """The refs of every entity `source` resolves on the role column `column`."""
    return frozenset(entity.ref for entity in source.entities if entity.role == column)


def _held_side(
    whole: _Parties, requirement_id: str, column: str, narrowed: Collection[tuple[str, str]]
) -> WholeSide | None:
    """What the source of `requirement_id` behind the denominator `whole` holds on
    `column`, for `_Build._check_share_holds_part`: what its identity binds and the
    named set it states there (`source_whole_side`), or, where the plan narrowed it
    (`narrowed`), the parties it keeps, with the set only while its total is kept."""
    held = source_whole_side(whole.sources[requirement_id], column)
    if held is None or (requirement_id, column) not in narrowed:
        return held
    kept = whole.kept[requirement_id, column]
    group = held.group if held.group is not None and held.group.total in kept else None
    return held._replace(bound=tuple(sorted(kept)), group=group)


def _axis_column(columns: Sequence[ResolvedRole], axis: str | None) -> ResolvedRole | None:
    """The literal column `axis` names among `columns`, or the lone one when `axis` is `None`.

    A column-for-column mirror of `planner.shapes._select_role` over the
    compiler's own `ResolvedRole`s, by the same `planner.shapes.role_named`:
    `None` when `axis` does not resolve,
    which every caller reads as "already reported" -- `_check_rank`'s
    `RANK_AXIS_REQUIRED` when several columns and none named, or
    `planner.shapes.rejects`'s own `INPUT_SHAPE_UNSUPPORTED` when `axis`
    names nothing the input carries.
    """
    if axis is None:
        return columns[0] if len(columns) == 1 else None
    return role_named(columns, axis)


def _group_columns(
    group_by: Sequence[GroupBy], roles: Sequence[ResolvedRole], *, kept_open: Collection[str] = ()
) -> list[str]:
    """`group_by` written as literal columns: every one of `roles` but the open ones for
    `ENTITY`, the breakdown's alone for `BREAKDOWN`, the frame's own period column for
    `PERIOD`. An open column is left out of every group, so the aggregate sums it,
    unless `kept_open` names its role, as the aggregate summing a whole's open side
    keeps apart each party its part leaves open (`planner.plan.WholeSum`)."""
    columns: list[str] = []
    for key in group_by:
        if key is GroupBy.PERIOD:
            new = [TIME_PERIOD_COLUMN]
        elif key is GroupBy.BREAKDOWN:
            new = [role.column for role in roles if role.breakdown]
        else:
            new = [role.column for role in roles if not role.open or role.role in kept_open]
        columns.extend(column for column in new if column not in columns)
    return columns
