"""Compile issues, their codes, and the result of a compilation."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import model_validator

from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, StrictModel
from harness.plan.terms.workflow import ToolId, Workflow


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
    # rows a period (`Build._check_rank`).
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
    # A breakdown by sector of a source that names one code the graph holds nothing
    # below (`harness.plan.search.breakdowns.leaf_code`), which the planner reads whole.
    SECTOR_UNDIVIDED = "sector_undivided"
    # A breakdown by sector of a source that names one code with others below it, and shows
    # that all its amounts sit under one (`harness.plan.search.breakdowns.unsplit_code`),
    # which the planner reads whole.
    SECTOR_UNSPLIT = "sector_unsplit"
    # A dataset requirement asks for a set's members and its source binds the
    # name as one entity or as the set's published total (`MEMBERS_NOT_READ`),
    # which the planner repairs by naming the members or stating `across`. Or a step needs
    # the members of a side the sum it reads adds together (`Build._drops`).
    MEMBERS_NOT_READ = "members_not_read"
    # An ask breaks down by `country` and its answer lists only the parties giving
    # the flow (`Build._check_country_breakdowns`).
    COUNTRY_NOT_LISTED = "country_not_listed"
    SOURCE_WIDER_THAN_REQUIREMENT = "source_wider_than_requirement"
    WINDOW_OUTSIDE_PERIOD = "window_outside_period"
    ROLLING_NEEDS_OPEN_PERIOD = "rolling_needs_open_period"
    ROLLING_POPULATION_UNUSABLE = "rolling_population_unusable"
    # The newest year the data holds for a group of rolling steps is before the
    # one the plan's rolling years state, and the plan stated from it is
    # refused (`harness.agents.planner.translate.tool`, which reads the newest year before approval).
    ROLLING_ANCHOR_BEHIND = "rolling_anchor_behind"
    ENTITY_REQUIRED = "entity_required"
    UNKNOWN_ENTITY = "unknown_entity"
    # A name a sum leaves out or a filter keeps of a side read member by member is no one
    # member of that side the graph holds (`Build._member_nodes`).
    MEMBER_UNKNOWN = "member_unknown"
    ENTITY_AMBIGUOUS = "entity_ambiguous"
    ENTITY_UNRESOLVED = "entity_unresolved"
    ENTITY_NOT_ON_FRAME = "entity_not_on_frame"
    DEGENERATE_SIDES = "degenerate_sides"
    SUM_SIDES_OVERLAP = "sum_sides_overlap"
    FAMILY_UNSUMMABLE = "family_unsummable"
    SUM_UNITS_DIFFER = "sum_units_differ"
    SHARE_UNITS_DIFFER = "share_units_differ"
    # A share whose denominator shows it does not hold a party its numerator
    # names on a donor or recipient side (`Build._check_share_holds_part`).
    SHARE_PART_OUTSIDE_WHOLE = "share_part_outside_whole"
    # A whole whose source Search derived summed over the side it opens with no sum
    # over it in the plan, or as one total with one (`Build._check_whole_sum`).
    WHOLE_SUM_UNMATCHED = "whole_sum_unmatched"
    FRAME_UNITS_DIFFER = "frame_units_differ"
    FRAME_UNIT_UNBOUND = "frame_unit_unbound"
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
    # The engine refused rolling steps the compiler wrote itself (`Build._populations`).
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
MEMBERS_NOT_READ = frozenset(
    {EvidenceIssueCode.GROUP_READ_AS_ENTITY, EvidenceIssueCode.GROUP_READ_AS_TOTAL}
)


def unusable_findings(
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
