"""The repairs, actions and refusals a stopped translation reports back to the planner."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import assert_never

from pydantic import JsonValue, ValidationError

from harness.pipeline.compilation.issues import CompileIssue, CompileIssueCode, CompileResult
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.execution.outcomes import AnchorResult, Refused, StopCause, failed_step
from harness.pipeline.execution.records import AnchorRead
from harness.pipeline.results import Action, Outcome, ProblemCode, problem
from harness.pipeline.surface.tool_surface import ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.describe import compact_source, requirement_revision
from harness.pipeline.translation.discovery.log import DiscoveryLog
from harness.pipeline.translation.referral import Referral, ReferralKind, StalePin, WithheldSource
from harness.plan.model.plan import Plan, restated_to_anchors, restated_translation
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    UnsupportedOperation,
    members_named,
)
from harness.plan.shapes.roles import pooling_remedy
from harness.plan.state.plan_slots import record_optional_decline
from harness.plan.state.slot import SessionState
from harness.plan.terms.operations import Translation
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    EntityKey,
    EvidenceIssueCode,
    RollingPlanError,
)
from harness.plan.terms.workflow import Workflow
from harness.turn.price_gate import UnitNotServed

logger = logging.getLogger(__name__)


def other_stale_pins(plan: Plan, log: DiscoveryLog, requirement_id: str) -> tuple[StalePin, ...]:
    """Leaves out the sources withheld for dropping the pinned source's scope."""
    stale: list[StalePin] = []
    for requirement in plan.evidence_requirements:
        if (
            not isinstance(requirement, DatasetRequirement)
            or requirement.id == requirement_id
            or requirement.source_spec_id is None
        ):
            continue
        found = log.stale_pin_sources(
            requirement_revision(requirement), requirement.id, requirement.source_spec_id
        )
        if found is not None:
            scope = log.scope_kept(plan, requirement, found)
            stale.append(
                StalePin(
                    requirement_id=requirement.id,
                    candidates=scope.offered,
                    withheld=scope.withheld,
                    repair=scope.repair,
                )
            )
    return tuple(stale)


def referral_payload(referral: Referral) -> dict[str, object]:
    """The candidates of `no_data` may not be pinned without a fresh search, and no pin may name a
    withheld source, so both are rendered without `spec_id`.
    """
    selectable = referral.kind is not ReferralKind.NO_DATA
    excluded = {"candidates", "stale_pins", "withheld"}
    if referral.repair is None:
        excluded.add("repair")
    if not referral.budget_spent:
        excluded.add("budget_spent")
    if not referral.not_issued:
        excluded.add("not_issued")
    if not referral.source_mismatch:
        excluded.add("source_mismatch")
    if referral.stop_code is None:
        excluded.add("stop_code")
    payload = referral.model_dump(mode="json", exclude=excluded) | {
        "outcome": referral.outcome.value,
        "candidates": [
            compact_source(source, selectable=selectable) for source in referral.candidates
        ],
    }
    if referral.withheld:
        payload["withheld"] = _withheld_payload(referral.withheld)
    if referral.stale_pins:
        payload["stale_pins"] = [
            {
                "requirement_id": pin.requirement_id,
                "candidates": [
                    compact_source(source, selectable=True) for source in pin.candidates
                ],
                **({"withheld": _withheld_payload(pin.withheld)} if pin.withheld else {}),
                **({"repair": pin.repair} if pin.repair else {}),
            }
            for pin in referral.stale_pins
        ]
    return payload


def _withheld_payload(withheld: Sequence[WithheldSource]) -> list[dict[str, object]]:
    return [
        compact_source(one.source, selectable=False) | {"dropped": list(one.dropped)}
        for one in withheld
    ]


class IssueResolution(StrEnum):
    """What a compile issue asks for, listed in the order `_compile_failure_action` prefers.

    `DISCOVER_AGAIN` is a fix the loop applies itself, for a translation that
    names a source discovery has not settled for its requirement. `INTERNAL`
    is a fault no plan change repairs. `build_translation` copies a valid
    plan's requirements verbatim, so a structural issue in the translation is
    a translator fault, and a capability or schema issue is the services'
    configuration. `UNSUPPORTED` is an operation no tool performs, including
    one that sets a unit-less side against a side in a unit.
    `UNMEETABLE` is a requirement the user decides how to change, and
    `REPAIR` one the planner repairs itself, as `_PERMITTED_REPAIRS` names.
    An `UNMEETABLE` code in `_DECLINES_EARNED` also earns a decline.
    """

    DISCOVER_AGAIN = "discover_again"
    INTERNAL = "internal"
    UNSUPPORTED = "unsupported"
    UNMEETABLE = "unmeetable"
    REPAIR = "repair"


def issue_resolution(code: CompileIssueCode) -> IssueResolution:
    match code:
        case (
            CompileIssueCode.SOURCE_UNSELECTED
            | CompileIssueCode.SOURCE_NOT_DISCOVERED_FOR_REQUIREMENT
            | CompileIssueCode.SOURCE_PIN_VIOLATED
        ):
            return IssueResolution.DISCOVER_AGAIN
        case CompileIssueCode.SOURCE_UNUSABLE | CompileIssueCode.FRAME_UNITS_IRRECONCILABLE:
            return IssueResolution.UNMEETABLE
        case CompileIssueCode.NO_CAPABILITY | CompileIssueCode.FRAME_UNIT_UNBOUND:
            return IssueResolution.UNSUPPORTED
        case (
            CompileIssueCode.INPUT_SHAPE_UNSUPPORTED
            | CompileIssueCode.RANK_AXIS_REQUIRED
            | CompileIssueCode.RANK_REDUCTION_REQUIRED
            | CompileIssueCode.SHARE_AXIS_REQUIRED
            | CompileIssueCode.SHARE_KEY_UNKNOWN
            | CompileIssueCode.QUOTIENT_AXIS_REQUIRED
            | CompileIssueCode.QUOTIENT_KEY_UNKNOWN
            | CompileIssueCode.KEYS_DISJOINT
            | CompileIssueCode.SOURCE_WIDER_THAN_REQUIREMENT
            | CompileIssueCode.MEMBERS_NOT_READ
            | CompileIssueCode.SECTOR_UNDIVIDED
            | CompileIssueCode.SECTOR_UNSPLIT
            | CompileIssueCode.COUNTRY_NOT_LISTED
            | CompileIssueCode.WINDOW_OUTSIDE_PERIOD
            | CompileIssueCode.ROLLING_NEEDS_OPEN_PERIOD
            | CompileIssueCode.ROLLING_POPULATION_UNUSABLE
            | CompileIssueCode.ROLLING_ANCHOR_BEHIND
            | CompileIssueCode.ENTITY_REQUIRED
            | CompileIssueCode.UNKNOWN_ENTITY
            | CompileIssueCode.MEMBER_UNKNOWN
            | CompileIssueCode.ENTITY_AMBIGUOUS
            | CompileIssueCode.ENTITY_UNRESOLVED
            | CompileIssueCode.ENTITY_NOT_ON_FRAME
            | CompileIssueCode.DEGENERATE_SIDES
            | CompileIssueCode.SUM_SIDES_OVERLAP
            | CompileIssueCode.FAMILY_UNSUMMABLE
            | CompileIssueCode.SUM_UNITS_DIFFER
            | CompileIssueCode.SHARE_UNITS_DIFFER
            | CompileIssueCode.SHARE_PART_OUTSIDE_WHOLE
            | CompileIssueCode.WHOLE_SUM_UNMATCHED
            | CompileIssueCode.FRAME_UNITS_DIFFER
            | CompileIssueCode.FRAME_PRICE_BASES_DIFFER
            | CompileIssueCode.PERIODS_DISJOINT
            | CompileIssueCode.BAD_ARGS
        ):
            return IssueResolution.REPAIR
        case (
            CompileIssueCode.DUPLICATE_ID
            | CompileIssueCode.REQUIREMENT_UNKNOWN
            | CompileIssueCode.REQUIREMENT_UNSATISFIED
            | CompileIssueCode.DUPLICATE_SATISFACTION
            | CompileIssueCode.KIND_MISMATCH
            | CompileIssueCode.OPERATION_MISMATCH
            | CompileIssueCode.DANGLING_INPUT
            | CompileIssueCode.INPUT_IS_TERMINAL
            | CompileIssueCode.CYCLE
            | CompileIssueCode.UNKNOWN_TERMINAL
            | CompileIssueCode.OPERATION_UNREACHABLE
            | CompileIssueCode.AMBIGUOUS_CAPABILITY
            | CompileIssueCode.UNKNOWN_TOOL
            | CompileIssueCode.BAD_TOOL_SCHEMA
            | CompileIssueCode.CAPABILITY_SCHEMA_DRIFT
            | CompileIssueCode.CAPABILITY_UNPINNED
            | CompileIssueCode.ARTIFACT_MISMATCH
            | CompileIssueCode.ROLLING_STEPS_REFUSED
        ):
            return IssueResolution.INTERNAL
        case _:
            assert_never(code)


# For a source that has no sectors to list.
_TOTAL_WHOLE = (
    "leave `breakdown` out of the dataset requirement and total it whole, and decline an ask "
    "for its sectors"
)
# What the planner may change for each `IssueResolution.REPAIR` code.
_PERMITTED_REPAIRS: Mapping[CompileIssueCode, str] = {
    CompileIssueCode.INPUT_SHAPE_UNSUPPORTED: (
        "change the calculation, or the requirement it reads, so its input has a shape the "
        "calculation takes"
    ),
    CompileIssueCode.RANK_AXIS_REQUIRED: "set the rank's `axis` to the role it ranks on",
    CompileIssueCode.RANK_REDUCTION_REQUIRED: (
        "state the rank's `reduction`, 'sum' for an amount, to collapse each entity's rows "
        "over that party to one value, or name the members of the party the answer needs "
        "in the dataset requirement's `entities`"
    ),
    CompileIssueCode.SHARE_AXIS_REQUIRED: (
        "set the share's `axis` to the role it is taken per, or name the numerator's "
        f"`entity`, or {pooling_remedy(one_figure=True, each_side=True)}"
    ),
    CompileIssueCode.SHARE_KEY_UNKNOWN: "set the share's `axis` to a role both sides carry",
    CompileIssueCode.QUOTIENT_AXIS_REQUIRED: (
        "set the quotient's `axis` to the role phrase its numerator is keyed by, or name the "
        "numerator's `entity`; set `denominator_axis` to the role phrase the denominator's "
        "dataset gives the same entities, or leave it out to divide every key by one total"
    ),
    CompileIssueCode.QUOTIENT_KEY_UNKNOWN: (
        "set the quotient's `axis` to a role phrase its numerator carries, and "
        "`denominator_axis` to the role phrase the denominator's dataset gives the same "
        "entities, or leave `denominator_axis` out to divide every key by one total"
    ),
    CompileIssueCode.KEYS_DISJOINT: (
        "state at least one entity both keyed sides hold on each side's requirement; a "
        "division can instead divide every key by one total: a quotient with no "
        "`denominator_axis`, a share with a `pooled` denominator"
    ),
    CompileIssueCode.SOURCE_WIDER_THAN_REQUIREMENT: (
        "name on the read the reason names each party the question asks for on that column; "
        "where it names them already, filter that read to them before the step that pools them"
    ),
    CompileIssueCode.MEMBERS_NOT_READ: (
        "name the members the question needs in the dataset requirement's `entities`; where "
        "the name stands for every member of a party, as World does for countries, name no "
        "entity on that side and state the party in `across`"
    ),
    CompileIssueCode.SECTOR_UNDIVIDED: _TOTAL_WHOLE,
    CompileIssueCode.SECTOR_UNSPLIT: _TOTAL_WHOLE,
    CompileIssueCode.COUNTRY_NOT_LISTED: (
        "state the party receiving the flow, such as 'recipient', in the dataset "
        "requirement's `across`, or pin a source that holds it; where the ask is about the "
        "parties giving the flow, state that party in `across` and decline the ask's breakdown"
    ),
    CompileIssueCode.WINDOW_OUTSIDE_PERIOD: (
        "move the growth window inside the requirement's period, or widen the period"
    ),
    CompileIssueCode.ROLLING_NEEDS_OPEN_PERIOD: (
        "state `period_end_open` on the dataset requirement the rolling period reads, or drop "
        "`rolling` for fixed years"
    ),
    CompileIssueCode.ROLLING_POPULATION_UNUSABLE: (
        "make the filters and entities along each calculation keep at least one series of "
        "the dataset, at one level of place, or drop `rolling` for fixed years"
    ),
    CompileIssueCode.ROLLING_ANCHOR_BEHIND: (
        "state the rolling years from the newest year the reason names, changing what the "
        "rule it quotes refuses, or drop `rolling` for fixed years"
    ),
    # The calculation is unknown here, so this offers the per-year pooling every reader takes. The
    # issue's reason adds one figure where its reader takes one.
    CompileIssueCode.ENTITY_REQUIRED: (
        "name the entity each side reads, among those its requirement names on one side of "
        f"the flow, or {pooling_remedy(one_figure=False)}"
    ),
    CompileIssueCode.UNKNOWN_ENTITY: (
        "name only entities the requirement it reads states, or add the entity to that requirement"
    ),
    CompileIssueCode.MEMBER_UNKNOWN: (
        "name a member of that side in full, or, if the name is a sector, total by sector instead"
    ),
    CompileIssueCode.ENTITY_AMBIGUOUS: "give the entity's role, so the name matches one column",
    CompileIssueCode.ENTITY_UNRESOLVED: (
        "name an entity the source resolves, or state the requirement's `across` axis"
    ),
    CompileIssueCode.ENTITY_NOT_ON_FRAME: (
        "name an entity under a role the frame the calculation reads still carries, or read "
        "the entity from the requirement that retrieves it"
    ),
    CompileIssueCode.DEGENERATE_SIDES: (
        "make the two sides differ, by entity or by the requirement each reads, or decline the "
        "share where the question's part and whole are the same parties"
    ),
    CompileIssueCode.SUM_SIDES_OVERLAP: (
        "add two sources that hold different flows; to total entities of one series, aggregate it"
    ),
    CompileIssueCode.FAMILY_UNSUMMABLE: (
        "set the requirement's `stat_vars` to 'separate', or ask for a measure that names one "
        "value on each axis the reason lists; where it lists none, ask for a measure whose "
        "source binds one StatVar"
    ),
    CompileIssueCode.SUM_UNITS_DIFFER: (
        "state the same unit on both sides' requirements, or on neither"
    ),
    CompileIssueCode.SHARE_UNITS_DIFFER: (
        "state the same unit on both sides' requirements; for one measure per unit of another "
        "that shares none, as aid per person, replace the share with a `quotient_of`"
    ),
    CompileIssueCode.SHARE_PART_OUTSIDE_WHOLE: (
        "where the share is a part of its whole, make the denominator a dataset requirement "
        "stating `whole_of` with the numerator's requirement as its `part` and the side it "
        "leaves open as its `axis`, which is counted from the part's own dataset; where it "
        "is one figure set against another that does not hold it, as one donor's aid over "
        "another's, replace the share with a `quotient_of`; otherwise give the denominator entities that hold every party the "
        "numerator names"
    ),
    CompileIssueCode.WHOLE_SUM_UNMATCHED: (
        "propose the plan again with the whole as it stands, so `propose_plan` reads the "
        "side it opens as its dataset serves it"
    ),
    CompileIssueCode.FRAME_UNITS_DIFFER: (
        "state the same unit on both sides' requirements, so each source is retrieved in it"
    ),
    CompileIssueCode.FRAME_PRICE_BASES_DIFFER: (
        "state one unit on both sides' requirements, either one currency at current prices or "
        "one currency at constant prices of one base year, so each source is retrieved in it, "
        "and keep a pinned source's own unit on its side"
    ),
    CompileIssueCode.PERIODS_DISJOINT: (
        "give the two sides' requirements periods that share at least one year"
    ),
    CompileIssueCode.BAD_ARGS: (
        "change the requirement field the refused argument is written from to a value the "
        "tool accepts"
    ),
}


# Two sides that can never share a unit leave the user to choose what to change. If the answer is to
# show them apart, the plan declines the operation that paired them.
_DECLINES_EARNED: Mapping[CompileIssueCode, UnsupportedOperation] = {
    CompileIssueCode.FRAME_UNITS_IRRECONCILABLE: UnsupportedOperation.NO_OPERATION_COVERS,
}


def permitted_repair(code: CompileIssueCode) -> str:
    return _PERMITTED_REPAIRS[code]


def _referral_action(
    issue: CompileIssue, resolution: IssueResolution, requirement_of: Mapping[str, str]
) -> Action:
    """The `return_to_planner` call that closes on `issue`. An issue naming no requirement to repair
    closes as a fault. `source_mismatch` makes the referral offer the sources discovery found.
    """
    about = requirement_of.get(issue.operation_id or "") or issue.requirement_id
    if resolution is IssueResolution.UNMEETABLE and issue.requirement_id is not None:
        earned = _DECLINES_EARNED.get(issue.code)
        arguments: dict[str, JsonValue] = {
            "kind": ReferralKind.REQUIREMENT_UNMEETABLE.value,
            "requirement_id": issue.requirement_id,
            "reason": issue.reason
            if earned is None
            else f"{issue.reason}. This earns the decline `{earned.value}`, which the plan "
            "may make if the user would rather see the two apart",
        }
        if issue.finding is EvidenceIssueCode.SOURCE_MISMATCH:
            arguments["source_mismatch"] = True
        if earned is not None and (paired := requirement_of.get(issue.operation_id or "")):
            arguments["unreconciled"] = paired
    elif resolution is IssueResolution.UNSUPPORTED and about is not None:
        arguments = {
            "kind": ReferralKind.NO_OPERATION_COVERS.value,
            "requirement_id": about,
            "reason": issue.reason,
        }
    elif resolution is IssueResolution.REPAIR and about is not None:
        arguments = {
            "kind": ReferralKind.REQUIREMENT_NEEDS_REPAIR.value,
            "requirement_id": about,
            "reason": issue.reason,
            "constraint": issue.code.value,
            "repair": _PERMITTED_REPAIRS[issue.code],
        }
    else:
        arguments = {
            "kind": ReferralKind.INTERNAL_FAILURE.value,
            "reason": f"{issue.code.value}: {issue.reason}",
        }
    return Action(call="return_to_planner", arguments=arguments)


def _compile_failure_action(
    issues: Sequence[CompileIssue], *, requirement_of: Mapping[str, str]
) -> Action:
    resolution, issue = _deciding_issue(issues)
    # The codes alone: the issue's reason can quote the question.
    logger.warning(
        "translation: compile refused code=%s finding=%s resolution=%s",
        issue.code.value,
        issue.finding.value if issue.finding is not None else None,
        resolution.value,
    )
    if resolution is IssueResolution.DISCOVER_AGAIN:
        return Action(call="discover_source", arguments={"requirement_id": issue.requirement_id})
    return _referral_action(issue, resolution, requirement_of)


def _deciding_issue(issues: Sequence[CompileIssue]) -> tuple[IssueResolution, CompileIssue]:
    """A source to discover again is fixed before anything is referred, and a fault is reported
    before a repair it would make moot. An issue that earns a decline goes before others of its
    resolution, so the decline is recorded with the referral.
    """
    order = list(IssueResolution)
    resolved = [(issue_resolution(issue.code), issue) for issue in issues]
    return min(
        resolved,
        key=lambda pair: (order.index(pair[0]), pair[1].code not in _DECLINES_EARNED),
    )


def _earned_decline(issues: Sequence[CompileIssue]) -> UnsupportedOperation | None:
    return _DECLINES_EARNED.get(_deciding_issue(issues)[1].code)


def surface_unlisted(exc: ToolSurfaceUnavailableError) -> dict[str, object]:
    """The problem differs by whether a later attempt can succeed."""
    if exc.retryable:
        return problem(ProblemCode.SURFACE_UNAVAILABLE, str(exc), outcome=Outcome.REFUSED)
    return problem(
        ProblemCode.OPERATION_UNSUPPORTED,
        f"The tool surface cannot be listed, and no later attempt changes that: {exc}",
        outcome=Outcome.UNSUPPORTED,
    )


def not_compiled(
    result: CompileResult, translation: Translation, state: SessionState
) -> dict[str, object]:
    """Also records a decline the closing issue earns as optional."""
    if (declinable := _earned_decline(result.issues)) is not None:
        record_optional_decline(state, declinable)
    return problem(
        ProblemCode.COMPILE_FAILED,
        f"This translation did not compile: {len(result.issues)} issue(s) found.",
        outcome=Outcome.INVALID_INPUT,
        action=_compile_failure_action(
            result.issues,
            requirement_of={op.id: op.requirement_id for op in translation.operations},
        ),
        detail={
            "issues": [issue.model_dump(mode="json", exclude_none=True) for issue in result.issues],
            "warnings": [warning.model_dump(mode="json") for warning in result.warnings],
        },
    )


def left_out_ambiguous(plan: Plan, readings: Sequence[AmbiguousEntityReading]) -> dict[str, object]:
    """The problem for names a sum leaves out, or a filter keeps, that each fit several graph nodes."""
    unsettled = {reading.entity for reading in readings}
    step, does, names = next(
        (step.id, "leaves out" if isinstance(step, AggregateRequirement) else "keeps", names)
        for step in plan.evidence_requirements
        if (
            names := [
                one.name
                for one in members_named(step)
                if EntityKey(name=one.name, role=one.role) in unsettled
            ]
        )
    )
    listed = ", ".join(repr(name) for name in names)
    reason = (
        f"{step} {does} {listed}: only the user settles which, so ask, then send {step} "
        "again unchanged."
    )
    return problem(
        ProblemCode.COMPILE_FAILED,
        f"This translation {does} a name that fits several nodes: {listed}.",
        outcome=Outcome.INVALID_INPUT,
        action=Action(
            call="return_to_planner",
            arguments={
                "kind": ReferralKind.ENTITY_NAME_AMBIGUOUS.value,
                "requirement_id": step,
                "reason": reason,
            },
        ),
        # The repeat guard tells one refusal from another by this.
        detail={"refusal": {"requirement_id": step, "reason": reason}},
    )


def unit_not_served(refused: UnitNotServed) -> dict[str, object]:
    """A resolve that got no answer, or had no time left, is `surface_unavailable`: no compile
    failure, so the repeat guard never counts it.
    """
    code = HarnessCode.UNIT_NOT_SERVED.value
    arguments: dict[str, JsonValue] = {"reason": refused.reason, "stop_code": code}
    if refused.partners:
        arguments["partners"] = list(refused.partners)
    if refused.told is not None:
        arguments["unit_refused"] = refused.told.model_dump(mode="json")
    problem_code = ProblemCode.SURFACE_UNAVAILABLE
    if refused.not_issued:
        arguments["kind"] = ReferralKind.DISCOVERY_UNAVAILABLE.value
        arguments["requirement_id"] = refused.requirement_id
        arguments["not_issued"] = True
    elif refused.retryable:
        arguments["kind"] = ReferralKind.SURFACE_UNAVAILABLE.value
    else:
        problem_code = ProblemCode.COMPILE_FAILED
        arguments["kind"] = ReferralKind.REQUIREMENT_UNMEETABLE.value
        arguments["requirement_id"] = refused.requirement_id
    return problem(
        problem_code,
        f"This translation cannot be read in one unit for each of its data: {code}.",
        outcome=Outcome.REFUSED,
        action=Action(call="return_to_planner", arguments=arguments),
        detail={
            "code": code,
            "requirement_id": refused.requirement_id,
            # The repeat guard tells one refusal from another by this.
            "refusal": {
                "requirement_id": refused.requirement_id,
                "reason": refused.reason,
                "partners": list(refused.partners),
            },
        },
    )


def restated_to_the_data(
    plan: Plan, translation: Translation, workflow: Workflow, read: Sequence[AnchorRead]
) -> tuple[Plan, Translation] | CompileResult:
    """Move each group behind its stated year to the newest year `read` found. A group at or after
    it keeps its years, since every plan rule is still true of them moved later. A plan rule that
    refuses the moved plan comes back as a `ROLLING_ANCHOR_BEHIND` issue.
    """
    steps = {step.id: step for step in workflow.steps}
    requirement_of = {op.id: op.requirement_id for op in translation.operations}

    def anchors(moving: Sequence[AnchorRead]) -> dict[str, int]:
        years: dict[str, int] = {}
        for group in read:
            moved = group in moving and isinstance(group.result, AnchorResult)
            year = group.result.period if moved else group.planned
            for step_id in group.steps:
                years[requirement_of[steps[step_id].operation_id]] = int(year)
        return years

    behind = [group for group in read if group.behind]
    try:
        return (
            restated_to_anchors(plan, anchors=anchors(behind)),
            restated_translation(translation, plan=plan, anchors=anchors(behind)),
        )
    except ValueError as exc:
        group, refusal = _refused_move(plan, behind, exc, anchors=anchors)
        requirements = [requirement_of[steps[step_id].operation_id] for step_id in group.steps]
        named = _named_requirements(refusal)
        requirement_id = next((r for r in requirements if r in named), requirements[0])
        return CompileResult(
            issues=(
                _anchor_behind(
                    group,
                    _rule_refusal(refusal),
                    operation_id=next(
                        op.id
                        for op in translation.operations
                        if op.requirement_id == requirement_id
                    ),
                    requirement_id=requirement_id,
                ),
            )
        )


def _refused_move(
    plan: Plan,
    behind: Sequence[AnchorRead],
    refused: ValueError,
    *,
    anchors: Callable[[Sequence[AnchorRead]], Mapping[str, int]],
) -> tuple[AnchorRead, ValueError]:
    """The first group refused alone, or the first behind where only the moves together are."""
    for group in behind:
        try:
            restated_to_anchors(plan, anchors=anchors([group]))
        except ValueError as alone:
            return group, alone
    return behind[0], refused


def _named_requirements(refusal: ValueError) -> tuple[str, ...]:
    raised: list[object] = [refusal]
    if isinstance(refusal, ValidationError):
        raised = [error.get("ctx", {}).get("error") for error in refusal.errors(include_url=False)]
    return tuple(
        requirement_id
        for cause in raised
        if isinstance(cause, RollingPlanError)
        for requirement_id in cause.requirement_ids
    )


def _anchor_behind(
    group: AnchorRead, refusal: str, *, operation_id: str, requirement_id: str
) -> CompileIssue:
    assert isinstance(group.result, AnchorResult)
    newest = group.result.period
    return CompileIssue(
        code=CompileIssueCode.ROLLING_ANCHOR_BEHIND,
        reason=(
            f"the newest year at least half of the series these rolling years read hold is "
            f"{newest}, before {group.planned}, the year they state, and the plan stated from "
            f"{newest} is refused: {refusal}"
        ),
        operation_id=operation_id,
        requirement_id=requirement_id,
    )


def restatement_not_compiled(
    result: CompileResult, translation: Translation, workflow: Workflow, read: Sequence[AnchorRead]
) -> CompileResult:
    """Told as `ROLLING_ANCHOR_BEHIND`, since only years moved."""
    operation_of = {step.id: step.operation_id for step in workflow.steps}
    requirement_of = {op.id: op.requirement_id for op in translation.operations}
    behind = [group for group in read if group.behind]
    issues: list[CompileIssue] = []
    for issue in result.issues:
        group = next(
            (g for g in behind if issue.operation_id in {operation_of[s] for s in g.steps}),
            behind[0],
        )
        operation_id = (
            issue.operation_id
            if issue.operation_id in requirement_of
            else operation_of[group.steps[0]]
        )
        issues.append(
            _anchor_behind(
                group,
                issue.reason,
                operation_id=operation_id,
                requirement_id=requirement_of[operation_id],
            )
        )
    return CompileResult(issues=tuple(issues), warnings=result.warnings)


def run_would_stop(
    stop: Refused, *, workflow: Workflow, translation: Translation
) -> dict[str, object]:
    """The referral goes by whose stop it is: `surface_unavailable` when a later try can get past
    it, an internal failure when it is the harness's or names no requirement, and
    `requirement_unmeetable` when it is the data's, for the user to decide.
    """
    failed = failed_step(stop)
    code, step_id = str(failed["code"]), failed["step_id"]
    named = next((each for each in (stop, *stop.also_stopped) if each.step_id == step_id), stop)
    requirement_id = getattr(named, "requirement_id", None)
    if requirement_id is None and step_id is not None:
        requirement_of = {op.id: op.requirement_id for op in translation.operations}
        operation_of = {step.id: step.operation_id for step in workflow.steps}
        requirement_id = requirement_of.get(operation_of.get(step_id, ""))
    cause = StopCause(failed["cause"])
    logger.warning(
        "translation: the newest-year read stopped code=%s step_id=%s requirement_id=%s cause=%s",
        code,
        step_id,
        requirement_id,
        cause,
    )
    reason = (
        "reading the newest year the rolling years count from stopped where the run would: "
        f"{failed['message']}"
    )
    arguments: dict[str, JsonValue] = {"reason": reason, "stop_code": code}
    if cause is StopCause.TRANSIENT:
        arguments["kind"] = ReferralKind.SURFACE_UNAVAILABLE.value
    elif cause is StopCause.DATA and requirement_id is not None:
        arguments["kind"] = ReferralKind.REQUIREMENT_UNMEETABLE.value
        arguments["requirement_id"] = requirement_id
    else:
        arguments["kind"] = ReferralKind.INTERNAL_FAILURE.value
    return problem(
        ProblemCode.RUN_WOULD_STOP,
        f"Reading the newest year the data holds stopped where the run would: {code}.",
        outcome=Outcome.REFUSED,
        action=Action(call="return_to_planner", arguments=arguments),
        detail={
            "code": code,
            "message": failed["message"],
            "step_id": step_id,
            "requirement_id": requirement_id,
        },
    )


def _rule_refusal(exc: ValueError) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(error["msg"] for error in exc.errors(include_url=False))
    return str(exc)
