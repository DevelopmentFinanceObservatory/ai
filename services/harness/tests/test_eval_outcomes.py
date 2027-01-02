"""Proves, with no model, that the real translator tools can reach each eval case's expected
outcome. Nothing else checks that an expectation is reachable against the canned discovery.

A mapping case is driven by `mirror`. A referral case has no correct translation, so discovery, or a
proposal, is driven until the tools recommend an `action`, which must be the referral the case
expects.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.agents.planner.translate.core import build_translator_core
from harness.agents.planner.translate.tool import build_translate
from harness.pipeline.translation.mechanical import TranslatorCore
from harness.pipeline.translation.referral import ReferralKind
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    GrowthRequirement,
    QuotientRequirement,
    ShareOfRequirement,
    inputs_of,
)
from harness.plan.state.plan_slots import PLAN_STATE_KEY
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    GrowthOperation,
    Operation,
    QuotientOfOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    Translation,
)
from harness.plan.terms.workflow import ArtifactKind, Binding, WorkflowStep

from .pipeline.translation.conftest import FakeCall
from .support.agents.decision_drafts import drafts
from .support.agents.planner_tools import PROPOSE_PLAN, call_planner_tool, planner_tools
from .support.discovery_stub import EvalSurface
from .support.outcome_metric import matches_subset

_TRANSLATOR_CASES_FILE = (
    Path(__file__).parent / "fixtures" / "plan" / "harness-translator-v1.evalset.json"
)


def _cases(path: Path) -> dict[str, dict[str, Any]]:
    eval_set = json.loads(path.read_text())
    return {case["eval_id"]: case for case in eval_set["eval_cases"]}


_TRANSLATOR_CASES = _cases(_TRANSLATOR_CASES_FILE)


class FakeToolContext:
    def __init__(self) -> None:
        self.state: dict[str, str] = {}
        self.function_call_id = None
        self.records: list[Any] = []


def _plan_from(case: dict[str, Any]) -> Plan:
    seeded = case["session_input"]["state"]["planner:plan"]
    return Plan.model_validate_json(seeded)


def _expected_response(case: dict[str, Any], turn: int = 0) -> dict[str, Any]:
    (response,) = case["conversation"][turn]["intermediate_data"]["tool_responses"]
    return response


def _context_holding(plan: Plan) -> FakeToolContext:
    context = FakeToolContext()
    context.state[PLAN_STATE_KEY] = plan.model_dump_json()
    return context


def _core() -> TranslatorCore:
    return build_translator_core(surface=EvalSurface())


async def _translate(context: FakeToolContext) -> dict[str, Any]:
    return await build_translate(surface=EvalSurface())(FakeCall(context.state))


def mirror(plan: Plan, spec_ids: dict[str, str]) -> Translation:
    """The translation that mirrors `plan`'s requirements one to one.

    It assumes a requirement is listed before anything that reads it, as every eval case does.
    Terminals are the operations of requirements nothing else reads.

    Args:
        plan: The plan to mirror. A requirement kind no eval case has raises
            `NotImplementedError`.
        spec_ids: The spec_id discovery found, by dataset requirement id.
    """
    op_id_by_requirement: dict[str, str] = {}
    operations: list[Operation] = []
    read_ids = {
        input_id
        for requirement in plan.evidence_requirements
        for input_id in inputs_of(requirement)
    }

    def _side(requirement_side: Any) -> Side:
        return Side(
            input=op_id_by_requirement[requirement_side.input_id], entity=requirement_side.entity
        )

    for requirement in plan.evidence_requirements:
        op_id = f"op_{requirement.id}"
        operation = _build_operation(op_id, requirement, spec_ids, op_id_by_requirement, _side)
        operations.append(operation)
        op_id_by_requirement[requirement.id] = op_id

    terminal = tuple(
        op_id_by_requirement[requirement.id]
        for requirement in plan.evidence_requirements
        if requirement.id not in read_ids
    )
    return Translation(operations=tuple(operations), terminal=terminal)


def _build_operation(
    op_id: str,
    requirement: EvidenceRequirement,
    spec_ids: dict[str, str],
    op_id_by_requirement: dict[str, str],
    side: Any,
) -> Operation:
    if isinstance(requirement, DatasetRequirement):
        return RetrieveOperation(
            id=op_id, requirement_id=requirement.id, spec_id=spec_ids[requirement.id]
        )
    if isinstance(requirement, AggregateRequirement):
        return AggregateOperation(
            id=op_id,
            requirement_id=requirement.id,
            input=op_id_by_requirement[requirement.input_id],
            reduction=requirement.reduction,
            group_by=requirement.group_by,
        )
    if isinstance(requirement, GrowthRequirement):
        return GrowthOperation(
            id=op_id,
            requirement_id=requirement.id,
            input=op_id_by_requirement[requirement.input_id],
            window_start=requirement.window_start,
            window_end=requirement.window_end,
        )
    if isinstance(requirement, ComparisonRequirement):
        return CompareOperation(
            id=op_id,
            requirement_id=requirement.id,
            left=side(requirement.subtrahend),
            right=side(requirement.minuend),
        )
    if isinstance(requirement, ShareOfRequirement):
        return ShareOfOperation(
            id=op_id,
            requirement_id=requirement.id,
            numerator=side(requirement.numerator),
            denominator=side(requirement.denominator),
            axis=requirement.axis,
            denominator_scope=requirement.denominator_scope,
        )
    if isinstance(requirement, QuotientRequirement):
        return QuotientOfOperation(
            id=op_id,
            requirement_id=requirement.id,
            numerator=side(requirement.numerator),
            denominator=side(requirement.denominator),
            axis=requirement.axis,
            denominator_axis=requirement.denominator_axis,
        )
    raise NotImplementedError(f"mirror does not handle {type(requirement).__name__}")


async def _discover_definite(
    core: TranslatorCore, context: FakeToolContext, requirement_id: str
) -> str:
    result = await core.discover_source(requirement_id=requirement_id, state=context.state)
    assert result["outcome"] == "ok", result
    assert result["status"] == "definite", result
    (source,) = result["sources"]
    return source["spec_id"]


async def _propose_mapping_case(case_id: str) -> FakeToolContext:
    case = _TRANSLATOR_CASES[case_id]
    plan = _plan_from(case)
    context = _context_holding(plan)
    core = _core()

    spec_ids = {
        requirement.id: await _discover_definite(core, context, requirement.id)
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
    }
    translation = mirror(plan, spec_ids)

    result = await core.propose_operations(translation=translation, state=context.state)

    assert result["outcome"] == "ok", result
    assert matches_subset(_expected_response(case)["response"], result)
    return context


def _last_step(context: FakeToolContext) -> WorkflowStep:
    workflow = Plan.model_validate_json(context.state[PLAN_STATE_KEY]).workflow
    assert workflow is not None
    return workflow.steps[-1]


@pytest.mark.parametrize(
    "case_id",
    [
        "maps-an-annual-total-onto-aggregate",
        "maps-a-window-onto-growth",
        "compares-two-entities",
        "maps-a-per-head-figure-with-a-unit-less-denominator",
        "maps-a-keyed-per-head-figure-onto-quotient_of",
        "maps-a-keyed-share-onto-share_of",
    ],
)
async def test_a_mapping_cases_expected_outcome_is_reachable(case_id: str) -> None:
    await _propose_mapping_case(case_id)


async def test_the_stubs_describe_answers_the_node_envelope_the_harness_reads() -> None:
    surface = EvalSurface()
    describe = "describe"

    answer = await surface.call_tool(
        op=describe, arguments={"ids": ["DebtServicePaid", "country/KEN"]}
    )

    assert not answer.is_error
    stat_var, country = (answer.structured_content or {})["nodes"]
    assert (stat_var["kind"], country["kind"]) == ("stat_var", "country")

    spec = await surface.call_tool(op=describe, arguments={"ids": [f"spec_{'d' * 32}"]})
    assert spec.is_error
    assert (spec.structured_content or {})["code"] == "node_not_held"


async def test_the_constant_price_referral_is_reachable() -> None:
    case = _TRANSLATOR_CASES["refers-a-constant-price-requirement"]
    plan = _plan_from(case)
    context = _context_holding(plan)
    core = _core()

    (dataset,) = [r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)]
    spec_id = await _discover_definite(core, context, dataset.id)
    translation = mirror(plan, {dataset.id: spec_id})

    proposed = await core.propose_operations(translation=translation, state=context.state)

    assert proposed["outcome"] == "invalid_input", proposed
    issue_codes = {issue["code"] for issue in proposed["detail"]["issues"]}
    assert "source_unusable" in issue_codes
    action = proposed["action"]
    assert action["call"] == "return_to_planner"

    referred = core.return_to_planner(
        kind=ReferralKind(action["arguments"]["kind"]),
        reason="the source states no price basis, so it cannot meet a constant-price ask",
        requirement_id=action["arguments"].get("requirement_id"),
        state=context.state,
    )

    assert matches_subset(_expected_response(case)["response"], referred)


async def test_a_per_head_figure_compiles_to_one_quotient_of_pinning_the_numerators_unit() -> None:
    context = await _propose_mapping_case("maps-a-per-head-figure-with-a-unit-less-denominator")

    step = _last_step(context)

    # The population side declares no unit, so only the numerator is pinned.
    assert step.tool.name == "quotient_of"
    assert step.args == {"numerator_unit": "USD"}
    assert step.bindings == {
        "frame_ref": Binding(from_step="op_annual_debt_service", output=ArtifactKind.FRAME_REF),
        "denominator_frame_ref": Binding(from_step="op_population", output=ArtifactKind.FRAME_REF),
    }


async def test_a_keyed_per_head_figure_divides_each_recipient_by_its_own_population() -> None:
    context = await _propose_mapping_case("maps-a-keyed-per-head-figure-onto-quotient_of")

    step = _last_step(context)

    assert step.tool.name == "quotient_of"
    assert step.args == {
        "numerator_by": ["recipient"],
        "denominator_by": {"recipient": "observationAbout"},
        "numerator_unit": "USD",
    }


async def test_a_keyed_share_divides_each_debtors_service_by_its_own_exports() -> None:
    context = await _propose_mapping_case("maps-a-keyed-share-onto-share_of")

    step = _last_step(context)

    assert step.tool.name == "share_of"
    assert step.args == {"numerator_by": ["debtor"], "denominator_by": {"debtor": "debtor"}}


async def test_the_share_of_form_of_a_per_head_figure_is_referred_for_repair() -> None:
    # A share_of divides a part by its whole in one unit, and these sides are US dollars and a
    # unit-less count.
    case = _TRANSLATOR_CASES["maps-a-per-head-figure-with-a-unit-less-denominator"]
    plan = _plan_from(case)
    plan = plan.model_copy(
        update={
            "evidence_requirements": tuple(
                ShareOfRequirement(
                    id=requirement.id,
                    decision_ids=requirement.decision_ids,
                    numerator=requirement.numerator,
                    denominator=requirement.denominator,
                )
                if isinstance(requirement, QuotientRequirement)
                else requirement
                for requirement in plan.evidence_requirements
            )
        }
    )
    context = _context_holding(plan)
    core = _core()

    spec_ids = {
        requirement.id: await _discover_definite(core, context, requirement.id)
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
    }
    proposed = await core.propose_operations(
        translation=mirror(plan, spec_ids), state=context.state
    )

    assert proposed["outcome"] == "invalid_input", proposed
    assert [issue["code"] for issue in proposed["detail"]["issues"]] == ["share_units_differ"]
    action = proposed["action"]
    assert action["call"] == "return_to_planner"

    referred = core.return_to_planner(
        kind=ReferralKind(action["arguments"]["kind"]),
        reason="the share's sides hold different units",
        requirement_id=action["arguments"]["requirement_id"],
        constraint=action["arguments"]["constraint"],
        repair=action["arguments"]["repair"],
        state=context.state,
    )

    assert referred["outcome"] == "referred", referred
    referral = referred["referral"]
    assert referral["kind"] == "requirement_needs_repair"
    assert referral["requirement_id"] == "debt_service_per_head"
    assert referral["constraint"] == "share_units_differ"
    assert "quotient_of" in referral["repair"]


async def test_the_several_sources_referral_is_reachable() -> None:
    case = _TRANSLATOR_CASES["refers-when-discovery-finds-several-sources"]
    plan = _plan_from(case)
    context = _context_holding(plan)
    core = _core()

    (dataset,) = [r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)]
    result = await core.discover_source(requirement_id=dataset.id, state=context.state)

    assert result["outcome"] == "ok", result
    assert result["status"] == "candidates", result
    action = result["action"]
    assert action["call"] == "return_to_planner"
    assert action["arguments"]["kind"] == "source_ambiguous"

    referred = core.return_to_planner(
        kind=ReferralKind(action["arguments"]["kind"]),
        reason="two sources report aid disbursements to Kenya",
        requirement_id=action["arguments"]["requirement_id"],
        state=context.state,
    )

    assert matches_subset(_expected_response(case)["response"], referred)


@pytest.mark.parametrize("case_id", sorted(_TRANSLATOR_CASES))
def test_a_seeded_plan_is_one_propose_plan_records(case_id: str) -> None:
    # A seeded plan reaches the translator without passing `propose_plan`, which has rules `Plan`
    # alone does not. Proposing each plan shows the planner could have written it.
    plan = _plan_from(_TRANSLATOR_CASES[case_id])

    proposed = call_planner_tool(
        planner_tools()[PROPOSE_PLAN],
        question=plan.question,
        answer_mode=plan.answer_mode,
        decisions=drafts(plan.decisions),
        evidence_requirements=[
            requirement.model_dump(mode="json") for requirement in plan.evidence_requirements
        ],
        declined=list(plan.declined),
        tool_context=FakeToolContext(),
    )

    assert proposed["outcome"] == "ok", proposed


def test_plan_status_is_draft_for_every_seeded_case() -> None:
    for case in _TRANSLATOR_CASES.values():
        seeded = case.get("session_input", {}).get("state", {}).get("planner:plan")
        if seeded is not None:
            assert Plan.model_validate_json(seeded).status is PlanStatus.DRAFT
