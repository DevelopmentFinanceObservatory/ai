"""A `PENDING_APPROVAL` plan built through the real `with_translation` transition."""

from __future__ import annotations

from typing import Any

from harness.plan.model.decisions import Decision
from harness.plan.model.plan import Plan
from harness.plan.terms.operations import AggregateOperation, RetrieveOperation, Translation
from harness.plan.terms.workflow import (
    EvidenceBinding,
    SelectedSource,
    ToolId,
    WorkflowStep,
)
from harness.plan.terms.workflow import Workflow as PlanWorkflow

from .planner_translation import SPEC_KENYA as SPEC


def _translated_plan(
    decision: Any, requirement: Any, derived_requirement: Any, *, version: int = 1
) -> Plan:
    """A `PENDING_APPROVAL` plan, built through the real `with_translation`
    transition -- the minimal shape a graph node and `declare_ready` alike
    accept -- mirroring `services/harness/tests/agents/planner/test_agent.py`'s `_translate` helper.
    """
    made_decision: Decision = decision()
    dataset = requirement()
    derived = derived_requirement()
    draft = Plan(
        question="kenya debt",
        decisions=[made_decision],
        evidence_requirements=[dataset, derived],
        version=version,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="debt", requirement_id=dataset.id, spec_id=SPEC),
            AggregateOperation(
                id="totals",
                requirement_id=derived.id,
                input="debt",
                reduction=derived.reduction,
                group_by=derived.group_by,
            ),
        ],
        terminal=["totals"],
    )
    workflow = PlanWorkflow(
        steps=[
            WorkflowStep(
                id="debt",
                operation_id="debt",
                tool=ToolId(server="data-mcp", name="get_data"),
                args={"spec_id": SPEC},
                input_schema_hash="hash",
            ),
            WorkflowStep(
                id="totals",
                operation_id="totals",
                tool=ToolId(server="analysis-mcp", name="aggregate"),
                args={"aggregation": "sum", "group_by": ["time_period"]},
                bindings={"frame_ref": {"from_step": "debt", "output": "frame_ref"}},
                input_schema_hash="hash",
            ),
        ],
        sources=[SelectedSource(spec_id=SPEC, sentence="external debt service", has_data=True)],
        evidence_bindings=[
            EvidenceBinding(requirement_id=dataset.id, step_id="debt", spec_id=SPEC)
        ],
        terminal_steps=["totals"],
    )
    return draft.with_translation(translation=translation, workflow=workflow)
