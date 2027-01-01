from __future__ import annotations

from typing import Any

from harness.agents.planner.submit.chain import scope_choice_decisions
from harness.pipeline.surface.tool_surface import (
    FixtureSurface,
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
)
from harness.plan.model.decisions import Decision, ResolvedBy
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.requirements import AggregateRequirement, DatasetRequirement, Entity
from harness.plan.search.answer import entry_block
from harness.plan.state.plan_slots import PinSource
from harness.plan.terms.operations import AggregateOperation, RetrieveOperation, Translation
from harness.plan.terms.records import GroupBy, Period, Reduction
from harness.plan.terms.workflow import (
    EvidenceBinding,
    SelectedSource,
    ToolId,
    Workflow,
    WorkflowStep,
)

from ..agents.route5_wholes import described
from ..pipeline.version_results import version_facts, version_result

SPEC_A = "spec_" + "a" * 32


def _get_data_manifest(*, spec_id: str = SPEC_A) -> dict[str, Any]:
    facts = version_facts(
        dataset=spec_id, version="cv_" + "1" * 32, citation=[{"source": "Test source"}]
    )
    return version_result(facts)


def _analysis_result(*, spec_id: str = "ops_" + "2" * 32) -> dict[str, Any]:
    return {
        "spec_id": spec_id,
        "content_version": "ocv_" + "3" * 32,
        "rows": 1,
        "role_keys": [],
        "stat_var_count": 1,
    }


def _fixture_surface(
    schemas: list[ToolSchema],
    *,
    analysis_tool: str = "aggregate",
    analysis_result: dict[str, Any] | None = None,
    get_data_result: ToolCallResult | None = None,
    analysis_call_result: ToolCallResult | None = None,
) -> FixtureSurface:
    """A `ToolSurface` over the real schemas, answering `get_data` and one analysis tool."""
    named = {schema.name: schema for schema in schemas}
    return FixtureSurface(
        schemas=[named["get_data"], named[analysis_tool]],
        responses={
            "get_data": get_data_result
            or ToolCallResult(
                is_error=False, structured_content=_get_data_manifest(), text="fetched"
            ),
            analysis_tool: analysis_call_result
            or ToolCallResult(
                is_error=False,
                structured_content=analysis_result or _analysis_result(),
                text="computed",
            ),
        },
    )


class ScriptedExecutor:
    def __init__(self, results: list[dict[str, Any]] | None = None) -> None:
        self.results = results or []
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        self.calls.append({"tool": tool, "args": args})
        if len(self.calls) <= len(self.results):
            return self.results[len(self.calls) - 1]
        return {"outcome": "ok", "view": {}}


def _planner_plan(
    *,
    question: str = "kenya debt",
    version: int = 1,
    schemas: list[ToolSchema],
    bind_evidence: bool = False,
    stat_vars: str | None = None,
    terminal: tuple[str, ...] = ("totals",),
) -> PlannerPlan:
    """A real, translated plan, the shape a `PlannerModel` hands back.

    `stat_vars` is the reading its `get_data` step sends, for a source that is a family of StatVars.
    `terminal` names the steps that answer.
    """
    decision = Decision(
        slot="window",
        description="Which years?",
        options=["2015-2024", "2018-2024"],
        chosen="2015-2024",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="a full decade covers the series",
    )
    dataset = DatasetRequirement(
        id="spending",
        decision_ids=["window"],
        measure="health spending",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2015, end=2024),
    )
    totals = AggregateRequirement(
        id="totals",
        decision_ids=["window"],
        input_id="spending",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    draft = PlannerPlan(
        question=question,
        decisions=[decision],
        evidence_requirements=[dataset, totals],
        version=version,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="get_data", requirement_id=dataset.id, spec_id=SPEC_A),
            AggregateOperation(
                id="totals",
                requirement_id=totals.id,
                input="get_data",
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
        ],
        terminal=list(terminal),
    )
    named = {schema.name: schema for schema in schemas}
    get_data_schema = named["get_data"]
    aggregate_schema = named["aggregate"]
    workflow = Workflow(
        steps=[
            WorkflowStep(
                id="get_data",
                operation_id="get_data",
                tool=ToolId(server="data-mcp", name="get_data"),
                args={"spec_id": SPEC_A} | ({"stat_vars": stat_vars} if stat_vars else {}),
                input_schema_hash=get_data_schema.input_schema_hash,
                output_schema_hash=get_data_schema.output_schema_hash,
                implementation_version=get_data_schema.version,
            ),
            WorkflowStep(
                id="totals",
                operation_id="totals",
                tool=ToolId(server="analysis-mcp", name="aggregate"),
                args={"aggregation": "sum", "group_by": ["time_period"]},
                bindings={"frame_ref": {"from_step": "get_data", "output": "frame_ref"}},
                input_schema_hash=aggregate_schema.input_schema_hash,
                output_schema_hash=aggregate_schema.output_schema_hash,
                implementation_version=aggregate_schema.version,
            ),
        ],
        sources=[
            SelectedSource(spec_id=SPEC_A, sentence="health spending in Kenya", has_data=True)
        ],
        evidence_bindings=(
            [EvidenceBinding(requirement_id=dataset.id, step_id="get_data", spec_id=SPEC_A)]
            if bind_evidence
            else []
        ),
        terminal_steps=list(terminal),
    )
    return draft.with_translation(translation=translation, workflow=workflow)


class _Planner:
    def __init__(self, plans: list[dict[str, Any]]) -> None:
        self._plans = plans
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        index = min(len(self.calls) - 1, len(self._plans) - 1)
        return self._plans[index]


def _row_id(plan: PlannerPlan, axis: str) -> str:
    (dataset,) = [r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)]
    return f"{dataset.id}:{axis}"


def scoped_plan(
    pin: str, scope: dict[str, Any], *, schemas: list[ToolSchema], version: int = 1
) -> PlannerPlan:
    plan = _planner_plan(schemas=schemas)
    part = described({"spec_id": pin, "resolved": {"scope_choices": scope}})
    source = PinSource(block=entry_block(part), answer=part, settled=True)
    scoped = scope_choice_decisions({pin: source})[pin]
    return PlannerPlan.model_validate(
        {
            **plan.model_dump(),
            "version": version,
            "previous_version": version - 1 if version > 1 else None,
            "decisions": [*plan.decisions, *scoped],
            "evidence_requirements": [
                r.model_copy(
                    update={
                        "source_spec_id": pin,
                        "decision_ids": (*r.decision_ids, *(d.slot for d in scoped)),
                    }
                )
                if isinstance(r, DatasetRequirement)
                else r
                for r in plan.evidence_requirements
            ],
        }
    )
