"""Scripted planner and data-surface stand-ins for the plan-path tests."""

from __future__ import annotations

from typing import Any

from data_mcp.refusals.codes import ToolErrorCode as DataCode
from data_mcp.refusals.refusal import ToolRefusal as DataRefusal
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import AskAnswer, Decline, UnsupportedOperation
from harness.plan.state.plan_slots import ASKS_SLOT
from testkit.harness.scripted import ScriptedPlannerModel, ScriptedSurface

# The spec_id `testkit.harness.scripted_plan.scripted_plan` retrieves when no search pinned one.
SCRIPTED_SPEC = "spec_" + "f" * 32


class AskingPlanner(ScriptedPlannerModel):
    """`ScriptedPlannerModel` whose plan answers the brief's first ask with
    its final step and declines every other ask as `unsupported_ask`."""

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        plan = Plan.model_validate((await super().__call__(**kwargs))["plan"])
        asks = ASKS_SLOT.read(kwargs["ctx"].state)
        final = plan.evidence_requirements[-1].id
        plan = plan.model_copy(
            update={
                "asks": asks,
                "answered": (AskAnswer(ask=0, outputs=(final,)),),
                "declined": tuple(
                    Decline(ask=ask, code=UnsupportedOperation.UNSUPPORTED_ASK, ask_ref=number)
                    for number, ask in enumerate(asks)
                    if number
                ),
            }
        )
        return {"plan": plan.model_dump(mode="json"), "summary": {"version": plan.version}}


async def describes(*, tool: str, args: dict[str, Any], on_progress: Any = None) -> Any:
    """An executor describing every frame."""
    assert tool == "describe_frame", tool
    return {"outcome": "ok", "view": {"dimensions": [{"name": "observationAbout"}]}}


class RefusingGetDataSurface(ScriptedSurface):
    """`ScriptedSurface` whose `get_data` answers the refusal `code` names, with
    the retry mode data-mcp gives it, or `do_not_retry` for a code data-mcp
    does not answer."""

    def __init__(self, code: str, fix: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.code = code
        self.fix = fix or {}
        served = code in set(DataCode)
        self.retry_mode = (
            DataRefusal(code=DataCode(code), message="", fix=self.fix).retry_mode.value
            if served
            else "do_not_retry"
        )

    async def call_tool(self, *, op: Any, arguments: Any, on_progress: Any = None) -> Any:
        if op != "get_data":
            return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        refusal = {
            "code": self.code,
            "retry_mode": self.retry_mode,
            "fix": self.fix,
            "message": "this deployment cannot serve the request",
        }
        return ToolCallResult(is_error=True, structured_content=refusal, text=refusal["message"])
