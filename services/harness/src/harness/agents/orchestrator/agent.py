"""The orchestrator: a Pydantic AI agent on the harness's orchestrator tools.

The instruction is the same on every request, so its prefix, with the tools, is one Gemini's
implicit cache can match. What changes from turn to turn opens the contents.
"""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from types import FunctionType
from typing import TYPE_CHECKING, Any

from common.telemetry.tracing import current_trace_id
from google.genai import types
from pydantic_ai import (
    Agent,
    CallDeferred,
    DeferredToolRequests,
    InstrumentationSettings,
    RunContext,
    Tool,
)
from pydantic_ai.capabilities import Instrumentation, ProcessHistory
from pydantic_ai.models.google import GoogleModelSettings
from pydantic_ai.tools import ToolDefinition

from harness.agents.models.gemini_agent import (
    UNLIMITED_RETRIES,
    RecordingState,
    as_function_response,
    declared_tool,
    replayed_history,
)
from harness.agents.orchestrator.declarations import CALL_PARAMETER, unstated_declaration
from harness.agents.orchestrator.instructions import INSTRUCTION
from harness.cards.charts import limits as model_facing_limits
from harness.settings import DEFAULT_ORCHESTRATOR_THINKING_LEVEL
from harness.tools.arguments import raised_answer
from harness.tools.call import HANDED_OFF, OrchestratorCall

if TYPE_CHECKING:
    from presentation_mcp.assembler.contract import ChartLimits

    from harness.settings import ThinkingLevelName

logger = logging.getLogger(__name__)

# Studio's translator reads the orchestrator's stored events by this author.
AGENT_NAME = "dfo_orchestrator"


@dataclass
class OrchestratorDeps:
    """One run's dependencies. The calls of one model response write `state` through `view`, which
    `run_orchestrator` replaces before each model request, so the keys each response's calls
    wrote are known.
    """

    state: MutableMapping[str, Any]
    turn_id: str
    view: RecordingState = field(init=False)

    def __post_init__(self) -> None:
        self.view = RecordingState(self.state)


@dataclass(frozen=True)
class Orchestrator:
    agent: Agent[OrchestratorDeps, str | DeferredToolRequests]
    tools: tuple[str, ...]


def orchestrator_agent(
    tools: Sequence[FunctionType],
    *,
    thinking_level: ThinkingLevelName = DEFAULT_ORCHESTRATOR_THINKING_LEVEL,
    include_content: bool = True,
) -> Orchestrator:
    """The orchestrator as a Pydantic AI agent on `tools`.

    It has no model, so each run names one and one agent serves concurrent runs. Thought summaries
    are requested for the traces only; Studio does not show them. With `include_content` the spans
    have the messages. The request parameters are left off, since the tool declarations are on each
    model call's span.
    """
    names = tuple(tool.__name__ for tool in tools)
    agent: Agent[OrchestratorDeps, str | DeferredToolRequests] = Agent(
        None,
        instructions=INSTRUCTION,
        tools=[_tool(tool) for tool in tools],
        deps_type=OrchestratorDeps,
        output_type=[str, DeferredToolRequests],
        model_settings=GoogleModelSettings(
            google_thinking_config=types.ThinkingConfigDict(
                thinking_level=types.ThinkingLevel(thinking_level), include_thoughts=True
            )
        ),
        retries={"tools": UNLIMITED_RETRIES},
        capabilities=[
            ProcessHistory(replayed_history(names)),
            Instrumentation(
                InstrumentationSettings(
                    include_content=include_content, include_model_request_parameters=False
                )
            ),
        ],
        name=AGENT_NAME,
    )
    return Orchestrator(agent=agent, tools=names)


def _tool(function: FunctionType) -> Tool[OrchestratorDeps]:
    """`function` under its declaration. Chart limits stay as tokens until a release is admitted."""
    declaration = unstated_declaration(function)
    tool: Tool[OrchestratorDeps] = declared_tool(
        _tool_function(function), name=function.__name__, declaration=declaration
    )
    if model_facing_limits.holds_token(
        [declaration.description, declaration.parameters_json_schema]
    ):
        tool.prepare = _stated_definition()
    return tool


@functools.cache
def _log_unadmitted() -> None:
    logger.error(
        "no release is admitted, so presentation-mcp did not mount and the chart "
        "limits are unknown; Studio's requests leave out the tools that state them"
    )


def _stated_definition() -> Callable[
    [RunContext[OrchestratorDeps], ToolDefinition], Awaitable[ToolDefinition | None]
]:
    """A `prepare` hook stating the admitted release's chart limits in a tool's definition.

    With no release admitted (presentation-mcp did not mount), it returns `None`, so the request
    leaves the tool out, as `/mcp` leaves out `chart`.
    """
    stated: dict[ChartLimits, ToolDefinition] = {}

    async def prepare(
        ctx: RunContext[OrchestratorDeps], definition: ToolDefinition
    ) -> ToolDefinition | None:
        limits = model_facing_limits.held_limits()
        if limits is None:
            _log_unadmitted()
            return None
        if limits not in stated:
            stated[limits] = replace(
                definition,
                description=model_facing_limits.stated(definition.description, limits),
                parameters_json_schema=model_facing_limits.stated(
                    definition.parameters_json_schema, limits
                ),
            )
        return stated[limits]

    return prepare


def _tool_function(function: FunctionType) -> Callable[..., Awaitable[dict[str, Any]]]:
    """The function Pydantic AI calls for `function`.

    Arguments the function does not take are dropped. A body that raises is answered with
    `raised_answer`, so the run goes on. An answer that records a hand-off (`HANDED_OFF`) defers the
    call, with the answer as the deferral's `record`.
    """
    parameters = set(inspect.signature(function).parameters)
    takes_call = CALL_PARAMETER in parameters
    accepted = parameters - {CALL_PARAMETER}
    is_async = inspect.iscoroutinefunction(function)

    async def run(ctx: RunContext[OrchestratorDeps], **raw: Any) -> dict[str, Any]:
        deps = ctx.deps
        arguments = {name: value for name, value in raw.items() if name in accepted}
        if takes_call:
            arguments[CALL_PARAMETER] = OrchestratorCall(
                state=deps.view, turn_id=deps.turn_id, call_id=ctx.tool_call_id
            )
        try:
            answer = function(**arguments)
            if is_async:
                answer = await answer
        except Exception as error:
            logger.error(
                "orchestrator tool %s raised %s turn_id=%s trace_id=%s",
                function.__name__,
                type(error).__name__,
                deps.turn_id,
                current_trace_id(),
                exc_info=error,
            )
            answer = raised_answer(function.__name__, error)
        response = as_function_response(answer)
        if response.get(HANDED_OFF):
            raise CallDeferred(metadata={"record": response})
        return response

    run.__name__ = function.__name__
    return run


__all__ = [
    "AGENT_NAME",
    "Orchestrator",
    "OrchestratorDeps",
    "orchestrator_agent",
]
