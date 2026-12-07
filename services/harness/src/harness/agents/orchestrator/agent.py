"""The orchestrator: a Pydantic AI agent on the harness's orchestrator tools.

`orchestrator_agent` builds the agent once per process; each run names its
model (`harness.agents.models.gemini_model.gemini_model`) and is driven by
`harness.agents.orchestrator.run.run_orchestrator`. Each tool is a function
from `harness.tools.build.build_orchestrator_tools`, declared as
`harness.agents.orchestrator.declarations.tool_declaration` states it, and run
over the call's `harness.tools.call.OrchestratorCall` with the model's
arguments as sent (`_tool_function`). The chart limits in a declaration are
stated per model request, so the agent builds before a release is admitted
(`_tool`). A tool that raises is answered with `raised_answer` and the run goes
on. A `plan` or `ask_user` call that records its hand-off
(`harness.tools.call.HANDED_OFF`) is deferred. The run ends on it, and the
planner's result or the user's answer is the call's result when the run
resumes.

Every request replays the run's messages less unsigned thought summaries, with
a call to a tool the agent lacks answered as
`harness.agents.models.gemini_agent.tool_not_found`
(`harness.agents.models.gemini_agent.replayed_history`). The instruction is the
same on every request, so its prefix, with the tools, is one Gemini's implicit
cache can match. What changes from turn to turn opens the contents
(`harness.agents.orchestrator.run.Opening`).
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

# The name the orchestrator runs under: its agent's name on the traces, and the
# author of its events in a stored conversation, which Studio's translator
# reads them by.
AGENT_NAME = "dfo_orchestrator"


@dataclass
class OrchestratorDeps:
    """One run's dependencies, which every tool call of the run reads.

    `state` is the turn's state. The calls of one model response write it
    through one `RecordingState` (`view`), which `run_orchestrator` replaces
    before each model request, so the keys each response's calls wrote are
    known. `turn_id` is the turn's id (`OrchestratorCall.turn_id`).
    """

    state: MutableMapping[str, Any]
    turn_id: str
    view: RecordingState = field(init=False)

    def __post_init__(self) -> None:
        self.view = RecordingState(self.state)


@dataclass(frozen=True)
class Orchestrator:
    """The orchestrator's agent and its tools' names, in declared order."""

    agent: Agent[OrchestratorDeps, str | DeferredToolRequests]
    tools: tuple[str, ...]


def orchestrator_agent(
    tools: Sequence[FunctionType],
    *,
    thinking_level: ThinkingLevelName = DEFAULT_ORCHESTRATOR_THINKING_LEVEL,
    include_content: bool = True,
) -> Orchestrator:
    """The orchestrator as a Pydantic AI agent on `tools`, with `INSTRUCTION`
    and the tool descriptions `harness.agents.orchestrator.declarations`
    states.

    With no model of its own, each run names its model
    (`harness.agents.models.gemini_model.gemini_model`), so one agent serves concurrent
    runs. Thinking runs at `thinking_level`, with thought summaries requested
    for the traces; Studio does not show them. Each tool is declared not
    strict, which keeps the request's function calling mode `AUTO`. A run ends
    on a response with no tool call, or on a call that handed off.

    The agent traces through the global tracer provider (`invoke_agent`,
    `chat` and `execute_tool` spans). With `include_content` the spans carry
    the messages. The request parameters are left off, since the tool
    declarations are on each model call's span.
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
    """`function` served under its declaration with the chart limits left as
    tokens, so the agent builds before presentation-mcp admits a release. A
    declaration holding a token gets a `prepare` hook stating the admitted
    limits on each model request (`_stated_definition`); any other is served
    as declared."""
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
    """Log, once per process, that Studio's requests leave out the tools that
    state the chart limits."""
    logger.error(
        "no release is admitted, so presentation-mcp did not mount and the chart "
        "limits are unknown; Studio's requests leave out the tools that state them"
    )


def _stated_definition() -> Callable[
    [RunContext[OrchestratorDeps], ToolDefinition], Awaitable[ToolDefinition | None]
]:
    """A `prepare` hook stating the admitted release's chart limits in a
    tool's definition, as `tool_declaration` states them, once per table.

    With no release admitted (presentation-mcp did not mount), the hook
    returns `None`, so the request leaves the tool out, as `/mcp` leaves out
    `chart`. The first such request in the process logs at ERROR."""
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
    """The function Pydantic AI calls for `function`, taking the arguments as sent.

    Arguments the function does not take are dropped. A function that takes
    `call` runs over an `OrchestratorCall` on the response's state view. An
    answer that is not a dict is wrapped under `result`. A body that raises an
    `Exception` is answered with `harness.tools.arguments.raised_answer`
    and logged at ERROR with its traceback. A cancellation propagates and logs
    nothing. An answer that records a hand-off (`HANDED_OFF`) defers the call,
    with the answer as the deferral's `record`.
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
