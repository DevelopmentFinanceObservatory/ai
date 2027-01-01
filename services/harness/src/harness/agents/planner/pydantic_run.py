"""The planner's Pydantic AI agent on Gemini and its run."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from google.genai import types
from pydantic import TypeAdapter
from pydantic_ai import Agent, InstrumentationSettings, Tool
from pydantic_ai.capabilities import Instrumentation, ProcessHistory
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolReturnPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.google import GoogleModelSettings

from harness.agents.models.gemini_agent import (
    NO_REQUEST_LIMIT,
    UNLIMITED_RETRIES,
    as_function_response,
    replayed_history,
    response_parts,
    tool_not_found,
    without_unsigned_thoughts,
)

logger = logging.getLogger(__name__)

_THINKING_CONFIG: TypeAdapter[types.ThinkingConfigDict] = TypeAdapter(types.ThinkingConfigDict)


@dataclass
class PlannerDeps:
    ended: bool = False

    def end_run(self) -> None:
        """Mark the run ended, so no model request follows the current calls."""
        self.ended = True


@dataclass(frozen=True)
class PlannerResponse:
    """One model response of the run, yielded on receipt, before its calls run. Unsigned thought
    summaries are left out. A blocked prompt is a response with no parts.
    """

    parts: tuple[types.Part, ...]


@dataclass(frozen=True)
class PlannerAnswers:
    """The answers of one model response's calls, in call order, once every call has answered.

    `state` is the value, after the last call answered, of every key the calls wrote, less a key
    deleted since. `ended` says no model call follows them.
    """

    answers: tuple[types.FunctionResponse, ...]
    state: dict[str, Any] = field(default_factory=dict)
    ended: bool = False


type PlannerItem = PlannerResponse | PlannerAnswers


@dataclass(frozen=True)
class PydanticPlanner:
    agent: Agent[PlannerDeps, str | None]
    tools: tuple[str, ...]
    unknown: Callable[[str, Sequence[str]], dict[str, Any]] = tool_not_found


def gemini_planner(
    tools: Sequence[Tool[PlannerDeps]],
    *,
    instruction: str,
    thinking: types.ThinkingConfig,
    model: Model | None = None,
    name: str | None = None,
    include_content: bool = True,
    unknown: Callable[[str, Sequence[str]], dict[str, Any]] = tool_not_found,
) -> PydanticPlanner:
    names = tuple(tool.name for tool in tools)
    agent = Agent(
        model,
        instructions=instruction,
        tools=list(tools),
        deps_type=PlannerDeps,
        output_type=str | None,
        model_settings=GoogleModelSettings(
            google_thinking_config=_THINKING_CONFIG.validate_python(
                thinking.model_dump(exclude_none=True)
            )
        ),
        retries={"tools": UNLIMITED_RETRIES},
        capabilities=[
            ProcessHistory(replayed_history(names, unknown)),
            Instrumentation(
                InstrumentationSettings(
                    include_content=include_content, include_model_request_parameters=False
                )
            ),
        ],
        name=name,
    )
    return PydanticPlanner(agent=agent, tools=names, unknown=unknown)


async def run_planner(
    planner: PydanticPlanner,
    deps: PlannerDeps,
    *,
    brief: str,
    model: Model | None = None,
    conversation_id: str | None = None,
    history: Sequence[ModelMessage] = (),
    messages: list[ModelMessage] | None = None,
) -> AsyncGenerator[PlannerItem]:
    """Run the planner once on `brief`, yielding each response and then its calls' answers, before
    the next model request.

    A response Pydantic AI refuses (`UnexpectedModelBehavior`, as for a stream with no chunk or a
    blocked prompt) ends the run and raises nothing. Any other exception is raised. Either way, the
    answers of calls still running are not yielded.

    `history` is an earlier run's messages, sent before `brief`. `messages`, when given, gets the
    run's messages once it ends, however it ends.
    """
    async with planner.agent.iter(
        brief,
        model=model,
        message_history=list(history),
        deps=deps,
        usage_limits=NO_REQUEST_LIMIT,
        conversation_id=conversation_id,
    ) as run:
        try:
            async for node in run:
                if not Agent.is_model_request_node(node):
                    continue
                returns = [part for part in node.request.parts if isinstance(part, ToolReturnPart)]
                if returns:
                    yield _answers(returns, planner)
                if deps.ended:
                    return
                async with node.stream(run.ctx) as stream:
                    async for _event in stream:
                        pass
                    response = stream.response
                yield _planner_response(response)
        except UnexpectedModelBehavior as exc:
            # The exception's text can have the response in it, so only its class is logged.
            logger.warning(
                "planner run ended on a response Pydantic AI refused: %s", type(exc).__name__
            )
        finally:
            if messages is not None:
                messages[:] = run.all_messages()


def _planner_response(response: ModelResponse) -> PlannerResponse:
    return PlannerResponse(parts=response_parts(without_unsigned_thoughts(response)))


def _answers(returns: Sequence[ToolReturnPart], planner: PydanticPlanner) -> PlannerAnswers:
    tools = planner.tools
    return PlannerAnswers(
        answers=tuple(
            types.FunctionResponse(
                id=part.tool_call_id,
                name=part.tool_name,
                response=as_function_response(part.content)
                if part.tool_name in tools
                else planner.unknown(part.tool_name, tools),
            )
            for part in returns
        )
    )
