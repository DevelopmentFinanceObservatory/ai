"""The planner's Pydantic AI agent on Gemini (`gemini_planner`) and its run (`run_planner`).

`run_planner` drives one run with `Agent.iter` from the brief, and yields each model
response as it arrives and then its calls' answers, once every call has answered. A
tool that ends the run (`PlannerDeps.end_run`) stops it before the next model request.

Pydantic AI shapes a request its own way: the system instruction as a
`Content`, one `Tool` per declaration, an empty parameters schema on a tool
that takes none, an explicit `AUTO` tool config and `response_modalities`.
The planner's model (`harness.agents.models.gemini_wire`) puts each request in one fixed
form before it is sent. The model is built with
`harness.agents.models.gemini_agent.GEMINI_PROFILE`, which sends each declaration's schema
as given and adds nothing to the instruction.
"""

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

# A `types.ThinkingConfig` as the dict `GoogleModelSettings` takes it.
_THINKING_CONFIG: TypeAdapter[types.ThinkingConfigDict] = TypeAdapter(types.ThinkingConfigDict)


@dataclass
class PlannerDeps:
    """One run's dependencies: `ended` says whether a tool ended the run."""

    ended: bool = False

    def end_run(self) -> None:
        """Mark the run ended, so no model request follows the current calls."""
        self.ended = True


@dataclass(frozen=True)
class PlannerResponse:
    """One model response of the run, yielded on receipt, before its calls run.

    `parts` are its parts as google-genai parts: each function call with its
    id, text, and each thought with `thought` set, each with its thought
    signature, less its unsigned thought summaries
    (`harness.agents.models.gemini_agent.without_unsigned_thoughts`). A blocked prompt is a
    response with no parts. The usage the API reported is read off the stream
    by `harness.agents.models.gemini_wire`.
    """

    parts: tuple[types.Part, ...]


@dataclass(frozen=True)
class PlannerAnswers:
    """The answers of one model response's calls, once every call has answered.

    `answers` holds each call's answer as a function response, with the call's
    id and tool, in the order of the calls in the response. `state` is the
    session's value, after the last call answered, of every key the
    response's calls wrote, which the planner's run fills in
    (`harness.agents.planner.run`). A key deleted since holds no value and is left out.
    `ended` says the answers ended the run, so no model call follows them.
    """

    answers: tuple[types.FunctionResponse, ...]
    state: dict[str, Any] = field(default_factory=dict)
    ended: bool = False


type PlannerItem = PlannerResponse | PlannerAnswers


@dataclass(frozen=True)
class PydanticPlanner:
    """The planner's Pydantic AI agent (`gemini_planner`) and its tools' names,
    in the order they are declared."""

    agent: Agent[PlannerDeps, str | None]
    tools: tuple[str, ...]
    # The answer to a call of a tool the planner lacks, given its name and `tools`.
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
    """A planner agent on Gemini serving `tools`, each built by
    `harness.agents.models.gemini_agent.declared_tool`, at `thinking`, as the served planner
    (`harness.agents.planner.run`) builds it for its three tools. A call
    to a tool not among `tools` is answered with `unknown`'s answer, given the
    name called and the tools' names."""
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
    """Run the planner once on `brief`, yielding as it goes.

    The run's first request holds `brief` as its user content. Each model
    response is yielded as a `PlannerResponse` once received, before its calls run. Once every call
    has answered, their answers are yielded as one `PlannerAnswers`, before
    the next model request. They are the tool returns Pydantic AI collects
    into that request (`ModelRequestNode.request`), in call order, with
    `tool_not_found`'s answer for a call to a tool the planner lacks. The run
    stops after yielding them once a tool ended it, and ends on a response
    with no tool call.

    A response Pydantic AI refuses (`UnexpectedModelBehavior`, as for a stream
    with no chunk or a blocked prompt) ends the run, as a response with no tool
    call does, and raises nothing. A blocked prompt's response is yielded
    first, with no parts. Any other exception is raised. A run that ends either
    way while a response's calls run yields none of their answers. Closing the
    iterator closes the run (`Agent.iter`) and any stream it holds open.

    `history` is an earlier run's messages, which the run's first request sends
    before `brief`, so a run goes on where that one ended. `messages`,
    when given, gets the run's messages once it ends, however it ends.

    `deps` says whether a tool ended the run (`PlannerDeps`). `model` is the
    model the run calls, or None for the agent's own. `conversation_id` is the conversation the
    run's spans name (`gen_ai.conversation.id`). None leaves Pydantic AI to make one up.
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
            # The exception's text can hold the response (its `body`, a refusal,
            # a part's repr), so only its class is logged.
            logger.warning(
                "planner run ended on a response Pydantic AI refused: %s", type(exc).__name__
            )
        finally:
            if messages is not None:
                messages[:] = run.all_messages()


def _planner_response(response: ModelResponse) -> PlannerResponse:
    return PlannerResponse(parts=response_parts(without_unsigned_thoughts(response)))


def _answers(returns: Sequence[ToolReturnPart], planner: PydanticPlanner) -> PlannerAnswers:
    """The answers `returns`, a response's tool returns in call order, stand for:
    a planner tool's own answer, or the planner's `unknown` answer for a tool it
    lacks."""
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
