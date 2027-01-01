"""What a Pydantic AI agent on Gemini needs of the harness, whichever agent it is."""

from __future__ import annotations

import base64
import sys
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from typing import Any, cast, override

from google.genai import types
from pydantic_ai import Tool
from pydantic_ai._capability_parts import LookalikeNaming
from pydantic_ai._framing import LookalikeSource
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters, StreamedResponse, _FrameworkNote
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.profiles.google import GoogleModelProfile
from pydantic_ai.providers import Provider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import UsageLimits

from harness.agents.models.gemini_wire import CLIENT_CALL_ID_PREFIX, NO_PARAMETERS
from harness.pipeline.surface.tool_surface import TransientFaultError
from harness.turn.budget import FirstChunkLate, TurnBudget

# Merged over the provider's profile. Declarations are sent as given (no JSON schema transformer),
# and nothing is added to the instruction about system messages mid-conversation.
# `gemini_wire.in_canonical_form` expects this form.
GEMINI_PROFILE = GoogleModelProfile(
    json_schema_transformer=None, supports_inline_system_prompts=True
)


class GeminiModel(GoogleModel):
    """`GoogleModel`, sending Pydantic AI's notes on lookalike frames in the contents.

    In the system instruction, the head of the prefix Gemini's implicit cache matches, a note would
    change that prefix mid-run and per conversation. A note on a tool result names the tool alone
    when the call id is one the harness made, since the wire strips those ids.

    Once `budget` is on its fallback, calls go to `fallback`. Gemini refuses a thought signature
    another model made, so a response another model produced is sent with no signature. The messages
    themselves stay signed, for a later call to the model that made them.
    """

    def __init__(
        self,
        model_name: str,
        *,
        provider: Provider[Any],
        profile: ModelProfileSpec | None = None,
        budget: TurnBudget | None = None,
        fallback: GeminiModel | None = None,
    ) -> None:
        super().__init__(model_name, provider=provider, profile=profile)
        self.budget = budget
        self.fallback = fallback

    @override
    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        args = (messages, model_settings, model_request_parameters, run_context)
        async with AsyncExitStack() as stack:
            if self.fallback is not None and self.budget is not None and self.budget.on_fallback:
                stream = await stack.enter_async_context(self.fallback.request_stream(*args))
            else:
                try:
                    stream = await stack.enter_async_context(super().request_stream(*args))
                except FirstChunkLate:
                    if self.fallback is None:
                        raise
                    stream = await stack.enter_async_context(self.fallback.request_stream(*args))
            yield stream

    @override
    async def _map_messages(
        self,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[types.ContentDict | None, list[types.ContentUnionDict]]:
        return await super()._map_messages(
            [
                without_unsigned_thoughts(unsigned_response(message))
                if isinstance(message, ModelResponse) and not made_by(message, self.model_name)
                else message
                for message in messages
            ],
            model_request_parameters,
        )

    @override
    async def _map_model_request(
        self,
        m: ModelRequest,
        system_parts: list[types.PartDict],
        gemini_calls_by_id: Mapping[str, Any],
    ) -> list[types.ContentDict]:
        parts = [
            UserPromptPart(content=part.content, timestamp=part.timestamp)
            if isinstance(part, _FrameworkNote)
            else part
            for part in m.parts
        ]
        return await super()._map_model_request(
            replace(m, parts=parts), system_parts, gemini_calls_by_id
        )

    @override
    def _lookalike_note(
        self,
        request: ModelRequest,
        source: LookalikeSource,
        tags: list[str],
        *,
        preceding: bool,
        genuine_change: bool,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        naming: LookalikeNaming | None = None,
    ) -> _FrameworkNote:
        if tool_call_id is not None and tool_call_id.startswith(CLIENT_CALL_ID_PREFIX):
            tool_call_id = None
        return super()._lookalike_note(
            request,
            source,
            tags,
            preceding=preceding,
            genuine_change=genuine_change,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            naming=naming,
        )


# Pydantic AI charges a call to a tool the agent lacks against the tool retry budget and ends the
# run once it is spent. Each agent answers such a call (`tool_not_found`) and goes on, and the turn
# budget's call cap ends a run that keeps making them.
UNLIMITED_RETRIES = sys.maxsize

# Lifts Pydantic AI's default cap of 50. The turn budget bounds a run's model calls.
NO_REQUEST_LIMIT = UsageLimits(request_limit=None)

# Pydantic AI merges consecutive requests into one content unless their `instructions` differ, so
# this keeps the user's message a separate content. Only the latest request's instructions reach the
# model, so this text is not sent.
QUESTION_INSTRUCTIONS = "The user's message, which opened the turn."


def declared_tool[D](
    function: Callable[..., Any], *, name: str, declaration: types.FunctionDeclaration
) -> Tool[D]:
    """`function` under `declaration`. It is not strict, which keeps the calling mode `AUTO`."""
    schema = declaration.parameters_json_schema
    tool: Tool[D] = Tool.from_schema(
        function,
        name=name,
        description=declaration.description,
        json_schema=dict(schema) if schema is not None else NO_PARAMETERS,
        takes_ctx=True,
    )
    tool.strict = False
    return tool


class RecordingState:
    """A view that reads and writes through to a state mapping and records each key written through
    it. Writes made to the mapping by anything else are unrecorded, save the keys `written`
    starts with.
    """

    def __init__(self, state: MutableMapping[str, Any], *, written: Iterable[str] = ()) -> None:
        self._state = state
        self._written: dict[str, None] = dict.fromkeys(written)

    @property
    def written(self) -> tuple[str, ...]:
        return tuple(self._written)

    def get(self, key: str, default: Any = None, /) -> Any:
        return self._state.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._state[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._state[key] = value
        self._written[key] = None

    def copy(self) -> dict[str, Any]:
        return dict(self._state)

    def __contains__(self, key: str) -> bool:
        return key in self._state


class EmptyResponseError(UnexpectedModelBehavior, TransientFaultError):
    """A response had neither answer text nor a call. Another try may have one."""


def holds_no_answer(response: ModelResponse) -> bool:
    """Whether `response` has neither answer text nor a function call: no parts, thoughts alone, or
    blank text.

    Neither agent sends such a response back for another try. Pydantic AI would add a retry prompt
    to the instruction, which breaks the canonical request form and the cached prefix.
    """
    return not any(
        isinstance(part, ToolCallPart) or (isinstance(part, TextPart) and part.content.strip())
        for part in response.parts
    )


def tool_not_found(name: str, tools: Sequence[str]) -> dict[str, str]:
    """The answer to a call of an unknown tool. Stored conversations have this wording."""
    available = ", ".join(tools) or "none"
    return {
        "error": (
            f"Invoking `{name}()` failed as no tool with that name is available. "
            f"The tools you can call are: {available}. You could retry, but it is "
            "IMPORTANT that you only call a tool from that list."
        )
    }


def replayed_history(
    tools: Sequence[str],
    unknown: Callable[[str, Sequence[str]], dict[str, Any]] = tool_not_found,
) -> Callable[[list[ModelMessage]], Awaitable[list[ModelMessage]]]:
    """A history processor that puts a run's messages in the form they are stored: each call to a
    tool not in `tools` is answered with `unknown`'s answer in place of Pydantic AI's retry, and
    unsigned thought summaries are dropped. Pydantic AI keeps what it returns as the run's
    messages.
    """

    async def process(messages: list[ModelMessage]) -> list[ModelMessage]:
        return [
            replace(
                message,
                parts=[_answered_if_unknown(part, tools, unknown) for part in message.parts],
            )
            if isinstance(message, ModelRequest)
            else without_unsigned_thoughts(message)
            for message in messages
        ]

    return process


def _answered_if_unknown(
    part: ModelRequestPart,
    tools: Sequence[str],
    unknown: Callable[[str, Sequence[str]], dict[str, Any]],
) -> ModelRequestPart:
    if not isinstance(part, ToolReturnPart) or part.tool_name in tools:
        return part
    return ToolReturnPart(
        tool_name=part.tool_name,
        content=unknown(part.tool_name, tools),
        tool_call_id=part.tool_call_id,
    )


def made_by(response: ModelResponse, model_name: str) -> bool:
    """Whether `model_name`, or a dated version of it, produced `response`."""
    name = response.model_name
    return name is not None and (name == model_name or name.startswith(f"{model_name}-"))


def without_unsigned_thoughts(response: ModelResponse) -> ModelResponse:
    """`response` less each unsigned thought summary, unless every part is one, so no response is
    left empty. A signed part is kept even when it is a thought, since Gemini requires the
    signature on a later request.
    """
    kept = [part for part in response.parts if not _unsigned_thought(part)]
    if not kept or len(kept) == len(response.parts):
        return response
    return replace(response, parts=kept)


def unsigned_response(response: ModelResponse) -> ModelResponse:
    """`response` with no thought signature, less each text part that only had one.

    Gemini's guidance for history from another model is to send it with no signatures. Pydantic AI
    then gives each response's first function call the documented dummy signature, which Gemini
    requires.
    """
    parts: list[ModelResponsePart] = []
    for part in response.parts:
        if isinstance(part, TextPart) and not part.content:
            continue
        details = {
            key: value
            for key, value in (part.provider_details or {}).items()
            if key != "thought_signature"
        }
        unsigned = replace(part, provider_details=details or None)
        if isinstance(unsigned, ThinkingPart):
            unsigned = replace(unsigned, signature=None)
        parts.append(unsigned)
    return replace(response, parts=parts)


def _unsigned_thought(part: ModelResponsePart) -> bool:
    return isinstance(part, ThinkingPart) and not _signature(part)


def _signature(part: ModelResponsePart) -> bytes | None:
    encoded = (part.provider_details or {}).get("thought_signature")
    return base64.b64decode(encoded) if encoded else None


def response_parts(response: ModelResponse) -> tuple[types.Part, ...]:
    """`response`'s parts as the google-genai parts Gemini sent, each with its thought signature.

    Raises:
        ValueError: A part is none of a function call, text or a thought.
    """
    parts: list[types.Part] = []
    for part in response.parts:
        signature = _signature(part)
        match part:
            case ToolCallPart():
                call = types.FunctionCall(
                    id=part.tool_call_id, name=part.tool_name, args=part.args_as_dict()
                )
                parts.append(types.Part(function_call=call, thought_signature=signature))
            case TextPart():
                parts.append(types.Part(text=part.content, thought_signature=signature))
            case ThinkingPart():
                parts.append(
                    types.Part(text=part.content, thought=True, thought_signature=signature)
                )
            case _:
                raise ValueError(f"the response holds a {part.part_kind} part")
    return tuple(parts)


def as_function_response(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return cast("dict[str, Any]", value)
    return {"result": value}


__all__ = [
    "GEMINI_PROFILE",
    "NO_REQUEST_LIMIT",
    "QUESTION_INSTRUCTIONS",
    "UNLIMITED_RETRIES",
    "EmptyResponseError",
    "GeminiModel",
    "RecordingState",
    "as_function_response",
    "declared_tool",
    "holds_no_answer",
    "made_by",
    "replayed_history",
    "response_parts",
    "tool_not_found",
    "unsigned_response",
    "without_unsigned_thoughts",
]
