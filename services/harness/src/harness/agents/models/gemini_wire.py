"""The Gemini wire: how a model call reaches google-genai and what comes back.

`GeminiStream` takes the place of a client's streamed call. It puts each request in one fixed form,
sends it under the turn's budget, and records on the call's span its usage and how each attempt
ended. Every request streams: a non-streamed call refuses, since it would bypass all of this.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, cast

from google.genai import Client, types
from opentelemetry import trace
from pydantic_ai.exceptions import ModelAPIError

from harness.agents.models.surface import surface_fingerprint
from harness.cards.plan_card.sentence_tables import StopCode
from harness.pipeline.surface.context import ModelRole, current_history, note_model_usage
from harness.turn.budget import (
    Chunk,
    Closing,
    FirstChunkLate,
    TurnBudget,
    bounded_by,
    chunk_parts,
    has_answer_text,
)

logger = logging.getLogger(__name__)

NO_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}

type Usage = types.GenerateContentResponseUsageMetadata

# Stored conversations have ids under this prefix, so it is fixed.
CLIENT_CALL_ID_PREFIX = "adk-"

# The second send happens when Gemini ends the first on a function call it could not parse.
_ATTEMPTS = 2

HISTORY_MODE_ATTRIBUTE = "studio.history.mode"

# Langfuse reads both ahead of what it infers from a span's GenAI attributes, the usage details
# ahead of every `gen_ai.usage.*` attribute.
_OBSERVATION_TYPE = "langfuse.observation.type"
_USAGE_DETAILS = "langfuse.observation.usage_details"
_REASONING_TOKENS = "gen_ai.usage.reasoning.output_tokens"
# Set only when an attempt was discarded for ending on a call Gemini could not parse.
_MALFORMED_DISCARDED = "dfo.model.malformed_attempts_discarded"
# How the latest attempt sent ended: Gemini's finish reason, `none` when no chunk had one. Pydantic
# AI's `gen_ai.response.finish_reasons` maps several reasons onto one and leaves out a response that
# had none. `_ERROR` is the class of the exception the call raised.
_FINISH_REASON = "dfo.model.finish_reason"
_ERROR = "dfo.model.error"
# The fallback model, on a call it served, and how long the call that switched waited for its first
# chunk. Langfuse names the generation by `OBSERVATION_MODEL`, ahead of the model Pydantic AI
# requested.
_FALLBACK = "dfo.model.fallback"
_FALLBACK_WAITED = "dfo.model.fallback_waited_s"
# Apart from the generation's usage, which Langfuse prices as the fallback's.
_ABANDONED_USAGE = "dfo.model.abandoned_usage"
_OBSERVATION_MODEL = "langfuse.observation.model.name"

type BeforeRequest = Callable[[], None]


type AfterResponse = Callable[[StopCode | None, Usage | None], types.Content | None]


def model_retry_options(*, attempts: int = 3, max_delay: float = 2.0) -> types.HttpRetryOptions:
    return types.HttpRetryOptions(attempts=attempts, initial_delay=1.0, max_delay=max_delay)


@dataclass
class _Relay:
    """One sent attempt's streamed chunks.

    Pydantic AI runs a tool from the chunk that has the call, so chunks are kept back from the first
    function call to the call's end: a call the budget cuts runs no tool. A stream with
    `passes_text` also keeps chunks back until the first answer text, so the thought summaries a
    call opens with stay ahead of it; any other stream keeps back every chunk.
    """

    passes_text: bool
    held: list[Chunk] = field(default_factory=list)
    passed: bool = False
    calling: bool = False
    usage: Usage | None = None
    finish_reason: str | None = None
    closing: Closing | None = None

    def take(self, chunk: Chunk) -> list[Chunk]:
        """The chunks to pass on now that `chunk` arrived, in order."""
        if chunk.usage_metadata is not None:
            self.usage = chunk.usage_metadata
        if chunk.candidates and (reason := chunk.candidates[0].finish_reason) is not None:
            self.finish_reason = reason.value
        self.calling = self.calling or any(part.function_call for part in chunk_parts(chunk))
        if not self.passes_text or self.calling or not (self.passed or has_answer_text(chunk)):
            self.held.append(chunk)
            return []
        passing = [*self.held, chunk]
        self.held = []
        self.passed = True
        return passing

    @property
    def closed_by(self) -> StopCode | None:
        return self.closing.code if self.closing is not None else None

    @property
    def malformed(self) -> bool:
        return (
            self.closing is None
            and self.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL.value
        )

    def closing_turn(self) -> types.Content:
        assert self.closing is not None
        text = self.closing.shown if self.passed else self.closing.sentence
        return types.Content(role="model", parts=[types.Part(text=text)])


@dataclass
class GeminiStream:
    """The streamed call `GoogleModel` makes, with its hooks and budget.

    A call that ends on `MALFORMED_FUNCTION_CALL` with no chunk passed on is sent once more, as a
    call the budget counts again. Once answer text was passed on it ends as Gemini ended it, since
    what the user read cannot be taken back.

    Raises:
        ValueError: A stream that passes text on was given `after_response`, which could not
            replace that text.
    """

    client: Client
    budget: TurnBudget | None
    before_request: BeforeRequest | None
    after_response: AfterResponse | None
    role: ModelRole
    passes_text: bool = False

    def __post_init__(self) -> None:
        if self.passes_text and self.after_response is not None:
            raise ValueError("a stream that passes text on cannot replace its response")

    async def __call__(
        self, *, model: str, contents: Any, config: Any = None
    ) -> AsyncIterator[Chunk]:
        return _as_sent(
            self._respond(
                model=model,
                contents=_without_client_call_ids(contents),
                config=in_canonical_form(config),
            ),
            model=model,
        )

    async def _respond(
        self, *, model: str, contents: Any, config: types.GenerateContentConfig
    ) -> AsyncGenerator[Chunk]:
        span = trace.get_current_span()
        if span.is_recording():
            span.set_attributes(surface_attributes(config))
            budget = self.budget
            if budget is not None and budget.on_fallback and model == budget.fallback_model:
                span.set_attributes({_FALLBACK: model, _OBSERVATION_MODEL: model})
        spent: Usage | None = None
        sent_any = False
        for attempt in range(_ATTEMPTS):
            if self.before_request is not None:
                self.before_request()
            relay = _Relay(passes_text=self.passes_text)
            try:
                async with aclosing(
                    self._bounded(model=model, contents=contents, config=config)
                ) as sent:
                    async for item in sent:
                        if isinstance(item, Closing):
                            relay.closing = item
                            continue
                        for chunk in relay.take(item):
                            yield chunk
            except FirstChunkLate:
                if span.is_recording():
                    assert self.budget is not None
                    span.set_attribute(_FALLBACK_WAITED, self.budget.fallback_waited_s)
                    if (abandoned := _usage_details(spent)) is not None:
                        span.set_attribute(_ABANDONED_USAGE, json.dumps(abandoned))
                raise
            except (Exception, asyncio.CancelledError, GeneratorExit) as exc:
                if span.is_recording() and not isinstance(exc, GeneratorExit):
                    span.set_attribute(_ERROR, type(exc).__name__)
                note_model_usage(relay.usage, model=model, role=self.role)
                record_usage(span, added_usage(spent, relay.usage))
                raise
            unsent = relay.closing is not None and not relay.closing.sent and not sent_any
            if span.is_recording():
                if unsent:
                    # Nothing went to the model on any attempt, so the span is no generation.
                    span.set_attribute(_OBSERVATION_TYPE, "span")
                else:
                    span.set_attribute(_FINISH_REASON, relay.finish_reason or "none")
            sent_any = sent_any or (relay.closing is None or relay.closing.sent)
            usage = relay.usage
            note_model_usage(usage, model=model, role=self.role)
            spent = added_usage(spent, usage)
            replaced = (
                self.after_response(relay.closed_by, usage)
                if self.after_response is not None
                else None
            )
            if (
                replaced is None
                and relay.malformed
                and not relay.passed
                and attempt + 1 < _ATTEMPTS
            ):
                logger.warning(
                    "model call to %s ended MALFORMED_FUNCTION_CALL after %s output tokens, "
                    "sending it again",
                    model,
                    usage.candidates_token_count if usage else None,
                )
                if span.is_recording():
                    span.set_attribute(_MALFORMED_DISCARDED, attempt + 1)
                continue
            record_usage(span, spent)
            if replaced is not None:
                yield _chunk(replaced, usage=usage)
            elif relay.closing is not None:
                yield _chunk(relay.closing_turn(), usage=usage)
            else:
                for chunk in relay.held:
                    yield chunk
            return

    def _bounded(
        self, *, model: str, contents: Any, config: types.GenerateContentConfig
    ) -> AsyncGenerator[Chunk | Closing]:
        async def request() -> AsyncGenerator[Chunk]:
            stream = await self.client.aio.models.generate_content_stream(
                model=model, contents=contents, config=config
            )
            async with aclosing(cast(AsyncGenerator[Chunk], stream)) as chunks:
                async for chunk in chunks:
                    yield chunk

        return bounded_by(self.budget, request)


class StreamResumedError(ConnectionError):
    """google-genai resumed a dropped stream and repeated output. Another try may not."""


def resumed_over_output(exc: BaseException) -> bool:
    """Whether `exc` is the error Pydantic AI's Gemini stream parser raises when google-genai
    resumed a dropped stream over output no continuation token covers.

    The parser raises it as a plain `ModelAPIError` from no other exception. Every other plain
    `ModelAPIError` on the streaming path is raised from the error it maps, and the subclasses have
    a status or a category. The message is not read.
    """
    return type(exc) is ModelAPIError and exc.__cause__ is None


def client_call_id() -> str:
    return f"{CLIENT_CALL_ID_PREFIX}{uuid.uuid4()}"


async def _as_sent(chunks: AsyncGenerator[Chunk], *, model: str) -> AsyncGenerator[Chunk]:
    """`chunks`, each stamped with the `model` the request was sent to, and each function call
    without an id given one.

    Pydantic AI names a response's model after its first chunk's `model_version`, and `GeminiModel`
    replays thought signatures only to the model of that name, so the name is the one sent, whatever
    version Gemini reported. Pydantic AI would invent an id of another form.

    Closing `chunks` with this stream lets a cut attempt's usage be noted in the turn's context;
    garbage collection would close it later in another.
    """
    async with aclosing(chunks):
        async for chunk in chunks:
            chunk.model_version = model
            if not any(_id_less_calls(chunk)):
                yield chunk
                continue
            named = chunk.model_copy(deep=True)
            for call in _id_less_calls(named):
                call.id = client_call_id()
            yield named


def _id_less_calls(chunk: Chunk) -> list[types.FunctionCall]:
    return [
        part.function_call
        for part in chunk_parts(chunk)
        if part.function_call is not None and not part.function_call.id
    ]


def added_usage(spent: Usage | None, usage: Usage | None) -> Usage | None:
    if spent is None or usage is None:
        return spent or usage
    counts = (
        "prompt_token_count",
        "tool_use_prompt_token_count",
        "candidates_token_count",
        "thoughts_token_count",
        "cached_content_token_count",
        "total_token_count",
    )
    total = spent.model_copy()
    for name in counts:
        before, after = getattr(spent, name), getattr(usage, name)
        if before is not None or after is not None:
            setattr(total, name, (before or 0) + (after or 0))
    return total


def surface_attributes(config: types.GenerateContentConfig) -> dict[str, str]:
    """The hashes of a call's instruction and declarations, as sent in canonical form, and its
    history arm.
    """
    declarations = [
        json.loads(declaration.model_dump_json(exclude_none=True))
        for tool in config.tools or []
        if isinstance(tool, types.Tool)
        for declaration in tool.function_declarations or []
    ]
    instruction = config.system_instruction
    turn = current_history.get()
    attributes = surface_fingerprint(
        instruction=instruction if isinstance(instruction, str) else None,
        declarations=json.dumps(declarations, ensure_ascii=False),
        history=turn.arm if turn is not None else "digest",
    )
    if turn is not None and turn.mode is not None:
        attributes[HISTORY_MODE_ATTRIBUTE] = turn.mode
    return attributes


def record_usage(span: trace.Span, usage: Usage | None) -> None:
    """Put `usage`, summed over a call's attempts, on `span` as Langfuse reads it.

    Nothing goes on when Gemini reported neither input nor output. Pydantic AI records the thought
    tokens only as a `gen_ai.usage.details.*` attribute, and Langfuse adds each of those to the
    call's total, so the usage Langfuse would derive is set outright as its usage details, which it
    reads ahead of the rest.
    """
    if not span.is_recording():
        return
    details = _usage_details(usage)
    if details is None:
        return
    if (thoughts := details.get("output_reasoning_tokens")) is not None:
        span.set_attribute(_REASONING_TOKENS, thoughts)
    span.set_attribute(_USAGE_DETAILS, json.dumps(details))


def record_response(
    span: trace.Span, response: types.GenerateContentResponse, *, model_name: str
) -> None:
    """Put the model, finish reason and usage of a call made outside `GoogleModel` on `span`."""
    if not span.is_recording():
        return
    span.set_attribute("gen_ai.response.model", response.model_version or model_name)
    candidates = response.candidates or []
    reason = candidates[0].finish_reason if candidates else None
    span.set_attribute("dfo.model.finish_reason", reason.name if reason else "none")
    if reason:
        span.set_attribute("gen_ai.response.finish_reasons", (reason.name.lower(),))
    usage = response.usage_metadata
    if usage is None:
        return
    prompt = (usage.prompt_token_count or 0) + (usage.tool_use_prompt_token_count or 0)
    span.set_attribute("gen_ai.usage.input_tokens", prompt)
    span.set_attribute(
        "gen_ai.usage.output_tokens",
        (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
    )
    if usage.cached_content_token_count is not None:
        span.set_attribute("gen_ai.usage.cache_read.input_tokens", usage.cached_content_token_count)
    record_usage(span, usage)


def _usage_details(usage: Usage | None) -> dict[str, int] | None:
    if usage is None:
        return None
    prompt, tool = usage.prompt_token_count, usage.tool_use_prompt_token_count
    candidates, thoughts = usage.candidates_token_count, usage.thoughts_token_count
    cached = usage.cached_content_token_count
    details: dict[str, int] = {}
    if prompt is not None or tool is not None:
        details["input"] = max((prompt or 0) + (tool or 0) - (cached or 0), 0)
    if candidates is not None or thoughts is not None:
        details["output"] = candidates or 0
    if not details:
        return None
    if cached is not None:
        details["input_cached_tokens"] = cached
    if thoughts is not None:
        details["output_reasoning_tokens"] = thoughts
    return details


def _without_client_call_ids(contents: Any) -> list[Any]:
    """`contents` less the ids the harness made, since the model sent none."""
    return [
        _stripped(content) if _holds_client_call_id(content) else content for content in contents
    ]


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _client_id(part: Any, field: str) -> bool:
    ref = _field(part, field)
    return ref is not None and (_field(ref, "id") or "").startswith(CLIENT_CALL_ID_PREFIX)


def _holds_client_call_id(content: Any) -> bool:
    return any(
        _client_id(part, "function_call") or _client_id(part, "function_response")
        for part in _field(content, "parts") or ()
    )


def _stripped(content: Any) -> types.Content:
    stripped = types.Content.model_validate(content).model_copy(deep=True)
    for part in stripped.parts or ():
        if (call := part.function_call) and (call.id or "").startswith(CLIENT_CALL_ID_PREFIX):
            call.id = None
        if (response := part.function_response) and (response.id or "").startswith(
            CLIENT_CALL_ID_PREFIX
        ):
            response.id = None
    return stripped


class UnexpectedRequestFormError(ValueError):
    """A request config `GoogleModel` built is not in a form `in_canonical_form` rewrites. Gemini's
    behaviour follows a request's bytes, so an unknown form is refused.
    """


def in_canonical_form(config: Any) -> types.GenerateContentConfig:
    """`config`, as `GoogleModel` built it, put in the one form every request takes.

    Gemini's behaviour follows the request's bytes as well as its meaning: a parameterless tool
    declared with an empty object schema, where this form declares none, made Gemini reason for
    thousands of tokens on some calls. What is Gemini's default is therefore left out, and all
    declarations go in one `Tool`, in order. The HTTP retries and `automatic_continuation` are set
    here.

    A value of any other shape raises `UnexpectedRequestFormError`.
    """
    built = types.GenerateContentConfig.model_validate(config or {})
    _require_only_auto(built.tool_config)
    _require_only_text(built.response_modalities)
    http_options = built.http_options or types.HttpOptions()
    return built.model_copy(
        update={
            "system_instruction": _instruction_as_text(built.system_instruction),
            "tools": _as_one_tool(built.tools),
            "tool_config": None,
            "response_modalities": None,
            "http_options": http_options.model_copy(
                update={"retry_options": model_retry_options()}
            ),
            "automatic_continuation": True,
        }
    )


def _instruction_as_text(instruction: Any) -> str | None:
    if isinstance(instruction, types.Content) and instruction.parts and len(instruction.parts) == 1:
        part = instruction.parts[0]
        if part.model_dump(exclude_none=True).keys() == {"text"}:
            return part.text
    raise UnexpectedRequestFormError(
        f"the system instruction is not one text part: {instruction!r}"
    )


def _as_one_tool(tools: list[Any] | None) -> list[types.Tool]:
    if not tools or not all(
        isinstance(tool, types.Tool)
        and tool.model_dump(exclude_none=True).keys() == {"function_declarations"}
        for tool in tools
    ):
        raise UnexpectedRequestFormError(
            f"the tools are not function declarations alone: {tools!r}"
        )
    return [
        types.Tool(
            function_declarations=[
                _without_empty_parameters(declaration)
                for tool in tools
                for declaration in tool.function_declarations or ()
            ]
        )
    ]


def _without_empty_parameters(
    declaration: types.FunctionDeclaration,
) -> types.FunctionDeclaration:
    if declaration.parameters_json_schema != NO_PARAMETERS:
        return declaration
    return declaration.model_copy(update={"parameters_json_schema": None})


def _require_only_auto(tool_config: types.ToolConfig | None) -> None:
    """Check that `tool_config` sets only the default `AUTO` mode, so it can be dropped."""
    if tool_config is None or tool_config.model_dump(mode="json", exclude_none=True) != {
        "function_calling_config": {"mode": "AUTO"}
    }:
        raise UnexpectedRequestFormError(
            f"the tool config is not the AUTO mode alone: {tool_config!r}"
        )


def _require_only_text(modalities: list[str] | None) -> None:
    """Check that `modalities` is `TEXT` alone, the default, so it can be dropped."""
    if modalities != [types.Modality.TEXT]:
        raise UnexpectedRequestFormError(
            f"the response modalities are not TEXT alone: {modalities!r}"
        )


def _chunk(content: types.Content, *, usage: Usage | None) -> Chunk:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=types.FinishReason.STOP)],
        usage_metadata=usage,
    )


def wrapped_client(client: Client, stream: GeminiStream) -> Client:
    """`client`, left unchanged, with its streamed call answered by `stream`."""
    return cast(Client, _Client(client, stream))


class _Models:
    def __init__(self, models: Any, stream: GeminiStream) -> None:
        self._models = models
        self.generate_content_stream = stream

    async def generate_content(self, **_: Any) -> types.GenerateContentResponse:
        raise TypeError("the model streams every request")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._models, name)


class _AsyncClient:
    def __init__(self, aio: Any, stream: GeminiStream) -> None:
        self._aio = aio
        self.models = _Models(aio.models, stream)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._aio, name)


class _Client:
    def __init__(self, client: Client, stream: GeminiStream) -> None:
        self._client = client
        self.aio = _AsyncClient(client.aio, stream)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


__all__ = [
    "CLIENT_CALL_ID_PREFIX",
    "HISTORY_MODE_ATTRIBUTE",
    "NO_PARAMETERS",
    "AfterResponse",
    "BeforeRequest",
    "GeminiStream",
    "StreamResumedError",
    "UnexpectedRequestFormError",
    "Usage",
    "added_usage",
    "client_call_id",
    "in_canonical_form",
    "model_retry_options",
    "record_usage",
    "resumed_over_output",
    "surface_attributes",
    "wrapped_client",
]
