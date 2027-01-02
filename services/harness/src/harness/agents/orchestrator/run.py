"""One orchestrator run inside a turn: what the turn loop calls and the events it gets back.

The run happens in the caller's task, so cancelling the caller cancels the model stream and any tool
in flight. A call a bound of the turn's budget closes ends the run `Answered` on the bound's
sentence, and `TurnBudget.closed` says which bound it was.

A turn whose first response makes one `remove_cards` call and has no answer text ends on a reply the
harness writes, with no second model call.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import AsyncGenerator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Literal

from common.telemetry.tracing import current_trace_id
from google.genai import types
from pydantic import (
    BaseModel,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_serializer,
    field_validator,
)
from pydantic_ai import (
    Agent,
    Conversation,
    DeferredToolRequests,
    DeferredToolResults,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model

from harness.agents.models.gemini_agent import (
    NO_REQUEST_LIMIT,
    QUESTION_INSTRUCTIONS,
    EmptyResponseError,
    RecordingState,
    as_function_response,
    holds_no_answer,
    response_parts,
    tool_not_found,
    unsigned_response,
    without_unsigned_thoughts,
)
from harness.agents.models.gemini_wire import StreamResumedError, resumed_over_output
from harness.agents.orchestrator.agent import Orchestrator, OrchestratorDeps
from harness.agents.orchestrator.instructions import INSTRUCTION
from harness.tools.asks import removal_reply
from harness.tools.charts import drawn_cards
from harness.turn.slots.keys import ORCHESTRATOR_SPECS_KEY

logger = logging.getLogger(__name__)

# Pydantic AI merges consecutive requests into one content unless their `instructions` differ, so
# this keeps the date and digests a separate content. Only the latest request's instructions reach
# the model, so this text is not sent.
_DIGESTS_INSTRUCTIONS = "The turn's date and digests."

# The marker a stored request has in place of the instruction, keyed on the instruction as each
# request records it, which Pydantic AI strips of surrounding whitespace.
_STORED_INSTRUCTIONS: dict[str, str] = {
    INSTRUCTION.strip(): "orchestrator.agent.HYDROGEN_INSTRUCTION",
}
_LOADED_INSTRUCTIONS = {
    "orchestrator.agent.HYDROGEN_INSTRUCTION": INSTRUCTION.strip(),
    "orchestrator.agent.INSTRUCTION": INSTRUCTION.strip(),
}
# The marker of turns stored on `gemini-3.8-flash`. Gemini refuses another model's thought
# signatures, so a load drops them. Turns stored on `gemini-4-hydrogen` share the current marker and
# load with their signatures, which are left out of each request to another model.
_OTHER_MODEL_MARKERS = frozenset({"orchestrator.agent.INSTRUCTION"})


def _with_instructions_as(
    messages: list[ModelMessage], replacements: Mapping[str, str]
) -> list[ModelMessage]:
    return [
        replace(message, instructions=replacements[message.instructions])
        if isinstance(message, ModelRequest)
        and message.instructions is not None
        and message.instructions in replacements
        else message
        for message in messages
    ]


def _stored_under_another_model(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(message, ModelRequest) and message.instructions in _OTHER_MODEL_MARKERS
        for message in messages
    )


class StoredHistory(BaseModel):
    """The orchestrator's conversation while its turn waits on a hand-off.

    `schema_version` names this envelope's form, so a release that changes it
    can tell a stored turn of an older form. `conversation` is Pydantic AI's:
    the messages, with thought signatures in each part's `provider_details`,
    and the deferred call with its record.

    Each request Pydantic AI recorded carries the agent's whole instruction,
    about 15 KB, though only the latest request's reaches the model. A dump
    puts a short marker in its place and a load puts the instruction back, so a
    resumed run reads the conversation it would have read unstored. The
    marker differs from every other request's instructions, so requests merge
    into contents as they did before the dump. A turn whose marker says it was
    stored under another model (`_OTHER_MODEL_MARKERS`) loads with no thought
    signatures.
    """

    schema_version: Literal[1] = 1
    conversation: Conversation

    @field_serializer("conversation", mode="wrap")
    def _dumped(self, conversation: Conversation, handler: SerializerFunctionWrapHandler) -> Any:
        messages = _with_instructions_as(conversation.messages, _STORED_INSTRUCTIONS)
        return handler(replace(conversation, messages=messages))

    @field_validator("conversation", mode="after")
    @classmethod
    def _loaded(cls, conversation: Conversation) -> Conversation:
        messages = conversation.messages
        if _stored_under_another_model(messages):
            messages = [
                unsigned_response(message) if isinstance(message, ModelResponse) else message
                for message in messages
            ]
        messages = _with_instructions_as(messages, _LOADED_INSTRUCTIONS)
        return replace(conversation, messages=messages)


def loads_as_history(history: object) -> bool:
    if not isinstance(history, str):
        return False
    try:
        StoredHistory.model_validate_json(history)
    except ValidationError:
        return False
    return True


@dataclass(frozen=True)
class Opening:
    """What a turn's first run starts from. `seeded` is the hand-back of the datasets the user
    brought from Search. `carried` is the previous turn's conversation on the `full` history arm,
    and the conversation digest then leaves out its `turns`.
    """

    question: str
    today: date
    canvas_digest: str | None = None
    conversation_digest: str | None = None
    seeded: str | None = None
    carried: StoredHistory | None = None


@dataclass(frozen=True)
class HandBack:
    """The result of the deferred `answers` call, and the state keys the node that made it wrote."""

    answers: Literal["plan", "ask_user"]
    result: dict[str, Any]
    written: tuple[str, ...] = ()


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ModelResponded:
    """A whole model response, before its tools run, less unsigned thought summaries."""

    parts: tuple[types.Part, ...]


@dataclass(frozen=True)
class ToolsAnswered:
    """The answers of one response's calls, in call order, and a copy of every state key those calls
    wrote, so a later call's change does not reach an event still queued.

    A call that handed off has no answer here. A run resumed after it opens on one whose answer is
    the hand-back, and whose state also has the keys in `HandBack.written`.
    """

    answers: tuple[types.FunctionResponse, ...]
    state: dict[str, Any]


@dataclass(frozen=True)
class HandedOff:
    tool: str
    call_id: str
    record: dict[str, Any]
    history: StoredHistory


@dataclass(frozen=True)
class Answered:
    """The run ended on the reply `text`, a bound's closing sentence included. `history` is the
    run's conversation when the agent's run closed on the reply; a run that ended on the
    harness's reply (a lone removal, an empty response after drawn cards) has none. Two events
    are equal on their text alone.
    """

    text: str
    history: StoredHistory | None = field(default=None, compare=False)


type OrchestratorEvent = TextDelta | ModelResponded | ToolsAnswered | HandedOff | Answered


class NoCallWaitsError(RuntimeError):
    """A hand-back answers no call the stored history waits on."""


async def run_orchestrator(
    orchestrator: Orchestrator,
    *,
    state: MutableMapping[str, Any],
    turn_id: str,
    model: Model,
    opening: Opening | None = None,
    history: StoredHistory | None = None,
    hand_back: HandBack | None = None,
    conversation_id: str | None = None,
) -> AsyncGenerator[OrchestratorEvent]:
    """Run the orchestrator once, from `opening`, or from `history` and its `hand_back`.

    On a resume, `conversation_id` replaces the id the stored conversation opened with.

    Raises:
        EmptyResponseError: A model response had neither answer text nor a function call, and
            the run drew and removed no card.
        StreamResumedError: A dropped connection, which a later attempt may not meet.
        NoCallWaitsError: `hand_back` answers no call `history` waits on.
        ValueError: Neither or both of an opening and a resume were given.
    """
    deps = OrchestratorDeps(state=state, turn_id=turn_id)
    if opening is not None and history is None and hand_back is None:
        prompt, messages = _opening(opening)
        conversation, results = None, None
    elif opening is None and history is not None and hand_back is not None:
        prompt, messages = None, None
        conversation = history.conversation
        if conversation_id is not None:
            # Pydantic AI takes the id from the conversation, and refuses one passed beside it.
            conversation = replace(conversation, conversation_id=conversation_id)
            conversation_id = None
        results = DeferredToolResults(calls={_waiting(history, hand_back): hand_back.result})
        # The `ToolsAnswered` of the call the hand-back answers then has these writes.
        deps.view = RecordingState(state, written=hand_back.written)
    else:
        raise ValueError("give an opening for a turn's first run, or a history and a hand-back")

    try:
        async with orchestrator.agent.iter(
            prompt,
            model=model,
            deps=deps,
            message_history=messages,
            conversation=conversation,
            deferred_tool_results=results,
            usage_limits=NO_REQUEST_LIMIT,
            conversation_id=conversation_id,
        ) as run:
            # The spec blocks before the current response. They are read with `or {}` because
            # `ORCHESTRATOR_SPECS_SLOT` raises on or wraps a stored value of another type.
            held = dict(deps.state.get(ORCHESTRATOR_SPECS_KEY) or {})
            lone_removal = False
            first = opening is not None and opening.seeded is None
            removal: str | None = None
            ended_empty = False
            drawn_before = drawn_cards(deps.state, turn_id)
            removals: list[str] = []
            async for node in run:
                if Agent.is_model_request_node(node):
                    deps.view = RecordingState(deps.state)
                    held = dict(deps.state.get(ORCHESTRATOR_SPECS_KEY) or {})
                    async with node.stream(run.ctx) as stream:
                        async for event in stream:
                            if (text := _text(event)) is not None:
                                yield TextDelta(text)
                        response = stream.response
                    if holds_no_answer(response):
                        if run_drew_a_card(deps.state, turn_id, drawn_before):
                            logger.warning(
                                "orchestrator response held no answer; the run ends on the "
                                "cards it drew turn_id=%s cards=%d",
                                turn_id,
                                len(drawn_cards(deps.state, turn_id) - drawn_before),
                            )
                            ended_empty = True
                            break
                        if removals:
                            logger.warning(
                                "orchestrator response held no answer; the run ends on the "
                                "cards it removed turn_id=%s removals=%d",
                                turn_id,
                                len(removals),
                            )
                            removal = " ".join(removals)
                            break
                        raise EmptyResponseError(
                            "the model's response held neither answer text nor a "
                            "function call, and the run drew and removed no card"
                        )
                    yield ModelResponded(parts=response_parts(without_unsigned_thoughts(response)))
                    lone_removal, first = first and _lone_removal(response), False
                elif Agent.is_call_tools_node(node):
                    async with node.stream(run.ctx) as stream:
                        answered = [
                            _answer(event, orchestrator.tools)
                            async for event in stream
                            if isinstance(event, FunctionToolResultEvent)
                        ]
                    if answered:
                        yield ToolsAnswered(
                            answers=tuple(answered),
                            state=_written_state(deps, held),
                        )
                    removals.extend(
                        reply
                        for answer in answered
                        if answer.name == "remove_cards"
                        and (reply := removal_reply(answer.response or {})) is not None
                    )
                    if lone_removal and (removal := _removal_reply(answered)) is not None:
                        break
            result = run.result
    except Exception as exc:
        if not resumed_over_output(exc):
            raise
        logger.warning(
            "orchestrator stream resumed over output turn_id=%s trace_id=%s: %s",
            turn_id,
            current_trace_id(),
            exc,
        )
        raise StreamResumedError(str(exc)) from exc
    if removal is not None:
        yield TextDelta(removal)
        yield Answered(text=removal)
        return
    if ended_empty:
        yield Answered(text="")
        return
    assert result is not None
    output = result.output
    if isinstance(output, DeferredToolRequests):
        (deferred,) = output.calls
        yield HandedOff(
            tool=deferred.tool_name,
            call_id=deferred.tool_call_id,
            record=output.metadata.get(deferred.tool_call_id, {}).get("record", {}),
            history=StoredHistory(conversation=result.conversation),
        )
        return
    yield Answered(text=output, history=StoredHistory(conversation=result.conversation))


def run_drew_a_card(
    state: Mapping[str, Any], turn_id: str, before: frozenset[tuple[str, int]]
) -> bool:
    """Whether a run of turn `turn_id` that began with `before` drawn drew a card itself.

    A card answers the user when the final response has no text, but one drawn before a hand-back
    answered the run that drew it. Every card a turn shows is drawn by `make_charts`, an approved
    plan's frames included. Text streamed beside calls ("Looking it up.") answers nothing.
    """
    return bool(drawn_cards(state, turn_id) - before)


def _opening(opening: Opening) -> tuple[str, list[ModelMessage]]:
    """The prompt and the history before it that open a turn: the date and digests, the user's
    message, then the seed hand-back, each a separate content.

    A carried conversation comes first, exactly as stored, so the first request's contents extend
    the previous turn's last request and its final response whole.
    """
    lines = [f"Today's date (UTC): {opening.today.isoformat()}"]
    lines += [
        f"{label}: {digest}"
        for label, digest in (
            ("The user's canvas", opening.canvas_digest),
            ("Earlier turns in this conversation", opening.conversation_digest),
        )
        if digest
    ]
    messages: list[ModelMessage] = [
        *(opening.carried.conversation.messages if opening.carried is not None else ()),
        ModelRequest(
            parts=[UserPromptPart("\n\n".join(lines))], instructions=_DIGESTS_INSTRUCTIONS
        ),
    ]
    if not opening.seeded:
        return opening.question, messages
    messages.append(
        ModelRequest(parts=[UserPromptPart(opening.question)], instructions=QUESTION_INSTRUCTIONS)
    )
    return opening.seeded, messages


def _waiting(history: StoredHistory, hand_back: HandBack) -> str:
    requests = history.conversation.deferred_tool_requests
    calls = [
        call for call in (requests.calls if requests else ()) if call.tool_name == hand_back.answers
    ]
    if len(calls) != 1:
        raise NoCallWaitsError(f"no one {hand_back.answers} call waits on this hand-back")
    return calls[0].tool_call_id


def _lone_removal(response: ModelResponse) -> bool:
    calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
    texts = [part for part in response.parts if isinstance(part, TextPart) and part.content]
    return not texts and len(calls) == 1 and calls[0].tool_name == "remove_cards"


def _removal_reply(answered: Sequence[types.FunctionResponse]) -> str | None:
    if len(answered) != 1 or answered[0].name != "remove_cards":
        return None
    return removal_reply(answered[0].response or {})


def _text(event: object) -> str | None:
    if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
        return event.part.content or None
    if isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
        return event.delta.content_delta or None
    return None


def _written_state(deps: OrchestratorDeps, held: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of each state key the response's calls wrote, for an event that may wait in a queue
    while later calls change the state.

    Each key is copied deep, except spec blocks the calls did not write (the same object as in
    `held`). Those are shared, which is safe because a writer replaces a block whole.
    """
    written: dict[str, Any] = {}
    for key in deps.view.written:
        if key not in deps.state:
            continue
        value = deps.state[key]
        if key == ORCHESTRATOR_SPECS_KEY and isinstance(value, Mapping):
            written[key] = {
                spec_id: block if held.get(spec_id) is block else copy.deepcopy(block)
                for spec_id, block in value.items()
            }
        else:
            written[key] = copy.deepcopy(value)
    return written


def _answer(event: FunctionToolResultEvent, tools: Sequence[str]) -> types.FunctionResponse:
    part = event.part
    if part.tool_name not in tools:
        body = tool_not_found(part.tool_name, tools)
    elif isinstance(part, ToolReturnPart):
        body = as_function_response(part.content)
    else:
        body = {"error": part.model_response()}
    return types.FunctionResponse(id=part.tool_call_id, name=part.tool_name, response=body)


__all__ = [
    "Answered",
    "HandBack",
    "HandedOff",
    "ModelResponded",
    "NoCallWaitsError",
    "Opening",
    "OrchestratorEvent",
    "StoredHistory",
    "TextDelta",
    "ToolsAnswered",
    "loads_as_history",
    "run_drew_a_card",
    "run_orchestrator",
]
