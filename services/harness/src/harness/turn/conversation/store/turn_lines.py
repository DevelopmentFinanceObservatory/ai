"""The `studio.turn` and `studio.model_call` log lines."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from common.service.logging import JSON_FIELDS
from common.telemetry.tracing import deploy_release, record_turn_outcome, start_telemetry_flush

from harness.pipeline.surface.context import ModelCall
from harness.settings import StudioHistory
from harness.turn.budget import current_turn_budget
from harness.turn.conversation.state import ConversationState, recorded_reply
from harness.turn.conversation.store.serialize import TURN_ITEM_PREFIX, turn_usage
from harness.turn.conversation.usage import MODEL_CALL_LOG_EVENT, TURN_LOG_EVENT, TurnUsage

logger = logging.getLogger(__name__)

_RETRY_FIRST_DELAY_S = 0.25
_RETRY_MAX_DELAY_S = 4.0


@dataclass(frozen=True, slots=True)
class _TurnLine:
    """A turn's close, or its pause for the user."""

    status: Literal["closed", "paused"]
    trace_id: str
    usage: TurnUsage
    request: str
    response: str
    error: str | None = None


def _closed_line(record: Mapping[str, Any]) -> _TurnLine:
    stored = record.get("usage")
    stored = stored if isinstance(stored, dict) else {}
    return _TurnLine(
        status="closed",
        trace_id=str(record.get("trace_id")),
        usage=turn_usage(stored, trace_id=stored.get("trace_id")),
        request=str(record.get("user") or ""),
        response=recorded_reply(record),
        error=record.get("error"),
    )


def write_pause_line(conversation_id: str, state: ConversationState) -> None:
    """Write the line and outcome of `state`'s open turn, paused for the user. Call it once the
    pause write commits, so that a turn writes one line for each pause stored. Never raises.
    """
    state.turn.usage.note_budget(current_turn_budget.get())
    write_turn_lines(
        conversation_id,
        [
            _TurnLine(
                status="paused",
                trace_id=state.trace_id,
                usage=state.turn.usage.copy(),
                request=state.turn.user_message,
                response=state.turn.final_text,
            )
        ],
    )


def committed_lines(delta: Mapping[str, Any], *, stored: Mapping[str, Any]) -> list[_TurnLine]:
    """The close lines a write of `delta` over `stored`, the row's keys before it, commits. A turn
    record the row already has is no close, so a turn writes one closed line.
    """
    return [
        _closed_line(delta[key])
        for key in sorted(
            (key for key in delta if key.startswith(TURN_ITEM_PREFIX) and key not in stored),
            key=lambda key: int(key.removeprefix(TURN_ITEM_PREFIX)),
        )
    ]


def write_turn_lines(conversation_id: str, lines: Sequence[_TurnLine]) -> bool:
    """Write each line with its outcome observation, and start their export without waiting for it,
    since a write outside any stream has no last flush to send them. Returns whether there were
    lines. Never raises.
    """
    for line in lines:
        try:
            _write_turn_line(conversation_id, line)
        except Exception:
            logger.exception(
                "studio store: the %s line of turn %s could not be written",
                line.status,
                line.trace_id,
            )
    if lines:
        start_telemetry_flush()
    return bool(lines)


def _write_turn_line(conversation_id: str, line: _TurnLine) -> None:
    usage = line.usage
    release = deploy_release()
    logger.info(
        "%s trace_id=%s turn=%s status=%s caller=%s account=%s visitor=%s release=%s error=%s "
        "fetched_specs=%d drawn_specs=%d history=%s history_arm=%s history_mode=%s "
        "history_assigned_turn=%s history_chain=%s carried_tokens=%s stop=%s fallback=%s",
        TURN_LOG_EVENT,
        line.trace_id,
        usage.turn,
        line.status,
        usage.caller,
        usage.account,
        usage.visitor,
        release,
        line.error,
        len(usage.fetched_specs),
        len(usage.drawn_specs),
        usage.history,
        usage.history_arm,
        usage.history_mode,
        usage.history_assigned_turn,
        usage.history_chain,
        usage.carried_tokens,
        usage.stop,
        usage.fallback,
        extra={
            JSON_FIELDS: {
                "event": TURN_LOG_EVENT,
                "trace_id": line.trace_id,
                "status": line.status,
                "started_at": usage.started_at,
                "caller": usage.caller,
                "account": usage.account,
                "visitor": usage.visitor,
                "surface": usage.surface,
                "prompt_source": usage.prompt_source,
                "release": release,
                "error": line.error,
                "fetched_specs": list(usage.fetched_specs),
                "drawn_specs": list(usage.drawn_specs),
                "turn": usage.turn,
                "history": usage.history,
                "history_arm": usage.history_arm,
                "history_mode": usage.history_mode,
                "history_assigned_turn": usage.history_assigned_turn,
                "history_chain": usage.history_chain,
                "carried_tokens": usage.carried_tokens,
                "stop": usage.stop,
                "fallback": usage.fallback,
            }
        },
    )
    record_turn_outcome(
        line.trace_id,
        session_id=conversation_id,
        user_id=usage.user_id,
        tags=usage.tags,
        trace_metadata=usage.trace_metadata,
        request=line.request,
        response=line.response,
        error=line.error,
        paused=line.status == "paused",
    )


def write_model_call_line(
    call: ModelCall,
    *,
    conversation_id: str,
    trace_id: str,
    turn: int | None,
    history: StudioHistory | None,
    history_mode: Literal["split", "forced"] | None,
) -> None:
    """Write the line of one model call attempt. A turn's cost is the sum of its lines by
    `trace_id`.

    `cached_tokens` are part of `input_tokens`. `output_tokens` leaves out `thinking_tokens`.
    """
    usage = call.usage
    input_tokens = (usage.prompt_token_count or 0) + (usage.tool_use_prompt_token_count or 0)
    cached_tokens = usage.cached_content_token_count or 0
    output_tokens = usage.candidates_token_count or 0
    thinking_tokens = usage.thoughts_token_count or 0
    logger.info(
        "%s trace_id=%s turn=%s role=%s model=%s history=%s history_mode=%s "
        "input_tokens=%d cached_tokens=%d output_tokens=%d thinking_tokens=%d",
        MODEL_CALL_LOG_EVENT,
        trace_id,
        turn,
        call.role,
        call.model,
        history,
        history_mode,
        input_tokens,
        cached_tokens,
        output_tokens,
        thinking_tokens,
        extra={
            JSON_FIELDS: {
                "event": MODEL_CALL_LOG_EVENT,
                "trace_id": trace_id,
                "conversation_id": conversation_id,
                "turn": turn,
                "role": call.role,
                "model": call.model,
                "history": history,
                "history_mode": history_mode,
                "input_tokens": input_tokens,
                "cached_tokens": cached_tokens,
                "output_tokens": output_tokens,
                "thinking_tokens": thinking_tokens,
            }
        },
    )


def retry_delays() -> Iterator[float]:
    """An endless backoff, which each caller bounds by a deadline."""
    delay = _RETRY_FIRST_DELAY_S
    while True:
        yield delay
        delay = min(delay * 2, _RETRY_MAX_DELAY_S)
