"""Studio turn log lines: the `studio.turn` and `studio.model_call` lines and their retries."""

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

# The backoff between retries (`retry_delays`), doubling from the first
# delay to the last.
_RETRY_FIRST_DELAY_S = 0.25
_RETRY_MAX_DELAY_S = 4.0


# ---------------------------------------------------------------------------
# Turn lines
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _TurnLine:
    """One `TURN_LOG_EVENT` line and its outcome observation: a turn's close
    (`status` `closed`, a `turn` observation) or a pause of it for the user
    (`paused`, a `turn.pause` observation)."""

    status: Literal["closed", "paused"]
    trace_id: str
    usage: TurnUsage
    request: str
    response: str
    error: str | None = None


def _closed_line(record: Mapping[str, Any]) -> _TurnLine:
    """The line of the turn whose record is `record`
    (`ConversationState.close_turn`): its reply is the answer with the code's
    match notes and basis line after it, each part present
    (`harness.turn.conversation.state.recorded_reply`)."""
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
    """Write the line and `turn.pause` outcome of `state`'s open turn, paused
    for the user, with the text it streamed so far as its reply. The turn's
    pause write calls it once that write commits
    (`harness.turn.store.TurnStore.pause`), so a turn writes one paused line
    for each pause its cursor stores. The line names the stop and fallback of
    the request that paused (`harness.turn.budget.current_turn_budget`, read
    by `harness.turn.conversation.usage.TurnUsage.note_budget`). Never raises."""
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
    """The close lines a write of `delta` over `stored`, the flat keys the
    row held before it (this instance's baseline), commits: one for each
    turn record it adds. A turn record the row already held is no close, so
    a turn writes one closed line. A pause is no Studio write's: its line
    comes from the cursor's pause write (`write_pause_line`)."""
    return [
        _closed_line(delta[key])
        for key in sorted(
            (key for key in delta if key.startswith(TURN_ITEM_PREFIX) and key not in stored),
            key=lambda key: int(key.removeprefix(TURN_ITEM_PREFIX)),
        )
    ]


def write_turn_lines(conversation_id: str, lines: Sequence[_TurnLine]) -> bool:
    """Write each of `lines`: its `TURN_LOG_EVENT` log line, with the turn's
    identity, number, status, when it began, the deployed revision, its error
    code, the specs it fetched and drew, its history fields, and the budget
    stop and fallback model of the request that wrote it
    (`harness.turn.conversation.usage.TurnUsage`), as JSON fields
    (`common.service.logging.JSON_FIELDS`) and in the message, then its outcome
    observation, a `turn` for a close and a `turn.pause` for a pause
    (`common.telemetry.tracing.record_turn_outcome`). Then start their export
    without waiting for it (`start_telemetry_flush`), so a write outside any
    stream, whose last flush would carry them, still sends them. Returns
    whether there were lines. Never raises: a line that fails is logged and
    the rest are written."""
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
    """Write the `MODEL_CALL_LOG_EVENT` line of one model call attempt of
    the turn `trace_id`, number `turn` of `conversation_id`, run on the
    `history` arm chosen by `history_mode` (`harness.turn.conversation.usage.TurnUsage`):
    the agent the call served (`role`), its model, and the tokens Gemini
    reported. `input_tokens` are the prompt and tool-use tokens, of which
    `cached_tokens` were read from a cache, `output_tokens` the answer and
    tool-call tokens, and `thinking_tokens` the thought tokens, which
    `output_tokens` leaves out. The process that made the call writes it once,
    as JSON fields (`common.service.logging.JSON_FIELDS`) and in the message, so a
    turn's cost is the sum of its lines by `trace_id`."""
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
    """The backoff between attempts at a write that met a transient fault or
    lost to another writer. It starts at `_RETRY_FIRST_DELAY_S`, doubles up
    to `_RETRY_MAX_DELAY_S`, and has no end. A write fenced on the live
    segment waits these (`StudioStore._retrying`), as does `/cancel` between
    claims it loses (`harness.studio`). Each caller bounds the total by its
    own deadline."""
    delay = _RETRY_FIRST_DELAY_S
    while True:
        yield delay
        delay = min(delay * 2, _RETRY_MAX_DELAY_S)
