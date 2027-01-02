"""Studio stream-fatal frames: the failure details and the error frame a stream ends on."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.mcp.refusal import RetryMode

from harness.cards.plan_card.sentences import failure_sentence
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.pipeline.surface.tool_surface import transient
from harness.turn.conversation.state import ConversationState
from harness.turn.fatal_codes import stated_refusal, wire_error
from harness.wire.base import ErrorCode, ToolError
from harness.wire.frames import Done, ErrorFrame, MessageComplete, Suggestions


def failure_detail(failure: Mapping[str, Any]) -> str:
    """The sentence a user reads for a refusal. Its `message` is written for the model, so it stays
    out.
    """
    fix = failure.get("fix")
    return failure_sentence(
        failure.get("code"), failure.get("retry_mode"), fix if isinstance(fix, Mapping) else None
    )


def _timeout_refusal(conversation: ConversationState, *, tool: str, key: str) -> dict[str, Any]:
    """A refusal for an MCP call that hit its timeout. `key` is the tool and its arguments. Only a
    repeat of the exact same call means the wait bought nothing, and the delay is then not
    advised again. Another call to the same tool timing out means the service is slow.

    A `write_component` timeout is never advised a retry: the platform may have stored the
    component, and a repeat can store a second draft.
    """
    repeat = key in conversation.timed_out_calls
    conversation.timed_out_calls.add(key)
    if tool == "write_component":
        return harness_refusal(
            code=HarnessCode.WRITE_UNCONFIRMED,
            message="write_component timed out after it was sent, so the component may exist",
        )
    return {
        "code": ErrorCode.TRANSIENT_UNAVAILABLE.value,
        "retry_mode": (RetryMode.DO_NOT_RETRY if repeat else RetryMode.RETRY_AFTER_DELAY).value,
        "fix": None,
        "message": f"{tool} timed out again; the earlier wait did not help"
        if repeat
        else f"{tool} timed out",
    }


# For a fault a retry may outlast.
STREAM_RETRY_AFTER_S = 30


def stream_fatal(conversation: ConversationState, exc: Exception) -> ErrorFrame:
    timeout_tool = getattr(exc, "timeout_tool", None)
    return _fatal_frame(
        conversation,
        refusal=getattr(exc, "refusal", None),
        timeout_tool=timeout_tool,
        timeout_key=getattr(exc, "timeout_key", None) or timeout_tool,
        transient=transient(exc),
    )


def closed_on_reply(
    conversation: ConversationState,
    text: str,
    *,
    suggestions: bool,
    say: bool = True,
    user_display: str | None = None,
    held_line: str | None = None,
) -> list[MessageComplete | Suggestions | Done]:
    """Record the turn closed on `text` and return the frames that close its stream, for a turn that
    runs no agent.

    With `say` false no `message.complete` is sent, and a state read gives the reply as empty.
    `user_display` is the user's message as a state read shows it. `held_line` is recorded under a
    separate key, so a later turn's model reads `text` alone as the reply.
    """
    conversation.turn.final_text = text
    conversation.close_turn(
        final_text=text, held_line=held_line, reply_shown=say, user_display=user_display
    )
    frames: list[MessageComplete | Suggestions | Done] = []
    if say:
        shown = f"{text}\n\n{held_line}" if held_line else text
        frames.append(
            MessageComplete(event="message.complete", seq=conversation.next_seq(), text=shown)
        )
    if suggestions:
        frames.append(Suggestions(event="suggestions", seq=conversation.next_seq(), items=[]))
    frames.append(
        Done(
            event="done",
            seq=conversation.next_seq(),
            trace_id=conversation.trace_id,
            composition=conversation.composition,
        )
    )
    return frames


def recorded_fatal(conversation: ConversationState, error: Mapping[str, Any]) -> ErrorFrame:
    """The frame `stream_fatal` gives the exception this recorded `error` came from."""
    timeout_tool = error.get("timeout_tool")
    return _fatal_frame(
        conversation,
        refusal=error.get("refusal"),
        timeout_tool=timeout_tool,
        timeout_key=error.get("timeout_key") or timeout_tool,
        transient=bool(error.get("transient")),
    )


def _fatal_frame(
    conversation: ConversationState,
    *,
    refusal: Mapping[str, Any] | None,
    timeout_tool: str | None,
    timeout_key: str | None,
    transient: bool,
) -> ErrorFrame:
    """A stream-fatal error frame, on whose code and detail the turn's record closes: it must have
    the error the user saw.

    A refusal keeps its code when the wire grammar has it. Any other code follows the refusal's
    `retry_mode`: `retry_after_delay` becomes `transient_unavailable` and anything else
    `capability_unavailable`, so a do-not-retry refusal never tells the user to retry. An error that
    states no refusal is `internal_error`, unless it is `transient`.

    The `detail` is the sentence for the refusal's code. Its `fix.detail` and `message` are written
    for a model or an operator and stay in the log.
    """
    if timeout_tool is not None:
        refusal = _timeout_refusal(conversation, tool=timeout_tool, key=timeout_key or timeout_tool)
    else:
        refusal = stated_refusal(refusal, transient=transient)
    error_code, retry = wire_error(refusal, timed_out=timeout_tool is not None)
    stated = refusal if refusal.get("code") else {**refusal, "code": HarnessCode.RAISED.value}
    detail = failure_detail({**stated, "retry_mode": retry.value})
    conversation.close_turn(
        final_text=conversation.turn.final_text or detail, error=error_code.value
    )
    return ErrorFrame(
        event="error",
        seq=conversation.next_seq(),
        error=ToolError(
            error=error_code,
            retry=retry,
            detail=detail,
            retry_after_seconds=STREAM_RETRY_AFTER_S
            if retry is RetryMode.RETRY_AFTER_DELAY
            else None,
        ),
    )
