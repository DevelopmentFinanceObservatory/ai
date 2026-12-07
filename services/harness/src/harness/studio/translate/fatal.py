"""Studio stream-fatal frames: the failure details and the error frame a stream ends on."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.mcp.refusal import RetryMode

from harness.cards.plan_card.sentences import failure_sentence
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.pipeline.surface.tool_surface import transient
from harness.studio.fatal_codes import stated_refusal, wire_error
from harness.turn.conversation.state import ConversationState
from harness.wire.base import ErrorCode, ToolError
from harness.wire.frames import Done, ErrorFrame, MessageComplete, Suggestions


def failure_detail(failure: Mapping[str, Any]) -> str:
    """The sentence a user reads for `failure`, a refusal or a tool's failed
    answer: the one `harness.cards.plan_card.sentences.failure_sentence` gives its `code`,
    `retry_mode` and `fix`. Its `message`, which is written for the model,
    stays out of the sentence."""
    fix = failure.get("fix")
    return failure_sentence(
        failure.get("code"), failure.get("retry_mode"), fix if isinstance(fix, Mapping) else None
    )


def _timeout_refusal(conversation: ConversationState, *, tool: str, key: str) -> dict[str, Any]:
    """A synthetic refusal, in the same `{code, retry_mode, fix}` shape a
    real one carries, for an MCP call that hit its pinned timeout
    (`harness.studio.clients.resolver._raise_call_tool_error` tags the
    exception with `timeout_tool`/`timeout_key`). `key` identifies the call itself -- tool plus its
    own arguments -- not just the tool: the first time THIS call times out in
    the conversation it is a genuine transient failure, worth the pinned
    wait, and so is a DIFFERENT call to the same tool timing out (that is
    evidence the service itself is slow). Only a repeat of the exact same
    call means the wait already bought nothing, so this says that instead
    of advising the same delay again.

    A `write_component` timeout is never advised a retry: the call was sent,
    so the platform may have stored the component, and repeating it can
    store a second draft."""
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


# How long a client waits before retrying a stream that ended on a fault a
# retry may outlast: a stream-fatal frame of mode `retry_after_delay`.
STREAM_RETRY_AFTER_S = 30


def stream_fatal(conversation: ConversationState, exc: Exception) -> ErrorFrame:
    """The stream-fatal error frame for `exc`, the error a turn ended on
    (`_fatal_frame`): the refusal it states, the MCP call whose pinned
    timeout it hit (`timeout_tool`/`timeout_key`, set by
    `harness.studio.clients.resolver._raise_call_tool_error`), and whether a later
    attempt may not meet it (`harness.pipeline.surface.tool_surface.transient`)."""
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
    """Record the turn closed on `text`, its reply, and return the frames
    that close its stream, numbered: `message.complete`, an empty
    `suggestions` when `suggestions`, and `done`. For a turn that runs no
    agent, such as an Edit Card or a declined plan. A reply that is not `say`
    is recorded and sent as no `message.complete`: the stream shows no text,
    and a state read gives the reply as empty. `user_display` is the line a
    state read shows as the user's message (`ConversationState.close_turn`).
    `held_line` (`harness.cards.records.text.held_back_line`) follows `text` in
    `message.complete` and is recorded under its own key, so a later turn's
    model reads `text` alone as the reply."""
    conversation.turn_final_text = text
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
    """The stream-fatal error frame for a turn that closed on the error its
    cursor records (`harness.turn.loop.failure`), the frame `stream_fatal`
    gives the exception it was recorded from."""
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
    """A stream-fatal error frame. A resolver refusal keeps its real code
    when the wire grammar knows it (e.g. `capability_unavailable` on an
    identity-reproduction failure); a timed-out MCP call (`timeout_tool`,
    `timeout_key`) becomes its own synthetic refusal so a repeat of the
    exact same call stops being told to wait, and reaches the wire as
    `transient_unavailable` whatever its own code.

    A code the wire grammar has no member for, e.g.
    `harness.pipeline.execution.outcomes.RefusalKind.SURFACE_CHANGED`, which
    fires when a plan step's tool differs from the one the plan was compiled
    against, honours the refusal's own `retry_mode` rather than defaulting
    to a transient one: `retry_after_delay` (or no `retry_mode` at all, for a
    `transient` error) becomes `transient_unavailable`, anything else
    becomes `capability_unavailable`, the closest true member, so a
    do-not-retry refusal is never told to the user as a reason to retry.

    An error that states no refusal reads as `internal_error`, not to be
    retried, unless it is `transient`, which reads as `raised` and
    `retry_after_delay`.

    The frame's `detail`, which Studio shows as the reply, is the sentence
    for the refusal's own code under the retry mode the frame states
    (`failure_detail`). The refusal's `fix.detail` and `message` are written
    for a model or an operator and stay in the log the caller writes, as the
    turn's trace id does. The conversation's record of the turn closes on
    the frame's code and detail, also when the turn's own close could not
    be written. The record holds the error the user saw, and whatever
    closes the turn later leaves it as it is.
    """
    if timeout_tool is not None:
        refusal = _timeout_refusal(conversation, tool=timeout_tool, key=timeout_key or timeout_tool)
    else:
        refusal = stated_refusal(refusal, transient=transient)
    error_code, retry = wire_error(refusal, timed_out=timeout_tool is not None)
    stated = refusal if refusal.get("code") else {**refusal, "code": HarnessCode.RAISED.value}
    detail = failure_detail({**stated, "retry_mode": retry.value})
    conversation.close_turn(
        final_text=conversation.turn_final_text or detail, error=error_code.value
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
