"""Running a segment of a turn: its context, its sinks, and the replay of a pause no client read."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from common.mcp.refusal import RetryMode
from fastapi.responses import JSONResponse, Response

from harness.agents.models.surface import resolved_fallback_model
from harness.pipeline.surface.context import (
    ModelCall,
    TurnHistory,
    current_conversation_id,
    current_conversation_key,
    current_earlier_words,
    current_history,
    current_model_usage,
    current_user_message,
    ledger_conversation_id,
)
from harness.pipeline.surface.tool_surface import SpecUse, current_spec_uses
from harness.plan.state.plan_slots import current_earlier_blocks, current_recorded_identity
from harness.settings import Settings
from harness.studio.clients.early_load import EarlyLoads, current_early_loads
from harness.studio.routes.claim import release_claim
from harness.studio.runner import SegmentWork, StudioRunner
from harness.studio.stream.relay import StudioStream
from harness.studio.stream.stream import LockHold, open_stream
from harness.turn.budget import start_turn_budget
from harness.turn.conversation.state import ConversationState, tool_error_response
from harness.turn.conversation.store.standing import ConversationStale
from harness.turn.conversation.store.store import StudioStore
from harness.turn.conversation.store.turn_lines import write_model_call_line
from harness.turn.loop import Answer
from harness.turn.store import Cursor
from harness.wire.base import ErrorCode, ToolError
from harness.wire.frames import PlanApproved, PlanProposed


def set_turn_sinks(
    store: StudioStore, principal: str, conversation_id: str, conversation: ConversationState
) -> None:
    """Point the spec-use and model-usage sinks at the current turn. Every request that runs part of
    a turn must call it before anything runs.
    """
    trace_id = conversation.trace_id
    current_spec_uses.set(_spec_use_sink(store, principal, conversation_id, trace_id))
    usage = conversation.turn.usage
    turn, history, history_mode = usage.turn, usage.history, usage.history_mode

    def note(call: ModelCall) -> None:
        write_model_call_line(
            call,
            conversation_id=conversation_id,
            trace_id=trace_id,
            turn=turn,
            history=history,
            history_mode=history_mode,
        )

    current_model_usage.set(note)


def _spec_use_sink(
    store: StudioStore, principal: str, conversation_id: str, trace_id: str
) -> Callable[[SpecUse, str], None]:
    """Where the turn `trace_id` hears each spec it used. It writes to the conversation live in the
    store when the use is heard, so a reloaded state still gets it. A use heard once that
    conversation has another turn, or once the turn is recorded, is dropped, since the record was
    built without it.
    """

    def note(use: SpecUse, spec_id: str) -> None:
        conversation = store.current(principal, conversation_id)
        if (
            conversation is not None
            and conversation.trace_id == trace_id
            and not conversation.turn.recorded
        ):
            conversation.note_spec_use(use, spec_id)

    return note


def set_turn_context(
    principal: str, conversation_id: str, conversation: ConversationState, settings: Settings
) -> None:
    """Make the turn's context current for the request task, whose every spawned task inherits it.
    Each request gets a fresh context, so nothing leaks across requests.

    The conversation is scoped by principal too, since two principals minting the same
    `conversation_id` must not share a canvas.
    """
    current_conversation_id.set(ledger_conversation_id(principal, conversation_id))
    current_conversation_key.set((principal, conversation_id))
    current_user_message.set(conversation.turn.user_words)
    current_earlier_words.set(tuple(conversation.earlier_user_words(len(conversation.turns))))
    current_earlier_blocks.set(conversation.earlier_blocks)
    current_recorded_identity.set(conversation.recorded_identity)
    current_history.set(
        TurnHistory(
            arm=conversation.turn.usage.history or "digest",
            mode=conversation.turn.usage.history_mode,
        )
    )
    start_turn_budget(settings, fallback_model=resolved_fallback_model(settings))
    current_early_loads.set(EarlyLoads())


def run_segment(
    studio: StudioRunner,
    *,
    principal: str,
    conversation_id: str,
    conversation: ConversationState,
    cursor: Cursor,
    segment_id: str,
    hold: LockHold,
    hold_removals: bool,
    answer: Answer | None = None,
    approving: PlanProposed | None = None,
    restored: Sequence[PlanApproved] = (),
) -> StudioStream:
    """Start the owner of the claimed segment `segment_id` and return its stream. The owner takes
    the lease and `hold` from here on.
    """
    return open_stream(
        SegmentWork(
            studio,
            principal=principal,
            conversation=conversation,
            cursor=cursor,
            segment_id=segment_id,
            answer=answer,
            approving=approving,
            restored=restored,
            hold_removals=hold_removals,
        ),
        owners=studio.owners,
        store=studio.store,
        conversation=conversation,
        principal=principal,
        conversation_id=conversation_id,
        segment_id=segment_id,
        hold=hold,
        settle=studio.early_mints.settle if studio.early_mints is not None else None,
    )


async def _replay_pause(
    studio: StudioRunner,
    *,
    principal: str,
    conversation_id: str,
    interrupt_id: str,
    work: ConversationState,
    cursor: Cursor,
    segment_id: str,
    hold: LockHold,
    settings: Settings,
    turn: ConversationState | None,
    hold_removals: bool,
    stale: JSONResponse | None = None,
) -> Response:
    """Stream the later pause the paused `cursor` has to a retry of the answer to `interrupt_id`,
    with no node run.

    The answered entry is marked resuming and saved first, so the stream's closing write drops it
    and stores the replayed pause's entry. A closing write that fails, or a client that leaves,
    keeps the entry for the same retry. A save that finds the conversation moved answers `stale`, or
    else an `/interrupt` answer's 409.
    """
    if (answered := work.pending.get(interrupt_id)) is not None:
        answered.resuming_segment = segment_id
    try:
        await studio.store.save(principal, conversation_id, work)
    except ConversationStale:
        await release_claim(studio.store, principal, conversation_id, hold, segment_id, turn=turn)
        if stale is not None:
            return stale
        return tool_error_response(
            ToolError(
                error=ErrorCode.EDIT_CONFLICT,
                retry=RetryMode.REFRESH_THEN_RETRY,
                detail="the conversation changed before this answer was saved",
                fix="reload the conversation and answer what it now shows",
            ),
            status_code=409,
        )
    conversation = studio.store.current(principal, conversation_id)
    assert conversation is not None
    set_turn_context(principal, conversation_id, conversation, settings)
    return open_stream(
        SegmentWork(
            studio,
            principal=principal,
            conversation=conversation,
            cursor=cursor,
            segment_id=segment_id,
            replay=True,
            hold_removals=hold_removals,
        ),
        owners=studio.owners,
        store=studio.store,
        conversation=conversation,
        principal=principal,
        conversation_id=conversation_id,
        segment_id=segment_id,
        hold=hold,
    )
