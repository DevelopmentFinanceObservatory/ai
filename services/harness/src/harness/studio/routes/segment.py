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
    """Point the sinks a turn's work reports to at the current turn of
    `conversation`, `(principal, conversation_id)`'s: the specs it used
    (`harness.pipeline.surface.tool_surface.current_spec_uses`) and its model calls
    (`harness.pipeline.surface.context.current_model_usage`). Every request that runs
    part of a turn sets them before anything runs. Each model call writes its
    own line (`harness.turn.conversation.store.turn_lines.write_model_call_line`) with the turn's
    trace id, number and history arm as the turn began, and reads no store."""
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
    """Where the turn `trace_id` of `(principal, conversation_id)` hears each
    spec it used (`harness.pipeline.surface.tool_surface.current_spec_uses`). It goes to the
    conversation the store holds live when the use is heard, so a state the
    store reloads meanwhile still gets it. A use heard once that conversation
    holds another turn, or once the turn is recorded
    (`TurnDraft.recorded`), is dropped, since the turn's record,
    which its log line and outcome are written from, was built without it."""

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
    """Make the turn's context current for the request: set in the request
    task's context (each request gets a fresh one, so nothing leaks across
    requests), the streamed generator and every task spawned under it
    inherit the values. The conversation routes the executor's
    presentation client, and with it the platform canvas session, scoped
    by PRINCIPAL as well as conversation, since two principals minting the
    same conversation_id must not share a canvas. The user's words are what
    a search sends. The budget bounds every model call the segment makes
    (`harness.turn.budget`). An `EarlyLoads` holds the segment's early loads
    (`harness.studio.clients.early_load`). The turn's history arm, fixed as it began, names
    every model span of the segment (`harness.pipeline.surface.context.current_history`)."""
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
    """Start the owner of the claimed segment `segment_id`, which runs the
    turn loop on `cursor` (`SegmentWork`), and return its stream
    (`open_stream`), settling `studio`'s early mints when it has them. The
    owner takes the lease and `hold` from here on."""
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
    """Stream the later pause the paused `cursor` holds to a retry of the
    answer to `interrupt_id` (`_replays_later_pause`), under the segment
    `segment_id` the retry claimed, with no node run. The answered entry,
    when the conversation still holds it, is marked resuming under
    `segment_id` and saved first, so the stream's closing write drops it
    and stores the replayed pause's entry, which the next answer answers. A
    closing write that fails, or a client that leaves, keeps the entry
    resuming, for the same retry to replay the pause again. A save that
    finds the conversation moved answers `stale`, the caller's 409, or else
    an `/interrupt` answer's."""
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
    # The segment's owner takes the lease and the lock hold from here on.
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
