"""The `POST /api/studio/interrupt` route: answer a paused turn's open pause and stream the next segment."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from types import FunctionType
from typing import Annotated, Any

from common.mcp.refusal import RetryMode
from common.service.caller import (
    set_supplied_turn,
)
from fastapi import Header
from fastapi.responses import JSONResponse, Response
from sqlalchemy.ext.asyncio import AsyncConnection

from harness.pipeline.surface.context import (
    current_conversation_caller,
    current_turn_id,
    ledger_conversation_id,
)
from harness.settings import Settings
from harness.studio.answers import (
    APPROVAL_DECISION,
    answer_turn_lines,
    interrupt_refusal,
    resume_answer,
    switch_answer,
)
from harness.studio.auth import conversation_principal
from harness.studio.routes.approvals import approval_admission, taken_approval
from harness.studio.routes.claim import (
    acquire_or_conflict,
    answer_after_stop,
    name_callers,
    name_visitor,
    release_claim,
    release_claim_save,
    streaming_conflict_response,
    studio_caller,
    studio_identity,
    unclaimed,
)
from harness.studio.routes.reads import unknown_conversation_response
from harness.studio.routes.segment import (
    _replay_pause,
    run_segment,
    set_turn_context,
    set_turn_sinks,
)
from harness.studio.runner import RejectWork, StudioRunner
from harness.studio.stream.stream import open_stream
from harness.studio.translate.details import held_labels
from harness.turn.conversation.approval import ApprovalRecord
from harness.turn.conversation.state import ConversationState, tool_error_response
from harness.turn.conversation.store.standing import ConversationStale, StopPending
from harness.turn.loop import Answer, reject
from harness.turn.segment import SegmentBusy
from harness.turn.store import Cursor, TurnStatus, TurnStore
from harness.wire.base import ErrorCode, ToolError
from harness.wire.requests import InterruptDecision, InterruptResponse, declared_features


def _no_pending_interrupt_response(interrupt_id: str) -> JSONResponse:
    return tool_error_response(
        ToolError(
            error=ErrorCode.NOT_FOUND,
            retry=RetryMode.DO_NOT_RETRY,
            detail=f"no pending interrupt {interrupt_id!r} on this conversation",
        ),
        status_code=404,
    )


def _same_open_pause(before: Cursor | None, after: Cursor | None) -> bool:
    """A running turn may have moved on to a later node since the claim."""
    if before is None or after is None:
        return before is after
    return after.status is before.status and after.pause == before.pause


async def _replays_later_pause(
    turns: TurnStore,
    cursor: Cursor | None,
    interrupt_id: str,
    requested_answer: dict[str, Any],
) -> bool:
    """Whether an answer to `interrupt_id` is a retry of the one that resumed the turn, which then
    paused on a later question. The stored answer decides it, since storing the later pause drops
    the answered entry.
    """
    if (
        cursor is None
        or cursor.status is not TurnStatus.PAUSED
        or cursor.pause is None
        or cursor.pause.interrupt_id == interrupt_id
    ):
        return False
    accepted = await turns.answered(cursor, interrupt_id=interrupt_id)
    return (
        accepted is not None
        and accepted.round < cursor.pause.round
        and accepted.request == requested_answer
    )


def build_interrupt(studio: StudioRunner, *, settings: Settings) -> FunctionType:
    async def interrupt(  # noqa: PLR0911 -- one distinct refusal per claim guard the route enforces
        body: InterruptResponse,
        authorization: str | None = Header(default=None),
        x_dfo_account: str | None = Header(default=None),
        x_dfo_caller: str | None = Header(default=None),
        x_dfo_visitor_token: Annotated[list[str] | None, Header()] = None,
        x_dfo_studio_address: Annotated[list[str] | None, Header()] = None,
    ) -> Response:
        principal = await conversation_principal(
            studio.store, authorization, body.conversation_id, settings=settings
        )
        name_visitor(x_dfo_visitor_token, x_dfo_studio_address, settings=settings)
        account, visitor = studio_identity(
            account=x_dfo_account, caller=x_dfo_caller, settings=settings
        )
        end_caller = studio_caller(caller=x_dfo_caller, settings=settings)
        hold = await acquire_or_conflict(studio.store, principal, body.conversation_id)
        if isinstance(hold, JSONResponse):
            return hold
        # For `release_claim`, should the request let go before its stream starts. `saving` names
        # the segment while its save runs, since a save that raised may have committed it.
        claiming: ConversationState | None = None
        segment_id: str | None = None
        saving: str | None = None
        try:
            name_callers(principal, body.conversation_id, end_caller)
            conversation = await studio.store.load(
                principal, body.conversation_id, end_caller=end_caller
            )
            if conversation is None:
                hold.release()
                return unknown_conversation_response(body.conversation_id)
            if await studio.store.stop_live(principal, body.conversation_id):
                # A Stop live for the turn ends it first, which leaves no pause to answer.
                return await answer_after_stop(
                    studio,
                    principal,
                    body.conversation_id,
                    hold,
                    _no_pending_interrupt_response(body.interrupt_id),
                )
            requested_answer: dict[str, Any] = {
                "decision": body.decision.value,
                "payload": body.payload,
            }
            if body.answers is not None:
                # The whole answer, so a retry with other answers is told apart.
                requested_answer["answers"] = {
                    question_id: answer.model_dump(mode="json")
                    for question_id, answer in body.answers.items()
                }
            if body.decision is InterruptDecision.SWITCH:
                requested_answer["switch"] = switch_answer(body)
            # A retry carries the turn on from its cursor, or replays a later pause. Anything else
            # is refused before the save records an approval of it.
            cursor = await studio.turns.open_cursor(principal, body.conversation_id)
            replaying = await _replays_later_pause(
                studio.turns, cursor, body.interrupt_id, requested_answer
            )
            if not replaying:
                refusal = interrupt_refusal(conversation.pending, body)
                if refusal is not None:
                    hold.release()
                    return refusal
            # A working copy, so a request that claims nothing leaves the live state as loaded.
            work = studio.store.draft(principal, body.conversation_id)
            # Only a replay can find the entry gone.
            pending = work.pending.get(body.interrupt_id)
            resuming = pending is not None and pending.resuming_segment is not None
            paused_here = (
                pending is not None
                and cursor is not None
                and cursor.status is TurnStatus.PAUSED
                and cursor.pause is not None
                and cursor.pause.interrupt_id == pending.adk_id
            )
            retried = resuming and (
                body.decision is InterruptDecision.REJECT
                or (cursor is not None and cursor.status is TurnStatus.RUNNING)
            )
            answerable = paused_here or retried or replaying
            if not (answerable or resuming):
                return await unclaimed(
                    studio.store,
                    principal,
                    body.conversation_id,
                    hold,
                    _no_pending_interrupt_response(body.interrupt_id),
                )
            # `SegmentBusy`: a segment is still live, so this request cannot resume, whatever it
            # answers with.
            try:
                segment_id = studio.store.claim_segment(principal, body.conversation_id, work)
            except SegmentBusy as exc:
                return await unclaimed(
                    studio.store,
                    principal,
                    body.conversation_id,
                    hold,
                    streaming_conflict_response(
                        "another request is streaming on this conversation",
                        retry_after_seconds=exc.retry_after_seconds,
                    ),
                )
            if not answerable:
                # Only once no segment resuming the answer is live. Until then a retry is answered
                # 409 above.
                return await unclaimed(
                    studio.store,
                    principal,
                    body.conversation_id,
                    hold,
                    _no_pending_interrupt_response(body.interrupt_id),
                )
            if pending is not None and resuming and pending.answer != requested_answer:
                # The earlier resume's segment is dead, and this answer does not match what resumed
                # the turn, so it is refused for good.
                return await unclaimed(
                    studio.store,
                    principal,
                    body.conversation_id,
                    hold,
                    tool_error_response(
                        ToolError(
                            error=ErrorCode.EDIT_CONFLICT,
                            retry=RetryMode.REFRESH_THEN_RETRY,
                            detail=(
                                f"interrupt {body.interrupt_id!r} already resumed with a "
                                "different decision"
                            ),
                            fix="reload the conversation and follow its recorded outcome",
                        ),
                        status_code=409,
                    ),
                )
            claiming = work
            # A turn that recorded no one takes this request's identity. The resume names the paused
            # turn's id, as the dfo-apis calls do.
            current_turn_id.set(work.trace_id)
            set_supplied_turn(work.trace_id)
            surface = cursor.state.get("surface") if cursor is not None else None
            work.take_identity(
                account=account,
                visitor=visitor,
                caller=current_conversation_caller(),
                surface=surface if isinstance(surface, str) else None,
            )
            # Claimed before the answer is recorded, so a double answer across two instances loses
            # here instead of each resuming a segment.
            saving = segment_id
            try:
                await studio.store.save(principal, body.conversation_id, work)
            except StopPending:
                # Raised before the save's COMMIT. A Stop that landed since the check ends the turn
                # first.
                saving = None
                return await answer_after_stop(
                    studio,
                    principal,
                    body.conversation_id,
                    hold,
                    _no_pending_interrupt_response(body.interrupt_id),
                    turn=claiming,
                )
            except ConversationStale:
                saving = None
                return await unclaimed(
                    studio.store,
                    principal,
                    body.conversation_id,
                    hold,
                    streaming_conflict_response("another request already answered this interrupt"),
                    turn=claiming,
                )
            saving = None
        except BaseException as exc:
            await release_claim_save(
                studio.store,
                principal,
                body.conversation_id,
                hold,
                segment_id,
                cause=exc,
                turn=claiming,
                saving=saving,
            )
            raise

        # Every failure from here to the stream's start drops only the lease. Once the answer is
        # saved, a retry of it claims at once and resumes.
        try:
            # A segment whose lease lapsed can write the turn until the claim commits, so the answer
            # runs on the cursor read after it, and is refused when the pause is not the same.
            claimed = await studio.turns.open_cursor(principal, body.conversation_id)
            if not _same_open_pause(cursor, claimed):
                await release_claim(
                    studio.store, principal, body.conversation_id, hold, segment_id, turn=claiming
                )
                return tool_error_response(
                    ToolError(
                        error=ErrorCode.EDIT_CONFLICT,
                        retry=RetryMode.REFRESH_THEN_RETRY,
                        detail="the turn moved while this answer was claimed",
                        fix="reload the conversation and answer what it now shows",
                    ),
                    status_code=409,
                )
            cursor = claimed
            work = studio.store.draft(principal, body.conversation_id)
            if replaying:
                assert cursor is not None
                return await _replay_pause(
                    studio,
                    principal=principal,
                    conversation_id=body.conversation_id,
                    interrupt_id=body.interrupt_id,
                    work=work,
                    cursor=cursor,
                    segment_id=segment_id,
                    hold=hold,
                    settings=settings,
                    hold_removals=body.hold_removals,
                    turn=claiming,
                )
            pending = work.pending[body.interrupt_id]
            # The pending question keeps the form it was sent in.
            if body.client_features is not None:
                work.client_features = declared_features(body.client_features)
            admission: Callable[[AsyncConnection, int], Awaitable[None]] | None = None
            # A switch revises the plan and approves nothing, so it leaves no approval record.
            if (
                not resuming
                and pending.kind == "plan"
                and body.decision is not InterruptDecision.SWITCH
            ):
                # On the first answer only, so a retry does not duplicate it. Before the entry is
                # marked resuming: if constructing the record raises, the interrupt can still be
                # answered fresh.
                assert pending.plan_revision is not None  # every plan interrupt carries one
                record = ApprovalRecord(
                    revision=pending.plan_revision,
                    approver=principal,
                    decision=APPROVAL_DECISION[body.decision],
                    at=datetime.now(UTC),
                    conversation_id=body.conversation_id,
                    interrupt_id=body.interrupt_id,
                    plan_version=pending.plan_version,
                    auth_enforced=settings.studio_api_token is not None,
                )
                work.approvals.append(record)
                if body.decision is InterruptDecision.APPROVE:
                    # The approval and its run commit together, so a client that leaves after this
                    # save has the plan carried on.
                    assert cursor is not None
                    admission = approval_admission(
                        studio,
                        cursor.state,
                        pending,
                        at=record.at,
                        principal=principal,
                        conversation_id=body.conversation_id,
                    )
            # The entry is kept, so a crash before the closing write leaves a retryable record.
            if not resuming:
                # Saved with the answer, so every resumed segment finds them stored.
                for line, user_words in answer_turn_lines(pending, body):
                    work.add_to_turn(line, user_words=user_words)
            pending.answer = requested_answer
            pending.resuming_segment = segment_id
            if body.decision is InterruptDecision.SWITCH and pending.card is not None:
                # The labels before the turn's first switch of each choice.
                work.turn.choice_baseline = {
                    **held_labels(pending.card),
                    **work.turn.choice_baseline,
                }
            try:
                await studio.store.save(principal, body.conversation_id, work, alongside=admission)
            except ConversationStale:
                # Only a takeover after the lease lapsed moves the conversation here, and nothing of
                # the answer was stored.
                await release_claim(
                    studio.store, principal, body.conversation_id, hold, segment_id, turn=claiming
                )
                return tool_error_response(
                    ToolError(
                        error=ErrorCode.EDIT_CONFLICT,
                        retry=RetryMode.REFRESH_THEN_RETRY,
                        detail="the conversation changed before this answer was saved",
                        fix="reload the conversation and answer what it now shows",
                    ),
                    status_code=409,
                )
            conversation = studio.store.current(principal, body.conversation_id)
            assert conversation is not None
            pending = conversation.pending[body.interrupt_id]
            # Set before anything below can run the graph or close the turn.
            set_turn_sinks(studio.store, principal, body.conversation_id, conversation)
            if studio.surface_recorder is not None:
                studio.surface_recorder.set_step_labels(
                    ledger_conversation_id(principal, body.conversation_id),
                    pending.step_labels,
                    pending.card_steps,
                )

            if body.decision is InterruptDecision.REJECT:
                # A retry after the close committed ends on the same two frames.
                if paused_here:
                    assert cursor is not None and cursor.pause is not None
                    await reject(
                        studio.turns,
                        cursor,
                        segment_id=segment_id,
                        answer=Answer(
                            interrupt_id=pending.adk_id,
                            round=cursor.pause.round,
                            value={"rejected": True},
                        ),
                    )
                # The segment's owner takes the lease and the lock hold from here on.
                return open_stream(
                    RejectWork(conversation),
                    owners=studio.owners,
                    store=studio.store,
                    conversation=conversation,
                    principal=principal,
                    conversation_id=body.conversation_id,
                    segment_id=segment_id,
                    hold=hold,
                )

            assert cursor is not None  # a paused or running turn, checked before the claim
            if pending.kind == "elicitation":
                if body.decision is InterruptDecision.SKIP:
                    answer: dict[str, Any] = {"skip": True}
                else:
                    given = body.answers
                    assert given is not None  # `_elicitation_refusal` admits no answer without them
                    answer = {
                        "answers": {
                            question.id: resume_answer(question, given[question.id])
                            for question in pending.questions
                        }
                    }
            elif body.decision is InterruptDecision.APPROVE:
                # The `approve` node approves nothing without the revision. The approval is dated by
                # its first answer, so a retry approves as of the same moment.
                answer = {"approved": pending.plan_revision}
                if pending.admitted_run is not None:
                    # The run the approval's save admitted, for `execute`.
                    answer["run_id"] = pending.admitted_run
                recorded = next(
                    (
                        r
                        for r in reversed(conversation.approvals)
                        if r.interrupt_id == body.interrupt_id
                    ),
                    None,
                )
                if recorded is not None:
                    answer["at"] = recorded.at.isoformat()
            elif body.decision is InterruptDecision.SWITCH:
                assert body.choice_id is not None and body.option_id is not None
                answer = {"approved": None, "switch": switch_answer(body)}
            else:  # amend: a stated non-approval routes the graph to the planner
                answer = {"approved": None, "amendment": body.payload}
            # As amended, so a search after the resume reads the refined ask and no switch's label.
            set_turn_context(principal, body.conversation_id, conversation, settings)
            # A retry can find the `approve` node already run, and then sends the approval first,
            # since the client that left may never have read it.
            approving = pending.card if body.decision is InterruptDecision.APPROVE else None
            taken = taken_approval(conversation, cursor, approving)
            return run_segment(
                studio,
                principal=principal,
                conversation_id=body.conversation_id,
                conversation=conversation,
                cursor=cursor,
                segment_id=segment_id,
                hold=hold,
                hold_removals=body.hold_removals,
                answer=(
                    Answer(
                        interrupt_id=pending.adk_id,
                        round=cursor.pause.round,
                        value=answer,
                        request=requested_answer,
                    )
                    if paused_here and cursor.pause is not None
                    else None
                ),
                approving=None if taken is not None else approving,
                restored=() if taken is None else (taken,),
            )
        except BaseException as exc:
            await release_claim(
                studio.store,
                principal,
                body.conversation_id,
                hold,
                segment_id,
                cause=exc,
                turn=claiming,
            )
            raise

    return interrupt
