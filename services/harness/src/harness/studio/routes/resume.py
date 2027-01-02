"""The `POST /api/studio/resume` route: carry on a running turn no segment holds and stream it."""

from __future__ import annotations

import json
from types import FunctionType
from typing import Annotated

from common.mcp.refusal import RetryMode
from common.service.caller import (
    set_supplied_turn,
)
from fastapi import Header
from fastapi.responses import JSONResponse, Response

from harness.pipeline.surface.context import (
    current_conversation_caller,
    current_turn_id,
    ledger_conversation_id,
)
from harness.settings import Settings
from harness.studio.auth import conversation_principal
from harness.studio.routes.approvals import taken_approval, turn_approvals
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
from harness.studio.runner import StudioRunner
from harness.turn.conversation.pending import PendingInterrupt
from harness.turn.conversation.state import ConversationState, tool_error_response
from harness.turn.conversation.store.standing import (
    ConversationStale,
    Standing,
    StopPending,
    TurnStanding,
    pause_entry,
    turn_standing,
)
from harness.turn.segment import SegmentBusy
from harness.turn.store import Cursor
from harness.wire.base import ErrorCode, ToolError
from harness.wire.requests import (
    STORED_INTERRUPT,
    InterruptDecision,
    InterruptResponse,
    ResumeRequest,
)


def _resume_refusal(standing: TurnStanding, turn_index: int) -> JSONResponse | None:
    """The 409 `edit_conflict` a `/resume` of turn `turn_index`, the
    conversation's latest turn, answers for `standing`, or `None` when the
    resume claims the turn: a closed turn is no open turn to carry on, and a
    turn paused on a question awaits its answer on `/interrupt`. A `CARRY`
    the route carries on before its claim; after the claim it means another
    client's answer landed in between, and the client reads the state again.
    A `HELD` turn goes on to the claim, which answers the 409
    `transient_unavailable` every claim conflict answers."""
    match standing.standing:
        case Standing.CLOSED:
            return _not_open_turn_response(turn_index)
        case Standing.AWAITING_ANSWER | Standing.CARRY:
            return _resume_conflict(
                f"turn {turn_index} is paused on a question, which an answer carries on"
            )
        case Standing.HELD | Standing.RESUMABLE | Standing.REPLAY:
            return None


def _cursor_standing(
    cursor: Cursor | None, state: ConversationState, *, lease_live: bool
) -> TurnStanding:
    """Where `state`'s latest turn stands (`turn_standing`) by `cursor`, the
    conversation's open turn (`TurnStore.open_cursor`), `None` once every
    turn closed. An open cursor of another turn says nothing of the latest
    one's, and a closed cursor of the latest turn stands as `None` does:
    `StudioStore.load`, which ran first, recorded a turn whose cursor closed
    under an open record when no lease was live, and a live lease holds the
    turn whatever its cursor says."""
    current = cursor if cursor is not None and cursor.turn_index == state.turn_index else None
    return turn_standing(
        cursor_status=current.status if current is not None else None,
        pause_id=(
            current.pause.interrupt_id
            if current is not None and current.pause is not None
            else None
        ),
        lease_live=lease_live,
        state=state,
    )


def _carried_answer(response: Response, turn_index: int) -> Response:
    """What `/resume` answers for the `/interrupt` retry it delegated a
    carried answer to (`Standing.CARRY`): the stream, or a busy 409
    `transient_unavailable`, as the retry answered, and the 409
    `edit_conflict` `/resume` answers for any other refusal, a 404 for an
    answer no longer pending, a 422, or a stale plan revision, since the
    turn moved between the resume's read and the retry."""
    if response.status_code == 409:
        refused = json.loads(bytes(response.body))
        if refused.get("error") != ErrorCode.EDIT_CONFLICT.value:
            return response
    elif response.status_code not in (404, 422):
        return response
    return _resume_conflict(f"turn {turn_index} moved before its answer was carried on")


def _not_open_turn_response(turn_index: int) -> JSONResponse:
    """The 409 `edit_conflict` for a `/resume` of a turn that is not open."""
    return _resume_conflict(f"turn {turn_index} is not the conversation's open turn")


def _resume_conflict(detail: str) -> JSONResponse:
    """A `/resume` refused for the turn it names: 409 `edit_conflict`."""
    return tool_error_response(
        ToolError(
            error=ErrorCode.EDIT_CONFLICT,
            retry=RetryMode.REFRESH_THEN_RETRY,
            detail=detail,
            pointer="/turn_index",
            fix="read the conversation's state and follow what it shows",
        ),
        status_code=409,
    )


def _answer_again(
    conversation_id: str, interrupt_id: str, pending: PendingInterrupt
) -> InterruptResponse:
    """The `interrupt.response` that recorded `pending`'s answer, rebuilt
    from what `/interrupt` stored (`PendingInterrupt.answer`), so a retry
    of it carries the turn on as the client's own retry would. A switch
    names the revision of the plan it switched on, the entry's own."""
    answer = pending.answer or {}
    switch = answer.get("switch") or {}
    # A stored answer is carried whole, whatever its length (`STORED_INTERRUPT`).
    return InterruptResponse.model_validate(
        {
            "kind": "interrupt.response",
            "schema_version": 1,
            "conversation_id": conversation_id,
            "interrupt_id": interrupt_id,
            "decision": answer.get("decision"),
            **({"payload": answer["payload"]} if answer.get("payload") is not None else {}),
            **({"answers": answer["answers"]} if "answers" in answer else {}),
            **({**switch, "plan_revision": pending.plan_revision} if switch else {}),
        },
        context={STORED_INTERRUPT: True},
    )


def build_resume(
    studio: StudioRunner, *, settings: Settings, interrupt: FunctionType
) -> FunctionType:
    """The `POST /api/studio/resume` handler, bound to `studio`, `settings` and `interrupt`."""

    async def resume(  # noqa: PLR0911 -- one distinct refusal per claim guard the route enforces
        body: ResumeRequest,
        authorization: str | None = Header(default=None),
        x_dfo_account: str | None = Header(default=None),
        x_dfo_caller: str | None = Header(default=None),
        x_dfo_visitor_token: Annotated[list[str] | None, Header()] = None,
        x_dfo_studio_address: Annotated[list[str] | None, Header()] = None,
    ) -> Response:
        """Carry on turn `turn_index` from its cursor, on a new stream, when
        it is the conversation's open turn, running, and no segment holds
        it: a turn whose client left while it ran, whose owner then
        cancelled the drive and cleared the lease
        (`harness.studio_stream`). This is the path an `/interrupt` retry
        takes when it finds the turn running, with no answer: the segment
        runs the node at the cursor from its start, and a node that owes an
        accepted answer to its `resume` reads it from the turn
        (`harness.turn.loop.run_segment`). An answer to an approved plan
        whose approval the turn has not yet taken sends `plan.approved`
        once, as that retry does.

        The route acts on the turn's standing (`turn_standing`), the one
        the state read reports, derived before the claim and again from the
        cursor read after it, since a segment whose lease lapsed can move
        the turn until the claim commits. A turn that is not the latest, a
        closed turn, or a turn paused on a question answers 409
        `edit_conflict` (`_resume_refusal`). A live lease answers the 409 `transient_unavailable` every
        claim conflict answers, with the lease's remaining time, and a Stop
        live for the turn closes it first and answers `edit_conflict`.

        A pending entry the departed client's segment left resuming is
        marked resuming under this segment and saved before the stream, as
        `_replay_pause` marks one, so the stream's closing write drops it on
        every ending but another client that leaves, which keeps it for the
        next resume."""
        principal = await conversation_principal(
            studio.store, authorization, body.conversation_id, settings=settings
        )
        name_visitor(x_dfo_visitor_token, x_dfo_studio_address, settings=settings)
        account, visitor = studio_identity(
            account=x_dfo_account, caller=x_dfo_caller, settings=settings
        )
        end_caller = studio_caller(caller=x_dfo_caller, settings=settings)
        conversation_id = body.conversation_id
        hold = await acquire_or_conflict(studio.store, principal, conversation_id)
        if isinstance(hold, JSONResponse):
            return hold
        # As in `/interrupt`: the working copy of the claim, whose trace
        # records how the request let go of it, the segment the claim save
        # claims, and that segment while the save runs (`saving`).
        claiming: ConversationState | None = None
        segment_id: str | None = None
        saving: str | None = None
        # The answer a client left before the turn took it, carried on as a
        # retry of it once this request let go of the conversation.
        carry: InterruptResponse | None = None
        try:
            name_callers(principal, conversation_id, end_caller)
            conversation = await studio.store.load(
                principal, conversation_id, end_caller=end_caller
            )
            if conversation is None:
                hold.release()
                return unknown_conversation_response(conversation_id)
            if await studio.store.stop_live(principal, conversation_id):
                # A Stop live for the turn closes it, which leaves no turn to
                # carry on.
                return await answer_after_stop(
                    studio,
                    principal,
                    conversation_id,
                    hold,
                    _not_open_turn_response(body.turn_index),
                )
            cursor = await studio.turns.open_cursor(principal, conversation_id)
            standing = _cursor_standing(
                cursor,
                conversation,
                lease_live=studio.store.lease_live(principal, conversation_id),
            )
            if body.turn_index == conversation.turn_index and standing.standing is Standing.CARRY:
                # A client left after its answer was recorded and before the
                # turn took it: carry the turn on as a retry of that answer
                # does, which claims the conversation itself.
                assert cursor is not None and cursor.pause is not None
                found = pause_entry(conversation.pending, cursor.pause.interrupt_id)
                assert found is not None
                carry = _answer_again(conversation_id, *found)
                hold.release()
            else:
                refusal = (
                    _resume_refusal(standing, body.turn_index)
                    if body.turn_index == conversation.turn_index
                    else _not_open_turn_response(body.turn_index)
                )
                if refusal is not None:
                    hold.release()
                    return refusal
                work = studio.store.draft(principal, conversation_id)
                try:
                    segment_id = studio.store.claim_segment(principal, conversation_id, work)
                except SegmentBusy as exc:
                    return await unclaimed(
                        studio.store,
                        principal,
                        conversation_id,
                        hold,
                        streaming_conflict_response(
                            "another request is streaming on this conversation",
                            retry_after_seconds=exc.retry_after_seconds,
                        ),
                    )
                claiming = work
                # The resumed turn keeps who asked it, and names its own id, as
                # an `/interrupt` resume does.
                current_turn_id.set(work.trace_id)
                set_supplied_turn(work.trace_id)
                surface = cursor.state.get("surface") if cursor is not None else None
                work.take_identity(
                    account=account,
                    visitor=visitor,
                    caller=current_conversation_caller(),
                    surface=surface if isinstance(surface, str) else None,
                )
                saving = segment_id
                try:
                    await studio.store.save(principal, conversation_id, work)
                except StopPending:
                    saving = None
                    return await answer_after_stop(
                        studio,
                        principal,
                        conversation_id,
                        hold,
                        _not_open_turn_response(body.turn_index),
                        turn=claiming,
                    )
                except ConversationStale:
                    saving = None
                    return await unclaimed(
                        studio.store,
                        principal,
                        conversation_id,
                        hold,
                        streaming_conflict_response(
                            "another request is streaming on this conversation"
                        ),
                        turn=claiming,
                    )
                saving = None
        except BaseException as exc:
            await release_claim_save(
                studio.store,
                principal,
                conversation_id,
                hold,
                segment_id,
                cause=exc,
                turn=claiming,
                saving=saving,
            )
            raise

        if carry is not None:
            # The retry claims the conversation itself, outside this
            # request's cleanup, which holds no claim of its own here.
            return _carried_answer(
                await interrupt(
                    carry,
                    authorization=authorization,
                    x_dfo_account=x_dfo_account,
                    x_dfo_caller=x_dfo_caller,
                    x_dfo_visitor_token=x_dfo_visitor_token,
                    x_dfo_studio_address=x_dfo_studio_address,
                ),
                body.turn_index,
            )
        assert segment_id is not None
        try:
            claimed = await studio.turns.open_cursor(principal, conversation_id)
            live = studio.store.current(principal, conversation_id)
            assert live is not None
            # The claim is this request's own lease, so it holds nothing
            # against the resume.
            standing = _cursor_standing(claimed, live, lease_live=False)
            refusal = (
                _resume_refusal(standing, body.turn_index)
                if body.turn_index == live.turn_index
                else _not_open_turn_response(body.turn_index)
            )
            if refusal is not None:
                await release_claim(
                    studio.store, principal, conversation_id, hold, segment_id, turn=claiming
                )
                return refusal
            assert claimed is not None
            work = studio.store.draft(principal, conversation_id)
            left = [p for p in work.pending.values() if p.resuming_segment is not None]
            for pending in left:
                pending.resuming_segment = segment_id
            if standing.standing is Standing.REPLAY:
                # No entry holds the pause the cursor stands on: send it
                # again with no node run, and its stream's closing write
                # stores the entry the next answer answers.
                assert claimed.pause is not None
                return await _replay_pause(
                    studio,
                    principal=principal,
                    conversation_id=conversation_id,
                    interrupt_id=claimed.pause.interrupt_id,
                    work=work,
                    cursor=claimed,
                    segment_id=segment_id,
                    hold=hold,
                    hold_removals=body.hold_removals,
                    settings=settings,
                    turn=claiming,
                    stale=_resume_conflict("the conversation changed before this resume was saved"),
                )
            if left:
                try:
                    await studio.store.save(principal, conversation_id, work)
                except ConversationStale:
                    await release_claim(
                        studio.store, principal, conversation_id, hold, segment_id, turn=claiming
                    )
                    return _resume_conflict("the conversation changed before this resume was saved")
            else:
                studio.store.drop_draft(principal, conversation_id)
            conversation = studio.store.current(principal, conversation_id)
            assert conversation is not None
            answered = next(
                (p for p in conversation.pending.values() if p.resuming_segment == segment_id),
                None,
            )
            set_turn_sinks(studio.store, principal, conversation_id, conversation)
            if answered is not None and studio.surface_recorder is not None:
                studio.surface_recorder.set_step_labels(
                    ledger_conversation_id(principal, conversation_id),
                    answered.step_labels,
                    answered.card_steps,
                )
            set_turn_context(principal, conversation_id, conversation, settings)
            approving = (
                answered.card
                if answered is not None
                and answered.answer is not None
                and answered.answer.get("decision") == InterruptDecision.APPROVE.value
                else None
            )
            # An approval the turn took before its client left goes out
            # first, with every other the turn recorded, since the page may
            # have read none of them.
            taken = taken_approval(conversation, claimed, approving)
            # The segment's owner takes the lease and the lock hold from here on.
            return run_segment(
                studio,
                principal=principal,
                conversation_id=conversation_id,
                conversation=conversation,
                cursor=claimed,
                segment_id=segment_id,
                hold=hold,
                hold_removals=body.hold_removals,
                approving=None if taken is not None else approving,
                restored=turn_approvals(conversation, taken),
            )
        except BaseException as exc:
            await release_claim(
                studio.store,
                principal,
                conversation_id,
                hold,
                segment_id,
                cause=exc,
                turn=claiming,
            )
            raise

    return resume
