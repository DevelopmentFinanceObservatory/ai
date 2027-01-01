"""The `POST /api/studio/turn` route: open a turn, or apply an Edit Card or a change to a card, and stream it."""

from __future__ import annotations

import functools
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

from harness.cards.units.moves import ChangeMove, UnitMove
from harness.cards.units.place_options import places_offered
from harness.pipeline.surface.context import (
    current_conversation_caller,
    current_turn_id,
)
from harness.settings import Settings
from harness.studio.answers import (
    absent_card_response,
    canonical_request,
    card_move,
    change_request_line,
    turn_opening,
    turn_refusal_or_chip,
)
from harness.studio.auth import conversation_principal
from harness.studio.edit.change import change_events
from harness.studio.edit.swap import edit_events
from harness.studio.routes.claim import (
    acquire_or_conflict,
    answer_after_stop,
    close_stopped_turn,
    name_callers,
    name_visitor,
    release_claim,
    streaming_conflict_response,
    studio_caller,
    studio_identity,
    unclaimed,
)
from harness.studio.routes.reads import offering, unknown_conversation_response
from harness.studio.routes.segment import run_segment, set_turn_context, set_turn_sinks
from harness.studio.runner import EditWork, StudioRunner
from harness.studio.stream.stream import open_stream
from harness.turn import transcript as entries
from harness.turn.conversation.draft import TurnDraft
from harness.turn.conversation.state import ConversationState, tool_error_response
from harness.turn.conversation.store.standing import (
    ConversationExists,
    ConversationStale,
    StopPending,
    TurnMoved,
    stop_names_turn,
)
from harness.turn.conversation.store.store import SEQ_BLOCK
from harness.turn.conversation.store.writes import keep_turn_records, record_closed_turn
from harness.turn.conversation.usage import TurnUsage
from harness.turn.conversation.withdrawals import withdrawn_since
from harness.turn.loop import abandon_on, stop_turn_on
from harness.turn.segment import SegmentBusy, wire_id
from harness.turn.store import Cursor, open_turn_on
from harness.wire.base import ErrorCode, ToolError
from harness.wire.cards import ComponentRefIntent
from harness.wire.requests import TurnRequest, declared_features
from harness.wire.units import PlacesChange


def _turn_moved_response(*, after_turn: int | None, latest: int) -> JSONResponse:
    """For an `after_turn` that is not the latest: another page began a turn since this one read the
    state.
    """
    return tool_error_response(
        ToolError(
            error=ErrorCode.EDIT_CONFLICT,
            retry=RetryMode.REFRESH_THEN_RETRY,
            constraint_id="turn_moved",
            pointer="/after_turn",
            detail=f"the request follows turn {after_turn}, and the conversation's latest "
            f"turn is {latest}",
            fix="read the conversation's state and show the turns it holds",
        ),
        status_code=409,
    )


def _card_change_mark(move: UnitMove | ChangeMove | None) -> dict[str, Any] | None:
    match move:
        case UnitMove():
            return {"component_id": move.component_id, "kind": "unit"}
        case ChangeMove(change=PlacesChange() as change):
            return {"component_id": move.component_id, "kind": "places", "role": change.role}
        case ChangeMove():
            return {"component_id": move.component_id, "kind": "window"}
    return None


def _places_gated(studio: StudioRunner) -> bool:
    """A change of places is then refused as `/places` refuses it."""
    return not places_offered(studio.place_options)


def build_turn(studio: StudioRunner, *, settings: Settings) -> FunctionType:
    async def turn(  # noqa: PLR0911 -- one distinct refusal per claim guard the route enforces
        body: TurnRequest,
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
        # For `release_claim`, should the request let go before its stream starts.
        claimed: str | None = None
        # The lease id while the claim runs, since a claim that raised may have committed it.
        leasing: str | None = None
        begun: ConversationState | None = None
        try:
            name_callers(principal, body.conversation_id, end_caller)
            conversation = await studio.store.load(
                principal, body.conversation_id, end_caller=end_caller
            )
            if conversation is None:
                if body.component_ref is not None and body.authored is not None:
                    # An `authored` request opens a new session with a recap, so only the card is
                    # missing and the message is answered.
                    hold.release()
                    return absent_card_response()
                if (
                    body.component_ref is not None
                    or body.apply_choice is not None
                    or body.apply_unit is not None
                    or body.apply_change is not None
                ):
                    # The client refers to a card or chip this store never had.
                    hold.release()
                    return unknown_conversation_response(body.conversation_id)
                try:
                    conversation = await studio.store.create(principal, body.conversation_id)
                except ConversationExists:
                    # Another instance created this conversation since this request's load. The
                    # claim's compare-and-swap decides the race.
                    conversation = await studio.store.load(
                        principal, body.conversation_id, end_caller=end_caller
                    )
                    assert conversation is not None
            elif await studio.store.stop_live(principal, body.conversation_id):
                # A Stop live for the turn left open ends that turn before this one begins.
                refused = await close_stopped_turn(studio, principal, body.conversation_id)
                if refused is not None:
                    return await unclaimed(
                        studio.store, principal, body.conversation_id, hold, refused
                    )
                conversation = await studio.store.load(
                    principal, body.conversation_id, end_caller=end_caller
                )
                assert conversation is not None
            canonical = canonical_request(conversation, body)
            if isinstance(canonical, JSONResponse):
                hold.release()
                return canonical
            body = canonical
            # Checked again on the conversation reloaded under the claim below.
            checked = turn_refusal_or_chip(conversation, body)
            if isinstance(checked, JSONResponse):
                hold.release()
                return checked
            moved = await card_move(
                conversation, body, places=offering(studio), places_gated=_places_gated(studio)
            )
            if isinstance(moved, JSONResponse):
                hold.release()
                return moved
            chip_label = checked
            pick = body.apply_choice
            user_message = body.message if pick is None else f"count {chip_label}"
            if moved is not None:
                user_message = change_request_line(moved)
            # The graph's in-process dfo-apis calls run outside any MCP request, so they name the
            # conversation and turn through `set_supplied_caller` and
            # `set_supplied_turn`.
            usage = TurnUsage(
                caller=current_conversation_caller(),
                account=account,
                visitor=visitor,
                surface=body.surface.value,
                prompt_source=body.prompt_source.value if body.prompt_source else None,
            )
            # The lease is claimed alone, since a segment whose lease lapsed can write the turn left
            # open until this commits. That turn is read below, under this lease. A crash after the
            # claim leaves the turn index where it was.
            begun = ConversationState(
                conversation_id=body.conversation_id,
                trace_id=wire_id("tr"),
                turn=TurnDraft(user_message=user_message, usage=usage.copy()),
            )
            leasing = wire_id("seg")
            try:
                lease = await studio.store.claim_turn_lease(
                    principal, body.conversation_id, segment_id=leasing, after_turn=body.after_turn
                )
            except SegmentBusy as exc:
                # Each refusal is raised before the claim's COMMIT.
                leasing = None
                return await unclaimed(
                    studio.store,
                    principal,
                    body.conversation_id,
                    hold,
                    streaming_conflict_response(
                        "another request is streaming on this conversation",
                        retry_after_seconds=exc.retry_after_seconds,
                    ),
                    turn=begun,
                )
            except TurnMoved as exc:
                leasing = None
                return await unclaimed(
                    studio.store,
                    principal,
                    body.conversation_id,
                    hold,
                    _turn_moved_response(after_turn=body.after_turn, latest=exc.latest),
                    turn=begun,
                )
            except StopPending:
                # A kind of `ConversationStale`, so it is caught first.
                leasing = None
                return await answer_after_stop(
                    studio,
                    principal,
                    body.conversation_id,
                    hold,
                    streaming_conflict_response(
                        "the conversation's previous turn was stopped", retry_after_seconds=1
                    ),
                    turn=begun,
                )
            except ConversationStale:
                leasing = None
                return await unclaimed(
                    studio.store,
                    principal,
                    body.conversation_id,
                    hold,
                    streaming_conflict_response(
                        "another request is streaming on this conversation"
                    ),
                    turn=begun,
                )
            claimed = segment_id = lease.segment_id
            leasing = None
            # Read again under the lease, since an edit on another instance can change the canvas
            # without moving the version. Every change is made on a working copy, which the save
            # swaps into the live state once it commits.
            await studio.store.load(principal, body.conversation_id, end_caller=end_caller)
            work = studio.store.draft(principal, body.conversation_id)
            # A turn on another instance since the first load can make the chip stale, or drop the
            # card a follow-up names.
            checked = turn_refusal_or_chip(work, body)
            if isinstance(checked, JSONResponse):
                await release_claim(
                    studio.store, principal, body.conversation_id, hold, claimed, turn=begun
                )
                return checked
            moved = await card_move(
                work,
                body,
                places=offering(studio),
                listed=moved.listed if isinstance(moved, ChangeMove) else None,
                places_gated=_places_gated(studio),
            )
            if isinstance(moved, JSONResponse):
                await release_claim(
                    studio.store, principal, body.conversation_id, hold, claimed, turn=begun
                )
                return moved
            chip_label = checked
            user_message = body.message if pick is None else f"count {chip_label}"
            if moved is not None:
                user_message = change_request_line(moved)
            left_open = await studio.turns.open_cursor(principal, body.conversation_id)
            if left_open is not None:
                if not work.turn.recorded:
                    keep_turn_records(work, left_open.state)
            elif work.turn_index and not work.turn.recorded:
                closed = await studio.turns.turn_at(lease.conversation, work.turn_index)
                if closed is not None:
                    record_closed_turn(work, closed)
            # `None` when the turn left open was recorded already.
            left_record = (
                work.turn_index - 1 if left_open is not None and not work.turn.recorded else None
            )
            work.begin_turn(usage, trace_id=begun.trace_id, history=studio.history)
            begun = work
            current_turn_id.set(work.trace_id)
            set_supplied_turn(work.trace_id)
            set_turn_sinks(studio.store, principal, body.conversation_id, work)
            work.auto_add = body.auto_add
            if body.client_features is not None:
                work.client_features = declared_features(body.client_features)
            work.turn.user_message = user_message
            work.turn.card_change = _card_change_mark(moved)
            if moved is not None:
                # The change is the user's pick, not words Search should read.
                work.turn.user_words = ""
            elif pick is None:
                work.turn.user_words = body.message
            else:
                # Search would read the option's label as scope the user stated.
                work.turn.user_words = ""
                # The record's `spec_id` is the reading the `seed` node compiles, so the chip's
                # origin stays out.
                work.turn.applied_choice = pick.model_dump(include={"choice_id", "option_id"})
            editing = moved is not None or (
                body.component_ref is not None
                and body.component_ref.intent is ComponentRefIntent.EDIT
            )
            if not editing and work.turns and studio.is_withdrawn is not None:
                cited = await studio.store.cited_versions(principal, body.conversation_id)
                gone = await withdrawn_since(cited, studio.is_withdrawn, known=work.withdrawn)
                for key, uses in gone.items():
                    work.note_withdrawn(key, uses)
            opened: list[Cursor] = []

            async def begin_turn(conn: AsyncConnection, pk: int) -> None:
                # In the save's transaction, so a save that fails leaves the turn left open as it
                # stood, its pause still answerable. The new turn's opening is read after that
                # close, so its model reads that turn as closed.
                if left_open is not None:
                    if await stop_names_turn(conn, pk, left_open.turn_index):
                        await stop_turn_on(
                            conn,
                            left_open,
                            segment_id=segment_id,
                            now=datetime.fromtimestamp(studio.store.now(), UTC),
                        )
                        if left_record is not None:
                            work.turns[left_record]["error"] = ErrorCode.CANCELLED.value
                    else:
                        await abandon_on(conn, left_open, segment_id=segment_id)
                if not editing:
                    inputs, state, text = turn_opening(
                        work, body, chip_label, model_name=studio.model_name
                    )
                    opened.append(
                        await open_turn_on(
                            conn,
                            pk,
                            segment_id=segment_id,
                            turn_index=work.turn_index,
                            node=studio.graph.start,
                            inputs=inputs,
                            state=state,
                            records=[entries.user_message(text)],
                        )
                    )

            await studio.store.save(
                principal,
                body.conversation_id,
                work,
                alongside=begin_turn,
                seq_reserved=SEQ_BLOCK,
            )
            conversation = studio.store.current(principal, body.conversation_id)
            assert conversation is not None
            set_turn_context(principal, body.conversation_id, conversation, settings)
            if moved is not None:
                return open_stream(
                    EditWork(
                        studio,
                        principal=principal,
                        conversation=conversation,
                        segment_id=segment_id,
                        events=functools.partial(
                            change_events,
                            recorder=studio.recorder,
                            surface=studio.definition_surface,
                            conversation=conversation,
                            move=moved,
                            places=places_offered(studio.place_options),
                            provenance=studio.provenance,
                            write_deadline_s=settings.mcp_call_timeout_s,
                        ),
                    ),
                    owners=studio.owners,
                    store=studio.store,
                    conversation=conversation,
                    principal=principal,
                    conversation_id=body.conversation_id,
                    segment_id=segment_id,
                    hold=hold,
                )
            if body.component_ref is not None and editing:
                return open_stream(
                    EditWork(
                        studio,
                        principal=principal,
                        conversation=conversation,
                        segment_id=segment_id,
                        events=functools.partial(
                            edit_events,
                            recorder=studio.recorder,
                            edit_model=studio.edit_model,
                            conversation=conversation,
                            component_id=body.component_ref.component_id,
                            message=body.message,
                            places=places_offered(studio.place_options),
                            write_deadline_s=settings.mcp_call_timeout_s,
                        ),
                    ),
                    owners=studio.owners,
                    store=studio.store,
                    conversation=conversation,
                    principal=principal,
                    conversation_id=body.conversation_id,
                    segment_id=segment_id,
                    hold=hold,
                )
            (cursor,) = opened
            # The segment's owner takes the lease and the lock hold from here on.
            return run_segment(
                studio,
                principal=principal,
                conversation_id=body.conversation_id,
                conversation=conversation,
                cursor=cursor,
                segment_id=segment_id,
                hold=hold,
                hold_removals=body.hold_removals,
            )
        except BaseException as exc:
            # Does nothing once a refusal released the hold. A lease claim that raised may have
            # committed, so its lease (`leasing`) is dropped too.
            await release_claim(
                studio.store,
                principal,
                body.conversation_id,
                hold,
                claimed,
                cause=exc,
                turn=begun,
                unsure=leasing,
            )
            raise

    return turn
