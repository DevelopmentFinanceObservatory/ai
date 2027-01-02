"""Who asks, and the claim on a conversation: acquiring it, releasing it, and acting on a Stop that landed on it."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from common.mcp.refusal import RetryMode
from common.service.caller import (
    ADDRESS_CALLER,
    WEBSITE_CALLER,
    current_studio_address,
    current_visitor_token,
    set_supplied_caller,
    set_supplied_end_caller,
)
from common.telemetry.tracing import flush_telemetry
from fastapi.responses import JSONResponse, Response
from sqlalchemy.ext.asyncio import AsyncConnection

from harness.pipeline.surface.context import (
    current_conversation_caller,
    current_conversation_id,
    current_conversation_key,
    ledger_conversation_id,
)
from harness.settings import Settings
from harness.studio.runner import StudioRunner
from harness.studio.stream.stream import LockHold
from harness.turn.conversation.state import (
    ConversationState,
    UnstreamedStatus,
    record_unstreamed_span,
    tool_error_response,
)
from harness.turn.conversation.store.standing import ConversationStale
from harness.turn.conversation.store.store import StudioStore
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.loop import stop_turn_on
from harness.turn.segment import SegmentBusy, SegmentLost
from harness.turn.store import Cursor, CursorStale
from harness.wire.base import ErrorCode, ToolError

logger = logging.getLogger("harness.studio")

# The website sends the hex HMAC-SHA256 of the account id, as its event export writes it.
_ACCOUNT_DIGEST = re.compile(r"[0-9a-f]{64}")


def studio_identity(
    *, account: str | None, caller: str | None, settings: Settings
) -> tuple[str | None, str | None]:
    """The account digest and address caller a request names. Call it only once `principal_for`
    admitted the request, since the proxy with the bearer token vouches for both headers. With no
    `studio_api_token` both are `None`.
    """
    if settings.studio_api_token is None:
        return None, None
    account = (account or "").strip().lower()
    caller = (caller or "").strip().lower()
    return (
        account if _ACCOUNT_DIGEST.fullmatch(account) else None,
        caller if ADDRESS_CALLER.fullmatch(caller) else None,
    )


def studio_caller(*, caller: str | None, settings: Settings) -> str | None:
    """The caller whose allowance the request's dfo-apis calls count under. Only a request the
    bearer check admitted with `studio_api_token` set names one.
    """
    if settings.studio_api_token is None:
        return None
    caller = (caller or "").strip().lower()
    return caller if WEBSITE_CALLER.fullmatch(caller) else None


def name_visitor(
    values: list[str] | None, address: list[str] | None, *, settings: Settings
) -> None:
    """Keep the visitor credential and address of an admitted proxy request. A repeated credential
    header is kept as one joined value, which has no token's form, so a create refuses rather
    than send either.
    """
    trusted = bool(settings.studio_api_token)
    current_visitor_token.set(", ".join(values) if trusted and values else None)
    address_key = address[0] if trusted and address and len(address) == 1 else None
    current_studio_address.set(
        address_key if address_key is not None and ADDRESS_CALLER.fullmatch(address_key) else None
    )


def name_callers(principal: str, conversation_id: str, end_caller: str | None) -> None:
    """Call it before the request's first load, whose conversion can call dfo-apis."""
    current_conversation_id.set(ledger_conversation_id(principal, conversation_id))
    current_conversation_key.set((principal, conversation_id))
    set_supplied_caller(current_conversation_caller())
    set_supplied_end_caller(end_caller)


def streaming_conflict_response(detail: str, *, retry_after_seconds: int = 5) -> JSONResponse:
    """The default delay is for conflicts that have no TTL to report."""
    return tool_error_response(
        ToolError(
            error=ErrorCode.TRANSIENT_UNAVAILABLE,
            retry=RetryMode.RETRY_AFTER_DELAY,
            detail=detail,
            retry_after_seconds=retry_after_seconds,
        ),
        status_code=409,
    )


async def acquire_or_conflict(
    store: StudioStore, principal: str, conversation_id: str
) -> LockHold | JSONResponse:
    """Take the conversation's lock BEFORE loading or touching any turn state. The check and the
    acquire must have no suspension point between them, or two concurrent requests both pass and
    overwrite each other's turn state. The request must release the hold on every early exit or
    hand it to the stream's owner.
    """
    lock = store.lock_for(principal, conversation_id)
    if lock.locked():
        return streaming_conflict_response("another request is streaming on this conversation")
    await lock.acquire()
    return LockHold(lock)


class ClaimLost(Exception):  # noqa: N818 -- names the outcome, not an error kind
    """A Stop's close gave way to another writer, and the turn did not close. The caller decides
    again from the stored state.
    """


async def _act_on_stop(
    studio: StudioRunner, principal: str, conversation_id: str
) -> Response | None:
    """Close the open turn a live Stop names, before a request claims the conversation. `None` once
    it is closed or none is open, else a 503 or a retryable 409. With no open turn the Stop names
    one claimed and not yet opened, whose live lease refuses this request's claim.
    """
    cursor = await studio.turns.open_cursor(principal, conversation_id)
    if cursor is None:
        return None
    try:
        return await _stop_turn_at(studio, principal, conversation_id, cursor)
    except ClaimLost:
        return streaming_conflict_response(
            "the conversation's previous turn is still being stopped", retry_after_seconds=1
        )


async def close_stopped_turn(
    studio: StudioRunner, principal: str, conversation_id: str
) -> Response | None:
    """Reload the conversation and close the turn a live Stop names. The caller must have the
    conversation lock throughout.
    """
    studio.store.drop_draft(principal, conversation_id)
    await studio.store.load(principal, conversation_id, convert=False)
    return await _act_on_stop(studio, principal, conversation_id)


async def answer_after_stop(
    studio: StudioRunner,
    principal: str,
    conversation_id: str,
    hold: LockHold,
    then: Response,
    *,
    turn: ConversationState | None = None,
) -> Response:
    refused = await close_stopped_turn(studio, principal, conversation_id)
    return await unclaimed(
        studio.store, principal, conversation_id, hold, refused or then, turn=turn
    )


async def release_claim(
    store: StudioStore,
    principal: str,
    conversation_id: str,
    hold: LockHold,
    segment_id: str | None,
    *,
    cause: BaseException | None = None,
    turn: ConversationState | None = None,
    unsure: str | None = None,
) -> None:
    """Let go of a request whose stream never started, on every path, cancellation included.

    A claim save that raised may still have committed, so the lease `unsure` is dropped too, since
    `drop_lease` clears only that segment's. `turn` gets a zero-length span, exported here since no
    stream is left to do it. Nothing is done once `hold` has let go, since the working copy and the
    lease are then another request's.
    """
    if not hold.held:
        return
    task = asyncio.current_task()
    status: UnstreamedStatus
    if cause is None:
        status = "not_started"
    elif isinstance(cause, asyncio.CancelledError) and task is not None and task.cancelling() > 0:
        status = "cancelled"
    else:
        status = "failed"
    try:
        store.drop_draft(principal, conversation_id)
        if segment_id is not None:
            await store.drop_lease(principal, conversation_id, segment_id)
        elif unsure is not None:
            try:
                await store.drop_lease(principal, conversation_id, unsure)
            except Exception:
                logger.warning(
                    "studio: conversation %s could not drop the lease its claim save may "
                    "have committed; it lapses by its TTL",
                    conversation_id,
                    exc_info=True,
                )
    finally:
        try:
            if turn is not None:
                record_unstreamed_span(
                    conversation_id, trace_id=turn.trace_id, status=status, usage=turn.turn.usage
                )
        finally:
            hold.release()
        if turn is not None:
            await flush_telemetry()


async def _stop_open_turn(
    studio: StudioRunner, principal: str, conversation_id: str
) -> Response | None:
    """Close what a Stop that found no live segment leaves. Returns a retryable 503 when the close
    fails, which leaves the turn open with a Stop live.

    With no open turn, the lapsed lease is cleared, which fences out a stream still running under
    it. Raises `ClaimLost` when another request claimed the conversation or moved its turn.
    """
    cursor = await studio.turns.open_cursor(principal, conversation_id)
    if cursor is None:
        try:
            wrote = await _save_turn_closed(
                studio, principal, conversation_id, None, clear_lease=True
            )
        except ConversationStale as exc:
            raise ClaimLost from exc
        if wrote:
            # No stream is left to export the close's outcome.
            await flush_telemetry()
        return None
    return await _stop_turn_at(studio, principal, conversation_id, cursor)


async def _stop_turn_at(
    studio: StudioRunner, principal: str, conversation_id: str, cursor: Cursor
) -> Response | None:
    """Close the open turn at `cursor` `cancelled` under a lease this claims, and drop the lease.
    The record closes in the transaction that closes the cursor, so a failure leaves both open
    with a Stop live for the next claimant.

    Raises `ClaimLost` when the lease was lost or the turn moved since `cursor` was read.
    """
    segment_id: str | None = None
    try:
        segment_id = studio.store.claim_segment(principal, conversation_id)
        await studio.store.save(principal, conversation_id, stopping=True)
    except (SegmentBusy, ConversationStale) as exc:
        # Each is raised before the claim save's COMMIT.
        raise ClaimLost from exc
    except BaseException:
        # Any other failure may have committed the lease, such as a cancel during the COMMIT.
        if segment_id is not None:
            await studio.store.drop_lease(principal, conversation_id, segment_id)
        raise
    assert segment_id is not None
    wrote = False
    try:
        try:
            if not await studio.store.request_cancel(principal, conversation_id):
                raise ClaimLost

            async def close_cursor(conn: AsyncConnection, _pk: int) -> None:
                assert segment_id is not None
                await stop_turn_on(
                    conn,
                    cursor,
                    segment_id=segment_id,
                    now=datetime.fromtimestamp(studio.store.now(), UTC),
                )

            wrote = await _save_turn_closed(
                studio, principal, conversation_id, cursor, alongside=close_cursor
            )
        except ClaimLost:
            raise
        except (ConversationStale, CursorStale, SegmentLost) as exc:
            raise ClaimLost from exc
        except Exception:
            logger.exception(
                "studio stop: conversation %s's turn could not be closed; its Stop stays live",
                conversation_id,
            )
            return tool_error_response(
                ToolError(
                    error=ErrorCode.TRANSIENT_UNAVAILABLE,
                    retry=RetryMode.RETRY_AFTER_DELAY,
                    detail="the turn could not be stopped",
                    retry_after_seconds=5,
                ),
                status_code=503,
            )
    finally:
        await studio.store.drop_lease(principal, conversation_id, segment_id)
        if wrote:
            await flush_telemetry()
    return None


async def _save_turn_closed(
    studio: StudioRunner,
    principal: str,
    conversation_id: str,
    open_turn: Cursor | None,
    *,
    clear_lease: bool = False,
    alongside: Callable[[AsyncConnection, int], Awaitable[None]] | None = None,
) -> bool:
    """Save the open turn closed `cancelled`, its pending interrupts cleared so an answer to one is
    refused. `alongside` runs in the save's transaction, so the cursor closes with the record or
    not at all. Returns whether the save wrote the turn's line, for a caller with no stream to
    export it.
    """
    work = studio.store.draft(principal, conversation_id)
    work.pending.clear()
    if work.turn_index and not work.turn.recorded:
        if open_turn is not None:
            keep_turn_records(work, open_turn.state)
        work.close_turn(final_text=work.turn.final_text, error=ErrorCode.CANCELLED.value)
    if clear_lease:
        work.segment = None
    try:
        return await studio.store.save(principal, conversation_id, work, alongside=alongside)
    except BaseException:
        studio.store.drop_draft(principal, conversation_id)
        raise


async def release_claim_save(
    store: StudioStore,
    principal: str,
    conversation_id: str,
    hold: LockHold,
    segment_id: str | None,
    *,
    cause: BaseException,
    turn: ConversationState | None,
    saving: str | None,
) -> None:
    """Let go of a request whose claim save, or the work before it, ended on `cause`. A save that
    raised may still have committed, so its lease is dropped too.
    """
    live = store.current(principal, conversation_id)
    held = (
        segment_id is not None
        and live is not None
        and live.segment is not None
        and live.segment.id == segment_id
    )
    await release_claim(
        store,
        principal,
        conversation_id,
        hold,
        segment_id if held else None,
        cause=cause,
        turn=turn,
        unsure=None if held else saving,
    )


async def unclaimed(
    store: StudioStore,
    principal: str,
    conversation_id: str,
    hold: LockHold,
    response: Response,
    *,
    turn: ConversationState | None = None,
) -> Response:
    """Answer `response` once the request has let go of a claim that never committed."""
    await release_claim(store, principal, conversation_id, hold, None, turn=turn)
    return response
