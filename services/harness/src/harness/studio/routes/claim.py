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

# The form of the account digest the website sends in `x-dfo-account`: the
# hex HMAC-SHA256 of the account id, as its event export writes it.
_ACCOUNT_DIGEST = re.compile(r"[0-9a-f]{64}")


def studio_identity(
    *, account: str | None, caller: str | None, settings: Settings
) -> tuple[str | None, str | None]:
    """The account and visitor a Studio request names: `account` when it is
    an account digest, `caller` when it is an address caller
    (`common.service.caller.ADDRESS_CALLER`), `None` for each otherwise. Call it only
    once `principal_for` admitted the request, since the proxy that holds the
    bearer token vouches for both headers. With no
    `settings.studio_api_token` the route is open, nothing vouches, and both
    are `None`."""
    if settings.studio_api_token is None:
        return None, None
    account = (account or "").strip().lower()
    caller = (caller or "").strip().lower()
    return (
        account if _ACCOUNT_DIGEST.fullmatch(account) else None,
        caller if ADDRESS_CALLER.fullmatch(caller) else None,
    )


def studio_caller(*, caller: str | None, settings: Settings) -> str | None:
    """The caller a Studio request serves, whose allowance its dfo-apis calls count
    under (`common.service.caller.set_supplied_end_caller`): `caller`, the
    `x-dfo-caller` the website's proxy identified, when it is a `user:` account or an
    `ip:` visitor (`common.service.caller.WEBSITE_CALLER`), `None` otherwise. As with
    `studio_identity`, only a request the bearer check admitted with
    `settings.studio_api_token` set names one."""
    if settings.studio_api_token is None:
        return None
    caller = (caller or "").strip().lower()
    return caller if WEBSITE_CALLER.fullmatch(caller) else None


def name_visitor(
    values: list[str] | None, address: list[str] | None, *, settings: Settings
) -> None:
    """Keep the visitor credential and address of an admitted Studio proxy request.

    A repeated credential header is kept as one joined value, which has no token's form:
    the turn then holds a sign-in it cannot send, and a component create refuses."""
    trusted = bool(settings.studio_api_token)
    current_visitor_token.set(", ".join(values) if trusted and values else None)
    address_key = address[0] if trusted and address and len(address) == 1 else None
    current_studio_address.set(
        address_key if address_key is not None and ADDRESS_CALLER.fullmatch(address_key) else None
    )


def name_callers(principal: str, conversation_id: str, end_caller: str | None) -> None:
    """Name the conversation, its caller and `end_caller` in the request task's context
    before its first load, so the dfo-apis calls a load's conversion makes, and every
    later call of the request, carry both callers
    (`common.service.caller.vouched_caller_headers`)."""
    current_conversation_id.set(ledger_conversation_id(principal, conversation_id))
    current_conversation_key.set((principal, conversation_id))
    set_supplied_caller(current_conversation_caller())
    set_supplied_end_caller(end_caller)


def streaming_conflict_response(detail: str, *, retry_after_seconds: int = 5) -> JSONResponse:
    """The 409 `TRANSIENT_UNAVAILABLE` every claim conflict answers with,
    whichever guard caught it: the process-local lock (`acquire_or_conflict`),
    a live segment lease held by any instance (`SegmentBusy`), or the store's
    compare-and-swap on the `/turn` claim (`ConversationStale`).
    `retry_after_seconds` defaults to a flat 5s for the process-local and
    claim guards, which carry no TTL of their own to report. A `SegmentBusy`
    conflict passes its own remaining TTL."""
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
    """Take the conversation's lock BEFORE loading or touching any turn
    state.

    The check-and-acquire pair has no suspension point between them on
    the uncontended fast path, so two concurrent requests cannot both
    pass. A lazily-acquired lock let them race past the 409 guard and
    clobber each other's turn state and cancel event. The request lets go
    of the hold on every early-exit path (`release_claim`), or hands it to
    the stream's owner (`harness.studio.stream.stream.open_stream`), which lets go
    once the segment ends. Returns the request's hold on the lock, not a
    conversation, since a lock exists (and can be contended) before this
    store has ever loaded or created the conversation it names.
    """
    lock = store.lock_for(principal, conversation_id)
    if lock.locked():
        return streaming_conflict_response("another request is streaming on this conversation")
    await lock.acquire()
    return LockHold(lock)


class ClaimLost(Exception):  # noqa: N818 -- names the outcome, not an error kind
    """A Stop's own close of the turn gave way to another writer: its claim
    lost to another request, the lease it claimed was taken over, or the
    turn moved since it was read. The turn did not close. When the claim
    committed, its lease is dropped, and what committed under it (the Stop
    it recorded, and perhaps the turn's record saved closed) leaves the turn
    open with a Stop live, which whoever claims next acts on. The caller
    decides again from the stored state."""


async def _act_on_stop(
    studio: StudioRunner, principal: str, conversation_id: str
) -> Response | None:
    """Act on a Stop live for the conversation's turn
    (`StudioStore.stop_live`) before a request claims the conversation: the
    open turn, running or paused, is closed `cancelled` under a claim of its
    own (`_stop_turn_at`). Returns `None` once the turn is closed or none is
    open, and otherwise the error to answer: the 503 `_stop_turn_at` answers
    when the close fails, or a retryable 409 when its claim lost to another
    request or the turn moved first. With no open turn the Stop names a turn
    claimed and not yet opened, whose live lease refuses this request's
    claim."""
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
    """The Stop handling `/turn` and `/interrupt` share when a Stop is live
    for the conversation's open turn, found before the claim
    (`StudioStore.stop_live`) or by the claim save (`StopPending`): give up
    the request's working copy, reload the conversation and close the turn
    under a claim of its own (`_act_on_stop`). Returns that act's refusal,
    `None` once the turn is closed. The caller holds the conversation lock
    throughout and decides when to release it."""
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
    """Close the turn a live Stop names (`close_stopped_turn`), let go of
    `hold` (`unclaimed`, given `turn`), and answer that close's refusal,
    else `then`."""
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
    """Let go of a request whose stream never started, on every path,
    cancellation included. A claim that never committed gives up its
    working copy (`StudioStore.drop_draft`). A claim that committed
    (`segment_id`) drops its lease (`StudioStore.drop_lease`, which runs to
    the end under cancellation). A claim save that raised with the live
    state not holding its segment (`unsure`) may still have committed, a
    COMMIT that landed and then timed out say, so that lease is dropped all
    the same: `drop_lease` clears only that segment's lease, and a failure
    there is logged and leaves the lease to its TTL. A claim save that
    closes the open turn `abandoned` confirms a COMMIT that raised by its
    transaction's status, and returns with the turn's line once it finds it
    committed (`StudioStore.save`), so that line is lost only when the
    status stayed unknown for its limit. A request opens no span before its stream,
    whose owner opens one: `turn`, the working copy its claim began or
    resumed a turn on, gets a zero-length `turn.segment` span on the turn's
    trace (`record_unstreamed_span`) whose status says what let it go. `cause`,
    the exception that ended the request, gives `cancelled` when it is this
    task's own cancellation (the client gone) and `failed` otherwise, a
    `CancelledError` an inner task let out among them, and a refusal, with
    no `cause`, gives `not_started`. Then `hold` lets go of the lock,
    whatever recording the span raised, and that span is exported, and with
    it any turn line the claim save wrote, an abandoned turn's close, which no
    stream then exports. It does nothing once `hold` has let go: the working copy and the lease are then
    another request's, so a request cancelled while it exports the span
    leaves the next request's claim alone."""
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
    """Close what a Stop that found no live segment leaves, closing the turn
    the conversation holds open and clearing its pending interrupts, and
    save it. Returns the error to answer when the turn could not be closed,
    and `None` otherwise.

    An open turn, paused on a question or left running by a segment whose
    lease lapsed or whose client left, is closed `cancelled` under a lease
    this claims and drops at the end (`_stop_turn_at`), which ends the runs
    it left computing, so no later turn carries them on. When that close
    fails, a retryable 503 is answered and the turn stays open with a Stop
    live, which the next claimant or a retried Stop acts on. With no open
    turn, the lease on record is cleared. It has lapsed, since
    `request_cancel` found no live segment and the save refuses if one went
    live since, and clearing it fences out a stream running under it, whose
    writes are fenced on the lease id alone.

    Raises:
        ClaimLost: another request claimed the conversation, or moved its
            turn, since this request found no live lease.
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
    """Close the open turn at `cursor` `cancelled` under a lease this claims
    with a save that acts on any Stop live for it (`StudioStore.save` with
    `stopping`), and drop the lease. Under the lease this records a Stop of
    its own (`StudioStore.request_cancel`), then, in one transaction, saves
    the turn's record closed with its pending interrupts cleared
    (`_save_turn_closed`) and closes the turn's cursor, which ends the runs
    it left computing and ends the Stop (`harness.turn.loop.stop_turn_on`),
    so the record commits only with the cursor closed. Returns `None` once
    the turn is closed, and a retryable 503 when a write fails. The turn
    then stays open, record and cursor, with a Stop live, so the next
    claimant closes it (`_act_on_stop`) and no later turn carries its runs
    on. The save of the
    turn's record closed writes its `cancelled` line and `turn` outcome,
    which this exports, since no stream runs to.

    Raises:
        ClaimLost: the claim lost to another request, the lease was taken
            over before the writes landed, or the turn moved since `cursor`
            was read.
    """
    segment_id: str | None = None
    try:
        segment_id = studio.store.claim_segment(principal, conversation_id)
        await studio.store.save(principal, conversation_id, stopping=True)
    except (SegmentBusy, ConversationStale) as exc:
        # Each is raised before the claim save's COMMIT.
        raise ClaimLost from exc
    except BaseException:
        # Any other failure of the claim save may have committed its lease,
        # a cancel during the COMMIT say, so the lease is dropped
        # (`StudioStore.drop_lease` clears only this segment's).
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
            # No stream is left to export the close's outcome.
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
    """Save the conversation's turn closed `cancelled` when it is open,
    keeping the records `open_turn`, its cursor, holds (`keep_turn_records`),
    with its pending interrupts cleared, so an answer to one is refused.
    With `clear_lease`, the lease on record is cleared too. `alongside` runs
    in the save's transaction (`StudioStore.save`), so what it writes, the
    close of the turn's cursor, commits with the record or not at all. The change is made
    on a working copy (`StudioStore.draft`) and saved (`StudioStore.save`):
    only once the save commits does the live state take it. The save
    writes the close's `cancelled` line and `turn` outcome once it commits
    (`StudioStore.save`). Returns whether it wrote one, for a caller with no
    stream to export it. Raises what the save raises, with the live state as
    it was."""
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
    """Let go of a request whose claim save, of the segment `segment_id`,
    or the work before it ended on `cause` (`release_claim`). A claim save
    that raised once its write committed, cancelled during the commit say,
    still handed its segment to the live state (`StudioStore.save`), whose
    lease is dropped as any committed claim's. One the live state does not
    hold may still have committed, a COMMIT that landed and then timed out
    say, so its lease, `saving` while the save ran, is dropped too
    (`unsure`). A failure before the save started drops nothing. Either way
    the span ends as `cause` reads."""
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
    """Answer `response` for a request whose claim save never committed,
    once it has let go of it (`release_claim`, given `turn`), so the live
    state stays as loaded."""
    await release_claim(store, principal, conversation_id, hold, None, turn=turn)
    return response
