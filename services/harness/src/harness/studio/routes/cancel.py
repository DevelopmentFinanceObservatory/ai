"""The `POST /api/studio/cancel` route: stop the conversation's turn under its lock."""

from __future__ import annotations

import asyncio
import logging
from contextlib import (
    suppress,
)
from types import FunctionType

from common.mcp.refusal import RetryMode
from fastapi import Header
from fastapi.responses import JSONResponse, Response

from harness.settings import Settings
from harness.studio.auth import conversation_principal
from harness.studio.routes.claim import ClaimLost, _stop_open_turn
from harness.studio.runner import StudioRunner
from harness.turn.conversation.state import renew_lease_now, tool_error_response
from harness.turn.conversation.store.standing import TurnMoved
from harness.turn.conversation.store.turn_lines import retry_delays
from harness.wire.base import ErrorCode, ToolError
from harness.wire.requests import CancelRequest, CancelSkipped

logger = logging.getLogger("harness.studio")

# How long, by wall time, `/cancel` waits on a lock held with no live lease
# (a request before its claim save, or a stream after its closing write)
# before it answers a retryable 503.
CANCEL_LOCK_WAIT_S = 5.0


async def _lock_or_claim(lock: asyncio.Lock, claimed: asyncio.Event, *, timeout: float) -> bool:
    """Wait up to `timeout` for `lock` or for `claimed`, whichever comes
    first. Once `timeout` is spent, a free lock with no waiter is taken at
    once. Returns `True` when this holds `lock`, and `False` when a claim
    committed first or the time ran out. Cancelled after it took the lock,
    it releases the lock."""
    if claimed.is_set():
        return False
    if timeout <= 0:
        # An uncontended acquire returns without suspending, so the spent
        # timeout cancels only an acquire that queues, behind a waiter the
        # lock was just handed to.
        try:
            async with asyncio.timeout(0):
                return await lock.acquire()
        except TimeoutError:
            return False
    acquiring = asyncio.ensure_future(lock.acquire())
    claiming = asyncio.ensure_future(claimed.wait())
    waited = False
    try:
        await asyncio.wait(
            {acquiring, claiming}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        waited = True
    finally:
        claiming.cancel()
        if not acquiring.done():
            acquiring.cancel()
        with suppress(asyncio.CancelledError):
            await acquiring
        if not waited and not acquiring.cancelled():
            # Cancelled after the lock was taken: let it go.
            lock.release()
    if acquiring.cancelled():
        return False
    if claimed.is_set():
        # The claim came first: decide again before holding the lock.
        lock.release()
        return False
    return True


async def _stop_under_lock(
    studio: StudioRunner, principal: str, conversation_id: str, *, turn_index: int | None
) -> Response:
    """`/cancel`'s answer once it holds the conversation lock: 204 when a
    lease went live since (another instance claimed while this one waited,
    and the Stop is recorded on it), when the store holds no such
    conversation, or once what an open turn left is closed
    (`_stop_open_turn`). It answers that close's 503 when it fails. A Stop
    for turn `turn_index` of a conversation whose latest turn is another
    is answered `_cancel_skipped` and leaves the conversation as it was.

    Raises:
        ClaimLost: this route's claim lost to another request.
    """
    try:
        if await studio.store.request_cancel(principal, conversation_id, turn_index=turn_index):
            return Response(status_code=204)
    except TurnMoved as exc:
        return _cancel_skipped(exc.latest)
    # Closing the turn touches no dataset, so a conversation stored before Studio read
    # `/v2` datasets is stopped as stored and converted by its next load.
    state = await studio.store.load(principal, conversation_id, convert=False)
    if state is None:
        return Response(status_code=204)
    if turn_index is not None and state.turn_index != turn_index:
        return _cancel_skipped(state.turn_index)
    # A turn paused on a question, or one its client left while it ran, is
    # open with no stream to close it.
    refused = await _stop_open_turn(studio, principal, conversation_id)
    return refused or Response(status_code=204)


def _cancel_skipped(latest: int) -> JSONResponse:
    """`/cancel`'s 200 answer to a Stop for a turn that is not the
    conversation's latest, `latest`, which leaves the conversation as it
    was."""
    return JSONResponse(
        content=CancelSkipped(code="turn_moved", turn_index=latest).model_dump(mode="json")
    )


def build_cancel(studio: StudioRunner, *, settings: Settings) -> FunctionType:
    """The `POST /api/studio/cancel` handler, bound to `studio` and `settings`."""

    async def cancel(
        body: CancelRequest, authorization: str | None = Header(default=None)
    ) -> Response:
        """Stop the conversation's turn (the Stop button). Idempotent: an
        unknown conversation, and an idle one, are both a no-op 204 (a Stop
        can reach an instance before the first `/turn` has claimed the
        conversation there at all).

        A Stop that names its turn (`CancelRequest.turn_index`) stops that
        turn alone. When the conversation's latest turn is another, the
        route answers 200 with a `CancelSkipped` (`code` `turn_moved`) and
        the conversation stays as it was, so a later turn, begun on another
        tab say, runs on. On a live lease the Stop is recorded at once naming
        its turn, while the row holds that turn (`StudioStore.request_cancel`),
        so a turn a `/turn` begins under that lease after the Stop runs on. A
        Stop naming no turn stops whatever turn the conversation runs, as the
        table below gives it, and so does one naming the latest turn.

        A Stop the route acts on is answered 204 after one of three things: it recorded
        the Stop on a live lease (`StudioStore.request_cancel`), it closed
        the open turn itself under the conversation lock, or under the lock
        it found no open turn and no live lease. A Stop recorded on a lease
        names the turn that lease holds, the row's turn index
        (`harness.studio_store.StopState`), and is live until that turn
        closes, whatever the status; no write marks it read. The holder of
        the lease acts on it: its heartbeat while it drives the turn, its
        closing write (`StudioStore.close_segment`) once the drive has
        returned. Every stream ends on one frame, sent after that write, so a
        Stop the closing write acts on ends the stream on `cancelled` alone.
        When the holder cannot, the next claim does. A claim that starts or
        resumes work refuses while a Stop is live for the open turn
        (`StopPending`), so `/turn` and `/interrupt` first close that turn
        `cancelled` under a claim of their own (`_act_on_stop`). Then `/turn`
        claims and `/interrupt` answers 404. A cancelled close ends the turn's
        unfinished runs in its own transaction
        (`harness.turn.store.TurnStore.finish`). The one exception is the
        first Stop while a node holds the turn's `StopScope` armed: the
        scope takes it with no write, and the turn's next pause write
        records it taken, which ends it.

        | When the Stop commits | Acted on by | Turn after | Client is told |
        |---|---|---|---|
        | Lease live, a node running | heartbeat | `cancelled` | `cancelled` frame |
        | Lease live, `StopScope` armed, first Stop | the scope, whose re-offer's pause write records it taken | paused on the re-offered plan | `plan.proposed`, whose card can be answered |
        | The same, a second Stop before the pause write | heartbeat | `cancelled` | `cancelled` frame |
        | The same, a second Stop after the pause write, before the closing write | the closing write | `cancelled`, pending cleared | `cancelled` frame in place of `plan.proposed` |
        | The scope took the first Stop, then the client left before the pause write | the closing write | `cancelled` | nothing more |
        | The scope took the first Stop, and the pause write failed | the drive, which closes the turn on the failure | `failed` | `error` frame |
        | The scope took the first Stop, and its node ended the turn or left on an edge that is not a stop edge, or the node after it did not pause | the drive, in place of that write, and when that close fails, the closing write or the next claimant | `cancelled` | `cancelled` frame |
        | Lease live, pause committed, the drive in after-commit work | heartbeat, `harness.turn.loop._settle` | `cancelled` | `cancelled` frame |
        | Lease live, the segment returned paused, before the closing write | the closing write | `cancelled`, pending cleared | `cancelled` frame in place of the pause frame |
        | Lease live, turn closed, before the closing write | nobody, since the close ended the Stop | unchanged | nothing more |
        | `/turn` claimed, before it abandons the turn left open | the new turn's heartbeat | the old turn `abandoned`, the new `cancelled` | `cancelled` frame |
        | The same, the Stop naming the turn left open | the save that begins the new turn (`stop_names_turn`) | the old turn `cancelled`, the new running | 204, and the new turn's stream runs on |
        | Lease live, an Edit Card stream | its heartbeat | the turn's record `cancelled` | `cancelled` frame |
        | The same, the client gone before the heartbeat reads it | the closing write | the turn's record `cancelled` | nothing more |
        | The closing write failed or timed out, such as when ending the turn's runs fails | the next claimant, once the lease lapses (up to the lease's 45 s expiry, and a request before then answers a retryable 409) | `cancelled` | `cancelled` frame when the work ended on the Stop, `transient_unavailable` when it had paused, and the next `/turn` streams while an `/interrupt` answers 404 |
        | The same, and the next `/turn`'s close of the turn is refused | the `/turn` retried after its 409 | `cancelled` | nothing more, since that `/turn` answers a retryable 409 and starts nothing, and its retry streams |
        | A lapsed lease, after the next claimant's check and before its claim save | that claimant, whose save refuses | `cancelled` | nothing more, since that `/turn` answers a retryable 409 and its retry streams, and an `/interrupt` answers 404 |
        | No live lease, turn paused | this route, under the lock | `cancelled`, pending cleared | 204 |
        | No live lease, turn left running | this route, under the lock | `cancelled`, its runs ended | 204, or 503 when the close fails, which leaves a Stop live for the next claimant |
        | No live lease, no open turn | this route, under the lock, finding nothing open | unchanged | 204 |
        | No live lease, and this route's own claim loses to another request | the holder of the lease that request claimed, as this route decides again | as the row it lands on | 204, or 503 after `CANCEL_LOCK_WAIT_S` |
        | Lock held here, no live lease | the claim's holder once it claims, or this route once the lock is free | as the row it lands on | 204, or 503 after `CANCEL_LOCK_WAIT_S` |
        | The same, the claim committing just after this route found no lease | the claim's holder | as the row it lands on | 204 |
        | The same, this request cancelled once the lock passed to it | nobody, since the Stop was never recorded | unchanged | nothing, and the lock is let go |
        | The same, and the request then abandons its claim | the next claimant | `cancelled` | nothing more, and the next `/turn` streams |

        A live segment, on any instance, is stopped through its lease.
        `request_cancel` sets `lease_cancel`, or records a Stop naming its
        turn when given one, the segment's next renewal reports it as the
        Stop of the lease's turn, and the
        heartbeat stops the turn (`harness.turn.loop.run_segment`). A segment
        streaming on this instance is made to renew at once
        (`renew_lease_now`), so the Stop reaches it without waiting for the
        beat. Another instance's segment reads it within
        `HEARTBEAT_INTERVAL_S`. A
        Stop that commits after the segment's last renewal is read by the
        segment's closing write under the row lock, which closes an open
        turn `cancelled` in the same transaction. This route answers 204
        without waiting for either.

        A request on this instance that holds the lock with no lease live (a
        `/turn` or `/interrupt` before its claim save, or a stream after its
        closing write) is waited on. The Stop is recorded once the claim
        lands, or taken under the lock once it is free, and a retryable 503
        is answered after `CANCEL_LOCK_WAIT_S` of wall time.

        With no live segment on record anywhere, this takes the lock,
        reloads, and closes what is left. A turn paused on a question, or
        left running by a segment whose lease lapsed, is closed `cancelled`
        under a lease this route claims (`harness.turn.loop.stop_turn`), its
        record is closed `cancelled`, and the conversation's pending
        interrupts are cleared, so an answer to one is refused. A close that
        fails, such as ending the turn's runs, answers a retryable 503 and
        leaves the turn open with a Stop live, which the next claimant acts
        on (`_stop_open_turn`). A claim of this route's that loses to
        another request decides again from the top, within the same
        `CANCEL_LOCK_WAIT_S`.
        """
        principal = await conversation_principal(
            studio.store, authorization, body.conversation_id, settings=settings
        )
        lock = studio.store.lock_for(principal, body.conversation_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + CANCEL_LOCK_WAIT_S
        busy = tool_error_response(
            ToolError(
                error=ErrorCode.TRANSIENT_UNAVAILABLE,
                retry=RetryMode.RETRY_AFTER_DELAY,
                detail="the conversation is starting or ending a turn",
                retry_after_seconds=1,
            ),
            status_code=503,
        )
        delays = retry_delays()
        # Whether this route's own claim just lost to another request.
        lost = False
        while True:
            # Taken before the lease is read, so a claim that commits after
            # the read sets this very event.
            claimed = studio.store.claimed_event(principal, body.conversation_id)
            try:
                signalled = await studio.store.request_cancel(
                    principal, body.conversation_id, turn_index=body.turn_index
                )
            except TurnMoved as exc:
                return _cancel_skipped(exc.latest)
            if signalled:
                live = studio.store.current(principal, body.conversation_id)
                if live is not None:
                    renew_lease_now(live)
                return Response(status_code=204)
            if lost:
                # The request that won found no lease live either, or let it
                # go: back off before deciding again, on the store's own
                # schedule (`retry_delays`).
                if loop.time() >= deadline:
                    return busy
                await asyncio.sleep(min(next(delays), deadline - loop.time()))
                lost = False
                continue
            # No live lease: take the lock, or, while a request on this
            # instance holds it (a `/turn` or `/interrupt` before its claim
            # save, or a stream after its closing write), wait for its claim to
            # commit or for the lock, then decide again. Once the deadline
            # has passed, a free lock is taken.
            if await _lock_or_claim(lock, claimed, timeout=deadline - loop.time()):
                try:
                    return await _stop_under_lock(
                        studio, principal, body.conversation_id, turn_index=body.turn_index
                    )
                except ClaimLost:
                    logger.info(
                        "studio cancel: conversation %s was claimed since its load; deciding again",
                        body.conversation_id,
                    )
                    lost = True
                finally:
                    lock.release()
                continue
            if claimed.is_set():
                continue
            if loop.time() >= deadline:
                return busy

    return cancel
