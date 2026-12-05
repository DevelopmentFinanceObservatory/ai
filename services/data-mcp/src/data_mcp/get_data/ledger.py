"""The upstream mints that run in apis on behalf of outside callers, and the slots they take.

A `get_data` call under `EXTERNAL_CALL_BUDGET` gives its mint POST at most 32 s. apis
runs a synchronous mint for up to `UPSTREAM_SYNC_MINT_TIMEOUT_S` whether or not its
client is still waiting, and keeps working on it until the mint ends. A call can
therefore give up on a mint that apis keeps running for about 90 s more, and a caller
that repeats the call every few seconds starts a new mint each time.

`MintLedger` holds one `HeldMint` per mint POST, from the call's admission until apis
answers it, or until `UPSTREAM_SYNC_MINT_TIMEOUT_S` plus `MINT_LEDGER_MARGIN_S` after
the POST's body was written out (`written`) when no answer came. apis starts that timer
on the body, so a POST written late holds its slot late. The margin covers the rendering and
store writes apis does after the fetch its own timeout bounds, which can run a few seconds
past it. A POST that failed before its body was written out reached nothing upstream, so
its slot is released at once (`release`). It refuses a mint whose request matches one it
holds, which would start the same work twice.

While it holds `limit` others, `admit_within` waits for a slot while one can free inside
the wait: a held POST still open, which apis may answer at any moment, or a held window
ending before the wait does. `post_ended` marks a POST that ended without an answer, so
no call waits on it. Waiting calls take freed slots in the order they arrived. A call
admits when more slots are free than calls wait ahead of it, and every freed slot, ended
POST or departing call wakes the waiting calls to look again. At most `max_waiting`
calls wait at once, counting the calls that wait on an open POST of their own request
(`joining`) beside those queued for a slot; a call that finds that many refuses at once.

`get_data` counts only mints made under a budget that does not wait out apis'
synchronous mint (`CallBudget.waits_out_sync_mint`), which is `EXTERNAL_CALL_BUDGET`. A
mint under `DIRECT_CALL_BUDGET` waits longer than apis runs one, so it leaves nothing
running behind it, and the harness's own calls are not limited here. The ledger is per
process; `Settings.external_mint_concurrency` states what that means across instances.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import Callable, Generator
from dataclasses import dataclass

from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.upstream.deadline import UPSTREAM_SYNC_MINT_TIMEOUT_S

# Margin past `UPSTREAM_SYNC_MINT_TIMEOUT_S` a held mint's slot stays reserved: apis'
# own timeout bounds the fetch alone, and its rendering and store writes after the fetch
# can hold the mint's permit a few seconds longer.
MINT_LEDGER_MARGIN_S = 5.0

# The wait a `mint_slots_full` refusal names when no mint is held: the free slots went to
# calls queued ahead, which take them within moments.
_MIN_RETRY_AFTER_S = 1.0


@dataclass(kw_only=True, eq=False)
class HeldMint:
    """One mint POST the ledger holds a slot for, in seconds on the call deadline's clock.

    `answer_by` is the latest the POST can still be waiting for its answer, the end of
    the deadline it was sent under. `expires_at` is when apis has stopped running it:
    its window from admission until the body is written out, then from that moment
    (`MintLedger.written`), which is when apis' timer starts.
    `post_ended` is set when the POST ended without an answer (`MintLedger.post_ended`).
    """

    request_key: str
    started_at: float
    answer_by: float
    expires_at: float
    post_ended: bool = False

    def post_open(self, now: float) -> bool:
        """Whether the POST may still be waiting for apis' answer at `now`."""
        return not self.post_ended and now < self.answer_by

    def wait_s(self, now: float) -> float:
        """Seconds until this mint's slot may be free: until its POST must have ended
        while the POST may still be waiting, and until its window ends after that."""
        return (self.answer_by if self.post_open(now) else self.expires_at) - now


class MintLedger:
    """The mints one process holds apis mint slots for.

    Every check and the update it leads to run on the event loop with no await between
    them, so concurrent calls see a consistent ledger without a lock.
    """

    def __init__(self) -> None:
        self._held: list[HeldMint] = []
        # The calls waiting in `admit_within`, oldest first, each with the event that
        # wakes it.
        self._queue: deque[asyncio.Event] = deque()
        # The calls waiting on an open POST of their own request (`joining`).
        self._joining = 0

    def answered(self, mint: HeldMint) -> None:
        """Free `mint`'s slot: apis answered its POST, so the mint holds no slot there.

        An answer that arrives after the mint's window has ended finds it already
        dropped.
        """
        self.release(mint)

    def release(self, mint: HeldMint) -> None:
        """Free `mint`'s slot, which apis holds nothing for: it answered the POST, or
        the POST was never sent. Every waiting call is woken to look again.
        """
        if mint in self._held:
            self._held.remove(mint)
        self._wake_all()

    def written(self, mint: HeldMint, *, now: float) -> None:
        """Restamp `mint` to `now`, when its POST's body was written out: apis' timer for
        the mint starts there, not at admission. A mint already freed is left alone."""
        if mint not in self._held:
            return
        mint.started_at = now
        mint.expires_at = now + UPSTREAM_SYNC_MINT_TIMEOUT_S + MINT_LEDGER_MARGIN_S
        self._wake_all()

    def wake_waiters(self) -> None:
        """Wake every call waiting in `admit_within` to look again, after the caller
        changed what its `join_open` predicate reads."""
        self._wake_all()

    def post_ended(self, mint: HeldMint) -> None:
        """Mark that `mint`'s POST was sent and ended without apis' answer: a read
        timeout, a broken connection or a call cancelled while it waited. apis may still
        run the mint, so its slot stays held until its window ends, and every waiting
        call is woken to weigh its wait again. A mint already freed is left alone.
        """
        if mint not in self._held or mint.post_ended:
            return
        mint.post_ended = True
        self._wake_all()

    @contextlib.contextmanager
    def joining(self, *, max_waiting: int) -> Generator[bool]:
        """Count a call that waits on an open POST of its own request among the waiting
        calls while the block runs. Yields `False`, counting nothing, when `max_waiting`
        calls already wait, queued for a slot or joining, so the call refuses at once.

        A joining call takes no slot, since the POST it waits on holds one, but holds an
        in-flight slot of the combined server as a queued call does.
        """
        if len(self._queue) + self._joining >= max_waiting:
            yield False
            return
        self._joining += 1
        try:
            yield True
        finally:
            self._joining -= 1

    async def admit_within(
        self,
        *,
        request_key: str,
        spec_id: str,
        answer_by: float,
        limit: int,
        max_waiting: int,
        wait_s: float,
        clock: Callable[[], float],
        join_open: Callable[[], bool] = lambda: False,
    ) -> HeldMint | ToolRefusal | None:
        """Hold a slot for a mint POST about to be sent, waiting up to `wait_s` for one
        when `limit` mints are held.

        `request_key` identifies the request body, so a repeat of the same `get_data`
        call matches a held mint and refuses at once (`mint_still_running`). Otherwise
        the call joins the back of the queue. On every pass it drops the mints whose
        window has ended and takes a slot when more slots are free than calls wait
        ahead of it, so freed slots go to waiting calls in the order they came. Otherwise
        it sleeps until its own wait ends, the soonest held window ends, or a slot is
        released, a POST ends unanswered or a call leaves the queue, and looks again. A
        call that finds `max_waiting` calls waiting, queued ahead of it or joining an open
        POST (`joining`), refuses at once, naming those queued ahead.

        `join_open` says whether a POST of the same request is now open elsewhere. A
        waiting call that finds it true stops waiting and returns `None`, leaving the
        caller to join that POST; `wake_waiters` ends the sleep of the calls waiting.

        The call refuses `mint_slots_full` at once when every slot is held and none can
        free before the wait ends: no held POST is open and no held window ends in time.
        That refusal names no calls ahead, since unanswered mints hold every slot.
        Otherwise it refuses when its wait has ended, naming the calls queued ahead of
        it. The refusal's wait is the soonest a held slot may free (`_slots_full`).

        `clock` gives the ledger's times, the call deadline's clock. The wait is timed on
        the event loop's clock, so it ends after `wait_s` however `clock` moves.

        A call that slept and looks again after its wait has ended, or after `answer_by`
        (the call's own deadline, on `clock`) has passed, refuses `mint_slots_full` even
        when a slot is free: a mint started then would outlive the call's budget. A call
        that finds a slot free on its first pass is admitted at once.
        """
        loop = asyncio.get_running_loop()
        wait_ends = loop.time() + wait_s
        woken = asyncio.Event()
        self._queue.append(woken)
        first_pass = True
        try:
            while True:
                if join_open():
                    return None
                now = clock()
                self._prune(now)
                refused = self._still_running(request_key, spec_id=spec_id, now=now)
                if refused is not None:
                    return refused
                ahead = self._queue.index(woken)
                # A call resumed after its wait or deadline ran out takes no slot.
                expired = not first_pass and (loop.time() >= wait_ends or now >= answer_by)
                first_pass = False
                if ahead < limit - len(self._held) and not expired:
                    return self._hold(request_key, now=now, answer_by=answer_by)
                if expired or ahead + self._joining >= max_waiting:
                    return self._slots_full(now, limit=limit, ahead=ahead)
                left_s = wait_ends - loop.time()
                if not self._can_free_within(now, left_s=left_s, limit=limit):
                    # Every slot is held by a mint that keeps it past the wait.
                    return self._slots_full(now, limit=limit, ahead=0)
                if left_s <= 0:
                    return self._slots_full(now, limit=limit, ahead=ahead)
                soonest_free_s = min((mint.expires_at - now for mint in self._held), default=left_s)
                sleep_s = min(left_s, soonest_free_s)
                woken.clear()
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(sleep_s):
                        await woken.wait()
        finally:
            self._queue.remove(woken)
            self._wake_all()

    def _can_free_within(self, now: float, *, left_s: float, limit: int) -> bool:
        """Whether a slot is free or one can free in the `left_s` the wait has left: a
        held POST is open, or a held window ends in time. A call behind others waits out
        its wait, since the slots the calls ahead take often free again within it."""
        return len(self._held) < limit or any(
            mint.post_open(now) or mint.expires_at - now <= max(left_s, 0.0) for mint in self._held
        )

    def _hold(self, request_key: str, *, now: float, answer_by: float) -> HeldMint:
        mint = HeldMint(
            request_key=request_key,
            started_at=now,
            answer_by=answer_by,
            expires_at=now + UPSTREAM_SYNC_MINT_TIMEOUT_S + MINT_LEDGER_MARGIN_S,
        )
        self._held.append(mint)
        return mint

    def _wake_all(self) -> None:
        for woken in self._queue:
            woken.set()

    def _prune(self, now: float) -> None:
        self._held = [mint for mint in self._held if mint.expires_at > now]

    def _still_running(self, request_key: str, *, spec_id: str, now: float) -> ToolRefusal | None:
        for mint in self._held:
            if mint.request_key == request_key:
                return ToolRefusal.mint_still_running(
                    spec_id=spec_id,
                    started_s_ago=now - mint.started_at,
                    retry_after_s=mint.wait_s(now),
                )
        return None

    def _slots_full(self, now: float, *, limit: int, ahead: int) -> ToolRefusal:
        """The refusal of a call that found no slot, which says whether a held POST is
        still open (`HeldMint.post_open`): a mint is then in flight and its answer may
        free a slot, where otherwise every held mint got no answer. `ahead` counts the
        calls queued before it that the slots freeing within its wait go to, and is 0 when every slot
        is held by a mint that keeps it past the wait. Its wait is the soonest a held
        slot may free, which is after `now` for every mint left once the ledger is
        pruned, or `_MIN_RETRY_AFTER_S` when no mint is held and the free slots went to
        the calls ahead."""
        self._prune(now)
        waits = [mint.wait_s(now) for mint in self._held]
        return ToolRefusal.mint_slots_full(
            limit=limit,
            retry_after_s=min(waits) if waits else _MIN_RETRY_AFTER_S,
            waiting_ahead=ahead,
            post_open=any(mint.post_open(now) for mint in self._held),
        )
