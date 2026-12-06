import asyncio
import contextlib
import time

import pytest
from data_mcp.get_data.ledger import MINT_LEDGER_MARGIN_S, HeldMint, MintLedger
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.upstream.deadline import UPSTREAM_SYNC_MINT_TIMEOUT_S


async def _admit(
    ledger: MintLedger, key: str, *, now: float, limit: int = 1
) -> HeldMint | ToolRefusal | None:
    """`admit_within` at `now` with no wait: a slot if one is free, else the refusal."""
    return await ledger.admit_within(
        request_key=key,
        spec_id="spec_" + "a" * 32,
        answer_by=now + 35.0,
        limit=limit,
        max_waiting=9,
        wait_s=0.0,
        clock=lambda: now,
    )


async def test_a_full_ledger_waits_for_a_running_post_until_it_must_have_ended() -> None:
    """While the held mint's POST may still be waiting, its slot may free as soon as
    apis answers, so the wait runs to the end of that POST's deadline."""
    ledger = MintLedger()
    assert isinstance(await _admit(ledger, "a", now=0.0), HeldMint)

    refused = await _admit(ledger, "b", now=10.0)

    assert isinstance(refused, ToolRefusal)
    assert refused.retry_after_s == 25.0


async def test_an_answered_mint_frees_its_slot_at_once() -> None:
    ledger = MintLedger()
    held = await _admit(ledger, "a", now=0.0)
    assert isinstance(held, HeldMint)

    ledger.answered(held)

    assert isinstance(await _admit(ledger, "a", now=1.0), HeldMint)


async def test_an_unanswered_mint_holds_its_slot_past_dfo_apis_own_timeout() -> None:
    """apis' rendering and store writes after the fetch its timeout bounds can run a
    few seconds past it, so the slot stays held for that margin too."""
    ledger = MintLedger()
    await _admit(ledger, "a", now=0.0)

    still_held = await _admit(ledger, "a", now=UPSTREAM_SYNC_MINT_TIMEOUT_S)

    assert isinstance(still_held, ToolRefusal)

    freed = await _admit(ledger, "a", now=UPSTREAM_SYNC_MINT_TIMEOUT_S + MINT_LEDGER_MARGIN_S)

    assert isinstance(freed, HeldMint)


async def _admit_within(
    ledger: MintLedger, key: str, *, now: float, wait_s: float, max_waiting: int = 9
) -> HeldMint | ToolRefusal | None:
    async with asyncio.timeout(5.0):
        return await ledger.admit_within(
            request_key=key,
            spec_id="spec_" + "a" * 32,
            answer_by=now + 35.0,
            limit=1,
            max_waiting=max_waiting,
            wait_s=wait_s,
            clock=lambda: now,
        )


async def test_a_full_ledger_admits_a_waiting_mint_once_a_running_post_is_answered() -> None:
    ledger = MintLedger()
    held = await _admit(ledger, "a", now=0.0)
    assert isinstance(held, HeldMint)

    waiting = asyncio.create_task(_admit_within(ledger, "b", now=1.0, wait_s=10.0))
    await asyncio.sleep(0.05)
    assert not waiting.done()
    ledger.answered(held)

    assert isinstance(await waiting, HeldMint)


@pytest.mark.parametrize(
    ("key", "now"),
    [
        pytest.param("b", 40.0, id="every_held_post_has_ended"),
        pytest.param("a", 1.0, id="repeat_of_a_held_request"),
    ],
)
async def test_admit_within_refuses_at_once_when_no_answer_can_free_the_slot(
    key: str, now: float
) -> None:
    """A slot whose POST ended frees only when its window ends, and a repeat would
    start the same work twice, so neither waits."""
    ledger = MintLedger()
    await _admit(ledger, "a", now=0.0)

    async with asyncio.timeout(0.5):
        refused = await _admit_within(ledger, key, now=now, wait_s=10.0)

    assert isinstance(refused, ToolRefusal)


async def test_admit_within_refuses_once_its_wait_ends() -> None:
    ledger = MintLedger()
    await _admit(ledger, "a", now=0.0)

    refused = await _admit_within(ledger, "b", now=1.0, wait_s=0.05)

    assert isinstance(refused, ToolRefusal)
    assert not ledger._queue


async def test_a_call_behind_the_most_calls_that_may_wait_refuses_at_once() -> None:
    """With the one slot held by an open POST and two calls already waiting, a third
    refuses at once, naming the two ahead, and the two keep waiting."""
    ledger = MintLedger()
    assert isinstance(await _admit(ledger, "a", now=0.0), HeldMint)
    waiting = [
        asyncio.create_task(_admit_within(ledger, key, now=1.0, wait_s=10.0, max_waiting=2))
        for key in ("b", "c")
    ]
    await asyncio.sleep(0.01)

    async with asyncio.timeout(0.5):
        refused = await _admit_within(ledger, "d", now=1.0, wait_s=10.0, max_waiting=2)

    assert isinstance(refused, ToolRefusal)
    assert refused.fix == {
        "service": "dfo-apis",
        "limit": 1,
        "post_open": True,
        "waiting_ahead": 2,
    }
    assert len(ledger._queue) == 2
    for task in waiting:
        task.cancel()
    await asyncio.gather(*waiting, return_exceptions=True)


async def test_calls_joining_an_open_post_count_among_the_calls_that_may_wait() -> None:
    """A call joining the open POST of its own request holds an in-flight slot as a
    queued call does, so with one joining and one queued under a cap of two, a third
    call refuses at once, whether it would queue or join."""
    ledger = MintLedger()
    assert isinstance(await _admit(ledger, "a", now=0.0), HeldMint)
    with ledger.joining(max_waiting=2) as joined:
        assert joined
        queued = asyncio.create_task(
            _admit_within(ledger, "b", now=1.0, wait_s=10.0, max_waiting=2)
        )
        await asyncio.sleep(0.01)

        async with asyncio.timeout(0.5):
            refused = await _admit_within(ledger, "c", now=1.0, wait_s=10.0, max_waiting=2)
        with ledger.joining(max_waiting=2) as second_joined:
            assert not second_joined

    assert isinstance(refused, ToolRefusal)
    assert refused.fix["waiting_ahead"] == 1
    assert not queued.done()
    queued.cancel()
    await asyncio.gather(queued, return_exceptions=True)


async def test_a_post_that_ends_unanswered_stops_the_wait_on_it() -> None:
    """Once the one open POST has ended with no answer, nothing frees its slot before
    its window ends, so the waiting call refuses at once."""
    ledger = MintLedger()
    held = await _admit(ledger, "a", now=0.0)
    assert isinstance(held, HeldMint)

    waiting = asyncio.create_task(_admit_within(ledger, "b", now=1.0, wait_s=10.0))
    await asyncio.sleep(0.05)
    ledger.post_ended(held)

    async with asyncio.timeout(1.0):
        refused = await waiting
    assert isinstance(refused, ToolRefusal)
    assert refused.retry_after_s == pytest.approx(124.0)


async def test_a_waiting_mint_takes_the_slot_an_abandoned_mint_frees_as_its_window_ends() -> None:
    ledger = MintLedger()
    abandoned = await _admit(ledger, "a", now=0.0)
    assert isinstance(abandoned, HeldMint)
    ledger.post_ended(abandoned)
    expires_at = UPSTREAM_SYNC_MINT_TIMEOUT_S + MINT_LEDGER_MARGIN_S
    started = asyncio.get_running_loop().time()

    def clock() -> float:
        return expires_at - 0.05 + (asyncio.get_running_loop().time() - started)

    async with asyncio.timeout(1.0):
        admitted = await ledger.admit_within(
            request_key="b",
            spec_id="spec_" + "a" * 32,
            answer_by=clock() + 35.0,
            limit=1,
            max_waiting=9,
            wait_s=5.0,
            clock=clock,
        )

    assert isinstance(admitted, HeldMint)


async def test_a_freed_slot_goes_to_the_oldest_waiting_mint() -> None:
    """A call that arrives as the slot frees queues behind the one already waiting."""
    ledger = MintLedger()
    held = await _admit(ledger, "a", now=0.0)
    assert isinstance(held, HeldMint)
    oldest = asyncio.create_task(_admit_within(ledger, "b", now=1.0, wait_s=10.0))
    await asyncio.sleep(0.05)

    ledger.answered(held)
    newest = await _admit_within(ledger, "c", now=1.0, wait_s=0.1)

    assert isinstance(newest, ToolRefusal)
    assert isinstance(await oldest, HeldMint)


async def _monotonic_admit(
    ledger: MintLedger, key: str, *, window_left_s: float, post_open: bool
) -> HeldMint:
    """A mint held on `time.monotonic`'s clock whose window ends `window_left_s` from
    now, with its POST open or ended."""
    now = time.monotonic()
    window_s = UPSTREAM_SYNC_MINT_TIMEOUT_S + MINT_LEDGER_MARGIN_S
    started_at = now - window_s + window_left_s
    held = await ledger.admit_within(
        request_key=key,
        spec_id="spec_" + "a" * 32,
        answer_by=now + 30.0,
        limit=9,
        max_waiting=9,
        wait_s=0.0,
        clock=lambda: started_at,
    )
    assert isinstance(held, HeldMint)
    if not post_open:
        ledger.post_ended(held)
    return held


def _monotonic_admit_within(
    ledger: MintLedger, key: str, *, limit: int, wait_s: float
) -> asyncio.Task[HeldMint | ToolRefusal | None]:
    return asyncio.create_task(
        ledger.admit_within(
            request_key=key,
            spec_id="spec_" + "a" * 32,
            answer_by=time.monotonic() + 30.0,
            limit=limit,
            max_waiting=9,
            wait_s=wait_s,
            clock=time.monotonic,
        )
    )


async def test_a_waiting_mint_takes_a_slot_whose_window_ends_while_another_post_is_open() -> None:
    """The call takes the slot an abandoned mint frees as its window ends, 0.3 s in,
    while another held POST stays open."""
    ledger = MintLedger()
    await _monotonic_admit(ledger, "a", window_left_s=0.3, post_open=False)
    await _monotonic_admit(ledger, "b", window_left_s=125.0, post_open=True)

    waiting = _monotonic_admit_within(ledger, "c", limit=2, wait_s=2.0)

    async with asyncio.timeout(1.0):
        assert isinstance(await waiting, HeldMint)


async def test_a_mint_behind_the_head_takes_a_slot_left_over_once_the_head_has_one() -> None:
    """Two windows end at once with two calls waiting, so each takes one, the second
    within its own 0.6 s wait."""
    ledger = MintLedger()
    await _monotonic_admit(ledger, "a", window_left_s=125.0, post_open=True)
    await _monotonic_admit(ledger, "b", window_left_s=0.3, post_open=False)
    await _monotonic_admit(ledger, "c", window_left_s=0.3, post_open=False)

    head = _monotonic_admit_within(ledger, "d", limit=3, wait_s=2.0)
    await asyncio.sleep(0.01)
    behind = _monotonic_admit_within(ledger, "e", limit=3, wait_s=0.6)

    async with asyncio.timeout(1.0):
        results = await asyncio.gather(head, behind)
    assert all(isinstance(result, HeldMint) for result in results)


async def test_a_mint_queued_behind_another_waits_out_its_wait() -> None:
    """The one slot that can free goes to the call ahead, but a slot taken that way
    often frees again, so the call behind it waits its whole wait before it refuses,
    naming the call ahead."""
    ledger = MintLedger()
    held = await _admit(ledger, "a", now=0.0)
    assert isinstance(held, HeldMint)
    ahead = asyncio.create_task(_admit_within(ledger, "b", now=1.0, wait_s=10.0))
    await asyncio.sleep(0.01)
    started = asyncio.get_running_loop().time()

    refused = await _admit_within(ledger, "c", now=1.0, wait_s=0.3)

    assert asyncio.get_running_loop().time() - started >= 0.29
    assert isinstance(refused, ToolRefusal)
    assert refused.code is ToolErrorCode.SERVICE_UNAVAILABLE
    assert refused.fix == {
        "service": "dfo-apis",
        "limit": 1,
        "post_open": True,
        "waiting_ahead": 1,
    }
    ahead.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await ahead


async def test_a_mint_no_slot_can_free_for_refuses_naming_no_calls_ahead() -> None:
    """The one slot is held by an unanswered mint whose window ends in 3 s. The call
    ahead waits for it, and a call behind with a 1 s wait refuses at once: no slot frees
    within its wait, whatever the queue, so the refusal names no calls ahead."""
    ledger = MintLedger()
    await _monotonic_admit(ledger, "a", window_left_s=3.0, post_open=False)
    ahead = _monotonic_admit_within(ledger, "b", limit=1, wait_s=10.0)
    await asyncio.sleep(0.01)
    started = time.monotonic()

    refused = await _monotonic_admit_within(ledger, "c", limit=1, wait_s=1.0)

    assert time.monotonic() - started < 0.5
    assert isinstance(refused, ToolRefusal)
    assert refused.code is ToolErrorCode.SERVICE_UNAVAILABLE
    assert refused.fix == {"service": "dfo-apis", "limit": 1, "post_open": False}
    assert refused.retry_after_s == pytest.approx(3.0, abs=0.1)
    ahead.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await ahead


async def test_a_mint_holds_its_slot_for_the_window_from_the_moment_its_body_is_written() -> None:
    """apis starts its mint timer when the body arrives, so a POST that waited 20 s
    before its body went out keeps its slot until 20 s plus the window."""
    ledger = MintLedger()
    window_s = UPSTREAM_SYNC_MINT_TIMEOUT_S + MINT_LEDGER_MARGIN_S
    held = await _admit(ledger, "a", now=0.0)
    assert isinstance(held, HeldMint)
    ledger.written(held, now=20.0)
    ledger.post_ended(held)

    still_held = await _admit(ledger, "b", now=window_s + 10.0)
    freed = await _admit(ledger, "b", now=window_s + 20.0)

    assert isinstance(still_held, ToolRefusal)
    assert isinstance(freed, HeldMint)


async def test_a_waiting_mint_stops_waiting_once_a_post_of_its_request_is_open() -> None:
    """A call waiting for a slot ends its wait when a POST of the same request opens
    and `wake_waiters` is called, returning `None` so its caller joins that POST."""
    ledger = MintLedger()
    assert isinstance(await _admit(ledger, "a", now=0.0), HeldMint)
    open_posts: set[str] = set()

    waiting = asyncio.create_task(
        ledger.admit_within(
            request_key="b",
            spec_id="spec_" + "a" * 32,
            answer_by=35.0,
            limit=1,
            max_waiting=9,
            wait_s=10.0,
            clock=lambda: 1.0,
            join_open=lambda: "b" in open_posts,
        )
    )
    await asyncio.sleep(0.01)
    open_posts.add("b")
    ledger.wake_waiters()

    async with asyncio.timeout(1.0):
        assert await waiting is None


async def test_a_wait_that_runs_out_names_whether_the_holding_post_is_open() -> None:
    """The refusal's `fix` says a mint is in flight while the held POST is open, and
    says the held mint got no answer once its POST has ended, with no call ahead in
    either case."""
    refusals = {}
    for post_open in (True, False):
        ledger = MintLedger()
        held = await _admit(ledger, "a", now=0.0)
        assert isinstance(held, HeldMint)
        if not post_open:
            ledger.post_ended(held)
        # The window ends after the wait, so a post-ended mint still refuses on the wait.
        refusals[post_open] = await _admit_within(ledger, "b", now=1.0, wait_s=0.05)

    for post_open, refused in refusals.items():
        assert isinstance(refused, ToolRefusal)
        assert refused.fix["post_open"] is post_open
    assert "in flight" in refusals[True].message
    assert "got no answer" in refusals[False].message


@pytest.mark.parametrize(
    ("queued_behind_full_slots", "admitted"),
    [
        pytest.param(True, False, id="waiter_resumes_after_its_deadline"),
        pytest.param(False, True, id="free_slot_on_the_first_pass"),
    ],
)
async def test_a_call_resumed_past_its_deadline_is_refused_even_if_a_slot_freed(
    queued_behind_full_slots: bool, admitted: bool
) -> None:
    """A waiter whose `answer_by` passed while it slept takes no slot a late release
    frees; a call that finds a slot free on its first pass is admitted at once."""
    ledger = MintLedger()
    clock = [0.0]
    held = HeldMint(request_key="a", started_at=0.0, answer_by=100.0, expires_at=1_000.0)
    if queued_behind_full_slots:
        ledger._held.append(held)

    waiting = asyncio.create_task(
        asyncio.wait_for(
            ledger.admit_within(
                request_key="b",
                spec_id="spec_" + "a" * 32,
                answer_by=5.0,
                limit=1,
                max_waiting=9,
                wait_s=60.0,
                clock=lambda: clock[0],
            ),
            timeout=5.0,
        )
    )
    await asyncio.sleep(0)
    if queued_behind_full_slots:
        assert not waiting.done()
        clock[0] = 6.0
        ledger.release(held)

    result = await waiting

    assert isinstance(result, HeldMint) is admitted
    assert isinstance(result, ToolRefusal) is not admitted
    assert len(ledger._held) == int(admitted)
