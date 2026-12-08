"""Tests for `common.service.lifecycle`: the gate, the drain of kept tasks, its deadline,
and overlapping closes."""

from __future__ import annotations

import asyncio
import contextlib
import logging

import pytest
from common.service import lifecycle as lifecycle_module
from common.service.lifecycle import Lifecycle


async def _parked(started: asyncio.Event) -> None:
    started.set()
    await asyncio.Event().wait()


async def test_the_gate_opens_at_start_shuts_and_reopens_only_once_closed() -> None:
    lifecycle = Lifecycle()
    assert lifecycle.admitting

    lifecycle.shut()
    assert not lifecycle.admitting
    with pytest.raises(RuntimeError):
        lifecycle.open()

    await lifecycle.close()
    assert not lifecycle.admitting
    lifecycle.open()
    assert lifecycle.admitting


async def test_close_cancels_every_kept_task_and_one_kept_while_it_waits() -> None:
    """`close` cancels the kept tasks at once and waits for each, then for a task kept
    by one of them as it unwinds."""
    lifecycle = Lifecycle()
    started = asyncio.Event()
    later: list[asyncio.Task[None]] = []

    async def keeps_another_as_it_ends() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            later.append(lifecycle.keep(asyncio.create_task(_parked(asyncio.Event()))))

    first = lifecycle.keep(asyncio.create_task(_parked(started)))
    second = lifecycle.keep(asyncio.create_task(keeps_another_as_it_ends()))
    await started.wait()

    await lifecycle.close()

    assert [task.cancelled() for task in (first, second, *later)] == [True, True, True]


async def test_close_at_the_deadline_logs_what_still_runs_and_returns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A kept task that swallows its cancellation outlives the deadline: `close` logs
    ERROR with the count and returns, in the closed state."""
    monkeypatch.setattr(lifecycle_module, "SHUTDOWN_BUDGET_S", 0.0)
    lifecycle = Lifecycle()
    release = asyncio.Event()
    started = asyncio.Event()

    async def stubborn() -> None:
        started.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue

    task = lifecycle.keep(asyncio.create_task(stubborn()))
    await started.wait()

    with caplog.at_level(logging.ERROR, logger=lifecycle_module.logger.name):
        await lifecycle.close()

    assert [record.getMessage() for record in caplog.records] == [
        "1 kept task(s) still running at the shutdown deadline"
    ]
    assert not task.done()
    lifecycle.open()
    release.set()
    await task


async def test_a_second_close_waits_for_the_first_and_a_cancelled_close_still_closes() -> None:
    """A second `close` waits for the drain the first runs. The first, cancelled
    mid-drain, still ends in the closed state, so the next lifespan opens the gate."""
    lifecycle = Lifecycle()
    started = asyncio.Event()
    unwinding = asyncio.Event()
    unwind = asyncio.Event()

    async def slow_to_unwind() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            unwinding.set()
            await unwind.wait()

    task = lifecycle.keep(asyncio.create_task(slow_to_unwind()))
    await started.wait()
    first = asyncio.create_task(lifecycle.close())
    second = asyncio.create_task(lifecycle.close())
    await unwinding.wait()
    assert not (first.done() or second.done())

    first.cancel()
    await asyncio.gather(first, second, return_exceptions=True)
    lifecycle.open()

    assert (first.cancelled(), second.exception(), lifecycle.admitting) == (True, None, True)
    # The second close ran no drain of its own: the task was cancelled once.
    assert task.cancelling() == 1
    unwind.set()
    await asyncio.gather(task, return_exceptions=True)


def _finish(loop: asyncio.AbstractEventLoop, task: asyncio.Task[object]) -> None:
    with contextlib.suppress(asyncio.CancelledError):
        loop.run_until_complete(task)


async def test_close_leaves_a_task_kept_on_another_loop_alone() -> None:
    lifecycle = Lifecycle()
    other = asyncio.new_event_loop()
    try:
        foreign = lifecycle.keep(other.create_task(asyncio.Event().wait()))

        await lifecycle.close()

        assert (foreign.done(), foreign.cancelling()) == (False, 0)
        foreign.cancel()
        await asyncio.to_thread(_finish, other, foreign)
    finally:
        other.close()


async def test_reset_opens_the_gate_and_forgets_every_kept_task() -> None:
    lifecycle = Lifecycle()
    task = lifecycle.keep(asyncio.create_task(_parked(asyncio.Event())))
    lifecycle.shut()

    lifecycle.reset()
    await lifecycle.close()

    assert not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_close_lets_a_task_cancelled_in_its_own_step_unwind_and_ends_what_it_keeps() -> None:
    """A task cancelled in the step the close starts, as uvicorn cancels a request just
    before the lifespan shuts down, runs its unwind before the close returns, and work it
    keeps as it unwinds is ended with the rest."""
    lifecycle = Lifecycle()
    started = asyncio.Event()
    unwound: list[str] = []
    kept: list[asyncio.Task[None]] = []

    async def request() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            kept.append(lifecycle.keep(asyncio.create_task(_parked(asyncio.Event()))))
            unwound.append("request")
            raise

    caller = asyncio.create_task(request())
    await started.wait()

    caller.cancel()
    await lifecycle.close()

    assert unwound == ["request"]
    assert [task.cancelled() for task in kept] == [True]


async def test_a_task_kept_after_the_close_is_cancelled_at_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    lifecycle = Lifecycle()
    await lifecycle.close()

    with caplog.at_level(logging.WARNING, logger=lifecycle_module.logger.name):
        late = lifecycle.keep(asyncio.create_task(_parked(asyncio.Event())))
    for _ in range(2):
        await asyncio.sleep(0)
    ended = late.cancelled()
    late.cancel()

    assert ended
    assert [record.getMessage() for record in caplog.records] == [
        "work kept after the shutdown's drain ended is cancelled at once"
    ]


async def test_close_cancels_a_kept_task_whose_own_timeout_fired_as_the_drain_began(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timeout that fires in the step the drain looks at its tasks leaves the task
    looking cancelled; the timeout then takes the cancellation back and the task goes
    on, here to a second attempt. The drain still cancels it. The task takes the first
    cancellation back as `asyncio.timeout` does (`uncancel`). The budget only bounds a
    failing run."""
    monkeypatch.setattr(lifecycle_module, "SHUTDOWN_BUDGET_S", 2.0)
    lifecycle = Lifecycle()
    attempts: list[int] = []

    async def retrying() -> None:
        while True:
            attempts.append(len(attempts))
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                task = asyncio.current_task()
                assert task is not None
                if len(attempts) > 1 or task.uncancel():
                    raise

    task = lifecycle.keep(asyncio.create_task(retrying()))
    await asyncio.sleep(0)

    # The attempt's timeout fires: it cancels the task, in the step the drain begins.
    task.cancel()
    await lifecycle.close()

    assert task.cancelled()
    assert attempts == [0, 1]


async def _unwinds_slowly(release: asyncio.Event) -> None:
    """Takes its cancellation and waits for `release` before it ends."""
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        await release.wait()
        raise


async def test_close_at_the_deadline_cancels_and_counts_a_task_kept_during_its_last_wait(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A task kept while the drain waits on one that outlives the deadline is cancelled
    by the time `close` returns, and counted among those still running."""
    monkeypatch.setattr(lifecycle_module, "SHUTDOWN_BUDGET_S", 0.2)
    lifecycle = Lifecycle()
    release = asyncio.Event()
    stuck = lifecycle.keep(asyncio.create_task(_unwinds_slowly(release)))
    await asyncio.sleep(0)
    late: list[asyncio.Task[None]] = []

    async def keeps_while_the_drain_waits() -> None:
        for _ in range(3):
            await asyncio.sleep(0)
        started = asyncio.create_task(_unwinds_slowly(release))
        await asyncio.sleep(0)
        late.append(lifecycle.keep(started))

    keeper = asyncio.create_task(keeps_while_the_drain_waits())
    try:
        with caplog.at_level(logging.ERROR, logger=lifecycle_module.logger.name):
            await lifecycle.close()
        await keeper
        cancelled = [task.cancelling() > 0 for task in (stuck, *late)]
    finally:
        release.set()
        for task in (stuck, *late):
            task.cancel()
        await asyncio.gather(stuck, *late, return_exceptions=True)

    assert cancelled == [True, True]
    assert [record.getMessage() for record in caplog.records] == [
        "2 kept task(s) still running at the shutdown deadline"
    ]


async def test_close_at_the_deadline_cancels_a_task_whose_timeout_fired_as_the_drain_resumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timeout that fires in the loop step the drain resumes in leaves the task looking
    cancelled when the drain looks; the timeout then takes the cancellation back and the
    task retries. With no other kept task to end and wake the drain, the deadline still
    cancels it."""
    monkeypatch.setattr(lifecycle_module, "SHUTDOWN_BUDGET_S", 0.2)
    lifecycle = Lifecycle()
    attempts: list[int] = []

    async def retrying() -> None:
        while True:
            attempts.append(len(attempts))
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                task = asyncio.current_task()
                assert task is not None
                if len(attempts) > 1 or task.uncancel():
                    raise

    task = lifecycle.keep(asyncio.create_task(retrying()))
    await asyncio.sleep(0)
    # Queued ahead of the drain's resume from its first yield.
    asyncio.get_running_loop().call_soon(task.cancel)
    await lifecycle.close()
    for _ in range(3):
        await asyncio.sleep(0)
    ended = task.cancelled()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert ended
    assert attempts == [0, 1]
