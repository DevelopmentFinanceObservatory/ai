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
