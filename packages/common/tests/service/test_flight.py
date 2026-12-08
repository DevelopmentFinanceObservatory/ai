"""Tests for `common.service.flight`: `SingleFlight`'s map, sharing, forgetting and
failure reading, and `wait_within`'s bound."""

from __future__ import annotations

import asyncio
import contextvars
import gc
import warnings
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

import pytest
from common.service.flight import FlightClosedError, SingleFlight, wait_within
from common.service.lifecycle import LIFECYCLE

_RAN_IN: contextvars.ContextVar[str] = contextvars.ContextVar("_RAN_IN", default="")


@pytest.fixture
async def unretrieved() -> AsyncIterator[list[dict[str, Any]]]:
    """What the loop reports as never retrieved, checked after a `gc.collect()`."""
    reported: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        yield reported
    finally:
        loop.set_exception_handler(None)


async def _ended(task: asyncio.Future[Any]) -> None:
    await asyncio.wait({task})


@pytest.mark.parametrize(
    "ending", ["returns", "raises", "cancelled_while_running", "cancelled_before_it_ran"]
)
async def test_work_leaves_the_map_as_it_ends(ending: str) -> None:
    """However the work ends, its key is free for the next caller, and a work cancelled
    before it ran leaves no coroutine unawaited."""
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)
    started = asyncio.Event()

    async def work() -> str:
        started.set()
        if ending == "raises":
            raise RuntimeError("failed")
        if ending == "cancelled_while_running":
            await asyncio.Event().wait()
        return "done"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        task = flight.start("k", work)
        assert dict(flight) == {"k": task}
        if ending == "cancelled_before_it_ran":
            task.cancel()
        elif ending == "cancelled_while_running":
            await started.wait()
            task.cancel()
        await _ended(task)
        del task
        gc.collect()

    assert "k" not in flight
    assert len(flight) == 0
    assert [str(w.message) for w in caught] == []


@pytest.mark.parametrize("dropped", ["before_it_ran", "while_running"])
async def test_work_cancel_all_dropped_leaves_the_next_work_under_its_key(dropped: str) -> None:
    """`cancel_all` forgets every work at once, so a work started under the same key
    before the dropped one ends stays in the map when the dropped one ends."""
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)
    release = asyncio.Event()

    async def work() -> str:
        await release.wait()
        return "done"

    old = flight.start("k", work)
    if dropped == "while_running":
        await asyncio.sleep(0)
    flight.cancel_all()
    new = flight.start("k", work)
    await _ended(old)

    assert old.cancelled()
    assert flight["k"] is new
    release.set()
    assert await new == "done"
    assert "k" not in flight


@pytest.mark.parametrize("caller", ["none", "left", "waiting"])
@pytest.mark.parametrize("given", [False, True])
async def test_a_failure_is_read_as_it_ends_and_reported_once(
    given: bool, caller: str, unretrieved: list[dict[str, Any]]
) -> None:
    """A work that fails is read as it ends, so the loop reports no exception left
    unretrieved. Its failure reaches `on_failure`, when one is given, once, whether or
    not a caller still waits on it; a caller still waiting raises it too."""
    failures: list[tuple[str, BaseException]] = []
    flight: SingleFlight[str, str] = SingleFlight(
        on_failure=(lambda key, exc: failures.append((key, exc))) if given else None
    )
    release = asyncio.Event()

    async def work() -> str:
        await release.wait()
        raise RuntimeError("failed")

    task = flight.start("k", work)
    joined = [asyncio.ensure_future(flight.join("k", work)) for _ in range(caller != "none")]
    await asyncio.sleep(0)
    if caller == "left":
        joined[0].cancel()
        await asyncio.gather(*joined, return_exceptions=True)
    release.set()
    await _ended(task)
    if caller == "waiting":
        with pytest.raises(RuntimeError):
            await joined[0]
    del task, joined
    gc.collect()

    assert unretrieved == []
    assert [(key, str(exc)) for key, exc in failures] == ([("k", "failed")] if given else [])


@pytest.mark.parametrize("cancelled", ["before_its_wait_settles", "after_its_wait_settles"])
async def test_a_failure_whose_only_caller_is_cancelled_as_it_fails_is_reported(
    cancelled: str,
) -> None:
    """A caller cancelled in the loop iteration its work fails in, after the work ended,
    raises `CancelledError`, and the failure reaches `on_failure`: whether the cancel
    lands before its wait settles with the failure or after it settled and before the
    caller's next step, as the caller's own deadline expiring then does."""
    failures: list[tuple[str, BaseException]] = []
    flight: SingleFlight[str, str] = SingleFlight(
        on_failure=lambda key, exc: failures.append((key, exc))
    )
    release = asyncio.Event()

    async def work() -> str:
        await release.wait()
        raise RuntimeError("failed")

    caller = asyncio.ensure_future(flight.join("k", work))
    await asyncio.sleep(0)
    task = flight["k"]
    if cancelled == "after_its_wait_settles":
        # Runs after the callback that settles the caller's wait, which the caller's
        # `join` added before this one, and before the caller's next step.
        task.add_done_callback(lambda _: caller.cancel())
    release.set()
    # The work runs ahead of this task in the next iteration and fails, and this task
    # resumes before the work's done callbacks run.
    await asyncio.sleep(0)
    assert task.done()
    if cancelled == "before_its_wait_settles":
        caller.cancel()
    await asyncio.gather(caller, return_exceptions=True)

    assert caller.cancelled()
    assert [(key, str(exc)) for key, exc in failures] == [("k", "failed")]


async def test_callers_of_one_key_share_one_run_of_the_work() -> None:
    """A caller that finds the key running joins it: neither its `work` nor its
    `context` is called. The work runs in the context the first caller's builds."""
    flight: SingleFlight[str, tuple[str, str]] = SingleFlight(on_failure=None)
    release = asyncio.Event()
    built: list[str] = []

    async def run(name: str) -> tuple[str, str]:
        await release.wait()
        return name, _RAN_IN.get()

    def work(name: str) -> Callable[[], Coroutine[Any, Any, tuple[str, str]]]:
        def build() -> Coroutine[Any, Any, tuple[str, str]]:
            built.append(f"{name} work")
            return run(name)

        return build

    def context(name: str) -> Callable[[], contextvars.Context]:
        def build() -> contextvars.Context:
            built.append(f"{name} context")
            made = contextvars.copy_context()
            made.run(_RAN_IN.set, f"{name}'s context")
            return made

        return build

    first = asyncio.ensure_future(flight.join("k", work("first"), context=context("first")))
    second = asyncio.ensure_future(flight.join("k", work("second"), context=context("second")))
    await asyncio.sleep(0)
    release.set()

    assert await asyncio.gather(first, second) == [("first", "first's context")] * 2
    assert built == ["first context", "first work"]


async def test_a_context_that_cannot_be_built_starts_no_work() -> None:
    """`context()` is called before `work()`, so a context factory that raises leaves
    no coroutine built and none unawaited, and nothing in the map."""
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)
    called: list[str] = []

    async def run() -> str:
        return "never"

    def work() -> Coroutine[Any, Any, str]:
        called.append("work")
        return run()

    def context() -> contextvars.Context:
        raise RuntimeError("no context")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="no context"):
            flight.start("k", work, context=context)
        gc.collect()

    assert [str(w.message) for w in caught] == []
    assert called == []
    assert len(flight) == 0


async def test_a_caller_that_leaves_leaves_the_work_to_the_others() -> None:
    """Each caller waits through `asyncio.shield`, so cancelling one cancels only its
    wait."""
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)
    release = asyncio.Event()

    async def work() -> str:
        await release.wait()
        return "done"

    leaving = asyncio.ensure_future(flight.join("k", work))
    staying = asyncio.ensure_future(flight.join("k", work))
    await asyncio.sleep(0)
    leaving.cancel()
    await asyncio.gather(leaving, return_exceptions=True)
    release.set()

    assert leaving.cancelled()
    assert await staying == "done"


async def test_a_closed_lifecycle_starts_no_work_until_it_reopens() -> None:
    """Once the process lifecycle has closed, `start` and `join` raise
    `FlightClosedError` and call neither `work` nor `context`, until a lifespan opens
    it again. `cancel_all` leaves the flight working."""
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)
    called: list[str] = []

    async def run() -> str:
        return "done"

    def work() -> Coroutine[Any, Any, str]:
        called.append("work")
        return run()

    def context() -> contextvars.Context:
        called.append("context")
        return contextvars.copy_context()

    flight.cancel_all()
    after_cancel_all = await flight.join("k", work)
    called.clear()
    await LIFECYCLE.close()
    with pytest.raises(FlightClosedError):
        flight.start("k", work, context=context)
    with pytest.raises(FlightClosedError) as joined:
        await flight.join("k", work, context=context)
    called_while_closed = list(called)
    LIFECYCLE.open()

    assert after_cancel_all == "done"
    assert called_while_closed == []
    assert not joined.value.cancelled_work
    assert len(flight) == 0
    assert await flight.join("k", work) == "done"


async def test_a_shut_gate_starts_and_joins_nothing_and_reports_no_failure() -> None:
    """Once the process lifecycle's gate shuts, `start` and `join` raise
    `FlightClosedError` under a key whose work still runs, so no caller joins work the
    shutdown is ending. Work whose own nested `start` meets the shut gate ends on that
    error, which is no failure: `on_failure` is not called."""
    failures: list[BaseException] = []
    flight: SingleFlight[str, str] = SingleFlight(on_failure=lambda _key, exc: failures.append(exc))
    inner: SingleFlight[str, str] = SingleFlight(on_failure=None)
    gate_shut = asyncio.Event()

    async def nested() -> str:
        await gate_shut.wait()
        return await inner.join("inner", lambda: asyncio.sleep(0, "never"))

    running = flight.start("k", nested)
    LIFECYCLE.shut()
    with pytest.raises(FlightClosedError):
        flight.start("k", nested)
    with pytest.raises(FlightClosedError) as joined:
        await flight.join("k", nested)
    gate_shut.set()
    (ended,) = await asyncio.gather(running, return_exceptions=True)

    assert not joined.value.cancelled_work
    assert isinstance(ended, FlightClosedError)
    assert failures == []


async def test_the_lifecycle_close_ends_every_work_before_it_returns() -> None:
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)

    async def work() -> str:
        await asyncio.Event().wait()
        return "never"

    tasks = [flight.start(key, work) for key in ("a", "b")]
    await asyncio.sleep(0)
    await LIFECYCLE.close()

    assert all(task.cancelled() for task in tasks)
    assert len(flight) == 0


async def test_the_lifecycle_close_waits_for_work_cancel_all_cancelled() -> None:
    """A work `cancel_all` cancelled, still cleaning up after it left the map, holds the
    lifecycle's close until it ends, so nothing closes under it."""
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)
    cleaning = asyncio.Event()
    release = asyncio.Event()
    order: list[str] = []

    async def work() -> str:
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            order.append("work ended")
        return "never"

    async def close() -> None:
        await LIFECYCLE.close()
        order.append("closed")

    flight.start("k", work)
    await asyncio.sleep(0)
    flight.cancel_all()
    await cleaning.wait()
    later = asyncio.create_task(close())
    for _ in range(5):
        await asyncio.sleep(0)
    order.append("released")
    release.set()
    await later

    assert order == ["released", "work ended", "closed"]


@pytest.mark.parametrize("caller", ["waiting", "cancelled"])
@pytest.mark.parametrize("ender", ["cancel_all", "lifecycle"])
@pytest.mark.parametrize("seconds", [None, 9.0])
async def test_a_caller_whose_work_the_flight_ends_meets_the_closed_flight(
    seconds: float | None, ender: str, caller: str
) -> None:
    """`cancel_all` or the process lifecycle's shutdown cancels the work a caller of
    `join`, with or without a bound, waits on. A caller whose own task is not being
    cancelled raises `FlightClosedError`, as a caller after the gate shuts does, marked
    `cancelled_work`; a caller that is itself being cancelled is cancelled."""
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)

    async def work() -> str:
        await asyncio.Event().wait()
        return "never"

    joined = asyncio.ensure_future(flight.join("k", work, seconds=seconds))
    await asyncio.sleep(0)
    if caller == "cancelled":
        joined.cancel()
    if ender == "lifecycle":
        await LIFECYCLE.close()
    else:
        flight.cancel_all()
    (ended,) = await asyncio.gather(joined, return_exceptions=True)

    if caller == "cancelled":
        assert joined.cancelled()
        return
    assert isinstance(ended, FlightClosedError)
    assert ended.cancelled_work


@pytest.mark.parametrize("ending", ["in_time", "past_the_bound", "caller_cancelled"])
async def test_wait_within_leaves_the_task_running_past_the_wait(ending: str) -> None:
    """The task's result within the bound; past it `TimeoutError`, or the caller's own
    cancellation, with the task still running either way."""
    release = asyncio.Event()

    async def work() -> str:
        await release.wait()
        return "done"

    task = asyncio.ensure_future(work())
    waiter = asyncio.ensure_future(wait_within(task, 5.0 if ending != "past_the_bound" else 0.01))
    await asyncio.sleep(0)
    if ending == "in_time":
        release.set()
        assert await waiter == "done"
        return
    if ending == "past_the_bound":
        with pytest.raises(TimeoutError):
            await waiter
    else:
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

    assert not task.done()
    release.set()
    assert await task == "done"


@pytest.mark.parametrize("seconds", [None, 5.0], ids=["unbounded", "bounded"])
async def test_wait_within_work_another_cancels_raises_flight_closed(
    seconds: float | None,
) -> None:
    """Work cancelled by anything but the waiting caller, such as the lifecycle's drain
    ending kept work, raises `FlightClosedError` with `cancelled_work` into a caller
    whose own task is not being cancelled."""
    task = asyncio.ensure_future(asyncio.Event().wait())
    waiter = asyncio.ensure_future(wait_within(task, seconds))
    await asyncio.sleep(0)

    task.cancel()
    (ended,) = await asyncio.gather(waiter, return_exceptions=True)

    assert isinstance(ended, FlightClosedError)
    assert ended.cancelled_work
