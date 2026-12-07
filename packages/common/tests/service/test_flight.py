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


@pytest.mark.parametrize(
    ("given", "caller", "reported"),
    [
        (False, "none", False),
        (True, "none", True),
        (True, "left", True),
        (True, "waiting", False),
        (True, "waiting_uncounted", True),
    ],
)
async def test_a_failure_is_read_as_it_ends_and_reported_when_no_caller_waits(
    given: bool, caller: str, reported: bool, unretrieved: list[dict[str, Any]]
) -> None:
    """A work that fails is read as it ends, so the loop reports no exception left
    unretrieved. Its failure reaches `on_failure`, once, only when no caller waits on
    it through `join`: one still waiting raises it instead. A caller of
    `start_and_wait` is not counted, so its failure is reported as well as raised."""
    failures: list[tuple[str, BaseException]] = []
    flight: SingleFlight[str, str] = SingleFlight(
        on_failure=(lambda key, exc: failures.append((key, exc))) if given else None
    )
    release = asyncio.Event()

    async def work() -> str:
        await release.wait()
        raise RuntimeError("failed")

    task = flight.start("k", work)
    joined = [
        asyncio.ensure_future(
            flight.start_and_wait("k", work, seconds=None)
            if caller == "waiting_uncounted"
            else flight.join("k", work)
        )
        for _ in range(caller != "none")
    ]
    await asyncio.sleep(0)
    if caller == "left":
        joined[0].cancel()
        await asyncio.gather(*joined, return_exceptions=True)
    release.set()
    await _ended(task)
    if caller.startswith("waiting"):
        with pytest.raises(RuntimeError):
            await joined[0]
    del task, joined
    gc.collect()

    assert unretrieved == []
    assert [(key, str(exc)) for key, exc in failures] == ([("k", "failed")] if reported else [])


async def test_a_failure_whose_only_caller_is_cancelled_as_it_fails_is_reported() -> None:
    """A caller cancelled in the loop iteration its work fails in, after the work ended,
    is no longer waiting: the failure reaches `on_failure`."""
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
    release.set()
    # The work runs ahead of this task in the next iteration and fails; this task then
    # cancels the caller before the work's done callbacks run.
    await asyncio.sleep(0)
    assert task.done()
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


async def test_a_closed_flight_starts_no_work_until_it_reopens() -> None:
    """`aclose` closes the flight: `start` and `join` raise `FlightClosedError` and call
    neither `work` nor `context`, until `reopen`. `cancel_all` leaves it open."""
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
    await flight.aclose()
    with pytest.raises(FlightClosedError):
        flight.start("k", work, context=context)
    with pytest.raises(FlightClosedError) as joined:
        await flight.join("k", work, context=context)
    called_while_closed = list(called)
    flight.reopen()

    assert after_cancel_all == "done"
    assert called_while_closed == []
    assert not joined.value.cancelled_work
    assert (len(flight), flight._waiting) == (0, {})
    assert await flight.join("k", work) == "done"


async def test_aclose_ends_every_work_before_it_returns() -> None:
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)

    async def work() -> str:
        await asyncio.Event().wait()
        return "never"

    tasks = [flight.start(key, work) for key in ("a", "b")]
    await asyncio.sleep(0)
    await flight.aclose()

    assert all(task.cancelled() for task in tasks)
    assert len(flight) == 0


@pytest.mark.parametrize("caller", ["waiting", "cancelled"])
@pytest.mark.parametrize("ender", ["aclose", "cancel_all"])
@pytest.mark.parametrize("wait", ["join", "start_and_wait"])
async def test_a_caller_whose_work_the_flight_ends_meets_the_closed_flight(
    wait: str, ender: str, caller: str
) -> None:
    """`aclose` or `cancel_all` cancels the work a caller of `join` or `start_and_wait`
    waits on. A caller whose own task is not being cancelled raises `FlightClosedError`,
    as a caller after `aclose` does, marked `cancelled_work`; a caller that is itself
    being cancelled is cancelled."""
    flight: SingleFlight[str, str] = SingleFlight(on_failure=None)

    async def work() -> str:
        await asyncio.Event().wait()
        return "never"

    joined = asyncio.ensure_future(
        flight.join("k", work) if wait == "join" else flight.start_and_wait("k", work, seconds=9)
    )
    await asyncio.sleep(0)
    if caller == "cancelled":
        joined.cancel()
    if ender == "aclose":
        await flight.aclose()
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
