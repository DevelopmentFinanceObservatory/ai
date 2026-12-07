"""Work that concurrent callers share while it runs, and a bounded wait on work that
runs on past it.

`SingleFlight` holds the work running now under each key: the first caller to miss
starts it, and every caller that asks for the same key while it runs joins it. Each
caller waits through `asyncio.shield`, so a caller that goes away leaves the work to
the others. The work leaves the map in the step that ends it, so the next caller
after it starts afresh; a result worth keeping is kept by the work itself, in a
cache its callers read before they join. A failure no caller is left waiting for
goes to the owner's `on_failure`, since nothing else would report it; a caller of
`start_and_wait` waits up to a bound and is never counted, for an owner that reports
every failure. `aclose` closes the flight as well as ending its work: no work starts
under any key until `reopen`, so none runs on what the owner closes after it. A
caller waiting on work that `aclose` or `cancel_all` ends learns the flight closed,
as a caller after `aclose` does.

`wait_within` waits for a task up to a bound and leaves it running past the bound,
for a caller whose own time ends before the work does.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import weakref
from collections.abc import Callable, Coroutine, Iterator, Mapping
from typing import Any


class FlightClosedError(RuntimeError):
    """A `SingleFlight` call on a flight `aclose` closed and nothing reopened, or a
    `join` or `start_and_wait` whose work `aclose` or `cancel_all` cancelled while the
    caller waited on it (`cancelled_work`). Its owner answers its own caller as the
    caller already expects."""

    def __init__(self, *, cancelled_work: bool = False) -> None:
        super().__init__()
        self.cancelled_work = cancelled_work


class SingleFlight[K, T](Mapping[K, asyncio.Task[T]]):
    """The work running now under each key, which concurrent callers share. Each
    caller's wait is shielded; the work leaves the map in the step that ends it; its
    failure is read as it ends, and passed to `on_failure`, when one is given, if no
    caller is waiting on the work through `join` by then. A caller of
    `start_and_wait`, or one that waits on a task from `start` some other way, is not
    counted, so its owner's `on_failure` sees every failure.

    Read as a mapping from key to the task running the work. Only `start`, `join`,
    `start_and_wait`, `cancel_all` and `aclose` change it. From `aclose` until
    `reopen`, the three that start work raise `FlightClosedError`; `cancel_all` leaves
    the flight open.
    """

    def __init__(self, *, on_failure: Callable[[K, BaseException], None] | None) -> None:
        self._tasks: dict[K, asyncio.Task[T]] = {}
        # The shielded wait of each caller of `join` on each task. A caller counts as
        # waiting while its wait is pending: cancelling the caller cancels its wait at
        # once, before its `join` returns.
        self._waiting: dict[asyncio.Task[T], list[asyncio.Future[T]]] = {}
        self._on_failure = on_failure
        self._closed = False
        # The tasks `cancel_all` cancelled, which a caller still waiting on one reads
        # once its wait wakes, after the task left the map.
        self._dropped: weakref.WeakSet[asyncio.Task[T]] = weakref.WeakSet()

    def __getitem__(self, key: K) -> asyncio.Task[T]:
        return self._tasks[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._tasks)

    def __len__(self) -> int:
        return len(self._tasks)

    def start(
        self,
        key: K,
        work: Callable[[], Coroutine[Any, Any, T]],
        *,
        context: Callable[[], contextvars.Context] | None = None,
    ) -> asyncio.Task[T]:
        """The task running the work under `key`, started from `work` when none is.

        When work under `key` is running, its task is returned and neither `work` nor
        `context` is called, so a joiner builds no coroutine and no context and
        evaluates none of their arguments. Otherwise `context()` is called first, so
        a factory that raises leaves no coroutine built, and then `work()`, here in
        the caller, so its arguments are read in the caller's context; only the
        coroutine's body runs in the context `context()` built (the caller's own,
        copied, when `context` is `None`).

        Raises:
            FlightClosedError: `aclose` closed the flight and `reopen` has not run;
                neither `work` nor `context` is called.
        """
        if self._closed:
            raise FlightClosedError
        if (task := self._tasks.get(key)) is not None:
            return task
        made = None if context is None else context()
        coro = work()
        task = asyncio.create_task(self._run(key, coro), context=made)
        self._tasks[key] = task
        task.add_done_callback(functools.partial(self._ended, key, coro))
        return task

    async def join(
        self,
        key: K,
        work: Callable[[], Coroutine[Any, Any, T]],
        *,
        context: Callable[[], contextvars.Context] | None = None,
    ) -> T:
        """The outcome of the work under `key`, started as `start` starts it, awaited
        through `asyncio.shield`, so a caller that goes away leaves it running. The
        caller counts as waiting until it has the outcome or is cancelled, and a
        failure that reaches a waiting caller is not passed to `on_failure`.

        Raises:
            FlightClosedError: As `start` raises it, or with `cancelled_work` when
                `aclose` or `cancel_all` cancelled the work while the caller waited and
                the caller's own task is not being cancelled.
            asyncio.CancelledError: The caller's own task is being cancelled, or the
                work ended cancelled by other means.
            BaseException: Whatever the work raised.
        """
        task = self.start(key, work, context=context)
        wait = asyncio.shield(task)
        self._waiting.setdefault(task, []).append(wait)
        try:
            return await wait
        except asyncio.CancelledError:
            self._raise_if_dropped(task)
            raise
        finally:
            waits = self._waiting[task]
            waits.remove(wait)
            if not waits:
                del self._waiting[task]

    async def start_and_wait(
        self,
        key: K,
        work: Callable[[], Coroutine[Any, Any, T]],
        *,
        seconds: float | None,
        context: Callable[[], contextvars.Context] | None = None,
    ) -> T:
        """The outcome of the work under `key`, started as `start` starts it and
        awaited through `wait_within` for up to `seconds` (no bound for `None`), so
        the work runs on past the bound and past a caller that goes away. The caller
        is never counted as waiting, so `on_failure` sees every failure, a failure
        this caller also raises included.

        Raises:
            FlightClosedError: As `join` raises it.
            TimeoutError: `seconds` passed first.
            asyncio.CancelledError: As `join` raises it.
            BaseException: Whatever the work raised.
        """
        task = self.start(key, work, context=context)
        try:
            return await wait_within(task, seconds)
        except asyncio.CancelledError:
            self._raise_if_dropped(task)
            raise

    def cancel_all(self) -> None:
        """Cancel every task running and forget it, so the next caller of each key
        starts afresh. A caller still waiting on one gets `FlightClosedError`, unless
        its own task is being cancelled."""
        for task in self._tasks.values():
            task.cancel()
            self._dropped.add(task)
        self._tasks.clear()

    async def aclose(self) -> None:
        """Close the flight, then cancel every task running, forget it, and wait for
        each to end, so no work, running or new, uses what its owner closes next. A
        caller waiting on the work gets `FlightClosedError`, or `CancelledError` when
        its own task is being cancelled."""
        self._closed = True
        tasks = list(self._tasks.values())
        self.cancel_all()
        await asyncio.gather(*tasks, return_exceptions=True)

    def reopen(self) -> None:
        """Let work start again after `aclose`, for an owner whose lifecycle starts
        again in the same process."""
        self._closed = False

    def _raise_if_dropped(self, task: asyncio.Task[T]) -> None:
        # A caller whose own task is not being cancelled meets `CancelledError` from
        # the work it waits on. When the flight cancelled that work, the caller gets
        # `FlightClosedError` instead.
        caller = asyncio.current_task()
        if (
            task.cancelled()
            and task in self._dropped
            and caller is not None
            and not caller.cancelling()
        ):
            raise FlightClosedError(cancelled_work=True) from None

    async def _run(self, key: K, coro: Coroutine[Any, Any, T]) -> T:
        try:
            return await coro
        finally:
            self._forget(key, asyncio.current_task())

    def _forget(self, key: K, task: asyncio.Future[Any] | None) -> None:
        # Only the task held under `key` removes it: a task `cancel_all` dropped can end
        # after another under the same key began.
        if self._tasks.get(key) is task:
            del self._tasks[key]

    def _ended(self, key: K, coro: Coroutine[Any, Any, T], task: asyncio.Task[T]) -> None:
        # A task cancelled before its first step never entered `_run`: forget it here,
        # and close its coroutine, which nothing awaited (a no-op once it ran).
        self._forget(key, task)
        coro.close()
        if task.cancelled():
            return
        # Read as it ends, since every caller may have stopped waiting by then. A
        # caller's wait settles in the shield's callback on the task, which `join`
        # added after `start` added this one, so a caller still waiting has a pending
        # wait here. A caller cancelled after the work ended, in the same iteration,
        # has a cancelled wait, though its `join` has not returned yet.
        exc = task.exception()
        waiting = any(not wait.done() for wait in self._waiting.get(task, ()))
        if exc is not None and self._on_failure is not None and not waiting:
            self._on_failure(key, exc)


async def wait_within[T](task: asyncio.Future[T], seconds: float | None) -> T:
    """`task`'s result, or `TimeoutError` after `seconds` (no bound for `None`),
    leaving `task` running.

    It runs in the caller's task, so `asyncio.timeout` cancels that task and raises
    into the caller's own `except`, and a cancellation of the caller leaves `task`
    running too (`asyncio.shield`).

    Raises:
        TimeoutError: `seconds` passed first.
        BaseException: Whatever `task` raised.
    """
    async with asyncio.timeout(seconds):
        return await asyncio.shield(task)
