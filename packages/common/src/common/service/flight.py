"""Work that concurrent callers share while it runs, and a bounded wait on it.

A caller that goes away leaves the work to the others. The work leaves the map as it ends, so a
result worth keeping is cached by the work itself. Nothing starts or is joined while the process
lifecycle's gate is shut.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
from collections.abc import Callable, Coroutine, Iterator, Mapping
from typing import Any

from common.service.lifecycle import LIFECYCLE


class FlightClosedError(RuntimeError):
    """The lifecycle's gate is shut, or the work ended cancelled while the caller's task was not
    being cancelled. Callers get this and never a bare `CancelledError`.
    """

    def __init__(self, *, cancelled_work: bool = False) -> None:
        super().__init__()
        self.cancelled_work = cancelled_work


class SingleFlight[K, T](Mapping[K, asyncio.Task[T]]):
    """`on_failure` gets each failure once, whether or not a caller still waits."""

    def __init__(self, *, on_failure: Callable[[K, BaseException], None] | None) -> None:
        self._tasks: dict[K, asyncio.Task[T]] = {}
        self._on_failure = on_failure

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
        """A joiner calls neither `work` nor `context`. `context()` is called first, so a factory
        that raises leaves no coroutine built. `work()` runs in the caller, so its arguments are
        read in the caller's context. Raises `FlightClosedError` while the lifecycle's gate is
        shut.
        """
        if not LIFECYCLE.admitting:
            raise FlightClosedError
        if (task := self._tasks.get(key)) is not None:
            return task
        made = None if context is None else context()
        coro = work()
        task = asyncio.create_task(self._run(key, coro), context=made)
        self._tasks[key] = task
        task.add_done_callback(functools.partial(self._ended, key, coro))
        return LIFECYCLE.keep(task)

    async def join(
        self,
        key: K,
        work: Callable[[], Coroutine[Any, Any, T]],
        *,
        context: Callable[[], contextvars.Context] | None = None,
        seconds: float | None = None,
    ) -> T:
        """The work runs on past the bound and past a caller that goes away.

        Raises `TimeoutError` after `seconds`, `FlightClosedError`, or whatever the work raised.
        """
        return await wait_within(self.start(key, work, context=context), seconds)

    def cancel_all(self) -> None:
        """A caller of `join` still waiting gets `FlightClosedError`."""
        for task in self._tasks.values():
            task.cancel()
        self._tasks.clear()

    async def _run(self, key: K, coro: Coroutine[Any, Any, T]) -> T:
        try:
            return await coro
        finally:
            self._forget(key, asyncio.current_task())

    def _forget(self, key: K, task: asyncio.Future[Any] | None) -> None:
        # A task `cancel_all` dropped can end after another under the same key began.
        if self._tasks.get(key) is task:
            del self._tasks[key]

    def _ended(self, key: K, coro: Coroutine[Any, Any, T], task: asyncio.Task[T]) -> None:
        # A task cancelled before its first step never entered `_run`, and nothing awaited its
        # coroutine.
        self._forget(key, task)
        coro.close()
        if task.cancelled():
            return
        # Read here so that asyncio reports no unretrieved failure, and because a waiting caller may
        # be cancelled first. Work whose nested `start` met the shut gate did not fail.
        exc = task.exception()
        if (
            exc is not None
            and self._on_failure is not None
            and not isinstance(exc, FlightClosedError)
        ):
            self._on_failure(key, exc)


async def wait_within[T](task: asyncio.Future[T], seconds: float | None) -> T:
    """`task`'s result, or `TimeoutError` after `seconds`, leaving `task` running.

    Cancelling the caller leaves it running too. Raises `FlightClosedError` when `task` ended
    cancelled and the caller's task is not being cancelled.
    """
    try:
        async with asyncio.timeout(seconds):
            return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Only its holders cancel `task`, so the caller gets a typed error that its `except
        # Exception` reads.
        caller = asyncio.current_task()
        if task.cancelled() and caller is not None and not caller.cancelling():
            raise FlightClosedError(cancelled_work=True) from None
        raise
