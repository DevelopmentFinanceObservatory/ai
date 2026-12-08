"""Work that concurrent callers share while it runs, and a bounded wait on work that
runs on past it.

`SingleFlight` holds the work running now under each key: the first caller to miss
starts it, and every caller that asks for the same key while it runs joins it. Each
caller waits through `asyncio.shield`, so a caller that goes away leaves the work to
the others. The work leaves the map in the step that ends it, so the next caller
after it starts afresh; a result worth keeping is kept by the work itself, in a
cache its callers read before they join. Every failure goes to the owner's
`on_failure` once, as the work ends, whether or not a caller still waits on it.
While the process lifecycle's gate is shut (`common.service.lifecycle.LIFECYCLE`) no
work starts or is joined under any key; the lifecycle keeps every task and its
shutdown ends it. `cancel_all` ends the work of one flight.

`wait_within` waits for a task up to a bound and leaves it running past the bound,
for a caller whose own time ends before the work does. A caller that awaits the result
of work the lifecycle keeps waits through it: `join`, Jev's next-move line
(`common.moves.jev.PendingLine.line`) and the chart's reads before a write
(`harness.public_mcp.tools.chart.readers.in_time`). A caller whose work ends cancelled
while its own task is not being cancelled raises `FlightClosedError` (`cancelled_work`)
from it, never a bare `CancelledError`. data-mcp's mint POSTs are waited on with
`asyncio.wait` (`data_mcp.get_data.mint._OpenPost.wait` and `posted_in_background`),
which read a cancelled POST themselves.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
from collections.abc import Callable, Coroutine, Iterator, Mapping
from typing import Any

from common.service.lifecycle import LIFECYCLE


class FlightClosedError(RuntimeError):
    """`SingleFlight.start` or `join` while the process lifecycle's gate is shut, or a
    wait (`wait_within`, and so `join`) whose work ended cancelled while the caller
    waited on it and the caller's own task is not being cancelled (`cancelled_work`):
    the lifecycle's shutdown, `cancel_all` or another holder cancelled it. Each caller
    answers its own caller as the caller already expects."""

    def __init__(self, *, cancelled_work: bool = False) -> None:
        super().__init__()
        self.cancelled_work = cancelled_work


class SingleFlight[K, T](Mapping[K, asyncio.Task[T]]):
    """The work running now under each key, which concurrent callers share. Each
    caller's wait is shielded; the work leaves the map in the step that ends it; its
    failure is read as it ends and passed to `on_failure`, when one is given, once,
    whether or not a caller still waits on it.

    Read as a mapping from key to the task running the work. The work leaves it as it
    ends; otherwise only `start`, `join` and `cancel_all` change it. While the process
    lifecycle's gate is shut, `start` and `join` raise `FlightClosedError`. A task
    `cancel_all` cancelled leaves the map at once; the lifecycle holds it until it ends.
    """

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
        """The task running the work under `key`, started from `work` when none is.

        When work under `key` is running, its task is returned and neither `work` nor
        `context` is called, so a joiner builds no coroutine and no context and
        evaluates none of their arguments. Otherwise `context()` is called first, so
        a factory that raises leaves no coroutine built, and then `work()`, here in
        the caller, so its arguments are read in the caller's context; only the
        coroutine's body runs in the context `context()` built (the caller's own,
        copied, when `context` is `None`).

        The task is kept by the process lifecycle (`common.service.lifecycle.LIFECYCLE`),
        whose shutdown ends it.

        Raises:
            FlightClosedError: The process lifecycle's gate is shut, checked before the
                map is read; neither `work` nor `context` is called.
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
        """The outcome of the work under `key`, started as `start` starts it and
        awaited through `wait_within` for up to `seconds` (no bound for `None`), so
        the work runs on past the bound and past a caller that goes away.

        Raises:
            FlightClosedError: As `start` raises it, or with `cancelled_work` when the
                work ended cancelled while the caller waited (the lifecycle's shutdown
                or `cancel_all` cancelled it) and the caller's own task is not being
                cancelled.
            TimeoutError: `seconds` passed first.
            asyncio.CancelledError: The caller's own task is being cancelled.
            BaseException: Whatever the work raised.
        """
        return await wait_within(self.start(key, work, context=context), seconds)

    def cancel_all(self) -> None:
        """Cancel every task running and forget it, so the next caller of each key
        starts afresh. A caller of `join` still waiting on one raises
        `FlightClosedError`, unless its own task is being cancelled; a caller awaiting
        a task from `start` some other way gets `CancelledError`."""
        for task in self._tasks.values():
            task.cancel()
        self._tasks.clear()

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
        # Read as it ends, so asyncio reports no failure left unretrieved, and
        # reported here once: a caller still waiting may be cancelled before the
        # failure reaches it. Work whose own nested `start` met the shut gate did not
        # fail, and is not reported.
        exc = task.exception()
        if (
            exc is not None
            and self._on_failure is not None
            and not isinstance(exc, FlightClosedError)
        ):
            self._on_failure(key, exc)


async def wait_within[T](task: asyncio.Future[T], seconds: float | None) -> T:
    """`task`'s result, or `TimeoutError` after `seconds` (no bound for `None`),
    leaving `task` running.

    It runs in the caller's task, so `asyncio.timeout` cancels that task and raises
    into the caller's own `except`, and a cancellation of the caller leaves `task`
    running too (`asyncio.shield`).

    Raises:
        TimeoutError: `seconds` passed first.
        FlightClosedError: With `cancelled_work`, when `task` ended cancelled and the
            caller's own task is not being cancelled.
        asyncio.CancelledError: The caller's own task is being cancelled.
        BaseException: Whatever `task` raised.
    """
    try:
        async with asyncio.timeout(seconds):
            return await asyncio.shield(task)
    except asyncio.CancelledError:
        # `task` ended cancelled under a caller no one is cancelling: only its holders
        # cancel it (the lifecycle's shutdown, `cancel_all`), and the caller gets a
        # typed error its `except Exception` and its owner's mapping read.
        caller = asyncio.current_task()
        if task.cancelled() and caller is not None and not caller.cancelling():
            raise FlightClosedError(cancelled_work=True) from None
        raise
