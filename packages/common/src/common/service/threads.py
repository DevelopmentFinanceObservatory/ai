"""Synchronous calls a store runs on worker threads of its own, so it can wait for
every one still running before it closes the client they call through.

A store builds one `ThreadCalls` and runs each blocking client call through `run`.
`asyncio.to_thread` hides the `concurrent.futures.Future` it submits, so a store using
it cannot tell a cancelled call that never started from one still running on its
thread; `ThreadCalls` holds each future until it ends. A cancelled caller cancels a
call still queued, which then never runs, and leaves a running call running and held.
`close` stops new calls and waits for the held ones until a deadline.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import logging
import os
import threading
from collections.abc import Callable
from typing import Any


def _in_context[T](
    context: contextvars.Context, fn: Callable[..., T], args: tuple[object, ...]
) -> T:
    return context.run(fn, *args)


class StoreClosedError(RuntimeError):
    """A call to a store after its close began."""


class ThreadCalls:
    """The worker threads of one store, and the calls running on them."""

    def __init__(self, *, name: str, logger: logging.Logger) -> None:
        """Threads for the store `name`, as its log lines give it, which `close` logs
        on the store's own `logger`."""
        self._name = name
        self._logger = logger
        # asyncio's default executor size.
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=min(32, (os.cpu_count() or 1) + 4), thread_name_prefix=name
        )
        self._lock = threading.Lock()
        self._held: set[concurrent.futures.Future[Any]] = set()
        self._closing = False

    async def run[T](self, fn: Callable[..., T], *args: object) -> T:
        """`fn(*args)`, run on one of the store's worker threads in a copy of the
        caller's context.

        Raises:
            StoreClosedError: `close` has begun.
            BaseException: Whatever `fn` raised.
        """
        context = contextvars.copy_context()
        with self._lock:
            if self._closing:
                raise StoreClosedError(f"{self._name} is closed")
            future = self._executor.submit(_in_context, context, fn, args)
            self._held.add(future)
        future.add_done_callback(self._ended)
        return await asyncio.wrap_future(future)

    def _ended(self, future: concurrent.futures.Future[Any]) -> None:
        with self._lock:
            self._held.discard(future)

    async def close(self, *, until: float) -> int:
        """Refuse new calls, let queued ones run, and wait for every held call until
        `until` on the running loop's clock. Returns how many still run then. A call that
        still runs then and fails later is logged at WARNING on the store's logger."""
        with self._lock:
            self._closing = True
            held = list(self._held)
        self._executor.shutdown(wait=False)
        if not held:
            return 0
        self._logger.info(
            "%s: waiting for %d call(s) on worker threads before closing its client",
            self._name,
            len(held),
        )
        loop = asyncio.get_running_loop()
        done, left = await asyncio.wait(
            [asyncio.wrap_future(future) for future in held],
            timeout=max(until - loop.time(), 0),
        )
        # Each failure was its caller's to read; reading it here keeps asyncio from
        # reporting it as never retrieved.
        for ended in done:
            if not ended.cancelled():
                ended.exception()
        # No caller is left to read how a call still running ends: read it, and log a
        # failure, as it ends.
        for running in left:
            running.add_done_callback(self._ended_late)
        return len(left)

    def _ended_late(self, future: asyncio.Future[Any]) -> None:
        if not future.cancelled() and (exc := future.exception()) is not None:
            self._logger.warning(
                "%s: a call on a worker thread failed after the shutdown deadline",
                self._name,
                exc_info=exc,
            )
