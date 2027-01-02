"""Synchronous calls a store runs on worker threads, so it can wait for those still running before
it closes the client they call through.

`asyncio.to_thread` hides the `concurrent.futures.Future` it submits, so a store using it cannot
tell a cancelled call that never started from one still running on its thread.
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
    def __init__(self, *, name: str, logger: logging.Logger) -> None:
        self._name = name
        self._logger = logger
        # asyncio's default executor size.
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=min(32, (os.cpu_count() or 1) + 4), thread_name_prefix=name
        )
        self._lock = threading.Lock()
        self._held: set[concurrent.futures.Future[Any]] = set()
        # The future each call's caller awaits, which is cancelled when the caller stops waiting.
        self._callers: dict[concurrent.futures.Future[Any], asyncio.Future[Any]] = {}
        self._closing = False

    async def run[T](self, fn: Callable[..., T], *args: object) -> T:
        """`fn(*args)` on a worker thread, in a copy of the caller's context. Raises
        `StoreClosedError` once `close` has begun. A cancelled caller cancels a call still queued
        and leaves a running one running.
        """
        context = contextvars.copy_context()
        with self._lock:
            if self._closing:
                raise StoreClosedError(f"{self._name} is closed")
            future = self._executor.submit(_in_context, context, fn, args)
            self._held.add(future)
            waiting = self._callers[future] = asyncio.wrap_future(future)
        future.add_done_callback(self._ended)
        return await waiting

    def _ended(self, future: concurrent.futures.Future[Any]) -> None:
        with self._lock:
            self._held.discard(future)
            self._callers.pop(future, None)

    async def close(self, *, until: float) -> int:
        """Refuse new calls, let queued ones run, and wait for every call until `until` on the
        running loop's clock. Returns how many still run then.
        """
        with self._lock:
            self._closing = True
            held = list(self._held)
            callers = {future: self._callers.get(future) for future in held}
        self._executor.shutdown(wait=False)
        if not held:
            return 0
        self._logger.info(
            "%s: waiting for %d call(s) on worker threads before closing its client",
            self._name,
            len(held),
        )
        loop = asyncio.get_running_loop()
        waits = {asyncio.wrap_future(future): future for future in held}
        done, left = await asyncio.wait(waits, timeout=max(until - loop.time(), 0))
        # Each failure was its caller's to read. Reading it here keeps asyncio from reporting it as
        # never retrieved.
        for ended in done:
            if not ended.cancelled():
                ended.exception()
        # A failure after the deadline is read, so asyncio never reports it as never retrieved, and
        # is logged only when its caller had stopped waiting: a caller still waiting handles it.
        for running in left:
            caller = callers.get(waits[running])
            running.add_done_callback(lambda ended, caller=caller: self._ended_late(ended, caller))
        return len(left)

    def _ended_late(self, future: asyncio.Future[Any], caller: asyncio.Future[Any] | None) -> None:
        if future.cancelled() or (exc := future.exception()) is None:
            return
        if caller is not None and not caller.cancelled():
            return
        self._logger.warning(
            "%s: a call on a worker thread failed after the shutdown deadline",
            self._name,
            exc_info=exc,
        )
