"""The process's one gate to shared work, and the owner of every task that outlives its caller.

It is per process because the work it gates is in module globals that every app shares. A service
lifespan closes it before any store or client, so kept tasks end while those are still open. It
starts open at import, so a script or a test with no lifespan is admitted.

An entry checks `admitting` before its first cache, map or in-flight lookup. A task that runs on
past its caller is handed to `keep`, and is awaited through `common.service.flight.wait_within`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Final, Literal

logger = logging.getLogger(__name__)

# Bounds every wait of the shutdown together. `harness.server.GRACEFUL_SHUTDOWN_S` adds it up
# against Cloud Run's 10 s.
SHUTDOWN_BUDGET_S: Final = 7.5


class Lifecycle:
    def __init__(self) -> None:
        self._state: Literal["open", "shut", "closed"] = "open"
        self._deadline: float | None = None
        self._kept: set[asyncio.Future[Any]] = set()
        self._drained: asyncio.Event | None = None

    @property
    def admitting(self) -> bool:
        return self._state == "open"

    def open(self) -> None:
        """Raises `RuntimeError` while a shutdown's drain is running."""
        if self._state == "shut":
            raise RuntimeError("a lifespan started while another one's shutdown drains")
        self._state = "open"
        self._deadline = None
        self._drained = None

    def shut(self) -> None:
        """Fixes the shutdown's deadline. Does nothing once the gate is shut or closed."""
        if self._state != "open":
            return
        self._state = "shut"
        self._deadline = asyncio.get_running_loop().time() + SHUTDOWN_BUDGET_S

    async def close(self) -> None:
        """Returns once no kept task runs or the deadline passes. A second call waits for the
        first's drain.
        """
        if self._state == "closed":
            return
        if self._drained is not None:
            await self._drained.wait()
            return
        self.shut()
        drained = self._drained = asyncio.Event()
        try:
            await self._drain()
        finally:
            self._state = "closed"
            drained.set()

    async def _drain(self) -> None:
        """The yield lets a task cancelled in the same loop step run its handler first, so what it
        keeps there is cancelled with the rest. A second cancel would cut a task's cleanup short.
        Each pass looks again, because an `asyncio.timeout` can take a cancellation back.
        """
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(0)
            running = self._running(loop)
            if not running:
                return
            self._cancel(running)
            done, _ = await asyncio.wait(
                running,
                timeout=max(self.deadline() - loop.time(), 0),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                left = self._running(loop)
                self._cancel(left)
                logger.error("%d kept task(s) still running at the shutdown deadline", len(left))
                return

    def _running(self, loop: asyncio.AbstractEventLoop) -> list[asyncio.Future[Any]]:
        return [task for task in self._kept if not task.done() and task.get_loop() is loop]

    @staticmethod
    def _cancel(tasks: list[asyncio.Future[Any]]) -> None:
        for task in tasks:
            if not (isinstance(task, asyncio.Task) and task.cancelling()):
                task.cancel()

    def keep[F: asyncio.Future[Any]](self, task: F) -> F:
        """Keep `task` from being collected mid-flight. Once a drain starts, `task` is cancelled at
        once.
        """
        if task.done():
            return task
        if self._state == "closed":
            logger.warning("work kept after the shutdown's drain ended is cancelled at once")
            task.cancel()
            return task
        self._kept.add(task)
        task.add_done_callback(self._kept.discard)
        if self._drained is not None:
            task.cancel()
        return task

    def deadline(self) -> float:
        """Before the gate shuts, `SHUTDOWN_BUDGET_S` from now, so that any wait is bounded."""
        if self._deadline is not None:
            return self._deadline
        return asyncio.get_running_loop().time() + SHUTDOWN_BUDGET_S

    def reset(self) -> None:
        """For tests only."""
        self._state = "open"
        self._deadline = None
        self._drained = None
        self._kept.clear()


LIFECYCLE = Lifecycle()
