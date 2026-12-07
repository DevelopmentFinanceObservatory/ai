"""The process's one lifecycle: the gate every entry to shared work checks, and the
owner of every task that outlives the caller that started it.

`LIFECYCLE` is per process, as the work it gates is: the open mint POSTs, the
statistics tables, the store holders and data-mcp's `FastMCP` object are module
globals every app in the process shares. Each service lifespan opens it as it starts
(`open`) and closes it first as it shuts down (`close`), so the first lifespan to shut
down drains every kept task before any lifespan closes a store or a client.

States:

- open: the gate admits work. It starts open at import, so code run with no lifespan,
  such as a unit test or a script, is admitted.
- shut: from `shut` until `close` has ended every kept task. Entries refuse.
- closed: the drain has ended. Entries refuse until a lifespan opens it again.

An entry checks `admitting` in its first statement, before any cache, map or
in-flight lookup, and answers closed when it is false. A task that runs on past its
caller is handed to `keep`, so nothing collects it mid-flight and `close` ends it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Final, Literal

logger = logging.getLogger(__name__)

# Seconds from the gate shutting to the end of the shutdown's last wait: the drain of
# kept tasks, and each store's wait for its worker threads.
SHUTDOWN_BUDGET_S: Final = 8.0


class Lifecycle:
    """The gate shared work checks, and the tasks that outlive their callers."""

    def __init__(self) -> None:
        self._state: Literal["open", "shut", "closed"] = "open"
        self._deadline: float | None = None
        self._kept: set[asyncio.Future[Any]] = set()
        # Set once the running drain has ended; a second `close` waits on it.
        self._drained: asyncio.Event | None = None

    @property
    def admitting(self) -> bool:
        """Whether the gate is open."""
        return self._state == "open"

    def open(self) -> None:
        """Open the gate, as every service lifespan does at startup. Does nothing when
        it is open.

        Raises:
            RuntimeError: A shutdown's drain is running, so a lifespan started while
                another one shuts down.
        """
        if self._state == "shut":
            raise RuntimeError("a lifespan started while another one's shutdown drains")
        self._state = "open"
        self._deadline = None
        self._drained = None

    def shut(self) -> None:
        """Close the gate and fix the shutdown's deadline at the running loop's time
        plus `SHUTDOWN_BUDGET_S`. Does nothing once the gate is shut or closed."""
        if self._state != "open":
            return
        self._state = "shut"
        self._deadline = asyncio.get_running_loop().time() + SHUTDOWN_BUDGET_S

    async def close(self) -> None:
        """Shut the gate if it is open, then cancel every kept task on the running loop
        that no one has cancelled yet, all at once, and wait for all of them until the
        deadline, again for any task kept during the wait. A second `close` waits for
        the first one's drain to end; one after it returns at once. At the deadline it logs ERROR with how many kept
        tasks still run, and returns. It ends in the closed state, cancelled or not."""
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
        loop = asyncio.get_running_loop()
        while running := [
            task for task in self._kept if not task.done() and task.get_loop() is loop
        ]:
            for task in running:
                # A task already cancelled is left to unwind: a second cancel would cut
                # its cleanup short.
                if not (isinstance(task, asyncio.Task) and task.cancelling()):
                    task.cancel()
            _, left = await asyncio.wait(running, timeout=max(self.deadline() - loop.time(), 0))
            if left:
                logger.error("%d kept task(s) still running at the shutdown deadline", len(left))
                return

    def keep[F: asyncio.Future[Any]](self, task: F) -> F:
        """Hold `task`, a task or a future, until it ends, so nothing collects it
        mid-flight and `close` ends it. Returns `task`."""
        if not task.done():
            self._kept.add(task)
            task.add_done_callback(self._kept.discard)
        return task

    def deadline(self) -> float:
        """The running loop's time at which the shutdown's waits end: fixed once the
        gate shuts, else `SHUTDOWN_BUDGET_S` from now, so a store closed outside a
        shutdown still waits a bounded time."""
        if self._deadline is not None:
            return self._deadline
        return asyncio.get_running_loop().time() + SHUTDOWN_BUDGET_S

    def reset(self) -> None:
        """Open the gate and forget every kept task. For tests only: the root
        `conftest.py` calls it after each test."""
        self._state = "open"
        self._deadline = None
        self._drained = None
        self._kept.clear()


LIFECYCLE = Lifecycle()
