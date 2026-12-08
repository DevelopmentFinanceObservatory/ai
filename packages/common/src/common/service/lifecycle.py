"""The process's one lifecycle: the gate every entry to shared work checks, and the
owner of every task that outlives the caller that started it.

`LIFECYCLE` is per process, as the work it gates is: the open mint POSTs, the
statistics tables, the store holders and data-mcp's `FastMCP` object are module
globals every app in the process shares. Each service lifespan opens it as it starts
(`open`) and closes it (`close`) as it shuts down, before it closes any store or
client, so the first lifespan to close it drains every kept task before any lifespan
closes a store or a client. The harness's lifespan shuts the gate first (`shut`),
cancels its early mints and waits for its stream owners, and then closes it.

States:

- open: the gate admits work. It starts open at import, so code run with no lifespan,
  such as a unit test or a script, is admitted.
- shut: from `shut` until `close` has ended every kept task. Entries refuse.
- closed: the drain has ended. Entries refuse until a lifespan opens it again, and a
  task kept now is cancelled at once, since no drain is left to end it.

An entry checks `admitting` before its first cache, map or in-flight lookup and before
any read or replay it starts, and answers closed when it is false. A task that runs on
past its caller is handed to `keep`, so nothing collects it mid-flight and `close` ends
it. A caller waiting on such a task waits through `common.service.flight.wait_within`,
which gives it `FlightClosedError` when the drain ended the task.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Final, Literal

logger = logging.getLogger(__name__)

# Seconds from the gate shutting to the end of the shutdown's last wait: the drain of
# kept tasks, each store's wait for its worker threads, and every other wait a lifespan
# bounds by `Lifecycle.deadline`. `harness.server.GRACEFUL_SHUTDOWN_S` adds up the
# harness's shutdown against Cloud Run's 10 s.
SHUTDOWN_BUDGET_S: Final = 7.5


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
        """Shut the gate if it is open, then end every kept task on the running loop,
        and return once none runs or the deadline passes. A second `close` waits for the
        first one's drain to end; one after it returns at once. At the deadline it logs
        ERROR with how many kept tasks still run, and returns. It ends in the closed
        state, cancelled or not."""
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
        """Each pass yields first, then cancels every kept task on the running loop that
        is not being cancelled, and waits until one of them ends or the deadline passes.

        The yield lets a task cancelled in the step the drain began, such as a request
        uvicorn cancelled as the shutdown started, unwind and keep what it keeps before
        the drain looks. A task already being cancelled is left to unwind: a second
        cancel would cut its cleanup short. A cancellation its own `asyncio.timeout`
        took back shows as none on the next pass, which cancels it.
        """
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(0)
            running = [task for task in self._kept if not task.done() and task.get_loop() is loop]
            if not running:
                return
            for task in running:
                if not (isinstance(task, asyncio.Task) and task.cancelling()):
                    task.cancel()
            done, left = await asyncio.wait(
                running,
                timeout=max(self.deadline() - loop.time(), 0),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                logger.error("%d kept task(s) still running at the shutdown deadline", len(left))
                return

    def keep[F: asyncio.Future[Any]](self, task: F) -> F:
        """Hold `task`, a task or a future, until it ends, so nothing collects it
        mid-flight and `close` ends it. Returns `task`. Once the drain has ended
        (closed), no `close` is left to end it, so it is cancelled at once and logged at
        WARNING; a caller waiting on it through `wait_within` gets `FlightClosedError`."""
        if task.done():
            return task
        if self._state == "closed":
            logger.warning("work kept after the shutdown's drain ended is cancelled at once")
            task.cancel()
            return task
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
