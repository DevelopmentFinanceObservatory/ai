"""The frame rows this process's tool calls have in memory at once.

The harness runs data-mcp in its process, so one budget serves both. A claim that does not fit is
refused at once and never queued, since a queued call would spend its deadline waiting.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Awaitable
from typing import Any, Self

from common.service.settings import BaseServiceSettings

logger = logging.getLogger(__name__)

# Longer than any budgeted call but a join runs at 250,000 rows.
ROW_BUDGET_RETRY_AFTER_S = 2.0


class RowBudgetExhausted(Exception):  # noqa: N818 -- named for the state it reports
    def __init__(self, *, requested: int, free: int, max_rows: int) -> None:
        self.requested = requested
        self.free = free
        self.max_rows = max_rows
        super().__init__(
            f"{requested} frame rows requested, {free} of {max_rows} free in this process"
        )


class RowBudget:
    def __init__(self, *, max_rows: int) -> None:
        if max_rows < 1:
            raise ValueError(f"max_rows must be at least 1, got {max_rows}")
        self.max_rows = max_rows
        self._in_flight = 0
        self._high_water = 0
        self._lock = threading.Lock()

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def high_water(self) -> int:
        return self._high_water

    def claim(self, rows: int) -> RowClaim:
        """A claim on `rows`, released when its `with` block exits.

        Raises:
            RowBudgetExhausted: `rows` do not fit. Zero rows always fit.
        """
        claim = RowClaim(self)
        claim.extend(rows)
        return claim

    def _take(self, rows: int) -> None:
        if rows < 0:
            raise ValueError(f"rows must not be negative, got {rows}")
        with self._lock:
            if self._in_flight + rows > self.max_rows:
                raise RowBudgetExhausted(
                    requested=rows, free=self.max_rows - self._in_flight, max_rows=self.max_rows
                )
            self._in_flight += rows
            self._high_water = max(self._high_water, self._in_flight)

    def _give_back(self, rows: int) -> None:
        with self._lock:
            self._in_flight -= rows


class RowClaim:
    """Rows one call has claimed, released on exit from its `with` block or once the last
    `hold_through` work ends, whichever is later.
    """

    def __init__(self, budget: RowBudget) -> None:
        self._budget = budget
        self._rows = 0
        self._released = False
        self._work: set[asyncio.Future[Any]] = set()
        # Work whose awaiting coroutine stopped before it ended, by the name it is logged under.
        self._abandoned: dict[asyncio.Future[Any], str] = {}

    @property
    def rows(self) -> int:
        return self._rows

    def extend(self, rows: int) -> None:
        """Claim `rows` more, or raise `RowBudgetExhausted` and keep what was claimed. Claim
        everything a call will decode in one `extend`: calls that keep rows while they wait for
        more can block each other.
        """
        self._budget._take(rows)
        self._rows += rows

    async def hold_through[T](self, work: Awaitable[T]) -> T:
        """Await `work`, shielded from cancellation, and keep this claim's rows until it ends.

        Stopping the caller does not stop a worker thread, so its rows must stay counted. Work that
        fails after its caller stopped has nobody to raise to, so its exception is logged.
        """
        name = getattr(work, "__qualname__", repr(work))
        task = asyncio.ensure_future(work)
        self._work.add(task)
        task.add_done_callback(self._work_ended)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                self._abandoned[task] = name
            raise

    def _work_ended(self, task: asyncio.Future[Any]) -> None:
        self._work.discard(task)
        name = self._abandoned.pop(task, None)
        if name is not None and not task.cancelled() and (exc := task.exception()) is not None:
            logger.warning("%s failed after the call awaiting it had stopped", name, exc_info=exc)
        if self._released and not self._work:
            self._give_back()

    def release(self) -> None:
        self._released = True
        if not self._work:
            self._give_back()

    def _give_back(self) -> None:
        rows, self._rows = self._rows, 0
        self._budget._give_back(rows)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()


_budget: RowBudget | None = None
_budget_lock = threading.Lock()


def row_budget() -> RowBudget:
    global _budget  # noqa: PLW0603 -- the one process-wide budget
    with _budget_lock:
        if _budget is None:
            _budget = RowBudget(max_rows=BaseServiceSettings().frame_rows_in_flight_max)
        return _budget


def set_row_budget(budget: RowBudget | None) -> None:
    global _budget  # noqa: PLW0603 -- the one process-wide budget
    with _budget_lock:
        _budget = budget
