"""A clock a test moves by hand, and a poll that waits for a condition."""

from __future__ import annotations

import asyncio
from collections.abc import Callable


class FakeClock:
    """A monotonic clock that reads `now` until a test moves it."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


async def until(condition: Callable[[], bool], *, timeout: float = 5.0, tick: float = 0.01) -> None:
    """Yield to the loop every `tick` seconds until `condition` holds.

    Raises `TimeoutError` when `timeout` seconds pass first.
    """
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(tick)
