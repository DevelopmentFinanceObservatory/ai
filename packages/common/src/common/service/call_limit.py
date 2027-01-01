"""How long a call from an outside client may run, and the deadline a call runs under.

The combined server cancels a call at `EXTERNAL_CALL_LIMIT_S`. The call's deadline is
`EXTERNAL_CALL_MARGIN_S` earlier, so a tool that bounds its work by it writes a refusal first.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Self

EXTERNAL_CALL_LIMIT_S = 45.0

EXTERNAL_CALL_MARGIN_S = 3.0

# Kept from a public chart's deadline for the write that follows its reads.
WRITE_RESERVE_S = 10.0

Clock = Callable[[], float]


@dataclass(frozen=True, kw_only=True)
class CallDeadline:
    """`clock` must be monotonic."""

    expires_at: float
    clock: Clock = time.monotonic

    @classmethod
    def after(cls, seconds: float, *, clock: Clock = time.monotonic) -> Self:
        return cls(expires_at=clock() + seconds, clock=clock)

    def remaining(self) -> float:
        """Negative once the deadline has passed."""
        return self.expires_at - self.clock()

    def reserving(self, seconds: float) -> Self:
        """For a step that must finish with `seconds` left for whatever runs after it."""
        return replace(self, expires_at=self.expires_at - seconds)


_call_deadline: ContextVar[CallDeadline | None] = ContextVar("call_deadline", default=None)


def current_call_deadline() -> CallDeadline | None:
    return _call_deadline.get()


@contextmanager
def use_call_deadline(deadline: CallDeadline | None) -> Generator[None]:
    token = _call_deadline.set(deadline)
    try:
        yield
    finally:
        _call_deadline.reset(token)
