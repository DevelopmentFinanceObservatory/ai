"""The budget that sizes a `get_data` call's deadline for the entry point it came through."""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields

from common.service.call_limit import (
    EXTERNAL_CALL_LIMIT_S,
    EXTERNAL_CALL_MARGIN_S,
    CallDeadline,
    current_call_deadline,
    use_call_deadline,
)

# The wait a caller is told before repeating a `get_data` call its deadline refused.
DEADLINE_RETRY_AFTER_S = 5.0


def within_current_call(own: CallDeadline) -> CallDeadline:
    """The earlier of `own` and the running call's deadline, so a tool with its budget still ends
    before the server that called it gives up.
    """
    outer = current_call_deadline()
    if outer is None or own.remaining() <= outer.remaining():
        return own
    return outer


@dataclass(frozen=True, kw_only=True)
class CallBudget:
    """How one `get_data` call shares out its deadline, in seconds.

    `deadline_s` of `None` is `Settings.get_data_deadline_s`. The pre-version reads must finish with
    `pre_mint_reserve_s` left. The version request and the job read must each finish with
    `post_mint_reserve_s` left, which the version read, the file reads, the store write and
    rendering share.

    Raises `ValueError` when a field is not finite and positive, or the reserves leave a phase no
    time.
    """

    deadline_s: float | None
    pre_mint_reserve_s: float
    post_mint_reserve_s: float

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{field.name} must be finite and positive, got {value}")
        if self.pre_mint_reserve_s < self.post_mint_reserve_s:
            raise ValueError("pre_mint_reserve_s must cover post_mint_reserve_s")
        if self.deadline_s is not None and self.deadline_s <= self.pre_mint_reserve_s:
            raise ValueError("deadline_s must exceed pre_mint_reserve_s")


# A call the harness makes in process. Its deadline, 165 s by default, must end before the harness's
# 180 s `get_data` timeout.
DIRECT_CALL_BUDGET = CallBudget(
    deadline_s=None,
    pre_mint_reserve_s=50.0,
    post_mint_reserve_s=30.0,
)

# The combined server cancels an outside call at `EXTERNAL_CALL_LIMIT_S`, so the deadline ends
# before that and the refusal `operation_still_processing` reaches the caller. dfo-apis keeps the
# job running, so a repeat call reads the same one.
_EXTERNAL_DEADLINE_S = EXTERNAL_CALL_LIMIT_S - EXTERNAL_CALL_MARGIN_S
_EXTERNAL_POST_MINT_RESERVE_S = 10.0
EXTERNAL_CALL_BUDGET = CallBudget(
    deadline_s=_EXTERNAL_DEADLINE_S,
    pre_mint_reserve_s=25.0,
    post_mint_reserve_s=_EXTERNAL_POST_MINT_RESERVE_S,
)

_call_budget: ContextVar[CallBudget] = ContextVar(
    "get_data_call_budget", default=DIRECT_CALL_BUDGET
)


def current_call_budget() -> CallBudget:
    return _call_budget.get()


@contextmanager
def use_call_budget(budget: CallBudget) -> Generator[None]:
    """Run the `get_data` calls made inside the block under `budget`.

    A test that drives a server through an in-memory client opens the client inside the block, since
    the server's tasks copy the context when the client connects.
    """
    token = _call_budget.set(budget)
    deadline = None if budget.deadline_s is None else CallDeadline.after(budget.deadline_s)
    try:
        with use_call_deadline(deadline):
            yield
    finally:
        _call_budget.reset(token)
