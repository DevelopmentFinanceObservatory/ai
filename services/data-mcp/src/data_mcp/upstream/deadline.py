"""The budget that sizes a `get_data` call's deadline (`common.service.call_limit.CallDeadline`) for
the entry point it came through."""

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
    """`own`, or the deadline of the call running now
    (`common.service.call_limit.current_call_deadline`) when that one ends first, so a tool
    with its own budget still ends before the server that called it gives up."""
    outer = current_call_deadline()
    if outer is None or own.remaining() <= outer.remaining():
        return own
    return outer


# An outside `get_data` call's own deadline ends `EXTERNAL_CALL_MARGIN_S` before the
# combined server's `EXTERNAL_CALL_LIMIT_S` (`common.service.call_limit`), so its refusal at that
# deadline (`operation_still_processing`) reaches the caller first.


@dataclass(frozen=True, kw_only=True)
class CallBudget:
    """How one `get_data` call shares out its deadline, in seconds.

    The call starts a `CallDeadline` of `deadline_s`, or of
    `Settings.get_data_deadline_s` when `deadline_s` is None. Reading the dataset's
    versions and resolving entity names must finish with `pre_mint_reserve_s` still
    left. The version request and the job read must each finish with
    `post_mint_reserve_s` still left, the share kept for the version read, the file
    reads, the frame-store write and rendering.

    Raises:
        ValueError: a field is not finite and positive, or the reserves leave a
            phase no time: the pre-mint reserve must cover the post-mint reserve, and
            a set deadline must exceed the pre-mint reserve.
            `Settings.get_data_deadline_s` enforces the same for the deadline it
            supplies.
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


# A call the harness makes in process (Studio's). Its deadline is `Settings.get_data_deadline_s`,
# 165s by default, 15s under the harness's 180s `get_data` call timeout
# (`harness/pipeline/surface/capabilities.py`).
DIRECT_CALL_BUDGET = CallBudget(
    deadline_s=None,
    pre_mint_reserve_s=50.0,
    post_mint_reserve_s=30.0,
)

# A call through the combined server, which cancels an outside call at
# `EXTERNAL_CALL_LIMIT_S`, 45s. The deadline ends `EXTERNAL_CALL_MARGIN_S` before that,
# at 42s. Worked back from the end of the call:
#
# - The last 10s (`post_mint_reserve_s`) hold the version read, the file reads, the
#   frame-store write and rendering.
# - The version request and the job read therefore stop at 32s, and a job still
#   running then refuses `operation_still_processing` with 10s in hand
#   (`data_mcp.get_data.version_path`).
# - `pre_mint_reserve_s` of 25s leaves the pre-version reads their share and covers the
#   10s post reserve.
#
# A repeat call made after the refusal's 5s wait reads the same job, which dfo-apis
# keeps running, for about 30s more.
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
    """The budget for a `get_data` call made now: the one `use_call_budget` set,
    else `DIRECT_CALL_BUDGET`."""
    return _call_budget.get()


@contextmanager
def use_call_budget(budget: CallBudget) -> Generator[None]:
    """Run `get_data` calls made inside the block under `budget`, and start the call's
    deadline when `budget` states one (`common.service.call_limit.current_call_deadline`).

    The entry point a call came through sets it: the combined server wraps each
    tool call in `use_call_budget(EXTERNAL_CALL_BUDGET)`. A test that drives a
    server through an in-memory client opens the client inside the block, since
    the server's tasks copy the context when the client connects.
    """
    token = _call_budget.set(budget)
    deadline = None if budget.deadline_s is None else CallDeadline.after(budget.deadline_s)
    try:
        with use_call_deadline(deadline):
            yield
    finally:
        _call_budget.reset(token)
