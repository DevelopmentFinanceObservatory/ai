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

# apis' default `mint_timeout_seconds` (`datasets_api/config.py`): the longest it runs
# a synchronous mint before answering 504.
UPSTREAM_SYNC_MINT_TIMEOUT_S = 120.0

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
# deadline (`operation_still_processing`, `mint_unanswered`) reaches the caller first.


@dataclass(frozen=True, kw_only=True)
class CallBudget:
    """How one `get_data` call shares out its deadline, in seconds.

    The call starts a `CallDeadline` of `deadline_s`, or of
    `Settings.get_data_deadline_s` when `deadline_s` is None. Reading the stored
    definition and resolving entity names must finish with `pre_mint_reserve_s` still
    left. A mint POST gets at most `mint_timeout_s`; with less than
    `min_mint_timeout_s` to offer it, the call refuses before sending anything. The
    mint POST, the operation poll and a re-mint's definition write must each finish
    with `post_mint_reserve_s` still left, the share kept for the frame-store read and
    write, the frame fetch, the statistics fetch and rendering.

    Raises:
        ValueError: a field is not finite and positive, or the reserves leave a
            phase no time: pre-mint work must leave room for the shortest mint
            before the post-mint reserve, and needs some of a set deadline itself.
            `Settings.get_data_deadline_s` enforces the same for the deadline it
            supplies.
    """

    deadline_s: float | None
    pre_mint_reserve_s: float
    mint_timeout_s: float
    min_mint_timeout_s: float
    post_mint_reserve_s: float

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{field.name} must be finite and positive, got {value}")
        if self.pre_mint_reserve_s < self.post_mint_reserve_s + self.min_mint_timeout_s:
            raise ValueError(
                "pre_mint_reserve_s must cover min_mint_timeout_s plus post_mint_reserve_s"
            )
        if self.mint_timeout_s < self.min_mint_timeout_s:
            raise ValueError("mint_timeout_s must be at least min_mint_timeout_s")
        if self.deadline_s is not None and self.deadline_s <= self.pre_mint_reserve_s:
            raise ValueError("deadline_s must exceed pre_mint_reserve_s")

    @property
    def waits_out_sync_mint(self) -> bool:
        """Whether a mint POST given its full `mint_timeout_s` outlasts apis'
        synchronous mint timeout, so a synchronous mint always answers inside it."""
        return self.mint_timeout_s > UPSTREAM_SYNC_MINT_TIMEOUT_S


# A call the harness makes in process (Studio's). Its deadline is `Settings.get_data_deadline_s`,
# 165s by default, 15s under the harness's 180s `get_data` call timeout
# (`harness/pipeline/surface/capabilities.py`), and the 125s mint cap outlasts apis' 120s
# synchronous mint timeout.
DIRECT_CALL_BUDGET = CallBudget(
    deadline_s=None,
    pre_mint_reserve_s=50.0,
    mint_timeout_s=125.0,
    min_mint_timeout_s=20.0,
    post_mint_reserve_s=30.0,
)

# A call through the combined server, which cancels an outside call at
# `EXTERNAL_CALL_LIMIT_S`, 45s. The deadline ends `EXTERNAL_CALL_MARGIN_S` before that,
# at 42s. Worked back from the end of the call:
#
# - The last 10s (`post_mint_reserve_s`) hold the frame-store read and write, the
#   frame fetch and rendering. The statistics fetch runs only with 8s left and ends
#   with 3s unspent (`data_mcp.get_data.mint._STATISTICS_FLOOR_S` and
#   `_STATISTICS_RESERVE_S`), so it fits inside them.
# - The mint POST and the operation poll therefore stop at 32s, and a poll still
#   waiting then refuses `operation_still_processing` with 10s in hand.
# - A mint needs at least 15s (`min_mint_timeout_s`) to be worth sending, so
#   pre-mint work stops at 17s: `pre_mint_reserve_s` is 15 + 10 = 25.
# - The mint cap is the 32s before the post-mint reserve, so only the deadline
#   bounds the POST.
#
# A repeat call made after the refusal's 5s wait rejoins the operation and polls
# for about 30s more, so an operation that takes 125s finishes on the fourth call.
# A synchronous mint gets at most 32s, under apis' 120s synchronous mint
# timeout: one that apis admits to its synchronous path and that runs longer
# refuses `mint_unanswered`, and keeps running upstream. `data_mcp.get_data.ledger`
# holds its apis slot until the 120s plus its own margin have passed and
# refuses a repeat until then; a repeat after that runs the mint again from the
# start.
_EXTERNAL_DEADLINE_S = EXTERNAL_CALL_LIMIT_S - EXTERNAL_CALL_MARGIN_S
_EXTERNAL_POST_MINT_RESERVE_S = 10.0
EXTERNAL_CALL_BUDGET = CallBudget(
    deadline_s=_EXTERNAL_DEADLINE_S,
    pre_mint_reserve_s=25.0,
    mint_timeout_s=_EXTERNAL_DEADLINE_S - _EXTERNAL_POST_MINT_RESERVE_S,
    min_mint_timeout_s=15.0,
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
