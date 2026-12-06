"""`chart`'s timed reads: the deadline wrappers and the withheld-card refusals."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from common.mcp.refusal import RetryMode
from common.service.call_limit import current_call_deadline

from harness.cards.frames.rows import FrameUnread
from harness.cards.rolling.cards import CardWithheld, ClosedWindow
from harness.pipeline.contracts import HarnessCode
from harness.public_mcp.ops.ops import OpExecutor, OpResult
from harness.public_mcp.ops.refusals import narrowed
from harness.public_mcp.tools.chart.words import _READS_RETRY_S, ChartRefusalError

logger = logging.getLogger(__name__)

_WRITE = "write_component"
_DESCRIBE_COMPONENT = "describe_component"
# Seconds of the call's deadline kept for the write that follows the card's rules.
_WRITE_RESERVE_S = 10.0


class _ReadOnce:
    """An executor that answers a second `describe_frame` of a frame, or a second
    `describe_component` of a component, from the first read. A frame the public profile
    rebuilt as it was read is not rebuilt again by the read a rolling card's rules make,
    and a revise's stored read is the one the card's rules use. A refused read is not
    kept."""

    def __init__(self, inner: OpExecutor) -> None:
        self._inner = inner
        self._read: dict[str, OpResult] = {}

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool not in {"describe_frame", _DESCRIBE_COMPONENT}:
            return await self._inner.call(tool, arguments)
        key = tool + json.dumps(arguments, sort_keys=True)
        if key not in self._read:
            result = await self._inner.call(tool, arguments)
            if not result.ok:
                return result
            self._read[key] = result
        return self._read[key]


# The retry mode `/mcp` states for each refusal of `RollingCards.admit`: a pending latest
# period is repeated after a delay, a title or a frame the caller can change is corrected,
# and the rest repeat as they are.
_WITHHELD_RETRY = {
    HarnessCode.ROLLING_REPLAY_PENDING: RetryMode.RETRY_AFTER_DELAY,
    HarnessCode.ROLLING_REPLAY_REFUSED: RetryMode.DO_NOT_RETRY,
    HarnessCode.ROLLING_REPLAY_NOT_CONFIGURED: RetryMode.DO_NOT_RETRY,
    HarnessCode.TITLE_QUOTES_ROLLING_PERIOD: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW: RetryMode.CORRECT_AND_RETRY,
}


# The chart argument each refusal of `RollingCards.admit` concerns, where one does.
_WITHHELD_ARGUMENT = {
    HarnessCode.TITLE_QUOTES_ROLLING_PERIOD: "title",
    HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME: "component_id",
    HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW: "frame_ref",
}


def _withheld(withheld: CardWithheld, *, stored: Mapping[str, str] | None = None) -> OpResult:
    """`withheld`, a refusal of `RollingCards.admit`, as `write_component`'s refusal,
    which `public_refusal` words for `/mcp`: with the retry mode `/mcp` states
    (`_WITHHELD_RETRY`), the wait a pending latest period is held for as `retry_after_s`,
    the period a title names, the year a window ends at (`ClosedWindow.end_year`), the
    handle of the card already `stored` when its title is refused after its write, and
    the chart argument it concerns."""
    code = HarnessCode(withheld.refusal["code"])
    fix: dict[str, Any] = dict(withheld.refusal.get("fix") or {})
    if isinstance(withheld, ClosedWindow):
        fix["end_year"] = withheld.end_year
    if code == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD and stored:
        fix.update(stored)
    if (argument := _WITHHELD_ARGUMENT.get(code)) is not None:
        fix["argument"] = argument
    envelope: dict[str, Any] = {
        "code": code.value,
        "retry_mode": _WITHHELD_RETRY[code].value,
        "fix": fix,
    }
    if code == HarnessCode.ROLLING_REPLAY_PENDING:
        envelope["retry_after_s"] = withheld.held_for_s
    child = narrowed(_WRITE, envelope, upstream_code=None)
    return OpResult(op=_WRITE, content=[], child=child)


# The reads `_in_time` started, held until they end, whether the chart waited on
# them to the end, ran out of time, or was cancelled.
_READS_LEFT_RUNNING: set[asyncio.Task[Any]] = set()


def _read_ended(task: asyncio.Task[Any]) -> None:
    _READS_LEFT_RUNNING.discard(task)
    if not task.cancelled():
        task.exception()


async def _in_time[T](read: Awaitable[T], *, late: Callable[[], Exception] | None = None) -> T:
    """`read`'s answer, waited on no later than the call's deadline less
    `_WRITE_RESERVE_S`, so every read before the write leaves the write its time.

    The read is shielded, as `harness.rolling_cards` shields the work it shares: a read
    still running then goes on to its end, so a retry that joins work in flight, such as
    the recipe read `RollingCards.frame` shares, finds it going or done.

    Raises:
        ChartRefusalError: `service_unavailable`, to repeat after `_READS_RETRY_S`, for
            a read still running then, unless `late` gives the read's own refusal.
    """
    current = current_call_deadline()
    left = None if current is None else current.reserving(_WRITE_RESERVE_S).remaining()
    task = asyncio.ensure_future(read)
    _READS_LEFT_RUNNING.add(task)
    task.add_done_callback(_read_ended)
    try:
        async with asyncio.timeout(left):
            return await asyncio.shield(task)
    except TimeoutError:
        logger.warning("chart: a read before the write ran past the call's deadline")
        if late is not None:
            raise late() from None
        raise _reads_out_of_time() from None


def _reads_out_of_time(retry_after_s: float = _READS_RETRY_S) -> ChartRefusalError:
    """The refusal of a chart whose reads did not end before the write, to repeat
    after `retry_after_s`."""
    return ChartRefusalError(
        "service_unavailable",
        "The chart's reads of its frame did not end before the write. Repeat the call "
        "after retry_after_s.",
        {},
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=retry_after_s,
    )


def _retry_after(read: OpResult) -> float | None:
    """The seconds after which a child call refused for now may be repeated: its
    `retry_after_s`, else `_READS_RETRY_S`. None for a call that answered or was
    refused for good."""
    if read.child is not None:
        mode, after = read.child.retry_mode, read.child.retry_after_s
    elif read.refusal is not None:
        mode, after = read.refusal.get("retry_mode"), read.refusal.get("retry_after_s")
    else:
        return None
    if mode != RetryMode.RETRY_AFTER_DELAY.value:
        return None
    return float(after) if isinstance(after, int | float) else _READS_RETRY_S


async def _within_reserve[T](read: Awaitable[T | FrameUnread | None]) -> T | None:
    """`read`'s answer, None for a frame left unread or a read still running at the
    call's deadline less `_WRITE_RESERVE_S`."""
    current = current_call_deadline()
    left = None if current is None else current.reserving(_WRITE_RESERVE_S).remaining()
    try:
        async with asyncio.timeout(left):
            done = await read
    except TimeoutError:
        logger.warning("chart: the frame read ran past the call's deadline less its write")
        return None
    return None if isinstance(done, FrameUnread) else done
