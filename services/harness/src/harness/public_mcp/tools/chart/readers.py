"""`chart`'s timed reads and its withheld-card refusals."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from common.mcp.refusal import RetryMode
from common.service.call_limit import WRITE_RESERVE_S, current_call_deadline
from common.service.flight import FlightClosedError, wait_within
from common.service.lifecycle import LIFECYCLE

from harness.cards.charts.rows import FrameUnread
from harness.cards.rolling.cards import CardWithheld, ClosedWindow, SavedFrameWithheld
from harness.pipeline.contracts import HarnessCode
from harness.public_mcp.ops.executor import OpExecutor, OpResult
from harness.public_mcp.ops.refusals import narrowed, retry_sentence
from harness.public_mcp.tools.chart.words import READS_RETRY_S, ChartRefusalError

logger = logging.getLogger(__name__)

WRITE = "write_component"


class ReadOnce:
    """Answers a second `describe_frame` of a frame from the first, so a lost frame is rebuilt once.

    A refused read is not kept.
    """

    def __init__(self, inner: OpExecutor) -> None:
        self._inner = inner
        self._read: dict[str, OpResult] = {}

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool != "describe_frame":
            return await self._inner.call(tool, arguments)
        key = tool + json.dumps(arguments, sort_keys=True)
        if key not in self._read:
            result = await self._inner.call(tool, arguments)
            if not result.ok:
                return result
            self._read[key] = result
        return self._read[key]


# A pending latest period is repeated after a delay, a title or frame the caller can change is
# corrected, and the rest repeat as they are.
_WITHHELD_RETRY = {
    HarnessCode.ROLLING_REPLAY_PENDING: RetryMode.RETRY_AFTER_DELAY,
    HarnessCode.ROLLING_REPLAY_REFUSED: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.TITLE_QUOTES_ROLLING_PERIOD: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW: RetryMode.CORRECT_AND_RETRY,
}


_WITHHELD_ARGUMENT = {
    HarnessCode.TITLE_QUOTES_ROLLING_PERIOD: "title",
    HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW: "frame_ref",
}


def withheld(withheld: CardWithheld) -> OpResult:
    """A refusal of `RollingCards.admit` as `write_component`'s, for `public_refusal` to word."""
    if isinstance(withheld, SavedFrameWithheld):
        child = narrowed(WRITE, withheld.refusal, upstream_code=None)
        return OpResult(op=WRITE, content=[], child=child)
    code = HarnessCode(withheld.refusal["code"])
    fix: dict[str, Any] = dict(withheld.refusal.get("fix") or {})
    if isinstance(withheld, ClosedWindow):
        fix["end_year"] = withheld.end_year
    if (argument := _WITHHELD_ARGUMENT.get(code)) is not None:
        fix["argument"] = argument
    envelope: dict[str, Any] = {
        "code": code.value,
        "retry_mode": _WITHHELD_RETRY[code].value,
        "fix": fix,
    }
    if code == HarnessCode.ROLLING_REPLAY_PENDING:
        envelope["retry_after_s"] = withheld.held_for_s
    child = narrowed(WRITE, envelope, upstream_code=None)
    return OpResult(op=WRITE, content=[], child=child)


def _read_ended(task: asyncio.Future[Any]) -> None:
    if not task.cancelled():
        task.exception()


async def in_time[T](read: Awaitable[T], *, late: Callable[[], Exception] | None = None) -> T:
    """`read`'s answer, waited on until `WRITE_RESERVE_S` before the deadline, so the write has
    time.

    The read is shielded, so it goes on to its end and a retry finds it going or done.

    Raises:
        ChartRefusalError: `service_unavailable` for a read still running then, unless
            `late` gives another refusal, or for one the process's shutdown ended.
    """
    current = current_call_deadline()
    left = None if current is None else current.reserving(WRITE_RESERVE_S).remaining()
    # Kept by the process lifecycle, which ends it at shutdown, even when the chart stops waiting.
    task = LIFECYCLE.keep(asyncio.ensure_future(read))
    task.add_done_callback(_read_ended)
    try:
        return await wait_within(task, left)
    except TimeoutError:
        logger.warning("chart: a read before the write ran past the call's deadline")
        if late is not None:
            raise late() from None
        raise reads_out_of_time() from None
    except FlightClosedError:
        if not task.cancelled():
            raise
        logger.warning("chart: a read before the write was ended by the shutdown")
        raise reads_out_of_time() from None


def reads_out_of_time(retry_after_s: float = READS_RETRY_S) -> ChartRefusalError:
    return ChartRefusalError(
        "service_unavailable",
        "The chart's reads of its frame did not end before the write. "
        + retry_sentence(RetryMode.RETRY_AFTER_DELAY, retry_after_s),
        {},
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=retry_after_s,
    )


def retry_after(read: OpResult) -> float | None:
    """The seconds to wait before repeating a refused read, `None` if it answered or is final."""
    if read.child is not None:
        mode, after = read.child.retry_mode, read.child.retry_after_s
    elif read.refusal is not None:
        mode, after = read.refusal.get("retry_mode"), read.refusal.get("retry_after_s")
    else:
        return None
    if mode != RetryMode.RETRY_AFTER_DELAY.value:
        return None
    return float(after) if isinstance(after, int | float) else READS_RETRY_S


async def within_reserve[T](read: Awaitable[T | FrameUnread | None]) -> T | None:
    """`in_time`, with `None` for a frame left unread or a read still running."""
    current = current_call_deadline()
    left = None if current is None else current.reserving(WRITE_RESERVE_S).remaining()
    try:
        async with asyncio.timeout(left):
            done = await read
    except TimeoutError:
        logger.warning("chart: the frame read ran past the call's deadline less its write")
        return None
    return None if isinstance(done, FrameUnread) else done
