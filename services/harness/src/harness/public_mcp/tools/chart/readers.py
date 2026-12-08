"""`chart`'s timed reads: the deadline wrappers and the withheld-card refusals."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from common.mcp.refusal import RetryMode
from common.service.call_limit import current_call_deadline
from common.service.flight import FlightClosedError, wait_within
from common.service.lifecycle import LIFECYCLE

from harness.cards.charts.rows import FrameUnread
from harness.cards.rolling.cards import CardWithheld, ClosedWindow
from harness.pipeline.contracts import HarnessCode
from harness.public_mcp.ops.executor import OpExecutor, OpResult
from harness.public_mcp.ops.refusals import narrowed, retry_sentence
from harness.public_mcp.tools.chart.words import READS_RETRY_S, ChartRefusalError

logger = logging.getLogger(__name__)

WRITE = "write_component"
DESCRIBE_COMPONENT = "describe_component"
# Seconds of the call's deadline kept for the write that follows the card's rules.
WRITE_RESERVE_S = 10.0


class ReadOnce:
    """An executor that answers a second `describe_frame` of a frame, or a second
    `describe_component` of a component, from the first read. A frame the public profile
    rebuilt as it was read is not rebuilt again by the read a rolling card's rules make,
    and a revise's stored read is the one the card's rules use. A refused read is not
    kept."""

    def __init__(self, inner: OpExecutor) -> None:
        self._inner = inner
        self._read: dict[str, OpResult] = {}

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool not in {"describe_frame", DESCRIBE_COMPONENT}:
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


def withheld(withheld: CardWithheld, *, stored: Mapping[str, str] | None = None) -> OpResult:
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
    child = narrowed(WRITE, envelope, upstream_code=None)
    return OpResult(op=WRITE, content=[], child=child)


def _read_ended(task: asyncio.Future[Any]) -> None:
    if not task.cancelled():
        task.exception()


async def in_time[T](read: Awaitable[T], *, late: Callable[[], Exception] | None = None) -> T:
    """`read`'s answer, waited on no later than the call's deadline less
    `WRITE_RESERVE_S`, so every read before the write leaves the write its time.

    The read is shielded, as `harness.cards.rolling.cards` shields the work it shares: a read
    still running then goes on to its end, so a retry that joins work in flight, such as
    the recipe read `RollingCards.frame` shares, finds it going or done.

    Raises:
        ChartRefusalError: `service_unavailable`, to repeat after `READS_RETRY_S`, for
            a read still running then, unless `late` gives the read's own refusal, and
            for a read the process's shutdown ended while the chart waited on it.
    """
    current = current_call_deadline()
    left = None if current is None else current.reserving(WRITE_RESERVE_S).remaining()
    # Kept by the process lifecycle until it ends, whether the chart waited on it to
    # the end, ran out of time, or was cancelled; the shutdown ends it.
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
    """The refusal of a chart whose reads did not end before the write, to repeat
    after `retry_after_s`."""
    return ChartRefusalError(
        "service_unavailable",
        "The chart's reads of its frame did not end before the write. "
        + retry_sentence(RetryMode.RETRY_AFTER_DELAY, retry_after_s),
        {},
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=retry_after_s,
    )


def retry_after(read: OpResult) -> float | None:
    """The seconds after which a child call refused for now may be repeated: its
    `retry_after_s`, else `READS_RETRY_S`. None for a call that answered or was
    refused for good."""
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
    """`read`'s answer, None for a frame left unread or a read still running at the
    call's deadline less `WRITE_RESERVE_S`."""
    current = current_call_deadline()
    left = None if current is None else current.reserving(WRITE_RESERVE_S).remaining()
    try:
        async with asyncio.timeout(left):
            done = await read
    except TimeoutError:
        logger.warning("chart: the frame read ran past the call's deadline less its write")
        return None
    return None if isinstance(done, FrameUnread) else done
