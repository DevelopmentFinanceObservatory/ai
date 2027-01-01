"""Tests for `common.service.threads.ThreadCalls`: a call that outlives the close."""

from __future__ import annotations

import asyncio
import gc
import logging
import threading
from collections.abc import Callable, Coroutine
from typing import Any

import pytest
from common.service.row_budget import RowBudget
from common.service.threads import ThreadCalls

_LOGGER = logging.getLogger("tests.threads")
_LATE = "test store: a call on a worker thread failed after the shutdown deadline"
_ABANDONED = "ThreadCalls.run failed after the call awaiting it had stopped"


def _direct(calls: ThreadCalls, download: Callable[[], bytes]) -> Coroutine[Any, Any, Any]:
    return calls.run(download)


async def _held_through(calls: ThreadCalls, download: Callable[[], bytes]) -> Any:
    with RowBudget(max_rows=10).claim(4) as claim:
        return await claim.hold_through(calls.run(download))


@pytest.mark.parametrize(
    ("call", "abandon", "lines"),
    [
        (_direct, True, [_LATE]),
        (_direct, False, []),
        (_held_through, True, [_ABANDONED]),
    ],
    ids=["caller_cancelled", "caller_waiting", "held_through_a_claim"],
)
async def test_a_call_failing_after_the_close_gave_up_is_logged_once_by_whoever_reads_it(
    call: Callable[[ThreadCalls, Callable[[], bytes]], Coroutine[Any, Any, Any]],
    abandon: bool,
    lines: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A call still running at the close's deadline that fails afterwards is logged once:
    by the store when no caller is left to take the result, by the row claim when work it
    holds outlived its caller, and not at all when a caller still waits and gets it.
    asyncio reports no exception left unretrieved."""
    loop = asyncio.get_running_loop()
    reported: list[str] = []
    loop.set_exception_handler(lambda _loop, context: reported.append(context["message"]))
    calls = ThreadCalls(name="test store", logger=_LOGGER)
    entered, release = threading.Event(), threading.Event()

    def download() -> bytes:
        entered.set()
        release.wait()
        raise OSError("connection reset mid-download")

    caller: Any = asyncio.ensure_future(call(calls, download))
    await asyncio.to_thread(entered.wait)
    if abandon:
        caller.cancel()
        await asyncio.gather(caller, return_exceptions=True)

    with caplog.at_level(logging.WARNING):
        left = await calls.close(until=loop.time())
        release.set()
        # The worker thread gives the loop its result before it exits.
        await asyncio.to_thread(calls._executor.shutdown)
        for _ in range(5):
            await asyncio.sleep(0)
        (outcome,) = await asyncio.gather(caller, return_exceptions=True)
    del caller
    gc.collect()
    for _ in range(5):
        await asyncio.sleep(0)
    loop.set_exception_handler(None)

    assert left == 1
    assert reported == []
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == lines
    if abandon:
        assert isinstance(outcome, asyncio.CancelledError)
    else:
        assert isinstance(outcome, OSError)
