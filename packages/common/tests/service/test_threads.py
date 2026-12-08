"""Tests for `common.service.threads.ThreadCalls`: a call that outlives the close."""

from __future__ import annotations

import asyncio
import gc
import logging
import threading
from typing import Any

import pytest
from common.service.threads import ThreadCalls

_LOGGER = logging.getLogger("tests.threads")


async def test_a_call_failing_after_the_close_gave_up_is_logged_once_and_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A call still running at the close's deadline that fails afterwards is logged
    once on the store's logger, and asyncio reports no exception left unretrieved."""
    loop = asyncio.get_running_loop()
    reported: list[str] = []
    loop.set_exception_handler(lambda _loop, context: reported.append(context["message"]))
    calls = ThreadCalls(name="test store", logger=_LOGGER)
    entered, release, ended = threading.Event(), threading.Event(), threading.Event()

    def download() -> bytes:
        entered.set()
        release.wait()
        try:
            raise OSError("connection reset mid-download")
        finally:
            ended.set()

    caller: Any = asyncio.ensure_future(calls.run(download))
    await asyncio.to_thread(entered.wait)
    caller.cancel()
    await asyncio.gather(caller, return_exceptions=True)
    del caller

    with caplog.at_level(logging.WARNING, logger=_LOGGER.name):
        left = await calls.close(until=loop.time())
        release.set()
        await asyncio.to_thread(ended.wait)
        for _ in range(5):
            await asyncio.sleep(0)
    gc.collect()
    for _ in range(5):
        await asyncio.sleep(0)
    loop.set_exception_handler(None)

    assert left == 1
    assert reported == []
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        "test store: a call on a worker thread failed after the shutdown deadline"
    ]
