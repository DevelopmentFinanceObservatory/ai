"""Every task that runs on past the caller that started it is kept by the process
lifecycle, so the shutdown ends it before the clients it calls through close.

Each row starts its site's work, lets the caller stop waiting, and closes the
lifecycle. The work unwinds over a few loop steps; `LIFECYCLE.close` returns only once
it has.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine
from types import SimpleNamespace
from typing import Any, cast

import pytest
from common.moves import jev
from common.service.lifecycle import LIFECYCLE
from common.service.row_budget import RowBudget
from harness.db.best_effort import bounded_read
from harness.public_mcp.tools.chart.readers import in_time
from harness.studio.edit import decide
from harness.turn import loop

type _Work = Callable[[], Coroutine[Any, Any, None]]


async def _caller_cancelled(call: Awaitable[Any], started: asyncio.Event) -> None:
    caller = asyncio.ensure_future(call)
    await started.wait()
    caller.cancel()
    await asyncio.gather(caller, return_exceptions=True)


async def _chart_read(work: _Work, started: asyncio.Event) -> None:
    await _caller_cancelled(in_time(work()), started)


async def _kinds_read(work: _Work, started: asyncio.Event) -> None:
    decide._run_on(asyncio.create_task(work()))
    await started.wait()


async def _lineage_read(work: _Work, started: asyncio.Event) -> None:
    read = bounded_read(
        work(),
        budget_s=60.0,
        held=set(),
        logger=logging.getLogger(__name__),
        what=lambda: "lineage read",
    )
    await _caller_cancelled(read, started)


async def _jev_exchange(work: _Work, started: asyncio.Event) -> None:
    jev._in_background(cast("Any", work()))
    await started.wait()


async def _row_budget_work(work: _Work, started: asyncio.Event) -> None:
    async def call() -> None:
        with RowBudget(max_rows=10).claim(1) as claim:
            await claim.hold_through(work())

    await _caller_cancelled(call(), started)


async def _owed_work(work: _Work, started: asyncio.Event) -> None:
    owed = loop._Owed(ctx=cast("Any", SimpleNamespace(committed=[work])), node="node")
    loop._start_owed(owed, cast("Any", "turn"))
    await started.wait()


@pytest.mark.parametrize(
    "start",
    [_chart_read, _kinds_read, _lineage_read, _jev_exchange, _row_budget_work, _owed_work],
)
async def test_the_shutdown_ends_work_its_caller_left_running(
    start: Callable[[_Work, asyncio.Event], Awaitable[None]],
) -> None:
    started = asyncio.Event()
    ended: list[str] = []

    async def work() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            for _ in range(3):
                await asyncio.sleep(0)
            ended.append("unwound")

    await start(work, started)
    assert ended == []

    await LIFECYCLE.close()

    assert ended == ["unwound"]
