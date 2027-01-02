"""Best-effort reads and writes of the lineage rows a card or a turn stores. Such a row helps a
later draw state its sources, so nothing waits on it past a small bound or fails for want of it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine, Mapping
from typing import Any

from common.service.lifecycle import LIFECYCLE
from sqlalchemy import Executable
from sqlalchemy.ext.asyncio import AsyncConnection

from harness.pipeline.surface.tool_surface import transient


async def bounded_read[T](
    read: Coroutine[Any, Any, T],
    *,
    budget_s: float,
    held: set[asyncio.Task[Any]],
    logger: logging.Logger,
    what: Callable[[], str],
) -> T | None:
    """`None` when the read fails or runs past `budget_s`, logged. It runs as another task, so a
    connection that stalls while the read is cancelled holds up only that task, which `held`
    keeps until its cleanup ends.
    """
    task = asyncio.create_task(read)
    try:
        done, _ = await asyncio.wait({task}, timeout=budget_s)
    except asyncio.CancelledError:
        _abandon(task, held, logger=logger, what=what)
        raise
    if not done:
        _abandon(task, held, logger=logger, what=what)
        logger.warning("%s ran past %gs", what(), budget_s)
        return None
    try:
        return task.result()
    except Exception:
        logger.warning("%s failed", what(), exc_info=True)
        return None


def _abandon(
    task: asyncio.Task[Any],
    held: set[asyncio.Task[Any]],
    *,
    logger: logging.Logger,
    what: Callable[[], str],
) -> None:
    """Cancel `task` and keep it in `held` until it finishes, without waiting. The process lifecycle
    waits for its cleanup, up to the shutdown's deadline, before the engine it reads through is
    disposed.
    """
    task.cancel()
    held.add(task)
    LIFECYCLE.keep(task)

    def _done(finished: asyncio.Task[Any]) -> None:
        held.discard(finished)
        if not finished.cancelled() and (exc := finished.exception()) is not None:
            logger.warning("%s: the abandoned read failed while it finished", what(), exc_info=exc)

    task.add_done_callback(_done)


async def execute_in_savepoint(
    conn: AsyncConnection,
    statement: Executable,
    params: Mapping[str, Any],
    *,
    logger: logging.Logger,
    failure: Callable[[], str],
) -> None:
    """Run `statement` in a savepoint, so a failure leaves the caller's transaction to commit. A
    transient fault raises, for the whole write to be retried, and any other is logged.
    """
    try:
        async with conn.begin_nested():
            await conn.execute(statement, params)
    except Exception as exc:
        if transient(exc):
            raise
        logger.exception("%s", failure())
