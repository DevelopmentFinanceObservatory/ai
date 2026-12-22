"""Best-effort reads and writes of the lineage rows a card or a turn stores.

A lineage row helps a later draw state its sources, and nothing waits on it
past a small bound or fails for want of it. `bounded_read` runs one read for
at most a budget, used by the card lineage read
(`harness.studio.clients.executor.McpExecutor`) and the turn frame lineage
restore (`harness.turn.store.TurnStore`). `execute_in_savepoint` runs a
statement without risking the write around it, used by the card lineage insert
(`harness.turn.conversation.store.writes.insert_card_lineage`). Each takes its caller's
logger and a label it builds only when it logs, so a call that succeeds
formats nothing.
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
    """`read`'s result, or `None` when it fails or runs past `budget_s`,
    logged as a warning on `logger` that starts with `what()`. The read runs
    as a task of its own, so a connection that stalls while the read is
    cancelled holds up only that task. A read past its budget, or whose
    caller is cancelled, is cancelled and kept in `held` until it finishes
    its cleanup, and logged on `logger` if that fails. A read whose own
    result can be `None` reads the same as one that failed."""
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
    """Cancel `task` and hold it in `held` until it finishes, without waiting. The
    process lifecycle keeps it too: a task abandoned before the shutdown's drain ends
    has its cleanup waited for, up to the shutdown's deadline, before the engine it
    reads through is disposed, and one abandoned after the drain ended is cancelled
    at once (`common.service.lifecycle.Lifecycle.keep`)."""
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
    """Run `statement` with `params` on `conn` in a savepoint, so a failure
    leaves the caller's transaction to commit. A transient fault
    (`harness.pipeline.surface.tool_surface.transient`) raises, for the whole
    write to be retried; any other is logged at error on `logger` as
    `failure()`."""
    try:
        async with conn.begin_nested():
            await conn.execute(statement, params)
    except Exception as exc:
        if transient(exc):
            raise
        logger.exception("%s", failure())
