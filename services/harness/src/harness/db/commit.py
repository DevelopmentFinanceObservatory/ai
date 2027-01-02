"""Writes that finish what they start whatever happens to their caller, so a caller cancelled during
a COMMIT cannot land the write without the work that must follow it.

asyncpg's `command_timeout` bounds every statement, so a COMMIT run to its end on a stalled
connection still ends.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import AbstractAsyncContextManager
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

logger = logging.getLogger(__name__)

READ_BACK_POLL_S = 0.05


async def run_to_completion[T](
    work: Coroutine[Any, Any, T],
    *,
    cancelled: Callable[[asyncio.Task[T]], None] | None = None,
) -> T:
    """Run `work` to its end even when the caller is cancelled, then re-raise the cancellation.
    `cancelled` hears each cancel of the caller.

    `Task.cancel` is not stopped by an anyio shield, so `work` needs another task. The caller's
    cancellation wins over whatever `work` ended with, which is then logged: a heartbeat cancelled
    while its renewal fails must stop, or the stream it renews never finishes unwinding.
    """
    task = asyncio.ensure_future(work)
    caught: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            caught = exc
            if cancelled is not None:
                cancelled(task)
    if caught is not None:
        if not task.cancelled() and (failure := task.exception()) is not None:
            logger.warning(
                "db commit: a write ended with %r after its caller was cancelled", failure
            )
        raise caught
    return task.result()


async def xact_status(
    transaction: AbstractAsyncContextManager[AsyncConnection], xact: str
) -> str | None:
    """The status Postgres has for transaction `xact`, `None` once it is too old to tell."""
    async with transaction as conn:
        return (
            await conn.execute(
                text("SELECT pg_xact_status(CAST(CAST(:xact AS text) AS xid8))"), {"xact": xact}
            )
        ).scalar_one()


async def transaction_committed(
    status: Callable[[], Awaitable[str | None]], *, what: str, limit_s: float
) -> bool:
    """Whether the transaction whose COMMIT raised committed, read by `status` on a fresh
    connection.

    An `in progress` status or a failed read is read again until `limit_s` has passed. Call it only
    once the driver has let go of the connection whose COMMIT raised, since the limit counts from
    the call.

    `False` also when the status is unknown or the limit passes, logged at ERROR: such a COMMIT may
    have landed or land later, and runs none of the work owed to it.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit_s
    failure: Exception | None = None
    while (left := deadline - loop.time()) > 0:
        try:
            async with asyncio.timeout(left):
                read = await status()
        except Exception as exc:
            failure = exc
        else:
            if read is None:
                logger.error(
                    "db commit: %s's COMMIT raised and its transaction is too old to read",
                    what,
                )
                return False
            if read != "in progress":
                return read == "committed"
        await asyncio.sleep(min(READ_BACK_POLL_S, max(deadline - loop.time(), 0)))
    logger.error(
        "db commit: %s's COMMIT raised and its transaction did not settle within %ss",
        what,
        limit_s,
        exc_info=failure,
    )
    return False


async def committing[T](
    transaction: AbstractAsyncContextManager[AsyncConnection],
    write: Callable[[AsyncConnection], Awaitable[Callable[[], T]]],
    *,
    read_back: Callable[[], Awaitable[bool]] | None = None,
    forward_cut: bool = False,
    raise_confirmed: bool = False,
) -> T:
    """Run `write` in `transaction` and return what the function it returns gives once the
    transaction commits.

    That function must not await. It runs in one task with the COMMIT, so a cancel cannot land the
    commit without it. A COMMIT that raises runs it only when `read_back` confirms that the commit
    landed, and `raise_confirmed` then raises the COMMIT's error after it.

    With `forward_cut`, a cancel during the COMMIT is passed into it, so a stalled one does not hold
    up the caller. `read_back` then confirms it, which is prompt only while the server answers.
    """
    conn = await transaction.__aenter__()
    try:
        committed = await write(conn)
    except BaseException as exc:
        await transaction.__aexit__(type(exc), exc, exc.__traceback__)
        raise
    in_commit = forwarded = False

    async def commit() -> T:
        nonlocal in_commit
        in_commit = True
        try:
            await transaction.__aexit__(None, None, None)
        except (Exception, asyncio.CancelledError) as exc:
            in_commit = False
            if isinstance(exc, asyncio.CancelledError) and not forwarded:
                raise
            _take_back(forwarded)
            if read_back is None or not await read_back():
                raise
            result = committed()
            if raise_confirmed:
                raise
            return result
        in_commit = False
        _take_back(forwarded)
        return committed()

    def cut(task: asyncio.Task[T]) -> None:
        nonlocal forwarded
        if forward_cut and in_commit and not forwarded:
            forwarded = True
            task.cancel()

    return await run_to_completion(commit(), cancelled=cut)


def _take_back(forwarded: bool) -> None:
    """Take back the forwarded cut, so the read back and the work after the commit run whole."""
    if forwarded and (task := asyncio.current_task()) is not None:
        task.uncancel()
