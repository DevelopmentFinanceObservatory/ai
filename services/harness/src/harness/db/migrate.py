"""Forward-only schema migrations for the harness's tables, from `harness/db/migrations` in filename
order.

A run refuses when an applied file changed, or is missing and sorts at or below the newest file
here. An applied file newer than every file here comes from a later release, which may have renamed
or dropped what this one reads, so the run logs it and carries on.

All pending files apply in one transaction under a transaction-level advisory lock, so two instances
starting together apply each file once. Nothing bounds a run as a whole except Cloud Run's 240 s
startup probe, which kills the instance and rolls back, so a longer run goes out of band.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db.errors import driver_connection

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
# PostgreSQL applies this to each statement of a multi-statement file separately.
MIGRATION_TIMEOUT_S = 60.0
# A statement waiting for a table lock holds up every query on that table queued behind it, so it
# gives up well before the statement bound.
MIGRATION_LOCK_TIMEOUT_S = 10.0
# The longest the client waits on one call, in place of the engine's `command_timeout`, which would
# cut short a whole file sent as one call. It is the startup database budget
# (`harness.server._STARTUP_DB_RETRY_BUDGET_S`).
MIGRATION_CALL_TIMEOUT_S = 120.0
# A fixed 64-bit number that names the lock in `pg_locks`.
_ADVISORY_LOCK_KEY = 0x6861726E657373  # "harness"
_BOOKKEEPING = """
CREATE TABLE IF NOT EXISTS harness_schema_migrations (
    version text PRIMARY KEY,
    content_sha256 text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


class MigrationChecksumError(RuntimeError):
    """An applied migration changed, or one this image should have is missing. Fix forward with a
    new file.
    """


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def bound_and_lock(
    conn: Any,
    *,
    timeout_s: float = MIGRATION_TIMEOUT_S,
    lock_timeout_s: float = MIGRATION_LOCK_TIMEOUT_S,
) -> None:
    await conn.execute(
        f"SET LOCAL statement_timeout = {round(timeout_s * 1000)}; "
        f"SET LOCAL lock_timeout = {round(lock_timeout_s * 1000)}",
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    await conn.execute(
        "SELECT pg_advisory_xact_lock($1)", _ADVISORY_LOCK_KEY, timeout=MIGRATION_CALL_TIMEOUT_S
    )


async def record_applied(conn: Any, path: Path) -> None:
    await conn.execute(
        "INSERT INTO harness_schema_migrations (version, content_sha256) VALUES ($1, $2)",
        path.name,
        sha256(path),
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )


async def apply_pending(
    engine: AsyncEngine,
    *,
    directory: Path = MIGRATIONS_DIR,
    timeout_s: float = MIGRATION_TIMEOUT_S,
    lock_timeout_s: float = MIGRATION_LOCK_TIMEOUT_S,
) -> list[str]:
    """Apply every file in `directory` not yet recorded, in one transaction, and return their names.

    Raises `MigrationChecksumError` when an applied file changed, or is missing and sorts at or
    below the newest file in `directory`.
    """
    files = sorted(directory.glob("*.sql"))
    newest = files[-1].name if files else ""
    async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
        wait = MIGRATION_CALL_TIMEOUT_S
        async with conn.transaction():
            await bound_and_lock(conn, timeout_s=timeout_s, lock_timeout_s=lock_timeout_s)
            await conn.execute(_BOOKKEEPING, timeout=wait)
        async with conn.transaction():
            await bound_and_lock(conn, timeout_s=timeout_s, lock_timeout_s=lock_timeout_s)
            rows = await conn.fetch(
                "SELECT version, content_sha256 FROM harness_schema_migrations", timeout=wait
            )
            applied = {row["version"]: row["content_sha256"] for row in rows}
            missing = sorted(set(applied) - {path.name for path in files})
            if refused := [name for name in missing if name <= newest]:
                raise MigrationChecksumError(f"applied but not in {directory}: {refused}")
            if missing:
                logger.info("schema: applied by a later release, not in this image: %s", missing)
            ran: list[str] = []
            for path in files:
                digest = sha256(path)
                if path.name in applied:
                    if applied[path.name] != digest:
                        raise MigrationChecksumError(f"{path.name} changed since it was applied")
                    continue
                await conn.execute(path.read_text(), timeout=wait)
                await record_applied(conn, path)
                ran.append(path.name)
        for name in ran:
            logger.info("schema: applied %s", name)
        return ran
