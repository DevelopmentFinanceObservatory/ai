"""Erases every stored copy of a conversation, for good."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from harness.db.adk_archive import PREFIX
from harness.db.plan_rewrite import BACKUP_TABLE, CONVERSATIONS_TABLE, MAP_TABLE


class Erasure(StrEnum):
    """What an erasure found: rows it erased, none, or a turn still running."""

    ERASED = "erased"
    ABSENT = "absent"
    BUSY = "busy"


# The tables that name a conversation with no foreign key to it, so the delete of its
# row leaves them. A maintenance job can drop each one (`plan_rewrite --drop-backup`,
# `adk_archive drop-archive`). The record tables come in the order their other writers
# lock them (`plan_rewrite._RECORD_TABLES`), so waits cannot cross.
_RECORDS = (CONVERSATIONS_TABLE, MAP_TABLE, BACKUP_TABLE)
_SESSIONS = f"{PREFIX}sessions"
# ADK kept a session for the conversation and one for each turn, `<id>#t<turn>`. Events
# are found through their session, on the index of their foreign key.
_OF_CONVERSATION = "(s.id = :id OR starts_with(s.id, :id || '#t'))"
_ARCHIVED = {
    f"{PREFIX}events": (
        f"(app_name, user_id, session_id) IN (SELECT s.app_name, s.user_id, s.id "
        f"FROM {_SESSIONS} s WHERE {_OF_CONVERSATION})"
    ),
    _SESSIONS: _OF_CONVERSATION,
    f"{PREFIX}adk_ledger_imports": "conversation_id = :id",
}


async def erase_rows(
    conn: AsyncConnection, conversation_id: str, *, time_sql: str, dry_run: bool
) -> Erasure:
    """Delete the rows of `conversation_id` in `conn`'s transaction, unless a live lease
    holds it. `dry_run` answers what a delete would find and writes nothing.

    The id alone names the conversation. Its principal is derived from the shared token,
    so one stored before the token was rotated sits under another principal.
    """
    held = (
        await conn.execute(
            text(
                f"SELECT id, coalesce(lease_expires_at > {time_sql}, false) AS live "
                "FROM conversations WHERE conversation_id = :id"
                + ("" if dry_run else " FOR UPDATE")
            ),
            {"id": conversation_id},
        )
    ).all()
    if any(row.live for row in held):
        return Erasure.BUSY

    present = set(
        await conn.scalars(
            text(
                "SELECT name FROM unnest(CAST(:names AS text[])) name WHERE to_regclass(name) IS NOT NULL"
            ),
            {"names": [*_RECORDS, *_ARCHIVED]},
        )
    )
    keys = [row.id for row in held]
    targets: list[tuple[str, str, dict[str, Any]]] = [
        *((table, where, {"id": conversation_id}) for table, where in _ARCHIVED.items()),
        *((table, "conversation = ANY(:keys)", {"keys": keys}) for table in _RECORDS if keys),
    ]
    found = bool(keys)
    for table, where, values in targets:
        if table not in present:
            continue
        if dry_run:
            query = f"SELECT EXISTS (SELECT FROM {table} s WHERE {where})"
            found = bool(await conn.scalar(text(query), values)) or found
        else:
            deleted = await conn.execute(text(f"DELETE FROM {table} s WHERE {where}"), values)
            found = deleted.rowcount > 0 or found
    if keys and not dry_run:
        await conn.execute(text("DELETE FROM conversations WHERE id = ANY(:keys)"), {"keys": keys})
    return Erasure.ERASED if found else Erasure.ABSENT
