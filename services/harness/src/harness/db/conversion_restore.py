"""Puts the conversations the `/v2` conversion wrote back as the previous image reads them.

`python -m harness.db.price_key_rewrite --restore [--apply] [--conversation PK ...]`
runs it, and `--reopen` undoes its closes once the image that converts serves again.

The conversion (`harness.db.price_key_rewrite`, run by the sweep or by
`StudioStore.load`) writes a conversation once, under targets `CONVERSION_TARGETS`
in `plan_rewrite_conversations`, after it keeps the whole conversation as it was in
`plan_rewrite_backup`: every row of every table that holds the conversation's data
(`IMAGE_TABLES`). For each conversation the restore selects:

1. Lock its row as the sweep does (`Locking.JOB`: the migrations' advisory lock, the
   row `FOR UPDATE NOWAIT`); a refused lock or a live lease is `busy`.
2. A conversation without the stamp (`plan_rewrite.CONVERSION_STAMP`) is `unchanged`:
   the previous image reads it as it is.
3. A stamped conversation with a whole image is `restored`: every row it holds now
   is deleted and the image of its latest conversion is inserted, so the stamp, the
   aliases and the converted records go, and so does every turn, card, approval and
   run added after the conversion, which the previous image cannot read. The
   conversation's `version` moves past the stored one and each restored cursor's
   past its own, and the lease is cleared, so caches and stalled holders see the
   change.
4. A stamped conversation with no whole image, one born on `/v2` or converted before
   the conversion kept whole images, is `closed`: its `principal` takes the prefix
   `CLOSED_PRINCIPAL_PREFIX`, so the previous image, which finds a conversation by
   its principal and public id, neither lists nor loads it. Its rows stay as they are.
   A conversation closed already is `unchanged`.

Each write records the conversation under targets `RESTORE_TARGETS` and keeps the rows
it replaces in `plan_rewrite_backup`, so a dropped turn stays readable until
`plan_rewrite --drop-backup`. The job shares the record jobs' session lock.

`--reopen` takes the prefix off each closed conversation, for when the image that
reads `/v2` serves again. A closed conversation whose principal and public id another
conversation took meanwhile is left as `conflict`.

Modes: the default dry run does every write and rolls back; `--apply` commits. Output:
a start line naming the mode and the `rewrite_id`, one JSON line per conversation
written or left, and a summary line counting the conversations by outcome. Exit
status: 0 when nothing is left over, 1 when a conversation errs or conflicts or the
database refused, 3 when only `busy` conversations remain, 2 on a usage error or with
no database configured.
"""

from __future__ import annotations

import json
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, TextIO

import asyncpg
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db import plan_rewrite
from harness.db.engine import DATABASE_NOW
from harness.db.migrate import MIGRATION_CALL_TIMEOUT_S, bound_and_lock

# The targets the conversion records a conversation under, beside its whole image.
CONVERSION_TARGETS: Final = "v2_conversion"
# The targets a restore or a reopen records a conversation under.
RESTORE_TARGETS: Final = "conversion_restore"
# The prefix a closed conversation's principal takes.
CLOSED_PRINCIPAL_PREFIX: Final = "closed-for-v1:"

# Every table holding a conversation's data, in an order that inserts a parent row
# before its children, each with how its rows reach the conversation
# (`plan_rewrite._SCOPES`).
IMAGE_TABLES: Final[tuple[tuple[str, str], ...]] = (
    ("conversations", "self"),
    ("conversation_turns", "conversation"),
    ("conversation_components", "conversation"),
    ("conversation_write_tokens", "conversation"),
    ("conversation_approvals", "conversation"),
    ("conversation_card_lineage", "conversation"),
    ("runs", "conversation"),
    ("run_plans", "conversation"),
    ("run_keys", "conversation"),
    ("turn_cursors", "conversation"),
    ("turn_specs", "turn"),
    ("turn_answers", "turn"),
    ("agent_records", "turn"),
    ("turn_frame_lineage", "turn"),
)
# The columns of a conversation's row a restore leaves as they stand: its id, and the
# version, clock and lease it moves itself.
_KEPT: Final = frozenset(
    {"id", "version", "updated_at", "lease_segment_id", "lease_owner", "lease_expires_at"}
)


async def read_image(conn: Any, pk: int) -> list[tuple[str, str]]:
    """Every row conversation `pk` holds, as `(table, row_to_json text)`, in
    `IMAGE_TABLES` order."""
    image: list[tuple[str, str]] = []
    for table, scope in IMAGE_TABLES:
        rows = await conn.fetch(
            f"SELECT row_to_json(t)::text AS whole FROM {table} t "
            f"WHERE t.{plan_rewrite._SCOPES[scope]} ORDER BY 1",
            pk,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
        image.extend((table, row["whole"]) for row in rows)
    return image


async def keep_image(
    conn: Any, pk: int, *, rewrite_id: str, image: Sequence[tuple[str, str]]
) -> None:
    """Keep `image`, rows of conversation `pk`, in the backup under `rewrite_id`."""
    await conn.executemany(
        f"INSERT INTO {plan_rewrite.BACKUP_TABLE} (rewrite_id, conversation, table_name, row) "
        "VALUES ($1, $2, $3, $4::text::json)",
        [(rewrite_id, pk, table, row) for table, row in image],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )


class Outcome(StrEnum):
    """What a restore or a reopen did with one conversation."""

    RESTORED = "restored"
    CLOSED = "closed"
    REOPENED = "reopened"
    UNCHANGED = "unchanged"
    BUSY = "busy"
    GONE = "gone"
    CONFLICT = "conflict"
    ERROR = "error"


class Mode(StrEnum):
    DRY_RUN = "dry_run"
    APPLY = "apply"


class Action(StrEnum):
    RESTORE = "restore"
    REOPEN = "reopen"


@dataclass
class Summary:
    action: Action
    mode: Mode
    rewrite_id: str
    outcomes: Counter[str] = field(default_factory=Counter)
    left: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    def line(self) -> dict[str, Any]:
        return {
            "event": f"conversion_{self.action.value}_summary",
            "mode": self.mode.value,
            "rewrite_id": self.rewrite_id,
            "outcomes": dict(sorted(self.outcomes.items())),
            "left": dict(sorted(self.left.items())),
        }

    def status(self) -> int:
        if any(reason != Outcome.BUSY for reason in self.left):
            return 1
        return 3 if self.left else 0


_LEFT: Final = frozenset({Outcome.BUSY, Outcome.GONE, Outcome.CONFLICT, Outcome.ERROR})


def _report(out: TextIO, line: dict[str, Any]) -> None:
    print(json.dumps(line, sort_keys=True), file=out, flush=True)


async def _latest_conversion(conn: Any, pk: int) -> str | None:
    """The `rewrite_id` of conversation `pk`'s latest conversion with a whole image."""
    return await conn.fetchval(
        f"SELECT c.rewrite_id FROM {plan_rewrite.CONVERSATIONS_TABLE} c "
        f"JOIN {plan_rewrite.BACKUP_TABLE} b "
        "ON b.rewrite_id = c.rewrite_id AND b.conversation = c.conversation "
        "WHERE c.conversation = $1 AND c.targets = $2 "
        "GROUP BY c.rewrite_id ORDER BY max(b.taken_at) DESC, c.rewrite_id LIMIT 1",
        pk,
        CONVERSION_TARGETS,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )


async def _record_tables_exist(conn: Any) -> bool:
    return await conn.fetchval(
        "SELECT to_regclass($1) IS NOT NULL AND to_regclass($2) IS NOT NULL",
        plan_rewrite.BACKUP_TABLE,
        plan_rewrite.CONVERSATIONS_TABLE,
    )


async def _columns(conn: Any, table: str) -> list[str]:
    return [
        row["attname"]
        for row in await conn.fetch(
            "SELECT attname FROM pg_attribute WHERE attrelid = $1::text::regclass "
            "AND attnum > 0 AND NOT attisdropped ORDER BY attnum",
            table,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
    ]


async def _put_back(conn: Any, pk: int, image: Sequence[tuple[str, str]]) -> None:
    """Replace every row conversation `pk` holds with `image`, moving its version
    and each restored cursor's past the stored ones and clearing its lease."""
    cursors = {
        row["id"]: row["version"]
        for row in await conn.fetch(
            "SELECT id, version FROM turn_cursors WHERE conversation = $1",
            pk,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
    }
    # Deleting the cursors deletes the rows of the turn-scoped tables.
    for table, scope in reversed(IMAGE_TABLES):
        if scope == "conversation":
            await conn.execute(
                f"DELETE FROM {table} WHERE conversation = $1",
                pk,
                timeout=MIGRATION_CALL_TIMEOUT_S,
            )
    (own,) = [row for table, row in image if table == "conversations"]
    columns = [c for c in await _columns(conn, "conversations") if c not in _KEPT]
    listed = ", ".join(columns)
    await conn.execute(
        f"UPDATE conversations SET ({listed}) = (SELECT {listed} FROM "
        "json_populate_record(NULL::conversations, $2::text::json)), "
        "version = version + 1, updated_at = now(), lease_segment_id = NULL, "
        "lease_owner = NULL, lease_expires_at = NULL WHERE id = $1",
        pk,
        own,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    for table, _ in IMAGE_TABLES[1:]:
        rows = [(row,) for held, row in image if held == table]
        if rows:
            await conn.executemany(
                f"INSERT INTO {table} OVERRIDING SYSTEM VALUE "
                f"SELECT * FROM json_populate_record(NULL::{table}, $1::text::json)",
                rows,
                timeout=MIGRATION_CALL_TIMEOUT_S,
            )
    restored = [json.loads(row) for table, row in image if table == "turn_cursors"]
    await conn.executemany(
        "UPDATE turn_cursors SET version = $2 WHERE id = $1",
        [
            (cursor["id"], max(cursor["version"], cursors.get(cursor["id"], -1)) + 1)
            for cursor in restored
        ],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    await conn.execute("SET CONSTRAINTS ALL IMMEDIATE")


async def _restore(conn: Any, pk: int, row: Any, rewrite_id: str) -> tuple[Outcome, Any]:
    state = json.loads(
        await conn.fetchval(
            "SELECT turn_state::text FROM conversations WHERE id = $1",
            pk,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
    )
    if state.get(plan_rewrite.CONVERSION_STAMP) is not True:
        return Outcome.UNCHANGED, None
    source = await _latest_conversion(conn, pk) if await _record_tables_exist(conn) else None
    if source is None:
        if row["principal"].startswith(CLOSED_PRINCIPAL_PREFIX):
            return Outcome.UNCHANGED, None
        await _record(conn, pk, rewrite_id)
        await conn.execute(
            "UPDATE conversations SET principal = $2 || principal, version = version + 1, "
            "updated_at = now(), lease_segment_id = NULL, lease_owner = NULL, "
            "lease_expires_at = NULL WHERE id = $1",
            pk,
            CLOSED_PRINCIPAL_PREFIX,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
        return Outcome.CLOSED, None
    image = [
        (record["table_name"], record["row"])
        for record in await conn.fetch(
            f"SELECT table_name, row::text AS row FROM {plan_rewrite.BACKUP_TABLE} "
            "WHERE rewrite_id = $1 AND conversation = $2",
            source,
            pk,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
    ]
    await _record(conn, pk, rewrite_id)
    await _put_back(conn, pk, image)
    return Outcome.RESTORED, source


async def _reopen(conn: Any, pk: int, row: Any, rewrite_id: str) -> tuple[Outcome, Any]:
    principal: str = row["principal"]
    if not principal.startswith(CLOSED_PRINCIPAL_PREFIX):
        return Outcome.UNCHANGED, None
    original = principal.removeprefix(CLOSED_PRINCIPAL_PREFIX)
    taken = await conn.fetchval(
        "SELECT id FROM conversations WHERE principal = $1 AND conversation_id = $2",
        original,
        row["conversation_id"],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    if taken is not None:
        return Outcome.CONFLICT, taken
    await _record(conn, pk, rewrite_id)
    await conn.execute(
        "UPDATE conversations SET principal = $2, version = version + 1, updated_at = now() "
        "WHERE id = $1",
        pk,
        original,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    return Outcome.REOPENED, None


async def _record(conn: Any, pk: int, rewrite_id: str) -> None:
    """Record the write of conversation `pk` and keep the rows it replaces."""
    await plan_rewrite.ensure_tables(conn)
    await plan_rewrite.record(
        conn, pk=pk, revisions={}, rewrite_id=rewrite_id, targets=RESTORE_TARGETS
    )
    await keep_image(conn, pk, rewrite_id=rewrite_id, image=await read_image(conn, pk))


async def _one(conn: Any, summary: Summary, pk: int, time_sql: str, out: TextIO) -> None:
    """Restore or reopen conversation `pk` in one transaction, committed only under
    `Mode.APPLY`."""
    transaction = conn.transaction()
    await transaction.start()
    commit = False
    try:
        await bound_and_lock(conn)
        try:
            row = await plan_rewrite.locked(conn, pk, lock=True, time_sql=time_sql)
        except (plan_rewrite._BusyError, asyncpg.LockNotAvailableError):
            row, outcome, detail = None, Outcome.BUSY, None
        else:
            if row is None:
                outcome, detail = Outcome.GONE, None
            elif summary.action is Action.RESTORE:
                outcome, detail = await _restore(conn, pk, row, summary.rewrite_id)
            else:
                outcome, detail = await _reopen(conn, pk, row, summary.rewrite_id)
        summary.outcomes[outcome.value] += 1
        if outcome in _LEFT:
            summary.left[outcome.value].append(pk)
        if outcome is Outcome.UNCHANGED:
            return
        line: dict[str, Any] = {
            "conversation": pk,
            "conversation_id": row["conversation_id"] if row is not None else None,
            "outcome": outcome.value,
            "applied": summary.mode is Mode.APPLY and outcome not in _LEFT,
        }
        if outcome is Outcome.RESTORED:
            line["from_rewrite_id"] = detail
        if outcome is Outcome.CONFLICT:
            line["taken_by"] = detail
        _report(out, line)
        commit = summary.mode is Mode.APPLY and outcome not in _LEFT
    finally:
        if commit:
            await transaction.commit()
        else:
            await transaction.rollback()


async def run(
    engine: AsyncEngine,
    *,
    action: Action,
    mode: Mode,
    conversations: Sequence[int] = (),
    time_sql: str = DATABASE_NOW,
    out: TextIO = sys.stdout,
) -> int:
    """Run `action` under `mode` over `conversations` (every conversation when
    empty) on `engine`; print the report to `out` and return the exit status."""
    summary = Summary(action=action, mode=mode, rewrite_id=uuid.uuid4().hex)
    _report(
        out,
        {
            "event": f"conversion_{action.value}_start",
            "mode": mode.value,
            "rewrite_id": summary.rewrite_id,
        },
    )
    try:
        async with engine.connect() as sa_conn:
            raw = await sa_conn.get_raw_connection()
            conn = raw.driver_connection
            assert conn is not None
            if not await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", plan_rewrite.RUN_LOCK_KEY
            ):
                print(f"conversion {action.value}: another run holds the lock", file=sys.stderr)
                return 1
            usable = True
            try:
                named = list(dict.fromkeys(conversations))
                pks = named or [
                    record["id"]
                    for record in await conn.fetch("SELECT id FROM conversations ORDER BY id")
                ]
                for index, pk in enumerate(pks):
                    try:
                        await _one(conn, summary, pk, time_sql, out)
                    except plan_rewrite.DATABASE_ERRORS as exc:
                        summary.outcomes[Outcome.ERROR.value] += 1
                        summary.left[Outcome.ERROR.value].append(pk)
                        _report(
                            out,
                            {
                                "conversation": pk,
                                "outcome": Outcome.ERROR.value,
                                "error": type(exc).__name__,
                            },
                        )
                        if plan_rewrite.lost(conn, exc):
                            usable = False
                            summary.left["not_reached"].extend(pks[index + 1 :])
                            break
            finally:
                if usable:
                    await conn.execute("SELECT pg_advisory_unlock($1)", plan_rewrite.RUN_LOCK_KEY)
                else:
                    await sa_conn.invalidate()
    except plan_rewrite.DATABASE_ERRORS as exc:
        print(f"conversion {action.value}: refused: {exc!r}", file=sys.stderr)
        _report(out, summary.line())
        return 1
    _report(out, summary.line())
    return summary.status()
