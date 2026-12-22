"""Puts conversations the `/v2` conversion rewrote back to their before-images.

`python -m harness.db.conversion_restore [--apply] [--conversation PK ...]` walks the
harness's conversations one transaction each, for a rollback to a release that reads
version 1 datasets. `--drop-triggers` and `--create-triggers`, each with or without
`--apply`, drop and put back the triggers it depends on instead (below).

A conversion (`harness.db.price_key_rewrite`, run by the sweep or by a load) records
the conversation in `plan_rewrite_conversations` under targets `v2_conversion`
(`plan_rewrite.CONVERSION_TARGETS`), or `v2_conversion_with_refusals` when it
refused a dataset (`plan_rewrite.CONVERSION_WITH_REFUSALS_TARGETS`), with the id of its transaction (`written_xid`),
and in `plan_rewrite_backup` the before-image of the conversation's row and of each
row it changed, and the key of each turn record it added (`ADDED_ROW`). For each
conversation this job:

1. Locks its row `FOR UPDATE NOWAIT` under the migrations' advisory lock; a refused
   lock or a live lease is `busy`.
2. Finds the latest record of it in `plan_rewrite_backup` that is a restore's or a
   conversion's. A `price_key_rewrite` record moved keys of a conversation already
   on `/v2`, and holds no version 1 rows. A restore's record means it is restored already
   (`restored_already`). A conversion's record with no `written_xid`, written before
   migration `0008_conversation_last_write_xid.sql`, counts as none. With neither,
   the conversation's stamp decides: unstamped,
   no conversion wrote it and the release it rolls back to reads it as it is
   (`not_converted`); stamped, it was born on `/v2`, created stamped
   (`harness.turn.conversation.store.store`), with no before-image to go back to
   (`v2_born`), or `--drop-backup` dropped its before-images (`no_backup`): the run
   found no backup table, or `plan_rewrite_conversations` still records a
   conversion of it, as a `--drop-backup` that kept other conversations leaves it. Either is left as it is; the release it rolls back to
   cannot read it, and it reads again once `/v2` returns.
3. Compares the conversation's `last_write_xid` with the conversion's
   `written_xid`. Triggers set `last_write_xid` to the writing transaction's id on
   every write of a row this job puts back, whatever runs it
   (`0008_conversation_last_write_xid.sql`). Another id means a write followed the
   conversion, a `/v2` turn or a rewrite job say, which the before-images do not
   hold and a restore would lose: the conversation is left as it is
   (`written_since`).
4. Writes the before-images back: the conversation's `turn_state`, each turn
   record, card entry and cursor state, and each card lineage, inserted again where
   the conversion deleted it; and deletes each turn record the conversion added. It
   bumps the conversation's `version` and each restored cursor's, so a holder of
   the converted rows fails its next write. The rows it replaces are kept in
   `plan_rewrite_backup` under this run's id, and the run is recorded under targets
   `TARGETS_NAME`, so a rerun changes nothing and the restored conversation, no
   longer stamped, is converted again once `/v2` returns.

The job shares the rewrite jobs' session lock. Where `--drop-backup` dropped the
record tables, it reads none and creates none, so each run finds them gone and names
a stamped conversation `no_backup`. Once a later rewrite job creates them again,
empty (`plan_rewrite.ensure_tables`), a converted conversation reads `v2_born`: a
restore after the last drop falls outside the rollback window that drop waits out.
A conversation whose restore raises is rolled
back and reported `error` with the exception's message, and the run goes on to the
next; a connection the database closed ends the run. Modes: the default dry run does
every write in each conversation's transaction and rolls it back, so it commits
nothing. `--apply` commits.

A run refuses, with exit 1 and nothing changed, when one of the triggers of
`0008_conversation_last_write_xid.sql` is missing or disabled: a write made without
them leaves `last_write_xid` at the conversion's, and the restore would put a
before-image over it. Two verbs act on those triggers, each in one transaction that
locks the tables they are on in ACCESS EXCLUSIVE mode, rolled back unless `--apply` is
given. A lock not granted within `_VERB_LOCK_TIMEOUT_S` rolls the attempt back, and
after `_VERB_ATTEMPTS` of them the verb exits 3 with nothing changed. They create no
record table:

- `--drop-triggers` drops them and their functions, for an image older than the
  migration, whose turn writes can deadlock on them. It refuses with exit 1, changing
  nothing, while any conversation could still be restored, and names each. It refuses
  too when `plan_rewrite_backup` holds rows and `plan_rewrite_conversations`, or its
  `written_xid`, is missing, since what could be restored cannot be read.
- `--create-triggers` runs the packaged migration file again, after dropping what is
  left of its triggers, which also puts back `written_xid` and its default where
  `plan_rewrite_conversations` exists. With all of these in place it changes nothing.
  It refuses with exit 1 where the migration is not recorded as applied, since a start
  of this image applies it. A conversation that could be restored when the triggers are
  missing may hold a write nothing recorded, so it is marked written (`last_write_xid`
  takes this transaction's id), and a restore then leaves it `written_since`.

Output: a start line naming the mode and the `restore_id`, one JSON line per
conversation with a change or a problem, and one summary line counting each outcome.
A trigger verb prints the start line and one line naming its outcome instead.
Exit status: 0 when nothing is left, 1 when a conversation errs or the database
refused, 3 when only `busy` conversations remain, 2 on a usage error or with no
database configured. `not_converted`, `v2_born`, `no_backup` and `written_since`
conversations are reported and counted, and leave the status at 0.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, TextIO

import asyncpg
from common.service.failure import describe_failure, failure_names
from common.service.job import job
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db import plan_rewrite
from harness.db.engine import DATABASE_NOW, run_job
from harness.db.migrate import MIGRATION_CALL_TIMEOUT_S, MIGRATIONS_DIR, bound_and_lock
from harness.db.price_key_rewrite import ADDED_ROW

logger = logging.getLogger(__name__)

TARGETS_NAME: Final = "conversion_restore"
_CARD_LINEAGE: Final = "conversation_card_lineage"

# Each table a conversion changes rows of: its key columns, the columns a restore
# writes back, and whether a restored row's `version` is bumped.
_RESTORED: Final[dict[str, tuple[tuple[str, ...], tuple[str, ...], bool]]] = {
    "conversations": (("id",), ("turn_state",), True),
    "conversation_turns": (("conversation", "position"), ("record",), False),
    "conversation_components": (("conversation", "component_id"), ("entry",), False),
    "turn_cursors": (("id",), ("state",), True),
    _CARD_LINEAGE: (
        ("conversation", "component_id"),
        ("spec_id", "requested_spec_id", "members"),
        False,
    ),
}

# The latest record of each conversation in the backup table that a conversion (either
# of $1) or a restore ($2) wrote: its run, which of the two it is, whether it holds the
# transaction that wrote it, and whether a later transaction wrote a row a restore
# puts back (`conversations.last_write_xid`). `{only}` narrows the conversations.
_LATEST_RECORDS: Final = (
    "SELECT DISTINCT ON (b.conversation) b.conversation, b.rewrite_id, c.targets, "
    "c.written_xid IS NOT NULL AS has_xid, "
    "v.last_write_xid IS DISTINCT FROM c.written_xid AS written_since "
    f"FROM {plan_rewrite.BACKUP_TABLE} b "
    f"JOIN {plan_rewrite.CONVERSATIONS_TABLE} c "
    "ON c.rewrite_id = b.rewrite_id AND c.conversation = b.conversation "
    "JOIN conversations v ON v.id = b.conversation "
    "WHERE b.table_name = 'conversations' AND (c.targets = ANY($1::text[]) OR c.targets = $2) "
    "{only}ORDER BY b.conversation, b.taken_at DESC"
)
_LATEST: Final = _LATEST_RECORDS.format(only="AND b.conversation = $3 ")
# The conversations a restore would put back, whether or not one is busy.
_RESTORABLE: Final = (
    f"SELECT conversation FROM ({_LATEST_RECORDS.format(only='')}) latest "
    "WHERE targets = ANY($1::text[]) AND has_xid AND NOT written_since ORDER BY conversation"
)
# The targets a conversion is recorded under.
_CONVERSIONS: Final = (
    plan_rewrite.CONVERSION_TARGETS,
    plan_rewrite.CONVERSION_WITH_REFUSALS_TARGETS,
)
# Whether `plan_rewrite_conversations` records a conversion of a conversation, which
# a `--drop-backup` that kept other conversations' before-images leaves.
_CONVERSION_RECORDED: Final = (
    f"SELECT EXISTS (SELECT FROM {plan_rewrite.CONVERSATIONS_TABLE} "
    "WHERE conversation = $1 AND targets = ANY($2::text[]) AND written_xid IS NOT NULL)"
)
# Whether a conversation is stamped converted.
_STAMPED: Final = (
    f"SELECT coalesce((turn_state ->> '{plan_rewrite.CONVERSION_STAMP}') = 'true', false) "
    "FROM conversations WHERE id = $1"
)

# The migration that sets `conversations.last_write_xid`, and the triggers, as
# `(trigger, table)`, and functions it creates, read from the file itself.
_TRIGGERS_MIGRATION: Final = MIGRATIONS_DIR / "0008_conversation_last_write_xid.sql"
_TRIGGERS: Final[tuple[tuple[str, str], ...]] = tuple(
    re.findall(r"^CREATE TRIGGER (\w+)\s[^;]*?\sON (\w+)", _TRIGGERS_MIGRATION.read_text(), re.M)
)
_TRIGGER_FUNCTIONS: Final[tuple[str, ...]] = tuple(
    re.findall(r"^CREATE OR REPLACE FUNCTION (\w+)\(", _TRIGGERS_MIGRATION.read_text(), re.M)
)
# The tables the triggers are on, `conversations` first, as every writer locks them.
_TRIGGER_TABLES: Final = tuple(dict.fromkeys(table for _, table in _TRIGGERS))
# Which of the triggers $1, on the tables $2, are missing or do not fire.
_MISSING_TRIGGERS: Final = (
    "SELECT name FROM unnest($1::text[], $2::text[]) WITH ORDINALITY AS w(name, on_table, place) "
    "WHERE NOT EXISTS (SELECT FROM pg_trigger t WHERE t.tgrelid = to_regclass(w.on_table) "
    "AND t.tgname = w.name AND t.tgenabled IN ('O', 'A')) ORDER BY place"
)
# Whether `plan_rewrite_conversations` is absent, or holds `written_xid` with its default.
_RECORD_XID_SET: Final = (
    "SELECT to_regclass($1) IS NULL OR EXISTS (SELECT FROM pg_attribute a "
    "JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
    "WHERE a.attrelid = to_regclass($1) AND a.attname = 'written_xid' AND NOT a.attisdropped "
    "AND pg_get_expr(d.adbin, d.adrelid) = 'pg_current_xact_id()')"
)
# The record table $1, when it is missing, or `written_xid` when the table lacks it.
_MISSING_RECORDS: Final = (
    "SELECT $1::text AS name WHERE to_regclass($1) IS NULL "
    "UNION ALL SELECT 'written_xid' WHERE to_regclass($1) IS NOT NULL "
    "AND NOT EXISTS (SELECT FROM pg_attribute WHERE attrelid = to_regclass($1) "
    "AND attname = 'written_xid' AND NOT attisdropped)"
)
# A live transaction can hold a later one of `_TRIGGER_TABLES` and wait for an earlier
# one, a deadlock with a verb that holds the earlier. PostgreSQL looks for deadlocks once
# a wait passes `deadlock_timeout`, 1 s by default, and may then abort the live side. The
# verb's waits for the five tables together stay at half that, so it always gives up first.
_VERB_LOCK_TIMEOUT_S: Final = 0.1
_VERB_RETRY_PAUSE_S: Final = 1.0
# About 30 s of attempts.
_VERB_ATTEMPTS: Final = 25
# The longest one statement of a verb may hold the tables.
_VERB_STATEMENT_TIMEOUT_S: Final = 5.0


class Outcome(StrEnum):
    RESTORED = "restored"
    RESTORED_ALREADY = "restored_already"
    NOT_CONVERTED = "not_converted"
    V2_BORN = "v2_born"
    NO_BACKUP = "no_backup"
    WRITTEN_SINCE = "written_since"
    BUSY = "busy"
    GONE = "gone"


class Mode(StrEnum):
    DRY_RUN = "dry_run"
    APPLY = "apply"


class TriggerVerb(StrEnum):
    DROP = "drop_triggers"
    CREATE = "create_triggers"


def _where(key: Sequence[str], start: int) -> str:
    return " AND ".join(f"{column} = ${start + index}" for index, column in enumerate(key))


async def _current(conn: Any, table: str, image: dict[str, Any]) -> str | None:
    """The row of `table` `image` keys, as it stands, or `None` where it is gone."""
    key = _RESTORED[table][0]
    return await conn.fetchval(
        f"SELECT row_to_json(t)::text FROM {table} t WHERE {_where(key, 1)}",
        *(image[column] for column in key),
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )


async def _put_back(conn: Any, table: str, whole: str) -> str | None:
    """Write the before-image `whole` of a `table` row back, returning the row it
    replaces (`None` where the row was gone, and is inserted again)."""
    image = json.loads(whole)
    key, columns, bump = _RESTORED[table]
    replaced = await _current(conn, table, image)
    if replaced is None:
        # Only a card lineage is deleted by a conversion.
        await conn.execute(
            f"INSERT INTO {table} SELECT * FROM json_populate_record(NULL::{table}, $1::json)",
            whole,
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
        return None
    assignments = [f"{column} = r.{column}" for column in columns]
    if bump:
        assignments.append(f"version = {table}.version + 1")
    keyed = " AND ".join(f"{table}.{column} = r.{column}" for column in key)
    await conn.execute(
        f"UPDATE {table} SET {', '.join(assignments)} "
        f"FROM json_populate_record(NULL::{table}, $1::json) r WHERE {keyed}",
        whole,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    return replaced


async def _delete_added(conn: Any, table: str, whole: str) -> str | None:
    """Delete the row of `table` a conversion added, whose key `whole` holds, returning
    it as it stood."""
    image = json.loads(whole)
    key = _RESTORED[table][0]
    replaced = await _current(conn, table, image)
    await conn.execute(
        f"DELETE FROM {table} WHERE {_where(key, 1)}",
        *(image[column] for column in key),
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    return replaced


async def restore_conversation(
    conn: Any,
    pk: int,
    *,
    restore_id: str,
    time_sql: str = DATABASE_NOW,
    backup_held: bool = True,
) -> Outcome:
    """Restore conversation `pk` to the before-images of its latest conversion in the
    open transaction on `conn`, as the module states. `backup_held` is whether the run
    found the backup table, which `--drop-backup` drops. The caller commits or rolls
    back."""
    await bound_and_lock(conn)
    try:
        row = await plan_rewrite.locked(conn, pk, lock=True, time_sql=time_sql)
    except plan_rewrite._BusyError:
        return Outcome.BUSY
    if row is None:
        return Outcome.GONE
    latest = None
    if backup_held:
        await plan_rewrite.ensure_tables(conn)
        latest = await conn.fetchrow(
            _LATEST, list(_CONVERSIONS), TARGETS_NAME, pk, timeout=MIGRATION_CALL_TIMEOUT_S
        )
    if latest is not None and latest["targets"] == TARGETS_NAME:
        return Outcome.RESTORED_ALREADY
    if latest is None or not latest["has_xid"]:
        return await _unrecorded(conn, pk, backup_held=backup_held)
    if latest["written_since"]:
        return Outcome.WRITTEN_SINCE
    images = await conn.fetch(
        f"SELECT table_name, row::text AS whole FROM {plan_rewrite.BACKUP_TABLE} "
        "WHERE rewrite_id = $1 AND conversation = $2 ORDER BY taken_at",
        latest["rewrite_id"],
        pk,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    replaced: list[tuple[str, str]] = []
    for image in images:
        table, whole = image["table_name"], image["whole"]
        if table.startswith(ADDED_ROW):
            table = table.removeprefix(ADDED_ROW)
            current = await _delete_added(conn, table, whole)
        else:
            current = await _put_back(conn, table, whole)
        if current is not None:
            replaced.append((table, current))
    await plan_rewrite.record(
        conn, pk=pk, revisions={}, rewrite_id=restore_id, targets=TARGETS_NAME
    )
    await conn.executemany(
        f"INSERT INTO {plan_rewrite.BACKUP_TABLE} (rewrite_id, conversation, table_name, row) "
        "VALUES ($1, $2, $3, $4::text::json)",
        [(restore_id, pk, table, whole) for table, whole in replaced],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    await conn.execute("SET CONSTRAINTS ALL IMMEDIATE")
    return Outcome.RESTORED


async def _unrecorded(conn: Any, pk: int, *, backup_held: bool) -> Outcome:
    """The outcome of conversation `pk`, which no conversion or restore record names,
    or whose latest record is a conversion's from before records held their
    transaction: `not_converted` unstamped, else `v2_born`, or `no_backup` when the
    run found no backup table or a conversion of it is recorded with no before-image
    left."""
    if not await conn.fetchval(_STAMPED, pk, timeout=MIGRATION_CALL_TIMEOUT_S):
        return Outcome.NOT_CONVERTED
    if not backup_held:
        return Outcome.NO_BACKUP
    recorded = await conn.fetchval(
        _CONVERSION_RECORDED, pk, list(_CONVERSIONS), timeout=MIGRATION_CALL_TIMEOUT_S
    )
    return Outcome.NO_BACKUP if recorded else Outcome.V2_BORN


@dataclass
class Summary:
    mode: Mode
    restore_id: str
    outcomes: Counter[str] = field(default_factory=Counter)
    left: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    def line(self) -> dict[str, Any]:
        return {
            "event": "conversion_restore_summary",
            "mode": self.mode.value,
            "restore_id": self.restore_id,
            "outcomes": dict(sorted(self.outcomes.items())),
            "left": dict(sorted(self.left.items())),
        }

    def status(self) -> int:
        if any(reason != Outcome.BUSY for reason in self.left):
            return 1
        return 3 if self.left else 0


def _report(out: TextIO, line: dict[str, Any]) -> None:
    print(json.dumps(line, sort_keys=True), file=out, flush=True)


async def _backup_held(conn: Any) -> bool:
    return await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", plan_rewrite.BACKUP_TABLE)


async def missing_triggers(conn: Any) -> list[str]:
    """The triggers of `0008_conversation_last_write_xid.sql` that are missing or
    disabled, in the file's order."""
    records = await conn.fetch(
        _MISSING_TRIGGERS,
        [name for name, _ in _TRIGGERS],
        [table for _, table in _TRIGGERS],
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    return [record["name"] for record in records]


async def _missing_records(conn: Any) -> list[str]:
    """What keeps a restore's candidates from being read: `plan_rewrite_conversations`,
    or its `written_xid` column, missing while `plan_rewrite_backup` holds rows."""
    if not await _backup_held(conn) or not await conn.fetchval(
        f"SELECT EXISTS (SELECT FROM {plan_rewrite.BACKUP_TABLE})"
    ):
        return []
    records = await conn.fetch(_MISSING_RECORDS, plan_rewrite.CONVERSATIONS_TABLE)
    return [record["name"] for record in records]


async def _restorable(conn: Any) -> list[int]:
    """The conversations a restore would put back. With no before-images, or no record
    of which conversion took them, there are none."""
    if not await _backup_held(conn) or not await conn.fetchval(
        "SELECT to_regclass($1) IS NOT NULL", plan_rewrite.CONVERSATIONS_TABLE
    ):
        return []
    records = await conn.fetch(
        _RESTORABLE, list(_CONVERSIONS), TARGETS_NAME, timeout=MIGRATION_CALL_TIMEOUT_S
    )
    return [record["conversation"] for record in records]


async def _drop_triggers(conn: Any) -> None:
    drops = [f"DROP TRIGGER IF EXISTS {name} ON {table}" for name, table in _TRIGGERS]
    drops += [f"DROP FUNCTION IF EXISTS {name}()" for name in _TRIGGER_FUNCTIONS]
    await conn.execute("; ".join(drops), timeout=MIGRATION_CALL_TIMEOUT_S)


def _report_verb(
    out: TextIO, verb: TriggerVerb, mode: Mode, fields: dict[str, Any], *, committed: bool = False
) -> None:
    _report(
        out,
        {"event": "conversion_restore_triggers", "verb": verb.value, "mode": mode.value}
        | {"committed": committed}
        | fields,
    )


async def _change_triggers(conn: Any, verb: TriggerVerb, *, mode: Mode, out: TextIO) -> int:
    """Run `verb` on `conn`, trying again while a lock is not granted, print its line
    and return the exit status."""
    for attempt in range(_VERB_ATTEMPTS):
        if attempt:
            await asyncio.sleep(_VERB_RETRY_PAUSE_S)
        try:
            status, fields, committed = await _attempt(conn, verb, mode=mode)
        except (asyncpg.LockNotAvailableError, asyncpg.DeadlockDetectedError):
            continue
        _report_verb(out, verb, mode, fields, committed=committed)
        return status
    print(
        f"conversion_restore: {verb.value} busy: other transactions held one of "
        f"{', '.join(_TRIGGER_TABLES)} at each of {_VERB_ATTEMPTS} attempts; nothing "
        "changed, run it again",
        file=sys.stderr,
    )
    _report_verb(out, verb, mode, {"outcome": "busy"})
    return 3


async def _attempt(conn: Any, verb: TriggerVerb, *, mode: Mode) -> tuple[int, dict[str, Any], bool]:
    """One transaction of `verb`, committed only under `Mode.APPLY` and when it does not
    refuse: its status, its line's fields and whether it committed.

    The tables are locked before anything is read, so a conversion in flight commits
    first and is counted, and no write lands between the read and the change."""
    transaction = conn.transaction()
    await transaction.start()
    try:
        await bound_and_lock(
            conn, timeout_s=_VERB_STATEMENT_TIMEOUT_S, lock_timeout_s=_VERB_LOCK_TIMEOUT_S
        )
        await conn.execute(
            f"LOCK TABLE {', '.join(_TRIGGER_TABLES)} IN ACCESS EXCLUSIVE MODE",
            timeout=MIGRATION_CALL_TIMEOUT_S,
        )
        status, fields = await (_drop if verb is TriggerVerb.DROP else _create)(conn)
    except BaseException:
        await transaction.rollback()
        raise
    committed = status == 0 and mode is Mode.APPLY
    if committed:
        await transaction.commit()
    else:
        await transaction.rollback()
    return status, fields, committed


async def _drop(conn: Any) -> tuple[int, dict[str, Any]]:
    """`--drop-triggers`, as the module states it: its status and its line's fields."""
    if unread := await _missing_records(conn):
        print(
            f"conversion_restore: --drop-triggers refused: {plan_rewrite.BACKUP_TABLE} holds "
            f"before-images and {', '.join(unread)} is missing, so which conversations could "
            "still be restored cannot be read; nothing changed",
            file=sys.stderr,
        )
        return 1, {"outcome": "refused", "missing_records": unread}
    if restorable := await _restorable(conn):
        print(
            f"conversion_restore: --drop-triggers refused: {len(restorable)} converted "
            "conversations could still be restored, and without the triggers a restore "
            "cannot tell a later write; run the restore with --apply first; nothing changed",
            file=sys.stderr,
        )
        return 1, {"outcome": "refused", "restorable": restorable}
    missing = await missing_triggers(conn)
    present = [name for name, _ in _TRIGGERS if name not in missing]
    await _drop_triggers(conn)
    return 0, {"outcome": "dropped" if present else "nothing_to_do", "triggers": present}


async def _create(conn: Any) -> tuple[int, dict[str, Any]]:
    """`--create-triggers`, as the module states it: its status and its line's fields."""
    if not await conn.fetchval(
        "SELECT EXISTS (SELECT FROM harness_schema_migrations WHERE version = $1)",
        _TRIGGERS_MIGRATION.name,
    ):
        print(
            f"conversion_restore: --create-triggers refused: {_TRIGGERS_MIGRATION.name} is "
            "not recorded as applied, and a start of this image applies it; nothing changed",
            file=sys.stderr,
        )
        return 1, {"outcome": "refused"}
    missing = await missing_triggers(conn)
    xid_set = await conn.fetchval(_RECORD_XID_SET, plan_rewrite.CONVERSATIONS_TABLE)
    if not missing and xid_set:
        return 0, {"outcome": "nothing_to_do", "triggers": []}
    await _drop_triggers(conn)
    await conn.execute(_TRIGGERS_MIGRATION.read_text(), timeout=MIGRATION_CALL_TIMEOUT_S)
    # With every trigger in place until now, each write was recorded.
    marked = await _restorable(conn) if missing else []
    await conn.execute(
        "UPDATE conversations SET last_write_xid = pg_current_xact_id() "
        "WHERE id = ANY($1::bigint[])",
        marked,
        timeout=MIGRATION_CALL_TIMEOUT_S,
    )
    return 0, {
        "outcome": "created",
        "triggers": missing,
        "written_xid_set": not xid_set,
        "marked_written": marked,
    }


async def run(
    engine: AsyncEngine,
    *,
    mode: Mode,
    conversations: Sequence[int] = (),
    triggers: TriggerVerb | None = None,
    time_sql: str = DATABASE_NOW,
    out: TextIO = sys.stdout,
) -> int:
    """Restore `conversations` (every conversation when empty) on `engine` under
    `mode`, or run the verb `triggers` instead when given; print the report to `out`
    and return the exit status."""
    summary = Summary(mode=mode, restore_id=uuid.uuid4().hex)
    _report(
        out,
        {"event": "conversion_restore_start", "mode": mode.value, "restore_id": summary.restore_id},
    )
    try:
        async with engine.connect() as sa_conn:
            raw = await sa_conn.get_raw_connection()
            conn = raw.driver_connection
            assert conn is not None
            if not await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", plan_rewrite.RUN_LOCK_KEY
            ):
                print("conversion_restore: another run holds the lock", file=sys.stderr)
                if triggers is not None:
                    _report_verb(out, triggers, mode, {"outcome": "run_locked"})
                return 1
            try:
                if triggers is not None:
                    return await _change_triggers(conn, triggers, mode=mode, out=out)
                if missing := await missing_triggers(conn):
                    print(
                        "conversion_restore: refused: a conversation written since its "
                        f"conversion cannot be told without the triggers {', '.join(missing)}; "
                        "nothing changed",
                        file=sys.stderr,
                    )
                    _report(out, summary.line() | {"missing_triggers": missing})
                    return 1
                backup_held = await _backup_held(conn)
                named = list(dict.fromkeys(conversations))
                records = await conn.fetch(
                    "SELECT id, conversation_id FROM conversations "
                    "WHERE cardinality($1::bigint[]) = 0 OR id = ANY($1::bigint[]) ORDER BY id",
                    named,
                )
                public = {record["id"]: record["conversation_id"] for record in records}
                for pk in named or list(public):
                    await _one(conn, summary, pk, public.get(pk), time_sql, out, backup_held)
            finally:
                await conn.execute("SELECT pg_advisory_unlock($1)", plan_rewrite.RUN_LOCK_KEY)
    except plan_rewrite.DATABASE_ERRORS as exc:
        print(f"conversion_restore: refused: {describe_failure(exc)}", file=sys.stderr)
        if triggers is not None:
            _report_verb(out, triggers, mode, {"outcome": "error", "error": type(exc).__name__})
        else:
            _report(out, summary.line())
        return 1
    _report(out, summary.line())
    return summary.status()


async def _one(
    conn: Any,
    summary: Summary,
    pk: int,
    public_id: str | None,
    time_sql: str,
    out: TextIO,
    backup_held: bool,
) -> None:
    """Restore conversation `pk` in a transaction of its own, committed only under
    `Mode.APPLY`. An exception rolls it back and reports it `error`, and the run goes
    on; a connection the database closed ends the run. An `asyncpg.DataError`, an
    argument a before-image holds that its column refuses, is one conversation's."""
    transaction = conn.transaction()
    await transaction.start()
    try:
        outcome = await restore_conversation(
            conn, pk, restore_id=summary.restore_id, time_sql=time_sql, backup_held=backup_held
        )
    except Exception as exc:
        if conn.is_closed():
            raise
        logger.warning("conversion_restore: conversation %s failed", pk, exc_info=True)
        await transaction.rollback()
        summary.left["error"].append(pk)
        _report(
            out,
            {"conversation": pk, "conversation_id": public_id, "outcome": "error"}
            | {"error": type(exc).__name__}
            | failure_names(exc),
        )
        return
    if outcome is Outcome.RESTORED and summary.mode is Mode.APPLY:
        await transaction.commit()
    else:
        await transaction.rollback()
    summary.outcomes[outcome.value] += 1
    if outcome is Outcome.BUSY:
        summary.left[outcome.value].append(pk)
    if outcome is not Outcome.RESTORED_ALREADY:
        shown = (
            "would_restore"
            if outcome is Outcome.RESTORED and summary.mode is Mode.DRY_RUN
            else outcome.value
        )
        _report(out, {"conversation": pk, "conversation_id": public_id, "outcome": shown})


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m harness.db.conversion_restore",
        description="Restore conversations the /v2 conversion rewrote to their "
        "before-images. A dry run, rolled back, unless --apply is given.",
    )
    parser.add_argument(
        "--apply", action="store_true", help="commit each conversation's restore, or the verb"
    )
    verbs = parser.add_mutually_exclusive_group()
    verbs.add_argument(
        "--drop-triggers",
        dest="triggers",
        action="store_const",
        const=TriggerVerb.DROP,
        help=f"drop the triggers of {_TRIGGERS_MIGRATION.name}, once nothing can be restored",
    )
    verbs.add_argument(
        "--create-triggers",
        dest="triggers",
        action="store_const",
        const=TriggerVerb.CREATE,
        help=f"put back the triggers of {_TRIGGERS_MIGRATION.name}",
    )
    parser.add_argument(
        "--conversation",
        type=int,
        action="append",
        default=[],
        metavar="PK",
        help="limit the run to this conversations.id; repeatable",
    )
    arguments = parser.parse_args(argv)
    if arguments.triggers is not None and arguments.conversation:
        parser.error("the triggers are every conversation's, so --conversation does not apply")
    return arguments


@job(TARGETS_NAME)
def main(argv: Sequence[str] | None = None) -> int:
    """Run the chosen mode and print its report. Returns the exit status."""
    arguments = _arguments(argv)
    mode = Mode.APPLY if arguments.apply else Mode.DRY_RUN

    async def work(engine: AsyncEngine) -> int:
        return await run(
            engine,
            mode=mode,
            conversations=arguments.conversation,
            triggers=arguments.triggers,
        )

    return run_job(TARGETS_NAME, work)


if __name__ == "__main__":
    sys.exit(main())
