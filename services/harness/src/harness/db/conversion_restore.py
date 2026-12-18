"""Puts conversations the `/v2` conversion rewrote back to their before-images.

`python -m harness.db.conversion_restore [--apply] [--conversation PK ...]` walks the
harness's conversations one transaction each, for a rollback to a release that reads
version 1 datasets.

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

Output: a start line naming the mode and the `restore_id`, one JSON line per
conversation with a change or a problem, and one summary line counting each outcome.
Exit status: 0 when nothing is left, 1 when a conversation errs or the database
refused, 3 when only `busy` conversations remain, 2 on a usage error or with no
database configured. `not_converted`, `v2_born`, `no_backup` and `written_since`
conversations are reported and counted, and leave the status at 0.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, TextIO

from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db import plan_rewrite
from harness.db.engine import DATABASE_NOW, run_job
from harness.db.migrate import MIGRATION_CALL_TIMEOUT_S, bound_and_lock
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

# The latest record of a conversation in the backup table that a conversion (either
# of $2) or a restore ($3) wrote: its run, which of the two it is, whether it holds the
# transaction that wrote it, and whether a later transaction wrote a row a restore
# puts back (`conversations.last_write_xid`).
_LATEST: Final = (
    "SELECT b.rewrite_id, c.targets, c.written_xid IS NOT NULL AS has_xid, "
    "v.last_write_xid IS DISTINCT FROM c.written_xid AS written_since "
    f"FROM {plan_rewrite.BACKUP_TABLE} b "
    f"JOIN {plan_rewrite.CONVERSATIONS_TABLE} c "
    "ON c.rewrite_id = b.rewrite_id AND c.conversation = b.conversation "
    "JOIN conversations v ON v.id = b.conversation "
    "WHERE b.conversation = $1 AND b.table_name = 'conversations' "
    "AND (c.targets = ANY($2::text[]) OR c.targets = $3) "
    "ORDER BY b.taken_at DESC LIMIT 1"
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
            _LATEST, pk, list(_CONVERSIONS), TARGETS_NAME, timeout=MIGRATION_CALL_TIMEOUT_S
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


async def run(
    engine: AsyncEngine,
    *,
    mode: Mode,
    conversations: Sequence[int] = (),
    time_sql: str = DATABASE_NOW,
    out: TextIO = sys.stdout,
) -> int:
    """Restore `conversations` (every conversation when empty) on `engine` under
    `mode`; print the report to `out` and return the exit status."""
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
                return 1
            try:
                backup_held = (
                    await conn.fetchval("SELECT to_regclass($1)", plan_rewrite.BACKUP_TABLE)
                    is not None
                )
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
        print(f"conversion_restore: refused: {exc!r}", file=sys.stderr)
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
            | {"error": type(exc).__name__, "detail": str(exc)},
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
    parser.add_argument("--apply", action="store_true", help="commit each conversation's restore")
    parser.add_argument(
        "--conversation",
        type=int,
        action="append",
        default=[],
        metavar="PK",
        help="limit the run to this conversations.id; repeatable",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the chosen mode and print its report. Returns the exit status."""
    arguments = _arguments(argv)
    mode = Mode.APPLY if arguments.apply else Mode.DRY_RUN

    async def work(engine: AsyncEngine) -> int:
        return await run(engine, mode=mode, conversations=arguments.conversation)

    return run_job(TARGETS_NAME, work)


if __name__ == "__main__":
    sys.exit(main())
