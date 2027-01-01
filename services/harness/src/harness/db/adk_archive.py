"""Archives, restores and drops ADK's session tables, each verb in one transaction that is rolled
back without `--apply`. It takes the lock and timeouts of `harness.db.migrate`, so it never runs
beside a starting instance's migrations.

`restore` leaves `0005_rename_adk_tables.sql` recorded, so an image that has 0005 refuses to start
beside the restored tables. A drop cannot be undone and uses no `CASCADE`, so PostgreSQL refuses it
when anything else depends on a table. Exit status: 0 when it ran or had nothing to do, 1 when
refused, 2 on a usage or configuration error.
"""

from __future__ import annotations

import argparse
import functools
import re
import sys
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import asyncpg
from common.service.failure import describe_failure
from common.service.job import job
from sqlalchemy.ext.asyncio import AsyncEngine

from harness.db.engine import run_job
from harness.db.errors import driver_connection, own_refusal
from harness.db.migrate import (
    MIGRATIONS_DIR,
    bound_and_lock,
    record_applied,
    sha256,
)

ARCHIVE_MIGRATION = MIGRATIONS_DIR / "0005_rename_adk_tables.sql"
PREFIX = "adk_archive_"
ADK_TABLES = ("sessions", "events", "app_states", "user_states", "adk_internal_metadata")
ARCHIVED = (*ADK_TABLES, "adk_ledger_imports")

# The columns that make a table of an ADK name ADK's, as `0005_rename_adk_tables.sql` checks them.
_ADK_COLUMNS = {
    "sessions": ("app_name", "user_id", "id", "state", "create_time", "update_time"),
    "events": ("id", "app_name", "user_id", "session_id", "invocation_id", "timestamp"),
    "app_states": ("app_name", "state", "update_time"),
    "user_states": ("app_name", "user_id", "state", "update_time"),
    "adk_internal_metadata": ("key", "value"),
}
# Must match `0002_adk_ledger_imports.sql`.
_LEDGER_COLUMNS = (
    "principal",
    "conversation_id",
    "source_digest",
    "source_updated_at",
    "imported_digest",
    "diverged",
    "kept_tables",
    "imported_at",
)

# How many of the columns `$2` the relation `$1` resolves to lacks.
_MISSING_COLUMNS = (
    "SELECT count(*) FROM unnest($2::text[]) AS c(col) WHERE NOT EXISTS ("
    "SELECT 1 FROM pg_attribute a WHERE a.attrelid = to_regclass($1) "
    "AND a.attname = c.col AND a.attnum > 0 AND NOT a.attisdropped)"
)

# Each table that resolves from `$1`, then its indexes and owned sequences.
_OBJECTS = """
WITH tables AS (
    SELECT c.oid, t.position
    FROM unnest($1::text[]) WITH ORDINALITY AS t(name, position)
    JOIN pg_class c ON c.oid = to_regclass(t.name)
)
SELECT oid FROM (
    SELECT oid, position, 0 AS kind, oid AS member FROM tables
    UNION ALL
    SELECT i.indexrelid, t.position, 1, i.indexrelid
    FROM pg_index i JOIN tables t ON i.indrelid = t.oid
    UNION ALL
    SELECT d.objid, t.position, 2, d.objid
    FROM pg_depend d
    JOIN tables t ON d.refobjid = t.oid
    JOIN pg_class s ON s.oid = d.objid AND s.relkind = 'S'
    WHERE d.classid = 'pg_class'::regclass AND d.deptype IN ('a', 'i')
) objects
ORDER BY position, kind, member
"""

# ADK's app name for a conversation's ledger session. Each turn has another, under another name.
_LEDGER_APP = "dfo_analyst_graph.ledger"

# Refuses `archive` with DFA07 while a conversation has an open turn on an ADK turn session that
# `turn_cursors` has no row for. The import job closes such a turn from that session, and cannot
# once 0005 renames ADK's tables.
#
# A database without these tables, or whose `sessions` lacks ADK's columns, passes. Any failure of
# the read refuses before 0005 renames anything, and a user who lacks SELECT on a column gets
# SQLSTATE 42501.
_OPEN_TURNS_ON_ADK = r"""
DO $$
DECLARE
    sessions_table regclass := to_regclass('sessions');
    ids bigint[];
    turns numeric[];
    open_turns bigint;
BEGIN
    IF sessions_table IS NULL OR to_regclass('conversations') IS NULL OR EXISTS (
        SELECT 1 FROM unnest(ARRAY[
            'app_name', 'user_id', 'id', 'state', 'create_time', 'update_time']) AS c(col)
        WHERE NOT EXISTS (
            SELECT 1 FROM pg_attribute a
            WHERE a.attrelid = sessions_table AND a.attname = c.col
              AND a.attnum > 0 AND NOT a.attisdropped)
    ) THEN
        RETURN;
    END IF;
    EXECUTE format(
        'WITH open AS ('
        '  SELECT c.id, c.principal, c.conversation_id, '
        '    CASE WHEN jsonb_typeof(c.turn_state -> ''turn_index'') = ''number'' '
        '    THEN (c.turn_state ->> ''turn_index'')::numeric END AS turn_index '
        '  FROM conversations c '
        '  WHERE coalesce(c.turn_state -> ''turn_recorded'', ''false''::jsonb) <> ''true''::jsonb) '
        'SELECT array_agg(o.id ORDER BY o.id), array_agg(o.turn_index ORDER BY o.id) '
        'FROM open o WHERE o.turn_index > 0 '
        'AND EXISTS (SELECT 1 FROM %s s WHERE s.app_name::text = %L '
        '  AND s.user_id::text = o.principal '
        '  AND s.id::text = o.conversation_id || ''#t'' || o.turn_index::text)',
        sessions_table, 'dfo_analyst_graph')
    INTO ids, turns;
    IF ids IS NULL THEN
        RETURN;
    END IF;
    IF to_regclass('turn_cursors') IS NULL THEN
        open_turns := cardinality(ids);
    ELSE
        SELECT count(*) INTO open_turns
        FROM unnest(ids, turns) AS u(id, turn_index)
        WHERE NOT EXISTS (
            SELECT 1 FROM turn_cursors t
            WHERE t.conversation = u.id AND t.turn_index = u.turn_index);
    END IF;
    IF open_turns > 0 THEN
        RAISE EXCEPTION USING ERRCODE = 'DFA07', MESSAGE = format(
            '%s conversation(s) hold a turn left open on ADK that `python -m harness.adk_import close-open-turns` closes, and archiving ADK''s tables would lose its source blocks. The query below lists them; run it in a SQL session, since a job''s output is kept in a log. Run that job''s guarded `close-open-turns --apply` until it exits 0, as deploy/README.md gives it for restored history (DFA05), then run `archive` again.',
            open_turns);
    END IF;
END
$$;
"""
# Lists those conversations by the keys the import job takes. `archive` prints the query and not the
# ids, since a public id opens a guest's conversation.
OPEN_TURNS_QUERY = """\
SELECT c.principal || '/' || c.conversation_id AS conversation, c.turn_state ->> 'turn_index' AS turn
FROM conversations c
JOIN sessions s ON s.app_name = 'dfo_analyst_graph' AND s.user_id = c.principal
  AND s.id = c.conversation_id || '#t' || (c.turn_state ->> 'turn_index')
WHERE coalesce(c.turn_state -> 'turn_recorded', 'false') <> 'true'
  AND c.turn_state ->> 'turn_index' <> '0'
  AND NOT EXISTS (SELECT 1 FROM turn_cursors t
    WHERE t.conversation = c.id AND t.turn_index::text = c.turn_state ->> 'turn_index')
ORDER BY 1;"""
_OPEN_TURNS_UNREADABLE = (
    "archive renames nothing, because its check for turns left open on ADK cannot read what it "
    "needs. Grant the user that runs archive SELECT on these columns, or run archive as a user "
    "that holds it, then run archive again: `conversations` (id, principal, conversation_id, "
    "turn_state), `sessions` (app_name, user_id, id) and `turn_cursors` (conversation, turn_index)."
)

_RESOLVED = """
SELECT format('%I.%I', n.nspname, c.relname)
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE c.oid = to_regclass($1)
"""

_DESCRIBE = """
SELECT c.oid, n.nspname, c.relname,
       CASE c.relkind WHEN 'i' THEN 'INDEX' WHEN 'S' THEN 'SEQUENCE' ELSE 'TABLE' END AS kind,
       format('%I.%I', n.nspname, c.relname) AS qualified
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE c.oid = ANY ($1::oid[])
"""


def _columns(name: str) -> tuple[str, ...]:
    return _LEDGER_COLUMNS if name == "adk_ledger_imports" else _ADK_COLUMNS[name]


class ArchiveRefusedError(RuntimeError):
    """The verb found a state it will not act on; nothing was changed."""


@dataclass(frozen=True)
class _Relation:
    oid: int
    schema: str
    name: str
    kind: str
    qualified: str


async def _relations(conn: Any, names: Sequence[str]) -> list[_Relation]:
    """The tables `names` resolve to, each followed by its indexes and owned sequences."""
    oids = [row["oid"] for row in await conn.fetch(_OBJECTS, list(names))]
    described = {row["oid"]: row for row in await conn.fetch(_DESCRIBE, oids)}
    return [
        _Relation(
            oid=oid,
            schema=described[oid]["nspname"],
            name=described[oid]["relname"],
            kind=described[oid]["kind"],
            qualified=described[oid]["qualified"],
        )
        for oid in oids
    ]


async def _adk_tables(conn: Any) -> list[str]:
    """ADK's tables by their columns, as 0005 tells them from another service's."""
    tables = []
    for name in ADK_TABLES:
        qualified = await conn.fetchval(_RESOLVED, name)
        if qualified is not None and not await conn.fetchval(
            _MISSING_COLUMNS, name, list(_ADK_COLUMNS[name])
        ):
            tables.append(qualified)
    return tables


async def live_adk_tables(engine: AsyncEngine) -> list[str]:
    """ADK's tables under their original names, which an image that reads ADK's tables serves from."""
    async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
        return await _adk_tables(conn)


async def archive_state(engine: AsyncEngine) -> tuple[list[str], list[str]]:
    """The `adk_archive_<name>` tables, as `(archived, foreign)`. `foreign` lack the columns of the
    table they would archive, so they are another service's, which `restore` and `drop-archive`
    refuse.
    """
    async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
        archived: list[str] = []
        foreign: list[str] = []
        for name in ARCHIVED:
            qualified = await conn.fetchval(_RESOLVED, PREFIX + name)
            if qualified is None:
                continue
            missing = await conn.fetchval(_MISSING_COLUMNS, PREFIX + name, list(_columns(name)))
            (foreign if missing else archived).append(qualified)
        return archived, foreign


async def ledger_resolves(engine: AsyncEngine) -> bool:
    """Whether `adk_ledger_imports` resolves with the ledger's columns, as the import job needs it."""
    async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
        return await conn.fetchval(_RESOLVED, "adk_ledger_imports") is not None and not (
            await conn.fetchval(_MISSING_COLUMNS, "adk_ledger_imports", list(_LEDGER_COLUMNS))
        )


async def _quoted(conn: Any, name: str) -> str:
    return await conn.fetchval("SELECT quote_ident($1)", name)


async def _archive(conn: Any) -> list[str]:
    if await conn.fetchval("SELECT to_regclass('harness_schema_migrations')") is None:
        raise ArchiveRefusedError(
            "archive renames nothing, because `harness_schema_migrations` does not resolve on "
            "search_path, so this is not a database the harness has migrated. Point the job at "
            "the harness's database."
        )
    before = await _relations(conn, ARCHIVED)
    try:
        await conn.execute(_OPEN_TURNS_ON_ADK)
    except asyncpg.InsufficientPrivilegeError as exc:
        raise ArchiveRefusedError(f"SQLSTATE {exc.sqlstate}: {_OPEN_TURNS_UNREADABLE}") from exc
    await conn.execute(ARCHIVE_MIGRATION.read_text())
    after = {
        row["oid"]: row["relname"] for row in await conn.fetch(_DESCRIBE, [r.oid for r in before])
    }
    statements = [
        f"ALTER {relation.kind} {relation.qualified} RENAME TO {await _quoted(conn, after[relation.oid])}"
        for relation in before
        if after[relation.oid] != relation.name
    ]
    recorded = await conn.fetchval(
        "SELECT EXISTS (SELECT 1 FROM harness_schema_migrations WHERE version = $1)",
        ARCHIVE_MIGRATION.name,
    )
    if not recorded:
        await record_applied(conn, ARCHIVE_MIGRATION)
        statements.append(
            "INSERT INTO harness_schema_migrations (version, content_sha256) "
            f"VALUES ('{ARCHIVE_MIGRATION.name}', '{sha256(ARCHIVE_MIGRATION)}')"
        )
    return statements


async def _restore(conn: Any, *, allow_missing: bool = False) -> list[str]:
    archived = [
        relation
        for relation in await _relations(conn, [PREFIX + name for name in ARCHIVED])
        if relation.name.startswith(PREFIX)
    ]
    tables = [relation for relation in archived if relation.kind == "TABLE"]
    found = {table.name.removeprefix(PREFIX) for table in tables}
    restoring = [name for name in ADK_TABLES if name in found]
    lacking = [name for name in ARCHIVED if name not in found]
    if not archived:
        return []
    print(
        f"adk_archive restore: ADK's tables in the archive: {', '.join(restoring) or 'none'}; "
        f"missing from the archive: {', '.join(lacking) or 'none'}"
    )
    for table in tables:
        name = table.name.removeprefix(PREFIX)
        if await conn.fetchval(_MISSING_COLUMNS, table.name, list(_columns(name))):
            raise ArchiveRefusedError(
                f"restore renames nothing, because `{table.name}` resolves to "
                f"{table.qualified}, which lacks the columns of `{name}`, so it is not the "
                "archive. Rename it or drop it by hand, then run restore again."
            )
    if lacking and not allow_missing:
        raise ArchiveRefusedError(
            f"restore renames nothing, because the archive lacks {', '.join(lacking)}."
            + (
                " An image that reads ADK's tables would create a missing table of ADK's empty."
                if set(lacking) & set(ADK_TABLES)
                else ""
            )
            + (
                " Without adk_ledger_imports ADK's history has no import records, so the "
                "import job cannot clear it."
                if "adk_ledger_imports" in lacking
                else ""
            )
            + " Pass --allow-missing to restore the rest anyway."
        )
    taken = await _restore_conflicts(conn, archived)
    if taken:
        raise ArchiveRefusedError(
            "restore renames nothing, because names it would restore are taken:\n"
            + "\n".join(f"  {line}" for line in taken)
            + "\nAn image that reads ADK's tables created them after the archive. Drop them "
            "with `drop-adk --apply --backup BACKUP_ID` after a backup, which discards what that "
            "image wrote to them, or rename "
            "them by hand, then run restore again."
        )
    statements = []
    for relation in archived:
        statement = (
            f"ALTER {relation.kind} {relation.qualified} "
            f"RENAME TO {await _quoted(conn, relation.name.removeprefix(PREFIX))}"
        )
        await conn.execute(statement)
        statements.append(statement)
    for table in tables:
        restored = table.name.removeprefix(PREFIX)
        resolved = await conn.fetchval(_RESOLVED, restored)
        if await conn.fetchval("SELECT to_regclass($1)::oid", restored) != table.oid:
            raise ArchiveRefusedError(
                f"restore rolled back: `{restored}` resolves to {resolved} on search_path, not "
                f"to the restored {table.schema}.{restored}, so an image reading ADK's tables "
                "would not read the restored rows."
            )
    return statements


async def _restore_conflicts(conn: Any, archived: Sequence[_Relation]) -> list[str]:
    """One line for each name `restore` would give that is already taken."""
    taken = []
    for relation in archived:
        restored = relation.name.removeprefix(PREFIX)
        in_schema = await conn.fetchval(
            "SELECT to_regclass(format('%I.%I', $1::text, $2::text)) IS NOT NULL "
            "OR to_regtype(format('%I.%I', $1::text, $2::text)) IS NOT NULL",
            relation.schema,
            restored,
        )
        if in_schema:
            taken.append(f"{relation.schema}.{restored} exists, beside {relation.qualified}")
            continue
        if relation.kind != "TABLE":
            continue
        resolved = await conn.fetchval(_RESOLVED, restored)
        if resolved is not None:
            taken.append(
                f"`{restored}` resolves to {resolved} on search_path, ahead of {relation.qualified}"
            )
    return taken


async def _drop(conn: Any, tables: Sequence[str]) -> list[str]:
    """Drop `tables` in one statement without `CASCADE`, and return it."""
    if not tables:
        return []
    statement = f"DROP TABLE {', '.join(tables)}"
    await conn.execute(statement)
    return [statement]


async def _drop_adk(conn: Any) -> list[str]:
    """Print the number of conversations in ADK's `sessions` table, then drop ADK's tables."""
    tables = await _adk_tables(conn)
    sessions = await conn.fetchval(_RESOLVED, "sessions")
    if sessions in tables:
        conversations = await conn.fetchval(
            f"SELECT count(*) FROM {sessions} WHERE app_name = $1", _LEDGER_APP
        )
        print(f"adk_archive drop-adk: {sessions} holds {conversations} conversations")
    return await _drop(conn, tables)


async def _drop_archive(conn: Any) -> list[str]:
    tables = []
    for name in ARCHIVED:
        qualified = await conn.fetchval(_RESOLVED, PREFIX + name)
        if qualified is None:
            continue
        if await conn.fetchval(_MISSING_COLUMNS, PREFIX + name, list(_columns(name))):
            raise ArchiveRefusedError(
                f"drop-archive drops nothing, because `{PREFIX}{name}` resolves to {qualified}, "
                f"which lacks the columns of `{name}`, so it is not the archive. Rename it or "
                "drop it by hand, then run drop-archive again."
            )
        tables.append(qualified)
    return await _drop(conn, tables)


# The verbs that cannot be undone, which `--apply` runs only with `--backup`.
DROPS = ("drop-adk", "drop-archive")

_VERBS: dict[str, Callable[[Any], Awaitable[list[str]]]] = {
    "archive": _archive,
    "restore": _restore,
    "drop-adk": _drop_adk,
    "drop-archive": _drop_archive,
}


async def run(
    engine: AsyncEngine,
    *,
    verb: str,
    apply: bool,
    allow_missing: bool = False,
    backup: str | None = None,
) -> int:
    """Run `verb` in one transaction, and return the exit status. `allow_missing` lets `restore` run
    when the archive lacks some of ADK's tables. `backup` is the numeric id of the backup taken
    before a drop, which the job cannot check.
    """
    if apply and verb in DROPS and not re.fullmatch(r"[0-9]+", backup or ""):
        print(
            f"adk_archive {verb}: --apply drops tables for good, so it needs --backup "
            "BACKUP_ID, the numeric id of the on-demand Cloud SQL backup taken for it "
            "(deploy/README.md, The archive job)",
            file=sys.stderr,
        )
        return 2
    act = (
        functools.partial(_restore, allow_missing=allow_missing)
        if verb == "restore"
        else _VERBS[verb]
    )
    async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
        transaction = conn.transaction()
        await transaction.start()
        try:
            await bound_and_lock(conn)
            statements = await act(conn)
        except ArchiveRefusedError as exc:
            await transaction.rollback()
            print(f"adk_archive {verb}: {exc}", file=sys.stderr)
            return 1
        except asyncpg.PostgresError as exc:
            await transaction.rollback()
            stated = own_refusal(exc)
            why = "SQLSTATE {}: {}".format(*stated) if stated else describe_failure(exc)
            print(f"adk_archive {verb}: refused, {why}", file=sys.stderr)
            if stated and stated[0] == "DFA07":
                print(OPEN_TURNS_QUERY, file=sys.stderr)
            return 1
        except BaseException:
            await transaction.rollback()
            raise
        if apply:
            await transaction.commit()
        else:
            await transaction.rollback()
    if not statements:
        print(f"adk_archive {verb}: nothing to do")
        return 0
    outcome = "ran and committed" if apply else "dry run, rolled back; --apply commits"
    if apply and verb in DROPS:
        outcome += f", after backup {backup}"
    print(f"adk_archive {verb}: {outcome}:")
    for statement in statements:
        print(f"  {statement}")
    return 0


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m harness.db.adk_archive",
        description="Archive, restore or drop ADK's session tables. A dry run, rolled back, "
        "unless --apply is given.",
    )
    verbs = parser.add_subparsers(dest="verb", required=True)
    helps = {
        "archive": "rename ADK's tables and adk_ledger_imports to adk_archive_<name>, as "
        "migration 0005 does",
        "restore": "rename every adk_archive_<name> table back, for an image that reads ADK",
        "drop-adk": "drop ADK's five tables, discarding ADK's copy of the conversations",
        "drop-archive": "drop every adk_archive_<name> table",
    }
    for verb, help_text in helps.items():
        verb_parser = verbs.add_parser(verb, help=help_text)
        verb_parser.add_argument("--apply", action="store_true", help="commit the change")
        if verb == "restore":
            verb_parser.add_argument(
                "--allow-missing",
                action="store_true",
                help="restore when the archive lacks some of ADK's five tables or the ledger",
            )
        if verb in DROPS:
            verb_parser.add_argument(
                "--backup",
                metavar="BACKUP_ID",
                help="the on-demand Cloud SQL backup taken before this drop; --apply needs it",
            )
    return parser.parse_args(argv)


@job("adk_archive")
def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    return run_job(
        "adk_archive",
        lambda engine: run(
            engine,
            verb=arguments.verb,
            apply=arguments.apply,
            allow_missing=getattr(arguments, "allow_missing", False),
            backup=getattr(arguments, "backup", None),
        ),
    )


if __name__ == "__main__":
    sys.exit(main())
