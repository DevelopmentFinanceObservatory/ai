from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import pytest
from harness.db import errors
from harness.db.migrate import apply_pending
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from ..support.db.adk_tables import (
    ADK_ROWS,
    ADK_TABLES,
    ADK_V1_DDL,
    ARCHIVED,
    LEDGER_APP,
    MIGRATION,
    UPDATED,
    conversation,
    execute,
    foreign_key_target,
    imported,
    migrate_through_0004,
    session,
    table_names,
    table_rows,
    through_the_last_migration,
)


def _kept(cid: str, *, updated: str = UPDATED) -> str:
    """The ledger row of a session whose tables' copy the operator kept."""
    return (
        "INSERT INTO adk_ledger_imports (principal, conversation_id, source_updated_at, "
        f"diverged, kept_tables) VALUES ('p', '{cid}', '{updated}', true, true)"
    )


# A first-sight conflict: the tables held the conversation, so nothing was
# copied and both digests are NULL.
_PLACEHOLDER = (
    "INSERT INTO adk_ledger_imports (principal, conversation_id, source_updated_at, diverged) "
    f"VALUES ('p', 'c1', '{UPDATED}', true)"
)


async def _stays_and_renames(engine: AsyncEngine, *, stays: set[str]) -> None:
    """Every archived table not in `stays` is renamed, and no table is lost."""
    tables = await table_names(engine)
    renamed = ARCHIVED - stays
    assert {f"adk_archive_{name}" for name in renamed} <= tables
    assert not renamed & tables
    assert stays <= tables


async def test_an_adk_database_renames_all_six_tables_with_rows_and_foreign_key_intact(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(pg_empty_engine, *ADK_V1_DDL, *ADK_ROWS)
    before = {table: await table_rows(pg_empty_engine, table) for table in ARCHIVED}
    conversations = await table_rows(pg_empty_engine, "conversations")

    assert await apply_pending(pg_empty_engine) == through_the_last_migration()
    # 0008 adds `conversations.last_write_xid`, which invalidates the pool's prepared reads.
    await pg_empty_engine.dispose()

    await _stays_and_renames(pg_empty_engine, stays={"conversation_card_lineage"})
    for table in ARCHIVED:
        assert before[table]
        assert await table_rows(pg_empty_engine, f"adk_archive_{table}") == before[table]
    assert await table_rows(pg_empty_engine, "conversations") == [
        row | {"last_write_xid": None} for row in conversations
    ]
    assert await foreign_key_target(pg_empty_engine) == "adk_archive_sessions"


async def test_a_fresh_database_renames_only_the_empty_import_ledger(
    pg_empty_engine: AsyncEngine,
) -> None:
    ran = await apply_pending(pg_empty_engine)

    assert ran[ran.index(MIGRATION) :] == through_the_last_migration()
    tables = await table_names(pg_empty_engine)
    assert "adk_archive_adk_ledger_imports" in tables
    assert not ARCHIVED & tables


async def test_adks_v0_layout_without_internal_metadata_is_renamed(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    """v0's `events` has `author` and the other event columns, not `event_data`."""
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(
        pg_empty_engine,
        ADK_V1_DDL[1],
        "CREATE TABLE events (id varchar(128) NOT NULL, app_name varchar(128) NOT NULL, "
        "user_id varchar(128) NOT NULL, session_id varchar(128) NOT NULL, "
        "invocation_id varchar(256), author varchar(256), timestamp timestamp NOT NULL, "
        "PRIMARY KEY (id, app_name, user_id, session_id))",
    )

    assert await apply_pending(pg_empty_engine) == through_the_last_migration()

    tables = await table_names(pg_empty_engine)
    assert {"adk_archive_sessions", "adk_archive_events"} <= tables
    assert not {"sessions", "events"} & tables


async def test_a_foreign_events_table_beside_no_adk_tables_stays_and_the_ledger_renames(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(pg_empty_engine, "CREATE TABLE events (id text PRIMARY KEY, payload text)")

    assert await apply_pending(pg_empty_engine) == through_the_last_migration()

    tables = await table_names(pg_empty_engine)
    assert "events" in tables
    assert "adk_archive_events" not in tables
    assert "adk_archive_adk_ledger_imports" in tables


@contextlib.asynccontextmanager
async def _runtime_user(
    engine: AsyncEngine, *, owns: tuple[str, ...]
) -> AsyncIterator[AsyncEngine]:
    """An engine connected as a role holding only `USAGE, CREATE` on the test
    schema and owning `owns`, as the deployed runtime user does."""
    async with engine.connect() as conn:
        schema = (await conn.execute(text("SELECT current_schema()"))).scalar()
    role = f"{schema}_runtime"
    await execute(
        engine,
        f"CREATE ROLE {role} NOSUPERUSER NOCREATEDB NOCREATEROLE",
        f"GRANT USAGE, CREATE ON SCHEMA {schema} TO {role}",
        *(f"ALTER TABLE {name} OWNER TO {role}" for name in owns),
    )
    runtime = create_async_engine(
        engine.url, connect_args={"server_settings": {"search_path": schema, "role": role}}
    )
    try:
        yield runtime
    finally:
        await runtime.dispose()
        # Tables of the schema reference the ones the role owns, so ownership goes back
        # before its grants are dropped.
        await execute(
            engine,
            f"REASSIGN OWNED BY {role} TO CURRENT_USER",
            f"DROP OWNED BY {role}",
            f"DROP ROLE {role}",
        )


async def test_a_role_holding_only_usage_and_create_on_its_schema_runs_the_migration(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    """A rename needs ownership and `CREATE` on the schema, where `CREATE SCHEMA`
    would need more."""
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(pg_empty_engine, *ADK_V1_DDL, *ADK_ROWS)

    # The runtime user applied 0001 to 0004, so it owns the lineage tables 0006 alters
    # and the tables 0008 alters or puts triggers on; DFA02 reads `conversations`.
    owns = (
        *ARCHIVED,
        "harness_schema_migrations",
        "conversation_card_lineage",
        "turn_frame_lineage",
        "conversations",
        "conversation_turns",
        "conversation_components",
        "turn_cursors",
    )
    async with _runtime_user(pg_empty_engine, owns=owns) as runtime:
        assert await apply_pending(runtime) == through_the_last_migration()


async def test_a_table_the_current_user_does_not_own_refuses_at_once(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(pg_empty_engine, *ADK_V1_DDL, *ADK_ROWS)
    owns = (*(ARCHIVED - {"sessions"}), "harness_schema_migrations")

    async with _runtime_user(pg_empty_engine, owns=owns) as runtime:
        await _refused(runtime, "DFA03")


async def test_a_mixed_layout_refuses_and_leaves_every_table(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(
        pg_empty_engine,
        *(statement for statement in ADK_V1_DDL if "user_states" not in statement),
        "CREATE TABLE user_states (account text PRIMARY KEY)",
    )

    await _refused(pg_empty_engine, "DFA01")


async def test_a_foreign_sessions_table_beside_adks_events_is_a_mixed_layout(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(
        pg_empty_engine,
        "CREATE TABLE sessions (id text PRIMARY KEY)",
        "CREATE TABLE events (id varchar(128) NOT NULL, app_name varchar(128) NOT NULL, "
        "user_id varchar(128) NOT NULL, session_id varchar(128) NOT NULL, "
        "invocation_id varchar(256), timestamp timestamp NOT NULL)",
    )

    await _refused(pg_empty_engine, "DFA01")


_MOVED = "2026-11-02 09:00:00"


@pytest.mark.parametrize(
    ("tables", "rows", "uncleared"),
    [
        pytest.param(
            ADK_V1_DDL,
            (
                *(session("c1"), session("c2"), imported("c1"), imported("c2")),
                *(conversation("c1"), conversation("c2")),
            ),
            [],
            id="complete import",
        ),
        pytest.param(
            ADK_V1_DDL,
            (session("c1"), session("c2"), imported("c1"), conversation("c1")),
            ["p/c2"],
            id="one of two imported",
        ),
        pytest.param(
            ADK_V1_DDL,
            (session("c1"), _PLACEHOLDER, conversation("c1")),
            ["p/c1"],
            id="conflict placeholder only",
        ),
        pytest.param(
            ADK_V1_DDL,
            (session("c1", updated=_MOVED), imported("c1"), conversation("c1")),
            ["p/c1"],
            id="ADK moved after the import",
        ),
        pytest.param(ADK_V1_DDL, (session("c1"), _kept("c1")), [], id="kept, current"),
        pytest.param(
            ADK_V1_DDL,
            (session("c1", updated=_MOVED), _kept("c1")),
            ["p/c1"],
            id="kept, ADK moved after it",
        ),
        pytest.param(
            (*ADK_V1_DDL, "DROP TABLE conversations CASCADE"),
            (session("c1"), imported("c1")),
            ["p/c1"],
            id="no conversations table",
        ),
        pytest.param((), (), [], id="no sessions table"),
        pytest.param(
            ("CREATE TABLE sessions (id text PRIMARY KEY, app_name text)",),
            (f"INSERT INTO sessions VALUES ('c1', '{LEDGER_APP}')",),
            [],
            id="foreign sessions table",
        ),
        pytest.param(
            ADK_V1_DDL,
            (session("c1#t1", app="dfo_analyst_graph"),),
            [],
            id="sessions of other apps only",
        ),
    ],
)
async def test_the_archive_waits_for_every_ledger_session_to_be_imported_or_kept(
    pg_empty_engine: AsyncEngine,
    tmp_path: Path,
    tables: tuple[str, ...],
    rows: tuple[str, ...],
    uncleared: list[str],
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(pg_empty_engine, *tables, *rows)

    if not uncleared:
        assert await apply_pending(pg_empty_engine) == through_the_last_migration()
        return
    message = await _refused(pg_empty_engine, "DFA02")
    assert message.startswith(f"{len(uncleared)} ledger session")
    assert f": {', '.join(uncleared)}." in message


async def test_the_dfa02_message_names_the_first_ten_and_the_commands_that_clear_them(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(pg_empty_engine, *ADK_V1_DDL, *(session(f"c{n:02}") for n in range(12)))

    message = await _refused(pg_empty_engine, "DFA02")

    assert message.startswith("12 ledger session")
    assert f": {', '.join(f'p/c{n:02}' for n in range(10))}, ...." in message
    for command in (
        "`import --apply`",
        "`import --apply --prefer-adk PRINCIPAL/CONVERSATION_ID`",
        "`import --apply --keep-tables PRINCIPAL/CONVERSATION_ID`",
        "`gate`",
    ):
        assert command in message


async def test_one_run_from_no_harness_migration_refuses_unimported_ledger_sessions(
    pg_empty_engine: AsyncEngine,
) -> None:
    """0001 to 0005 apply in one run, so 0002's empty ledger clears nothing and
    0003's gate refuses before 0005 runs."""
    await execute(pg_empty_engine, *ADK_V1_DDL, session("c1"))

    with pytest.raises(asyncpg.PostgresError) as refusal:
        await apply_pending(pg_empty_engine)

    assert refusal.value.sqlstate == "DFA02"
    assert "adk_archive_sessions" not in await table_names(pg_empty_engine)


async def test_indexes_and_owned_sequences_are_renamed_so_adk_can_create_fresh_tables(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    await execute(
        pg_empty_engine,
        *ADK_V1_DDL,
        "ALTER TABLE adk_internal_metadata ADD COLUMN n serial",
    )

    await apply_pending(pg_empty_engine)

    async with pg_empty_engine.connect() as conn:
        relations = {
            row[0]
            for row in await conn.execute(
                text(
                    "SELECT relname FROM pg_class "
                    "WHERE relnamespace = current_schema()::regnamespace"
                )
            )
        }
    assert {
        "adk_archive_idx_events_app_user_session_ts_id",
        "adk_archive_sessions_pkey",
        "adk_archive_adk_internal_metadata_n_seq",
    } <= relations
    assert not {"idx_events_app_user_session_ts_id", "sessions_pkey"} & relations
    # `prepare_tables` creates the tables and the index again.
    await execute(pg_empty_engine, *ADK_V1_DDL[1:4])


@pytest.mark.parametrize(
    ("clash", "shadow"),
    [
        ("CREATE TABLE adk_archive_user_states (x int)", False),
        ("CREATE TYPE adk_archive_sessions AS ENUM ('a')", False),
        (
            "CREATE TABLE other (x int); CREATE INDEX adk_archive_idx_events_app_user_session_ts_id "
            "ON other (x)",
            False,
        ),
        # 52 bytes, which `adk_archive_` would take past 63.
        (f"CREATE INDEX {'i' * 52} ON events (invocation_id)", False),
        # A schema ahead of ADK's on `search_path`, where `adk_archive_sessions`
        # would hide the archive from `adk_archive`'s `drop-archive` and `restore`.
        ("CREATE TABLE {shadow}.adk_archive_sessions (x int)", True),
    ],
)
async def test_a_name_already_taken_or_too_long_refuses_and_renames_nothing(
    pg_empty_engine: AsyncEngine, tmp_path: Path, clash: str, shadow: bool
) -> None:
    await migrate_through_0004(pg_empty_engine, tmp_path)
    async with pg_empty_engine.connect() as conn:
        schema = (await conn.execute(text("SELECT current_schema()"))).scalar()
    shadow_schema = f"{schema}_shadow"
    await execute(
        pg_empty_engine,
        f"CREATE SCHEMA {shadow_schema}",
        *ADK_V1_DDL,
        *clash.format(shadow=shadow_schema).split("; "),
    )
    engine = (
        create_async_engine(
            pg_empty_engine.url,
            connect_args={"server_settings": {"search_path": f"{shadow_schema},{schema}"}},
        )
        if shadow
        else pg_empty_engine
    )
    try:
        # A schema first on `search_path` takes the bookkeeping table too, so
        # the shadowed run applies 0001 to 0005 there.
        await _refused(engine, "DFA04", schema=schema)
    finally:
        if shadow:
            await engine.dispose()
        await execute(pg_empty_engine, f"DROP SCHEMA {shadow_schema} CASCADE")


async def _refused(
    engine: AsyncEngine,
    sqlstate: str,
    *,
    schema: str | None = None,
) -> str:
    """0005 raises `sqlstate` and renames nothing in `schema`, the engine's
    current schema by default. Returns the error's message."""
    before = await table_names(engine, schema)
    with pytest.MonkeyPatch.context() as patch, pytest.raises(asyncpg.PostgresError) as refusal:
        # The message as the SQL writes it, before `withhold_text` takes the ids out of it.
        patch.setattr(errors, "withhold_text", lambda _exc: None)
        await apply_pending(engine)
    assert refusal.value.sqlstate == sqlstate
    assert await table_names(engine, schema) == before
    return str(refusal.value)


async def test_a_schema_the_current_user_cannot_create_in_refuses_at_once(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    """ADK's tables sit in a schema of their own where the runtime user owns
    them and holds `USAGE` only, so `RENAME` would fail with 42501."""
    await migrate_through_0004(pg_empty_engine, tmp_path)
    async with pg_empty_engine.connect() as conn:
        schema = (await conn.execute(text("SELECT current_schema()"))).scalar()
    adk_schema = f"{schema}_adk"
    await execute(
        pg_empty_engine,
        f"CREATE SCHEMA {adk_schema}",
        f"SET LOCAL search_path TO {adk_schema}",
        *ADK_V1_DDL,
    )
    role = f"{schema}_runtime"
    owned = ("adk_ledger_imports", "harness_schema_migrations")
    await execute(
        pg_empty_engine,
        f"CREATE ROLE {role} NOSUPERUSER NOCREATEDB NOCREATEROLE",
        f"GRANT USAGE, CREATE ON SCHEMA {schema} TO {role}",
        f"GRANT USAGE ON SCHEMA {adk_schema} TO {role}",
        *(f"ALTER TABLE {schema}.{name} OWNER TO {role}" for name in owned),
        *(f"ALTER TABLE {adk_schema}.{name} OWNER TO {role}" for name in ADK_TABLES),
    )
    runtime = create_async_engine(
        pg_empty_engine.url,
        connect_args={"server_settings": {"search_path": f"{schema},{adk_schema}", "role": role}},
    )
    try:
        await _refused(runtime, "DFA03")
    finally:
        await runtime.dispose()
        await execute(
            pg_empty_engine,
            f"DROP OWNED BY {role}",
            f"DROP ROLE {role}",
            f"DROP SCHEMA {adk_schema} CASCADE",
        )
