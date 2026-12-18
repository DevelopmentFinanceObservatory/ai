"""The ADK table rename migration fixtures, DDL and table readers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from harness.db.migrate import MIGRATIONS_DIR, apply_pending
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

MIGRATION = "0005_rename_adk_tables.sql"


ADK_TABLES = ("sessions", "events", "app_states", "user_states", "adk_internal_metadata")


ARCHIVED = {*ADK_TABLES, "adk_ledger_imports"}


# ADK's v1 tables as google-adk 2.13 creates them on PostgreSQL, from
# google-adk's v1 session schema: StorageSession (`sessions`),
# StorageEvent (`events`, with its foreign key to `sessions` and its index),
# StorageAppState (`app_states`), StorageUserState (`user_states`) and
# StorageMetadata (`adk_internal_metadata`). Key columns are varchar(128),
# `invocation_id` and metadata values varchar(256), JSON columns jsonb and
# timestamps `timestamp without time zone`.
ADK_V1_DDL = (
    "CREATE TABLE adk_internal_metadata "
    '("key" varchar(128) NOT NULL, value varchar(256) NOT NULL, PRIMARY KEY ("key"))',
    "CREATE TABLE sessions (app_name varchar(128) NOT NULL, user_id varchar(128) NOT NULL, "
    "id varchar(128) NOT NULL, state jsonb NOT NULL, create_time timestamp NOT NULL, "
    "update_time timestamp NOT NULL, PRIMARY KEY (app_name, user_id, id))",
    "CREATE TABLE events (id varchar(128) NOT NULL, app_name varchar(128) NOT NULL, "
    "user_id varchar(128) NOT NULL, session_id varchar(128) NOT NULL, "
    "invocation_id varchar(256) NOT NULL, timestamp timestamp NOT NULL, event_data jsonb, "
    "PRIMARY KEY (id, app_name, user_id, session_id), "
    "FOREIGN KEY (app_name, user_id, session_id) "
    "REFERENCES sessions (app_name, user_id, id) ON DELETE CASCADE)",
    "CREATE INDEX idx_events_app_user_session_ts_id "
    "ON events (app_name, user_id, session_id, timestamp DESC, id DESC)",
    "CREATE TABLE app_states (app_name varchar(128) NOT NULL, state jsonb NOT NULL, "
    "update_time timestamp NOT NULL, PRIMARY KEY (app_name))",
    "CREATE TABLE user_states (app_name varchar(128) NOT NULL, user_id varchar(128) NOT NULL, "
    "state jsonb NOT NULL, update_time timestamp NOT NULL, PRIMARY KEY (app_name, user_id))",
)


LEDGER_APP = "dfo_analyst_graph.ledger"


UPDATED = "2026-11-01 10:05:00"


def session(cid: str, *, updated: str = UPDATED, app: str = LEDGER_APP) -> str:
    return (
        f"INSERT INTO sessions VALUES ('{app}', 'p', '{cid}', '{{}}', '2026-11-01 10:00:00', "
        f"'{updated}')"
    )


def imported(cid: str, *, updated: str = UPDATED) -> str:
    """The ledger row of a session the import copied."""
    return (
        "INSERT INTO adk_ledger_imports (principal, conversation_id, source_digest, "
        f"source_updated_at, imported_digest) VALUES ('p', '{cid}', 'src', '{updated}', 'rows')"
    )


def conversation(cid: str) -> str:
    turn_state = json.dumps({"turn_index": 3, "turn_recorded": False})
    return (
        "INSERT INTO conversations (principal, conversation_id, turn_state, lease_cancel, "
        f"version) VALUES ('p', '{cid}', '{turn_state}', true, 5)"
    )


ADK_ROWS = (
    "INSERT INTO adk_internal_metadata VALUES ('schema_version', '1')",
    "INSERT INTO sessions VALUES ('dfo_analyst_graph.ledger', 'p', 'c1', "
    "'{\"studio:turn:0003\": 1}', '2026-11-01 10:00:00', '2026-11-01 10:05:00')",
    "INSERT INTO events VALUES ('e1', 'dfo_analyst_graph.ledger', 'p', 'c1', 'inv', "
    "'2026-11-01 10:01:00', '{\"a\": [1, 2]}')",
    "INSERT INTO app_states VALUES ('dfo_analyst_graph', '{}', '2026-11-01 10:00:00')",
    "INSERT INTO user_states VALUES ('dfo_analyst_graph', 'p', '{\"k\": 1}', '2026-11-01 10:00:00')",
    imported("c1"),
    conversation("c1"),
)


async def migrate_through_0004(engine: AsyncEngine, tmp_path: Path) -> None:
    for path in MIGRATIONS_DIR.glob("*.sql"):
        if path.name < MIGRATION:
            shutil.copy(path, tmp_path / path.name)
    await apply_pending(engine, directory=tmp_path)


async def execute(engine: AsyncEngine, *statements: str) -> None:
    async with engine.begin() as conn:
        for statement in statements:
            await conn.execute(text(statement))


async def table_names(engine: AsyncEngine, schema: str | None = None) -> set[str]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = coalesce(:schema, current_schema())"
            ),
            {"schema": schema},
        )
        return {row[0] for row in rows}


async def table_rows(engine: AsyncEngine, table: str) -> list[dict[str, Any]]:
    async with engine.connect() as conn:
        result = await conn.execute(text(f"SELECT * FROM {table} ORDER BY 1, 2"))
        return [dict(row._mapping) for row in result]


async def foreign_key_target(engine: AsyncEngine) -> str | None:
    async with engine.connect() as conn:
        return (
            await conn.execute(
                text(
                    "SELECT confrelid::regclass::text FROM pg_constraint "
                    "WHERE conrelid = 'adk_archive_events'::regclass AND contype = 'f'"
                )
            )
        ).scalar()


def through_the_last_migration() -> list[str]:
    """The shipped migrations from 0005 on, which a start applying 0005 applies
    in one run."""
    return sorted(path.name for path in MIGRATIONS_DIR.glob("*.sql") if path.name >= MIGRATION)
