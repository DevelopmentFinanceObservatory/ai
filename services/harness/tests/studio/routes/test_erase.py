"""`POST /api/studio/erase`."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx2
import pytest
from harness.db.adk_archive import PREFIX
from harness.db.plan_rewrite import BACKUP_TABLE, CONVERSATIONS_TABLE, MAP_TABLE
from harness.settings import Settings
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted_tools import CannedSearch, plan_call, search_call
from testkit.harness.studio_routes import AUTH, orchestrator_app, stream, studio_client, turn_body

from ...support.db.adk_tables import ADK_TABLES, ADK_V1_DDL
from ...support.studio.studio_resume import DEADLINE_S, post_then_leave

GONE = "conv-gone"
KEPT = "conv-kept"
SETTINGS = Settings(studio_api_token="test-token")


async def _erase(client: httpx2.AsyncClient, *ids: str, **body: Any) -> dict[str, Any]:
    response = await client.post(
        "/api/studio/erase",
        json={
            "kind": "conversations.erase",
            "schema_version": 1,
            "conversation_ids": list(ids),
            **body,
        },
        headers=AUTH,
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _tables_naming(engine: AsyncEngine, *words: str) -> set[str]:
    """Every table of the test's schema with a row that holds one of `words`."""
    async with engine.connect() as conn:
        tables = await conn.scalars(
            text("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()")
        )
        return {
            table
            for table in tables.all()
            if await conn.scalar(
                text(f'SELECT EXISTS (SELECT FROM "{table}" t WHERE t::text LIKE ANY(:words))'),
                {"words": [f"%{word}%" for word in words]},
            )
        }


async def _copy_everywhere(engine: AsyncEngine, conversation_id: str, words: str) -> None:
    """Store `words` for the conversation in each table no foreign key ties to it: a
    rewrite's record of it and ADK's archived sessions, its own and a turn's."""
    async with engine.begin() as conn:
        pk = await conn.scalar(
            text("SELECT id FROM conversations WHERE conversation_id = :id"),
            {"id": conversation_id},
        )
        for statement in (
            f"INSERT INTO {BACKUP_TABLE} (rewrite_id, conversation, table_name, row) "
            "VALUES (:words, :pk, 'conversation_turns', to_json(CAST(:words AS text)))",
            f"INSERT INTO {CONVERSATIONS_TABLE} (rewrite_id, conversation, targets) "
            "VALUES (:words, :pk, 'v2')",
            f"INSERT INTO {MAP_TABLE} VALUES (:words, :pk, 'old', 'new')",
        ):
            await conn.execute(text(statement), {"words": words, "pk": pk})
        for app, session in (("ledger", conversation_id), ("turns", f"{conversation_id}#t1")):
            values = {"app": app, "session": session, "words": words}
            await conn.execute(
                text(
                    f"INSERT INTO {PREFIX}sessions VALUES (:app, 'u_before_rotation', :session, "
                    "to_jsonb(CAST(:words AS text)), now(), now())"
                ),
                values,
            )
            await conn.execute(
                text(
                    f"INSERT INTO {PREFIX}events VALUES ('e1', :app, 'u_before_rotation', "
                    ":session, 'inv', now(), to_jsonb(CAST(:words AS text)))"
                ),
                values,
            )
        await conn.execute(
            text(
                f"INSERT INTO {PREFIX}adk_ledger_imports (principal, conversation_id, "
                "source_digest, source_updated_at) VALUES ('p', :id, 'src', now())"
            ),
            {"id": conversation_id},
        )


@pytest.fixture
async def archived_engine(pg_engine: AsyncEngine) -> AsyncEngine:
    """`pg_engine` with ADK's tables archived, as a database older than them holds them."""
    async with pg_engine.begin() as conn:
        for statement in ADK_V1_DDL:
            await conn.execute(text(statement))
        for table in ADK_TABLES:
            await conn.execute(text(f"ALTER TABLE {table} RENAME TO {PREFIX}{table}"))
    return pg_engine


async def test_an_erased_conversation_is_in_no_table(archived_engine: AsyncEngine) -> None:
    engine = archived_engine
    app, _ = orchestrator_app(
        search_call("zebra"),
        plan_call("zebra"),
        search_call("okapi"),
        plan_call("okapi"),
        resolver=CannedSearch({}, {}),
        engine=engine,
        settings=SETTINGS,
    )
    async with studio_client(app) as client:
        for conversation_id, words in ((GONE, "zebra"), (KEPT, "okapi")):
            await stream(
                client, "/api/studio/turn", turn_body(words, conversation_id=conversation_id)
            )
            await _copy_everywhere(engine, conversation_id, words)
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE conversations SET principal = 'u_before_rotation' WHERE conversation_id = :id"
                ),
                {"id": GONE},
            )
        stored = await _tables_naming(engine, "zebra", GONE)
        kept = await _tables_naming(engine, "okapi", KEPT)

        counted = await _erase(client, GONE, "conv-unknown", dry_run=True)
        after_count = await _tables_naming(engine, "zebra", GONE)
        erased = await _erase(client, GONE, "conv-unknown")
        again = await _erase(client, GONE)

    assert {"conversations", "turn_cursors", BACKUP_TABLE, f"{PREFIX}events"} <= stored
    assert after_count == stored
    outcome = {"erased": [GONE], "absent": ["conv-unknown"], "busy": []}
    assert counted == {"dry_run": True, **outcome}
    assert erased == {"dry_run": False, **outcome}
    assert again["absent"] == [GONE]
    assert await _tables_naming(engine, "zebra", GONE) == set()
    assert await _tables_naming(engine, "okapi", KEPT) == kept


async def test_a_running_turn_keeps_its_conversation_until_it_ends(pg_engine: AsyncEngine) -> None:
    entered = asyncio.Event()

    class Hanging:
        async def __call__(self, **_: Any) -> dict[str, Any]:
            entered.set()
            return await asyncio.Future()

    app, _ = orchestrator_app(
        search_call("zebra"), resolver=Hanging(), engine=pg_engine, settings=SETTINGS
    )
    # A second instance, which holds no lock of the conversation and reads its lease.
    other, _ = orchestrator_app(engine=pg_engine, settings=SETTINGS)
    leave = asyncio.Event()
    posting = asyncio.ensure_future(
        post_then_leave(app, "/api/studio/turn", turn_body("zebra", conversation_id=GONE), leave)
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=DEADLINE_S)
        async with studio_client(app) as here, studio_client(other) as elsewhere:
            running = [await _erase(client, GONE) for client in (here, elsewhere)]
            stored = await _tables_naming(pg_engine, GONE)
    finally:
        leave.set()
        await posting
    async with studio_client(app) as client:
        ended = await _erase(client, GONE)

    assert [answer["busy"] for answer in running] == [[GONE], [GONE]]
    assert "conversations" in stored
    assert ended["erased"] == [GONE]


@pytest.mark.parametrize(
    ("token", "headers", "status"), [("test-token", {}, 401), (None, AUTH, 403)]
)
async def test_an_erase_needs_a_token_the_server_checks(
    pg_engine: AsyncEngine, token: str | None, headers: dict[str, str], status: int
) -> None:
    settings = SETTINGS.model_copy(update={"studio_api_token": token})
    app, _ = orchestrator_app(engine=pg_engine, settings=settings)
    async with studio_client(app) as client:
        response = await client.post(
            "/api/studio/erase",
            json={"kind": "conversations.erase", "schema_version": 1, "conversation_ids": [GONE]},
            headers=headers,
        )
    assert response.status_code == status


async def test_nothing_is_erased_while_adks_tables_are_restored(pg_engine: AsyncEngine) -> None:
    async with pg_engine.begin() as conn:
        for statement in ADK_V1_DDL:
            await conn.execute(text(statement))
    app, _ = orchestrator_app(engine=pg_engine, settings=SETTINGS)
    async with studio_client(app) as client:
        response = await client.post(
            "/api/studio/erase",
            json={"kind": "conversations.erase", "schema_version": 1, "conversation_ids": [GONE]},
            headers=AUTH,
        )
    assert response.status_code == 503
