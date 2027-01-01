"""Conversations stored under one `STUDIO_API_TOKEN` and opened under the next."""

from __future__ import annotations

from typing import Any

import pytest
from harness.settings import Settings
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted import ScriptedExecutor
from testkit.harness.scripted_tools import CannedSearch, plan_call, search_call
from testkit.harness.studio_routes import (
    AUTH,
    CONVERSATION,
    orchestrator_app,
    stream,
    studio_client,
    turn_body,
)

from ...support.studio.studio_app import interrupt_body

NEW = Settings(studio_api_token="test-token")
OLD = "u_before_rotation"


async def _store_under_old_token(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE conversations SET principal = :old WHERE conversation_id = :id"),
            {"old": OLD, "id": CONVERSATION},
        )


async def _rows(engine: AsyncEngine) -> list[str]:
    async with engine.connect() as conn:
        rows = await conn.scalars(text("SELECT principal FROM conversations ORDER BY id"))
        return list(rows)


def _app(engine: AsyncEngine, *script: Any, settings: Settings = NEW) -> Any:
    app, _ = orchestrator_app(
        *script,
        resolver=CannedSearch({}, {}),
        executor=ScriptedExecutor(),
        engine=engine,
        settings=settings,
    )
    return app


async def test_a_new_token_opens_what_the_old_one_stored(pg_engine: AsyncEngine) -> None:
    """A plan left waiting is answered, the conversation goes on, and it stays one row."""
    async with studio_client(_app(pg_engine, search_call("q"), plan_call("q"))) as client:
        plan = (await stream(client, "/api/studio/turn", turn_body("q")))[-1]
    assert plan["event"] == "plan.proposed"
    await _store_under_old_token(pg_engine)

    async with studio_client(_app(pg_engine)) as client:
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION}, headers=AUTH
        )
        rejected = await stream(
            client,
            "/api/studio/interrupt",
            interrupt_body(plan["interrupt_id"], "reject"),
        )
        again = await stream(client, "/api/studio/turn", turn_body("and then?"))

    assert read.status_code == 200
    assert rejected[-1]["event"] == "done"
    assert again[-1]["event"] == "done"
    assert await _rows(pg_engine) == [OLD]


@pytest.mark.parametrize(
    ("current_has_turn", "opened"),
    [(True, "second"), (False, "first")],
    ids=["a_later_turn", "a_refused_claim"],
)
async def test_an_id_stored_twice_opens_where_the_client_went_on(
    pg_engine: AsyncEngine, current_has_turn: bool, opened: str
) -> None:
    """An image that looks for the current token's principal alone stores the id again."""
    app = _app(pg_engine)
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("first"))
        await _store_under_old_token(pg_engine)
        if current_has_turn:
            await stream(client, "/api/studio/turn", turn_body("second", conversation_id="later"))
        else:
            await app.state.studio.store.create("u_current", "later")
        async with pg_engine.begin() as conn:
            await conn.execute(
                text("UPDATE conversations SET conversation_id = :id WHERE principal != :old"),
                {"id": CONVERSATION, "old": OLD},
            )
        stored = await _rows(pg_engine)
    async with studio_client(_app(pg_engine)) as client:
        read = await client.get(
            "/api/studio/state",
            params={"conversation_id": CONVERSATION, "since": 0},
            headers=AUTH,
        )
        erased = await client.post(
            "/api/studio/erase",
            json={
                "kind": "conversations.erase",
                "schema_version": 1,
                "conversation_ids": [CONVERSATION],
            },
            headers=AUTH,
        )

    assert len(stored) == 2
    assert [turn["user_message"] for turn in read.json()["closed_since"]] == [opened]
    assert erased.json()["erased"] == [CONVERSATION]
    assert await _rows(pg_engine) == []


async def test_with_no_token_set_each_bearer_opens_its_own(pg_engine: AsyncEngine) -> None:
    app = _app(pg_engine, settings=Settings(studio_api_token=None))
    async with studio_client(app) as client:
        await stream(client, "/api/studio/turn", turn_body("q"))
        answers = [
            await client.get(
                "/api/studio/state",
                params={"conversation_id": CONVERSATION},
                headers={"Authorization": bearer},
            )
            for bearer in (AUTH["Authorization"], "Bearer another")
        ]
    assert [answer.status_code for answer in answers] == [200, 404]
