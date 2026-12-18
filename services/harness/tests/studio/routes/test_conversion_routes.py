"""The studio routes over a conversation stored before Studio read `/v2` datasets.

A request on a conversation its load could not convert is refused 503 and serves
nothing of it (`harness.studio.routes.router.conversion_pending_response`). A request
on a converted conversation naming a version 1 id names the `/v2` dataset it became,
and one naming a dataset dfo-apis refused to import is refused 422
`dataset_history_only` (`harness.studio.answers.canonical_request`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final

import pytest
from common.service.caller import CALLER_HEADER, END_CALLER_HEADER, vouched_caller_headers
from harness.settings import Settings
from harness.studio.answers import canonical_request
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store import store as store_module
from harness.turn.conversation.store.convert import (
    CONVERSION_PENDING,
    HISTORY_ONLY,
    HISTORY_STUBS_KEY,
)
from harness.turn.conversation.store.serialize import KEY_ALIASES, KEY_CONVERTED
from harness.wire.requests import TurnRequest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.data_mcp_definitions import SearchStub, serving_apis
from testkit.harness.studio_routes import AUTH

from ...support.studio.studio_app import (
    app_client,
    build_app,
    interrupt_body,
    studio_turn_body,
)
from ...support.studio.studio_resume import resume_body

type _Json = dict[str, Any]

_FIXTURES: Final = Path(__file__).parents[2] / "fixtures"
_WIRE: Final = Path(__file__).parents[2] / "wire_fixtures/studio"
_DAC2A: Final[_Json] = json.loads(
    (_FIXTURES / "agents/dac2a_inclusive_spec_block.json").read_text()
)
_V1: Final = _DAC2A["spec_id"]
_V2: Final = "spec_" + "2" * 32
_GONE: Final = "spec_" + "9" * 32
_CONVERSATION: Final = "conv_01convert00"
# The principal `AUTH`'s bearer token resolves to (`harness.studio.auth.principal_for`).
_PRINCIPAL: Final = "u_" + hashlib.sha256(b"test-token").hexdigest()[:16]


async def _store(engine: AsyncEngine, turn_state: _Json, record: _Json) -> None:
    async with engine.begin() as conn:
        pk = (
            await conn.execute(
                text(
                    "INSERT INTO conversations (principal, conversation_id, turn_state) "
                    "VALUES (:principal, :id, CAST(:state AS jsonb)) RETURNING id"
                ),
                {"principal": _PRINCIPAL, "id": _CONVERSATION, "state": json.dumps(turn_state)},
            )
        ).scalar_one()
        await conn.execute(
            text(
                "INSERT INTO conversation_turns (conversation, position, record) "
                "VALUES (:pk, 0, CAST(:record AS jsonb))"
            ),
            {"pk": pk, "record": json.dumps(record)},
        )


def _body(**members: Any) -> _Json:
    return {**studio_turn_body(), "conversation_id": _CONVERSATION, **members}


def _member(name: str, spec_id: str) -> _Json:
    """`name`'s request member naming `spec_id`, as the wire fixtures state it."""
    if name == "apply_choice":
        return {"choice_id": f"{spec_id}:donor", "option_id": "o1", "turn": 1, "spec_id": spec_id}
    fixture = {
        "apply_unit": "request-16-turn-apply-unit",
        "apply_change": "request-22-turn-apply-change-window",
    }
    member = json.loads((_WIRE / f"{fixture[name]}.json").read_text())[name]
    return {**member, "spec_id": spec_id}


async def test_a_conversation_whose_conversion_failed_is_refused_503_retryable(
    pg_engine: AsyncEngine,
) -> None:
    # No dfo-apis client is installed, so the import of the version 1 dataset fails.
    await _store(
        pg_engine,
        {"turn_index": 1, "turn_recorded": True},
        {"user": "Aid to Kenya?", "assistant": "Here.", "specs": {_V1: _DAC2A}},
    )
    async with app_client(build_app(engine=pg_engine)) as client:
        response = await client.post("/api/studio/turn", json=_body(), headers=AUTH)

    assert response.status_code == 503
    assert response.json()["error"] == "transient_unavailable"
    assert response.json()["retry"] == "retry_after_delay"
    assert response.json()["constraint_id"] == CONVERSION_PENDING
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
    assert KEY_CONVERTED not in turn_state


async def test_a_stop_closes_a_paused_turn_of_an_unconverted_conversation_with_no_conversion(
    pg_engine: AsyncEngine,
) -> None:
    """A Stop closes the open turn of a conversation stored before Studio read `/v2`
    datasets, paused on a question, without converting it: no dfo-apis client is
    installed, so a conversion would fail, and the conversation stays unconverted for
    its next load."""
    await _store(
        pg_engine,
        {"turn_index": 1},
        {"user": "Aid to Kenya?", "assistant": "Here.", "specs": {_V1: _DAC2A}},
    )
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO turn_cursors (conversation, turn_index, node, status, round, "
                "pause_kind, interrupt_id, pause_payload, inputs, state) "
                "SELECT id, 1, 'ask', 'paused', 1, 'ask', 'int_1', "
                "CAST('{\"question\": \"which donor?\"}' AS json), CAST('{}' AS json), "
                "CAST('{}' AS json) FROM conversations"
            )
        )
    async with app_client(build_app(engine=pg_engine)) as client:
        response = await client.post(
            "/api/studio/cancel",
            json={"kind": "turn.cancel", "schema_version": 1, "conversation_id": _CONVERSATION},
            headers=AUTH,
        )

    assert response.status_code == 204, response.text
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
        status = (await conn.execute(text("SELECT status FROM turn_cursors"))).scalar_one()
    assert status == "cancelled"
    assert KEY_CONVERTED not in turn_state


_ACCOUNT: Final = "user:" + "0123456789abcdef" * 2


_READ: Final[_Json] = {"conversation_id": _CONVERSATION}


@pytest.mark.parametrize(
    ("method", "path", "request_members", "end_caller"),
    [
        (
            "POST",
            "/api/studio/turn",
            {"json": {**studio_turn_body(), "conversation_id": _CONVERSATION}},
            _ACCOUNT,
        ),
        (
            "POST",
            "/api/studio/interrupt",
            {"json": {**interrupt_body("int_1", "approve"), "conversation_id": _CONVERSATION}},
            _ACCOUNT,
        ),
        ("POST", "/api/studio/resume", {"json": resume_body(1, _CONVERSATION)}, _ACCOUNT),
        ("GET", "/api/studio/state", {"params": _READ}, _ACCOUNT),
        ("GET", "/api/studio/state", {"params": _READ}, None),
        (
            "GET",
            "/api/studio/places",
            {"params": {**_READ, "component_id": "c1", "role": "donor"}},
            _ACCOUNT,
        ),
    ],
    ids=["turn", "interrupt", "resume", "state", "state-no-end-caller", "places"],
)
async def test_a_load_converts_under_the_conversation_and_the_end_caller(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    request_members: _Json,
    end_caller: str | None,
) -> None:
    """The conversion a request's load or read runs sends dfo-apis the conversation's
    caller always, and the end caller only when the request's `x-dfo-caller` names
    one, as the turn's own calls do."""
    sent: list[dict[str, str]] = []

    async def converting(values: Any) -> Any:
        sent.append(vouched_caller_headers("p"))
        raise TimeoutError

    monkeypatch.setattr(store_module, "converted", converting)
    await _store(
        pg_engine,
        {"turn_index": 1, "turn_recorded": True},
        {"user": "Aid to Kenya?", "assistant": "Here.", "specs": {_V1: _DAC2A}},
    )
    headers = AUTH if end_caller is None else {**AUTH, CALLER_HEADER: end_caller}
    app = build_app(engine=pg_engine, settings=Settings(studio_api_token="test-token"))
    async with app_client(app) as client:
        response = await client.request(method, path, headers=headers, **request_members)

    assert response.status_code == 503, response.text
    (named,) = sent
    assert named.get(CALLER_HEADER, "").startswith("conversation:")
    assert named.get(END_CALLER_HEADER) == end_caller


@pytest.mark.parametrize("imports", [True, False], ids=["converted", "converting"])
async def test_a_state_read_converts_an_unconverted_conversation_or_refuses_503(
    pg_engine: AsyncEngine, imports: bool
) -> None:
    """`GET /state` reads through `StudioStore.peek`, which converts as a load does, so
    it serves the `/v2` records or refuses as a turn would, and never version 1 ones."""
    await _store(
        pg_engine,
        {"turn_index": 1, "turn_recorded": True},
        {"user": "Aid to Kenya?", "assistant": "Here.", "specs": {_V1: _DAC2A}},
    )
    search = SearchStub()
    async with app_client(build_app(engine=pg_engine)) as client:
        if imports:
            async with serving_apis(search):
                response = await client.get(
                    "/api/studio/state", params={"conversation_id": _CONVERSATION}, headers=AUTH
                )
        else:
            response = await client.get(
                "/api/studio/state", params={"conversation_id": _CONVERSATION}, headers=AUTH
            )

    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
    if imports:
        assert response.status_code == 200, response.text
        assert search.imported == [_V1]
        assert _V1 not in response.text
        assert turn_state[KEY_CONVERTED] is True
    else:
        assert response.status_code == 503
        assert response.json()["constraint_id"] == CONVERSION_PENDING
        assert KEY_CONVERTED not in turn_state


@pytest.mark.parametrize("member", ["apply_choice", "apply_unit", "apply_change"])
async def test_a_request_naming_a_history_only_dataset_is_refused_422(
    pg_engine: AsyncEngine, member: str
) -> None:
    await _store(
        pg_engine,
        {"turn_index": 1, "turn_recorded": True, KEY_CONVERTED: True, KEY_ALIASES: {_V1: _V2}},
        {
            "user": "Aid to Kenya?",
            "assistant": "Here.",
            HISTORY_STUBS_KEY: [{"sentence": "s", "spec_id": _GONE, "refused": "no_family"}],
        },
    )
    body = {**_body(), member: _member(member, _GONE)}
    body.pop("message")
    async with app_client(build_app(engine=pg_engine)) as client:
        response = await client.post("/api/studio/turn", json=body, headers=AUTH)

    assert response.status_code == 422
    assert response.json()["constraint_id"] == HISTORY_ONLY
    assert response.json()["pointer"] == f"/{member}"


@pytest.mark.parametrize("member", ["apply_choice", "apply_unit", "apply_change"])
def test_a_request_naming_an_aliased_id_names_its_v2_dataset(member: str) -> None:
    conversation = ConversationState(conversation_id=_CONVERSATION, aliases={_V1: _V2})
    body = TurnRequest.model_validate(
        {k: v for k, v in _body(**{member: _member(member, _V1)}).items() if k != "message"}
    )

    canonical = canonical_request(conversation, body)

    assert isinstance(canonical, TurnRequest)
    moved = getattr(canonical, member)
    assert moved.spec_id == _V2
    if member == "apply_choice":
        assert moved.choice_id == f"{_V2}:donor"
    assert _V1 not in canonical.model_dump_json()
