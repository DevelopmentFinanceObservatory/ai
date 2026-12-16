"""`harness.turn.conversation.store.convert` over stored version 1 conversations.

The inputs are a conversation's stored values holding recorded version 1 spec blocks;
dfo-apis is the test kit's `SearchStub`, answering each import as dfo-apis' recorded
answer does (`recorded_import`) and describing the dataset it imports to. The version 1
fixtures of the conversion live here.
"""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any, Final

import pytest
from harness.db.migrate import _ADVISORY_LOCK_KEY as _MIGRATIONS_LOCK_KEY
from harness.db.price_key_rewrite import ConversionOutcome, StoredValues
from harness.plan.search.envelope import ANSWER_ENTRY_KEY
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.convert import (
    HISTORY_ONLY,
    HISTORY_STUBS_KEY,
    IMPORT_UNAVAILABLE,
    ConversionPendingError,
    HistoryOnlyError,
    canonical_id,
    canonical_in,
    conversation_ids,
    converted,
)
from harness.turn.conversation.store.serialize import KEY_ALIASES, KEY_CONVERTED
from harness.turn.conversation.store.store import StudioStore
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.data_mcp_definitions import (
    SearchStub,
    StubDataset,
    problem,
    recorded_import,
    recorded_import_definition,
    serving_apis,
)

from ....support.studio.store_clock import StoreClock

type _Json = dict[str, Any]

_FIXTURES: Final = Path(__file__).parents[3] / "fixtures"
# Imported by dfo-apis' recorded answer.
_DAC2A: Final[_Json] = json.loads(
    (_FIXTURES / "agents/dac2a_inclusive_spec_block.json").read_text()
)
# Refused by dfo-apis' recorded answer (422 `no_family`).
_REFUSED: Final[_Json] = json.loads((_FIXTURES / "turn/family_spec_blocks.json").read_text())[
    "unemployment_rate_by_sex_spain"
]["parts"][0]["candidates"]["specs"][1]
_V1: Final = _DAC2A["spec_id"]
_GONE: Final = _REFUSED["spec_id"]
_V2_HELD: Final = "spec_" + "2" * 32
# The dataset dfo-apis' recorded answer imports `_V1` to.
_IMPORTED: Final = recorded_import(_DAC2A["definition"]["identity"])
assert isinstance(_IMPORTED, StubDataset)


def _reading(block: _Json) -> _Json:
    return {
        "text": "aid",
        "status": "definite",
        "spec_id": block["spec_id"],
        "sentence": f"The reading of {block['spec_id']}",
    }


def _record(*blocks: _Json, **extra: Any) -> _Json:
    return {
        "user": "Aid to Kenya?",
        "assistant": f"Here is {blocks[0]['spec_id']}.",
        "readings": [_reading(block) for block in blocks],
        "specs": {block["spec_id"]: block for block in blocks},
        "identities": {
            block["spec_id"]: {"identity": block["definition"]["identity"]} for block in blocks
        },
        "unit_defaults": {blocks[0]["spec_id"]: [{"part": blocks[0]["spec_id"]}]},
        "imported": {blocks[0]["spec_id"]: {"dataset_id": "spec_" + "3" * 32}},
        "price_decisions": {},
        **extra,
    }


def _values(*records: _Json, open_turn: tuple[object, ...] = ()) -> StoredValues:
    return StoredValues(
        turn_state={"turn_index": len(records), "turn_recorded": True},
        turns=tuple(records),
        components={"card_1": {"type": "line_chart", "unit_card": {"spec_id": _V1}}},
        open_turn=open_turn,
    )


def _strings_and_keys(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [*value, *(s for member in value.values() for s in _strings_and_keys(member))]
    if isinstance(value, list | tuple):
        return [s for member in value for s in _strings_and_keys(member)]
    return []


def _blocks(value: Any) -> list[_Json]:
    if isinstance(value, dict):
        own = [value] if "spec_id" in value and "resolved" in value else []
        return [*own, *(b for member in value.values() for b in _blocks(member))]
    if isinstance(value, list | tuple):
        return [b for member in value for b in _blocks(member)]
    return []


async def test_a_version_1_conversation_holds_v2_parts_and_aliases_only() -> None:
    search = SearchStub()
    values = _values(_record(_DAC2A))
    async with serving_apis(search):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    (new_id,) = conversion.aliases.values()
    assert conversion.aliases == {_V1: new_id}
    assert search.imported == [_V1]
    assert search.described() == [new_id]
    after = conversion.values
    stored = [after.turn_state, *after.turns, *after.components.values()]
    blocks = _blocks(stored)
    assert blocks
    assert all(ANSWER_ENTRY_KEY in block for block in blocks)
    without_aliases = [{k: v for k, v in after.turn_state.items() if k != KEY_ALIASES}]
    assert _V1 not in _strings_and_keys(
        [*without_aliases, *after.turns, *after.components.values()]
    )
    assert after.turn_state[KEY_ALIASES] == {_V1: new_id}
    assert after.turn_state[KEY_CONVERTED] is True
    (record,) = after.turns
    assert "imported" not in record
    assert record["readings"][0]["spec_id"] == new_id
    assert record["unit_defaults"] == {new_id: [{"part": new_id}]}
    assert record["identities"][new_id]["identity"] == recorded_import_definition(
        _DAC2A["definition"]["identity"]
    )
    assert after.components["card_1"]["unit_card"]["spec_id"] == new_id
    # Free text keeps the id it names.
    assert record["assistant"] == f"Here is {_V1}."

    async with serving_apis(search):
        again = await converted(after)
    assert again.outcome is ConversionOutcome.STAMPED
    assert again.values == after
    assert search.imported == [_V1]


async def test_a_dataset_dfo_apis_refuses_becomes_a_history_stub() -> None:
    values = _values(_record(_DAC2A, _REFUSED))
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert conversion.refused == {_GONE: "no_family"}
    (record,) = conversion.values.turns
    assert _GONE not in record["specs"]
    assert _GONE not in record["identities"]
    assert [reading["spec_id"] for reading in record["readings"]] == [conversion.aliases[_V1]]
    assert record[HISTORY_STUBS_KEY] == [
        {"sentence": f"The reading of {_GONE}", "spec_id": _GONE, "refused": "no_family"}
    ]


@pytest.mark.parametrize(
    ("refusal", "refused"),
    [
        (problem(404, "dataset_unknown", "stop", "gone"), "dataset_unknown"),
        (problem(422, "describe_not_definite", "stop", "two parts"), "describe_not_definite"),
        (problem(503, "upstream_unavailable", "retry", "down"), None),
        (problem(429, "rate_limited", "retry", "slow down"), None),
    ],
    ids=["unknown", "not-definite", "5xx", "429"],
)
async def test_a_describe_refusal_is_history_unless_it_can_pass(
    refusal: _Json, refused: str | None
) -> None:
    search = SearchStub(refuse={_IMPORTED.id: refusal})
    async with serving_apis(search):
        conversion = await converted(_values(_record(_DAC2A)))

    if refused is None:
        assert conversion.outcome is ConversionOutcome.TRANSIENT
        assert conversion.transient == {_V1: refusal["code"]}
        return
    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert conversion.refused == {_V1: refused}
    (record,) = conversion.values.turns
    assert record[HISTORY_STUBS_KEY] == [
        {"sentence": f"The reading of {_V1}", "spec_id": _V1, "refused": refused}
    ]
    assert record["readings"] == []
    assert _V1 not in _strings_and_keys({k: v for k, v in record.items() if k != HISTORY_STUBS_KEY})


async def test_a_refused_dataset_leaves_every_structured_field_of_the_records() -> None:
    plan = {
        "sources": [
            {"spec_id": _GONE, "identity": _REFUSED["definition"]["identity"]},
            {"spec_id": _V1, "identity": _DAC2A["definition"]["identity"]},
        ],
        "evidence_requirements": [{"id": "r1", "source_spec_id": _GONE}],
    }
    record = _record(
        _DAC2A,
        _REFUSED,
        plan=plan,
        warnings={_GONE: [{"code": "w"}], _V1: [{"code": "w"}]},
        candidates=[_GONE, _V1],
    )
    record["readings"][0]["candidates"] = [_GONE, _V1]
    values = StoredValues(
        turn_state={"turn_index": 1, "turn_recorded": True, "turn_candidates": [_GONE]},
        turns=(record,),
        components={"card_1": {"type": "line_chart", "unit_card": {"spec_id": _GONE}}},
    )
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.refused == {_GONE: "no_family"}
    new_id = conversion.aliases[_V1]
    (moved,) = conversion.values.turns
    stubs = moved.pop(HISTORY_STUBS_KEY)
    assert [stub["spec_id"] for stub in stubs] == [_GONE]
    assert _GONE not in _strings_and_keys([moved, conversion.values.turn_state])
    assert [source["spec_id"] for source in moved["plan"]["sources"]] == [new_id]
    assert moved["plan"]["evidence_requirements"] == [{"id": "r1"}]
    assert moved["candidates"] == [new_id]
    assert moved["readings"][0]["candidates"] == [new_id]
    assert set(moved["warnings"]) == {new_id}
    # A card keeps the id; a request naming it is refused at ingress.
    assert conversion.values.components["card_1"]["unit_card"]["spec_id"] == _GONE


async def test_a_failed_import_leaves_the_conversation_unconverted() -> None:
    values = _values(_record(_DAC2A))

    conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.TRANSIENT
    assert conversion.transient == {_V1: IMPORT_UNAVAILABLE}
    assert conversion.values is values


@pytest.mark.parametrize(
    "open_turn",
    [
        ({"orchestrator:pin_sources": {_V1: _DAC2A}}, copy.deepcopy(_DAC2A)),
        # A plan awaiting approval, which the cursor holds as JSON text, pinning the
        # version 1 id: converting it would move the plan's revision under the card.
        (
            {
                "plan": json.dumps(
                    {
                        "status": "pending_approval",
                        "evidence_requirements": [{"source_spec_id": _V1}],
                    }
                )
            },
        ),
    ],
    ids=["block", "plan-pin"],
)
async def test_an_open_turn_holding_a_version_1_dataset_closes_abandoned(
    open_turn: tuple[object, ...],
) -> None:
    earlier = _record(_DAC2A)
    values = StoredValues(
        turn_state={
            "turn_index": 2,
            "turn_recorded": False,
            "turn_user_message": "And in constant prices?",
            "trace_id": "tr_open",
        },
        turns=(earlier,),
        open_turn=open_turn,
    )
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.abandoned
    first, closed = conversion.values.turns
    assert closed["error"] == "abandoned"
    assert closed["user"] == "And in constant prices?"
    assert conversion.values.turn_state["turn_recorded"] is True
    assert first["readings"][0]["spec_id"] == conversion.aliases[_V1]


async def test_an_open_turn_holding_v2_parts_only_stays_open() -> None:
    values = StoredValues(
        turn_state={"turn_index": 2, "turn_recorded": False},
        turns=(_record(_DAC2A),),
        open_turn=({"orchestrator:price_decisions": {}},),
    )
    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert not conversion.abandoned
    assert len(conversion.values.turns) == 1
    assert conversion.values.turn_state["turn_recorded"] is False


@pytest.mark.parametrize(
    ("spec_id", "answer"),
    [
        (_V1, _V2_HELD),
        (_GONE, HISTORY_ONLY),
        ("spec_" + "4" * 32, "spec_" + "4" * 32),
        (_V2_HELD, _V2_HELD),
    ],
    ids=["aliased", "history-only", "unknown", "v2"],
)
def test_canonical_id(spec_id: str, answer: str) -> None:
    conversation = ConversationState(conversation_id="c", aliases={_V1: _V2_HELD})
    conversation.turns.append(
        {HISTORY_STUBS_KEY: [{"sentence": "s", "spec_id": _GONE, "refused": "no_family"}]}
    )
    if answer == HISTORY_ONLY:
        with pytest.raises(HistoryOnlyError) as refused:
            canonical_id(conversation, spec_id)
        assert (refused.value.code, refused.value.refused) == (HISTORY_ONLY, "no_family")
        return
    assert canonical_id(conversation, spec_id) == answer


def test_conversation_ids_answer_canonical_in_as_canonical_id() -> None:
    conversation = ConversationState(conversation_id="c", aliases={_V1: _V2_HELD})
    assert conversation_ids(conversation) == {"aliases": {_V1: _V2_HELD}, "history_only": {}}
    conversation.turns.append(
        {HISTORY_STUBS_KEY: [{"sentence": "s", "spec_id": _GONE, "refused": "no_family"}]}
    )
    ids = json.loads(json.dumps(conversation_ids(conversation)))

    assert canonical_in(ids, _V1) == _V2_HELD
    with pytest.raises(HistoryOnlyError):
        canonical_in(ids, _GONE)
    assert conversation_ids(ConversationState(conversation_id="c")) is None


async def _stored(engine: AsyncEngine, conversation_id: str) -> int:
    """An unstamped conversation holding one closed turn reading the version 1 block."""
    async with engine.begin() as conn:
        pk = (
            await conn.execute(
                text(
                    "INSERT INTO conversations (principal, conversation_id, turn_state) "
                    "VALUES ('p', :id, CAST(:state AS jsonb)) RETURNING id"
                ),
                {
                    "id": conversation_id,
                    "state": json.dumps({"turn_index": 1, "turn_recorded": True}),
                },
            )
        ).scalar_one()
        await conn.execute(
            text(
                "INSERT INTO conversation_turns (conversation, position, record) "
                "VALUES (:pk, 0, CAST(:record AS jsonb))"
            ),
            {"pk": pk, "record": json.dumps(_record(_DAC2A))},
        )
    return pk


async def test_a_load_converts_an_unstamped_conversation(pg_engine: AsyncEngine) -> None:
    clock = await StoreClock.start(pg_engine)
    await _stored(pg_engine, "conv-load")
    store = StudioStore(pg_engine, **clock.store_kwargs)

    async with serving_apis(SearchStub()):
        state = await store.load("p", "conv-load")

    assert state is not None
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
    (new_id,) = state.aliases.values()
    assert state.aliases == {_V1: new_id}
    assert set(state.turns[0]["specs"]) == {new_id}
    assert turn_state[KEY_CONVERTED] is True
    assert canonical_id(state, _V1) == new_id


async def test_a_load_whose_conversion_fails_serves_nothing(pg_engine: AsyncEngine) -> None:
    clock = await StoreClock.start(pg_engine)
    await _stored(pg_engine, "conv-load")
    store = StudioStore(pg_engine, **clock.store_kwargs)

    with pytest.raises(ConversionPendingError) as pending:
        await store.load("p", "conv-load")

    assert pending.value.retryable
    async with pg_engine.connect() as conn:
        turn_state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
    assert KEY_CONVERTED not in turn_state


async def test_a_load_converts_under_its_row_lock_alone(pg_engine: AsyncEngine) -> None:
    """The load's conversion takes no DDL and not the migrations' advisory lock: it
    converts while another session holds that lock, and under an event trigger
    refusing any DDL."""
    clock = await StoreClock.start(pg_engine)
    await _stored(pg_engine, "conv-load")
    store = StudioStore(pg_engine, **clock.store_kwargs)
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "CREATE FUNCTION refuse_ddl() RETURNS event_trigger LANGUAGE plpgsql AS "
                "$$ BEGIN RAISE EXCEPTION 'DDL on the request path'; END $$"
            )
        )
        await conn.execute(
            text(
                "CREATE EVENT TRIGGER refuse_ddl ON ddl_command_start EXECUTE FUNCTION refuse_ddl()"
            )
        )
    try:
        async with pg_engine.connect() as holder:
            await holder.execute(
                text("SELECT pg_advisory_lock(:key)"), {"key": _MIGRATIONS_LOCK_KEY}
            )
            try:
                async with serving_apis(SearchStub()):
                    state = await asyncio.wait_for(store.load("p", "conv-load"), timeout=30)
            finally:
                await holder.execute(
                    text("SELECT pg_advisory_unlock(:key)"), {"key": _MIGRATIONS_LOCK_KEY}
                )
    finally:
        async with pg_engine.begin() as conn:
            await conn.execute(text("DROP EVENT TRIGGER refuse_ddl"))
            await conn.execute(text("DROP FUNCTION refuse_ddl()"))

    assert state is not None
    assert state.converted
    assert set(state.aliases) == {_V1}
