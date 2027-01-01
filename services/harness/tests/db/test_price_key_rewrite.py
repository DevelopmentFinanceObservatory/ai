"""`harness.db.price_key_rewrite` over conversations holding price decisions.

The frozen old key is pinned by `price_key_rewrite_old_keys.json`: the keys the
live `part_key` gave, before part keys moved to the measure form of a version 2
definition, for every spec block the recorded fixtures hold and for `/v2` parts
read with their definition. Each block is matched by its digest, so a fixture
edited since stays out of the comparison.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import pytest
from harness.db import migrate, plan_rewrite, price_key_rewrite
from harness.db.conversion import Conversion, ConversionOutcome, Recorded, StoredValues
from harness.db.price_key_rewrite import Mode, old_part_key, wired_convert
from harness.pipeline.evidence import series
from harness.plan.search.answer import entry_block
from harness.turn.conversation.store.serialize import KEY_TURN_PRICE_DECISIONS
from harness.turn.slots.keys import ORCHESTRATOR_PRICE_DECISIONS_KEY, ORCHESTRATOR_PRIOR_LEDGER_KEY
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.data_mcp_definitions import (
    SearchStub,
    StubDataset,
    problem,
    recorded_import,
    serving_apis,
    v1_id,
)

from ..support.studio.store_clock import StoreClock
from ..support.tools.orchestrator_tools import _sibling_part, us_total_part

type _Json = dict[str, Any]

_ROOT: Final = Path(__file__).parents[4]
_PINNED: Final = json.loads(
    (Path(__file__).parents[1] / "fixtures/db/price_key_rewrite_old_keys.json").read_text()
)
# Where the version 1 blocks are: the v1 envelopes data-mcp's `/v2` answers were
# projected from, the evals fixtures, and the harness fixtures.
_RECORDED: Final = (
    "services/data-mcp/tests/fixtures-v2/v1/*.json",
    "evals/src/**/*.json",
    "services/harness/tests/fixtures/**/*.json",
)


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _blocks(value: Any) -> Any:
    if isinstance(value, dict):
        definition = value.get("definition")
        if (
            isinstance(definition, dict)
            and isinstance(definition.get("identity"), dict)
            and isinstance(value.get("resolved"), dict)
            and isinstance(value.get("spec_id"), str)
        ):
            yield value
        for nested in value.values():
            yield from _blocks(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _blocks(nested)


def _recorded_blocks() -> dict[str, _Json]:
    blocks: dict[str, _Json] = {}
    for pattern in _RECORDED:
        for path in sorted(_ROOT.glob(pattern)):
            try:
                document = json.loads(path.read_text())
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            for block in _blocks(document):
                blocks.setdefault(block["spec_id"], block)
    blocks["constant-sibling"] = _sibling_part()
    return blocks


def test_the_old_key_gives_the_keys_the_stored_decisions_hold() -> None:
    blocks = _recorded_blocks()
    pinned = _PINNED["blocks"]
    matched = {
        name: block
        for name, block in blocks.items()
        if name in pinned and _digest(block) == pinned[name]["block_sha256"]
    }
    # The v1 envelopes beside data-mcp's `/v2` projections keep most version 1
    # blocks (234 of the 292 pinned match).
    assert len(matched) > 200

    assert {
        name: key
        for name, block in matched.items()
        if (key := old_part_key(block["spec_id"], block=block)) != pinned[name]["key"]
    } == {}
    for case in _PINNED["v2"]:
        keyed = old_part_key(case["spec_id"], block=case["block"], definition=case["definition"])
        assert keyed == case["key"]


# --- conversations ---------------------------------------------------------------------

_DAC2A: Final[_Json] = json.loads(
    (Path(__file__).parents[1] / "fixtures/agents/dac2a_inclusive_spec_block.json").read_text()
)
_V1: Final = _DAC2A["spec_id"]
_V2: Final = "spec_" + "2" * 32
_V2_DEFINITION: Final[_Json] = next(
    case["definition"] for case in _PINNED["v2"] if case["spec_id"] == "spec_" + "1" * 32
)
_UNMAPPED: Final = "part_" + "f" * 32
_DEFAULT: Final[_Json] = {"unit": {"currency": "USD", "prices": "current"}, "source": "default"}
_USER: Final[_Json] = {"unit": {"currency": "USD", "prices": "constant"}, "source": "user"}


def _v2_view(spec_id: str) -> _Json:
    part = us_total_part(spec_id)
    return entry_block(part)


_OLD_V1: Final = old_part_key(_V1, block=_DAC2A)
_SECOND_V1: Final = "spec_" + "9" * 32
_OLD_V2: Final = old_part_key(_V2, block=_v2_view(_V2), definition=_V2_DEFINITION)


def test_the_old_key_reads_no_live_identity_view(monkeypatch: pytest.MonkeyPatch) -> None:
    """The old key names an identity's members itself, so a live view leaving out more
    members than the window, or reading another requested unit, moves no recorded key."""

    def wider(identity: Any) -> dict[str, Any]:
        left_out = {"window", "requested_window", "roles", "entities"}
        return {k: v for k, v in identity.items() if k not in left_out}

    def euros(identity: Any) -> dict[str, Any]:
        return {"facets": {"unit": {"request": {"currency": "EUR", "prices": "current"}}}}

    monkeypatch.setattr(price_key_rewrite, "without_window", wider, raising=False)
    monkeypatch.setattr(price_key_rewrite, "engine_view", wider, raising=False)
    monkeypatch.setattr(series, "engine_view", euros)

    assert old_part_key(_V1, block=_DAC2A) == _PINNED["blocks"][_V1]["key"]
    for case in _PINNED["v2"]:
        keyed = old_part_key(case["spec_id"], block=case["block"], definition=case["definition"])
        assert keyed == case["key"]


def _new(spec_id: str, recorded: Recorded) -> str | None:
    """Each spec_id its own new key."""
    assert recorded.blocks or recorded.definitions
    return "part_" + hashlib.sha256(f"new {spec_id}".encode()).hexdigest()[:32]


async def _seed(
    engine: AsyncEngine,
    conversation_id: str,
    *,
    second_v1: bool = False,
    stamped: bool = False,
) -> int:
    """A conversation holding a version 1 block in a closed turn's record and a
    `/v2` view in its open turn's specs, read with the definition a fetch kept,
    and decisions under both old keys and an unmapped key in each map.
    `second_v1` adds a block of another spec_id measuring what the first does;
    `stamped` marks the conversation converted, as a key rewrite alone finds it."""
    specs: _Json = {_V1: _DAC2A}
    if second_v1:
        specs[_SECOND_V1] = {**copy.deepcopy(_DAC2A), "spec_id": _SECOND_V1}
    turn_state = {
        "turn_price_decisions": {_OLD_V1: _DEFAULT, _OLD_V2: _USER},
        "turn_index": 1,
        **({"v2_converted": True} if stamped else {}),
    }
    record = {
        "user": "Aid to Kenya?",
        "specs": specs,
        "price_decisions": {_OLD_V1: _DEFAULT, _UNMAPPED: _DEFAULT},
    }
    state = {
        "orchestrator:definitions": {_V2: _V2_DEFINITION},
        "orchestrator:price_decisions": {_OLD_V2: _USER},
        "orchestrator:prior_ledger": {"price_decisions": {_OLD_V1: _DEFAULT}, "readings": []},
    }
    async with engine.begin() as conn:
        pk = (
            await conn.execute(
                text(
                    "INSERT INTO conversations (principal, conversation_id, turn_state) "
                    "VALUES ('user-1', :id, CAST(:state AS jsonb)) RETURNING id"
                ),
                {"id": conversation_id, "state": json.dumps(turn_state)},
            )
        ).scalar_one()
        await conn.execute(
            text(
                "INSERT INTO conversation_turns (conversation, position, record) "
                "VALUES (:pk, 0, CAST(:record AS jsonb))"
            ),
            {"pk": pk, "record": json.dumps(record)},
        )
        for index, status in ((0, "done"), (1, "running")):
            cursor = (
                await conn.execute(
                    text(
                        "INSERT INTO turn_cursors "
                        "(conversation, turn_index, node, status, inputs, state) "
                        "VALUES (:pk, :index, 'orchestrate', :status, CAST('{}' AS json), "
                        "CAST(:state AS json)) RETURNING id"
                    ),
                    {"pk": pk, "index": index, "status": status, "state": json.dumps(state)},
                )
            ).scalar_one()
        view = json.dumps(_v2_view(_V2))
        await conn.execute(
            text(
                "INSERT INTO turn_specs (turn, spec_id, seq, block, digest) "
                "VALUES (:turn, :spec, 0, CAST(:block AS json), :digest)"
            ),
            {
                "turn": cursor,
                "spec": _V2,
                "block": view,
                "digest": hashlib.sha256(view.encode()).hexdigest(),
            },
        )
    return pk


async def _snapshot(engine: AsyncEngine) -> dict[str, list[Any]]:
    async with engine.connect() as conn:
        return {
            table: [
                tuple(row)
                for row in await conn.execute(text(f"SELECT {columns} FROM {table} ORDER BY 1, 2"))
            ]
            for table, columns in (
                ("conversations", "id, turn_state::text, version"),
                ("conversation_turns", "position, record::text"),
                ("turn_cursors", "id, state::text, version"),
            )
        }


async def _stamped(values: StoredValues) -> Conversion:
    """A conversation stamped already: the key rewrite alone."""
    return Conversion(ConversionOutcome.STAMPED, values)


def _as_program() -> ModuleType:
    """The job's file loaded a second time under another name, as `python -m` loads it,
    so `_run` runs what the deployed job runs: a type the job defined and compared with
    the conversion's, which imports by name, would differ here as it does there."""
    spec = importlib.util.spec_from_file_location("job_as_program", price_key_rewrite.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_PROGRAM: Final = _as_program()


async def _run(engine: AsyncEngine, mode: Mode, **kw: Any) -> tuple[int, _Json, list[_Json]]:
    out = io.StringIO()
    status = await _PROGRAM.run(
        engine,
        mode=_PROGRAM.Mode(mode.value),
        new_key=kw.pop("new_key", _new),
        convert=kw.pop("convert", _stamped),
        time_sql=StoreClock.SQL,
        out=out,
        **kw,
    )
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["event"] == "price_key_rewrite_start"
    return status, lines[-1], lines[1:-1]


def _new_of(spec_id: str) -> str:
    return _new(spec_id, Recorded(spec_id, blocks=({},)))


async def _decisions(engine: AsyncEngine) -> list[_Json]:
    async with engine.connect() as conn:
        state = (await conn.execute(text("SELECT turn_state FROM conversations"))).scalar_one()
        record = (await conn.execute(text("SELECT record FROM conversation_turns"))).scalar_one()
        cursors = [
            json.loads(row)
            for row in (
                await conn.execute(text("SELECT state::text FROM turn_cursors ORDER BY id"))
            ).scalars()
        ]
    return [
        state["turn_price_decisions"],
        record["price_decisions"],
        *(
            map_
            for cursor in cursors
            for map_ in (
                cursor["orchestrator:price_decisions"],
                cursor["orchestrator:prior_ledger"]["price_decisions"],
            )
        ),
    ]


async def test_a_dry_run_reports_the_moves_and_changes_nothing(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    pk = await _seed(pg_engine, "conv-dry")
    before = await _snapshot(pg_engine)

    status, summary, lines = await _run(pg_engine, Mode.DRY_RUN)

    assert status == 0
    assert await _snapshot(pg_engine) == before
    (line,) = lines
    assert line["conversation"] == pk
    assert line["outcome"] == "would_rewrite"
    assert line["moved"] == {_OLD_V1: [_new_of(_V1)], _OLD_V2: [_new_of(_V2)]}
    assert line["unmapped"] == [_UNMAPPED]
    assert summary["rewritten"] == 1


async def test_an_apply_rewrites_every_map_and_a_rerun_changes_nothing(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    await _seed(pg_engine, "conv-apply", stamped=True)
    before = await _snapshot(pg_engine)

    status, _, (line,) = await _run(pg_engine, Mode.APPLY)

    assert status == 0
    assert line["outcome"] == "rewritten"
    new_v1, new_v2 = _new_of(_V1), _new_of(_V2)
    assert await _decisions(pg_engine) == [
        {new_v1: _DEFAULT, new_v2: _USER},
        {new_v1: _DEFAULT, _UNMAPPED: _DEFAULT},
        {new_v2: _USER},
        {new_v1: _DEFAULT},
        {new_v2: _USER},
        {new_v1: _DEFAULT},
    ]
    after = await _snapshot(pg_engine)
    assert after["conversations"][0][2] == before["conversations"][0][2] + 1
    assert [row[2] for row in after["turn_cursors"]] == [
        row[2] + 1 for row in before["turn_cursors"]
    ]
    async with pg_engine.connect() as conn:
        images = (
            await conn.execute(
                text(
                    f"SELECT table_name, row::text FROM {plan_rewrite.BACKUP_TABLE} "
                    "ORDER BY table_name"
                )
            )
        ).all()
    assert sorted(table for table, _ in images) == [
        "conversation_turns",
        "conversations",
        "turn_cursors",
        "turn_cursors",
    ]
    held = [json.loads(row) for table, row in images if table == "conversation_turns"]
    assert held[0]["record"]["price_decisions"] == {_OLD_V1: _DEFAULT, _UNMAPPED: _DEFAULT}

    status, summary, lines = await _run(pg_engine, Mode.APPLY)

    assert status == 0
    assert summary["rewritten"] == 0
    assert [line["outcome"] for line in lines] == ["unchanged"]
    assert "moved" not in lines[0] or lines[0]["moved"] == {}
    assert await _snapshot(pg_engine) == after


async def test_two_old_keys_landing_on_one_keep_the_user_decision(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    await _seed(pg_engine, "conv-merge", stamped=True)
    one = "part_" + "a" * 32

    status, _, (line,) = await _run(pg_engine, Mode.APPLY, new_key=lambda _s, _r: one)

    assert status == 0
    assert line["merged"] == [one]
    assert (await _decisions(pg_engine))[0] == {one: _USER}


@pytest.mark.parametrize("second_has_key", [True, False], ids=["two-keys", "a-key-and-none"])
async def test_a_decision_two_datasets_shared_moves_to_each_new_key(
    pg_engine: AsyncEngine, clock: StoreClock, second_has_key: bool
) -> None:
    await _seed(pg_engine, "conv-shared", second_v1=True, stamped=True)

    def new_key(spec_id: str, recorded: Recorded) -> str | None:
        return _new(spec_id, recorded) if second_has_key or spec_id != _SECOND_V1 else None

    status, _, (line,) = await _run(pg_engine, Mode.APPLY, new_key=new_key)

    keys = {_new_of(_V1), *([_new_of(_SECOND_V1)] if second_has_key else [])}
    assert (status, line["outcome"]) == (0, "rewritten")
    assert line["moved"][_OLD_V1] == sorted(keys)
    assert (await _decisions(pg_engine))[0] == {
        **dict.fromkeys(keys, _DEFAULT),
        _new_of(_V2): _USER,
    }


async def test_a_key_whose_spec_id_has_no_new_key_stays(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    await _seed(pg_engine, "conv-none", stamped=True)

    status, _, (line,) = await _run(
        pg_engine,
        Mode.APPLY,
        new_key=lambda spec_id, r: None if spec_id == _V1 else _new(spec_id, r),
    )

    assert status == 0
    assert line["no_new_key"] == [_OLD_V1]
    assert (await _decisions(pg_engine))[0] == {_OLD_V1: _DEFAULT, _new_of(_V2): _USER}


async def test_a_conversion_moves_a_version_1_decision_to_its_v2_part_key(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """The version 1 block converts to the part of the dataset dfo-apis imports it to,
    and the decision stored under its old key moves, in the same transaction, to the key
    the harness gives a fresh `/v2` part of that dataset; a second run changes nothing."""
    pk = await _seed(pg_engine, "conv-convert")
    new_key = price_key_rewrite.wired_new_key()
    search = SearchStub()
    imported = recorded_import(_DAC2A["definition"]["identity"])
    assert isinstance(imported, StubDataset)
    part = dict(imported.part)
    fresh = new_key(
        imported.id,
        Recorded(
            imported.id,
            blocks=(entry_block(part),),
            definitions=(dict(imported.definition),),
        ),
    )
    assert fresh is not None

    async with serving_apis(search):
        status, summary, (line,) = await _run(
            pg_engine, Mode.APPLY, new_key=new_key, convert=wired_convert()
        )

    assert status == 0
    assert line["outcome"] == "rewritten"
    assert line["aliases"] == {_V1: imported.id}, line
    assert line["moved"].get(_OLD_V1) == [fresh], line
    assert (summary["converted"], summary["unconverted"]) == (1, 0)
    async with pg_engine.connect() as conn:
        record = (await conn.execute(text("SELECT record FROM conversation_turns"))).scalar_one()
        state = (
            await conn.execute(
                text("SELECT turn_state FROM conversations WHERE id = :pk"), {"pk": pk}
            )
        ).scalar_one()
        images = (
            (
                await conn.execute(
                    text(
                        f"SELECT row::text FROM {plan_rewrite.BACKUP_TABLE} "
                        "WHERE table_name = 'conversation_turns'"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert record["price_decisions"] == {fresh: _DEFAULT, _UNMAPPED: _DEFAULT}
    assert set(record["specs"]) == {imported.id}
    assert state["aliases"] == {_V1: imported.id}
    assert state["v2_converted"] is True
    assert state["turn_price_decisions"][fresh] == _DEFAULT
    assert json.loads(images[0])["record"]["specs"][_V1] == _DAC2A

    before = await _snapshot(pg_engine)
    async with serving_apis(search):
        status, summary, lines = await _run(
            pg_engine, Mode.APPLY, new_key=new_key, convert=wired_convert()
        )
    assert status == 0
    assert summary["rewritten"] == 0
    assert all(line["outcome"] == "unchanged" for line in lines)
    assert await _snapshot(pg_engine) == before
    assert search.imported == [_V1]


@pytest.mark.parametrize("refusal", ["no-client", "refused-describe"])
async def test_a_transient_conversion_leaves_the_conversation_as_stored(
    pg_engine: AsyncEngine, clock: StoreClock, refusal: str
) -> None:
    pk = await _seed(pg_engine, "conv-transient")
    before = await _snapshot(pg_engine)
    imported = recorded_import(_DAC2A["definition"]["identity"])
    assert isinstance(imported, StubDataset)
    search = SearchStub(
        refuse={imported.id: problem(503, "upstream_unavailable", "retry", "later")}
    )

    async with serving_apis(search) if refusal != "no-client" else contextlib.nullcontext():
        status, summary, (line,) = await _run(
            pg_engine,
            Mode.APPLY,
            new_key=price_key_rewrite.wired_new_key(),
            convert=wired_convert(),
        )

    assert status == 3
    assert line["outcome"] == "transient"
    assert summary["left"] == {"transient": [pk]}
    assert summary["transient"] == 1
    assert await _snapshot(pg_engine) == before


async def test_an_apply_that_leaves_a_conversation_unconverted_exits_3(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """The exit status follows the database's own count, so a conversation the run took
    for converted, or never read, is reported whatever the run believes."""
    await _seed(pg_engine, "conv-left")

    status, summary, _ = await _run(pg_engine, Mode.APPLY)

    assert (status, summary["left"], summary["unconverted"]) == (3, {}, 1)


async def test_conversations_convert_side_by_side_and_take_turns_on_the_connection(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first conversations wait for each other's conversion, so a run that converts
    fewer at once never ends, and no read or write starts while another is under way."""
    bound = 6
    pks = [await _seed(pg_engine, f"conv-{n}", stamped=True) for n in range(bound + 2)]
    full = asyncio.Event()
    converting = peak = on_connection = 0

    async def convert(values: StoredValues) -> Conversion:
        nonlocal converting, peak
        converting += 1
        peak = max(peak, converting)
        if converting == bound:
            full.set()
        await full.wait()
        # A conversation past the bound would start here.
        await asyncio.sleep(0.1)
        converting -= 1
        return Conversion(ConversionOutcome.STAMPED, values)

    def alone(step: Any) -> Any:
        async def stepped(*args: Any, **kw: Any) -> Any:
            nonlocal on_connection
            assert on_connection == 0
            on_connection += 1
            try:
                await asyncio.sleep(0)
                return await step(*args, **kw)
            finally:
                on_connection -= 1

        return stepped

    for name in ("_unlocked", "rewrite_conversation"):
        monkeypatch.setattr(_PROGRAM, name, alone(getattr(_PROGRAM, name)))

    async with asyncio.timeout(30):
        status, summary, lines = await _run(pg_engine, Mode.APPLY, convert=convert, at_once=bound)

    assert (status, summary["conversations"], summary["rewritten"]) == (0, len(pks), len(pks))
    assert sorted(line["conversation"] for line in lines) == pks
    assert peak == bound


async def test_a_lost_connection_lists_every_conversation_not_visited(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first conversation loses the connection while others convert: those stop, and
    are listed in order with the ones never started."""
    bound = price_key_rewrite.CONVERSATIONS_AT_ONCE
    pks = [await _seed(pg_engine, f"conv-{n}", stamped=True) for n in range(bound + 2)]
    full = asyncio.Event()
    started = stopped = 0

    async def convert(values: StoredValues) -> Conversion:
        nonlocal started, stopped
        started += 1
        first = started == 1
        if started == bound:
            full.set()
        await full.wait()
        if not first:
            try:
                await asyncio.Event().wait()
            finally:
                stopped += 1
        return Conversion(ConversionOutcome.STAMPED, values)

    rewrite = _PROGRAM.rewrite_conversation

    async def dropped(conn: Any, *args: Any, **kw: Any) -> Any:
        async with pg_engine.connect() as other:
            await other.execute(
                text("SELECT pg_terminate_backend(:pid)"), {"pid": conn.get_server_pid()}
            )
        return await rewrite(conn, *args, **kw)

    monkeypatch.setattr(_PROGRAM, "rewrite_conversation", dropped)

    async with asyncio.timeout(30):
        status, summary, lines = await _run(pg_engine, Mode.APPLY, convert=convert)

    assert (status, summary["conversations"], stopped) == (1, 1, bound - 1)
    assert summary["left"] == {"error": pks[:1], "not_reached": pks[1:]}
    assert [line["conversation"] for line in lines] == pks[:1]


async def test_the_wired_conversions_hold_two_calls_for_each_conversation_at_once() -> None:
    """Every conversation a run converts at once describes two datasets together, more
    calls than a serving process allows itself."""
    imported = recorded_import(_DAC2A["definition"]["identity"])
    assert isinstance(imported, StubDataset)
    blocks = []
    for start_year in (2000, 2004):
        block = copy.deepcopy(_DAC2A)
        identity = block["definition"]["identity"]
        identity["requested_window"] = {
            "end_year": start_year + 2,
            "kind": "range",
            "start_year": start_year,
        }
        block["spec_id"] = block["definition"]["spec_id"] = v1_id(identity)
        blocks.append(block)
    values = StoredValues(
        turn_state={"turn_index": 1},
        turns=({"user": "Aid?", "specs": {block["spec_id"]: block for block in blocks}},),
    )
    search = SearchStub(
        imports={block["spec_id"]: imported for block in blocks}, delay_s={imported.id: 0.5}
    )
    at_once = 6
    convert = wired_convert(at_once)

    async with serving_apis(search):
        conversions = await asyncio.gather(*(convert(values) for _ in range(at_once)))

    assert {one.outcome for one in conversions} == {ConversionOutcome.CONVERTED}
    assert search.peak == 2 * at_once


async def test_the_job_reads_no_conversation_while_a_migration_runs(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """The job's snapshot read takes the migrations' advisory lock, as every other
    transaction of the job does, so no conversation is read, nor converted, until a
    running migration ends."""
    await _seed(pg_engine, "conv-migrating", stamped=True)
    converted = asyncio.Event()

    async def convert(values: StoredValues) -> Conversion:
        converted.set()
        return Conversion(ConversionOutcome.STAMPED, values)

    async with pg_engine.connect() as migration:
        await migration.execute(
            text("SELECT pg_advisory_lock(:key)"), {"key": migrate._ADVISORY_LOCK_KEY}
        )
        job = asyncio.create_task(_run(pg_engine, Mode.APPLY, convert=convert))
        await asyncio.sleep(0.5)
        assert not converted.is_set()
        await migration.execute(
            text("SELECT pg_advisory_unlock(:key)"), {"key": migrate._ADVISORY_LOCK_KEY}
        )
        await migration.commit()
    status, summary, _ = await job

    assert converted.is_set()
    assert (status, summary["rewritten"]) == (0, 1)


def test_the_command_line_refuses_without_a_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(price_key_rewrite, "wired_new_key", lambda: _new)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert price_key_rewrite.main([]) == 2


@pytest.mark.parametrize(("account", "status"), [(None, 2), ("job@example.test", 0)])
def test_the_command_line_runs_only_with_a_proof_an_import_needs(
    account: str | None, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run(*_: object, **__: object) -> int:
        return 0

    monkeypatch.setattr(price_key_rewrite, "run", run)
    monkeypatch.setattr(price_key_rewrite, "wired_new_key", lambda: _new)
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://nobody@127.0.0.1:1/none")
    monkeypatch.delenv("LIVE_REFRESH_PRINCIPAL", raising=False)
    if account:
        monkeypatch.setenv("APIS_SERVICE_ACCOUNT", account)
        monkeypatch.setenv("APIS_ID_TOKEN_AUDIENCE", "https://apis.a.run.app")

    assert price_key_rewrite.main([]) == status


def test_the_maps_are_where_the_live_writers_store_decisions() -> None:
    assert price_key_rewrite._MAPS == {
        "conversations": ((KEY_TURN_PRICE_DECISIONS,),),
        "conversation_turns": (("price_decisions",),),
        "conversation_components": (),
        "conversation_card_lineage": (),
        "turn_cursors": (
            (ORCHESTRATOR_PRICE_DECISIONS_KEY,),
            (ORCHESTRATOR_PRIOR_LEDGER_KEY, "price_decisions"),
        ),
    }
