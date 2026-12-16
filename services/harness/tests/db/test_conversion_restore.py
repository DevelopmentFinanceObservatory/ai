"""`harness.db.conversion_restore`: a converted conversation goes back to its
before-images, a conversation born on `/v2` or written since its conversion is left
as it is, and a restored conversation loads and converts again once `/v2` returns."""

from __future__ import annotations

import io
import json
from typing import Any

from harness.db import conversion_restore
from harness.db.conversion_restore import Mode
from harness.db.price_key_rewrite import Conversion, ConversionOutcome, StoredValues
from harness.db.price_key_rewrite import Mode as RewriteMode
from harness.turn.conversation.store.store import StudioStore
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.data_mcp_definitions import SearchStub, serving_apis

from ..support.studio.store_clock import StoreClock
from .test_price_key_rewrite import _V1, _new, _run, _seed

type _Json = dict[str, Any]

_LINEAGE = "card_1"


async def _restore(engine: AsyncEngine, mode: Mode = Mode.APPLY) -> tuple[int, list[_Json]]:
    out = io.StringIO()
    status = await conversion_restore.run(engine, mode=mode, time_sql=StoreClock.SQL, out=out)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["event"] == "conversion_restore_start"
    return status, lines[1:-1]


async def _rows(engine: AsyncEngine) -> dict[str, list[Any]]:
    """Every row a conversion or a restore writes, less the versions they bump."""
    async with engine.connect() as conn:
        return {
            table: [tuple(row) for row in await conn.execute(text(query))]
            for table, query in (
                ("conversations", "SELECT id, turn_state::text FROM conversations ORDER BY 1"),
                (
                    "conversation_turns",
                    "SELECT position, record::text FROM conversation_turns ORDER BY 1",
                ),
                ("turn_cursors", "SELECT id, state::text FROM turn_cursors ORDER BY 1"),
                (
                    "conversation_card_lineage",
                    "SELECT component_id, spec_id, members::text "
                    "FROM conversation_card_lineage ORDER BY 1",
                ),
            )
        }


async def _with_lineage(engine: AsyncEngine, pk: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO conversation_card_lineage (conversation, component_id, spec_id, "
                "content_version, requested_spec_id, requested_content_version, members) "
                "VALUES (:pk, :card, :spec, 'cv_1', :spec, 'cv_1', CAST('[]' AS json))"
            ),
            {"pk": pk, "card": _LINEAGE, "spec": _V1},
        )


async def _adds_a_turn_and_drops_the_lineage(values: StoredValues) -> Conversion:
    """A conversion that closes the open turn `abandoned`, adding its record, and
    deletes the card lineage, as a conversion of a refused dataset does."""
    return Conversion(
        ConversionOutcome.CONVERTED,
        StoredValues(
            turn_state={**values.turn_state, "v2_converted": True},
            turns=(*values.turns, {"user": "And now?", "error": "abandoned"}),
            components=values.components,
            open_turn=values.open_turn,
            lineages={},
        ),
    )


async def test_a_restore_puts_every_row_back_and_a_rerun_changes_nothing(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    pk = await _seed(pg_engine, "conv-restore")
    await _with_lineage(pg_engine, pk)
    before = await _rows(pg_engine)
    status, _, _ = await _run(
        pg_engine, RewriteMode.APPLY, new_key=_new, convert=_adds_a_turn_and_drops_the_lineage
    )
    assert status == 0
    converted = await _rows(pg_engine)
    assert len(converted["conversation_turns"]) == 2
    assert converted["conversation_card_lineage"] == []

    status, (line,) = await _restore(pg_engine, Mode.DRY_RUN)
    assert (status, line["outcome"]) == (0, "would_restore")
    assert await _rows(pg_engine) == converted

    status, (line,) = await _restore(pg_engine)

    assert (status, line["outcome"]) == (0, "restored")
    assert await _rows(pg_engine) == before
    status, lines = await _restore(pg_engine)
    assert (status, lines) == (0, [])
    assert await _rows(pg_engine) == before


async def test_a_converted_conversation_restored_loads_and_converts_again(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    """Convert on load, restore, and load again: the restored rows are the version 1
    rows, unstamped, and the next load of a `/v2` release converts them again."""
    await _seed(pg_engine, "conv-reload")
    before = await _rows(pg_engine)
    store = StudioStore(pg_engine, **clock.store_kwargs)
    async with serving_apis(SearchStub()):
        first = await store.load("user-1", "conv-reload")
    assert first is not None
    (new_id,) = first.aliases.values()

    status, (line,) = await _restore(pg_engine)

    assert (status, line["outcome"]) == (0, "restored")
    assert await _rows(pg_engine) == before
    async with serving_apis(SearchStub()):
        again = await StudioStore(pg_engine, **clock.store_kwargs).load("user-1", "conv-reload")
    assert again is not None
    assert again.aliases == {_V1: new_id}
    assert set(again.turns[0]["specs"]) == {new_id}


async def test_a_conversation_born_on_v2_or_written_since_its_conversion_is_left(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    born = await _seed(pg_engine, "conv-born")
    written = await _seed(pg_engine, "conv-written")
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE conversations SET turn_state = turn_state || '{\"v2_converted\": true}' "
                "WHERE id = :pk"
            ),
            {"pk": born},
        )
    status, _, _ = await _run(
        pg_engine,
        RewriteMode.APPLY,
        new_key=_new,
        convert=_adds_a_turn_and_drops_the_lineage,
        conversations=[written],
    )
    assert status == 0
    async with pg_engine.begin() as conn:
        await conn.execute(
            text("UPDATE conversations SET version = version + 1 WHERE id = :pk"), {"pk": written}
        )
    held = await _rows(pg_engine)

    status, lines = await _restore(pg_engine)

    assert status == 0
    assert {line["conversation"]: line["outcome"] for line in lines} == {
        born: "v2_born",
        written: "written_since",
    }
    assert await _rows(pg_engine) == held
