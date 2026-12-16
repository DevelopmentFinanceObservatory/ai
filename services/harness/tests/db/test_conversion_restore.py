"""`harness.db.conversion_restore` over conversations the `/v2` conversion wrote."""

from __future__ import annotations

import io
import json
from typing import Any, Final

from harness.db import conversion_restore, plan_rewrite, price_key_rewrite
from harness.db.conversion_restore import Action, Mode
from harness.db.price_key_rewrite import wired_convert
from harness.turn.conversation.store.serialize import KEY_CONVERTED
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.data_mcp_definitions import SearchStub, serving_apis

from ..support.studio.store_clock import StoreClock
from .test_price_key_rewrite import _seed

type _Json = dict[str, Any]

# The columns a restore moves itself, by table: the counters it bumps and the clock.
_MOVED: Final = {"conversations": {"version", "updated_at"}, "turn_cursors": {"version"}}


async def _rows(engine: AsyncEngine) -> dict[str, list[_Json]]:
    """Every row of every table a conversation's data lives in."""
    async with engine.connect() as conn:
        return {
            table: sorted(
                (
                    json.loads(row)
                    for row in (
                        await conn.execute(text(f"SELECT row_to_json(t)::text FROM {table} t"))
                    ).scalars()
                ),
                key=lambda row: json.dumps(row, sort_keys=True),
            )
            for table, _ in conversion_restore.IMAGE_TABLES
        }


def _unmoved(rows: dict[str, list[_Json]]) -> dict[str, list[_Json]]:
    return {
        table: [{k: v for k, v in row.items() if k not in _MOVED.get(table, set())} for row in held]
        for table, held in rows.items()
    }


async def _texts(engine: AsyncEngine) -> dict[str, list[str]]:
    """Each stored JSON column's text, by table and column, as stored."""
    columns = {
        "conversations": ("turn_state", "composition", "canvas_writes"),
        "conversation_turns": ("record",),
        "turn_cursors": ("inputs", "state"),
        "turn_specs": ("block",),
    }
    async with engine.connect() as conn:
        return {
            f"{table}.{column}": list(
                (
                    await conn.execute(text(f"SELECT {column}::text FROM {table} ORDER BY 1"))
                ).scalars()
            )
            for table, names in columns.items()
            for column in names
        }


async def _convert(engine: AsyncEngine) -> None:
    out = io.StringIO()
    async with serving_apis(SearchStub()):
        status = await price_key_rewrite.run(
            engine,
            mode=price_key_rewrite.Mode.APPLY,
            new_key=price_key_rewrite.wired_new_key(),
            convert=wired_convert(),
            time_sql=StoreClock.SQL,
            out=out,
        )
    assert status == 0, out.getvalue()


async def _restore(
    engine: AsyncEngine, mode: Mode = Mode.APPLY, action: Action = Action.RESTORE
) -> tuple[int, _Json, list[_Json]]:
    out = io.StringIO()
    status = await conversion_restore.run(
        engine, action=action, mode=mode, time_sql=StoreClock.SQL, out=out
    )
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["event"] == f"conversion_{action.value}_start"
    return status, lines[-1], lines[1:-1]


async def _execute(engine: AsyncEngine, sql: str, **params: Any) -> Any:
    async with engine.begin() as conn:
        result = await conn.execute(text(sql), params)
        return result.scalar() if result.returns_rows else None


async def _born_on_v2(engine: AsyncEngine) -> int:
    return await _execute(
        engine,
        "INSERT INTO conversations (principal, conversation_id, turn_state) "
        "VALUES ('user-1', 'conv-new', CAST(:state AS jsonb)) RETURNING id",
        state=json.dumps({KEY_CONVERTED: True, "turn_index": 0}),
    )


async def test_a_restore_puts_the_conversation_back_byte_for_byte(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    pk = await _seed(pg_engine, "conv-restore")
    before, before_texts = await _rows(pg_engine), await _texts(pg_engine)
    await _convert(pg_engine)
    converted = await _rows(pg_engine)
    assert converted["conversations"][0]["turn_state"][KEY_CONVERTED] is True

    status, summary, (line,) = await _restore(pg_engine)

    assert status == 0
    assert line["conversation"] == pk
    assert line["outcome"] == "restored"
    assert summary["outcomes"] == {"restored": 1}
    after = await _rows(pg_engine)
    assert _unmoved(after) == _unmoved(before)
    assert await _texts(pg_engine) == before_texts
    state = after["conversations"][0]["turn_state"]
    assert KEY_CONVERTED not in state
    assert "aliases" not in state
    assert after["conversations"][0]["version"] > converted["conversations"][0]["version"]
    assert [c["version"] for c in after["turn_cursors"]] == [
        c["version"] + 1 for c in converted["turn_cursors"]
    ]


async def test_a_turn_added_after_the_conversion_is_dropped(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    pk = await _seed(pg_engine, "conv-later")
    before = await _rows(pg_engine)
    await _convert(pg_engine)
    await _execute(pg_engine, "UPDATE turn_cursors SET status = 'done' WHERE turn_index = 1")
    later = await _execute(
        pg_engine,
        "INSERT INTO turn_cursors (conversation, turn_index, node, status, inputs, state) "
        "VALUES (:pk, 2, 'orchestrate', 'done', CAST('{}' AS json), CAST('{}' AS json)) "
        "RETURNING id",
        pk=pk,
    )
    await _execute(
        pg_engine,
        "INSERT INTO turn_specs (turn, spec_id, seq, block, digest) "
        "VALUES (:turn, 'spec_x', 0, CAST('{}' AS json), 'd')",
        turn=later,
    )
    await _execute(
        pg_engine,
        "INSERT INTO conversation_turns (conversation, position, record) "
        'VALUES (:pk, 1, CAST(\'{"user": "later"}\' AS jsonb))',
        pk=pk,
    )
    await _execute(
        pg_engine,
        "INSERT INTO conversation_components (conversation, component_id, entry) "
        "VALUES (:pk, 'card-later', CAST('{}' AS jsonb))",
        pk=pk,
    )

    status, _, (line,) = await _restore(pg_engine)

    assert status == 0
    assert line["outcome"] == "restored"
    assert _unmoved(await _rows(pg_engine)) == _unmoved(before)


async def test_a_conversation_born_on_v2_is_closed_and_a_reopen_opens_it(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    pk = await _born_on_v2(pg_engine)
    (before,) = (await _rows(pg_engine))["conversations"]

    status, summary, (line,) = await _restore(pg_engine)

    assert status == 0
    assert (line["conversation"], line["outcome"]) == (pk, "closed")
    assert summary["outcomes"] == {"closed": 1}
    (closed,) = (await _rows(pg_engine))["conversations"]
    assert closed["principal"] == conversion_restore.CLOSED_PRINCIPAL_PREFIX + "user-1"
    assert closed["turn_state"] == before["turn_state"]
    assert closed["version"] == before["version"] + 1

    status, summary, (line,) = await _restore(pg_engine, action=Action.REOPEN)

    assert status == 0
    assert line["outcome"] == "reopened"
    (reopened,) = (await _rows(pg_engine))["conversations"]
    assert reopened["principal"] == "user-1"


async def test_a_reopen_leaves_a_conversation_whose_id_was_taken(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    pk = await _born_on_v2(pg_engine)
    await _restore(pg_engine)
    taken = await _execute(
        pg_engine,
        "INSERT INTO conversations (principal, conversation_id) "
        "VALUES ('user-1', 'conv-new') RETURNING id",
    )

    status, summary, (line,) = await _restore(pg_engine, action=Action.REOPEN)

    assert status == 1
    assert (line["outcome"], line["taken_by"]) == ("conflict", taken)
    assert summary["left"] == {"conflict": [pk]}


async def test_a_second_restore_changes_nothing(pg_engine: AsyncEngine, clock: StoreClock) -> None:
    await _seed(pg_engine, "conv-twice")
    await _born_on_v2(pg_engine)
    await _convert(pg_engine)
    assert (await _restore(pg_engine))[1]["outcomes"] == {"closed": 1, "restored": 1}
    once = await _rows(pg_engine)

    status, summary, lines = await _restore(pg_engine)

    assert status == 0
    assert summary["outcomes"] == {"unchanged": 2}
    assert lines == []
    assert await _rows(pg_engine) == once


async def test_a_dry_run_counts_by_outcome_and_writes_nothing(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    await _seed(pg_engine, "conv-dry")
    await _born_on_v2(pg_engine)
    await _convert(pg_engine)
    rows = await _rows(pg_engine)
    backup = await _execute(pg_engine, f"SELECT count(*) FROM {plan_rewrite.BACKUP_TABLE}")

    status, summary, lines = await _restore(pg_engine, Mode.DRY_RUN)

    assert status == 0
    assert summary["mode"] == "dry_run"
    assert summary["outcomes"] == {"closed": 1, "restored": 1}
    assert [line["applied"] for line in lines] == [False, False]
    assert await _rows(pg_engine) == rows
    assert await _execute(pg_engine, f"SELECT count(*) FROM {plan_rewrite.BACKUP_TABLE}") == backup


async def test_drop_backup_refuses_while_a_conversation_is_unstamped(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    await _seed(pg_engine, "conv-drop")
    out = io.StringIO()

    def drop(**kw: Any) -> Any:
        return plan_rewrite.run(pg_engine, mode=plan_rewrite.Mode.DROP_BACKUP, out=out, **kw)

    assert await drop() == 2
    assert await drop(rollback_window_closed=True) == 1
    assert await _execute(pg_engine, "SELECT to_regclass(:n)", n=plan_rewrite.BACKUP_TABLE)

    await _convert(pg_engine)

    assert await drop(rollback_window_closed=True) == 0
    assert await _execute(pg_engine, "SELECT to_regclass(:n)", n=plan_rewrite.BACKUP_TABLE) is None


def test_the_command_line_needs_the_rollback_window_closed_to_drop() -> None:
    assert plan_rewrite.main(["--drop-backup"]) == 2


async def test_the_image_holds_every_table_keyed_by_a_conversation_or_its_turns(
    pg_engine: AsyncEngine,
) -> None:
    """A table a migration adds with a key to `conversations`, `turn_cursors` or `runs` holds
    a conversation's data, which a restore must put back."""
    async with pg_engine.connect() as conn:
        referencing = set(
            (
                await conn.execute(
                    text(
                        "SELECT DISTINCT c.conrelid::regclass::text FROM pg_constraint c "
                        "WHERE c.contype = 'f' AND c.confrelid IN "
                        "('conversations'::regclass, 'turn_cursors'::regclass, 'runs'::regclass)"
                    )
                )
            ).scalars()
        )
    assert referencing | {"conversations"} == {
        table for table, _ in conversion_restore.IMAGE_TABLES
    }


def test_the_stamp_is_the_key_the_store_writes() -> None:
    assert plan_rewrite.CONVERSION_STAMP == KEY_CONVERTED
