"""No database error holds a stored value once it leaves the database layer."""

from __future__ import annotations

import json
import logging
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import asyncpg
import pytest
from harness.db.engine import _engine
from harness.db.errors import driver_connection, own_refusal
from harness.db.migrate import apply_pending
from harness.turn import loop
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

MARKER = "why did the clinic close"
_REPEATED = f"INSERT INTO kept VALUES (2, '{MARKER}')"
type Fail = Callable[[AsyncEngine], Awaitable[Any]]


@pytest.fixture
async def engine(pg_empty_engine: AsyncEngine) -> AsyncIterator[AsyncEngine]:
    """An engine as `harness.db.engine` builds each, on a table that holds `MARKER`."""
    async with pg_empty_engine.begin() as conn:
        schema = (await conn.execute(text("SELECT current_schema()"))).scalar()
        await conn.execute(text("CREATE TABLE kept (id int PRIMARY KEY, note text)"))
        await conn.execute(
            text("ALTER TABLE kept ADD CONSTRAINT one_note UNIQUE (note) DEFERRABLE")
        )
        await conn.execute(text(f"INSERT INTO kept VALUES (1, '{MARKER}')"))
    url = pg_empty_engine.url.render_as_string(hide_password=False)
    service = _engine(url, connect_args={"server_settings": {"search_path": schema}})
    yield service
    await service.dispose()


async def _run(engine: AsyncEngine, sql: Any, values: Any = None) -> None:
    async with engine.connect() as conn:
        await conn.execute(text(sql) if isinstance(sql, str) else sql, values)


async def _execute(engine: AsyncEngine) -> None:
    await _run(engine, _REPEATED)


async def _execute_many(engine: AsyncEngine) -> None:
    rows = [{"id": 3, "note": MARKER}, {"id": 4, "note": MARKER}]
    await _run(engine, "INSERT INTO kept VALUES (:id, :note)", rows)


async def _commit(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        await conn.execute(text("SET CONSTRAINTS ALL DEFERRED"))
        await conn.execute(text(_REPEATED))
        await conn.commit()


async def _fetch(engine: AsyncEngine) -> None:
    rows = f"SELECT CASE WHEN g = 9000 THEN '{MARKER}' ELSE '1' END::int FROM "
    async with engine.connect() as conn:
        async for _ in await conn.stream(text(rows + "generate_series(1, 9000) g")):
            pass


async def _refused_argument(engine: AsyncEngine) -> None:
    await _run(engine, "SELECT * FROM kept WHERE id = :id", {"id": MARKER})


async def _unbindable(engine: AsyncEngine) -> None:
    value = bindparam("value", {MARKER: object()}, JSONB)
    await _run(engine, text("SELECT :value").bindparams(value))


async def _driver(engine: AsyncEngine) -> None:
    async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
        await conn.execute(_REPEATED)


async def _driver_argument(engine: AsyncEngine) -> None:
    async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
        await conn.execute("SELECT * FROM kept WHERE id = $1", MARKER)


async def _driver_as_a_cause(engine: AsyncEngine) -> None:
    async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
        try:
            await conn.execute(_REPEATED)
        except asyncpg.PostgresError as exc:
            exc.add_note(MARKER)
            raise RuntimeError("the write failed") from exc


_REPEAT = ("SQLSTATE 23505", "table kept", "constraint one_note")


@pytest.mark.parametrize(
    ("fail", "stated"),
    [
        (_execute, _REPEAT),
        (_execute_many, _REPEAT),
        (_commit, _REPEAT),
        (_fetch, ("SQLSTATE 22P02",)),
        (_refused_argument, ("DataError",)),
        (_unbindable, ("StatementError",)),
        (_driver, _REPEAT),
        (_driver_argument, ("DataError",)),
        (_driver_as_a_cause, (*_REPEAT, "the write failed")),
    ],
)
async def test_a_database_error_keeps_its_names_and_loses_its_text(
    engine: AsyncEngine, fail: Fail, stated: tuple[str, ...]
) -> None:
    with pytest.raises(Exception) as raised:
        await fail(engine)

    printed = "".join(traceback.format_exception(raised.value))
    for name in stated:
        assert name in printed
    assert MARKER not in printed
    one: BaseException | None = raised.value
    while one is not None:
        assert MARKER not in f"{one} {one!r} {one.args} {vars(one)}"
        one = one.__cause__ or one.__context__


async def test_a_log_line_an_exported_span_and_a_stored_turn_error_hold_no_row(
    engine: AsyncEngine, caplog: pytest.LogCaptureFixture
) -> None:
    exported = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exported))

    with (
        pytest.raises(DBAPIError) as raised,
        provider.get_tracer("test").start_as_current_span("write"),
    ):
        await _execute(engine)
    logging.getLogger("harness").error("failed: %r", raised.value, exc_info=raised.value)

    stored = json.dumps(loop.failure("planner", raised.value))
    for shown in (caplog.text, exported.get_finished_spans()[0].to_json(), stored):
        assert "SQLSTATE 23505" in shown
        assert MARKER not in shown


async def test_a_failed_migration_leaves_no_stored_value(
    pg_empty_engine: AsyncEngine, tmp_path: Path
) -> None:
    (tmp_path / "0001_kept.sql").write_text(
        "CREATE TABLE kept (note text);"
        f"INSERT INTO kept VALUES ('{MARKER}');"
        "ALTER TABLE kept ADD CONSTRAINT short CHECK (length(note) < 3) NOT VALID;"
        "UPDATE kept SET note = note || '!';"
    )
    with pytest.raises(asyncpg.CheckViolationError) as raised:
        await apply_pending(pg_empty_engine, directory=tmp_path)

    shown = "".join(traceback.format_exception(raised.value))
    assert "constraint short" in shown
    assert MARKER not in shown


async def test_a_refusal_of_our_own_sql_keeps_its_text_and_names_no_session(
    engine: AsyncEngine,
) -> None:
    def refusal(sqlstate: str, message: str) -> str:
        return f"DO $$ BEGIN RAISE '{message}' USING ERRCODE = '{sqlstate}'; END $$"

    async with engine.connect() as sa_conn, driver_connection(sa_conn) as conn:
        for sqlstate, message, kept in (
            ("DFA04", "a table is missing", "a table is missing"),
            ("DFA02", f"12 ledger sessions: {MARKER}", "12 ledger session(s)"),
        ):
            with pytest.raises(asyncpg.PostgresError) as raised:
                await conn.execute(refusal(sqlstate, message))
            stated = own_refusal(raised.value)
            assert stated is not None
            assert stated[0] == sqlstate
            assert stated[1].startswith(kept)
            assert MARKER not in stated[1]
