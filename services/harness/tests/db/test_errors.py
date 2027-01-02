"""No log line, span or stored record holds a stored value or an access token after the
database refuses a write or a dial."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import traceback
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import aiohttp
import asyncpg
import pytest
from aiohttp import web
from google.auth.credentials import Credentials
from google.cloud.sql.connector import create_async_connector
from harness.db import engine as engine_module
from harness.db.engine import DatabaseHandle, build_database
from harness.db.migrate import apply_pending
from harness.pipeline.surface.tool_surface import transient
from harness.settings import Settings
from harness.turn import loop
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

_MARKER = "why did the clinic close"
_TOKEN = "ya29.the-runtime-identitys-token"
_AIOHTTP_REPR = aiohttp.ClientResponseError.__repr__


@pytest.fixture
async def service_database(pg_engine: AsyncEngine) -> AsyncIterator[tuple[AsyncEngine, str]]:
    """The engine the service builds, and the schema that holds its tables."""
    async with pg_engine.connect() as conn:
        schema = (await conn.execute(text("SELECT current_schema()"))).scalar_one()
    url = pg_engine.url.render_as_string(hide_password=False)
    database = build_database(settings=Settings(database_url=url))
    assert database is not None
    yield database.engine, schema
    await database.aclose()


_REFUSED = {
    # PostgreSQL quotes the row, and asyncpg the argument it cannot encode.
    "row": (-1, json.dumps({"user": _MARKER}), "constraint conversation_turns_position_check"),
    "argument": (_MARKER, "{}", "DataError"),
}


@pytest.mark.parametrize("refused", _REFUSED)
async def test_a_refused_write_leaves_no_stored_value(
    service_database: tuple[AsyncEngine, str], caplog: pytest.LogCaptureFixture, refused: str
) -> None:
    engine, schema = service_database
    position, record, named = _REFUSED[refused]
    exported = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exported))

    with (
        pytest.raises(DBAPIError) as raised,
        provider.get_tracer("test").start_as_current_span("write"),
    ):
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    f"INSERT INTO {schema}.conversation_turns (conversation, position, record) "
                    "VALUES (1, :position, CAST(:record AS json))"
                ),
                {"position": position, "record": record},
            )
    logging.getLogger("harness").error("failed: %r", raised.value, exc_info=raised.value)

    left = {
        "log": caplog.text,
        "span": exported.get_finished_spans()[0].to_json(),
        "stored turn error": json.dumps(loop.failure("planner", raised.value)),
    }
    assert [where for where, text_ in left.items() if _MARKER in text_] == []
    assert all(named in left[where] for where in ("log", "span"))


async def test_a_failed_migration_leaves_no_stored_value(
    pg_empty_engine: AsyncEngine, tmp_path: Any
) -> None:
    (tmp_path / "0001_kept.sql").write_text(
        "CREATE TABLE kept (note text);"
        f"INSERT INTO kept VALUES ('{_MARKER}');"
        "ALTER TABLE kept ADD CONSTRAINT short CHECK (length(note) < 3) NOT VALID;"
        "UPDATE kept SET note = note || '!';"
    )
    with pytest.raises(asyncpg.CheckViolationError) as raised:
        await apply_pending(pg_empty_engine, directory=tmp_path)

    shown = "".join(traceback.format_exception(raised.value))
    assert "constraint short" in shown
    assert _MARKER not in shown


class _Identity(Credentials):
    """Credentials whose access token is `_TOKEN`."""

    def refresh(self, request: Any) -> None:
        self.token = _TOKEN
        self.expiry = datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=1)


@pytest.fixture
def certificate_refused() -> asyncio.Event:
    """Set once `connector_database`'s Admin API has refused a certificate."""
    return asyncio.Event()


@pytest.fixture
async def connector_database(
    certificate_refused: asyncio.Event, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[DatabaseHandle]:
    """A database dialled by the connector itself, on a Cloud SQL Admin API that refuses
    a certificate, and the instance's address 0.3 s after it, both with 403."""

    async def refuse(request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == f"Bearer {_TOKEN}"
        if request.path.endswith("connectSettings"):
            await certificate_refused.wait()
            await asyncio.sleep(0.3)
        else:
            certificate_refused.set()
        return web.json_response({"error": {"message": "not authorised"}}, status=403)

    # Restores aiohttp's own after the test, which the connector's creation replaces.
    monkeypatch.setattr(aiohttp.ClientResponseError, "__repr__", _AIOHTTP_REPR)
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", refuse)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    monkeypatch.setattr(
        engine_module,
        "create_async_connector",
        partial(
            create_async_connector,
            credentials=_Identity(),
            sqladmin_api_endpoint=f"http://127.0.0.1:{runner.addresses[0][1]}",
        ),
    )
    database = build_database(
        settings=Settings(
            session_store_instance_connection_name="my-project:my-region:my-instance",
            session_store_database="sessions",
            session_store_runtime_db_user="ai-run",
        )
    )
    assert database is not None
    yield database
    await database.aclose()
    await runner.cleanup()


async def _dial(database: DatabaseHandle) -> None:
    async with database.engine.connect():
        pass


async def test_a_refused_dial_logs_no_access_token(
    connector_database: DatabaseHandle, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(aiohttp.ClientResponseError) as raised:
        await _dial(connector_database)
    error = raised.value
    unreadable: Any = SimpleNamespace(settled_turn=AsyncMock(side_effect=TimeoutError))
    await loop._read_back(
        unreadable,
        cast(Any, SimpleNamespace(id=1)),
        key=cast(Any, "turn"),
        what="the close",
        error=error,
        holds=lambda _stored: False,
    )

    assert transient(error) is False
    assert "raised ClientResponseError(403, message='not authorised'" in caplog.text
    assert "/instances/my-instance" in repr(error)
    for shown in (caplog.text, "".join(traceback.format_exception(error))):
        assert _TOKEN not in shown


async def test_a_dial_cancelled_while_it_is_refused_logs_no_access_token(
    connector_database: DatabaseHandle,
    certificate_refused: asyncio.Event,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The connector leaves its certificate request unread, and asyncio logs its error."""
    dial = asyncio.create_task(_dial(connector_database))
    await certificate_refused.wait()
    await asyncio.sleep(0.1)  # The refusal arrives, with the address still pending.
    dial.cancel()
    await asyncio.wait([dial])  # Its error is not raised here, whose traceback keeps the task.
    assert dial.cancelled()
    del dial
    gc.collect()

    assert "Task exception was never retrieved" in caplog.text
    assert "ClientResponseError(403" in caplog.text
    assert _TOKEN not in caplog.text
