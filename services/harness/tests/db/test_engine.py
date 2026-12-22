"""`harness.db.engine.build_database`: the engines it builds, their pools,
and asyncpg's `command_timeout` (`COMMAND_TIMEOUT_S`) on every runtime
connection, on the `DATABASE_URL` engine and on the Cloud SQL Connector's."""

from __future__ import annotations

import asyncio
import gc
import traceback
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web
from google.auth.credentials import Credentials
from google.cloud.sql.connector import IPTypes, create_async_connector
from harness.db import engine as engine_module
from harness.db.engine import DatabaseHandle, build_database
from harness.pipeline.surface.tool_surface import transient
from harness.settings import Settings
from harness.turn import loop
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

_TOKEN = "ya29.the-runtime-identitys-token"
_AIOHTTP_REPR = aiohttp.ClientResponseError.__repr__


class _FakeConnector:
    """Captures every argument `_ConnectorSource` passes it, instead of
    dialling a real Cloud SQL instance."""

    def __init__(self) -> None:
        self.connect_calls: list[dict[str, Any]] = []
        self.closed = False

    async def connect_async(self, instance_connection_string: str, driver: str, **kwargs: Any):
        self.connect_calls.append(
            {"instance_connection_string": instance_connection_string, "driver": driver, **kwargs}
        )
        raise RuntimeError("test double: never dials a real Cloud SQL instance")

    async def close_async(self) -> None:
        self.closed = True


@pytest.fixture
def fake_connector(monkeypatch) -> _FakeConnector:
    connector = _FakeConnector()
    captured_kwargs: dict[str, Any] = {}

    async def fake_create_async_connector(**kwargs: Any) -> _FakeConnector:
        captured_kwargs.update(kwargs)
        return connector

    monkeypatch.setattr(engine_module, "create_async_connector", fake_create_async_connector)
    connector.create_async_connector_kwargs = captured_kwargs  # type: ignore[attr-defined]
    return connector


async def test_connector_backend_passes_iam_auth_and_psc_settings_through(
    fake_connector,
) -> None:
    """The connector path builds one connector with `refresh_strategy="lazy"`
    and `ip_type=IPTypes.PSC`, then dials with the asyncpg driver and the
    settings-provided user/database, authenticating as the runtime service
    account over IAM rather than a password, and bounds each statement with
    `COMMAND_TIMEOUT_S`."""
    settings = Settings(
        session_store_instance_connection_name="my-project:my-region:my-instance",
        session_store_database="sessions",
        session_store_runtime_db_user="ai-run",
        session_store_connect_timeout_s=12.0,
    )
    database = build_database(settings=settings)
    assert database is not None

    with pytest.raises(RuntimeError, match="never dials a real Cloud SQL instance"):
        async with database.engine.connect():
            pass

    assert fake_connector.create_async_connector_kwargs == {  # type: ignore[attr-defined]
        "refresh_strategy": "lazy",
        "ip_type": IPTypes.PSC,
        "timeout": 12,
    }
    assert fake_connector.connect_calls == [
        {
            "instance_connection_string": "my-project:my-region:my-instance",
            "driver": "asyncpg",
            "user": "ai-run",
            "db": "sessions",
            "enable_iam_auth": True,
            "command_timeout": engine_module.COMMAND_TIMEOUT_S,
        }
    ]

    await database.aclose()


async def test_connector_backend_aclose_disposes_engine_and_closes_connector(
    fake_connector,
) -> None:
    settings = Settings(
        session_store_instance_connection_name="my-project:my-region:my-instance",
        session_store_database="sessions",
        session_store_runtime_db_user="ai-run",
    )
    database = build_database(settings=settings)
    assert database is not None

    with pytest.raises(RuntimeError, match="never dials a real Cloud SQL instance"):
        async with database.engine.connect():
            pass

    await database.aclose()

    assert fake_connector.closed is True


async def test_connector_backend_builds_the_connector_only_once_across_pooled_connections(
    fake_connector,
) -> None:
    """Two connections through the pool share one connector -- built lazily
    on the first, not rebuilt on the second."""
    settings = Settings(
        session_store_instance_connection_name="my-project:my-region:my-instance",
        session_store_database="sessions",
        session_store_runtime_db_user="ai-run",
        session_store_pool_size=1,
    )
    database = build_database(settings=settings)
    assert database is not None

    for _ in range(2):
        with pytest.raises(RuntimeError, match="never dials a real Cloud SQL instance"):
            async with database.engine.connect():
                pass

    assert len(fake_connector.connect_calls) == 2

    await database.aclose()


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param(
            Settings(database_url="postgresql+asyncpg://u@localhost/db"), id="database-url"
        ),
        pytest.param(
            Settings(
                session_store_instance_connection_name="my-project:my-region:my-instance",
                session_store_database="sessions",
                session_store_runtime_db_user="ai-run",
                session_store_pool_size=4,
                session_store_max_overflow=2,
            ),
            id="connector",
        ),
    ],
)
async def test_lineage_reads_get_a_pool_of_their_own(settings: Settings, fake_connector) -> None:
    """The lineage engine shares no pool with the session store's engine, and
    holds three connections with no overflow, so four instances hold at
    most 4 x (2 + 3) = 20 connections."""
    database = build_database(settings=settings)
    assert database is not None

    assert database.lineage_engine is not database.engine
    assert database.lineage_engine.pool is not database.engine.pool
    # `size` and `_max_overflow` are on the `AsyncAdaptedQueuePool` the
    # engine builds, not on the `Pool` it is typed as.
    assert database.lineage_engine.pool.size() == 3  # type: ignore[attr-defined]
    assert database.lineage_engine.pool._max_overflow == 0  # type: ignore[attr-defined]
    assert database.lineage_engine.pool.timeout() == 1.5  # type: ignore[attr-defined]
    assert database.engine.sync_engine.hide_parameters
    assert database.lineage_engine.sync_engine.hide_parameters

    await database.aclose()


async def test_the_connector_backed_lineage_engine_bounds_each_statement(fake_connector) -> None:
    """Its connections are dialled with asyncpg's `command_timeout`, so a
    stalled lineage read cannot hold a pool connection."""
    settings = Settings(
        session_store_instance_connection_name="my-project:my-region:my-instance",
        session_store_database="sessions",
        session_store_runtime_db_user="ai-run",
    )
    database = build_database(settings=settings)
    assert database is not None

    with pytest.raises(RuntimeError, match="never dials a real Cloud SQL instance"):
        async with database.lineage_engine.connect():
            pass

    assert fake_connector.connect_calls[-1]["command_timeout"] == 3.0
    await database.aclose()


async def test_a_failed_statement_leaves_its_bound_values_out_of_the_error(
    pg_database_url: str,
) -> None:
    """The error of a failed write, as the turn loop logs it, carries no bound
    value, so a turn's transcript stays out of the logs."""
    planted = "PLANTED-TRANSCRIPT-TEXT"
    database = build_database(settings=Settings(database_url=pg_database_url))
    assert database is not None

    with pytest.raises(DBAPIError) as raised:
        async with database.engine.begin() as connection:
            await connection.execute(
                text("insert into no_such_table (body) values (:body)"), {"body": planted}
            )

    assert planted not in repr(raised.value)
    assert planted not in str(raised.value)

    await database.aclose()


async def test_a_statement_that_outlasts_the_command_timeout_raises(
    pg_database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A statement still running past `COMMAND_TIMEOUT_S` raises
    `TimeoutError` on the `DATABASE_URL` engine, and one that ends in time
    returns. The bound is shrunk so the test waits under a second."""
    monkeypatch.setattr(engine_module, "COMMAND_TIMEOUT_S", 0.2)
    database = build_database(settings=Settings(database_url=pg_database_url))
    assert database is not None
    try:
        async with database.engine.connect() as conn:
            assert (await conn.execute(text("SELECT 1"))).scalar_one() == 1
        with pytest.raises(TimeoutError):
            async with database.engine.connect() as conn:
                await conn.execute(text("SELECT pg_sleep(2)"))
    finally:
        await database.aclose()


@pytest.mark.parametrize(
    ("url", "connect_args"),
    [
        ("postgresql+asyncpg://u@db/ai", {"command_timeout": engine_module.COMMAND_TIMEOUT_S}),
        ("postgresql+psycopg://u@db/ai", {}),
    ],
    ids=["asyncpg", "psycopg"],
)
def test_only_an_asyncpg_url_gets_the_command_timeout(
    monkeypatch: pytest.MonkeyPatch, url: str, connect_args: dict[str, Any]
) -> None:
    """`command_timeout` is asyncpg's own argument, so a `DATABASE_URL` on
    another driver connects without it, on the runtime engine and on the
    lineage engine alike."""
    built: list[dict[str, Any]] = []

    def engine(url: str, **kwargs: Any) -> Any:
        built.append(kwargs)
        return SimpleNamespace(dispose=None)

    monkeypatch.setattr(engine_module, "_engine", engine)
    engine_module.build_database(settings=Settings(database_url=url))

    lineage = dict.fromkeys(connect_args, engine_module._LINEAGE_COMMAND_TIMEOUT_S)
    assert [kwargs["connect_args"] for kwargs in built] == [connect_args, lineage]


@pytest.mark.parametrize(
    "malformed", ["postgresql+asyncpg://role:p@ss:w0rd@host/db", "w0rd without a scheme"]
)
def test_a_malformed_url_is_refused_without_its_text(malformed: str) -> None:
    with pytest.raises(ValueError, match="DATABASE_URL cannot be parsed") as raised:
        build_database(settings=Settings(database_url=malformed))

    assert "w0rd" not in "".join(traceback.format_exception(raised.value))
    assert raised.value.__context__ is None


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
