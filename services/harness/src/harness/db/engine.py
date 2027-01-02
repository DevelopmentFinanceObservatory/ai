"""Builds the async SQLAlchemy engine `harness.settings.Settings` selects: none, a plain URL, or the
Cloud SQL Python Connector.

The connector uses `refresh_strategy="lazy"`, so a Cloud Run freeze and thaw does not hand out a
stale token, and `IPTypes.PSC`, the only path to the platform Postgres instance.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import pydantic
from google.cloud.sql.connector import IPTypes, create_async_connector
from sqlalchemy import event
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from harness.db.errors import withhold_on_error
from harness.settings import Settings

logger = logging.getLogger(__name__)

# The connector also supports pg8000 and psycopg, but only asyncpg gives SQLAlchemy an async engine.
_CONNECTOR_DRIVER = "asyncpg"

# asyncpg's `command_timeout` on every connection of the runtime engine, COMMIT included. Without it
# a COMMIT that runs to the end under cancellation would wait on a stalled connection until TCP
# gives up. A call that passes `timeout` replaces it, as migrations do.
COMMAND_TIMEOUT_S = 90.0

# The pool of `DatabaseHandle.lineage_engine`. `pool_timeout` is inside its callers' 2 s budgets
# (`LINEAGE_READ_BUDGET_S` and `_FRAME_LINEAGE_READ_BUDGET_S`), so a caller that finds the pool busy
# goes on without the read.
_LINEAGE_POOL: dict[str, Any] = {"pool_size": 3, "max_overflow": 0, "pool_timeout": 1.5}

# Ends a read its caller abandoned on a stalled statement, so the connection goes back to the pool.
_LINEAGE_COMMAND_TIMEOUT_S = 3.0

# The database's clock in epoch seconds, so instances whose clocks disagree agree on when a lease
# lapses. `now()` is the transaction's start time.
DATABASE_NOW = "CAST(extract(epoch FROM now()) AS double precision)"


@dataclass
class DatabaseHandle:
    """The engines plus their async teardown. Call `aclose` from the lifespan's shutdown phase.

    `lineage_engine` is a separate small pool for the best-effort lineage reads, so they never take
    a connection the lease renewals, cursor writes and card writes need.
    """

    engine: AsyncEngine
    lineage_engine: AsyncEngine
    aclose: Callable[[], Awaitable[None]]


@dataclass
class _ConnectorSource:
    """One Cloud SQL Python Connector, built on the first connection.

    `create_async_connector` needs a running event loop, and `build_database` runs before uvicorn
    starts one. The lock makes two connections racing to be first build one connector.
    """

    instance_connection_name: str
    database: str
    runtime_db_user: str
    connect_timeout_s: float
    command_timeout_s: float
    _connector: Any = field(default=None, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def connect(self, **driver_kwargs: Any) -> Any:
        if self._connector is None:
            async with self._lock:
                if self._connector is None:
                    # aiohttp's `repr` prints the request's headers, with the runtime identity's
                    # access token. It is replaced on the class, process-wide, because a dial
                    # cancelled part-way leaves such an error in a task of the connector's, which
                    # only asyncio sees and logs by its `repr`.
                    aiohttp.ClientResponseError.__repr__ = _repr_without_request
                    self._connector = await create_async_connector(
                        refresh_strategy="lazy",
                        ip_type=IPTypes.PSC,
                        timeout=int(self.connect_timeout_s),
                    )
        return await self._connector.connect_async(
            self.instance_connection_name,
            _CONNECTOR_DRIVER,
            user=self.runtime_db_user,
            db=self.database,
            enable_iam_auth=True,
            **{"command_timeout": self.command_timeout_s, **driver_kwargs},
        )

    async def aclose(self) -> None:
        if self._connector is not None:
            await self._connector.close_async()


def _repr_without_request(self: aiohttp.ClientResponseError) -> str:
    """An error built with no request has no URL."""
    url = str(getattr(self.request_info, "real_url", ""))
    return f"{type(self).__name__}({self.status}, message={self.message!r}, url={url!r})"


def database_url(text: str) -> URL:
    """Parse a `DATABASE_URL`. Raises `ValueError` with fixed text, since SQLAlchemy's error can
    quote part of the password.
    """
    try:
        return make_url(text)
    except (ValueError, ArgumentError):
        pass
    # Raised outside the handler, so SQLAlchemy's error is not chained to it.
    raise ValueError(
        "DATABASE_URL cannot be parsed. Percent-encode any reserved character in its password"
    )


def build_database(*, settings: Settings) -> DatabaseHandle | None:
    if settings.session_store_instance_connection_name is not None:
        return _build_connector_backed_database(settings=settings)
    if settings.database_url is not None:
        logger.info("Using the database at DATABASE_URL")
        url = database_url(settings.database_url)
        engine = _engine(url, connect_args=_command_timeout(url, COMMAND_TIMEOUT_S))
        lineage_engine = build_lineage_engine(url)

        async def aclose_url() -> None:
            await engine.dispose()
            await lineage_engine.dispose()

        return DatabaseHandle(engine=engine, lineage_engine=lineage_engine, aclose=aclose_url)
    return None


def run_job(name: str, work: Callable[[AsyncEngine], Awaitable[int]]) -> int:
    """Run a command-line job's `work` on the configured database and return its exit status, or 2
    when the settings are invalid or name no database.
    """
    try:
        settings = Settings()
    except pydantic.ValidationError as exc:
        # An error's input can have a secret, such as the password in `DATABASE_URL`.
        errors = "\n".join(
            f"  {'.'.join(map(str, error['loc'])) or 'settings'}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        print(f"{name}: the database settings are invalid:\n{errors}", file=sys.stderr)
        return 2
    database = build_database(settings=settings)
    if database is None:
        print(f"{name}: set DATABASE_URL or the SESSION_STORE_* variables", file=sys.stderr)
        return 2

    async def go() -> int:
        try:
            return await work(database.engine)
        finally:
            await database.aclose()

    return asyncio.run(go())


def _engine(url: str | URL, **options: Any) -> AsyncEngine:
    """An engine whose errors quote no stored value. `hide_parameters` keeps bound values, such as a
    turn's transcript, out of SQLAlchemy's log too.
    """
    engine = create_async_engine(url, pool_pre_ping=True, hide_parameters=True, **options)
    event.listen(engine.sync_engine, "handle_error", withhold_on_error)
    return engine


def build_lineage_engine(
    url: str | URL, *, async_creator: Callable[[], Awaitable[Any]] | None = None
) -> AsyncEngine:
    """The engine of `DatabaseHandle.lineage_engine`. An `async_creator` must set the statement
    bound itself.
    """
    if async_creator is not None:
        return _engine(
            url,
            async_creator=async_creator,
            **_LINEAGE_POOL,
        )
    return _engine(
        url,
        connect_args=_command_timeout(url, _LINEAGE_COMMAND_TIMEOUT_S),
        **_LINEAGE_POOL,
    )


def _command_timeout(url: str | URL, seconds: float) -> dict[str, float]:
    """The `connect_args` that bound each statement on `url`. Only asyncpg takes `command_timeout`,
    so a URL on another driver connects without it.
    """
    asyncpg = make_url(url).get_driver_name() == _CONNECTOR_DRIVER
    return {"command_timeout": seconds} if asyncpg else {}


def _build_connector_backed_database(*, settings: Settings) -> DatabaseHandle:
    connection_name = settings.session_store_instance_connection_name
    database = settings.session_store_database
    runtime_db_user = settings.session_store_runtime_db_user
    if connection_name is None or database is None or runtime_db_user is None:
        raise ValueError(
            "session_store_instance_connection_name requires session_store_database "
            "and session_store_runtime_db_user; Settings validation should already "
            "have refused this combination."
        )

    source = _ConnectorSource(
        instance_connection_name=connection_name,
        database=database,
        runtime_db_user=runtime_db_user,
        connect_timeout_s=settings.session_store_connect_timeout_s,
        command_timeout_s=COMMAND_TIMEOUT_S,
    )
    # The URL gives only the dialect and driver. SQLAlchemy ignores its parameters when
    # `async_creator` is set.
    engine = _engine(
        "postgresql+asyncpg://",
        async_creator=source.connect,
        pool_size=settings.session_store_pool_size,
        max_overflow=settings.session_store_max_overflow,
    )
    lineage_engine = build_lineage_engine(
        "postgresql+asyncpg://",
        async_creator=lambda: source.connect(command_timeout=_LINEAGE_COMMAND_TIMEOUT_S),
    )

    async def aclose() -> None:
        await engine.dispose()
        await lineage_engine.dispose()
        await source.aclose()

    logger.info("Using the database over the Cloud SQL Connector")
    return DatabaseHandle(engine=engine, lineage_engine=lineage_engine, aclose=aclose)
