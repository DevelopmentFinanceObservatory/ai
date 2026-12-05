"""The pytest plugin giving a test its own Postgres schema, and the helpers
behind the harness's database fixtures.

The server is the one `HARNESS_TEST_DATABASE_URL` names (an asyncpg SQLAlchemy URL;
`just pg-up` starts one). Without the variable a test using these fixtures fails,
so no run passes by skipping them.

`pg_empty_engine` has no tables. A database per xdist worker (or the one process)
backs it, because the harness migrations' advisory lock covers a whole database and
workers sharing one would wait on and time out against each other's migrations.
Every connection of the engine resolves unqualified names in the test's schema,
which is dropped when the test ends.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Iterator

import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

TEST_DATABASE_URL_VAR = "HARNESS_TEST_DATABASE_URL"


def server_url() -> URL:
    """The server URL `HARNESS_TEST_DATABASE_URL` names; fails the test when unset."""
    url = os.environ.get(TEST_DATABASE_URL_VAR)
    if url:
        return make_url(url)
    pytest.fail(f"{TEST_DATABASE_URL_VAR} is not set; run `just pg-up` and use its URL")


async def create_database(base: URL, name: str, *, template: str | None = None) -> None:
    """Create database `name` on the server `base` names, optionally from `template`."""
    statement = f"CREATE DATABASE {name}" + (f" TEMPLATE {template}" if template else "")
    admin = create_async_engine(base, isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as conn:
            await conn.execute(text(statement))
    finally:
        await admin.dispose()


async def drop_database(base: URL, name: str) -> None:
    """Drop database `name` on the server `base` names, ending its connections."""
    admin = create_async_engine(base, isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as conn:
            await conn.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
    finally:
        await admin.dispose()


def database_url(base: URL, name: str) -> str:
    """The URL of database `name` on the server `base` names, password included."""
    return base.set(database=name).render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def _pg_worker_database(testrun_uid: str, worker_id: str) -> Iterator[str]:
    """The URL of this worker's own database, created for the session and
    dropped at its end. xdist's `testrun_uid` is in the name as well as its
    `worker_id` (`gw0`, ... or `master`), so two runs against one server, from
    two checkouts sharing `just pg-up`'s container, never meet."""
    base = server_url()
    name = f"w_{testrun_uid[:12]}_{worker_id}"
    asyncio.run(create_database(base, name))
    try:
        yield database_url(base, name)
    finally:
        asyncio.run(drop_database(base, name))


@pytest.fixture
async def pg_empty_engine(_pg_worker_database: str) -> AsyncIterator[AsyncEngine]:
    """An engine on a fresh, empty Postgres schema of this worker's database,
    dropped after the test. Its pool of two connections without overflow
    matches the deployed session-store pool."""
    url = _pg_worker_database
    schema = f"t_{uuid.uuid4().hex[:12]}"
    admin = create_async_engine(url)
    async with admin.begin() as conn:
        await conn.execute(text(f"CREATE SCHEMA {schema}"))
    engine = create_async_engine(
        url,
        pool_size=2,
        max_overflow=0,
        connect_args={"server_settings": {"search_path": schema}},
    )
    try:
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as conn:
            await conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        await admin.dispose()
