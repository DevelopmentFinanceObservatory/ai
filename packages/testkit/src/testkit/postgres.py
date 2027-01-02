"""The pytest plugin giving a test its own Postgres schema, on the server
`HARNESS_TEST_DATABASE_URL` names (`just pg-up` starts one). Without the variable a test using
these fixtures fails, so no run passes by skipping them.

Each xdist worker has a database, because the harness migrations' advisory lock covers a whole
database and workers sharing one would time out against each other's migrations.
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
    url = os.environ.get(TEST_DATABASE_URL_VAR)
    if url:
        return make_url(url)
    pytest.fail(f"{TEST_DATABASE_URL_VAR} is not set; run `just pg-up` and use its URL")


async def create_database(base: URL, name: str, *, template: str | None = None) -> None:
    statement = f"CREATE DATABASE {name}" + (f" TEMPLATE {template}" if template else "")
    admin = create_async_engine(base, isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as conn:
            await conn.execute(text(statement))
    finally:
        await admin.dispose()


async def drop_database(base: URL, name: str) -> None:
    admin = create_async_engine(base, isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as conn:
            await conn.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
    finally:
        await admin.dispose()


def database_url(base: URL, name: str) -> str:
    return base.set(database=name).render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def _pg_worker_database(testrun_uid: str, worker_id: str) -> Iterator[str]:
    """xdist's `testrun_uid` is in the name as well as its `worker_id`, so two runs against one
    server never meet.
    """
    base = server_url()
    name = f"w_{testrun_uid[:12]}_{worker_id}"
    asyncio.run(create_database(base, name))
    try:
        yield database_url(base, name)
    finally:
        asyncio.run(drop_database(base, name))


@pytest.fixture
async def pg_empty_engine(_pg_worker_database: str) -> AsyncIterator[AsyncEngine]:
    """An engine on an empty schema, dropped after the test. Its pool of two connections without
    overflow matches the deployed session-store pool.
    """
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
