"""Fixtures of the database tests."""

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from ..support.studio.store_clock import StoreClock


@pytest.fixture
async def clock(pg_engine: AsyncEngine) -> StoreClock:
    return await StoreClock.start(pg_engine)
