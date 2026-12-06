"""A second engine on the turn-ledger test database."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine


async def another_engine(engine: AsyncEngine) -> AsyncEngine:
    """A second engine on `engine`'s database and schema, standing for
    another instance's connection pool."""
    async with engine.connect() as conn:
        schema = (await conn.execute(text("SELECT current_schema()"))).scalar_one()
    return create_async_engine(
        engine.url,
        pool_size=2,
        max_overflow=0,
        connect_args={"server_settings": {"search_path": schema}},
    )
