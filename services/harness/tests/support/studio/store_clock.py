"""A clock a test moves for both of `StudioStore`'s clocks at once: the database's, which decides
lease expiry, and the instance's, which stamps run records. Every store on the schema shares the
reading.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine


class StoreClock:
    SQL = "(SELECT at FROM store_clock)"

    def __init__(self, engine: AsyncEngine, at: float) -> None:
        self._engine = engine
        self.at = at

    @classmethod
    async def start(cls, engine: AsyncEngine, at: float = 1_000.0) -> StoreClock:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE TABLE store_clock (at double precision NOT NULL)"))
            await conn.execute(text("INSERT INTO store_clock (at) VALUES (:at)"), {"at": at})
        return cls(engine, at)

    def __call__(self) -> float:
        return self.at

    async def set(self, at: float) -> None:
        async with self._engine.begin() as conn:
            await conn.execute(text("UPDATE store_clock SET at = :at"), {"at": at})
        self.at = at

    async def advance(self, seconds: float) -> None:
        await self.set(self.at + seconds)

    @property
    def store_kwargs(self) -> dict[str, Any]:
        return {"clock": self, "time_sql": self.SQL}
