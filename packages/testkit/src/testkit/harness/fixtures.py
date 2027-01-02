"""Fixtures the harness suite and the eval tests request by name."""

from __future__ import annotations

import pytest
from harness.db.migrate import apply_pending
from sqlalchemy.ext.asyncio import AsyncEngine


@pytest.fixture
def helium_studio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Name the default model explicitly, so a shell that sets either model setting cannot move what
    the test measures.
    """
    monkeypatch.setenv("MODEL_NAME", "gemini-helium")
    monkeypatch.setenv("PLANNER_MODEL_NAME", "gemini-helium")


@pytest.fixture
async def pg_engine(pg_empty_engine: AsyncEngine) -> AsyncEngine:
    await apply_pending(pg_empty_engine)
    return pg_empty_engine
