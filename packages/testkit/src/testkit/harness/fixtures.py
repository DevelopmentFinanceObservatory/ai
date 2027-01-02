"""Fixtures the harness suite and the eval tests request by name.

`pg_engine` is `pg_empty_engine`, from the `testkit.postgres` plugin, with the
harness migrations applied. `helium_studio` pins both model settings to
`gemini-helium`.
"""

from __future__ import annotations

import pytest
from harness.db.migrate import apply_pending
from sqlalchemy.ext.asyncio import AsyncEngine


@pytest.fixture
def helium_studio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the test as a Studio on `gemini-helium`, the default model, named
    explicitly so a shell that sets either model setting cannot move what the
    test measures."""
    monkeypatch.setenv("MODEL_NAME", "gemini-helium")
    monkeypatch.setenv("PLANNER_MODEL_NAME", "gemini-helium")


@pytest.fixture
async def pg_engine(pg_empty_engine: AsyncEngine) -> AsyncEngine:
    """`pg_empty_engine` with the harness migrations applied."""
    await apply_pending(pg_empty_engine)
    return pg_empty_engine
