"""The `/v2` readers' settings for a test that builds services from default settings. The workspace
conftest registers this module.
"""

from __future__ import annotations

import pytest

REFRESH_PRINCIPAL = "offline-refresh"


@pytest.fixture
def native_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """dfo-apis' `/internal/` reads require the principal."""
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", REFRESH_PRINCIPAL)
