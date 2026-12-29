"""The /v2 readers' settings for a test that builds services from default settings.

The workspace conftest registers this module, so a test names `native_readers` in
`pytest.mark.usefixtures`.
"""

from __future__ import annotations

import pytest

# The `LIVE_REFRESH_PRINCIPAL` the services read, which each `/internal/` request carries.
REFRESH_PRINCIPAL = "offline-refresh"


@pytest.fixture
def native_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every settings object built in the test holds the principal dfo-apis' `/internal/`
    reads need."""
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", REFRESH_PRINCIPAL)
