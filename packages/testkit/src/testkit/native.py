"""The /v2 readers for a test that builds services from default settings.

The workspace conftest registers this module, so a test names `native_readers` in
`pytest.mark.usefixtures`. It is the one place such a test chooses which readers it runs on.
"""

from __future__ import annotations

import pytest
from common.service.settings import Readers, readers

# The `LIVE_REFRESH_PRINCIPAL` the services read, which each `/internal/` request carries.
REFRESH_PRINCIPAL = "offline-refresh"


@pytest.fixture
def native_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every settings object built in the test reads dfo-apis' `/v2` routes. The workspace
    conftest resets the choice after each test."""
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", REFRESH_PRINCIPAL)
    readers.set(Readers(native=True))
