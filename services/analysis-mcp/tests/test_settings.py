"""Settings tests: the principal the internal reads need at startup."""

import pytest
from analysis_mcp.settings import Settings
from pydantic import ValidationError


def test_the_internal_reads_need_the_live_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", " ")
    with pytest.raises(ValidationError, match="LIVE_REFRESH_PRINCIPAL must be set"):
        Settings()

    monkeypatch.setenv("APIS_SERVICE_ACCOUNT", "dev-caller@example-project.iam.gserviceaccount.com")
    assert Settings().live_refresh_principal is None

    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "live-refresh")
    assert Settings().live_refresh_principal is not None
