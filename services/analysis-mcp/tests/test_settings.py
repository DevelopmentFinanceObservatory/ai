"""Settings tests: the principal the typed graph read needs at startup."""

import pytest
from analysis_mcp.settings import Settings
from pydantic import ValidationError


def test_the_typed_graph_needs_the_live_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    for switch in ("V2_GRAPH_ENABLED", "V2_PRESENTATION_ENABLED", "V2_COMPONENTS_ENABLED"):
        monkeypatch.setenv(switch, "true")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", " ")
    with pytest.raises(ValidationError, match="V2_GRAPH_ENABLED"):
        Settings()

    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "live-refresh")
    assert Settings().live_refresh_principal is not None
