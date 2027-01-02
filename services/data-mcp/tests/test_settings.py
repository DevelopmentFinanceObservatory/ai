import math

import pytest
from data_mcp.settings import Settings
from pydantic import ValidationError
from testkit.env import clean_env

_ENV_VARS = (
    "PORT",
    "MODEL_NAME",
    "DFO_APIS_URL",
    "DFO_SITE_ORIGIN",
    "K_SERVICE",
    "V2_GRAPH_ENABLED",
    "V2_PRESENTATION_ENABLED",
    "V2_COMPONENTS_ENABLED",
    "LIVE_REFRESH_PRINCIPAL",
    "GET_DATA_DEADLINE_S",
)

_clean_env = clean_env(_ENV_VARS)


@pytest.fixture(autouse=True)
def _configured_refresh(monkeypatch: pytest.MonkeyPatch, _clean_env: None) -> None:
    """Supply the grant for settings checks unrelated to refresh authentication."""
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "fixture-refresh")


def test_the_typed_graph_needs_the_live_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    for switch in ("V2_GRAPH_ENABLED", "V2_PRESENTATION_ENABLED", "V2_COMPONENTS_ENABLED"):
        monkeypatch.setenv(switch, "true")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", " ")
    with pytest.raises(
        ValidationError, match=r"LIVE_REFRESH_PRINCIPAL must be set.*V2_GRAPH_ENABLED"
    ):
        Settings()

    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "live-refresh")
    assert Settings().live_refresh_principal is not None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("https://developmentfinance.org", "https://developmentfinance.org"),
        (" https://developmentfinance.org/ ", "https://developmentfinance.org"),
        ("http://localhost:3000", "http://localhost:3000"),
    ],
)
def test_site_origin_off_cloud_run(
    value: str | None, expected: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is not None:
        monkeypatch.setenv("DFO_SITE_ORIGIN", value)

    assert Settings().dfo_site_origin == expected


@pytest.mark.parametrize(
    "bad_value",
    [
        "developmentfinance.org",
        "ftp://developmentfinance.org",
        "https://developmentfinance.org/api",
        "https://developmentfinance.org?x=1",
        "https://user@developmentfinance.org",
        "https://developmentfinance.org:99999",
    ],
)
def test_site_origin_refuses_anything_but_an_origin(
    bad_value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DFO_SITE_ORIGIN", bad_value)

    with pytest.raises(ValidationError, match="DFO_SITE_ORIGIN"):
        Settings()


def test_site_origin_is_required_on_cloud_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("K_SERVICE", "dfo-dev-ai")

    with pytest.raises(ValidationError, match="DFO_SITE_ORIGIN"):
        Settings()

    monkeypatch.setenv("DFO_SITE_ORIGIN", "https://developmentfinance.org")

    assert Settings().dfo_site_origin == "https://developmentfinance.org"


def test_get_data_deadline_must_leave_the_direct_budget_time_to_mint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The direct budget's pre-mint work must finish with 50s left, so a deadline of
    50s or less would refuse every call before it minted."""
    monkeypatch.setenv("GET_DATA_DEADLINE_S", "50")
    with pytest.raises(ValidationError, match="get_data_deadline_s"):
        Settings()

    monkeypatch.setenv("GET_DATA_DEADLINE_S", "168")
    assert Settings().get_data_deadline_s == 168.0


def test_default_get_data_deadline_leaves_headroom_under_the_harness_call_timeout() -> None:
    """`get_data_deadline_s`'s default must clear its own 170s cap, itself under the
    harness's 180s `call_timeout_s` for `get_data`
    (`harness.pipeline.surface.capabilities`)."""
    settings = Settings()

    assert 0 < settings.get_data_deadline_s <= 170.0
    assert math.isfinite(settings.get_data_deadline_s)
