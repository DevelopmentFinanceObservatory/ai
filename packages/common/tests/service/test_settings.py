from collections.abc import Callable

import pytest
from common.service.settings import (
    BaseServiceSettings,
    FrameServiceSettings,
    SettingsAccessor,
    reset_settings,
)
from testkit.env import clean_env

_BASE_FIELDS = (
    "PORT",
    "MODEL_NAME",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "MCP_API_TOKEN",
    "MCP_AUTH_DISABLED",
    "FRAME_ROWS_IN_FLIGHT_MAX",
    "MAX_FRAME_ROWS",
)


_clean_env = clean_env(_BASE_FIELDS)


@pytest.mark.parametrize(
    ("env", "field", "expected"),
    [
        ({}, "mcp_auth_disabled", False),
        ({"MCP_AUTH_DISABLED": "true"}, "mcp_auth_disabled", True),
        ({}, "frame_rows_in_flight_max", 1_100_000),
    ],
    ids=["auth-on-by-default", "auth-disabled-from-env", "in-flight-rows-default"],
)
def test_a_base_setting_reads_its_default_or_env(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], field: str, expected: object
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert getattr(BaseServiceSettings(), field) == expected


def test_an_in_flight_row_budget_below_one_row_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FRAME_ROWS_IN_FLIGHT_MAX", "0")

    with pytest.raises(ValueError, match="frame_rows_in_flight_max"):
        BaseServiceSettings()


def test_a_blank_mcp_api_token_is_unset(monkeypatch) -> None:
    monkeypatch.setenv("MCP_API_TOKEN", "")
    assert BaseServiceSettings().mcp_api_token is None
    monkeypatch.setenv("MCP_API_TOKEN", "s3cret")
    assert BaseServiceSettings().mcp_api_token == "s3cret"


def test_unknown_env_vars_are_ignored(monkeypatch) -> None:
    monkeypatch.setenv("DFO_APIS_URL", "https://example.org")

    settings = BaseServiceSettings()

    assert not hasattr(settings, "dfo_apis_url")


def test_the_default_budget_admits_a_full_frame_at_the_default_ceiling() -> None:
    settings = FrameServiceSettings()

    assert settings.frame_rows_in_flight_max >= settings.max_frame_rows


def test_a_budget_of_exactly_one_frame_at_the_ceiling_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_FRAME_ROWS", "300000")
    monkeypatch.setenv("FRAME_ROWS_IN_FLIGHT_MAX", "300000")

    assert FrameServiceSettings().frame_rows_in_flight_max == 300_000


def test_a_budget_below_one_frame_at_the_ceiling_fails_naming_both_fixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_FRAME_ROWS", "300000")
    monkeypatch.setenv("FRAME_ROWS_IN_FLIGHT_MAX", "299999")

    with pytest.raises(ValueError, match=r"lower MAX_FRAME_ROWS or raise FRAME_ROWS_IN_FLIGHT_MAX"):
        FrameServiceSettings()


# Registered once, as a service's module-level accessor is, so `reset_settings` reaches it.
_ports = SettingsAccessor(BaseServiceSettings)


def _first_read_is_kept(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setenv("PORT", "1001")
    _ports()
    monkeypatch.setenv("PORT", "1002")
    return _ports().port


def _set_holds_its_value(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setenv("PORT", "1001")
    _ports.set(BaseServiceSettings(port=1003))
    return _ports().port


def _set_none_reads_again(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setenv("PORT", "1001")
    _ports()
    _ports.set(None)
    monkeypatch.setenv("PORT", "1002")
    return _ports().port


def _reset_settings_reads_again(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setenv("PORT", "1001")
    _ports()
    reset_settings()
    monkeypatch.setenv("PORT", "1002")
    return _ports().port


@pytest.mark.parametrize(
    ("read", "port"),
    [
        (_first_read_is_kept, 1001),
        (_set_holds_its_value, 1003),
        (_set_none_reads_again, 1002),
        (_reset_settings_reads_again, 1002),
    ],
    ids=["first-read-kept", "set-holds-value", "set-none-reads-again", "reset-reads-again"],
)
def test_an_accessor_answers_what_it_read_or_was_set(
    monkeypatch: pytest.MonkeyPatch, read: Callable[[pytest.MonkeyPatch], int], port: int
) -> None:
    # Emptied here, so no row leans on the conftest's `reset_settings`, which the last
    # row tests.
    _ports.set(None)

    assert read(monkeypatch) == port


def test_an_unrelated_env_key_cannot_enable_one_service_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_READERS", '{"native": true}')
    with pytest.raises(ValueError, match="api_readers"):
        BaseServiceSettings()
