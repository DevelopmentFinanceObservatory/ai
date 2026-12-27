"""Settings tests: env-driven config over the shared base fields."""

from __future__ import annotations

import pytest
from common.service.settings import Readers
from presentation_mcp.settings import Settings
from pydantic import ValidationError

_PUBLIC_URL = "http://localhost:8080/mcp/presentation"
_ENV_VARS = (
    "PORT",
    "MODEL_NAME",
    "DFO_APIS_URL",
    "DATASETS_FIRST_PARTY_PRINCIPAL",
    "LIVE_REFRESH_PRINCIPAL",
    "PRESENTATION_PUBLIC_URL",
    "PRESENTATION_RELEASE_REQUIRED",
    "DFO_CALLER_PRINCIPAL",
    "DFO_SITE_ORIGIN",
    "V2_GRAPH_ENABLED",
    "V2_PRESENTATION_ENABLED",
    "V2_COMPONENTS_ENABLED",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build from known principals and a public URL unless the test varies one."""
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PRESENTATION_PUBLIC_URL", _PUBLIC_URL)
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", "caller-principal")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "fixture-refresh")


@pytest.mark.parametrize("flag", ["V2_PRESENTATION_ENABLED", "V2_COMPONENTS_ENABLED"])
def test_a_first_party_read_turned_on_needs_the_live_principal(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    for switch in ("V2_GRAPH_ENABLED", "V2_PRESENTATION_ENABLED", "V2_COMPONENTS_ENABLED"):
        monkeypatch.setenv(switch, "true")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", " ")
    with pytest.raises(ValidationError, match=rf"LIVE_REFRESH_PRINCIPAL must be set.*{flag}"):
        Settings()

    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "live-refresh")
    assert Settings().live_refresh_principal is not None


def test_reads_the_site_origin_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DFO_SITE_ORIGIN", "https://site.example/")
    assert Settings().dfo_site_origin == "https://site.example"


def test_reads_datasets_first_party_principal_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", "presentation-mcp")

    settings = Settings()

    assert settings.datasets_first_party_principal == "presentation-mcp"


def test_blank_datasets_first_party_principal_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", "   ")

    settings = Settings()

    assert settings.datasets_first_party_principal is None


@pytest.mark.parametrize(
    ("value", "principal", "native"),
    [("live-refresh", "live-refresh", True), ("   ", None, False)],
    ids=["set", "blank"],
)
def test_reads_live_refresh_principal_from_env(
    monkeypatch: pytest.MonkeyPatch, value: str, principal: str | None, native: bool
) -> None:
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", value)

    read = Settings(api_readers=Readers(native=native)).live_refresh_principal

    assert (read and read.get_secret_value()) == principal


def test_presentation_public_url_is_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRESENTATION_PUBLIC_URL", "  https://ai.example.org/mcp/presentation \n")

    assert Settings().presentation_public_url == "https://ai.example.org/mcp/presentation"


@pytest.mark.parametrize("value", [None, "", "   "], ids=["unset", "empty", "blank"])
def test_a_missing_presentation_public_url_fails_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("PRESENTATION_PUBLIC_URL")
    else:
        monkeypatch.setenv("PRESENTATION_PUBLIC_URL", value)

    with pytest.raises(ValidationError) as failure:
        Settings()

    message = str(failure.value)
    assert "PRESENTATION_PUBLIC_URL" in message
    assert "it is not set" in message
    assert "https://<host>/mcp/presentation" in message
    assert "infra owns that config" in message


@pytest.mark.parametrize(
    "value",
    [
        "localhost:8080/mcp/presentation",
        "/mcp/presentation",
        "ftp://ai.example.org/mcp/presentation",
        "https://",
        "https:///mcp/presentation",
        "ai.example.org",
        "https://ai.example.org/mcp/presentation?x=1",
        "https://ai.example.org/mcp/presentation?",
        "https://ai.example.org/mcp/presentation#frag",
        "https://ai.example.org/mcp/presentation#",
        "https://user:pass@ai.example.org/mcp/presentation",
        "https://user@ai.example.org/mcp/presentation",
        "https://@ai.example.org/mcp/presentation",
        "https://ai.example.org:port/mcp/presentation",
        "https://a b.com/mcp/presentation",
        "https://a;b.com/mcp/presentation",
        "https://h.com'/mcp/presentation",
        "https://*.h.com/mcp/presentation",
        "https://h_h.com/mcp/presentation",
        "https://h.com:0/mcp/presentation",
        "https://h.com:65536/mcp/presentation",
        "https://[fe80::1%25eth0]/mcp/presentation",
        "https://[not-ipv6]/mcp/presentation",
        "https://ai.exa\tmple.org/mcp/presentation",
        "https://ai.example.org/mcp\n/presentation",
    ],
)
def test_a_malformed_presentation_public_url_fails_naming_the_variable_and_the_value(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("PRESENTATION_PUBLIC_URL", value)

    with pytest.raises(ValidationError) as failure:
        Settings()

    message = str(failure.value)
    assert "PRESENTATION_PUBLIC_URL" in message
    assert f"got {value!r}" in message
    assert "https://<host>/mcp/presentation" in message
    assert "infra owns that config" in message


@pytest.mark.parametrize(
    "value",
    [
        "http://localhost:8080/mcp/presentation",
        "https://ai.example.org/mcp/presentation",
        "https://ai-1.example.org:65535/mcp/presentation",
        "https://h.com:1/mcp/presentation",
        "http://127.0.0.1:8090/mcp/presentation",
        "http://[::1]:8090/mcp/presentation",
    ],
)
def test_a_well_formed_presentation_public_url_is_accepted(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("PRESENTATION_PUBLIC_URL", value)

    assert Settings().presentation_public_url == value


def test_a_presentation_public_url_passed_as_an_argument_is_validated_too() -> None:
    with pytest.raises(ValidationError, match="PRESENTATION_PUBLIC_URL"):
        Settings(presentation_public_url="not a url")


@pytest.mark.parametrize("value", [None, "", "   "], ids=["unset", "empty", "blank"])
def test_a_deployment_without_a_caller_principal_fails_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    """The public chart keys its write tokens with the principal, so a deployment
    without it refuses to start."""
    if value is None:
        monkeypatch.delenv("DFO_CALLER_PRINCIPAL")
    else:
        monkeypatch.setenv("DFO_CALLER_PRINCIPAL", value)

    with pytest.raises(ValidationError, match="DFO_CALLER_PRINCIPAL must be set"):
        Settings()


def test_a_local_run_without_a_caller_principal_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DFO_CALLER_PRINCIPAL")
    monkeypatch.setenv("PRESENTATION_RELEASE_REQUIRED", "false")

    assert Settings().dfo_caller_principal is None
