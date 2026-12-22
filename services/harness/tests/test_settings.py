from __future__ import annotations

import math

import pytest
from harness.settings import Settings
from testkit.env import clean_env

_FIELDS = (
    "DATABASE_URL",
    "SESSION_STORE_INSTANCE_CONNECTION_NAME",
    "SESSION_STORE_DATABASE",
    "SESSION_STORE_RUNTIME_DB_USER",
    "SESSION_STORE_POOL_SIZE",
    "SESSION_STORE_MAX_OVERFLOW",
    "SESSION_STORE_CONNECT_TIMEOUT_S",
    "PORT",
    "MCP_API_TOKEN",
    "MCP_AUTH_DISABLED",
    "MCP_CALL_TIMEOUT_S",
    "MCP_LIST_TIMEOUT_S",
    "EXECUTOR_MAX_CONCURRENT_STEPS",
    "EARLY_LOAD",
    "COMBINED_MCP_MAX_IN_FLIGHT",
    "STUDIO_FALLBACK_MODEL",
    "STUDIO_TITLE_MODEL",
    "STUDIO_TITLE_FALLBACK_MODEL",
)


_clean_env = clean_env(_FIELDS)


def test_defaults_without_env() -> None:
    settings = Settings()

    assert settings.port == 8080
    assert settings.database_url is None
    assert settings.session_store_instance_connection_name is None
    assert settings.session_store_database is None
    assert settings.session_store_runtime_db_user is None
    assert settings.session_store_pool_size == 2
    assert settings.session_store_max_overflow == 0
    assert settings.session_store_connect_timeout_s == 30.0
    assert settings.mcp_call_timeout_s == 60.0
    assert settings.mcp_list_timeout_s == 15.0
    assert settings.executor_max_concurrent_steps == 4
    assert settings.early_load is True
    assert settings.combined_mcp_max_in_flight == 16
    assert settings.studio_fallback_model == "gemini-3.8-flash"
    assert settings.studio_title_model == "gemma-4-31b-it"
    assert settings.studio_title_fallback_model == "gemini-3.5-flash-lite"


def test_mcp_timeouts_read_from_env(monkeypatch) -> None:
    monkeypatch.setenv("MCP_CALL_TIMEOUT_S", "5")
    monkeypatch.setenv("MCP_LIST_TIMEOUT_S", "2.5")

    settings = Settings()

    assert settings.mcp_call_timeout_s == 5.0
    assert settings.mcp_list_timeout_s == 2.5


def test_reads_from_env(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://db/harness")
    monkeypatch.setenv("EARLY_LOAD", "false")

    settings = Settings()

    assert settings.database_url == "postgresql://db/harness"
    assert settings.early_load is False


def test_defaults_the_inherited_port_and_its_own_model() -> None:
    settings = Settings()

    assert settings.port == 8080
    assert settings.model_name == "gemini-helium"


@pytest.mark.parametrize(
    ("variable", "field", "value"),
    [
        ("STUDIO_API_TOKEN", "studio_api_token", "s3cret"),
        ("STUDIO_FALLBACK_MODEL", "studio_fallback_model", "gemini-3.8-flash"),
        ("STUDIO_TITLE_MODEL", "studio_title_model", "gemma-4-26b-a4b-it"),
        ("STUDIO_TITLE_FALLBACK_MODEL", "studio_title_fallback_model", "gemma-4-26b-a4b-it"),
    ],
    ids=[
        "studio-api-token",
        "studio-fallback-model",
        "studio-title-model",
        "studio-title-fallback-model",
    ],
)
def test_a_blank_optional_setting_is_unset(monkeypatch, variable, field, value) -> None:
    monkeypatch.setenv(variable, "")
    assert getattr(Settings(), field) is None
    monkeypatch.setenv(variable, "   ")
    assert getattr(Settings(), field) is None
    monkeypatch.setenv(variable, value)
    assert getattr(Settings(), field) == value


def test_a_blank_mcp_api_token_is_unset(monkeypatch) -> None:
    monkeypatch.setenv("MCP_API_TOKEN", "")
    assert Settings().mcp_api_token is None
    monkeypatch.setenv("MCP_API_TOKEN", "s3cret")
    assert Settings().mcp_api_token == "s3cret"


def test_a_blank_database_url_is_unset(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    assert Settings().database_url is None
    monkeypatch.setenv("DATABASE_URL", "   ")
    assert Settings().database_url is None
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://localhost/harness")
    assert Settings().database_url == "postgresql+asyncpg://localhost/harness"


def test_blank_session_store_fields_are_unset(monkeypatch) -> None:
    monkeypatch.setenv("SESSION_STORE_INSTANCE_CONNECTION_NAME", "")
    monkeypatch.setenv("SESSION_STORE_DATABASE", "   ")
    monkeypatch.setenv("SESSION_STORE_RUNTIME_DB_USER", "")

    settings = Settings()

    assert settings.session_store_instance_connection_name is None
    assert settings.session_store_database is None
    assert settings.session_store_runtime_db_user is None


def test_session_store_connector_fields_read_from_env(monkeypatch) -> None:
    monkeypatch.setenv("SESSION_STORE_INSTANCE_CONNECTION_NAME", "proj:region:instance")
    monkeypatch.setenv("SESSION_STORE_DATABASE", "sessions")
    monkeypatch.setenv("SESSION_STORE_RUNTIME_DB_USER", "ai-run")
    monkeypatch.setenv("SESSION_STORE_POOL_SIZE", "5")
    monkeypatch.setenv("SESSION_STORE_MAX_OVERFLOW", "1")
    monkeypatch.setenv("SESSION_STORE_CONNECT_TIMEOUT_S", "10")

    settings = Settings()

    assert settings.session_store_instance_connection_name == "proj:region:instance"
    assert settings.session_store_database == "sessions"
    assert settings.session_store_runtime_db_user == "ai-run"
    assert settings.session_store_pool_size == 5
    assert settings.session_store_max_overflow == 1
    assert settings.session_store_connect_timeout_s == 10.0


def test_database_url_and_session_store_connection_name_together_is_refused(
    monkeypatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://db/harness")
    monkeypatch.setenv("SESSION_STORE_INSTANCE_CONNECTION_NAME", "proj:region:instance")
    monkeypatch.setenv("SESSION_STORE_DATABASE", "sessions")
    monkeypatch.setenv("SESSION_STORE_RUNTIME_DB_USER", "ai-run")

    with pytest.raises(ValueError, match="DATABASE_URL and SESSION_STORE_INSTANCE_CONNECTION_NAME"):
        Settings()


def test_session_store_connection_name_without_database_or_user_is_refused(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SESSION_STORE_INSTANCE_CONNECTION_NAME", "proj:region:instance")

    with pytest.raises(
        ValueError, match="SESSION_STORE_DATABASE and SESSION_STORE_RUNTIME_DB_USER"
    ):
        Settings()


def test_session_store_connection_name_without_only_the_user_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("SESSION_STORE_INSTANCE_CONNECTION_NAME", "proj:region:instance")
    monkeypatch.setenv("SESSION_STORE_DATABASE", "sessions")

    with pytest.raises(ValueError, match="SESSION_STORE_RUNTIME_DB_USER"):
        Settings()


def test_session_store_connection_name_without_only_the_database_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("SESSION_STORE_INSTANCE_CONNECTION_NAME", "proj:region:instance")
    monkeypatch.setenv("SESSION_STORE_RUNTIME_DB_USER", "ai-run")

    with pytest.raises(ValueError, match="SESSION_STORE_DATABASE"):
        Settings()


def test_session_store_database_alone_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("SESSION_STORE_DATABASE", "sessions")

    with pytest.raises(
        ValueError,
        match="SESSION_STORE_INSTANCE_CONNECTION_NAME and SESSION_STORE_RUNTIME_DB_USER",
    ):
        Settings()


def test_session_store_runtime_db_user_alone_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("SESSION_STORE_RUNTIME_DB_USER", "ai-run")

    with pytest.raises(
        ValueError,
        match="SESSION_STORE_INSTANCE_CONNECTION_NAME and SESSION_STORE_DATABASE",
    ):
        Settings()


def test_session_store_database_and_user_without_connection_name_is_refused(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SESSION_STORE_DATABASE", "sessions")
    monkeypatch.setenv("SESSION_STORE_RUNTIME_DB_USER", "ai-run")

    with pytest.raises(ValueError, match="SESSION_STORE_INSTANCE_CONNECTION_NAME"):
        Settings()


def test_session_store_connection_name_with_database_and_user_is_accepted(monkeypatch) -> None:
    monkeypatch.setenv("SESSION_STORE_INSTANCE_CONNECTION_NAME", "proj:region:instance")
    monkeypatch.setenv("SESSION_STORE_DATABASE", "sessions")
    monkeypatch.setenv("SESSION_STORE_RUNTIME_DB_USER", "ai-run")

    settings = Settings()

    assert settings.session_store_instance_connection_name == "proj:region:instance"


@pytest.mark.parametrize("field", ["mcp_call_timeout_s", "mcp_list_timeout_s"])
@pytest.mark.parametrize("value", [0.0, -1.0, -0.001, math.nan, math.inf, -math.inf])
def test_a_zero_negative_or_non_finite_mcp_timeout_is_refused(field, value) -> None:
    """A zero deadline ends every call at once, and a negative or non-finite
    value has no sane meaning as a deadline either way; refuse all three shapes
    at construction, for both timeout fields."""
    with pytest.raises(ValueError, match="must be a finite number greater than zero"):
        Settings(**{field: value})


@pytest.mark.parametrize("field", ["mcp_call_timeout_s", "mcp_list_timeout_s"])
def test_a_positive_finite_mcp_timeout_is_accepted(field) -> None:
    settings = Settings(**{field: 5.0})

    assert getattr(settings, field) == 5.0


@pytest.mark.parametrize("value", [0.0, -1.0, -0.001, math.nan, math.inf, -math.inf])
def test_a_zero_negative_or_non_finite_session_store_connect_timeout_is_refused(value) -> None:
    """`session_store_connect_timeout_s` shares `_finite_positive_timeout`
    with the two MCP timeouts above, for the same reason: it bounds a
    connector dial attempt, and none of these shapes is a sane deadline."""
    with pytest.raises(ValueError, match="must be a finite number greater than zero"):
        Settings(session_store_connect_timeout_s=value)


def test_executor_max_concurrent_steps_reads_from_env(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTOR_MAX_CONCURRENT_STEPS", "2")

    assert Settings().executor_max_concurrent_steps == 2


def test_executor_max_concurrent_steps_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        Settings(executor_max_concurrent_steps=0)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "LOW"),
        ("", "LOW"),
        ("  ", "LOW"),
        ("low", "LOW"),
        (" Medium ", "MEDIUM"),
        ("HIGH", "HIGH"),
    ],
)
def test_orchestrator_thinking_level_reads_from_env(monkeypatch, raw, expected) -> None:
    if raw is not None:
        monkeypatch.setenv("ORCHESTRATOR_THINKING_LEVEL", raw)

    assert Settings().orchestrator_thinking_level == expected


@pytest.mark.parametrize("value", ["minimal", "max", "0"])
def test_an_unknown_orchestrator_thinking_level_is_refused(monkeypatch, value) -> None:
    monkeypatch.setenv("ORCHESTRATOR_THINKING_LEVEL", value)

    with pytest.raises(ValueError, match="orchestrator_thinking_level"):
        Settings()


def test_a_variable_no_field_reads_is_ignored_in_the_env_and_the_env_file(
    monkeypatch, tmp_path
) -> None:
    """A deployment can set a variable no settings field reads, such as
    STUDIO_ENGINE, or STUDIO_TOOL_TRANSPORT and a child server's URL, which
    Studio's in-process calls have no use for. Construction ignores it, from the
    process environment and from an env file alike."""
    monkeypatch.setenv("STUDIO_ENGINE", "orchestrator")
    monkeypatch.setenv("STUDIO_TOOL_TRANSPORT", "loopback")
    monkeypatch.setenv("DATA_MCP_URL", "https://data-mcp.internal/mcp")
    env_file = tmp_path / ".env"
    env_file.write_text("STUDIO_SCRIPTED=true\nMCP_INIT_TIMEOUT_S=0\n")

    settings = Settings(_env_file=env_file)  # type: ignore[call-arg]

    for field in (
        "studio_engine",
        "studio_scripted",
        "studio_tool_transport",
        "data_mcp_url",
        "mcp_init_timeout_s",
    ):
        assert not hasattr(settings, field), field
