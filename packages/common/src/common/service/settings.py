"""Shared pydantic-settings base for dfo-ai services, and `SettingsAccessor`, the one
place a process reads a settings class that module-level tools reach."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import urlsplit

from pydantic import Field, InstanceOf, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def blank_is_unset(value: object) -> object:
    """`None` for a blank or whitespace-only string, else `value`. A `mode="before"`
    field validator, so a present but empty variable reads as unset."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _is_origin(url: str) -> bool:
    """Whether `url` is an `http(s)` scheme and host, with an optional valid port and
    nothing else: no credentials, path, query, fragment, or whitespace."""
    if any(char.isspace() for char in url):
        return False
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises ValueError on a malformed or out-of-range port
    except ValueError:
        return False
    return (
        parts.scheme in {"http", "https"}
        and bool(parts.hostname)
        and "@" not in parts.netloc
        and not (parts.path or parts.query or parts.fragment)
    )


def site_origin(value: object) -> object:
    """`DFO_SITE_ORIGIN`, the website's public origin, without a trailing slash, `None` when
    blank. A `mode="before"` field validator.

    Raises:
        ValueError: `value` is no `http(s)` origin.
    """
    if not isinstance(value, str):
        return value
    origin = value.strip().removesuffix("/")
    if not origin:
        return None
    if not _is_origin(origin):
        raise ValueError(
            "DFO_SITE_ORIGIN must be the website's public origin, scheme and host "
            f"with no path, e.g. https://developmentfinance.org (got {value!r})"
        )
    return origin


def require_live_refresh_principal(
    principal: SecretStr | None, *, flags: Mapping[str, bool]
) -> None:
    """Refuse a configuration that turns on a flag of `flags` (by its variable) with no
    `LIVE_REFRESH_PRINCIPAL`: what the flag serves reads dfo-apis' `/internal/` routes,
    which admit no call without it. A settings class calls it as it is built, so the
    process fails at startup.

    Raises:
        ValueError: A flag is on and `principal` is unset.
    """
    on = sorted(name for name, enabled in flags.items() if enabled)
    if on and principal is None:
        raise ValueError(
            f"LIVE_REFRESH_PRINCIPAL must be set when {' or '.join(on)} is on: dfo-apis "
            "admits the /internal/ reads that serves only with it. It must equal dfo-apis' "
            "own LIVE_REFRESH_PRINCIPAL."
        )


_ACCESSORS: list[SettingsAccessor[Any]] = []


class SettingsAccessor[S]:
    """This process's one `S`, read from the environment on the first call and kept.
    `set(value)` holds `value` in its place, for a test; `set(None)` drops it, so the
    next call reads the environment again.

    An object that keeps what it read and is built and dropped on its own schedule, such
    as a lazily built client in a `common.service.holder.Holder`, reads `S()` when it is
    built, so the object and its settings share one lifecycle
    (`data_mcp.upstream.holder`, `analysis_mcp.runner.derived`)."""

    def __init__(self, read: Callable[[], S]) -> None:
        self._read = read
        self._value: S | None = None
        _ACCESSORS.append(self)

    def __call__(self) -> S:
        if self._value is None:
            self._value = self._read()
        return self._value

    def set(self, value: S | None) -> None:
        self._value = value


def reset_settings() -> None:
    """Drop what every accessor holds. The workspace conftest calls it around each test."""
    for accessor in _ACCESSORS:
        accessor.set(None)


@dataclass(frozen=True, slots=True)
class Readers:
    """One API generation for Graph, dataset frames, and presentation."""

    native: bool


class _ReaderSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)
    v2_graph_enabled: bool = False
    v2_presentation_enabled: bool = False
    v2_components_enabled: bool = False

    @model_validator(mode="after")
    def _consistent_readers(self) -> Self:
        if not (
            self.v2_graph_enabled == self.v2_presentation_enabled == self.v2_components_enabled
        ):
            raise ValueError(
                "V2_GRAPH_ENABLED, V2_PRESENTATION_ENABLED and V2_COMPONENTS_ENABLED "
                "must all be on or all be off so a chart reads one generation of frames."
            )
        return self


def _readers() -> Readers:
    return Readers(native=_ReaderSettings().v2_graph_enabled)


readers = SettingsAccessor(_readers)


class BaseServiceSettings(BaseSettings):
    """Env-driven config shared by every dfo-ai service.

    Subclass per service. Reads process env vars first, then an optional `.env`;
    unknown variables are ignored so services can share one `.env` locally.

    `mcp_api_token` and `mcp_auth_disabled` gate every service's MCP endpoint
    (`common.service.auth`). All four services read the same variables because the
    harness runs the other three in process and the token must agree with whatever
    `apply_gate` resolves first. A blank `MCP_API_TOKEN=` reads as unset.

    `frame_rows_in_flight_max` (`FRAME_ROWS_IN_FLIGHT_MAX`) bounds the frame rows this
    process's tool calls hold at once (`common.service.row_budget`); it lives here so
    data-mcp and the harness read one value. `bench_frames.py --rows 250000 --memory-mib <MiB>`
    (`packages/common/benchmarks`) prints the implied value,
    `(instance memory - idle - headroom) / worst bytes a row`, and exits 1 when this
    setting exceeds it. Measured: `get_data` added 206.2 MiB over 250,000 rows, 865
    bytes a row. Idle is assumed 400 MiB (the deployed figure is unmeasured) and
    headroom 300 MiB, for the freed Arrow pages an allocator keeps. At 2 GiB that
    gives 1,348 MiB / 865 B = 1,634,335 rows. The default, 1,100,000, sits below it and
    admits four 250,000-row calls at once. Recompute when `max_frame_rows`, instance
    memory, idle or the frame's columns change. `FrameServiceSettings` refuses a value
    below `max_frame_rows`.
    """

    # A failed startup prints its error to the log, and pydantic would quote the
    # environment's raw values in it, secrets included.
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", case_sensitive=False, hide_input_in_errors=True
    )

    api_readers: InstanceOf[Readers] = Field(default_factory=readers, exclude=True)
    port: int = 8080
    model_name: str = "gemini-3.8-flash"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str | None = None
    mcp_api_token: str | None = None
    mcp_auth_disabled: bool = False
    frame_rows_in_flight_max: int = Field(default=1_100_000, ge=1)

    _blank_mcp_token_is_unset = field_validator("mcp_api_token", mode="before")(blank_is_unset)


class FrameServiceSettings(BaseServiceSettings):
    """The settings data-mcp and analysis-mcp share as the services that read frames.

    `max_frame_rows` is the row ceiling data-mcp enforces on a fetched artifact (from
    its Parquet footer, before any row is parsed) and on a frame read back from the
    store, whose rows it claims at this ceiling when the store recorded no count. It
    matches the durable store's own ceiling
    (`common.materialisation.stores.gcs.GcsMaterialisationStore`).

    `frame_rows_in_flight_max` must be at least `max_frame_rows`, since every claim on
    the row budget is one frame of up to that many rows; a smaller budget refuses such
    a call every time. Settings that break the rule fail at startup.
    """

    max_frame_rows: int = 250_000
    live_refresh_principal: SecretStr | None = None

    _blank_live_refresh_principal_is_unset = field_validator(
        "live_refresh_principal", mode="before"
    )(blank_is_unset)

    @model_validator(mode="after")
    def _typed_graph_has_its_principal(self) -> Self:
        require_live_refresh_principal(
            self.live_refresh_principal, flags={"V2_GRAPH_ENABLED": self.api_readers.native}
        )
        return self

    @model_validator(mode="after")
    def _budget_admits_a_full_frame(self) -> Self:
        if self.frame_rows_in_flight_max < self.max_frame_rows:
            raise ValueError(
                f"frame_rows_in_flight_max ({self.frame_rows_in_flight_max}) is below "
                f"max_frame_rows ({self.max_frame_rows}), so a call on a max_frame_rows frame "
                "could never run; lower MAX_FRAME_ROWS or raise FRAME_ROWS_IN_FLIGHT_MAX"
            )
        return self
