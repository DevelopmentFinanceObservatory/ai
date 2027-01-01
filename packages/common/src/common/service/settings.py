"""The settings base of the dfo-ai services, and the accessor their module-level tools read settings
through.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from common.apis.auth import mints_tokens


def blank_is_unset(value: object) -> object:
    """A `mode="before"` field validator, so a present but empty variable reads as unset."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _is_origin(url: str) -> bool:
    """Whether `url` is an `http(s)` scheme and host, with an optional port and nothing else."""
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
    """A `mode="before"` field validator for `DFO_SITE_ORIGIN`: no trailing slash, `None` when
    blank.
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


def require_live_refresh_principal(principal: SecretStr | None) -> None:
    """Fail at startup, with a `ValueError`, when `LIVE_REFRESH_PRINCIPAL` is unset and no Google ID
    token is minted: dfo-apis' `/internal/` routes admit no call without one of the two.
    """
    if principal is None and not mints_tokens():
        raise ValueError(
            "LIVE_REFRESH_PRINCIPAL must be set, to dfo-apis' own value, or "
            "APIS_SERVICE_ACCOUNT must name an account to call dfo-apis as: dfo-apis admits "
            "the /internal/ reads this service makes only with one of them."
        )


_ACCESSORS: list[SettingsAccessor[Any]] = []


class SettingsAccessor[S]:
    """This process's one `S`, read from the environment on the first call and kept.

    An object built and dropped on its own schedule, such as a client in a `Holder`, reads `S()`
    when it is built, so the object and its settings share one lifecycle.
    """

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
    for accessor in _ACCESSORS:
        accessor.set(None)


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
    def _internal_reads_have_their_principal(self) -> Self:
        require_live_refresh_principal(self.live_refresh_principal)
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
