"""Environment-driven settings for data-mcp."""

from __future__ import annotations

import os
from typing import Self
from urllib.parse import urlsplit

from common.service.settings import FrameServiceSettings, SettingsAccessor, blank_is_unset
from pydantic import Field, SecretStr, field_validator, model_validator

from data_mcp.definitions.caching import DEFAULT_MAX_ENTRIES
from data_mcp.upstream.deadline import DIRECT_CALL_BUDGET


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


class Settings(FrameServiceSettings):
    """Configuration for data-mcp, combining the shared base fields with the apis upstream settings it wraps.

    `dfo_apis_url` is the single base URL of apis, read from
    `DFO_APIS_URL` per BaseServiceSettings' case-insensitive env matching.
    apis is one FastAPI app serving every surface data-mcp calls on the same
    host, whether that is port 8083 in local dev or one internal Cloud Run
    URL in deployment, so one field covers all of them. The split between
    surfaces happens at the path level in `client.py`, not here.

    `dfo_site_origin` is the website's public origin, scheme and host only, read
    from `DFO_SITE_ORIGIN`. The download links this service hands to models and
    MCP clients (`export/version_file.py`) sit on it: the website
    proxies `/api/datasets/*` to dfo-apis with its own ID token, so a link there
    works for anyone who can reach the site, where dfo-apis itself answers only
    callers holding an ID token. This service's own fetches of those links stay
    on `dfo_apis_url` and never read this field. On Cloud Run (`K_SERVICE` set)
    an unset value fails Settings construction, and so startup. Off Cloud Run an
    unset value puts the links on `dfo_apis_url`, which the local
    `gcloud run services proxy` or a local dfo-apis answers without a token.

    The `upstream_*` fields bound `UpstreamClient`'s retry loop.
    `upstream_read_timeout_s` clears apis' 45s search safety net
    (`SEARCH_REQUEST_TIMEOUT_S`) with headroom, and `upstream_retry_budget_s`
    is the wall-clock ceiling for *all* attempts of one call rather than a
    per-attempt timeout.

    `definition_store_bucket` unset means `server.py`'s lifespan builds an
    in-memory definition store; set it to back the store with GCS.
    `definition_store_cache_max_entries` bounds the read cache `server.py`
    wraps either store in; the class default matches
    `data_mcp.definitions.caching.DEFAULT_MAX_ENTRIES`.

    `max_frame_rows` comes from `common.service.settings.FrameServiceSettings`, shared with
    analysis-mcp and presentation-mcp: this service bounds a fetched artifact's parse
    with it, from Parquet metadata alone, before any row is materialised, and the
    store read of a pair already held. `artifact_fetch_budget_s` caps the whole post-mint fetch step in
    `frames/register.py` (the link lookup and every GET against the link); the
    call deadline below can cut it shorter.

    `frame_store_bucket` names the same GCS bucket `analysis_mcp.settings.Settings`'s
    own field of the same name points at, since this service never seeds fixtures
    into the frame store and only reads and writes through `server.py`'s lifespan
    and `frames/register.py`. `None` (the default) leaves this service
    relying on running alongside analysis-mcp, or on the frame-store holder's
    own lazy in-memory default when it is not. Do not set this on a deployment
    before the bucket's own lifecycle rule exists: that rule bounds retention, is
    provisioned in `infra`, not here, and until it exists a durable store's
    objects accumulate indefinitely.

    `frame_store_verify_content_version` names the same env var
    `analysis_mcp.settings.Settings`'s own field reads, since both services'
    lifespans can install the frame store (`server.py`'s own ownership rule) and
    must agree on whether the check runs. With the flag on, a rendering's mint
    records the frame's own content_version in its trace
    (`data_mcp.frames.register._parse_and_register`), the value the check reads it
    against, and the store looks up the derivation function `analysis_mcp.frames.resolution` registers into
    `common.materialisation.content_version` at its own import time. A deployment
    that sets this flag without also running analysis-mcp has nothing registered
    to check against, and `server.py`'s lifespan refuses to start rather than
    install a store with the check silently disabled.

    `get_data_deadline_s` is the wall-clock deadline for one whole `get_data` call
    the harness makes in process, started at entry. How a call's deadline is shared
    out comes from the `data_mcp.upstream.deadline.CallBudget` its entry point set:
    `DIRECT_CALL_BUDGET` for the harness's in-process calls, which takes its deadline from
    this field, and `EXTERNAL_CALL_BUDGET` through the combined server, whose own 42s
    deadline and reserves are derived and explained in that module's own comment.
    Every network and storage wait
    in the call (the version request, the job read, the version read, the file reads,
    the frame store write) takes its bound from what remains of it, and a wait that runs
    out becomes a typed refusal or a degraded digest. The local work between those
    waits (hashing, Parquet parsing, rendering) is unbounded and runs in the reserves
    the waits leave. The default, 165s, sits 15s under the harness's 180s
    `call_timeout_s` for `get_data` (`harness.pipeline.surface.capabilities`).

    Every float field below that bounds a wait must be finite and positive: a
    non-finite or non-positive value would leave the wait it bounds either
    unbounded or unable to run at all. `get_data_deadline_s` must exceed the direct
    budget's `pre_mint_reserve_s` (50s), which pre-mint work leaves for the mint and
    what follows it, and caps at 170s, 10s under the harness's own 180s
    `call_timeout_s` for `get_data` (`harness.pipeline.surface.capabilities`),
    so the deadline this service enforces always fires before the harness's own call
    timeout would.
    `upstream_backoff_base_s` is not itself a wait bound but a multiplier
    (`common.http.retry_pause_s`): zero is a legitimate "retry immediately, no backoff"
    configuration there, so it only has to stay finite and non-negative.

    `search_sends_conversation_context` gates the parsed input's `user_message`
    and `carried_entries`, and the `/v2` answer route's `context`, and is on by default.

    `dfo_caller_principal` (`DFO_CALLER_PRINCIPAL`) is the secret dfo-apis shares
    with the website. Every dfo-apis call carries it beside an `ip:<digest>` or
    `user:<digest>` caller the website named, or a harness `conversation:` caller
    (`common.service.caller.vouched_caller_headers`). dfo-apis logs each caller's
    reads. A `conversation:` caller is logged as Studio and counted against this
    service's address. Unset or blank, no caller is sent.

    `live_refresh_principal` (`LIVE_REFRESH_PRINCIPAL`) is the Datasets principal proof
    holding the `refresh` grant, the one the harness process presents to apis' refresh and
    render routes. Every `/internal/` call carries it, the typed graph reads among them
    (`common.apis.client.live_refresh_headers`). Unset or blank, such a call is refused before it is sent.
    """

    dfo_apis_url: str = "http://localhost:8083"
    v2_graph_enabled: bool = False
    local_skills_enabled: bool = False
    dfo_site_origin: str | None = None
    upstream_connect_timeout_s: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    upstream_read_timeout_s: float = Field(default=50.0, gt=0, allow_inf_nan=False)
    upstream_retry_budget_s: float = Field(default=120.0, gt=0, allow_inf_nan=False)
    upstream_max_attempts: int = 3
    upstream_backoff_base_s: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    definition_store_bucket: str | None = None
    definition_store_cache_max_entries: int = DEFAULT_MAX_ENTRIES
    artifact_fetch_budget_s: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    frame_store_bucket: str | None = None
    frame_store_verify_content_version: bool = False
    get_data_deadline_s: float = Field(
        default=165.0,
        gt=DIRECT_CALL_BUDGET.pre_mint_reserve_s,
        le=170.0,
        allow_inf_nan=False,
    )
    search_sends_conversation_context: bool = Field(
        default=True,
        description=(
            "Whether `search` posts the conversation context its caller sends "
            "(`search_tool.SearchContext`: the user's message and the carried scope "
            "entries) to the Search API as the parsed input's `user_message` and "
            "`carried_entries`, so a later search keeps the scope choices the "
            "conversation settled, and to the `/v2` answer route as its `context`. "
            "Off, the context is read and dropped, and each "
            "search reads its parts alone."
        ),
    )

    dfo_caller_principal: SecretStr | None = None
    live_refresh_principal: SecretStr | None = None

    _blank_principal_is_unset = field_validator(
        "dfo_caller_principal", "live_refresh_principal", mode="before"
    )(blank_is_unset)

    @field_validator("dfo_site_origin", mode="before")
    @classmethod
    def _site_origin_is_an_origin(cls, value: object) -> object:
        """A blank value means unset; anything else must be an `http(s)` origin,
        returned without a trailing slash."""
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

    @model_validator(mode="after")
    def _site_origin_is_set_on_cloud_run(self) -> Self:
        if self.dfo_site_origin is None and os.environ.get("K_SERVICE"):
            raise ValueError(
                "DFO_SITE_ORIGIN must be set on Cloud Run (K_SERVICE is set): the "
                "artifact links handed to models would otherwise sit on the dfo-apis "
                "origin, which refuses callers without an ID token."
            )
        return self


# This process's `Settings`, read from the environment on the first call.
settings = SettingsAccessor(Settings)
