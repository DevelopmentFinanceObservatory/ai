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
    apis is one FastAPI app serving both `/api/search/*` (always
    mounted) and `/api/datasets/*` (gated by apis' own
    `DFO_DATASETS_SURFACE` flag, default off) on the same host, whether
    that is port 8083 in local dev or one internal Cloud Run URL in
    deployment, so one field covers both. The `SEARCH_PREFIX` /
    `DATASETS_PREFIX` split happens at the path level in `client.py`, not
    here.

    `dfo_site_origin` is the website's public origin, scheme and host only, read
    from `DFO_SITE_ORIGIN`. The artifact links this service hands to models and
    MCP clients (`artifact_resource._link_document`) sit on it: the website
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
    in the call (the definition read, entity resolution, the mint POST, the operation
    poll, the re-mint definition write, the frame store read and write, the frame fetch,
    the statistics fetch) takes its bound from what remains of it, and a wait that runs
    out becomes a typed refusal or a degraded digest. The local work between those
    waits (hashing, Parquet parsing, rendering) is unbounded and runs in the reserves
    the waits leave. The default, 165s, sits 15s under the harness's 180s
    `call_timeout_s` for `get_data` (`harness.pipeline.surface.capabilities`).
    `operation_poll_interval_s` is the fallback wait between poll attempts: apis'
    own poll route names a pacing interval (`retry_after_ms`) only on the initial 202
    response, never on a later `pending`/`running` poll (`OperationEnvelope.retry_after_ms`'s
    own docstring), so every poll after the first falls back to
    this fixed interval, itself still clamped to what remains of the call deadline.

    Every float field below that bounds a wait must be finite and positive: a
    non-finite or non-positive value would leave the wait it bounds either
    unbounded or unable to run at all. `operation_poll_interval_s` additionally
    floors at 0.5s, since a shorter fallback interval would spin the poll loop
    against apis' own poll door. `get_data_deadline_s` must exceed the direct
    budget's `pre_mint_reserve_s` (50s), which pre-mint work leaves for the mint and
    what follows it, and caps at 170s, 10s under the harness's own 180s
    `call_timeout_s` for `get_data` (`harness.pipeline.surface.capabilities`),
    so the deadline this service enforces always fires before the harness's own call
    timeout would.
    `upstream_backoff_base_s` is not itself a wait bound but a multiplier
    `client.py` feeds into `random.uniform(0, upstream_backoff_base_s * 2 ** (attempt - 1))`:
    zero is a legitimate "retry immediately, no backoff"
    configuration there, so it only has to stay finite and non-negative.

    `external_mint_concurrency` caps the upstream mints this process holds for
    `get_data` calls under `EXTERNAL_CALL_BUDGET`, the budget the combined server sets
    for outside callers (`data_mcp.get_data.ledger`). A mint is held from its admission
    until apis answers it, or for apis' 120s synchronous mint timeout when the POST was
    sent and the call stopped waiting first, since apis keeps running the mint after
    the client leaves. A call that finds every slot held waits up to 5 s for one
    (`data_mcp.get_data.mint._MINT_SLOT_WAIT_S`), taking freed slots in arrival order, and
    otherwise refuses `service_unavailable`. The cap is per process, so a deployment of
    N harness instances holds at most N times it in outside mints, each one of the four
    mint slots an apis instance has. At the default of 1 a second mint waits up to that
    same wait while the held POST is open, and refuses once it is not. The harness's
    in-process calls are not counted.

    `external_mint_waiters` caps the outside calls that wait on a mint at once, per
    process, whether queued for a slot or joining an open POST of their own request; a
    call that finds that many waiting refuses `service_unavailable` at once. Each waiting call holds one of the combined server's in-flight slots
    (`harness.settings.Settings.combined_mcp_max_in_flight`, default 16) for up to the
    5 s wait, so without a cap one held mint and 15 waiters would refuse every
    `search`, resource read and skill read for that long. The default of 4 keeps 11 of
    the 16 slots for other calls while one mint is held.

    `search_sends_conversation_context` gates the parsed input's `user_message`
    and `carried_entries`, and the `/v2` answer route's `context`, and is on by default.

    `get_data_reads_v2_versions` (`GET_DATA_READS_V2_VERSIONS`), off by default,
    sends a `get_data` call that asks for the stored dataset as it stands (no
    `scope`, `stat_vars`, `breakdown`, `place_types` or `without_party_totals`, and
    not a background mint) to dfo-apis' `/v2` version routes
    (`data_mcp.get_data.version_path`) in place of the `/api/datasets` mint. Off,
    every call mints through `/api/datasets` as before.

    `search_reads_v2_answer` (`SEARCH_READS_V2_ANSWER`), off by default, sends the
    `search` tool's parts to dfo-apis' `POST /v2/search/resolve` and renders the digest
    from the `/v2` answer (`data_mcp.search.tool`). The answer names `/v2` dataset ids,
    which only the `/v2` version routes read, so the setting requires
    `get_data_reads_v2_versions` and Settings construction, and so startup, fails
    without it. The harness reads a setting of the same name, so one variable moves both.

    `dfo_caller_principal` (`DFO_CALLER_PRINCIPAL`) is the secret dfo-apis shares
    with the website. Every dfo-apis call carries it beside an `ip:<digest>` or
    `user:<digest>` caller the website named, or a harness `conversation:` caller
    (`common.service.caller.vouched_caller_headers`). dfo-apis spends an `ip:` or `user:` caller's pin
    allowance on `export_data`, and logs each caller's reads. A `conversation:`
    caller is logged as Studio and counted against this service's address. Unset
    or blank, no caller is sent.
    """

    dfo_apis_url: str = "http://localhost:8083"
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
    operation_poll_interval_s: float = Field(default=2.0, ge=0.5, allow_inf_nan=False)
    external_mint_concurrency: int = Field(default=1, ge=1)
    external_mint_waiters: int = Field(default=4, ge=0)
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

    get_data_reads_v2_versions: bool = Field(
        default=False,
        description=(
            "Whether a `get_data` call for the stored dataset as it stands reads the "
            "latest version through dfo-apis' /v2 version routes (the version request, "
            "then its Parquet file) in place of the /api/datasets mint. Calls with "
            "scope, sum, breakdown, place types, party-total cuts or a background "
            "admission mint through /api/datasets either way."
        ),
    )

    search_reads_v2_answer: bool = Field(
        default=False,
        description=(
            "Whether `search` asks dfo-apis' /v2 answer route and renders its digest "
            "from the /v2 answer in place of the /api/search/resolve envelope. Requires "
            "`get_data_reads_v2_versions`."
        ),
    )

    dfo_caller_principal: SecretStr | None = None

    _blank_principal_is_unset = field_validator("dfo_caller_principal", mode="before")(
        blank_is_unset
    )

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

    @model_validator(mode="after")
    def _v2_answer_needs_v2_versions(self) -> Self:
        if self.search_reads_v2_answer and not self.get_data_reads_v2_versions:
            raise ValueError(
                "SEARCH_READS_V2_ANSWER is on but GET_DATA_READS_V2_VERSIONS is off: the "
                "/v2 answer names datasets that only the /v2 version routes read, so "
                "get_data could not fetch them. Turn both on, or neither."
            )
        return self


# This process's `Settings`, read from the environment on the first call.
settings = SettingsAccessor(Settings)
