"""Environment-driven settings for presentation-mcp."""

from __future__ import annotations

import ipaddress
import re
from typing import Self
from urllib.parse import urlsplit

from common.service.settings import (
    BaseServiceSettings,
    SettingsAccessor,
    blank_is_unset,
    require_live_refresh_principal,
    site_origin,
)
from pydantic import Field, SecretStr, field_validator, model_validator

# Letters, digits, and hyphens in dot-separated labels. The origin goes into a
# Content-Security-Policy source list, where a space, `;`, quote, or `*` would
# change the policy.
_HOSTNAME = re.compile(r"[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*")


def _is_host(host: str | None) -> bool:
    """Whether `host` (brackets already stripped) is a plain hostname or an
    IPv6 literal."""
    if not host:
        return False
    if _HOSTNAME.fullmatch(host):
        return True
    try:
        ipaddress.IPv6Address(host)
    except ValueError:
        return False
    return "%" not in host


def _is_browser_url(url: str) -> bool:
    """Whether `url` is an absolute `http(s)` URL with a hostname (letters,
    digits, hyphens, and dots) or bracketed IPv6 literal, a port from 1 to
    65535 where it has one, and nothing a stylesheet path cannot be appended
    to: no query, fragment, credentials, whitespace, or control character.
    `urlsplit` drops tabs and newlines before parsing, so the raw string is
    checked for them first.
    """
    if any(char.isspace() or not char.isprintable() for char in url):
        return False
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme in ("http", "https")
        and _is_host(parts.hostname)
        and (port is None or 1 <= port <= 65535)
        and "@" not in parts.netloc
        and "?" not in url
        and "#" not in url
    )


class Settings(BaseServiceSettings):
    """presentation-mcp config: the shared base fields plus the apis presentation surface it wraps.

    `dfo_apis_url` is the base URL of apis, which mounts
    `/api/presentation/*` alongside its other surfaces on the same host.

    The `upstream_*` fields bound `PlatformAssembler`'s retry loop, mirroring
    data-mcp's own `UpstreamClient` settings (see `data_mcp.settings.Settings`
    for the call-budget rationale behind these defaults).

    `max_schema_version` is the admission bound `server.py`'s startup lifespan
    compares the platform's `release()` `schema_version` against.
    `presentation_release_required` decides what the lifespan does on any
    startup admission failure -- the platform is unreachable, its release
    fails admission, its tool schemas fail to assemble, or the frame store
    fails to install (see `frame_store_bucket` below). `True` (the default,
    and what every deployment runs) retries an unreachable platform before
    startup finishes: the first retry waits `release_retry_base_s`, each
    later one doubles the wait up to `release_retry_max_s`, and no fetch
    starts after `release_startup_deadline_s`. Any failure left at that
    point fails startup and exits the process. The 90 s default sits inside
    Cloud Run's default 240 s startup probe, since the port opens only once
    startup finishes. `False`, for local development and tests, fetches the
    release once and on any failure leaves the server tool-less with
    `/healthz` reporting `degraded` until it restarts.

    `frame_store_bucket` names the same GCS bucket `analysis_mcp.settings.Settings`'s
    own field of the same name points at, since this service
    seeds no frame. It writes two kinds of mint record: a bare read's
    (`common.materialisation.rendering.record_bare_read`) and the record of the pair a
    frame refresh moved a frame to (`presentation_mcp.assembler.refusals._record_moved_pair`).
    `None` (the default)
    leaves this service relying on running alongside analysis-mcp in the
    harness's process (`harness.server`, the only deployment topology this
    service ships with), or on the frame-store holder's lazy in-memory
    default when it is not.

    `frame_store_verify_content_version` names the same env var
    `analysis_mcp.settings.Settings`'s own field reads, since both services'
    lifespans can install the frame store (see `data_mcp.settings.Settings`'s
    own field of the same name for the ownership rule) and must agree on
    whether the check runs. Set `True` with no `analysis_mcp` in this
    process (a standalone deployment of this service), `server.py`'s
    lifespan install fails with `ContentVersionDeriverUnregistered` (only
    `analysis_mcp` registers a deriver), and that failure runs through
    `presentation_release_required` like every other startup admission
    failure.

    `datasets_first_party_principal` is the principal apis grants `publish`
    to, sent as the `x-dfo-principal` header (`client.PRINCIPAL_HEADER`) on
    a component create and revise that the harness makes for a Studio
    conversation (`Caller.FIRST_PARTY`). apis spends one unit of a per-caller daily card allowance
    on a create or
    revise and exempts a principal holding the publish grant, so Studio's
    writes spend none. An external caller's write never carries it
    (`client.PlatformAssembler._card_write_headers`). No other apis route this
    service calls reads this principal. It must equal
    whatever the apis deployment's own `DATASETS_FIRST_PARTY_PRINCIPAL` env
    var holds. The two are separate deployments, and nothing keeps them in
    sync but a deployer setting the same value on both. `None` (the default,
    including a blank env value) sends no header, so Studio's cards spend the
    allowance of the address dfo-apis sees.

    `dfo_caller_principal` (`DFO_CALLER_PRINCIPAL`) is the secret dfo-apis
    shares with the website, the same value analysis-mcp reads. An external
    caller's component create or revise whose request the website named as
    `x-dfo-caller: ip:<digest>` carries it beside that caller
    (`x-dfo-caller-principal`, `x-dfo-caller`), so dfo-apis counts the card
    against that client's allowance. Unset or blank, or for a caller named any
    other way, the write carries neither header, and dfo-apis counts it against
    the address it sees for this service, one allowance every such caller shares.
    It also keys the write token of a content-keyed create, the public `chart`'s
    (`assembler.content_key`), so the same create draws the same chart and no
    one without it can derive the token that revises it. A deployment, one with
    `presentation_release_required` set, refuses to start without it, since the
    public `chart` cannot draw a chart without the key. With
    `presentation_release_required` unset (local development and tests) it may
    be unset, and a content-keyed create then raises.

    `live_refresh_principal` (`LIVE_REFRESH_PRINCIPAL`) is the principal apis grants
    `refresh`, the value `harness.settings.Settings` reads from the same env var, since
    the harness runs this service in its process. `rebuild_lost_frames` sends it to
    `POST /api/datasets/frames/refresh` for a lost `spec_` frame whose rows a newest read
    would not hold (`client.PlatformAssembler._refreshed`). Unset or blank, such a frame
    refuses `rendering_not_recorded`. It is also the principal proof of every
    `/internal/presentation/*` read (`client.PlatformAssembler.request`): the catalogue
    `release()` reads with `v2_presentation_enabled`, and with `v2_components_enabled` a
    component's drawing and a version's frame view. With either flag on, an unset or blank
    value fails Settings construction, and so startup.

    `dfo_site_origin` (`DFO_SITE_ORIGIN`) is the website's public origin, the value
    `data_mcp.settings.Settings` reads from the same env var. A reply that names a stored
    component by link puts the link on it. Unset, the reply names the component's id alone:
    `dfo_apis_url` is an internal address no caller can open.

    `presentation_public_url` is the URL at which this service's routes are
    reachable from a browser, mount path included: the harness serves them
    under `/mcp/presentation`, so a deployment sets it to its
    public `https` URL plus `/mcp/presentation` (infra sets it on the Cloud Run
    service; `just dev` and its siblings pass
    `http://localhost:$PORT/mcp/presentation`).
    Every view's payload names its theme stylesheet as
    `<presentation_public_url>/theme-<hash>.css` (`theme.theme_url`), and the
    renderer's CSP admits that URL's origin (`theme.renderer_csp`). There is no
    default: any address a default could name is unreachable from some
    browser, and a view whose stylesheet cannot load renders unstyled without
    an error. `PRESENTATION_PUBLIC_URL` unset, blank, or not an absolute
    `http(s)` URL with a host, and with no query, fragment, or credentials,
    fails Settings construction, and so startup (`settings`).

    `chart_render_timeout_s` is how long a write_component or
    describe_component result waits for its chart image from the worker
    process (`chart_worker.ChartWorker`) before it goes without one. A
    render inside `chart_image`'s limits took at most 105 ms on an Apple M5 Pro.
    `chart_worker_warm` starts the worker process and loads its fonts at
    startup, and again after a render kills an overrunning worker, so the
    next render waits for neither. The test suites turn it off: most of
    their servers never draw a chart and each start costs about 0.3 s of CPU.
    """

    dfo_apis_url: str = "http://localhost:8083"
    v2_presentation_enabled: bool = False
    v2_components_enabled: bool = False
    upstream_connect_timeout_s: float = 5.0
    upstream_read_timeout_s: float = 50.0
    upstream_retry_budget_s: float = 120.0
    upstream_max_attempts: int = 3
    upstream_backoff_base_s: float = 1.0
    max_schema_version: int = 1
    presentation_release_required: bool = True
    release_retry_base_s: float = 1.0
    release_retry_max_s: float = 60.0
    release_startup_deadline_s: float = 90.0
    frame_store_bucket: str | None = None
    frame_store_verify_content_version: bool = False
    datasets_first_party_principal: str | None = None
    dfo_caller_principal: SecretStr | None = None
    live_refresh_principal: SecretStr | None = None
    dfo_site_origin: str | None = None
    presentation_public_url: str = Field(default="", validate_default=True)
    chart_render_timeout_s: float = 2.0
    chart_worker_warm: bool = True

    # A blank env value means "unconfigured", as in
    # `BaseServiceSettings._blank_mcp_token_is_unset`: an env file that sets
    # `DATASETS_FIRST_PARTY_PRINCIPAL=` (present but empty) degrades like an absent
    # variable, and sends no empty header that apis would refuse as a
    # non-matching principal.
    _blank_principal_is_unset = field_validator(
        "datasets_first_party_principal",
        "dfo_caller_principal",
        "live_refresh_principal",
        mode="before",
    )(blank_is_unset)

    _site_origin_is_an_origin = field_validator("dfo_site_origin", mode="before")(site_origin)

    @model_validator(mode="after")
    def _first_party_reads_have_their_principal(self) -> Self:
        require_live_refresh_principal(
            self.live_refresh_principal,
            flags={
                "V2_PRESENTATION_ENABLED": self.v2_presentation_enabled,
                "V2_COMPONENTS_ENABLED": self.v2_components_enabled,
            },
        )
        return self

    @model_validator(mode="after")
    def _deployment_keys_its_charts(self) -> Self:
        """Refuse a deployment with no `DFO_CALLER_PRINCIPAL` at startup: the public
        `chart` keys its write tokens with it, and fails every call without it."""
        if self.presentation_release_required and self.dfo_caller_principal is None:
            msg = (
                "DFO_CALLER_PRINCIPAL must be set when PRESENTATION_RELEASE_REQUIRED is on: "
                "the public chart tool derives each chart's write token from a key made "
                "from it. Infra mounts it on the Cloud Run service. A local run sets it "
                "to any non-blank value, or sets PRESENTATION_RELEASE_REQUIRED=false."
            )
            raise ValueError(msg)
        return self

    @field_validator("presentation_public_url")
    @classmethod
    def _public_url_is_an_absolute_http_url(cls, value: str) -> str:
        """Refuse an unset, blank, or malformed `PRESENTATION_PUBLIC_URL`
        loudly at startup: a view whose theme URL a browser cannot resolve
        renders unstyled with no error to point at.
        """
        url = value.strip()
        if _is_browser_url(url):
            return url
        problem = f"got {url!r}" if url else "it is not set"
        raise ValueError(
            "PRESENTATION_PUBLIC_URL must be the absolute http(s) URL at which a "
            "browser reaches presentation-mcp, mount path included, e.g. "
            f"https://<host>/mcp/presentation ({problem}). The Cloud Run "
            "service must set it (infra owns that config); `just dev` sets it for a local run."
        )


# This process's presentation-mcp `Settings`, read from the environment on the first
# call. Importing presentation-mcp reads no settings, so a process that never calls its
# tools (the planner eval, which serves only data-mcp and analysis-mcp) runs without
# `PRESENTATION_PUBLIC_URL`. The server's lifespan calls it at startup, so a deployment
# missing a required value fails to start.
settings = SettingsAccessor(Settings)
