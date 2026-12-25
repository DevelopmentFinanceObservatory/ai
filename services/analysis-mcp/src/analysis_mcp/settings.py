"""Environment-driven settings for analysis-mcp."""

from __future__ import annotations

from typing import Self

from common.service.settings import (
    FrameServiceSettings,
    SettingsAccessor,
    blank_is_unset,
    require_live_refresh_principal,
)
from pydantic import SecretStr, field_validator, model_validator


class Settings(FrameServiceSettings):
    """analysis-mcp config: the shared frame-service fields, plus the fixture-store
    seeding flag, the frame store and dfo-apis' analysis runner.

    `seed_fixture_frames` gates `analysis_mcp.frames.seed.seed_fixture_store`
    in `server.py`'s lifespan. It defaults to off because production has no use
    for development-finance fixture data. Set `SEED_FIXTURE_FRAMES=true` for
    local development or an eval run against a live analysis-mcp instance.

    `max_frame_rows` (`common.service.settings.FrameServiceSettings`, shared with
    data-mcp and presentation-mcp) is the most rows read of a `/v2` dataset version
    (`analysis_mcp.derive.sources`). dfo-apis' analysis runner reads its own frames.

    `frame_store_bucket` names the GCS bucket the materialisation store
    persists to; `None` (the default) selects the in-process store, which
    loses its frames on restart. Set it on a deployment only once the bucket's
    lifecycle rule, which bounds retention and is provisioned in `infra`,
    exists: without it a durable store's objects accumulate indefinitely.

    `frame_store_verify_content_version` gates the durable store's
    re-derivation check on every read (`GcsMaterialisationStore`'s
    `verify_content_version_on_read`). It defaults to off because it costs a
    full content_version recompute per read. `data_mcp.settings.Settings`
    reads the same env var into the same field name, since either service's
    lifespan may install the shared store.

    `dfo_apis_url` is the base URL of dfo-apis, whose analysis runner
    (`POST /api/datasets/analysis`) computes every verb and `resolve_anchor`
    (`analysis_mcp.runner.client`). `analysis_runner_timeout_s` bounds one
    runner call; it sits above the runner's own 120 s run limit, so the
    runner's `timeout` refusal arrives first. `derived_read_timeout_s` bounds
    one read of a frame the runner stored (`read_derived_manifest`,
    `read_derived_file`); a read computes nothing, so a stalled dfo-apis fails
    it in seconds.

    `dfo_caller_principal` (`DFO_CALLER_PRINCIPAL`) is the secret dfo-apis shares
    with the website. Every call carries it beside an `ip:<digest>` or
    `user:<digest>` caller the website named, or a harness `conversation:` caller
    (`common.service.caller.vouched_caller_headers`). dfo-apis counts an `ip:` or
    `user:` caller. A `conversation:` caller is logged as Studio and counted
    against this service's address. Unset or blank, no caller is sent.

    `live_refresh_principal` (`LIVE_REFRESH_PRINCIPAL`) is the Datasets principal proof
    holding the `refresh` grant, the one the harness process presents to apis' refresh and
    render routes. Every `/internal/` call carries it, the typed node read among them
    (`common.apis.client.live_refresh_headers`). `v2_graph_enabled` turns that read on, so
    with it on an unset or blank value fails Settings construction, and so startup.
    """

    seed_fixture_frames: bool = False
    frame_store_bucket: str | None = None
    frame_store_verify_content_version: bool = False
    dfo_apis_url: str = "http://localhost:8083"
    v2_graph_enabled: bool = False
    analysis_runner_timeout_s: float = 130.0
    derived_read_timeout_s: float = 15.0
    dfo_caller_principal: SecretStr | None = None
    live_refresh_principal: SecretStr | None = None

    _blank_principal_is_unset = field_validator(
        "dfo_caller_principal", "live_refresh_principal", mode="before"
    )(blank_is_unset)

    @model_validator(mode="after")
    def _typed_graph_has_its_principal(self) -> Self:
        require_live_refresh_principal(
            self.live_refresh_principal, flags={"V2_GRAPH_ENABLED": self.v2_graph_enabled}
        )
        return self


# This process's `Settings`, read from the environment on the first call.
settings = SettingsAccessor(Settings)
