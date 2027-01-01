"""Assembly of the live server's planner. Only this module knows which implementation is behind the
workflow's `PlannerModel`.
"""

from __future__ import annotations

import logging
from typing import Any

from common.apis.auth import apis_auth_provider, mints_tokens
from common.apis.client import LiveApisClient

from harness.agents.host.adapter import PlannerAdapter
from harness.agents.models.settings import AgentSettings
from harness.agents.planner.entry_ends import PlannerAdapterError
from harness.cards.units.place_options import ApisPlaceOptions
from harness.graph.interfaces import PlannerModel
from harness.pipeline.stated_scope import (
    ApisStatedScopeReader,
    StatedScopeReader,
    apis_stated_scope_reader,
)
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.settings import Settings
from harness.turn.conversation.withdrawals import ApisWithdrawals

logger = logging.getLogger(__name__)


def build_planner(
    *,
    settings: Settings,
    agent_settings: AgentSettings,
    surface: ToolSurface,
    stated_scope: StatedScopeReader | None = None,
) -> PlannerAdapter:
    """Pass the `surface` the `execute` node uses, so that the two compile against one set of
    schemas, read once. With no `stated_scope`, no provider scope is read from the user's words.
    """
    return PlannerAdapter(
        settings=settings,
        agent_settings=agent_settings,
        surface=surface,
        stated_scope=stated_scope,
    )


async def probe_readers(client: LiveApisClient) -> None:
    """Make one read under each service grant, so that an instance dfo-apis would refuse does not
    start. The reads name their routes themselves, since dfo-apis' public description does not
    have to list an internal one.
    """
    await client.read_stated_scopes(texts=["total ODA"])
    await client.check_refresh_grant()
    await client.check_mounted_routes()


async def check_api_readers(settings: Settings) -> None:
    async with LiveApisClient(
        base_url=settings.dfo_apis_url,
        auth=apis_auth_provider(base_url=settings.dfo_apis_url),
        datasets_principal=settings.datasets_first_party_principal,
        live_refresh_principal=settings.live_refresh_principal,
        read_timeout_s=5.0,
        max_attempts=2,
    ) as client:
        await probe_readers(client)


def build_stated_scope_reader(settings: Settings) -> ApisStatedScopeReader:
    """Build it once for the process, and call `aclose` at shutdown, since it has a connection pool.

    The route takes a Google ID token or `DATASETS_FIRST_PARTY_PRINCIPAL`. With neither, the process
    refuses to start, so that it does not fail each plan.
    """
    principal = settings.datasets_first_party_principal
    if not principal and not mints_tokens():
        raise RuntimeError(
            "DATASETS_FIRST_PARTY_PRINCIPAL is unset and APIS_SERVICE_ACCOUNT names no "
            "account: the planner's first-party stated-scope read needs one of them"
        )
    return apis_stated_scope_reader(
        base_url=settings.dfo_apis_url,
        first_party_principal=principal,
    )


def build_place_options_reader(settings: Settings) -> ApisPlaceOptions:
    """Build it once for the process, and call `aclose` at shutdown, since it has a connection pool."""
    return ApisPlaceOptions(base_url=settings.dfo_apis_url)


def build_withdrawals_reader(settings: Settings) -> ApisWithdrawals:
    """Build it once for the process, and call `aclose` at shutdown, since it has a connection pool."""
    return ApisWithdrawals(base_url=settings.dfo_apis_url)


def handing_back_planner_failures(planner: PlannerModel) -> PlannerModel:
    """`planner`, answering a draft or revision it cannot finish with a refusal. The agent then
    answers with what it can, and a `switch` offers the plan unchanged. The failure is logged in
    full.
    """
    return _HandingBackFailures(planner)


class _HandingBackFailures:
    def __init__(self, planner: PlannerModel) -> None:
        self._planner = planner

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        try:
            return await self._planner(**kwargs)
        except PlannerAdapterError as exc:
            return _handed_back(exc)

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        try:
            return await self._planner.revise(**kwargs)
        except PlannerAdapterError as exc:
            return _handed_back(exc)


def _handed_back(exc: PlannerAdapterError) -> dict[str, Any]:
    logger.error("planner failed; handing the reason back to the orchestrator: %s", exc)
    return {"refused": {"text": str(exc), "code": exc.refusal.get("code")}}


__all__ = [
    "build_planner",
    "build_stated_scope_reader",
    "check_api_readers",
    "handing_back_planner_failures",
    "probe_readers",
]
