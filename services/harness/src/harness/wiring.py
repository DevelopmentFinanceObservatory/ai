"""Assembly of the planner adapter for the live server.

The one place that knows which implementation stands behind the workflow's
`PlannerModel`: the minimal planner and its translation, behind
`harness.agents.host.adapter.PlannerAdapter`. `harness.server.create_app` calls this.
"""

from __future__ import annotations

import logging
from typing import Any

from common.apis.auth import apis_auth_provider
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

logger = logging.getLogger(__name__)


def build_planner(
    *,
    settings: Settings,
    agent_settings: AgentSettings,
    surface: ToolSurface,
    stated_scope: StatedScopeReader | None = None,
) -> PlannerAdapter:
    """The planner adapter: the minimal planner with the translation from
    `harness.agents.planner.translate.tool.build_translate` run on each of its
    `plan` calls, adapted by `PlannerAdapter`, on the model and thinking level
    `agent_settings` names. `surface` is the tool surface the
    translation discovers on, the pipeline checks against, and the planner's
    `get_skill` calls through. Pass the one `harness.server.create_app` already
    built for the `execute` node, so the two compile against one set of schemas,
    read once.
    `stated_scope` is the reader a `plan` call reads the provider scope the
    user's words state through (`build_stated_scope_reader`); `None` reads none.
    """
    return PlannerAdapter(
        settings=settings,
        agent_settings=agent_settings,
        surface=surface,
        stated_scope=stated_scope,
    )


_VERSION = "/internal/presentation/datasets/{id}/versions/{cv}"
_REQUIRED_READS = {
    "/internal/graph/nodes": "getTypedNodes",
    "/internal/graph/names": "resolveTypedNames",
    "/internal/graph/codes": "resolveTypedCodes",
    "/internal/search/catalogue": "getSearchCatalogue",
    "/internal/search/stated-scope": "readStatedScope",
    "/internal/presentation/catalogue": "getPresentationCatalogue",
    "/internal/presentation/components/{id}/drawing": "getComponentDrawing",
    f"{_VERSION}/drawing": "getVersionDrawing",
    f"{_VERSION}/reference": "getSavedFrameReference",
    f"{_VERSION}/recipe": "getSavedRecipe",
}


async def probe_readers(client: LiveApisClient) -> None:
    """Check the operations this deployment mounts, then exercise both service grants."""
    path = "/v2/openapi.json"
    document = (await client.request("GET", path, route=path)).json()
    paths = document.get("paths") if isinstance(document, dict) else None
    if not isinstance(paths, dict):
        raise RuntimeError("The API returned no mounted routes at /v2/openapi.json")
    for route, operation in _REQUIRED_READS.items():
        method = "post" if operation == "readStatedScope" else "get"
        item = paths.get(route)
        offered = item.get(method) if isinstance(item, dict) else None
        if not isinstance(offered, dict) or offered.get("operationId") != operation:
            raise RuntimeError(f"The assistant needs {operation} at {method.upper()} {route}")
    await client.read_stated_scopes(texts=["total ODA"])
    await client.check_refresh_grant()


async def check_api_readers(settings: Settings) -> None:
    if settings.api_readers.native:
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
    """The reader of dfo-apis' first-party stated-scope route at `settings.dfo_apis_url`
    (`DFO_APIS_URL`). Build it once for the process and close it at shutdown
    (`ApisStatedScopeReader.aclose`), since it holds a connection pool.

    The first-party route needs `DATASETS_FIRST_PARTY_PRINCIPAL`; without it the
    process refuses to start rather than failing each plan."""
    principal = settings.datasets_first_party_principal
    if not principal:
        raise RuntimeError(
            "DATASETS_FIRST_PARTY_PRINCIPAL is unset: the planner's first-party "
            "stated-scope read needs the publish principal"
        )
    return apis_stated_scope_reader(
        base_url=settings.dfo_apis_url,
        first_party_principal=principal,
        first_party=True,
    )


def build_place_options_reader(settings: Settings) -> ApisPlaceOptions:
    """The reader of the places a Studio card's roles can change to, from
    dfo-apis at `settings.dfo_apis_url` (`DFO_APIS_URL`). Build it once for the
    process and close it at shutdown (`ApisPlaceOptions.aclose`), since it holds a
    connection pool."""
    return ApisPlaceOptions(base_url=settings.dfo_apis_url)


def handing_back_planner_failures(planner: PlannerModel) -> PlannerModel:
    """`planner`, answering a draft or a revision it cannot finish (`PlannerAdapterError`)
    with a refusal instead of raising. The planner node then takes its "refused"
    route and `plan_done` hands the reason back to the agent, which answers
    with what it can; the `switch` node offers the plan unchanged. The refusal
    states the failure's code, which words the failed step the user sees. The
    failure is logged in full."""
    return _HandingBackFailures(planner)


class _HandingBackFailures:
    """The `PlannerModel` `handing_back_planner_failures` returns."""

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
    """The refusal a `PlannerAdapterError` is answered with, logged in full."""
    logger.error("planner failed; handing the reason back to the orchestrator: %s", exc)
    return {"refused": {"text": str(exc), "code": exc.refusal.get("code")}}


__all__ = [
    "build_planner",
    "build_stated_scope_reader",
    "check_api_readers",
    "handing_back_planner_failures",
    "probe_readers",
]
