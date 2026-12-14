"""Assembly of the planner adapter for the live server.

The one place that knows which implementation stands behind the workflow's
`PlannerModel`: the minimal planner and its translation, behind
`harness.agents.host.adapter.PlannerAdapter`. `harness.server.create_app` calls this.
"""

from __future__ import annotations

import logging
from typing import Any

from presentation_mcp.settings import settings as presentation_settings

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


def build_stated_scope_reader(settings: Settings) -> ApisStatedScopeReader:
    """The reader of dfo-apis' stated-scope route at `settings.dfo_apis_url`
    (`DFO_APIS_URL`), or its first-party route when `settings.search_reads_v2_answer`.
    Build it once for the process and close it at shutdown
    (`ApisStatedScopeReader.aclose`), since it holds a connection pool.

    The first-party route needs `DATASETS_FIRST_PARTY_PRINCIPAL`; without it the
    process refuses to start rather than failing each plan."""
    if not settings.search_reads_v2_answer:
        return apis_stated_scope_reader(base_url=settings.dfo_apis_url)
    principal = presentation_settings().datasets_first_party_principal
    if not principal:
        raise RuntimeError(
            "SEARCH_READS_V2_ANSWER is on but DATASETS_FIRST_PARTY_PRINCIPAL is unset: "
            "the first-party stated-scope read needs the publish principal"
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


__all__ = ["build_planner", "build_stated_scope_reader", "handing_back_planner_failures"]
