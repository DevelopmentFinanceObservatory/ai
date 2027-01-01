"""Each planner test reads the first request a scripted client receives."""

from __future__ import annotations

from typing import Any

import harness.agents.planner.translate.tool as translator_tool
import pytest
from data_mcp.upstream import resolution
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.surface import build_studio_surface, studio_deadlines
from harness.agents.models.settings import AgentSettings
from harness.agents.planner.translate import core
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import FixtureSurface, ToolCallResult, ToolSurface
from harness.pipeline.translation.discovery import definitions
from harness.settings import Settings
from harness.wiring import build_planner
from testkit.env import clean_env
from testkit.harness.scripted_genai import Request, ScriptedGenai, call_part, reply, text_part

from ...support.agents.planner_host import PlannerHarness

_clean_env = clean_env(("PLANNER_MODEL_NAME", "MCP_CALL_TIMEOUT_S", "MCP_LIST_TIMEOUT_S"))


def _adapter(
    scripted: ScriptedGenai,
    surface: ToolSurface | None = None,
    agent_settings: AgentSettings | None = None,
) -> PlannerAdapter:
    return PlannerAdapter(
        settings=Settings(),
        agent_settings=agent_settings if agent_settings is not None else AgentSettings(),
        surface=surface if surface is not None else FixtureSurface(schemas=[]),
        client=scripted.client,
    )


async def _first_request(
    adapter: PlannerAdapter, scripted: ScriptedGenai, harness: PlannerHarness | None = None
) -> Request:
    scripted.replies.extend([reply(text_part("No plan.")), reply(text_part("No plan."))])
    await (harness or PlannerHarness()).run(adapter, question="kenya debt", readings=[])
    return scripted.requests[0]


def _declared(request: Request) -> list[str]:
    return [
        declaration.name or ""
        for tool in request.generate_config.tools or []
        for declaration in tool.function_declarations or []
    ]


async def test_the_served_translation_resolves_through_the_graph_and_reads_the_newest_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The planner-entry eval replaces these two through `build_translate`'s keywords."""
    built: dict[str, Any] = {}
    real_core = core.build_translator_core

    def spy(**kwargs: Any) -> Any:
        built.update(kwargs)
        return real_core(**kwargs)

    monkeypatch.setattr(translator_tool, "build_translator_core", spy)

    build_planner(
        settings=Settings(), agent_settings=AgentSettings(), surface=FixtureSurface(schemas=[])
    )

    assert built["resolve_entities"] is definitions.graph_resolve
    assert built["anchor_read"] is core.read_within_entry
    # `graph_resolve` reads `data_mcp.upstream.resolution` when called, so the conftest's stand-in
    # answers here.
    outcomes = await definitions.graph_resolve({"names": ["Kenya"]})
    assert outcomes == {"names": {"Kenya": resolution.NotFound(near_matches=[])}}


async def test_the_planner_declares_plan_without_a_tool_for_translation() -> None:
    """Translation runs inside `plan`."""
    scripted = ScriptedGenai([])
    harness = PlannerHarness()

    names = _declared(await _first_request(_adapter(scripted), scripted, harness))

    assert "plan" in names
    assert "translate" not in names
    assert any(record.agent == "planner" for record in await harness.records())


async def test_the_planner_reads_skills_through_the_surface_translation_gets() -> None:
    surface = FixtureSurface(
        schemas=[],
        responses={"get_skill": ToolCallResult(is_error=False, text="# DFO FAQ\n")},
    )
    scripted = ScriptedGenai(
        [
            reply(call_part("get_skill", {"skill_id": "dfo-faq"}, id="s1")),
            reply(text_part("No plan.")),
            reply(text_part("No plan.")),
        ]
    )

    await PlannerHarness().run(_adapter(scripted, surface), question="kenya debt", readings=[])

    first, second, _ = scripted.requests
    assert "get_skill" in _declared(first)
    assert "# DFO FAQ" in str(second.contents)


async def test_the_planner_runs_the_model_its_setting_pins() -> None:
    scripted = ScriptedGenai([])
    adapter = _adapter(scripted, agent_settings=AgentSettings(planner_model_name="gemini-planner"))

    assert (await _first_request(adapter, scripted)).model == "gemini-planner"


async def test_defaults_to_the_pinned_model() -> None:
    scripted = ScriptedGenai([])

    assert (await _first_request(_adapter(scripted), scripted)).model == "gemini-helium"


def test_the_studio_surface_covers_data_and_analysis_mcp_by_name() -> None:
    surface = build_studio_surface(settings=Settings())

    assert isinstance(surface, ParentSurface)
    assert list(surface._servers) == ["data-mcp", "analysis-mcp"]


def test_a_studio_call_carries_its_capability_row_else_the_configured_default() -> None:
    deadlines = studio_deadlines(settings=Settings(mcp_call_timeout_s=42.0, mcp_list_timeout_s=7.0))
    surface = build_studio_surface(
        settings=Settings(mcp_call_timeout_s=42.0, mcp_list_timeout_s=7.0)
    )

    assert {
        tool: deadlines.call_timeout_s(tool)
        for tool in ("get_data", "search", "describe", "aggregate", "write_component")
    } == {
        "get_data": 180.0,
        "search": 60.0,
        "describe": 30.0,
        "aggregate": 150.0,
        "write_component": 42.0,
    }
    assert deadlines.list_timeout_s == 7.0
    assert surface._call_timeouts == deadlines.call_timeouts
    assert surface._default_call_timeout_s == 42.0
    assert surface._list_timeout_s == 7.0
