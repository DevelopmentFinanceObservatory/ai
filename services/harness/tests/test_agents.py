"""Tests for the planner the adapter builds with translation attached, and `harness.agents`.

Each planner test reads the planner from the model's side, through the first request
that a scripted google-genai client (`ScriptedGenai`) receives from it. Whether the
planner's model acts on the `translation` verdict `propose_plan` returns is a
semantic judgement, which no test here covers.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import translator.tool as translator_tool
from compiler.parent_surface import ParentSurface
from compiler.surface import FixtureSurface, ToolCallResult, ToolSurface
from data_mcp import resolution
from harness.agents import build_studio_surface, studio_deadlines
from harness.planner_adapter import PlannerAdapter
from harness.settings import Settings
from planner.settings import AgentSettings
from translator import discovery

from .planner_host import PlannerHarness
from .planner_tools import call_planner_tool
from .scripted_genai import Request, ScriptedGenai, reply, text_part


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate these tests from agent models and deadlines set in the ambient environment."""
    for var in ("PLANNER_MODEL_NAME", "MCP_CALL_TIMEOUT_S", "MCP_LIST_TIMEOUT_S"):
        monkeypatch.delenv(var, raising=False)


def _adapter(
    scripted: ScriptedGenai,
    surface: ToolSurface | None = None,
    agent_settings: AgentSettings | None = None,
) -> PlannerAdapter:
    """The adapter over `surface` (an empty fixture surface by default), its model
    calls answered by `scripted`."""
    return PlannerAdapter(
        settings=Settings(),
        agent_settings=agent_settings,
        surface=surface if surface is not None else FixtureSurface(schemas=[]),
        client=scripted.client,
    )


async def _first_request(
    adapter: PlannerAdapter, scripted: ScriptedGenai, harness: PlannerHarness | None = None
) -> Request:
    """The first request the planner `adapter` makes of its model, answered with
    text, which ends the entry."""
    scripted.replies.append(reply(text_part("No plan.")))
    await (harness or PlannerHarness()).run(adapter, question="kenya debt", readings=[])
    return scripted.requests[0]


def _declared(request: Request) -> list[str]:
    """The names of the tools `request` declares, in order."""
    return [
        declaration.name or ""
        for tool in request.generate_config.tools or []
        for declaration in tool.function_declarations or []
    ]


async def test_the_served_translation_resolves_through_the_graph_and_reads_the_newest_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The planner's translation takes the real resolve door and newest-year read, the
    two `evals/planner_entry` replaces through `build_translate`'s keywords."""
    built: dict[str, Any] = {}
    real_core = translator_tool.build_translator_core

    def spy(**kwargs: Any) -> Any:
        built.update(kwargs)
        return real_core(**kwargs)

    monkeypatch.setattr(translator_tool, "build_translator_core", spy)

    _adapter(ScriptedGenai([]))

    assert built["resolve_entities"] is discovery.graph_resolve
    assert built["anchor_read"] is translator_tool.read_within_entry
    # `graph_resolve` reads `data_mcp.resolution` when called, so the conftest's
    # stand-in for the graph answers here.
    outcomes = await discovery.graph_resolve({"names": ["Kenya"]})
    assert outcomes == {"names": {"Kenya": resolution.NotFound(near_matches=[])}}


async def test_creates_a_planner_whose_propose_plan_translates_without_a_tool_of_its_own() -> None:
    """Translation runs inside `propose_plan`, so the model is declared no `translate` tool."""
    scripted = ScriptedGenai([])
    harness = PlannerHarness()

    names = _declared(await _first_request(_adapter(scripted), scripted, harness))

    assert "propose_plan" in names
    assert "translate" not in names
    assert any(record.agent == "planner" for record in await harness.records())


async def test_the_planner_reads_skills_through_the_surface_translation_gets() -> None:
    surface = FixtureSurface(
        schemas=[],
        responses={"get_skill": ToolCallResult(is_error=False, text="# DFO FAQ\n")},
    )
    scripted = ScriptedGenai([])
    adapter = _adapter(scripted, surface)
    request = await _first_request(adapter, scripted)
    tools = {spec.name: spec for spec in adapter._specs}

    answer = await call_planner_tool(
        tools["get_skill"],
        skill_id="dfo-faq",
        tool_context=SimpleNamespace(state={}, records=[], function_call_id=None),
    )

    assert answer == "# DFO FAQ\n"
    assert "get_skill" in _declared(request)
    assert "`get_skill`" in str(request.generate_config.system_instruction)


async def test_the_planner_runs_the_model_its_setting_pins() -> None:
    scripted = ScriptedGenai([])
    adapter = _adapter(scripted, agent_settings=AgentSettings(planner_model_name="gemini-planner"))

    assert (await _first_request(adapter, scripted)).model == "gemini-planner"


async def test_defaults_to_the_pinned_model() -> None:
    """Covers the branch that reads `AgentSettings` when no settings are passed."""
    scripted = ScriptedGenai([])

    assert (await _first_request(_adapter(scripted), scripted)).model == "gemini-4-hydrogen"


def test_the_studio_surface_covers_data_and_analysis_mcp_by_name() -> None:
    """Both, because a plan retrieves before it computes. Building it opens no connection."""
    surface = build_studio_surface(settings=Settings())

    assert isinstance(surface, ParentSurface)
    # Reads the private mapping because `list_tools()` is the only public
    # alternative and it calls each server.
    assert list(surface._servers) == ["data-mcp", "analysis-mcp"]


def test_a_studio_call_carries_its_capability_row_else_the_configured_default() -> None:
    """`get_data`, `search` and `describe` carry their pinned rows. An analysis-mcp
    verb and a presentation-mcp tool have no row, so the configured default covers
    them; a listing carries the configured listing deadline."""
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
        "aggregate": 42.0,
        "write_component": 42.0,
    }
    assert deadlines.list_timeout_s == 7.0
    # The surface carries the same deadlines the served request path reads.
    assert surface._call_timeouts == deadlines.call_timeouts
    assert surface._default_call_timeout_s == 42.0
    assert surface._list_timeout_s == 7.0
