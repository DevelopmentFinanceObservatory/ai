"""Tests for the planner the adapter builds with translation attached, and `harness.agents`.

Each planner test reads the planner from the model's side, through the first request
that a scripted google-genai client (`ScriptedGenai`) receives from it. Whether the
planner's model acts on the `translation` verdict `propose_plan` returns is a
semantic judgement, which no test here covers.
"""

from __future__ import annotations

from typing import Any

import pytest
import translator.tool as translator_tool
from compiler.surface import FixtureSurface, McpSurface, ToolCallResult, ToolSurface
from data_mcp import resolution
from harness.agents import build_tool_surface
from harness.planner_adapter import PlannerAdapter
from harness.settings import Settings
from harness.wiring import build_planner
from planner.settings import AgentSettings
from translator import discovery

from .planner_host import PlannerHarness
from .scripted_genai import Request, ScriptedGenai, call_part, reply, text_part


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate these tests from agent models set in the ambient environment."""
    monkeypatch.delenv("PLANNER_MODEL_NAME", raising=False)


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
    text, which the planner is told once to follow with a tool call before it ends
    the entry."""
    scripted.replies.extend([reply(text_part("No plan.")), reply(text_part("No plan."))])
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

    build_planner(settings=Settings(), surface=FixtureSurface(schemas=[]))

    assert built["resolve_entities"] is discovery.graph_resolve
    assert built["anchor_read"] is translator_tool.read_within_entry
    # `graph_resolve` reads `data_mcp.resolution` when called, so the conftest's
    # stand-in for the graph answers here.
    outcomes = await discovery.graph_resolve({"names": ["Kenya"]})
    assert outcomes == {"names": {"Kenya": resolution.NotFound(near_matches=[])}}


async def test_the_planner_declares_plan_without_a_tool_for_translation() -> None:
    """Translation runs inside `plan`, so the model is declared no `translate` tool."""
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
    """Covers the branch that reads `AgentSettings` when no settings are passed."""
    scripted = ScriptedGenai([])

    assert (await _first_request(_adapter(scripted), scripted)).model == "gemini-4-hydrogen"


def test_build_tool_surface_covers_data_and_analysis_mcp_by_name() -> None:
    """Both, because a plan retrieves before it computes. Building it opens no connection."""
    settings = Settings(
        data_mcp_url="https://data-mcp.internal",
        analysis_mcp_url="https://analysis-mcp.internal",
        mcp_api_token="test-token",
    )

    surface = build_tool_surface(settings=settings)

    assert isinstance(surface, McpSurface)
    # Reads the private mapping because `list_tools()` is the only public
    # alternative and it connects to each server, which is the opposite of
    # what this asserts.
    assert surface._sources == {
        "data-mcp": "https://data-mcp.internal",
        "analysis-mcp": "https://analysis-mcp.internal",
    }
