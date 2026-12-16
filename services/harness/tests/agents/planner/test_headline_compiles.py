"""Calculations over Search's recorded answers, each proposed, discovered with no
fresh search and compiled against data-mcp's and analysis-mcp's schemas."""

from __future__ import annotations

from typing import Any, cast

from analysis_mcp.server import mcp as analysis_mcp
from data_mcp.server import mcp as data_mcp
from harness.agents.host.surface import child_executor
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.results import Outcome
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.discover_source import build_discover_source
from harness.pipeline.translation.mechanical import build_translation
from harness.plan.checks.references import AnswerMode
from harness.plan.search.answer import block_source
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import PIN_SOURCES_SLOT
from harness.plan.terms.workflow import Workflow

from ...support.agents.decision_drafts import drafts
from ...support.agents.planner_agent import (
    _SHARE,
    _SUM_BLOCKS,
    _US_MULTILATERAL,
    _US_TOTAL,
    DecisionFactory,
    _dac_countries,
    _FakeToolContext,
    _pins,
    _SearchRefused,
    _share,
    compiles_among,
    show_parts,
)
from ...support.agents.planner_tools import call_planner_tool, planner_tools


async def _compiled(ctx: _FakeToolContext) -> Workflow:
    """The plan `ctx` holds, each input discovered from its pin with no call to Search,
    translated and compiled against data-mcp's and analysis-mcp's schemas."""
    plan = load_plan(ctx.state)
    assert plan is not None
    refused = _SearchRefused()
    discover_source = build_discover_source(surface=cast(ToolSurface, refused))
    pins = dict(_pins(ctx))
    for requirement_id in pins:
        found = await discover_source(requirement_id=requirement_id, state=ctx.state)
        assert found["status"] == "definite", (requirement_id, found)
    assert refused.calls == []
    shown = PIN_SOURCES_SLOT.read(ctx.state)
    discovered = {
        rid: block_source(
            cast(Any, shown[spec_id].spec_block(spec_id)), definition=shown[spec_id].definition
        )
        for rid, spec_id in pins.items()
        if spec_id is not None
    }
    tools = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    compiled = compile_plan(
        plan=plan,
        translation=build_translation(plan, {rid: s.spec_id for rid, s in discovered.items()}),
        schemas={tool.name: tool for tool in tools},
        discovered=discovered,
    )
    assert compiled.workflow is not None, compiled.issues
    return compiled.workflow


def _retrievals(workflow: Workflow) -> dict[str, str]:
    """The spec_id each requirement's retrieval reads, by requirement id."""
    steps = {step.id: step for step in workflow.steps}
    read = {}
    for binding in workflow.evidence_bindings:
        step = steps[binding.step_id]
        if step.tool.name == "get_data":
            assert step.args["spec_id"] == binding.spec_id, step
            read[binding.requirement_id] = binding.spec_id
    return read


def _tool_names(workflow: Workflow) -> list[str]:
    return [f"{step.tool.server}.{step.tool.name}" for step in workflow.steps]


async def test_the_share_of_us_oda_going_to_multilaterals_compiles_on_each_rows_own_scope(
    decision: DecisionFactory,
) -> None:
    """ "What share of US ODA goes to multilaterals": DAC1 multilateral ODA, read in
    the searched words, over the DAC1 total Search counts by default, both on one
    part, as dfo-apis's offline engine answered them. Counting the total on the
    multilateral row would divide one series by itself, so each side keeps its own
    provider row with nothing compiled, and the plan compiles to two retrievals,
    each on its own pin, and a share of one over the other."""
    blocks = {"first": _US_MULTILATERAL, "second": _US_TOTAL}
    ctx = _FakeToolContext()
    show_parts(ctx, *blocks.values())

    # Route 5 compiles a total moved onto another DAC1 row (`compiles_among`).
    result = await call_planner_tool(
        planner_tools(surface=compiles_among())["propose_plan"],
        question="What share of US ODA goes to multilaterals?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            *(_dac_countries(rid, block) for rid, block in blocks.items()),
            _share("first", "second"),
        ],
        tool_context=ctx,
    )
    assert result["outcome"] == Outcome.OK.value, result

    workflow = await _compiled(ctx)

    multilateral, total = (block["spec_id"] for block in blocks.values())
    assert multilateral != total
    assert multilateral == _SUM_BLOCKS["dac_countries_multilateral"]["spec_id"]
    assert _retrievals(workflow) == {"first": multilateral, "second": total}
    assert _tool_names(workflow) == [
        "data-mcp.get_data",
        "data-mcp.get_data",
        "analysis-mcp.share_of",
    ]
    assert workflow.terminal_steps == (_SHARE,)
