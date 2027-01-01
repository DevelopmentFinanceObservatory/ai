from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from harness.agents.orchestrator.agent import Orchestrator
from harness.graph.interfaces import PlannerModel
from harness.graph.nodes import planning
from harness.graph.nodes.approve import approve_node
from harness.graph.nodes.execute import execute_node
from harness.graph.nodes.plan_done import plan_done_node
from harness.graph.nodes.resume import run_resumer
from harness.graph.nodes.switch import switch_node
from harness.pipeline.early_mint import EarlyMints
from harness.pipeline.execution.completion import ResultPublisher
from harness.pipeline.execution.ledger import RunLedger
from harness.pipeline.execution.statistics import default_label_refs
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.turn.executor import Executor
from harness.turn.node import Node
from testkit.harness.data_mcp_definitions import DataMcpDefinitions
from testkit.harness.scripted import ScriptedPlannerModel, scripted_publish_result
from testkit.harness.scripted_plan import scripted_fetch_series_stats
from testkit.harness.turn_driver import ScriptedModels, SegmentRun, TurnDriver

from .graph_turns import opening_nodes


def approve_answer(revision: object, *, at: datetime | None = None) -> dict[str, Any]:
    return {"approved": revision, "at": (at or datetime.now(UTC)).isoformat()}


def plan_nodes(
    orchestrator: Orchestrator,
    models: ScriptedModels,
    *,
    run_ledger: RunLedger,
    tool_surface: ToolSurface | None,
    executor: Executor,
    planner: PlannerModel | None = None,
    publisher: ResultPublisher | None = scripted_publish_result,
    early_mints: EarlyMints | None = None,
    definition_surface: ToolSurface | None = None,
) -> dict[str, Node]:
    """Every node a plan call passes through. `definition_surface` resolves seeds and switches, by
    default a data-mcp over a Search that serves nothing.
    """
    planner = planner or ScriptedPlannerModel()
    definition_surface = definition_surface or DataMcpDefinitions()
    resume = run_resumer(
        run_ledger=run_ledger,
        publisher=publisher,
        executor=executor,
        tool_surface=tool_surface,
        max_concurrent_steps=4,
        fetch_series_stats=scripted_fetch_series_stats,
        label_refs=default_label_refs,
    )
    return {
        **opening_nodes(
            orchestrator,
            models,
            executor=executor,
            definition_surface=definition_surface,
            resume=resume,
        ),
        "plan_start": planning.plan_start,
        "planner": planning.planner_node(planner=planner),
        "approve": approve_node(early_mints=early_mints),
        "switch": switch_node(planner=planner, definition_surface=definition_surface),
        "execute": execute_node(
            tool_surface=tool_surface,
            run_ledger=run_ledger,
            publisher=publisher,
            max_concurrent_steps=4,
            fetch_series_stats=scripted_fetch_series_stats,
            label_refs=default_label_refs,
        ),
        "plan_done": plan_done_node(executor=executor, run_ledger=run_ledger),
    }


async def approve_turn(driver: TurnDriver, message: str, *, turn_index: int = 1) -> SegmentRun:
    paused = await driver.turn(message, turn_index=turn_index)
    card = paused.pause
    assert card.kind == "approve", card
    return await driver.answer(approve_answer(card.payload["revision"]), to=card)
