"""The turn's edges (`EDGES`), the graph built over its nodes (`turn_graph`),
and the Studio turn's graph with every node built (`studio_graph`).

`harness.graph` describes the turn the edges make and what they guarantee.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import FunctionType, MappingProxyType
from typing import Any

from pydantic_ai.models import Model

from harness.agents.host.events import GraphEvent
from harness.agents.orchestrator.agent import Orchestrator
from harness.graph.interfaces import PlannerModel
from harness.graph.nodes import planning
from harness.graph.nodes.approve import approve_node
from harness.graph.nodes.execute import execute_node
from harness.graph.nodes.orchestrate import CarriedSource, ask_node, orchestrate_node
from harness.graph.nodes.plan_done import plan_done_node
from harness.graph.nodes.resume import run_resumer
from harness.graph.nodes.seed import chip_fetch, seed_node
from harness.graph.nodes.session_title import WriteTitle
from harness.graph.nodes.switch import switch_node
from harness.pipeline.early_mint import EarlyMints
from harness.pipeline.execution.completion import ResultPublisher
from harness.pipeline.execution.ledger import RunLedger
from harness.pipeline.execution.records import FetchSeriesStats, LabelRefs
from harness.pipeline.execution.statistics import default_fetch_series_stats, default_label_refs
from harness.pipeline.stated_scope import (
    StatedScopeReader,
    settle_stated_scope_read,
    take_finished_stated_scope_read,
)
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.turn.executor import Executor
from harness.turn.loop import END, Graph
from harness.turn.node import Next, Node, NodeCtx, Pause

# The node every turn opens at.
START = "seed"

# The node each edge `(node, label)` reaches. A node with one way on leaves
# along `next`.
EDGES: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("seed", "next"): "orchestrate",
        ("orchestrate", "plan"): "plan_start",
        ("orchestrate", "ask"): "ask",
        ("orchestrate", "answered"): END,
        ("ask", "next"): "orchestrate",
        ("plan_start", "next"): "planner",
        ("planner", "ok"): "approve",
        ("planner", "pending_refusal"): "approve",
        ("planner", "refused"): "plan_done",
        ("planner", "new_question"): END,
        ("approve", "approved"): "execute",
        ("approve", "amend"): "planner",
        ("approve", "switch"): "switch",
        ("switch", "offer"): "approve",
        ("execute", "replan"): "planner",
        ("execute", "reapprove"): "approve",
        ("execute", "ok"): "plan_done",
        ("plan_done", "next"): "orchestrate",
    }
)


def turn_graph(nodes: Mapping[str, Node[GraphEvent]]) -> Graph[GraphEvent]:
    """The turn's graph over `nodes`, by name, with `EDGES` between them.

    Each node that pauses the turn or ends it first takes the read of the
    turn's words `seed` started (`_settling`), so the state that pause or end
    writes holds that read's licence for the turn's close to keep; every other
    boundary stores the read once it has finished.

    Raises:
        ValueError: An edge joins a node `nodes` lacks.
    """
    return Graph(
        start=START,
        nodes={name: _settling(name, node) for name, node in nodes.items()},
        edges=EDGES,
    )


def _settling(name: str, node: Node[GraphEvent]) -> Node[GraphEvent]:
    """`node`, named `name`, awaiting the pending read of the turn's words and
    writing its outcome into the node's state
    (`harness.pipeline.stated_scope.settle_stated_scope_read`) whenever it
    pauses or leaves along an edge to `END`. On any other edge it takes the
    read only where it has finished, so the boundary stores it."""
    ending = frozenset(
        label for (source, label), to in EDGES.items() if source == name and to == END
    )

    async def settled(ctx: NodeCtx[GraphEvent], result: Next | Pause) -> Next | Pause:
        if isinstance(result, Pause) or result.label in ending:
            await settle_stated_scope_read(ctx.state)
        else:
            take_finished_stated_scope_read(ctx.state)
        return result

    async def run(ctx: NodeCtx[GraphEvent], node_input: Any) -> Next | Pause:
        return await settled(ctx, await node.run(ctx, node_input))

    resume = node.resume
    if resume is None:
        return Node(run=run, stop_edges=node.stop_edges)

    async def resumed(
        ctx: NodeCtx[GraphEvent], node_input: Any, answer: dict[str, Any]
    ) -> Next | Pause:
        return await settled(ctx, await resume(ctx, node_input, answer))

    return Node(run=run, resume=resumed, stop_edges=node.stop_edges)


def studio_graph(
    *,
    planner: PlannerModel,
    orchestrator: Orchestrator,
    model: Callable[[], Model],
    carried: CarriedSource,
    tools: Sequence[FunctionType],
    executor: Executor,
    tool_surface: ToolSurface | None,
    definition_surface: ToolSurface,
    publisher: ResultPublisher | None,
    run_ledger: RunLedger,
    max_concurrent_steps: int = 4,
    fetch_series_stats: FetchSeriesStats = default_fetch_series_stats,
    label_refs: LabelRefs = default_label_refs,
    early_mints: EarlyMints | None = None,
    stated_scope: StatedScopeReader | None = None,
    write_title: WriteTitle | None = None,
) -> Graph[GraphEvent]:
    """The Studio turn's graph (`turn_graph`) with every node built.

    `orchestrate` runs `orchestrator` on the model `model` builds for each
    run, with `tools`, the functions the agent is built on, among which
    `seed` finds the `fetch` a chip's data comes through (`chip_fetch`).
    A `full` turn's orchestrator reads its carried conversation from `carried`.
    `planner` drafts plans at `planner` and revises them at `switch`.
    `executor` is the recorder the nodes' own calls run through.
    `tool_surface` is the servers `execute` runs an approved workflow
    against; with `None`, `execute` refuses and `seed` carries no run on.
    `run_ledger` keeps every run `execute` starts, and `seed` carries on the
    unfinished ones (`harness.graph.nodes.resume`). `publisher` publishes each
    run's derived results with their replay recipes before it completes
    (`harness.pipeline.execution.completion`); with `None`, a run with a
    derived result never completes. `definition_surface` reaches the data-mcp
    `seed` resolves each seed's identity again through, and that `switch` and
    the chip post a switched scope choice through. `max_concurrent_steps`,
    `fetch_series_stats` and `label_refs` are
    `harness.pipeline.execution.entry.execute_approved_plan`'s keywords of
    those names. `early_mints` starts each card's retrievals when `approve`
    offers it (`harness.pipeline.early_mint`); with `None` nothing is fetched
    before approval. `stated_scope` reads the user's words, a read `seed`
    starts as it opens the turn
    (`harness.pipeline.stated_scope.start_stated_scope_read`); with `None`
    none is read there. `write_title` writes the session's title beside
    `orchestrate`'s first run; with `None` none is written.
    """
    nodes: dict[str, Node[GraphEvent]] = {
        "seed": seed_node(
            executor=executor,
            definition_surface=definition_surface,
            fetch=chip_fetch(list(tools)),
            stated_scope=stated_scope,
            resume=run_resumer(
                run_ledger=run_ledger,
                publisher=publisher,
                executor=executor,
                tool_surface=tool_surface,
                max_concurrent_steps=max_concurrent_steps,
                fetch_series_stats=fetch_series_stats,
                label_refs=label_refs,
            ),
        ),
        "orchestrate": orchestrate_node(
            orchestrator=orchestrator, model=model, carried=carried, write_title=write_title
        ),
        "ask": ask_node(definition_surface=definition_surface),
        "plan_start": planning.plan_start,
        "planner": planning.planner_node(planner=planner),
        "approve": approve_node(early_mints=early_mints),
        "switch": switch_node(planner=planner, definition_surface=definition_surface),
        "execute": execute_node(
            tool_surface=tool_surface,
            run_ledger=run_ledger,
            publisher=publisher,
            max_concurrent_steps=max_concurrent_steps,
            fetch_series_stats=fetch_series_stats,
            label_refs=label_refs,
        ),
        "plan_done": plan_done_node(executor=executor, run_ledger=run_ledger),
    }
    return turn_graph(nodes)
