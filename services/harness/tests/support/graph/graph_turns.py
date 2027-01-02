from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from google.genai import types
from harness.agents.orchestrator.agent import Orchestrator
from harness.graph.nodes.orchestrate import ask_node, orchestrate_node
from harness.graph.nodes.resume import ResumeRuns
from harness.graph.nodes.seed import Fetch, seed_node
from harness.graph.workflow import EDGES, START
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.turn.events import NodeDone, TurnEvent
from harness.turn.executor import Executor
from harness.turn.loop import END, Graph
from harness.turn.node import Next, Node, NodeCtx, TurnKey
from harness.turn.slots.keys import ORCHESTRATOR_SPECS_KEY
from testkit.harness.data_mcp_definitions import DataMcpDefinitions
from testkit.harness.scripted_genai import Request
from testkit.harness.scripted_tools import no_executor
from testkit.harness.turn_driver import ScriptedModels

GIVEN = "given"


def given(
    *, specs: Mapping[str, Any] | None = None, state: Mapping[str, Any] | None = None
) -> Node:
    async def run(ctx: NodeCtx, node_input: Any) -> Next:
        del node_input
        ctx.state[ORCHESTRATOR_SPECS_KEY] = {
            **ctx.state[ORCHESTRATOR_SPECS_KEY],
            **json.loads(json.dumps(dict(specs or {}))),
        }
        ctx.state.update(json.loads(json.dumps(dict(state or {}))))
        return Next("next")

    return Node(run=run)


class _NoCarried:
    def history(self, key: TurnKey) -> None:
        return None

    def reset(self, key: TurnKey, reason: str) -> None:
        return None


no_carried = _NoCarried()


def opening_nodes(
    orchestrator: Orchestrator,
    models: ScriptedModels,
    *,
    executor: Executor = no_executor,
    definition_surface: ToolSurface | None = None,
    fetch: Fetch | None = None,
    resume: ResumeRuns | None = None,
) -> dict[str, Node]:
    """`seed`, `orchestrate` and `ask`. `seed` resolves seeds, and `ask` re-reads a unit answer's
    parts, through `definition_surface`, by default a data-mcp over a Search that serves nothing.
    """
    surface = definition_surface or DataMcpDefinitions()
    return {
        "seed": seed_node(
            executor=executor,
            definition_surface=surface,
            resume=resume,
            fetch=fetch,
        ),
        "orchestrate": orchestrate_node(
            orchestrator=orchestrator, model=models.orchestrator_model, carried=no_carried
        ),
        "ask": ask_node(definition_surface=surface),
    }


def opening_graph(nodes: Mapping[str, Node], *, before: Node | None = None) -> Graph:
    """A graph over `nodes` with the edges of `EDGES` that leave them. With `before`, the turn opens
    at it, as `GIVEN`.
    """
    edges = {
        (source, label): target if target == END or target in nodes else END
        for (source, label), target in EDGES.items()
        if source in nodes
    }
    every = dict(nodes)
    start = START
    if before is not None:
        every[GIVEN] = before
        edges[(GIVEN, "next")] = START
        start = GIVEN
    return Graph(start=start, nodes=every, edges=edges)


def visited(events: list[TurnEvent]) -> list[str]:
    return [event.node for event in events if isinstance(event, NodeDone) and event.node != GIVEN]


_HANDED_BACK_TO = frozenset({"plan", "ask_user"})


def agent_read(request: Request) -> str:
    return "\n".join(
        _part_text(part) for content in request.content_list for part in content.parts or []
    )


def _part_text(part: types.Part) -> str:
    response = part.function_response
    if response is not None and response.name in _HANDED_BACK_TO:
        return hand_back_text(response.response or {})
    return part.text or ""


def hand_back_text(result: Mapping[str, Any]) -> str:
    if "result" not in result:
        return ""
    fields = {key: value for key, value in result.items() if key not in ("result", "plan_record")}
    lines = [str(result["result"])]
    if fields:
        lines.append(json.dumps(fields))
    if "plan_record" in result:
        lines.append(str(result["plan_record"]))
    return "\n".join(lines)
