"""Graph run builders: manifest surfaces, plan turns and the pause kinds they resume."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.materialisation.frame_ref import FrameRef
from harness.pipeline.early_mint import EarlyMints
from harness.pipeline.execution.completion import ResultPublisher
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.turn.events import NodeDone, TurnEvent, TurnFailed
from harness.turn.slots.keys import APPROVE_PAUSE
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted import scripted_publish_result
from testkit.harness.scripted_genai import ScriptedGenai, reply, text_part
from testkit.harness.scripted_tools import plan_call, scripted_orchestrator
from testkit.harness.turn_driver import CONVERSATION, SegmentRun, TurnDriver, scripted_models

from .graph_turns import opening_graph
from .plan_cards import ScriptedExecutor
from .plan_turns import plan_nodes

_BRIEF = "kenya debt"


# The pause kind of each pause a turn here answers, by the interrupt a test names.
PAUSE_KINDS = {APPROVE_PAUSE: "approve", "planner_ask": "planner_ask"}


class PlanTurn:
    """One conversation's plan turn on the turn loop: `driver` runs its
    segments, and `last` is the segment that ran last."""

    def __init__(self, driver: TurnDriver) -> None:
        self.driver = driver
        self.last: SegmentRun | None = None

    async def run(self, segment: Any) -> list[TurnEvent]:
        """Await `segment`, keep it as `last`, and return its events. A node
        that raised fails the turn, and its error is raised here."""
        self.last = await segment
        failed = [event for event in self.last.events if isinstance(event, TurnFailed)]
        if failed:
            raise failed[-1].error
        return self.last.events


def plan_runner(
    engine: AsyncEngine,
    planner: Any,
    *,
    tool_surface: Any = None,
    executor: Any = None,
    early_mints: EarlyMints | None = None,
    conversation_id: str = CONVERSATION,
    publisher: ResultPublisher = scripted_publish_result,
) -> tuple[PlanTurn, ScriptedGenai]:
    """The plan path whose agent hands `_BRIEF` to `planner` and then answers
    in plain text, in conversation `conversation_id`, and the agent's
    scripted client; `tool_surface` runs the approved plan, and with `None`
    `execute` refuses; its derived results are published through `publisher`."""
    models = scripted_models(
        orchestrator=[reply(plan_call(_BRIEF)), *(reply(text_part("done")) for _ in range(4))]
    )
    executor = executor or ScriptedExecutor()
    nodes = plan_nodes(
        scripted_orchestrator(executor=executor),
        models,
        run_ledger=InMemoryRunLedger(),
        tool_surface=tool_surface,
        executor=executor,
        planner=planner,
        early_mints=early_mints,
        publisher=publisher,
    )
    driver = TurnDriver(engine, graph=opening_graph(nodes), conversation_id=conversation_id)
    return PlanTurn(driver), models.orchestrator


async def start_graph(turn: PlanTurn) -> list[TurnEvent]:
    """Run the turn that asks for a plan."""
    return await turn.run(turn.driver.turn(_BRIEF))


async def resume(turn: PlanTurn, interrupt_id: str, response: dict[str, Any]) -> list[TurnEvent]:
    """Answer the pause the turn holds, of the kind `interrupt_id` names, with `response`."""
    assert turn.last is not None
    pause = turn.last.pause
    assert pause.kind == PAUSE_KINDS[interrupt_id], pause.kind
    return await turn.run(turn.driver.answer(response, to=pause))


def output_of(events: list[TurnEvent], node: str) -> Any:
    outputs = [
        event.output
        for event in events
        if isinstance(event, NodeDone) and event.node == node and event.output is not None
    ]
    return outputs[-1] if outputs else None


class ManifestSurface:
    """Answers `retrieval_manifest` with `manifest` for the one frame it holds."""

    def __init__(self, frame: FrameRef, manifest: dict[str, Any]) -> None:
        self.frame = frame
        self.manifest = manifest

    def retrieval_manifest(self, *, frame_ref: Mapping[str, str | None]) -> dict[str, Any] | None:
        return self.manifest if frame_ref == self.frame.model_dump() else None
