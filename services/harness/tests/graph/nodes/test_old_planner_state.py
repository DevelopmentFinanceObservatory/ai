"""Turns stored by the planner that proposed through `propose_plan`, resumed on the served planner.

Each fixture under `fixtures/old_planner_state` is a planner node's state and
transcript as that planner left them, captured from its last build: a turn paused
on its ask (`paused_on_ask.json`) and a turn that drafted a plan with no program
stored beside it (`plan_without_program.json`).
Nothing on the served path writes any of these shapes, so these fixtures are the
only source of them. The served adapter
resumes the first on the user's answer (`PlannerAdapter._run_planner`)
and opens a change of the second's plan from the plan as written
(`PlannerAdapter._prepare`). The searches and translation replay from the
task's recording in the planner-entry eval (`evals/src/evals/planner_entry`); the model is
scripted. No network.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from evals.planner_entry import entry, recordings, validate
from harness.agents.host import answers
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.decision_pick import decision_pick
from harness.agents.models.settings import AgentSettings
from harness.agents.planner.draft.program import load_program
from harness.agents.planner.tools import load_pending_ask
from harness.agents.planner.translate.tool import build_translate
from harness.cards.plan_card.display import decision_option_id
from harness.graph.nodes.planning import planner_node
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    current_earlier_blocks,
    current_recorded_identity,
    windowed_origins,
)
from harness.settings import Settings
from harness.turn.conversation.state import ConversationState
from harness.turn.node import Next, NodeCtx, StopScope
from harness.turn.slots.keys import ORCHESTRATOR_SPECS_KEY
from harness.turn.store import AgentRecord
from harness.turn.transcript import Transcript

from ...support.agents.planner_host import KEY
from ...support.agents.route5_wholes import route5_wholes

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "old_planner_state"

MALAWI_SPEC = "spec_5620a71d7e0ecac900dda6ef6fb85124"
# The ranking the served planner drafts on the stored task, top ten by default.
MALAWI_PROGRAM = {
    "steps": [
        {"id": "oda", "op": "read", "spec": MALAWI_SPEC, "to": "2024"},
        {"id": "top_donors", "op": "top_n", "of": "oda", "by": "donor", "ask": [0]},
    ]
}
# The program the old planner's stored plan projects to: its read and its ranking,
# with no year fixed.
OLD_PLAN_PROGRAM = {
    "reads": [{"id": "oda", "spec": MALAWI_SPEC}],
    "steps": [{"id": "top_donors", "op": "top_n", "ask": [0], "of": "oda", "by": "donor"}],
}
# The line of the served planner's brief before the program an entry changes.
PROGRAM_TO_CHANGE = "Program to change:"


class _Stored:
    """A planner node's turn as a fixture stores it, run on the served adapter."""

    def __init__(self, fixture: str) -> None:
        stored = json.loads((FIXTURES / fixture).read_text())
        self.stored = stored
        self.state: dict[str, Any] = stored["state"]
        self.ctx = NodeCtx[Any](
            key=KEY,
            inputs={"message": stored["records"][0]["body"]["text"]},
            state=self.state,
            transcript=Transcript([AgentRecord(**record) for record in stored["records"]]),
            emit=lambda event: None,
            stop=StopScope(),
        )
        self.model: Any = None
        self.adapter: PlannerAdapter | None = None
        self.surface: Any = None

    async def script(self, script: Sequence[Sequence[tuple[str, dict[str, Any]]]]) -> None:
        entry.quiet_logs()
        task = next(task for task in recordings.load_every_task() if task.id == self.stored["task"])
        recording = recordings.load_recording(task.recording_id)
        surface = entry.recorded_surface(recording, schemas=await validate.tool_schemas())
        translation = surface.translation
        # The recording's translation, which answers route 5's edits (`_conversation`).
        self.surface = translation
        self.model = validate.ScriptedModel(script)
        self.adapter = PlannerAdapter(
            settings=Settings(),
            agent_settings=AgentSettings(),
            surface=surface.tools,
            translate=build_translate(
                surface=translation,
                resolve_entities=translation.resolve_entities,
                anchor_read=entry.no_anchor_read,
                describe_nodes=translation.describe_nodes,
            ),
            client=self.model.client,
        )

    @contextlib.asynccontextmanager
    async def _conversation(self) -> AsyncIterator[None]:
        """The stored turn's conversation, with route 5 served from the recording's
        translation (`route5_wholes`)."""
        conversation = ConversationState(conversation_id=self.ctx.key.conversation_id)
        conversation.turn.specs = dict(self.state.get(ORCHESTRATOR_SPECS_KEY) or {})
        identities = current_recorded_identity.set(conversation.recorded_identity)
        blocks = current_earlier_blocks.set(conversation.earlier_blocks)
        try:
            async with route5_wholes(self.surface, self.state):
                yield
        finally:
            current_earlier_blocks.reset(blocks)
            current_recorded_identity.reset(identities)

    async def run(self, node_input: dict[str, Any]) -> Any:
        assert self.adapter is not None
        async with self._conversation():
            return await planner_node(planner=self.adapter).run(self.ctx, node_input)

    async def resume(self, answer: dict[str, Any]) -> Any:
        assert self.adapter is not None
        async with self._conversation():
            resume = planner_node(planner=self.adapter).resume
            assert resume is not None
            return await resume(self.ctx, self.stored["node_input"], answer)

    def brief(self, request: int = 0) -> str:
        return self.model.requests[request].contents[0].parts[0].text


@pytest.mark.parametrize("keep_question", [False, True], ids=["as-stored", "keep-question-held"])
async def test_a_turn_paused_on_the_old_planners_ask_resumes_on_the_served_planner(
    keep_question: bool,
) -> None:
    """The user's answer to the old planner's ask resumes the turn: the stored ask is
    read once and cleared, the served planner drafts from the question and the answer,
    and the plan lands for approval. A keep question an earlier build held beside the
    ask is cleared with it."""
    turn = _Stored("paused_on_ask.json")
    asked = load_pending_ask(turn.state)
    assert asked is not None
    question = turn.stored["pause"]["message"]
    if keep_question:
        turn.state[answers.PAUSED_KEEP_STATE_KEY] = {
            "asked_call_id": asked.call_id,
            "asked": [[MALAWI_SPEC, "published"]],
            "proposal": None,
        }
    await turn.script([[("plan", MALAWI_PROGRAM)]])

    done = await turn.resume({"answers": {"q1": {"kind": "text", "text": "Use 2024."}}})

    assert isinstance(done, Next) and done.label == "ok"
    plan = Plan.model_validate_json(turn.state["plan"])
    assert plan.status is PlanStatus.PENDING_APPROVAL
    assert load_pending_ask(turn.state) is None
    assert turn.state.get(answers.PAUSED_KEEP_STATE_KEY) is None
    assert load_program(turn.state, plan) is not None
    assert len(turn.model.requests) == 1
    assert question in turn.brief() and "Use 2024." in turn.brief()


async def test_an_amendment_of_the_old_planners_plan_redrafts_on_the_served_planner() -> None:
    """A change typed on the card of a plan the old planner wrote, which has no program
    stored, is drafted by the served planner from the program the plan projects to
    (`harness.agents.host.switch_outcome.program_of`), which the brief shows as the program to
    change; the program of the plan it lands is stored."""
    turn = _Stored("plan_without_program.json")
    prior = Plan.model_validate_json(turn.state["plan"])
    assert load_program(turn.state, prior) is None
    await turn.script([[("plan", MALAWI_PROGRAM)]])

    done = await turn.run(
        {"plan": prior.model_dump(mode="json"), "answer": {"amendment": "Use 2024."}}
    )

    assert isinstance(done, Next) and done.label == "ok"
    plan = Plan.model_validate_json(turn.state["plan"])
    assert plan.version > prior.version
    assert load_program(turn.state, plan) is not None
    brief = turn.brief()
    assert "Use 2024." in brief
    shown = brief.split(f"{PROGRAM_TO_CHANGE}\n", 1)[1].split("\n", 1)[0]
    assert json.loads(shown) == OLD_PLAN_PROGRAM


async def test_a_pick_on_the_old_planners_card_is_applied_on_the_served_planner() -> None:
    """A switch of the ranking's count on the card of a plan the old planner wrote is
    applied by the server, with no model call: the plan lands with the count picked."""
    turn = _Stored("plan_without_program.json")
    prior = Plan.model_validate_json(turn.state["plan"])
    assert load_program(turn.state, prior) is None
    switch = {"choice_id": "decision/top_n", "option_id": decision_option_id("5")}
    pick = decision_pick(
        prior,
        choice_id=switch["choice_id"],
        option_id=switch["option_id"],
        to_origin=windowed_origins(turn.state),
        alignments=ALIGNMENTS_SLOT.read(turn.state),
    )
    assert pick is not None
    await turn.script([])

    done = await turn.run(
        {
            "plan": prior.model_dump(mode="json"),
            "pick": pick.model_dump(mode="json"),
            "switch": switch,
        }
    )

    assert isinstance(done, Next) and done.label == "ok"
    plan = Plan.model_validate_json(turn.state["plan"])
    (top_n,) = [d for d in plan.decisions if d.slot == "top_n"]
    assert top_n.chosen == "5"
    assert turn.model.requests == []
