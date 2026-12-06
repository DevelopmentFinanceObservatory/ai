"""Turns stored by the planner that proposed through `propose_plan`, resumed on the served planner.

Each fixture under `fixtures/old_planner_state` is a planner node's state and
transcript as that planner left them, captured from its last build: a turn paused
on its ask (`paused_on_ask.json`) and a turn that drafted a plan with no program
stored beside it (`plan_without_program.json`). A third is the cursor the `planner`
node stored on a turn it closed `done` asking the user for their question, when a
planner could name no message as the new question (`asked_for_question.json`).
Nothing on the served path writes any of these shapes, so these fixtures are the
only source of them. The served adapter
resumes the first on the user's answer (`PlannerAdapter._run_planner`)
and opens a change of the second's plan from the plan as written
(`PlannerAdapter._prepare`). The searches and translation replay from the
task's recording in the planner-entry eval (`evals/planner_entry`); the model is
scripted. No network.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from harness.agents.host import adapter as planner_adapter
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.decision_pick import decision_pick
from harness.agents.planner.draft.program import load_program
from harness.agents.planner.tools import load_pending_ask
from harness.agents.planner.translate.tool import build_translate
from harness.graph.planning import planner_node
from harness.graph.state import ORCHESTRATOR_SPECS_KEY
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.state.plan_slots import (
    alignments,
    current_earlier_blocks,
    current_recorded_identity,
    windowed_origins,
)
from harness.plan_display import decision_option_id
from harness.settings import HistorySettings, Settings
from harness.studio_state import ASKED_FOR_QUESTION, ConversationState
from harness.studio_store import record_closed_turn
from harness.turn.node import Next, NodeCtx, StopScope
from harness.turn.store import AgentRecord, Cursor, TurnStatus
from harness.turn.transcript import Transcript

from .planner_host import KEY

EVAL_DIR = Path(__file__).resolve().parents[3] / "evals" / "planner_entry"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "old_planner_state"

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


def _load(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


for _name in ("attribution", "cells", "live_surface", "score_result", "house_policy"):
    _load(_name)
entry = _load("entry")
validate = _load("validate")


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

    async def script(self, script: Sequence[Sequence[tuple[str, dict[str, Any]]]]) -> None:
        entry.quiet_logs()
        task = next(task for task in entry.load_every_task() if task.id == self.stored["task"])
        recording = entry.load_recording(task.recording_id)
        surface = entry.recorded_surface(recording, schemas=await validate.tool_schemas())
        translation = surface.translation
        self.model = validate.ScriptedModel(script)
        self.adapter = PlannerAdapter(
            settings=Settings(),
            surface=surface.tools,
            translate=build_translate(
                surface=translation,
                resolve_entities=translation.resolve_entities,
                anchor_read=entry.no_anchor_read,
                describe_nodes=translation.describe_nodes,
            ),
            client=self.model.client,
        )

    @contextlib.contextmanager
    def _conversation(self) -> Iterator[None]:
        conversation = ConversationState(conversation_id=self.ctx.key.conversation_id)
        conversation.turn_specs = dict(self.state.get(ORCHESTRATOR_SPECS_KEY) or {})
        identities = current_recorded_identity.set(conversation.recorded_identity)
        blocks = current_earlier_blocks.set(conversation.earlier_blocks)
        try:
            yield
        finally:
            current_earlier_blocks.reset(blocks)
            current_recorded_identity.reset(identities)

    async def run(self, node_input: dict[str, Any]) -> Any:
        assert self.adapter is not None
        with self._conversation():
            return await planner_node(planner=self.adapter).run(self.ctx, node_input)

    async def resume(self, answer: dict[str, Any]) -> Any:
        assert self.adapter is not None
        with self._conversation():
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
        turn.state[planner_adapter._PAUSED_KEEP_STATE_KEY] = {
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
    assert turn.state.get(planner_adapter._PAUSED_KEEP_STATE_KEY) is None
    assert load_program(turn.state, plan) is not None
    assert len(turn.model.requests) == 1
    assert question in turn.brief() and "Use 2024." in turn.brief()


async def test_an_amendment_of_the_old_planners_plan_redrafts_on_the_served_planner() -> None:
    """A change typed on the card of a plan the old planner wrote, which has no program
    stored, is drafted by the served planner from the program the plan projects to
    (`harness.switch_outcome._program`), which the brief shows as the program to change;
    the program of the plan it lands is stored."""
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
        alignments=alignments(turn.state),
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


def test_a_stored_turn_that_asked_for_the_question_is_recorded_as_it_ended() -> None:
    """A turn closed `done` asking the user for their question, whose closing write
    never stored its record, is recorded as it ended: `ended_by` says the user was
    asked, with no question handed back."""
    stored = json.loads((FIXTURES / "asked_for_question.json").read_text())
    conversation = ConversationState(conversation_id="conv-asked")
    conversation.begin_turn(history=HistorySettings(studio_history="full"))
    cursor = Cursor(
        id=1,
        conversation=1,
        turn_index=1,
        node=stored["node"],
        node_input=None,
        status=TurnStatus(stored["status"]),
        round=0,
        pause=None,
        owed=None,
        inputs={},
        state=stored["state"],
        error=None,
        version=1,
        record_count=0,
        spec_digests={},
    )

    record_closed_turn(conversation, cursor)

    (turn,) = conversation.turns
    assert turn["ended_by"] == ASKED_FOR_QUESTION
    assert "new_question" not in turn
