"""Studio's planner node over the served planner (`harness.planner_adapter`).

Each test runs the graph's `plan_start` and `planner` nodes on a recorded task of
the planner-entry eval (`evals/planner_entry`): the orchestrator's searches replay
from the recording, the model is scripted, and the planner's tools and translation
answer from the recording. No network.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import importlib.util
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from data_mcp.search.result import SEARCH_ENVELOPE_META_KEY
from google.genai import types
from harness import plan_display
from harness.agents.host import adapter as planner_adapter
from harness.agents.host import answers as answers_
from harness.agents.host import switch_outcome
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.decision_pick import decision_pick
from harness.agents.host.events import PlannerStarted
from harness.agents.host.switch_outcome import picked_revision
from harness.agents.models.gemini_wire import StreamResumedError
from harness.agents.planner import carried as carried_
from harness.agents.planner import run as minimal_agent
from harness.agents.planner.call import CallSession, Step, prices_chosen, user_spoke_since_recorded
from harness.agents.planner.carried import EntryKind, carried_picks
from harness.agents.planner.draft.lower import lower
from harness.agents.planner.draft.model import (
    DEFAULT_TOP_N,
    SESSION_STEPS_KEY,
    Draft,
    Op,
    Picked,
    Readings,
    note_step,
    session_steps,
)
from harness.agents.planner.draft.program import drop_program, load_program
from harness.agents.planner.draft.project import project
from harness.agents.planner.entry_ends import closing_refusal
from harness.agents.planner.prompt.brief import MAX_READINGS, Brief
from harness.agents.planner.prompt.instruction import INSTRUCTION
from harness.agents.planner.pydantic_run import PlannerAnswers, PlannerResponse
from harness.agents.planner.run import MINIMAL_AGENT_NAME as AGENT_NAME
from harness.agents.planner.run import DraftCall, MinimalRun
from harness.agents.planner.session import (
    ANSWERS,
    ASKED_CALL_ID,
    PLANNER_ASK_PAUSE,
    RESPONSE,
    SessionCall,
)
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import statement
from harness.agents.planner.tools import PENDING_ASK_STATE_KEY, load_pending_ask
from harness.agents.planner.translate.tool import build_translate
from harness.graph.planning import plan_start, planner_node
from harness.graph.state import (
    NEW_QUESTION_KEY,
    ORCHESTRATOR_BRIEF_KEY,
    ORCHESTRATOR_PENDING_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY,
    ORCHESTRATOR_SPECS_KEY,
    pending_action,
)
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.context import ModelCall, current_model_usage
from harness.pipeline.surface.tool_surface import FixtureSurface, ToolCallResult
from harness.pipeline.translation.discovery import resolution
from harness.pipeline.translation.discovery.deadline import current_cut_calls
from harness.pipeline.translation.mechanical import COMPILE_FAILURES_STATE_KEY
from harness.pipeline.translation.stated_drop import (
    CURRENT_PRICES_READING,
    SERVED_READING,
    accepted_drops,
)
from harness.plan.model.decisions import Decision, DecisionFixes, PlanStatus, ResolvedBy
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import DecisionPick, Plan, load_plan, save_plan
from harness.plan.model.plan import (
    decision_pick as held_pick,
)
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.search.scope_choices import PartScope
from harness.plan.state.plan_slots import (
    PIN_SOURCES_STATE_KEY,
    alignments,
    amendment_entry,
    current_discovery_time_left,
    current_earlier_blocks,
    current_recorded_identity,
    load_asks,
    load_optional_declines,
    load_plan_rounds,
    load_unsupported,
    record_unsupported,
    save_plan_rounds,
    windowed_origins,
)
from harness.plan_display import card_questions, decision_option_id, switchable_decision
from harness.sentences import StopCode, refusal_reason, refusal_sentence
from harness.settings import Settings
from harness.studio_state import ConversationState
from harness.studio_store import keep_turn_records
from harness.studio_translate import _planner_question, _RecordingExecutor, _Translator
from harness.turn import transcript
from harness.turn.events import NodeDone
from harness.turn.node import Next, Pause
from harness.turn_budget import TurnBudget, current_turn_budget
from harness.turn_records import SearchReading

from ...planner_host import PlannerHarness, node_ctx, plan_call, served_planner
from ...scripted_genai import ScriptedGenai, reply, text_part
from ...translating import translated
from ...turn_driver import unconnected_store

EVAL_DIR = Path(__file__).resolve().parents[5] / "evals" / "planner_entry"
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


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

MALAWI = "rank-top-donors-malawi"
MALAWI_SPEC = "spec_5620a71d7e0ecac900dda6ef6fb85124"
# A ranking stating no number, which the server ranks the top ten of, as a default the
# card shows and the user may switch.
MALAWI_PROGRAM = {
    "steps": [
        {"id": "oda", "op": "read", "spec": MALAWI_SPEC, "to": "2024"},
        {"id": "top_donors", "op": "top_n", "of": "oda", "by": "donor", "ask": [0]},
    ]
}
# The ranking of the top five, as a redraft keeping the card pick of "5" states it.
MALAWI_TOP_FIVE = {
    "steps": [
        MALAWI_PROGRAM["steps"][0],
        {**MALAWI_PROGRAM["steps"][1], "n": 5},
    ]
}
AMENDED = "amend-plan-comparison-uganda-health-education-aid"
NEW_QUESTION = "amend-new-question-after-a-change-malawi"
# A program that lowers to no plan: a read of a spec no reading holds.
UNKNOWN_READ = {"steps": [{"id": "x", "op": "read", "spec": "spec_" + "0" * 32, "ask": [0]}]}


class _Turn:
    """One Studio turn of a recorded task up to its planner node: the turn's state,
    the scripted model, and the adapter Studio builds over them."""

    def __init__(self, task: Any, recording: dict[str, Any], state: dict[str, Any]) -> None:
        self.task = task
        self.recording = recording
        self.state = state
        self.model: Any = None
        self.adapter: PlannerAdapter | None = None
        self.ctx = node_ctx(state=state, message=task.question)

    @classmethod
    async def open(cls, task_id: str) -> _Turn:
        entry.quiet_logs()
        task = next(task for task in entry.load_every_task() if task.id == task_id)
        recording = entry.load_recording(task.recording_id)
        state = await entry.orchestrator_state(task, entry.RecordedResolver(recording["searches"]))
        action = pending_action(state)
        state.pop(ORCHESTRATOR_PENDING_KEY, None)
        assert action is not None
        turn = cls(task, recording, state)
        await plan_start.run(turn.ctx, action.model_dump(mode="json"))
        return turn

    async def script(
        self,
        script: Sequence[Sequence[tuple[str, dict[str, Any]]]],
        adapter: type[PlannerAdapter] = PlannerAdapter,
    ) -> None:
        """Script the model, and build `adapter` over the recording's tools."""
        surface = entry.recorded_surface(self.recording, schemas=await validate.tool_schemas())
        translation = surface.translation
        self.model = validate.ScriptedModel(script)
        self.adapter = adapter(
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

    async def run(self, node_input: Any = None) -> Next | Pause:
        assert self.adapter is not None
        with self._conversation():
            return await planner_node(planner=self.adapter).run(self.ctx, node_input or {})

    async def resume(self, node_input: Any, answer: dict[str, Any]) -> Next | Pause:
        assert self.adapter is not None
        with self._conversation():
            resume = planner_node(planner=self.adapter).resume
            assert resume is not None
            return await resume(self.ctx, node_input or {}, answer)

    def brief(self, request: int = 0) -> str:
        return self.model.requests[request].contents[0].parts[0].text


def _text_answer(text: str) -> dict[str, Any]:
    return {"answers": {"q1": {"kind": "text", "text": text}}}


async def test_a_first_draft_lands_a_new_plan_card_from_the_minimal_planner() -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "ok"
    plan = Plan.model_validate({k: v for k, v in done.output.items() if k in Plan.model_fields})
    assert plan.status is PlanStatus.PENDING_APPROVAL
    assert done.output["new_plan"] is True and done.output["summary"]
    assert Plan.model_validate_json(turn.state["plan"]) == plan
    # The planner's instruction, sent in the one form every request takes.
    (request,) = turn.model.requests
    assert request.config.system_instruction == INSTRUCTION


async def test_the_brief_lists_each_skill_with_the_description_its_search_stated() -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    stated = {
        skill_id: " ".join(str(skill["description"]).split())
        for search in turn.recording["searches"]
        for skill_id, skill in ((search.get("envelope") or {}).get("skills") or {}).items()
    }
    assert stated, "the task's searches name a skill"

    await turn.run()

    assert turn.state[ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY] == stated
    (skill_id, description) = next(iter(stated.items()))
    assert f"\n- {skill_id}: {description[:120]}" in turn.brief()


def _answer_codes(request: Any) -> list[str]:
    """The problem codes of the `plan` answers `request` carries in its last message."""
    return [
        problem["code"]
        for part in request.contents[-1].parts or ()
        if part.function_response is not None and part.function_response.response
        for problem in part.function_response.response.get("problems") or ()
    ]


@pytest.mark.parametrize("entry", ["first-draft", "resume"])
async def test_the_brief_cuts_the_oldest_earlier_readings_and_a_pin_reads_them(
    entry: str,
) -> None:
    """Past `MAX_READINGS`, the brief lists this turn's reading and the newest earlier
    ones, counting the oldest as held back. The cut is the brief's alone: a pin of the
    oldest reading, held back, lands, and a pin of a spec no reading names is refused.
    On a resume, the asking entry lists the oldest reading, and the resume holds it
    back once the asking entry has stored one more reading of the turn; a pin of it
    still lands."""
    turn = await _Turn.open(MALAWI)
    (this,) = turn.state[ORCHESTRATOR_SEARCHES_KEY]
    count = 25 if entry == "first-draft" else MAX_READINGS - 2
    # The plan's own reading is the oldest earlier one, then readings naming no
    # spec the plan reads.
    earlier = [this, *({**this, "spec_id": f"spec_{n:032x}"} for n in range(count))]
    turn.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"readings": earlier, "warnings": {}}
    turn.state[ORCHESTRATOR_SEARCHES_KEY] = [{**this, "spec_id": "spec_" + "c" * 32}]
    unlisted = {
        "steps": [{**MALAWI_PROGRAM["steps"][0], "spec": "spec_" + "f" * 32}],
    }

    if entry == "first-draft":
        await turn.script([[("plan", unlisted)], [("plan", MALAWI_PROGRAM)]])
        done = await turn.run()
        assert _answer_codes(turn.model.requests[1]) == ["unknown_spec"]
    else:
        ask = {"questions": [{"question": "Which years should the ranking cover?"}]}
        await turn.script([[("ask_user", ask)], [("plan", MALAWI_PROGRAM)]])
        paused = await turn.run()
        assert isinstance(paused, Pause)
        assert MALAWI_SPEC in turn.brief()
        # One more reading of the turn, as the asking entry stores a pin it searched
        # (`harness.agents.host.adapter.store_searched_pin_readings`).
        turn.state[ORCHESTRATOR_SEARCHES_KEY].append({**this, "spec_id": "spec_" + "b" * 32})
        done = await turn.resume({}, _text_answer("Since 2015."))

    cut = len(earlier) + len(turn.state[ORCHESTRATOR_SEARCHES_KEY]) - MAX_READINGS
    brief = turn.brief(-1)
    assert f"\n{cut} older readings, held back\n" in brief
    assert [e["spec_id"] in brief for e in earlier] == [n >= cut for n in range(len(earlier))]
    assert MALAWI_SPEC in turn.state[PIN_SOURCES_STATE_KEY]
    assert isinstance(done, Next) and done.label == "ok"


async def test_a_spec_the_orchestrators_brief_names_keeps_its_reading_past_the_cut() -> None:
    """The orchestrator's brief names the spec the user chose, and the planner's brief
    lists that spec's reading however old, so the model reads what it holds; the
    reading after it in age is held back."""
    turn = await _Turn.open(MALAWI)
    (this,) = turn.state[ORCHESTRATOR_SEARCHES_KEY]
    earlier = [this, *({**this, "spec_id": f"spec_{n:032x}"} for n in range(MAX_READINGS + 5))]
    turn.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"readings": earlier, "warnings": {}}
    turn.state[ORCHESTRATOR_SEARCHES_KEY] = [{**this, "spec_id": "spec_" + "c" * 32}]
    turn.state[ORCHESTRATOR_BRIEF_KEY] += f" The user chose this source ({MALAWI_SPEC})."
    await turn.script([[("plan", MALAWI_PROGRAM)]])

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "ok"
    assert f"\n{MALAWI_SPEC}: " in turn.brief()
    assert earlier[1]["spec_id"] not in turn.brief()


@pytest.mark.parametrize(
    ("entry", "lands"),
    [
        ("redraft", False),
        ("picked-earlier", True),
        ("resume-picked", True),
        ("resume-typed", False),
    ],
)
async def test_a_candidate_live_state_references_keeps_its_reading_past_the_cut(
    entry: str, lands: bool
) -> None:
    """A spec only the oldest reading names, as a candidate, stays listed past
    `MAX_READINGS` while live state references it: a pin of the plan being changed, on a redraft; a candidate the user picked answering an
    earlier ask; and on a resume, after the asking entry stored one more reading of the
    turn, the candidate the user picked or one the held ask offered. A read of a
    candidate lowers once the user has picked it."""
    turn = await _Turn.open(MALAWI)
    (this,) = turn.state[ORCHESTRATOR_SEARCHES_KEY]
    offered = {
        "text": "aid to Malawi",
        "status": "candidates",
        "spec_id": None,
        "candidates": [{"spec_id": MALAWI_SPEC, "label": "Aid to Malawi"}],
    }
    picked = {"answers": {"q1": {"kind": "option", "spec_id": MALAWI_SPEC}}}

    def readings(earlier: int, *, this_turn: int = 0) -> None:
        """The offered reading, then `earlier` newer earlier ones and `this_turn` of
        this turn's, none naming the plan's spec."""
        found = [{**this, "spec_id": f"spec_{n:032x}"} for n in range(earlier + this_turn)]
        turn.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {
            "readings": [offered, *found[:earlier]],
            "warnings": {},
        }
        turn.state[ORCHESTRATOR_SEARCHES_KEY] = found[earlier:]

    if entry == "redraft":
        await turn.script([[("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]])
        drafted = await turn.run()
        assert isinstance(drafted, Next) and drafted.label == "ok"
        readings(MAX_READINGS + 5)
        plan = Plan.model_validate_json(turn.state["plan"])
        done = await turn.run(
            {"plan": plan.model_dump(mode="json"), "answer": {"amendment": "Use 2023."}}
        )
    elif entry == "picked-earlier":
        await turn.script([[("plan", MALAWI_PROGRAM)]])
        readings(MAX_READINGS + 5)
        call = {"message": "Which source?", "candidates": offered["candidates"]}
        note_step(turn.state, Step(kind="call", call_id="ask-1", args=call))
        note_step(
            turn.state,
            Step(kind="answer", call_id="ask-1", args=call, body={"result": picked}),
        )
        done = await turn.run()
    else:
        question = "Which source should the ranking read?"
        options = [{"label": "Aid to Malawi", "spec_id": MALAWI_SPEC}]
        ask = {"questions": [{"question": question, "options": options}]}
        await turn.script([[("ask_user", ask)], [("plan", MALAWI_PROGRAM)]])
        # The asking entry lists every reading, the offered one the oldest of them.
        readings(MAX_READINGS - 2, this_turn=1)
        paused = await turn.run()
        assert isinstance(paused, Pause)
        assert MALAWI_SPEC in turn.brief()
        # One more reading of the turn, as the asking entry stores a pin it searched
        # (`harness.agents.host.adapter.store_searched_pin_readings`).
        searched = {**this, "spec_id": "spec_" + "b" * 32}
        turn.state[ORCHESTRATOR_SEARCHES_KEY].append(searched)
        typed = _text_answer("The one on aid.")
        done = await turn.resume({}, picked if entry == "resume-picked" else typed)

    assert MALAWI_SPEC in turn.brief(-1)
    assert MALAWI_SPEC in turn.state[PIN_SOURCES_STATE_KEY]
    assert isinstance(done, Next) and (done.label == "ok") is lands


async def test_an_ask_pauses_the_entry_once_and_its_answer_lands_the_plan() -> None:
    question = {"questions": [{"question": "Which years should the ranking cover?"}]}
    turn = await _Turn.open(MALAWI)
    await turn.script([[("ask_user", question)], [("plan", MALAWI_PROGRAM)]])

    paused = await turn.run()

    assert isinstance(paused, Pause) and paused.kind == PLANNER_ASK_PAUSE
    assert paused.message == "Which years should the ranking cover?"
    assert set(paused.payload) == {
        "message",
        "candidates",
        "options",
        "recommended_spec_id",
        "rationale",
        ASKED_CALL_ID,
    }
    done = await turn.resume({}, _text_answer("The last five years."))

    assert isinstance(done, Next) and done.label == "ok"
    assert turn.state[PENDING_ASK_STATE_KEY] is None
    assert turn.brief(1).endswith(
        'You asked: "Which years should the ranking cover?"\n'
        "The user answered: The last five years."
    )


async def test_a_second_ask_in_one_generation_is_refused_whatever_became_of_the_first() -> None:
    """Studio's pause carries one question, so an `ask_user` call after another in its
    response is refused, even where the first was refused and nothing pauses the
    entry."""
    later = {"questions": [{"question": "Should the ranking count loans?"}]}
    turn = await _Turn.open(MALAWI)
    await turn.script(
        [[("ask_user", {"questions": []}), ("ask_user", later)], [("plan", MALAWI_PROGRAM)]]
    )

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "ok"
    answers = [
        part.function_response.response
        for part in turn.model.requests[1].contents[-1].parts or ()
        if part.function_response is not None and part.function_response.response is not None
    ]
    assert [[p["code"] for p in answer["problems"]] for answer in answers] == [
        ["one_question"],
        ["one_ask_a_turn"],
    ]


async def test_a_turn_paused_on_the_earlier_planners_ask_resumes_on_the_minimal_one() -> None:
    """A turn paused on the earlier planner's ask, as its store kept it
    (`fixtures/old_planner_state/paused_on_ask.json`): its pending ask in the state
    and the pause it showed. The user's answer resumes the minimal planner on it."""
    stored = json.loads((FIXTURES / "old_planner_state" / "paused_on_ask.json").read_text())
    held = stored["state"][PENDING_ASK_STATE_KEY]
    paused = stored["pause"]
    assert (stored["task"], paused["kind"]) == (MALAWI, PLANNER_ASK_PAUSE)
    assert paused["payload"] == {**held["args"], ASKED_CALL_ID: held["call_id"]}
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    turn.state[PENDING_ASK_STATE_KEY] = held

    done = await turn.resume({}, _text_answer("2023."))

    assert isinstance(done, Next) and done.label == "ok"
    assert turn.brief().endswith(f'You asked: "{paused["message"]}"\nThe user answered: 2023.')
    steps = [(step.kind, step.call_id) for step in session_steps(turn.state)]
    assert steps[:2] == [("call", held["call_id"]), ("answer", held["call_id"])]


async def test_an_amendment_on_the_card_drafts_the_plan_again_with_the_change() -> None:
    turn = await _Turn.open(AMENDED)
    amendment = turn.task.amendment
    prior = Plan.model_validate(amendment.prior_plan)
    turn.state["plan"] = prior.model_dump_json()
    await turn.script([[("plan", await _base_program(AMENDED))]])

    done = await turn.run(
        {"plan": prior.model_dump(mode="json"), "answer": {"amendment": amendment.text}}
    )

    assert isinstance(done, Next) and done.label == "ok"
    assert "new_plan" not in done.output
    assert done.output["version"] == prior.version + 1
    sections = turn.brief().split("\n\n")
    assert any(section.startswith("Program to change:\n{") for section in sections)
    assert sections[-1] == f"The user's change: {amendment.text}"


async def test_a_removed_ask_on_the_card_leaves_the_plan_without_it() -> None:
    turn = await _Turn.open(AMENDED)
    prior = Plan.model_validate(turn.task.amendment.prior_plan)
    turn.state["plan"] = prior.model_dump_json()
    program = await _base_program(AMENDED)
    program["removed_asks"] = [1]
    await turn.script([[("plan", program)]])

    done = await turn.run(
        {"plan": prior.model_dump(mode="json"), "answer": {"amendment": "Drop it."}}
    )

    assert isinstance(done, Next) and done.label == "ok"
    assert Plan.model_validate_json(turn.state["plan"]).dropped_asks == (1,)


async def test_a_change_read_as_another_question_ends_the_turn_handing_it_on() -> None:
    turn = await _Turn.open(NEW_QUESTION)
    amendment = turn.task.amendment
    prior = Plan.model_validate(amendment.prior_plan)
    turn.state["plan"] = prior.model_dump_json()
    await turn.script([[("plan", {"steps": [], "new_question": True})]])

    done = await turn.run(
        {"plan": prior.model_dump(mode="json"), "answer": {"amendment": amendment.text}}
    )

    assert isinstance(done, Next) and done.label == "new_question"
    assert turn.state[NEW_QUESTION_KEY] == amendment.text
    assert Plan.model_validate_json(turn.state["plan"]) == prior


async def test_a_repair_shows_the_run_time_refusal_as_the_problem_to_fix() -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next)
    prior = Plan.model_validate_json(turn.state["plan"])
    refusal = {"code": "no_rows", "message": "The source holds no rows for these years."}

    done = await turn.run({"plan": prior.model_dump(mode="json"), "refusal": refusal})

    assert isinstance(done, Next) and done.label == "ok"
    (problems,) = [s for s in turn.brief(1).split("\n\n") if s.startswith("Problems to fix:\n")]
    assert json.loads(problems.splitlines()[1])["code"] == "no_rows"


@pytest.mark.parametrize("pending", [False, True], ids=["first-draft", "amendment"])
async def test_a_run_that_compiles_nothing_refuses_as_a_plan_not_ready(pending: bool) -> None:
    turn = await _Turn.open(AMENDED if pending else MALAWI)
    node_input: dict[str, Any] = {}
    if pending:
        prior = Plan.model_validate(turn.task.amendment.prior_plan).model_copy(
            update={"status": PlanStatus.PENDING_APPROVAL}
        )
        turn.state["plan"] = prior.model_dump_json()
        node_input = {"plan": prior.model_dump(mode="json"), "answer": {"amendment": "Change it."}}
    await turn.script([[("plan", UNKNOWN_READ)]] * 3)

    done = await turn.run(node_input)

    assert isinstance(done, Next)
    if pending:
        assert done.label == "pending_refusal"
        assert done.output["version"] == prior.version
        assert "last_refusal" not in done.output
    else:
        assert done.label == "refused"
        assert done.output["code"] == StopCode.PLAN_NOT_READY
        # The code the last of the three drafts was refused on, so the
        # orchestrator can say why.
        assert done.output["last_refusal"] == "unknown_spec"


async def test_a_call_the_turns_budget_closes_refuses_on_that_bound() -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    budget = TurnBudget(model_time_s=90, model_calls_max=0, wall_s=600, first_chunk_s=12)
    token = current_turn_budget.set(budget)
    try:
        done = await turn.run()
    finally:
        current_turn_budget.reset(token)

    assert isinstance(done, Next) and done.label == "refused"
    assert done.output["code"] == StopCode.TURN_MODEL_CALLS_SPENT
    assert turn.model.requests == []


async def test_a_pick_of_a_server_default_on_the_card_is_applied_with_no_model_call() -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next)
    plan = Plan.model_validate_json(turn.state["plan"])
    (default,) = [d for d in plan.decisions if d.slot == "top_donors_n"]
    assert (default.chosen, default.resolved_by) == ("10", ResolvedBy.PLANNER_DEFAULT)
    # The card lists the default as a row the user can switch.
    assert card_questions(plan)["top_donors_n"]
    assert switchable_decision(default)

    done = await turn.run(_pick_input(turn, plan, "top_donors_n", "5"))

    assert isinstance(done, Next) and done.label == "ok"
    assert len(turn.model.requests) == 1
    revised = Plan.model_validate_json(turn.state["plan"])
    (picked,) = [d for d in revised.decisions if d.slot == "top_donors_n"]
    assert (picked.chosen, picked.resolved_by) == ("5", ResolvedBy.USER)
    (rank,) = [r for r in revised.evidence_requirements if "top_donors_n" in r.decision_ids]
    assert getattr(rank, "limit", None) == 5


ZAMBIA = "aggregate-total-debt-service-zambia"
# Zambia's debt service over 2015 to 2022, an ask across years, which lowering totals
# with the sum on the card as a default.
ZAMBIA_DEBT = {
    "steps": [
        {
            "id": "debt",
            "op": "read",
            "spec": "spec_23cca17b0de08940477d7e335d225896",
            "from": "2015",
            "to": "2022",
            "ask": [0],
        }
    ]
}


@pytest.mark.parametrize(
    ("task", "program", "slot", "chosen", "redraft", "amended", "fixed"),
    [
        (
            MALAWI,
            MALAWI_PROGRAM,
            "top_donors_n",
            "5",
            MALAWI_PROGRAM,
            ("top_donors_n", "top_donors"),
            ("limit", 5),
        ),
        (
            ZAMBIA,
            ZAMBIA_DEBT,
            "debt_total_years",
            "mean",
            ZAMBIA_DEBT,
            ("debt_total_years", "debt_total"),
            ("reduction", "mean"),
        ),
    ],
    ids=["ranking-count", "years-reduction"],
)
async def test_a_pick_on_the_card_outlives_a_later_amendment(
    task: str,
    program: dict[str, Any],
    slot: str,
    chosen: str,
    redraft: dict[str, Any],
    amended: tuple[str, str],
    fixed: tuple[str, Any],
) -> None:
    """A pick the user made on the card is theirs on every later draft: an amendment
    whose program states nothing of it keeps it, the server carrying it back onto the
    step of the same id (`planner.minimal.agent.carried_picks`). The plan with the
    pick keeps its program, edited by the switch, stored beside it
    (`planner.draft.load_program`)."""
    turn = await _Turn.open(task)
    await turn.script([[("plan", program)], [("plan", redraft)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    picked = await turn.run(
        _pick_input(turn, Plan.model_validate_json(turn.state["plan"]), slot, chosen)
    )
    assert isinstance(picked, Next) and picked.label == "ok"
    prior = Plan.model_validate_json(turn.state["plan"])
    assert load_program(turn.state, prior) is not None

    done = await turn.run(
        {"plan": prior.model_dump(mode="json"), "answer": {"amendment": "Use 2023 too."}}
    )

    assert isinstance(done, Next) and done.label == "ok"
    assert len(turn.model.requests) == 2
    amended_plan = Plan.model_validate_json(turn.state["plan"])
    (decision,) = [d for d in amended_plan.decisions if d.slot == amended[0]]
    assert (decision.chosen, decision.resolved_by) == (chosen, ResolvedBy.USER)
    (cited,) = [r for r in amended_plan.evidence_requirements if r.id == amended[1]]
    assert getattr(cited, fixed[0]) == fixed[1]


# The real-data plans whose lowering writes a decision the card can switch: the
# Malawi ranking's count and the Zambia total's sum or mean of years. Each with the
# slot, the option picked, the step the decision belongs to and its pick there.
_PICK_FIXTURES = {
    "ranking-count": (MALAWI, MALAWI_PROGRAM, "top_donors_n", "5", "top_donors", Picked(n=5)),
    "years-reduction": (
        ZAMBIA,
        ZAMBIA_DEBT,
        "debt_total_years",
        "mean",
        "debt",
        Picked(years="mean"),
    ),
}


async def _switched(fixture: str) -> tuple[_Turn, Plan]:
    """The fixture's first draft, then a switch of its row on the card, applied by the
    server (`harness.switch_outcome.picked_revision`): the turn and the plan after."""
    task, program, slot, chosen, _, _ = _PICK_FIXTURES[fixture]
    turn = await _Turn.open(task)
    await turn.script([[("plan", program)]] * 4)
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    switched = await turn.run(
        _pick_input(turn, Plan.model_validate_json(turn.state["plan"]), slot, chosen)
    )
    assert isinstance(switched, Next) and switched.label == "ok"
    # The switch called no model.
    assert len(turn.model.requests) == 1
    return turn, Plan.model_validate_json(turn.state["plan"])


def _lowered(turn: _Turn, draft: Draft) -> Any:
    return lower(draft, Readings.from_state(turn.state))


def _decision(lowered: Any, slot: str) -> tuple[str, str] | None:
    found = [d for d in lowered.decisions if d["slot"] == slot]
    return (str(found[0]["chosen"]), found[0]["resolved_by"]) if found else None


def _with(program: Draft, step_id: str, **update: Any) -> Draft:
    """`program` with step `step_id` updated."""
    return program.model_copy(
        update={
            "steps": tuple(
                step.model_copy(update=update) if step.id == step_id else step
                for step in program.steps
            )
        }
    )


@pytest.mark.parametrize(
    ("fixture", "kind", "case"),
    [
        ("ranking-count", "repair", "round-trip"),
        ("years-reduction", "repair", "round-trip"),
        ("ranking-count", "repair", "echo-dropped"),
        ("years-reduction", "pick", "echo-dropped"),
        ("ranking-count", "repair", "count-restated"),
        ("ranking-count", "amendment", "words"),
        ("ranking-count", "repair", "stated-other"),
        ("ranking-count", "pick", "stated-other"),
        ("years-reduction", "amendment", "words"),
        ("years-reduction", "repair", "stated-other"),
        ("ranking-count", "amendment", "invented"),
        ("years-reduction", "amendment", "invented"),
        ("ranking-count", "amendment", "renamed"),
        ("years-reduction", "amendment", "renamed"),
        ("ranking-count", "repair", "renamed"),
        ("years-reduction", "pick", "renamed"),
        ("ranking-count", "amendment", "wrong-op"),
        ("ranking-count", "repair", "wrong-op"),
        ("ranking-count", "repair", "two-rankings"),
    ],
)
async def test_a_card_pick_travels_on_its_step_through_each_redraft(
    fixture: str, kind: EntryKind, case: str
) -> None:
    """A switch of the card's row is the server's revision of the stored program; the
    plan after it keeps the edited program, whose step carries the pick (`planner.draft.Step.picked`), and the
    server carries it to each redraft by step id (`carried_picks`). Only the user's
    words, on an amendment, change or drop a pick."""
    _, _, slot, chosen, step_id, pick = _PICK_FIXTURES[fixture]
    turn, plan = await _switched(fixture)
    program = load_program(turn.state, plan)
    assert program is not None
    (held,) = [step for step in program.steps if step.id == step_id]
    words = kind == "amendment"

    def carried(draft: Draft, warned: set[str] | None = None) -> tuple[Draft, list[Any], list[str]]:
        return carried_picks(draft, program, kind=kind, warned=set() if warned is None else warned)

    if case == "round-trip":
        # The program states the pick, and lowers to the plan's own decision.
        assert held.picked == pick
        assert _decision(_lowered(turn, program), slot) == (chosen, "user")
    elif case == "echo-dropped":
        drafted, problems, restored = carried(_with(program, step_id, picked=None))
        assert (problems, restored) == ([], [step_id])
        assert _decision(_lowered(turn, drafted), slot) == (chosen, "user")
    elif case == "count-restated":
        # A count equal to the pick, with no pick echoed, restates it.
        drafted, problems, restored = carried(_with(program, step_id, n=5, picked=None))
        assert (problems, restored) == ([], [step_id])
        assert _decision(_lowered(turn, drafted), slot) == (chosen, "user")
    elif case in ("words", "stated-other"):
        # Another count, or another sum or mean of the years, than the pick.
        other = (
            {"n": 20}
            if pick.n is not None
            else {"picked": Picked(years="sum" if pick.years == "mean" else "mean")}
        )
        drafted, problems, _ = carried(_with(program, step_id, **other))
        if not words:
            assert [(p.step, p.code) for p in problems] == [(step_id, "picked_not_held")]
            return
        assert problems == []
        lowered = _lowered(turn, drafted)
        if pick.n is not None:
            # The user's words are a plan fact, and the server drops the pick.
            assert [s.picked for s in drafted.steps if s.id == step_id] == [None]
            assert _decision(lowered, slot) is None
            (rank,) = [r for r in lowered.evidence_requirements if r["id"] == step_id]
            assert rank["limit"] == 20
        else:
            assert _decision(lowered, slot) == (other["picked"].years, "user")
    elif case == "invented":
        # A pick on a step the program held none on, or another kind than it held.
        target = next((s.id for s in program.steps if s.id != step_id), step_id)
        invented = Picked(years="sum") if target != step_id else Picked(n=3)
        _, problems, _ = carried(_with(program, target, picked=invented))
        assert [(p.step, p.code) for p in problems] == [(target, "picked_not_held")]
    elif case == "renamed":
        renamed = _renamed(program, step_id, "renamed")
        _, problems, _ = carried(renamed)
        assert [(p.step, p.code) for p in problems] == [(step_id, "picked_step_dropped")]
        assert chosen in problems[0].say
        # The model has read the pick named.
        drafted, problems, _ = carried(renamed, {step_id})
        if not words:
            # Nothing the user said removes it: each draft dropping it is refused.
            assert [(p.step, p.code) for p in problems] == [(step_id, "picked_step_dropped")]
            return
        assert problems == []
        lowered = _lowered(turn, drafted)
        assert [d["resolved_by"] for d in lowered.decisions if d.get("fixes")] == [
            "planner_default"
        ]
    elif case == "wrong-op":
        # The ranking's id given to a total, which takes no count: the pick is dropped,
        # and not put back on a step that cannot hold it.
        total = held.model_copy(
            update={"op": Op.AGGREGATE, "by": "donor", "how": "sum", "n": None, "picked": None}
        )
        drafted, problems, restored = carried(
            program.model_copy(
                update={"steps": tuple(total if s.id == step_id else s for s in program.steps)}
            )
        )
        assert [(p.step, p.code) for p in problems] == [(step_id, "picked_step_dropped")]
        assert restored == []
        assert [s.picked for s in drafted.steps if s.id == step_id] == [None]
    elif case == "two-rankings":
        # A second ranking of the same read over other years keeps its own default.
        second = held.model_copy(update={"id": "earlier", "picked": None, "to": "2015"})
        drafted, problems, _ = carried(
            program.model_copy(update={"steps": (*program.steps, second)})
        )
        assert problems == []
        lowered = _lowered(turn, drafted)
        assert _decision(lowered, slot) == (chosen, "user")
        assert _decision(lowered, "earlier_n") == (str(DEFAULT_TOP_N), "planner_default")


# The Malawi ranking renamed, leaving out the card's pick of its count.
_MALAWI_RENAMED = {
    "steps": [MALAWI_PROGRAM["steps"][0], {**MALAWI_PROGRAM["steps"][1], "id": "leaders"}]
}
# The renamed ranking beside more rankings, each holding a pick no step held, whose
# problems come first and fill the answer's `MAX_PROBLEMS` before the dropped pick.
_MALAWI_CROWDED = {
    "steps": [
        *_MALAWI_RENAMED["steps"],
        *(
            {**MALAWI_PROGRAM["steps"][1], "id": f"extra_{index}", "picked": {"n": 3}}
            for index in range(carried_.MAX_PROBLEMS)
        ),
    ]
}
_ASK = {"questions": [{"question": "Which years should the ranking cover?"}]}


@pytest.mark.parametrize(
    ("script", "answered"),
    [
        (
            [[("plan", _MALAWI_RENAMED)], [("ask_user", _ASK)], [("plan", _MALAWI_RENAMED)]],
            [["picked_step_dropped"]],
        ),
        (
            [
                [("plan", _MALAWI_RENAMED), ("ask_user", _ASK)],
                [("plan", _MALAWI_RENAMED)],
                [("plan", _MALAWI_RENAMED)],
            ],
            [["picked_step_dropped"], ["picked_step_dropped"]],
        ),
        (
            [[("plan", _MALAWI_CROWDED)], [("plan", _MALAWI_RENAMED)], [("plan", _MALAWI_RENAMED)]],
            [["picked_not_held"] * carried_.MAX_PROBLEMS, ["picked_step_dropped"]],
        ),
    ],
    ids=["read-before-the-ask", "ended-on", "past-max-problems"],
)
async def test_a_dropped_pick_is_named_until_the_model_reads_it(
    script: list[list[tuple[str, dict[str, Any]]]], answered: list[list[str]]
) -> None:
    """An amendment's draft leaving out a picked step is answered naming the pick, and
    a later draft of the entry leaving it out again, a run resumed on the user's answer
    included, is taken as the change removing it: once the model has read the pick
    named. An answer of the response the run ended on, here asking the user, never
    reaches the model, and neither does a problem past the answer's `MAX_PROBLEMS`."""
    turn, plan = await _switched("ranking-count")
    await turn.script(script)
    runs: list[MinimalRun] = []
    planner = planner_adapter.run_minimal_planner

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        runs.append(run := await planner(state, **kwargs))
        return run

    opened = {"plan": plan.model_dump(mode="json"), "answer": {"amendment": "Use 2023."}}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(planner_adapter, "run_minimal_planner", drafting)
        done = await turn.run(opened)
        if isinstance(done, Pause):
            done = await turn.resume(opened, _text_answer("The last five years."))

    assert isinstance(done, Next) and done.label == "ok"
    assert [[p["code"] for p in answer] for run in runs for answer in run.answers] == answered


async def test_a_per_axis_pick_on_a_share_reaches_the_amendments_program() -> None:
    """A plan whose share the user switched to its own denominator projects to a
    program carrying the pick (`planner.draft.Picked.scope`), so an amendment of it
    starts from that program and keeps the pick."""
    turn = await _Turn.open(FRANCE)
    await turn.script([[("plan", FRANCE_SECTOR_SHARES)]] * 2)
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    dumped = Plan.model_validate_json(turn.state["plan"]).model_dump(mode="json")
    # The plan a per-axis switch that compiled records.
    (slot,) = [d["slot"] for d in dumped["decisions"] if d["slot"].endswith("_total")]
    for decision in dumped["decisions"]:
        if decision["slot"] == slot:
            decision.update(
                chosen="per_axis",
                resolved_by="user",
                fixes={**decision["fixes"], "denominator_scope": "per_axis"},
            )
    for requirement in dumped["evidence_requirements"]:
        if slot in requirement["decision_ids"]:
            requirement["denominator_scope"] = "per_axis"
    # Its translation is the compiled plan's, which a test without a compile leaves out.
    dumped["translation"] = dumped["workflow"] = None
    plan = Plan.model_validate(dumped)
    turn.state["plan"] = plan.model_dump_json()
    programs: list[Draft | None] = []
    planner = planner_adapter.run_minimal_planner

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        programs.append(kwargs["prior_program"])
        return await planner(state, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(planner_adapter, "run_minimal_planner", drafting)
        await turn.run({"plan": plan.model_dump(mode="json"), "answer": {"amendment": "Use 2022."}})

    (program,) = programs
    assert program is not None
    (shares,) = [s for s in program.steps if s.id == "shares"]
    assert shares.picked == Picked(scope="per_axis")
    assert _decision(_lowered(turn, program), slot) == ("per_axis", "user")


def _renamed(program: Draft, old: str, new: str) -> Draft:
    """`program` with step `old` called `new`, each step reading it renamed too."""
    steps = []
    for step in program.steps:
        update: dict[str, Any] = {"id": new, "picked": None} if step.id == old else {}
        for name in ("of", "with_", "per"):
            if getattr(step, name) == old:
                update[name] = new
        steps.append(step.model_copy(update=update))
    return program.model_copy(update={"steps": tuple(steps)})


@pytest.mark.parametrize("entry", ["repair", "amendment"])
async def test_a_redraft_dropping_a_picked_step_is_refused_unless_the_user_spoke(
    entry: str,
) -> None:
    """The server's revision for a card switch marks where it recorded the plan, so a
    later entry of the turn reads whether the user spoke since
    (`planner.call.user_spoke_since_recorded`), as admission does
    (`submission.service._user_decision_refused`). On a repair they said nothing: each
    redraft leaving out the picked ranking is refused naming the pick. A change typed
    on the card is the user speaking: the pick is named once, and the second draft
    leaving it out is admitted."""
    turn, plan = await _switched("ranking-count")
    renamed = {
        "steps": [
            {**MALAWI_PROGRAM["steps"][0]},
            {**MALAWI_PROGRAM["steps"][1], "id": "leaders"},
        ]
    }
    await turn.script([[("plan", renamed)]] * minimal_agent.MAX_PLAN_CALLS)
    runs: list[MinimalRun] = []
    planner = planner_adapter.run_minimal_planner

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        runs.append(run := await planner(state, **kwargs))
        return run

    node_input: dict[str, Any] = {"plan": plan.model_dump(mode="json")}
    if entry == "repair":
        node_input["refusal"] = {
            "code": "no_rows",
            "message": "The source holds no rows for these years.",
        }
    else:
        node_input["answer"] = {"amendment": "Call the ranking leaders."}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(planner_adapter, "run_minimal_planner", drafting)
        done = await turn.run(node_input)

    (run,) = runs
    spoke = user_spoke_since_recorded(DraftCall(turn.state), plan.version)
    if entry == "repair":
        assert not spoke
        assert run.problems["picked_step_dropped"] == minimal_agent.MAX_PLAN_CALLS
        assert isinstance(done, Next) and done.label != "ok"
    else:
        assert spoke
        assert run.problems["picked_step_dropped"] == 1
        assert isinstance(done, Next) and done.label == "ok"


@pytest.mark.parametrize(
    ("fixes", "entry"),
    [("count", "amendment"), ("nothing", "amendment"), ("count", "resume")],
)
async def test_a_plan_holding_picks_no_program_states_is_refused_and_keeps_them(
    monkeypatch: pytest.MonkeyPatch, fixes: str, entry: str
) -> None:
    """A plan holding the user's picks that projects to no program would lose them on
    a redraft from the card's words, so the entry is refused (`USER_PICK_NOT_HELD`) as
    an entry's own refusal (`PlannerAdapter._refused`), the plan kept, and no model
    called. It is refused before the entry writes anything: the session's steps hold
    no note of the user's change, and a resume on the keep question leaves its slot.
    A pick is any decision the user resolved that admission does not write itself,
    one fixing no field included, as the sum they agree to add (`{step}_combine`) is."""
    turn, plan = await _switched("ranking-count")
    if fixes == "nothing":
        plan = plan.model_copy(
            update={
                "decisions": [
                    d.model_copy(update={"fixes": None}) if d.slot == "top_donors_n" else d
                    for d in plan.decisions
                ]
            }
        )
    turn.state["plan"] = plan.model_dump_json()
    opened = {"plan": plan.model_dump(mode="json"), "answer": {"amendment": "Use 2023."}}
    if entry == "resume":
        await turn.script([[("ask_user", _ASK)]])
        paused = await turn.run(opened)
        assert isinstance(paused, Pause)
        asked = load_pending_ask(turn.state)
        assert asked is not None
        turn.state[answers_._PAUSED_KEEP_STATE_KEY] = {
            "asked_call_id": asked.call_id,
            "asked": [[MALAWI_SPEC, "published"]],
            "proposal": None,
        }
    requests = len(turn.model.requests)
    steps = copy.deepcopy(turn.state.get(SESSION_STEPS_KEY))
    keep = copy.deepcopy(turn.state.get(answers_._PAUSED_KEEP_STATE_KEY))
    answers: list[dict[str, Any]] = []
    call = PlannerAdapter.__call__

    async def answering(self: Any, **kwargs: Any) -> dict[str, Any]:
        answers.append(answer := await call(self, **kwargs))
        return answer

    monkeypatch.setattr(PlannerAdapter, "__call__", answering)
    # A stored plan with no program, and none it projects to.
    drop_program(turn.state)
    monkeypatch.setattr(switch_outcome, "_program", lambda prior, state: None)
    if entry == "resume":
        done = await turn.resume(opened, _text_answer("Keep them."))
    else:
        done = await turn.run(opened)

    assert isinstance(done, Next) and done.label == "pending_refusal"
    # The card keeps the plan, with why nothing was recorded.
    assert done.output["refusal_note"]
    assert done.output["version"] == plan.version
    assert len(turn.model.requests) == requests
    (answer,) = answers
    assert answer == PlannerAdapter._refused(
        {"code": ProblemCode.USER_PICK_NOT_HELD.value, "detail": {}}
    )
    assert turn.state.get(SESSION_STEPS_KEY) == steps
    assert turn.state.get(answers_._PAUSED_KEEP_STATE_KEY) == keep


@pytest.mark.parametrize(
    ("switches", "noted"),
    [
        (
            [(CONSTANT_PRICES, False), (CURRENT_PRICES, False), (CONSTANT_PRICES, False)],
            [CONSTANT_PRICES, CURRENT_PRICES, CONSTANT_PRICES],
        ),
        ([(CONSTANT_PRICES, False), (CONSTANT_PRICES, False)], [CONSTANT_PRICES] * 2),
        ([(CONSTANT_PRICES, False), (CONSTANT_PRICES, True)], [CONSTANT_PRICES]),
        ([(CONSTANT_PRICES, False), (CURRENT_PRICES, True)], [CONSTANT_PRICES, CURRENT_PRICES]),
    ],
    ids=["switch-back", "repeat-entry", "resume", "resume-otherwise"],
)
def test_each_entry_a_prices_switch_opens_notes_it(
    switches: list[tuple[str, bool]], noted: list[str]
) -> None:
    """Admission reads the user's prices off the latest switch of their row
    (`planner.call.prices_answers`), so each entry a switch opens notes it, a repeat
    of the latest included; a resumed run of the entry notes it only where the latest
    switch picked otherwise. A session answer of another shape is passed over."""
    state: dict[str, Any] = {}
    note_step(state, Step(kind="answer", body={"result": "the user's words"}))

    def pick(chosen: str) -> DecisionPick:
        return DecisionPick(
            slot=f"user_prices_{MALAWI_SPEC}",
            chosen=chosen,
            origin_fixes=DecisionFixes(),
            replaced_readings=(),
            replaced_kinds=(),
            cited_by_every=(),
            cited_by_any=(),
            kept_requirements={},
            kept_decisions={},
        )

    for chosen, resuming in switches:
        switch_outcome.note_switch(state, pick(chosen), resuming=resuming)

    found = [
        step.body["result"]["switch"]["option_id"]
        for step in session_steps(state)
        if step.kind == "answer" and isinstance(step.body["result"], dict)
    ]
    assert found == [decision_option_id(chosen) for chosen in noted]


async def test_an_amendment_is_noted_once_across_its_entrys_resume() -> None:
    """The user's change typed on the card is noted as their speaking when the entry
    opens, and not again when its run resumes on an answer."""
    turn = await _Turn.open(MALAWI)
    ask = {"questions": [{"question": "Which years should the ranking cover?"}]}
    await turn.script([[("plan", MALAWI_PROGRAM)], [("ask_user", ask)], [("plan", MALAWI_PROGRAM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    plan = Plan.model_validate_json(turn.state["plan"])
    opened = {"plan": plan.model_dump(mode="json"), "answer": {"amendment": "Use 2023."}}
    paused = await turn.run(opened)
    assert isinstance(paused, Pause)

    # The node resumes on the input its entry opened with.
    await turn.resume(opened, _text_answer("The last five years."))

    amendments = [
        step
        for step in session_steps(turn.state)
        if step.kind == "answer" and "amendment" in (step.body.get("result") or {})
    ]
    assert len(amendments) == 1


FRANCE = "rank-france-oda-by-sector-2024"
# France's ODA by sector ranked, and each sector's share of the total across them.
FRANCE_SHARES = {
    "steps": [
        {"id": "oda", "op": "read", "spec": "spec_6a1cf7b6572b9482e13b90957d3cd867", "to": "2024"},
        {"id": "ranked", "op": "top_n", "of": "oda", "by": "sector", "n": 0, "ask": [0]},
        {"id": "shares", "op": "share_of_total", "of": "oda", "over": "sector", "ask": [1]},
    ]
}


# Each sector's share of France's ODA over a total by sector of the same read.
FRANCE_SECTOR_SHARES = {
    "steps": [
        FRANCE_SHARES["steps"][0],
        {"id": "sectors", "op": "aggregate", "of": "oda", "by": "sector", "how": "sum"},
        {"id": "ranked", "op": "top_n", "of": "sectors", "by": "sector", "n": 0, "ask": [0]},
        {"id": "per_sector", "op": "aggregate", "of": "oda", "by": "sector", "how": "sum"},
        {
            "id": "shares",
            "op": "share_of",
            "of": "sectors",
            "per": "per_sector",
            "how": "share",
            "ask": [1],
        },
    ]
}


@pytest.mark.parametrize(
    "program", [FRANCE_SHARES, FRANCE_SECTOR_SHARES], ids=["over-the-whole", "over-each-sector"]
)
async def test_a_per_axis_switch_of_a_pooled_share_is_refused_under_its_row(
    program: dict[str, Any],
) -> None:
    """Each sector's share divides by the total across the sectors, which no sector
    keys, or by a by-sector total of the same read, which divides each sector by
    itself (`compiler.compile.CompileIssueCode.DEGENERATE_SIDES`). The card lists the
    pooled decision's other option, and a switch to it is the server's revision,
    which the compiler refuses: the refusal shows under the row, the plan kept, with
    no model call."""
    turn = await _Turn.open(FRANCE)
    await turn.script([[("plan", program)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    plan = Plan.model_validate_json(turn.state["plan"])
    (pooled,) = [d for d in plan.decisions if d.slot == "shares_total"]
    assert tuple(pooled.options) == ("pooled", "per_axis")

    done = await turn.run(_pick_input(turn, plan, "shares_total", "per_axis"))

    assert isinstance(done, Next) and done.label == "pending_refusal"
    assert done.output["switch_failed"]["reason"]
    assert len(turn.model.requests) == 1
    assert Plan.model_validate_json(turn.state["plan"]) == plan


async def _drafted_malawi(redraft: dict[str, Any] = MALAWI_PROGRAM) -> tuple[_Turn, Plan]:
    """The Malawi turn with its first draft on the card, the model then sending
    `redraft`."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)], [("plan", redraft)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    return turn, Plan.model_validate_json(turn.state["plan"])


def _pick_input(turn: _Turn, plan: Plan, slot: str, chosen: str) -> dict[str, Any]:
    """The planner node's input for a switch of `slot`'s row on `plan`'s card to `chosen`,
    the pick read off the plan as the planner states it, each windowed copy and
    aligned pin of the turn's state taken back to its origin, as the approval node
    reads it (`harness.graph.approve`)."""
    switch = {"choice_id": f"decision/{slot}", "option_id": decision_option_id(chosen)}
    pick = decision_pick(
        plan,
        choice_id=switch["choice_id"],
        option_id=switch["option_id"],
        to_origin=windowed_origins(turn.state),
        alignments=alignments(turn.state),
    )
    assert pick is not None
    return {
        "plan": plan.model_dump(mode="json"),
        "pick": pick.model_dump(mode="json"),
        "switch": switch,
    }


async def test_a_pick_the_server_cannot_apply_is_refused_under_its_row() -> None:
    """A planner decision fixing two fields, the ranking's limit and its direction,
    which the option's words alone do not state: the server cannot apply the pick,
    and no model drafts it. The entry ends refused under the switched row, the plan
    on the card as it was."""
    turn, drafted = await _drafted_malawi()
    dumped = drafted.model_dump(mode="json")
    (rank,) = [r for r in dumped["evidence_requirements"] if r["id"] == "top_donors"]
    for decision in dumped["decisions"]:
        if decision["slot"] == "top_donors_n":
            decision["fixes"]["direction"] = rank["direction"]
    plan = Plan.model_validate(dumped)
    turn.state["plan"] = plan.model_dump_json()

    done = await turn.run(_pick_input(turn, plan, "top_donors_n", "5"))

    assert isinstance(done, Next) and done.label == "pending_refusal"
    assert len(turn.model.requests) == 1
    assert done.output["switch_failed"]["code"] == ProblemCode.USER_PICK_NOT_HELD
    assert done.output["switch_failed"]["reason"] == refusal_reason(
        {"code": ProblemCode.USER_PICK_NOT_HELD.value}
    )
    assert Plan.model_validate_json(turn.state["plan"]) == plan


# Stored plans with no program on the card, which a switch may open on.
_LEGACY_PLANS = {
    plan["id"]: plan["plan"]
    for plan in json.loads(
        (
            Path(__file__).resolve().parents[2] / "fixtures" / "legacy_compiled_plans.json"
        ).read_text()
    )
}


@pytest.mark.parametrize(
    ("plan_id", "slot", "chosen", "applied"),
    [
        ("growth-uk-total-oda-2010-2025/reference", "growth_change_type", "absolute", False),
        ("rank-dac-humanitarian-2019-and-2023/reference", "ranking_limit", "5", True),
        (
            "rank-france-bilateral-oda-recipients-2024/reference",
            "share_denominator_scope",
            "per_axis",
            True,
        ),
    ],
    ids=["growth-change", "ranking-limit", "share-scope"],
)
def test_the_server_applies_only_a_pick_a_draft_carries(
    plan_id: str, slot: str, chosen: str, applied: bool
) -> None:
    """The server applies a pick whose field a draft carries on a step
    (`planner.draft.PICKED_FIXES`), so the plan it revises projects with the pick. A
    growth's kind of change is no such field: its pick is refused."""
    plan = Plan.model_validate(_LEGACY_PLANS[plan_id])
    pick = DecisionPick.on_card(plan, slot=slot, chosen=chosen)

    assert (picked_revision(plan, pick) is not None) is applied


@pytest.mark.parametrize(
    ("priced", "final", "stage", "recorded"),
    [
        (False, False, "admission", False),
        (False, True, "admission", False),
        (True, False, "admission", False),
        (True, True, "admission", False),
        (True, False, "admission", True),
        (True, False, "translation", True),
        (True, False, "translation", False),
        (True, False, "ready", False),
        (True, False, "scope", False),
    ],
    ids=[
        "count-refused",
        "count-final",
        "prices-refused",
        "prices-final",
        "prices-refused-after-a-version",
        "prices-translation",
        "prices-translation-no-version",
        "prices-ready",
        "prices-scope",
    ],
)
async def test_a_refused_card_switch_is_drafted_only_for_a_parts_prices(
    monkeypatch: pytest.MonkeyPatch, priced: bool, final: bool, stage: str, recorded: bool
) -> None:
    """A switch of a planner decision whose revision is refused ends the entry with
    the refusal, and no model call. So does a switch of a part's prices that any stage
    but admission refused (`harness.planner_adapter.RevisionStage`), whatever version
    of the plan the revision left on record. A switch of a part's prices admission
    refused short of a final refusal falls through to the planner, and its revision
    leaves none of its writes for the redraft: the plan, the round count, the compile
    failures, the declines it earned and the readings it stored are as the entry
    opened them."""
    turn, drafted = await _drafted_malawi(MALAWI_TOP_FIVE)
    assert turn.adapter is not None
    plan = _priced(drafted) if priced else drafted
    turn.state["plan"] = plan.model_dump_json()
    refusal = {"code": "user_decision_contradicted", "text": "No.", "final": final, "stage": stage}

    async def refused(*, ctx: Any, **_: Any) -> dict[str, Any]:
        state = ctx.state
        state["plan"] = None
        if recorded:
            # A version of the revision on record.
            save_plan(state, plan.model_copy(update={"version": plan.version + 1}))
        save_plan_rounds(state, 4)
        state[COMPILE_FAILURES_STATE_KEY] = ["revised"]
        record_unsupported(state, UnsupportedOperation.NO_OPERATION_COVERS)
        state[ORCHESTRATOR_SEARCHES_KEY] = [*state[ORCHESTRATOR_SEARCHES_KEY], {"revised": 1}]
        return {"refused": refusal}

    seen: list[Any] = []

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        seen.append(
            (
                state["plan"] is not None,
                load_plan_rounds(state),
                state[COMPILE_FAILURES_STATE_KEY],
                load_unsupported(state),
                {"revised": 1} in state[ORCHESTRATOR_SEARCHES_KEY],
            )
        )
        return MinimalRun(brief=Brief(text="", skills_offered=(), skills_held_back=0))

    monkeypatch.setattr(turn.adapter, "revise", refused)
    monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)
    slot, chosen = (
        (f"user_prices_{MALAWI_SPEC}", CONSTANT_PRICES) if priced else ("top_donors_n", "5")
    )

    done = await turn.run(_pick_input(turn, plan, slot, chosen))

    assert isinstance(done, Next) and done.label == "pending_refusal"
    assert len(turn.model.requests) == 1
    assert seen == (
        [(True, 0, [], frozenset(), False)] if priced and not final and stage == "admission" else []
    )


def _priced(plan: Plan, basis: str = "current") -> Plan:
    """`plan` with the user's prices for the Malawi part, current unless `basis` says
    otherwise, as admission writes a pick of prices (`submission.prices_choice`)."""
    slot = f"user_prices_{MALAWI_SPEC}"
    prices = Decision(
        slot=slot,
        description="Which prices the part reads in.",
        options=[CURRENT_PRICES, CONSTANT_PRICES],
        chosen=CURRENT_PRICES if basis == "current" else CONSTANT_PRICES,
        resolved_by=ResolvedBy.USER,
        rationale="The user chose them.",
        fixes=DecisionFixes(prices=basis),
    )
    dumped = plan.model_dump(mode="json")
    dumped["decisions"].append(prices.model_dump(mode="json"))
    for requirement in dumped["evidence_requirements"]:
        if requirement["id"] == "oda":
            requirement["decision_ids"].append(slot)
            requirement["unit"] = {
                "currency": "USD",
                "prices": basis,
                **({"base_year": 2023} if basis == "constant" else {}),
            }
    return Plan.model_validate(dumped)


async def test_a_pick_of_a_parts_prices_is_set_on_the_unit_and_held_into_the_planners_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server states the picked prices on each citing requirement's unit. Where
    admission refuses that, as it does when the pin serves other prices, the planner
    drafts it with the pick held and the switch of the row among the session's steps,
    so admission writes the user's prices."""
    turn, drafted = await _drafted_malawi()
    assert turn.adapter is not None
    plan = _priced(drafted)
    slot = f"user_prices_{MALAWI_SPEC}"
    pick = DecisionPick.on_card(
        statement(plan, to_origin=windowed_origins(turn.state), alignments=alignments(turn.state)),
        slot=slot,
        chosen=CONSTANT_PRICES,
    )
    revision = picked_revision(plan, pick)
    assert revision is not None
    (requirement,) = revision[0]
    assert requirement["unit"]["prices"] == "constant"
    revised: list[dict[str, Any]] = []

    async def refused(**kwargs: Any) -> dict[str, Any]:
        revised.append(kwargs)
        assert held_pick(turn.state) == pick
        refusal = {"code": "user_decision_contradicted", "text": "No.", "final": False}
        return {"refused": {**refusal, "stage": "admission"}}

    held: list[Any] = []

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        held.append((held_pick(state), prices_chosen(DraftCall(state)), kwargs["change"]))
        return MinimalRun(brief=Brief(text="", skills_offered=(), skills_held_back=0))

    monkeypatch.setattr(turn.adapter, "revise", refused)
    monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)
    turn.state["plan"] = plan.model_dump_json()

    done = await turn.run(_pick_input(turn, plan, slot, CONSTANT_PRICES))

    assert isinstance(done, Next) and done.label == "pending_refusal"
    (kwargs,) = revised
    assert kwargs["decisions"] == []
    ((pick_held, chosen, change),) = held
    assert pick_held == pick
    assert chosen[MALAWI_SPEC].prices == "constant"
    assert change.startswith(f"Change the plan to use {CONSTANT_PRICES!r}")


async def test_a_prices_switch_the_server_applies_holds_into_a_later_repair() -> None:
    """A switch of a part's prices row is noted among the session's steps as its entry
    opens, the server's revision applying it included, so a repair entry later in the
    turn reads the user's prices (`planner.call.prices_chosen`). Its draft states no
    unit, which a read of a reading never does: lowering writes the unit the user's
    prices put the read in (`planner.draft.user_units`), and admission admits it as
    theirs."""
    turn, drafted = await _drafted_malawi()
    plan = _priced(drafted, "constant")
    turn.state["plan"] = plan.model_dump_json()
    slot = f"user_prices_{MALAWI_SPEC}"
    node_input = _pick_input(turn, plan, slot, CURRENT_PRICES)
    # Studio records the switch as the answer to the approval card, which the
    # server's revision reads.
    turn.ctx.transcript.append(
        transcript.pause(kind="approval", interrupt_id="card", round=1, payload={}, message="")
    )
    turn.ctx.transcript.append(
        transcript.answer(interrupt_id="card", round=1, value={"switch": node_input["switch"]})
    )

    switched = await turn.run(node_input)

    assert isinstance(switched, Next) and switched.label == "ok", switched
    assert len(turn.model.requests) == 1
    revised = Plan.model_validate_json(turn.state["plan"])
    await turn.script([[("plan", MALAWI_PROGRAM)]])

    repaired = await turn.run(
        {
            "plan": revised.model_dump(mode="json"),
            "refusal": {"code": "no_rows", "message": "The source holds no rows."},
        }
    )

    assert isinstance(repaired, Next) and repaired.label == "ok", repaired
    assert prices_chosen(DraftCall(turn.state))[MALAWI_SPEC].prices == "current"
    landed = Plan.model_validate_json(turn.state["plan"])
    (read,) = [r for r in landed.evidence_requirements if r.id == "oda"]
    assert read.unit is not None and read.unit.prices == "current"
    (prices,) = [d for d in landed.decisions if d.slot == slot]
    assert (prices.chosen, prices.resolved_by) == (CURRENT_PRICES, ResolvedBy.USER)


async def test_admission_refusing_a_prices_pick_names_its_stage_and_the_planner_drafts_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Admission refuses the server's revision of a pick of a part's prices the pin
    does not serve, and the refusal names admission as its stage
    (`harness.planner_adapter.RevisionStage`), so the planner drafts the pick."""
    turn, drafted = await _drafted_malawi()
    assert turn.adapter is not None
    plan = _priced(drafted)
    turn.state["plan"] = plan.model_dump_json()
    slot = f"user_prices_{MALAWI_SPEC}"
    answers: list[dict[str, Any]] = []
    revise = turn.adapter.revise

    async def spied(**kwargs: Any) -> dict[str, Any]:
        answers.append(answer := await revise(**kwargs))
        return answer

    drafts: list[Any] = []

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        drafts.append(kwargs["change"])
        return MinimalRun(brief=Brief(text="", skills_offered=(), skills_held_back=0))

    monkeypatch.setattr(turn.adapter, "revise", spied)
    monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)

    await turn.run(_pick_input(turn, plan, slot, CONSTANT_PRICES))

    ((refused,),) = [[a["refused"]] for a in answers]
    assert (refused["stage"], refused["final"]) == ("admission", False)
    assert len(drafts) == 1


async def test_an_earlier_turns_skill_descriptions_reach_the_brief_through_the_ledger() -> None:
    """A turn's readings carry the descriptions of the skills they name into the
    conversation's ledger, so a later turn reading them lists each with its own."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    stated = dict(turn.state[ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY])
    assert stated
    conversation = ConversationState(conversation_id="c")
    conversation.begin_turn()
    keep_turn_records(conversation, turn.state)
    conversation.close_turn(final_text="done")
    ledger = conversation.prior_ledger_state()
    assert ledger is not None and ledger["skills"] == stated
    # The later turn reads the earlier turn's readings and searches nothing itself.
    turn.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = ledger
    turn.state[ORCHESTRATOR_SEARCHES_KEY] = []
    turn.state[ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY] = {}

    await turn.run()

    (skill_id, description) = next(iter(stated.items()))
    assert f"\n- {skill_id}: {' '.join(description.split())[:120]}" in turn.brief()


async def test_a_tool_that_raises_refuses_the_turn_as_the_planners_tool_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("get_skill", {"skill_id": "any"})]])

    async def raising(*_: Any, **__: Any) -> str:
        raise RuntimeError("the skill store fell over")

    monkeypatch.setattr(minimal_agent, "read_skill_page", raising)

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "refused"
    assert done.output["code"] == StopCode.PLANNER_TOOL_FAILED
    assert len(turn.model.requests) == 1


async def _no_executor(*, tool: str, args: dict[str, object]) -> dict[str, object]:
    del tool, args
    return {"outcome": "ok"}


async def _skill_page(*_: Any, **__: Any) -> str:
    return "A method note."


async def test_studio_shows_a_minimal_run_on_the_status_lines_the_served_planner_drew(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skill read notes itself on the line running, a `plan` call opens the
    checking line, a refused draft opens the reworking line, and the compiled one
    completes the checking line with the data of the plan it recorded, in the words
    Studio shows for the planner's calls (`harness.studio_translate`)."""
    monkeypatch.setattr(minimal_agent, "read_skill_page", _skill_page)
    turn = await _Turn.open(MALAWI)
    await turn.script(
        [
            [("get_skill", {"skill_id": "oda-measures"})],
            [("plan", UNKNOWN_READ), ("plan", MALAWI_PROGRAM)],
            [("plan", MALAWI_PROGRAM)],
        ]
    )
    events: list[Any] = []
    turn.ctx.emit = events.append

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "ok"
    assert [type(event) for event in events] == [
        PlannerStarted,
        *[PlannerResponse, PlannerAnswers] * 3,
    ]
    # The second `plan` call of a response is refused unread and changes no line.
    refused = events[4]
    assert [answer.name for answer in refused.answers] == ["plan", "plan"]
    translator = _Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=_RecordingExecutor(_no_executor, store=unconnected_store()),
    )
    frames = [
        frame
        for event in [*events, NodeDone("planner", "ok", {})]
        for frame in await translated(translator, event)
    ]
    lines = [(frame.label, frame.status.value, frame.detail) for frame in frames]
    plan = Plan.model_validate_json(turn.state["plan"])
    assert lines == [
        ("Working on a plan", "running", None),
        ("Working on a plan", "running", "reading a method note"),
        ("Working on a plan", "running", ""),
        ("Working on a plan", "complete", None),
        ("Checking the plan against the data", "running", None),
        ("Checking the plan against the data", "complete", None),
        ("Reworking the draft", "running", None),
        ("Reworking the draft", "complete", None),
        ("Checking the plan against the data", "running", None),
        ("Checking the plan against the data", "complete", lines[-1][2]),
    ]
    assert lines[-1][2] and plan.evidence_requirements


@pytest.mark.parametrize("ending", ["after-an-ask", "last-generation"])
async def test_a_plan_call_answered_as_the_run_ends_closes_its_status_line(ending: str) -> None:
    """An ask the user is put ends the run, and a `plan` call after it in the same
    response runs nothing (`planner.minimal.declaration.NOT_RUN`); a refused draft on the last
    generation ends the run too (`PlannerAnswers.ended`). Either answer completes the
    line the call opened and opens no rework line."""
    turn = await _Turn.open(MALAWI)
    ask = {"questions": [{"question": "Which years should the ranking cover?"}]}
    if ending == "after-an-ask":
        await turn.script([[("ask_user", ask), ("plan", MALAWI_PROGRAM)]])
    else:
        await turn.script([[("plan", UNKNOWN_READ)]] * minimal_agent.MAX_GENERATIONS)
    events: list[Any] = []
    turn.ctx.emit = events.append

    done = await turn.run()

    assert isinstance(done, Pause if ending == "after-an-ask" else Next)
    answers = [event for event in events if isinstance(event, PlannerAnswers)][-1]
    assert answers.ended
    if ending == "after-an-ask":
        assert [a.response for a in answers.answers if a.name == "plan"] == [{"outcome": "not_run"}]
    translator = _Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=_RecordingExecutor(_no_executor, store=unconnected_store()),
    )
    opened = [
        frame
        for event in events[: events.index(answers)]
        for frame in await translated(translator, event)
    ]
    checking = opened[-1]
    assert (checking.label, checking.status.value) == (
        "Checking the plan against the data",
        "running",
    )

    (closed,) = await translated(translator, answers)

    assert (closed.step_id, closed.status.value) == (checking.step_id, "complete")


async def test_a_resume_on_the_minimal_planner_clears_the_keep_question_slot() -> None:
    """A turn paused on a stored keep question resumes on the served planner: the
    slot is read once and cleared, and the redraft reads the user's reply."""
    turn = await _Turn.open(MALAWI)
    ask = {"questions": [{"question": "Keep the datasets as published?"}]}
    await turn.script([[("ask_user", ask)], [("plan", MALAWI_PROGRAM)]])
    paused = await turn.run()
    assert isinstance(paused, Pause)
    asked = load_pending_ask(turn.state)
    assert asked is not None
    turn.state[answers_._PAUSED_KEEP_STATE_KEY] = {
        "asked_call_id": asked.call_id,
        "asked": [[MALAWI_SPEC, "published"]],
        "proposal": None,
    }

    done = await turn.resume({}, _text_answer("Keep them."))

    assert isinstance(done, Next) and done.label == "ok"
    assert turn.state[answers_._PAUSED_KEEP_STATE_KEY] is None
    assert "Keep them." in turn.brief(1)


async def test_a_minimal_run_writes_its_responses_and_answers_to_the_transcript() -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])

    await turn.run()

    planner = [record for record in turn.ctx.transcript.records if record.agent == "planner"]
    assert [record.kind for record in planner] == [RESPONSE, ANSWERS]
    (call,) = planner[0].body["parts"]
    assert call["function_call"]["name"] == "plan"
    (answer,) = planner[1].body["parts"]
    assert answer["function_response"]["response"] == {"outcome": "ok"}


async def test_a_minimal_run_traces_each_model_call_with_its_usage(
    exported_spans: Any,
) -> None:
    """Langfuse reads a run as an agent run holding a generation per model call,
    carrying the call's usage, and a tool call per `plan`."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", UNKNOWN_READ)], [("plan", MALAWI_PROGRAM)]])

    await turn.run()

    spans = {span.name: span for span in exported_spans.get_finished_spans()}
    run = spans[f"invoke_agent {AGENT_NAME}"]
    calls = [span for span in exported_spans.get_finished_spans() if span.name.startswith("chat ")]
    tools = [
        span for span in exported_spans.get_finished_spans() if span.name == "execute_tool plan"
    ]
    assert len(calls) == 2 and len(tools) == 2
    assert {span.parent.span_id for span in calls} == {run.context.span_id}
    for span in calls:
        assert span.attributes["gen_ai.operation.name"] == "chat"
        assert span.attributes["gen_ai.agent.name"] == AGENT_NAME
        assert "langfuse.observation.usage_details" in span.attributes
        assert span.attributes["gen_ai.usage.input_tokens"] > 0


async def test_a_call_sent_again_bills_its_generation_both_attempts_under_its_own_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call Gemini ended on a malformed function call is sent again
    (`harness.gemini_wire.GeminiStream`); the run's generation counts the usage of
    both attempts, each heard by the turn under the minimal planner's role. A call
    of a tool the planner does not declare is recorded on the run."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("search", {"query": "ODA to Malawi"})], [("plan", MALAWI_PROGRAM)]])
    answer = turn.model._answer

    async def malformed_first(index: int) -> Any:
        if index == 1:
            yield types.GenerateContentResponse(
                candidates=[
                    types.Candidate(finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL)
                ],
                usage_metadata=validate.SCRIPTED_USAGE,
            )
            return
        async for chunk in answer(index - 1 if index > 1 else index):
            yield chunk

    turn.model._answer = malformed_first
    runs: list[MinimalRun] = []
    planner = planner_adapter.run_minimal_planner

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        runs.append(run := await planner(state, **kwargs))
        return run

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)
    heard: list[ModelCall] = []
    token = current_model_usage.set(heard.append)
    try:
        done = await turn.run()
    finally:
        current_model_usage.reset(token)

    assert isinstance(done, Next) and done.label == "ok"
    (run,) = runs
    assert run.unknown_calls == ["search"]
    prompt = validate.SCRIPTED_USAGE.prompt_token_count
    assert [g.prompt_tokens for g in run.generations] == [prompt, 2 * prompt]
    assert [call.role for call in heard] == ["minimal_planner"] * 3


def _thinking_first(turn: _Turn, signature: bytes | None) -> None:
    """Have each of `turn`'s scripted generations open with a thought summary in two
    chunks, the second signed with `signature`."""
    answer = turn.model._answer

    async def thinking(index: int) -> Any:
        for text, signed in (("Weighing ", None), ("the donors.", signature)):
            part = types.Part(text=text, thought=True, thought_signature=signed)
            yield types.GenerateContentResponse(
                candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))]
            )
        async for chunk in answer(index):
            yield chunk

    turn.model._answer = thinking


@pytest.mark.parametrize("signature", [None, b"signed"], ids=["unsigned", "signed"])
async def test_a_thought_summary_reaches_the_events_and_spans_as_the_served_planners_did(
    monkeypatch: pytest.MonkeyPatch, exported_spans: Any, signature: bytes | None
) -> None:
    """The run asks for thought summaries at the planner's own level. A summary
    reaches the call's span whole, with span content on; a signed one is also kept on
    the response's event, its transcript record and the next request, and an unsigned
    one is left out of them (`harness.gemini_agent.without_unsigned_thoughts`). Studio draws the same lines."""
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY")
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", UNKNOWN_READ)], [("plan", MALAWI_PROGRAM)]])
    _thinking_first(turn, signature)
    events: list[Any] = []
    turn.ctx.emit = events.append

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "ok"
    thinking = turn.model.requests[0].config.thinking_config
    assert (thinking.thinking_level, thinking.include_thoughts) == (
        types.ThinkingLevel.LOW,
        True,
    )
    thought = types.Part(text="Weighing the donors.", thought=True, thought_signature=signature)
    kept = [thought] if signature else []
    responses = [event for event in events if isinstance(event, PlannerResponse)]
    assert [list(r.parts[:-1]) for r in responses] == [kept, kept]
    assert turn.model.requests[1].contents[1].parts[:-1] == kept
    recorded = [r for r in turn.ctx.transcript.records if r.kind == RESPONSE]
    assert [len(r.body["parts"]) for r in recorded] == [len(kept) + 1] * 2
    calls = [s for s in exported_spans.get_finished_spans() if s.name.startswith("chat ")]
    for span in calls:
        (output,) = json.loads(span.attributes["gen_ai.output.messages"])
        assert output["parts"][0] == {"type": "thinking", "content": "Weighing the donors."}
    translator = _Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=_RecordingExecutor(_no_executor, store=unconnected_store()),
    )
    labels = [
        frame.label
        for event in [*events, NodeDone("planner", "ok", {})]
        for frame in await translated(translator, event)
    ]
    assert labels == [
        "Working on a plan",
        "Working on a plan",
        "Checking the plan against the data",
        "Checking the plan against the data",
        "Reworking the draft",
        "Reworking the draft",
        "Checking the plan against the data",
        "Checking the plan against the data",
    ]


async def _base_program(task_id: str) -> dict[str, Any]:
    """The program the reference payload of `task_id`'s base task projects to
    (`planner.draft.project`)."""
    task = next(task for task in entry.load_every_task() if task.id == task_id)
    base = next(t for t in entry.load_tasks() if t.id == task.recording_id)
    payload = validate.task_payloads(base)[0]
    admitted = await validate.accepted_run(base, entry.load_recording(base.id), payload)
    draft = project(Proposal(**payload.body), Readings.from_state(admitted.state))
    return draft.model_dump(mode="json", by_alias=True, exclude_defaults=True)


@pytest.mark.parametrize("raises", [False, True], ids=["ends", "raises"])
async def test_an_entry_stores_searched_pins_and_closes_its_cut_calls_however_it_ends(
    monkeypatch: pytest.MonkeyPatch, raises: bool
) -> None:
    """The run reads the request's wall-clock bound and keeps cut discovery calls in
    the entry's own `CutCalls`; the entry stores the searched pins and cancels what is
    still kept on the way out (`PlannerAdapter.__call__`)."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    seen: list[Any] = []
    stored: list[Any] = []
    planner = planner_adapter.run_minimal_planner

    async def spied(*args: Any, **kwargs: Any) -> Any:
        cut = current_cut_calls.get()
        time_left = current_discovery_time_left.get()
        assert cut is not None and time_left is not None
        kept = asyncio.create_task(asyncio.sleep(60))
        cut.keep(b"resolve_definition", cast(Any, kept))
        seen.append((time_left(), kept))
        if raises:
            raise RuntimeError("the run fell over")
        return await planner(*args, **kwargs)

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", spied)
    monkeypatch.setattr(planner_adapter, "store_searched_pin_readings", stored.append)
    budget = TurnBudget(model_time_s=90, model_calls_max=10, wall_s=600, first_chunk_s=12)
    token = current_turn_budget.set(budget)
    try:
        if raises:
            with pytest.raises(RuntimeError):
                await turn.run()
        else:
            done = await turn.run()
            assert isinstance(done, Next) and done.label == "ok"
    finally:
        current_turn_budget.reset(token)

    ((time_left, kept),) = seen
    assert 0 < time_left <= 600
    assert kept.cancelled()
    assert stored == [turn.state]
    assert current_cut_calls.get() is None
    assert current_discovery_time_left.get() is None


@pytest.mark.parametrize("when", ["before", "after"])
async def test_an_entry_on_a_closed_turn_budget_ends_on_the_bound_that_closed(
    monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """A budget closed before the entry sends no request; one that closes as the run
    ends on a refusal of its own reports the bound (`PlannerAdapter._entry_answer`)."""
    turn = await _Turn.open(MALAWI)
    budget = TurnBudget(model_time_s=90, model_calls_max=10, wall_s=600, first_chunk_s=12)
    if when == "before":
        await turn.script([[("plan", MALAWI_PROGRAM)]])
        budget.close(StopCode.TURN_WALL_TIME_SPENT)
    else:
        await turn.script([[("plan", UNKNOWN_READ)]] * minimal_agent.MAX_GENERATIONS)
        planner = planner_adapter.run_minimal_planner

        async def closing(*args: Any, **kwargs: Any) -> Any:
            run = await planner(*args, **kwargs)
            budget.close(StopCode.TURN_WALL_TIME_SPENT)
            return run

        monkeypatch.setattr(planner_adapter, "run_minimal_planner", closing)
    token = current_turn_budget.set(budget)
    try:
        done = await turn.run()
    finally:
        current_turn_budget.reset(token)

    assert isinstance(done, Next) and done.label == "refused"
    assert done.output["code"] == StopCode.TURN_WALL_TIME_SPENT
    if when == "before":
        assert turn.model.requests == []


async def test_a_ready_plan_not_awaiting_approval_fails_the_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run reporting a compiled plan whose status is not `PENDING_APPROVAL` fails the
    entry loudly (`PlannerAdapterError`) and shows no approvable plan."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    planner = planner_adapter.run_minimal_planner

    async def drafting(*args: Any, **kwargs: Any) -> MinimalRun:
        run = await planner(*args, **kwargs)
        assert run.ending == "compiled" and run.plan is not None
        run.plan = run.plan.model_copy(update={"status": PlanStatus.DRAFT})
        return run

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)

    with pytest.raises(planner_adapter.PlannerAdapterError):
        await turn.run()


@pytest.mark.parametrize("covered", [True, False], ids=["checkpointed", "uncovered"])
async def test_a_stream_resumed_over_output_no_token_covers_fails_as_a_dropped_stream(
    covered: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """google-genai resumes a dropped stream from its last continuation token. Output
    after that token would repeat, so the entry fails as a dropped connection the turn
    may retry (`StreamResumedError`), asks nothing, and logs a warning naming it."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])

    async def resumed(**_: Any) -> Any:
        async def chunks() -> Any:
            yield types.GenerateContentResponse(
                response_id="first",
                candidates=[
                    types.Candidate(
                        content=types.Content(role="model", parts=[types.Part(text="Drafting.")]),
                        continuation_token=b"token" if covered else None,
                    )
                ],
            )
            yield types.GenerateContentResponse(
                response_id="second",
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role="model",
                            parts=[types.Part.from_function_call(name="plan", args=MALAWI_PROGRAM)],
                        ),
                        finish_reason=types.FinishReason.STOP,
                    )
                ],
                usage_metadata=validate.SCRIPTED_USAGE,
            )

        return chunks()

    turn.model.client.aio.models.generate_content_stream = resumed

    if covered:
        done = await turn.run()
        assert isinstance(done, Next) and done.label == "ok"
        return
    with (
        caplog.at_level("WARNING", logger=planner_adapter.logger.name),
        pytest.raises(StreamResumedError),
    ):
        await turn.run()
    assert turn.state[PENDING_ASK_STATE_KEY] is None
    (warned,) = [r for r in caplog.records if r.name == planner_adapter.logger.name]
    assert warned.levelname == "WARNING" and isinstance(
        tuple(warned.args or ())[-1], StreamResumedError
    )


async def test_an_answered_minimal_ask_elects_the_candidate_the_user_picked() -> None:
    """The minimal ask's pause carries the candidates it offered, so a revision's
    readers see the user's pick of one as an elected candidate
    (`planner.call.elected_spec_ids`)."""
    question = {
        "questions": [
            {
                "question": "Which source should the ranking read?",
                "options": [{"label": "Aid to Malawi", "spec_id": MALAWI_SPEC}],
            }
        ]
    }
    turn = await _Turn.open(MALAWI)
    await turn.script([[("ask_user", question)], [("plan", MALAWI_PROGRAM)]])
    paused = await turn.run()
    assert isinstance(paused, Pause)
    answer = {"answers": {"q1": {"kind": "option", "spec_id": MALAWI_SPEC}}}
    turn.ctx.transcript.append(
        transcript.pause(
            kind=paused.kind,
            interrupt_id="int-1",
            round=1,
            payload=paused.payload,
            message=paused.message,
        )
    )
    turn.ctx.transcript.append(transcript.answer(interrupt_id="int-1", round=1, value=answer))

    call = SessionCall(turn.ctx.transcript.records, turn.state, None)
    elected = CallSession(call).elected_spec_ids()

    assert elected == {MALAWI_SPEC}


@pytest.mark.parametrize("first", [True, False], ids=["first-draft", "repair"])
async def test_only_a_first_draft_may_decline_an_ask_no_operation_covers(first: bool) -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next)
    if not first:
        prior = Plan.model_validate_json(turn.state["plan"])
        refusal = {"code": "no_rows", "message": "The source holds no rows for these years."}
        done = await turn.run({"plan": prior.model_dump(mode="json"), "refusal": refusal})
        assert isinstance(done, Next)

    declines = load_optional_declines(turn.state)

    assert (UnsupportedOperation.NO_OPERATION_COVERS in declines) is first


async def test_a_program_declining_every_ask_ends_the_entry_on_a_final_refusal() -> None:
    """A program of declines alone goes to admission, whose `nothing_to_plan` ends the
    entry at once on a final refusal naming the declined asks, with no plan."""
    turn = await _Turn.open(MALAWI)
    declined = {"steps": [], "declined": [{"ask": 0, "why": "no_operation_covers"}]}
    await turn.script([[("plan", declined)]] * minimal_agent.MAX_PLAN_CALLS)

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "refused"
    assert (done.output["code"], done.output["final"]) == (ProblemCode.NOTHING_TO_PLAN, True)
    assert load_asks(turn.state)[0] in done.output["text"]
    assert len(turn.model.requests) == 1
    assert turn.state.get("plan") is None


async def test_a_translation_failing_the_same_way_twice_ends_the_entry() -> None:
    """A translation referred back marked `repeated` ends the entry on its closing
    refusal (`harness.planner_run.closing_refusal`), with no further translation."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]] * minimal_agent.MAX_PLAN_CALLS)
    referrals: list[dict[str, Any]] = []

    async def failing(call: Any) -> dict[str, object]:
        del call
        referrals.append(
            {
                "outcome": "invalid_input",
                "kind": "requirement_needs_repair",
                "reason": "the period cannot be read",
                "requirement_id": "top_donors",
                "constraint": "period_unreadable",
                "repeated": bool(referrals),
            }
        )
        return referrals[-1]

    assert turn.adapter is not None
    turn.adapter._translate = failing

    done = await turn.run()

    closing = closing_refusal(referrals[-1])
    assert closing is not None and closing["code"] == StopCode.TRANSLATION_REPEATED
    assert isinstance(done, Next) and done.label == "refused"
    assert done.output == {
        "text": refusal_sentence(closing),
        "final": True,
        "code": StopCode.TRANSLATION_REPEATED,
    }
    assert len(referrals) == 2


async def test_a_picks_refused_redraft_says_why_under_the_switched_row_in_the_plans_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pick of a part's prices the planner drafts and fails is shown under the row
    the user switched, with the plan's own words, as a switch the server revised is;
    the pick's change is the server's sentence, so the entry is no amendment of the
    user's words."""
    turn = await _Turn.open(MALAWI)
    await turn.script(
        [[("plan", MALAWI_PROGRAM)], *[[("plan", UNKNOWN_READ)]] * minimal_agent.MAX_GENERATIONS]
    )
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    plan = _priced(Plan.model_validate_json(turn.state["plan"]))
    turn.state["plan"] = plan.model_dump_json()
    amending: list[bool] = []
    planner = planner_adapter.run_minimal_planner

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        run = await planner(state, **kwargs)
        amending.append(amendment_entry(state))
        return run

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)

    done = await turn.run(_pick_input(turn, plan, f"user_prices_{MALAWI_SPEC}", CONSTANT_PRICES))

    assert isinstance(done, Next) and done.label == "pending_refusal"
    assert amending == [False]
    failed = done.output["switch_failed"]
    assert failed["code"] == StopCode.PLAN_NOT_READY
    assert failed["reason"] == refusal_reason(
        {"code": StopCode.PLAN_NOT_READY, "detail": {}}, words=plan_display.plan_words(plan)
    )


async def test_the_run_span_names_the_conversation(exported_spans: Any) -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])

    await turn.run()

    (run,) = [
        span
        for span in exported_spans.get_finished_spans()
        if span.name == f"invoke_agent {AGENT_NAME}"
    ]
    assert run.attributes["gen_ai.conversation.id"] == turn.ctx.key.conversation_id


@pytest.mark.parametrize("opening", ["first-draft", "repair"])
async def test_an_entry_opens_and_closes_around_its_run(
    monkeypatch: pytest.MonkeyPatch, opening: str
) -> None:
    """The effects of a planner entry around its run (`PlannerAdapter.__call__`),
    observed at the run's first model request and once the entry ends. The run
    answers in words, so it ends on `StopCode.PLAN_NOT_READY`."""
    turn = await _Turn.open(MALAWI)
    node_input: dict[str, Any] = {}
    if opening == "repair":
        await turn.script([[("plan", MALAWI_PROGRAM)]])
        drafted = await turn.run()
        assert isinstance(drafted, Next) and drafted.label == "ok"
        prior = Plan.model_validate_json(turn.state["plan"])
        refusal = {"code": "cross_frame_unit_unbound", "step_id": "top_donors"}
        node_input = {"plan": prior.model_dump(mode="json"), "refusal": refusal}
        # A drafting record other than the graph's, which the entry reseeds.
        save_plan(turn.state, prior.model_copy(update={"version": prior.version + 5}))
    # What an earlier entry left, which this one clears or keeps.
    turn.state[COMPILE_FAILURES_STATE_KEY] = ["earlier"]
    save_plan_rounds(turn.state, 3)
    await turn.script([])
    seen: list[dict[str, Any]] = []
    stored: list[Any] = []
    opened = turn.model.client.aio.models.generate_content_stream

    async def observed(**kwargs: Any) -> Any:
        if not seen:
            state = turn.state
            seen.append(
                {
                    "cut_calls": current_cut_calls.get() is not None,
                    "time_left": current_discovery_time_left.get() is not None,
                    "resolving_once": resolution._current_resolving.get() is not None,
                    "rounds": load_plan_rounds(state),
                    "amendment": amendment_entry(state),
                    "pick": held_pick(state),
                    "compile_failures": state[COMPILE_FAILURES_STATE_KEY],
                    "declinable": UnsupportedOperation.NO_OPERATION_COVERS
                    in load_optional_declines(state),
                    "earned": load_unsupported(state),
                    "pins": bool(state.get(PIN_SOURCES_STATE_KEY)),
                    "plan": (plan := load_plan(state)) and plan.version,
                }
            )
        return await opened(**kwargs)

    turn.model.client.aio.models.generate_content_stream = observed
    monkeypatch.setattr(planner_adapter, "store_searched_pin_readings", stored.append)
    budget = TurnBudget(model_time_s=90, model_calls_max=10, wall_s=600, first_chunk_s=12)
    token = current_turn_budget.set(budget)
    try:
        done = await turn.run(node_input)
    finally:
        current_turn_budget.reset(token)

    first = opening == "first-draft"
    assert seen[0] == {
        "cut_calls": True,
        "time_left": True,
        "resolving_once": True,
        "rounds": 0,
        "amendment": False,
        "pick": None,
        "compile_failures": [],
        "declinable": first,
        "earned": frozenset() if first else {UnsupportedOperation.NO_OPERATION_COVERS},
        "pins": True,
        # A first draft goes on no plan; any other entry on the graph's record.
        "plan": None if first else prior.version,
    }
    assert isinstance(done, Next)
    assert done.label == ("refused" if first else "pending_refusal")
    if first:
        assert done.output["code"] == StopCode.PLAN_NOT_READY
    assert stored == [turn.state]
    assert current_cut_calls.get() is None and current_discovery_time_left.get() is None
    assert turn.state[PENDING_ASK_STATE_KEY] is None


# --- a stated choice Search left out ----------------------------------------------

# dev Search's answer to G7 aid to Africa as "net ODA including imputed multilateral
# aid" in constant 2024 USD: the bilateral series, the stated provider:inclusive dropped
# (`provider_not_offered`, why `constant_prices`).
_CONSTANT_ENVELOPE: dict[str, Any] = json.loads(
    (FIXTURES / "g7_africa_constant_stated_drop.json").read_text()
)["envelope"]
_CONSTANT_BLOCK: dict[str, Any] = _CONSTANT_ENVELOPE["parts"][0]["spec"]
_G7_BLOCKS: dict[str, Any] = json.loads(
    (FIXTURES / "g7_inclusive_share_spec_blocks.json").read_text()
)
_INCLUSIVE_WORDS = "net ODA including imputed multilateral aid"
_G7_BRIEF = "G7 aid to Africa including imputed multilateral aid, constant 2024 USD"
_SERVED_LABEL = "bilateral aid only, in constant 2024 USD"
_CURRENT_LABEL = "bilateral aid plus imputed multilateral aid, in current USD"
_G7_AFRICA = "For net ODA including imputed multilateral aid from Group of Seven to Africa, "
_CONSTANT_2024 = {"currency": "USD", "prices": "constant", "base_year": 2024}


def _g7_read(step_id: str = "aid", recipient: str = "Africa", **fields: Any) -> dict[str, Any]:
    """G7 aid to `recipient` in words stating provider:inclusive, 1975 to 2024, in
    constant 2024 USD unless `fields` state another unit, pinning no dataset."""
    return {
        "id": step_id,
        "op": "read",
        "measure": _INCLUSIVE_WORDS,
        "who": [
            {"name": "Group of Seven", "role": "donor"},
            {"name": recipient, "role": "recipient"},
        ],
        "from": "1975",
        "to": "2024",
        "unit": _CONSTANT_2024,
        **fields,
    }


def _by_prices(part: Mapping[str, Any]) -> Mapping[str, Any]:
    """Search's answer by the unit a part asks for: the live constant-price answer, or,
    in current prices, the recorded answer applying the stated provider:inclusive."""
    if str(part.get("unit", "")).startswith("constant"):
        return _CONSTANT_BLOCK
    return _G7_BLOCKS["africa_inclusive_stated"]


def _two_drops(_: Mapping[str, Any]) -> Mapping[str, Any]:
    """Hand-built, as no recording holds two: the live constant-price answer with a
    second stated drop, grant equivalents, which the part does not publish."""
    block = copy.deepcopy(_CONSTANT_BLOCK)
    scope = block["resolved"]["scope_choices"]
    (provider,) = scope["dropped_entries"]
    entry = {**provider["entry"], "axis": "measure_basis"}
    entry["option_id"] = "measure_basis:grant_equivalent"
    scope["dropped_entries"].append(
        {"entry": entry, "code": "stated_choice_not_applied", "cause": "entry_on_axis"}
    )
    return block


def _bilateral_not_served(_: Mapping[str, Any]) -> Mapping[str, Any]:
    """Hand-built, as no recording holds one: the recorded DAC1 total, its stated drop
    one of provider:bilateral, which the part offers and Search reports `not_served`."""
    block = copy.deepcopy(_G7_BLOCKS["dac1"])
    (dropped,) = block["resolved"]["scope_choices"]["dropped_entries"]
    dropped["entry"]["option_id"] = "provider:bilateral"
    dropped["cause"] = "not_served"
    return block


def _dropped_in_constant_prices(block: Mapping[str, Any]) -> dict[str, Any]:
    """A recorded DAC2a bilateral part as Search answers it asked in constant prices in
    words stating provider:inclusive: inclusive unavailable, as the live answer holds
    it, and the live answer's stated entry dropped."""
    probe = copy.deepcopy(dict(block))
    scope = probe["resolved"]["scope_choices"]
    (provider,) = [choice for choice in scope["choices"] if choice["axis"] == "provider"]
    (live,) = [
        choice
        for choice in _CONSTANT_BLOCK["resolved"]["scope_choices"]["choices"]
        if choice["axis"] == "provider"
    ]
    provider["options"] = copy.deepcopy(live["options"])
    scope["dropped_entries"] = copy.deepcopy(
        _CONSTANT_BLOCK["resolved"]["scope_choices"]["dropped_entries"]
    )
    return probe


class _Searching(FixtureSurface):
    """data-mcp's and analysis-mcp's schemas, `search` answered with one definite part
    holding the block `answer` gives for the part posted; each part posted is kept in
    `searched`."""

    def __init__(self, schemas: Any, answer: Any) -> None:
        super().__init__(schemas=schemas)
        self.answer = answer
        self.searched: list[Mapping[str, Any]] = []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        if op != "search":
            return await super().call_tool(op=op, arguments=arguments)
        (part,) = arguments["parts"]
        self.searched.append(part)
        # The live answer's part, its entity references G7's and Africa's, answering
        # with the block `answer` gives.
        (live,) = copy.deepcopy(_CONSTANT_ENVELOPE["parts"])
        envelope = {**_CONSTANT_ENVELOPE, "parts": [{**live, "spec": dict(self.answer(part))}]}
        return ToolCallResult(is_error=False, meta={SEARCH_ENVELOPE_META_KEY: envelope})


async def _no_names(scope: Any) -> dict[str, Any]:
    """A resolve door that resolves no name."""
    del scope
    return {}


async def _drop_turn(
    answer: Any, *drafts: Mapping[str, Any], state: Mapping[str, Any] | None = None
) -> tuple[PlannerHarness, Any, _Searching, ScriptedGenai]:
    """A turn whose planner drafts each of `drafts` in turn, over a surface answering
    `search` with `answer`: the turn's harness, its adapter, the surface and the
    scripted model."""
    surface = _Searching(await validate.tool_schemas(), answer)
    translate = build_translate(
        surface=surface, resolve_entities=_no_names, anchor_read=entry.no_anchor_read
    )
    scripted = ScriptedGenai(
        [
            *(reply(plan_call(draft)) for draft in drafts),
            reply(text_part("done")),
            reply(text_part("done")),
        ]
    )
    harness = PlannerHarness({ORCHESTRATOR_BRIEF_KEY: _G7_BRIEF, **(state or {})})
    return (
        harness,
        served_planner(scripted, surface=surface, translate=translate),
        surface,
        scripted,
    )


def _picked(option_id: str) -> dict[str, Any]:
    return {"answers": {"q1": {"kind": "option", "spec_id": option_id}}}


@pytest.mark.parametrize(
    ("answer", "message", "labels"),
    [
        # dev Search's own answer: inclusive is not published in constant prices.
        pytest.param(
            _by_prices,
            f"{_G7_AFRICA}bilateral aid plus imputed multilateral aid is not published in "
            "constant prices. Which should this figure use?",
            [_SERVED_LABEL, _CURRENT_LABEL],
            id="constant-prices",
        ),
        # A measure-basis label states the prices, so no unit is added to it.
        pytest.param(
            _two_drops,
            f"{_G7_AFRICA}bilateral aid plus imputed multilateral aid is not published in "
            "constant prices. Grant equivalents, constant 2024 USD, donor prices is not "
            "published for the data found. Use bilateral aid only, net disbursements, "
            "constant 2024 USD, donor prices instead?",
            ["bilateral aid only, net disbursements, constant 2024 USD, donor prices"],
            id="two-drops",
        ),
        # A stated option the part offers: the served reading alone.
        pytest.param(
            _bilateral_not_served,
            f"{_G7_AFRICA}bilateral aid only was not applied to the data found. Use "
            "bilateral aid plus core contributions to multilateral agencies, in constant "
            "2024 USD instead?",
            [
                "bilateral aid plus core contributions to multilateral agencies, in constant 2024 USD"
            ],
            id="offered-not-served",
        ),
    ],
)
async def test_a_read_search_answered_without_its_stated_choice_asks_the_user_in_code(
    answer: Any, message: str, labels: list[str]
) -> None:
    """One `plan` draft of a read whose words state a choice Search left out ends the
    entry asked after one generation: the question, built in code, names every drop
    and offers the readings a code path reaches, which Studio shows with no free
    text."""
    harness, adapter, _, scripted = await _drop_turn(answer, {"steps": [_g7_read()]})

    asked = await harness.run(adapter, question=_G7_BRIEF, readings=[])

    assert asked is None and harness.pause is not None
    pending = load_pending_ask(await harness.state())
    assert pending is not None
    assert pending.args["message"] == message
    assert [option["label"] for option in pending.args["options"]] == labels
    question = _planner_question(pending.args)
    assert question.allow_free_text is False
    assert [option.label for option in question.options or ()] == labels
    assert len(scripted.requests) == 1


async def test_a_pick_of_the_served_reading_lands_the_unchanged_read_on_it() -> None:
    """The user picks the served reading and the planner drafts the read again with
    its words unchanged: the drop is accepted for the turn, and the plan compiles on
    the dataset Search answered."""
    draft = {"steps": [_g7_read()]}
    harness, adapter, surface, _ = await _drop_turn(_by_prices, draft, draft)
    await harness.run(adapter, question=_G7_BRIEF, readings=[])

    done = await harness.run(
        adapter, answer=_picked(SERVED_READING), question=_G7_BRIEF, readings=[]
    )

    assert done is not None and "plan" in done, done
    plan = Plan.model_validate(done["plan"])
    assert plan.workflow is not None
    assert [source.spec_id for source in plan.workflow.sources] == [_CONSTANT_BLOCK["spec_id"]]
    assert len(surface.searched) == 2
    state = await harness.state()
    assert accepted_drops(state) == {("provider", "provider:inclusive", "provider:bilateral")}


@pytest.mark.parametrize("unit", ["unchanged", "current"])
async def test_a_pick_of_current_prices_lands_only_a_read_in_current_prices(unit: str) -> None:
    """The user picks the stated option in current prices. A redraft that changes the
    unit compiles on Search's answer applying the stated option. One that keeps
    constant prices meets the same drop again, which is not asked twice: the entry
    closes on the refusal, naming both readings."""
    redraft = (
        _g7_read()
        if unit == "unchanged"
        else _g7_read(unit={"currency": "USD", "prices": "current"})
    )
    harness, adapter, _, _ = await _drop_turn(
        _by_prices, {"steps": [_g7_read()]}, {"steps": [redraft]}
    )
    await harness.run(adapter, question=_G7_BRIEF, readings=[])

    done = await harness.run(
        adapter, answer=_picked(CURRENT_PRICES_READING), question=_G7_BRIEF, readings=[]
    )

    assert done is not None and harness.pause is None
    state = await harness.state()
    assert accepted_drops(state) == frozenset()
    if unit == "current":
        plan = Plan.model_validate(done["plan"])
        assert plan.workflow is not None
        stated = _G7_BLOCKS["africa_inclusive_stated"]["spec_id"]
        assert [source.spec_id for source in plan.workflow.sources] == [stated]
        return
    refused = done["refused"]
    assert refused["code"] == ProblemCode.STATED_CHOICE_NOT_APPLIED.value
    assert _SERVED_LABEL in refused["text"] and _CURRENT_LABEL in refused["text"]


def _reading(block: Mapping[str, Any], words: str) -> dict[str, Any]:
    """The turn's search reading of `block` under `words`, as `search` stores it."""
    return SearchReading.from_part(
        {
            "variable": words,
            "status": "definite",
            "spec_id": block["spec_id"],
            "scope": PartScope.from_search(block["resolved"]["scope_choices"]).model_dump(
                mode="json"
            ),
            "asked_roles": ["donor", "recipient"],
            "window": {"start": 1975, "end": 2024, "source": "requested"},
        }
    ).model_dump(mode="json")


async def test_a_share_whose_searched_input_left_out_its_stated_choice_asks_the_same() -> None:
    """G7 aid to Africa, read from the turn's reading, as a share of G7 aid to
    developing countries, which pins no dataset. Search answers the denominator in the
    planner's words with the bilateral series, the stated provider:inclusive dropped:
    the entry asks as a read's drop does, offering the served reading alone, since the
    numerator pins a constant-price dataset. A pick of it admits the unchanged draft on
    the held search's dataset, which joins the conversation's readings."""
    developing = _dropped_in_constant_prices(_G7_BLOCKS["g7_bilateral"])
    readings = [_reading(_CONSTANT_BLOCK, _INCLUSIVE_WORDS)]
    draft = {
        "steps": [
            {
                "id": "africa",
                "op": "read",
                "spec": _CONSTANT_BLOCK["spec_id"],
                "from": "1975",
                "to": "2024",
            },
            _g7_read("developing", "developing countries"),
            {"id": "share", "op": "share_of", "of": "africa", "per": "developing", "how": "share"},
        ]
    }
    harness, adapter, _, _ = await _drop_turn(
        lambda _: developing,
        draft,
        draft,
        state={
            ORCHESTRATOR_SEARCHES_KEY: readings,
            ORCHESTRATOR_SPECS_KEY: {_CONSTANT_BLOCK["spec_id"]: _CONSTANT_BLOCK},
        },
    )

    asked = await harness.run(adapter, question=_G7_BRIEF, readings=readings)

    assert asked is None and harness.pause is not None
    # The numerator pins a constant-price dataset, so the denominator in current
    # prices is no reading the planner can follow: the served reading alone.
    assert harness.pause.payload["message"] == (
        "For net ODA including imputed multilateral aid from Group of Seven to developing "
        "countries, bilateral aid plus imputed multilateral aid is not published in constant "
        f"prices. Use {_SERVED_LABEL} instead?"
    )
    assert [option["label"] for option in harness.pause.payload["options"]] == [_SERVED_LABEL]
    # The held search counts another option than its words state: no reading.
    stored = [reading["spec_id"] for reading in harness.live_state()[ORCHESTRATOR_SEARCHES_KEY]]
    assert stored == [_CONSTANT_BLOCK["spec_id"]]
    done = await harness.run(
        adapter, answer=_picked(SERVED_READING), question=_G7_BRIEF, readings=readings
    )
    assert done is not None
    state = await harness.state()
    plan = load_plan(state)
    assert plan is not None
    (pinned,) = [r for r in plan.evidence_requirements if r.id == "developing"]
    assert getattr(pinned, "source_spec_id", None) == developing["spec_id"], done
    # The accepted search is a reading of the conversation like any definite one.
    stored = [reading["spec_id"] for reading in harness.live_state()[ORCHESTRATOR_SEARCHES_KEY]]
    assert stored == [_CONSTANT_BLOCK["spec_id"], developing["spec_id"]]
