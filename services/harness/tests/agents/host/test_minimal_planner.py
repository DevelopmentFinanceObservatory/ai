"""Each test replays a recorded task of the planner-entry eval, with the model scripted. No network."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.upstream.resolution import ResolvedEntity
from evals.planner_entry import entry, validate
from google.genai import types
from harness.agents.host import adapter as planner_adapter
from harness.agents.host import answers as answers_
from harness.agents.host import switch_outcome
from harness.agents.host.adapter import PlannerAdapter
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
from harness.agents.planner.entry_ends import PlannerAdapterError, closing_refusal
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
from harness.agents.planner.submit.pins import statement
from harness.agents.planner.tools import PENDING_ASK_STATE_KEY, load_pending_ask
from harness.agents.planner.translate.tool import build_translate
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card.display import card_questions, decision_option_id, switchable_decision
from harness.cards.plan_card.sentence_tables import (
    StopCode,
    referral_reason,
    refusal_reason,
    refusal_sentence,
)
from harness.cards.records.text import SearchReading, WindowReading
from harness.db.version_1 import scope_names
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.context import (
    ModelCall,
    current_model_usage,
    current_user_message,
)
from harness.pipeline.surface.tool_surface import FixtureSurface, ToolCallResult
from harness.pipeline.translation.discovery import resolution
from harness.pipeline.translation.discovery.deadline import current_cut_calls
from harness.pipeline.translation.mechanical import COMPILE_FAILURES_STATE_KEY
from harness.pipeline.translation.stated_drop import (
    CURRENT_PRICES_READING,
    SERVED_READING,
    accepted_drops,
)
from harness.plan.model.decisions import DecisionFixes, PlanStatus, ResolvedBy
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import DecisionPick, Plan
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.search.answer import entry_block
from harness.plan.state.held_plan import decision_pick as held_pick
from harness.plan.state.held_plan import load_plan, save_plan
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    AMENDMENT_ENTRY_SLOT,
    ASKS_SLOT,
    OPTIONAL_DECLINES_SLOT,
    PIN_SOURCES_STATE_KEY,
    PLAN_ROUNDS_SLOT,
    PLANNED_SPECS_SLOT,
    UNSUPPORTED_SLOT,
    current_discovery_time_left,
    record_unsupported,
    windowed_origins,
)
from harness.studio.translate.questions import planner_question
from harness.studio.translate.recording import RecordingExecutor
from harness.studio.translate.translator import Translator
from harness.turn import transcript
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.events import NodeDone
from harness.turn.node import Next, Pause
from harness.turn.slots.keys import (
    NEW_QUESTION_KEY,
    ORCHESTRATOR_BRIEF_KEY,
    ORCHESTRATOR_DEFINITIONS_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from testkit.harness.scripted_genai import ScriptedGenai, reply, text_part
from testkit.harness.translating import translated
from testkit.harness.turn_driver import unconnected_store

from ...support.agents.minimal_planner import (
    _ASK,
    FRANCE,
    FRANCE_SECTOR_SHARES,
    UNKNOWN_READ,
    ZAMBIA,
    ZAMBIA_DEBT,
    _drafted_malawi,
    _pick_input,
    _priced,
    _text_answer,
    _Turn,
)
from ...support.agents.planner_entry import (
    MALAWI,
    MALAWI_PROGRAM,
    MALAWI_SPEC,
    base_program,
)
from ...support.agents.planner_host import PlannerHarness, plan_call, served_planner
from ...support.agents.route5_wholes import (
    RELEASE,
    definition_of,
    edited_definition,
    minted_id,
    route5_wholes,
)
from ...support.agents.stated_drop_answers import stated_drop_answer, stated_drop_part

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"

MALAWI_TOP_FIVE = {
    "steps": [
        MALAWI_PROGRAM["steps"][0],
        {**MALAWI_PROGRAM["steps"][1], "n": 5},
    ]
}
AMENDED = "amend-plan-comparison-uganda-health-education-aid"
NEW_QUESTION = "amend-new-question-after-a-change-malawi"


async def test_a_first_draft_lands_a_new_plan_card_from_the_minimal_planner() -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "ok"
    plan = Plan.model_validate({k: v for k, v in done.output.items() if k in Plan.model_fields})
    assert plan.status is PlanStatus.PENDING_APPROVAL
    assert done.output["new_plan"] is True and done.output["summary"]
    assert Plan.model_validate_json(turn.state["plan"]) == plan
    (request,) = turn.model.requests
    assert request.config.system_instruction == INSTRUCTION


async def test_the_brief_lists_each_skill_with_the_description_its_search_stated() -> None:
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    stated = {
        skill_id: " ".join(str(description).split())
        for search in turn.recording["searches"]
        for skill_id, description in (search.get("skill_descriptions") or {}).items()
    }
    assert stated, "the task's searches name a skill"

    await turn.run()

    assert turn.state[ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY] == stated
    (skill_id, description) = next(iter(stated.items()))
    assert f"\n- {skill_id}: {description[:120]}" in turn.brief()


def _answer_codes(request: Any) -> list[str]:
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
    """The cut is the brief's alone, so a pin of the oldest reading lands though it is held back."""
    turn = await _Turn.open(MALAWI)
    (this,) = turn.state[ORCHESTRATOR_SEARCHES_KEY]
    count = 25 if entry == "first-draft" else MAX_READINGS - 2
    # The plan's reading is the oldest earlier one. The others name no spec the plan reads.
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
        turn.state[ORCHESTRATOR_SEARCHES_KEY].append({**this, "spec_id": "spec_" + "b" * 32})
        done = await turn.resume({}, _text_answer("Since 2015."))

    cut = len(earlier) + len(turn.state[ORCHESTRATOR_SEARCHES_KEY]) - MAX_READINGS
    brief = turn.brief(-1)
    assert f"\n{cut} older readings, held back\n" in brief
    assert [e["spec_id"] in brief for e in earlier] == [n >= cut for n in range(len(earlier))]
    assert MALAWI_SPEC in turn.state[PIN_SOURCES_STATE_KEY]
    assert isinstance(done, Next) and done.label == "ok"


_OTHER_SPEC, _NAMED_SPEC = "spec_" + "0" * 32, "spec_" + "1" * 32


@pytest.mark.parametrize(
    ("last", "label", "kept"),
    [
        ("unparsed", "refused", (_NAMED_SPEC,)),
        ("refused", "refused", (_NAMED_SPEC, _OTHER_SPEC, MALAWI_SPEC)),
        ("sound-part", "ok", (MALAWI_SPEC,)),
        ("compiled", "ok", (MALAWI_SPEC,)),
    ],
)
async def test_an_entry_keeps_the_series_it_plans_with(
    last: str, label: str, kept: tuple[str, ...]
) -> None:
    """The series are those the orchestrator's brief names and every refused program read, or what a
    program or the sound part of one that compiles read.
    """
    turn = await _Turn.open(MALAWI)
    turn.state[ORCHESTRATOR_BRIEF_KEY] += f" The user chose this source ({_NAMED_SPEC})."
    unparsed: dict[str, Any] = {"steps": [{"id": "other", "op": "no_such_op"}]}
    refused = {"steps": [{"id": "other", "op": "read", "spec": _OTHER_SPEC}]}
    second = {"steps": [*refused["steps"], *MALAWI_PROGRAM["steps"]]}
    unsound = {"steps": [*second["steps"][:-1], {**second["steps"][-1], "of": "no_such_step"}]}
    programs = {
        "unparsed": [unparsed] * 3,
        "refused": [refused, unsound, refused],
        "sound-part": [refused, second, refused],
        "compiled": [refused, second, MALAWI_PROGRAM],
    }
    await turn.script([[("plan", program)] for program in programs[last]])

    done = await turn.run()

    assert isinstance(done, Next) and done.label == label
    assert PLANNED_SPECS_SLOT.read(turn.state) == kept


async def test_a_spec_the_orchestrators_brief_names_keeps_its_reading_past_the_cut() -> None:
    """The model has to read what the spec the user chose contains, however old its reading."""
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
        pytest.param("redraft", False),
        pytest.param("picked-earlier", True),
        pytest.param("resume-picked", True),
        ("resume-typed", False),
    ],
)
async def test_a_candidate_live_state_references_keeps_its_reading_past_the_cut(
    entry: str, lands: bool
) -> None:
    """As a pin of the plan being changed, as the user's pick, or as an option of the ask the entry
    waits on.
    """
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
        readings(MAX_READINGS - 2, this_turn=1)
        paused = await turn.run()
        assert isinstance(paused, Pause)
        assert MALAWI_SPEC in turn.brief()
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
    """Studio's pause has room for one question."""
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
    """`fixtures/old_planner_state/paused_on_ask.json` is the turn as the earlier planner's store
    kept it.
    """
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
    await turn.script([[("plan", await base_program(AMENDED))]])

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
    program = await base_program(AMENDED)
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
        assert "asks_planned" not in done.output
    else:
        assert done.label == "refused"
        assert done.output["code"] == StopCode.PLAN_NOT_READY
        [said] = done.output["asks_planned"]
        assert (said["could_be_planned"], said["code"]) == (False, "unknown_spec")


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


# The real-data plans whose lowering writes a decision the card can switch.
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
    task, program, slot, chosen, _, _ = _PICK_FIXTURES[fixture]
    turn = await _Turn.open(task)
    await turn.script([[("plan", program)]] * 4)
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    switched = await turn.run(
        _pick_input(turn, Plan.model_validate_json(turn.state["plan"]), slot, chosen)
    )
    assert isinstance(switched, Next) and switched.label == "ok"
    assert len(turn.model.requests) == 1
    return turn, Plan.model_validate_json(turn.state["plan"])


def _lowered(turn: _Turn, draft: Draft) -> Any:
    return lower(draft, Readings.from_state(turn.state))


def _decision(lowered: Any, slot: str) -> tuple[str, str] | None:
    found = [d for d in lowered.decisions if d["slot"] == slot]
    return (str(found[0]["chosen"]), found[0]["resolved_by"]) if found else None


def _with(program: Draft, step_id: str, **update: Any) -> Draft:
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
    """Only the user's words, on an amendment, change or drop it."""
    _, _, slot, chosen, step_id, pick = _PICK_FIXTURES[fixture]
    turn, plan = await _switched(fixture)
    program = load_program(turn.state, plan)
    assert program is not None
    (held,) = [step for step in program.steps if step.id == step_id]
    words = kind == "amendment"

    def carried(draft: Draft, warned: set[str] | None = None) -> tuple[Draft, list[Any], list[str]]:
        return carried_picks(draft, program, kind=kind, warned=set() if warned is None else warned)

    if case == "round-trip":
        assert held.picked == pick
        assert _decision(_lowered(turn, program), slot) == (chosen, "user")
    elif case == "echo-dropped":
        drafted, problems, restored = carried(_with(program, step_id, picked=None))
        assert (problems, restored) == ([], [step_id])
        assert _decision(_lowered(turn, drafted), slot) == (chosen, "user")
    elif case == "count-restated":
        drafted, problems, restored = carried(_with(program, step_id, n=5, picked=None))
        assert (problems, restored) == ([], [step_id])
        assert _decision(_lowered(turn, drafted), slot) == (chosen, "user")
    elif case in ("words", "stated-other"):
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
            assert [s.picked for s in drafted.steps if s.id == step_id] == [None]
            assert _decision(lowered, slot) is None
            (rank,) = [r for r in lowered.evidence_requirements if r["id"] == step_id]
            assert rank["limit"] == 20
        else:
            assert _decision(lowered, slot) == (other["picked"].years, "user")
    elif case == "invented":
        target = next((s.id for s in program.steps if s.id != step_id), step_id)
        invented = Picked(years="sum") if target != step_id else Picked(n=3)
        _, problems, _ = carried(_with(program, target, picked=invented))
        assert [(p.step, p.code) for p in problems] == [(target, "picked_not_held")]
    elif case == "renamed":
        renamed = _renamed(program, step_id, "renamed")
        _, problems, _ = carried(renamed)
        assert [(p.step, p.code) for p in problems] == [(step_id, "picked_step_dropped")]
        assert chosen in problems[0].say
        drafted, problems, _ = carried(renamed, {step_id})
        if not words:
            assert [(p.step, p.code) for p in problems] == [(step_id, "picked_step_dropped")]
            return
        assert problems == []
        lowered = _lowered(turn, drafted)
        assert [d["resolved_by"] for d in lowered.decisions if d.get("fixes")] == [
            "planner_default"
        ]
    elif case == "wrong-op":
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
        second = held.model_copy(update={"id": "earlier", "picked": None, "to": "2015"})
        drafted, problems, _ = carried(
            program.model_copy(update={"steps": (*program.steps, second)})
        )
        assert problems == []
        lowered = _lowered(turn, drafted)
        assert _decision(lowered, slot) == (chosen, "user")
        assert _decision(lowered, "earlier_n") == (str(DEFAULT_TOP_N), "planner_default")


_MALAWI_RENAMED = {
    "steps": [MALAWI_PROGRAM["steps"][0], {**MALAWI_PROGRAM["steps"][1], "id": "leaders"}]
}
# The added rankings' problems fill the answer's `MAX_PROBLEMS`.
_MALAWI_CROWDED = {
    "steps": [
        *_MALAWI_RENAMED["steps"],
        *(
            {**MALAWI_PROGRAM["steps"][1], "id": f"extra_{index}", "picked": {"n": 3}}
            for index in range(carried_.MAX_PROBLEMS)
        ),
    ]
}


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
    """Once the model has read the pick named, a draft leaving it out is the change removing it. An
    answer that never reached the model does not count.
    """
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
    turn = await _Turn.open(FRANCE)
    await turn.script([[("plan", FRANCE_SECTOR_SHARES)]] * 2)
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    dumped = Plan.model_validate_json(turn.state["plan"]).model_dump(mode="json")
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
    """A change typed on the card is the user speaking, so the pick is named once and the second
    draft leaving it out is admitted.
    """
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
    """A redraft from the card's words would lose the picks. A pick is any decision the user
    resolved that admission does not write, such as `{step}_combine`.
    """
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
        turn.state[answers_.PAUSED_KEEP_STATE_KEY] = {
            "asked_call_id": asked.call_id,
            "asked": [[MALAWI_SPEC, "published"]],
            "proposal": None,
        }
    requests = len(turn.model.requests)
    steps = copy.deepcopy(turn.state.get(SESSION_STEPS_KEY))
    keep = copy.deepcopy(turn.state.get(answers_.PAUSED_KEEP_STATE_KEY))
    answers: list[dict[str, Any]] = []
    call = PlannerAdapter.__call__

    async def answering(self: Any, **kwargs: Any) -> dict[str, Any]:
        answers.append(answer := await call(self, **kwargs))
        return answer

    monkeypatch.setattr(PlannerAdapter, "__call__", answering)
    drop_program(turn.state)
    monkeypatch.setattr(switch_outcome, "program", lambda prior, state: None)
    if entry == "resume":
        done = await turn.resume(opened, _text_answer("Keep them."))
    else:
        done = await turn.run(opened)

    assert isinstance(done, Next) and done.label == "pending_refusal"
    assert done.output["refusal_note"]
    assert done.output["version"] == plan.version
    assert len(turn.model.requests) == requests
    (answer,) = answers
    assert answer == PlannerAdapter._refused(
        {"code": ProblemCode.USER_PICK_NOT_HELD.value, "detail": {}}
    )
    assert turn.state.get(SESSION_STEPS_KEY) == steps
    assert turn.state.get(answers_.PAUSED_KEEP_STATE_KEY) == keep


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
    """A resumed run notes the switch only where the latest one picked otherwise."""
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
    turn = await _Turn.open(MALAWI)
    ask = {"questions": [{"question": "Which years should the ranking cover?"}]}
    await turn.script([[("plan", MALAWI_PROGRAM)], [("ask_user", ask)], [("plan", MALAWI_PROGRAM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    plan = Plan.model_validate_json(turn.state["plan"])
    opened = {"plan": plan.model_dump(mode="json"), "answer": {"amendment": "Use 2023."}}
    paused = await turn.run(opened)
    assert isinstance(paused, Pause)

    await turn.resume(opened, _text_answer("The last five years."))

    amendments = [
        step
        for step in session_steps(turn.state)
        if step.kind == "answer" and "amendment" in (step.body.get("result") or {})
    ]
    assert len(amendments) == 1


async def test_a_per_axis_switch_of_a_pooled_share_is_refused_under_its_row() -> None:
    """Each sector's share divides by a by-sector total of the same read, so each figure divides by
    itself (`DEGENERATE_SIDES`).
    """
    turn = await _Turn.open(FRANCE)
    await turn.script([[("plan", FRANCE_SECTOR_SHARES)]])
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


async def test_a_pick_the_server_cannot_apply_is_refused_under_its_row() -> None:
    """The option's words do not state the ranking's direction."""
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


_LEGACY_PLANS = {
    plan["id"]: plan["plan"]
    for plan in json.loads(
        (
            Path(__file__).resolve().parents[2] / "fixtures" / "plan" / "legacy_compiled_plans.json"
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
    """A growth's kind of change is not a field a draft states on a step, so its pick is refused."""
    plan = Plan.model_validate(scope_names(_LEGACY_PLANS[plan_id]))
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
    """The revision leaves none of its writes for the redraft."""
    turn, drafted = await _drafted_malawi(MALAWI_TOP_FIVE)
    assert turn.adapter is not None
    plan = _priced(drafted) if priced else drafted
    turn.state["plan"] = plan.model_dump_json()
    refusal = {"code": "user_decision_contradicted", "text": "No.", "final": final, "stage": stage}

    async def refused(*, ctx: Any, **_: Any) -> dict[str, Any]:
        state = ctx.state
        state["plan"] = None
        if recorded:
            save_plan(state, plan.model_copy(update={"version": plan.version + 1}))
        PLAN_ROUNDS_SLOT.write(state, 4)
        state[COMPILE_FAILURES_STATE_KEY] = ["revised"]
        record_unsupported(state, UnsupportedOperation.NO_OPERATION_COVERS)
        state[ORCHESTRATOR_SEARCHES_KEY] = [*state[ORCHESTRATOR_SEARCHES_KEY], {"revised": 1}]
        return {"refused": refusal}

    seen: list[Any] = []

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        seen.append(
            (
                state["plan"] is not None,
                PLAN_ROUNDS_SLOT.read(state),
                state[COMPILE_FAILURES_STATE_KEY],
                UNSUPPORTED_SLOT.read(state),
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


async def test_a_pick_of_a_parts_prices_is_set_on_the_unit_and_held_into_the_planners_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pin serves other prices, so the planner drafts the unit and admission writes the user's
    prices.
    """
    turn, drafted = await _drafted_malawi()
    assert turn.adapter is not None
    plan = _priced(drafted)
    slot = f"user_prices_{MALAWI_SPEC}"
    pick = DecisionPick.on_card(
        statement(
            plan,
            to_origin=windowed_origins(turn.state),
            alignments=ALIGNMENTS_SLOT.read(turn.state),
        ),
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
    """The switch is noted as its entry opens, so a repair later in the turn reads the user's
    prices.
    """
    turn, drafted = await _drafted_malawi()
    plan = _priced(drafted, "constant")
    turn.state["plan"] = plan.model_dump_json()
    slot = f"user_prices_{MALAWI_SPEC}"
    node_input = _pick_input(turn, plan, slot, CURRENT_PRICES)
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
    """The stage is what lets the planner draft the pick."""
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
    refused = events[4]
    assert [answer.name for answer in refused.answers] == ["plan", "plan"]
    translator = Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=RecordingExecutor(_no_executor, store=unconnected_store()),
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
    """The answer opens no rework line: a `plan` call after an ask runs nothing, and a refused draft
    on the last generation ends the run.
    """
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
    translator = Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=RecordingExecutor(_no_executor, store=unconnected_store()),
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
    turn = await _Turn.open(MALAWI)
    ask = {"questions": [{"question": "Keep the datasets as published?"}]}
    await turn.script([[("ask_user", ask)], [("plan", MALAWI_PROGRAM)]])
    paused = await turn.run()
    assert isinstance(paused, Pause)
    asked = load_pending_ask(turn.state)
    assert asked is not None
    turn.state[answers_.PAUSED_KEEP_STATE_KEY] = {
        "asked_call_id": asked.call_id,
        "asked": [[MALAWI_SPEC, "published"]],
        "proposal": None,
    }

    done = await turn.resume({}, _text_answer("Keep them."))

    assert isinstance(done, Next) and done.label == "ok"
    assert turn.state[answers_.PAUSED_KEEP_STATE_KEY] is None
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
    """Gemini ended the first attempt on a malformed function call."""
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
    """An unsigned summary is left out of the event and the next request, and still reaches the
    call's span.
    """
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
    translator = Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=RecordingExecutor(_no_executor, store=unconnected_store()),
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


@pytest.mark.parametrize("raises", [pytest.param(False), True], ids=["ends", "raises"])
async def test_an_entry_stores_searched_pins_and_closes_its_cut_calls_however_it_ends(
    monkeypatch: pytest.MonkeyPatch, raises: bool
) -> None:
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
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    planner = planner_adapter.run_minimal_planner

    async def drafting(*args: Any, **kwargs: Any) -> MinimalRun:
        run = await planner(*args, **kwargs)
        assert run.ending == "compiled" and run.plan is not None
        run.plan = run.plan.model_copy(update={"status": PlanStatus.DRAFT})
        return run

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)

    with pytest.raises(PlannerAdapterError):
        await turn.run()


@pytest.mark.parametrize(
    "covered",
    [pytest.param(True), False],
    ids=["checkpointed", "uncovered"],
)
async def test_a_stream_resumed_over_output_no_token_covers_fails_as_a_dropped_stream(
    covered: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """google-genai resumes from its last continuation token, so output after it would repeat."""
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


@pytest.mark.parametrize("first", [True, pytest.param(False)], ids=["first-draft", "repair"])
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

    declines = OPTIONAL_DECLINES_SLOT.read(turn.state)

    assert (UnsupportedOperation.NO_OPERATION_COVERS in declines) is first


async def test_a_program_declining_every_ask_ends_the_entry_on_a_final_refusal() -> None:
    """Admission's `nothing_to_plan` is final."""
    turn = await _Turn.open(MALAWI)
    declined = {"steps": [], "declined": [{"ask": 0, "why": "no_operation_covers"}]}
    await turn.script([[("plan", declined)]] * minimal_agent.MAX_PLAN_CALLS)

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "refused"
    assert (done.output["code"], done.output["final"]) == (ProblemCode.NOTHING_TO_PLAN, True)
    assert ASKS_SLOT.read(turn.state)[0] in done.output["text"]
    assert len(turn.model.requests) == 1
    assert turn.state.get("plan") is None


async def test_a_translation_failing_the_same_way_twice_ends_the_entry() -> None:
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
        "asks_planned": [
            {
                "number": 0,
                "could_be_planned": False,
                "code": "requirement_needs_repair",
                "reason": referral_reason("requirement_needs_repair", "period_unreadable"),
                "for_next_brief": "top_donors cannot be computed: the period cannot be read.",
            }
        ],
    }
    assert len(referrals) == 2


async def test_a_picks_refused_redraft_says_why_under_the_switched_row_in_the_plans_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pick's change is the server's sentence, so the entry is no amendment of the user's words."""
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
        amending.append(AMENDMENT_ENTRY_SLOT.read(state))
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


@pytest.mark.parametrize("opening", ["first-draft", pytest.param("repair")])
async def test_an_entry_opens_and_closes_around_its_run(
    monkeypatch: pytest.MonkeyPatch, opening: str
) -> None:
    """Observed at the run's first model request and once the entry ends."""
    turn = await _Turn.open(MALAWI)
    node_input: dict[str, Any] = {}
    if opening == "repair":
        await turn.script([[("plan", MALAWI_PROGRAM)]])
        drafted = await turn.run()
        assert isinstance(drafted, Next) and drafted.label == "ok"
        prior = Plan.model_validate_json(turn.state["plan"])
        refusal = {"code": "cross_frame_unit_unbound", "step_id": "top_donors"}
        node_input = {"plan": prior.model_dump(mode="json"), "refusal": refusal}
        save_plan(turn.state, prior.model_copy(update={"version": prior.version + 5}))
    turn.state[COMPILE_FAILURES_STATE_KEY] = ["earlier"]
    PLAN_ROUNDS_SLOT.write(turn.state, 3)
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
                    "rounds": PLAN_ROUNDS_SLOT.read(state),
                    "amendment": AMENDMENT_ENTRY_SLOT.read(state),
                    "pick": held_pick(state),
                    "compile_failures": state[COMPILE_FAILURES_STATE_KEY],
                    "declinable": UnsupportedOperation.NO_OPERATION_COVERS
                    in OPTIONAL_DECLINES_SLOT.read(state),
                    "earned": UNSUPPORTED_SLOT.read(state),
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
        "plan": None if first else prior.version,
    }
    assert isinstance(done, Next)
    assert done.label == ("refused" if first else "pending_refusal")
    if first:
        assert done.output["code"] == StopCode.PLAN_NOT_READY
    assert stored == [turn.state]
    assert current_cut_calls.get() is None and current_discovery_time_left.get() is None
    assert turn.state[PENDING_ASK_STATE_KEY] is None


# Dev Search's answer to G7 aid to Africa in constant 2024 USD: the bilateral series, the stated
# `flow_scope:inclusive` dropped (`provider_not_offered`, why `constant_prices`).
_CONSTANT_ENVELOPE: dict[str, Any] = json.loads(
    (FIXTURES / "agents" / "g7_africa_constant_stated_drop.json").read_text()
)["envelope"]
_CONSTANT_BLOCK: dict[str, Any] = _CONSTANT_ENVELOPE["parts"][0]["spec"]
_G7_BLOCKS: dict[str, Any] = json.loads(
    (FIXTURES / "agents" / "g7_inclusive_share_spec_blocks.json").read_text()
)
_INCLUSIVE_WORDS = "net ODA including imputed multilateral aid"
_G7_BRIEF = "G7 aid to Africa including imputed multilateral aid, constant 2024 USD"
_SERVED_LABEL = "bilateral aid only, in constant 2024 USD"
_CURRENT_LABEL = "bilateral aid plus imputed multilateral aid, in current USD"
_G7_AFRICA = "For net ODA including imputed multilateral aid from Group of Seven to Africa, "
_CONSTANT_2024 = {"currency": "USD", "prices": "constant", "base_year": 2024}


def _g7_read(step_id: str = "aid", recipient: str = "Africa", **fields: Any) -> dict[str, Any]:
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
    """Current prices apply the stated `flow_scope:inclusive`."""
    if str(part.get("unit", "")).startswith("constant"):
        return _CONSTANT_BLOCK
    return _G7_BLOCKS["africa_inclusive_stated"]


def _two_drops(_: Mapping[str, Any]) -> Mapping[str, Any]:
    """Hand-built, as no recording has two. The part does not publish grant equivalents."""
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
    """Hand-built, as no recording has one."""
    block = copy.deepcopy(_G7_BLOCKS["dac1"])
    (dropped,) = block["resolved"]["scope_choices"]["dropped_entries"]
    dropped["entry"]["option_id"] = "flow_scope:bilateral"
    dropped["cause"] = "not_served"
    return block


def _dropped_in_constant_prices(block: Mapping[str, Any]) -> dict[str, Any]:
    """As Search answers the part asked in constant prices in words stating `flow_scope:inclusive`."""
    probe = copy.deepcopy(dict(block))
    probe["definition"]["identity"].setdefault("facets", {})["unit"] = copy.deepcopy(
        _CONSTANT_BLOCK["definition"]["identity"]["facets"]["unit"]
    )
    scope = probe["resolved"]["scope_choices"]
    (provider,) = [choice for choice in scope["choices"] if choice["axis"] == "flow_scope"]
    (live,) = [
        choice
        for choice in _CONSTANT_BLOCK["resolved"]["scope_choices"]["choices"]
        if choice["axis"] == "flow_scope"
    ]
    provider["options"] = copy.deepcopy(live["options"])
    scope["dropped_entries"] = copy.deepcopy(
        _CONSTANT_BLOCK["resolved"]["scope_choices"]["dropped_entries"]
    )
    return probe


class _Searching(FixtureSurface):
    """Each stated entry the answer dropped is a departure. Route 5 stores one dataset per
    definition, so an edit that changes nothing answers with the same dataset.
    """

    def __init__(self, schemas: Any, answer: Any) -> None:
        super().__init__(schemas=schemas)
        self.answer = answer
        self.searched: list[Mapping[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}
        self._blocks: dict[str, Mapping[str, Any]] = {}

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        if op == "resolve_definition" and arguments.get("spec_id") in self._blocks:
            return self._windowed(arguments)
        if op != "search":
            return await super().call_tool(op=op, arguments=arguments)
        (part,) = arguments["parts"]
        self.searched.append(part)
        block = self.answer(part)
        identity = block["definition"]["identity"]
        unit = ((identity.get("facets") or {}).get("unit") or {}).get("request")
        self.definitions[block["spec_id"]] = definition_of(block) | (
            {"unit": dict(unit)} if unit else {}
        )
        self._blocks[block["spec_id"]] = block
        return ToolCallResult(
            is_error=False, meta={SEARCH_ANSWER_META_KEY: stated_drop_answer(block)}
        )

    def _windowed(self, arguments: Mapping[str, Any]) -> ToolCallResult:
        base = str(arguments["spec_id"])
        assert set(arguments) <= {"spec_id", "set"}, arguments
        assert set(arguments.get("set") or {}) <= {"window", "unit"}, arguments
        definition = edited_definition(self.definitions[base], arguments.get("set") or {})
        dataset = base if definition == self.definitions[base] else minted_id(definition)
        self.definitions[dataset] = definition
        part = {**stated_drop_part({**self._blocks[base], "spec_id": dataset}), "departures": []}
        answer = {"status": "definite", "release": RELEASE, "parts": [part]}
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: answer})


_G7_NAMES = {
    "Group of Seven": ResolvedEntity(
        dcid="GroupOfSeven", name="Group of Seven", entity_type="Grouping"
    ),
    "Africa": ResolvedEntity(dcid="DACAfrica", name="Africa (DAC)", entity_type="DACGroup"),
    "developing countries": ResolvedEntity(
        dcid="DACDevelopingCountries", name="developing countries (DAC)", entity_type="DACGroup"
    ),
}


async def _g7_names(scope: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        role: {name: _G7_NAMES[name.strip()] for name in names} for role, names in scope.items()
    }


async def _drop_turn(
    answer: Any,
    *drafts: Mapping[str, Any],
    state: Mapping[str, Any] | None = None,
    message: str = _G7_BRIEF,
) -> tuple[PlannerHarness, Any, _Searching, ScriptedGenai]:
    surface = _Searching(await validate.tool_schemas(), answer)
    translate = build_translate(
        surface=surface, resolve_entities=_g7_names, anchor_read=entry.no_anchor_read
    )
    scripted = ScriptedGenai(
        [
            *(reply(plan_call(draft)) for draft in drafts),
            reply(text_part("done")),
            reply(text_part("done")),
        ]
    )
    harness = PlannerHarness({ORCHESTRATOR_BRIEF_KEY: _G7_BRIEF, **(state or {})})
    planner = served_planner(scripted, surface=surface, translate=translate)

    async def adapter(*, ctx: Any, **kwargs: Any) -> Any:
        words = current_user_message.set(message)
        try:
            async with route5_wholes(surface, ctx.state):
                return await planner(ctx=ctx, **kwargs)
        finally:
            current_user_message.reset(words)

    return harness, adapter, surface, scripted


def _picked(option_id: str) -> dict[str, Any]:
    return {"answers": {"q1": {"kind": "option", "spec_id": option_id}}}


@pytest.mark.parametrize(
    ("answer", "message", "labels"),
    [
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
    """The question is built in code and offers only the readings a code path reaches, so Studio
    shows it with no free text.
    """
    harness, adapter, _, scripted = await _drop_turn(answer, {"steps": [_g7_read()]})

    asked = await harness.run(adapter, question=_G7_BRIEF, readings=[])

    assert asked is None and harness.pause is not None
    pending = load_pending_ask(await harness.state())
    assert pending is not None
    assert pending.args["message"] == message
    assert [option["label"] for option in pending.args["options"]] == labels
    question = planner_question(pending.args)
    assert question.allow_free_text is False
    assert [option.label for option in question.options or ()] == labels
    assert len(scripted.requests) == 1


async def test_prices_only_the_planner_chose_still_offer_the_stated_choice_in_current_ones() -> (
    None
):
    harness, adapter, _, _ = await _drop_turn(
        _by_prices,
        {"steps": [_g7_read()]},
        message="G7 aid to Africa including imputed multilateral aid",
    )

    await harness.run(adapter, question=_G7_BRIEF, readings=[])

    assert harness.pause is not None
    labels = [option["label"] for option in harness.pause.payload["options"]]
    assert labels == ["bilateral aid only", _CURRENT_LABEL]


async def test_a_pick_of_the_served_reading_lands_the_unchanged_read_on_it() -> None:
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
    assert accepted_drops(state) == {("flow_scope", "flow_scope:inclusive", "flow_scope:bilateral")}


@pytest.mark.parametrize("unit", ["unchanged", "current"])
async def test_a_pick_of_current_prices_lands_only_a_read_in_current_prices(unit: str) -> None:
    """The same drop is not asked twice."""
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
    return SearchReading(
        text=words,
        status="definite",
        spec_id=block["spec_id"],
        window=WindowReading(start=1975, end=2024, source="requested"),
    ).model_dump(mode="json")


def _searched(block: Mapping[str, Any]) -> dict[str, Any]:
    part = stated_drop_part(block)
    unit = block["definition"]["identity"]["facets"]["unit"]["request"]
    return {
        ORCHESTRATOR_SPECS_KEY: {block["spec_id"]: entry_block(part)},
        ORCHESTRATOR_DEFINITIONS_KEY: {block["spec_id"]: definition_of(block) | {"unit": unit}},
    }


async def test_a_share_whose_searched_input_left_out_its_stated_choice_asks_the_same() -> None:
    """The denominator pins no dataset and the numerator a constant-price one, so the ask offers the
    served reading alone.
    """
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
        state={ORCHESTRATOR_SEARCHES_KEY: readings, **_searched(_CONSTANT_BLOCK)},
    )

    asked = await harness.run(adapter, question=_G7_BRIEF, readings=readings)

    assert asked is None and harness.pause is not None
    assert harness.pause.payload["message"] == (
        "For net ODA including imputed multilateral aid from Group of Seven to developing "
        "countries, bilateral aid plus imputed multilateral aid is not published in constant "
        f"prices. Use {_SERVED_LABEL} instead?"
    )
    assert [option["label"] for option in harness.pause.payload["options"]] == [_SERVED_LABEL]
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
    stored = [reading["spec_id"] for reading in harness.live_state()[ORCHESTRATOR_SEARCHES_KEY]]
    assert stored == [_CONSTANT_BLOCK["spec_id"], developing["spec_id"]]
