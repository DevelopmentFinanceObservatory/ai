"""The minimal planner (`harness.agents.planner`) run through the eval's `minimal` entry, scripted.

Each run replays a task's recording through the eval's entry (`evals/src/evals/planner_entry`),
with a scripted model in place of Gemini (`validate.ScriptedModel`), so the brief,
the three tools, lowering, admission, translation and the record are production's
and the eval's own. Recorded drafts of earlier live runs replay through lowering and
admission (`replay_drafts`). No network.
"""

from __future__ import annotations

import asyncio
import copy
import json
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import pytest
import tiktoken
from common.mcp.meta_keys import SEARCH_ENVELOPE_META_KEY
from evals.planner_entry import (
    attribution,
    entry,
    minimal_entry,
    recordings,
    replay_drafts,
    run_types,
    summarise,
    validate,
)
from google.genai import types
from harness.agents.host import adapter as planner_adapter
from harness.agents.host import answers
from harness.agents.orchestrator.declarations import tool_declaration
from harness.agents.planner import carried
from harness.agents.planner import run as agent
from harness.agents.planner import tools as planner_tools
from harness.agents.planner.call import Step as CallStep
from harness.agents.planner.carried import MAX_PROBLEMS
from harness.agents.planner.draft.lower import lower
from harness.agents.planner.draft.model import Draft, DraftError, Op, Readings, note_step
from harness.agents.planner.draft.model import Step as DraftStep
from harness.agents.planner.draft.program import load_program
from harness.agents.planner.draft.project import project
from harness.agents.planner.prompt.brief import MAX_SKILLS, SKILL_DESCRIPTION_CHARS, render_brief
from harness.agents.planner.prompt.declaration import (
    ask_user_declaration,
    declarations,
    get_skill_declaration,
    plan_declaration,
)
from harness.agents.planner.prompt.instruction import INSTRUCTION
from harness.agents.planner.prompt.refusals import (
    KEPT_KINDS,
    SAY_CHARS,
    UNMAPPED,
    UNMAPPED_REPAIR,
    WORDS,
    admission_problems,
    repairable_codes,
    translation_problems,
)
from harness.agents.planner.run import NO_CALL_NUDGE, MinimalRun
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import COMBINATION_OPTIONS, COMBINE_OPTION
from harness.cards.plan_card import steps as steps_
from harness.cards.plan_card.sentence_tables import StopCode, referral_reason
from harness.cards.records.text import SearchReading
from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSurfaceUnavailableError
from harness.pipeline.translation.referral import ReferralKind
from harness.plan import texts as plan_texts
from harness.plan.model.plan import Plan
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import PLAN_STATE_KEY, current_earlier_blocks
from harness.public_mcp.catalogue import compact_json
from harness.tools import shared as shared_tools
from harness.tools.build import build_orchestrator_tools
from harness.turn.budget import current_turn_budget
from harness.turn.slots.keys import (
    ORCHESTRATOR_BRIEF_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SEARCHES_SLOT,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_SPECS_SLOT,
)
from pydantic import ValidationError

from ...support.agents.planner_entry import (
    MALAWI,
    MALAWI_PROGRAM,
    MALAWI_SPEC,
    base_program,
    run_minimal,
)

pytestmark = pytest.mark.usefixtures("helium_studio")

# One translation of a scripted run: given production's translation and the call,
# what the entry's translation answers.
type Translating = Callable[[Any, Any], Awaitable[dict[str, object]]]


async def _real(translate: Any, call: Any) -> dict[str, object]:
    return await translate(call)


def _refused(translate: Any, call: Any) -> Awaitable[dict[str, object]]:
    async def answer() -> dict[str, object]:
        return {
            "outcome": "invalid_input",
            "kind": "no_data",
            "requirement_id": "oda",
            "reason": "the source has no rows for these years",
        }

    return answer()


def _scripted_translation(
    monkeypatch: pytest.MonkeyPatch, steps: Sequence[Translating]
) -> list[float]:
    """Production's translation, each call answered by the next of `steps`; the
    seconds each call took."""
    build = minimal_entry.build_translate
    seconds: list[float] = []

    def scripted(**kwargs: Any) -> Any:
        translate = build(**kwargs)
        remaining = iter(steps)

        async def translating(call: Any) -> dict[str, object]:
            started = asyncio.get_running_loop().time()
            try:
                return await next(remaining)(translate, call)
            finally:
                seconds.append(asyncio.get_running_loop().time() - started)

        return translating

    monkeypatch.setattr(minimal_entry, "build_translate", scripted)
    return seconds


def _answers(request: Any) -> list[dict[str, Any]]:
    """The function responses a request carries in its last message."""
    return [
        dict(part.function_response.response)
        for part in request.contents[-1].parts or ()
        if part.function_response is not None
    ]


async def test_a_program_with_three_faults_gets_three_problems_in_one_answer() -> None:
    faulty = {
        "steps": [
            {"id": "oda", "op": "read", "spec": MALAWI_SPEC},
            {"id": "oda", "op": "top_n", "of": "oda", "by": "donor", "ask": [0]},
            {"id": "total", "op": "aggregate", "of": "nowhere"},
            {"id": "gap", "op": "compare", "of": "oda", "with": "total", "how": "ratio"},
        ]
    }
    run, model = await run_minimal([[("plan", faulty)]])

    (answer,) = _answers(model.requests[1])
    assert sorted(p["code"] for p in answer["problems"]) == [
        "bad_value",
        "duplicate_id",
        "unknown_step",
    ]
    assert run.plan_calls == 1
    assert run.fields["problems"][0] == answer["problems"]
    assert all(problem["say"] for problem in run.fields["problems"][0])


async def test_the_problems_counted_by_code_are_those_the_answer_listed() -> None:
    faulty = {
        "steps": [
            {"id": "oda", "op": "read", "spec": MALAWI_SPEC},
            *(
                {"id": f"total{n}", "op": "aggregate", "of": "nowhere"}
                for n in range(MAX_PROBLEMS + 2)
            ),
        ]
    }
    run, model = await run_minimal([[("plan", faulty)]])

    (answer,) = _answers(model.requests[1])
    assert len(answer["problems"]) == MAX_PROBLEMS
    assert run.fields["problems_by_code"] == dict(Counter(p["code"] for p in answer["problems"]))


async def test_a_second_plan_call_in_one_generation_is_a_plan_call_refused() -> None:
    unlowered = {"steps": [{"id": "top", "op": "top_n", "of": "nowhere", "by": "donor"}]}
    run, model = await run_minimal([[("plan", unlowered), ("plan", MALAWI_PROGRAM)], []])

    _, second = _answers(model.requests[1])
    assert [p["code"] for p in second["problems"]] == ["one_plan_a_turn"]
    assert run.plan_calls == 2
    assert run.output["drafts"] == [unlowered, MALAWI_PROGRAM]
    assert run.output["second_plans"] == [1]
    assert [(p["outcome"], p["code"]) for p in run.fields["proposals"]] == [
        ("invalid_input", "unknown_step"),
        ("invalid_input", "one_plan_a_turn"),
    ]
    assert run.fields["problems_by_code"]["one_plan_a_turn"] == 1


async def test_a_generation_that_calls_no_tool_is_told_once_to_call_plan() -> None:
    run, model = await run_minimal([[], [("plan", MALAWI_PROGRAM)]])

    assert run.stop_reason == "accepted"
    (nudge,) = model.requests[1].contents[-1].parts
    assert (model.requests[1].contents[-1].role, nudge.text) == ("user", NO_CALL_NUDGE)


async def test_two_generations_that_call_no_tool_end_the_run() -> None:
    run, model = await run_minimal([[], []])

    assert run.stop_reason == "no_call"
    assert len(model.requests) == 2


def test_a_translation_refusal_names_the_draft_step_in_draft_words() -> None:
    ids = ("oda", "top")
    unmeetable = translation_problems(
        {
            "outcome": "invalid_input",
            "kind": "requirement_unmeetable",
            "requirement_id": "oda_countries",
            "reason": "the source's series do not vary by sector.",
            "candidates": [{"spec_id": "spec_other", "label": "ODA by sector"}],
        },
        ids,
    )
    assert [(p["step"], p["fix"]) for p in unmeetable] == [
        ("oda", [{"id": "oda", "op": "read", "spec": "spec_other"}])
    ]
    repair = translation_problems(
        {
            "outcome": "invalid_input",
            "kind": "requirement_needs_repair",
            "requirement_id": "top",
            "reason": "the share divides several members by one total",
            "constraint": "share_axis_required",
            "repair": "set the share's `axis` to the role it is taken per",
        },
        ids,
    )
    [problem] = repair
    assert (problem["step"], problem["code"]) == ("top", "requirement_needs_repair")
    assert "share_of_total" in problem["say"] and "`axis`" not in problem["say"]


@pytest.mark.parametrize(
    ("side", "each"),
    [
        ("sector", {"id": "oda_by_sector", "op": "aggregate", "of": "oda", "by": "sector"}),
        ("donor", {"id": "oda_ranked", "op": "top_n", "of": "oda", "by": "donor", "n": 0}),
    ],
)
def test_a_result_scope_refusal_offers_a_total_or_a_figure_per_member(
    side: str, each: dict[str, Any]
) -> None:
    detail = {
        "gaps": [{"requirement_id": "oda", "ask": 0, "role": side, "dataset_requirement_id": "oda"}]
    }
    [problem] = admission_problems(
        {"code": "result_scope_unstated", "detail": detail}, {}, ("oda",)
    )
    assert problem["fix"] == [{"id": "oda_total", "op": "aggregate", "of": "oda"}, each]


def _noting_runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[dict[str, Any], agent.MinimalRun]]:
    """Each run of the planner with the state it left."""
    runs: list[tuple[dict[str, Any], agent.MinimalRun]] = []
    planner = planner_adapter.run_minimal_planner

    async def noting(state: dict[str, Any], **kwargs: Any) -> Any:
        run = await planner(state, **kwargs)
        runs.append((state, run))
        return run

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", noting)
    return runs


# A program refused as it is lowered: its one step reads a step it does not hold.
_FAULTY = {"steps": [{"id": "total", "op": "aggregate", "of": "nowhere", "ask": [0]}]}


@pytest.mark.parametrize("then", ["repeated", "refused", "no-call"])
async def test_a_compiled_draft_is_kept_while_its_unexplained_decline_is_asked_about(
    monkeypatch: pytest.MonkeyPatch, then: str
) -> None:
    """The answer asks once about the decline. The plan stands where the draft is sent again,
    and where the model sends no other that compiles."""
    task_id = "comparison-uganda-health-education-aid"
    program = await base_program(task_id)
    program["steps"] = [step for step in program["steps"] if 1 not in step.get("ask", ())]
    program["declined"] = [{"ask": 1, "why": "in words"}]
    runs = _noting_runs(monkeypatch)

    later = {"repeated": [program], "refused": [_FAULTY, _FAULTY], "no-call": []}[then]
    _, model = await run_minimal(
        [[("plan", draft)] for draft in (program, *later)], task_id=task_id
    )

    ((state, run),) = runs
    ((asked,),) = [answered["problems"] for answered in _answers(model.requests[1])]
    assert (asked["code"], asked["asks"]) == (agent.DECLINE_UNEXPLAINED, [1])
    assert run.problems[agent.DECLINE_UNEXPLAINED] == 1
    assert run.ending == "compiled"
    assert run.closing is None
    assert load_program(state, run.plan) is not None
    stored = json.loads(state[PLAN_STATE_KEY])
    assert [d["code"] for d in stored["declined"]] == ["no_operation_covers"]


async def test_a_decline_no_code_explains_stands_on_the_last_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_id = "comparison-uganda-health-education-aid"
    program = await base_program(task_id)
    program["steps"] = [step for step in program["steps"] if 1 not in step.get("ask", ())]
    program["declined"] = [{"ask": 1, "why": "in words"}]
    runs = _noting_runs(monkeypatch)

    await run_minimal([[("plan", d)] for d in (_FAULTY, _FAULTY, program)], task_id=task_id)

    ((_, run),) = runs
    assert run.ending == "compiled"
    assert agent.DECLINE_UNEXPLAINED not in run.problems


async def test_every_ask_declined_for_no_reason_a_code_states_is_asked_about_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    declined = {"steps": [], "declined": [{"ask": 0, "why": "in words"}]}
    runs = _noting_runs(monkeypatch)

    _, model = await run_minimal([[("plan", declined)]] * 3)

    ((_, run),) = runs
    assert len(model.requests) == 2
    assert run.problems == {agent.DECLINE_UNEXPLAINED: 1}
    assert run.closing is not None
    assert run.closing["code"] == ProblemCode.NOTHING_TO_PLAN


def test_a_dropped_side_no_step_is_known_to_lose_is_said_with_its_ask() -> None:
    code = ProblemCode.ASK_ROLE_DROPPED.value

    [problem] = admission_problems(
        {"code": code, "detail": {"dropped": [{"ask": 1, "by": ["recipient"]}]}},
        {"answered": [{"ask": 1, "outputs": ["change"]}]},
        ("total", "share", "change"),
    )

    assert (problem["step"], problem["code"]) == ("change", code)
    said = problem["say"].removeprefix(WORDS[code])
    assert "Ask 1" in said and "recipient" in said
    assert len(problem["say"]) < SAY_CHARS


def _ends(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """How each run the entry makes ends (`harness.agents.host.answers.ended`), in order."""
    ends: list[Any] = []
    ended = answers.ended

    def recorded(run: Any) -> Any:
        ends.append(ended(run))
        return ends[-1]

    monkeypatch.setattr(planner_adapter, "ended", recorded)
    return ends


async def test_a_second_plan_call_in_a_generation_counts_toward_no_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ends = _ends(monkeypatch)
    faulty = {"steps": [{"id": "gap", "op": "compare", "of": "a", "with": "b", "ask": [0]}]}
    run, model = await run_minimal([[("plan", faulty), ("plan", faulty)]] * 4)

    assert run.stop_reason == "plan_not_compiled"
    assert len(model.requests) == 3
    assert run.output["second_plans"] == [1, 3, 5]
    # The entry's ask fails on the code the third counted call was refused on, never on
    # the refusal of the extra call after it.
    (counted,) = {answer[0]["code"] for answer in run.fields["problems"][::2]}
    assert [said["code"] for said in ends[-1].asks] == [counted]


async def test_a_run_whose_plan_calls_are_spent_names_the_last_ones_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first draft is refused in lowering, the next two in translation: the entry
    names the translation's code."""
    ends = _ends(monkeypatch)
    _scripted_translation(monkeypatch, [_refused, _refused])
    unknown = {"steps": [{"id": "x", "op": "read", "spec": "spec_" + "0" * 32, "ask": [0]}]}

    run, _ = await run_minimal(
        [[("plan", unknown)], [("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]]
    )

    assert (run.stop_reason, run.plan_calls) == ("plan_not_compiled", 3)
    first, *_, last = [answer[0]["code"] for answer in run.fields["problems"]]
    assert first == "unknown_spec" != last
    assert [said["code"] for said in ends[-1].asks] == [last]


async def test_three_plan_calls_that_do_not_compile_end_on_a_typed_refusal() -> None:
    faulty = {"steps": [{"id": "gap", "op": "compare", "of": "a", "with": "b"}]}
    run, model = await run_minimal([[("plan", faulty)]] * 4)

    assert run.stop_reason == "plan_not_compiled"
    assert run.plan_calls == 3
    assert len(model.requests) == 3


async def test_a_compiled_program_ends_the_run_and_a_skill_read_records_its_generation() -> None:
    run, model = await run_minimal(
        [[("get_skill", {"skill_id": "oda-dac2a"})], [("plan", MALAWI_PROGRAM)]]
    )

    assert (run.stop_reason, run.compiled) == ("accepted", True)
    assert run.plan["workflow"] is not None
    assert len(model.requests) == 2
    (read,) = run.fields["skill_reads"]
    first = run.fields["generations"][0]
    assert read["skill_id"] == "oda-dac2a"
    assert read["generation"] == first["number"] == 1
    assert first["called"] == ["get_skill"]
    assert (read["seconds"], read["thinking_tokens"]) == (
        first["seconds"],
        first["thinking_tokens"],
    )
    assert read["page_tokens"] > 0
    assert run.fields["skills_offered"] == ["oda-dac2a"]


async def test_a_skill_read_sends_data_mcp_the_arguments_as_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[Mapping[str, Any]] = []

    async def reading(tools: Any, arguments: Mapping[str, Any]) -> str:
        sent.append(arguments)
        return "page"

    monkeypatch.setattr(agent, "read_skill_page", reading)

    await run_minimal([[("get_skill", {"skill_id": "oda-dac2a", "offset": 2000.0})], []])

    assert sent == [{"skill_id": "oda-dac2a", "offset": 2000}]
    assert type(sent[0]["offset"]) is int


@pytest.mark.parametrize(
    ("stated", "field"),
    [({"offset": "the second page"}, "offset"), ({"page": 2}, "page")],
    ids=["offset", "unknown"],
)
async def test_a_skill_read_data_mcp_would_refuse_is_a_bad_field(
    stated: dict[str, Any], field: str
) -> None:
    run, model = await run_minimal([[("get_skill", {"skill_id": "oda-dac2a", **stated})], []])

    (answer,) = _answers(model.requests[1])
    assert [(p["field"], p["code"]) for p in answer["problems"]] == [(field, "bad_field")]
    assert run.fields["skill_reads"] == []


async def test_the_model_sees_the_instruction_three_tools_and_the_brief() -> None:
    run, model = await run_minimal([[("plan", MALAWI_PROGRAM)]])

    (request,) = model.requests
    assert request.system_text == INSTRUCTION
    assert sorted(request.declarations) == ["ask_user", "get_skill", "plan"]
    (message,) = request.contents
    assert message.parts[0].text == run.output["brief"]


async def test_an_earlier_turns_reading_resolves_from_the_block_its_turn_stored() -> None:
    """The same readings, searched this turn or in an earlier one whose blocks the
    conversation holds, lower alike."""
    base = next(t for t in recordings.load_tasks() if t.id == "rank-top-five-donors-ethiopia")
    payload = validate.task_payloads(base)[0]
    admitted = await validate.accepted_run(base, recordings.load_recording(base.id), payload)
    now = Readings.from_state(admitted.state)
    assert any(reading.parties for reading in now.readings.values())
    blocks = dict(ORCHESTRATOR_SPECS_SLOT.read(admitted.state))
    earlier = {
        **admitted.state,
        ORCHESTRATOR_PRIOR_LEDGER_KEY: {
            "readings": list(ORCHESTRATOR_SEARCHES_SLOT.read(admitted.state))
        },
        ORCHESTRATOR_SEARCHES_KEY: [],
        ORCHESTRATOR_SPECS_KEY: {},
    }

    token = current_earlier_blocks.set(lambda: blocks.get)
    try:
        later = Readings.from_state(earlier)
    finally:
        current_earlier_blocks.reset(token)

    assert later.readings == now.readings


async def test_the_entry_reads_earlier_turns_blocks_through_the_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As a served turn does (`harness.studio`), so a reading of an earlier turn
    lowers from the block that turn stored. The replay of recorded drafts runs the
    entry, so it reads them alike."""
    seen: list[object] = []
    planner = planner_adapter.run_minimal_planner

    async def planning(state: dict[str, Any], **kwargs: Any) -> Any:
        seen.append(current_earlier_blocks.get())
        return await planner(state, **kwargs)

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", planning)
    await run_minimal([[("plan", MALAWI_PROGRAM)]])

    assert len(seen) == 1
    assert seen[0] is not None


async def test_a_candidate_the_user_picked_is_a_reading_on_resume() -> None:
    """A part that offered its source only as a candidate: once the user picks it,
    the candidate reads as the reading Search's block for it states, years and all."""
    base = next(t for t in recordings.load_tasks() if t.id == "rank-top-five-donors-ethiopia")
    payload = validate.task_payloads(base)[0]
    admitted = await validate.accepted_run(base, recordings.load_recording(base.id), payload)
    searched = Readings.from_state(admitted.state)
    (spec_id,) = searched.readings
    offered = [{"spec_id": spec_id, "label": "ODA to Ethiopia"}]
    state = {
        **admitted.state,
        ORCHESTRATOR_SEARCHES_KEY: [
            {**reading, "status": "candidates", "spec_id": None, "candidates": offered}
            for reading in ORCHESTRATOR_SEARCHES_SLOT.read(admitted.state)
        ],
    }
    assert spec_id in Readings.from_state(state).candidates
    args = {"message": "Which source?", "candidates": offered, "options": []}
    note_step(state, CallStep(kind="call", call_id="ask-1", args=args))

    agent.note_answer(state, "ODA to Ethiopia")

    readings = Readings.from_state(state)
    picked = readings.readings[spec_id]
    held = searched.readings[spec_id]
    assert spec_id not in readings.candidates
    assert (picked.window, picked.parties, picked.across) == (
        held.window,
        held.parties,
        held.across,
    )
    assert picked.window is not None
    read = DraftStep(id="oda", op="read", spec=spec_id, ask=(0,))
    (lowered, *_) = lower(Draft(steps=(read,)), readings).evidence_requirements
    assert lowered["source_spec_id"] == spec_id


async def test_an_amendment_drafts_the_whole_program_again_from_the_prior_one() -> None:
    task_id = "amend-plan-comparison-uganda-health-education-aid"
    run, model = await run_minimal([[("plan", await base_program(task_id))]], task_id=task_id)

    assert (run.stop_reason, run.compiled) == ("accepted", True)
    assert run.fields["prior_projected"] is True
    sections = model.requests[0].contents[0].parts[0].text.split("\n\n")
    assert any(section.startswith("Program to change:\n{") for section in sections)
    assert sections[-1] == "The user's change: Make it 2020 to 2024 instead of since 2015."
    assert run.fields["replanned"] is False


async def test_a_prior_plan_the_draft_cannot_state_is_rebuilt_from_its_card_steps() -> None:
    task_id = "amend-new-question-after-a-change-malawi"
    run, model = await run_minimal([[("plan", MALAWI_PROGRAM)]], task_id=task_id)

    assert (run.stop_reason, run.compiled) == ("accepted", True)
    assert (run.fields["prior_projected"], run.fields["replanned"]) == (False, True)
    sections = model.requests[0].contents[0].parts[0].text.split("\n\n")
    (rebuilt,) = [s for s in sections if s.startswith("Rebuild this plan with the change:\n- ")]
    assert len(rebuilt.splitlines()) > 2
    assert not any(section.startswith("Program to change:") for section in sections)


async def test_a_redraft_declining_an_ask_the_prior_plan_answered_is_not_offered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_id = "amend-plan-comparison-uganda-health-education-aid"
    program = await base_program(task_id)
    answering = [step for step in program["steps"] if 1 in step.get("ask", ())]
    for step in answering:
        step["ask"] = [ask for ask in step["ask"] if ask != 1] or [0]
    program["declined"] = [{"ask": 1, "why": "the user dropped it"}]
    states: list[dict[str, Any]] = []
    planner = planner_adapter.run_minimal_planner

    async def noting(state: dict[str, Any], **kwargs: Any) -> Any:
        states.append(state)
        return await planner(state, **kwargs)

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", noting)

    run, _ = await run_minimal([[("plan", program)]], task_id=task_id)

    assert (run.stop_reason, run.accepted, run.plan) == ("declined_answered_ask", False, None)
    assert run.output["refusal"]
    assert [(p["outcome"], p["code"]) for p in run.fields["proposals"]] == [
        ("refused", "declined_answered_ask")
    ]
    # The card the user changed stays on record in the session.
    task = next(task for task in recordings.load_every_task() if task.id == task_id)
    assert task.amendment is not None
    assert load_plan(states[-1]) == Plan.model_validate(task.amendment.prior_plan)


@pytest.mark.parametrize(
    ("prior_declined", "code", "why", "outcome"),
    [
        (1, "unsupported_ask", "unsupported_ask", ("ok", None)),
        (1, "no_operation_covers", "in words", ("ok", None)),
        (0, "unsupported_ask", "unsupported_ask", ("invalid_input", "decline_unearned")),
    ],
    ids=["carried", "carried-in-words", "new-same-code"],
)
async def test_a_redraft_carrying_a_decline_of_the_prior_plan_is_admitted(
    monkeypatch: pytest.MonkeyPatch,
    prior_declined: int,
    code: str,
    why: str,
    outcome: tuple[str, str | None],
) -> None:
    """The whole-program redraft declines ask 1 for `why`. Where the prior plan declined
    ask 1 as `code` the redraft carries that decline, and no answer asks about it; where it declined ask 0 with
    the same code, the redraft's decline is new and nothing in the entry earned it,
    and the plan the user changed, declines naming no ask and all, stays on record."""
    task_id = "amend-plan-comparison-uganda-health-education-aid"
    program = await base_program(task_id)
    program["steps"] = [step for step in program["steps"] if 1 not in step.get("ask", ())]
    program["declined"] = [{"ask": 1, "why": why}]
    tasks = recordings.load_every_task()
    (task,) = [task for task in tasks if task.id == task_id]
    assert task.amendment is not None
    prior = copy.deepcopy(task.amendment.prior_plan)
    if prior_declined == 1:
        prior["evidence_requirements"] = [
            r for r in prior["evidence_requirements"] if r["id"] != "diff_health_edu"
        ]
    else:
        # The prior plan answered ask 1, which the entry refuses to decline before
        # admission sees it; let it through so admission judges the decline.
        monkeypatch.setattr(agent._Run, "_declines_answered", lambda *_: False)
    prior["answered"] = [a for a in prior["answered"] if a["ask"] != prior_declined]
    prior["declined"] = [
        {
            "ask": prior["asks"][prior_declined],
            "code": code,
            "ask_ref": prior_declined,
        },
        {"ask": "a total over every year", "code": "no_operation_covers"},
    ]
    prior["workflow"] = prior["translation"] = None
    declining = task.model_copy(
        update={"amendment": task.amendment.model_copy(update={"prior_plan": prior})}
    )
    monkeypatch.setattr(
        recordings, "load_every_task", lambda: [declining if t.id == task_id else t for t in tasks]
    )
    states: list[dict[str, Any]] = []
    planner = planner_adapter.run_minimal_planner

    async def noting(state: dict[str, Any], **kwargs: Any) -> Any:
        states.append(state)
        return await planner(state, **kwargs)

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", noting)

    run, model = await run_minimal([[("plan", program)]], task_id=task_id)

    assert [(p["outcome"], p["code"]) for p in run.fields["proposals"]][:1] == [outcome]
    if outcome[1] is not None:
        assert load_plan(states[-1]) == Plan.model_validate(prior)
    else:
        assert len(model.requests) == 1


async def test_a_redrafted_amendment_states_only_the_programs_account_of_the_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prior plan declined ask 1 and, naming no ask, an operation; the redraft
    answers both asks and declines nothing, so the plan admitted declines nothing."""
    task_id = "amend-plan-comparison-uganda-health-education-aid"
    program = await base_program(task_id)
    tasks = recordings.load_every_task()
    (task,) = [task for task in tasks if task.id == task_id]
    assert task.amendment is not None
    prior = copy.deepcopy(task.amendment.prior_plan)
    prior["evidence_requirements"] = [
        r for r in prior["evidence_requirements"] if r["id"] != "diff_health_edu"
    ]
    prior["answered"] = [a for a in prior["answered"] if a["ask"] != 1]
    prior["declined"] = [
        {"ask": prior["asks"][1], "code": "unsupported_ask", "ask_ref": 1},
        {"ask": "a total over every year", "code": "no_operation_covers"},
    ]
    prior["workflow"] = prior["translation"] = None
    declining = task.model_copy(
        update={"amendment": task.amendment.model_copy(update={"prior_plan": prior})}
    )
    monkeypatch.setattr(
        recordings, "load_every_task", lambda: [declining if t.id == task_id else t for t in tasks]
    )

    run, _ = await run_minimal([[("plan", program)]], task_id=task_id)

    assert run.stop_reason == "accepted"
    plan = Plan.model_validate(run.plan)
    assert (plan.declined, [a.ask for a in plan.answered]) == ((), [0, 1])


async def test_a_removed_ask_patches_the_prior_plan_and_shows_as_removed_by_the_user() -> None:
    task_id = "amend-plan-comparison-uganda-health-education-aid"
    program = await base_program(task_id)
    program["removed_asks"] = [1]

    run, _ = await run_minimal([[("plan", program)]], task_id=task_id)

    assert (run.stop_reason, run.compiled) == ("accepted", True)
    plan = Plan.model_validate(run.plan)
    assert plan.dropped_asks == (1,)
    assert [answer.ask for answer in plan.answered] == [0]
    assert [row["dropped"] for row in steps_.ask_rows(plan)] == [False, True]
    (proposal,) = run.fields["proposals"]
    assert proposal["args"]["amends_version"] == plan.version - 1


@pytest.mark.parametrize(
    ("task_id", "script", "named"),
    [
        ("amend-new-question-after-a-change-malawi", [], "amendment"),
        (
            "amend-new-question-by-answer-malawi",
            [[("ask_user", {"questions": [{"question": "What would you like to ask?"}]})]],
            "answer",
        ),
    ],
    ids=["amendment", "answer"],
)
async def test_a_new_question_hands_back_the_words_of_the_message_the_entry_read(
    task_id: str, script: list[Any], named: str
) -> None:
    hand_back = [("plan", {"steps": [], "new_question": True})]
    run, _ = await run_minimal([*script, hand_back], task_id=task_id)

    task = next(task for task in recordings.load_every_task() if task.id == task_id)
    assert task.amendment is not None
    assert (run.stop_reason, run.accepted, run.plan) == ("new_question", False, None)
    assert run.fields["new_question_in"] == named
    assert run.fields["new_question"] == task.amendment.handed_back(named)


@pytest.mark.parametrize(
    ("oof", "first"),
    [
        # The spec Search answered the part with: a provider's flows, as the ODA is.
        ("spec_777360501c3644608f2bea108c761b02", None),
        # An alternative measure of the part, which the brief shows as no reading.
        ("spec_954d8b34e66d21aedec8737e844a6732", ProblemCode.COMBINATION_UNASKED.value),
    ],
    ids=["the-shown-specs", "an-unshown-spec"],
)
async def test_a_sum_of_the_shown_provider_flows_is_admitted_unasked(
    oof: str, first: str | None
) -> None:
    """Admission adds two tables of a provider's flows the plan pins with no ask of the
    user (`harness.agents.planner.submit.pins._combination_unasked`), as the task's reference plan
    does. A sum pinning another spec asks the user first."""
    task = next(task for task in recordings.load_tasks() if task.id == "sum-oda-oof-ethiopia")
    body = copy.deepcopy(task.reference_payload)
    (oof_read,) = [r for r in body["evidence_requirements"] if r["id"] == "oof"]
    oof_read["source_spec_id"] = oof
    payload = validate.Payload("pinned", body, None, recordings.PeriodReduction.NONE)

    admitted = await validate.accepted_run(task, recordings.load_recording(task.id), payload)

    assert admitted.error is None
    answer = admitted.calls[0]["response"]
    assert answer.get("code") == first
    assert (answer["outcome"] == Outcome.OK.value) is (first is None)


async def test_a_sum_the_user_agrees_to_add_is_admitted_as_theirs_on_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The refusal, the ask and the user's pick are steps of the session admission
    reads (`harness.agents.planner.call.combination_picks`), and lowering reads the pick too. A
    replay of the run's record puts them back before the resumed draft."""
    task_id = "sum-oda-oof-ethiopia"
    task = next(task for task in recordings.load_tasks() if task.id == task_id)
    (payload,) = [
        payload
        for payload in validate.task_payloads(task)
        if payload.refusal == ProblemCode.COMBINATION_UNASKED.value
    ]
    admitted = await validate.accepted_run(task, recordings.load_recording(task.id), payload)
    readings = Readings.from_state(admitted.state, picks={"combine": COMBINE_OPTION})
    program = project(Proposal(**payload.body), readings).model_dump(
        mode="json", by_alias=True, exclude_defaults=True
    )
    labels = [{"label": option["label"]} for option in COMBINATION_OPTIONS]
    ask = {"questions": [{"question": "Add ODA and OOF into one total?", "options": labels}]}

    def reply(task: Any, runs: Sequence[Any]) -> str | None:
        # The user's pick, once, as each entry, the run and its replay, scripts it.
        asked = len(runs) == 1 and runs[-1].ending == "asked"
        return COMBINATION_OPTIONS[0]["label"] if asked else None

    monkeypatch.setattr(minimal_entry, "_scripted_reply", reply)

    run, _ = await run_minimal(
        [[("plan", program)], [("ask_user", ask)], [("plan", program)]], task_id=task_id
    )

    assert [p["code"] for p in run.fields["proposals"]] == ["combination_unasked", None]
    assert (run.stop_reason, run.fields["runs"]) == ("accepted", 2)
    (combine,) = [d for d in run.plan["decisions"] if d["chosen"] == COMBINE_OPTION]
    assert combine["resolved_by"] == "user"
    record = {
        "task": task_id,
        "schema": run_types.RECORD_SCHEMA,
        "arm": "baseline",
        "rep": 0,
        "output": run.output,
        "responses": run.fields["responses"],
        "tool_calls": run.fields["tool_calls"],
    }
    (tmp_path / "records.jsonl").write_text(json.dumps(record) + "\n")
    rows = await replay_drafts.replay([tmp_path], recordings.CASES_DIR)
    assert [(row.call, row.codes) for row in rows] == [
        (0, ("combination_unasked",)),
        (1, ("ok",)),
    ]


async def test_an_ask_resumes_once_on_the_answer_the_task_scripts() -> None:
    task_id = "amend-new-question-by-answer-malawi"
    question = {"questions": [{"question": "Which question do you want answered?"}]}
    run, model = await run_minimal(
        [[("ask_user", question)], [("plan", MALAWI_PROGRAM)]], task_id=task_id
    )

    assert run.fields["runs"] == 2
    assert run.fields["prior_projected"] is False
    assert (run.stop_reason, run.compiled) == ("accepted", True)
    assert [g["number"] for g in run.fields["generations"]] == [1, 2]
    resumed = model.requests[1].contents[0].parts[0].text
    assert resumed.endswith(
        'You asked: "Which question do you want answered?"\n'
        "The user answered: Which countries received the most ODA from Germany in 2021?"
    )


@pytest.mark.parametrize(
    ("closes", "reported"),
    [
        ((StopCode.TURN_MODEL_CALLS_SPENT, None), StopCode.TURN_MODEL_CALLS_SPENT),
        (
            (StopCode.TURN_MODEL_CALLS_SPENT, StopCode.TURN_WALL_TIME_SPENT),
            StopCode.TURN_WALL_TIME_SPENT,
        ),
    ],
    ids=["first-closed", "both-closed"],
)
async def test_each_run_has_a_turn_budget_of_its_own_and_the_last_closed_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    closes: tuple[StopCode | None, StopCode | None],
    reported: StopCode,
) -> None:
    budgets: list[Any] = []
    planner = planner_adapter.run_minimal_planner

    async def spied(*args: Any, **kwargs: Any) -> Any:
        # Closed once the run ends: a run that starts on a closed budget makes no call.
        budgets.append(current_turn_budget.get())
        run = await planner(*args, **kwargs)
        closing = closes[len(budgets) - 1]
        if closing is not None:
            budgets[-1].close(closing)
        return run

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", spied)
    question = {"questions": [{"question": "Which question do you want answered?"}]}

    run, _ = await run_minimal(
        [[("ask_user", question)], [("plan", MALAWI_PROGRAM)]],
        task_id="amend-new-question-by-answer-malawi",
    )

    assert len(budgets) == 2 and budgets[0] is not budgets[1]
    assert run.budget_closed == reported


def _search_answering(found: str) -> Any:
    """A tools surface over the recording's that answers `search` with the Malawi
    task's recorded envelope, whose source holds 1960 to 2024, or, by `found`, with no data, with
    two readings that fit, or not at all."""
    envelope = recordings.load_recording(MALAWI)["searches"][0]["envelope"]
    if found in ("no_data", "candidates"):
        [part, *_] = envelope["parts"]
        held = {"specs": [part["spec"]] * 2} if found == "candidates" else {}
        envelope = {**envelope, "parts": [{"part_id": 0, "status": found, found: held}]}

    class Surface:
        def __init__(self, recorded: Any, recording: Mapping[str, Any]) -> None:
            del recording
            self.recorded = recorded
            self.misses = recorded.misses
            self.searched: list[Mapping[str, object]] = []

        async def list_tools(self) -> list[Any]:
            return []

        async def call_tool(
            self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
        ) -> ToolCallResult:
            if op != "search":
                return await self.recorded.call_tool(op=op, arguments=arguments)
            self.searched.append(arguments)
            if found == "outage":
                raise ToolSurfaceUnavailableError("no answer", retryable=True)
            if found in ("refused", "unreached"):
                mode = "retry_after_delay" if found == "unreached" else "correct_and_retry"
                refusal = {"retry_mode": mode}
                return ToolCallResult(is_error=True, text="no", structured_content=refusal)
            return ToolCallResult(is_error=False, meta={SEARCH_ENVELOPE_META_KEY: envelope})

    return Surface


@pytest.mark.parametrize(
    ("found", "years", "expected"),
    [
        ("found", {}, {"start": 1960, "end": 2024}),
        ("found", {"from": "2015", "to": "latest"}, {"start": 2015, "end": 2024}),
        ("found", {"from": "latest-4"}, {"start": 2020, "end": 2024}),
        ("no_data", {}, "no_data_found"),
        ("candidates", {}, "window_unknown"),
        ("refused", {}, "search_refused"),
        ("unreached", {}, "discovery_unavailable"),
        ("outage", {}, "discovery_unavailable"),
    ],
    ids=[
        "found",
        "to-latest",
        "from-latest-n",
        "no-data",
        "unsettled",
        "refused",
        "unreached",
        "outage",
    ],
)
async def test_an_unpinned_read_stating_no_years_takes_them_from_search(
    monkeypatch: pytest.MonkeyPatch,
    found: str,
    years: dict[str, str],
    expected: dict[str, int] | str,
) -> None:
    """An outage and an unsettled reading are told apart from data that does not exist, to the
    model and to the user."""
    program = {
        "steps": [
            {
                "id": "oda",
                "op": "read",
                "measure": "official development assistance",
                "who": [{"name": "Malawi", "role": "recipient"}],
                "across": ["donor"],
                **years,
            },
            {"id": "top_donors", "op": "top_n", "of": "oda", "by": "donor", "ask": [0]},
        ]
    }
    runs: list[MinimalRun] = []
    ended = planner_adapter.ended
    monkeypatch.setattr(planner_adapter, "ended", lambda ran: runs.append(ran) or ended(ran))
    run, model = await run_minimal([[("plan", program)]], tools=_search_answering(found))

    if found == "found":
        (read, *_) = run.fields["proposals"][0]["args"]["evidence_requirements"]
        assert read["period"] == expected
    else:
        (answer,) = _answers(model.requests[1])
        [problem] = answer["problems"]
        assert problem["code"] == expected and "user_why" not in problem
        assert [p["code"] for p in run.fields["proposals"]] == [expected]
        [outcome] = runs[0].ask_outcomes
        assert outcome.code == expected
        no_data = referral_reason(ReferralKind.NO_DATA)
        assert (outcome.why == no_data) is (found == "no_data")
        late = referral_reason(ReferralKind.DISCOVERY_UNAVAILABLE)
        assert (outcome.why == late) is (expected == "discovery_unavailable")


@pytest.mark.parametrize(
    ("read", "part"),
    [
        (
            {
                "measure": "official development assistance",
                "who": [{"name": "Malawi", "role": "recipient"}],
                "across": ["donor", "sector", "channel"],
                "unit": {"currency": "USD", "prices": "constant"},
            },
            {
                "variable": "official development assistance",
                "entities": [{"text": "Malawi", "role": "recipient"}],
                "open_roles": ["donor"],
                "unit": "constant USD",
            },
        ),
        (
            {
                "measure": "oda",
                "across": ["donors", "country"],
                "unit": {"currency": "USD", "prices": "constant", "base_year": 2022},
            },
            {"variable": "oda", "open_roles": ["donor"], "unit": "constant 2022 USD"},
        ),
    ],
    ids=["no-base-year", "base-year"],
)
def test_the_years_search_for_an_unpinned_read_sends_the_part_translation_sends(
    read: dict[str, Any], part: dict[str, Any]
) -> None:
    """Only the sides of a flow go as open roles, and a constant unit with no base
    year goes without one."""
    step = DraftStep.model_validate({"id": "oda", "op": "read", **read})

    assert carried.search_part(step) == part


_PINNED = {"id": "oda", "spec": "spec_" + "0" * 32}


@pytest.mark.parametrize(
    ("args", "named"),
    [
        (
            {"reads": [{"spec": 5}], "steps": [{"id": "t", "op": "aggregate", "of": "step_1"}]},
            [("reads[0]", "spec")],
        ),
        (
            {"reads": [_PINNED], "steps": [{"op": "top_n", "of": "oda", "n": "five"}]},
            [("steps[0]", "n")],
        ),
        (
            {"reads": _PINNED, "steps": [{"id": "t", "op": "aggregate", "of": "oda"}]},
            [("", "reads")],
        ),
    ],
    ids=["a-read", "a-step", "reads-not-a-list"],
)
def test_a_field_that_fails_validation_is_named_where_the_call_sent_it(
    args: dict[str, Any], named: list[tuple[str, str]]
) -> None:
    """A step with no id is named by its place in the list the call sent it in, and
    `reads` sent as anything but a list is itself the field at fault."""
    with pytest.raises(ValidationError) as raised:
        Draft.model_validate(args)

    found = carried.validation_problems(raised.value, args)

    assert [(p["step"], p["field"], p["code"]) for p in found] == [
        (step, field, "bad_field") for step, field in named
    ]


async def test_an_unpinned_read_no_requirement_states_is_a_bad_field_not_missing_data() -> None:
    """A read naming a party its own `across` covers lowers to no dataset requirement;
    the model is told why, and Search is not asked."""
    program = {
        "steps": [
            {
                "id": "oda",
                "op": "read",
                "measure": "official development assistance",
                "who": [{"name": "France", "role": "donor"}],
                "across": ["donor"],
                "ask": [0],
            }
        ]
    }
    _, model = await run_minimal([[("plan", program)], []], tools=_search_answering("found"))

    (answer,) = _answers(model.requests[1])
    assert [(p["step"], p["code"]) for p in answer["problems"]] == [("oda", "bad_field")]


def test_a_brief_over_readings_naming_eight_skills_lists_six_and_counts_the_rest() -> None:
    readings = [
        SearchReading(
            text=f"measure {index}",
            status="definite",
            spec_id=f"spec_{index}",
            skills=(f"skill-{2 * index}", f"skill-{2 * index + 1}"),
        ).model_dump(mode="json")
        for index in range(4)
    ]
    state = {ORCHESTRATOR_BRIEF_KEY: "q", ORCHESTRATOR_SEARCHES_KEY: readings}
    descriptions = {f"skill-{index}": "word " * 60 for index in range(8)}

    brief = render_brief(state, skill_descriptions=descriptions)

    section = brief.text.split("\n\n")[-1].splitlines()
    assert section[0] == "Skills (8):"
    listed = [line for line in section if line.startswith("- ")]
    assert len(listed) == MAX_SKILLS == len(brief.skills_offered)
    assert all(len(line.split(": ", 1)[1]) <= SKILL_DESCRIPTION_CHARS for line in listed)
    assert section[-1] == "and 2 more the other readings name"
    assert brief.skills_held_back == 2


def _served(name: str) -> types.FunctionDeclaration:
    """The orchestrator's served minimal declaration of `name`."""

    async def unused(**kwargs: Any) -> Any:
        raise AssertionError("no call expected")

    (tool,) = [
        tool
        for tool in build_orchestrator_tools(resolver=unused, executor=unused)
        if tool.__name__ == name
    ]
    return tool_declaration(tool)


def test_ask_user_and_get_skill_are_the_shared_objects() -> None:
    """The planner declares `ask_user` and `get_skill` from `harness.tools.shared`'
    own objects, as the orchestrator serves them, and validates an ask with the
    shared `AskQuestion`."""
    for built, name, description in (
        (ask_user_declaration(), plan_texts.ASK_USER_NAME, plan_texts.ASK_USER_DESCRIPTION),
        (get_skill_declaration(), plan_texts.GET_SKILL_NAME, plan_texts.GET_SKILL_DESCRIPTION),
    ):
        assert built.model_dump(mode="json") == _served(name).model_dump(mode="json")
        assert built.description is description
    assert agent.AskQuestion is shared_tools.AskQuestion
    assert (agent.ASK_USER_NAME, agent.GET_SKILL_NAME) == (
        plan_texts.ASK_USER_NAME,
        plan_texts.GET_SKILL_NAME,
    )


def test_a_changed_shared_text_reaches_the_planners_declarations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(shared_tools.GET_SKILL_PARAM_DESCRIPTIONS, "path", "Changed path.")
    monkeypatch.setitem(
        plan_texts.ASK_USER_PARAM_DESCRIPTIONS, "questions.question", "Changed question."
    )

    get_skill = get_skill_declaration().parameters_json_schema
    ask_user = ask_user_declaration().parameters_json_schema

    assert isinstance(get_skill, dict) and isinstance(ask_user, dict)
    assert get_skill["properties"]["path"]["description"] == "Changed path."
    question = ask_user["$defs"]["AskQuestion"]["properties"]["question"]
    assert question["description"] == "Changed question."


def test_the_eval_counts_the_static_prefix_the_planner_sends() -> None:
    """The eval's `prefix_tokens` is the instruction and the three declarations in
    o200k tokens; `test_context_budget.PREFIX_TOKEN_BOUND` bounds that prefix as the
    served planner's requests carry it."""
    encoding = tiktoken.get_encoding("o200k_base")
    counted = len(encoding.encode(INSTRUCTION)) + sum(
        len(encoding.encode(compact_json(d.model_dump(mode="json", exclude_none=True))))
        for d in declarations()
    )

    assert counted == minimal_entry.prefix_tokens()


def test_a_candidate_is_offered_for_ask_user_and_a_read_of_one_is_told_to_ask() -> None:
    reading = SearchReading(
        text="aid to Kenya",
        status="candidates",
        candidates=({"spec_id": "spec_a", "label": "ODA"}, {"spec_id": "spec_b", "label": "OOF"}),
    ).model_dump(mode="json")
    state = {ORCHESTRATOR_BRIEF_KEY: "q", ORCHESTRATOR_SEARCHES_KEY: [reading]}

    brief = render_brief(state, skill_descriptions={})
    draft = Draft.model_validate({"steps": [{"id": "oda", "op": "read", "spec": "spec_a"}]})
    with pytest.raises(DraftError) as raised:
        lower(draft, Readings.from_state(state))

    assert '"aid to Kenya": candidates spec_a (ODA); spec_b (OOF), for ask_user options' in (
        brief.text
    )
    ((step, code, say),) = [(p.step, p.code, p.say) for p in raised.value.problems]
    assert (step, code) == ("oda", "unknown_spec") and "ask_user" in say


async def test_the_brief_lists_sector_among_a_crs_readings_open_sides() -> None:
    run, _ = await run_minimal([], task_id="series-oda-by-sector-kenya")

    assert "open donor, sector |" in run.output["brief"]


# The first draft of a recorded run on sum-oda-debt-disbursements-kenya, its reads sent
# apart: its compare names no `of`.
_COMPARE_WITHOUT_OF = {
    "reads": [
        {"id": "r1", "spec": "spec_0ee20478f9e6641ad176d9b80e4dc898", "from": "2015", "to": "2022"},
        {"id": "r2", "spec": "spec_4256dc4098cfbfde4f19ba4554c4c6f1", "from": "2015", "to": "2022"},
    ],
    "steps": [
        {"id": "agg_debt", "op": "aggregate", "of": "r2", "how": "sum"},
        {"id": "total", "op": "compare", "with": "agg_debt", "how": "sum", "ask": [0]},
    ],
}


def test_the_plan_declaration_takes_reads_apart_and_of_on_every_other_step() -> None:
    """Every op but a read takes `of` (`harness.agents.planner.draft.lower.lower`), so the
    declaration
    requires it on each step, and reads go apart: a compare sent without it is no
    call the declaration allows."""
    schema = plan_declaration().parameters_json_schema
    ops = schema["properties"]["steps"]["items"]["properties"]["op"]["enum"]
    with_of = copy.deepcopy(_COMPARE_WITHOUT_OF)
    with_of["steps"][1]["of"] = "r1"

    jsonschema.validate(with_of, schema)
    with pytest.raises(jsonschema.ValidationError, match="'of' is a required property"):
        jsonschema.validate(_COMPARE_WITHOUT_OF, schema)
    assert set(ops) == {op.value for op in Op} - {Op.READ.value}
    for op in ops:
        with pytest.raises(DraftError) as raised:
            lower(Draft(steps=(DraftStep(id="step", op=op),)), Readings(question="q"))
        assert ("of", "field_missing") in {(p.field, p.code) for p in raised.value.problems}


def test_the_share_of_line_says_which_how_each_pair_of_sides_takes() -> None:
    (line,) = [
        line
        for line in (plan_declaration().description or "").splitlines()
        if line.startswith("share_of(")
    ]
    assert line == (
        "share_of(of, per, how, over: side|none): how=share when of is part of per, a "
        "percentage; ratio for two measures"
    )


# Words that name `propose_plan`'s fields or the served planner's tools, which a
# draft does not hold.
_SERVED_WORDS = ("`", "propose_plan", "ask_user_question", "evidence_requirement", "input_id")


@pytest.mark.parametrize("code", list(ProblemCode), ids=[code.value for code in ProblemCode])
def test_every_admission_code_is_said_in_draft_words(code: ProblemCode) -> None:
    answer = {
        "outcome": "invalid_input",
        "code": code.value,
        "message": "Set `axis` in `evidence_requirements`.",
        "detail": {"requirement_id": "oda_countries"},
    }

    [problem] = admission_problems(answer, {}, ("oda",))

    assert problem["say"].startswith(WORDS[code.value])
    assert not problem["say"].startswith(UNMAPPED)
    assert problem["step"] == "oda"
    if code is not ProblemCode.INVALID_PLAN:
        assert not any(word in problem["say"] for word in _SERVED_WORDS)


@pytest.mark.parametrize("code", ["invalid_plan", "share_of_itself"])
def test_a_refusal_listing_validation_errors_keeps_admissions_message_per_field(
    code: str,
) -> None:
    answer = {
        "outcome": "invalid_input",
        "code": code,
        "message": "The plan is invalid.",
        "detail": {
            "errors": [
                {"loc": ["evidence_requirements", 1, "fixes", "across"], "msg": "too many"},
                {"loc": ["answer_mode"], "msg": "unknown mode"},
            ]
        },
    }
    arguments = {"evidence_requirements": [{"id": "oda"}, {"id": "oda_countries"}]}

    problems = admission_problems(answer, arguments, ("oda",))

    assert [(p["step"], p["field"], p["code"], p["say"]) for p in problems] == [
        ("oda", "fixes.across", code, "too many"),
        ("", "", code, "unknown mode"),
    ]


_NEW_WORDED = [
    code
    for code in [*ReferralKind, *ProblemCode]
    if not (isinstance(code, ReferralKind) and code.value in KEPT_KINDS)
]


@pytest.mark.parametrize(
    "code", _NEW_WORDED, ids=[f"{type(code).__name__}.{code.value}" for code in _NEW_WORDED]
)
def test_every_translation_code_is_said_in_draft_words(code: ReferralKind | ProblemCode) -> None:
    field = "kind" if isinstance(code, ReferralKind) else "code"
    translation = {
        "outcome": "invalid_input",
        field: code.value,
        "requirement_id": "oda",
        "reason": "the source has no such series.",
        "repair": "set the share's `axis`",
    }

    [problem] = translation_problems(translation, ("oda",))

    assert problem["say"] == f"{WORDS[code.value]} the source has no such series."
    assert not any(word in problem["say"] for word in _SERVED_WORDS)


@pytest.mark.parametrize("kind", ["unsupported_ask", "source_name_ambiguous"])
def test_a_choice_that_is_the_users_passes_on_the_reason_and_repair(kind: str) -> None:
    translation = {
        "outcome": "invalid_input",
        "kind": kind,
        "requirement_id": "oda_countries",
        "reason": "the source counts gross flows only.",
        "repair": "pick a source",
        "candidates": [{"spec_id": "spec_other", "label": "ODA net"}],
    }

    [problem] = translation_problems(translation, ("oda",))

    assert problem == {
        "step": "oda",
        "field": "",
        "code": kind,
        "say": "The choice is the user's. the source counts gross flows only. pick a source",
        "fix": [{"spec": "spec_other", "label": "ODA net"}],
    }


def test_each_referral_kind_has_new_words_or_a_kept_shape() -> None:
    for kind in ReferralKind:
        assert (kind.value in KEPT_KINDS) is not (kind.value in WORDS), kind


# The compile issues a `requirement_needs_repair` problem names a change for; any
# other repairable issue says `UNMAPPED_REPAIR`.
_REPAIRED = {
    "country_not_listed",
    "input_shape_unsupported",
    "keys_disjoint",
    "members_not_read",
    "periods_disjoint",
    "rank_axis_required",
    "rank_reduction_required",
    "share_axis_required",
    "share_key_unknown",
    "share_part_outside_whole",
    "unknown_entity",
    "window_outside_period",
}


@pytest.mark.parametrize(
    "constraint",
    sorted(repairable_codes(), key=lambda code: code.value),
    ids=lambda code: code.value,
)
def test_every_repair_a_translation_names_is_said_in_draft_words(
    constraint: CompileIssueCode,
) -> None:
    translation = {
        "outcome": "invalid_input",
        "kind": ReferralKind.REQUIREMENT_NEEDS_REPAIR.value,
        "requirement_id": "oda",
        "reason": "the share divides several members by one total.",
        "constraint": constraint.value,
        "repair": "set the share's `axis`",
    }

    [problem] = translation_problems(translation, ("oda",))

    assert problem["say"].startswith(
        "oda cannot be computed: the share divides several members by one total. To fix, "
    )
    assert (UNMAPPED_REPAIR in problem["say"]) is (constraint.value not in _REPAIRED)
    assert not any(word in problem["say"] for word in _SERVED_WORDS)


def test_every_named_repair_is_one_a_translation_can_name() -> None:
    assert {code.value for code in repairable_codes()} >= _REPAIRED


def test_an_unmapped_code_is_told_apart() -> None:
    [problem] = translation_problems({"outcome": "invalid_input", "code": "new_code"}, ())
    [repair] = translation_problems(
        {"outcome": "invalid_input", "kind": "requirement_needs_repair", "constraint": "new"}, ()
    )

    assert problem["say"].startswith(UNMAPPED)
    assert UNMAPPED_REPAIR in repair["say"]


async def test_a_run_states_how_its_first_plan_landed_and_translates_again() -> None:
    refused = {
        "steps": [
            {"id": "oda", "op": "read", "spec": MALAWI_SPEC},
            {"id": "itself", "op": "share_of", "of": "oda", "per": "oda", "how": "share"},
            {"id": "top", "op": "top_n", "of": "itself", "by": "donor", "ask": [0]},
        ]
    }
    run, _ = await run_minimal([[("plan", refused)], [("plan", MALAWI_PROGRAM)]])

    first = run.fields["proposals"][0]
    assert (run.stop_reason, run.compiled, run.plan_calls) == ("accepted", True, 2), first
    assert first["code"] is not None and first["outcome"] != "ok"
    assert (run.first_outcome, run.first_refusal) == (first["outcome"], first["code"])
    assert run.fields["first_proposal"] == {"outcome": first["outcome"], "code": first["code"]}
    assert run.draft_s is not None and 0 < run.draft_s <= run.wall_s
    assert run.budget_closed is None
    surface = entry.recorded_surface(
        recordings.load_recording(MALAWI), schemas=await validate.tool_schemas()
    )
    task = next(task for task in recordings.load_tasks() if task.id == MALAWI)
    again = await entry.translate_snapshot(run.snapshot, task=task, surface=surface.translation)
    assert again.compiled is True


def _http_503(translate: Any, call: Any) -> Awaitable[dict[str, object]]:
    async def answer() -> dict[str, object]:
        request = httpx.Request("POST", "https://dev.example/mcp")
        raise httpx.HTTPStatusError(
            "503", request=request, response=httpx.Response(503, request=request)
        )

    return answer()


def _hang(translate: Any, call: Any) -> Awaitable[dict[str, object]]:
    async def answer() -> dict[str, object]:
        await asyncio.sleep(60)
        raise AssertionError("the entry's time limit cancels this translation")

    return answer()


async def _compiled_then_raises(translate: Any, call: Any) -> dict[str, object]:
    await translate(call)
    raise RuntimeError("the answer was lost")


@pytest.mark.parametrize(
    ("step", "error"),
    [
        (_http_503, "HTTPStatusError: 503"),
        (_hang, entry.TRANSLATION_CANCELLED),
        (_compiled_then_raises, "RuntimeError: the answer was lost"),
    ],
    ids=["raised", "cancelled", "raised-after-saving"],
)
async def test_a_translation_that_raises_leaves_its_plan_to_the_translate_stage(
    monkeypatch: pytest.MonkeyPatch, step: Translating, error: str
) -> None:
    """`run.py` translates a plan again from its snapshot when its translation raised
    or was cancelled and the entry ended with no error of its own
    (`translation_faulted`); an entry error is the arm's loss instead."""
    _scripted_translation(monkeypatch, [step])

    run, _ = await run_minimal([[("plan", MALAWI_PROGRAM)]], timeout_s=3.0)

    assert (run.error, run.exception, run.stop_reason) == (None, None, "accepted")
    assert run.accepted and run.compiled is None and run.translation is None
    assert run.translation_error == error
    assert run.snapshot is not None and run.plan is not None
    # The plan as the translation read it, whatever the translation saved before it
    # raised.
    assert Plan.model_validate(run.plan).workflow is None
    assert run.plan_calls == 1 and run.fields["proposals"][0]["outcome"] == "ok"
    surface = entry.recorded_surface(
        recordings.load_recording(MALAWI), schemas=await validate.tool_schemas()
    )
    task = next(task for task in recordings.load_tasks() if task.id == MALAWI)
    again = await entry.translate_snapshot(run.snapshot, task=task, surface=surface.translation)
    assert again.compiled is True


def _transient(translate: Any, call: Any) -> Awaitable[dict[str, object]]:
    async def answer() -> dict[str, object]:
        return {
            "outcome": "transient",
            "kind": "discovery_unavailable",
            "requirement_id": "oda",
            "reason": "data-mcp did not answer",
        }

    return answer()


def _failed_call(translate: Any, call: Any) -> Awaitable[dict[str, object]]:
    async def answer() -> dict[str, object]:
        # What the fault watch keeps for a call to dev that raised.
        _WATCHES[-1].faults.append({"kind": "transport_failure", "detail": "search: 503"})
        return await _refused(translate, call)

    return answer()


# The translation surfaces of the scripted runs, newest last.
_WATCHES: list[Any] = []


def _watch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Note each translation surface of the entry in `_WATCHES`."""
    built = minimal_entry._Translation

    def watching(surface: Any) -> Any:
        _WATCHES.append(surface)
        return built(surface)

    monkeypatch.setattr(minimal_entry, "_Translation", watching)


@pytest.mark.parametrize("first", [_transient, _failed_call], ids=["outcome", "watched-call"])
async def test_a_fault_in_a_translation_before_the_last_is_the_drafts(
    monkeypatch: pytest.MonkeyPatch, first: Translating
) -> None:
    """The model read the answer of a translation before the last and drafted again,
    so a fault dev did that translation shaped the draft and voids the attempt
    (`attribution.observed_fault` over the draft's faults, `attribution.stage_faults`);
    the last translation's faults alone are the translate stage's."""
    _scripted_translation(monkeypatch, [first, _real])
    _watch(monkeypatch)

    run, _ = await run_minimal(
        [[("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]], watched=True
    )

    assert (run.stop_reason, run.plan_calls, run.compiled) == ("accepted", 2, True)
    faults = attribution.stage_faults(
        run.faults, draft=[], translate=[{"kind": "x", "detail": "y"}]
    )
    assert faults["translate"] == []
    assert attribution.observed_fault(faults=faults["draft"])


async def test_a_run_cut_off_by_the_time_limit_keeps_its_plan_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _scripted_translation(monkeypatch, [_refused, _hang])

    run, _ = await run_minimal(
        [[("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]], timeout_s=3.0
    )

    assert run.plan_calls == 2
    assert [p["outcome"] for p in run.fields["proposals"]] == ["ok", "ok"]
    assert run.fields["problems_by_code"] == {"no_data": 1}
    assert run.first_outcome == "ok"


async def test_the_entrys_time_includes_the_hand_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """As a served turn's (`minimal_entry.served_run`), the clock starts before `plan_start`."""
    opened = minimal_entry.plan_start

    class Slow:
        async def run(self, ctx: Any, inputs: Any) -> Any:
            await asyncio.sleep(0.3)
            return await opened.run(ctx, inputs)

    monkeypatch.setattr(minimal_entry, "plan_start", Slow())

    run, _ = await run_minimal([[("plan", MALAWI_PROGRAM)]])

    assert run.draft_s >= 0.3 and run.wall_s >= 0.3


async def test_draft_and_translation_seconds_add_up_to_the_final_translations_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The entry reads `time.perf_counter`; a fake clock that moves only inside a
    # scripted translation makes every stage time exact, whatever the load.
    now = 100.0

    class FakeTime:
        @staticmethod
        def perf_counter() -> float:
            return now

    monkeypatch.setattr(minimal_entry, "time", FakeTime)

    def slow(then: Translating, *, seconds: float) -> Translating:
        async def step(translate: Any, call: Any) -> dict[str, object]:
            nonlocal now
            now += seconds
            return await then(translate, call)

        return step

    taken = _scripted_translation(
        monkeypatch,
        [slow(_refused, seconds=0.25), slow(_refused, seconds=0.5), slow(_real, seconds=1.0)],
    )

    run, _ = await run_minimal([[("plan", MALAWI_PROGRAM)]] * 3)

    assert (run.stop_reason, run.plan_calls, len(taken)) == ("accepted", 3, 3)
    # The last translation alone is the translate stage's; the two before it are the
    # draft's.
    assert run.translation_s == 1.0
    assert run.draft_s == 0.75
    assert run.wall_s == 1.75


async def test_a_run_ending_on_a_failed_plan_call_holds_no_earlier_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No plan stands, so every translation the run made is the draft's: the faults dev
    did the first are the draft's, and none is the translate stage's."""
    _scripted_translation(monkeypatch, [_failed_call])
    _watch(monkeypatch)
    unlowered = {"steps": [{"id": "top", "op": "top_n", "of": "nowhere", "by": "donor"}]}

    run, _ = await run_minimal(
        [[("plan", MALAWI_PROGRAM)], [("plan", unlowered)], [("plan", unlowered)]], watched=True
    )

    assert (run.stop_reason, run.plan_calls) == ("plan_not_compiled", 3)
    assert (run.accepted, run.plan, run.snapshot) == (False, None, None)
    assert (run.translation, run.translation_s, run.compiled) == (None, None, None)
    assert run.faults["translate"] == []
    assert [fault["kind"] for fault in run.faults["draft"]] == ["transport_failure"]


def _missing_then_refused(translate: Any, call: Any) -> Awaitable[dict[str, object]]:
    async def answer() -> dict[str, object]:
        # What the recorded surface keeps for a call it holds no answer to.
        _WATCHES[-1].misses.append("resolve_entities: Malawi")
        return await _refused(translate, call)

    return answer()


async def test_a_translation_before_the_last_leaves_its_misses_out_of_the_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _scripted_translation(monkeypatch, [_missing_then_refused, _real])
    _watch(monkeypatch)

    run, _ = await run_minimal([[("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]])

    assert (run.stop_reason, run.translation_misses, run.compiled) == ("accepted", [], True)


async def test_unasked_units_count_the_models_reads_apart_from_the_plan() -> None:
    """The model's read states no unit; lowering writes the reading's current US
    dollars on the dataset requirement, and the summary counts each apart, as on a task
    whose question names no unit."""
    task_id = "comparison-uganda-health-education-aid"
    task = next(task for task in recordings.load_tasks() if task.id == task_id)
    program = {
        "reads": [{"id": "health", "spec": "spec_c939f71122b74bcc420f57a2555dda4c"}],
        "steps": [{"id": "total", "op": "aggregate", "of": "health", "ask": [0]}],
    }
    run, _ = await run_minimal([[("plan", program)]], task_id=task_id)
    record = run_types.entry_record(
        task=task,
        run=run,
        arm="baseline",
        rep=1,
        model="m",
        revision="r",
        experiment="e",
        treatment={},
    )

    reduced = summarise.reduce_run(record, task.model_copy(update={"unit_asked": False}))

    assert (reduced.unit_said, reduced.reads_said) == (0, 1)
    assert (reduced.unit_stated, reduced.datasets) == (1, 1)


async def test_each_plan_call_has_its_entry_among_the_proposals() -> None:
    unlowered = {"steps": [{"id": "top", "op": "top_n", "of": "nowhere", "by": "donor"}]}

    run, _ = await run_minimal([[("plan", unlowered)], [("plan", MALAWI_PROGRAM)]])

    # A call lowering refused stands as admission's refusal of its arguments would.
    first, second = run.fields["proposals"]
    assert first == {
        "outcome": "invalid_input",
        "code": "unknown_step",
        "message": "no earlier step 'nowhere'",
        "kinds": [],
        "args": {},
    }
    assert second["outcome"] == "ok"
    assert (run.plan_calls, run.first_outcome, run.first_refusal) == (
        2,
        "invalid_input",
        "unknown_step",
    )
    assert run.fields["first_proposal"] == {"outcome": "invalid_input", "code": "unknown_step"}
    # The record's readers take a call refused before admission.
    task = next(task for task in recordings.load_tasks() if task.id == MALAWI)
    assert not task.unit_asked
    record = run_types.entry_record(
        task=task,
        run=run,
        arm="baseline",
        rep=1,
        model="m",
        revision="r",
        experiment="e",
        treatment={},
    )
    reduced = summarise.reduce_run(record, task)
    assert (reduced.proposals, reduced.first_code, reduced.datasets) == (2, "unknown_step", 0)
    # A call cut off before it answered has no entry to read.
    cut_off = summarise.reduce_run({**record, "proposals": [None], "first_proposal": None}, task)
    assert (cut_off.proposals, cut_off.first_code, cut_off.datasets) == (1, None, 0)
    # A run cut off in its last call scores its last proposal's kinds.
    ending = {"plan_kinds": None, "proposals": [*record["proposals"][1:], None]}
    assert summarise._plan_kinds(ending) == {"dataset", "rank"}


async def test_a_refused_change_removing_an_ask_records_no_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A change removing an ask goes as a patch of the prior plan, which the state holds
    while it is translated; a run whose patches all refuse records no plan."""
    _scripted_translation(monkeypatch, [_refused] * 3)
    task_id = "amend-plan-comparison-uganda-health-education-aid"
    program = await base_program(task_id)
    program["removed_asks"] = [1]

    run, _ = await run_minimal([[("plan", program)]] * 3, task_id=task_id)

    assert (run.stop_reason, run.plan_calls) == ("plan_not_compiled", 3)
    assert (run.accepted, run.plan, run.snapshot, run.translation) == (False, None, None, None)
    assert run.fields["plan_kinds"] is None


async def test_a_session_state_the_store_refuses_leaves_the_plan_untranslated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As the entry's (`minimal_entry._Translation`): the plan stands, and is not
    translated, since it could not be translated again."""
    propose = planner_tools.propose_and_translate

    async def unstorable(call: Any, *args: Any, **kwargs: Any) -> dict[str, object]:
        call.state["eval:unstorable"] = float("nan")
        return await propose(call, *args, **kwargs)

    monkeypatch.setattr(planner_tools, "propose_and_translate", unstorable)

    run, _ = await run_minimal([[("plan", MALAWI_PROGRAM)]])

    assert (run.stop_reason, run.accepted, run.compiled) == ("accepted", True, None)
    assert run.translation_error.startswith("the session state is not storable: ")
    assert (run.snapshot, run.translation) == (None, None)
    assert run.plan is not None and run.plan_calls == 1


async def test_a_compiled_plan_the_execution_gate_holds_says_the_gates_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    propose = planner_tools.propose_and_translate

    async def gated(*args: Any, **kwargs: Any) -> dict[str, object]:
        answer = dict(await propose(*args, **kwargs))
        if answer.pop("summary", None) is not None:
            answer["submission"] = planner_tools.problem(
                ProblemCode.REFERRAL_PENDING,
                "The translator referred this plan back.",
                outcome=Outcome.REFUSED,
            )
        return answer

    monkeypatch.setattr(planner_tools, "propose_and_translate", gated)

    _, model = await run_minimal([[("plan", MALAWI_PROGRAM)], []])

    (answer,) = _answers(model.requests[1])
    assert [p["code"] for p in answer["problems"]] == ["referral_pending"]
    assert answer["problems"][0]["say"] == WORDS["referral_pending"]
