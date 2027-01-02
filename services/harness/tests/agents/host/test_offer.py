"""Going on with the asks that can be planned, once the user agrees, when a planner entry ends
without a plan (`harness.agents.planner.offer`)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.upstream import resolution
from evals.planner_entry import entry, recordings
from harness.agents.host.answers import said
from harness.agents.planner import run as minimal_agent
from harness.agents.planner.call import Step as SessionStep
from harness.agents.planner.draft.model import Draft, note_name_referral, note_step
from harness.agents.planner.offer import (
    GO_ON,
    OFFER_SLOT,
    STALE_NOTE,
    STOP,
    left_out_words,
)
from harness.agents.planner.prompt.choices import choice_question, choices, unasked, with_picks
from harness.agents.planner.run import note_answer
from harness.agents.planner.tools import AcceptedAsk
from harness.cards.plan_card.sentence_tables import referral_reason
from harness.cards.plan_card.steps import step_rows
from harness.graph.nodes.plan_done import plan_done_node
from harness.graph.nodes.planning import plan_start
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.pipeline.translation.referral import ReferralKind
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    FilterRequirement,
    members_named,
)
from harness.plan.model.text import MAX_ASK_CHARS
from harness.plan.state.plan_slots import ASKS_SLOT
from harness.studio.translate.pauses import pause_frames
from harness.studio.translate.questions import planner_question
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.conversation.state import ConversationState
from harness.turn.events import Paused, pause_state
from harness.turn.node import Next, Pause
from harness.turn.slots.keys import APPROVE_PAUSE, ORCHESTRATOR_LEFT_ASKS_SLOT
from harness.wire.frames import PlanProposed

from ...support.agents.minimal_planner import _Turn

# A reading open on the donor side: what each donor gave Kenya, year by year.
_TASK = "rank-donor-each-year-kenya"
_TOTAL, _GAP, _CHANGE = (
    "The total given each year",
    "How the gap to the largest donor changed",
    "The change in the total from 2018 to 2022",
)
_ASKS = [_TOTAL, _GAP, _CHANGE]
_WHY = "the plan drafted for this has no step that works it out"
# The recorded dataset in constant prices, which a plan comparing its years reads.
_CONSTANT_PRICES = "spec_0ca8c5b3eb8a608fb31c374b0ea6d12b"


def _steps(*, total: int | None = 0, gap: int | None = 1, change: int | None = 2) -> dict[str, Any]:
    """A program of a total, the change of a gap, which nothing computes, and the change of
    the total, each marked with the ask it answers."""
    [spec] = {
        word
        for word in str(recordings.load_recording(_TASK)).replace("'", " ").split()
        if word.startswith("spec_af1bf0f") and len(word) == 37
    }
    over = {"op": "change_over", "change": "absolute", "from": "2018", "to": "2022"}

    def ask(number: int | None) -> dict[str, Any]:
        return {} if number is None else {"ask": [number]}

    return {
        "steps": [
            {"id": "oda", "op": "read", "spec": spec},
            {"id": "total", "op": "aggregate", "of": "oda", **ask(total)},
            {"id": "peak", "op": "aggregate", "of": "oda", "how": "max"},
            {"id": "gap", "op": "compare", "of": "total", "with": "peak"},
            {"id": "gap_change", "of": "gap", **over, **ask(gap)},
            {"id": "change", "of": "total", **over, **ask(change)},
        ]
    }


def _sound() -> dict[str, Any]:
    """The program for the total and its change alone."""
    steps = _steps(change=1)["steps"]
    return {"steps": [step for step in steps if step["id"] in ("oda", "total", "change")]}


def _caveats(turn: _Turn, card: Next) -> list[str]:
    """The caveats of the plan card the user is shown for `card`."""
    pause = Paused(APPROVE_PAUSE, "int_1", 1, card.output, state=pause_state(turn.state))
    frames = pause_frames(ConversationState(conversation_id="conv_1"), pause, surface_recorder=None)
    [shown] = [frame for frame in frames if isinstance(frame, PlanProposed)]
    return shown.caveats


async def _turn(*programs: dict[str, Any], asks: list[str] = _ASKS) -> _Turn:
    """A turn whose planner sends `programs`, one to a generation, for `asks`."""
    turn = await _Turn.open(_TASK)
    breakdowns = [{"ask": number, "over": ["donor"]} for number in range(len(asks))]
    call = {"brief": turn.task.question, "asks": asks, "ask_breakdowns": breakdowns}
    await plan_start.run(turn.ctx, call)
    await turn.script([[("plan", program)] for program in programs])
    return turn


def _pick(option: str) -> dict[str, Any]:
    return {"answers": {"q1": {"kind": "option", "spec_id": option}}}


async def _offered() -> tuple[_Turn, Pause]:
    turn = await _turn(*[_steps()] * minimal_agent.MAX_PLAN_CALLS)
    paused = await turn.run()
    assert isinstance(paused, Pause)
    return turn, paused


async def test_a_yes_puts_the_sound_part_on_the_card_with_no_model_call() -> None:
    """Every later version of the card says what was left out too."""
    turn, paused = await _offered()

    question = planner_question(paused.payload)
    assert question.question == (
        f'"{_GAP}" cannot be planned: {_WHY}. Go on with "{_TOTAL}" and "{_CHANGE}" only?'
    )
    assert [(option.id, option.label) for option in question.options or ()] == [
        (GO_ON, "Go on with the other 2 parts"),
        (STOP, "Do not go on without it"),
    ]
    assert not turn.state.get("plan")

    done = await turn.resume({}, _pick(GO_ON))

    assert isinstance(done, Next) and done.label == "ok"
    assert len(turn.model.requests) == minimal_agent.MAX_PLAN_CALLS
    plan = Plan.model_validate_json(turn.state["plan"])
    assert plan.asks == (_TOTAL, _CHANGE)
    assert {step for answer in plan.answered for step in answer.outputs} == {"total", "change"}
    said = _caveats(turn, done)
    assert said[0] == f'"{_GAP}" cannot be planned: {_WHY}.'
    assert "refusal_note" not in done.output

    done_node = plan_done_node(executor=None, run_ledger=None)  # ty: ignore[invalid-argument-type]
    handed = await done_node.run(turn.ctx, {})
    assert isinstance(handed, Next)
    assert handed.output["body"]["asks_left_out"] == [
        {"ask": _GAP, "reason": _WHY, "could_be_planned": False}
    ]

    await turn.script([[("plan", _sound())]])
    amended = await turn.run(
        {"plan": plan.model_dump(mode="json"), "answer": {"amendment": "Start it in 2018."}}
    )
    assert isinstance(amended, Next) and amended.label == "ok"
    assert amended.output["version"] == 2
    assert _caveats(turn, amended) == said

    # A step for the ask that fails in every draft leaves the plan and what it left out.
    failing = [[("plan", _steps(gap=2, change=1))]] * minimal_agent.MAX_PLAN_CALLS
    await turn.script(failing)
    held = turn.state["plan"]
    await turn.run({"plan": json.loads(held), "answer": {"amendment": "Add the gap."}})
    assert turn.state["plan"] == held
    assert [left["ask"] for left in ORCHESTRATOR_LEFT_ASKS_SLOT.read(turn.state)] == [_GAP]
    assert ASKS_SLOT.read(turn.state) == (_TOTAL, _CHANGE)

    # The change brings the ask back, in a step marked with its number in the brief.
    assert f"\n2. {_GAP}" in turn.brief()
    again = _sound()
    again["steps"].append({"id": "peak", "op": "aggregate", "of": "oda", "how": "max", "ask": [2]})
    await turn.script([[("plan", again)]])
    changed = {"plan": json.loads(turn.state["plan"]), "answer": {"amendment": "Add the gap."}}
    restored = await turn.run(changed)
    assert isinstance(restored, Next) and restored.label == "ok"
    assert Plan.model_validate_json(turn.state["plan"]).asks == (_TOTAL, _CHANGE, _GAP)
    assert _caveats(turn, restored) == said[1:]
    handed = await done_node.run(turn.ctx, {})
    assert isinstance(handed, Next) and "asks_left_out" not in handed.output["body"]


async def test_a_part_the_plan_call_leaves_out_is_on_every_card_until_a_plan_answers_it() -> None:
    """A later call's statement takes the place of the one before, and a call given back after a
    stop, which states none, keeps it."""
    turn = await _turn(_sound(), asks=[_TOTAL, _CHANGE])
    nurses = {"ask": "How many nurses were hired", "reason": "search found no data for nurses"}
    gap = {"ask": _GAP, "reason": _WHY}

    async def call(**stated: Any) -> None:
        asks = {"asks": [_TOTAL, _CHANGE], "ask_breakdowns": [{"ask": 0, "over": ["donor"]}]}
        await plan_start.run(turn.ctx, {"brief": turn.task.question, **asks, **stated})

    async def card(node_input: dict[str, Any], program: dict[str, Any]) -> list[str]:
        await turn.script([[("plan", program)]])
        done = await turn.run(node_input)
        assert isinstance(done, Next) and done.label == "ok"
        return _caveats(turn, done)

    await call(left_out=[nurses, gap])
    first = await card({}, _sound())
    assert first[:2] == [
        '"How many nurses were hired" cannot be planned: search found no data for nurses.',
        f'"{_GAP}" cannot be planned: {_WHY}.',
    ]
    change = {"plan": json.loads(turn.state["plan"]), "answer": {"amendment": "Start in 2018."}}
    assert await card(change, _sound()) == first

    await call(left_out=None)
    assert await card({}, _sound()) == first
    await call(left_out=[gap])
    assert await card({}, _sound()) == first[1:]

    answered = _sound()
    answered["steps"].append(
        {"id": "peak", "op": "aggregate", "of": "oda", "how": "max", "ask": [2]}
    )
    assert await card({}, answered) == first[2:]


async def test_a_part_that_answers_every_ask_is_the_plan_with_no_question() -> None:
    """The step nothing computes serves no ask, so nothing is left out."""
    asks = [_TOTAL, _CHANGE]
    turn = await _turn(*[_steps(gap=None, change=1)] * minimal_agent.MAX_PLAN_CALLS, asks=asks)

    done = await turn.run()

    assert isinstance(done, Next) and done.label == "ok"
    assert Plan.model_validate_json(turn.state["plan"]).asks == tuple(asks)
    assert not ORCHESTRATOR_LEFT_ASKS_SLOT.read(turn.state)
    assert OFFER_SLOT.read(turn.state) is None


@pytest.mark.parametrize("answer", [_pick(STOP), {}], ids=["no", "unanswered"])
async def test_any_other_answer_ends_on_the_refusal_and_offers_no_more(
    answer: dict[str, Any],
) -> None:
    turn, _ = await _offered()

    done = await turn.resume({}, answer)

    assert isinstance(done, Next) and done.label == "refused"
    # The plan call is not given back, so no later plan holds what they declined.
    assert done.output["final"] is True
    assert [said["could_be_planned"] for said in done.output["asks_planned"]] == [True, False, True]
    assert not turn.state.get("plan")
    assert list(ASKS_SLOT.read(turn.state)) == _ASKS

    await turn.script([[("plan", _steps())]] * minimal_agent.MAX_PLAN_CALLS)
    again = await turn.run()
    assert isinstance(again, Next) and again.label == "refused"


@pytest.mark.parametrize("changed", ["asks", "draft-vocabulary"])
async def test_an_offer_that_no_longer_stands_says_so_and_plans_again(changed: str) -> None:
    turn, _ = await _offered()
    held = OFFER_SLOT.read(turn.state)
    assert held is not None
    asked = _GAP
    if changed == "asks":
        asked = "Which donor gave most"
        ASKS_SLOT.write(turn.state, [_TOTAL, asked, _CHANGE])
    else:
        steps = [{**step, "op": "retired_op"} for step in held["draft"]["steps"]]
        OFFER_SLOT.write(turn.state, {**held, "draft": {"steps": steps}})
    await turn.script([[("plan", _steps())]] * minimal_agent.MAX_PLAN_CALLS)

    again = await turn.resume({}, _pick(GO_ON))

    assert isinstance(again, Pause)
    assert len(turn.model.requests) == minimal_agent.MAX_PLAN_CALLS
    assert again.message.startswith(f'{STALE_NOTE} "{asked}" cannot be planned')
    assert not turn.state.get("plan")


async def test_the_draft_that_settles_most_asks_is_offered() -> None:
    """The last draft drops an ask the two before it settle, so the latest of those is offered."""
    turn = await _turn(_steps(), _steps(), _steps(change=None))

    paused = await turn.run()

    assert isinstance(paused, Pause)
    held = OFFER_SLOT.read(turn.state)
    assert held is not None and held["asks"] == [0, 2]


@pytest.mark.parametrize("entry", ["amendment", "none-sound", "no-time-left"])
async def test_no_offer_is_made(entry: str) -> None:
    amending = entry == "amendment"
    asks = [_GAP] if entry == "none-sound" else _ASKS
    program = _steps(total=None, gap=0, change=None) if entry == "none-sound" else _steps()
    turn = await _turn(*[program] * minimal_agent.MAX_PLAN_CALLS, asks=asks)
    node_input = {"plan": {}, "answer": {"amendment": "Add the gap."}} if amending else {}

    # The last draft takes the last model call the turn allows.
    calls = minimal_agent.MAX_PLAN_CALLS if entry == "no-time-left" else 10
    budget = TurnBudget(model_time_s=90, model_calls_max=calls, wall_s=600, first_chunk_s=12)
    token = current_turn_budget.set(budget)
    try:
        done = await turn.run(node_input)
    finally:
        current_turn_budget.reset(token)

    assert isinstance(done, Next) and done.label == "refused"
    assert OFFER_SLOT.read(turn.state) is None
    if entry == "none-sound":
        [said] = done.output["asks_planned"]
        assert not said["could_be_planned"] and said["reason"]


def _refusing(step: str) -> Any:
    async def refuse(call: Any) -> dict[str, object]:
        del call
        return {
            "outcome": "invalid_input",
            "kind": "requirement_needs_repair",
            "reason": "the period cannot be read",
            "requirement_id": step,
            "constraint": "periods_disjoint",
        }

    return refuse


async def test_a_part_that_no_longer_compiles_after_a_yes_ends_refused_naming_it() -> None:
    turn, _ = await _offered()
    assert turn.adapter is not None
    turn.adapter._translate = _refusing("change")

    done = await turn.resume({}, _pick(GO_ON))

    assert isinstance(done, Next) and done.label == "refused"
    assert [said["could_be_planned"] for said in done.output["asks_planned"]] == [
        True,
        False,
        False,
    ]
    assert len(turn.model.requests) == minimal_agent.MAX_PLAN_CALLS
    assert not turn.state.get("plan") and not ORCHESTRATOR_LEFT_ASKS_SLOT.read(turn.state)
    assert list(ASKS_SLOT.read(turn.state)) == _ASKS


async def _over_budget(call: Any) -> dict[str, object]:
    """A referral about the whole plan, which names no requirement."""
    del call
    kind = "discovery_budget_exhausted"
    return {"outcome": "invalid_input", "kind": kind, "reason": "too many reads"}


@pytest.mark.parametrize(
    ("refuse", "why"),
    [
        (_refusing("change"), "the figures being compared"),
        (_over_budget, "the request asks for more data at once than one plan can look up"),
    ],
    ids=["names-its-step", "names-no-step"],
)
async def test_an_ask_that_does_not_compile_is_left_out_of_the_offer(refuse: Any, why: str) -> None:
    """The change of the total fails in translation, in a draft that admission takes whole, so
    the total alone is offered."""
    turn = await _turn(*[_sound()] * minimal_agent.MAX_PLAN_CALLS, asks=[_TOTAL, _CHANGE])
    assert turn.adapter is not None
    translate = turn.adapter._translate

    async def translating(call: Any) -> dict[str, object]:
        plan = json.loads(call.state["planner:plan"])
        held = {requirement["id"] for requirement in plan["evidence_requirements"]}
        return await (refuse if "change" in held else translate)(call)

    turn.adapter._translate = translating

    paused = await turn.run()

    assert isinstance(paused, Pause)
    assert f'"{_CHANGE}" cannot be planned: {why}' in paused.message
    assert paused.message.endswith(f'Go on with "{_TOTAL}" only?')


_NAMED = "Northland"
_WITHOUT = f"The total each year without {_NAMED}"


@pytest.fixture
def _several_northlands(monkeypatch: pytest.MonkeyPatch) -> None:
    """The graph finds two donors under `_NAMED`."""
    resolve = entry.TranslationCalls.resolve_entities
    found = resolution.Ambiguous(
        candidates=[
            resolution.AmbiguousCandidate(dcid=dcid, name=name, entity_type="country")
            for dcid, name in (("country/FRA", "North Land"), ("country/GBR", "Northern Land"))
        ]
    )

    async def resolving(self: Any, scope: Mapping[str, Sequence[str]]) -> dict[str, Any]:
        known = {role: [n for n in names if n != _NAMED] for role, names in scope.items()}
        answered = await resolve(self, known)
        return {
            role: answered[role] | ({_NAMED: found} if _NAMED in names else {})
            for role, names in scope.items()
        }

    monkeypatch.setattr(entry.TranslationCalls, "resolve_entities", resolving)


def _without_named() -> dict[str, Any]:
    """`_steps`, its total leaving out `_NAMED`."""
    program = _steps()
    for step in program["steps"]:
        if step["id"] == "total":
            step["without"] = [{"name": _NAMED, "role": "donor"}]
    return program


def _left_out_refs(plan: Plan) -> tuple[list[tuple[str, str | None]], list[Any]]:
    """The name and node of each member the sum of `plan` leaves out, and the refs its
    compiled step sends."""
    assert plan.workflow is not None
    [total] = [step for step in plan.evidence_requirements if step.id == "total"]
    assert isinstance(total, AggregateRequirement)
    [sent] = [step.args["leave_out"] for step in plan.workflow.steps if "leave_out" in step.args]
    return [(one.name, one.dcid) for one in total.without], sent


@pytest.mark.usefixtures("_several_northlands")
@pytest.mark.parametrize(
    ("picked", "refs"),
    [(1, ["country/GBR"]), (2, ["country/FRA", "country/GBR"])],
    ids=["one", "all"],
)
async def test_a_name_left_out_is_asked_before_the_offer_and_the_pick_stays_in_the_plan(
    picked: int, refs: list[str]
) -> None:
    asks = [_WITHOUT, _GAP, _CHANGE]
    programs = [_without_named()] * minimal_agent.MAX_PLAN_CALLS
    turn = await _turn(*programs, asks=asks)

    first = await turn.run()

    assert isinstance(first, Pause)
    asked = planner_question(first.payload)
    assert _NAMED in asked.question and "cannot be planned" not in asked.question
    picks = [option.id for option in asked.options or ()]
    assert [str(pick).split("|")[3:] for pick in picks] == [
        ["country/FRA"],
        ["country/GBR"],
        ["country/FRA", "country/GBR"],
    ]
    assert [option.label for option in asked.options or ()][
        2
    ] == "Both: North Land and Northern Land"

    await turn.script([[("plan", program)] for program in programs])
    second = await turn.resume({}, _pick(str(picks[picked])))

    assert isinstance(second, Pause)
    # The model drafts the name it was asked about, whose nodes the server writes.
    assert f'name it "{_NAMED}" in the program' in turn.brief()
    offered = planner_question(second.payload)
    assert [option.id for option in offered.options or ()] == [GO_ON, STOP]
    assert offered.question.endswith(f'Go on with "{_WITHOUT}" and "{_CHANGE}" only?')

    done = await turn.resume({}, _pick(GO_ON))

    assert isinstance(done, Next) and done.label == "ok"
    assert len(turn.model.requests) == minimal_agent.MAX_PLAN_CALLS
    plan = Plan.model_validate_json(turn.state["plan"])
    settled = ([(_NAMED, ref) for ref in refs], [{"column": "origin", "values": refs}])
    assert _left_out_refs(plan) == settled
    # The name is the user's own wherever the sum is named, and its step says who it is.
    rows = {row["id"]: row for row in step_rows(plan)}
    assert rows["total"]["label"].count(_NAMED) == 1
    assert ("North Land and Northern Land" in rows["total"]["description"]) is (len(refs) > 1)

    # A change of the plan states the name alone again, and the pick stands.
    program = _without_named()
    program["steps"] = [
        step | ({"ask": [1]} if step["id"] == "change" else {})
        for step in program["steps"]
        if step["id"] in ("oda", "total", "change")
    ]
    await turn.script([[("plan", program)]])
    amended = await turn.run(
        {"plan": json.loads(turn.state["plan"]), "answer": {"amendment": "Start it in 2018."}}
    )
    assert isinstance(amended, Next) and amended.label == "ok"
    assert _left_out_refs(Plan.model_validate_json(turn.state["plan"])) == settled


@pytest.mark.usefixtures("_several_northlands")
@pytest.mark.parametrize("kept", [False, True], ids=["left-out", "kept-by-a-filter-too"])
async def test_a_pick_of_a_name_left_out_settles_it_for_the_next_draft(kept: bool) -> None:
    """The planner asks which donor is meant itself, and its next draft, which states the
    name alone, compiles on the pick. The user is offered all of them at once, whatever the
    planner's options are, and a filter that keeps the name keeps the donors they picked."""
    program = _without_named()
    program["steps"] = [step for step in program["steps"] if step["id"] in ("oda", "total")]
    if kept:
        program["steps"].append(
            {"id": "alone", "op": "filter", "of": "oda", "keep": [_NAMED], "ask": [0]}
        )
    turn = await _turn(program, asks=[_WITHOUT])
    options = [
        {"spec_id": f"total|donor|{_NAMED}|{ref}", "label": ref}
        for ref in ("country/FRA", "country/GBR")
    ]
    question = {"question": "Which one?", "options": options, "multi_select": True}
    await turn.script([[("plan", program)], [("ask_user", {"questions": [question]})]])
    paused = await turn.run()
    assert isinstance(paused, Pause)
    offered = [str(option.id) for option in planner_question(paused.payload).options or ()]
    both = f"total|donor|{_NAMED}|country/FRA|country/GBR"
    assert offered == [*(each["spec_id"] for each in options), both]

    await turn.script([[("plan", program)]])
    done = await turn.resume({}, _pick(offered[-1]))

    assert isinstance(done, Next) and done.label == "ok"
    refs = ["country/FRA", "country/GBR"]
    plan = Plan.model_validate_json(turn.state["plan"])
    named, sent = _left_out_refs(plan)
    assert named == [(_NAMED, ref) for ref in refs]
    assert sent == [{"column": "origin", "values": refs}]
    filtered = [
        one.dcid
        for step in plan.evidence_requirements
        if isinstance(step, FilterRequirement)
        for one in members_named(step)
    ]
    assert filtered == (refs if kept else [])


def test_a_reads_party_picked_is_named_anew() -> None:
    """A read states the party picked for it itself, so its answer says no name to keep."""
    pick = f"oda|donor|{_NAMED}|country/FRA"
    reading = {"entity": {"name": _NAMED, "role": "donor"}, "candidates": []}
    state: dict[str, Any] = {}
    note_name_referral(
        state,
        {
            "kind": "entity_name_ambiguous",
            "requirement_id": "oda",
            "ambiguous_entities": [reading],
        },
    )
    asked = AcceptedAsk("a", {"candidates": [{"spec_id": pick, "label": "France"}]})
    assert said(state, asked, {"kind": "option", "spec_id": pick}) == "France"


@pytest.mark.usefixtures("_several_northlands")
async def test_a_name_the_user_does_not_pick_a_node_for_is_asked_once() -> None:
    programs = [_without_named()] * minimal_agent.MAX_PLAN_CALLS
    turn = await _turn(*programs, asks=[_WITHOUT, _GAP, _CHANGE])
    assert isinstance(await turn.run(), Pause)
    await turn.script([[("plan", program)] for program in programs])

    done = await turn.resume({}, {"answers": {"q1": {"kind": "text", "text": "Neither"}}})

    assert isinstance(done, Next) and done.label == "refused"
    assert not any(said["could_be_planned"] for said in done.output["asks_planned"])


@pytest.mark.parametrize("planned", [True, False], ids=["planned", "refused"])
async def test_a_left_out_ask_put_in_other_words_is_answered_by_the_steps_marked_with_both(
    planned: bool,
) -> None:
    turn = await _turn(asks=[_TOTAL, _CHANGE] if planned else _ASKS)
    number = len(ASKS_SLOT.read(turn.state))
    marks = {"ask": "The total's change", "reason": _WHY, "could_be_planned": False}
    left = [{**marks, "breakdown": None, "across_years": False}]
    ORCHESTRATOR_LEFT_ASKS_SLOT.write(turn.state, left)
    program = _sound() if planned else _steps()
    program["steps"][-1]["ask"].append(number)
    await turn.script([[("plan", program)]] * (1 if planned else minimal_agent.MAX_PLAN_CALLS))

    done = await turn.run()

    if planned:
        assert isinstance(done, Next) and done.label == "ok"
        assert not ORCHESTRATOR_LEFT_ASKS_SLOT.read(turn.state)
        return
    assert isinstance(done, Pause)
    done = await turn.resume({}, _pick(GO_ON))
    assert isinstance(done, Next) and done.label == "ok"
    assert [each["ask"] for each in ORCHESTRATOR_LEFT_ASKS_SLOT.read(turn.state)] == [_GAP]


@pytest.fixture
def _two_sources(monkeypatch: pytest.MonkeyPatch) -> str:
    """Search offers two datasets for any read by measure: the recorded one, whose id this
    gives, and another."""
    [search] = recordings.load_recording(_TASK)["searches"]
    [found] = search["answer"]["parts"]
    spec_id = found["dataset"]["id"]
    assert spec_id == _steps()["steps"][0]["spec"]
    dataset = {key: found[key] for key in ("dataset", "sentence", "names", "coverage")}
    other_id = f"spec_{'0' * 32}"
    other = {**dataset, "dataset": {"id": other_id, "href": f"/v2/datasets/{other_id}"}}
    part = {"index": 0, "status": "candidates", "candidates": [other, dataset]}
    answered = entry.TranslationCalls.call_tool

    async def answering(self: Any, *, op: str, arguments: Mapping[str, object], **rest: Any) -> Any:
        if op != "search":
            return await answered(self, op=op, arguments=arguments, **rest)
        answer = {**search["answer"], "status": "candidates", "parts": [part]}
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: answer})

    monkeypatch.setattr(entry.TranslationCalls, "call_tool", answering)
    return str(spec_id)


@pytest.mark.parametrize("unplanned", [True, False], ids=["beside-a-failed-ask", "every-ask"])
async def test_a_choice_of_datasets_is_put_to_the_user_and_the_pick_reaches_the_plan(
    _two_sources: str, unplanned: bool
) -> None:
    """The planner reads by measure in every draft, before the pick and after it."""
    program = _steps() if unplanned else _sound()
    program["steps"][0] = {
        "id": "oda",
        "op": "read",
        "measure": "official development assistance",
        "who": [{"name": "Kenya", "role": "recipient"}],
        "across": ["donor"],
        "from": "2018",
        "to": "2022",
    }
    drafts = [[("plan", program)]] * minimal_agent.MAX_PLAN_CALLS
    turn = await _turn(asks=_ASKS if unplanned else [_TOTAL, _CHANGE])
    await turn.script(drafts)

    paused = await turn.run()

    assert isinstance(paused, Pause)
    asked = planner_question(paused.payload)
    assert referral_reason(ReferralKind.SOURCE_AMBIGUOUS) in asked.question
    assert [option.id for option in asked.options or ()] == [f"spec_{'0' * 32}", _two_sources]

    await turn.script(drafts)
    done = await turn.resume({}, _pick(_two_sources))
    if unplanned:
        assert isinstance(done, Pause)
        assert planner_question(done.payload).question.startswith(f'"{_GAP}" cannot be planned')
        done = await turn.resume({}, _pick(GO_ON))

    assert isinstance(done, Next) and done.label == "ok"
    plan = Plan.model_validate_json(turn.state["plan"])
    pins = {
        r.source_spec_id for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)
    }
    assert pins == {_CONSTANT_PRICES}


_FOUND = [{"spec_id": "spec_a", "sentence": "Aid", "searched_as": "aid"}]


@pytest.mark.parametrize(
    ("referral", "picked", "read"),
    [
        ({"kind": "pinned_source_not_found", "candidates": _FOUND}, "spec_a", {"spec": "spec_a"}),
        (
            {"kind": "requirement_unmeetable", "source_mismatch": True, "candidates": _FOUND},
            "spec_a",
            {"spec": "spec_a"},
        ),
        (
            {
                "kind": "source_name_ambiguous",
                "ambiguous_sources": [
                    {"text": "WB", "candidates": [{"ref": "dc/s/a", "label": "World Bank IDS"}]}
                ],
            },
            "dc/s/a",
            {"measure": "aid", "source": "World Bank IDS", "who": [{"name": "Congo"}]},
        ),
        (
            {
                "kind": "entity_name_ambiguous",
                "ambiguous_entities": [
                    {
                        "entity": {"name": "Congo", "role": None},
                        "candidates": [{"ref": "c", "label": "Congo [DRC]", "pick": "r|c"}],
                    }
                ],
            },
            "r|c",
            {"measure": "aid", "source": "WB", "who": [{"name": "Congo [DRC]"}]},
        ),
        ({"kind": "no_data", "candidates": [{"sentence": "Aid"}]}, None, None),
        ({"kind": "unsupported_ask"}, None, None),
    ],
    ids=["pin-gone", "source-mismatch", "source-name", "party-name", "no-data", "unsupported"],
)
def test_each_referral_that_lists_options_is_a_choice_and_its_pick_is_stated_on_the_step(
    referral: dict[str, Any], picked: str | None, read: dict[str, Any] | None
) -> None:
    referral = {"requirement_id": "aid", **referral}
    step = {"id": "aid", "op": "read", "measure": "aid", "source": "WB", "who": [{"name": "Congo"}]}
    draft = Draft.model_validate({"steps": [step]})
    state: dict[str, Any] = {}

    choice = unasked(state, referral)

    assert (choice is None) is (picked is None)
    if choice is None:
        return
    args = choice_question(choice)
    note_step(state, SessionStep(kind="call", call_id="q", args=args))
    note_answer(state, "", reply=_pick(str(picked))["answers"]["q1"])
    assert unasked(state, referral) is None
    stated = {"steps": [{"id": "aid", "op": "read", **(read or {})}]}
    assert with_picks(draft, state, referral) == Draft.model_validate(stated)


@pytest.mark.parametrize(
    ("turns", "read", "asks_again"),
    [
        (["spec_a"], "spec_a", False),
        (["spec_a", "spec_b"], "spec_b", False),
        (["spec_a", None], None, True),
        (["spec_a", None, "spec_b"], "spec_b", False),
    ],
    ids=["picked", "picked-again", "amended", "picked-after-the-amendment"],
)
def test_only_a_pick_the_user_has_not_taken_back_is_read(
    turns: list[str | None], read: str | None, asks_again: bool
) -> None:
    """`turns` are the user's picks of the two datasets and, as `None`, an amendment."""
    referral = {
        "kind": "source_ambiguous",
        "requirement_id": "aid",
        "candidates": [
            {"spec_id": spec, "sentence": spec, "searched_as": "aid"}
            for spec in ("spec_a", "spec_b")
        ],
    }
    draft = Draft.model_validate({"steps": [{"id": "aid", "op": "read", "measure": "aid"}]})
    state: dict[str, Any] = {}
    [choice] = choices(referral)
    for pick in turns:
        if pick is None:
            amended = {"result": {"amendment": "No, use the other dataset"}}
            note_step(state, SessionStep(kind="answer", body=amended))
            continue
        note_step(state, SessionStep(kind="call", call_id=pick, args=choice_question(choice)))
        note_answer(state, "", reply=_pick(pick)["answers"]["q1"])

    [step] = with_picks(draft, state, referral).steps
    assert step.spec == read
    assert (unasked(state, referral) is not None) is asks_again


def test_asks_left_out_for_one_reason_share_a_sentence_and_a_sound_one_is_not_said_to_fail() -> (
    None
):
    alike = "A" * (MAX_ASK_CHARS - 1)
    asks = (f"{alike}1", f"{alike}2", "C")
    failed = [{"ask": ask, "reason": "why", "could_be_planned": False} for ask in asks]
    apart = [{"ask": "D", "reason": "apart", "could_be_planned": True}]

    said = left_out_words([*failed[:1], *apart, *failed[1:]])

    first, second = said.split(". ")
    assert first == f'"{asks[0]}", "{asks[1]}", and "C" cannot be planned: why'
    assert second.startswith('"D" is not in this plan') and "cannot" not in second
