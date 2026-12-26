"""Going on with the asks that can be planned, once the user agrees, when a planner entry ends
without a plan (`harness.agents.planner.offer`)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from data_mcp.upstream import resolution
from evals.planner_entry import entry, recordings
from harness.agents.planner import run as minimal_agent
from harness.agents.planner.offer import (
    GO_ON,
    OFFER_SLOT,
    STALE_NOTE,
    STOP,
)
from harness.graph.nodes.plan_done import plan_done_node
from harness.graph.nodes.planning import plan_start
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import AggregateRequirement
from harness.plan.state.plan_slots import ASKS_SLOT
from harness.studio.translate.questions import planner_question
from harness.turn.node import Next, Pause
from harness.turn.slots.keys import ORCHESTRATOR_LEFT_ASKS_SLOT

from ...support.agents.minimal_planner import _Turn

# A reading open on the donor side: what each donor gave Kenya, year by year.
_TASK = "rank-donor-each-year-kenya"
_TOTAL, _GAP, _CHANGE = (
    "The total given each year",
    "How the gap to the largest donor changed",
    "The change in the total from 2018 to 2022",
)
_ASKS = [_TOTAL, _GAP, _CHANGE]
_WHY = "the system cannot calculate further on a comparison or a combined table"


def _steps(*, total: int | None = 0, gap: int = 1, change: int | None = 2) -> dict[str, Any]:
    """A program of a total, the change of a gap, which nothing computes, and the change of
    the total, each marked with the ask it answers."""
    [spec] = {
        word
        for word in str(recordings.load_recording(_TASK)).replace("'", " ").split()
        if word.startswith("spec_d8a6cf4") and len(word) == 37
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
            {"id": "gap_change", "of": "gap", **over, "ask": [gap]},
            {"id": "change", "of": "total", **over, **ask(change)},
        ]
    }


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
    turn, paused = await _offered()

    question = planner_question(paused.payload)
    assert question.question == (
        f'"{_GAP}" cannot be planned: {_WHY}. Go on with "{_TOTAL}" and "{_CHANGE}" only?'
    )
    assert [option.id for option in question.options or ()] == [GO_ON, STOP]
    assert not turn.state.get("plan")

    done = await turn.resume({}, _pick(GO_ON))

    assert isinstance(done, Next) and done.label == "ok"
    assert len(turn.model.requests) == minimal_agent.MAX_PLAN_CALLS
    plan = Plan.model_validate_json(turn.state["plan"])
    assert plan.asks == (_TOTAL, _CHANGE)
    assert {step for answer in plan.answered for step in answer.outputs} == {"total", "change"}
    assert done.output["refusal_note"] == f'"{_GAP}" cannot be planned: {_WHY}.'

    done_node = plan_done_node(executor=None, run_ledger=None)  # ty: ignore[invalid-argument-type]
    handed = await done_node.run(turn.ctx, {})
    assert isinstance(handed, Next)
    assert handed.output["body"]["asks_left_out"] == [{"ask": _GAP, "reason": _WHY}]


@pytest.mark.parametrize("answer", [_pick(STOP), {}], ids=["no", "unanswered"])
async def test_any_other_answer_ends_on_the_refusal_and_offers_no_more(
    answer: dict[str, Any],
) -> None:
    turn, _ = await _offered()

    done = await turn.resume({}, answer)

    assert isinstance(done, Next) and done.label == "refused"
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


@pytest.mark.parametrize("entry", ["amendment", "none-sound"])
async def test_no_offer_is_made(entry: str) -> None:
    amending = entry == "amendment"
    asks = _ASKS if amending else [_GAP]
    program = _steps() if amending else _steps(total=None, gap=0, change=None)
    turn = await _turn(*[program] * minimal_agent.MAX_PLAN_CALLS, asks=asks)
    node_input = {"plan": {}, "answer": {"amendment": "Add the gap."}} if amending else {}

    done = await turn.run(node_input)

    assert isinstance(done, Next) and done.label == "refused"
    assert OFFER_SLOT.read(turn.state) is None
    if not amending:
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


async def test_an_ask_that_does_not_compile_is_left_out_of_the_offer() -> None:
    """The change of the total fails in translation before the question is put, so the total
    alone is offered."""
    turn = await _turn(*[_steps()] * minimal_agent.MAX_PLAN_CALLS)
    assert turn.adapter is not None
    translate, refuse = turn.adapter._translate, _refusing("change")

    async def translating(call: Any) -> dict[str, object]:
        plan = json.loads(call.state["planner:plan"])
        held = {requirement["id"] for requirement in plan["evidence_requirements"]}
        return await (refuse if "change" in held else translate)(call)

    turn.adapter._translate = translating

    paused = await turn.run()

    assert isinstance(paused, Pause)
    assert f'"{_CHANGE}" cannot be planned: the figures being compared' in paused.message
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


@pytest.mark.usefixtures("_several_northlands")
async def test_a_name_left_out_is_asked_before_the_offer_and_the_pick_stays_in_the_plan() -> None:
    asks = [_WITHOUT, _GAP, _CHANGE]
    programs = [_without_named()] * minimal_agent.MAX_PLAN_CALLS
    turn = await _turn(*programs, asks=asks)

    first = await turn.run()

    assert isinstance(first, Pause)
    asked = planner_question(first.payload)
    assert _NAMED in asked.question and "cannot be planned" not in asked.question
    picks = [option.id for option in asked.options or ()]
    assert [str(pick).split("|")[-1] for pick in picks] == ["country/FRA", "country/GBR"]

    await turn.script([[("plan", program)] for program in programs])
    second = await turn.resume({}, _pick(str(picks[1])))

    assert isinstance(second, Pause)
    offered = planner_question(second.payload)
    assert [option.id for option in offered.options or ()] == [GO_ON, STOP]
    assert offered.question.endswith(f'Go on with "{_WITHOUT}" and "{_CHANGE}" only?')

    done = await turn.resume({}, _pick(GO_ON))

    assert isinstance(done, Next) and done.label == "ok"
    assert len(turn.model.requests) == minimal_agent.MAX_PLAN_CALLS
    plan = Plan.model_validate_json(turn.state["plan"])
    [left_out] = [
        one
        for step in plan.evidence_requirements
        if isinstance(step, AggregateRequirement)
        for one in step.without
    ]
    assert (left_out.name, left_out.dcid) == (_NAMED, "country/GBR")


@pytest.mark.usefixtures("_several_northlands")
async def test_a_pick_of_a_name_left_out_settles_it_for_the_next_draft() -> None:
    """The planner asks which donor is meant itself, and its next draft, which states the
    name alone, compiles on the pick."""
    program = _without_named()
    program["steps"] = [step for step in program["steps"] if step["id"] in ("oda", "total")]
    turn = await _turn(program, asks=[_WITHOUT])
    options = [
        {"spec_id": f"total|donor|{_NAMED}|{ref}", "label": ref}
        for ref in ("country/FRA", "country/GBR")
    ]
    question = {"questions": [{"question": "Which one?", "options": options}]}
    await turn.script([[("plan", program)], [("ask_user", question)]])
    assert isinstance(await turn.run(), Pause)

    await turn.script([[("plan", program)]])
    done = await turn.resume({}, _pick(options[1]["spec_id"]))

    assert isinstance(done, Next) and done.label == "ok"
    assert '"country/GBR"' in turn.state["plan"]


@pytest.mark.usefixtures("_several_northlands")
async def test_a_name_the_user_does_not_pick_a_node_for_is_asked_once() -> None:
    programs = [_without_named()] * minimal_agent.MAX_PLAN_CALLS
    turn = await _turn(*programs, asks=[_WITHOUT, _GAP, _CHANGE])
    assert isinstance(await turn.run(), Pause)
    await turn.script([[("plan", program)] for program in programs])

    done = await turn.resume({}, {"answers": {"q1": {"kind": "text", "text": "Neither"}}})

    assert isinstance(done, Next) and done.label == "refused"
    assert not any(said["could_be_planned"] for said in done.output["asks_planned"])
