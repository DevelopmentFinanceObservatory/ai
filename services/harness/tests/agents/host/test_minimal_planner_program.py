"""The program stored beside each compiled plan, which every later entry on that plan reads back."""

from __future__ import annotations

import copy
import inspect
import json
import logging
from datetime import UTC, datetime
from typing import Any

import pytest
from evals.planner_entry import entry, recordings, validate
from harness.agents.host import adapter as planner_adapter
from harness.agents.host import switch_outcome
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.switch_outcome import (
    Applied,
    Refused,
    as_authored,
    offered_slots,
    switch_context,
)
from harness.agents.models.settings import AgentSettings
from harness.agents.planner.call import PLAN_READ_STATE_KEY, Step, prices_answers
from harness.agents.planner.carried import proposal_arguments
from harness.agents.planner.draft import model as draft_module
from harness.agents.planner.draft.lower import lower
from harness.agents.planner.draft.lower import lowered as lowered_draft
from harness.agents.planner.draft.model import (
    Draft,
    Picked,
    Readings,
    note_step,
    session_steps,
    user_units,
)
from harness.agents.planner.draft.program import (
    PROGRAM_STATE_KEY,
    drop_program,
    edited,
    load_program,
    program_key,
    repinned_program,
    store_program,
)
from harness.agents.planner.draft.project import _same_plan
from harness.agents.planner.prompt.brief import Brief
from harness.agents.planner.run import DraftCall, MinimalRun
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import statement
from harness.agents.planner.tools import load_pending_ask
from harness.agents.planner.translate.tool import build_translate
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import steps as steps_
from harness.cards.plan_card import titles
from harness.graph.nodes.approve import decide
from harness.pipeline.prices import unit_slot
from harness.pipeline.results import ProblemCode
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import Decision, DecisionFixes, ResolvedBy, is_code_written
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import DecisionPick, Plan
from harness.plan.model.requirements import DatasetRequirement, Unit
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    ASK_BREAKDOWNS_SLOT,
    ASKS_ACROSS_YEARS_STATE_KEY,
    PIN_SOURCES_SLOT,
    PIN_SOURCES_STATE_KEY,
    windowed_origins,
)
from harness.settings import Settings
from harness.turn import transcript
from harness.turn.node import Next, Pause
from harness.turn.slots.keys import ORCHESTRATOR_UNIT_SERVED_KEY
from harness.turn.slots.searches import conversation_readings
from harness.turn.slots.units import ServedUnit
from harness.turn.store import AgentRecord, TurnStore
from sqlalchemy.ext.asyncio import AsyncEngine

from ...support.agents.minimal_planner import (
    _ASK,
    FRANCE,
    FRANCE_SECTOR_SHARES,
    FRANCE_SHARES,
    ZAMBIA,
    ZAMBIA_DEBT,
    _drafted_malawi,
    _pick_input,
    _priced,
    _text_answer,
    _Turn,
)
from ...support.agents.planner_entry import (
    _LEGACY_VIEWS,
    LEGACY_PLANS,
    MALAWI,
    MALAWI_PROGRAM,
    MALAWI_SPEC,
    base_program,
)
from ...support.agents.planner_host import node_ctx
from ...support.turn.turn_store import (
    CONVERSATION,
    PRINCIPAL,
    SEGMENT,
    create_conversation,
)

# France's bilateral and imputed multilateral aid to Guatemala, added into one total.
GUATEMALA = "sum-bilateral-plus-imputed-france-guatemala"
GUATEMALA_SUM = {
    "steps": [
        {"id": "bilateral", "op": "read", "spec": "spec_f5bfd8f00fd08165690232ac7a9fa59a"},
        {"id": "imputed", "op": "read", "spec": "spec_9f2f28bceb352bc87d839e516f057a35"},
        {
            "id": "both",
            "op": "compare",
            "of": "bilateral",
            "with": "imputed",
            "how": "sum",
            "ask": [0],
        },
    ]
}


def _plan(turn: _Turn) -> Plan:
    return Plan.model_validate_json(turn.state["plan"])


def _stated_proposal(plan: Plan, state: dict[str, Any]) -> Proposal:
    stated = statement(
        plan, to_origin=windowed_origins(state), alignments=ALIGNMENTS_SLOT.read(state)
    )
    shown = as_authored(stated)
    assert shown is not None
    written = {d.slot for d in stated.decisions if is_code_written(d)}
    return Proposal(
        question=shown.get("question"),
        answer_mode=shown.get("answer_mode"),
        decisions=tuple(d for d in shown.get("decisions") or () if d["slot"] not in written),
        evidence_requirements=tuple(
            {**r, "decision_ids": [s for s in r.get("decision_ids") or () if s not in written]}
            for r in shown.get("evidence_requirements") or ()
        ),
        answered=shown.get("answered") or (),
        declined=shown.get("declined") or (),
    )


def _no_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    def rebuilt(*_: Any, **__: Any) -> Draft:
        raise AssertionError("a program was rebuilt from its plan")

    monkeypatch.setattr(switch_outcome, "project", rebuilt)


@pytest.mark.parametrize("entry", ["first-draft", "amendment-restoring-a-pick"])
async def test_the_stored_program_lowers_to_what_admission_was_sent(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """The stored draft is the one lowering took after the server applied the user's picks."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    node_input: dict[str, Any] = {}
    if entry != "first-draft":
        picked = await turn.run(_pick_input(turn, _plan(turn), "top_donors_n", "5"))
        assert isinstance(picked, Next) and picked.label == "ok"
        node_input = {
            "plan": _plan(turn).model_dump(mode="json"),
            "answer": {"amendment": "Use 2023."},
        }
    runs: list[MinimalRun] = []
    planner = planner_adapter.run_minimal_planner

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        runs.append(run := await planner(state, **kwargs))
        return run

    if node_input:
        monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)
        prior = _plan(turn)
        done = await turn.run(node_input)
        assert isinstance(done, Next) and done.label == "ok"
        (run,) = runs
        sent = run.proposals[-1]
        readings = Readings.from_state(turn.state, plan=prior)
    else:
        monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)
        turn = await _Turn.open(MALAWI)
        await turn.script([[("plan", MALAWI_PROGRAM)]])
        done = await turn.run()
        assert isinstance(done, Next) and done.label == "ok"
        (run,) = runs
        sent = run.proposals[-1]
        readings = Readings.from_state(turn.state)
    assert sent is not None
    stored = load_program(turn.state, _plan(turn))
    assert stored is not None

    lowered = proposal_arguments(lower(stored, readings))

    if entry != "first-draft":
        (top,) = [step for step in stored.steps if step.id == "top_donors"]
        assert top.picked is not None and top.picked.n == 5
        lowered.pop("question", None)
    assert {name: sent["args"][name] for name in lowered} == lowered


async def _switched_on(
    task: str, program: dict[str, Any], slot: str, chosen: str
) -> tuple[_Turn, Plan, Plan, Any]:
    turn = await _Turn.open(task)
    await turn.script([[("plan", program)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    before = _plan(turn)
    assert load_program(turn.state, before) is not None
    done = await turn.run(_pick_input(turn, before, slot, chosen))
    return turn, before, _plan(turn), done


@pytest.mark.parametrize(
    ("task", "program", "slot", "chosen", "requirement", "field", "value"),
    [
        (MALAWI, MALAWI_PROGRAM, "top_donors_n", "5", "top_donors", "limit", 5),
        (ZAMBIA, ZAMBIA_DEBT, "debt_total_years", "mean", "debt_total", "reduction", "mean"),
    ],
    ids=["count", "years"],
)
async def test_a_card_switch_edits_the_stored_program_and_lowers_it(
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    program: dict[str, Any],
    slot: str,
    chosen: str,
    requirement: str,
    field: str,
    value: Any,
) -> None:
    """The switch calls no model and does not rebuild the program."""
    _no_rebuild(monkeypatch)
    turn, before, after, done = await _switched_on(task, program, slot, chosen)

    assert isinstance(done, Next) and done.label == "ok", done
    assert len(turn.model.requests) == 1
    assert after.version == before.version + 1
    (decision,) = [d for d in after.decisions if d.slot == slot]
    assert (decision.chosen, decision.resolved_by) == (chosen, ResolvedBy.USER)
    (cited,) = [r for r in after.evidence_requirements if r.id == requirement]
    assert getattr(cited, field) == value
    stored = load_program(turn.state, after)
    assert stored is not None
    readings = Readings.from_state(turn.state, plan=after)
    _same_plan(readings, _stated_proposal(after, turn.state), lower(stored, readings))


@pytest.mark.parametrize(
    "task",
    [
        "series-gdp-ghana",
        "growth-absolute-debt-zambia",
        "comparison-debt-stock-gdp-ghana",
        "filter-donors-above-10b-2021",
        "filter-donors-above-200m-kenya",
        "filter-gdp-above-trillion-2022",
    ],
)
async def test_an_ask_that_names_the_money_served_stands_word_for_word(task: str) -> None:
    turn = await _Turn.open(task)
    await turn.script([[("plan", await base_program(task))]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted

    plan = _plan(turn)
    (ask,) = plan.asks
    assert "US dollars" in ask
    assert plan_display.shown_asks(plan) == [ask]
    assert plan_display.card_title(plan) == ask


async def test_a_switch_and_its_reverse_end_at_the_first_plans_data() -> None:
    turn = await _Turn.open(ZAMBIA)
    await turn.script([[("plan", ZAMBIA_DEBT)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    first = _plan(turn)
    for chosen in ("mean", "sum"):
        done = await turn.run(_pick_input(turn, _plan(turn), "debt_total_years", chosen))
        assert isinstance(done, Next) and done.label == "ok", done

    last = _plan(turn)
    pins = [
        [
            each.source_spec_id
            for each in plan.evidence_requirements
            if isinstance(each, DatasetRequirement)
        ]
        for plan in (first, last)
    ]
    assert pins[0] == pins[1]
    stored = load_program(turn.state, last)
    assert stored is not None
    readings = Readings.from_state(turn.state, plan=last)
    _same_plan(readings, _stated_proposal(last, turn.state), lower(stored, readings))


_FRANCE_TO_AFRICA = {
    "steps": [
        {
            "id": "aid",
            "op": "read",
            "spec": "spec_0caa662b5124e6afc2747579a3375dea",
            "from": "2015",
            "to": "2022",
            "ask": [0],
        }
    ],
    "declined": [{"ask": 0, "why": "breakdown_not_kept"}],
}


async def test_a_switch_of_a_plan_reading_a_region_whole_declines_the_breakdown() -> None:
    """No model answers a refusal of a switch, so the switch adds the decline."""
    turn = await _Turn.open("series-france-oda-africa")
    ASK_BREAKDOWNS_SLOT.write(turn.state, [{"ask": 0, "by": ["recipient"]}])
    turn.state[ASKS_ACROSS_YEARS_STATE_KEY] = [0]
    await turn.script([[("plan", _FRANCE_TO_AFRICA)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    declining = _plan(turn)
    program = load_program(turn.state, declining)
    assert program is not None
    before = declining.model_copy(update={"declined": ()})
    turn.state["plan"] = before.model_dump_json()
    store_program(turn.state, before, program.model_copy(update={"declined": ()}))

    for chosen in ("mean", "sum"):
        done = await turn.run(_pick_input(turn, _plan(turn), "aid_total_years", chosen))

        assert isinstance(done, Next) and done.label == "ok", done
        after = _plan(turn)
        assert after.declined == declining.declined
        assert [answer.ask for answer in after.answered] == [0]
        [asked] = steps_.ask_rows(after)
        assert asked["declined"] == "breakdown_not_kept"
        stored = load_program(turn.state, after)
        assert stored is not None and stored.declined == program.declined


@pytest.mark.parametrize("by", ["recipient", "donor"])
async def test_a_switch_to_a_dataset_naming_no_party_keeps_what_the_plan_settled(by: str) -> None:
    turn = await _Turn.open("series-france-oda-africa")
    ASK_BREAKDOWNS_SLOT.write(turn.state, [{"ask": 0, "by": [by]}])
    turn.state[ASKS_ACROSS_YEARS_STATE_KEY] = [0]
    [read] = _FRANCE_TO_AFRICA["steps"]
    total = {"id": "total", "op": "aggregate", "of": "aid", "ask": [0]}
    steps = [read] if by == "recipient" else [read | {"ask": []}, total]
    declined = _FRANCE_TO_AFRICA["declined"] if by == "recipient" else []
    await turn.script([[("plan", {"steps": steps, "declined": declined})]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    before = _plan(turn)
    shown = PIN_SOURCES_SLOT.read(turn.state)
    unnamed = {spec: json.loads(source.model_dump_json()) for spec, source in shown.items()}
    turn.state[PIN_SOURCES_STATE_KEY] = _without_names(unnamed)

    after = await _aid_revised(turn, before)

    assert (after.declined, after.ask_breakdowns) == (before.declined, before.ask_breakdowns)


@pytest.mark.parametrize("starts", ["total", "members"])
async def test_a_switch_between_a_regions_total_and_its_members_settles_the_decline(
    starts: str,
) -> None:
    turn = await _Turn.open("series-france-oda-africa")
    ASK_BREAKDOWNS_SLOT.write(turn.state, [{"ask": 0, "by": ["recipient"]}])
    turn.state[ASKS_ACROSS_YEARS_STATE_KEY] = [0]
    await turn.script([[("plan", _FRANCE_TO_AFRICA)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    shown = PIN_SOURCES_SLOT.read(turn.state)
    total = {spec: json.loads(source.model_dump_json()) for spec, source in shown.items()}
    sources = {"total": total, "members": _with_two_countries(total)}
    other = "members" if starts == "total" else "total"
    if starts == "members":
        turn.state[PIN_SOURCES_STATE_KEY] = sources["members"]
        await _aid_revised(turn, _plan(turn))
    first = _plan(turn)
    declines = {"total": ["breakdown_not_kept"], "members": []}
    assert [d.code for d in first.declined] == declines[starts]

    for bound in (other, starts):
        turn.state[PIN_SOURCES_STATE_KEY] = sources[bound]
        after = await _aid_revised(turn, _plan(turn))

        assert [d.code for d in after.declined] == declines[bound]
        assert [answer.ask for answer in after.answered] == [0]
        stored = load_program(turn.state, after)
        assert stored is not None and [d.why for d in stored.declined] == declines[bound]

    assert program_key(_plan(turn)) == program_key(first)


async def _aid_revised(turn: _Turn, before: Plan) -> Plan:
    reads = _stated_proposal(before, turn.state).evidence_requirements
    aid = [r for r in reads if r["id"] == "aid"]
    assert turn.adapter is not None
    async with turn._conversation():
        revised = await turn.adapter.revise(
            ctx=turn.ctx,
            prior_plan=before.model_dump(mode="json"),
            evidence_requirements=aid,
            inherits={},
        )
    assert "plan" in revised, revised
    after = Plan.model_validate(revised["plan"])
    turn.state["plan"] = after.model_dump_json()
    repinned_program(turn.state, before, after, aid)
    return after


def _with_two_countries(value: Any) -> Any:
    if isinstance(value, list):
        return [_with_two_countries(one) for one in value]
    if not isinstance(value, dict):
        return value
    found = {key: _with_two_countries(one) for key, one in value.items()}
    countries = {"country/ETH": "Ethiopia", "country/KEN": "Kenya"}
    if isinstance(names := found.get("names"), list):
        found["names"] = [name for name in names if "total_of" not in name] + [
            {
                "kind": "recipient",
                "node": ref,
                "label": label,
                "member_of": "africa",
                "origin": "asked",
            }
            for ref, label in countries.items()
        ]
    if isinstance(entities := found.get("entities"), list):
        found["entities"] = [one for one in entities if one["role"] != "destination"] + [
            {"role": "destination", "ref": ref, "label": label} for ref, label in countries.items()
        ]
    return found


def _without_names(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: [] if key == "names" else _without_names(one) for key, one in value.items()}
    return [_without_names(one) for one in value] if isinstance(value, list) else value


async def test_showing_a_sum_apart_takes_the_sum_out_of_the_stored_program() -> None:
    """The revision has no pick, since the picked slot leaves the plan."""
    turn = await _Turn.open(GUATEMALA)
    await turn.script([[("plan", GUATEMALA_SUM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    before = _plan(turn)
    context = switch_context(turn.state, before)
    assert context.sites["both_combine"].edit == "separate"

    def picked(chosen: str) -> DecisionPick:
        return DecisionPick.on_card(context.stated, slot="both_combine", chosen=chosen, sited=True)

    outcome = switch_outcome.switch_outcome(context, picked("show them separately"))

    assert isinstance(outcome, Applied) and outcome.program is not None
    assert [step.id for step in outcome.program.steps] == ["bilateral", "imputed"]
    assert all(step.ask == (0,) for step in outcome.program.steps)
    assert "both" in outcome.revision["removed_evidence_requirements"]
    assert outcome.revision["hold_pick"] is False
    assert turn.adapter is not None
    async with turn._conversation():
        revised = await turn.adapter.revise(
            ctx=turn.ctx, prior_plan=before.model_dump(mode="json"), inherits={}, **outcome.revision
        )
    assert "plan" in revised, revised
    after = Plan.model_validate(revised["plan"])
    assert not [r for r in after.evidence_requirements if r.kind == "sum_of"]
    readings = Readings.from_state(turn.state, plan=after)
    _same_plan(readings, _stated_proposal(after, turn.state), lower(outcome.program, readings))
    assert isinstance(switch_outcome.switch_outcome(context, picked("add them")), Refused)


@pytest.mark.parametrize("across_years", [True, False], ids=["years-total", "one-figure"])
async def test_showing_a_sum_apart_from_the_card_is_applied_by_the_server(
    monkeypatch: pytest.MonkeyPatch, across_years: bool
) -> None:
    """The card offers the switch only where the stored program has a site for the sum. Where the
    sum is the only computed answer, separating it moves the plan's answer mode.
    """
    _no_rebuild(monkeypatch)
    turn = await _Turn.open(GUATEMALA)
    if not across_years:
        turn.state.pop(ASKS_ACROSS_YEARS_STATE_KEY, None)
    await turn.script([[("plan", GUATEMALA_SUM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    plan = _plan(turn)
    modes = {plan.answer_mode}
    (combine,) = [d for d in plan.decisions if d.slot == "both_combine"]
    offered = offered_slots(turn.state, plan)
    assert plan_display.switchable_decision(combine, offered=offered)
    assert not plan_display.switchable_decision(combine)
    switch = {
        "choice_id": "decision/both_combine",
        "option_id": plan_display.decision_option_id("show them separately"),
    }

    routed = decide(turn.ctx, {"switch": switch}, early_mints=None)
    assert routed.label == "amend", routed
    done = await turn.run(routed.output)

    assert isinstance(done, Next) and done.label == "ok", done
    assert len(turn.model.requests) == 1
    after = _plan(turn)
    assert not [r for r in after.evidence_requirements if r.kind == "sum_of"]
    stored = load_program(turn.state, after)
    assert stored is not None
    assert [step.id for step in stored.steps] == ["bilateral", "imputed"]
    modes.add(after.answer_mode)
    assert len(modes) == (1 if across_years else 2)
    drop_program(turn.state)
    turn.state["plan"] = plan.model_dump_json()
    assert decide(turn.ctx, {"switch": switch}, early_mints=None).label != "amend"


async def test_a_prices_switch_relowers_the_stored_program_in_the_users_prices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lowering writes the user's prices."""
    turn, drafted = await _drafted_malawi()
    plan = _priced(drafted, "constant")
    turn.state["plan"] = plan.model_dump_json()
    stored = load_program(turn.state, drafted)
    assert stored is not None
    store_program(turn.state, plan, stored)
    _no_rebuild(monkeypatch)
    slot = f"user_prices_{MALAWI_SPEC}"
    assert stored is not None
    assert load_program(turn.state, plan) is not None

    node_input = _pick_input(turn, plan, slot, CURRENT_PRICES)
    turn.ctx.transcript.append(
        transcript.pause(kind="approval", interrupt_id="card", round=1, payload={}, message="")
    )
    turn.ctx.transcript.append(
        transcript.answer(interrupt_id="card", round=1, value={"switch": node_input["switch"]})
    )

    done = await turn.run(node_input)

    assert isinstance(done, Next) and done.label == "ok", done
    assert len(turn.model.requests) == 1
    revised = _plan(turn)
    (read,) = [r for r in revised.evidence_requirements if r.id == "oda"]
    assert read.unit is not None and read.unit.prices == "current"
    (prices,) = [d for d in revised.decisions if d.slot == slot]
    assert (prices.chosen, prices.resolved_by) == (CURRENT_PRICES, ResolvedBy.USER)
    kept = load_program(turn.state, revised)
    assert kept is not None and kept == stored


async def test_a_prices_switch_the_program_cannot_state_falls_to_the_planner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constant prices are served by another series of the part."""
    turn, drafted = await _drafted_malawi()
    plan = _priced(drafted)
    turn.state["plan"] = plan.model_dump_json()
    stored = load_program(turn.state, drafted)
    assert stored is not None
    store_program(turn.state, plan, stored)
    changes: list[str | None] = []

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        changes.append(kwargs["change"])
        assert kwargs["prior_program"] == stored
        return MinimalRun(brief=Brief(text="", skills_offered=(), skills_held_back=0))

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", drafting)

    await turn.run(_pick_input(turn, plan, f"user_prices_{MALAWI_SPEC}", CONSTANT_PRICES))

    (change,) = changes
    assert change is not None and change.startswith(f"Change the plan to use {CONSTANT_PRICES!r}")


def _legacy(turn: _Turn, plan: Plan, monkeypatch: pytest.MonkeyPatch) -> Plan:
    drop_program(turn.state)
    monkeypatch.setattr(switch_outcome, "program", lambda prior, state: None)
    return plan


@pytest.mark.parametrize("entry", ["amendment", "repair", "pick", "resume"])
async def test_an_entry_refused_before_its_run_leaves_the_state_as_it_found_it(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """The refusal is final, since a fresh draft would have none of the picks."""
    turn, plan, _, done = await _switched_on(MALAWI, MALAWI_PROGRAM, "top_donors_n", "5")
    assert isinstance(done, Next) and done.label == "ok"
    plan = _legacy(turn, _plan(turn), monkeypatch)
    assert turn.adapter is not None
    kwargs: dict[str, Any] = {"prior_plan": plan.model_dump(mode="json")}
    if entry == "amendment":
        kwargs["amendment"] = "Use 2023."
    elif entry == "repair":
        kwargs["refusal"] = {"code": "no_rows", "message": "The source holds no rows."}
    elif entry == "pick":
        dumped = plan.model_dump(mode="json")
        (rank,) = [r for r in dumped["evidence_requirements"] if r["id"] == "top_donors"]
        for decision in dumped["decisions"]:
            if decision["slot"] == "top_donors_n":
                decision["fixes"]["direction"] = rank["direction"]
        plan = Plan.model_validate(dumped)
        turn.state["plan"] = plan.model_dump_json()
        kwargs["prior_plan"] = plan.model_dump(mode="json")
        node_input = _pick_input(turn, plan, "top_donors_n", "10")
        kwargs["pick"] = DecisionPick.model_validate(node_input["pick"])
    else:
        await turn.script([[("ask_user", _ASK)]])
        drop_program(turn.state)
        store_program(turn.state, plan, Draft.model_validate(MALAWI_PROGRAM))
        paused = await turn.run({**kwargs, "answer": {"amendment": "Use 2023."}})
        assert isinstance(paused, Pause)
        drop_program(turn.state)
        assert load_pending_ask(turn.state) is not None
        kwargs["amendment"] = "Use 2023."
        kwargs["answer"] = {"answers": {"q1": {"kind": "text", "text": "Keep them."}}}
    before = copy.deepcopy(turn.state)

    answer = await turn.adapter(
        ctx=turn.ctx,
        question=turn.task.question,
        readings=conversation_readings(turn.state),
        **kwargs,
    )

    assert answer["refused"]["code"] == ProblemCode.USER_PICK_NOT_HELD
    assert answer["refused"]["final"] is True
    assert turn.state == before


async def test_a_row_the_stored_program_holds_no_site_for_is_hidden_and_refused() -> None:
    """The program states the ranking's count, so the decision has no site in it."""
    turn, plan = await _drafted_malawi()
    stated_count = Draft.model_validate(
        {"steps": [MALAWI_PROGRAM["steps"][0], {**MALAWI_PROGRAM["steps"][1], "n": 10}]}
    )
    store_program(turn.state, plan, stated_count)
    assert "top_donors_n" not in offered_slots(turn.state, plan)
    assert turn.adapter is not None
    node_input = _pick_input(turn, plan, "top_donors_n", "5")
    before = copy.deepcopy(turn.state)

    answer = await turn.adapter(
        ctx=turn.ctx,
        question=turn.task.question,
        readings=conversation_readings(turn.state),
        prior_plan=plan.model_dump(mode="json"),
        pick=DecisionPick.model_validate(node_input["pick"]),
    )

    assert answer["refused"]["code"] == ProblemCode.USER_PICK_NOT_HELD
    assert answer["refused"]["final"] is True
    assert answer["refused"]["reason"]
    assert turn.state == before


def test_a_users_pick_not_held_is_final() -> None:
    assert PlannerAdapter._refused({"code": ProblemCode.USER_PICK_NOT_HELD.value})["refused"][
        "final"
    ]


async def test_a_unit_row_the_plan_holds_is_the_unit_lowering_writes() -> None:
    turn, drafted = await _drafted_malawi()
    slot = unit_slot(MALAWI_SPEC)
    unit = Unit(currency="USD", prices="constant", base_year=2023)
    dumped = drafted.model_dump(mode="json")
    dumped["decisions"].append(
        Decision(
            slot=slot,
            description="Which unit the parts read in.",
            options=["constant 2023 prices in USD", CURRENT_PRICES],
            chosen="constant 2023 prices in USD",
            resolved_by=ResolvedBy.USER,
            rationale="The user chose it.",
            fixes=DecisionFixes(unit=unit),
        ).model_dump(mode="json")
    )
    for requirement in dumped["evidence_requirements"]:
        if requirement["id"] == "oda":
            requirement["decision_ids"].append(slot)
            requirement["unit"] = unit.model_dump(mode="json", exclude_none=True)
    plan = Plan.model_validate(dumped)
    turn.state["plan"] = plan.model_dump_json()

    units = user_units(turn.state, plan)

    assert units == {MALAWI_SPEC: unit.model_dump(mode="json", exclude_none=True)}
    assert Readings.from_state(turn.state, plan=plan).units == units
    stored = load_program(turn.state, drafted)
    assert stored is not None
    lowered = lower(stored, Readings.from_state(turn.state, plan=plan))
    (read,) = [r for r in lowered.evidence_requirements if r["id"] == "oda"]
    assert read["unit"] == unit.model_dump(mode="json", exclude_none=True)


async def test_a_program_survives_approval_a_failed_run_and_revisions_in_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A revision in code moves the program onto the revised plan."""
    turn, drafted = await _drafted_malawi(MALAWI_PROGRAM)
    await turn.script([[("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]])
    approved = drafted.approve(at=datetime.now(UTC))
    failed = approved.start_execution().fail()
    assert program_key(failed) == program_key(drafted)
    turn.state["plan"] = failed.model_dump_json()
    _no_rebuild(monkeypatch)
    assert load_program(turn.state, failed) is not None

    replanned = await turn.run(
        {
            "plan": failed.model_dump(mode="json"),
            "refusal": {"code": "no_rows", "message": "The source holds no rows."},
        }
    )
    assert isinstance(replanned, Next) and replanned.label == "ok", replanned
    plan = _plan(turn)
    assert load_program(turn.state, plan) is not None
    stated = statement(
        plan, to_origin=windowed_origins(turn.state), alignments=ALIGNMENTS_SLOT.read(turn.state)
    )
    (read,) = [r for r in stated.evidence_requirements if r.id == "oda"]
    requirements = [read.model_dump(mode="json")]
    assert turn.adapter is not None
    revised = await turn.adapter.revise(
        ctx=turn.ctx,
        prior_plan=plan.model_dump(mode="json"),
        evidence_requirements=requirements,
        inherits={},
    )
    assert "plan" in revised, revised
    switched = Plan.model_validate(revised["plan"])
    turn.state["plan"] = switched.model_dump_json()
    repinned_program(turn.state, plan, switched, requirements)
    assert load_program(turn.state, switched) is not None

    amended = await turn.run(
        {"plan": switched.model_dump(mode="json"), "answer": {"amendment": "Use 2023."}}
    )

    assert isinstance(amended, Next) and amended.label == "ok", amended


def test_a_revision_naming_no_pinned_read_drops_the_program(
    caplog: pytest.LogCaptureFixture,
) -> None:
    plan = Plan.model_validate(
        {
            "question": "q",
            "status": "pending_approval",
            "evidence_requirements": [
                {
                    "kind": "dataset",
                    "id": "oda",
                    "measure": "ODA",
                    "entities": [{"name": "Malawi", "role": "recipient"}],
                    "period": {"start": 2020, "end": 2024},
                    "source_spec_id": MALAWI_SPEC,
                }
            ],
        }
    )
    revised = plan.model_copy(update={"version": plan.version + 1, "question": "q2"})
    program = Draft.model_validate({"steps": [{"id": "oda", "op": "read", "spec": MALAWI_SPEC}]})
    state: dict[str, Any] = {}
    store_program(state, plan, program)
    other = "spec_" + "1" * 32

    repinned_program(state, plan, revised, [{"id": "oda", "source_spec_id": other}])
    carried = load_program(state, revised)
    assert carried is not None and carried.steps[0].spec == other

    with caplog.at_level(logging.ERROR, logger=draft_module.__name__):
        repinned_program(state, revised, plan, [{"id": "gone", "source_spec_id": other}])
    assert load_program(state, plan) is None
    assert load_program(state, revised) is None
    assert [r.levelno for r in caplog.records] == [logging.ERROR]


async def test_the_stored_program_survives_the_turn_store(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The segment that resumes the turn reads the program from the store."""
    turn = await _Turn.open(MALAWI)
    await turn.script([[("plan", MALAWI_PROGRAM)], [("plan", MALAWI_PROGRAM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok"
    await create_conversation(pg_engine)
    store = TurnStore(pg_engine)
    opened = await store.open_turn(
        PRINCIPAL,
        CONVERSATION,
        segment_id=SEGMENT,
        turn_index=0,
        node="seed",
        inputs={"message": turn.task.question},
        state={},
        records=[AgentRecord(agent="loop", kind="user", body={"text": turn.task.question})],
    )
    paused = await store.pause(
        opened,
        segment_id=SEGMENT,
        node="approve",
        node_input={},
        kind="approval",
        interrupt_id="card",
        payload={},
        state=turn.state,
        lineage=None,
    )
    reopened, _ = await store.load(paused)
    resumed = _Turn(turn.task, turn.recording, dict(reopened.state))
    resumed.model, resumed.adapter = turn.model, turn.adapter
    plan = _plan(resumed)
    assert load_program(resumed.state, plan) is not None
    _no_rebuild(monkeypatch)

    picked = await resumed.run(_pick_input(resumed, plan, "top_donors_n", "5"))
    assert isinstance(picked, Next) and picked.label == "ok", picked
    amended = await resumed.run(
        {"plan": _plan(resumed).model_dump(mode="json"), "answer": {"amendment": "Use 2023."}}
    )

    assert isinstance(amended, Next) and amended.label == "ok", amended
    (top,) = [d for d in _plan(resumed).decisions if d.slot == "top_donors_n"]
    assert (top.chosen, top.resolved_by) == ("5", ResolvedBy.USER)


@pytest.mark.parametrize(
    "held",
    [None, "a program", {"plan": "elsewhere"}, {"plan": None, "draft": {}}],
    ids=["none", "text", "another-plan", "no-draft"],
)
def test_a_program_key_holding_anything_else_reads_as_no_program(held: Any) -> None:
    plan = Plan.model_validate(
        {
            "question": "q",
            "status": "pending_approval",
            "evidence_requirements": [
                {
                    "kind": "dataset",
                    "id": "oda",
                    "measure": "ODA",
                    "entities": [{"name": "Malawi", "role": "recipient"}],
                    "period": {"start": 2020, "end": 2024},
                    "source_spec_id": MALAWI_SPEC,
                }
            ],
        }
    )
    if isinstance(held, dict) and held.get("plan") is None:
        held = {**held, "plan": program_key(plan)}

    assert load_program({PROGRAM_STATE_KEY: held}, plan) is None


async def test_a_switch_reads_a_stored_program_in_a_refused_form_from_its_plan(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The stored program lowers to no plan, so the switch stores the plan's program. The log has
    none of the program's words.
    """
    caplog.set_level(logging.DEBUG, logger="harness")
    words = "the loan my sister Amina took"
    turn, plan = await _drafted_malawi()
    held = turn.state[PROGRAM_STATE_KEY]
    (read, *steps) = held["draft"]["steps"]
    counted = {**read, "from": "latest-4", "to": "latest"}
    stray = {"id": words, "op": "aggregate", "of": words}
    old = {**held["draft"], "steps": [counted, *steps, stray]}
    turn.state[PROGRAM_STATE_KEY] = {**held, "draft": old}

    offered = offered_slots(turn.state, plan)
    done = await turn.run(_pick_input(turn, plan, "top_donors_n", "5"))

    assert "top_donors_n" in offered
    assert "lowers to no plan: bad_year" in caplog.text
    assert words not in caplog.text
    assert isinstance(done, Next) and done.label == "ok", done
    after = _plan(turn)
    (top,) = [r for r in after.evidence_requirements if r.id == "top_donors"]
    assert top.limit == 5
    stored = load_program(turn.state, after)
    assert stored is not None
    readings = Readings.from_state(turn.state, plan=after)
    _same_plan(readings, _stated_proposal(after, turn.state), lower(stored, readings))


async def test_a_pick_whose_edit_takes_no_such_option_is_refused_before_any_write() -> None:
    turn, plan = await _drafted_malawi()
    assert turn.adapter is not None
    stated = statement(
        plan, to_origin=windowed_origins(turn.state), alignments=ALIGNMENTS_SLOT.read(turn.state)
    )
    pick = DecisionPick.on_card(stated, slot="top_donors_n", chosen="0")
    before = copy.deepcopy(turn.state)

    answer = await turn.adapter(
        ctx=turn.ctx,
        question=turn.task.question,
        readings=conversation_readings(turn.state),
        prior_plan=plan.model_dump(mode="json"),
        pick=pick,
    )

    assert answer["refused"]["code"] == ProblemCode.USER_PICK_NOT_HELD
    assert answer["refused"]["final"] is True
    assert turn.state == before


async def test_a_prices_pick_admission_refuses_on_a_plan_that_projects_to_nothing_is_not_redrafted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A redraft from the card's words would lose the other picks."""
    turn, _, after, done = await _switched_on(MALAWI, MALAWI_PROGRAM, "top_donors_n", "5")
    assert isinstance(done, Next) and done.label == "ok"
    plan = _legacy(turn, _priced(after), monkeypatch)
    turn.state["plan"] = plan.model_dump_json()
    requests = len(turn.model.requests)
    slot = f"user_prices_{MALAWI_SPEC}"
    context = switch_context(turn.state, plan)
    pick = DecisionPick.on_card(context.stated, slot=slot, chosen=CONSTANT_PRICES)
    outcome = switch_outcome.switch_outcome(context, pick)
    assert isinstance(outcome, Applied) and outcome.may_redraft is False
    assert turn.adapter is not None

    answer = await turn.adapter(
        ctx=turn.ctx,
        question=turn.task.question,
        readings=conversation_readings(turn.state),
        prior_plan=plan.model_dump(mode="json"),
        pick=pick,
    )

    assert "refused" in answer
    assert len(turn.model.requests) == requests


async def test_showing_a_sum_apart_keeps_the_years_the_user_picked_for_it() -> None:
    """The two reads take over the sum's ask with the user's mean."""
    turn = await _Turn.open(GUATEMALA)
    await turn.script([[("plan", GUATEMALA_SUM)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    plan = _plan(turn)
    stored = load_program(turn.state, plan)
    assert stored is not None
    readings = Readings.from_state(turn.state, plan=plan)
    sites = lowered_draft(stored, readings).sites
    mean = edited(stored, sites["both_total_years"], "mean")
    assert mean is not None

    apart = edited(
        mean, lowered_draft(mean, readings).sites["both_combine"], "show them separately"
    )

    assert apart is not None
    lowered_apart = lower(apart, readings)
    totals = [d for d in lowered_apart.decisions if d["slot"].endswith("_years")]
    assert [(d["slot"], d["chosen"], d["resolved_by"]) for d in totals] == [
        ("bilateral_total_years", "mean", "user"),
        ("imputed_total_years", "mean", "user"),
    ]


async def test_a_count_switch_of_a_read_search_pinned_keeps_the_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The program states the read by its measure, and Search settled its dataset."""
    turn, plan = await _drafted_malawi()
    stored = load_program(turn.state, plan)
    assert stored is not None and turn.adapter is not None
    unpinned = Draft.model_validate(
        {
            "steps": [
                {
                    "id": "oda",
                    "op": "read",
                    "measure": "official development assistance",
                    "who": [{"name": "Malawi", "role": "recipient"}],
                    "across": ["donor"],
                    "from": "1960",
                    "to": "2024",
                },
                MALAWI_PROGRAM["steps"][1],
            ]
        }
    )
    store_program(turn.state, plan, unpinned)
    stated = statement(
        plan, to_origin=windowed_origins(turn.state), alignments=ALIGNMENTS_SLOT.read(turn.state)
    )
    (read,) = [r for r in stated.evidence_requirements if r.id == "oda"]
    requirements = [
        read.model_dump(mode="json"),
        {
            "id": "oda_whole",
            "whole_of": {"part": "oda", "axis": "donor"},
            "source_spec_id": MALAWI_SPEC,
        },
    ]
    revised = await turn.adapter.revise(
        ctx=turn.ctx,
        prior_plan=plan.model_dump(mode="json"),
        evidence_requirements=requirements[:1],
        inherits={},
    )
    assert "plan" in revised, revised
    switched_plan = Plan.model_validate(revised["plan"])
    turn.state["plan"] = switched_plan.model_dump_json()

    repinned_program(turn.state, plan, switched_plan, requirements)

    carried = load_program(turn.state, switched_plan)
    assert carried is not None
    (step,) = [s for s in carried.steps if s.id == "oda"]
    assert (step.spec, step.measure, step.who) == (MALAWI_SPEC, None, ())
    _no_rebuild(monkeypatch)
    await turn.script([[("plan", MALAWI_PROGRAM)]])
    amended = await turn.run(
        {"plan": switched_plan.model_dump(mode="json"), "answer": {"amendment": "Use 2023."}}
    )
    assert isinstance(amended, Next) and amended.label == "ok", amended


def test_a_switch_patch_carries_the_answer_mode_and_refuses_a_changed_decline() -> None:
    plan = Plan.model_validate(
        {
            "question": "q",
            "status": "pending_approval",
            "evidence_requirements": [
                {
                    "kind": "dataset",
                    "id": "oda",
                    "measure": "ODA",
                    "entities": [{"name": "Malawi", "role": "recipient"}],
                    "period": {"start": 2020, "end": 2024},
                    "source_spec_id": MALAWI_SPEC,
                }
            ],
        }
    )
    before = Proposal(answer_mode=AnswerMode.COMPUTED)
    after = Proposal(answer_mode=AnswerMode.SERIES)

    patch = switch_outcome.proposal_patch(before, after, plan)
    declined = switch_outcome.proposal_patch(
        before,
        Proposal(
            answer_mode=AnswerMode.COMPUTED,
            declined=({"ask": "a", "code": "no_operation_covers", "ask_ref": 0},),
        ),
        plan,
    )

    assert not isinstance(patch, Refused) and patch["answer_mode"] == "series"
    assert isinstance(declined, Refused)


_FRANCE_ONE_TOTAL = {
    "steps": [
        *FRANCE_SECTOR_SHARES["steps"][:3],
        {**FRANCE_SECTOR_SHARES["steps"][0], "id": "whole"},
        {"id": "total", "op": "aggregate", "of": "whole", "how": "sum"},
        {
            "id": "shares",
            "op": "share_of",
            "of": "sectors",
            "per": "total",
            "how": "share",
            "ask": [1],
        },
    ]
}


_FRANCE_ONE_TOTAL_ECHOED = {
    "steps": [
        *_FRANCE_ONE_TOTAL["steps"][:-1],
        {**_FRANCE_ONE_TOTAL["steps"][-1], "picked": {"scope": "per_axis"}},
    ]
}
_FRANCE_SHARE_LEFT_OUT = {"steps": FRANCE_SECTOR_SHARES["steps"][:3]}
_FRANCE_TWO_SHARES = {
    "steps": [
        *FRANCE_SECTOR_SHARES["steps"],
        {**FRANCE_SECTOR_SHARES["steps"][-1], "id": "shares_again"},
    ]
}
_FRANCE_TWO_ONE_TOTAL = {
    "steps": [
        *_FRANCE_ONE_TOTAL["steps"],
        {**_FRANCE_ONE_TOTAL["steps"][-1], "id": "shares_again"},
    ]
}


async def _picked_per_member(program: dict[str, Any]) -> tuple[_Turn, Plan]:
    turn = await _Turn.open(FRANCE)
    await turn.script([[("plan", program)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    stored = load_program(turn.state, _plan(turn))
    assert stored is not None
    dumped = _plan(turn).model_dump(mode="json")
    picked = {d["slot"] for d in dumped["decisions"] if "per_axis" in d["options"]}
    for decision in dumped["decisions"]:
        if decision["slot"] in picked:
            decision.update(
                chosen="per_axis",
                resolved_by="user",
                fixes={**decision["fixes"], "denominator_scope": "per_axis"},
            )
    shares = set()
    for requirement in dumped["evidence_requirements"]:
        if picked & set(requirement.get("decision_ids") or ()):
            requirement["denominator_scope"] = "per_axis"
            shares.add(requirement["id"])
    dumped["translation"] = dumped["workflow"] = None
    plan = Plan.model_validate(dumped)
    turn.state["plan"] = plan.model_dump_json()
    store_program(
        turn.state,
        plan,
        stored.model_copy(
            update={
                "steps": tuple(
                    s.model_copy(update={"picked": Picked(scope="per_axis")})
                    if s.id in shares
                    else s
                    for s in stored.steps
                )
            }
        ),
    )
    return turn, plan


@pytest.mark.parametrize(
    ("kind", "prior", "drafts"),
    [
        ("repair", FRANCE_SECTOR_SHARES, [_FRANCE_ONE_TOTAL] * 3),
        ("repair-two-shares", _FRANCE_TWO_SHARES, [_FRANCE_TWO_ONE_TOTAL] * 3),
        ("amendment-echoed", FRANCE_SECTOR_SHARES, [_FRANCE_ONE_TOTAL_ECHOED] * 3),
        ("amendment-returns", FRANCE_SECTOR_SHARES, [_FRANCE_ONE_TOTAL, FRANCE_SECTOR_SHARES]),
        ("amendment-twice", FRANCE_SECTOR_SHARES, [_FRANCE_ONE_TOTAL] * 3),
        (
            "amendment-left-out-then-one-total",
            FRANCE_SECTOR_SHARES,
            [_FRANCE_SHARE_LEFT_OUT, _FRANCE_ONE_TOTAL, _FRANCE_ONE_TOTAL],
        ),
    ],
    ids=[
        "repair",
        "repair-two-shares",
        "amendment-echoed",
        "amendment-returns",
        "amendment-twice",
        "amendment-left-out-then-one-total",
    ],
)
async def test_a_redraft_dividing_a_picked_share_by_one_total(
    kind: str, prior: dict[str, Any], drafts: list[dict[str, Any]]
) -> None:
    """On a repair the draft ends the entry on a final refusal naming each pick. On an amendment the
    first such draft is answered naming the pick, and sending the one total again is the change
    asking for it.
    """
    turn, plan = await _picked_per_member(prior)
    await turn.script([[("plan", draft)] for draft in drafts])
    runs: list[MinimalRun] = []
    planner = planner_adapter.run_minimal_planner

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        runs.append(run := await planner(state, **kwargs))
        return run

    opened: dict[str, Any] = {"plan": plan.model_dump(mode="json")}
    if kind.startswith("repair"):
        opened["refusal"] = {
            "code": "degenerate_sides",
            "message": "Each sector divides by itself.",
        }
    else:
        opened["answer"] = {"amendment": "Show each sector's share of France's total ODA."}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(planner_adapter, "run_minimal_planner", drafting)
        done = await turn.run(opened)

    (run,) = runs
    if kind.startswith("repair"):
        assert isinstance(done, Next) and done.label == "pending_refusal", done
        chosen = ""
        labels = []
        for requirement in plan.evidence_requirements:
            for decision in plan.decisions:
                if decision.slot in getattr(requirement, "decision_ids", ()) and (
                    decision.resolved_by is ResolvedBy.USER
                ):
                    chosen = titles.card_choice_text(
                        "per_axis", plan, options=decision.options, decision=decision
                    )
                    labels.append(steps_.step_label(requirement.id, plan))
        assert len(set(labels)) == len(run.picks_not_held) == (2 if "two" in kind else 1)
        assert done.output["refusal_note"].startswith(
            f'The plan could not keep your choice of "{chosen}" for what each share is a '
            f"share of, on {' and '.join(labels)}, so nothing was recorded."
        )
        assert (len(run.drafts), run.code) == (1, ProblemCode.USER_PICK_NOT_HELD)
        assert _plan(turn) == plan
        stored = load_program(turn.state, plan)
        assert stored is not None
        assert {s.id for s in stored.steps if s.picked == Picked(scope="per_axis")} == set(
            run.picks_not_held
        )
        return
    said = [[(p["code"], p["field"]) for p in answer] for answer in run.answers]
    one_total = ("picked_step_dropped", "picked")
    if kind == "amendment-left-out-then-one-total":
        assert ("picked_step_dropped", "id") in said[0]
        assert said[1] == [one_total]
    else:
        assert said[0] == [one_total]
    if kind == "amendment-returns":
        (kept,) = [
            d for d in (run.proposals[1] or {})["args"]["decisions"] if d["slot"] == "shares_total"
        ]
        assert (kept["chosen"], kept["resolved_by"]) == ("per_axis", "user")
        return
    assert isinstance(done, Next) and done.label == "ok", done
    assert len(run.drafts) == len(run.answers) + 1
    stored = load_program(turn.state, _plan(turn))
    assert stored is not None
    assert all(step.picked is None for step in stored.steps)


async def test_a_one_total_warning_is_said_again_after_a_resume() -> None:
    turn, plan = await _picked_per_member(FRANCE_SECTOR_SHARES)
    await turn.script(
        [
            [("plan", _FRANCE_ONE_TOTAL)],
            [("ask_user", _ASK)],
            [("plan", _FRANCE_ONE_TOTAL)],
            [("plan", _FRANCE_ONE_TOTAL)],
        ]
    )
    runs: list[MinimalRun] = []
    planner = planner_adapter.run_minimal_planner

    async def drafting(state: dict[str, Any], **kwargs: Any) -> MinimalRun:
        runs.append(run := await planner(state, **kwargs))
        return run

    opened = {
        "plan": plan.model_dump(mode="json"),
        "answer": {"amendment": "Show each sector's share of France's total ODA."},
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(planner_adapter, "run_minimal_planner", drafting)
        paused = await turn.run(opened)
        assert isinstance(paused, Pause), paused
        done = await turn.resume(opened, _text_answer("Each sector's own total."))

    assert isinstance(done, Next) and done.label == "ok", done
    one_total = [("picked_step_dropped", "picked")]
    assert [[(p["code"], p["field"]) for p in a] for run in runs for a in run.answers] == [
        one_total,
        one_total,
    ]
    stored = load_program(turn.state, _plan(turn))
    assert stored is not None
    assert all(step.picked is None for step in stored.steps)


def test_every_revision_key_a_switch_sets_is_an_argument_of_revise() -> None:
    """`PlannerAdapter._picked` spreads the revision into `revise`."""
    keys = switch_outcome.Revision.__required_keys__ | switch_outcome.Revision.__optional_keys__
    parameters = inspect.signature(PlannerAdapter.revise).parameters

    assert keys
    assert keys <= {
        name for name, p in parameters.items() if p.kind is inspect.Parameter.KEYWORD_ONLY
    }


_STORED = {
    "malawi-count": (MALAWI, MALAWI_PROGRAM),
    "zambia-years": (ZAMBIA, ZAMBIA_DEBT),
    "guatemala-sum": (GUATEMALA, GUATEMALA_SUM),
    "france-shares": (FRANCE, FRANCE_SHARES),
}


async def _revised_options(
    adapter: Any, ctx: Any, state: dict[str, Any], plan: Plan
) -> tuple[int, int, list[tuple[str, str, str]]]:
    before = sum(plan_display.switchable_decision(d) for d in plan.decisions)
    offered = offered_slots(state, plan)
    context = switch_context(state, plan)
    met: list[tuple[str, str, str]] = []
    for decision in plan.decisions:
        if decision.slot not in offered:
            continue
        for option in decision.options:
            if option == decision.chosen:
                continue
            pick = DecisionPick.on_card(
                context.stated,
                slot=decision.slot,
                chosen=option,
                sited=decision.slot in context.sites,
            )
            outcome = switch_outcome.switch_outcome(context, pick)
            assert not isinstance(outcome, Refused), (decision.slot, option, outcome)
            assert isinstance(outcome, Applied) or decision.slot.startswith("user_prices_")
            if not isinstance(outcome, Applied):
                met.append((decision.slot, option, "redraft"))
                continue
            kept = copy.deepcopy(state)
            revised = await adapter.revise(
                ctx=ctx, prior_plan=plan.model_dump(mode="json"), inherits={}, **outcome.revision
            )
            state.clear()
            state.update(kept)
            stage = "applied" if "plan" in revised else str(revised["refused"].get("stage"))
            met.append((decision.slot, option, stage))
    return before, len(offered), met


@pytest.mark.parametrize("fixture", sorted(_STORED))
async def test_every_switch_the_card_offers_on_a_stored_program_is_applied(fixture: str) -> None:
    """The France share's per-sector denominator makes no valid plan, so the card hides that row."""
    task, program = _STORED[fixture]
    turn = await _Turn.open(task)
    await turn.script([[("plan", program)]])
    drafted = await turn.run()
    assert isinstance(drafted, Next) and drafted.label == "ok", drafted
    assert turn.adapter is not None

    async with turn._conversation():
        _, offered, met = await _revised_options(turn.adapter, turn.ctx, turn.state, _plan(turn))

    if fixture == "france-shares":
        assert (offered, met) == (0, [])
    else:
        assert offered and met
        assert [m for m in met if m[2] != "applied"] == []
    assert len(turn.model.requests) == 1


_LEGACY_ROWS: dict[str, list[int]] = {"before": [], "offered": []}


@pytest.mark.parametrize(
    "legacy",
    [pytest.param(plan, id=plan["id"]) for plan in LEGACY_PLANS],
)
async def test_every_switch_the_card_offers_on_a_legacy_plan_passes_admission(
    legacy: dict[str, Any],
) -> None:
    """The recorded calls have none for a revised plan, so a stage past admission is left uncounted."""
    entry.quiet_logs()
    task_id, label = legacy["id"].split("/")
    task = _LEGACY_VIEWS[task_id]
    payload = next(p for p in validate.task_payloads(task) if p.label.replace(" ", "-") == label)
    recording = recordings.load_recording(task.recording_id)
    surface = entry.recorded_surface(recording, schemas=await validate.tool_schemas())
    run = await validate.accepted_run(task, recording, payload, surface.translation)
    assert run.error is None, run.error
    translation = surface.translation
    adapter = PlannerAdapter(
        settings=Settings(),
        agent_settings=AgentSettings(),
        surface=surface.tools,
        translate=build_translate(
            surface=translation,
            resolve_entities=translation.resolve_entities,
            anchor_read=entry.no_anchor_read,
            describe_nodes=translation.describe_nodes,
        ),
    )
    plan = Plan.model_validate(legacy["plan"])
    state = run.state
    state["plan"] = plan.model_dump_json()

    before, offered, met = await _revised_options(adapter, node_ctx(state=state), state, plan)

    _LEGACY_ROWS["before"].append(before)
    _LEGACY_ROWS["offered"].append(offered)
    assert [m for m in met if m[2] in ("admission", "scope")] == []


async def test_a_plan_the_server_revises_is_read_on_the_draft_sessions_clock() -> None:
    turn, _, _, done = await _switched_on(MALAWI, MALAWI_PROGRAM, "top_donors_n", "5")
    assert isinstance(done, Next) and done.label == "ok"
    steps = session_steps(turn.state)

    read = turn.state[PLAN_READ_STATE_KEY]

    assert [step.record for step in steps] == list(range(len(steps)))
    assert read == len(steps) - 1
    assert DraftCall(turn.state).records_read() == len(steps)


async def test_after_an_amendment_a_kept_read_carries_the_units_the_plan_states() -> None:
    turn, drafted = await _drafted_malawi()
    slot = unit_slot(MALAWI_SPEC)
    unit = Unit(currency="USD", prices="constant", base_year=2023)
    dumped = drafted.model_dump(mode="json")
    dumped["decisions"].append(
        Decision(
            slot=slot,
            description="Which unit the parts read in.",
            options=["constant 2023 prices in USD", CURRENT_PRICES],
            chosen="constant 2023 prices in USD",
            resolved_by=ResolvedBy.USER,
            rationale="The user chose it.",
            fixes=DecisionFixes(unit=unit),
        ).model_dump(mode="json")
    )
    for requirement in dumped["evidence_requirements"]:
        if requirement["id"] == "oda":
            requirement["decision_ids"].append(slot)
            requirement["unit"] = unit.model_dump(mode="json", exclude_none=True)
    plan = Plan.model_validate(dumped)
    note_step(turn.state, Step(kind="answer", body={"result": {"amendment": "Use 2023."}}))
    assert prices_answers(DraftCall(turn.state)).released

    units = user_units(turn.state, plan)

    assert units == {MALAWI_SPEC: unit.model_dump(mode="json", exclude_none=True)}


def test_a_legacy_row_the_server_cannot_state_is_hidden() -> None:
    plan = Plan.model_validate(
        next(
            p["plan"] for p in LEGACY_PLANS if p["id"] == "growth-uk-total-oda-2010-2025/reference"
        )
    )
    (change,) = [d for d in plan.decisions if d.slot == "growth_change_type"]
    state = {"plan": plan.model_dump_json()}

    assert plan_display.switchable_decision(change)
    assert "growth_change_type" not in offered_slots(state, plan)
    assert not plan_display.switchable_decision(change, offered=offered_slots(state, plan))


async def test_a_switch_touching_a_requirement_the_card_keeps_is_refused() -> None:
    turn, plan = await _drafted_malawi()
    context = switch_context(turn.state, plan)
    pick = DecisionPick.on_card(context.stated, slot="top_donors_n", chosen="5")
    assert context.before is not None
    patch = {
        "evidence_requirements": [{"id": "oda", "kind": "dataset"}],
        "removed_evidence_requirements": [],
        "decisions": [],
        "removed_decisions": [],
    }

    refused = switch_outcome._pick_rules(pick, patch, context.before.proposal)

    assert isinstance(refused, Refused)


@pytest.mark.parametrize("order", ["amendment", "approval-then-repair", "prices-redraft"])
async def test_a_unit_switch_holds_its_unit_through_each_later_entry(order: str) -> None:
    """The earlier unit answer is still in the session, and the switched unit must win."""
    turn, drafted = await _drafted_malawi()
    slot = unit_slot(MALAWI_SPEC)
    answered = Unit(currency="USD", prices="current")
    switched = Unit(currency="USD", prices="constant", base_year=2023)
    turn.state[ORCHESTRATOR_UNIT_SERVED_KEY] = {
        MALAWI_SPEC: ServedUnit(
            spec_id=MALAWI_SPEC, unit=answered, group=MALAWI_SPEC, chosen=answered
        ).model_dump(mode="json")
    }
    dumped = drafted.model_dump(mode="json")
    dumped["decisions"].append(
        Decision(
            slot=slot,
            description="Which unit the parts read in.",
            options=["constant 2023 prices in USD", "current prices in USD"],
            chosen="constant 2023 prices in USD",
            resolved_by=ResolvedBy.USER,
            rationale="The user chose it.",
            fixes=DecisionFixes(unit=switched),
        ).model_dump(mode="json")
    )
    for requirement in dumped["evidence_requirements"]:
        if requirement["id"] == "oda":
            requirement["decision_ids"].append(slot)
            requirement["unit"] = switched.model_dump(mode="json", exclude_none=True)
    plan = Plan.model_validate(dumped)
    turn.state[PLAN_READ_STATE_KEY] = len(session_steps(turn.state))
    if order == "amendment":
        note_step(turn.state, Step(kind="answer", body={"result": {"amendment": "Use 2023."}}))
    elif order == "approval-then-repair":
        turn.state[PLAN_READ_STATE_KEY] = DraftCall(turn.state).records_read()
    else:
        other = "spec_" + "1" * 32
        switch_outcome.note_switch(
            turn.state,
            DecisionPick(
                slot=f"user_prices_{other}",
                chosen=CONSTANT_PRICES,
                origin_fixes=DecisionFixes(),
                replaced_readings=(),
                replaced_kinds=(),
                cited_by_every=(),
                cited_by_any=(),
                kept_requirements={},
                kept_decisions={},
            ),
            resuming=False,
        )

    units = user_units(turn.state, plan)

    assert units[MALAWI_SPEC] == switched.model_dump(mode="json", exclude_none=True)
