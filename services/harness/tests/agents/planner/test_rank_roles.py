"""A rank stating no reduction over a frame of several roles reads one value per entity only where each other role is one party.

"The top ten recipients of IDA's disbursements in 2022" retrieves IDA as the
donor beside every recipient. Each recipient holds one row in 2022, so the
rank needs no reduction. `harness.plan.model.requirements._rank_reduction_reason` admits the
rank where every role but its axis names one entity (`RoleDimension.single`),
and `propose_plan` reads the pinned source to check that the name binds one
party alone and that no other axis is open
(`harness.agents.planner.submit.pins._rank_roles_expand`). Each pin is the dataset the
route 4 part recorded for one of the planner entry eval's tasks settles on, with its route 6
definition.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from evals.planner_entry import entry
from evals.planner_entry.recordings import load_recording, load_tasks
from harness.agents.planner.reads.reading_pins import HeldReadings, pin_sources
from harness.cards.records.plan import RecordedIdentity
from harness.pipeline.results import Outcome, ProblemCode
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import Decision
from harness.plan.model.requirements import AskAnswer, DatasetRequirement, Entity, RankRequirement
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    ASKS_STATE_KEY,
    PIN_SOURCES_SLOT,
    PinSource,
    current_recorded_identity,
)
from harness.plan.terms.records import Period, RankAmong, RankDirection
from harness.turn.slots.keys import ORCHESTRATOR_PRIOR_LEDGER_KEY

from ...support.agents.decision_drafts import drafts
from ...support.agents.planner_tools import call_planner_tool, planner_tools

ASK = "the top recipients"

POPULATION = Decision(
    slot="population",
    description="Whether to rank every recipient or only the ones named.",
    options=["every recipient", "the recipients named"],
    chosen="every recipient",
    resolved_by="planner_default",
    rationale="The question asks for the top recipients among all of them.",
)


def _pin(task: str) -> PinSource:
    """The pin source of the dataset the one `definite` route 4 part the task's recorded
    search holds settles on, as a planner entry over the replayed search admits it
    (`pin_sources`): the part's block with its route 6 definition."""
    (held,) = (one for one in load_tasks() if one.id == task)
    recording = load_recording(held.id)
    state = asyncio.run(
        entry.orchestrator_state(held, entry.RecordedResolver(recording["searches"]))
    )
    readings = HeldReadings.from_state(state)
    (reading,) = readings.readings
    assert reading.status == "definite"
    (pin,) = pin_sources(state, readings, [reading.spec_id]).values()
    return pin


def _dataset(
    pin: PinSource,
    entities: tuple[Entity, ...],
    *,
    across: tuple[str, ...] = (),
    year: int,
) -> DatasetRequirement:
    return DatasetRequirement(
        id="flows",
        decision_ids=("measure",),
        measure="gross disbursements",
        entities=entities,
        across=across,
        period=Period(start=year, end=year),
        source_spec_id=_spec_id(pin),
    )


def _spec_id(pin: PinSource) -> str:
    assert pin.block is not None
    return str(pin.block["spec_id"])


def _propose(
    pin: PinSource,
    dataset: DatasetRequirement,
    axis: str,
    decision: Callable[..., Decision],
) -> tuple[dict[str, Any], Any]:
    state: dict[str, Any] = {ASKS_STATE_KEY: [ASK]}
    PIN_SOURCES_SLOT.write(state, {_spec_id(pin): pin})
    ctx = SimpleNamespace(state=state, function_call_id=None, run_ended=False, records=[])
    rank = RankRequirement(
        id="ranked",
        decision_ids=("population",),
        input_id=dataset.id,
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        axis=axis,
        limit=10,
    )
    tools = planner_tools()
    result = call_planner_tool(
        tools["propose_plan"],
        question=ASK,
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision(), POPULATION]),
        evidence_requirements=[dataset, rank],
        answered=[AskAnswer(ask=0, outputs=("ranked",))],
        tool_context=ctx,
    )
    return result, ctx


def test_a_rank_beside_one_donor_over_one_year_needs_no_reduction(
    decision: Callable[..., Decision],
) -> None:
    """IDA binds one party on the donor column, and the recipients are the
    open axis the rank orders."""
    pin = _pin("rank-top-ida-recipients-2022")
    ida = Entity(name="International Development Association", role="donor")

    result, ctx = _propose(
        pin, _dataset(pin, (ida,), across=("recipient",), year=2022), "recipient", decision
    )

    assert result["outcome"] == Outcome.OK.value, result
    recorded = load_plan(ctx.state)
    assert recorded is not None
    assert recorded.requirement("ranked").reduction is None


@pytest.mark.parametrize(
    ("task", "entities", "across", "axis", "year", "held"),
    [
        pytest.param(
            "rank-dac-humanitarian-2023",
            (Entity(name="the 32 OECD Development Assistance Committee members", role="donor"),),
            ("recipient",),
            "recipient",
            2023,
            "binds 32 parties",
            id="a-donor-group-read-as-its-members",
        ),
        pytest.param(
            "aggregate-two-donors-yearly",
            (
                Entity(name="United States", role="donor"),
                Entity(name="Kenya", role="recipient"),
            ),
            (),
            "recipient",
            2022,
            "binds 2 parties on its column",
            id="a-source-binding-another-donor-beside-the-one-named",
        ),
        pytest.param(
            "rank-top-donors-malawi",
            (
                Entity(name="Malawi", role="recipient"),
                Entity(name="United Kingdom", role="donor"),
                Entity(name="United States", role="donor"),
            ),
            (),
            "donor",
            2022,
            "leaves an axis open",
            id="every-donor-left-open",
        ),
    ],
)
def test_a_rank_beside_a_role_holding_several_parties_states_a_reduction(
    decision: Callable[..., Decision],
    task: str,
    entities: tuple[Entity, ...],
    across: tuple[str, ...],
    axis: str,
    year: int,
    held: str,
) -> None:
    """One name on the other role, but Search reads "DAC countries" as the set it
    labels "the 32 OECD Development Assistance Committee members", read as its members;
    the two-donor source binds the United Kingdom beside the United States named; and the
    Malawi source holds every donor open beside the two the rank orders. Each ranked
    entity keeps several rows."""
    pin = _pin(task)

    result, ctx = _propose(pin, _dataset(pin, entities, across=across, year=year), axis, decision)

    assert result["code"] == ProblemCode.INVALID_PLAN.value, result
    assert held in result["message"]
    assert load_plan(ctx.state) is None


def test_a_pin_of_an_earlier_turn_holds_the_definition_that_turn_recorded() -> None:
    """A dataset only an earlier turn searched for pins with the definition the
    conversation recorded for it. Without one, the evidence check refuses its source as
    `identity_unverified`, and the turn cannot calculate over it."""
    task = "rank-top-ida-recipients-2022"
    definition = _pin(task).definition
    recording = load_recording(task)
    (held,) = (one for one in load_tasks() if one.id == task)
    state = asyncio.run(
        entry.orchestrator_state(held, entry.RecordedResolver(recording["searches"]))
    )
    (reading,) = HeldReadings.from_state(state).readings
    later = {
        ORCHESTRATOR_PRIOR_LEDGER_KEY: {"readings": [reading.model_dump(mode="json")]},
    }
    token = current_recorded_identity.set(
        {reading.spec_id: RecordedIdentity(identity=definition)}.get
    )
    try:
        (pin,) = pin_sources(later, HeldReadings.from_state(later), [reading.spec_id]).values()
    finally:
        current_recorded_identity.reset(token)

    assert definition is not None
    assert (pin.earlier_turn, pin.block, pin.definition) == (True, None, definition)
