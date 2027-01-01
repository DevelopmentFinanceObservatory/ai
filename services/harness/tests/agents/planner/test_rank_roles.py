"""A rank with no reduction over several roles reads one value per entity only where each other role
is one party. The source is read too, since one name can bind several.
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
    """Search reads "DAC countries" as 32 members, the second source binds two donors where one is
    named, and the third leaves every donor open.
    """
    pin = _pin(task)

    result, ctx = _propose(pin, _dataset(pin, entities, across=across, year=year), axis, decision)

    assert result["code"] == ProblemCode.INVALID_PLAN.value, result
    assert held in result["message"]
    assert load_plan(ctx.state) is None


def test_a_pin_of_an_earlier_turn_holds_the_definition_that_turn_recorded() -> None:
    """Without a definition the evidence check refuses the source as `identity_unverified`."""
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
