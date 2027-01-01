"""Turns stored by the planner that proposed through `propose_plan`, as Studio loads them.

They have version 1 spec blocks, so the load converts the conversation and closes the open turn
`abandoned`, keeping its readings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.db.conversion import ConversionOutcome, StoredValues
from harness.turn.conversation.pending import PendingInterrupt
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.convert import converted
from harness.turn.conversation.store.serialize import (
    COMPONENT_ITEM_PREFIX,
    KEY_CONVERTED,
    TURN_ITEM_PREFIX,
    apply_delta,
    serialize_durable,
    stored_in,
)
from harness.turn.slots.keys import ORCHESTRATOR_SEARCHES_KEY, ORCHESTRATOR_SPECS_KEY
from harness.wire.frames import ElicitationRequest, PlanProposed
from harness.wire.units import BaseYearSpan
from testkit.harness.data_mcp_definitions import SearchStub, recorded_imports, serving_apis

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "old_planner_state"

MALAWI_SPEC = "spec_5620a71d7e0ecac900dda6ef6fb85124"


def _stored(fixture: str, pause: PendingInterrupt) -> StoredValues:
    stored = json.loads((FIXTURES / fixture).read_text())
    state: dict[str, Any] = stored["state"]
    conversation = ConversationState(conversation_id="conversation")
    conversation.turn.user_message = stored["records"][0]["body"]["text"]
    conversation.turn.readings = list(state[ORCHESTRATOR_SEARCHES_KEY])
    conversation.pending = {pause.adk_id: pause}
    places = stored_in()
    # A conversation stored before Studio read `/v2` has no conversion stamp.
    turn_state = {
        key: value
        for key, value in serialize_durable(conversation).items()
        if places.get(key) == "turn_state" and key != KEY_CONVERTED
    }
    return StoredValues(
        turn_state=turn_state,
        open_turn=(
            {key: value for key, value in state.items() if key != ORCHESTRATOR_SPECS_KEY},
            *state[ORCHESTRATOR_SPECS_KEY].values(),
        ),
    )


def _loaded(values: StoredValues) -> ConversationState:
    conversation = ConversationState(conversation_id="conversation")
    apply_delta(
        conversation,
        {
            **values.turn_state,
            **{f"{TURN_ITEM_PREFIX}{index}": record for index, record in enumerate(values.turns)},
            **{f"{COMPONENT_ITEM_PREFIX}{key}": entry for key, entry in values.components.items()},
        },
    )
    return conversation


@pytest.mark.parametrize(
    ("fixture", "pause"),
    [
        pytest.param(
            "paused_on_ask.json",
            PendingInterrupt(adk_id="ask", kind="elicitation"),
            id="paused-on-ask",
        ),
        pytest.param(
            "plan_without_program.json",
            PendingInterrupt(adk_id="plan", kind="plan", plan_version=1),
            id="plan-awaiting-approval",
        ),
    ],
)
async def test_a_turn_the_old_planner_left_open_closes_abandoned_at_load(
    fixture: str, pause: PendingInterrupt
) -> None:
    values = _stored(fixture, pause)
    assert _loaded(values).pending

    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert conversion.abandoned
    moved = recorded_imports()["imports"][MALAWI_SPEC]["dataset"]
    assert conversion.aliases[MALAWI_SPEC] == moved
    conversation = _loaded(conversion.values)
    assert conversation.pending == {}
    (closed,) = conversation.turns
    assert closed["error"] == "abandoned"
    assert [reading["spec_id"] for reading in closed["readings"]] == [moved]


@pytest.mark.parametrize("pause", ["unit_question", "plan_card_with_a_unit_row"])
async def test_a_pause_that_offers_units_by_first_and_last_base_year_loads_and_closes(
    pause: str,
) -> None:
    """The base years load as one span and are stored again in that form alone."""
    turn_state = json.loads((FIXTURES.parent / "turn" / "unit_pauses.json").read_text())[pause]
    assert '"base_year_min": 1970, "base_year_max": 2024' in json.dumps(turn_state["pending"])
    held = _stored("paused_on_ask.json", PendingInterrupt(adk_id="ask", kind="elicitation"))
    values = StoredValues(turn_state=turn_state, open_turn=held.open_turn)

    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert conversion.abandoned
    conversation = _loaded(conversion.values)
    assert conversation.pending == {}
    assert conversation.turns[-1]["error"] == "abandoned"

    loaded = _loaded(values)
    (open_pause,) = loaded.pending.values()
    (frame,) = open_pause.frames
    if pause == "unit_question":
        assert isinstance(frame, ElicitationRequest)
        offers = [open_pause.questions[0].unit, frame.questions[0].unit]
    else:
        assert isinstance(frame, PlanProposed)
        assert open_pause.card is not None
        offers = [
            next(decision.unit for decision in card.decisions if decision.unit is not None)
            for card in (open_pause.card, frame)
        ]
    for offer in offers:
        assert offer is not None
        assert {currency.code: currency.base_years for currency in offer.currencies} == {
            "USD": [BaseYearSpan.model_validate({"from": 1970, "to": 2024})],
            "EUR": [BaseYearSpan.model_validate({"from": 1970, "to": 2024})],
            "KES": None,
        }
    stored = json.dumps(serialize_durable(loaded))
    assert '"base_years": [{"from": 1970, "to": 2024}]' in stored
    assert "base_year_m" not in stored
