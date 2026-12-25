"""Turns stored by the planner that proposed through `propose_plan`, as Studio loads them.

Each fixture under `fixtures/old_planner_state` is a planner node's state and
transcript as that planner left them, captured from its last build: a turn paused
on its ask (`paused_on_ask.json`) and a turn that drafted a plan with no program
stored beside it, awaiting approval (`plan_without_program.json`). Both hold version
1 spec blocks, so the load that meets them converts the conversation
(`harness.turn.conversation.store.convert.converted`), dfo-apis answering each import
as its recorded answer does, and closes the open turn `abandoned`: its pause is
dropped, so neither the ask nor the plan card can be answered, and the turn's
readings are kept on the `/v2` datasets their blocks import to. No network.

`fixtures/turn/unit_pauses.json` holds the `turn_state` rows of two pauses that offer units, as the
version 1 release stores them, each currency's base years as `base_year_min` and
`base_year_max`: a unit question (`unit_question`) and a plan card with a unit row
(`plan_card_with_a_unit_row`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.db.price_key_rewrite import ConversionOutcome, StoredValues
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
    """The conversation the fixture's turn is open in, as its rows hold it: the turn's
    user message, readings and `pause` in `turn_state`, and its cursor's state and
    spec blocks (`turn_specs` rows) as the open turn."""
    stored = json.loads((FIXTURES / fixture).read_text())
    state: dict[str, Any] = stored["state"]
    conversation = ConversationState(conversation_id="conversation")
    conversation.turn.user_message = stored["records"][0]["body"]["text"]
    conversation.turn.readings = list(state[ORCHESTRATOR_SEARCHES_KEY])
    conversation.pending = {pause.adk_id: pause}
    places = stored_in()
    # A conversation stored before Studio read `/v2` holds no conversion stamp.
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
    """`values` as the conversation state a load reads from them."""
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
    """The load converts the conversation and closes the open turn `abandoned`, its
    pause dropped, so the old planner's ask cannot be answered nor its plan card
    approved, changed or picked on; the turn's record keeps its reading on the `/v2`
    dataset dfo-apis' recorded import names."""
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
    """The conversation converts, its open turn closed `abandoned`, and each offer of
    the pause loads with its base years as one span and is stored again in that form
    alone."""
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
