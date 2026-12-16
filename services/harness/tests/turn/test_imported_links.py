"""A version 1 dataset on record is imported through dfo-apis' route 5 once a
conversation: the link each import answers, or its refusal for good, rides on the
turn's record into the later turns' ledgers (`harness.turn.slots.units.imported_links`)."""

from __future__ import annotations

from typing import Any

import pytest
from harness.cards.units.offer import unit_offer
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.slots.keys import ORCHESTRATOR_PRIOR_LEDGER_KEY, ORCHESTRATOR_SPECS_KEY
from harness.turn.slots.units import (
    definitions_on_record,
    held_currency_offers,
    record_imported_definitions,
)
from testkit.harness.data_mcp_definitions import (
    SearchStub,
    StubDataset,
    dataset_unknown,
    described_part,
    problem,
    serving_apis,
)

from ..support.turn.version_1_france_kenya import FK_GROSS, FRANCE_KENYA

_IMPORTED = "spec_" + "9" * 32
_DEFINITION: dict[str, Any] = {
    "identity_version": 2,
    "shape": {"measure": "dcid:Amount", "population_type": "dcid:ODA"},
    "roles": {"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    "window": {"kind": "all"},
    "unit": {"currency": "USD", "prices": "current"},
}


def _turn_state(conversation: ConversationState) -> dict[str, Any]:
    """A turn's session state over the version 1 France to Kenya block, with the
    conversation's prior ledger as `harness.studio.answers` seeds it."""
    state: dict[str, Any] = {ORCHESTRATOR_SPECS_KEY: {FK_GROSS: FRANCE_KENYA}}
    if ledger := conversation.prior_ledger_state():
        state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = ledger
    return state


async def _two_turns(search: SearchStub) -> tuple[ConversationState, list[int]]:
    """Two turns of one conversation, each asking for the imports its state needs, the
    first closed with its records kept. Returns the conversation and each turn's count
    of datasets asked."""
    conversation = ConversationState(conversation_id="conv")
    asked: list[int] = []
    async with serving_apis(search):
        conversation.begin_turn()
        state = _turn_state(conversation)
        asked.append(await record_imported_definitions(state))
        keep_turn_records(conversation, state)
        conversation.close_turn(final_text="done")
        conversation.begin_turn()
        asked.append(await record_imported_definitions(_turn_state(conversation)))
    return conversation, asked


async def test_a_version_1_dataset_is_imported_once_a_conversation() -> None:
    """The first turn imports the dataset; the next reads the link its record keeps,
    calls dfo-apis no more, and keys the part by the imported definition."""
    imported = StubDataset(
        part=described_part(_IMPORTED, "Aid from France to Kenya"), definition=_DEFINITION
    )
    search = SearchStub(imports={FK_GROSS: imported})

    conversation, asked = await _two_turns(search)

    assert (asked, search.imported) == ([1, 0], [FK_GROSS])
    assert conversation.turns[0]["imported"] == {
        FK_GROSS: {"dataset_id": _IMPORTED, "definition": _DEFINITION}
    }
    later = _turn_state(conversation)
    assert definitions_on_record(later)(FK_GROSS) == _DEFINITION
    assert conversation.held_definition(FK_GROSS) == _DEFINITION


@pytest.mark.parametrize(
    ("refusal", "asked", "kept"),
    [
        (problem(422, "no_family", "stop", "No family holds it."), [1, 0], True),
        (
            problem(400, "request_invalid", "fix", "Not a definition.", pointer="/import/shape"),
            [1, 0],
            True,
        ),
        (problem(503, "service_unavailable", "retry", "Try again."), [1, 1], False),
        (dataset_unknown("spec_import"), [1, 1], False),
        (
            problem(400, "request_invalid", "fix", "Unknown member.", pointer="/base"),
            [1, 1],
            False,
        ),
    ],
    ids=["refused-for-good", "invalid-definition", "retryable", "unknown-route", "invalid-call"],
)
async def test_a_refused_import_is_kept_and_a_retryable_one_asked_again(
    refusal: dict[str, Any], asked: list[int], kept: bool
) -> None:
    """The importer's own refusal of the definition is the import's lasting answer: the
    record keeps it and no later turn asks again, and the part keys by its spec_id. Any
    other refusal, retryable or naming the route or the call, as a misconfigured
    dfo-apis answers, keeps nothing, so the next turn asks again."""
    search = SearchStub(imports={FK_GROSS: refusal})

    conversation, counts = await _two_turns(search)

    assert counts == asked
    assert ("imported" in conversation.turns[0]) is kept
    if kept:
        assert conversation.turns[0]["imported"] == {FK_GROSS: {"refused": refusal["code"]}}
    assert definitions_on_record(_turn_state(conversation))(FK_GROSS) is None


async def test_an_import_reads_its_dataset_s_currencies_once_into_the_conversation() -> None:
    """The turn that imports a version 1 dataset reads route 7's currencies of the
    dataset it imports to, once a conversation; the turn's record holds them once, and a
    later turn offers the version 1 part's units from them, not from its
    `unit_conversion`."""
    imported = StubDataset(
        part=described_part(_IMPORTED, "Aid from France to Kenya"),
        definition=_DEFINITION,
        currencies=(_FRANCS,),
    )
    search = SearchStub(imports={FK_GROSS: imported})

    conversation, asked = await _two_turns(search)

    assert asked == [1, 0]
    assert search.options == [(_IMPORTED, "currency")]
    kept = conversation.turns[0]["currencies"]
    assert {key: [item["id"] for item in items] for key, items in kept.items()} == {
        _IMPORTED: ["XAF"]
    }
    held = held_currency_offers(_turn_state(conversation))
    offer = unit_offer([FRANCE_KENYA], currencies=held)
    assert offer is not None
    assert [currency.code for currency in offer.currencies] == ["XAF"]
    assert held[FK_GROSS] is held[_IMPORTED]


# Route 7's `role=currency` item for CFA francs, current and constant prices.
_FRANCS: dict[str, Any] = {
    "id": "XAF",
    "label": "CFA francs",
    "current": {
        "coverage": {"from": 2010, "to": 2022},
        "edit": {"base": _IMPORTED, "set": {"unit": {"currency": "XAF", "prices": "current"}}},
    },
    "constant": {
        "coverage": {"from": 2010, "to": 2022},
        "base_years": {"from": 2015, "to": 2022},
        "base_year": 2022,
        "edit": {
            "base": _IMPORTED,
            "set": {"unit": {"currency": "XAF", "prices": "constant", "base_year": 2022}},
        },
    },
}
