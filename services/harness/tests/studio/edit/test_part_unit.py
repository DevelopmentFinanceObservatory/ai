"""One answer for a part's unit, read by fetches and card changes through `part_unit`.

The block a part is keyed by is the block it is read by.
"""

from __future__ import annotations

from typing import Any

from harness.cards.units.price_decisions import decided, part_key
from harness.plan.search.answer import entry_block
from harness.plan.search.envelope import ANSWER_ENTRY_KEY
from harness.plan.state.plan_slots import PIN_SOURCES_SLOT, PinSource
from harness.studio.edit import gate
from harness.studio.edit import reads as reads_
from harness.turn.conversation.state import ConversationState
from harness.turn.price_gate import serve_part
from harness.turn.slots.keys import ORCHESTRATOR_PRICE_DECISIONS_KEY, ORCHESTRATOR_PRIOR_LEDGER_KEY
from harness.turn.slots.units import price_decision
from harness.wire.units import UnitChoice, WindowChange
from testkit import identity_v2

from ...support.studio.apply_unit import (
    CONSTANT_2023,
    SPEC,
    Changer,
    change_move,
    spec_block,
)
from ...support.tools.orchestrator_tools import (
    _CONSTANT_2024,
    _TREND,
    _US_TOTAL_ID,
    US_TOTAL_DEFINITION,
    _unit_requests,
    _UnitSearch,
    as_asked,
    oda_dataset,
    stored_copies,
    us_total_part,
    window_edits,
)

_FRANCE_KENYA_DEFINITION = identity_v2.made(
    family="provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
    roles={"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    shape={
        "measure": "amount",
        "measurement_qualifier": "Nominal",
        "population_type": "FinancialFlow",
        "slots": {
            "dac2aAidType": "DAC2aAidType206",
            "financialFlowType": "Disbursement",
            "nettingBasis": "Gross",
        },
        "stat_type": "measuredValue",
    },
    window={"kind": "all"},
)
_CURRENT = UnitChoice.model_validate({"currency": "USD", "prices": "current"})
_PART = us_total_part(_US_TOTAL_ID)
_US_TOTAL = entry_block(_PART)
_KEY = part_key(
    _US_TOTAL_ID, block=_US_TOTAL, definition_of={_US_TOTAL_ID: US_TOTAL_DEFINITION}.get
)


def _shown_us_total() -> dict[str, Any]:
    """No search of this turn has the part."""
    state: dict[str, Any] = {"surface": "studio"}
    PIN_SOURCES_SLOT.write(
        state,
        {
            _US_TOTAL_ID: PinSource(
                block=dict(_US_TOTAL),
                answer=_PART,
                definition=dict(US_TOTAL_DEFINITION),
                settled=True,
            )
        },
    )
    return state


class _Reads:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, args: dict[str, Any], _seconds: float | None) -> dict[str, Any]:
        self.calls.append(args)
        return {"outcome": "ok", "rows": 3}


async def test_a_decided_part_fetched_with_no_block_in_hand_reads_its_block_on_record() -> None:
    """The planner was shown the block, so it is on record."""
    state = _shown_us_total()
    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {_KEY: decided(constant_2024, source="default")}
    search, reads = _UnitSearch(), _Reads()

    gated = await serve_part(
        state,
        part=_US_TOTAL_ID,
        block=None,
        args={"spec_id": _US_TOTAL_ID, "scope": _TREND},
        surface=search,
        get_data=reads,
        block_of=lambda _spec: None,
    )

    assert gated.refusal is None
    (posted,) = _unit_requests(search)
    assert posted == {"base": _US_TOTAL_ID, "set": {"unit": _CONSTANT_2024}}
    assert [call["spec_id"] for call in reads.calls] == search.stored


async def test_a_users_pick_held_under_a_spec_id_is_read_by_a_fetch() -> None:
    """The pick was written under the spec_id when no block was in reach."""
    state = _shown_us_total()
    user = decided(_CURRENT, source="user")
    state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"price_decisions": {_US_TOTAL_ID: user}}
    search, reads = _UnitSearch(), _Reads()

    gated = await serve_part(
        state,
        part=_US_TOTAL_ID,
        block=dict(_US_TOTAL),
        args={"spec_id": _US_TOTAL_ID, "scope": _TREND},
        surface=search,
        get_data=reads,
        block_of=lambda _spec: None,
    )

    assert gated.refusal is None
    assert _unit_requests(search) == []
    assert [call["spec_id"] for call in reads.calls] == [_US_TOTAL_ID]
    assert price_decision(state, _KEY) == user


async def test_a_fetch_that_loses_the_write_is_read_by_the_decision_that_won() -> None:
    """Another reader records current US dollars while the fetch reads in constant prices."""
    state = _shown_us_total()
    user = decided(_CURRENT, source="user")
    search = _UnitSearch()
    calls: list[str] = []

    async def get_data(args: dict[str, Any], _seconds: float | None) -> dict[str, Any]:
        calls.append(args["spec_id"])
        if args["spec_id"] != _US_TOTAL_ID:
            state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {_KEY: user}
        return {"outcome": "ok", "rows": 3}

    gated = await serve_part(
        state,
        part=_US_TOTAL_ID,
        block=dict(_US_TOTAL),
        args={"spec_id": _US_TOTAL_ID, "scope": _TREND},
        surface=search,
        get_data=get_data,
        block_of=lambda _spec: None,
    )

    assert gated.refusal is None
    assert gated.served is None
    assert calls[-1] == _US_TOTAL_ID
    assert price_decision(state, _KEY) == user


async def test_a_card_change_reads_a_pick_held_under_the_parts_spec_id() -> None:
    """The pick is constant 2023 US dollars, and the card is in current ones."""
    part = spec_block()
    conversation = ConversationState(conversation_id="c1")
    decision = decided(UnitChoice.model_validate(CONSTANT_2023), source="user")
    conversation.turns = [{"specs": {SPEC: part}, "price_decisions": {SPEC: decision}}]
    move = change_move(
        "France's aid to Kenya", WindowChange(kind="window", start_year=2010, end_year=2022)
    )
    search = _UnitSearch()
    search.hold(
        oda_dataset(
            SPEC,
            _FRANCE_KENYA_DEFINITION,
            sentence=part[ANSWER_ENTRY_KEY]["sentence"],
            provider="country/FRA",
            years=(1978, 2024),
        )
    )
    changer = Changer()
    read = await gate.read_change(search, move, conversation)  # ty: ignore[invalid-argument-type] -- data-mcp's resolve alone
    assert isinstance(read, reads_.Read)

    gated = await gate.gated_fetch(
        search,  # ty: ignore[invalid-argument-type] -- data-mcp's resolve alone
        changer,  # ty: ignore[invalid-argument-type] -- the one tool a change calls
        conversation,
        move,
        gate.changed_card(move, read),
        read,
        {"unit": {"ref": "CurrencyUSD"}},
    )

    assert not isinstance(gated, str)
    assert _unit_requests(search) == [{"base": SPEC, "set": {"unit": CONSTANT_2023}}]
    (series,) = stored_copies(search)
    assert window_edits(search) == [
        {"base": series, "set": {"window": {"kind": "range", "from": 2010, "to": 2022}}}
    ]
    (fetched,) = changer.fetched()
    assert as_asked(search, fetched["spec_id"]) == series


async def test_a_card_change_over_another_window_reads_route_5_s_copy_over_it() -> None:
    """One edit copies the dataset over the card's new years, so `get_data` is sent no window."""
    part = spec_block()
    conversation = ConversationState(conversation_id="c1")
    conversation.turns = [
        {"specs": {SPEC: part}, "price_decisions": {SPEC: decided(_CURRENT, source="user")}}
    ]
    move = change_move(
        "France's aid to Kenya", WindowChange(kind="window", start_year=2010, end_year=2022)
    )
    search = _UnitSearch()
    search.hold(
        oda_dataset(
            SPEC,
            _FRANCE_KENYA_DEFINITION,
            sentence=part[ANSWER_ENTRY_KEY]["sentence"],
            provider="country/FRA",
            years=(1978, 2024),
        )
    )
    changer = Changer()
    read = await gate.read_change(search, move, conversation)  # ty: ignore[invalid-argument-type] -- data-mcp's resolve alone
    assert isinstance(read, reads_.Read)

    gated = await gate.gated_fetch(
        search,  # ty: ignore[invalid-argument-type] -- data-mcp's resolve alone
        changer,  # ty: ignore[invalid-argument-type] -- the one tool a change calls
        conversation,
        move,
        gate.changed_card(move, read),
        read,
        None,
    )

    assert not isinstance(gated, str)
    assert search.search.edited() == [
        {"base": SPEC, "set": {"window": {"kind": "range", "from": 2010, "to": 2022}}}
    ]
    (fetched,) = changer.fetched()
    assert as_asked(search, fetched["spec_id"]) == SPEC != fetched["spec_id"]
    assert "window" not in (fetched.get("scope") or {})


async def test_a_part_with_no_definition_on_record_is_decided_under_its_spec_id() -> None:
    """The part's prices are still the harness's to choose."""
    state: dict[str, Any] = {"surface": "studio"}

    await serve_part(
        state,
        part=_US_TOTAL_ID,
        block=dict(_US_TOTAL),
        args={"spec_id": _US_TOTAL_ID, "scope": _TREND},
        surface=_UnitSearch(),
        get_data=_Reads(),
        block_of=lambda _spec: None,
    )

    assert _US_TOTAL_ID in state[ORCHESTRATOR_PRICE_DECISIONS_KEY]
