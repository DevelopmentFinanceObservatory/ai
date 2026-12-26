"""Route 7's currencies of a dataset are held once a conversation, by dataset id, in its
state (`harness.turn.slots.units.held_currency_offers`): on no spec block, on no frame but
the unit offer built from them, and before a model only as the base years a part naming
constant prices states."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from harness.agents.planner.prompt.brief import render_brief
from harness.cards.units.offer import unit_offer
from harness.pipeline.answer_digest import answer_digest, recorded_answer_digest
from harness.plan.search.envelope import ANSWER_ENTRY_KEY
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import OrchestratorCall
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.serialize import KEY_TURN_CURRENCIES, apply_delta
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.slots.keys import (
    ORCHESTRATOR_CURRENCIES_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from harness.turn.slots.searches import store_search
from harness.turn.slots.units import held_currency_offers, held_part_records
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import (
    SearchStub,
    StubDataset,
    described_part,
    price_edit,
    serving_apis,
)

from ..support.cards.v2_units import CURRENT_USD, constant_usd, unit_option, v2_block
from ..support.tools.orchestrator_tools import FakeExecutor

# A currency noun no other text of the fixtures holds, so its every copy can be counted.
_NOUN = "zorkmids of the held offer"


def _zorkmids(dataset: str) -> dict[str, Any]:
    """Route 7's currency item converting `dataset` to zorkmids."""

    def edit(**unit: Any) -> dict[str, Any]:
        return {"base": dataset, "set": {"unit": {"currency": "ZMK", **unit}}}

    return {
        "id": "ZMK",
        "label": _NOUN,
        "current": {"coverage": {"from": 2010, "to": 2022}, "active": False},
        "constant": {
            "coverage": {"from": 2010, "to": 2022},
            "base_years": [{"from": 2015, "to": 2022}],
            "base_year": 2022,
            "active": False,
        },
        "edits": [
            price_edit("current", edit(prices="current")),
            price_edit("constant", edit(prices="constant", base_year=2022)),
        ],
    }


def _searched(
    state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """`state`, a turn's state, empty by default, after a search whose definite part's
    dataset, `spec_a`, converts to zorkmids on route 7, and the parts the model reads."""
    part = v2_block()[ANSWER_ENTRY_KEY]
    digest = answer_digest(
        {"parts": [part]}, skill_descriptions={}, currencies={"spec_a": [_zorkmids("spec_a")]}
    )
    state = {} if state is None else state
    return state, store_search(state, digest)


def test_a_search_holds_its_dataset_s_currencies_once_and_off_every_block() -> None:
    """The state holds the currencies once, under the dataset id; the stored block, the
    parts the model reads and the planner's brief hold none, and the unit offer reads
    them from the held map."""
    state, readings = _searched()

    assert json.dumps(state).count(_NOUN) == 1
    assert _NOUN not in json.dumps(state[ORCHESTRATOR_SPECS_KEY])
    assert _NOUN not in json.dumps(readings)
    assert _NOUN not in render_brief(state, skill_descriptions={}).text
    offer = unit_offer(
        [state[ORCHESTRATOR_SPECS_KEY]["spec_a"]], currencies=held_currency_offers(state)
    )
    assert offer is not None
    assert [currency.name for currency in offer.currencies] == [_NOUN]


def test_a_turn_record_keeps_one_copy_that_the_next_turn_reads() -> None:
    """The closed turn's record keeps the currencies once, beside blocks that hold none;
    the conversation digest the orchestrator reads holds none, and the next turn reads
    them through its prior ledger, so its search of the same dataset keeps no copy."""
    state, _ = _searched()
    conversation = ConversationState(conversation_id="conv")
    conversation.begin_turn()
    keep_turn_records(conversation, state)
    conversation.close_turn(final_text="done")

    (record,) = conversation.turns
    assert json.dumps(record).count(_NOUN) == 1
    assert _NOUN not in json.dumps(record.get("specs") or {})
    assert _NOUN not in json.dumps(conversation.conversation_digest_state())
    conversation.begin_turn()
    later = {ORCHESTRATOR_PRIOR_LEDGER_KEY: conversation.prior_ledger_state()}
    assert list(held_currency_offers(later)) == ["spec_a"]
    assert list(conversation.held_currencies()) == ["spec_a"]
    _searched(later)
    keep_turn_records(conversation, later)
    conversation.close_turn(final_text="again")
    assert "currencies" not in conversation.turns[1]
    assert json.dumps(conversation.turns).count(_NOUN) == 1


def _search_tool(part: dict[str, Any]) -> Callable[..., Awaitable[Any]]:
    """The orchestrator's `search`, each answer the one part `part`, its digest reading
    dfo-apis for what the conversation does not hold."""

    async def resolver(
        *, parts: list[dict[str, Any]], context: Any = None, held: Any = None
    ) -> dict[str, Any]:
        return await recorded_answer_digest({"parts": [part]}, skill_descriptions={}, held=held)

    tools = build_orchestrator_tools(resolver=resolver, executor=FakeExecutor())
    return next(tool for tool in tools if tool.__name__ == "search")


_DATASET = "spec_" + "a" * 32


@pytest.mark.parametrize("listed", [(_zorkmids(_DATASET),), ()], ids=["one", "none"])
async def test_a_second_search_of_a_held_dataset_reads_no_route_7(
    listed: tuple[dict[str, Any], ...],
) -> None:
    """The conversation holds the dataset's currencies after the first search, an empty
    list among them, so the second search's digest reads route 7 for no dataset, where the
    first read it once."""
    dataset = _DATASET
    part = described_part(dataset, "aid")
    apis = SearchStub([StubDataset(part=part, definition=identity_v2.made(), currencies=listed)])
    search = _search_tool(part)
    ctx = OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1")

    async with serving_apis(apis):
        await search(ctx, [{"variable": "aid"}])
        assert apis.options == [(dataset, "currency")]
        await search(ctx, [{"variable": "aid"}])

    assert apis.options == [(dataset, "currency")]
    assert list(held_part_records(ctx.state).currencies) == [dataset]


@pytest.mark.parametrize("stored_in", ["earlier-turn", "open-turn"])
async def test_a_stored_entry_that_does_not_read_whole_is_read_again_and_replaced(
    stored_in: str,
) -> None:
    """An entry holding one currency that reads and one that does not is no offer: the
    next search of its dataset asks route 7, and the conversation keeps what it lists."""
    dataset = "spec_" + "a" * 32
    part = described_part(dataset, "aid")
    partial = {dataset: [_zorkmids(dataset), {"id": "GBP"}]}
    conversation = ConversationState(conversation_id="conv")
    if stored_in == "earlier-turn":
        conversation.turns = [{"user": "Aid?", "assistant": "Here.", "currencies": partial}]
    conversation.begin_turn()
    state: dict[str, Any] = {
        "surface": "studio",
        ORCHESTRATOR_PRIOR_LEDGER_KEY: conversation.prior_ledger_state() or {},
    }
    if stored_in == "open-turn":
        state[ORCHESTRATOR_CURRENCIES_KEY] = partial
    ctx = OrchestratorCall(state=state, turn_id="turn-1")
    assert dict(held_currency_offers(ctx.state)) == {}
    apis = SearchStub(
        [StubDataset(part=part, definition=identity_v2.made(), currencies=(_zorkmids(dataset),))]
    )

    async with serving_apis(apis):
        await _search_tool(part)(ctx, [{"variable": "aid"}])

    assert apis.options == [(dataset, "currency")]
    keep_turn_records(conversation, ctx.state)
    conversation.close_turn(final_text="done")
    assert list(conversation.held_currencies()[dataset]) == ["ZMK"]


def test_an_open_turn_s_entry_is_loaded_whole_so_one_that_does_not_read_is_not_held() -> None:
    """A stored list of values that are no items is no offer, where an empty list is one:
    route 7 listed no currency. A turn that reads neither again keeps both."""
    conversation = ConversationState(conversation_id="conv")
    held = {"spec_a": ["USD"], "spec_b": []}

    apply_delta(
        conversation,
        {"turn_index": 1, KEY_TURN_CURRENCIES: {"turn_index": 1, "currencies": held}},
    )

    assert dict(conversation.held_currencies()) == {"spec_b": {}}
    keep_turn_records(conversation, {ORCHESTRATOR_CURRENCIES_KEY: held})
    assert conversation.turn.currencies == held


def _dollars(*spans: tuple[int, int]) -> dict[str, Any]:
    """Route 7's US dollar item for `spec_a`, at constant prices over `spans` of base
    years, or at current prices alone with none."""
    item = json.loads(json.dumps(_zorkmids("spec_a")).replace("ZMK", "USD"))
    item["constant"]["base_years"] = [{"from": first, "to": last} for first, last in spans]
    return item if spans else {key: value for key, value in item.items() if key != "constant"}


_BROKEN = {**_dollars((1960, 2025)), "current": "unreadable"}
_IN_CONSTANT_USD = unit_option("USD", "US dollars", base_year=2024)

# The most characters the base years add to a part the model reads, for the most broken
# run of base years dfo-apis lists for a currency.
_MOST_ADDED = 100


@pytest.mark.parametrize(
    ("served", "node"),
    [(CURRENT_USD, "CurrencyUSD"), (_IN_CONSTANT_USD, "ConstantUSD_2024")],
    ids=["open-prices", "served-constant"],
)
@pytest.mark.parametrize(
    ("items", "words"),
    [
        ([_dollars((1960, 2025))], "base years 1960 to 2025"),
        (
            [_dollars((1996, 1996), (2006, 2016), (2018, 2021), (2023, 2025))],
            "base years 1996, 2006 to 2016, 2018 to 2021 and 2023 to 2025",
        ),
        ([_dollars((2015, 2015))], "base year 2015"),
        ([_dollars(), _zorkmids("spec_a")], None),
        ([_BROKEN, _zorkmids("spec_a")], None),
        (None, None),
    ],
    ids=["one-span", "several-spans", "one-year", "no-constant", "entry-unreadable", "list-unread"],
)
def test_a_part_naming_constant_prices_states_the_base_years_on_offer(
    items: list[dict[str, Any]] | None, words: str | None, served: dict[str, Any], node: str
) -> None:
    """The part the model reads states the base years route 7 lists for its own currency,
    and nothing where the currency has none or the list could not be read, though the part
    lists one base year itself. The planner's brief states them on a part served in
    constant prices, the only one whose line names them."""
    part = v2_block(constant_usd(2022), served=served, node=node)[ANSWER_ENTRY_KEY]
    digest = answer_digest(
        {"parts": [part]},
        skill_descriptions={},
        currencies={"spec_a": items} if items is not None else None,
    )
    state: dict[str, Any] = {}

    (reading,) = store_search(state, digest)

    assert reading.get("constant_prices") == words
    bare = {key: value for key, value in reading.items() if key != "constant_prices"}
    assert len(json.dumps(reading)) - len(json.dumps(bare)) <= _MOST_ADDED
    brief = render_brief(state, skill_descriptions={}).text
    in_brief = words if served is _IN_CONSTANT_USD else None
    assert [f for f in brief.split(" | ") if f.startswith("base year")] == (
        [in_brief] if in_brief else []
    )


@pytest.mark.parametrize("window", [(2022, 2022), (2010, 2022)])
def test_a_part_naming_no_constant_prices_states_no_base_years(window: tuple[int, int]) -> None:
    """A part in current dollars states base years only where its prices are open, over
    several years."""
    block = v2_block(constant_usd(2022))
    block[ANSWER_ENTRY_KEY]["coverage"].update({"from": window[0], "to": window[1]})
    digest = answer_digest(
        {"parts": [block[ANSWER_ENTRY_KEY]]},
        skill_descriptions={},
        currencies={"spec_a": [_dollars((1960, 2025))]},
    )

    (reading,) = store_search({}, digest)

    several = window[0] != window[1]
    assert ("open_prices" in reading, "constant_prices" in reading) == (several, several)
