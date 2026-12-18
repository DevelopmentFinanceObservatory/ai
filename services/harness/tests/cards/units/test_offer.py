"""Tests for `harness.cards.units.offer`: the units a unit question offers, read off Search's
blocks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.cards.units.card import UnitCard
from harness.cards.units.changes import card_unit_change
from harness.cards.units.offer import served_unit, unit_offer, unit_phrase, unit_words, whole_units
from harness.plan.search.answer import spec_block_view
from harness.plan.search.dataset_definition import HeldCurrencies, held_currency_map
from harness.wire.units import UnitChoice, UnitCurrency, UnitOffer, UnitPrices

from ...support.cards.v2_units import constant_usd, v2_block


@pytest.mark.parametrize(
    ("options", "offered"),
    [
        (
            [constant_usd(2015), constant_usd(2022), constant_usd(2024, available=False)],
            UnitCurrency(
                code="USD",
                name="US dollars",
                prices=[UnitPrices.CURRENT, UnitPrices.CONSTANT],
                base_year_min=2015,
                base_year_max=2022,
            ),
        ),
        ([constant_usd(2022, available=False)], None),
    ],
    ids=["current-and-constant", "constant-unavailable"],
)
def test_a_v2_part_offers_the_units_its_unit_axis_lists(
    options: list[dict[str, Any]], offered: UnitCurrency | None
) -> None:
    """A `/v2` part converts into the units its unit axis lists with a ready edit, beside
    the unit it is served in: constant prices from the first base year listed to the
    last, the start on the last."""
    offer = unit_offer([v2_block(*options)])

    if offered is None:
        assert offer is None
        return
    assert offer is not None
    assert offer.currencies == [offered]
    assert offer.start == UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2022)


def _held(
    code: str,
    label: str,
    *,
    years: tuple[int, int] = (2000, 2023),
    base_year: int = 2021,
    roles: tuple[str, ...] = (),
    current: bool = True,
) -> dict[str, Any]:
    """Route 7's `role=currency` item for `code` of the dataset `spec_a`: current prices
    stored by an edit where `current`, else listed with neither edit nor active, and
    constant prices over `years`, completing an unnamed base year to `base_year`."""
    coverage = {"from": 2010, "to": 2022}
    unit = {"currency": code, "prices": "constant", "base_year": base_year}
    return {
        "id": code,
        "label": label,
        **({"roles": list(roles)} if roles else {}),
        "current": {
            "coverage": coverage,
            **(
                {
                    "edit": {
                        "base": "spec_a",
                        "set": {"unit": {"currency": code, "prices": "current"}},
                    }
                }
                if current
                else {}
            ),
        },
        "constant": {
            "coverage": coverage,
            "base_years": {"from": years[0], "to": years[1]},
            "base_year": base_year,
            "edit": {"base": "spec_a", "set": {"unit": unit}},
        },
    }


def _holding(
    *items: dict[str, Any], spec_id: str = "spec_a"
) -> tuple[dict[str, Any], HeldCurrencies]:
    """`v2_block` of the dataset `spec_id`, listing constant 2015 US dollars on its unit
    axis, and the conversation's held map holding `items` as the currencies dfo-apis
    converts that dataset to."""
    block = {**v2_block(constant_usd(2015)), "spec_id": spec_id}
    return block, held_currency_map({spec_id: list(items)})


def test_a_v2_part_offers_the_currencies_its_block_holds_over_its_unit_axis() -> None:
    """The held currencies are the offer: each under its noun, constant prices over its
    base-year range, a currency whose current prices route 5 neither stores nor serves
    offered at constant prices alone, US dollars then each role's currency as presets,
    and the start on the base year US dollars complete an unnamed one to. The unit axis,
    listing constant 2015 US dollars alone, is not read."""
    block, held = _holding(
        _held("EUR", "euros", roles=("provider",), current=False),
        _held("USD", "US dollars", years=(1990, 2023), base_year=2021),
        _held("KES", "Kenyan shillings", roles=("recipient",)),
    )

    offer = unit_offer([block], currencies=held)

    both = [UnitPrices.CURRENT, UnitPrices.CONSTANT]
    assert offer == UnitOffer(
        currencies=[
            UnitCurrency(
                code="EUR",
                name="euros",
                prices=[UnitPrices.CONSTANT],
                base_year_min=2000,
                base_year_max=2023,
            ),
            UnitCurrency(
                code="USD", name="US dollars", prices=both, base_year_min=1990, base_year_max=2023
            ),
            UnitCurrency(
                code="KES",
                name="Kenyan shillings",
                prices=both,
                base_year_min=2000,
                base_year_max=2023,
            ),
        ],
        presets=["USD", "EUR", "KES"],
        start=UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2021),
    )


@pytest.mark.parametrize(
    ("other", "shared"),
    [
        (_holding(_held("USD", "US dollars", years=(2010, 2020)), spec_id="spec_b"), (2010, 2020)),
        (_holding(_held("USD", "US dollars", years=(2024, 2025)), spec_id="spec_b"), None),
        (_holding(_held("EUR", "euros"), spec_id="spec_b"), None),
        (_holding(spec_id="spec_b"), None),
        (({**v2_block(constant_usd(2015)), "spec_id": "spec_b"}, {}), (2015, 2015)),
    ],
    ids=["held-narrower", "held-disjoint", "held-other-currency", "held-none", "unit-axis"],
)
def test_parts_holding_currencies_offer_what_every_part_serves(
    other: tuple[dict[str, Any], HeldCurrencies], shared: tuple[int, int] | None
) -> None:
    """Held currencies intersect across parts: a currency is offered over the base years
    every part's range holds, and parts whose ranges share no year, that convert to no
    common currency, or of which one holds an empty list share no offer. A dataset with
    none held offers its unit axis."""
    first, held = _holding(_held("USD", "US dollars"))
    second, theirs = other
    offer = unit_offer([first, second], currencies={**held, **theirs})

    if shared is None:
        assert offer is None
        return
    assert offer is not None
    ((currency),) = offer.currencies
    assert (currency.base_year_min, currency.base_year_max) == shared


# dfo-apis' recorded answer for health aid to Nigeria, whose part lists its unit
# options: current and constant 2024 US dollars, Nigerian naira and euros.
_UNIT_ROWS = (
    Path(__file__).parents[2]
    / "fixtures/answers_v2/unit_rows/answer-definite-fetch.exchanges_0_response_json.json"
)


def test_a_recorded_v2_part_offers_each_currency_its_unit_options_name() -> None:
    """Each currency a recorded part's unit options list is offered under the noun their
    labels give it, with the prices and base year listed, starting on constant US
    dollars."""
    (part,) = json.loads(_UNIT_ROWS.read_text())["parts"]

    offer = unit_offer([spec_block_view(part)])

    assert offer is not None
    both = [UnitPrices.CURRENT, UnitPrices.CONSTANT]
    assert offer.currencies == [
        UnitCurrency(code=code, name=name, prices=both, base_year_min=2024, base_year_max=2024)
        for code, name in (("USD", "US dollars"), ("NGN", "Nigerian naira"), ("EUR", "euros"))
    ]
    assert offer.start == UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2024)


def test_a_base_year_completed_past_the_currency_s_range_starts_on_its_last_year() -> None:
    """Route 7 completes an unnamed US dollar base year to 2030, past the 2000 to 2023 it
    converts at, so the chips start on 2023."""
    block, held = _holding(_held("USD", "US dollars", base_year=2030))

    offer = unit_offer([block], currencies=held)

    assert offer is not None
    assert offer.start == UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2023)


def test_a_preferred_basis_the_currency_serves_is_the_start() -> None:
    block, held = _holding(_held("USD", "US dollars"))

    offer = unit_offer([block], currencies=held, prefer="current")

    assert offer is not None
    assert offer.start == UnitChoice(currency="USD", prices=UnitPrices.CURRENT)


@pytest.mark.parametrize(
    ("unit", "words"),
    [
        (
            UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2023),
            "Constant 2023 US dollars",
        ),
        (UnitChoice(currency="EUR", prices=UnitPrices.CURRENT), "Current EUR"),
    ],
)
def test_a_unit_reads_in_the_offer_s_words_or_by_its_code(unit: UnitChoice, words: str) -> None:
    block, held = _holding(_held("USD", "US dollars"))
    offer = unit_offer([block], currencies=held)

    assert unit_words(unit, offer) == words
    assert unit_phrase(unit, offer) == words[0].lower() + words[1:]


def test_a_currency_with_an_inverted_base_year_range_is_left_out() -> None:
    block, held = _holding(_held("EUR", "euros", years=(2023, 2000)), _held("USD", "US dollars"))

    offer = unit_offer([block], currencies=held)

    assert offer is not None
    assert [currency.code for currency in offer.currencies] == ["USD"]


@pytest.mark.parametrize(
    ("unit", "served"),
    [
        (
            {"currency": "USD", "prices": "current"},
            UnitChoice(currency="USD", prices=UnitPrices.CURRENT),
        ),
        ({"currency": "USD", "prices": "constant"}, None),
    ],
    ids=["current", "constant-without-base-year"],
)
def test_a_constant_unit_without_a_base_year_reads_as_no_served_unit(
    unit: dict[str, Any], served: UnitChoice | None
) -> None:
    """A part whose active unit option states constant prices with no base year, and
    whose unit name names no node, is served in no unit the harness reads."""
    block = v2_block(served={"label": "US dollars", "params": {"unit": unit}}, node=None)

    assert served_unit(block) == served


_EUR_CURRENT_ONLY = UnitCurrency(code="EUR", name="euros", prices=[UnitPrices.CURRENT])
_USD_BOTH = UnitCurrency(
    code="USD",
    name="US dollars",
    prices=[UnitPrices.CURRENT, UnitPrices.CONSTANT],
    base_year_min=2000,
    base_year_max=2023,
)
_CURRENT_EUR = UnitChoice(currency="EUR", prices=UnitPrices.CURRENT)
_CONSTANT_2015_USD = UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2015)


@pytest.mark.parametrize(
    ("currencies", "start", "options"),
    [
        (
            [_USD_BOTH, _EUR_CURRENT_ONLY],
            _CONSTANT_2015_USD,
            ["USD-constant-2015", "USD-current"],
        ),
        (
            [_EUR_CURRENT_ONLY, _USD_BOTH],
            _CURRENT_EUR,
            ["USD-current", "USD-constant-2023"],
        ),
        ([_EUR_CURRENT_ONLY], _CURRENT_EUR, ["EUR-current"]),
    ],
    ids=["start-currency-serves-both", "first-currency-serving-both", "no-currency-serves-both"],
)
def test_whole_units_offer_both_bases_the_start_s_basis_first(
    currencies: list[UnitCurrency], start: UnitChoice, options: list[str]
) -> None:
    offer = UnitOffer(currencies=currencies, presets=[c.code for c in currencies], start=start)

    assert list(whole_units(offer)) == options


def test_a_card_drawing_a_copy_offers_the_currencies_route_7_gives_for_the_copy() -> None:
    """A card moved from Kenya to Uganda draws a copy of its spec. Its unit offer lists
    the currencies route 7 gives for that copy, not the spec's Kenyan shillings."""
    block, _ = _holding()
    held = held_currency_map(
        {
            "spec_a": [_held("USD", "US dollars"), _held("KES", "Kenyan shillings")],
            "spec_copy": [_held("USD", "US dollars"), _held("UGX", "Ugandan shillings")],
        }
    )
    card = UnitCard(spec_id="spec_a", args={}, dataset_id="spec_copy")

    change = card_unit_change(card, block, currencies=held)

    assert change is not None
    assert [c.code for c in change.offer.currencies] == ["USD", "UGX"]
