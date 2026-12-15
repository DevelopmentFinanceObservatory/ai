"""Tests for `harness.cards.units.offer`: the units a unit question offers, read off Search's
blocks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.cards.units.offer import served_unit, unit_offer, unit_phrase, unit_words, whole_units
from harness.plan.search.answer import spec_block_view
from harness.wire.units import UnitChoice, UnitCurrency, UnitOffer, UnitPrices

from ...support.cards.v2_units import constant_usd, v2_block


def _currency(code: str, noun: str, *, low: int = 2000, high: int = 2023) -> dict[str, Any]:
    years = {"start_year": 2000, "end_year": 2023}
    return {
        "code": code,
        "noun": noun,
        "current_years": years,
        "constant_years": years,
        "base_year_min": low,
        "base_year_max": high,
    }


def _block(*currencies: dict[str, Any], **conversion: Any) -> dict[str, Any]:
    return {"resolved": {"unit_conversion": {"currencies": list(currencies), **conversion}}}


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

    offer = unit_offer([spec_block_view(part, part=part)])

    assert offer is not None
    both = [UnitPrices.CURRENT, UnitPrices.CONSTANT]
    assert offer.currencies == [
        UnitCurrency(code=code, name=name, prices=both, base_year_min=2024, base_year_max=2024)
        for code, name in (("USD", "US dollars"), ("NGN", "Nigerian naira"), ("EUR", "euros"))
    ]
    assert offer.start == UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2024)


def test_the_offer_lists_us_dollars_then_each_role_s_currency_and_starts_on_constant() -> None:
    block = _block(
        _currency("EUR", "euros"),
        _currency("KES", "Kenyan shillings"),
        _currency("USD", "US dollars"),
        default_base_year=2030,
        role_currencies={"origin": "EUR", "destination": "KES"},
    )

    offer = unit_offer([block])

    assert offer is not None
    assert offer.presets == ["USD", "EUR", "KES"]
    # The declared base year lies past USD's range, so the start clamps to its end.
    assert offer.start == UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2023)


def test_a_preferred_basis_the_currency_serves_is_the_start() -> None:
    offer = unit_offer([_block(_currency("USD", "US dollars"))], prefer="current")

    assert offer is not None
    assert offer.start == UnitChoice(currency="USD", prices=UnitPrices.CURRENT)


@pytest.mark.parametrize(
    ("other", "shared"),
    [
        (_currency("USD", "US dollars", low=2010, high=2020), (2010, 2020)),
        (_currency("USD", "US dollars", low=2024, high=2025), None),
        (_currency("EUR", "euros"), None),
    ],
    ids=["narrower-range", "disjoint-range", "other-currency"],
)
def test_several_blocks_offer_what_every_one_serves(
    other: dict[str, Any], shared: tuple[int, int] | None
) -> None:
    offer = unit_offer([_block(_currency("USD", "US dollars")), _block(other)])

    if shared is None:
        assert offer is None
        return
    assert offer is not None
    ((currency),) = offer.currencies
    assert (currency.base_year_min, currency.base_year_max) == shared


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
    offer = unit_offer([_block(_currency("USD", "US dollars"))])

    assert unit_words(unit, offer) == words
    assert unit_phrase(unit, offer) == words[0].lower() + words[1:]


def test_a_currency_with_an_inverted_base_year_range_is_left_out() -> None:
    block = _block(_currency("EUR", "euros", low=2023, high=2000), _currency("USD", "US dollars"))

    offer = unit_offer([block])

    assert offer is not None
    assert [currency.code for currency in offer.currencies] == ["USD"]


def test_a_constant_request_without_a_base_year_reads_as_no_served_unit() -> None:
    block = {
        "definition": {
            "identity": {"facets": {"unit": {"request": {"currency": "USD", "prices": "constant"}}}}
        }
    }

    assert served_unit(block) is None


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
