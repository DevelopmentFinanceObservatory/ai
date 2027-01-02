"""Tests for `harness.cards.units.offer`: the units a unit question offers, read off Search's
blocks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.cards.units.card import UnitCard
from harness.cards.units.changes import card_unit_change
from harness.cards.units.offer import (
    offered_unit_refusal,
    served_unit,
    unit_offer,
    unit_phrase,
    unit_words,
    whole_units,
)
from harness.plan.search.answer import spec_block_view
from harness.plan.search.dataset_definition import HeldCurrencies, held_currency_map
from harness.wire.units import UnitChoice, UnitCurrency, UnitOffer, UnitPrices
from testkit.harness.data_mcp_definitions import price_edit

from ...support.cards.v2_units import constant_usd, v2_block


@pytest.mark.parametrize(
    ("options", "offered"),
    [
        (
            [
                constant_usd(2015),
                constant_usd(2022),
                constant_usd(2021),
                constant_usd(2024, available=False),
            ],
            UnitCurrency(
                code="USD",
                name="US dollars",
                prices=[UnitPrices.CURRENT, UnitPrices.CONSTANT],
                base_years=[{"from": 2015, "to": 2015}, {"from": 2021, "to": 2022}],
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
    the unit it is served in: constant prices at the base years listed and at none between
    them, the start on the last."""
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
    years: tuple[int, int] | list[tuple[int, int]] = (2000, 2023),
    base_year: int = 2021,
    roles: tuple[str, ...] = (),
    current: bool = True,
) -> dict[str, Any]:
    """Route 7's `axis=currency` item for `code` of the dataset `spec_a`: current prices
    stored by an edit where `current`, else listed with neither edit nor active, and
    constant prices over `years`, one span or several, completing an unnamed base year to `base_year`."""
    coverage = {"from": 2010, "to": 2022}
    unit = {"currency": code, "prices": "constant", "base_year": base_year}
    return {
        "id": code,
        "label": label,
        **({"roles": list(roles)} if roles else {}),
        "current": {"coverage": coverage},
        "constant": {
            "coverage": coverage,
            "base_years": [
                {"from": first, "to": last}
                for first, last in (years if isinstance(years, list) else [years])
            ],
            "base_year": base_year,
        },
        "edits": [
            *(
                [
                    price_edit(
                        "current",
                        {
                            "base": "spec_a",
                            "set": {"unit": {"currency": code, "prices": "current"}},
                        },
                    )
                ]
                if current
                else []
            ),
            price_edit("constant", {"base": "spec_a", "set": {"unit": unit}}),
        ],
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
                base_years=[{"from": 2000, "to": 2023}],
            ),
            UnitCurrency(
                code="USD", name="US dollars", prices=both, base_years=[{"from": 1990, "to": 2023}]
            ),
            UnitCurrency(
                code="KES",
                name="Kenyan shillings",
                prices=both,
                base_years=[{"from": 2000, "to": 2023}],
            ),
        ],
        presets=["USD", "EUR", "KES"],
        start=UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2021),
    )


@pytest.mark.parametrize(
    ("other", "shared"),
    [
        (
            _holding(_held("USD", "US dollars", years=(2010, 2020)), spec_id="spec_b"),
            [(2010, 2020)],
        ),
        (
            _holding(
                _held("USD", "US dollars", years=[(1990, 2002), (2005, 2010), (2022, 2025)]),
                spec_id="spec_b",
            ),
            [(2000, 2002), (2005, 2010), (2022, 2023)],
        ),
        (_holding(_held("USD", "US dollars", years=(2024, 2025)), spec_id="spec_b"), None),
        (_holding(_held("EUR", "euros"), spec_id="spec_b"), None),
        (_holding(spec_id="spec_b"), None),
        (({**v2_block(constant_usd(2015)), "spec_id": "spec_b"}, {}), [(2015, 2015)]),
    ],
    ids=[
        "held-narrower",
        "held-gaps",
        "held-disjoint",
        "held-other-currency",
        "held-none",
        "unit-axis",
    ],
)
def test_parts_holding_currencies_offer_what_every_part_serves(
    other: tuple[dict[str, Any], HeldCurrencies], shared: list[tuple[int, int]] | None
) -> None:
    """Held currencies intersect across parts: a currency is offered over the base years
    every part serves, and parts that share no year, that convert to no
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
    assert [(span.first, span.last) for span in currency.base_years or ()] == shared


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
        UnitCurrency(code=code, name=name, prices=both, base_years=[{"from": 2024, "to": 2024}])
        for code, name in (("USD", "US dollars"), ("NGN", "Nigerian naira"), ("EUR", "euros"))
    ]
    assert offer.start == UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2024)


# Saudi riyals: no exchange rate for 2024.
_GAPPED = [(2000, 2023), (2025, 2025)]


@pytest.mark.parametrize(
    ("years", "completed", "start"),
    [
        ((2000, 2023), 2030, 2023),
        (_GAPPED, 2025, 2025),
        (_GAPPED, 2024, 2025),
        (_GAPPED, 2010, 2010),
    ],
    ids=["past-the-last", "single-year-span", "in-a-gap", "served"],
)
def test_the_chips_start_on_the_base_year_completed_or_the_nearest_served(
    years: tuple[int, int] | list[tuple[int, int]], completed: int, start: int
) -> None:
    block, held = _holding(_held("USD", "US dollars", years=years, base_year=completed))

    offer = unit_offer([block], currencies=held)

    assert offer is not None
    assert offer.start == UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=start)


@pytest.mark.parametrize(
    ("year", "nearest"),
    [
        (2024, "the nearest that work are 2023 and 2025"),
        (1999, "the nearest that works is 2000"),
        (2026, "the nearest that works is 2025"),
        (2023, None),
        (2025, None),
    ],
)
def test_a_base_year_the_currency_does_not_serve_is_refused_with_the_nearest_that_work(
    year: int, nearest: str | None
) -> None:
    block, held = _holding(_held("SAR", "Saudi riyals", years=_GAPPED, base_year=2025))
    offer = unit_offer([block], currencies=held)
    assert offer is not None

    refusal = offered_unit_refusal(
        offer, UnitChoice(currency="SAR", prices=UnitPrices.CONSTANT, base_year=year)
    )

    if nearest is None:
        assert refusal is None
    else:
        assert refusal is not None and refusal.endswith(nearest)


def test_a_currency_with_no_base_years_offers_no_constant_prices() -> None:
    item = _held("SAR", "Saudi riyals")
    del item["constant"]
    block, held = _holding(item, _held("USD", "US dollars"))

    offer = unit_offer([block], currencies=held)

    assert offer is not None
    riyals = next(currency for currency in offer.currencies if currency.code == "SAR")
    assert riyals.model_dump(mode="json", exclude_none=True) == {
        "code": "SAR",
        "name": "Saudi riyals",
        "prices": ["current"],
    }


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
    base_years=[{"from": 2000, "to": 2023}],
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
