"""What `harness.pipeline.evidence.spoken` reads of the money and the years a sentence names."""

from __future__ import annotations

import pytest
from harness.pipeline.evidence.spoken import money_agrees, years_agree
from harness.pipeline.evidence.units import UnitReading

_CURRENT = UnitReading("USD", "current")
_CONSTANT = UnitReading("USD", "constant", 2015)
_EUROS = UnitReading("EUR", "current")
_SHILLINGS = UnitReading("KES", "current")


@pytest.mark.parametrize(
    ("words", "units", "agrees"),
    [
        ("Donors of more than 200 million US dollars in 2022", [_CURRENT], True),
        ("Donors of more than $200 million in 2022", [_CURRENT], True),
        ("GDP in constant 2015 US dollars, each year", [_CONSTANT], True),
        ("GDP in 2015 dollars", [_CONSTANT], True),
        ("GDP in constant prices", [_CONSTANT], True),
        ("GDP in real terms", [_CONSTANT], True),
        ("Aid in euros", [_EUROS], True),
        ("Aid in usd", [_CURRENT], True),
        ("Aid in today's terms", [_CURRENT], True),
        ("Aid in 2015 terms", [_CONSTANT], True),
        ("Aid in RMB", [UnitReading("CNY", "current")], True),
        ("Aid in KES", [_SHILLINGS], True),
        ("Food prices in Kenya", [_CURRENT], True),
        ("Inflation in euro area countries", [_CURRENT], True),
        ("GDP growth in CFA franc zone countries", [_CURRENT], True),
        ("Current account balance of Ghana", [_CONSTANT], True),
        ("Health aid to Kenya", [], True),
        ("Aid in euros", [_CURRENT], False),
        ("Aid in current US dollars", [_CONSTANT], False),
        ("Aid in constant US dollars", [_CURRENT], False),
        ("Aid in constant 2020 US dollars", [_CONSTANT], False),
        ("Aid in current US dollars and in constant 2015 US dollars", [_CONSTANT], False),
        ("Aid in US dollars and in euros", [_CURRENT], False),
        ("Aid in US dollars", [_CURRENT, _EUROS], False),
        ("Aid in US dollars", [], False),
        ("Aid in Canadian dollars", [_CURRENT], False),
        ("Aid in C$", [_CURRENT], False),
        ("Aid in eur", [_CURRENT], False),
        ("GDP per person, ppp", [_CURRENT], False),
        ("Aid in today's terms", [_CONSTANT], False),
        ("Aid in 2020 terms", [_CONSTANT], False),
        ("Aid in constant 2020 usd", [_CONSTANT], False),
        ("Aid in RMB", [_CURRENT], False),
        ("Aid in CFA", [_CURRENT], False),
        ("Aid in shillings", [_SHILLINGS], False),
        ("GDP in local currency", [_CURRENT], False),
        ("Real aid to Kenya", [_CURRENT], False),
        ("Aid after inflation, in US dollars", [_CURRENT], False),
    ],
)
def test_words_agree_only_with_the_money_they_name(
    words: str, units: list[UnitReading], agrees: bool
) -> None:
    """A currency or prices the reading cannot settle agree with none."""
    assert money_agrees(words, units) is agrees


_CONSTANT_2024 = UnitReading("USD", "constant", 2024)


@pytest.mark.parametrize(
    "words",
    [
        "in constant US dollars (2015 base)",
        "in constant US dollars, 2015=100",
        "in dollars of 2015",
        "in USD 2015",
        "in 2015USD",
        "in 2015 constant prices",
        "at 2015 constant USD",
        "in constant prices, base 2015",
        "deflated to 2015",
        "(constant 2017 international $)",
        "not in constant prices",
        "that isn't adjusted for inflation",
        "never adjusted for inflation",
        "which shouldn't be adjusted",
        "in cash terms",
        "in today's values",
        "at 2015 values",
        "at purchasing power parity",
        "in FCFA",
        "in A$",
        "in S$",
        "in KSh",
        "in Rs",
        "in \u20b9",
        "in kes",
        "in PKR",
        "in won",
        "in soles",
        "in reais",
        "in kwachas",
        "in Kenya's currency",
        "in Korean won",
        "in special drawing rights",
        "in EURm",
        "in 2015's dollars",
        "corrected for price rises",
        "before adjusting for inflation",
    ],
)
def test_money_words_the_reader_cannot_settle_agree_with_no_unit(words: str) -> None:
    assert not money_agrees(f"GDP of Kenya {words}", [_CONSTANT_2024])


@pytest.mark.parametrize(
    ("words", "unit"),
    [
        ("Aid to Kenya in constant US dollars, 2015 to 2022", _CONSTANT_2024),
        ("Aid to Kenya, 2015-2022, constant 2024 USD", _CONSTANT_2024),
        ("Aid to Kenya in US$ from 2015 to 2022", _CURRENT),
        ("GDP of Kenya in Kenyan shillings", _SHILLINGS),
        ("GDP of Kenya in kes", _SHILLINGS),
        ("GDP of Nigeria in naira", UnitReading("NGN", "current")),
        ("GDP per person, PPP", UnitReading("PPP")),
        ("GDP of Kenya in USDbn", _CURRENT),
        ("GDP of Kenya before adjusting for inflation", _CURRENT),
        ("GDP of Kenya after adjusting for inflation", _CONSTANT_2024),
        ("Real interest rate in Kenya", _CURRENT),
        ("Consumer prices in Ghana in 2022", _CURRENT),
        ("Countries which got over 1000 dollars per person", _CURRENT),
    ],
)
def test_money_words_the_reader_settles_agree_with_the_unit_they_name(
    words: str, unit: UnitReading
) -> None:
    assert money_agrees(words, [unit])


@pytest.mark.parametrize(
    ("words", "period", "drafted", "edited"),
    [
        ("Debt service, 2015 to 2022", (2015, 2022), True, True),
        ("Debt service, 2015-22", (2015, 2022), True, True),
        ("Debt service, 2015 to 2022", (2018, 2022), False, False),
        ("Debt service, 2015 to 2022", (2010, 2022), False, False),
        ("Debt service in the 2010s", (2010, 2019), True, True),
        ("Debt service in the 2010s", (2012, 2019), False, False),
        ("Debt service in 2020", (2020, 2020), True, True),
        ("Debt service in 2020", (2018, 2022), True, False),
        ("Debt service since 2015", (2015, 2022), True, False),
        ("Debt service since 2015", (2018, 2022), False, False),
        ("Debt service over the last five years", (2018, 2022), True, False),
        ("The latest debt service", (2022, 2022), True, False),
        ("Debt service, '10 to '22", (2010, 2022), True, True),
        ("Debt service, '10 to '22", (2015, 2022), False, False),
        ("Debt service, FY15 to FY22", (2018, 2022), True, False),
        ("Debt service in the noughties", (2000, 2009), True, False),
        ("Debt service in the '90s", (1990, 1999), True, False),
        ("Debt service for thirteen years", (2010, 2022), True, False),
        ("Debt service for a dozen years", (2010, 2021), True, False),
        ("Average years of schooling", (2015, 2022), True, True),
        ("Debt service each year", (2015, 2022), True, True),
        ("Debt service each year", (2022, 2022), False, False),
        ("Debt service in 2015 dollars", (2018, 2022), True, True),
        ("Debt service", (2018, 2022), True, True),
    ],
)
def test_words_agree_only_with_the_years_they_name(
    words: str, period: tuple[int, int], drafted: bool, edited: bool
) -> None:
    assert years_agree(words, [period], edited=False) is drafted
    assert years_agree(words, [period], edited=True) is edited
