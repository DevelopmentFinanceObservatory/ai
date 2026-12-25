"""What `harness.pipeline.evidence.spoken` reads of the money a sentence names."""

from __future__ import annotations

import pytest
from harness.pipeline.evidence.spoken import money_agrees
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
