"""The prices a user's words choose, and those the name of a series states."""

from __future__ import annotations

import pytest
from harness.pipeline.evidence.chosen_prices import NO_PRICES, prices_chosen, series_prices
from harness.pipeline.evidence.spoken import PricesSaid

_CURRENT = PricesSaid(current=True, constant=False, years=frozenset())
_CONSTANT = PricesSaid(current=False, constant=True, years=frozenset())
_BOTH = PricesSaid(current=True, constant=True, years=frozenset())


def _base(year: int) -> PricesSaid:
    return PricesSaid(current=False, constant=False, years=frozenset({year}))


@pytest.mark.parametrize(
    ("said", "messages"),
    [
        pytest.param(
            _CONSTANT,
            [
                "US aid to Kenya in constant prices",
                "What did US give in constant prices?",
                "How did it change in real terms?",
                "Inflation-adjusted aid to Kenya",
                "Can you show it in constant prices?",
                "What about constant prices?",
                "No, constant prices",
                "US aid in constant prices, without debt relief",
                "Convert the aid to Kenya to constant prices",
                "It's in current dollars, please use constant prices",
                "That's great, show it in constant prices",
            ],
            id="constant",
        ),
        pytest.param(
            _CURRENT,
            [
                "nominal US ODA in 2022",
                "I asked for current prices",
                "Switch from constant prices to current prices",
                "Without adjusting for inflation, how much did the UK give?",
                "Use current prices instead of constant prices",
                "Use current prices rather than constant 2015 dollars",
                "That's in constant prices, I asked for current dollars",
                "These are constant prices but I want current prices",
                "The chart is in constant 2015 dollars and I need it in current dollars",
                "show it as current dollars",
                "Can you show it as current dollars?",
            ],
            id="current",
        ),
        pytest.param(
            _CURRENT,
            [
                "Don't use constant prices",
                "Stop adjusting for inflation",
                "I don't want it in constant prices",
                "Give me US aid, not constant prices",
                "No constant prices",
            ],
            id="constant-denied",
        ),
        pytest.param(
            _CONSTANT,
            ["Don't use current prices", "Not current prices but constant"],
            id="current-denied",
        ),
        pytest.param(
            _base(2015),
            [
                "And in 2015 dollars?",
                "Constant 2015 dollars, please",
                "Don't use constant prices. Use 2015 dollars",
                "Kenya's nominal GDP in constant 2015 dollars",
            ],
            id="a-base-year",
        ),
        pytest.param(
            _BOTH,
            [
                "Compare constant and current prices",
                "Ghana's GDP in both current and constant prices",
            ],
            id="both",
        ),
        pytest.param(
            NO_PRICES,
            [
                "What are constant prices?",
                "What does in constant prices mean?",
                "Why are these in constant prices?",
                "Is this in constant prices?",
                "Has this been adjusted for inflation?",
                "Did you use constant prices?",
                "Current or constant prices?",
                "What's the difference between current and constant prices?",
                "What happens to constant prices when the base year changes?",
            ],
            id="a-question-about-prices",
        ),
        pytest.param(
            NO_PRICES,
            [
                "These are in constant prices",
                "That's in constant prices",
                "The chart isn't adjusted for inflation",
                "You showed constant prices",
                "I don't understand constant prices",
                "Constant prices are confusing",
            ],
            id="a-remark-on-prices",
        ),
        pytest.param(
            NO_PRICES,
            [
                "the same as current prices?",
                "Would this be the same as current prices?",
                "Do these numbers look the same as current prices?",
                "Aid looks the same as current prices",
                "I thought it was the same as current dollars",
                "Can I treat these figures as current prices?",
                "Which year was aid highest as well as current prices?",
                "Do ODA figures grow as much as constant prices?",
            ],
            id="a-comparison-with-prices",
        ),
        pytest.param(
            NO_PRICES,
            [
                "Don't use constant 2015 dollars",
                "Don't include refugee costs in constant prices",
                "Can't you use constant prices?",
                "Not in current or in constant prices",
            ],
            id="a-denial-that-leaves-no-one-kind",
        ),
    ],
)
def test_words_choose_prices_only_where_they_ask_for_the_figures_in_them(
    said: PricesSaid, messages: list[str]
) -> None:
    assert {message: prices_chosen(message) for message in messages} == dict.fromkeys(
        messages, said
    )


def test_the_name_of_a_series_states_its_own_prices_and_chooses_none() -> None:
    named = {
        "Kenya's real GDP growth since 2010": _CONSTANT,
        "Nominal GDP of Kenya": _CURRENT,
        "What is the nominal exchange rate of Kenya?": _CURRENT,
        "Kenya's nominal aid": NO_PRICES,
    }

    assert {message: series_prices(message) for message in named} == named
    assert not any(
        any(prices_chosen(message)) for message, said in named.items() if said != NO_PRICES
    )
