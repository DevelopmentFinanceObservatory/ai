"""`common.reading.periods`."""

from __future__ import annotations

import pytest
from common.reading.periods import span_words, states_span


@pytest.mark.parametrize(
    ("start", "end", "words"),
    [
        (2015, 2022, "2015 to 2022"),
        ("2024", 2024, "2024"),
        ("2020-06", "2021-01", "2020 to 2021"),
        (2000, None, "since 2000"),
        (None, 2010, "through 2010"),
        (None, None, ""),
    ],
)
def test_span_words(start: object, end: object, words: str) -> None:
    assert span_words(start, end) == words


@pytest.mark.parametrize(
    ("text", "span", "stated"),
    [
        ("bilateral plus imputed multilateral, 2011 to 2024", "2011 to 2024", True),
        ("GDP, 2022", "2022", True),
        ("GDP per capita", "2011 to 2024", False),
        ("flows, 2011 to 20245", "2011 to 2024", False),
        ("flows, 12022", "2022", False),
        ("anything", "", False),
        ("Disbursements in 2024", "2024", True),
        ("Disbursements (2024)", "2024", True),
        ("2024", "2024", True),
        # A year the label holds for another reason states no window.
        ("GDP per capita (constant 2015 US$)", "2015", False),
        ("Net ODA, 2024 edition", "2024", False),
        ("GDP (constant US$, 2015)", "2015", False),
        ("Net ODA in 2024 prices", "2024", False),
    ],
)
def test_states_span(text: str, span: str, stated: bool) -> None:
    assert states_span(text, span) is stated
