"""`common.reading.periods`."""

from __future__ import annotations

import pytest
from common.reading.periods import span_words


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
