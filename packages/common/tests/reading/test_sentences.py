"""`common.reading.sentences.first_sentence`."""

from __future__ import annotations

import pytest
from common.reading.sentences import first_sentence


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "The country, e.g. Kenya, whose aid is read. More.",
            "The country, e.g. Kenya, whose aid is read.",
        ),
        ("Aid from the U.S. to Kenya. Later words.", "Aid from the U.S. to Kenya."),
        # A semicolon joins two clauses of one sentence.
        (
            "The user's original query; required when `parts` is left out. More.",
            "The user's original query; required when `parts` is left out.",
        ),
        # No word cap.
        (" ".join(["word"] * 40) + ". Next.", " ".join(["word"] * 40) + "."),
        ("Is it held? Yes.", "Is it held?"),
        ("No closing stop", "No closing stop"),
        ("Split\nacross   lines. Next.", "Split across lines."),
    ],
)
def test_first_sentence_ends_only_at_a_sentence_end(text: str, expected: str) -> None:
    assert first_sentence(text) == expected


@pytest.mark.parametrize(
    ("text", "cap", "expected"),
    [
        (
            "Aid to the U.K. and the E.U. since 2010; other words.",
            None,
            "Aid to the U.K. and the E.U. since 2010;",
        ),
        ("Is it held? Yes; no.", None, "Is it held?"),
        ("one two three four", 2, "one two ..."),
        ("one two.", 2, "one two."),
    ],
)
def test_a_listing_keeps_the_first_clause_within_its_cap(
    text: str, cap: int | None, expected: str
) -> None:
    assert first_sentence(text, cap=cap, clause=True) == expected
