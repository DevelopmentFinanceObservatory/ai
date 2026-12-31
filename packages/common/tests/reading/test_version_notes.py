"""How a digest heads a version of a dataset."""

from __future__ import annotations

from typing import Any

import pytest
from common.reading.version_notes import version_heading


@pytest.mark.parametrize(
    ("facts", "heading"),
    [
        (
            {"title": "Aid to Kenya", "sentence": "Aid to Kenya, 2023."},
            ["Aid to Kenya", "Aid to Kenya, 2023."],
        ),
        ({"title": "Aid to Kenya", "sentence": "Aid to Kenya."}, ["Aid to Kenya."]),
        ({"sentence": "Aid to Kenya, 2023."}, ["Aid to Kenya, 2023."]),
        ({"title": "Aid to Kenya"}, ["Aid to Kenya"]),
        ({"title": None}, []),
    ],
    ids=["both", "alike", "no-title", "no-sentence", "neither"],
)
def test_a_version_is_headed_by_its_title_then_its_sentence(
    facts: dict[str, Any], heading: list[str]
) -> None:
    assert version_heading(facts) == heading
