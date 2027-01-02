"""How a digest heads a version of a dataset."""

from __future__ import annotations

from typing import Any

import pytest
from common.reading.version_notes import series_lines, version_heading


@pytest.mark.parametrize(
    ("facts", "heading"),
    [
        (
            {"title": "Aid to Kenya", "sentence": "Aid to Kenya, 2023."},
            ["Aid to Kenya, 2023.", "Title: Aid to Kenya"],
        ),
        ({"title": "Aid to Kenya", "sentence": "Aid to Kenya."}, ["Aid to Kenya."]),
        ({"sentence": "Aid to Kenya, 2023."}, ["Aid to Kenya, 2023."]),
        ({"title": "Aid to Kenya"}, ["Aid to Kenya"]),
        ({"title": None}, []),
    ],
    ids=["both", "alike", "no-title", "no-sentence", "neither"],
)
def test_a_version_is_headed_by_its_sentence_then_its_title(
    facts: dict[str, Any], heading: list[str]
) -> None:
    assert version_heading(facts) == heading


def test_a_series_prints_in_the_unit_its_version_states() -> None:
    point = {"period": "2019/2022", "value": -0.0512}
    facts = {
        "unit": {"ref": "RelativeChange", "label": "Relative change"},
        "series_total": 1,
        "series": [
            {"label": "Ghana", "unit": "Relative change"}
            | dict.fromkeys(("first", "latest", "lowest", "highest"), point)
        ],
    }

    assert series_lines(facts, cap=8) == ["Ghana: -5.12% (2019/2022)"]
