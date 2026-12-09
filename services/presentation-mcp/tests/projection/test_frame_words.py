"""`presentation_mcp.projection.frame_words`."""

from __future__ import annotations

from typing import Any

import pytest
from presentation_mcp import tools
from presentation_mcp.assembler.contract import FRAME_NOTE_KEY
from presentation_mcp.projection.frame_words import frame_words


def _dimension(name: str, values: list[str], total: int | None = None) -> dict[str, Any]:
    count = len(values) if total is None else total
    return {"name": name, "values": values, "total_count": count, "truncated": count > len(values)}


_GDP = "dcid:GrowthRate_Amount_EconomicActivity_GrossDomesticProduction"
_STRUCTURAL: dict[str, Any] = {
    "dimensions": [
        _dimension("stat_var", [_GDP]),
        _dimension("observationAbout", ["country/KEN"]),
        _dimension("unit", []),
        _dimension("financingProvider", [f"country/C{i}" for i in range(8)], total=88),
    ],
    "period_grain": "year",
    "coverage": ["2015", "2022"],
    "series_count": 1,
    "selects_per_period": False,
}


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        pytest.param(
            _STRUCTURAL,
            "Yearly data, 2015 to 2022.\n"
            f"stat_var: {_GDP}\n"
            "observationAbout: country/KEN\n"
            'financingProvider: 88 values. Ask again with dimension "financingProvider" '
            "to list them, or with query to find values whose id contains your text.",
            id="structural: an empty dimension left out, a long one counted",
        ),
        pytest.param(
            _STRUCTURAL
            | {
                "spec_id": "spec_1",
                "content_version": "cv_2",
                "selects_per_period": True,
                FRAME_NOTE_KEY: "The frame was built again.",
            },
            "Frame: spec_id=spec_1, content_version=cv_2\nYearly data, 2015 to 2022.\n"
            f"stat_var: {_GDP}\nobservationAbout: country/KEN\n"
            'financingProvider: 88 values. Ask again with dimension "financingProvider" '
            "to list them, or with query to find values whose id contains your text.\n"
            "Each period keeps only the entities its rank kept.\nThe frame was built again.",
            id="newest version: the pair first, the rank and rebuild notes last",
        ),
        pytest.param(
            {
                "dimension": "recipient",
                "values": ["country/FRA", "country/DEU"],
                "total_count": 2,
            },
            "recipient: 2 values.\n- country/FRA\n- country/DEU",
            id="one dimension: every value listed",
        ),
        pytest.param(
            {
                "dimensions": [{"name": "recipient", "values": [], "matched_count": 0}],
                "period_grain": "month",
                "coverage": ["2015-01", "2016-03"],
            },
            "Monthly data, 2015-01 to 2016-03.\nNo value matches the query.",
            id="query matching nothing",
        ),
        pytest.param(
            {"dimensions": [], "period_grain": "year", "coverage": None},
            "Yearly data, with no periods held.",
            id="no coverage",
        ),
    ],
)
def test_frame_words(view: dict[str, Any], expected: str) -> None:
    assert frame_words(view) == expected


_LABELS = {
    _GDP: "Gross domestic product growth rate",
    "country/KEN": "Kenya",
    "dc/base/WorldDevelopmentIndicators": "World Development Indicators",
}


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        pytest.param(
            {
                "dimensions": [
                    _dimension("stat_var", [_GDP]),
                    _dimension("observationAbout", ["country/KEN"]),
                    _dimension("provenance", ["dc/base/WorldDevelopmentIndicators"]),
                ],
                "period_grain": "year",
                "coverage": ["2015", "2022"],
                "labels": _LABELS,
            },
            "Yearly data, 2015 to 2022.\n"
            f"stat_var: Gross domestic product growth rate ({_GDP})\n"
            "observationAbout: Kenya\n"
            "provenance: World Development Indicators (dc/base/WorldDevelopmentIndicators)\n"
            "Pass an id in brackets to describe for what it means.",
            id="structural: places by label, the measure and source with the id describe takes",
        ),
        pytest.param(
            {
                "dimension": "financingRecipient",
                "values": ["country/COD", "country/COG", "country/KEN", "country/XXX"],
                "total_count": 4,
                "labels": {
                    "country/COD": "Congo",
                    "country/COG": "Congo",
                    "country/KEN": "Kenya",
                },
            },
            "financingRecipient: 4 values.\n- Congo (country/COD)\n- Congo (country/COG)\n"
            "- Kenya\n- country/XXX\n"
            "A step takes the id in brackets where two values share a label.",
            id="one dimension: a shared label keeps its id, an unlabelled value prints its id",
        ),
        pytest.param(
            {
                "dimension": "financingRecipient",
                "values": ["country/COD"],
                "total_count": 1,
                "labels": {"country/COD": "Congo", "country/COG": "Congo"},
            },
            "financingRecipient: 1 value.\n- Congo (country/COD)\n"
            "A step takes the id in brackets where two values share a label.",
            id="one dimension: a label shared with a value the view does not list keeps its id",
        ),
        pytest.param(
            {
                "dimensions": [
                    _dimension("financingProvider", ["country/COD"]),
                    _dimension("financingRecipient", ["country/COG"]),
                ],
                "period_grain": "year",
                "coverage": ["2015", "2022"],
                "labels": {"country/COD": "Congo", "country/COG": "Congo"},
            },
            "Yearly data, 2015 to 2022.\nfinancingProvider: Congo\nfinancingRecipient: Congo",
            id="structural: one label in two columns is not shared, a step resolves per column",
        ),
    ],
)
def test_frame_words_print_labels_first(view: dict[str, Any], expected: str) -> None:
    assert frame_words(view) == expected


def test_a_view_the_words_cannot_read_still_returns_its_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(view: object) -> str:
        raise TypeError(view)

    monkeypatch.setattr(tools, "frame_words", broken)
    view = _STRUCTURAL | {"spec_id": "spec_1", "content_version": "cv_2"}

    result = tools._reply(view, tool="describe_frame")

    assert [block.text for block in result.content] == [
        "Frame: spec_id=spec_1, content_version=cv_2"
    ]
    assert result.structured_content == view
