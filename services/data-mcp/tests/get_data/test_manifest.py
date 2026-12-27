"""Validation messages for the shared statistics models."""

import pytest
from common.mcp.refusal import render_validation_errors_without_input
from data_mcp.get_data.manifest import SeriesStatisticsModel
from pydantic import ValidationError


def test_a_series_statistics_facet_value_renders_the_tags_of_its_union_and_no_key() -> None:
    link = "/links/should-not-leak-into-a-refusal-message"

    with pytest.raises(ValidationError) as exc_info:
        SeriesStatisticsModel.model_validate({"facet": {link: 1}})

    rendered = render_validation_errors_without_input(exc_info.value, SeriesStatisticsModel)

    assert link not in rendered
    locations = [pair.split(": ")[0] for pair in rendered.split("; ")]
    assert "facet.<key>.str" in locations
    assert "facet.<key>.dict[str,any]" in locations
