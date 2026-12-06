"""The coverage rows of the chart-binding tests."""

from __future__ import annotations

import pytest

# Each coverage a frame's view can state, with the periods a table of it draws rows at;
# `None` for one no `time_period` spells or of mixed grains.
COVERAGES = [
    pytest.param(["2015", "2020"], 6, id="years"),
    pytest.param(["2015-01", "2020-06"], 66, id="months"),
    pytest.param(["2015", "2020-06"], None, id="mixed-grains"),
    pytest.param(["2020-Q1", "2021-Q4"], None, id="quarters"),
    pytest.param(["abc", "def"], None, id="no-period"),
    pytest.param(["2015/2020", "2015/2020"], 1, id="span"),
    pytest.param(["2023-01-31", "2023-02-30"], 29, id="end-a-day-its-month-lacks"),
    pytest.param(["2024-04-31", "2024-05-02"], 2, id="start-a-day-its-month-lacks"),
    pytest.param(None, None, id="none"),
]
