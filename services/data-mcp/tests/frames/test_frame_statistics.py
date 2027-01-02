"""`frame_series_statistics_table` computes a frame's per-series statistics from its rows."""

from __future__ import annotations

import io

import pyarrow as pa
import pyarrow.parquet as pq
from data_mcp.frames import parse
from data_mcp.frames.frame_statistics import frame_series_statistics_table
from data_mcp.frames.series_statistics import SERIES_STATISTICS_ARROW_SCHEMA
from dfo_frame_grammar import Frame


def _frame(columns: dict[str, list[object]]) -> Frame:
    data = io.BytesIO()
    pq.write_table(pa.table(columns), data)
    return parse.frame_from_parquet_bytes(data.getvalue())


def test_each_series_is_counted_from_its_own_rows() -> None:
    """Kenya's and Uganda's rows are two series, in the canonical frame's order. Kenya's
    two equal highs take the earlier year, and Uganda's one observation states no change.
    The places' type column the CSV adds names no series and no entity."""
    frame = _frame(
        {
            "stat_var": ["dcid:Aid"] * 4,
            "recipient": ["country/UGA", "country/KEN", "country/KEN", "country/KEN"],
            "recipient_type": ["Country"] * 4,
            "time_period": ["2021", "2022", "2020", "2021"],
            "value": [5.0, 30.0, 10.0, 30.0],
            "unit": ["USD"] * 4,
        }
    )

    table = frame_series_statistics_table(frame)

    assert table.schema == SERIES_STATISTICS_ARROW_SCHEMA
    rows = table.select(
        [
            "entities",
            "observations",
            "first_period",
            "latest_period",
            "minimum_period",
            "maximum_period",
            "change_absolute",
            "change_percent",
        ]
    ).to_pylist()
    assert rows == [
        {
            "entities": [{"role": "recipient", "ref": "country/KEN"}],
            "observations": 3,
            "first_period": "2020",
            "latest_period": "2022",
            "minimum_period": "2020",
            "maximum_period": "2021",
            "change_absolute": 20.0,
            "change_percent": 200.0,
        },
        {
            "entities": [{"role": "recipient", "ref": "country/UGA"}],
            "observations": 1,
            "first_period": "2021",
            "latest_period": "2021",
            "minimum_period": "2021",
            "maximum_period": "2021",
            "change_absolute": None,
            "change_percent": None,
        },
    ]


def test_a_frame_with_no_rows_has_no_series() -> None:
    frame = _frame(
        {
            "stat_var": pa.array([], pa.string()),
            "recipient": pa.array([], pa.string()),
            "time_period": pa.array([], pa.string()),
            "value": pa.array([], pa.float64()),
            "unit": pa.array([], pa.string()),
        }
    )

    assert frame_series_statistics_table(frame).num_rows == 0
