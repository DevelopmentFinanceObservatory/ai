"""`frame_series_statistics` reads a retrieval's per-series statistics from the frame
data-mcp registered for its version."""

from __future__ import annotations

import asyncio
import io
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store
from common.materialisation.trace import MaterialisationTrace
from common.service.call_limit import CallDeadline
from common.service.row_budget import RowBudget, set_row_budget
from data_mcp.frames import parse
from dfo_frame_grammar import frame_sha256, mint_content_version
from harness.pipeline.execution import statistics
from harness.pipeline.execution.records import current_step_deadline
from harness.pipeline.execution.statistics import (
    EVIDENCE_DEADLINE_MARGIN_S,
    StatisticsUnreachableError,
    StatisticsUnusableError,
    frame_series_statistics,
)
from harness.pipeline.surface.retrieved import parse_retrieved

from ...support.pipeline.version_results import RECORDED_VERSION, version_result

_STAT_VAR = "dcid:ODA_Net_Disbursements"
_PROVENANCE = "provenance/ONEDAC2aBilateral"


def _recorded_frame_rows() -> pa.Table:
    """The recorded version's rows (its `preview`, which holds all three), with the
    StatVar, the places and the facet its facts name."""
    preview: list[dict[str, Any]] = RECORDED_VERSION["preview"]
    count = len(preview)
    return pa.table(
        {
            "stat_var": [_STAT_VAR] * count,
            "financingProvider": ["country/FRA"] * count,
            "financingRecipient": ["country/KEN"] * count,
            "time_period": [row["period"] for row in preview],
            "value": [row["value"] for row in preview],
            "unit": ["CurrencyUSD"] * count,
            "provenance": [_PROVENANCE] * count,
        }
    )


async def _register(rows: pa.Table, ref: FrameRef) -> None:
    """Hold `rows` as a canonical frame under `ref`, as data-mcp registers a version's."""
    data = io.BytesIO()
    pq.write_table(rows, data)
    frame = parse.frame_from_parquet_bytes(data.getvalue())
    trace = MaterialisationTrace(
        upstream_trace={},
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options={},
        artifact_digest=None,
        dataset_content_version=ref.content_version,
        v2_version=True,
        rendered_content_version=mint_content_version(frame_sha256=frame_sha256(frame)),
    )
    await get_store().put(ref, frame=frame, trace=trace, writer="test")


async def test_the_recorded_versions_statistics_agree_with_a_hand_computed_table() -> None:
    """France's net ODA to Kenya, 2020 to 2022, is one series: 161,984,925 in 2020, its
    first and highest, falling to 41,989,796 in 2022, its latest and lowest, a change of
    -119,995,129, or -74.078% of 2020. The version's own `series` figures say the same."""
    retrieved = parse_retrieved(version_result(RECORDED_VERSION))
    await _register(_recorded_frame_rows(), retrieved.frame_ref)

    table = await frame_series_statistics(retrieved)

    (row,) = table.to_pylist()
    assert row == {
        "stat_var": _STAT_VAR,
        "entities": [
            {"role": "financingProvider", "ref": "country/FRA"},
            {"role": "financingRecipient", "ref": "country/KEN"},
        ],
        "facet": '{"provenance":"provenance/ONEDAC2aBilateral","unit":"CurrencyUSD"}',
        "observations": 3,
        "first_value": 161984925.0,
        "latest_value": 41989796.0,
        "minimum_value": 41989796.0,
        "maximum_value": 161984925.0,
        "first_period": "2020",
        "latest_period": "2022",
        "minimum_period": "2022",
        "maximum_period": "2020",
        "change_absolute": -119995129.0,
        "change_percent": pytest.approx(-119995129.0 / 161984925.0 * 100),
    }
    (stated,) = RECORDED_VERSION["series"]
    assert (row["first_period"], row["first_value"]) == (
        stated["first"]["period"],
        stated["first"]["value"],
    )
    assert (row["latest_period"], row["latest_value"]) == (
        stated["latest"]["period"],
        stated["latest"]["value"],
    )
    assert (row["minimum_period"], row["minimum_value"]) == (
        stated["lowest"]["period"],
        stated["lowest"]["value"],
    )
    assert (row["maximum_period"], row["maximum_value"]) == (
        stated["highest"]["period"],
        stated["highest"]["value"],
    )
    assert row["change_absolute"] == stated["change_value"]
    assert round(row["change_percent"] / 100, 3) == stated["change"]


async def test_a_frame_the_store_does_not_hold_is_unusable() -> None:
    """A version whose frame the store does not hold has no statistics to read."""
    retrieved = parse_retrieved(version_result(RECORDED_VERSION))

    with pytest.raises(StatisticsUnusableError):
        await frame_series_statistics(retrieved)


async def test_a_frame_over_the_process_row_budget_is_unusable() -> None:
    """The recorded version's three rows on a process that reads at most two at once
    cannot be read by any later try, so the statistics are unusable."""
    retrieved = parse_retrieved(version_result(RECORDED_VERSION))
    await _register(_recorded_frame_rows(), retrieved.frame_ref)
    set_row_budget(RowBudget(max_rows=2))
    try:
        with pytest.raises(StatisticsUnusableError, match="exceed the 2 rows"):
            await frame_series_statistics(retrieved)
    finally:
        set_row_budget(None)


async def test_a_store_read_past_the_step_deadline_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store that does not answer within what remains of the step's budget, less the
    margin, ends the read as unreachable before the step's own budget runs out."""

    class _Stalled:
        async def open(self, ref: FrameRef) -> None:
            del ref
            await asyncio.sleep(60)

    monkeypatch.setattr(statistics, "get_store", _Stalled)
    retrieved = parse_retrieved(version_result(RECORDED_VERSION))
    token = current_step_deadline.set(CallDeadline.after(EVIDENCE_DEADLINE_MARGIN_S + 0.05))
    try:
        with pytest.raises(StatisticsUnreachableError, match="not read within"):
            await frame_series_statistics(retrieved)
    finally:
        current_step_deadline.reset(token)
