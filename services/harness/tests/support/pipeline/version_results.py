"""`get_data` version results, and the per-series statistics of their frames, for tests.

`get_data` answers with the facts of the version it read under `version`, the pair its
frame is held under as `frame_ref`, the frame's `role_keys` and `stat_var_count`, and
`entity_labels` (`data_mcp.get_data.version_path.read_stored_version`).
`RECORDED_VERSION` is a version as dfo-apis' version read (route 10) served it, and
`version_result` builds a result around a version's facts.

The evidence check reads a retrieval's per-series statistics from its frame
(`harness.pipeline.execution.statistics.frame_series_statistics`).
`stub_frame_series_statistics` stands in for that read with the rows a test registers by
the version's `(dataset, id)`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from data_mcp.frames.series_statistics import series_statistics_table
from data_mcp.get_data.manifest import SeriesStatisticsModel
from harness.pipeline.surface.retrieved import Retrieved

# Net ODA from France to Kenya, 2020 to 2022, as dfo-apis' version read served it.
RECORDED_VERSION: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2] / "fixtures/pipeline/version_results/france_kenya_oda.json"
    ).read_text()
)

BUILT_AT = "2026-12-14T10:00:00Z"


def version_facts(*, dataset: str, version: str, rows: int = 10, **facts: Any) -> dict[str, Any]:
    """The facts of version `version` of dataset `dataset`, holding `rows` rows, one series
    and no dimensions, cited to the World Bank; `facts` adds to or overrides them."""
    return {
        "id": version,
        "dataset": {"id": dataset, "href": f"/v2/datasets/{dataset}"},
        "built_at": BUILT_AT,
        "sentence": f"Retrieved dataset {dataset}.",
        "coverage": {"rows": rows},
        "series": [],
        "series_total": 1 if rows else 0,
        "citation": [{"source": "World Bank, International Debt Statistics"}],
        "dimensions": [],
        "trace": {"sources": [{"source": "dc/base/WorldBank_IDS"}]},
        "warnings": [],
        "files": {},
    } | facts


def version_result(
    facts: Mapping[str, Any],
    *,
    frame_ref: Mapping[str, str] | None = None,
    role_keys: Sequence[str] = (),
    stat_var_count: int = 1,
    entity_labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """`get_data`'s structured result for the version `facts` states, its frame held
    under `frame_ref`, by default the version's own pair."""
    pair = frame_ref or {"spec_id": facts["dataset"]["id"], "content_version": facts["id"]}
    return {
        "version": dict(facts),
        "frame_ref": dict(pair),
        "role_keys": list(role_keys),
        "stat_var_count": stat_var_count,
        "entity_labels": dict(entity_labels or {}),
    }


# `(dataset, version id) -> statistics rows`, each `SeriesStatisticsModel`-shaped.
type StatisticsRegistry = dict[tuple[str, str], list[dict[str, Any]]]


def statistics_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """The per-series statistics `rows` state, `SeriesStatisticsModel`-shaped, as a table."""
    return series_statistics_table([SeriesStatisticsModel.model_validate(row) for row in rows])


def stub_frame_series_statistics(
    monkeypatch: pytest.MonkeyPatch, registry: StatisticsRegistry
) -> None:
    """Read each retrieval's per-series statistics from `registry`, by its version's
    `(dataset, id)`, in place of its frame. A version `registry` holds nothing for reads
    as a table with no rows."""

    async def read(retrieved: Retrieved) -> pa.Table:
        version = retrieved.version
        return statistics_table(registry.get((version.dataset.id, version.id), []))

    monkeypatch.setattr("harness.pipeline.execution.statistics.frame_series_statistics", read)
