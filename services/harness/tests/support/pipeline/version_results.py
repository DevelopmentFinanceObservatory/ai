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

RECORDED_VERSION: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2] / "fixtures/pipeline/version_results/france_kenya_oda.json"
    ).read_text()
)

BUILT_AT = "2026-12-14T10:00:00Z"


def version_facts(*, dataset: str, version: str, rows: int = 10, **facts: Any) -> dict[str, Any]:
    """The facts of a dataset version of one series and no dimensions, cited to the World Bank.
    `facts` overrides them.
    """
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
    pair = frame_ref or {"spec_id": facts["dataset"]["id"], "content_version": facts["id"]}
    return {
        "version": dict(facts),
        "frame_ref": dict(pair),
        "role_keys": list(role_keys),
        "stat_var_count": stat_var_count,
        "entity_labels": dict(entity_labels or {}),
    }


type StatisticsRegistry = dict[tuple[str, str], list[dict[str, Any]]]


def statistics_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    return series_statistics_table([SeriesStatisticsModel.model_validate(row) for row in rows])


def stub_frame_series_statistics(
    monkeypatch: pytest.MonkeyPatch, registry: StatisticsRegistry
) -> None:
    """Read each retrieval's per-series statistics from `registry` in place of its frame. A version
    not in `registry` reads as a table with no rows.
    """

    async def read(retrieved: Retrieved) -> pa.Table:
        version = retrieved.version
        return statistics_table(registry.get((version.dataset.id, version.id), []))

    monkeypatch.setattr("harness.pipeline.execution.statistics.frame_series_statistics", read)
