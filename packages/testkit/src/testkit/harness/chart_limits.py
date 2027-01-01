"""The chart limits the harness suites' admitted release states. A test that needs another table
sets it with `admit`.
"""

from __future__ import annotations

import pytest
from presentation_mcp.assembler import holder
from presentation_mcp.assembler.contract import AdmittedRelease, ChartLimits

LIMITS = ChartLimits(
    line_chart_series=8,
    series_per_component=24,
    table_rows=2_000,
    points_per_series=500,
)

RELEASE = AdmittedRelease(catalog_version="2026.12.1", limits=LIMITS)


def admit(monkeypatch: pytest.MonkeyPatch, limits: ChartLimits) -> None:
    release = AdmittedRelease(catalog_version=RELEASE.catalog_version, limits=limits)
    monkeypatch.setattr(holder.holder, "_release", release)
