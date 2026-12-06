"""The chart limits the harness suites' admitted release states, and the
release that carries them.

The autouse `_admitted_release` fixture in `testkit.harness.guards` holds `RELEASE` for
every test, so `harness.model_facing_limits.limits()` returns `LIMITS`, the
table dfo-apis states today (8 series on a line chart, 24 in one component,
2,000 table rows, 500 points per series). A test that needs another table
holds it with `admit`."""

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
    """Hold a release stating `limits` as the admitted one until the test ends."""
    release = AdmittedRelease(catalog_version=RELEASE.catalog_version, limits=limits)
    # The holder takes an assembler with its release (`set_assembler`); a test
    # that writes nothing holds the release alone.
    monkeypatch.setattr(holder._holder, "_release", release)
