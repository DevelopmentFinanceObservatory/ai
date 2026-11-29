"""What `get_data` knows about the frame it returns, as `common.next_moves.FrameFacts`.

Only complete figures count, and a fact no complete source states stays unknown
(`None`), so the moves it guards drop out of the line.

The role counts and the years come from the manifest's `coverage`
(`CoverageModel.dimensions`, `window`, `held_back`), which count the whole frame. The
years are the digest's served window (`common.held_back.served_window`) less its partial
and projected years, and are known only for a frame of calendar years. The units come
from the per-series statistics when they cover every series (`statistics_needs_fetch`),
else from the `unit` facet the mint chose for the frame or for each `trace.components`
entry. The pooling verdicts, the grain and the facets come from the frame's table.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import pyarrow as pa
from common.held_back import HeldBack, served_window
from common.materialisation import FrameRef
from common.next_moves import FrameFacts, RoleFacts
from common.place_type import TYPED_ROLES, role_columns
from common.unit_refs import PERCENT_UNIT
from dfo_frame_grammar import FACET_IDENTITY_COLUMNS, TIME_PERIOD_COLUMN, array_kernel

from data_mcp.frame_materialisation import pooling_refused_by_role
from data_mcp.manifest import IncompleteAfter, Manifest, SeriesStatisticsModel

_YEARS = "years"
_CALENDAR_YEAR = r"^\d{4}$"
_YEAR_DIGITS = 4


def frame_facts(
    *,
    manifest: Manifest,
    frame_ref: FrameRef,
    table: pa.Table,
    role_keys: Sequence[str],
    stat_var_count: int | None,
    series_stats: Sequence[SeriesStatisticsModel] | None,
    statistics_fetch_failed: bool,
) -> FrameFacts:
    """The facts about the frame `manifest` describes, held under `frame_ref`.

    Args:
        manifest: The call's manifest, narrowed to the rendering served.
        frame_ref: The reference the frame is held under.
        table: The frame's table, which the call read.
        role_keys: The frame's columns outside the reserved ones
            (`frame_materialisation.observed_shape`). An enrichment column
            (`common.place_type.role_columns`) among them is no role. A role the
            manifest's coverage does not count gets an unknown count.
        stat_var_count: The frame's distinct StatVars, else 1 for a family the manifest
            says was summed, else unknown.
        series_stats: The per-series rows the digest rendered from, or `None` when the
            call fetched none.
        statistics_fetch_failed: Whether the statistics fetch the call tried failed.
    """
    coverage = manifest.coverage
    counts = {dim.label: dim.count for dim in coverage.dimensions if dim.label != _YEARS}
    pooling_refused = pooling_refused_by_role(table)
    roles = tuple(
        RoleFacts(
            column=column,
            count=counts.get(column),
            # Only a typed role can refuse `place_levels_mixed`. A typed role the
            # verdict leaves out is unknown.
            mixed_place_levels=pooling_refused.get(column) if column in TYPED_ROLES else False,
        )
        for column in role_columns(role_keys)
    )
    first_year, last_year = _years(manifest, table)
    series_complete = (
        not statistics_fetch_failed
        and series_stats is not None
        and manifest.series_count == len(series_stats) > 0
    )
    units = _units(manifest, series_stats if series_complete else None)
    return FrameFacts(
        frame_ref=frame_ref,
        rows=coverage.rows,
        roles=roles,
        first_year=first_year,
        last_year=last_year,
        unit_count=None if units is None else len({json.dumps(u, sort_keys=True) for u in units}),
        stat_var_count=stat_var_count,
        # A minted frame's unit cells are graph refs, since the mint decodes no composed
        # unit (`frame_materialisation.frame_from_parquet_bytes`), and its values are
        # measured, so none are rank positions.
        composed_unit=False,
        ordinal=False,
        dimensionless=_dimensionless(units),
        facets_uniform=_facets_uniform(table),
    )


def _years(manifest: Manifest, table: pa.Table) -> tuple[str | None, str | None]:
    """The first and last complete calendar year of the served window, when the frame's
    periods are calendar years and every year of the window holds rows (the `years`
    count equals its length), else `(None, None)`.

    The window is the one the digest states (`served_window`). Its last year is the
    year before the first partial or projected year it reaches, from `coverage.held_back`
    and the manifest's `incomplete_after`, so a rank or growth never ends in a year
    its source has not finished reporting or has projected."""
    if not _calendar_years(table):
        return None, None
    coverage = manifest.coverage
    counted = next((dim.count for dim in coverage.dimensions if dim.label == _YEARS), None)
    window = served_window(coverage.window or {}, coverage.held_back)
    start, end = window.get("start_year"), window.get("end_year")
    if not (isinstance(start, int) and isinstance(end, int)) or isinstance(start, bool):
        return None, None
    if isinstance(end, bool) or counted != end - start + 1:
        return None, None
    incomplete = _incomplete_starts(manifest.incomplete_after)
    if incomplete is None:
        return None, None
    last = _last_complete_year(end, coverage.held_back, incomplete)
    if last < start:
        return None, None
    return str(start), str(last)


def _calendar_years(table: pa.Table) -> bool:
    """Whether every `time_period` cell of `table` is a calendar year, such as `2024`."""
    if TIME_PERIOD_COLUMN not in table.schema.names:
        return False
    periods = table.column(TIME_PERIOD_COLUMN)
    if not (pa.types.is_string(periods.type) or pa.types.is_large_string(periods.type)):
        return False
    if periods.null_count:
        return False
    distinct = array_kernel("unique", periods)
    matched = array_kernel("match_substring_regex", distinct, pattern=_CALENDAR_YEAR)
    return bool(len(distinct)) and matched.false_count == 0


def _incomplete_starts(entries: Sequence[IncompleteAfter]) -> list[int] | None:
    """The first year of each partial or projected group of rows, or `None` when one
    names no calendar year (an absent or sub-annual `partial_period`)."""
    starts: list[int] = []
    for entry in entries:
        if entry.status not in ("partial", "projected"):
            continue
        period = entry.partial_period
        if period is None or len(period) != _YEAR_DIGITS or not period.isdigit():
            return None
        starts.append(int(period))
    return starts


def _last_complete_year(end: int, runs: Sequence[HeldBack], incomplete: Sequence[int]) -> int:
    """The last year at or before `end` that no held-back run, served or left out, and
    no partial or projected group of rows reaches."""
    spans = [(run.start_year, run.end_year) for run in runs]
    spans += [(year, end) for year in incomplete]
    year = end
    while (covering := next((lo for lo, hi in spans if lo <= year <= hi), None)) is not None:
        year = covering - 1
    return year


def _units(
    manifest: Manifest, series_stats: Sequence[SeriesStatisticsModel] | None
) -> Sequence[object] | None:
    """The unit of each series, or `None` when no source states them in full: the
    per-series rows when they cover every series, else the `unit` facet the mint chose
    for the frame (`trace.facets`), else the one each component chose
    (`trace.components`)."""
    if series_stats is not None:
        units = [series.facet.get("unit") for series in series_stats]
    elif frame_units := _unit_refs(manifest.trace.get("facets")):
        units = frame_units
    else:
        components = manifest.trace.get("components")
        if not isinstance(components, list) or not components:
            return None
        units = [_component_unit(component) for component in components]
    if any(unit is None for unit in units):
        return None
    return units


def _dimensionless(units: Sequence[object] | None) -> bool | None:
    """Whether the values are per-cent shares: `True` when every unit is `PERCENT_UNIT`,
    `False` when every unit is another ref, and `None` when the units are unknown or mix
    the two."""
    if units is None or not all(isinstance(unit, str) for unit in units):
        return None
    percent = [unit == PERCENT_UNIT for unit in units]
    if all(percent):
        return True
    return None if any(percent) else False


def _facets_uniform(table: pa.Table) -> bool | None:
    """Whether the rows hold at most one provenance and one measurementMethod, as the
    engine's `facet_heterogeneous` check reads the frame, or `None` when a facet column
    is missing."""
    names = table.schema.names
    if not all(column in names for column in FACET_IDENTITY_COLUMNS):
        return None
    return all(
        len(array_kernel("drop_null", array_kernel("unique", table.column(column)))) <= 1
        for column in FACET_IDENTITY_COLUMNS
    )


def _component_unit(component: object) -> object | None:
    refs = _unit_refs(component.get("facets") if isinstance(component, dict) else None)
    return refs[0] if len(refs) == 1 else None


def _unit_refs(facets: object) -> list[object]:
    """The `ref` of each `unit`-axis entry of a trace's `facets` list."""
    if not isinstance(facets, list):
        return []
    return [f.get("ref") for f in facets if isinstance(f, dict) and f.get("axis") == "unit"]
