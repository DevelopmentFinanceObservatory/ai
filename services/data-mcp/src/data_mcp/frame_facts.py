"""What `get_data` knows about the frame it returns, as `common.next_moves.FrameFacts`.

Only complete figures count, and a fact no complete source states stays unknown
(`None`), so the moves it guards drop out of the line.

The role counts and the years come from the manifest's `coverage`
(`CoverageModel.dimensions`, `window`, `held_back`), which count the whole frame. The
years are the digest's served window (`common.held_back.served_window`) cut at the
manifest's `move_facts.periods.complete_through`, and are known only for a frame of
calendar years whose manifest states move facts. The units come from the per-series
statistics when they cover every series (`statistics_needs_fetch`),
else from the `unit` facet the mint chose for the frame or for each `trace.components`
entry. The pooling verdicts, the grain, the distinct period count, the years in which
an entity of the first year also holds rows and the facets come from the frame's cells,
read while its rows were claimed (`frame_materialisation.TableFacts`). Whether the
values add up across entities is the manifest's `move_facts.additive_across_entities`,
unknown when it states none.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from common.held_back import served_window
from common.materialisation import FrameRef
from common.move_facts import complete_years
from common.next_moves import FrameFacts, RoleFacts
from common.place_type import role_columns
from dfo_analysis_engine.place_type import TYPED_ROLES
from dfo_analysis_engine.unit_refs import PERCENT_UNIT

from data_mcp.frame_materialisation import TableFacts
from data_mcp.manifest import Manifest, SeriesStatisticsModel

_YEARS = "years"


def frame_facts(
    *,
    manifest: Manifest,
    frame_ref: FrameRef,
    table_facts: TableFacts,
    role_keys: Sequence[str],
    stat_var_count: int | None,
    series_stats: Sequence[SeriesStatisticsModel] | None,
    statistics_fetch_failed: bool,
) -> FrameFacts:
    """The facts about the frame `manifest` describes, held under `frame_ref`.

    Args:
        manifest: The call's manifest, narrowed to the rendering served.
        frame_ref: The reference the frame is held under.
        table_facts: What the call read from the frame's cells.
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
    pooling_refused = table_facts.pooling_refused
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
    first_year, last_year = _years(manifest, calendar_years=table_facts.calendar_years)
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
        growth_end_years=_growth_end_years(table_facts, first_year=first_year),
        period_count=table_facts.period_count,
        unit_count=None if units is None else len({json.dumps(u, sort_keys=True) for u in units}),
        stat_var_count=stat_var_count,
        # A minted frame's unit cells are graph refs, since the mint decodes no composed
        # unit (`frame_materialisation.frame_from_parquet_bytes`), and its values are
        # measured, so none are rank positions.
        composed_unit=False,
        ordinal=False,
        dimensionless=_dimensionless(units),
        additive=(manifest.move_facts.additive_across_entities if manifest.move_facts else None),
        facets_uniform=table_facts.facets_uniform,
    )


def _years(manifest: Manifest, *, calendar_years: bool) -> tuple[str | None, str | None]:
    """The first and last complete calendar year of the served window, when the frame's
    periods are calendar years (`calendar_years`) and every year of the window holds
    rows (the `years` count equals its length), else `(None, None)`.

    The window is the one the digest states (`served_window`). Its last year is cut at
    the `move_facts.periods.complete_through` dfo-apis states on the manifest
    (`common.move_facts.complete_years`), the rule the analysis verbs' lines follow, so
    a rank or growth never ends in a year the frame serves partly reported or projected.
    A manifest stating no move facts gives no years."""
    if not calendar_years:
        return None, None
    coverage = manifest.coverage
    counted = next((dim.count for dim in coverage.dimensions if dim.label == _YEARS), None)
    window = served_window(coverage.window or {}, coverage.held_back)
    start, end = window.get("start_year"), window.get("end_year")
    if not (isinstance(start, int) and isinstance(end, int)) or isinstance(start, bool):
        return None, None
    if isinstance(end, bool) or counted != end - start + 1:
        return None, None
    return complete_years(start, end, manifest.move_facts)


def _growth_end_years(table_facts: TableFacts, *, first_year: str | None) -> frozenset[str] | None:
    """The years a `growth` from `first_year` can end in with some entity at both ends,
    from the frame's cells (`TableFacts.growth_ends`), when they start in `first_year`."""
    ends = table_facts.growth_ends
    if first_year is None or ends is None or ends[0] != first_year:
        return None
    return ends[1]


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


def _component_unit(component: object) -> object | None:
    refs = _unit_refs(component.get("facets") if isinstance(component, dict) else None)
    return refs[0] if len(refs) == 1 else None


def _unit_refs(facets: object) -> list[object]:
    """The `ref` of each `unit`-axis entry of a trace's `facets` list."""
    if not isinstance(facets, list):
        return []
    return [f.get("ref") for f in facets if isinstance(f, dict) and f.get("axis") == "unit"]
