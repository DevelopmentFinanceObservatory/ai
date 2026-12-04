"""The passes `make_charts` runs over a stored frame, computed over the
frame's rows as mappings. Each row goes through `Frame.rows`, then each check
runs row by row, with series keyed by sorted `(column, coordinate_text)` pairs
and the ranking by `harness.chart_binding.top_members`. They take the same
arguments as the columnar passes of `harness.frame_rows`, which reads the
frame, and of `harness.orchestrator_tools`, so a test holds the columnar
passes to them."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import ModuleType
from typing import Any

from analysis_mcp.coordinates import coordinate_text
from dfo_analysis_engine.place_type import TYPED_ROLES, enrichment_role, kind_column, type_column
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import STATUS_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN
from dfo_frame_grammar.rolling import RollingError
from harness import frame_rows as columnar_rows
from harness import orchestrator_tools
from harness.chart_binding import chart_draws, top_members, unsplit_facets
from harness.frame_rows import Unranked, narrowed
from harness.reply_figures import DrawnSeries

# The frame columns that are not coordinates of a series.
_NOT_COORDINATES = frozenset({TIME_PERIOD_COLUMN, VALUE_COLUMN, STATUS_COLUMN})


def covers_every_row(select: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> bool:
    """Whether every one of `rows` holds a value on each dimension `select`
    binds, so that a select listing every value of those dimensions names
    every row."""
    return all(row.get(name) is not None for row in rows for name in select)


def latest_shared_period(
    *, rows: Sequence[Mapping[str, Any]], select: dict[str, Any]
) -> str | None:
    """The latest period at which every series among `rows` matching `select`
    holds a value, the period apis draws a bar chart or a stat card at when
    its intent names no window; None when no rows match or the series share
    no period. A series is the rows sharing every coordinate, and cells are
    compared as apis spells them in a select (`coordinate_text`)."""
    held: dict[tuple[tuple[str, Any], ...], set[str]] = {}
    for row in rows:
        keyed = {
            name: cell if name in _NOT_COORDINATES else coordinate_text(cell)
            for name, cell in row.items()
        }
        if keyed.get("value") is None or not all(
            keyed.get(name) in value if isinstance(value, list) else keyed.get(name) == value
            for name, value in select.items()
        ):
            continue
        series = tuple(sorted((n, c) for n, c in keyed.items() if n not in _NOT_COORDINATES))
        held.setdefault(series, set()).add(str(keyed["time_period"]))
    shared = set.intersection(*held.values()) if held else set()
    return max(shared, default=None)


def with_coordinates(
    series: Sequence[DrawnSeries], rows: Sequence[Mapping[str, Any]]
) -> list[DrawnSeries]:
    """`series` with the coordinates of each one that states none, found
    among `rows`, the rows of the frame the card draws: the one series of the
    frame holding every point the drawn series holds, at the same value. A
    drawn series that several of the frame's series could be, or that shares
    its frame series with another, stays without coordinates, as does one
    with no dated point."""
    held: dict[tuple[tuple[str, str], ...], dict[str, float]] = {}
    for row in rows:
        if row.get(VALUE_COLUMN) is None:
            continue
        cells = ((name, coordinate_text(cell)) for name, cell in row.items())
        key = tuple(
            sorted(
                (name, text)
                for name, text in cells
                if name not in _NOT_COORDINATES and text is not None
            )
        )
        held.setdefault(key, {})[str(row[TIME_PERIOD_COLUMN])] = row[VALUE_COLUMN]
    found: dict[int, tuple[tuple[str, str], ...]] = {}
    for index, one in enumerate(series):
        if one.coordinates is not None or not one.points:
            continue
        if any(period is None for period, _ in one.points):
            continue
        matches = [
            key
            for key, values in held.items()
            if all(values.get(period) == value for period, value in one.points)
        ]
        if len(matches) == 1:
            found[index] = matches[0]
    claimed = Counter(found.values())
    return [
        replace(one, coordinates=dict(found[index]))
        if index in found and claimed[found[index]] == 1
        else one
        for index, one in enumerate(series)
    ]


def frame_rows(held: Any) -> list[dict[str, Any]]:
    """Every row of the frame `held` reads, as a mapping of its cells."""
    frame = Frame.from_table(columns=held.frame.columns, table=held.frame.table)
    return [dict(zip(frame.columns, row, strict=True)) for row in frame.rows]


def covering_selects(held: Any, *, selects: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = frame_rows(held)
    return [select for select in selects if covers_every_row(select, rows)]


def held_cells(dimension: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    return {
        str(row[dimension]): str(row[column])
        for row in rows
        for column in (type_column(dimension), kind_column(dimension))
        if row.get(column) is not None and row.get(dimension) is not None
    }


def role_cells(held: Any) -> dict[str, dict[str, str]]:
    rows = frame_rows(held)
    by_role = {role: held_cells(role, rows) for role in TYPED_ROLES}
    return {role: cells for role, cells in by_role.items() if cells}


def drawn_period(held: Any, *, select: dict[str, Any]) -> str | None:
    rows = [
        {
            name: cell
            for name, cell in row.items()
            if name in select or enrichment_role(name, roles=TYPED_ROLES) is None
        }
        for row in frame_rows(held)
    ]
    return latest_shared_period(rows=rows, select=select)


def plan_cut(
    held: Any,
    *,
    type_: str,
    select: dict[str, Any],
    dimension: str,
    view: dict[str, Any],
    kinds: Mapping[str, str] | None,
) -> Any:
    if held.rank_positions:
        return Unranked("not_ranked")
    cells = None
    if dimension in TYPED_ROLES:
        cells = held_cells(dimension, frame_rows(held)) or kinds
        if cells is None:
            return Unranked("kinds_needed")
    unsplit = unsplit_facets(view)
    rows = [
        {
            name: cell
            for name, cell in row.items()
            if name in select
            or (name not in unsplit and enrichment_role(name, roles=TYPED_ROLES) is None)
        }
        for row in frame_rows(held)
    ]
    try:
        top = top_members(
            rows=rows,
            select=select,
            dimension=dimension,
            limit=chart_draws(type_=type_, view=view),
            cells=cells,
        )
    except RollingError:
        return Unranked("not_ranked")
    if top is None or not top.members:
        return Unranked("not_ranked")
    return narrowed(select, dimension=dimension, top=top)


def coordinate_rows(held: Any, *, series: Sequence[DrawnSeries]) -> list[DrawnSeries]:
    rows = [
        {
            name: cell
            for name, cell in row.items()
            if enrichment_role(name, roles=TYPED_ROLES) is None
        }
        for row in frame_rows(held)
    ]
    return with_coordinates(series, rows)


# Each columnar pass, by the module that calls it and its name there, with its
# row form: the placement passes of `harness.frame_rows`, and the kinds read and
# the coordinates of `harness.orchestrator_tools`.
PASSES: dict[tuple[ModuleType, str], Callable[..., Any]] = {
    (columnar_rows, "covering_selects"): covering_selects,
    (orchestrator_tools, "_role_cells"): role_cells,
    (columnar_rows, "drawn_period"): drawn_period,
    (columnar_rows, "plan_cut"): plan_cut,
    (orchestrator_tools, "_coordinate_rows"): coordinate_rows,
}


def checked_pass(module: ModuleType, name: str) -> Callable[..., Any]:
    """The pass `name` of `module`, failing where its result differs from its
    row form's, compared as JSON text so key order counts."""
    columnar, rows = getattr(module, name), PASSES[module, name]

    def both(held: Any, **arguments: Any) -> Any:
        got = columnar(held, **arguments)
        assert json.dumps(got, default=repr) == json.dumps(rows(held, **arguments), default=repr), (
            name
        )
        return got

    return both
