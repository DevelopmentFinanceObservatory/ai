"""The passes `make_charts` runs over a stored frame, computed over the
frame's rows as mappings. Each row goes through `Frame.rows`, then each check
runs row by row, with series keyed by sorted `(column, coordinate_text)` pairs
and the ranking by `harness.cards.charts.binding.top_members`. They take the same
arguments as the columnar passes of `harness.cards.charts.rows`, which reads the
frame, and of `harness.tools.charts`, so a test holds the columnar
passes to them."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import ModuleType
from typing import Any

from analysis_mcp.opspec.units import coordinate_text
from dfo_analysis_engine.definition.lines import column_word
from dfo_analysis_engine.vocabulary.place_type import (
    TYPED_ROLES,
    enrichment_role,
    kind_column,
    type_column,
)
from dfo_frame_grammar import Frame, period_sequence
from dfo_frame_grammar.grammar import STATUS_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN
from dfo_frame_grammar.rolling import RollingError, shift_period
from harness.cards.charts import rows as columnar_rows
from harness.cards.charts.binding import (
    MembersUnkinded,
    chart_draws,
    is_facet,
    period_inside,
    top_members,
    unsplit_facets,
)
from harness.cards.charts.cuts import RankedMembers
from harness.cards.charts.reply_figures import DrawnSeries
from harness.cards.charts.rows import Unranked, narrowed
from harness.tools import charts
from presentation_mcp.assembler.contract import ChartLimits
from testkit.harness.chart_limits import LIMITS

# The frame columns that are not coordinates of a series.
_NOT_COORDINATES = frozenset({TIME_PERIOD_COLUMN, VALUE_COLUMN, STATUS_COLUMN})


def covers_every_row(select: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> bool:
    """Whether every one of `rows` holds a value on each dimension `select`
    binds, so that a select listing every value of those dimensions names
    every row."""
    return all(row.get(name) is not None for row in rows for name in select)


def with_coordinates(
    series: Sequence[DrawnSeries],
    rows: Sequence[Mapping[str, Any]],
    *,
    select: Mapping[str, Any],
    view: Mapping[str, Any],
) -> list[DrawnSeries]:
    """`series` with the coordinates of each one that states none, found
    among the `rows` `select` matches of the frame the card draws: the one
    series of the frame, keyed by `series_key`, holding every point the drawn
    series holds, at the same value, the later row standing for a period. Its
    coordinates are the non-enrichment cells every row of it shares. A drawn
    series that several of the frame's series could be, or that shares its
    frame series with another, stays without coordinates, as does one with no
    dated point."""
    valued = [row for row in _matching(rows, select) if row.get(VALUE_COLUMN) is not None]
    key = series_key(valued, select=select, view=view)
    held: dict[tuple[Any, ...], dict[str, float]] = {}
    members: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in valued:
        code = tuple(coordinate_text(row.get(name)) for name in key)
        held.setdefault(code, {})[str(row[TIME_PERIOD_COLUMN])] = row[VALUE_COLUMN]
        members.setdefault(code, []).append(row)
    found: dict[int, tuple[Any, ...]] = {}
    for index, one in enumerate(series):
        if one.coordinates is not None or not one.points:
            continue
        if any(period is None for period, _ in one.points):
            continue
        matches = [
            code
            for code, values in held.items()
            if all(values.get(period) == value for period, value in one.points)
        ]
        if len(matches) == 1:
            found[index] = matches[0]
    claimed = Counter(found.values())
    placed = {}
    for code in found.values():
        texts: dict[str, set[Any]] = {}
        for row in members[code]:
            for name, cell in row.items():
                if (
                    name not in _NOT_COORDINATES
                    and enrichment_role(name, roles=TYPED_ROLES) is None
                ):
                    texts.setdefault(name, set()).add(coordinate_text(cell))
        placed[code] = {
            name: next(iter(cells))
            for name, cells in sorted(texts.items())
            if len(cells) == 1 and next(iter(cells)) is not None
        }
    return [
        replace(one, coordinates=placed[found[index]])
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


def drawn_period(
    held: Any, *, select: dict[str, Any], view: Mapping[str, Any], within: Any = None
) -> str | None:
    """The latest period inside `within` every series of `select` holds a value
    at, each series the rows sharing the cells of its key (`series_key`)."""
    rows = frame_rows(held)
    key = series_key(rows, select=select, view=view)
    held_periods: dict[tuple[Any, ...], set[str]] = {}
    for row in _matching(rows, select):
        if row.get("value") is None or not period_inside(str(row["time_period"]), within):
            continue
        series = tuple(coordinate_text(row.get(name)) for name in key)
        held_periods.setdefault(series, set()).add(str(row["time_period"]))
    shared = set.intersection(*held_periods.values()) if held_periods else set()
    return max(shared, default=None)


def _matching(
    rows: Sequence[Mapping[str, Any]], select: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    """The rows whose cells, spelled as a select spells them, match every value
    `select` binds."""
    return [
        row
        for row in rows
        if all(
            coordinate_text(row.get(name)) in value
            if isinstance(value, list)
            else coordinate_text(row.get(name)) == value
            for name, value in select.items()
        )
    ]


def series_key(
    rows: Sequence[Mapping[str, Any]],
    *,
    select: Mapping[str, Any],
    view: Mapping[str, Any],
    first: str | None = None,
) -> list[str]:
    """The dimensions the view lists that the rows hold, a facet only when
    `select` binds it, `first` ahead of the view's order, without a column
    another of them determines over the rows `select` matches: each value of
    the other pairs with one value of it. Of two that determine each other,
    the first is kept."""
    columns = set(rows[0]) if rows else set()
    names = [
        str(dim["name"])
        for dim in view.get("dimensions") or []
        if dim["name"] in columns and (not is_facet(dim["name"]) or dim["name"] in select)
    ]
    if first in names:
        names = [first, *(name for name in names if name != first)]
    matching = _matching(rows, select)
    cells = {name: [coordinate_text(row.get(name)) for row in matching] for name in names}
    counts = {name: len(set(column)) for name, column in cells.items()}
    plural = [name for name in names if counts[name] > 1]
    determined = set()
    for name in plural:
        for other in plural:
            if other == name or counts[other] < counts[name]:
                continue
            if counts[other] == counts[name] and names.index(other) > names.index(name):
                continue
            if len(set(zip(cells[other], cells[name], strict=True))) == counts[other]:
                determined.add(name)
                break
    return [name for name in names if name not in determined]


def plan_cut(
    held: Any,
    *,
    type_: str,
    select: dict[str, Any],
    dimension: str,
    view: dict[str, Any],
    kinds: Mapping[str, str] | None,
    limits: ChartLimits = LIMITS,
    periods: int | None = None,
    within: Any = None,
    kept: Mapping[str, Any] | None = None,
    direction: Any = None,
    ranked: RankedMembers | None = None,
) -> Any:
    if held.rank_positions:
        return Unranked("not_ranked")
    cells = None
    if dimension in TYPED_ROLES:
        cells = {**(kinds or {}), **held_cells(dimension, frame_rows(held))}
        if not cells:
            return Unranked("kinds_needed")
    unsplit = unsplit_facets(view)
    held_rows = frame_rows(held)
    key = series_key(held_rows, select=select, view=view, first=dimension)
    columns = {
        dimension,
        *(
            name
            for name in key
            if name in select or enrichment_role(name, roles=TYPED_ROLES) is None
        ),
        *select,
        *(
            name
            for name in (held_rows[0] if held_rows else {})
            if is_facet(name) and name not in unsplit
        ),
        *_NOT_COORDINATES,
    }
    rows = [
        {name: cell for name, cell in row.items() if name in columns}
        for row in held_rows
        if period_inside(str(row["time_period"]), within)
    ]
    try:
        top = top_members(
            rows=rows,
            select=select,
            dimension=dimension,
            limit=chart_draws(type_=type_, periods=periods, limits=limits),
            cells=cells,
            direction=direction,
            ranked=ranked
            if ranked is not None and ranked.column == column_word(dimension)
            else None,
        )
    except RollingError:
        return Unranked("not_ranked")
    except MembersUnkinded:
        return Unranked("kinds_needed")
    if top is None or not top.members:
        return Unranked("not_ranked")
    draws = chart_draws(type_=type_, periods=periods, limits=limits)
    key = series_key(held_rows, select=select, view=view, first=dimension)
    member_of = {
        tuple(coordinate_text(row.get(name)) for name in key): coordinate_text(row.get(dimension))
        for row in reversed(_matching(held_rows, select))
    }
    series = Counter(member_of.values())
    points = (
        None
        if kept is None
        else kept_points(held_rows, select=select, view=view, window=kept, by=dimension)
    )
    members, drawn, total = [], 0, 0
    for member in top.members:
        drawn += series.get(member, 0)
        total += 0 if points is None else points.get(member, 0)
        if drawn > draws or total > limits.table_rows:
            break
        members.append(member)
    top = replace(top, members=members or top.members[:1])
    return narrowed(select, dimension=dimension, top=top)


def kept_points(
    rows: Sequence[Mapping[str, Any]],
    *,
    select: Mapping[str, Any],
    view: Mapping[str, Any],
    window: Mapping[str, Any],
    by: str,
) -> dict[Any, int] | None:
    """Each `by` member's points a table of `select` keeps over `window` on a
    frame keeping a selection in each period: for each of its series, the
    window's periods it holds a row in, plus the window's periods no row
    holds. An end counted from the latest moves from the newest period a
    selected row with no status holds; None when an end cannot be read."""
    matching = _matching(rows, select)
    if not matching:
        return {}
    coverage = view.get("coverage") or []
    ends = {**dict(zip(("start", "end"), coverage, strict=False)), **window}
    # The newest period, refused over a span or periods of two grains.
    unflagged = {str(row["time_period"]) for row in matching if row.get(STATUS_COLUMN) is None}
    points = len({len(period) for period in unflagged}) == 1 and not any(
        "/" in period for period in unflagged
    )
    newest = max(unflagged) if points else None
    labels = []
    for side in ("start", "end"):
        one = ends.get(side)
        if isinstance(one, Mapping):
            if newest is None:
                return None
            one = shift_period(newest, one["offset"])
        if one is None:
            return None
        labels.append(str(one))
    start, end = labels
    # The window's periods as dfo-apis lists them (`bind.count_selected_points`).
    frame_held = {str(row["time_period"]) for row in rows}
    grain = view.get("period_grain") or {4: "year", 7: "month", 10: "day"}.get(
        len(start.split("/")[0])
    )
    # A span frame's rows share the one span its coverage names.
    span = coverage[0] if len(set(coverage)) == 1 and "/" in str(coverage[0]) else None
    try:
        window = set(
            period_sequence(
                start=start,
                end=end,
                grain=str(grain),
                observed=frozenset(frame_held) if grain == "day" else frozenset(),
                span=span,
            )
        )
    except ValueError:
        window = set()
    gaps = len(window - frame_held)
    key = series_key(rows, select=select, view=view)
    series: dict[tuple[Any, ...], tuple[Any, set[str]]] = {}
    for row in matching:
        code = tuple(coordinate_text(row.get(name)) for name in key)
        member, periods = series.setdefault(code, (coordinate_text(row.get(by)), set()))
        if str(row["time_period"]) in window:
            periods.add(str(row["time_period"]))
    points: dict[Any, int] = {}
    for member, periods in series.values():
        points[member] = points.get(member, 0) + len(periods) + gaps
    return points


def coordinate_rows(
    held: Any,
    *,
    series: Sequence[DrawnSeries],
    select: Mapping[str, Any],
    view: Mapping[str, Any],
) -> list[DrawnSeries]:
    return with_coordinates(series, frame_rows(held), select=select, view=view)


# Each columnar pass, by the module that calls it and its name there, with its
# row form: the placement passes and the kinds read of `harness.cards.charts.rows`, and
# the coordinates of `harness.tools.charts`.
PASSES: dict[tuple[ModuleType, str], Callable[..., Any]] = {
    (columnar_rows, "covering_selects"): covering_selects,
    (columnar_rows, "role_cells"): role_cells,
    (columnar_rows, "drawn_period"): drawn_period,
    (columnar_rows, "plan_cut"): plan_cut,
    (charts, "_coordinate_rows"): coordinate_rows,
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
