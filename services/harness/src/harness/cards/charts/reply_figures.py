"""What a drawn card covers, and the values of it a reply may state.

The platform's fact summary lists at most twelve of a card's series, so no count, extreme or value
is read from it, only identity where the drawn payload has none.
"""

from __future__ import annotations

from calendar import monthrange
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from itertools import pairwise
from typing import Any

import pyarrow as pa
from common.reading.breakdown_labels import NO_LABELS, Cell, CellLabels
from common.reading.figures import change_reading, unit_reading
from dfo_frame_grammar import array_kernel
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    FrameError,
    parse_time_period,
)

from harness.cards.charts.binding import FrameColumns, TopMembers, series_codes, series_key

# The dimensions that name no entity, which a table series' label leaves out.
_UNLABELLED_DIMENSIONS = frozenset({STAT_VAR_COLUMN, UNIT_COLUMN, *FACET_IDENTITY_COLUMNS})
# The most members for which a reply may state every value, as a "top five" asks.
_FEW_MEMBERS = 5
_NOT_COORDINATES = frozenset({TIME_PERIOD_COLUMN, VALUE_COLUMN, STATUS_COLUMN})

type Point = tuple[str | None, float]


@dataclass(frozen=True)
class DrawnSeries:
    """One series a card draws. `points` are in drawn order, which need not be period order.
    `coordinates` are None when nothing states them, and `cells` are empty for a series the
    platform labels itself.
    """

    id: str | None
    label: str
    unit: Any
    points: tuple[Point, ...]
    coordinates: Mapping[str, str] | None = None
    cells: tuple[Cell, ...] = ()


def drawn_series(component: Mapping[str, Any], summary: Mapping[str, Any]) -> list[DrawnSeries]:
    """A table's rows are grouped as the platform groups them: by `series_id` when every row has
    one, else by `dimensions`. `summary` matches by an id unique in both, and by position only
    where the payload names no series and the counts agree.
    """
    match component.get("type"):
        case "stat_card":
            value = component.get("value")
            series = [
                DrawnSeries(
                    id=None,
                    label=str(component.get("label") or ""),
                    unit=component.get("unit"),
                    points=() if value is None else ((_period(component), value),),
                )
            ]
        case "table":
            series = _table_series(component.get("rows") or [])
        case _:
            series = [
                DrawnSeries(
                    id=drawn.get("id") or None,
                    label=str(drawn.get("label") or drawn.get("id") or ""),
                    unit=drawn.get("unit"),
                    points=_observed(drawn.get("points") or []),
                )
                for drawn in component.get("series") or []
            ]
    return _identified(series, [e for e in summary.get("series") or [] if isinstance(e, Mapping)])


def _period(point: Mapping[str, Any]) -> str | None:
    period = point.get("period")
    return None if period is None else str(period)


def _observed(points: Sequence[Mapping[str, Any]]) -> tuple[Point, ...]:
    """The points with a value. The platform marks a missing one with no `value`, or a null one."""
    return tuple(
        (_period(point), point["value"]) for point in points if point.get("value") is not None
    )


def _period_key(period: str | None) -> tuple[str, str] | None:
    """A year or a month ends at its last day, so periods of every grain order together."""
    if period is None:
        return None
    try:
        parsed = parse_time_period(period)
    except FrameError:
        return None
    # Zero-padded days order by code point as by date, and no month runs past day 31.
    return parsed.end + "-12-31"[len(parsed.end) - 4 :], parsed.start + "-01-01"[
        len(parsed.start) - 4 :
    ]


def _first_and_last(periods: Sequence[str | None]) -> tuple[int, int]:
    """When any period has no key, the given order stands."""
    keys = [_period_key(period) for period in periods]
    if None in keys:
        return 0, len(periods) - 1
    order = sorted(range(len(periods)), key=lambda index: keys[index] or ("", ""))
    return order[0], order[-1]


def series_ends(series: DrawnSeries) -> tuple[Point, Point] | None:
    """The first and the last point of `series` by period, whatever order it draws them in."""
    points = series.points
    if not points:
        return None
    first, last = _first_and_last([period for period, _ in points])
    return points[first], points[last]


def _table_series(rows: Sequence[Mapping[str, Any]]) -> list[DrawnSeries]:
    """Labelled as the platform does: entity values by dimension name, else the `stat_var`."""
    by_id = bool(rows) and all(
        isinstance(row.get("series_id"), str) and row["series_id"] for row in rows
    )
    names = list(rows[0].get("dimensions") or {}) if rows else []
    groups: dict[Any, list[Mapping[str, Any]]] = {}
    for row in rows:
        dimensions = row.get("dimensions") or {}
        key = row["series_id"] if by_id else tuple(dimensions.get(name) for name in names)
        groups.setdefault(key, []).append(row)
    series = []
    for key, members in groups.items():
        dimensions = members[0].get("dimensions") or {}
        entities = tuple(
            (name, str(dimensions[name]))
            for name in sorted(names)
            if name not in _UNLABELLED_DIMENSIONS and dimensions.get(name) is not None
        )
        series.append(
            DrawnSeries(
                id=key if by_id else None,
                label=_joined(entities, NO_LABELS) or str(dimensions.get(STAT_VAR_COLUMN) or ""),
                unit=members[0].get("unit"),
                points=_observed(members),
                cells=entities,
            )
        )
    return series


def _joined(cells: Sequence[Cell], labels: CellLabels) -> str:
    return " / ".join(labels.text(name, value) for name, value in cells)


def _cell_names(column: str, value: str, labels: CellLabels) -> set[str]:
    """What names the cell `value`, casefolded: its value, its text and its label."""
    label = labels.label(column, value)
    names = {value, labels.text(column, value), *(() if label is None else (label,))}
    return {name.casefold() for name in names}


def _series_names(series: DrawnSeries, labels: CellLabels) -> set[str]:
    names = {series.label}
    if series.cells:
        names.add(_joined(series.cells, NO_LABELS))
        names.add(" / ".join(labels.label(name, value) or value for name, value in series.cells))
    return {name.casefold() for name in names}


def series_cells(series: Sequence[DrawnSeries]) -> list[Cell]:
    """Every cell `series` are labelled or named by."""
    return [cell for one in series for cell in (*one.cells, *(one.coordinates or {}).items())]


def labelled(series: Sequence[DrawnSeries], labels: CellLabels) -> list[DrawnSeries]:
    """`series` with each table series relabelled. A series the platform labels keeps its label."""
    return [replace(one, label=_joined(one.cells, labels)) if one.cells else one for one in series]


def _identified(
    series: list[DrawnSeries], listed: Sequence[Mapping[str, Any]]
) -> list[DrawnSeries]:
    """A repeated id names no one series, so it gives nothing."""
    if all(one.id is None for one in series):
        if len(listed) != len(series):
            return series
        return [
            replace(one, id=entry.get("id") or None, coordinates=_coordinates(entry))
            for one, entry in zip(series, listed, strict=True)
        ]
    drawn_ids = Counter(one.id for one in series)
    listed_ids = Counter(entry.get("id") for entry in listed)
    by_id = {entry.get("id"): entry for entry in listed}
    return [
        replace(one, coordinates=_coordinates(by_id[one.id]))
        if one.id is not None and drawn_ids[one.id] == 1 and listed_ids[one.id] == 1
        else one
        for one in series
    ]


def _coordinates(entry: Mapping[str, Any]) -> dict[str, str] | None:
    held = {
        str(name): value
        for name, value in (entry.get("coordinates") or {}).items()
        if isinstance(value, str)
    }
    return held or None


def unplaced_names(
    series: Sequence[DrawnSeries], names: Sequence[str], *, labels: CellLabels = NO_LABELS
) -> list[str]:
    """Names matching no series while some series state no coordinates: a name may be one."""
    if all(one.coordinates is not None for one in series):
        return []
    return [name for name in names if not _named(series, name, labels)]


def frame_with_coordinates(
    series: Sequence[DrawnSeries],
    frame: FrameColumns,
    *,
    select: Mapping[str, Any],
    view: Mapping[str, Any],
    columns: Collection[str],
) -> list[DrawnSeries]:
    """A drawn series takes the coordinates of the one frame series with all its points at the same
    values. One that matches several, shares its match with another, or has no dated point stays
    without.
    """
    wanted = [
        index
        for index, one in enumerate(series)
        if one.coordinates is None
        and one.points
        and not any(period is None for period, _ in one.points)
    ]
    if not wanted:
        return list(series)
    coordinates = sorted(name for name in columns if name not in _NOT_COORDINATES)
    valued = array_kernel(
        "and_kleene",
        frame.matching(select),
        array_kernel("is_valid", frame.column(VALUE_COLUMN)),
    )
    rows = array_kernel("cast", array_kernel("indices_nonzero", valued), pa.int64())
    keys = series_codes(frame, series_key(frame, select=select, view=view, rows=rows), rows)
    periods = frame.periods()
    asked = {period for index in wanted for period, _ in series[index].points}
    period_code = {text: code for code, text in enumerate(periods.cells) if text in asked}
    row_periods = array_kernel("take", periods.codes, rows)
    held = pa.table({"series": keys, "period": row_periods, "row": rows}).filter(
        array_kernel(
            "is_in", row_periods, value_set=pa.array(list(period_code.values()), pa.int64())
        )
    )
    # A later row of a series at a period stands for it, as a later write does.
    last = held.group_by(["series", "period"], use_threads=False).aggregate([("row", "max")])
    last_values = array_kernel("take", frame.column(VALUE_COLUMN), last["row_max"].combine_chunks())
    # Arrow keeps the rows that may equal a drawn value, and Python's equality then decides.
    candidates = last.filter(
        array_kernel(
            "is_in",
            last_values,
            value_set=pa.array(_float_forms(series[index] for index in wanted), pa.float64()),
        )
    )
    valued: dict[int, dict[Any, set[int]]] = {}
    for key, code, value in zip(
        candidates["series"].to_pylist(),
        candidates["period"].to_pylist(),
        array_kernel(
            "take", frame.column(VALUE_COLUMN), candidates["row_max"].combine_chunks()
        ).to_pylist(),
        strict=True,
    ):
        valued.setdefault(code, {}).setdefault(value, set()).add(key)
    found: dict[int, int] = {}
    for index in wanted:
        matches: set[int] | None = None
        for period, value in series[index].points:
            code = period_code.get(period)
            try:
                holding = set() if code is None else valued.get(code, {}).get(value, set())
            except TypeError:
                # A value no row can equal, such as a list, matches no series.
                holding = set()
            matches = holding if matches is None else matches & holding
        if matches is not None and len(matches) == 1:
            found[index] = next(iter(matches))
    claimed = Counter(found.values())
    placed: dict[int, dict[str, str]] = {}
    for key in {key for key in found.values() if claimed[key] == 1}:
        held_rows = array_kernel("filter", rows, array_kernel("equal", keys, key))
        placed[key] = {}
        for name in coordinates:
            coded = frame.texts(name)
            codes = array_kernel("unique", array_kernel("take", coded.codes, held_rows))
            code = codes[0].as_py() if len(codes) == 1 else None
            if code is not None and (text := coded.cells[code]) is not None:
                placed[key][name] = text
    return [
        replace(one, coordinates=placed[found[index]])
        if index in found and claimed[found[index]] == 1
        else one
        for index, one in enumerate(series)
    ]


def _float_forms(series: Iterable[DrawnSeries]) -> list[float]:
    """Both signs of zero are given, which `is_in` tells apart and a Python set does not."""
    forms: set[float] = set()
    for one in series:
        for _, value in one.points:
            if isinstance(value, int | float):
                try:
                    forms.add(float(value))
                except OverflowError:
                    continue
    zeros = [0.0, -0.0] if 0.0 in forms else []
    return [*(form for form in forms if form != 0.0), *zeros]


def card_result(
    series: Sequence[DrawnSeries],
    *,
    state_values_for: Sequence[str] = (),
    state_span: bool = False,
    state_period: str | None = None,
    on_canvas: Collection[str] = (),
    cut: TopMembers | None = None,
    labels: CellLabels = NO_LABELS,
) -> dict[str, Any]:
    """What `make_charts` returns of a drawn card beside its title: `holds`, `reply_figures` and
    `extremes`.

    A card of several series that share a period and a unit gives its largest and smallest, with
    every tie, and every series when there are at most `_FEW_MEMBERS`. A card whose series were all
    in `on_canvas` is a redraw and gives only the series named.

    A name matching none is `not_in_card`, or `not_matched` while a series states no coordinates,
    since it may be that one.
    """
    result: dict[str, Any] = {"holds": card_holds(series, cut=cut)}
    chosen: list[DrawnSeries] = []
    unmatched: list[str] = []
    for name in state_values_for:
        named = _named(series, name, labels)
        if not named:
            unmatched.append(name)
        chosen += [one for one in named if one not in chosen]
    redrawn = bool(series) and all(one.id in on_canvas for one in series)
    if len(series) == 1 and not chosen and not redrawn:
        chosen = list(series)
    figures: list[dict[str, Any]] = []
    no_value: list[dict[str, str]] = []
    for one in chosen:
        stated = _stated_points(
            one, state_span=state_span, state_period=state_period, sole=len(series) == 1
        )
        figures += [point_figure(one, point) for point in stated]
        if not stated or state_period not in {None, *(period for period, _ in stated)}:
            no_value.append(
                {"series": one.label} | ({"period": state_period} if state_period else {})
            )
    compared = [] if redrawn else _alike(series)
    if len(compared) <= _FEW_MEMBERS:
        members = [point_figure(one, one.points[0]) for one in compared]
        figures += [figure for figure in members if figure not in figures]
    extremes = {} if redrawn else _extremes(series)
    among = _among(len(compared), cut=cut)
    for mark, tied in extremes.items():
        for one in tied:
            figure = point_figure(one, one.points[0])
            if figure in figures:
                figure = figures[figures.index(figure)]
            else:
                figures.append(figure)
            figure.update(mark=mark, among=among)
    result["reply_figures"] = figures
    over_time = [
        {"series": one.label, **found}
        for one in chosen or (series if len(series) == 1 else ())
        if (found := series_extremes(one))
    ]
    if over_time:
        result["extremes"] = over_time
    if unmatched:
        placed = all(one.coordinates is not None for one in series)
        result["not_in_card" if placed else "not_matched"] = unmatched
    if no_value:
        result["no_value"] = no_value
    return result


def card_holds(series: Sequence[DrawnSeries], *, cut: TopMembers | None = None) -> dict[str, Any]:
    """Every count and relation is taken over every drawn series. `direction` compares only series
    with a value in both the first and the last period, and is left out where fewer than two have
    both.
    """
    holds: dict[str, Any] = {"series_count": len(series)}
    periods = [period for one in series for period, _ in one.points if period is not None]
    if periods:
        first, last = _first_and_last(periods)
        holds["first_period"], holds["last_period"] = periods[first], periods[last]
    if (unit := _shared_unit(series)) is not None:
        holds["unit"] = unit
    holds["series"] = [one.label for one in series]
    if cut is not None:
        holds["cut"] = cut.stated()
    if periods and (direction := _direction(series, periods[first], periods[last], cut=cut)):
        holds["direction"] = direction
    if order := _series_order(series):
        holds["series_order"] = order
    return holds


def _direction(
    series: Sequence[DrawnSeries], first: str, last: str, *, cut: TopMembers | None
) -> dict[str, Any] | None:
    drawn = [dict(one.points) for one in series]
    ends = [(held[first], held[last]) for held in drawn if first in held and last in held]
    if first == last or len(ends) < 2:
        return None
    return {
        "higher_at_last": sum(end > start for start, end in ends),
        "lower_at_last": sum(end < start for start, end in ends),
        "unchanged": sum(end == start for start, end in ends),
        "among": {"with_both_periods": len(ends), **_among(len(series), cut=cut)},
    }


def series_extremes(series: DrawnSeries) -> dict[str, Any]:
    """A change over periods with no value is of another length, so it is not ranked and
    `no_value_between` names it. Empty for fewer than two values or periods that do not order.
    """
    values = dict(series.points)
    keys = {period: _period_key(period) for period in values}
    if len(values) < 2 or len(values) < len(series.points) or None in keys.values():
        return {}
    ordered = sorted(values, key=lambda period: keys[period] or ("", ""))
    levels = {str(period): Decimal(str(values[period])) for period in ordered}
    gaps = _gaps(list(levels))
    steps = {
        f"{before} to {after}": levels[after] - levels[before]
        for before, after in pairwise(levels)
        if (before, after) not in gaps
    }
    reading = unit_reading(series.unit)
    moved, factor = change_reading(reading)
    found: dict[str, tuple[dict[str, Decimal], Decimal, Any]] = {
        "highest": (levels, max(levels.values()), series.unit),
        "lowest": (levels, min(levels.values()), series.unit),
    }
    step_unit = series.unit if moved is reading else moved.label
    if (rise := max(steps.values())) > 0:
        found["largest_rise"] = (steps, rise, step_unit)
    if (fall := min(steps.values())) < 0:
        found["largest_fall"] = (steps, fall, step_unit)
    extremes: dict[str, Any] = {
        name: {
            "value": float(extreme * Decimal(str(factor)) if held is steps else extreme),
            **({"unit": unit} if unit is not None else {}),
            "periods": [period for period, value in held.items() if value == extreme],
        }
        for name, (held, extreme, unit) in found.items()
    }
    if gaps:
        extremes["no_value_between"] = [f"{before} to {after}" for before, after in gaps]
    return extremes


def _gaps(periods: Sequence[str]) -> list[tuple[str, str]]:
    """The spacing is the shortest in the series, so five-yearly data has no period missing."""
    ends = {period: _last_day(period) for period in periods}
    apart = {(one, other): (ends[other] - ends[one]).days for one, other in pairwise(periods)}
    # Months, quarters and years differ in length by less than half.
    longest = 1.5 * min(apart.values())
    return [pair for pair, days in apart.items() if days > longest]


def _last_day(period: str) -> date:
    year, month, day = map(int, (_period_key(period) or ("", ""))[0].split("-"))
    return date(year, month, min(day, monthrange(year, month)[1]))


def _named(
    series: Sequence[DrawnSeries], name: str, labels: CellLabels = NO_LABELS
) -> list[DrawnSeries]:
    """Matches a label, or a coordinate that not every series of the card shares."""
    wanted = name.strip().casefold()
    placed = [one.coordinates for one in series if one.coordinates is not None]

    def tells_apart(key: str, value: str) -> bool:
        return len(series) == 1 or any(held.get(key) != value for held in placed)

    return [
        one
        for one in series
        if wanted in _series_names(one, labels)
        or any(
            wanted in _cell_names(key, value, labels) and tells_apart(key, value)
            for key, value in (one.coordinates or {}).items()
        )
    ]


def _stated_points(
    series: DrawnSeries, *, state_span: bool, state_period: str | None, sole: bool
) -> list[Point]:
    """A period two of the series' points share gives no point."""
    ends = series_ends(series)
    at = [point for point in series.points if point[0] == state_period]
    stated = [ends[0]] if ends and state_span else []
    if state_period is not None and len(at) == 1:
        stated += at
    if ends and (state_period is None or state_span or sole):
        stated.append(ends[1])
    return list(dict.fromkeys(stated))


def point_figure(series: DrawnSeries, point: Point) -> dict[str, Any]:
    period, value = point
    figure: dict[str, Any] = {"series": series.label, "value": value}
    if series.unit is not None:
        figure["unit"] = series.unit
    if period is not None:
        figure["period"] = period
    return figure


def _shared_unit(series: Sequence[DrawnSeries]) -> Any:
    """The unit every series has, or None when they differ or have none."""
    units = [one.unit for one in series]
    return units[0] if units and all(unit == units[0] for unit in units) else None


def _compared(series: Sequence[DrawnSeries]) -> list[DrawnSeries]:
    """The series of `_alike` when their values differ, else none."""
    alike = _alike(series)
    return alike if len({one.points[0][1] for one in alike}) > 1 else []


def _alike(series: Sequence[DrawnSeries]) -> list[DrawnSeries]:
    """Values with no unit are not known to be of one kind."""
    valued = [one for one in series if one.points]
    periods = {period for one in valued for period, _ in one.points}
    units = [one.unit for one in valued]
    if (
        len(valued) < 2
        or any(len(one.points) != 1 for one in valued)
        or len(periods) != 1
        or None in periods
        or any(unit is None or unit != units[0] for unit in units)
    ):
        return []
    return valued


def _extremes(series: Sequence[DrawnSeries]) -> dict[str, list[DrawnSeries]]:
    """Every series tying for the largest and for the smallest, in drawn order."""
    compared = _compared(series)
    if not compared:
        return {}
    values = [one.points[0][1] for one in compared]
    return {
        mark: [one for one in compared if one.points[0][1] == extreme]
        for mark, extreme in (("largest", max(values)), ("smallest", min(values)))
    }


def _among(drawn: int, *, cut: TopMembers | None) -> dict[str, int]:
    """The members a count or an extreme describes: on a cut card, those it was cut from."""
    among = {"drawn": drawn}
    return among if cut is None else among | {"with_a_value": cut.holding}


def _series_order(series: Sequence[DrawnSeries]) -> str | None:
    compared = _compared(series)
    if len(compared) != len(series):
        return None
    values = [one.points[0][1] for one in compared]
    if values == sorted(values, reverse=True):
        return "highest_first"
    if values == sorted(values):
        return "lowest_first"
    return None
