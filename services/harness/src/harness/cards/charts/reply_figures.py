"""What a drawn card holds, and the values of it a reply may state.

`make_charts` (`harness.tools.charts`) returns two things for each
card it draws, both built here from the drawn payload of the platform's
write reply, which holds every series the card draws with every point:
`holds`, what the card covers with no value in it, and `reply_figures`, the
values a reply may state, each with its series, unit and period.

The platform's fact summary lists at most twelve of a card's series, so no
count, extreme or value here is read from it. It supplies only identity,
where the payload carries none: a stat card's series id, and the coordinates
of the series it lists, which a series is named by.

A breakdown cell (`stat_var_<axis>`) may hold a code's dcid, and a place or party
role cell (`financingRecipient`) a place's or a party's. `labelled` names a table's
series by the texts of its cells, a dcid cell as its label with the dcid after it,
and a name matches a series or a coordinate by that text, by the label alone or by
the cell value (`common.reading.breakdown_labels`).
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

# The dimensions of a table row that name no entity, which its label leaves out.
_UNLABELLED_DIMENSIONS = frozenset({STAT_VAR_COLUMN, UNIT_COLUMN, *FACET_IDENTITY_COLUMNS})
# The most members a card may compare for a reply to state every one, as a "top five" asks.
_FEW_MEMBERS = 5
# The frame columns that are not coordinates of a series.
_NOT_COORDINATES = frozenset({TIME_PERIOD_COLUMN, VALUE_COLUMN, STATUS_COLUMN})

type Point = tuple[str | None, float]


@dataclass(frozen=True)
class DrawnSeries:
    """One series a card draws. `points` are its observed points, each a
    period and a value, in drawn order, which need not be period order
    (`series_ends`); a point with no value is left out. `coordinates` are
    None when nothing states them. `cells` are the dimension cells a table's
    series label joins, empty for a series the platform labels itself."""

    id: str | None
    label: str
    unit: Any
    points: tuple[Point, ...]
    coordinates: Mapping[str, str] | None = None
    cells: tuple[Cell, ...] = ()


def drawn_series(component: Mapping[str, Any], summary: Mapping[str, Any]) -> list[DrawnSeries]:
    """Every series `component`, the drawn component of a write reply's
    payload, holds, in drawn order. A line or bar chart draws its `series`. A
    stat card is one series of its headline point. A table's rows are grouped
    as the platform groups them, by `series_id` when every row carries one
    and by `dimensions` otherwise. Any other card draws none.

    `summary`, the card's wire fact summary, gives a series its coordinates,
    and a series the payload leaves unnamed its id. It matches by id where the
    id is unique in both, and by position where the payload names no series
    and the summary lists as many as the card draws.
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
    """The points holding a value. One the platform marks missing holds no
    `value`, and a null `value` is none."""
    return tuple(
        (_period(point), point["value"]) for point in points if point.get("value") is not None
    )


def _period_key(period: str | None) -> tuple[str, str] | None:
    """Where `period` sits in time, as the day it ends at and then the day it
    begins at, or None when it is not a period the frame grammar writes
    (`parse_time_period`): a year, a month, a day, or a span of two of one
    grain. A year or a month ends at its last day, so periods of every grain
    order together, and a span orders by its end and then its start."""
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
    """The positions of the earliest and the latest of `periods`, at least
    one, by `_period_key`. When any of them has no key they keep the order
    they are given in, so the result is the first position and the last."""
    keys = [_period_key(period) for period in periods]
    if None in keys:
        return 0, len(periods) - 1
    order = sorted(range(len(periods)), key=lambda index: keys[index] or ("", ""))
    return order[0], order[-1]


def series_ends(series: DrawnSeries) -> tuple[Point, Point] | None:
    """The first and the last point of `series`, or None when it holds no
    point. They are the earliest and the latest by period (`_period_key`),
    whatever order the series draws its points in. A series holding a period
    with no key begins at its first drawn point and ends at its last."""
    points = series.points
    if not points:
        return None
    first, last = _first_and_last([period for period, _ in points])
    return points[first], points[last]


def _table_series(rows: Sequence[Mapping[str, Any]]) -> list[DrawnSeries]:
    """A table's rows as series, in first-seen order. A series is labelled as
    the platform labels it: the values of its entity dimensions, which the
    rows hold as labels, joined in the order of their names, or its
    `stat_var` when it has none."""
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
    """A table series' label: its cells' texts (`CellLabels.text`), joined."""
    return " / ".join(labels.text(name, value) for name, value in cells)


def _cell_names(column: str, value: str, labels: CellLabels) -> set[str]:
    """What names the cell `value` of `column`, casefolded: its value, its text and
    its label in `labels`."""
    label = labels.label(column, value)
    names = {value, labels.text(column, value), *(() if label is None else (label,))}
    return {name.casefold() for name in names}


def _series_names(series: DrawnSeries, labels: CellLabels) -> set[str]:
    """What names `series` itself, casefolded: its label, and for a table series its
    cells joined by their values or by their labels in `labels`."""
    names = {series.label}
    if series.cells:
        names.add(_joined(series.cells, NO_LABELS))
        names.add(" / ".join(labels.label(name, value) or value for name, value in series.cells))
    return {name.casefold() for name in names}


def series_cells(series: Sequence[DrawnSeries]) -> list[Cell]:
    """Every cell `series` are labelled or named by: a table series' dimension
    cells and each series' coordinates, whose breakdown cells and place and party
    role cells `labelled` and `card_result` read labels for."""
    return [cell for one in series for cell in (*one.cells, *(one.coordinates or {}).items())]


def labelled(series: Sequence[DrawnSeries], labels: CellLabels) -> list[DrawnSeries]:
    """`series` with each table series labelled by its cells' `labels`; a
    series the platform labels keeps its label."""
    return [replace(one, label=_joined(one.cells, labels)) if one.cells else one for one in series]


def _identified(
    series: list[DrawnSeries], listed: Sequence[Mapping[str, Any]]
) -> list[DrawnSeries]:
    """`series` with the ids and coordinates the summary's `listed` series
    state for them. A repeated id names no one series, so it gives nothing."""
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
    """The `names` matching no series of a card some of whose series state no
    coordinates, since a name among them may be one of those series."""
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
    """`series` with the coordinates of each one that states none, found
    among the rows of `frame`, the frame the card draws, that `select`, the
    card's select, matches: the one series of the frame holding every point
    the drawn series holds, at the same value. The frame's series are keyed as
    dfo-apis keys the series a select resolves to (`series_key` over `view`),
    and the coordinates are the cells of `columns` each row of that series
    shares. A drawn series that several of the frame's series could be, or
    that shares its frame series with another, stays without coordinates, as
    does one with no dated point. A later row of a series at one period stands
    for it. Only the values at the periods the drawn series hold are read into
    Python."""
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
    # Arrow keeps the rows whose value may equal a drawn one, and Python's own
    # equality then decides.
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
    """The floats a frame's value equals where it equals a value `series`
    draw. These are each number as a float and both signs of zero, which
    `is_in` tells apart and a Python set does not."""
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
    """What `make_charts` returns of a drawn card beside its title.

    `holds` is `card_holds`. `reply_figures` are the values a reply may
    state, each a series label, a value, its unit where the series has one
    and its period where the point has one:

    - A series named in `state_values_for` gives its last value; its first
      as well when `state_span`; and when `state_period` names a period, its
      value there in place of the last. First and last are by period
      (`series_ends`).
    - A card of one series gives the same with no name, and with
      `state_period` its last value beside the one at that period.
    - A card of several series that share one period and one unit also gives
      its largest and smallest series, marked, with the members the mark
      was chosen among (`among`: the series drawn, and on a cut card the
      members with a value they were cut from). Every series tying for the
      largest or for the smallest is given with that mark, and none is marked where
      all hold one value. Of five series or fewer it gives every one, in drawn order.
    - A redraw gives only the series named. A card every series of which was
      on the canvas as the turn began (`on_canvas`, series ids) has nothing
      new to state, and a card drawing any other series, or one with no id,
      is a new card.

    A name matches a series on its label or on the value of a coordinate
    that tells the card's series apart, or on the label in `labels` of a
    cell it holds (`_named`), whatever its case. A name matching
    none is listed under `not_in_card`, or under `not_matched` while a series
    of the card states no coordinates, since it may be that series. A stated
    series with no value at `state_period`, or with no value to give at all,
    is listed under `no_value`, with the period asked of it.

    `extremes` lists those of each series named, or of the one series the card draws
    (`series_extremes`).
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
    """What a card covers, with no value in it: its series count, the first
    and last period any of its series holds a value at (ordered as
    `series_ends` orders a series' points), the unit its series
    share, and its series labels in drawn order. Every count and relation is
    taken over every drawn series:

    - `cut`, on a card cut to the members of a dimension that rank first: how many it
      draws, of how many members with a value at which period, and how many
      it leaves out as group totals, unallocated amounts or members of another
      level (`other_kinds`) and for having no value at that period (`unvalued`), with
      which members it lists when they are not the largest (`ranking`).
    - `direction`, on a card of several series over several periods: how many
      of those holding a value in both its first and its last period end higher
      than, lower than or level with where they began, among how many such
      series of how many drawn. Left out where fewer than two hold both.
    - `series_order`, on a card of several series sharing one period and one
      unit: `highest_first` or `lowest_first` when the labels are listed in
      that order of their values, series of one value in either order.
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
    """`card_holds`' `direction` over a card running from `first` to `last`."""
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
    """The highest and the lowest value of `series`, and its largest rise and largest
    fall from one period to the next, each with the unit it reads in and every period
    it falls in, a change as `2015 to 2016`. A series that never rises or never falls
    has no such change. A change over periods with no value is of another length, so it is
    not ranked and `no_value_between` names it (`_gaps`). Empty for a series of fewer than
    two values, or whose periods do not order (`_period_key`)."""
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
    """The neighbours of `periods`, in time order, with periods of the series' own spacing
    missing between them. The spacing is the shortest from the end of one period to the end
    of the next, so data published every five years has none missing."""
    ends = {period: _last_day(period) for period in periods}
    apart = {(one, other): (ends[other] - ends[one]).days for one, other in pairwise(periods)}
    # Months, quarters and years differ in length by less than half.
    longest = 1.5 * min(apart.values())
    return [pair for pair, days in apart.items() if days > longest]


def _last_day(period: str) -> date:
    """The last day of `period`, a label `_period_key` orders."""
    year, month, day = map(int, (_period_key(period) or ("", ""))[0].split("-"))
    return date(year, month, min(day, monthrange(year, month)[1]))


def _named(
    series: Sequence[DrawnSeries], name: str, labels: CellLabels = NO_LABELS
) -> list[DrawnSeries]:
    """The series `name` names: those it names itself (`_series_names`), or
    holding it as the value, the text or the label in `labels` of a coordinate
    (`_cell_names`) that not every series of the card holds at that value."""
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
    """The points of `series` a reply states, in period order: its last, or
    the one at `state_period` in its place; before it its first when
    `state_span`; and after the one at `state_period` its last when
    `state_span` or when the card draws no other series (`sole`). First and
    last are `series_ends`, and a period two of its points share gives no
    point."""
    ends = series_ends(series)
    at = [point for point in series.points if point[0] == state_period]
    stated = [ends[0]] if ends and state_span else []
    if state_period is not None and len(at) == 1:
        stated += at
    if ends and (state_period is None or state_span or sole):
        stated.append(ends[1])
    return list(dict.fromkeys(stated))


def point_figure(series: DrawnSeries, point: Point) -> dict[str, Any]:
    """`point` of `series` as an entry of `reply_figures`: the series label,
    the value, the unit where the series has one and the period where the
    point has one."""
    period, value = point
    figure: dict[str, Any] = {"series": series.label, "value": value}
    if series.unit is not None:
        figure["unit"] = series.unit
    if period is not None:
        figure["period"] = period
    return figure


def _shared_unit(series: Sequence[DrawnSeries]) -> Any:
    """The unit every series holds, or None when they differ or hold none."""
    units = [one.unit for one in series]
    return units[0] if units and all(unit == units[0] for unit in units) else None


def _compared(series: Sequence[DrawnSeries]) -> list[DrawnSeries]:
    """The series that rank against each other: those of `_alike`, when their values
    differ; else none."""
    alike = _alike(series)
    return alike if len({one.points[0][1] for one in alike}) > 1 else []


def _alike(series: Sequence[DrawnSeries]) -> list[DrawnSeries]:
    """The series holding a value, when a card of several series draws each
    at one point, all at one period and in one unit; else none. Values with no
    unit are not known to be of one kind."""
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
    """The largest and the smallest of the series that rank against each
    other (`_compared`): every series tying for each, in drawn order."""
    compared = _compared(series)
    if not compared:
        return {}
    values = [one.points[0][1] for one in compared]
    return {
        mark: [one for one in compared if one.points[0][1] == extreme]
        for mark, extreme in (("largest", max(values)), ("smallest", min(values)))
    }


def _among(drawn: int, *, cut: TopMembers | None) -> dict[str, int]:
    """The members a count or an extreme describes. They are `drawn` series of
    the card, and on a cut card the members with a value they were cut from."""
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
