"""The select checks `make_charts` (`harness.tools.charts`) runs before
a write: the binding shapes the platform certainly refuses, and the ranking
of one dimension's members that cuts a select over the series cap.
"""

from __future__ import annotations

import calendar
import json
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import pyarrow as pa
from analysis_mcp.opspec.units import coordinate_text
from dfo_analysis_engine.definition.lines import column_word
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    PLACE_LEVELS,
    TYPED_ROLES,
    enrichment_role,
    kind_column,
    levels_of,
    type_column,
)
from dfo_frame_grammar import (
    Frame,
    FrameError,
    array_kernel,
    count_periods,
    scalar_kernel,
    unit_cells,
    unit_codes,
)
from dfo_frame_grammar.grammar import (
    DEFLATION_BASES,
    FACET_IDENTITY_COLUMNS,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)
from dfo_frame_grammar.rolling import RollingError, latest_anchor, shift_period
from dfo_spec_kit.identity import canonicalize
from presentation_mcp.assembler.contract import ChartLimits

from harness.cards.charts.cuts import (
    ANOTHER_MEASURE,
    Cut,
    RankedMembers,
    Ranking,
)
from harness.cards.frames.ranking import Direction
from harness.pipeline.contracts import HarnessCode, harness_refusal

# Charts one make_charts call may draw.
MAX_CHARTS_PER_CALL = 8
# The apis service's `facet_dimension_names` (dfo-data-tools' `assembler/frame_view.py`):
# the facet columns a select may leave unbound. The platform refuses one only
# when it splits a series, and keys a series by one only when the select binds it.
_FACET_DIMENSIONS = frozenset({UNIT_COLUMN, *FACET_IDENTITY_COLUMNS})
_MEASUREMENT_METHOD = "measurementMethod"


def is_facet(name: str) -> bool:
    """Whether `name` is a facet column (`_FACET_DIMENSIONS`): a unit, a
    measurement method or a provenance, whose members a cut would rank across
    units, methods or sources."""
    return name in _FACET_DIMENSIONS


def enriched_member(name: str) -> str | None:
    """The member dimension whose members enrichment column `name` describes
    (`_party_class`, `_type` and the like, `enrichment_role`), None for any
    other column. Each member holds one such cell, so the column keys no more
    series than its member dimension does."""
    return enrichment_role(name, roles=TYPED_ROLES)


def dimension_count(dim: Mapping[str, Any]) -> int:
    """How many members a view's dimension entry counts: its `total_count`, else
    the values it lists, else 1, so an entry missing both never refuses."""
    count = dim.get("total_count")
    if isinstance(count, int):
        return count
    values = dim.get("values")
    return len(values) if isinstance(values, list) and values else 1


def frame_span(view: Mapping[str, Any]) -> str | None:
    """The one span every row of a frame with `view` covers, such as `2019/2022`, read
    from its coverage, which states that span as its first and last period; None for a
    frame of points. dfo-apis refuses a frame holding a span beside any other period
    (`assembler/frame_view._period_grain_and_span` in dfo-data-tools), so a span frame
    holds one period: no window counts from it, no line is drawn along it, and no
    period comes before it."""
    coverage = view.get("coverage") or []
    if len(coverage) == 2 and coverage[0] == coverage[1] and "/" in str(coverage[0]):
        return str(coverage[0])
    return None


def compares_members(view: dict[str, Any]) -> bool:
    """Whether a frame with `view` holds a dimension of several members a bar chart
    compares (`_plural_dimension_names`): one marked plural that is no facet and no
    enrichment column."""
    return bool(_plural_dimension_names(view))


def _plural_dimension_names(view: dict[str, Any]) -> set[str]:
    """The view's non-facet dimension names marked `plural: true` -- the ones
    a `stat_card` select must pin to a single value or the platform resolves
    more than one series. A facet column (`_FACET_DIMENSIONS`) is exempt: the
    platform refuses an unbound facet only when it splits a series, and a
    plural `unit` such as `{USDollar, null}` often names one series with a
    unit on some rows. A dimension entry that is not a `{name, plural, values}`
    mapping (scripted fixtures list bare dimension names)
    carries no plurality signal, so it is skipped rather than guessed at. An
    enrichment column (`_party_class`, `_type` and the like) describes a member
    and splits no series, so it is exempt too, as `harness.cards.charts.rows.drawn_period`
    reads without it."""
    return {
        str(dim["name"])
        for dim in view.get("dimensions") or []
        if isinstance(dim, dict)
        and dim.get("plural")
        and dim.get("name")
        and dim["name"] not in _FACET_DIMENSIONS
        and enriched_member(str(dim["name"])) is None
    }


# The first and last period a chart's stated window draws, each a period label
# (`period_days`), an end it leaves out None.
type Within = tuple[str | None, str | None]

_YEAR = re.compile(r"\d{4}")
_QUARTER_LABEL = re.compile(r"(\d{4})-Q([1-4])")
_MONTH_LABEL = re.compile(r"\d{4}-(?:0[1-9]|1[0-2])")
_DAY_LABEL = re.compile(r"\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])")


def period_days(label: str) -> tuple[str, str] | None:
    """The first and last day a period label covers, as `YYYY-MM-DD` text, which
    orders as the days do: a year, a quarter (`2022-Q4`), a month, a day, or a
    span of two of them (`2015/2022`). A month ends at its day 31, which no
    shorter month holds, so a day of it still falls inside. None for any other
    spelling."""
    if "/" in label:
        first, _, last = label.partition("/")
        start, end = period_days(first), period_days(last)
        return None if start is None or end is None else (start[0], end[1])
    if _YEAR.fullmatch(label):
        return f"{label}-01-01", f"{label}-12-31"
    if match := _QUARTER_LABEL.fullmatch(label):
        year, quarter = match[1], int(match[2])
        return f"{year}-{3 * quarter - 2:02d}-01", f"{year}-{3 * quarter:02d}-31"
    if _MONTH_LABEL.fullmatch(label):
        return f"{label}-01", f"{label}-31"
    if _DAY_LABEL.fullmatch(label):
        return label, label
    return None


def period_inside(period: str, within: Within | None) -> bool:
    """Whether every day `period` covers falls inside `within`, from the first
    day of its start to the last day of its end, each end read at its own grain
    (`period_days`): a year window holds every month and quarter of its years.
    A period or an end `period_days` cannot read, such as a fiscal span
    `2019/20`, is compared with that end as text, as apis orders labels. True
    for no window."""
    if within is None:
        return True
    days = period_days(period)
    start, end = within
    for bound, first in ((start, True), (end, False)):
        if bound is None:
            continue
        edge = period_days(bound)
        if days is None or edge is None:
            if (period < bound) if first else (period > bound):
                return False
        elif (days[0] < edge[0]) if first else (days[1] > edge[1]):
            return False
    return True


def held_period(label: str, held: Iterable[str]) -> str | None:
    """The period among `held`, a series' periods at its frame's grain, that
    `label` names: `label` itself when held, else the latest held period inside
    it, so a basis of `2020` reads a quarterly or monthly series at its last
    period of 2020. None when none is held."""
    periods = list(held)
    if label in periods:
        return label
    inside = [period for period in periods if period_inside(period, (label, label))]
    return max(inside, key=lambda period: period_days(period) or ("", ""), default=None)


def unsplit_facets(view: Mapping[str, Any]) -> frozenset[str]:
    """The facet columns (`_FACET_DIMENSIONS`) `view` marks `plural: false`.
    apis computes `plural` over the series keys under the frame's
    continuation (`frame_view.series_keys` in dfo-data-tools), so such a
    facet splits no series. An estimate's method on the rows that continue
    an observed series names that same series."""
    return frozenset(
        str(dim["name"])
        for dim in view.get("dimensions") or []
        if isinstance(dim, dict)
        and dim.get("name") in _FACET_DIMENSIONS
        and dim.get("plural") is False
    )


def window_periods(
    window: Mapping[str, Any] | None,
    view: Mapping[str, Any],
    *,
    observed: Collection[str] = (),
    anchor: str | None = None,
) -> int | None:
    """The periods a chart written with `window` draws for each series of a
    frame with `view`, as dfo-apis counts them (`candidate._window_periods` in
    dfo-data-tools, through `count_periods`): the window with each end it
    leaves out filled from the frame's coverage, every period from its first
    to its last at the view's grain, gaps included. At day grain a day the
    calendar lacks counts when the frame holds it, so `observed` gives the
    frame's periods; without them such days go uncounted. A span frame, whose
    coverage is one span, draws one period over a window covering it.

    An end counted from the latest is resolved as dfo-apis' `resolve_rolling`
    resolves it, `anchor` moved by its offset (`shift_period`), which moves a
    day by offset 0 only. A window with both ends counted from the latest
    spans the periods between their offsets, whatever the anchor; one with a
    single such end needs `anchor`. None for a window it cannot count: an end
    missing from both the window and the coverage, a single end counted from
    the latest with no `anchor`, a day moved by any offset but 0, and a window
    `count_periods` refuses, such as one with a label at another grain,
    `2020-Q1`, or ends out of order. A view stating no grain is read at the
    grain of the window's first label."""
    span = frame_span(view)
    resolved = _resolved_window(window, view, anchor=anchor)
    if not isinstance(resolved, tuple):
        return resolved
    start, end, grain = resolved
    try:
        return count_periods(
            start=start,
            end=end,
            grain=grain,
            observed=frozenset(observed) if grain == "day" else frozenset(),
            span=span,
        )
    except ValueError:
        return None


def _resolved_window(
    window: Mapping[str, Any] | None, view: Mapping[str, Any], *, anchor: str | None
) -> tuple[str, str, str] | int | None:
    """`window`'s first and last labels and grain for `count_periods`
    (`window_periods`), or the periods of a window with both ends counted
    from the latest, or None when it cannot be read."""
    coverage = view.get("coverage") or []
    edges = dict(zip(("start", "end"), coverage, strict=True)) if len(coverage) == 2 else {}
    ends = {**edges, **{side: end for side, end in (window or {}).items() if end is not None}}
    start, end = ends.get("start"), ends.get("end")
    if start is None or end is None:
        return None
    labels = [str(one) for one in (start, end) if not isinstance(one, Mapping)]
    grain = view.get("period_grain") or (
        _LABEL_GRAINS.get(len(labels[0].split("/")[0])) if labels else None
    )
    if isinstance(start, Mapping) and isinstance(end, Mapping):
        if grain == "day" and (_offset(start), _offset(end)) != (0, 0):
            return None
        return _offset_span(start, end)
    if anchor is not None:
        start, end = (_moved(one, anchor) for one in (start, end))
    if grain is None or not isinstance(start, str) or not isinstance(end, str):
        return None
    return start, end, str(grain)


def window_period_bound(window: Mapping[str, Any] | None, view: Mapping[str, Any]) -> int | None:
    """The most periods `window` can draw on a frame with `view` before its
    rows are read (`window_periods`). At day grain the frame may hold any day
    the calendar lacks inside the window, three in a February and one in a
    30-day month, each counted as held. A single end counted from the latest
    moves from at most the coverage's last period, so its window spans at most
    the periods it spans from there. A view stating no grain is read at the
    grain of the window's first label. None when it cannot be bounded."""
    coverage = view.get("coverage") or []
    edges = dict(zip(("start", "end"), coverage, strict=True)) if len(coverage) == 2 else {}
    ends = {**edges, **{side: end for side, end in (window or {}).items() if end is not None}}
    start, end = ends.get("start"), ends.get("end")
    if isinstance(start, Mapping) != isinstance(end, Mapping):
        if "start" not in edges:
            return None
        # The anchor is a held period, so it lies inside the coverage: a moved
        # end reaches at most the coverage's last moved, a moved start at
        # least its first moved.
        if isinstance(end, Mapping):
            end = _moved(end, str(edges["end"]))
        else:
            start = _moved(start, str(edges["start"]))
        if start is None or end is None:
            return None
    bounded = {"start": start, "end": end}
    grain = view.get("period_grain") or _LABEL_GRAINS.get(len(str(start)))
    if grain != "day" or isinstance(start, Mapping) or isinstance(end, Mapping):
        return window_periods(bounded, view)
    return window_periods(bounded, view, observed=_days_the_calendar_lacks(str(start), str(end)))


def _days_the_calendar_lacks(start: str, end: str) -> list[str]:
    """Every day label from `start`'s month to `end`'s that the calendar
    lacks, from the 29th to the 31st: what a frame may hold that no calendar
    count includes."""
    try:
        first, last = ((int(label[:4]), int(label[5:7])) for label in (start, end))
    except ValueError:
        return []
    days = []
    year, month = first
    while (year, month) <= last:
        length = calendar.monthrange(year, month)[1]
        days += [f"{year:04d}-{month:02d}-{day}" for day in range(length + 1, 32)]
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return days


def _offset(end: Mapping[str, Any]) -> Any:
    return end.get("offset", 0)


def _moved(end: Any, anchor: str) -> str | None:
    """`end` as a label: a label as it is, and an end counted from the latest
    moved from `anchor` by its offset (`shift_period`); None when it cannot
    move."""
    if not isinstance(end, Mapping):
        return str(end)
    offset = _offset(end)
    if end.get("anchor") != "latest" or not isinstance(offset, int):
        return None
    try:
        return shift_period(anchor, offset)
    except (FrameError, RollingError):
        return None


# The grain of a period label by its length, for a view that states none.
_LABEL_GRAINS = {len("YYYY"): "year", len("YYYY-MM"): "month", len("YYYY-MM-DD"): "day"}


def _offset_span(start: Any, end: Any) -> int | None:
    """The periods between two ends counted from the latest, both counted; None
    unless both are counted from the latest, in order."""
    if not (isinstance(start, Mapping) and isinstance(end, Mapping)):
        return None
    first, last = start.get("offset", 0), end.get("offset", 0)
    if not (isinstance(first, int) and isinstance(last, int)) or first > last:
        return None
    return last - first + 1


def window_ends(
    window: Mapping[str, Any] | None, view: Mapping[str, Any], *, anchor: str | None
) -> tuple[str, str] | None:
    """The first and last period `window` draws on a frame with `view`, as
    labels: each end it leaves out filled from the frame's coverage, and an
    end counted from the latest (`{"anchor": "latest", "offset": n}`) moved
    `n` periods from `anchor` (`shift_period`). On a frame that does not roll,
    dfo-apis' `resolve_rolling` takes the anchor from the selected series
    (`rolling._anchor_of_selection` in dfo-data-tools), which
    `selection_anchor` gives for a frame keeping a selection in each period.
    None for ends it cannot read, and for an end counted from the latest with
    no `anchor`."""
    coverage = view.get("coverage") or []
    edges = dict(zip(("start", "end"), coverage, strict=True)) if len(coverage) == 2 else {}
    ends = {**edges, **{side: end for side, end in (window or {}).items() if end is not None}}
    labels = []
    for side in ("start", "end"):
        end = ends.get(side)
        if isinstance(end, Mapping):
            offset = end.get("offset", 0)
            if end.get("anchor") != "latest" or not isinstance(offset, int) or anchor is None:
                return None
            try:
                end = shift_period(anchor, offset)
            except (FrameError, RollingError):
                return None
        if end is None:
            return None
        labels.append(str(end))
    return labels[0], labels[1]


def selection_anchor(
    frame: FrameColumns,
    *,
    select: Mapping[str, Any],
    view: Mapping[str, Any],
    rows: pa.Array | None = None,
) -> str | None:
    """The period a window counted from the latest is anchored at among the
    rows `select` matches (`rows` when given) of a frame that does not roll,
    as dfo-apis anchors it (`rolling._anchor_of_selection` in dfo-data-tools):
    over the periods each selected series (`series_key`) holds in a row with
    no status, the frame grammar's anchor (`latest_anchor`). On a frame whose
    view states it keeps a selection in each period the selected series are
    pooled as one, so the anchor is the newest period any of them holds. None
    when no period resolves."""
    if rows is None:
        rows = _positions(frame.matching(select))
    if STATUS_COLUMN in frame.columns:
        unflagged = array_kernel("is_null", array_kernel("take", frame.column(STATUS_COLUMN), rows))
        rows = array_kernel("filter", rows, unflagged)
    if not len(rows):
        return None
    periods = frame.periods()
    cells = array_kernel("take", periods.codes, rows).to_pylist()
    if view.get("selects_per_period"):
        codes = [0] * len(cells)
    else:
        codes = series_codes(frame, series_key(frame, select=select, view=view, rows=rows), rows)
        codes = codes.to_pylist()
    population: dict[int, set[str]] = {}
    for code, cell in zip(codes, cells, strict=True):
        population.setdefault(code, set()).add(str(periods.cells[cell]))
    try:
        return latest_anchor([population]).period
    except (RollingError, FrameError):
        return None


def kept_points(
    frame: FrameColumns,
    *,
    select: Mapping[str, Any],
    view: Mapping[str, Any],
    window: Mapping[str, Any],
    by: str | None = None,
) -> dict[str | None, int] | None:
    """The points a table of `select` drawn over `window` keeps on a frame
    keeping a selection in each period, as dfo-apis counts its rows
    (`bind.count_selected_points` in dfo-data-tools): for each series
    (`series_key`), the window's periods it holds a row in, plus the window's
    periods no row of the frame holds. The window's ends are read by
    `window_ends`, an end counted from the latest anchored at the selected
    rows (`selection_anchor`). The total is keyed by None, or with `by`, each
    series' points are summed under its `by` cell. A period is in the window
    when it falls between the ends as text, as dfo-apis bounds a point frame's
    periods; a day the calendar lacks that the frame holds is one of them, as
    `count_periods` counts it. None when the ends cannot be read."""
    rows = _positions(frame.matching(select))
    if not len(rows):
        return {}
    relative = any(isinstance(end, Mapping) for end in window.values())
    anchor = (
        selection_anchor(frame, select=select, view={**view, "selects_per_period": True}, rows=rows)
        if relative
        else None
    )
    ends = window_ends(window, view, anchor=anchor)
    if ends is None:
        return None
    start, end = ends
    periods = frame.periods()
    observed = [str(cell) for cell in periods.cells if cell is not None]
    span = window_periods({"start": start, "end": end}, view, observed=observed) or 0
    inside = pa.array([start <= str(cell) <= end for cell in periods.cells], pa.bool_())
    gaps = max(0, span - sum(inside.to_pylist()))
    series, owner = _series_of(frame, select=select, view=view, rows=rows, by=by)
    in_window = array_kernel("take", inside, array_kernel("take", periods.codes, rows)).to_pylist()
    period_codes = array_kernel("take", periods.codes, rows).to_pylist()
    pairs: set[tuple[int, int]] = set()
    members: dict[int, str | None] = {}
    for code, period, hit, member in zip(series, period_codes, in_window, owner, strict=True):
        members.setdefault(code, member)
        if hit:
            pairs.add((code, period))
    points: dict[str | None, int] = {}
    for member in members.values():
        points[member] = points.get(member, 0) + gaps
    for code, _ in pairs:
        points[members[code]] += 1
    return points


def member_series(
    frame: FrameColumns, *, select: Mapping[str, Any], view: Mapping[str, Any], by: str
) -> dict[str | None, int]:
    """The series `select` resolves to among the rows of `frame`
    (`series_key`), counted under the `by` cell of each. A member whose rows
    differ on a column the key keeps, such as a place typed `Country` in one
    year and `Country,Place` in the next, holds a series for each."""
    rows = _positions(frame.matching(select))
    if not len(rows):
        return {}
    series, owner = _series_of(frame, select=select, view=view, rows=rows, by=by)
    first: dict[int, str | None] = {}
    for code, member in zip(series, owner, strict=True):
        first.setdefault(code, member)
    return dict(Counter(first.values()))


def _series_of(
    frame: FrameColumns,
    *,
    select: Mapping[str, Any],
    view: Mapping[str, Any],
    rows: pa.Array,
    by: str | None,
) -> tuple[list[int], list[str | None]]:
    """The series code of each of `rows` (`series_key`, `by` first), and its
    `by` cell, None for each without `by`."""
    key = series_key(frame, select=select, view=view, first=by, rows=rows)
    series = series_codes(frame, key, rows).to_pylist()
    if by is None:
        return series, [None] * len(rows)
    texts = frame.texts(by)
    return series, [
        texts.cells[code] for code in array_kernel("take", texts.codes, rows).to_pylist()
    ]


def chart_draws(*, type_: str, periods: int | None, limits: ChartLimits) -> int:
    """The most series a `type_` chart draws under `limits`: a line chart's
    series, a component's for bars or a table, and for a table no more than
    fit its rows over the `periods` its window draws (`window_periods`). A
    table over periods that cannot be counted draws a component's series, and
    the platform judges its rows. Every cut and every cap the harness states
    is sized by it."""
    if type_ == "line_chart":
        return min(limits.line_chart_series, limits.series_per_component)
    if type_ == "table" and periods:
        return max(1, min(limits.series_per_component, limits.table_rows // periods))
    return limits.series_per_component


def select_binding_ok(
    *,
    type_: str,
    select: dict[str, Any],
    view: dict[str, Any],
) -> dict[str, Any] | None:
    """The binding shapes the platform certainly refuses for their shape
    (the catalogue grammar and the platform's own checks): a select binding a dimension the view
    does not declare; a `stat_card` select that leaves a non-facet plural dimension unpinned; and
    for `line_chart` and `bar_chart`, a select that arrays more than one
    dimension. `table` may array more than one dimension; the catalogue
    grammar restricts the single-array-dimension rule to `line_chart` and
    `bar_chart`. A non-mapping `select` (a model that emitted a JSON array or
    scalar for select_json) is a rejection reason here rather than an
    `AttributeError` on `.items()`. Returns `None` when the binding is fine,
    else the harness refusal `select_invalid`, with the reason as its
    `message`. The rejection is caught here, before a `write_component`
    round trip. The refusal of a select binding an undeclared dimension lists
    every dimension name the view declares, in the view's order, as
    `fix.dimensions`. A select over the series a chart draws is counted
    against the chart limits from the frame's rows (`over_limits`)."""
    if not isinstance(select, dict):
        return _select_invalid(f"{type_} select is not a JSON object: {select!r}")
    declared = _declared_dimensions(view)
    undeclared = sorted(select.keys() - declared.keys()) if declared else []
    if undeclared:
        return _select_invalid(
            f"{type_} select binds {undeclared}, which the frame does not declare. "
            f"The frame's dimensions are {list(declared)}",
            fix={"dimensions": list(declared)},
        )
    array_dims = sorted(name for name, value in select.items() if isinstance(value, list))
    if type_ == "stat_card":
        reason = _stat_card_binding_reason(select=select, view=view, array_dims=array_dims)
        return _select_invalid(reason) if reason is not None else None
    if type_ in ("line_chart", "bar_chart") and len(array_dims) > 1:
        return _select_invalid(
            f"{type_} select carries array values for more than one dimension: {array_dims}"
        )
    return None


def distinct_count(values: list[Any]) -> int:
    """How many different values a select lists. apis resolves a repeated value
    to one series."""
    return len({json.dumps(member, sort_keys=True) for member in values})


def series_bound(*, select: dict[str, Any], view: Mapping[str, Any]) -> int:
    """A bound, never below the count, on the series `select` resolves to on a
    frame with `view` (`count_series`): the lesser of the view's
    `series_count` and the product, over every dimension, of the distinct
    values a listed array names, 1 for a single bound value, an unbound facet
    column or a dimension of one value the view marks `plural: false`, whose
    series then share it, a null included, and for any other
    dimension `select` leaves unbound its `total_count` plus one, since
    `total_count` leaves out the null a row can hold there, unless the view
    states it holds none (`holds_null: false`). A bare dimension name (scripted
    fixtures) states no count and counts 1. A select listing more
    than one measurement method is bounded by the product alone
    (`_lists_methods`)."""
    product = 1
    for dim in view.get("dimensions") or []:
        if isinstance(dim, str):
            continue
        if not isinstance(dim, Mapping) or not dim.get("name"):
            continue
        name = str(dim["name"])
        if name in select:
            continue
        count = dimension_count(dim)
        if name in _FACET_DIMENSIONS or (dim.get("plural") is False and count <= 1):
            continue
        product *= count + (0 if dim.get("holds_null") is False else 1)
    for value in select.values():
        if isinstance(value, list):
            product *= distinct_count(value)
    stated = view.get("series_count")
    if not isinstance(stated, int) or _lists_methods(select):
        return product
    return min(product, stated)


def _lists_methods(select: Mapping[str, Any]) -> bool:
    """Whether `select` lists more than one measurement method. dfo-apis then
    keys each row by its own method, so a series an estimate continues counts
    once for each method, more than the view's `series_count`, which counts
    the continued series once."""
    value = select.get(_MEASUREMENT_METHOD)
    return isinstance(value, list) and distinct_count(value) > 1


@dataclass(frozen=True, kw_only=True)
class SeriesCount:
    """What a select resolves to on a frame's rows (`count_series`): its
    `series`, the rows a table of them draws over its window, None when they
    were not counted, and each dimension of the series key with how many
    values its series hold, a null included. `periods`, when the rows were
    read to count them, are the periods its window draws for each series
    (`window_periods`), None when they were not counted there."""

    series: int
    rows: int | None = None
    dimensions: Mapping[str, int] = field(default_factory=dict)
    periods: int | None = None

    @property
    def multiplying(self) -> dict[str, int]:
        """The dimensions whose series hold more than one value, fewest values
        first, then by name."""
        return dict(
            sorted(
                ((name, count) for name, count in self.dimensions.items() if count > 1),
                key=lambda factor: (factor[1], factor[0]),
            )
        )


@dataclass(frozen=True, kw_only=True)
class Over:
    """The chart limit a count passes (`over_limits`): the limit's name, the
    count it holds the chart to, series or rows, and its cap."""

    limit: str
    count: int
    cap: int


def over_limits(type_: str, count: SeriesCount | None, limits: ChartLimits) -> Over | None:
    """The limit a `type_` chart of `count` passes, as dfo-apis checks it: a
    line chart's series past `MAX_LINE_CHART_SERIES`, any chart's past
    `MAX_SERIES_PER_COMPONENT`, then a table's rows past `MAX_TABLE_ROWS`.
    None when the count is within them, or there is no count."""
    if count is None:
        return None
    if type_ == "line_chart" and count.series > limits.line_chart_series:
        return Over(limit="MAX_LINE_CHART_SERIES", count=count.series, cap=limits.line_chart_series)
    if count.series > limits.series_per_component:
        return Over(
            limit="MAX_SERIES_PER_COMPONENT", count=count.series, cap=limits.series_per_component
        )
    if type_ == "table" and count.rows is not None and count.rows > limits.table_rows:
        return Over(limit="MAX_TABLE_ROWS", count=count.rows, cap=limits.table_rows)
    return None


def every_series_selects(*, type_: str, view: dict[str, Any]) -> list[dict[str, Any]]:
    """The selects that may name every series of a frame with `view`, for a
    chart whose select is empty, in the order to try them: each binds one
    non-facet dimension to every value it holds, a dimension of one value
    before one of several. The view lists a dimension's values up to a cap,
    so only a dimension whose listed values number its `total_count` (1 where
    the view states none) is bound, and only a select `select_binding_ok`
    passes is kept. A select over the series the chart draws is cut by
    `make_charts` or judged by the platform.

    The view counts a dimension's values without its empty cells, and a row
    with no value on the bound dimension is not named, so a select here names
    every series only when `frame_covers_every_row` says so of the frame.
    """
    listed = [
        (str(dim["name"]), list(dim["values"]))
        for dim in view.get("dimensions") or []
        if isinstance(dim, dict)
        and dim.get("name")
        and dim["name"] not in _FACET_DIMENSIONS
        and isinstance(dim.get("values"), list)
        and dim["values"]
        and len(dim["values"]) == dim.get("total_count", 1)
    ]
    selects = [
        {name: values[0] if len(values) == 1 else values}
        for name, values in sorted(listed, key=lambda entry: len(entry[1]) > 1)
    ]
    return [
        select
        for select in selects
        if select_binding_ok(type_=type_, select=select, view=view) is None
    ]


def empty_select_refusal(
    *, type_: str, view: dict[str, Any], unread: bool = False
) -> dict[str, Any]:
    """The refusal of an empty select on a frame no select of
    `every_series_selects` names every series of, or when `unread`, on a
    frame whose rows could not be read to check one, with every dimension
    name the view declares as `fix.dimensions`. Either way a select that
    binds a dimension draws, so the code is the same."""
    declared = list(_declared_dimensions(view))
    reason = (
        "the frame's rows could not be read just now to check that it would show every series"
        if unread
        else "no dimension of the frame lists every series: the view lists only some of its "
        "values, or some series hold no value on it"
    )
    return _select_invalid(
        f"{type_} select is empty, and {reason}. Bind a dimension to a value the view lists "
        f"for it, from {declared}",
        fix={"dimensions": declared},
    )


def pick_is_unfollowed(*, rolling: bool) -> bool:
    """Whether a list of the members of a dimension that rank first, picked from today's data,
    would not follow a card on a `rolling` frame, whose period moves with the data. Such
    a chart is not cut to a pick, and an over-cap one is refused instead, as is a chart
    whose window counts from the latest (`harness.cards.charts.intent._moves`)."""
    return rolling


def cut_dimension_of(
    *, select: dict[str, Any], view: dict[str, Any], compare: str | None = None
) -> tuple[str, int] | None:
    """The one dimension a cut of `select` lists the first members of, with how many
    members it lists, or leaves unbound where the view counts them: the chart's named
    `compare`, whatever other dimension multiplies its series, unless it is a facet
    column (`_FACET_DIMENSIONS`), whose members a cut would rank across units, methods
    or sources, or bound to one value; with no compare, the one multiplying dimension
    (`over_cap_dimension`). None when there is no such dimension."""
    if compare is None:
        return over_cap_dimension(select=select, view=view)
    if compare in _FACET_DIMENSIONS:
        return None
    value = select.get(compare)
    if isinstance(value, list):
        return compare, distinct_count(value)
    if value is not None:
        return None
    total = next(
        (
            dimension_count(dim)
            for dim in view.get("dimensions") or []
            if isinstance(dim, dict) and dim.get("name") == compare
        ),
        0,
    )
    return (compare, total) if total > 1 else None


def over_cap_dimension(*, select: dict[str, Any], view: dict[str, Any]) -> tuple[str, int] | None:
    """The one dimension whose values multiply `series_bound` past one,
    unbound or listed, with the factor it contributes, when exactly one does;
    None when none or several do, or when the one is a facet column
    (`_FACET_DIMENSIONS`), whose members a cut would rank across units,
    methods or sources."""
    multiplying = _multiplying_dimensions(select=select, declared=_declared_dimensions(view))
    if len(multiplying) != 1:
        return None
    name, factor = next(iter(multiplying.items()))
    return None if name in _FACET_DIMENSIONS else (name, factor)


def compares_only(*, select: dict[str, Any], view: dict[str, Any], word: str) -> bool:
    """Whether the dimension a derived definition names `word` (`column_word`) is the one
    thing that tells the series of `select` apart by the view: its one multiplying dimension
    (`over_cap_dimension`), with no facet the select leaves unbound splitting a series
    beside it (`unsplit_facets`)."""
    multiplying = over_cap_dimension(select=select, view=view)
    declared = _declared_dimensions(view)
    split = any(
        name not in select and declared[name] > 1
        for name in (_FACET_DIMENSIONS & declared.keys()) - unsplit_facets(view)
    )
    return multiplying is not None and column_word(multiplying[0]) == word and not split


def _multiplying_dimensions(*, select: dict[str, Any], declared: dict[str, int]) -> dict[str, int]:
    """Each dimension whose values multiply the series past one by the view, with
    the factor it contributes: the distinct values of a listed array, or the
    `total_count` of a non-facet dimension `select` leaves unbound. An
    enrichment column of a member dimension the view lists (`enriched_member`)
    is determined by its member, as `count_series` finds over the rows, so
    left unbound it multiplies nothing. Fewest values first, then by name."""
    factors = {
        name: distinct_count(select[name]) if isinstance(select.get(name), list) else declared[name]
        for name in declared.keys() | select.keys()
        if isinstance(select.get(name), list)
        or (
            name not in select
            and name not in _FACET_DIMENSIONS
            and enriched_member(name) not in declared
        )
    }
    return dict(
        sorted(
            ((name, count) for name, count in factors.items() if count > 1),
            key=lambda factor: (factor[1], factor[0]),
        )
    )


@dataclass(frozen=True)
class TopMembers:
    """The `members` of one dimension that rank first by `ranking` at `period`, in
    rank order, out of the `holding` compared members that hold a value
    there. `by_own_value` is False for members a plan places by another value than the one
    they hold at `period`. `unvalued` are the compared members with no value at `period`, and
    `other_kinds` counts the members left uncompared as group totals, unallocated
    amounts or members of another level. `ranking` decides the members listed, the
    order the card draws them in and the words that state the cut."""

    members: list[str]
    period: str
    holding: int
    unvalued: list[str]
    other_kinds: int
    ranking: Ranking = Ranking.LARGEST
    by_own_value: bool = True

    @property
    def cut(self) -> Cut:
        """The cut as the card's title states it."""
        return Cut(
            drawn=len(self.members),
            ranking=self.ranking,
            holding=self.holding,
            period=self.period,
            by_own_value=self.by_own_value,
        )

    def stated(self) -> dict[str, Any]:
        """What the cut draws and leaves out, as counts. `ranking` is given for any but
        the largest, `ANOTHER_MEASURE` for members ranked by a value the card does not
        draw."""
        counts = {
            "drawn": len(self.members),
            "with_a_value": self.holding,
            "period": self.period,
            "other_kinds": self.other_kinds,
            "unvalued": len(self.unvalued),
        }
        if not self.by_own_value:
            return counts | {"ranking": ANOTHER_MEASURE}
        if self.ranking is Ranking.LARGEST:
            return counts
        return counts | {"ranking": self.ranking.words}


# The frame columns that are not coordinates of a series.
_NOT_COORDINATES = frozenset({TIME_PERIOD_COLUMN, VALUE_COLUMN, STATUS_COLUMN})


class MembersUnkinded(Exception):  # noqa: N818 -- named for the state, as `FrameUnread` is
    """Members `top_members` would rank that its `cells` hold no kind or type cell for."""

    def __init__(self, members: Sequence[str]) -> None:
        super().__init__(f"{len(members)} members hold no kind or type cell")
        self.members = tuple(members)


def top_members(
    *,
    rows: Sequence[Mapping[str, Any]],
    select: dict[str, Any],
    dimension: str,
    limit: int,
    cells: Mapping[str, str] | None = None,
    direction: Direction | None = None,
    ranked: RankedMembers | None = None,
) -> TopMembers | None:
    """The members of `dimension` among `rows` matching `select` that rank
    first by value at one period, at most `limit` of them, by the `Ranking` that the
    signs of the values compared and `direction`, the order the request names, give. With
    `ranked`, the plan's ranking of those members, they rank in its direction, and in the
    order of its own `members` where it states them: one it does not place comes after
    those it does, and a ranking that places none of them is not followed.

    The period is the one period the members compared hold a value at, a
    year, a span or any other label, when they hold only one between them.
    When they hold several it is the frame grammar's anchor (`latest_anchor`)
    of those members: the newest period at least `ANCHOR_SHARE` of them hold
    a value at. The members compared are those `select` names, or with `cells`, each
    member's kind or type cell, only the ones one ranking compares
    (`comparable_members`); an `untyped` member is of another kind. A member outside
    them does not move the period.
    Only a member holding a value at the period is ranked. Cells are compared
    as apis spells them in a view and a select (`coordinate_text`).

    Returns:
        None when there is nothing to rank honestly: no matching rows, rows
        that differ on any other coordinate, a
        member with two rows for one period, or no member to compare. A row
        with no member names nothing a select can list.

    Raises:
        RollingError: The compared members hold several periods and have no
            anchor: no period is held by enough of them, or their periods are
            spans or mix grains.
        MembersUnkinded: `cells` hold no cell for a member of the matching rows, which
            would otherwise count as another kind unseen.
    """
    matching = _matching_rows(rows=rows, select=select, dimension=dimension)
    if not matching or _differing(matching, dimension=dimension):
        return None
    by_member: dict[str, dict[str, Any]] = {}
    for row in matching:
        periods = by_member.setdefault(str(row[dimension]), {})
        if row["time_period"] in periods:
            return None
        periods[row["time_period"]] = row.get("value")
    compared = set(by_member)
    if cells is not None:
        if unkinded := [member for member in by_member if member not in cells]:
            raise MembersUnkinded(unkinded)
        compared &= comparable_members(
            {member: cells[member] for member in by_member}, dimension=dimension
        )
    if not compared:
        return None
    observed = {
        member: {period: float(value) for period, value in periods.items() if value is not None}
        for member, periods in by_member.items()
        if member in compared
    }
    held = set().union(*observed.values())
    period = held.pop() if len(held) == 1 else latest_anchor([observed]).period
    values = {member: periods[period] for member, periods in observed.items() if period in periods}
    first_to_last = () if ranked is None else ranked.members or ()
    places = {member: at for at, member in enumerate(first_to_last)}
    if ranked is not None and (ranked.members is None or not values.keys().isdisjoint(places)):
        direction = ranked.direction
    if all(value >= 0 for value in values.values()):
        ranking = Ranking.SMALLEST if direction == "ascending" else Ranking.LARGEST
    elif direction is None:
        by_size = sorted(values, key=lambda member: (-abs(values[member]), member))
        falls = any(values[member] < 0 for member in by_size[:limit])
        ranking = Ranking.LARGEST_OF_EITHER_SIGN if falls else Ranking.LARGEST
    else:
        ranking = Ranking.LOWEST if direction == "ascending" else Ranking.HIGHEST

    def rank(member: str) -> tuple[float, str]:
        value = values[member]
        if ranking is Ranking.LARGEST_OF_EITHER_SIGN:
            return -abs(value), member
        return (value if ranking.direction == "ascending" else -value), member

    by_value = sorted(values, key=rank)
    order = sorted(by_value, key=lambda member: places.get(member, len(places)))
    return TopMembers(
        members=order[:limit],
        period=period,
        holding=len(values),
        unvalued=[member for member in observed if member not in values],
        other_kinds=len(by_member) - len(compared),
        ranking=ranking,
        by_own_value=all(rank(first)[0] <= rank(then)[0] for first, then in pairwise(order)),
    )


def _matching_rows(
    *, rows: Sequence[Mapping[str, Any]], select: dict[str, Any], dimension: str
) -> list[dict[str, Any]]:
    """The `rows` that name a `dimension` member and match `select`, their
    cells spelled as a view and a select spell them (`coordinate_text`)."""
    listed = select.get(dimension)
    keyed: list[dict[str, Any]] = [
        {name: coordinate_text(cell) for name, cell in row.items()} for row in rows
    ]
    return [
        row
        for row in keyed
        if row.get(dimension) is not None
        and all(
            row.get(name) in value if isinstance(value, list) else row.get(name) == value
            for name, value in select.items()
            if name != dimension
        )
        and (not isinstance(listed, list) or row.get(dimension) in listed)
    ]


def _differing(matching: Sequence[Mapping[str, Any]], *, dimension: str) -> list[str]:
    """The coordinates other than `dimension` that the `matching` rows hold
    more than one value of, in name order."""
    coordinates = set().union(*matching) - _NOT_COORDINATES - {dimension}
    return sorted(name for name in coordinates if len({row.get(name) for row in matching}) > 1)


@dataclass(frozen=True)
class CodedColumn:
    """One frame column as codes: row `i` holds `cells[codes[i]]`, and rows
    that share a code hold equal cells."""

    codes: pa.Array
    cells: list[Any]


class FrameColumns:
    """A frame's table read one column at a time, for the checks `make_charts`
    runs over a stored frame without turning its rows into Python. Each
    column's distinct cells are read once, in the form `Frame.rows` gives
    them (`cells`) or spelled as a view and a select spell them
    (`coordinate_text`, `texts`). The `unit` column is decoded on
    construction, so a stored unit cell outside its forms raises
    `FrameError` here, as `Frame.rows` would."""

    def __init__(self, frame: Frame) -> None:
        self.columns = frame.columns
        self.table = frame.table
        self.num_rows = frame.num_rows
        self._cells: dict[str, CodedColumn] = {}
        self._texts: dict[str, CodedColumn] = {}
        self._periods: CodedColumn | None = None
        self._columns: dict[str, pa.Array] = {}
        if UNIT_COLUMN in self.columns:
            self.cells(UNIT_COLUMN)

    def column(self, name: str) -> pa.Array:
        """Column `name` as one array."""
        held = self._columns.get(name)
        if held is None:
            held = self._columns[name] = self.table.column(name).combine_chunks()
        return held

    def cells(self, name: str) -> CodedColumn:
        """Column `name`'s rows as codes into its distinct cells, as
        `Frame.rows` gives them. Floats are told apart by bit pattern."""
        held = self._cells.get(name)
        if held is None:
            column = self.column(name)
            codes = unit_codes(column)
            distinct = (
                unit_cells(column, codes)
                if name == UNIT_COLUMN
                else array_kernel("take", column, codes.first_rows).to_pylist()
            )
            held = self._cells[name] = CodedColumn(codes=codes.codes, cells=list(distinct))
        return held

    def texts(self, name: str) -> CodedColumn:
        """Column `name`'s rows as codes into its distinct `coordinate_text`
        spellings. Cells spelled alike share a code."""
        held = self._texts.get(name)
        if held is None:
            held = self._texts[name] = _recoded(self.cells(name), coordinate_text)
        return held

    def periods(self) -> CodedColumn:
        """The `time_period` column's rows as codes into their distinct texts
        (`str` of the cell)."""
        if self._periods is None:
            self._periods = _recoded(self.cells(TIME_PERIOD_COLUMN), str)
        return self._periods

    def matching(self, select: Mapping[str, Any], *, skip: Collection[str] = ()) -> pa.Array:
        """Whether each row's cells, spelled as `texts`, match every value
        `select` binds outside `skip`, either one of a listed array or the
        one value. A unit key binds the frame's cell it names
        (`bind_unit_key`). A name the frame has no column for holds None on
        every row."""
        mask = array_kernel("is_null", pa.nulls(self.num_rows))
        for name, asked in select.items():
            if name in skip:
                continue
            value = self._bound_unit(asked) if name == UNIT_COLUMN else asked
            if name in self.columns:
                mask = array_kernel(
                    "and", mask, self.where(name, lambda cell, value=value: _bound(cell, value))
                )
            elif not _bound(None, value):
                return array_kernel("is_valid", pa.nulls(self.num_rows))
        return mask

    def bound(self, select: Mapping[str, Any]) -> dict[str, Any]:
        """`select` with its `unit` value read as the frame's unit cell it
        binds (`bind_unit_key`), as `matching` matches it, for a reader that
        matches rows spelled as `texts` against the select itself."""
        if UNIT_COLUMN not in select:
            return dict(select)
        return {**select, UNIT_COLUMN: self._bound_unit(select[UNIT_COLUMN])}

    def _bound_unit(self, value: Any) -> Any:
        """A select's `unit` value, one key or a list, each key read as the
        frame's unit cell it binds (`bind_unit_key`)."""
        if UNIT_COLUMN not in self.columns:
            return value
        held = [cell for cell in self.texts(UNIT_COLUMN).cells if isinstance(cell, str)]
        if isinstance(value, list):
            return [bind_unit_key(key, held=held) if isinstance(key, str) else key for key in value]
        return bind_unit_key(value, held=held) if isinstance(value, str) else value

    def where(self, name: str, test: Callable[[Any], bool]) -> pa.Array:
        """`test` of each row's `texts` cell in column `name`, run once per
        distinct cell."""
        coded = self.texts(name)
        hits = pa.array([test(cell) for cell in coded.cells], pa.bool_())
        return array_kernel("take", hits, coded.codes)


def bind_unit_key(key: str, *, held: Collection[str]) -> str:
    """The key text of the frame's `unit` cell that a select's unit `key`
    binds among `held`, the frame's unit cells as `coordinate_text` spells
    them, as dfo-apis binds it (`materialise.unit_cells.bind_unit_key` in
    dfo-data-tools): a key `held` holds binds itself, and a key naming no
    deflation basis binds the one cell that differs from it only by its basis,
    as `USD/constant/2024` binds `USD/constant/2024/donor`. A key that binds
    no cell, or more than one, is returned as it is: it matches no row, and
    dfo-apis refuses it."""
    if key in held:
        return key
    cells = [cell for cell in held if _without_basis(cell) == key]
    return cells[0] if len(cells) == 1 else key


def _without_basis(cell: str) -> str | None:
    """A unit cell's key text with every deflation basis dropped, None for a
    cell that names none: a constant-price converted unit's last part, or
    each side's `deflation_basis` of a composed unit, whose key is its RFC
    8785 text."""
    if cell.startswith("{"):
        unit = json.loads(cell)
        sides = [unit.get("numerator"), unit.get("denominator")]
        if not isinstance(unit, dict) or not all(isinstance(side, (str, dict)) for side in sides):
            return None
        bare = [
            {name: part for name, part in side.items() if name != "deflation_basis"}
            if isinstance(side, dict)
            else side
            for side in sides
        ]
        if bare == sides:
            return None
        return canonicalize({**unit, "numerator": bare[0], "denominator": bare[1]}).decode()
    parts = cell.split("/")
    if len(parts) > 2 and parts[1] == "constant" and parts[-1] in DEFLATION_BASES:
        return "/".join(parts[:-1])
    return None


def _recoded(coded: CodedColumn, spell: Callable[[Any], Any]) -> CodedColumn:
    """`coded` with its cells as `spell` gives them, cells spelled alike
    merged into one code."""
    index: dict[Any, int] = {}
    remap = [index.setdefault(spell(cell), len(index)) for cell in coded.cells]
    return CodedColumn(
        codes=array_kernel("take", pa.array(remap, pa.int64()), coded.codes), cells=list(index)
    )


def _bound(cell: Any, value: Any) -> bool:
    """Whether `cell` matches a select's `value`, by being in it when it is a
    list and by equalling it otherwise."""
    return cell in value if isinstance(value, list) else cell == value


def _positions(mask: pa.Array) -> pa.Array:
    """The `int64` positions of the rows `mask` holds true."""
    return array_kernel("cast", array_kernel("indices_nonzero", mask), pa.int64())


def series_codes(frame: FrameColumns, names: Iterable[str], rows: pa.Array) -> pa.Array:
    """One dense code for each of `rows` (positions). Rows share a code
    exactly when every column in `names` spells them alike (`texts`)."""
    codes = array_kernel("subtract", rows, rows)
    for name in names:
        part = array_kernel("take", frame.texts(name).codes, rows)
        if not len(part):
            return part
        width = scalar_kernel("max", part).as_py() + 1
        key = array_kernel(
            "add", array_kernel("multiply", codes, pa.scalar(width, pa.int64())), part
        )
        # Re-encoding keeps every key below `rows * rows`, so no product overflows.
        encoded = array_kernel("dictionary_encode", key)
        assert isinstance(encoded, pa.DictionaryArray)
        codes = array_kernel("cast", encoded.indices, pa.int64())
    return codes


def _view_dimension_names(view: Mapping[str, Any]) -> list[str]:
    """The dimension names `view` lists, in its order, a bare name included."""
    names = []
    for dim in view.get("dimensions") or []:
        name = (
            dim if isinstance(dim, str) else dim.get("name") if isinstance(dim, Mapping) else None
        )
        if name:
            names.append(str(name))
    return names


def series_key(
    frame: FrameColumns,
    *,
    select: Mapping[str, Any],
    view: Mapping[str, Any],
    first: str | None = None,
    rows: pa.Array | None = None,
) -> list[str]:
    """The columns whose cells key a series `select` resolves to among the
    rows of `frame` (`rows`, the positions `select` matches unless given), as
    dfo-apis keys them (`resolve.resolve_selectors` in dfo-data-tools): the
    dimensions the view lists that the frame holds (`frame_view.dimension_columns`),
    an enrichment column included and a facet (`_FACET_DIMENSIONS`) only when
    `select` binds it. A column the view lists no dimension for, such as
    `reporting_organisation`, keys nothing. With the method unbound, apis keys
    a row an estimate continues with the series it continues, the same key
    once the method is left out.

    A column another key column determines over those rows, each value of the
    other pairing with one value of it, as a member's region pairs with the
    member, keys no further series and is left out (`_determined`). Of two
    that determine each other the first is kept, `first` (a cut's dimension)
    ahead of the view's order, so a cut keeps its own dimension. Every series
    count and every cut's ranking reads its key here."""
    if rows is None:
        rows = _positions(frame.matching(select))
    names = [
        name
        for name in _view_dimension_names(view)
        if name in frame.columns and (name not in _FACET_DIMENSIONS or name in select)
    ]
    if first in names:
        names = [first, *(name for name in names if name != first)]
    determined = _determined(_distinct_counts(frame, names, rows), frame, rows)
    return [name for name in names if name not in determined]


def count_series(
    frame: FrameColumns, *, select: Mapping[str, Any], view: Mapping[str, Any]
) -> SeriesCount:
    """The series `select` resolves to among the rows of `frame`, as dfo-apis
    resolves them: one for each distinct key (`series_key`) among
    every row matching the select's coordinates, with a value or not, in any
    period, a null cell a value of its own. `rows` is left uncounted."""
    rows = _positions(frame.matching(select))
    if not len(rows):
        return SeriesCount(series=0)
    names = series_key(frame, select=select, view=view, rows=rows)
    codes = series_codes(frame, names, rows)
    return SeriesCount(
        series=scalar_kernel("max", codes).as_py() + 1,
        dimensions=_distinct_counts(frame, names, rows),
    )


def _distinct_counts(frame: FrameColumns, names: list[str], rows: pa.Array) -> dict[str, int]:
    """How many values each column among `names` holds over `rows`."""
    return {
        name: scalar_kernel(
            "count_distinct", array_kernel("take", frame.texts(name).codes, rows)
        ).as_py()
        for name in names
    }


def _determined(counts: Mapping[str, int], frame: FrameColumns, rows: pa.Array) -> frozenset[str]:
    """The columns of `counts` holding more than one value over `rows` that
    another column determines: one whose every value pairs with one value of
    it, as a member's enrichment cell or region pairs with the member. Of two
    that determine each other, the first is kept."""
    order = {name: position for position, name in enumerate(counts)}
    plural = [name for name, count in counts.items() if count > 1]
    determined = set()
    for name in plural:
        for other in plural:
            if other == name or counts[other] < counts[name]:
                continue
            if counts[other] == counts[name] and order[other] > order[name]:
                continue
            pair = series_codes(frame, [other, name], rows)
            if scalar_kernel("max", pair).as_py() + 1 == counts[other]:
                determined.add(name)
                break
    return frozenset(determined)


def frame_covers_every_row(select: Mapping[str, Any], frame: FrameColumns) -> bool:
    """Whether every row of `frame` holds a value on each dimension `select`
    binds, so that a select listing every value of those dimensions names
    every row. A dimension the frame has no column for holds none."""
    if frame.num_rows == 0:
        return True
    return all(name in frame.columns and None not in frame.cells(name).cells for name in select)


def frame_latest_shared_period(
    frame: FrameColumns,
    *,
    select: dict[str, Any],
    columns: Collection[str],
    within: Within | None = None,
) -> str | None:
    """The latest period at which every series of `frame` matching `select`
    holds a value, the period apis draws a bar chart or a stat card at when its
    intent names no window; None when no rows match or the series share no
    period. With `within`, the first and last period of a stated window (an end
    None for none), only a period inside it counts, each placed in the window at
    the window's grain (`period_inside`), so a series with no value inside it
    leaves none shared. A series is the rows sharing every coordinate among
    `columns`, and cells are compared as apis spells them in a select
    (`coordinate_text`). dfo-apis refuses a frame holding a span beside another
    period, or points of two grains (`assembler/frame_view._period_grain_and_span`),
    so no frame placed here mixes grains, and on one grain text order is period
    order."""
    valued = array_kernel("is_valid", frame.column(VALUE_COLUMN))
    rows = _positions(array_kernel("and", valued, frame.matching(select)))
    if not len(rows):
        return None
    coordinates = [name for name in columns if name not in _NOT_COORDINATES]
    periods = frame.periods()
    held = pa.table(
        {
            "series": series_codes(frame, coordinates, rows),
            "period": array_kernel("take", periods.codes, rows),
        }
    )
    count = scalar_kernel("max", held["series"].combine_chunks()).as_py() + 1
    pairs = held.group_by(["series", "period"], use_threads=False).aggregate([])
    holding = pairs.group_by("period", use_threads=False).aggregate([("series", "count")])
    shared = holding.filter(array_kernel("equal", holding["series_count"].combine_chunks(), count))[
        "period"
    ].to_pylist()
    inside = [
        label
        for label in (str(periods.cells[code]) for code in shared)
        if period_inside(label, within)
    ]
    return max(inside, default=None)


def frame_ranking_rows(
    frame: FrameColumns, *, select: dict[str, Any], dimension: str, columns: Collection[str]
) -> list[dict[str, Any]]:
    """The rows of `frame`, read with only `columns`, that `top_members`
    ranks for `select` and `dimension`, each holding `dimension`, the period,
    the value and the columns `select` binds, its cells spelled as
    `top_members` compares them. The rows are those that name a member and
    match `select`, or none when they differ on any other coordinate."""
    if dimension not in columns:
        return []
    listed = select.get(dimension)
    mask = array_kernel(
        "and",
        frame.where(dimension, lambda cell: cell is not None),
        frame.matching(select, skip={dimension}),
    )
    if isinstance(listed, list):
        mask = array_kernel("and", mask, frame.where(dimension, lambda cell: cell in listed))
    rows = _positions(mask)
    if not len(rows):
        return []
    for name in columns:
        if name in _NOT_COORDINATES or name == dimension:
            continue
        codes = array_kernel("take", frame.texts(name).codes, rows)
        if scalar_kernel("min", codes).as_py() != scalar_kernel("max", codes).as_py():
            return []
    names = list(
        dict.fromkeys(
            [
                dimension,
                *(name for name in select if name in columns),
                TIME_PERIOD_COLUMN,
                VALUE_COLUMN,
            ]
        )
    )
    read = [frame.cells(name) if name in _NOT_COORDINATES else frame.texts(name) for name in names]
    cells = [
        [coded.cells[code] for code in array_kernel("take", coded.codes, rows).to_pylist()]
        for coded in read
    ]
    return [dict(zip(names, row, strict=True)) for row in zip(*cells, strict=True)]


def member_cells(frame: FrameColumns, dimension: str) -> dict[str, str]:
    """Each `dimension` member's kind or type cell among the rows of `frame`,
    as a mapping filled row by row holds them: the cell of the last row
    holding either, the kind where that row holds both, keyed in the order
    the members first hold one. Empty when the rows carry neither column. A
    party's class and whole cells take no part in a ranking."""
    held = [
        frame.column(column)
        for column in (kind_column(dimension), type_column(dimension))
        if column in frame.columns
    ]
    if dimension not in frame.columns or not held:
        return {}
    members = frame.column(dimension)
    cells = array_kernel("coalesce", *held)
    rows = _positions(
        array_kernel("and", array_kernel("is_valid", members), array_kernel("is_valid", cells))
    )
    spans = (
        pa.table({"member": array_kernel("take", members, rows), "row": rows})
        .group_by("member", use_threads=False)
        .aggregate([("row", "min"), ("row", "max")])
        .sort_by("row_min")
    )
    return {
        str(member): str(cell)
        for member, cell in zip(
            spans["member"].to_pylist(),
            array_kernel("take", cells, spans["row_max"].combine_chunks()).to_pylist(),
            strict=True,
        )
    }


def comparable_members(cells: Mapping[str, str], *, dimension: str) -> frozenset[str]:
    """The members of `dimension` that one ranking compares, from each member's
    served kind or type cell (`dfo_analysis_engine.vocabulary.place_type`): on a flow party role, the
    members of kind `party`, official and private alike, so a group total such
    as the G7, a whole-population total and an unallocated residual are left out; on a
    place role, the members at the level in `PLACE_LEVELS` most of them sit
    at, so a World Bank aggregate or a region among countries is left out."""
    if dimension in PARTY_ROLES:
        return frozenset(member for member, kind in cells.items() if kind == "party")
    levels = {member: levels_of(cell) & PLACE_LEVELS for member, cell in cells.items()}
    counts = Counter(level for member_levels in levels.values() for level in member_levels)
    if not counts:
        return frozenset()
    level = max(sorted(counts), key=counts.__getitem__)
    return frozenset(member for member, member_levels in levels.items() if level in member_levels)


def _select_invalid(message: str, *, fix: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The harness refusal for a select the platform would refuse for its
    shape. A select written another way draws, so its retry mode is
    `correct_and_retry`."""
    return harness_refusal(code=HarnessCode.SELECT_INVALID, message=message, fix=fix)


def _stat_card_binding_reason(
    *, select: dict[str, Any], view: dict[str, Any], array_dims: list[str]
) -> str | None:
    """Why a `stat_card` select resolves to more than one series: an array
    value, or a non-facet plural dimension left unpinned. `None` when it
    names one."""
    if array_dims:
        return f"stat_card select carries array values for {array_dims}"
    unpinned = sorted(_plural_dimension_names(view) - set(select))
    if unpinned:
        return f"stat_card select leaves plural dimension(s) {unpinned} unpinned"
    return None


def _declared_dimensions(view: dict[str, Any]) -> dict[str, int]:
    """Each dimension the view lists, with how many members it counts
    (`dimension_count`). A bare dimension name (scripted fixtures)
    counts as 1, so a view missing the figure never refuses."""
    declared: dict[str, int] = {}
    for dim in view.get("dimensions") or []:
        if isinstance(dim, str) and dim:
            declared[dim] = 1
        elif isinstance(dim, dict) and dim.get("name"):
            declared[str(dim["name"])] = dimension_count(dim)
    return declared
