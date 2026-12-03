"""The select checks `make_charts` (`harness.orchestrator_tools`) runs before
a write: the binding shapes the platform certainly refuses, and the ranking
of one dimension's members that cuts a select over the series cap.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
from analysis_mcp.coordinates import coordinate_text
from dfo_analysis_engine.place_type import (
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
    scalar_kernel,
    unit_cells,
    unit_codes,
)
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    parse_time_period,
)
from dfo_frame_grammar.rolling import latest_anchor

from harness.tool_contracts import HarnessCode, harness_refusal

# The apis service's `MAX_SERIES_PER_COMPONENT`: the assembler refuses a component
# whose selection's estimated series count (`_series_estimate`) exceeds this.
MAX_SERIES_PER_COMPONENT = 24
# The most rows the apis service's assembler draws in one table (`MAX_TABLE_ROWS` in
# dfo-data-tools' `assembler/limits.py`): series times periods.
MAX_TABLE_ROWS = 2_000
# The most distinct values a `line_chart` select's one array may list (the
# catalogue schema's `maxItems`). The platform refuses a list of more, and a
# select resolving to more than this many series, as `resource_exhausted`
# (limit `MAX_LINE_CHART_SERIES`).
LINE_CHART_MAX_VALUES = 8
# Charts one make_charts call may draw.
MAX_CHARTS_PER_CALL = 8
# The apis service's `facet_dimension_names` (dfo-data-tools' `assembler/frame_view.py`):
# the facet columns a select may leave unbound. The platform refuses one only
# when it splits a series, and its estimate counts an unbound facet as 1.
_FACET_DIMENSIONS = frozenset({UNIT_COLUMN, *FACET_IDENTITY_COLUMNS})


def dimension_count(dim: Mapping[str, Any]) -> int:
    """How many members a view's dimension entry counts: its `total_count`, else
    the values it lists, else 1, so an entry missing both never refuses."""
    count = dim.get("total_count")
    if isinstance(count, int):
        return count
    values = dim.get("values")
    return len(values) if isinstance(values, list) and values else 1


def _plural_dimension_names(view: dict[str, Any]) -> set[str]:
    """The view's non-facet dimension names marked `plural: true` -- the ones
    a `stat_card` select must pin to a single value or the platform resolves
    more than one series. A facet column (`_FACET_DIMENSIONS`) is exempt: the
    platform refuses an unbound facet only when it splits a series, and a
    plural `unit` such as `{USDollar, null}` often names one series with a
    unit on some rows. A dimension entry that is not a `{name, plural,
    values}` mapping (older scripted fixtures list bare dimension names)
    carries no plurality signal, so it is skipped rather than guessed at. An
    enrichment column (`_party_class`, `_type` and the like) describes a member
    and splits no series, so it is exempt too, as `frame_rows.drawn_period`
    reads without it."""
    return {
        str(dim["name"])
        for dim in view.get("dimensions") or []
        if isinstance(dim, dict)
        and dim.get("plural")
        and dim.get("name")
        and dim["name"] not in _FACET_DIMENSIONS
        and enrichment_role(str(dim["name"]), roles=TYPED_ROLES) is None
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


def periods_covered(view: Mapping[str, Any]) -> int | None:
    """The periods a table of a frame with `view` draws rows at: every period
    from the first to the last the frame covers, gaps included, as apis
    binds a table's window. A day counts as up to 31 a month, so the count
    errs high, never low. A span frame (`2020/2024`) has one period, and so
    does a view stating no coverage. `None` for a coverage it cannot count:
    a bound no `time_period` spells (`dfo_frame_grammar.parse_time_period`),
    such as `2020-Q1`, a span beside a point, or two points of different
    grains."""
    coverage = view.get("coverage") or []
    if len(coverage) != 2:
        return 1
    try:
        first, last = (parse_time_period(str(bound)) for bound in coverage)
    except FrameError:
        return None
    spans = [period.start != period.end for period in (first, last)]
    if all(spans):
        return 1
    if any(spans) or len(first.start) != len(last.start):
        return None
    return _periods_between(first.start, last.start)


def _periods_between(first: str, last: str) -> int:
    """The periods from `first` to `last`, two points of one grain, both counted."""
    start, end = ([int(part) for part in bound.split("-")] for bound in (first, last))
    years = end[0] - start[0]
    if len(start) == 1:
        return years + 1
    months = years * 12 + end[1] - start[1]
    if len(start) == 2:
        return months + 1
    return months * 31 + end[-1] - start[-1] + 1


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


def chart_draws(*, type_: str, view: Mapping[str, Any]) -> int:
    """The most members of one dimension a `type_` chart of a frame with
    `view` draws: `LINE_CHART_MAX_VALUES` lines, `MAX_SERIES_PER_COMPONENT`
    bars or table series, and for a table no more than fit `MAX_TABLE_ROWS`
    over the periods it covers (`periods_covered`). A table over periods it
    cannot count draws `MAX_SERIES_PER_COMPONENT`, and the platform judges its
    rows."""
    if type_ == "line_chart":
        return LINE_CHART_MAX_VALUES
    if type_ == "table" and (periods := periods_covered(view)) is not None:
        return max(1, min(MAX_SERIES_PER_COMPONENT, MAX_TABLE_ROWS // periods))
    return MAX_SERIES_PER_COMPONENT


def select_binding_ok(
    *,
    type_: str,
    select: dict[str, Any],
    view: dict[str, Any],
) -> dict[str, Any] | None:
    """The binding shapes the platform certainly refuses for their shape
    (measured live against a 7-series frame, and against the catalogue
    grammar): a select binding a dimension the view does not declare; a
    `stat_card` select that leaves a non-facet plural dimension unpinned; and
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
    `fix.dimensions`. A select over the series a chart draws is the
    platform's to judge (`over_series_limit`)."""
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


def over_series_limit(*, type_: str, select: dict[str, Any], view: dict[str, Any]) -> bool:
    """Whether dfo-apis certainly refuses a `type_` select for the series it
    lists or is estimated at, which `make_charts` cuts before a write: a
    `line_chart` array of more than `LINE_CHART_MAX_VALUES` distinct values
    (refused `resource_exhausted`, limit `MAX_LINE_CHART_SERIES`), or a
    `_series_estimate` past `MAX_SERIES_PER_COMPONENT` (`_check_series_estimate`
    in dfo-data-tools' `assembler/resolve.py`)."""
    lists = [distinct_count(value) for value in select.values() if isinstance(value, list)]
    if type_ == "line_chart" and any(length > LINE_CHART_MAX_VALUES for length in lists):
        return True
    declared = _declared_dimensions(view)
    return _series_estimate(select=select, declared=declared) > MAX_SERIES_PER_COMPONENT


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


def pick_is_unfollowed(*, rolling: bool, latest_periods: bool = False) -> bool:
    """Whether a list of the largest members of a dimension, picked from today's data,
    would not follow the chart: its period moves with the data (`rolling`, a card on a
    rolling frame, or `latest_periods`, a chart that states periods back from the latest).
    Such a chart is not cut to a pick, and an over-cap one is refused instead; both the
    Studio card path and `/mcp`'s `chart` ask this."""
    return rolling or latest_periods


def cut_dimension_of(
    *, select: dict[str, Any], view: dict[str, Any], compare: str | None = None
) -> tuple[str, int] | None:
    """The one dimension a cut of `select` lists the largest members of, with how many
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


def over_draws(
    *,
    type_: str,
    select: dict[str, Any],
    view: dict[str, Any],
    dimension: tuple[str, int] | None,
) -> bool:
    """Whether a `type_` chart of `select` is over what it draws: dfo-apis certainly
    refuses its series (`over_series_limit`), or its cut `dimension` counts more
    members than it draws (`chart_draws`)."""
    return over_series_limit(type_=type_, select=select, view=view) or (
        dimension is not None and dimension[1] > chart_draws(type_=type_, view=view)
    )


def over_cap_dimension(*, select: dict[str, Any], view: dict[str, Any]) -> tuple[str, int] | None:
    """The one dimension whose values multiply `_series_estimate` past one,
    unbound or listed, with the factor it contributes, when exactly one does;
    None when none or several do, or when the one is a facet column
    (`_FACET_DIMENSIONS`), whose members a cut would rank across units,
    methods or sources."""
    multiplying = _multiplying_dimensions(select=select, declared=_declared_dimensions(view))
    if len(multiplying) != 1:
        return None
    name, factor = next(iter(multiplying.items()))
    return None if name in _FACET_DIMENSIONS else (name, factor)


def _multiplying_dimensions(*, select: dict[str, Any], declared: dict[str, int]) -> dict[str, int]:
    """Each dimension whose values multiply `_series_estimate` past one, with
    the factor it contributes: the distinct values of a listed array, or the
    `total_count` of a non-facet dimension `select` leaves unbound. Fewest
    values first, then by name."""
    factors = {
        name: distinct_count(select[name]) if isinstance(select.get(name), list) else declared[name]
        for name in declared.keys() | select.keys()
        if isinstance(select.get(name), list)
        or (name not in select and name not in _FACET_DIMENSIONS)
    }
    return dict(
        sorted(
            ((name, count) for name, count in factors.items() if count > 1),
            key=lambda factor: (factor[1], factor[0]),
        )
    )


@dataclass(frozen=True)
class TopMembers:
    """The `members` of one dimension with the largest values at `period`,
    highest first, out of the `holding` compared members that hold a value
    there. `unvalued` are the compared members with no value at `period`, and
    `other_kinds` counts the members left uncompared as group totals, unallocated
    amounts or members of another level."""

    members: list[str]
    period: str
    holding: int
    unvalued: list[str]
    other_kinds: int


# The frame columns that are not coordinates of a series.
_NOT_COORDINATES = frozenset({TIME_PERIOD_COLUMN, VALUE_COLUMN, STATUS_COLUMN})


def top_members(
    *,
    rows: Sequence[Mapping[str, Any]],
    select: dict[str, Any],
    dimension: str,
    limit: int,
    cells: Mapping[str, str] | None = None,
) -> TopMembers | None:
    """The members of `dimension` among `rows` matching `select` with the
    largest values at one period, at most `limit` of them.

    The period is the one period the members compared hold a value at, a
    year, a span or any other label, when they hold only one between them.
    When they hold several it is the frame grammar's anchor (`latest_anchor`)
    of those members: the newest period at least `ANCHOR_SHARE` of them hold
    a value at. The members compared are those `select` names, or with `cells`, each
    member's kind or type cell, only the ones one ranking compares
    (`comparable_members`). A member outside them does not move the period.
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
        compared &= comparable_members(
            {member: cells[member] for member in by_member if member in cells},
            dimension=dimension,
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
    ranked = sorted(values, key=lambda member: (-values[member], member))
    return TopMembers(
        members=ranked[:limit],
        period=period,
        holding=len(values),
        unvalued=[member for member in observed if member not in values],
        other_kinds=len(by_member) - len(compared),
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
        one value. A name the frame has no column for holds None on every row."""
        mask = array_kernel("is_null", pa.nulls(self.num_rows))
        for name, value in select.items():
            if name in skip:
                continue
            if name in self.columns:
                mask = array_kernel(
                    "and", mask, self.where(name, lambda cell, value=value: _bound(cell, value))
                )
            elif not _bound(None, value):
                return array_kernel("is_valid", pa.nulls(self.num_rows))
        return mask

    def where(self, name: str, test: Callable[[Any], bool]) -> pa.Array:
        """`test` of each row's `texts` cell in column `name`, run once per
        distinct cell."""
        coded = self.texts(name)
        hits = pa.array([test(cell) for cell in coded.cells], pa.bool_())
        return array_kernel("take", hits, coded.codes)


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
    (`coordinate_text`)."""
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
    # The latest label as apis orders labels, which one grain orders as its periods.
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
    served kind or type cell (`dfo_analysis_engine.place_type`): on a flow party role, the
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
    (`dimension_count`). A bare dimension name (older scripted fixtures)
    counts as 1, so a view missing the figure never refuses."""
    declared: dict[str, int] = {}
    for dim in view.get("dimensions") or []:
        if isinstance(dim, str) and dim:
            declared[dim] = 1
        elif isinstance(dim, dict) and dim.get("name"):
            declared[str(dim["name"])] = dimension_count(dim)
    return declared


def _series_estimate(*, select: dict[str, Any], declared: dict[str, int]) -> int:
    """The apis service's own upper bound on the series `select` resolves to
    (`_check_series_estimate` in dfo-data-tools' `assembler/resolve.py`):
    the product, over every declared dimension, of the bound array's
    distinct values, 1 for a single bound value or an unbound facet column, and
    `max(total_count, 1)` for any other dimension `select` leaves unbound.
    `select_binding_ok` has already refused a select binding an undeclared
    dimension, so the dimensions `select` binds count only when the view
    declares none."""
    estimate = 1
    for name in declared.keys() | select.keys():
        if name in select:
            estimate *= distinct_count(select[name]) if isinstance(select[name], list) else 1
        elif name not in _FACET_DIMENSIONS:
            estimate *= max(declared[name], 1)
    return estimate
