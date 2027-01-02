"""The per-series statistics of a canonical frame, computed from its rows.

`frame_series_statistics_table` gives one row per series of a frame in
`data_mcp.frames.series_statistics.SERIES_STATISTICS_ARROW_SCHEMA`: the table a
`series-statistics/1` file holds, computed by dfo-apis' producer rule
(`dfo_data_tools.materialise.frames.statistics.compute_series_statistics_table`).

A series is the frame's rows that share every column except `time_period`, `value`
and `status`: the StatVar, each role column, the unit, `measurementMethod` and
`provenance`. Series come in the order of their first row. Within a series, first and
latest are by period, with frame order breaking ties; minimum and maximum take the
earliest period among equal values, then frame order; a null value is skipped by each.
`entities` lists each role column's cell in column order, and `facet` is the canonical
JSON of the unit (`dfo_frame_grammar.unit_cell_to_json`), method and provenance, each
present only when set. A series of one observation states no change.

Role columns are the frame's columns outside the fixed ones. A frame registered with
the places' types (`data_mcp.get_data.version_path.with_place_types`) carries an
enrichment column per role (`dfo_analysis_engine.vocabulary.place_type.enrichment_role`),
which is a fact of the place and names no series, so it is left out.
"""

from __future__ import annotations

import decimal
import json
import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_analysis_engine.vocabulary.place_type import enrichment_role
from dfo_frame_grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    Frame,
    UnitCell,
    array_kernel,
    unit_cell_to_json,
    unit_cells,
    unit_codes,
)

from data_mcp.frames.series_statistics import SERIES_STATISTICS_ARROW_SCHEMA

__all__ = ["frame_series_statistics_table"]

_METHOD_COLUMN = "measurementMethod"
_PROVENANCE_COLUMN = "provenance"

# The columns no role fills.
_FIXED_COLUMNS = frozenset(
    {
        STAT_VAR_COLUMN,
        TIME_PERIOD_COLUMN,
        VALUE_COLUMN,
        UNIT_COLUMN,
        STATUS_COLUMN,
        _METHOD_COLUMN,
        _PROVENANCE_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    }
)

# A null cell keys as this string, which no cell holds.
_NULL_KEY = "\x00"

# The largest combined series key before it is coded densely again.
_SERIES_KEY_LIMIT = 2**62

# Decimal digits for the absolute change, which keeps realistic subtractions exact.
_CHANGE_PRECISION = 60

type _Aggregate = tuple[str, Literal["first", "last", "count", "min"]]


def frame_series_statistics_table(frame: Frame) -> pa.Table:
    """One `SERIES_STATISTICS_ARROW_SCHEMA` row per series of `frame`, in the order of
    each series' first row, as the module docstring says. A frame with no rows gives
    an empty table."""
    table = frame.table
    if table.num_rows == 0:
        return SERIES_STATISTICS_ARROW_SCHEMA.empty_table()
    open_columns = [name for name in frame.columns if name not in _FIXED_COLUMNS]
    roles = tuple(
        name for name in open_columns if enrichment_role(name, roles=open_columns) is None
    )

    unit_column = table.column(UNIT_COLUMN)
    codes = unit_codes(unit_column)
    units = unit_cells(unit_column, codes)
    series = _series_ids(
        [
            _key_codes(table.column(STAT_VAR_COLUMN)),
            *(_key_codes(table.column(role)) for role in roles),
            _key_codes(codes.codes),
            _key_codes(table.column(_METHOD_COLUMN)),
            _key_codes(table.column(_PROVENANCE_COLUMN)),
        ]
    )
    period_ranks, periods = _period_ranks(_contiguous(table.column(TIME_PERIOD_COLUMN)))
    keys = pa.table(
        {"series": series, "period": period_ranks, "value": _contiguous(table.column(VALUE_COLUMN))}
    )
    first_latest = _series_aggregates(
        keys,
        (("period", "ascending"),),
        (
            ("value", "first"),
            ("period", "first"),
            ("value", "last"),
            ("period", "last"),
            ("value", "count"),
            ("row", "min"),
        ),
    )
    firsts: tuple[_Aggregate, ...] = (("value", "first"), ("period", "first"))
    minimum = _series_aggregates(keys, (("value", "ascending"), ("period", "ascending")), firsts)
    maximum = _series_aggregates(keys, (("value", "descending"), ("period", "ascending")), firsts)

    in_frame_order = array_kernel("sort_indices", first_latest.column("row_min"))
    first_latest = first_latest.take(in_frame_order)
    minimum = minimum.take(in_frame_order)
    maximum = maximum.take(in_frame_order)
    heads = first_latest.column("row_min")

    def head_cells(name: str) -> pa.Array:
        return _contiguous(pc.take(table.column(name), heads))

    def values(aggregated: pa.Table, column: str) -> pa.Array:
        # Adding 0.0 folds -0.0 to 0.0.
        return array_kernel("add", _contiguous(aggregated.column(column)), 0.0)

    def period_cells(aggregated: pa.Table, column: str) -> pa.Array:
        return pc.cast(pc.take(periods, _contiguous(aggregated.column(column))), pa.string())

    facets: dict[tuple[int, str | None, str | None], str] = {}
    facet_column: list[str] = []
    for key in zip(
        cast("list[int]", pc.take(codes.codes, heads).to_pylist()),
        cast("list[str | None]", head_cells(_METHOD_COLUMN).to_pylist()),
        cast("list[str | None]", head_cells(_PROVENANCE_COLUMN).to_pylist()),
        strict=True,
    ):
        if (text := facets.get(key)) is None:
            text = facets[key] = _facet_text(unit=units[key[0]], method=key[1], provenance=key[2])
        facet_column.append(text)

    first_values = values(first_latest, "value_first")
    latest_values = values(first_latest, "value_last")
    observations = _contiguous(first_latest.column("value_count"))
    change_absolute, change_percent = _changes(
        cast("list[float]", first_values.to_pylist()),
        cast("list[float]", latest_values.to_pylist()),
        cast("list[int]", observations.to_pylist()),
    )
    return pa.Table.from_arrays(
        [
            pc.cast(head_cells(STAT_VAR_COLUMN), pa.string()),
            _entities(
                [pc.cast(head_cells(role), pa.string()) for role in roles],
                roles=roles,
                count=first_latest.num_rows,
            ),
            pa.array(facet_column, pa.string()),
            pc.cast(observations, pa.int64()),
            first_values,
            latest_values,
            values(minimum, "value_first"),
            values(maximum, "value_first"),
            period_cells(first_latest, "period_first"),
            period_cells(first_latest, "period_last"),
            period_cells(minimum, "period_first"),
            period_cells(maximum, "period_first"),
            pa.array(change_absolute, pa.float64()),
            pa.array(change_percent, pa.float64()),
        ],
        schema=SERIES_STATISTICS_ARROW_SCHEMA,
    )


def _contiguous(array: pa.Array | pa.ChunkedArray) -> pa.Array:
    if isinstance(array, pa.ChunkedArray):
        return pa.concat_arrays(array.chunks) if array.num_chunks else pa.array([], array.type)
    return array


def _dense_codes(array: pa.Array) -> tuple[pa.Array, int]:
    """`int64` codes of `array`'s values, numbered from 0, and how many there are."""
    encoded = array_kernel("dictionary_encode", array)
    assert isinstance(encoded, pa.DictionaryArray)
    return pc.cast(encoded.indices, pa.int64()), len(encoded.dictionary)


def _key_codes(array: pa.Array | pa.ChunkedArray) -> tuple[pa.Array, int]:
    """Dense codes of one key column and how many there are: two cells share a code
    exactly when their string casts are equal, a null cell counting as `_NULL_KEY`."""
    if array.type != pa.string():
        array = pc.cast(array, pa.string())
    encoded = array_kernel("dictionary_encode", _contiguous(array), null_encoding="encode")
    assert isinstance(encoded, pa.DictionaryArray)
    filled = pc.fill_null(encoded.dictionary, pa.scalar(_NULL_KEY, pa.string()))
    remap, count = _dense_codes(filled)
    return pc.take(remap, encoded.indices), count


def _series_ids(keys: Sequence[tuple[pa.Array, int]]) -> pa.Array:
    """Each row's series as a dense number, from its key columns' codes, re-coded
    densely whenever the combined key would pass `_SERIES_KEY_LIMIT`."""
    combined, size = keys[0]
    for codes, count in keys[1:]:
        if size * count > _SERIES_KEY_LIMIT:
            combined, size = _dense_codes(combined)
        combined = array_kernel(
            "add", array_kernel("multiply", combined, pa.scalar(count, pa.int64())), codes
        )
        size *= count
    return _dense_codes(combined)[0]


def _period_ranks(time_period: pa.Array) -> tuple[pa.Array, pa.Array]:
    """Each row's period as its rank among the frame's distinct periods in ascending
    order, and the distinct periods in that order."""
    encoded = array_kernel("dictionary_encode", time_period)
    assert isinstance(encoded, pa.DictionaryArray)
    periods = encoded.dictionary
    ranks = array_kernel(
        "subtract",
        pc.cast(array_kernel("rank", periods, sort_keys="ascending"), pa.int64()),
        pa.scalar(1, pa.int64()),
    )
    return pc.take(ranks, encoded.indices), pc.take(periods, array_kernel("sort_indices", periods))


def _series_aggregates(
    keys: pa.Table,
    sort_keys: Sequence[tuple[str, Literal["ascending", "descending"]]],
    aggregates: Sequence[_Aggregate],
) -> pa.Table:
    """`aggregates` over each series of `keys`, its rows ordered by `sort_keys` and then
    frame order, sorted by series. An aggregate may read `row`, each row's position."""
    rows = array_kernel("sort_indices", keys, sort_keys=[("series", "ascending"), *sort_keys])
    return (
        keys.take(rows)
        .append_column("row", rows)
        .group_by("series", use_threads=False)
        .aggregate(list(aggregates))
        .sort_by("series")
    )


def _entities(refs: Sequence[pa.Array], *, roles: Sequence[str], count: int) -> pa.Array:
    """The `entities` column: each series' `{role, ref}` items in `roles` order, `refs`
    holding each role's ref per series."""
    width = len(roles)
    entity_type = SERIES_STATISTICS_ARROW_SCHEMA.field("entities").type
    item_type = entity_type.value_type
    items = pa.StructArray.from_arrays(
        [
            pa.array(list(roles) * count, pa.string()),
            pc.take(
                pa.concat_arrays([*refs, pa.array([], pa.string())]),
                pa.array([r * count + i for i in range(count) for r in range(width)], pa.int64()),
            ),
        ],
        fields=list(item_type),
    )
    return pa.ListArray.from_arrays(
        pa.array([i * width for i in range(count + 1)], pa.int32()), items, type=entity_type
    )


def _facet_text(*, unit: UnitCell | None, method: str | None, provenance: str | None) -> str:
    facet: dict[str, object] = {}
    if (unit_json := unit_cell_to_json(unit)) is not None:
        facet["unit"] = unit_json
    if method is not None:
        facet["measurementMethod"] = method
    if provenance is not None:
        facet["provenance"] = provenance
    return json.dumps(facet, sort_keys=True, separators=(",", ":"))


def _changes(
    first_values: list[float], latest_values: list[float], observations: list[int]
) -> tuple[list[float | None], list[float | None]]:
    """Each series' absolute and percentage change from first to latest value, both
    `None` for a series of one observation."""
    absolute_changes: list[float | None] = []
    percent_changes: list[float | None] = []
    for first, latest, count in zip(first_values, latest_values, observations, strict=True):
        absolute, percent = (None, None) if count == 1 else _change(first, latest)
        absolute_changes.append(absolute)
        percent_changes.append(percent)
    return absolute_changes, percent_changes


def _change(first: float, latest: float) -> tuple[float | None, float | None]:
    """The absolute change, subtracted as decimals so binary-float error does not show,
    and the percentage change, `None` on a baseline at or below zero. Both are `None`
    when the absolute change overflows."""
    with decimal.localcontext() as context:
        context.prec = _CHANGE_PRECISION
        absolute = float(Decimal(str(latest)) - Decimal(str(first))) + 0.0
    if not math.isfinite(absolute):
        return None, None
    percent = None if first <= 0 else absolute / abs(first) * 100
    return absolute, percent if percent is not None and math.isfinite(percent) else None
