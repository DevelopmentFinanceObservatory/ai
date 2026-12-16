"""The `series-statistics/1` table: one row per series of a frame, with its first,
latest, minimum and maximum points and its change.

`SERIES_STATISTICS_ARROW_SCHEMA` is the producer's own schema
(`materialise.statistics.SERIES_STATISTICS_SCHEMA` in apis' `dfo-data-tools`).
`data_mcp.frames.frame_statistics.frame_series_statistics_table` computes a
registered frame's statistics in it, and `series_statistics_table` builds it from
models. `series_index` and `continued_series` group a table's rows into series as
apis' producer folds them, a row of a method continuing another counting under the
series it continues (`continuing_method`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import pyarrow as pa
from dfo_frame_grammar.columnar import array_kernel, scalar_kernel
from pydantic import BaseModel, TypeAdapter

from data_mcp.get_data.manifest import (
    Manifest,
    SeriesStatisticsModel,
)

__all__ = [
    "SERIES_STATISTICS_ARROW_SCHEMA",
    "ContinuedSeries",
    "continued_series",
    "continuing_method",
    "series_index",
    "series_statistics_table",
]

_ENTITY_TYPE = pa.struct(
    [pa.field("role", pa.string(), nullable=False), pa.field("ref", pa.string(), nullable=False)]
)

# The columns, types and nullability `series-statistics/1` carries, as apis'
# producer writes them. Nullable exactly where `SeriesStatisticsModel` accepts
# `None`: a series with one observation has no change.
SERIES_STATISTICS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("stat_var", pa.string(), nullable=False),
        pa.field(
            "entities", pa.list_(pa.field("item", _ENTITY_TYPE, nullable=False)), nullable=False
        ),
        pa.field("facet", pa.string(), nullable=False),
        pa.field("observations", pa.int64(), nullable=False),
        pa.field("first_value", pa.float64(), nullable=False),
        pa.field("latest_value", pa.float64(), nullable=False),
        pa.field("minimum_value", pa.float64(), nullable=False),
        pa.field("maximum_value", pa.float64(), nullable=False),
        pa.field("first_period", pa.string(), nullable=False),
        pa.field("latest_period", pa.string(), nullable=False),
        pa.field("minimum_period", pa.string(), nullable=False),
        pa.field("maximum_period", pa.string(), nullable=False),
        pa.field("change_absolute", pa.float64(), nullable=True),
        pa.field("change_percent", pa.float64(), nullable=True),
    ]
)


class _Continuation(BaseModel):
    """One `trace.continuations` entry: the method whose estimates continue the
    mint's series past their end. Its `axis` and `periods` go unread."""

    method: str


_CONTINUATIONS = TypeAdapter(list[_Continuation])


def continuing_method(manifest: Manifest) -> str | None:
    """The method `manifest.trace.continuations` names, or `None` when it names
    none. A mint's one `measurementMethod` selection has at most one
    continuation, so the first entry is the one.

    Raises:
        pydantic.ValidationError: `continuations` is not a list of entries
            each naming a `method`.
    """
    continuations = _CONTINUATIONS.validate_python(manifest.trace.get("continuations", []))
    return next((entry.method for entry in continuations), None)


def series_index(table: pa.Table, *, continuing: str | None) -> pa.Array:
    """The series each row of `table` belongs to, as the position of its series'
    head row: a row of the `continuing` method belongs to the first row of
    another method holding the same variable, entities and facet apart from
    `measurementMethod`, as apis' producer folds them
    (`materialise.statistics._FiguresFold`). Every other row heads its own
    series, so with nothing `continuing` each row is its own.

    Computed on integer codes, one per distinct `stat_var`, entities list
    (its elements in order) and facet apart from its method, the facet read
    as JSON once per distinct string. `continued_series` applies the same
    rule to models through `_series_identity`.

    Raises:
        TypeError: a row's `facet` or `entities` is null.
        ValueError: a `facet` is not JSON.
        AttributeError: a `facet` is JSON but not an object.
    """
    rest_codes, methods = _facet_codes(_combined(table.column("facet")))
    entities = _combined(table.column("entities"))
    if entities.null_count:
        raise TypeError("a series-statistics row has null entities")
    positions = pa.array(range(table.num_rows), pa.int64())
    if continuing is None:
        return positions
    identity = _pair_codes(
        _pair_codes(_dense(_combined(table.column("stat_var"))), _entity_list_codes(entities)),
        rest_codes,
    )
    continues = array_kernel(
        "fill_null", array_kernel("equal", methods, pa.scalar(continuing, pa.string())), False
    )
    leads = (
        pa.table({"identity": identity, "row": positions})
        .filter(array_kernel("invert", continues))
        .group_by("identity", use_threads=False)
        .aggregate([("row", "min")])
    )
    lead = array_kernel(
        "take",
        leads.column("row_min").combine_chunks(),
        array_kernel("index_in", identity, value_set=leads.column("identity").combine_chunks()),
    )
    return array_kernel("if_else", continues, array_kernel("coalesce", lead, positions), positions)


def _facet_codes(facets: pa.Array) -> tuple[pa.Array, pa.Array]:
    """Per row of `facets`: a dense code for the facet apart from its
    `measurementMethod`, and that method (null when not a string), each
    decoded once per distinct facet string as `_series_identity` reads it."""
    if facets.null_count:
        raise TypeError("a series-statistics row has a null facet")
    encoded = array_kernel("dictionary_encode", facets)
    assert isinstance(encoded, pa.DictionaryArray)
    rests: list[str] = []
    methods: list[str | None] = []
    for text in encoded.dictionary.to_pylist():
        facet = json.loads(text)
        rest = {key: value for key, value in facet.items() if key != "measurementMethod"}
        rests.append(json.dumps(rest, sort_keys=True))
        method = facet.get("measurementMethod")
        methods.append(method if isinstance(method, str) else None)
    return (
        array_kernel("take", _dense(pa.array(rests, pa.string())), encoded.indices),
        array_kernel("take", pa.array(methods, pa.string()), encoded.indices),
    )


def _entity_list_codes(entities: pa.Array) -> pa.Array:
    """A dense code per entities list: lists share a code exactly when they hold
    equal elements, nulls included, in the same order.

    Pairs the list's length with its element at each position in turn, so a
    table of two-entity lists costs two passes.
    """
    assert isinstance(entities, pa.ListArray | pa.LargeListArray)
    elements = _struct_codes(entities.flatten())
    lengths = array_kernel("cast", array_kernel("list_value_length", entities), pa.int64())
    starts = array_kernel("subtract", array_kernel("cumulative_sum", lengths), lengths)
    codes = _dense(lengths)
    for position in range(scalar_kernel("max", lengths).as_py() or 0):
        offset = pa.scalar(position, pa.int64())
        at = array_kernel(
            "if_else",
            array_kernel("greater", lengths, offset),
            array_kernel("add", starts, offset),
            pa.scalar(None, pa.int64()),
        )
        codes = _pair_codes(codes, _dense(array_kernel("take", elements, at)))
    return codes


def _struct_codes(values: pa.Array) -> pa.Array:
    """A dense code per struct of `values`: equal codes for equal fields, with a
    null struct apart from one whose fields are all null."""
    assert isinstance(values, pa.StructArray)
    codes = _dense(array_kernel("is_valid", values))
    for field in values.flatten():
        codes = _pair_codes(codes, _dense(field))
    return codes


def _dense(values: pa.Array) -> pa.Array:
    """`values` as dense `int64` codes, null its own code."""
    encoded = array_kernel("dictionary_encode", values, null_encoding="encode")
    assert isinstance(encoded, pa.DictionaryArray)
    return array_kernel("cast", encoded.indices, pa.int64())


def _pair_codes(left: pa.Array, right: pa.Array) -> pa.Array:
    """A dense code per row for the pair of two dense code arrays, each
    below the row count, so the combined key stays inside `int64`."""
    if not len(right):
        return right
    width = pa.scalar(len(right), pa.int64())
    return _dense(array_kernel("add", array_kernel("multiply", left, width), right))


def _combined(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    return values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values


class ContinuedSeries(NamedTuple):
    """One series of a statistics file: its `reported` row, and the row of the
    method continuing it past its end, or `None` when nothing continues it."""

    reported: SeriesStatisticsModel
    estimates: SeriesStatisticsModel | None


def continued_series(
    rows: Sequence[SeriesStatisticsModel], *, continuing: str | None
) -> list[ContinuedSeries]:
    """`rows` as series, by `series_index`'s rule, in the order of their head rows."""
    heads = _series_heads(
        [
            _series_identity(
                row.stat_var,
                [{"role": entity.role, "ref": entity.ref} for entity in row.entities],
                row.facet,
            )
            for row in rows
        ],
        continuing=continuing,
    )
    estimates = {head: rows[index] for index, head in enumerate(heads) if head != index}
    return [
        ContinuedSeries(reported=row, estimates=estimates.get(index))
        for index, row in enumerate(rows)
        if heads[index] == index
    ]


def _series_heads(keys: Sequence[tuple[str, str | None]], *, continuing: str | None) -> list[int]:
    """The head row of each row's series, given each row's `_series_identity`
    (`continued_series`'s rule, which `series_index` computes on codes)."""
    leads: dict[str, int] = {}
    for index, (identity, method) in enumerate(keys):
        if continuing is None or method != continuing:
            leads.setdefault(identity, index)
    return [
        leads.get(identity, index) if continuing is not None and method == continuing else index
        for index, (identity, method) in enumerate(keys)
    ]


def _series_identity(
    stat_var: str, entities: Sequence[Mapping[str, str]], facet: Mapping[str, Any]
) -> tuple[str, str | None]:
    """A statistics row's series apart from its method, as a comparable string, and
    its `measurementMethod`."""
    rest = {key: value for key, value in facet.items() if key != "measurementMethod"}
    identity = json.dumps([stat_var, list(entities), rest], sort_keys=True)
    method = facet.get("measurementMethod")
    return identity, method if isinstance(method, str) else None


def series_statistics_table(series: Sequence[SeriesStatisticsModel]) -> pa.Table:
    """`series` as a `SERIES_STATISTICS_ARROW_SCHEMA` table, one row each, for a
    caller that holds the series as models (a scripted run, a test)."""
    return pa.Table.from_pylist(
        [
            {
                "stat_var": one.stat_var,
                "entities": [{"role": entity.role, "ref": entity.ref} for entity in one.entities],
                "facet": json.dumps(one.facet, sort_keys=True),
                "observations": one.observations,
                "first_value": one.first.value,
                "latest_value": one.latest.value,
                "minimum_value": one.minimum.value,
                "maximum_value": one.maximum.value,
                "first_period": one.first.period,
                "latest_period": one.latest.period,
                "minimum_period": one.minimum.period,
                "maximum_period": one.maximum.period,
                "change_absolute": one.change.absolute if one.change is not None else None,
                "change_percent": one.change.percent if one.change is not None else None,
            }
            for one in series
        ],
        schema=SERIES_STATISTICS_ARROW_SCHEMA,
    )
