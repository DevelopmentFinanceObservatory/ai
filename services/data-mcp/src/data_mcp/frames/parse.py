"""Reading parquet bytes into a `Frame`, and checking a frame's shape and family reference."""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, tzinfo
from functools import partial
from typing import cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dfo_analysis_engine.vocabulary.place_type import UNTYPED, enrichment_role
from dfo_frame_grammar import (
    FACET_IDENTITY_COLUMNS,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    Frame,
    FrameError,
    UnitRequest,
    array_kernel,
    build_frame_from_arrow,
    canonical_frame_schema,
    derive_columns,
    map_units,
    unit_cell_array,
    unit_cell_from_json,
    unit_codes,
)
from dfo_frame_grammar.grammar import validate_unit_request

from data_mcp.frames.fetch import MICROSECONDS_PER_DAY, TICKS_PER_DAY, UTC_EPOCH

# Every column name the frame grammar reserves (`derive_columns` of no role, with the
# optional `reporting_organisation`). Everything else in a fetched artifact's schema is a
# role key, as `build_frame_from_arrow` reads it.
_RESERVED_COLUMNS = frozenset(derive_columns((), reporting_organisation=True))


def _time_period_text(column: pa.ChunkedArray) -> pa.ChunkedArray | pa.Array:
    """`time_period` as `build_frame_from_arrow` reads it: text. A `date32`/`date64`
    column becomes `YYYY-MM-DD`, and a `timestamp` column its date portion, taken in
    the column's own time zone when it has one. Any other column passes through
    unchanged, so a string column (the common case for a real fetched artifact) is
    untouched and a malformed one is left for `build_frame_from_arrow` to refuse.

    Each distinct value is converted once with Python's `datetime` and `zoneinfo`
    from its stored integer, so a date outside `0001-01-01` to `9999-12-31` refuses
    `invalid_time_period`. Arrow's own casts are not used: a timestamp to `date32`
    cast wraps a day count past 32 bits to a wrong date, and its time zone rules
    stop applying daylight saving after 2037.
    """
    data_type = column.type
    if pa.types.is_timestamp(data_type):
        ticks_per_day = TICKS_PER_DAY[data_type.unit]
        zone = _zone(data_type.tz) if data_type.tz is not None else None
    elif pa.types.is_date32(data_type):
        ticks_per_day, zone = 1, None
    elif pa.types.is_date64(data_type):
        ticks_per_day, zone = TICKS_PER_DAY["ms"], None
    else:
        return column
    encoded = array_kernel("dictionary_encode", column.combine_chunks())
    assert isinstance(encoded, pa.DictionaryArray)
    ticks = encoded.dictionary.cast(pa.int32() if pa.types.is_date32(data_type) else pa.int64())
    dates = [
        _date_text(tick * MICROSECONDS_PER_DAY // ticks_per_day, zone) for tick in ticks.to_pylist()
    ]
    return array_kernel("take", pa.array(dates, type=pa.string()), encoded.indices)


def _zone(name: str) -> tzinfo:
    """The time zone an Arrow timestamp type names: a fixed `+HH:MM` offset or an
    IANA zone. One that names neither refuses `invalid_time_period`."""
    try:
        if name[:1] in "+-":
            zone = datetime.strptime(name, "%z").tzinfo
            assert zone is not None
            return zone
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise FrameError(
            "invalid_time_period", f"time_period's time zone {name!r} is not known"
        ) from exc


def _date_text(microseconds: int, zone: tzinfo | None) -> str:
    """The `YYYY-MM-DD` date of the instant `microseconds` after the Unix epoch, in
    `zone` or in UTC, or a refusal when it falls outside Python's `date` range."""
    try:
        moment = UTC_EPOCH + timedelta(microseconds=microseconds)
        if zone is not None:
            moment = moment.astimezone(zone)
    except OverflowError as exc:
        raise FrameError(
            "invalid_time_period",
            f"time_period is outside 0001-01-01 to 9999-12-31: {microseconds} "
            "microseconds from the Unix epoch",
        ) from exc
    return moment.date().isoformat()


def _value_numbers(column: pa.ChunkedArray) -> pa.ChunkedArray | pa.Array:
    """`value` as `build_frame_from_arrow` reads it: an integer or floating column.
    A decimal column becomes `float64` through Python's `float(Decimal)`, applied once
    per distinct value, because Arrow's own decimal-to-double cast is not correctly
    rounded. A null stays null for `build_frame_from_arrow` to refuse. Any other column
    passes through unchanged.
    """
    if not pa.types.is_decimal(column.type):
        return column
    encoded = array_kernel("dictionary_encode", column.combine_chunks())
    assert isinstance(encoded, pa.DictionaryArray)
    floats = pa.array([float(cell) for cell in encoded.dictionary.to_pylist()], type=pa.float64())
    return array_kernel("take", floats, encoded.indices)


def _check_unit_requests(column: pa.ChunkedArray) -> None:
    """Refuse a struct `unit` column whose requests fail `validate_unit_request` when
    every struct field counts as a member, a null one included.

    A struct column carries `{currency, prices, base_year}` with every field on every
    row, so a current-price unit arrives with a null `base_year`; its null fields are
    dropped before the check, as `build_frame_from_arrow` drops them, so it passes. A struct
    in the frame's own tagged form (`ref`, `request`, `composed`), a current-price unit
    with a base year, or one with no currency is refused `invalid_unit`. Each distinct value is
    checked once. A text or null column passes.
    """
    if not pa.types.is_struct(column.type):
        return
    values = column.combine_chunks()
    for request in values.take(unit_codes(values).first_rows).to_pylist():
        if request is not None:
            validate_unit_request(
                {key: value for key, value in request.items() if value is not None}
            )


# The recipe layout, whose converted-unit struct also holds `recipe` and
# `deflation_basis`. Arrow drops a struct key its type lacks, so decoding into the
# default layout would lose a cell's deflation basis. `build_frame_from_arrow`
# conforms the column back to the default layout when no cell carries either member.
_UNIT_TYPE = canonical_frame_schema((UNIT_COLUMN,), recipe=True).field(UNIT_COLUMN).type


def _tagged_unit_from_text(text: object, *, composed: bool) -> object:
    """One text `unit` cell as the value of the frame's tagged unit struct.

    apis writes a text `unit` column (`materialise.formats._cell_text`): a unit ref
    as its own text, and a converted or composed unit as the JCS text of its
    `as_json` object. A unit ref never starts with `{`, so a cell that does is an
    object. It must parse as JSON, which makes it an object, and the grammar's
    `unit_cell_from_json` must read it, so Arrow never drops an unknown member or fails
    on a mistyped one while building the struct. A composed unit (`{numerator, denominator}`)
    is accepted only when `composed` is set, for a frame the analysis
    runner computed. Otherwise it is refused `invalid_unit`, since an artifact apis
    mints holds none.
    """
    if text is None:
        return None
    cell = cast(str, text)
    if cell.startswith("{"):
        try:
            unit = unit_cell_from_json(json.loads(cell))
        except json.JSONDecodeError as exc:
            raise FrameError(
                "schema_violation", f"unit text {cell[:80]!r} is not a JSON unit object"
            ) from exc
        if not isinstance(unit, UnitRequest) and not (composed and isinstance(unit, ComposedUnit)):
            raise FrameError(
                "invalid_unit", f"unit text {cell[:80]!r} is not a converted-unit object"
            )
    else:
        unit = unit_cell_from_json(cell)
    return unit_cell_array(unit, 1)[0].as_py()


def _with_text_units_decoded(table: pa.Table, *, composed: bool) -> pa.Table:
    """`table` with a text `unit` column decoded into the frame's tagged unit struct
    (`_tagged_unit_from_text`, composed units accepted under `composed`), each distinct
    cell once. A table without a `unit` column, or with a struct or null one, is
    returned unchanged."""
    if UNIT_COLUMN not in table.schema.names:
        return table
    index = table.schema.get_field_index(UNIT_COLUMN)
    column_type = table.schema.field(index).type
    if not (pa.types.is_string(column_type) or pa.types.is_large_string(column_type)):
        return table
    decoded = map_units(
        table.column(index),
        partial(_tagged_unit_from_text, composed=composed),
        result_type=_UNIT_TYPE,
    )
    return table.set_column(index, UNIT_COLUMN, decoded)


def observed_shape(frame: Frame) -> tuple[tuple[str, ...], int]:
    """`frame`'s role columns and its distinct `stat_var` count.

    The role columns are every column outside `_RESERVED_COLUMNS`, in the order
    `grammar.derive_columns` gives them, which is `normalize_role_keys`' sorted order.
    An analysis-mcp verb's result declares the same pair as `role_keys` and
    `stat_var_count` (`analysis_mcp.summary.result.VerbResult`)."""
    role_keys = tuple(column for column in frame.columns if column not in _RESERVED_COLUMNS)
    return role_keys, len(frame.table.column(STAT_VAR_COLUMN).unique())


def holds_family_ref(frame: Frame, *, spec_id: str) -> bool:
    """Whether `frame`'s `stat_var` column holds the family ref `dcid:<spec_id>`.

    apis writes that ref only on the series of a `groupby` that summed the family's
    StatVars (`datasets_api.render`), so it marks a summed frame whatever the version's
    description or warnings say."""
    return pc.index(frame.table.column(STAT_VAR_COLUMN), f"dcid:{spec_id}").as_py() >= 0


def frame_from_parquet_bytes(data: bytes, *, composed_units: bool = False) -> Frame:
    """Parse `data` (a whole Parquet file's bytes) into a `Frame`.

    `role_keys` is every column name in the table's own schema minus the grammar's
    reserved set (`_RESERVED_COLUMNS`) -- whatever entity/geography roles this dataset's
    shape declares. `status` is reserved and `build_frame_from_arrow` refuses it if the
    table carries it at all, so it is dropped here. Raises `FrameError` for a genuinely
    malformed artifact, `pyarrow.ArrowException` for bytes that aren't a valid or
    complete Parquet file, and `KeyError` for a Parquet file missing `time_period` or
    `value`; the caller (`data_mcp.frames.register.verify_parse_and_register`) maps all three to a refusal rather
    than letting any escape. A malformed artifact is refused whatever its row count: a
    zero-row file missing `stat_var` or `time_period`, or typing a role, `time_period` or
    `unit` column as an integer, is refused like a populated one.

    A text `unit` column holds unit refs and converted units as JCS object text, each
    decoded into the frame's own unit cell (`_with_text_units_decoded`). A frame the
    analysis runner computed can hold a composed unit too, the JCS text of its
    `{numerator, denominator}` object, which `composed_units` accepts. A minted artifact
    holds none, so it is refused `invalid_unit` by default.

    A `{role}_type` column, or a party's `{role}_party_kind`, `{role}_party_class` or
    `{role}_party_whole` column (`dfo_analysis_engine.vocabulary.place_type.enrichment_columns`), which
    `get_data(place_types=True)` asks for, is a role key too, with each empty cell
    written `UNTYPED` (`_with_untyped_places`).
    """
    table = _with_untyped_places(pq.read_table(io.BytesIO(data)))
    role_keys = [name for name in table.schema.names if name not in _RESERVED_COLUMNS]
    time_period = _time_period_text(table.column(TIME_PERIOD_COLUMN))
    value = _value_numbers(table.column(VALUE_COLUMN))
    table = table.set_column(
        table.schema.get_field_index(TIME_PERIOD_COLUMN), TIME_PERIOD_COLUMN, time_period
    )
    table = table.set_column(table.schema.get_field_index(VALUE_COLUMN), VALUE_COLUMN, value)
    if UNIT_COLUMN in table.schema.names:
        _check_unit_requests(table.column(UNIT_COLUMN))
    table = _with_text_units_decoded(_with_null_optionals_as_text(table), composed=composed_units)
    if STATUS_COLUMN in table.schema.names:
        table = table.drop_columns(STATUS_COLUMN)
    return build_frame_from_arrow(table, role_keys=role_keys)


def _with_untyped_places(table: pa.Table) -> pa.Table:
    """`table` with each empty or null cell of every enrichment column of a role it
    carries (`dfo_analysis_engine.vocabulary.place_type.enrichment_role`) written as `dfo_analysis_engine.vocabulary.place_type.UNTYPED`.

    apis leaves the cell empty for a place its graph holds no type for, for a party it
    declares no kind for, and in the class column of a total holding parties of more than
    one class, and `build_frame_from_arrow` refuses an empty role cell. A column typed null holds no value at all. A column of another type is left
    unchanged, for `build_frame_from_arrow` to refuse.
    """
    roles = [name for name in table.schema.names if name not in _RESERVED_COLUMNS]
    for name in roles:
        if enrichment_role(name, roles=roles) is None:
            continue
        index = table.schema.get_field_index(name)
        column = table.column(index).combine_chunks()
        if pa.types.is_null(column.type):
            table = table.set_column(index, name, pa.array([UNTYPED] * len(column), pa.string()))
            continue
        if not pa.types.is_string(column.type) and not pa.types.is_large_string(column.type):
            continue
        empty = array_kernel(
            "or_kleene",
            array_kernel("is_null", column),
            array_kernel("equal", column, pa.scalar("", type=column.type)),
        )
        filled = array_kernel("if_else", empty, pa.scalar(UNTYPED, type=column.type), column)
        table = table.set_column(index, name, filled)
    return table


_OPTIONAL_COLUMNS = frozenset({UNIT_COLUMN, *FACET_IDENTITY_COLUMNS})


def _with_null_optionals_as_text(table: pa.Table) -> pa.Table:
    """`table` with each optional column (`unit` and the facet identity columns) whose
    rows are all null, in a populated table, retyped as a null string column.

    `build_frame_from_arrow` accepts a text or null-typed optional column but refuses
    any other type, even when every cell is null; a writer that emits such a column
    as `float64`, a list of nulls, or a struct means "absent". Only a struct `unit`
    column keeps its type (it is the converted-unit type), and a zero-row column keeps
    its type too so a malformed type still refuses.
    """
    for index, field in enumerate(table.schema):
        column = table.column(index)
        if (
            field.name in _OPTIONAL_COLUMNS
            and len(column) > 0
            and column.null_count == len(column)
            and not (field.name == UNIT_COLUMN and pa.types.is_struct(field.type))
        ):
            table = table.set_column(index, field.name, pa.nulls(len(column), pa.string()))
    return table
