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

# Everything else in a fetched artifact's schema is a role key, as `build_frame_from_arrow` reads
# it.
_RESERVED_COLUMNS = frozenset(derive_columns((), reporting_organisation=True))


def _time_period_text(column: pa.ChunkedArray) -> pa.ChunkedArray | pa.Array:
    """Dates as text, a `timestamp` in the column's time zone. Any other column passes through
    unchanged, and a malformed one is left for `build_frame_from_arrow` to refuse.

    Arrow's casts are not used: a timestamp to `date32` cast wraps a day count past 32 bits to a
    wrong date, and its time zone rules stop applying daylight saving after 2037.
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
    """A fixed `+HH:MM` offset or an IANA zone. Anything else refuses `invalid_time_period`."""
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
    """Refuses a date outside Python's `date` range."""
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
    """Decimals become `float64` through Python's `float(Decimal)`, because Arrow's
    decimal-to-double cast is not correctly rounded. A null stays null for
    `build_frame_from_arrow` to refuse.
    """
    if not pa.types.is_decimal(column.type):
        return column
    encoded = array_kernel("dictionary_encode", column.combine_chunks())
    assert isinstance(encoded, pa.DictionaryArray)
    floats = pa.array([float(cell) for cell in encoded.dictionary.to_pylist()], type=pa.float64())
    return array_kernel("take", floats, encoded.indices)


def _check_unit_requests(column: pa.ChunkedArray) -> None:
    """Refuse a struct `unit` column whose requests fail `validate_unit_request`.

    Every field is on every row, so a current-price unit arrives with a null `base_year`. Null
    fields are dropped before the check, as `build_frame_from_arrow` drops them.
    """
    if not pa.types.is_struct(column.type):
        return
    values = column.combine_chunks()
    for request in values.take(unit_codes(values).first_rows).to_pylist():
        if request is not None:
            validate_unit_request(
                {key: value for key, value in request.items() if value is not None}
            )


# The recipe layout, whose converted-unit struct also has `recipe` and `deflation_basis`. Arrow
# drops a struct key its type lacks, so the default layout would lose a cell's deflation basis.
_UNIT_TYPE = canonical_frame_schema((UNIT_COLUMN,), recipe=True).field(UNIT_COLUMN).type


def _tagged_unit_from_text(text: object, *, composed: bool) -> object:
    """One text `unit` cell as the frame's tagged unit struct.

    A unit ref never starts with `{`, so a cell that does is an object. The grammar's
    `unit_cell_from_json` must read it first, so that Arrow never drops an unknown member. A
    composed unit is refused unless `composed` is set, for a frame the analysis runner computed,
    since an artifact apis mints has none.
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
    """Each distinct cell is decoded once. A struct or null column is returned unchanged."""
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
    """The role columns and the distinct `stat_var` count. An analysis-mcp verb's result declares
    the same pair as `role_keys` and `stat_var_count`.
    """
    role_keys = tuple(column for column in frame.columns if column not in _RESERVED_COLUMNS)
    return role_keys, len(frame.table.column(STAT_VAR_COLUMN).unique())


def holds_family_ref(frame: Frame, *, spec_id: str) -> bool:
    """apis writes the ref `dcid:<spec_id>` only on the series of a `groupby` that summed the
    family's StatVars, so it marks a summed frame whatever the version's description or warnings
    say.
    """
    return pc.index(frame.table.column(STAT_VAR_COLUMN), f"dcid:{spec_id}").as_py() >= 0


def frame_from_parquet_bytes(data: bytes, *, composed_units: bool = False) -> Frame:
    """Parse a whole Parquet file into a `Frame`. Every column outside `_RESERVED_COLUMNS` is a role
    key. `composed_units` accepts a composed unit, which only a frame the analysis runner
    computed can have.

    Raises:
        FrameError: The artifact is malformed, whatever its row count.
        pyarrow.ArrowException: The bytes are no complete Parquet file.
        KeyError: `time_period` or `value` is missing.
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
    """Each empty cell of an enrichment column becomes `UNTYPED`, since `build_frame_from_arrow`
    refuses an empty role cell. apis leaves the cell empty for a place without a type, a party
    without a kind, and the class of a total over several classes.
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
    """Retype an all-null optional column of a populated table as text. A writer that emits one as
    `float64`, a list or a struct means "absent", but `build_frame_from_arrow` refuses the type.

    A struct `unit` column keeps its type, and so does a zero-row column, so that a malformed type
    still refuses.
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
