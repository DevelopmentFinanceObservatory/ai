"""`Frame` <-> Parquet bytes: the shape a durable store persists the `Frame` half of a
stored pair as, and the layout apis writes a version's canonical frame in.

`frame_to_parquet_bytes` writes `frame.table` as it stands: every column of
`frame.columns` in order, with exactly `canonical_frame_schema(frame.columns)` (`value`
a double, `unit` the `{ref, request, composed}` struct with `composed` a composed unit's
JCS text, `status` Arrow's null type, every other column a string). Parquet keeps the
Arrow schema in its footer. `frame_to_parquet_bytes`'s `metadata` parameter becomes the
file's key-value metadata. Parquet accepts it only at write time, so
`Table.replace_schema_metadata` runs before `pq.write_table`, and a caller that wants
its own metadata (a store's envelope) riding in the object passes it here. The
decoder drops it from the frame's table.

`frame_from_verified_parquet_bytes` reads it back for a caller that verified the bytes.
It wraps the table with `Frame.from_table`, which refuses any schema other than
`canonical_frame_schema(columns)` or a `unit` layout a release stored (it widens the
two-member `struct<ref, request>`), and trusts the cells.
"""

from __future__ import annotations

import io
from collections.abc import Mapping

import pyarrow.parquet as pq
from dfo_frame_grammar import Frame


def frame_to_parquet_bytes(frame: Frame, *, metadata: Mapping[str, bytes] | None = None) -> bytes:
    """`frame` as a whole Parquet file's bytes, with `metadata` as the file's key-value
    metadata when given. The module docstring has the column layout."""
    table = frame.table
    if metadata:
        table = table.replace_schema_metadata(metadata)
    sink = io.BytesIO()
    pq.write_table(table, sink)
    return sink.getvalue()


def frame_from_verified_parquet_bytes(data: bytes) -> Frame:
    """The inverse of `frame_to_parquet_bytes`, for verified bytes.

    Raises:
        FrameError: `schema_violation` when the columns are not a derived frame column
            order or the schema is not `canonical_frame_schema` of them.
    """
    table = pq.read_table(io.BytesIO(data)).replace_schema_metadata(None)
    return Frame.from_table(columns=tuple(table.schema.names), table=table)
