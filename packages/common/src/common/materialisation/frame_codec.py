"""`Frame` <-> Parquet bytes, in the layout apis writes a version's canonical frame in.

Parquet accepts file metadata only at write time, so a store passes its envelope to
`frame_to_parquet_bytes`. `Frame.from_table` refuses any schema but the canonical one or a `unit`
layout a release stored, and trusts the cells.
"""

from __future__ import annotations

import io
from collections.abc import Mapping

import pyarrow.parquet as pq
from dfo_frame_grammar import Frame


def frame_to_parquet_bytes(frame: Frame, *, metadata: Mapping[str, bytes] | None = None) -> bytes:
    table = frame.table
    if metadata:
        table = table.replace_schema_metadata(metadata)
    sink = io.BytesIO()
    pq.write_table(table, sink)
    return sink.getvalue()


def frame_from_verified_parquet_bytes(data: bytes) -> Frame:
    """For verified bytes only. Raises `FrameError` (`schema_violation`) for another schema."""
    table = pq.read_table(io.BytesIO(data)).replace_schema_metadata(None)
    return Frame.from_table(columns=tuple(table.schema.names), table=table)
