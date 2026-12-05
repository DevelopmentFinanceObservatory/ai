"""Round-trip tests for `frame_to_parquet_bytes` and its decoder: a `Frame`'s
own canonical bytes survive a trip through Parquet unchanged, and the decoder
wraps only the canonical schema.
"""

from __future__ import annotations

import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from dfo_frame_grammar import Frame, FrameError, canonical_frame_bytes
from testkit.frames import mixed_unit_frame


def _parquet(table: pa.Table) -> bytes:
    sink = io.BytesIO()
    pq.write_table(table, sink)
    return sink.getvalue()


def test_frame_round_trips_through_parquet_bytes_with_mixed_units() -> None:
    frame = mixed_unit_frame(with_provenance=True)

    round_tripped = frame_from_verified_parquet_bytes(frame_to_parquet_bytes(frame))

    assert canonical_frame_bytes(round_tripped) == canonical_frame_bytes(frame)


def test_frame_round_trips_at_fifty_thousand_rows() -> None:
    frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": f"dcid:Reporter{i:06d}",
                "time_period": "2020",
                "value": float(i),
                "unit": "dcid:USDollar",
            }
            for i in range(50_000)
        ],
    )

    round_tripped = frame_from_verified_parquet_bytes(frame_to_parquet_bytes(frame))

    assert canonical_frame_bytes(round_tripped) == canonical_frame_bytes(frame)


def test_verified_decoder_returns_the_written_frame() -> None:
    frame = mixed_unit_frame(with_provenance=True)

    decoded = frame_from_verified_parquet_bytes(frame_to_parquet_bytes(frame, metadata={"k": b"v"}))

    assert decoded == frame
    assert decoded.table.schema.metadata is None


def test_verified_decoder_refuses_the_earlier_layout() -> None:
    earlier = pa.table(
        {
            "stat_var": ["dcid:OdaDisbursedAmount"],
            "time_period": ["2020"],
            "value": [1.0],
            "unit": [json.dumps("dcid:USDollar")],
        }
    )

    with pytest.raises(FrameError) as caught:
        frame_from_verified_parquet_bytes(_parquet(earlier))

    assert caught.value.category == "schema_violation"
