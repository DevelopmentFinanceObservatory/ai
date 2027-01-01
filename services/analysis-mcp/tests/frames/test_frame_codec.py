"""The Parquet codec preserves the `derive_frame_content_version` of a frame, the identity a durable
store's read path must return unchanged to the next hop.
"""

from __future__ import annotations

from analysis_mcp.frames.resolution import derive_frame_content_version
from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from testkit.frames import mixed_unit_frame


def test_derive_frame_content_version_matches_after_a_parquet_round_trip() -> None:
    frame = mixed_unit_frame()
    round_tripped = frame_from_verified_parquet_bytes(frame_to_parquet_bytes(frame))

    original = derive_frame_content_version(frame=frame)
    after_round_trip = derive_frame_content_version(frame=round_tripped)

    assert after_round_trip == original
