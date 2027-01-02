"""One frame row ceiling bounds what data-mcp fetches and what the durable store writes, and
`frame_rows_in_flight_max` and `bench_frames.py` are derived from it.
"""

from __future__ import annotations

from common.materialisation.stores import gcs as gcs_store
from data_mcp.settings import Settings as DataMcpSettings


def test_data_mcp_and_the_store_share_one_row_ceiling() -> None:
    ceilings = {
        "data-mcp max_frame_rows": DataMcpSettings.model_fields["max_frame_rows"].default,
        "gcs_store._DEFAULT_MAX_FRAME_ROWS": gcs_store._DEFAULT_MAX_FRAME_ROWS,
    }

    assert len(set(ceilings.values())) == 1, ceilings
