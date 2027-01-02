"""Checks on a frame's Parquet artifact before it is read."""

from __future__ import annotations

import io
import logging
from collections.abc import Sequence
from datetime import UTC, datetime

import pyarrow.parquet as pq
from dfo_analysis_engine.vocabulary.place_type import kind_column
from dfo_spec_kit.registry import FLOW_ROLE_AXES

from data_mcp.refusals.refusal import ToolRefusal

logger = logging.getLogger(__name__)


# Every role column apis gives a `{role}_party_kind` column when asked for the kinds. The roles come
# from dfo-spec-kit's `FLOW_ROLE_AXES`, so a role the kit adds is covered here with no edit.
FLOW_PARTY_ROLE_COLUMNS: frozenset[str] = frozenset(FLOW_ROLE_AXES) | frozenset(
    FLOW_ROLE_AXES.values()
)


def parquet_footer(data: bytes) -> tuple[int, tuple[str, ...]]:
    """Read from the footer only, so an oversized artifact is refused before any row is parsed.
    Raises `pyarrow.ArrowException` for bytes that are no complete Parquet file.
    """
    parquet = pq.ParquetFile(io.BytesIO(data))
    return parquet.metadata.num_rows, tuple(parquet.schema_arrow.names)


def kind_columns_refusal(columns: Sequence[str], *, frame: str) -> ToolRefusal | None:
    """The refusal of a frame with a flow party role but no `{role}_party_kind` column, which would
    serve every group total beside its parties. `frame` names where the frame came from.
    """
    held = set(columns)
    lacking = sorted(
        role for role in FLOW_PARTY_ROLE_COLUMNS & held if kind_column(role) not in held
    )
    if not lacking:
        return None
    return ToolRefusal.upstream_response_unusable(
        detail=f"{frame} lacks the party kind "
        f"columns for {' and '.join(lacking)}, so it would serve every group total beside its "
        "parties"
    )


UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
MICROSECONDS_PER_DAY = 86_400_000_000

TICKS_PER_DAY = {"s": 86_400, "ms": 86_400_000, "us": 86_400_000_000, "ns": 86_400_000_000_000}
