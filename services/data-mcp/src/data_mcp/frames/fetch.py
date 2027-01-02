"""Checks on a frame's Parquet artifact before it is read: its footer's row count and
columns, and the party kind columns a flow party role needs."""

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


# Every role column apis reads as a party of a flow and gives a `{role}_party_kind` column when
# asked for the kinds: each graph role with a flow axis and each axis label. The roles come from
# dfo-spec-kit's `FLOW_ROLE_AXES`, so a role the kit adds is covered here with no edit. The tables
# data-mcp serves spell their sides `PARTY_ROLES`, a subset of these.
FLOW_PARTY_ROLE_COLUMNS: frozenset[str] = frozenset(FLOW_ROLE_AXES) | frozenset(
    FLOW_ROLE_AXES.values()
)


def parquet_footer(data: bytes) -> tuple[int, tuple[str, ...]]:
    """The artifact's row count and column names, read from its own Parquet footer only --
    never materialising row data, so an oversized artifact is bounded before any row is
    actually parsed. Raises `pyarrow.ArrowException` for bytes that aren't a valid or
    complete Parquet file; the caller (`data_mcp.frames.register`) maps that to a refusal
    rather than letting it escape."""
    parquet = pq.ParquetFile(io.BytesIO(data))
    return parquet.metadata.num_rows, tuple(parquet.schema_arrow.names)


def kind_columns_refusal(columns: Sequence[str], *, frame: str) -> ToolRefusal | None:
    """The `upstream_response_unusable` of `frame`, which names where the frame came from,
    when its `columns` hold a flow party role (`FLOW_PARTY_ROLE_COLUMNS`) without its
    `{role}_party_kind` column: a frame that would serve every group total beside its
    parties. `None` when every flow party role column has its kinds."""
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

# How many of each temporal type's stored integers make up one day.
TICKS_PER_DAY = {"s": 86_400, "ms": 86_400_000, "us": 86_400_000_000, "ns": 86_400_000_000_000}
