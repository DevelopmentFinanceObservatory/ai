"""Rollback coverage for the analysis runner."""

from __future__ import annotations

import pytest
from analysis_mcp.runner.legacy.client import _unread_summary
from analysis_mcp.summary.checks import VerbSummary
from pydantic import ValidationError

from .test_bounded_summaries import (
    _stamped,
)


def test_a_partition_cut_breach_surfaces_its_code() -> None:
    """The refusal carries spec-kit's code in its context, and the reason the runner
    client states names it."""
    widened = _stamped("rank_partitioned_many")
    (block,) = widened["bounded"]["rank_blocks"]
    named = block["omitted_partitions"]
    unnamed = block["omitted_partition_count"] - len(named)
    block["partitions"] = [*block["partitions"], *named]
    block["omitted_partitions"] = []
    block["omitted_partition_count"] = unnamed
    with pytest.raises(ValidationError) as caught:
        VerbSummary.parse(widened)

    (error,) = caught.value.errors()
    assert error["ctx"]["code"] == "partition_cut_invalid"
    assert "partition_cut_invalid" in _unread_summary(caught.value)
