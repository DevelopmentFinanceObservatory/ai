"""The per-series statistics fetch, its errors, and the default label lookup."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import pyarrow as pa
from common.reading.breakdown_labels import Cell, breakdown_axis, code_label
from data_mcp.frames.series_statistics import SERIES_STATISTICS_ARROW_SCHEMA
from data_mcp.upstream.graph_wire import NotHeldEntry
from data_mcp.upstream.nodes import describe_nodes

from harness.pipeline.surface.retrieved import Retrieved

logger = logging.getLogger(__name__)

# Subtracted from what remains of the step's budget so a read the evidence check
# makes under its own `asyncio.timeout` always expires before the step's outer
# one: `asyncio.timeout` only converts a cancellation into `TimeoutError` for the
# context whose own deadline fired, so two deadlines landing at the same instant
# could let the outer budget's cancellation reach `_check_evidence` as a bare
# `CancelledError`.
EVIDENCE_DEADLINE_MARGIN_S = 1.0

# The most entity cells one evidence check asks names for: two requests of
# `describe_nodes`' 50. The largest short series' come first
# (`unlabelled_series_cells`), and an answer names three of them.
LABELLED_REFS = 100

# The most seconds that lookup may take. Past it the series stay unlabelled,
# and an answer counts them as it would without the lookup.
LABEL_ALLOWANCE_S = 5.0

# The progress message a step's call reports once its result is back and the
# executor checks it.
RESULT_RECEIVED = "Result received; checking it"


class StatisticsUnreachableError(Exception):
    """A retrieval's per-series statistics could not be read this time.

    A later try can get past it, so `Run._check_evidence` stops the step
    `TRANSPORT_FAILED`.
    """


class StatisticsUnusableError(Exception):
    """A retrieval's per-series statistics cannot be read or trusted.

    Nothing the user asked for is wrong, so `Run._check_evidence` stops the
    step `STEP_RESULT_UNUSABLE`.
    """


def every_cancel_ends_run() -> bool:
    """`CancelEndsRun` for a caller whose every cancellation ends the run."""
    return True


async def default_fetch_series_stats(retrieved: Retrieved) -> pa.Table | None:
    """The table `evidence_from_retrieved` keeps as `RetrievalEvidence.series`:
    `execute_approved_plan`'s default `fetch_series_stats`.

    A version that holds no rows answers an empty table, which `series_issues` reads
    as `STATISTICS_UNAVAILABLE`, as there is nothing a read could add. Any other
    version's statistics are read from its frame (`frame_series_statistics`).

    Raises:
        StatisticsUnreachableError: The frame could not be read this time.
        StatisticsUnusableError: The frame's statistics cannot be read.
    """
    if retrieved.version.coverage.rows == 0:
        return SERIES_STATISTICS_ARROW_SCHEMA.empty_table()
    return await frame_series_statistics(retrieved)


async def frame_series_statistics(retrieved: Retrieved) -> pa.Table:
    """The per-series statistics of the frame `retrieved.frame_ref` names, with the
    StatVar and the entities of each series, in `SERIES_STATISTICS_ARROW_SCHEMA`.

    The version result states none: `version.series` names each series by its label
    alone. data-mcp registers the frame once its rows hash to the version's
    `rows_sha256`, so the frame is where they are read from, and nothing reads them
    there yet: every version that holds series is refused.

    Raises:
        StatisticsUnusableError: Always, naming the version.
    """
    raise StatisticsUnusableError(
        f"the version {retrieved.version.dataset}/{retrieved.version.id} states no "
        "per-series statistics with StatVar and entity ids, which the evidence check reads"
    )


async def default_label_refs(cells: Sequence[Cell]) -> Mapping[Cell, str]:
    """The names the graph gives `cells`, through `data_mcp.upstream.nodes.describe_nodes`:
    `execute_approved_plan`'s default `label_refs`. A breakdown cell takes the label of a
    code of its own axis, as the figures name it (`common.reading.breakdown_labels.code_label`), and
    any other cell its node's label."""
    nodes = await describe_nodes(list(dict.fromkeys(dcid for _, dcid in cells)))
    labels: dict[Cell, str] = {}
    for role, dcid in cells:
        node = nodes.get(dcid)
        if node is None or isinstance(node, NotHeldEntry):
            continue
        if (axis := breakdown_axis(role)) is not None:
            label = code_label(node.model_dump(mode="json"), axis=axis)
        else:
            label = getattr(node, "label", None)
        if label:
            labels[role, dcid] = label
    return labels


async def no_label_refs(cells: Sequence[Cell]) -> Mapping[Cell, str]:
    """The `LabelRefs` that names nothing, for a read no answer is written from
    (`read_anchors`) and a caller that makes no upstream call."""
    del cells
    return {}
