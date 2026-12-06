"""The statistics fetch protocol, its errors and the default fetchers."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import httpx2
import pyarrow as pa
from common.reading.breakdown_labels import Cell, breakdown_axis, code_label
from common.service.call_limit import CallDeadline
from data_mcp.export.artifact_resource import ArtifactRefusalError
from data_mcp.frames.series_statistics import (
    SERIES_STATISTICS_ARROW_SCHEMA,
    SeriesStatisticsSchemaError,
    continuing_method,
    fetch_series_statistics_table,
    find_statistics_artifact,
)
from data_mcp.get_data.manifest import Manifest
from data_mcp.upstream.graph_wire import NotHeldEntry
from data_mcp.upstream.nodes import describe_nodes
from fastmcp.exceptions import ResourceError
from pydantic import ValidationError

from harness.pipeline.execution.classify import TRANSIENT_CODES
from harness.pipeline.execution.records import EVIDENCE_ALLOWANCE_S, current_step_deadline
from harness.pipeline.surface.tool_surface import transient

logger = logging.getLogger(__name__)

# Subtracted from that deadline so the fetch's own internal `asyncio.timeout`
# always expires before the step's outer one: `asyncio.timeout` only converts
# a cancellation into `TimeoutError` for the context whose own deadline fired,
# so two deadlines landing at the same instant could let the outer budget's
# cancellation reach `_check_evidence` as a bare `CancelledError` instead of
# the `TimeoutError` `default_fetch_series_stats` reports as
# `StatisticsUnreachableError`.
_EVIDENCE_DEADLINE_MARGIN_S = 1.0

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
    """A manifest's statistics artifact could not be fetched this time.

    A timeout, a failed connection, an HTTP 429 or 5xx, or a link lookup the
    data service refused with a transient code (`TRANSIENT_CODES`). A later
    try can get past it, so `_Run._check_evidence` stops the step
    `TRANSPORT_FAILED`.
    """


class StatisticsUnusableError(Exception):
    """A manifest's statistics metadata cannot be trusted or read.

    The manifest names series but carries no statistics artifact, the
    artifact fails its digest, size, schema or series-count check, or the data
    service refused its link or download for good. Nothing the user asked for
    is wrong, so `_Run._check_evidence` stops the step
    `STEP_RESULT_UNUSABLE`.
    """


def _is_transient(exc: Exception) -> bool:
    """Whether a failed statistics fetch is one a later try can get past."""
    if isinstance(exc, ArtifactRefusalError):
        return exc.code in TRANSIENT_CODES
    return transient(exc)


def every_cancel_ends_run() -> bool:
    """`CancelEndsRun` for a caller whose every cancellation ends the run."""
    return True


async def default_fetch_series_stats(manifest: Manifest) -> pa.Table | None:
    """The table `evidence_from_manifest` keeps as `RetrievalEvidence.series`.

    Fetched off `manifest`'s own statistics artifact through
    `data_mcp.frames.series_statistics` -- the same package `get_data` (data-mcp)
    itself uses, live in this process since the deployed topology runs
    data-mcp in process with the harness today (`data_mcp.upstream.holder`'s
    own docstring). `execute_approved_plan`'s default `fetch_series_stats`;
    a caller whose tool surface allows no real upstream call passes its own.

    A manifest with neither `series_count` nor a statistics artifact (an
    old record) needs no fetch and answers `None`, matching a manifest that
    never carried statistics at all. One that carries the artifact but no
    `series_count` (apis mints an all-years definition that way) is
    fetched with no row count to check. `series_count == 0` answers an empty
    table directly, with no fetch either -- `_series_issues` treats `None`
    and no rows alike as
    `STATISTICS_UNAVAILABLE`, so there is nothing a fetch could add for
    a mint that resolved to no series. Otherwise this fetches every row,
    with no cap: unlike the MCP digest's own `_STATISTICS_SERIES_CAP`,
    which only bounds what a model reads, `_series_issues` is a bulk
    coverage check that reads every series a retrieval carries, as Arrow
    columns rather than one model a series. The fetch runs under its own
    deadline -- `current_step_deadline`'s remaining seconds, capped at
    `EVIDENCE_ALLOWANCE_S` and reduced by `_EVIDENCE_DEADLINE_MARGIN_S` -- so
    it gives up before the step's outer budget does and its failure is
    reported as its own.

    Raises:
        StatisticsUnreachableError: the fetch timed out or failed in transit
            (`_is_transient`).
        StatisticsUnusableError: the manifest names series but no statistics
            artifact, or the artifact's link, download or contents failed
            for any other reason.
    """
    if manifest.series_count == 0:
        return SERIES_STATISTICS_ARROW_SCHEMA.empty_table()
    if manifest.definition is None:
        return None
    artifact = find_statistics_artifact(manifest)
    if artifact is None:
        if manifest.series_count is None:
            return None
        raise StatisticsUnusableError(
            f"the manifest for {manifest.definition.spec_id}/{manifest.content_version} names "
            f"series_count={manifest.series_count} but carries no statistics artifact"
        )
    step_deadline = current_step_deadline.get()
    remaining_s = step_deadline.remaining() if step_deadline is not None else EVIDENCE_ALLOWANCE_S
    fetch_deadline = CallDeadline.after(
        max(0.0, min(remaining_s, EVIDENCE_ALLOWANCE_S) - _EVIDENCE_DEADLINE_MARGIN_S)
    )
    try:
        return await fetch_series_statistics_table(
            subject_id=manifest.definition.spec_id,
            content_version=manifest.content_version,
            artifact=artifact,
            expected_series=manifest.series_count,
            continuing=continuing_method(manifest),
            deadline=fetch_deadline,
        )
    except (
        ResourceError,
        SeriesStatisticsSchemaError,
        httpx2.HTTPError,
        pa.ArrowException,
        ValidationError,
        KeyError,
        TimeoutError,
    ) as exc:
        # The detail leaves `exc` out: an `httpx2` error names the artifact link it failed on.
        logger.warning(
            "executor: could not fetch or decode the statistics artifact for %s/%s: %s",
            manifest.definition.spec_id,
            manifest.content_version,
            exc,
        )
        detail = (
            f"the statistics artifact for {manifest.definition.spec_id}/"
            f"{manifest.content_version} could not be fetched or read"
        )
        if _is_transient(exc):
            raise StatisticsUnreachableError(detail) from exc
        raise StatisticsUnusableError(detail) from exc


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
