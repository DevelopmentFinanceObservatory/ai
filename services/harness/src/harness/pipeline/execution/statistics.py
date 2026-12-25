"""The per-series statistics fetch, its errors, and the default label lookup."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence

import pyarrow as pa
from common.apis.dcid import bare_dcid
from common.apis.versions import VersionUnread
from common.materialisation.frame_ref import FrameRef
from common.materialisation.store import PERMANENT_STORE_ERRORS, FrameExpired
from common.materialisation.stores.holder import get_store
from common.reading.breakdown_labels import Cell, breakdown_axis, code_label
from common.service.call_limit import CallDeadline
from common.service.row_budget import RowBudgetExhausted, row_budget
from data_mcp.frames.frame_statistics import frame_series_statistics_table
from data_mcp.frames.series_statistics import SERIES_STATISTICS_ARROW_SCHEMA
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_wire import NotHeldEntry
from data_mcp.upstream.nodes import describe_nodes
from data_mcp.upstream.row_labels import read_row_labels
from dfo_frame_grammar import FrameError

from harness.pipeline.execution.records import EVIDENCE_ALLOWANCE_S, current_step_deadline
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

# The part of it a read of the labels of the rows may take (`_row_labels`), so the graph's
# names stand where that read runs late.
ROW_LABELS_ALLOWANCE_S = 4.0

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

    data-mcp registers that frame in the materialisation store once its rows hash to
    the version's `rows_sha256` (`data_mcp.get_data.version_path`), so this reads it
    back from the store under a claim on the row budget and computes the table from its
    rows (`data_mcp.frames.frame_statistics.frame_series_statistics_table`) in a worker
    thread. The whole read runs under its own deadline: what remains of the step's
    budget (`current_step_deadline`), capped at `EVIDENCE_ALLOWANCE_S` and less
    `EVIDENCE_DEADLINE_MARGIN_S`, so it gives up before the step's budget does and its
    failure is reported as its own.

    Raises:
        StatisticsUnreachableError: The store failed to serve the frame, the read ran
            past its deadline, or the row budget has no room for the frame this time.
        StatisticsUnusableError: The store holds no frame under the pair, states no row
            count for it, holds one that fails its checks, has expired, does not
            compute, or holds more rows than the process's row budget ever admits.
    """
    ref = retrieved.frame_ref
    named = f"{ref.spec_id}/{ref.content_version}"
    step_deadline = current_step_deadline.get()
    remaining_s = step_deadline.remaining() if step_deadline is not None else EVIDENCE_ALLOWANCE_S
    seconds = max(0.0, min(remaining_s, EVIDENCE_ALLOWANCE_S) - EVIDENCE_DEADLINE_MARGIN_S)
    try:
        async with asyncio.timeout(seconds):
            return await _read_statistics(ref, named)
    except TimeoutError as exc:
        raise StatisticsUnreachableError(
            f"the frame {named} was not read within {seconds:.1f} s"
        ) from exc


async def _read_statistics(ref: FrameRef, named: str) -> pa.Table:
    """`frame_series_statistics` of the frame `ref`, `named` in its errors, with no
    deadline of its own."""
    try:
        held = await get_store().open(ref)
    except PERMANENT_STORE_ERRORS as exc:
        raise StatisticsUnusableError(f"the frame {named} cannot be read: {exc}") from exc
    except FrameExpired as exc:
        raise StatisticsUnusableError(f"the frame {named} has expired") from exc
    except Exception as exc:
        raise StatisticsUnreachableError(f"the frame {named} could not be opened: {exc}") from exc
    if held is None or held.num_rows is None:
        state = "holds no frame" if held is None else "states no row count for the frame"
        raise StatisticsUnusableError(f"the store {state} under {named}")
    budget = row_budget()
    if held.num_rows > budget.max_rows:
        raise StatisticsUnusableError(
            f"the {held.num_rows} rows of {named} exceed the {budget.max_rows} rows this "
            "process reads at once"
        )
    try:
        claim = budget.claim(held.num_rows)
    except RowBudgetExhausted as exc:
        raise StatisticsUnreachableError(
            f"the row budget has no room for the {held.num_rows} rows of {named}"
        ) from exc
    with claim:
        try:
            frame, _ = await claim.hold_through(held.read(max_rows=held.num_rows))
        except PERMANENT_STORE_ERRORS as exc:
            raise StatisticsUnusableError(f"the frame {named} cannot be read: {exc}") from exc
        except FrameExpired as exc:
            raise StatisticsUnusableError(f"the frame {named} has expired") from exc
        except Exception as exc:
            raise StatisticsUnreachableError(f"the frame {named} could not be read: {exc}") from exc
        try:
            return await claim.hold_through(asyncio.to_thread(frame_series_statistics_table, frame))
        except (pa.ArrowException, FrameError, ValueError, TypeError) as exc:
            raise StatisticsUnusableError(
                f"the per-series statistics of {named} do not compute: {exc}"
            ) from exc


async def default_label_refs(retrieved: Retrieved, cells: Sequence[Cell]) -> Mapping[Cell, str]:
    """The names of `cells` of `retrieved`: `execute_approved_plan`'s default `label_refs`.

    The graph names them (`data_mcp.upstream.nodes.describe_nodes`): a breakdown cell takes
    the label of a code of its own axis, as the figures name it
    (`common.reading.breakdown_labels.code_label`), and any other cell its node's label.
    In a calculation, the label its rows give a breakdown cell comes first (`_row_labels`):
    a code whose row stands beside those of the codes below it holds the amounts recorded on
    the code itself ("education, not split further"), where the graph names the whole. A code
    the graph does not hold takes that label alone."""
    nodes, stated = await asyncio.gather(
        describe_nodes(list(dict.fromkeys(dcid for _, dcid in cells))),
        _row_labels(retrieved, cells),
    )
    labels: dict[Cell, str] = {}
    for role, dcid in cells:
        node = nodes.get(dcid)
        if node is None or isinstance(node, NotHeldEntry):
            # A code the graph does not hold takes the name its rows give.
            label = stated.get((role, dcid))
        elif (axis := breakdown_axis(role)) is not None:
            label = code_label(
                node.model_dump(mode="json"), axis=axis, stated=stated.get((role, dcid))
            )
        else:
            label = getattr(node, "label", None)
        if label:
            labels[role, dcid] = label
    return labels


async def _row_labels(retrieved: Retrieved, cells: Sequence[Cell]) -> Mapping[Cell, str]:
    """The label the rows of `retrieved`, a calculation, give each breakdown cell of
    `cells` (`data_mcp.upstream.row_labels.read_row_labels`). None for a stored dataset,
    where each code's row holds its whole amount, and none where the rows' file cannot be
    read, so the graph's names stand."""
    columns = {role for role, _ in cells if breakdown_axis(role) is not None}
    if retrieved.derived is None or not columns:
        return {}
    ref = retrieved.version_ref
    try:
        labels = await read_row_labels(
            ref, columns=columns, deadline=CallDeadline.after(ROW_LABELS_ALLOWANCE_S)
        )
    except (VersionUnread, UpstreamError, pa.ArrowException) as exc:
        logger.warning(
            "executor: could not read the row labels of %s/%s: %r",
            ref.spec_id,
            ref.content_version,
            exc,
        )
        return {}
    return {(role, bare_dcid(value)): label for (role, value), label in labels.items()}


async def no_label_refs(retrieved: Retrieved, cells: Sequence[Cell]) -> Mapping[Cell, str]:
    """The `LabelRefs` that names nothing, for a read no answer is written from
    (`read_anchors`) and a caller that makes no upstream call."""
    del retrieved, cells
    return {}
