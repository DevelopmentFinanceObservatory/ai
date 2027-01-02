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

# Subtracted from what remains of the step's budget, so the evidence check's read expires before the
# step does. `asyncio.timeout` converts a cancellation only for the context whose deadline fired, so
# two deadlines at one instant could reach `_check_evidence` as a bare `CancelledError`.
EVIDENCE_DEADLINE_MARGIN_S = 1.0

# Two requests of `describe_nodes`' 50.
LABELLED_REFS = 100

# Past it the series stay unlabelled.
LABEL_ALLOWANCE_S = 5.0

# The part of `LABEL_ALLOWANCE_S` a read of the rows' labels may take, so the graph's names stand
# where it runs late.
ROW_LABELS_ALLOWANCE_S = 4.0

RESULT_RECEIVED = "Result received; checking it"


class StatisticsUnreachableError(Exception):
    """A retrieval's per-series statistics could not be read this time, which a later try can get
    past.
    """


class StatisticsUnusableError(Exception):
    """A retrieval's per-series statistics cannot be read or trusted, through no fault of what the
    user asked for.
    """


def every_cancel_ends_run() -> bool:
    return True


async def default_fetch_series_stats(retrieved: Retrieved) -> pa.Table | None:
    """The statistics of a version's frame, or an empty table for a version with no rows, which
    `series_issues` reads as `STATISTICS_UNAVAILABLE`.

    Raises:
        StatisticsUnreachableError: The frame could not be read this time.
        StatisticsUnusableError: The frame's statistics cannot be read.
    """
    if retrieved.version.coverage.rows == 0:
        return SERIES_STATISTICS_ARROW_SCHEMA.empty_table()
    return await frame_series_statistics(retrieved)


async def frame_series_statistics(retrieved: Retrieved) -> pa.Table:
    """The per-series statistics of the frame `retrieved.frame_ref` names, read back from the store
    under a claim on the row budget.

    Raises:
        StatisticsUnreachableError: The store failed, the deadline passed, or the row
            budget has no room for the frame this time.
        StatisticsUnusableError: The frame is missing, fails its checks, has expired,
            does not compute, or has more rows than the row budget ever admits.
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
    """The names of `cells`: a breakdown cell takes its code's label, any other its node's.

    In a calculation the label the rows give a breakdown cell comes first: a code whose row stands
    beside those of the codes below it has the amounts recorded on the code itself ("education, not
    split further"), where the graph names the whole.
    """
    nodes, stated = await asyncio.gather(
        describe_nodes(list(dict.fromkeys(dcid for _, dcid in cells))),
        _row_labels(retrieved, cells),
    )
    labels: dict[Cell, str] = {}
    for role, dcid in cells:
        node = nodes.get(dcid)
        if node is None or isinstance(node, NotHeldEntry):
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
    """The label the rows of a calculation give each breakdown cell of `cells`. None for a stored
    dataset, where each code's row has its whole amount, and none where the rows' file cannot be
    read.
    """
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
    del retrieved, cells
    return {}
