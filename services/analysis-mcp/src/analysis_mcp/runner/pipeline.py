from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import lookups_for_call
from common.mcp.meta_keys import (
    CARRIED_COLUMNS_META_KEY,
    DIGEST_LIST_LINES_META_KEY,
    DIGEST_LISTS_META_KEY,
    LATEST_YEAR_META_KEY,
    RESULT_CAVEATS_META_KEY,
)
from common.moves.rules import FrameFacts, moves_meta
from common.reading.breakdown_labels import (
    LABELS_READ_DEADLINE_S,
    NO_LABELS,
    Cell,
    CellLabels,
    entity_role_columns,
    label_cells,
)
from common.service.call_limit import CallDeadline, current_call_deadline
from common.service.supplied_call import in_process_call
from common.telemetry.mcp_middleware import call_meta
from fastmcp.tools import ToolResult
from pydantic import BaseModel, ValidationError

from analysis_mcp.derive.compile import VerbStep
from analysis_mcp.derive.run import Read, SavedRead, run_derived
from analysis_mcp.derive.sources import DerivedApis, derived_apis_holder, together
from analysis_mcp.digest.shared import DigestLists, listing, stating_caveats
from analysis_mcp.errors.refusal import ToolRefusal, to_tool_result
from analysis_mcp.runner.derived import DerivedUnread, read_graph_nodes
from analysis_mcp.runner.frames import Reads, analysis_frames

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Sequence

    from dfo_analysis_engine.vocabulary.place_type import PlaceLevel

    from analysis_mcp.opspec.identity import OpSpecVariant

logger = logging.getLogger(__name__)


def build_op_spec_or_refusal[T: BaseModel](build: Callable[[], T]) -> T | ToolResult:
    try:
        return build()
    except ValidationError as exc:
        return to_tool_result(ToolRefusal.op_spec_invalid(detail=_render_validation_errors(exc)))


_MAX_RENDERED_INPUT_CHARS = 80


def _render_validation_errors(exc: ValidationError) -> str:
    """Without the model class name and documentation links that `ValidationError.__str__` adds."""
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        line = f"{location}: {error['msg']}"
        if "input" in error:
            rendered_input = repr(error["input"])
            if len(rendered_input) <= _MAX_RENDERED_INPUT_CHARS:
                line = f"{line} (got {rendered_input})"
        lines.append(line)
    return "\n".join(lines)


def _seconds_left(reserve_s: float = 0.0) -> float | None:
    """`None` for a call with no deadline."""
    deadline = current_call_deadline()
    return None if deadline is None else deadline.remaining() - reserve_s


async def _by_deadline[T](work: Awaitable[T], *, reserve_s: float, missed: T, what: str) -> T:
    """`missed` when `work` does not end with `reserve_s` of the call's deadline left. A
    `TimeoutError` that `work` raises propagates.
    """
    limit = asyncio.timeout(_seconds_left(reserve_s))
    try:
        async with limit:
            return await work
    except TimeoutError:
        if not limit.expired():
            raise
        logger.warning("%s cut short by the call's deadline", what)
        return missed


# The label read must end before the call's deadline, so its deadline fires before `_by_deadline`'s
# and the batches that answered keep their labels. The margin covers the loop running late on a busy
# instance.
_LABELS_BEFORE_DEADLINE_S = 0.1


def _label_deadline_at() -> float:
    """On the running loop's clock. The call's deadline runs on another one, so the time it leaves
    is measured now and added to the loop's.
    """
    read_s = LABELS_READ_DEADLINE_S
    left = _seconds_left(_LABELS_BEFORE_DEADLINE_S)
    if left is not None:
        read_s = min(read_s, left)
    return asyncio.get_running_loop().time() + read_s


async def run_on_runner(
    op_spec: OpSpecVariant,
    *,
    place_level: PlaceLevel | None = None,
    newest: Collection[str] = (),
    refine: Callable[[ToolRefusal], ToolRefusal] | None = None,
) -> ToolResult:
    with lookups_for_call():
        frames = await analysis_frames(op_spec, newest=newest)
        if isinstance(frames, ToolRefusal):
            return to_tool_result(frames)
        return await _run_on_versions(op_spec, frames, place_level=place_level, refine=refine)


def _derive_deadline(apis: DerivedApis) -> CallDeadline:
    left = _seconds_left(LABELS_READ_DEADLINE_S)
    return CallDeadline.after(apis.timeout_s if left is None else min(left, apis.timeout_s))


async def run_calculation(steps: Sequence[VerbStep]) -> ToolResult:
    """The reply of the last of `steps`, computed with the others as one derived dataset."""
    results = [step.ref for step in steps]
    versions: dict[tuple[str, str], Read] = {}
    with lookups_for_call():
        placed = await together(
            analysis_frames(step.op_spec, newest=(), results=results) for step in steps
        )
    for frames in placed:
        if isinstance(frames, ToolRefusal):
            return to_tool_result(frames)
        versions |= frames
    if not versions:
        return to_tool_result(
            ToolRefusal.op_spec_invalid(detail="the calls read no frame of a /v2 dataset")
        )
    *under, last = steps
    return await _run_on_versions(
        last.op_spec,
        versions,
        place_level=last.place_level,
        refine=None,
        under=under,
    )


async def _run_on_versions(
    op_spec: OpSpecVariant,
    versions: Reads,
    *,
    place_level: PlaceLevel | None,
    refine: Callable[[ToolRefusal], ToolRefusal] | None,
    under: Sequence[VerbStep] = (),
) -> ToolResult:
    apis = derived_apis_holder.get()
    deadline = _derive_deadline(apis)
    answer = await run_derived(
        op_spec,
        versions=versions,
        place_level=place_level,
        apis=apis,
        deadline=deadline,
        under=under,
    )
    if isinstance(answer, ToolRefusal):
        return to_tool_result(answer if refine is None else refine(answer))
    lists = _digest_lists()
    with stating_caveats(), listing(lists):
        unlabelled = answer.digest()
    meta = moves_meta(FrameFacts(frame_ref=answer.ref, rows=answer.result.rows), digest=unlabelled)
    labels = await _read_labels(answer.cells)
    answer = answer.stating_one_year(labels)
    with stating_caveats() as caveats, listing(lists):
        digest, list_lines = answer.written(labels)
    if caveats:
        meta = {**meta, RESULT_CAVEATS_META_KEY: list(caveats)}
    if answer.carried:
        meta = {**meta, CARRIED_COLUMNS_META_KEY: list(answer.carried)}
    if (latest := answer.version.resolved_periods) is not None and latest.period is not None:
        meta = {**meta, LATEST_YEAR_META_KEY: {"period": latest.period, "rule": latest.rule}}
    sentences = []
    for (spec_id, _), source in versions.items():
        if isinstance(source, FrameRef | SavedRead):
            continue
        canonical = source["id"]
        if (read := answer.read_version(canonical)) is not None:
            if canonical == spec_id:
                sentences.append(f"{spec_id} was read at its newest version, {read}.")
            else:
                sentences.append(
                    f"{spec_id} was read at its newest version as {canonical}, {read}."
                )
    # The sentences are one line, with a blank one after it.
    ahead = 2 if sentences else 0
    meta = {
        **meta,
        DIGEST_LIST_LINES_META_KEY: [[start + ahead, end + ahead] for start, end in list_lines],
    }
    return ToolResult(
        content="\n\n".join([" ".join(sentences), digest]) if sentences else digest,
        structured_content=answer.result.model_dump(mode="json"),
        is_error=False,
        meta=meta,
    )


async def _read_labels(cells: Sequence[Cell]) -> CellLabels:
    return await _by_deadline(
        label_cells(
            cells,
            read_nodes=read_graph_nodes,
            entity_columns=entity_role_columns(column for column, _ in cells),
            expected=(DerivedUnread,),
            deadline_at=_label_deadline_at(),
        ),
        reserve_s=0.0,
        missed=NO_LABELS,
        what="reading the cell labels",
    )


def _digest_lists() -> DigestLists | None:
    """`None` prints every list whole. Studio's in-process verb calls send the key."""
    if not in_process_call():
        return None
    return DigestLists.of((call_meta() or {}).get(DIGEST_LISTS_META_KEY))
