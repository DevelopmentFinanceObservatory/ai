"""Validate verb op-specs and select how a calculation runs.

Native calls compute a derived dataset over `/v2` frames. The reply contains the
verb result, its digest with Graph cell labels, and its available moves. Rollback
calls use the tree runner in `analysis_mcp.runner.legacy.pipeline`.
"""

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
from analysis_mcp.runner.frames import LegacyFrames, V2Frames, analysis_frames

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Sequence

    from dfo_analysis_engine.vocabulary.place_type import PlaceLevel

    from analysis_mcp.opspec.identity import OpSpecVariant

logger = logging.getLogger(__name__)


def build_op_spec_or_refusal[T: BaseModel](build: Callable[[], T]) -> T | ToolResult:
    """Call `build` -- a verb's own op-spec constructor, bound to its
    already-parsed parameters -- catching the `pydantic.ValidationError`
    every verb maps to the identical `op_spec_invalid` refusal. `resolve_anchor`
    builds its request model through it for the same refusal.
    """
    try:
        return build()
    except ValidationError as exc:
        return to_tool_result(ToolRefusal.op_spec_invalid(detail=_render_validation_errors(exc)))


_MAX_RENDERED_INPUT_CHARS = 80


def _render_validation_errors(exc: ValidationError) -> str:
    """One line per error in `exc`, each carrying the dotted field location
    and the message, plus the offending input when its own repr is short
    enough to stay readable. Pydantic's own `ValidationError.__str__` also
    prepends a "N validation errors for `<ClassName>`" header naming the
    internal model class and appends a link to pydantic's own error-code
    docs per error -- neither belongs in a refusal a caller reads, so this
    renders the errors itself instead of calling that method.
    """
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
    """The seconds the call's deadline leaves once `reserve_s` is kept back, or `None`
    for a call with no deadline (`common.service.call_limit.current_call_deadline`)."""
    deadline = current_call_deadline()
    return None if deadline is None else deadline.remaining() - reserve_s


async def _by_deadline[T](work: Awaitable[T], *, reserve_s: float, missed: T, what: str) -> T:
    """What `work` answers when it ends with `reserve_s` of the call's deadline still left,
    else `missed`, logging that `what` was cut short. A call with no deadline waits for
    `work`, and a `TimeoutError` of `work`'s own propagates."""
    limit = asyncio.timeout(_seconds_left(reserve_s))
    try:
        async with limit:
            return await work
    except TimeoutError:
        if not limit.expired():
            raise
        logger.warning("%s cut short by the call's deadline", what)
        return missed


# How long before the call's deadline the cell label read must end, so its own deadline
# fires before `_by_deadline`'s and the batches that answered keep their labels. Leaving
# the task group and building the labels takes well under a millisecond; 0.1 s also
# covers the loop running late on a busy instance.
_LABELS_BEFORE_DEADLINE_S = 0.1


def _label_deadline_at() -> float:
    """The instant, on the running loop's clock, by which the cell label read ends:
    `LABELS_READ_DEADLINE_S` from now, or `_LABELS_BEFORE_DEADLINE_S` before the call's
    deadline when that is sooner. The call's deadline runs on its own clock, so the time
    it leaves is measured now and added to the loop's."""
    read_s = LABELS_READ_DEADLINE_S
    left = _seconds_left(_LABELS_BEFORE_DEADLINE_S)
    if left is not None:
        read_s = min(read_s, left)
    return asyncio.get_running_loop().time() + read_s


async def run_on_runner(
    op_spec: OpSpecVariant,
    *,
    anchor_key: str | None = None,
    place_level: PlaceLevel | None = None,
    newest: Collection[str] = (),
    follows_tree: bool = False,
    rebuild_lost_frames: bool = False,
    refine: Callable[[ToolRefusal], ToolRefusal] | None = None,
) -> ToolResult:
    """Read the frame verdicts once per call, including any rollback retries."""
    with lookups_for_call():
        frames = await analysis_frames(op_spec, newest=newest)
        if isinstance(frames, ToolRefusal):
            return to_tool_result(frames)
        if isinstance(frames, V2Frames):
            return await _run_on_versions(op_spec, frames, place_level=place_level, refine=refine)

        from analysis_mcp.runner.legacy.pipeline import run_on_tree  # noqa: PLC0415 -- rollback only

        return await run_on_tree(
            op_spec,
            anchor_key=anchor_key,
            place_level=place_level,
            newest=newest,
            follows_tree=follows_tree,
            rebuild_lost_frames=rebuild_lost_frames,
            refine=refine,
        )


def _derive_deadline(apis: DerivedApis) -> CallDeadline:
    """The deadline of a derived dataset: `apis`' own, or the caller's where that is sooner."""
    left = _seconds_left(LABELS_READ_DEADLINE_S)
    return CallDeadline.after(apis.timeout_s if left is None else min(left, apis.timeout_s))


async def run_calculation(steps: Sequence[VerbStep]) -> ToolResult:
    """The reply of `calculate`: the last of `steps`, computed with the others, whose results
    it reads by their `ref`, as one derived dataset."""
    results = [step.ref for step in steps]
    versions: dict[tuple[str, str], Read] = {}
    legacy: LegacyFrames | None = None
    with lookups_for_call():
        placed = await together(
            analysis_frames(step.op_spec, newest=(), results=results) for step in steps
        )
    for frames in placed:
        if isinstance(frames, ToolRefusal):
            return to_tool_result(frames)
        if isinstance(frames, LegacyFrames):
            legacy = legacy or frames
        else:
            versions |= frames.versions
    if not versions:
        return to_tool_result(
            ToolRefusal.op_spec_invalid(detail="the calls read no frame of a /v2 dataset")
        )
    if legacy is not None:
        return to_tool_result(
            ToolRefusal.frames_of_two_kinds(spec_id=legacy.first.spec_id, bare=False)
        )
    *under, last = steps
    return await _run_on_versions(
        last.op_spec,
        V2Frames(versions=versions),
        place_level=last.place_level,
        refine=None,
        under=under,
    )


async def _run_on_versions(
    op_spec: OpSpecVariant,
    frames: V2Frames,
    *,
    place_level: PlaceLevel | None,
    refine: Callable[[ToolRefusal], ToolRefusal] | None,
    under: Sequence[VerbStep] = (),
) -> ToolResult:
    """The reply of `op_spec` over `/v2` frames, computed with `under` as one derived dataset
    (`analysis_mcp.derive.run.run_derived`), in the form a runner reply has. An anchor
    record is not read: the derive counts its relative years from its own data."""
    apis = derived_apis_holder.get()
    deadline = _derive_deadline(apis)
    answer = await run_derived(
        op_spec,
        versions=frames.versions,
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
    meta = moves_meta(
        FrameFacts(
            frame_ref=answer.ref,
            rows=answer.result.rows,
            move_facts=None,
            kept_by_limit=answer.kept_by_limit,
        ),
        digest=unlabelled,
    )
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
    for (spec_id, _), source in frames.versions.items():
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
    """The labels of `cells`, those read before the call's deadline."""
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
    """How the request asks the digest to print its lists: Studio's in-process verb
    calls send `DIGEST_LISTS_META_KEY` (`harness.agents.host.surface.digest_lists_meta`);
    `None` for any other call, which prints every list whole."""
    if not in_process_call():
        return None
    return DigestLists.of((call_meta() or {}).get(DIGEST_LISTS_META_KEY))
