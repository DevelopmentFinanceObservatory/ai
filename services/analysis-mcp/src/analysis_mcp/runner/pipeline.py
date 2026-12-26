"""The shared tail of every registered verb tool: turning a verb's own
already-parsed parameters into a validated op-spec (`build_op_spec_or_refusal`),
and computing it on dfo-apis' analysis runner (`run_on_runner`).

The registered tools (`verbs`) compute in dfo-apis' analysis runner.
`run_on_runner` sends a validated op-spec as a one-node tree
(`analysis_mcp.runner.legacy.tree.verb_tree`) and turns the runner's summary into the reply, its
`VerbResult` and its digest (`digest.render_summary_digest`), whose breakdown
cells, and place and party cells, read as their labels
(`common.reading.breakdown_labels`), read from the graph nodes of the cells the digest names
(`digest.digest_cells`), whether a cell sits in the result's own role columns or in a
parameter such as a compare's sides. A digest with no cell labelled is rendered once.
A filter's digest lists its predicates in the caller's order (`in_callers_order`).

A call over `/v2` frames (`analysis_mcp.runner.frames.analysis_frames`) sends the runner nothing. It is
computed as one derived dataset and answers in the same form (`_run_on_versions`), and
nothing below concerns it: dfo-apis builds a version it no longer holds again.

On a public call (`rebuild_lost_frames`), a call or a replay refused with a code the same
request can get past (`common.mcp.refusal.REPOST_RECOVERS_CODES`, the upstream refreshing under
the read) is sent once more when a send as long as the first, and the work after it, still
ends before the call's deadline, which the combined server starts for an outside client
(`common.service.call_limit.current_call_deadline`). A second such refusal, or one with too little
time left, answers the call as the runner wrote it (`_sent_again_once`). A frame the runner
does not hold (`ToolRefusal.lost_frames`) is rebuilt and the call sent again: a `spec_`
frame as the Spec root that fetches it at its newest version in its recorded rendering
(`analysis_mcp.runner.legacy.tree.spec_root`), an `ops_` frame as the pair the runner computes from its
stored recipe on current data (`analysis_mcp.runner.legacy.client.replay_derived`). The runner names one
lost dataset per refusal, so a call over two lost datasets is sent again once per side,
at most once per distinct frame argument. A `spec_` frame whose rendering cannot be
established refuses as `spec_root` says. A replay the runner cannot run
yet refuses with its own delay. When any other replay fails, the call refuses with
the lost-frame refusal and the sentence that says so (`ToolRefusal.not_rebuilt`). The
call sent again keeps its own refusal, and gains that sentence only when it names a
frame still lost.
The frame each bare `spec_id` and each fetched-again `spec_` frame was read as is
recorded as its mint record (`analysis_mcp.runner.legacy.tree.record_spec_reads`), and the digest
opens with a sentence naming that frame's pair, and one naming the pair each rebuilt
frame was read as when it moved, since a replay can mint a new `ops_` id. A fetched-again
`spec_` frame whose read went unrecorded, as when the call's deadline cuts the record step
short, is named fetched again with no new pair.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import lookups_for_call
from common.materialisation.rendering import RECORD_WRITE_TIMEOUT_S
from common.mcp.meta_keys import (
    CARRIED_COLUMNS_META_KEY,
    DIGEST_LIST_LINES_META_KEY,
    DIGEST_LISTS_META_KEY,
    LATEST_YEAR_META_KEY,
    RESULT_CAVEATS_META_KEY,
)
from common.mcp.refusal import REPOST_RECOVERS_CODES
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
from analysis_mcp.digest.header import digest_cells, render_summary_digest, stating_one_year
from analysis_mcp.digest.shared import DigestLists, listing, stating_caveats
from analysis_mcp.errors.codes import ToolErrorCode
from analysis_mcp.errors.refusal import ToolRefusal, to_tool_result
from analysis_mcp.runner.derived import DerivedUnread, read_graph_nodes
from analysis_mcp.runner.frames import LegacyFrames, V2Frames, analysis_frames, newest_ref
from analysis_mcp.summary.checks import VerbSummary
from analysis_mcp.summary.output_shape import output_shape

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

    from dfo_analysis_engine.vocabulary.place_type import PlaceLevel

    from analysis_mcp.opspec.identity import OpSpecVariant
    from analysis_mcp.runner.legacy.client import Pair
    from analysis_mcp.runner.legacy.tree import Tree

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


@dataclass(frozen=True, kw_only=True)
class _Rebuilt:
    """A lost frame `ref` and the root `node` that stands for it."""

    ref: FrameRef
    node: dict[str, Any]


def _transient(refusal: ToolRefusal) -> bool:
    """Whether `refusal` is a busy, still-building or failing service's, which the same
    call outlives."""
    return refusal.code is ToolErrorCode.SERVICE_UNAVAILABLE or refusal.retry_after_s is not None


# What a call does once the runner answers it: store the mint records of the Spec frames
# it read (`analysis_mcp.runner.legacy.tree.record_spec_reads`) and read the labels of its cells
# (`common.reading.breakdown_labels.label_cells`), each under its own bound. Both run inside the
# call's deadline too (`_by_deadline`), so this is all the time they take.
_AFTER_ANSWER_S = RECORD_WRITE_TIMEOUT_S + LABELS_READ_DEADLINE_S


def _now() -> float:
    """The time on the clock of the call's deadline (`common.service.call_limit`), or on the
    monotonic clock for a call with none."""
    deadline = current_call_deadline()
    return deadline.clock() if deadline is not None else time.monotonic()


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


def _time_for(seconds: float) -> bool:
    """Whether `seconds` of work still ends before the call's deadline, which a call from
    an outside client has (`common.service.call_limit.current_call_deadline`). A call with no
    deadline has time for any."""
    deadline = current_call_deadline()
    return deadline is None or deadline.remaining() >= seconds


async def _sent_again_once[T](
    send: Callable[[], Awaitable[T | ToolRefusal]], *, reserve_s: float
) -> T | ToolRefusal:
    """What `send` answers, sent once more at once when it refuses with a code the same
    request can get past (`common.mcp.refusal.REPOST_RECOVERS_CODES`) and a send as long as
    the first, followed by `reserve_s` of the work after it, still ends before the
    call's deadline (`_time_for`). The second send runs until `reserve_s` before that
    deadline; one that runs longer, a second refusal, or too little time left answers
    the first refusal or the second as it stands."""
    started = _now()
    answer = await send()
    if not (isinstance(answer, ToolRefusal) and answer.code in REPOST_RECOVERS_CODES):
        return answer
    if not _time_for(_now() - started + reserve_s):
        return answer
    return await _by_deadline(
        send(), reserve_s=reserve_s, missed=answer, what="the second send of a refreshed call"
    )


async def _rebuilt(
    ref: FrameRef, *, lost: ToolRefusal, default_enrichment: bool, reserve_s: float
) -> _Rebuilt | ToolRefusal:
    """The root that rebuilds `ref`, which the refusal `lost` names, or the refusal the
    call answers when no root can. A replay is sent once more when it leaves `reserve_s`
    for the call sent after it (`_sent_again_once`)."""
    from analysis_mcp.runner.legacy.client import replay_derived  # noqa: PLC0415 -- load the legacy reader only on its own path
    from analysis_mcp.runner.legacy.tree import spec_root  # noqa: PLC0415 -- load the legacy reader only on its own path

    if ref.spec_id.startswith("ops_"):
        replayed = await _sent_again_once(lambda: replay_derived(ref), reserve_s=reserve_s)
        if isinstance(replayed, ToolRefusal):
            if replayed.code in REPOST_RECOVERS_CODES or _transient(replayed):
                return replayed
            return lost.not_rebuilt()
        return _Rebuilt(ref=ref, node=replayed.model_dump())
    root = await spec_root(ref, default_enrichment=default_enrichment)
    return root if isinstance(root, ToolRefusal) else _Rebuilt(ref=ref, node=root)


def _pairs(frames: tuple[FrameRef, ...]) -> str:
    """Each frame as the `spec_id` and `content_version` a later call names it by."""
    return "; ".join(f"{frame.spec_id}, {frame.content_version}" for frame in frames)


def _rebuilt_sentence(rebuilt: _Rebuilt, read: Mapping[str, tuple[FrameRef, ...]]) -> str | None:
    """The sentence naming a rebuilt frame's old pair and its new one, `None` when its
    pair did not move. A `spec_` frame whose read went unrecorded is named fetched again
    with no new pair."""
    ref = rebuilt.ref
    if "content_version" in rebuilt.node:
        now = (FrameRef.model_validate(rebuilt.node),)
        how = "computed again from its recipe on current data"
    else:
        now = read.get(ref.spec_id, ())
        how = "fetched again at its newest version"
    if now == (ref,):
        return None
    lost = f"The frame {ref.spec_id}, {ref.content_version} was no longer held, so it was {how}"
    return f"{lost}: {_pairs(now)} in place of {ref.content_version}." if now else f"{lost}."


def _newest_sentence(spec_id: str, read: Mapping[str, tuple[FrameRef, ...]]) -> str:
    """The sentence naming the frame a bare `spec_id` was read as."""
    if not (frames := read.get(spec_id)):
        return f"{spec_id} was read at its newest version."
    return f"{spec_id} was read at its newest version as {_pairs(frames)}."


def _frame_count(op_spec: OpSpecVariant) -> int:
    """How many distinct frames `op_spec`'s frame arguments name."""
    return len(
        {
            (value.spec_id, value.content_version)
            for _, value in op_spec
            if isinstance(value, FrameRef)
        }
    )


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
    """`_run_on_runner`, reading each frame's record lookup once for the call
    (`common.materialisation.records.record_verdict.lookups_for_call`), so a rebuild or a call sent again
    reads the verdict the first send read."""
    with lookups_for_call():
        return await _run_on_runner(
            op_spec,
            anchor_key=anchor_key,
            place_level=place_level,
            newest=newest,
            follows_tree=follows_tree,
            rebuild_lost_frames=rebuild_lost_frames,
            refine=refine,
        )


async def _run_on_runner(
    op_spec: OpSpecVariant,
    *,
    anchor_key: str | None,
    place_level: PlaceLevel | None,
    newest: Collection[str],
    follows_tree: bool,
    rebuild_lost_frames: bool,
    refine: Callable[[ToolRefusal], ToolRefusal] | None,
) -> ToolResult:
    """The reply every registered verb returns for `op_spec`, computed by the runner.
    A rolling call's `anchor_key` sends the roots of its anchor record beside the
    tree (`analysis_mcp.runner.legacy.tree.verb_tree`), and its answer is checked against them
    (`analysis_mcp.runner.legacy.client.run_tree`). `place_level` filters each input to that level
    first. `follows_tree` lets a derived input's rolling years follow the call's
    tree (`run_tree`). `newest` are the Specs passed as bare `spec_id`s, held in
    `op_spec` under `analysis_mcp.runner.legacy.tree.newest_ref` and read at their newest version. With
    `rebuild_lost_frames`, the public server's, a lost frame is rebuilt and a call the
    upstream refreshed under is sent once more (see the module docstring). Without it,
    the runner's refusal is returned as it stands, and the harness decides whether to
    send the step again.
    `refine`, when given, rewrites a runner refusal before it is returned.

    `structured_content` is the summary's `VerbResult` fields and `content` the
    digest rendered from its facts. `_meta` names
    the moves of the result's frame (`_moves_meta`), which `run_steps` renders as a
    returned step's `Next:` line. A frame
    the tree cannot name, and every runner refusal, comes back as its refusal
    (`analysis_mcp.runner.legacy.client`).
    """
    frames = await analysis_frames(op_spec, newest=newest)
    if isinstance(frames, ToolRefusal):
        return to_tool_result(frames)
    if isinstance(frames, V2Frames):
        return await _run_on_versions(op_spec, frames, place_level=place_level, refine=refine)
    from analysis_mcp.runner.legacy.client import run_tree  # noqa: PLC0415 -- load the legacy reader only on its own path
    from analysis_mcp.runner.legacy.tree import record_spec_reads, verb_tree  # noqa: PLC0415 -- load the legacy reader only on its own path

    replaced: dict[Pair, dict[str, Any]] = {
        (spec_id, newest_ref(spec_id).content_version): {"spec_id": spec_id} for spec_id in newest
    }
    sent: Tree | None = None
    # How long the last send to the runner took.
    took = 0.0

    async def run() -> VerbSummary | ToolRefusal:
        nonlocal took
        started = _now()
        try:
            return await compute()
        finally:
            took = _now() - started

    async def compute() -> VerbSummary | ToolRefusal:
        nonlocal sent
        # Only the public server sets `follows_tree`.
        tree = await verb_tree(
            op_spec,
            anchor_key=anchor_key,
            place_level=place_level,
            replaced=replaced,
            default_enrichment=follows_tree,
        )
        if isinstance(tree, ToolRefusal):
            return tree
        sent = tree
        return await run_tree(
            tree.node,
            anchor=tree.anchor,
            refs_by_root=tree.refs_by_root,
            refs_by_pin=tree.refs_by_pin,
            spec_roots=tree.spec_roots,
            follows_tree=follows_tree,
        )

    async def send() -> VerbSummary | ToolRefusal:
        return await (
            _sent_again_once(run, reserve_s=_AFTER_ANSWER_S) if rebuild_lost_frames else run()
        )

    answer = await send()
    rebuilt: dict[Pair, _Rebuilt] = {}
    lost: ToolRefusal | None = None
    rebuilds = _frame_count(op_spec) if rebuild_lost_frames else 0
    while isinstance(answer, ToolRefusal) and len(rebuilt) < rebuilds:
        fresh = {
            pair: ref
            for ref in answer.lost_frames
            if (pair := (ref.spec_id, ref.content_version)) not in rebuilt
        }
        if not fresh:
            break
        lost = answer
        for pair, ref in fresh.items():
            # The call is sent again after the rebuild, and may take as long again.
            root = await _rebuilt(
                ref,
                lost=lost,
                default_enrichment=follows_tree,
                reserve_s=took + _AFTER_ANSWER_S,
            )
            if isinstance(root, ToolRefusal):
                return to_tool_result(root)
            rebuilt[pair] = root
            replaced[pair] = root.node
        answer = await send()
    if isinstance(answer, ToolRefusal):
        if lost is not None and answer.lost_frames:
            return to_tool_result(answer.not_rebuilt())
        return to_tool_result(answer if refine is None else refine(answer))
    answer = in_callers_order(answer, op_spec)
    lists = _digest_lists()
    with stating_caveats() as caveats, listing(lists):
        digest, cells = digest_cells(answer)
    # The moves carry the digest as it stands before the labels and sentences, which Jev
    # reads.
    meta = _moves_meta(answer, digest=digest)
    # A Spec read left unrecorded costs its sentence and a later call's record, not the
    # answer, so the records give way to the label read and the label read to the deadline.
    read = (
        await _by_deadline(
            record_spec_reads(
                FrameRef(spec_id=answer.spec_id, content_version=answer.content_version),
                sent.node,
            ),
            reserve_s=LABELS_READ_DEADLINE_S,
            missed={},
            what="recording the Spec reads",
        )
        if sent is not None and sent.spec_roots
        else {}
    )
    sentences = [
        sentence
        for sentence in (
            *(_newest_sentence(spec_id, read) for spec_id in newest),
            *(_rebuilt_sentence(root, read) for root in rebuilt.values()),
        )
        if sentence is not None
    ]
    labels = await _read_labels(cells)
    answer = stating_one_year(answer, labels=labels)
    if labels.labels:
        with stating_caveats() as caveats, listing(lists):
            digest = render_summary_digest(answer, labels=labels, decided=True)
    if caveats:
        meta = {**(meta or {}), RESULT_CAVEATS_META_KEY: list(caveats)}
    content = "\n\n".join([" ".join(sentences), digest]) if sentences else digest
    return ToolResult(
        content=content,
        structured_content=answer.verb_result().model_dump(mode="json"),
        is_error=False,
        meta=meta,
    )


def _derive_deadline(apis: DerivedApis) -> CallDeadline:
    """The deadline of a derived dataset: `apis`' own, or the caller's where that is sooner."""
    left = _seconds_left(LABELS_READ_DEADLINE_S)
    return CallDeadline.after(apis.timeout_s if left is None else min(left, apis.timeout_s))


async def run_calculation(steps: Sequence[VerbStep]) -> ToolResult:
    """The reply of `calculate`: the last of `steps`, computed with the others, whose results
    it reads by their `ref`, as one derived dataset."""
    results = [step.ref for step in steps]
    versions: dict[Pair, Read] = {}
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


def in_callers_order(answer: VerbSummary, op_spec: OpSpecVariant) -> VerbSummary:
    """`answer` with a filter's predicates in the order the caller stated them, for the
    digest alone. The runner states the canonical predicates, each `category_match`'s
    values sorted (`analysis_mcp.opspec.identity`), which the frame's identity and every
    cache keep; a heading listing "Germany, Gavi or IDA" in dcid order reads as a
    reordering of what was asked. Each canonical predicate takes the place of one
    caller's predicate, matched one to one: first the caller's predicate it restates,
    any list in either order, then the first unmatched one on its kind and column, so
    two thresholds on one column keep the order they were asked in. A `category_match`
    takes the caller's order of the same values; a predicate the caller's list does not
    match keeps its own."""
    predicates = answer.parameters.get("predicates")
    stated = getattr(op_spec, "predicates", None)
    if not predicates or not stated:
        return answer
    asked = [predicate.model_dump(mode="json") for predicate in stated]

    def held(predicate: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: sorted(value, key=repr) if isinstance(value, list) else value
            for key, value in predicate.items()
            if value is not None
        }

    def rolling_offset(predicate: Mapping[str, Any]) -> tuple[Any, Any] | None:
        reference = predicate.get("rolling") or predicate.get("value")
        if not isinstance(reference, dict) or "offset" not in reference:
            return None
        return reference.get("anchor"), reference["offset"]

    def same_rolling(predicate: Mapping[str, Any], own: Mapping[str, Any]) -> bool:
        reference = rolling_offset(predicate)
        return (
            reference is not None
            and (predicate.get("kind"), predicate.get("column"), predicate.get("op"))
            == (own["kind"], own.get("column"), own.get("op"))
            and reference == rolling_offset(own)
        )

    def same_place(predicate: Mapping[str, Any], own: Mapping[str, Any]) -> bool:
        return (predicate.get("kind"), predicate.get("column")) == (own["kind"], own.get("column"))

    unmatched = list(range(len(asked)))
    places: dict[int, int] = {}
    for matches in (
        lambda predicate, own: held(predicate) == held(own),
        same_rolling,
        same_place,
    ):
        for index, predicate in enumerate(predicates):
            if index in places:
                continue
            at = next((at for at in unmatched if matches(predicate, asked[at])), None)
            if at is not None:
                places[index] = at
                unmatched.remove(at)

    def values(index: int) -> dict[str, Any]:
        predicate = predicates[index]
        own = asked[places[index]] if index in places else None
        held_values = predicate.get("values")
        if (
            own is None
            or not isinstance(held_values, list)
            or set(own.get("values", ())) != set(held_values)
        ):
            return dict(predicate)
        return {**predicate, "values": list(own["values"])}

    order = sorted(range(len(predicates)), key=lambda index: places.get(index, len(asked)))
    ordered = [values(index) for index in order]
    return answer.model_copy(update={"parameters": {**answer.parameters, "predicates": ordered}})


def _digest_lists() -> DigestLists | None:
    """How the request asks the digest to print its lists: Studio's in-process verb
    calls send `DIGEST_LISTS_META_KEY` (`harness.agents.host.surface.digest_lists_meta`);
    `None` for any other call, which prints every list whole."""
    if not in_process_call():
        return None
    return DigestLists.of((call_meta() or {}).get(DIGEST_LISTS_META_KEY))


def _moves_meta(answer: VerbSummary, *, digest: str) -> dict[str, Any] | None:
    """The `_meta` entry naming the moves of the frame `answer` describes
    (`common.moves.rules.moves_meta`), which `run_steps` renders as a returned step's
    `Next:` line, with `digest`, the digest Jev reads, or `None`.

    The moves are advice on a call that already succeeded, so a fault while reading the
    summary's facts or building the moves gives no entry and one warning, and the call
    answers as it would without one."""
    try:
        return moves_meta(output_shape(answer), digest=digest)
    except Exception:
        logger.warning("%s: no moves for %s", answer.verb, answer.spec_id, exc_info=True)
        return None
