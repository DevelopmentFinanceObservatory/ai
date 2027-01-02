"""A verb call over `/v2` frames, computed as one derived dataset.

`run_derived` reads the facts of each frame the call names (`analysis_mcp.derive.sources`),
compiles the call to one derive (`compile_derive`), opening a role it names that a dataset's
definition leaves unstated (`analysis_mcp.derive.sources.opened`), builds it (`common.apis.derive`) and
answers a `DerivedAnswer`, or the refusal in the call's own words. The answer's pair,
`{derived dataset id, version}`, is what a later call names it by. Its frame goes into the
frame store as `get_data` puts a version's, so a chained call, a chart and a card read it
back the same way. A frame the store does not take is read from dfo-apis by the same pair.

Several verbs that read each other's results compile to one derive too, whose version states
the one year they all count from.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from common.apis.derive import (
    DerivedRows,
    DerivedVersion,
    build_derived,
    derivation_of,
    share_amounts,
)
from common.apis.errors import ApisCallError
from common.apis.versions import VersionUnread
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store
from common.materialisation.trace import MaterialisationTrace
from common.service.call_limit import CallDeadline
from common.service.caller import current_writer
from common.service.row_budget import RowBudgetExhausted
from dfo_frame_grammar import mint_content_version

from analysis_mcp.derive.answer import (
    DerivedAnswer,
    answer_of,
    lists_past_preview,
    moves_places,
)
from analysis_mcp.derive.compile import (
    Derive,
    DeriveRefusal,
    Pair,
    Reason,
    SourceFrame,
    VerbStep,
    compile_derive,
)
from analysis_mcp.derive.lines import NotAnInputError
from analysis_mcp.derive.positions import Member, positions_of
from analysis_mcp.derive.refusals import (
    CallWords,
    frame_arguments,
    refusal_of_compile,
    refusal_of_failure,
)
from analysis_mcp.derive.sources import (
    DerivedApis,
    NotOpenedError,
    Source,
    columns_by_word,
    definition_at,
    opened,
    read_latest,
    read_source,
    stated_by,
    together,
)
from analysis_mcp.errors.refusal import ToolRefusal
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.types import PlaceLevel

logger = logging.getLogger(__name__)

# The bound on putting a built frame in the store, which the answer does not need.
STORE_WRITE_TIMEOUT_S = 5.0
# The bound on reading a stored frame for words the answer can do without, such as the ranking a
# change of position was computed from.
POSITIONS_TIMEOUT_S = 5.0
# The bound on reading the amounts of a share past the rows that its facts preview.
AMOUNTS_TIMEOUT_S = 5.0
# The time kept for writing the answer.
ANSWER_RESERVE_S = 0.5


@dataclass(frozen=True)
class SavedRead:
    """A pinned source certified for an earlier public frame reference."""

    ref: FrameRef


# What a frame of a call was read from: its dataset version, or, for a bare dataset id, which
# is read at its latest version, the dataset as `GET /v2/datasets/{id}` serves it.
type Read = FrameRef | SavedRead | Mapping[str, Any]

# The pair the call's own result is compiled under. No frame and no verb under it has it.
_RESULT = FrameRef(spec_id="spec_" + "0" * 32, content_version="cv_" + "f" * 32)


async def run_derived(
    op_spec: OpSpecVariant,
    *,
    versions: Mapping[Pair, Read],
    place_level: PlaceLevel | None,
    apis: DerivedApis,
    deadline: CallDeadline,
    under: Sequence[VerbStep] = (),
) -> DerivedAnswer | ToolRefusal:
    """The answer of `op_spec` over the `/v2` frames `versions` names: by the pair the
    op-spec holds, what each was read from (`Read`). `under` are the verbs whose results it
    reads, each after the ones it reads itself, computed with it as one derived dataset."""
    words: CallWords | None = None
    try:
        async with asyncio.timeout(max(deadline.remaining(), 0.0)):
            by_pair = await _sources(versions, apis=apis, deadline=deadline)
            step = VerbStep(ref=_RESULT, op_spec=op_spec, place_level=place_level)
            steps = [*under, step]
            compiled, by_pair = await _compiled(steps, by_pair, apis=apis, deadline=deadline)
            sources = _by_argument(op_spec, by_pair)
            if isinstance(compiled, DeriveRefusal):
                refused = next((each for each in under if each.ref == compiled.step), step)
                behind = await stated_by(apis, compiled.dataset_id) if compiled.dataset_id else {}
                return refusal_of_compile(
                    compiled, op_spec=refused.op_spec, sources=sources, behind=behind
                )
            call = CallWords(op_spec=op_spec, derive=compiled, sources=sources)
            # The words are those of one verb, and a failure can be of any of several.
            words = None if under else call
            return await _computed(call, apis=apis, deadline=deadline)
    except (ApisCallError, VersionUnread, RowBudgetExhausted) as failure:
        return refusal_of_failure(failure, words=words)
    except NotAnInputError as unread:
        return ToolRefusal.op_spec_invalid(
            detail=f"no calculation can read the dataset {unread.dataset_id}. Search again for "
            "the data and pass the frame that get_data then gives"
        )
    except TimeoutError:
        return ToolRefusal.analysis_pending(retry_after_s=5.0, operations=())


def _by_argument(op_spec: OpSpecVariant, by_pair: Mapping[Pair, Source]) -> dict[str, Source]:
    """The source of each frame argument of `op_spec` by the argument's name, and by a number
    each source that only a verb under it reads."""
    left = dict(by_pair)
    named = {
        name: by_pair[pair]
        for name, ref in frame_arguments(op_spec).items()
        if (pair := (ref.spec_id, ref.content_version)) in by_pair
    }
    for ref in frame_arguments(op_spec).values():
        left.pop((ref.spec_id, ref.content_version), None)
    return named | {str(index): source for index, source in enumerate(left.values())}


async def _compiled(
    steps: Sequence[VerbStep],
    by_pair: Mapping[Pair, Source],
    *,
    apis: DerivedApis,
    deadline: CallDeadline,
) -> tuple[Derive | DeriveRefusal, Mapping[Pair, Source]]:
    """The last of `steps` over `by_pair`, compiled, with the sources it reads. A role that a
    step names and a base dataset leaves unstated is opened on that dataset, and the refusal
    stands where no edit opens it."""
    while True:
        compiled = compile_derive(
            steps,
            frames={pair: source.frame for pair, source in by_pair.items()},
            result=steps[-1].ref,
        )
        if not isinstance(compiled, DeriveRefusal) or compiled.reason is not Reason.ROLE_NOT_OPEN:
            return compiled, by_pair
        matching = [
            source for source in by_pair.values() if source.frame.dataset_id == compiled.dataset_id
        ]
        if any(source.frame.fixed for source in matching):
            return compiled, by_pair
        closed = matching[0]
        try:
            edited = await opened(apis, closed, compiled.columns, deadline=deadline)
        except NotOpenedError as refused:
            logger.warning(
                "%s does not open %s: %s",
                compiled.dataset_id,
                ", ".join(compiled.columns),
                refused.reason,
            )
            return replace(compiled, not_opened=refused.reason), by_pair
        if edited is None or edited.frame.rows.unbound.intersection(compiled.columns):
            return compiled, by_pair
        by_pair = {
            pair: replace(edited, frame=replace(edited.frame, version_id=source.frame.version_id))
            if source.frame.dataset_id == compiled.dataset_id
            else source
            for pair, source in by_pair.items()
        }


async def _built(
    derive: Derive, sources: Iterable[Source], *, apis: DerivedApis, deadline: CallDeadline
) -> DerivedVersion:
    # The call read no version of a dataset it opened a role of.
    edited = {source.frame.dataset_id for source in sources if source.edited}
    versions = {
        name: sorted(read)
        for name, read in derive.versions.items()
        if derive.inputs[name] not in edited
    }
    version = await build_derived(
        apis.client,
        {
            "inputs": {
                name: {"dataset": dataset, "version": derive.sources[name].version_id}
                if derive.sources[name].fixed
                else dataset
                for name, dataset in derive.inputs.items()
            },
            "steps": derive.steps,
        },
        read={name: read[0] for name, read in versions.items()},
        deadline=deadline,
    )
    # An input read at several versions was built at another one than some of them.
    inputs = tuple(
        replace(each, read=next(read for read in versions[each.name] if read != each.built))
        if len(versions.get(each.name, ())) > 1 and not each.moved
        else each
        for each in version.inputs
    )
    return replace(version, inputs=inputs)


async def _sources(
    versions: Mapping[Pair, Read], *, apis: DerivedApis, deadline: CallDeadline
) -> dict[Pair, Source]:
    sources = await together(
        _source_of(apis, read, deadline=deadline) for read in versions.values()
    )
    return dict(zip(versions, sources, strict=True))


async def _source_of(apis: DerivedApis, read: Read, *, deadline: CallDeadline) -> Source:
    if isinstance(read, SavedRead):
        source = await read_source(
            apis, read.ref.spec_id, read.ref.content_version, deadline=deadline, exact=True
        )
        return replace(source, frame=replace(source.frame, fixed=True, definition=None))
    if isinstance(read, FrameRef):
        return await read_source(apis, read.spec_id, read.content_version, deadline=deadline)
    return await read_latest(apis, read, deadline=deadline)


async def _computed(
    words: CallWords, *, apis: DerivedApis, deadline: CallDeadline
) -> DerivedAnswer:
    version = await _built(words.derive, words.sources.values(), apis=apis, deadline=deadline)
    async with apis.rows_of(version, deadline=deadline) as rows:
        apis.keep_rows(version, rows)
        _keep_source(version, rows, words=words, apis=apis)
        stored = asyncio.create_task(
            _store(version, rows, timeout_s=_time_for(STORE_WRITE_TIMEOUT_S, deadline))
        )
        try:
            moves: dict[Member, tuple[int, int]] = {}
            if moves_places(words) and (ranking := _ranking_read(version, words)) is not None:
                moves = await positions_of(
                    rows,
                    ranking=ranking,
                    max_rows=apis.max_rows,
                    timeout_s=_time_for(POSITIONS_TIMEOUT_S, deadline),
                )
            amounts = await share_amounts(
                apis.client,
                version,
                rows,
                past_preview=lists_past_preview(version, words),
                timeout_s=_time_for(AMOUNTS_TIMEOUT_S, deadline),
                deadline=deadline,
                storage=apis.storage,
            )
            await stored
        finally:
            stored.cancel()
        return answer_of(version, rows, words=words, moves=moves, amounts=amounts)


def _ranking_read(version: DerivedVersion, words: CallWords) -> FrameRef | None:
    """The ranking the changes of position in `version` were computed from: the one the call
    names, or the version the build read where that ranking has changed since. `None` where the
    calculation holds the steps of the ranking and read later data than it, since no version of
    the ranking is known to have those positions, and where a verb under the call ranks."""
    if "frame_ref" not in words.sources:
        return None
    named = words.sources["frame_ref"].frame
    if version.moved and named.dataset_id not in words.derive.inputs.values():
        return None
    built = next(
        (read.built for read in version.moved if read.dataset_id == named.dataset_id),
        named.version_id,
    )
    return FrameRef(spec_id=named.dataset_id, content_version=built)


def _time_for(limit_s: float, deadline: CallDeadline) -> float:
    """The bound of work the answer can do without: `limit_s`, or what the call has left
    beyond the time its answer takes."""
    return max(min(limit_s, deadline.remaining() - ANSWER_RESERVE_S), 0.0)


def _keep_source(
    version: DerivedVersion, rows: DerivedRows, *, words: CallWords, apis: DerivedApis
) -> None:
    derive = words.derive
    inputs = {
        each.name: replace(
            derive.sources[each.name], dataset_id=each.dataset_id, version_id=each.built
        )
        for each in version.inputs
    }
    apis.keep(
        Source(
            frame=SourceFrame(
                dataset_id=version.dataset_id,
                version_id=version.version_id,
                lines=derive.lines,
                rows=derive.rows,
                depth=derive.depth,
                definition=definition_at(derive.depth, inputs=inputs, steps=derive.steps),
            ),
            columns=columns_by_word(rows.keys),
        )
    )


async def _store(version: DerivedVersion, rows: DerivedRows, *, timeout_s: float) -> None:
    """Put the frame in the store under the version's pair, marked as a `/v2` version's."""
    ref = FrameRef(spec_id=version.dataset_id, content_version=version.version_id)
    trace = MaterialisationTrace(
        upstream_trace=dict(version.facts.get("trace") or {}),
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options={},
        dataset_content_version=ref.content_version,
        v2_version=True,
        derivation=derivation_of(version.facts),
        rendered_content_version=mint_content_version(
            frame_sha256=str(version.facts["rows_sha256"])
        ),
    )
    try:
        async with asyncio.timeout(timeout_s):
            await get_store().put(ref, frame=rows.frame, trace=trace, writer=current_writer())
    except Exception:
        # dfo-apis serves the pair, so a later read of it does not need the store.
        logger.warning("the frame of %s was not stored", ref.spec_id, exc_info=True)
