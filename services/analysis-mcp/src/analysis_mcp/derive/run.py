"""A verb call over `/v2` frames, computed as one derived dataset.

`run_derived` reads the facts of each frame the call names (`analysis_mcp.derive.sources`),
compiles the call to one derive (`compile_derive`), opening a role it names that a dataset's
definition leaves unstated (`analysis_mcp.derive.sources.opened`), builds it (`common.apis.derive`) and
answers a `DerivedAnswer`, or the refusal in the call's own words. The answer's pair,
`{derived dataset id, version}`, is what a later call names it by. Its frame goes into the
frame store as `get_data` puts a version's, so a chained call, a chart and a card read it
back the same way. A frame the store does not take is read from dfo-apis by the same pair.

`build_tree` computes several verbs as one derived dataset, whose version states the one
year they all count from, and reads no rows.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

from common.apis.derive import (
    REPORTERS_SUMMED,
    DerivedRows,
    DerivedVersion,
    DerivedWarning,
    build_derived,
    derivation_of,
    derived_rows,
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

from analysis_mcp.derive.answer import DerivedAnswer, answer_of, moves_places
from analysis_mcp.derive.compile import (
    Derive,
    DeriveRefusal,
    Pair,
    Reason,
    SourceFrame,
    VerbStep,
    compile_derive,
)
from analysis_mcp.derive.overlaps import with_covering_figure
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
    columns_of,
    definition_at,
    named_of,
    opened,
    read_latest,
    read_source,
    reporters_of,
    sums_reporters,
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
# The time kept for writing the answer.
ANSWER_RESERVE_S = 0.5

# The pair the call's own result is compiled under. No frame has it.
_RESULT = FrameRef(spec_id="spec_" + "0" * 32, content_version="cv_" + "0" * 32)


async def run_derived(
    op_spec: OpSpecVariant,
    *,
    versions: Mapping[Pair, FrameRef | None],
    place_level: PlaceLevel | None,
    apis: DerivedApis,
    deadline: CallDeadline,
) -> DerivedAnswer | ToolRefusal:
    """The answer of `op_spec` over the `/v2` frames `versions` names: by the pair the
    op-spec holds, the dataset version each was read from, or `None` for a bare dataset id,
    which is read at its latest version."""
    arguments = frame_arguments(op_spec)
    words: CallWords | None = None
    try:
        async with asyncio.timeout(max(deadline.remaining(), 0.0)):
            by_pair = await _sources(versions, apis=apis, deadline=deadline)
            step = VerbStep(ref=_RESULT, op_spec=op_spec, place_level=place_level)
            compiled, by_pair = await _compiled([step], by_pair, apis=apis, deadline=deadline)
            sources = {name: by_pair[_pair(ref)] for name, ref in arguments.items()}
            if isinstance(compiled, DeriveRefusal):
                return refusal_of_compile(compiled, op_spec=op_spec, sources=sources)
            words = CallWords(op_spec=op_spec, derive=compiled, sources=sources)
            return await _computed(words, apis=apis, deadline=deadline)
    except (ApisCallError, VersionUnread, RowBudgetExhausted) as failure:
        return refusal_of_failure(failure, words=words)
    except TimeoutError:
        return ToolRefusal.analysis_pending(retry_after_s=5.0, operations=())


def _pair(ref: FrameRef) -> Pair:
    return ref.spec_id, ref.content_version


async def build_tree(
    steps: Sequence[VerbStep],
    *,
    versions: Mapping[Pair, FrameRef | None],
    apis: DerivedApis,
    deadline: CallDeadline,
) -> DerivedVersion | ToolRefusal:
    """The built version of the last of `steps`, computed with the others as one derived
    dataset, so that they count their relative years from one latest year. `versions` is
    `run_derived`'s, for the frames the steps read."""
    try:
        async with asyncio.timeout(max(deadline.remaining(), 0.0)):
            by_pair = await _sources(versions, apis=apis, deadline=deadline)
            compiled, by_pair = await _compiled(steps, by_pair, apis=apis, deadline=deadline)
            if isinstance(compiled, DeriveRefusal):
                refused = next((s for s in steps if s.ref == compiled.step), steps[-1])
                sources = {str(index): source for index, source in enumerate(by_pair.values())}
                return refusal_of_compile(compiled, op_spec=refused.op_spec, sources=sources)
            return await _built(compiled, by_pair.values(), apis=apis, deadline=deadline)
    except (ApisCallError, VersionUnread, RowBudgetExhausted) as failure:
        return refusal_of_failure(failure)
    except TimeoutError:
        return ToolRefusal.analysis_pending(retry_after_s=5.0, operations=())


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
        closed = next(
            source for source in by_pair.values() if source.frame.dataset_id == compiled.dataset_id
        )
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
        if edited is None or edited.frame.lines.unbound.intersection(compiled.columns):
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
        {"inputs": derive.inputs, "steps": derive.steps},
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
    versions: Mapping[Pair, FrameRef | None], *, apis: DerivedApis, deadline: CallDeadline
) -> dict[Pair, Source]:
    read = await together(
        read_latest(apis, spec_id, deadline=deadline)
        if version is None
        else read_source(apis, version.spec_id, version.content_version, deadline=deadline)
        for (spec_id, _), version in versions.items()
    )
    return dict(zip(versions, read, strict=True))


async def _computed(
    words: CallWords, *, apis: DerivedApis, deadline: CallDeadline
) -> DerivedAnswer:
    version = await _built(words.derive, words.sources.values(), apis=apis, deadline=deadline)
    version = _with_reporters(version, words)
    async with derived_rows(
        apis.client, version, max_rows=apis.max_rows, deadline=deadline, storage=apis.storage
    ) as rows:
        _keep_source(version, rows, words=words, apis=apis)
        await _store(version, rows, timeout_s=_time_for(STORE_WRITE_TIMEOUT_S, deadline))
        moves: dict[Member, tuple[int, int]] = {}
        if moves_places(words) and (ranking := _ranking_read(version, words)) is not None:
            moves = await positions_of(
                rows,
                ranking=ranking,
                max_rows=apis.max_rows,
                timeout_s=_time_for(POSITIONS_TIMEOUT_S, deadline),
            )
        version = await with_covering_figure(
            version,
            rows,
            words=words,
            max_rows=apis.max_rows,
            timeout_s=_time_for(POSITIONS_TIMEOUT_S, deadline),
        )
        return answer_of(version, rows, words=words, moves=moves)


def _ranking_read(version: DerivedVersion, words: CallWords) -> FrameRef | None:
    """The ranking the changes of position in `version` were computed from: the one the call
    names, or the version the build read where that ranking has changed since. `None` where the
    calculation holds the steps of the ranking and read later data than it, since no version of
    the ranking is known to have those positions."""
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


def _with_reporters(version: DerivedVersion, words: CallWords) -> DerivedVersion:
    """`version` with the warning of a total over several reporting organisations, where it
    needs one and does not state it."""
    sources = words.sources.values()
    stated = any(warning.code == REPORTERS_SUMMED for warning in version.warnings)
    if stated or not sums_reporters(words.derive.steps, sources):
        return version
    warned = reporters_of(sources)
    added = (
        DerivedWarning(code=warning["code"], severity=warning["severity"], detail=warning["detail"])
        for warning in warned
    )
    return replace(
        version,
        warnings=(*version.warnings, *added),
        facts={**version.facts, "warnings": [*(version.facts.get("warnings") or ()), *warned]},
    )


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
                depth=derive.depth,
                definition=definition_at(derive.depth, inputs=inputs, steps=derive.steps),
            ),
            columns=columns_of(words.sources.values()) | columns_by_word(rows.keys),
            reporters=reporters_of(words.sources.values()),
            named=named_of(words.sources.values()),
            summed=sums_reporters(derive.steps, words.sources.values()),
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
