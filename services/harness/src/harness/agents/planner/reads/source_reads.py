"""The reads of a source a planner proposal can ask for, made outside a model turn."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import (
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from datetime import UTC, datetime
from typing import Any, NamedTuple, cast

from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from pydantic import JsonValue

from harness.agents.planner.submit.alignment.bases import (
    HARNESS_WHOLE_CAUSES,
    WHOLE_REFUSED,
    basis_unservable,
    share_whole_underivable,
)
from harness.agents.planner.submit.alignment.pins import (
    Realignment,
    ScopeRead,
    SearchedPin,
    Unpinned,
    WindowWanted,
    realignments_wanted,
    save_aligned_pin,
    save_searched_pin,
    scopes_wanted,
    unpinned_wanted,
    windows_wanted,
)
from harness.agents.planner.submit.chain import PROPOSE_PLAN as PROPOSE_PLAN_PROPOSER
from harness.agents.planner.submit.chain import (
    first_year_identity,
    stated_alone_unanswered,
    stated_compile_unanswered,
)
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import ResolverError
from harness.pipeline.results import Outcome, ProblemCode, problem
from harness.pipeline.stated_scope import (
    CombinedRefusal,
    combined_refused,
    record_combined_refused,
    record_stated_uncompiled,
    stated_compile_unreachable,
)
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.deadline import (
    SEARCH,
    DefinitionNotResolvedError,
    search_within_entry,
)
from harness.pipeline.translation.discovery.discover_source import read_found_scope
from harness.pipeline.translation.discovery.pins import (
    PartNotResolvedError,
    pin_warnings,
    resolved_spec,
)
from harness.pipeline.translation.discovery.resolution import (
    answered_once_at,
    refusal_retryable,
    resolve_definition,
    resolve_definition_at,
)
from harness.pipeline.translation.stated_drop import (
    STATED_DROP_STATUS,
    stated_drop_answer,
)
from harness.pipeline.window_copy import (
    CONFIGURATION_FAULTS,
    WindowNotCopiedError,
    window_copy,
)
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.search.alternatives import (
    answered_part,
    held_scope,
    mark_searched_axes,
    mark_settled_axes,
    part_alternatives,
    settled_after_edit,
)
from harness.plan.search.answer import dataset_id
from harness.plan.search.dataset_definition import read_dataset_definition, read_part_records
from harness.plan.search.dataset_edit import (
    APIS_UNAVAILABLE,
    OPTION_UNAVAILABLE,
    EditNotAppliedError,
    described_answer,
    edited_answer,
    ready_edit,
    whole_answer,
)
from harness.plan.search.groups import (
    mapping,
    text,
)
from harness.plan.search.scope_choices import (
    in_compile_order,
    mark_planner_axes,
    option_axis,
    planner_axes,
)
from harness.plan.state.plan_slots import (
    FULL_HISTORIES_SLOT,
    MINTED_WINDOWS_SLOT,
    PIN_SOURCES_SLOT,
    AlignedPin,
    FullHistory,
    MintedWindow,
    PinSource,
    WindowedPin,
    aligned_pins,
    coverage_history,
    record_optional_decline,
    record_spec_searched,
    record_unsupported,
    save_full_history,
    warning_codes,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.source_saves import save_read_sources
from harness.plan.state.standing import (
    DEFINITION_BLOCK_KEY,
    compile_warnings,
    held_sources,
    standing_block,
)
from harness.plan.terms.records import (
    OpenPeriodFault,
)
from harness.turn.slots.units import definitions_on_record, hold_currencies

logger = logging.getLogger(__name__)


def _first_year_wanted(result: Mapping[str, object]) -> str | None:
    detail = result.get("detail")
    if (
        not isinstance(detail, Mapping)
        or detail.get("fault") != OpenPeriodFault.FIRST_YEAR_UNKNOWN.value
    ):
        return None
    spec_id = detail.get("spec_id")
    return spec_id if isinstance(spec_id, str) else None


# Keeps one slow Search from spending the whole of the entry's remaining time.
FIRST_YEAR_READ_DEADLINE_SECONDS = 10.0


async def read_full_history(
    surface: ToolSurface,
    spec_id: str,
    *,
    deadline_s: float = FIRST_YEAR_READ_DEADLINE_SECONDS,
) -> FullHistory | None:
    """What Search states about every year the dataset `spec_id` has, or `None` when it gives no one
    dataset or no first year. The copy is read for its first year only and is never retrieved.

    Raises:
        DefinitionNotResolvedError: If the call did not complete within `deadline_s`, and can
            succeed later (`retryable`).
    """
    try:
        async with asyncio.timeout(deadline_s):
            part = await resolve_definition(
                surface, spec_id=spec_id, set={"window": {"kind": "all"}}
            )
        resolved_spec(part)
        return coverage_history(part)
    except TimeoutError as exc:
        raise DefinitionNotResolvedError(
            f"Search did not answer in {deadline_s:.0f} s", retryable=True
        ) from exc
    except DefinitionNotResolvedError as exc:
        if exc.retryable:
            raise
        return None
    except PartNotResolvedError:
        return None


def _first_year_unreadable(
    refused: Mapping[str, object], exc: DefinitionNotResolvedError
) -> dict[str, object]:
    """The `SURFACE_UNAVAILABLE` problem for a first-year read. The same proposal may pass later."""
    detail = dict(cast("Mapping[str, JsonValue]", refused["detail"]))
    detail["fault"] = OpenPeriodFault.FIRST_YEAR_READ_FAILED.value
    return problem(
        ProblemCode.SURFACE_UNAVAILABLE,
        f"The first year {detail['spec_id']} holds could not be read: {exc}. The plan is "
        "sound and nothing was recorded; propose it again, or, where the window covers "
        "several years, state the start as a fixed year and roll only the end; a window of "
        "one year cannot, so drop `rolling` and `period_end_open` there for fixed years.",
        outcome=Outcome.REFUSED,
        detail=detail,
    )


# A read of a source, made. Applied to the session state, it makes the read's writes and answers the
# refusal the proposal is given, or `None`. Reads are applied in order, and none after a refused one.
type SourceRead = Callable[[SessionState], dict[str, object] | None]


def _refusing(refused: dict[str, object]) -> SourceRead:
    return lambda _: refused


class _Compiled(NamedTuple):
    part: Mapping[str, Any]
    spec_id: str
    resolved_at: datetime | None
    answer: Mapping[str, Any]


# The codes under which Search refuses a scope request, a whole included. Any other refusal is not
# Search declining to derive it.
_WHOLE_REFUSALS = frozenset({"requested_option_unavailable", "conflicting_requested_options"})

_REFUSED = "refused"
_UNANSWERED = "unanswered"
_NO_ONE_DATASET = "no_one_dataset"
_UNREACHABLE = "unreachable"
_NO_CHOICE = "no_choice_on_record"


class _Uncompiled(NamedTuple):
    """Why Search answered no compile. `unreachable` is a lasting fault, no answer about the pin."""

    cause: str
    code: str
    retryable: bool
    reason: str
    unreachable: bool = False


async def _edited_on(
    part: Mapping[str, Any], option_ids: tuple[str, ...], realignment: Realignment
) -> _Compiled | _Uncompiled:
    """The compile of `part`, a `/v2` part, on `option_ids`, or why dfo-apis stored none.

    Options are applied one at a time, each from the part describing the dataset the last edit
    stored. The compile counts as resolved when its first edit is posted, so one made after the
    executor refused its dataset counts as searched after that refusal. A part already counting
    every option is its compile, with no resolve time.
    """
    posted_at = datetime.now(UTC)
    answer: Mapping[str, Any] | None = None
    for option_id in option_ids:
        option = part_alternatives(part).option(option_id)
        if option is not None and option.active:
            continue
        if option is None or option.edit is None:
            return _Uncompiled(
                cause=f"{option_id} is not offered",
                code=OPTION_UNAVAILABLE,
                retryable=False,
                reason=(
                    f"Search does not count {realignment.requirement_id!r}'s dataset the way "
                    f"its calculation's other inputs share ({OPTION_UNAVAILABLE})"
                ),
            )
        try:
            answer = await edited_answer(ready_edit(option.edit))
        except EditNotAppliedError as exc:
            code = exc.code if not exc.retryable else _UNANSWERED
            return _Uncompiled(
                cause=str(exc),
                code=code,
                retryable=exc.retryable,
                reason=(
                    f"Search does not count {realignment.requirement_id!r}'s dataset the way "
                    f"its calculation's other inputs share ({code})"
                ),
                unreachable=exc.code == APIS_UNAVAILABLE,
            )
        (part,) = answer["parts"]
    if answer is None:
        return _Compiled(
            part=part,
            spec_id=dataset_id(part) or realignment.spec_id,
            resolved_at=None,
            answer={"parts": [part]},
        )
    spec_id = dataset_id(part)
    assert spec_id is not None, "a described part names its dataset"
    return _Compiled(part=part, spec_id=spec_id, resolved_at=posted_at, answer=answer)


def _alone_unanswered(realignment: Realignment, option_id: str, cause: str) -> SourceRead:
    return lambda into: stated_alone_unanswered(
        realignment, option_id=option_id, shown=held_sources(into), cause=cause
    )


def _stated_refused(spec_id: str, option_id: str, cause: str) -> SourceRead:
    """The read recording that Search refused for good to count `spec_id` on the stated option."""

    def record(into: SessionState) -> None:
        record_stated_uncompiled(into, spec_id=spec_id, option_id=option_id, cause=cause)

    return record


async def compile_on_basis(  # noqa: PLR0911 -- one distinct refusal per way the compile fails
    surface: ToolSurface,
    realignment: Realignment,
    *,
    state: SessionState,
) -> SourceRead:
    """Compile `realignment`'s pin on its calculation's options and store the pin Search answers.

    The datasets the planner was shown are left as shown. `state` is only read here: the writes are
    made when the returned read is applied.

    Where Search refuses for good a compile that moves a calculation's axis beside the user's stated
    option, the pin is compiled on the stated option alone, since Search may refuse either move.
    That second answer alone says whether the pin can count what the user asked for. A compile that
    cannot reach Search for good is a fault of the system: it records nothing against the option.
    """
    if realignment.whole_axis is not None:
        return await compile_whole(surface, realignment, state=state)
    source = held_sources(state).get(realignment.spec_id)
    block = source.spec_block(realignment.spec_id) if source is not None else None
    answered = (source.answer if source is not None else None) or answered_part(block)
    held = held_scope(realignment.spec_id, block, answer=answered)
    axes = [option_axis(option_id) for option_id in realignment.option_ids]

    def unservable(reason: str, *, code: str) -> SourceRead:
        if realignment.stated:
            return stated_uncompiled(code, retryable=False)
        return lambda into: basis_unservable(
            spec_id=realignment.spec_id,
            option_ids=realignment.option_ids,
            requirement_id=realignment.requirement_id,
            step_id=realignment.step_id,
            reason=reason,
            record=lambda operation: record_unsupported(into, operation),
            proposer=PROPOSE_PLAN_PROPOSER,
        )

    def stated_uncompiled(cause: str, *, retryable: bool) -> SourceRead:
        if retryable:
            return lambda into: stated_compile_unanswered(
                realignment, shown=held_sources(into), cause=cause
            )
        (option_id,) = realignment.option_ids
        return _stated_refused(realignment.spec_id, option_id, cause)

    alternatives = held.alternatives if held is not None and answered is not None else None
    missing = [axis for axis in axes if held is None or held.alternatives.axis(axis) is None]
    if held is None or missing:
        return unservable(
            f"{realignment.requirement_id!r}'s dataset has no "
            f"{' or '.join(missing or axes)} choice on record",
            code=_NO_CHOICE,
        )

    async def attempt(option_ids: tuple[str, ...]) -> _Compiled | _Uncompiled:
        if answered is not None:
            return await _edited_on(answered, option_ids, realignment)
        try:
            part, resolved_at = await resolve_definition_at(
                surface, spec_id=realignment.spec_id, scope_options=option_ids
            )
        except DefinitionNotResolvedError as exc:
            code = exc.code or (
                _UNANSWERED
                if exc.retryable
                else _REFUSED
                if exc.refused
                else _NO_ONE_DATASET
                if exc.no_part
                else _UNREACHABLE
            )
            return _Uncompiled(
                cause=str(exc),
                code=code,
                retryable=exc.retryable,
                reason=(
                    f"Search does not count {realignment.requirement_id!r}'s dataset the way "
                    f"its calculation's other inputs share ({code})"
                ),
                unreachable=code == _UNREACHABLE,
            )
        compiled_id = dataset_id(part) if part.get("status") == "definite" else None
        if compiled_id is None:
            return _Uncompiled(
                cause="no one dataset",
                code=_NO_ONE_DATASET,
                retryable=False,
                reason=(
                    f"Search holds no one dataset counting {realignment.requirement_id!r} the "
                    "way its calculation's other inputs share"
                ),
            )
        return _Compiled(
            part=part, spec_id=compiled_id, resolved_at=resolved_at, answer={"parts": [part]}
        )

    stated_option = None if realignment.stated else realignment.stated_option
    key = (realignment.spec_id, realignment.option_ids)
    held = combined_refused(state).get(key) if stated_option is not None else None
    compiled = (
        await attempt(realignment.option_ids)
        if held is None
        else _Uncompiled(cause=held.code, code=held.code, retryable=False, reason=held.reason)
    )
    if (
        isinstance(compiled, _Uncompiled)
        and compiled.unreachable
        and (realignment.stated or stated_option is not None)
    ):
        return _refusing(
            stated_compile_unreachable(
                spec_id=realignment.spec_id, option_ids=realignment.option_ids
            )
        )
    if isinstance(compiled, _Uncompiled):
        if compiled.retryable and realignment.stated:
            return stated_uncompiled(compiled.code, retryable=True)
        if compiled.retryable:
            return _refusing(_basis_uncompiled(realignment, compiled.cause))
        if stated_option is None:
            return unservable(compiled.reason, code=compiled.code)
        # Search may refuse either move, so the stated option alone decides whether the pin can
        # count what the user asked for. The refusal is kept for the turn, so proposing again posts
        # only that option.
        refusal = held or CombinedRefusal(code=compiled.code, reason=compiled.reason)
        alone = await attempt((stated_option,))
        if isinstance(alone, _Uncompiled) and alone.unreachable:
            return _refusing(
                stated_compile_unreachable(spec_id=realignment.spec_id, option_ids=(stated_option,))
            )
        if isinstance(alone, _Uncompiled) and alone.retryable and refusal.unanswered:
            answer = unservable(refusal.reason, code=refusal.code)
        elif isinstance(alone, _Uncompiled) and alone.retryable:
            refusal = refusal._replace(unanswered=refusal.unanswered + 1)
            answer = _alone_unanswered(realignment, stated_option, alone.code)
        elif isinstance(alone, _Uncompiled):
            answer = _stated_refused(realignment.spec_id, stated_option, alone.code)
        else:
            answer = unservable(compiled.reason, code=compiled.code)

        def holding_refused(into: SessionState) -> dict[str, object] | None:
            record_combined_refused(
                into,
                spec_id=realignment.spec_id,
                option_ids=realignment.option_ids,
                refusal=refusal,
            )
            return answer(into)

        return holding_refused
    part, spec_id, resolved_at = compiled.part, compiled.spec_id, compiled.resolved_at
    definition = await read_dataset_definition(spec_id)
    digest = answer_digest(
        compiled.answer,
        skill_descriptions={},
        definitions={spec_id: definition} if definition is not None else None,
    )
    before = alternatives if alternatives is not None else part_alternatives(part)
    mark_settled_axes(digest, settled_after_edit(before, moved=axes))
    mark_planner_axes(digest, planner_axes(block) | set(axes))

    def hold(into: SessionState) -> None:
        save_aligned_pin(
            into,
            AlignedPin(
                origin=realignment.spec_id,
                option_ids=realignment.option_ids,
                spec_id=spec_id,
                digest=digest,
                definition=definition,
            ),
            warnings=_origin_warnings(into, realignment.spec_id),
        )
        record_spec_searched(into, spec_id, resolved_at)

    return hold


async def read_scope(
    surface: ToolSurface, read: ScopeRead, *, held: Mapping[str, PinSource], state: SessionState
) -> SourceRead:
    """Read how `read`'s pin is counted, and store the block Search answers in its place.

    `held` is the blocks on record, taken before any read of the refusal waits. Where Search refuses
    the identity or gives no one dataset, the input cannot be counted as its calculation's other
    inputs are, so the proposal is refused.
    """
    source = held.get(read.spec_id)
    block = source.spec_block(read.spec_id) if source is not None else None
    if block is None:
        return _refusing(
            _scope_unservable(read, f"{read.requirement_id!r}'s dataset has no block on record")
        )
    if answered_part(block) is not None:
        return await _described_scope(read, block)
    try:
        found = await read_found_scope(surface, read.spec_id, held=held, state=state)
    except DefinitionNotResolvedError as exc:
        if exc.retryable:
            return _refusing(_scope_not_read(read, str(exc)))
        return _refusing(
            _scope_unservable(
                read,
                f"Search does not say how {read.requirement_id!r}'s dataset is counted "
                f"({exc.code or 'refused'})",
            )
        )
    except (PartNotResolvedError, ValueError) as exc:
        return _refusing(
            _scope_unservable(
                read, f"Search does not say how {read.requirement_id!r}'s dataset is counted: {exc}"
            )
        )
    return lambda into: save_read_sources(into, found)


async def _described_scope(read: ScopeRead, block: Mapping[str, Any]) -> SourceRead:
    """`read_scope` of a `/v2` dataset. Its definition settled every axis, not the planner."""
    try:
        described = await described_answer(read.spec_id)
    except EditNotAppliedError as exc:
        if exc.retryable:
            return _refusing(_scope_not_read(read, str(exc)))
        if exc.code in CONFIGURATION_FAULTS:
            logger.error("scope read: dfo-apis is not configured for it: %s (%s)", exc, exc.code)
            return _refusing(_scope_not_read(read, f"{exc} ({exc.code})"))
        return _refusing(
            _scope_unservable(
                read,
                f"dfo-apis does not say how {read.requirement_id!r}'s dataset is counted "
                f"({exc.code})",
            )
        )
    answered = answer_digest(described.answer, skill_descriptions={})["spec_block"]
    if described.definition is not None:
        answered = {**answered, DEFINITION_BLOCK_KEY: described.definition}
    found = {read.spec_id: standing_block(block, answered)}
    return lambda into: save_read_sources(into, found)


def _scope_unservable(read: ScopeRead, reason: str) -> dict[str, object]:
    """The `OPERATION_UNSUPPORTED` problem for an input whose scope Search does not state.

    It refuses this proposal alone and records nothing: another series of the input, or a plan that
    leaves it out of the calculation, can be aligned, so the ask stays answerable.
    """
    return problem(
        ProblemCode.OPERATION_UNSUPPORTED,
        f"{reason}, so {read.step_id!r} would mix figures counted different ways. Pin "
        f"{read.requirement_id!r} to another series a search answered in full, or leave it "
        f"out of {read.step_id!r}.",
        outcome=Outcome.UNSUPPORTED,
        action=PROPOSE_PLAN_PROPOSER.action(needs=("evidence_requirements",)),
        detail={
            "basis": {
                "spec_id": read.spec_id,
                "option_ids": [],
                "requirement_id": read.requirement_id,
                "step_id": read.step_id,
            }
        },
    )


def _origin_warnings(state: SessionState, origin: str) -> tuple[str, ...]:
    return pin_warnings(
        origin,
        entry=None,
        shown=PIN_SOURCES_SLOT.read(state),
        compiled=aligned_pins(state),
        recorded=compile_warnings(state),
    )


async def compile_whole(
    surface: ToolSurface,
    realignment: Realignment,
    *,
    state: SessionState,
) -> SourceRead:
    """Ask dfo-apis for the declared whole `realignment` names, and store it as a pin.

    The whole keeps every other choice of the part. An axis the part's block marks as the planner's
    is marked on the whole only where the whole keeps the part's option. The time it was asked for
    counts as a search of it, which lifts an executor's earlier refusal. A whole over the latest
    year is tied to the release it was described under.

    `surface` is not read, and `state` is written only when the returned read is applied. Wholes a
    refusal offers in place of this one are passed on with their edits and never posted.
    """
    del surface
    part_pin, axis = realignment.spec_id, cast(str, realignment.whole_axis)
    asked_at = datetime.now(UTC)
    try:
        minted = await whole_answer(part_pin, {"axis": axis})
    except EditNotAppliedError as exc:
        if exc.retryable:
            return _refusing(_basis_uncompiled(realignment, str(exc)))
        return _refusing(
            share_whole_underivable(
                whole_id=realignment.requirement_id,
                part_spec_id=part_pin,
                **_whole_refusal(exc, part_pin=part_pin, axis=axis),
            )
        )
    (whole_part,) = minted.answer["parts"]
    whole_id = cast(str, dataset_id(whole_part))
    digest = answer_digest(minted.answer, skill_descriptions={})
    if not isinstance(digest.get("spec_block"), Mapping):
        # A pin with no block says nothing of the sides the whole has, and admission would ask for
        # it again on every proposal.
        return _refusing(
            share_whole_underivable(
                whole_id=realignment.requirement_id,
                part_spec_id=part_pin,
                reason=f"dfo-apis describes the whole of {part_pin} with no spec block",
                cause=WHOLE_REFUSED,
            )
        )
    source = held_sources(state).get(part_pin)
    block = source.spec_block(part_pin) if source is not None else None
    # An axis the whole moved, as a widened side's region, is dfo-apis' default and not the
    # planner's.
    part_active = _active_ids(part_pin, source, block)
    kept = {
        held.axis
        for held in part_alternatives(whole_part).axes
        if held.axis != axis
        and held.active is not None
        and part_active.get(held.axis) == held.active.id
    }
    mark_planner_axes(digest, planner_axes(block) & kept)
    release = text(minted.answer.get("release"))
    tied = _window_kind(definitions_on_record(state)(part_pin)) in (None, "latest")
    definition = await read_dataset_definition(whole_id)

    def hold(into: SessionState) -> None:
        save_aligned_pin(
            into,
            AlignedPin(
                origin=part_pin,
                option_ids=(),
                spec_id=whole_id,
                digest=digest,
                whole_axis=axis,
                whole=minted.whole,
                release=release if tied else None,
                definition=definition,
            ),
            warnings=_origin_warnings(into, part_pin),
        )
        record_spec_searched(into, whole_id, asked_at)

    return hold


def _active_ids(
    pin: str, source: PinSource | None, block: Mapping[str, Any] | None
) -> dict[str, str]:
    held = held_scope(pin, block, answer=source.answer if source is not None else None)
    if held is None:
        return {}
    return {axis.axis: axis.active.id for axis in held.alternatives.axes if axis.active is not None}


def _window_kind(definition: Mapping[str, Any] | None) -> str | None:
    return text(mapping(mapping(definition).get("window")).get("kind"))


def _whole_refusal(exc: EditNotAppliedError, *, part_pin: str, axis: str) -> dict[str, Any]:
    """`share_whole_underivable`'s arguments for a whole request failing for good.

    Only a refusal under one of `_WHOLE_REFUSALS` says the part has no such whole. Anything else,
    such as no client or an unreadable whole, says nothing of it and is `whole_refused`.
    """
    if exc.code not in _WHOLE_REFUSALS:
        return {
            "reason": f"Search answered no whole of {part_pin}: {exc}",
            "cause": WHOLE_REFUSED,
        }
    stated = f" ({exc.cause})" if exc.cause is not None else f": {str(exc).rstrip('.')}"
    return {
        "reason": f"Search does not derive the whole of {part_pin} over every {axis}{stated}",
        "cause": exc.cause,
        "alternatives": [
            {
                "ref": option,
                "label": label,
                "edit": dict(edit),
            }
            for alternative in exc.alternatives
            if (label := text(alternative.get("label"))) is not None
            and isinstance(edit := alternative.get("edit"), Mapping)
            and (option := text(mapping(edit.get("whole")).get("option"))) is not None
        ],
    }


async def mint_window(wanted: WindowWanted) -> SourceRead:
    """dfo-apis' copy of the dataset `wanted.spec_id` over `wanted.window`, for admission to pin.

    Where dfo-apis refuses the edit for a reason no later ask mends, that reason is stored and the
    pin keeps its window. Where the same ask can succeed later, or the deployment is at fault,
    nothing is stored and the proposal is refused, so a later proposal asks again.

    A copy counts as searched at the time the edit was posted, which lifts an executor's refusal of
    it that a refreshed definition recovers from.
    """
    copy: WindowedPin | None = None
    reason: str | None = None
    posted_at = datetime.now(UTC)
    try:
        copy = await window_copy(
            wanted.spec_id,
            wanted.window,
            party_totals=wanted.party_totals,
            open_roles=wanted.open_roles,
        )
    except WindowNotCopiedError as exc:
        if exc.configuration_fault:
            logger.error("window copy: dfo-apis is not configured for it: %s", exc)
        if exc.retryable or exc.configuration_fault:
            return _refusing(_window_not_minted(wanted, exc))
        reason = str(exc)
    minted = MintedWindow(
        origin=wanted.spec_id,
        window=wanted.window,
        party_totals=wanted.party_totals,
        open_roles=wanted.open_roles,
        windowed=copy,
        reason=reason,
    )

    def hold(into: SessionState) -> None:
        held = MINTED_WINDOWS_SLOT.read(into)
        held[minted.key] = minted
        MINTED_WINDOWS_SLOT.write(into, held.values())
        if copy is not None:
            record_spec_searched(into, copy.spec_id, posted_at)

    return hold


async def run_together[T](calls: Iterable[Awaitable[T]]) -> list[T]:
    """Each of `calls`' results, run at once. The first to raise cancels and awaits the rest."""
    tasks = [asyncio.ensure_future(call) for call in calls]
    try:
        return list(await asyncio.gather(*tasks))
    finally:
        await _cancel_and_drain(tasks)


async def _cancel_and_drain(tasks: Sequence[asyncio.Future[Any]]) -> None:
    """Cancel each of `tasks` and retrieve its exception, so none is reported as never retrieved."""
    running = [task for task in tasks if not task.done()]
    for task in running:
        task.cancel()
    if running:
        await asyncio.wait(running)
    for task in tasks:
        if not task.cancelled():
            task.exception()


async def pin_by_search(surface: ToolSurface, unpinned: Unpinned) -> SourceRead:
    """Search for `unpinned`, an input the planner pinned no dataset for, and store what Search
    settles on, for the next proposal to pin.

    The search uses the planner's words and no message of the user's, so each axis it settled is
    marked as the planner's. A `definite` answer that left out a choice the words state is stored as
    `stated_choice_not_applied`, and proposals reading it are refused until the user accepts the
    drop.

    A search that can succeed later stores nothing. One no retry changes is stored as refused. It is
    made once an invocation, so a read discarded by another search's refusal is not repeated.
    """
    arguments = {"parts": [unpinned.part]}
    try:
        answer, searched_at = await answered_once_at(
            SEARCH,
            arguments,
            lambda: search_within_entry(surface, arguments),
        )
    except ToolSurfaceUnavailableError as exc:
        if exc.retryable:
            return _refusing(_search_unavailable(unpinned, str(exc)))
        refused = SearchedPin(
            requirement_key=unpinned.requirement_key,
            status="refused",
            asked_roles=unpinned.asked_roles,
            open_roles=unpinned.open_roles,
        )
        return lambda into: save_searched_pin(into, refused)
    if answer.is_error and refusal_retryable(answer):
        refusal = answer.structured_content or {}
        cause = refusal.get("message") or answer.text or "Search refused it for now"
        return _refusing(_search_unavailable(unpinned, str(cause)))
    v2_answer = None if answer.is_error else (answer.meta or {}).get(SEARCH_ANSWER_META_KEY)
    if isinstance(v2_answer, dict):
        return await _held_answer(unpinned, v2_answer, searched_at)
    searched = SearchedPin(
        requirement_key=unpinned.requirement_key,
        status="refused" if answer.is_error else "unreadable",
        asked_roles=unpinned.asked_roles,
        open_roles=unpinned.open_roles,
    )
    return lambda into: save_searched_pin(into, searched)


async def _held_answer(
    unpinned: Unpinned, answer: dict[str, Any], searched_at: datetime | None
) -> SourceRead:
    """`pin_by_search`'s store of `answer`, the `/v2` answer to the search of `unpinned`.

    Its block keeps the rows the part bound for the search's entity words, so "DAC" names the DAC
    countries total it bound. An answer with no one part is stored as `unreadable` and settles on
    nothing.
    """
    parts = answer.get("parts")
    part = parts[0] if isinstance(parts, list) and len(parts) == 1 else None
    status = part.get("status") if isinstance(part, dict) else None
    spec_id = dataset_id(part) if isinstance(part, dict) and status == "definite" else None
    searched = SearchedPin(
        requirement_key=unpinned.requirement_key,
        status=status if isinstance(status, str) else "unreadable",
        asked_roles=unpinned.asked_roles,
        open_roles=unpinned.open_roles,
    )
    if part is None or spec_id is None:
        return lambda into: save_searched_pin(into, searched)
    try:
        digest = answer_digest(answer, skill_descriptions={}, request_parts=[unpinned.part])
    except ResolverError:
        return lambda into: save_searched_pin(
            into, searched.model_copy(update={"status": "refused"})
        )
    if stated_drop_answer(spec_id, None, answer=part) is not None:
        searched = searched.model_copy(update={"status": STATED_DROP_STATUS})
    mark_searched_axes(digest, spec_id=spec_id)
    records = await read_part_records([part])
    shown = PinSource(
        answer=dict(part),
        block=digest["spec_block"],
        definition=records.definitions.get(spec_id),
        warnings=warning_codes(digest["warnings"]),
        settled=True,
        asked_roles=unpinned.asked_roles,
    )
    held = searched.model_copy(update={"spec_id": spec_id, "digest": digest, "answer": dict(part)})

    def hold(into: SessionState) -> None:
        PIN_SOURCES_SLOT.write(into, {**PIN_SOURCES_SLOT.read(into), spec_id: shown})
        hold_currencies(into, records.currencies_json())
        save_searched_pin(into, held)
        record_spec_searched(into, spec_id, searched_at)

    return hold


def _search_unavailable(unpinned: Unpinned, cause: str) -> dict[str, object]:
    return problem(
        ProblemCode.SURFACE_UNAVAILABLE,
        f"{unpinned.requirement_id!r}, an input of {unpinned.step_id!r}, pins no dataset, "
        f"and Search could not be asked for one: {cause}. The plan is sound and nothing was "
        "recorded; propose it again.",
        outcome=Outcome.REFUSED,
        detail={"search": unpinned.model_dump(mode="json")},
    )


def _scope_not_read(read: ScopeRead, cause: str) -> dict[str, object]:
    return problem(
        ProblemCode.SURFACE_UNAVAILABLE,
        f"How {read.requirement_id!r} is counted could not be read from Search: {cause}. "
        "The plan is sound and nothing was recorded; propose it again.",
        outcome=Outcome.REFUSED,
        detail={"read": read._asdict()},
    )


def _window_not_minted(wanted: WindowWanted, exc: WindowNotCopiedError) -> dict[str, object]:
    """The `SURFACE_UNAVAILABLE` problem for a copy dfo-apis did not store."""
    if exc.configuration_fault:
        say = (
            f"{wanted.requirement_id!r} could not be read over the years it states: {exc}. "
            "This deployment cannot copy datasets, so proposing the same plan again is "
            "refused again. State the years its pinned dataset already covers, or answer "
            "without it."
        )
    else:
        say = (
            f"{wanted.requirement_id!r} could not be read over the years it states: {exc}. "
            "The plan is sound and nothing was recorded; propose it again."
        )
    return problem(
        ProblemCode.SURFACE_UNAVAILABLE,
        say,
        outcome=Outcome.REFUSED,
        detail={"window": {**wanted.detail(), "code": exc.code}},
    )


def _basis_uncompiled(realignment: Realignment, cause: str) -> dict[str, object]:
    return problem(
        ProblemCode.SURFACE_UNAVAILABLE,
        f"{realignment.requirement_id!r} could not be counted the way the other inputs of "
        f"{realignment.step_id!r} are: {cause}. The plan is sound and nothing was recorded; "
        "propose it again.",
        outcome=Outcome.REFUSED,
        detail={"basis": realignment.detail()},
    )


async def with_source_reads(
    propose: Callable[[], dict[str, object]], *, state: SessionState, surface: ToolSurface
) -> dict[str, object]:
    """`propose`'s answer, once every read of a source it was refused for is made.

    A declared whole Search does not derive permits an `unsupported_ask` decline for the rest of the
    entry, since its message names that repair. A refusal the harness states earns none.
    """
    result = await _after_source_reads(propose, state=state, surface=surface)
    if (
        result.get("code") == ProblemCode.SHARE_WHOLE_UNDERIVABLE.value
        and _whole_cause(result) not in HARNESS_WHOLE_CAUSES
    ):
        record_optional_decline(state, UnsupportedOperation.UNSUPPORTED_ASK)
    return result


def _whole_cause(result: Mapping[str, object]) -> object:
    detail = result.get("detail")
    whole = detail.get("whole") if isinstance(detail, Mapping) else None
    return whole.get("cause") if isinstance(whole, Mapping) else None


async def _after_source_reads(  # noqa: PLR0911 -- one return per kind of read a refusal asks for
    propose: Callable[[], dict[str, object]], *, state: SessionState, surface: ToolSurface
) -> dict[str, object]:
    """`propose`'s answer, once every read of a source it was refused for is made.

    A refusal records nothing, so `propose` runs again once the reads are stored. Each read is asked
    for once: a refusal naming one this call already made is answered as it stands, since Search
    would answer it the same again.

    The reads one refusal asks for run at once. Their writes are made in the order the refusal names
    them, up to the first read refused, so the state is the one reading them one by one leaves.
    """
    scopes_read: set[str] = set()
    compiled: set[tuple[str, tuple[str, ...], str | None]] = set()
    while True:
        result = propose()
        pin = _first_year_wanted(result)
        if pin is not None:
            if pin in FULL_HISTORIES_SLOT.read(state):
                return result
            identity = first_year_identity(pin, state)
            if identity is None:
                return result
            try:
                history = await read_full_history(surface, pin)
            except DefinitionNotResolvedError as exc:
                return _first_year_unreadable(result, exc)
            save_full_history(state, pin, history)
            continue
        unpinned = unpinned_wanted(result)
        if unpinned:
            refused = await _held_in_order(
                (pin_by_search(surface, item) for item in unpinned), state=state
            )
            if refused is not None:
                return refused
            continue
        windows = windows_wanted(result)
        if windows:
            minted = MINTED_WINDOWS_SLOT.read(state)
            if any(item.key in minted for item in windows):
                return result
            refused = await _held_in_order((mint_window(item) for item in windows), state=state)
            if refused is not None:
                return refused
            continue
        reads = scopes_wanted(result)
        if reads:
            again = next((item for item in reads if item.spec_id in scopes_read), None)
            if again is not None:
                return _scope_unservable(
                    again,
                    f"Search's answer does not say how {again.requirement_id!r}'s dataset "
                    "is counted",
                )
            by_pin: dict[str, ScopeRead] = {}
            for item in reads:
                by_pin.setdefault(item.spec_id, item)
            held = held_sources(state)
            refused = await _held_in_order(
                (read_scope(surface, item, held=held, state=state) for item in by_pin.values()),
                state=state,
            )
            scopes_read.update(by_pin)
            if refused is not None:
                return refused
            continue
        wanted = realignments_wanted(result)
        done = {
            _alignment_key(pin.origin, pin.option_ids, pin.whole_axis)
            for pin in aligned_pins(state)
        }
        keys = [_alignment_key(item.spec_id, item.option_ids, item.whole_axis) for item in wanted]
        if not wanted or any(key in done for key in keys):
            return result
        again = next(
            (item for key, item in zip(keys, wanted, strict=True) if key in compiled), None
        )
        if again is not None:
            # Search's answer will not change within the call.
            if again.whole_axis is None:
                return result
            return share_whole_underivable(
                whole_id=again.requirement_id,
                part_spec_id=again.spec_id,
                reason=(
                    f"Search's answer for the whole of {again.spec_id} does not say how it "
                    f"serves every {again.whole_axis}"
                ),
                cause=WHOLE_REFUSED,
            )
        compiles: dict[tuple[str, tuple[str, ...], str | None], Realignment] = {}
        for key, item in zip(keys, wanted, strict=True):
            compiles.setdefault(key, item)
        refused = await _held_in_order(
            (compile_on_basis(surface, item, state=state) for item in compiles.values()),
            state=state,
        )
        compiled.update(compiles)
        if refused is not None:
            return refused


async def _held_in_order(
    reads: Iterable[Awaitable[SourceRead]], *, state: SessionState
) -> dict[str, object] | None:
    """Run `reads` at once, apply each to `state` in order, and answer the first refused.

    A refusal is answered without waiting for the reads after it, which are cancelled. Every read
    takes `state` before its first wait, so none reads what another wrote.
    """
    tasks = [asyncio.ensure_future(read) for read in reads]
    try:
        for task in tasks:
            refused = (await task)(state)
            if refused is not None:
                return refused
        return None
    finally:
        await _cancel_and_drain(tasks)


def _alignment_key(
    spec_id: str, option_ids: Iterable[str], whole_axis: str | None
) -> tuple[str, tuple[str, ...], str | None]:
    """The key of a compile. The order of the options changes nothing, so they are sorted."""
    return spec_id, in_compile_order(set(option_ids)), whole_axis
