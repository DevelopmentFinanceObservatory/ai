"""The translator's read-only look at what data exists, before anything is retrieved.

The search is built from the requirement and sources come from the log, so a model cannot invent a
source, pick one quietly from several or borrow another requirement's. An answer to a narrower ask
than the requirement states is recorded but never selectable.

Searches are counted per plan revision, a timed-out one included, so a slow server cannot buy
unbounded retries. What was found is keyed by `requirement_revision`, so an edit elsewhere in the
plan keeps it. `discovery_lock` is released during the `search` call, so concurrent calls wait one
deadline together.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import cached_property
from typing import Any, cast
from weakref import WeakValueDictionary

from common.apis.identity_view import identity_window, is_version_2
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from common.mcp.search_gap import UNREAD_IN_FULL
from pydantic import JsonValue

from harness.pipeline.evidence.check import sets_on_role
from harness.pipeline.evidence.entities import bound_refs_of, named_members, named_on_open_axes
from harness.pipeline.evidence.matching import source_requirement_matches
from harness.pipeline.results import Action, Outcome, ProblemCode, ok, problem
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.deadline import (
    DefinitionNotResolvedError,
    NoTimeLeftError,
    search_within_entry,
)
from harness.pipeline.translation.discovery.describe import (
    compact_source,
    current_draft,
    requirement_revision,
)
from harness.pipeline.translation.discovery.log import (
    PIN_HONOURING,
    DiscoveryLog,
    DiscoveryRecord,
    discovery_lock,
    holds_closed,
    kept_scope,
    load_log,
    save_log,
    session_token,
)
from harness.pipeline.translation.discovery.pins import (
    BLOCKING_WARNING_CODES,
    PartNotResolvedError,
    definition_on_record,
    narrowed_pin,
    resolved_spec,
)
from harness.pipeline.translation.discovery.resolution import (
    refusal_retryable,
    resolve_definition,
    resolve_definition_at,
)
from harness.pipeline.translation.discovery.search import search_part
from harness.pipeline.translation.referral import ReferralKind
from harness.pipeline.translation.stated_drop import (
    StatedDropAnswer,
    accepted_drops,
    note_stated_drop,
    offers_current_prices,
    stated_drop_answer,
)
from harness.plan.model.plan import (
    Plan,
    licensed_include,
    pins_moved,
    plan_revision,
    split_of,
)
from harness.plan.model.requirements import AlignedInput, DatasetRequirement, Entity, aligned_entry
from harness.plan.search.alternatives import mark_searched_axes
from harness.plan.search.answer import (
    block_source,
    dataset_id,
    outcome_from_answer,
    pin_block_held_back,
    source_of_answer,
)
from harness.plan.search.dataset_definition import read_dataset_definition
from harness.plan.search.envelope import (
    EXACT_COVERAGE,
    SOURCE_CODE_REFUSALS,
    DiscoveryOutcome,
    DiscoveryStatus,
    source_from_spec_block,
)
from harness.plan.search.groups import named_by_part, with_sets_of
from harness.plan.state.held_plan import save_plan
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    FOUND_SOURCES_SLOT,
    PIN_SOURCES_SLOT,
    PIN_VERDICTS_SLOT,
    WINDOWED_PINS_SLOT,
    AlignedPin,
    CompileKey,
    PinSource,
    PinVerdict,
    WindowedPin,
    aligned_pins,
    dataset_window,
    retrieves_period,
    scope_unread,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.source_saves import save_searched_sources
from harness.plan.state.standing import (
    DEFINITION_BLOCK_KEY,
    FOUND_BY_BLOCK_KEY,
    SHOWING_KEYS,
    compile_warnings,
    held_blocks,
    include_block,
)
from harness.plan.terms.licence import Licence, closed_range, include_for
from harness.plan.terms.records import EntityKey, ResolvedSourceMention
from harness.plan.terms.workflow import SelectedSource

logger = logging.getLogger(__name__)

# Typical plans have one to three requirements, each needing one search, so 8 leaves headroom for
# referral rounds, each of which spends a search.
DISCOVERY_CALL_BUDGET = 8

# Half the revision's budget, so a requirement stuck in referral rounds cannot spend what the others
# need.
DISCOVERY_CALL_BUDGET_PER_REQUIREMENT = 4


# A `definite` answer has no hint: it names the source.
_HINT_KIND: dict[DiscoveryStatus, ReferralKind] = {
    DiscoveryStatus.CANDIDATES: ReferralKind.SOURCE_AMBIGUOUS,
    DiscoveryStatus.NO_DATA: ReferralKind.NO_DATA,
    DiscoveryStatus.UNSUPPORTED: ReferralKind.UNSUPPORTED_ASK,
}


class _Reservations:
    """One session's in-flight `search` counters, per revision and per requirement.

    An in-flight call has reserved a slot no record yet reflects, so the budget checks count these
    beside the log. Call `reserve` and `release` with `discovery_lock` held, so two concurrent
    checks never both pass for the last slot.
    """

    def __init__(self) -> None:
        self._by_revision: Counter[str] = Counter()
        self._by_requirement: Counter[tuple[str, str]] = Counter()

    def reserve(self, revision: str, requirement_id: str) -> None:
        self._by_revision[revision] += 1
        self._by_requirement[(revision, requirement_id)] += 1

    def release(self, revision: str, requirement_id: str) -> None:
        self._by_revision[revision] -= 1
        self._by_requirement[(revision, requirement_id)] -= 1
        if self._by_revision[revision] <= 0:
            del self._by_revision[revision]
        if self._by_requirement[(revision, requirement_id)] <= 0:
            del self._by_requirement[(revision, requirement_id)]

    def in_flight(self, revision: str) -> int:
        return self._by_revision[revision]

    def requirement_in_flight(self, revision: str, requirement_id: str) -> int:
        return self._by_requirement[(revision, requirement_id)]


# Weak, so a session's reservations are collected once no call refers to them.
_RESERVATIONS: WeakValueDictionary[str, _Reservations] = WeakValueDictionary()


def _reservations(state: SessionState) -> _Reservations:
    token = session_token(state)
    reservations = _RESERVATIONS.get(token)
    if reservations is None:
        reservations = _Reservations()
        _RESERVATIONS[token] = reservations
    return reservations


def _budget_error(
    log: DiscoveryLog, revision: str, requirement_id: str, reservations: _Reservations
) -> dict[str, object] | None:
    used = log.calls(revision) + reservations.in_flight(revision)
    if used < DISCOVERY_CALL_BUDGET:
        return None
    message = (
        f"This plan revision has used every one of its {DISCOVERY_CALL_BUDGET} discovery calls."
    )
    return problem(
        ProblemCode.BUDGET_EXHAUSTED,
        message,
        outcome=Outcome.REFUSED,
        action=_budget_referral(message, timed_out_requirement=log.last_call_timed_out(revision)),
        detail={"budget": DISCOVERY_CALL_BUDGET, "used": used},
    )


def _requirement_budget_error(
    log: DiscoveryLog, revision: str, requirement_id: str, reservations: _Reservations
) -> dict[str, object] | None:
    used = log.requirement_calls(revision, requirement_id) + reservations.requirement_in_flight(
        revision, requirement_id
    )
    if used < DISCOVERY_CALL_BUDGET_PER_REQUIREMENT:
        return None
    message = (
        f"{requirement_id!r} has used {DISCOVERY_CALL_BUDGET_PER_REQUIREMENT} discovery calls in "
        f"this plan revision, half of the revision's own {DISCOVERY_CALL_BUDGET}-call budget; no "
        "single requirement may spend more."
    )
    return problem(
        ProblemCode.BUDGET_EXHAUSTED,
        message,
        outcome=Outcome.REFUSED,
        action=_budget_referral(
            message, timed_out_requirement=log.last_call_timed_out(revision, requirement_id)
        ),
        detail={
            "budget": DISCOVERY_CALL_BUDGET_PER_REQUIREMENT,
            "used": used,
            "requirement_id": requirement_id,
        },
    )


def _budget_referral(message: str, *, timed_out_requirement: str | None) -> Action:
    """The referral a spent budget makes. When the most recent `search` timed out it is
    `discovery_unavailable`, marked `budget_spent`: a retry of the same revision is refused
    before it searches, so the planner entry ends on it. Otherwise the planner may correct the
    plan.
    """
    if timed_out_requirement is None:
        return Action(
            call="return_to_planner",
            arguments={"kind": ReferralKind.DISCOVERY_BUDGET_EXHAUSTED.value, "reason": message},
        )
    return Action(
        call="return_to_planner",
        arguments={
            "kind": ReferralKind.DISCOVERY_UNAVAILABLE.value,
            "reason": message,
            "requirement_id": timed_out_requirement,
            "budget_spent": True,
        },
    )


def _dropped_phrases(
    requirement: DatasetRequirement, part: Mapping[str, object], blocked_by: Sequence[str]
) -> dict[str, list[str]]:
    dropped: dict[str, list[str]] = {}
    if "role_text_not_recognised" in blocked_by:
        dropped["role_text_not_recognised"] = [
            entity.role for entity in requirement.entities if entity.role is not None
        ]
    if "time_text_not_parsed" in blocked_by:
        dropped["time_text_not_parsed"] = [str(part["time"])]
    return dropped


def _dataset_requirement(plan: Plan, requirement_id: str) -> DatasetRequirement | dict[str, object]:
    try:
        requirement = plan.requirement(requirement_id)
    except KeyError:
        known = [r.id for r in plan.evidence_requirements]
        return problem(
            ProblemCode.REQUIREMENT_UNKNOWN,
            f"This plan records no requirement {requirement_id!r}.",
            outcome=Outcome.INVALID_INPUT,
            detail={"known": known},
        )
    if not isinstance(requirement, DatasetRequirement):
        return problem(
            ProblemCode.REQUIREMENT_NOT_A_DATASET,
            f"Requirement {requirement_id!r} is a {requirement.kind!r} requirement; only a "
            "dataset requirement is discovered.",
            outcome=Outcome.INVALID_INPUT,
            detail={"kind": requirement.kind},
        )
    return requirement


def _ready_to_search(
    state: SessionState, requirement_id: str, reservations: _Reservations
) -> tuple[Plan, DatasetRequirement, str, str] | dict[str, object]:
    plan = current_draft(state)
    if isinstance(plan, dict):
        return plan
    requirement = _dataset_requirement(plan, requirement_id)
    if isinstance(requirement, dict):
        return requirement
    revision = plan_revision(plan)
    key = requirement_revision(requirement)
    log = load_log(state)
    blocked = _budget_error(log, revision, requirement_id, reservations)
    if blocked is not None:
        return blocked
    blocked = _requirement_budget_error(log, revision, requirement_id, reservations)
    if blocked is not None:
        return blocked
    return plan, requirement, revision, key


async def _record_search(
    state: SessionState,
    record: DiscoveryRecord,
    sources: Sequence[SelectedSource] = (),
    *,
    reservations: _Reservations,
    revision: str,
    requirement_id: str,
) -> DiscoveryLog:
    """Append `record` and `sources` to a log reloaded fresh, save it, and release this call's
    reservation.

    A sibling may have written a record during the network call, so only a fresh read under the lock
    keeps both. The release follows the save under the same lock: between them a sibling's check
    would count the slot as free while it is unrecorded.
    """
    async with discovery_lock(state):
        log = load_log(state)
        log = log.with_record(record, sources)
        save_log(state, log)
        reservations.release(revision, requirement_id)
    return log


async def _recorded_source(
    records: _PinRecords,
    *,
    plan: Plan,
    revision: str,
    requirement: DatasetRequirement,
    first_year: int | None,
    surface: ToolSurface,
) -> SelectedSource | dict[str, object] | None:
    """The source of the dataset `requirement` pins, read from Search's answer for its identity on
    record, or from the stored block of a copy `propose_plan` pinned.

    An identity has no words, so the source keeps the rows Search bound for the words that found the
    dataset, and the named sets its records state where the describe states none.

    `None` when nothing on record covers the requirement's period, or Search does not answer with
    that one dataset: the caller then searches. When data-mcp or Search could not be reached it is
    `SURFACE_UNAVAILABLE` with no `action`, since the same plan can succeed later.
    """
    spec_id = requirement.source_spec_id
    copy = records.copies.get(spec_id) if spec_id is not None else None
    if spec_id is None or copy is not None:
        return (
            _minted_copy_source(records, copy, requirement=requirement, revision=revision)
            if copy is not None and copy.block is not None
            else None
        )
    recorded = definition_on_record(
        spec_id,
        held=held_blocks(records.shown, records.compiled, records.found),
        log=records.log,
    )
    identity = recorded.identity if recorded is not None else await _version_2_definition(spec_id)
    if identity is None or not _read_over_its_window(
        records, plan=plan, requirement=requirement, identity=identity, first_year=first_year
    ):
        return None
    try:
        # The rows are read after the resolve, since the discovery log may have the search that
        # found the pin by then.
        part = await resolve_definition(surface, spec_id=spec_id)
        resolved_spec(part)
        answered = dataset_id(part)
        definition = await read_dataset_definition(answered) if answered is not None else None
        source = source_of_answer(part, definition=definition)
        named = next(
            (
                rows
                for one in (spec_id, *_compiled_from(records, spec_id))
                if (
                    rows := _named_on_record(
                        _shown_block(records, one),
                        found=records.found.get(one),
                        log=records.log,
                        spec_id=one,
                        revision=revision,
                        entities=requirement.entities,
                    )
                )
                is not None
            ),
            None,
        )
        if named is not None:
            source = named_by_part(source, named, opened=None)
        source = _with_recorded_sets(source, _recorded_sets(records, spec_id, named=named))
        # Resolving an immutable pin may restate the canonical source label, so keep the aliases and
        # exclusions that produced this identity, and those of the dataset a compile was made from,
        # since an edit has no words.
        compiled_from = tuple(
            mention
            for origin in _compiled_from(records, spec_id)
            for mention in _confirmed_sources(records, origin)
        )
        return source.model_copy(
            update={
                "resolved_sources": source.resolved_sources
                + tuple(getattr(recorded, "resolved_sources", ()))
                + compiled_from
            }
        )
    except DefinitionNotResolvedError as exc:
        if not exc.retryable:
            return None
        return _unavailable(
            requirement,
            f"Search could not be asked for {spec_id!r} over {requirement.period.start} to "
            f"{requirement.period.end}: {exc}",
            exc.not_issued,
        )
    except (PartNotResolvedError, ValueError):
        return None


def _compiled_from(records: _PinRecords, spec_id: str) -> list[str]:
    return list(dict.fromkeys(pin.origin for pin in records.compiled if pin.spec_id == spec_id))


def _confirmed_sources(records: _PinRecords, spec_id: str) -> tuple[ResolvedSourceMention, ...]:
    held = held_blocks(records.shown, records.compiled, records.found)
    recorded = definition_on_record(spec_id, held=held, log=records.log)
    if mentions := tuple(getattr(recorded, "resolved_sources", ())):
        return mentions
    block = _shown_block(records, spec_id)
    if block is None:
        return ()
    try:
        return source_from_spec_block(block).resolved_sources
    except ValueError:
        return ()


def _recorded_sets(
    records: _PinRecords, spec_id: str, *, named: SelectedSource | None
) -> list[SelectedSource]:
    def read(block: Mapping[str, Any] | None) -> SelectedSource | None:
        try:
            return block_source(block) if block is not None else None
        except ValueError:
            return None

    candidates = (
        *(read(block) for block in _copied_blocks(records, spec_id)),
        named,
        records.log.recorded_source(spec_id),
        read(records.found.get(spec_id)),
    )
    return [one for one in candidates if one is not None]


def _with_recorded_sets(
    source: SelectedSource, recorded: Sequence[SelectedSource]
) -> SelectedSource:
    """`source`, the describe of a dataset with no words, with the named sets `recorded` sources
    state on each role column it states none on.

    dfo-apis' describe states a group only where the graph has a node for it, so a set a search read
    with its registry id alone is absent from it. A record of the dataset a compile or copy was made
    from lends a set only where `source` binds it.
    """
    for one in recorded:
        if one.spec_id != source.spec_id:
            source = with_sets_of(source, one)
            continue
        stated = {group.role for group in source.groups}
        added = tuple(group for group in one.groups if group.role not in stated)
        if added:
            source = source.model_copy(update={"groups": (*source.groups, *added)})
    return source


def _read_over_its_window(
    records: _PinRecords,
    *,
    plan: Plan,
    requirement: DatasetRequirement,
    identity: Mapping[str, Any],
    first_year: int | None,
) -> bool:
    """Whether `plan` reads `requirement`'s pin over the years `identity` states. The held-back
    years the plan licenses are read against the same block as admission's `_window_pins` reads.
    """
    block = include_block(
        requirement.source_spec_id or "",
        blocks=held_blocks(records.shown, records.compiled, records.found),
        copies=records.copies,
    )
    return retrieves_period(
        identity_window(identity),
        requirement,
        first_year=first_year,
        include=licensed_include(requirement, plan, block),
    )


class StoredCopyUnaskedError(RuntimeError):
    """Search could not be asked for the dataset that replaces a stored copy; the same plan can
    succeed later. `not_issued` is whether the planner entry had no time left to ask.
    """

    def __init__(self, message: str, *, requirement_id: str, not_issued: bool) -> None:
        super().__init__(message)
        self.requirement_id = requirement_id
        self.not_issued = not_issued


async def move_stored_copies(state: SessionState, *, surface: ToolSurface) -> dict[str, str]:
    """Repin each requirement of the draft that pins a copy a conversation stored before route 5
    copied windows, and return the new pin by requirement id.

    Such a copy's id names no dataset dfo-apis answers, so route 5 stores the same window under an
    id it mints. The draft is saved in place, so the plan the user approves names the dataset
    `get_data` reads. A copy Search refuses, or the plan reads over other years, is left for
    discovery to search.

    Raises:
        StoredCopyUnaskedError: If the service could not be reached or asked; the draft is unchanged.
    """
    plan = current_draft(state)
    if isinstance(plan, dict):
        return {}
    records = _PinRecords(state)
    whole_history = split_of(plan).whole_history
    minted: dict[str, WindowedPin | None] = {}
    moves: dict[str, str] = {}
    moved_from: dict[str, str] = {}
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.source_spec_id is None:
            continue
        copy = records.copies.get(requirement.source_spec_id)
        if (
            copy is None
            or copy.block is not None
            or not _read_over_its_window(
                records,
                plan=plan,
                requirement=requirement,
                identity=copy.identity,
                first_year=whole_history.get(requirement.id),
            )
        ):
            continue
        if copy.spec_id not in minted:
            try:
                minted[copy.spec_id] = await _route_5_copy(surface, copy)
            except DefinitionNotResolvedError as exc:
                raise StoredCopyUnaskedError(
                    f"Search could not be asked for {copy.spec_id!r} over "
                    f"{requirement.period.start} to {requirement.period.end}: {exc}",
                    requirement_id=requirement.id,
                    not_issued=exc.not_issued,
                ) from exc
        if (moved := minted[copy.spec_id]) is not None:
            moves[requirement.id] = moved.spec_id
            moved_from[requirement.id] = copy.spec_id
    if not moves:
        return {}
    WINDOWED_PINS_SLOT.write(
        state, [*records.copies.values(), *(copy for copy in minted.values() if copy is not None)]
    )
    PIN_VERDICTS_SLOT.write(
        state,
        [
            verdict.model_copy(update={"spec_id": moves[verdict.requirement_id]})
            if moved_from.get(verdict.requirement_id) == verdict.spec_id
            else verdict
            for verdict in records.verdicts.values()
        ],
    )
    save_plan(state, pins_moved(plan, moves))
    return moves


async def _route_5_copy(surface: ToolSurface, copy: WindowedPin) -> WindowedPin | None:
    """The dataset route 5 stores for `copy`'s window, held as a copy of its origin. `None`, logged,
    where Search refuses the edit or answers it with no dataset route 6 stores.

    Raises:
        DefinitionNotResolvedError: If the call did not complete and can succeed later.
    """
    try:
        window = identity_window(copy.identity)
        if window is None:
            raise ValueError("the copy states no window")
        part = await resolve_definition(
            surface, spec_id=copy.windowed_from, set={"window": dataset_window(window)}
        )
        block = resolved_spec(part)
    except DefinitionNotResolvedError as exc:
        if exc.retryable:
            raise
        reason: Exception = exc
    except (PartNotResolvedError, ValueError) as exc:
        reason = exc
    else:
        answered = cast("str", block["spec_id"])
        definition = await read_dataset_definition(answered)
        if definition is not None:
            return WindowedPin(
                spec_id=answered,
                identity=dict(definition),
                windowed_from=copy.windowed_from,
                resolved_sources=copy.resolved_sources,
                block=block,
            )
        reason = ValueError(f"route 6 holds no definition for {answered}")
    logger.info(
        "stored copy %s of %s not copied through route 5: %s",
        copy.spec_id,
        copy.windowed_from,
        reason,
    )
    return None


async def _version_2_definition(spec_id: str) -> Mapping[str, Any] | None:
    """The definition dfo-apis stores for a `/v2` dataset no search of the session found, such as
    one a fetch stored. `None` for any other dataset, or where dfo-apis did not serve it.
    """
    definition = await read_dataset_definition(spec_id)
    if definition is None or not is_version_2(definition):
        return None
    return definition


def _minted_copy_source(
    records: _PinRecords, copy: WindowedPin, *, requirement: DatasetRequirement, revision: str
) -> SelectedSource | None:
    """The source of `copy`, read from its stored block with no call. It keeps the rows Search bound
    for the dataset it copies, and the named sets that dataset's records state where the copy
    binds them.
    """
    assert copy.block is not None
    try:
        source = block_source(copy.block, definition=copy.identity)
    except ValueError:
        return None
    named = _named_on_record(
        _shown_block(records, copy.windowed_from),
        found=records.found.get(copy.windowed_from),
        log=records.log,
        spec_id=copy.windowed_from,
        revision=revision,
        entities=requirement.entities,
    )
    for base in _recorded_sets(records, copy.windowed_from, named=named):
        source = with_sets_of(source, base)
    if named is not None:
        source = named_by_part(source, named, opened=None)
    return source.model_copy(
        update={"resolved_sources": source.resolved_sources + copy.resolved_sources}
    )


def _named_on_record(
    block: Mapping[str, Any] | None,
    *,
    found: Mapping[str, Any] | None,
    log: DiscoveryLog,
    spec_id: str,
    revision: str,
    entities: Sequence[Entity] = (),
) -> SelectedSource | None:
    """The source on record for `spec_id` with the rows Search bound for the words that found it, or
    `None`: the one whose rows bind most of `entities`, the first on a tie.

    The searches of the draft being translated (`revision`) are passed over: its requirements are
    discovered concurrently, so whether a sibling's search is on record yet depends on timing, and
    two translations of one draft would read different rows.
    """
    if found is not None and found.get(FOUND_BY_BLOCK_KEY) == revision:
        found = None
    best: SelectedSource | None = None
    best_bound = -1
    for candidate in (
        _block_rows(block, spec_id),
        log.bound_source(spec_id, excluding_revision=revision, entities=entities),
        _block_rows(found, spec_id),
    ):
        if candidate is None:
            continue
        bound = sum(1 for entity in entities if bound_refs_of(entity, candidate))
        if bound > best_bound:
            best, best_bound = candidate, bound
    return best


def _shown_block(records: _PinRecords, spec_id: str) -> Mapping[str, Any] | None:
    return include_block(
        spec_id, blocks=held_blocks(records.shown, records.compiled, {}), copies=records.copies
    )


def _copied_blocks(records: _PinRecords, spec_id: str) -> list[Mapping[str, Any]]:
    origins = [spec_id, *_compiled_from(records, spec_id)]
    return [block for origin in dict.fromkeys(origins) if (block := _shown_block(records, origin))]


def _block_rows(block: Mapping[str, Any] | None, spec_id: str) -> SelectedSource | None:
    if block is None:
        return None
    try:
        source = source_from_spec_block(block)
    except ValueError as exc:
        logger.warning(
            "the spec block on record for %s is unreadable (%s); its rows are passed over",
            spec_id,
            type(exc).__name__,
        )
        return None
    return source if source.bound_refs else None


async def _licensed_outcome(
    surface: ToolSurface,
    outcome: DiscoveryOutcome,
    *,
    plan: Plan,
    requirement: DatasetRequirement,
) -> DiscoveryOutcome:
    """`outcome`, a `definite` answer for an unpinned `requirement`, with each source's window
    opting only into the held-back classes the user's words license.

    Search may opt into a partly reported or projected year that the planner wrote and the user may
    not have, so such a source is copied over the licensed window. The copy keeps the rows and
    source mentions of the first answer, since an edit has no words.

    Raises:
        DefinitionNotResolvedError: If the `resolve_definition` call did not complete.
        PartNotResolvedError: If Search did not answer the licensed window with one dataset.
    """
    if outcome.status is not DiscoveryStatus.DEFINITE or requirement.source_spec_id is not None:
        return outcome
    licence = Licence(named=plan.named_years, projection=plan.projection_asked)
    sources: list[SelectedSource] = []
    blocks: list[dict[str, Any]] = []
    for source, block in zip(outcome.sources, outcome.blocks, strict=True):
        identity = source.identity
        window = identity_window(identity) if identity is not None else None
        if window is None:
            sources.append(source)
            blocks.append(block)
            continue
        licensed = {key: value for key, value in window.items() if key != "include"}
        years = closed_range(window)
        if years is not None and (
            granted := include_for(*years, licence=licence, runs=pin_block_held_back(block))
        ):
            licensed["include"] = list(granted)
        if licensed == window:
            sources.append(source)
            blocks.append(block)
            continue
        part = await resolve_definition(
            surface, spec_id=source.spec_id, set={"window": dataset_window(licensed)}
        )
        resolved_spec(part)
        again = await _with_definitions(outcome_from_answer({"parts": [part]}))
        licensed_source = named_by_part(again.sources[0], source, opened=None)
        licensed_source = licensed_source.model_copy(
            update={"resolved_sources": licensed_source.resolved_sources + source.resolved_sources}
        )
        sources.append(licensed_source)
        blocks.append(
            {
                **again.blocks[0],
                "_bound_refs": [row.model_dump(mode="json") for row in licensed_source.bound_refs],
                "_resolved_sources": [
                    mention.model_dump(mode="json") for mention in licensed_source.resolved_sources
                ],
            }
        )
    return outcome.model_copy(update={"sources": tuple(sources), "blocks": tuple(blocks)})


def _resolve_pin_block(  # noqa: PLR0911 -- one return per record a pin's block is read from
    records: _PinRecords, *, plan: Plan, requirement: DatasetRequirement
) -> tuple[Mapping[str, Any], Mapping[str, Any] | None] | None:
    """The spec block of the dataset `requirement` pins, with its `/v2` definition, or `None` when
    none was carried forward.

    A dataset the planner was shown is reused only when `requirement` is the only one pinning it:
    with several, nothing tells which one the search that returned it was about. The compiler checks
    the reused source's entities and window.

    A copy a conversation stored before route 5 copied windows reads `None`. `pin_source` does not
    read a pin that answers a narrower question here.
    """
    pin = requirement.source_spec_id
    if pin is None:
        return None
    copy = records.copies.get(pin)
    if copy is not None and copy.block is not None:
        return copy.block, copy.identity
    held = records.alignments
    entry = aligned_entry(requirement, held)
    if entry is not None:
        compiled = next((p for p in records.compiled if p.key == entry.key), None)
        if compiled is None or compiled.block is None:
            return None
        return compiled.block, compiled.definition
    source = records.shown.get(pin)
    if source is None:
        return None
    pinning = [
        item
        for item in plan.evidence_requirements
        if isinstance(item, DatasetRequirement)
        and item.source_spec_id == pin
        and aligned_entry(item, held) is None
    ]
    if len(pinning) != 1:
        return None
    block = source.spec_block(pin)
    return (block, source.definition) if block is not None else None


class _PinRecords:
    """What session state records of the pins a plan states. Each record is parsed on first use, so
    a pin that admission's verdict settles reads neither the log nor the blocks.
    """

    def __init__(self, state: SessionState) -> None:
        self._state = state

    @cached_property
    def copies(self) -> Mapping[str, WindowedPin]:
        return WINDOWED_PINS_SLOT.read(self._state)

    @cached_property
    def alignments(self) -> Mapping[str, AlignedInput]:
        return ALIGNMENTS_SLOT.read(self._state)

    @cached_property
    def shown(self) -> Mapping[str, PinSource]:
        return PIN_SOURCES_SLOT.read(self._state)

    @cached_property
    def compiled(self) -> tuple[AlignedPin, ...]:
        return aligned_pins(self._state)

    @cached_property
    def found(self) -> Mapping[str, Mapping[str, Any]]:
        return FOUND_SOURCES_SLOT.read(self._state)

    @cached_property
    def compile_warnings(self) -> Mapping[CompileKey, tuple[str, ...]]:
        return compile_warnings(self._state)

    @cached_property
    def verdicts(self) -> Mapping[str, PinVerdict]:
        return PIN_VERDICTS_SLOT.read(self._state)

    @cached_property
    def log(self) -> DiscoveryLog:
        return load_log(self._state)


def _narrowed(records: _PinRecords, requirement: DatasetRequirement) -> bool:
    """Whether the pin answers a narrower question. Admission's verdict stands, so admission and the
    translator never disagree on one. A pin with no verdict, as in a plan recorded before
    verdicts or one whose pin moved since, is judged from the records.
    """
    pin = requirement.source_spec_id
    if pin is None:
        return False
    copy = records.copies.get(pin)
    origin = copy.windowed_from if copy is not None else pin
    verdict = records.verdicts.get(requirement.id)
    if verdict is not None and verdict.spec_id in {pin, origin}:
        return verdict.narrowed
    entry = aligned_entry(
        requirement.model_copy(update={"source_spec_id": origin}), records.alignments
    )
    return narrowed_pin(
        origin,
        entry=entry,
        shown=records.shown,
        compiled=records.compiled,
        recorded=records.compile_warnings,
    )


def _block_source(
    records: _PinRecords, *, plan: Plan, requirement: DatasetRequirement
) -> SelectedSource | None:
    """The source of the pinned dataset's block, when it covers `requirement.period` exactly. `None`
    for a copy route 5 stored: its block states no words, so `_recorded_source` reads it with the
    rows of the dataset it copies.
    """
    copy = records.copies.get(requirement.source_spec_id or "")
    if copy is not None and copy.block is not None:
        return None
    held = _resolve_pin_block(records, plan=plan, requirement=requirement)
    if held is None:
        return None
    block, definition = held
    try:
        source = block_source(block, definition=definition)
    except ValueError:
        return None
    if source.coverage_kind != EXACT_COVERAGE or source.coverage_window != requirement.period:
        return None
    return source


async def _source_from_resolve_pin(
    state: SessionState,
    *,
    plan: Plan,
    requirement: DatasetRequirement,
    requirement_id: str,
    surface: ToolSurface,
) -> dict[str, object] | None:
    """Build and record `requirement`'s source from what this turn already has, with no `search`
    call. `None` when nothing holds one, and the caller then searches.

    A pin that does not leave open every side `across` asks for, or that leaves open the side a
    named entity is on, is recorded as set aside and searched for again. So "Japan's ODA to Kenya"
    pinned to every donor's aid to Kenya may not take Japan's aid to every recipient.

    A source read only off the discovery log serves that check alone and never honours the pin: its
    identity has the window of the search that found it. A whole is never searched for.
    """
    if requirement.whole_of is not None and (
        referred := _whole_referral(state, plan=plan, requirement=requirement)
    ):
        return referred
    read = await pin_source(
        state,
        plan=plan,
        revision=plan_revision(plan),
        requirement=requirement,
        first_year=split_of(plan).whole_history.get(requirement.id),
        surface=surface,
    )
    if requirement.whole_of is not None:
        return await _settled_whole(state, plan=plan, requirement=requirement, read=read)
    if read is None or isinstance(read, dict):
        return read
    source, honoured = read
    if holds_closed(requirement, source):
        reason = f"it holds closed a side `across` {list(requirement.across)!r} asks for"
    elif unbound := named_on_open_axes(requirement, source):
        reason = f"it leaves open the side {[entity.name for entity in unbound]!r} sit on"
    elif not honoured:
        return None
    else:
        reason = None
    if reason is not None:
        set_aside = DiscoveryRecord(
            revision=plan_revision(plan),
            tool="pin",
            requirement_id=requirement_id,
            requirement_key=requirement_revision(requirement),
            spec_ids=(source.spec_id,),
            variable_sent=requirement.measure,
            detail=f"set aside: {reason}",
        )
        async with discovery_lock(state):
            log = load_log(state)
            save_log(state, log.with_record(set_aside, (source,)))
        return None
    log = await record_honoured_pin(state, plan=plan, requirement=requirement, source=source)
    return ok(
        requirement_id=requirement_id,
        status=DiscoveryStatus.DEFINITE.value,
        searched_as=requirement.measure,
        sources=[compact_source(source, selectable=True)],
        detail=None,
        warnings=[],
        budget_remaining=DISCOVERY_CALL_BUDGET - log.calls(plan_revision(plan)),
    )


async def _settled_whole(
    state: SessionState,
    *,
    plan: Plan,
    requirement: DatasetRequirement,
    read: tuple[SelectedSource, bool] | dict[str, object] | None,
) -> dict[str, object]:
    """The source of the whole `requirement` from its pin, with no search: a search could only find
    another population.

    The whole is referred back where no reader has its pin over its period. A pin whose block is on
    record and does not read as a source, as one naming a class of party this release does not know,
    is refused and ends the turn: the part's block has the same field, so settling the part again
    cannot help.
    """
    if isinstance(read, dict):
        return read
    assert requirement.whole_of is not None
    part = requirement.whole_of.part
    if read is None or not read[1]:
        if (unread := _unreadable_block(state, plan=plan, requirement=requirement)) is not None:
            return unread
        return _unsettled_whole(
            requirement,
            f"{requirement.id!r} is the whole of {part!r}, counted from its part's dataset "
            f"with no search, and its pin {requirement.source_spec_id!r} cannot be read over "
            f"{requirement.period.start} to {requirement.period.end}: the part's search "
            "answered a narrower question, or nothing on record describes the pin over "
            "those years",
        )
    source, _ = read
    log = await record_honoured_pin(state, plan=plan, requirement=requirement, source=source)
    return ok(
        requirement_id=requirement.id,
        status=DiscoveryStatus.DEFINITE.value,
        searched_as=requirement.measure,
        sources=[compact_source(source, selectable=True)],
        detail=None,
        warnings=[],
        budget_remaining=DISCOVERY_CALL_BUDGET - log.calls(plan_revision(plan)),
    )


def _whole_referral(
    state: SessionState, *, plan: Plan, requirement: DatasetRequirement
) -> dict[str, object] | None:
    """The whole referred back where it has no pin, or was compiled from another dataset than its
    part is pinned to; `None` otherwise. Neither needs a reader, so this is asked first.
    """
    assert requirement.whole_of is not None
    part = requirement.whole_of.part
    if requirement.source_spec_id is None:
        return _unsettled_whole(
            requirement,
            f"{requirement.id!r} is the whole of {part!r}, counted from its part's dataset "
            "with no search, and states no pin to that count",
        )
    records = _PinRecords(state)
    origin = _whole_origin(records, requirement)
    settled = _settled_part_pins(records, plan, part)
    if origin is not None and origin not in settled:
        return _unsettled_whole(
            requirement,
            f"{requirement.id!r} is the whole of {part!r}, and its pin "
            f"{requirement.source_spec_id!r} was counted from {origin!r}, while {part!r} is "
            f"pinned to {sorted(settled)!r}",
        )
    return None


def _unreadable_block(
    state: SessionState, *, plan: Plan, requirement: DatasetRequirement
) -> dict[str, object] | None:
    held = _resolve_pin_block(_PinRecords(state), plan=plan, requirement=requirement)
    if held is None:
        return None
    block, definition = held
    try:
        block_source(block, definition=definition)
    except ValueError as exc:
        return problem(
            ProblemCode.SEARCH_REFUSED,
            f"The spec block on record for {requirement.id!r}'s pin "
            f"{requirement.source_spec_id!r} could not be read as a source.",
            outcome=Outcome.REFUSED,
            detail={
                "parse_error": str(exc),
                "budget_remaining": DISCOVERY_CALL_BUDGET
                - load_log(state).calls(plan_revision(plan)),
            },
        )
    return None


def _unsettled_whole(requirement: DatasetRequirement, reason: str) -> dict[str, object]:
    assert requirement.whole_of is not None
    part = requirement.whole_of.part
    return _referred_answer(
        requirement,
        kind=ReferralKind.REQUIREMENT_UNMEETABLE,
        code=ProblemCode.SHARE_WHOLE_UNDERIVABLE,
        message=(
            f"{reason}. Settle {part!r} on a dataset that answers it, and propose the plan "
            "again so the whole is compiled from it"
        ),
        detail={"requirement_id": requirement.id},
    )


def _whole_origin(records: _PinRecords, whole: DatasetRequirement) -> str | None:
    entry = records.alignments.get(whole.id)
    return entry.origin if entry is not None and entry.whole_axis is not None else None


def _settled_part_pins(records: _PinRecords, plan: Plan, part_id: str) -> set[str]:
    part = plan.requirement(part_id)
    if not isinstance(part, DatasetRequirement) or part.source_spec_id is None:
        return set()
    copy = records.copies.get(part.source_spec_id)
    return {part.source_spec_id, *((copy.windowed_from,) if copy is not None else ())}


async def pin_source(
    state: SessionState,
    *,
    plan: Plan,
    revision: str,
    requirement: DatasetRequirement,
    first_year: int | None,
    surface: ToolSurface,
) -> tuple[SelectedSource, bool] | dict[str, object] | None:
    """The source `requirement`'s pin names, and whether it is honoured: held by the block or
    identity reader over the requirement's period.

    `plan` may be the draft as the model wrote it (`authored`), whose revision differs from
    `revision`. A source read only off the discovery log is not honoured and serves the scope check
    alone. Nor is one that does not confirm the `source` or `source_code` the requirement states, or
    that leaves a set the requirement reads as members unbound: with no row for its words a set is
    named by Search's label alone, so the caller searches with the requirement's words.
    """
    records = _PinRecords(state)
    source: SelectedSource | dict[str, object] | None = None
    if not _narrowed(records, requirement):
        source = _block_source(records, plan=plan, requirement=requirement)
        if source is None:
            source = await _recorded_source(
                records,
                plan=plan,
                revision=revision,
                requirement=requirement,
                first_year=first_year,
                surface=surface,
            )
    if isinstance(source, dict):
        return source
    honoured = source is not None
    if source is None and requirement.source_spec_id is not None:
        # Read again: the requirements beside this one record what they find while Search answers
        # this one's identity.
        source = load_log(state).recorded_source(requirement.source_spec_id)
    if source is None:
        return None
    if (
        requirement.source is not None or requirement.source_code is not None
    ) and not source_requirement_matches(requirement=requirement, source=source):
        # The pin's scope is retained, so a replacement cannot silently widen a closed group.
        honoured = False
    elif honoured and _unbound_sets(requirement, source):
        honoured = False
    return source.model_copy(update={"searched_as": requirement.measure}), honoured


def _unbound_sets(requirement: DatasetRequirement, source: SelectedSource) -> tuple[Entity, ...]:
    """The sets `requirement` names by their members that no row of `source` binds and that name
    nothing in it.

    An entity not read as members may be a country written other than its label, as "US" beside
    "United States of America", which the graph resolves, so it is left out.
    """
    return tuple(
        entity
        for entity in requirement.entities
        if entity.members
        and entity.dcid is None
        and sets_on_role(entity, source)
        and not bound_refs_of(entity, source)
        and not named_members(entity, source)
    )


async def record_honoured_pin(
    state: SessionState,
    *,
    plan: Plan,
    requirement: DatasetRequirement,
    source: SelectedSource,
) -> DiscoveryLog:
    record = DiscoveryRecord(
        revision=plan_revision(plan),
        tool="pin",
        requirement_id=requirement.id,
        requirement_key=requirement_revision(requirement),
        status=DiscoveryStatus.DEFINITE,
        spec_ids=(source.spec_id,),
        variable_sent=requirement.measure,
    )
    async with discovery_lock(state):
        log = load_log(state).with_record(record, (source,))
        save_log(state, log)
    return log


async def _discovery_start(
    state: SessionState,
    requirement_id: str,
    reservations: _Reservations,
    *,
    surface: ToolSurface,
) -> dict[str, object] | tuple[Plan, DatasetRequirement, str, str]:
    """What a search needs, with this call's reservation made; or the source honoured from the pin,
    or the problem.

    The pin check runs before the budget check: it spends no call, so a pin must never be refused
    for a budget it does not touch. The budget check and its reservation are one critical section.
    """
    plan = current_draft(state)
    if isinstance(plan, dict):
        return plan
    requirement = _dataset_requirement(plan, requirement_id)
    if isinstance(requirement, dict):
        return requirement
    pinned = await _source_from_resolve_pin(
        state,
        plan=plan,
        requirement=requirement,
        requirement_id=requirement_id,
        surface=surface,
    )
    if pinned is not None:
        return pinned
    async with discovery_lock(state):
        ready = _ready_to_search(state, requirement_id, reservations)
        if isinstance(ready, dict):
            return ready
        plan, requirement, revision, key = ready
        reservations.reserve(revision, requirement_id)
    return plan, requirement, revision, key


def _referred_answer(
    requirement: DatasetRequirement,
    *,
    kind: ReferralKind,
    code: ProblemCode,
    message: str,
    detail: Mapping[str, Any],
) -> dict[str, object]:
    return problem(
        code,
        message,
        outcome=Outcome.REFUSED,
        action=Action(
            call="return_to_planner",
            arguments={"kind": kind.value, "requirement_id": requirement.id, "reason": message},
        ),
        detail=dict(detail),
    )


def _unavailable(
    requirement: DatasetRequirement,
    message: str,
    not_issued: bool,
    *,
    detail: dict[str, JsonValue] | None = None,
) -> dict[str, object]:
    """The problem for a data-service call that did not complete.

    A call the planner entry had no time to issue is referred back marked `not_issued`, which ends
    the entry. Any other failure names no `action`.
    """
    action = None
    if not_issued:
        action = Action(
            call="return_to_planner",
            arguments={
                "kind": ReferralKind.DISCOVERY_UNAVAILABLE.value,
                "requirement_id": requirement.id,
                "reason": message,
                "not_issued": True,
            },
        )
    return problem(
        ProblemCode.SURFACE_UNAVAILABLE,
        message,
        outcome=Outcome.REFUSED,
        action=action,
        detail=detail,
    )


def _ask_not_understood(
    requirement: DatasetRequirement,
    part: Mapping[str, object],
    *,
    blocked_by: Sequence[str],
    warnings: list[dict[str, Any]],
    budget_remaining: int,
) -> dict[str, object]:
    dropped = _dropped_phrases(requirement, part, blocked_by)
    return _referred_answer(
        requirement,
        kind=ReferralKind.ASK_NOT_UNDERSTOOD,
        code=ProblemCode.ASK_NOT_UNDERSTOOD,
        message=(
            f"search did not understand part of the ask for {requirement.id!r} and "
            f"answered without it: {dropped!r}. The answer is to a narrower ask than "
            "the requirement states, so it is not selectable."
        ),
        detail={"dropped": dropped, "warnings": warnings, "budget_remaining": budget_remaining},
    )


def _stated_choice_dropped(
    requirement: DatasetRequirement,
    dropped: StatedDropAnswer,
    *,
    state: SessionState,
    budget_remaining: int,
) -> dict[str, object]:
    """The refusal for a definite answer that left out choices the requirement's words state, held
    for the planner to put to the user, since no dataset found counts the requirement as its
    words state.
    """
    reason = dropped.reason(requirement)
    note_stated_drop(state, requirement, dropped)
    return problem(
        ProblemCode.STATED_CHOICE_NOT_APPLIED,
        reason,
        outcome=Outcome.REFUSED,
        action=Action(
            call="return_to_planner",
            arguments={
                "kind": ReferralKind.REQUIREMENT_UNMEETABLE.value,
                "requirement_id": requirement.id,
                "reason": reason,
                "stop_code": ProblemCode.STATED_CHOICE_NOT_APPLIED.value,
            },
        ),
        detail={
            **dropped.detail(requirement),
            "budget_remaining": budget_remaining,
        },
    )


async def _with_definitions(outcome: DiscoveryOutcome) -> DiscoveryOutcome:
    """`outcome` with the definition dfo-apis stores for each `definite` source as its `identity`. A
    source whose dataset route 6 does not serve, or whose definition does not read, keeps no
    identity, and the evidence check refuses it.
    """
    if outcome.status is not DiscoveryStatus.DEFINITE:
        return outcome
    definitions = await asyncio.gather(
        *(read_dataset_definition(source.spec_id) for source in outcome.sources)
    )
    sources = tuple(
        _with_definition(source, block, definition)
        for source, block, definition in zip(
            outcome.sources, outcome.blocks, definitions, strict=True
        )
    )
    return outcome.model_copy(update={"sources": sources})


def _with_definition(
    source: SelectedSource, block: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> SelectedSource:
    if definition is None:
        return source
    try:
        return block_source(block, definition=definition)
    except ValueError as exc:
        logger.warning("the definition of %s does not read as a source: %s", source.spec_id, exc)
        return source


async def _searched_outcome(
    meta: Mapping[str, object],
    *,
    entities: Sequence[EntityKey],
    request: Mapping[str, object] | None = None,
) -> DiscoveryOutcome:
    """What discovery's `search` answered, read from the result's `_meta`. `entities` must be in the
    order the part sent them.

    Raises:
        ValueError: If the result has no answer, or the answer is not readable as an outcome.
    """
    answer = meta.get(SEARCH_ANSWER_META_KEY)
    if not isinstance(answer, Mapping):
        raise ValueError(
            f"the search result carries no answer under _meta[{SEARCH_ANSWER_META_KEY!r}]"
        )
    return await _with_definitions(
        outcome_from_answer(
            cast("Mapping[str, object]", answer), entities=entities, request=request
        )
    )


def found_blocks(outcome: DiscoveryOutcome) -> dict[str, dict[str, Any]]:
    """The block of each source `outcome` names, by `spec_id`, so a pin of one a referral offers
    reads its block as a shown one's.

    Discovery searches the planner's words, so each axis a block's scope choices settled other than
    by default is marked as the planner's. A block of an answer that is not definite is marked
    unread.
    """
    definite = outcome.status is DiscoveryStatus.DEFINITE
    found: dict[str, dict[str, Any]] = {}
    for source, block in zip(outcome.sources, outcome.blocks, strict=True):
        held = dict(block) if definite else scope_unread(block)
        if source.identity is not None and is_version_2(source.identity):
            held[DEFINITION_BLOCK_KEY] = dict(source.identity)
        digest: dict[str, Any] = {"spec_block": held}
        mark_searched_axes(digest, spec_id=source.spec_id)
        found[source.spec_id] = digest["spec_block"]
    return found


async def read_found_scope(
    surface: ToolSurface, spec_id: str, *, held: Mapping[str, PinSource], state: SessionState
) -> dict[str, Mapping[str, Any]]:
    """The block on record for `spec_id`, a source held with no scope choices, read again from the
    dataset's describe, which marks no axis as the planner's.

    `held` and `state` are read before the call waits on Search, so reads made at once read none of
    each other's writes.

    Raises:
        DefinitionNotResolvedError: If the call did not complete or Search refused it.
        PartNotResolvedError: If Search does not answer with the one dataset `spec_id` names.
        ValueError: If no definition of `spec_id` is on record.
    """
    recorded = definition_on_record(spec_id, held=held, log=load_log(state))
    if recorded is None:
        raise ValueError(f"no definition of {spec_id} is on record")
    source = held.get(spec_id)
    block = source.spec_block(spec_id) if source is not None else None
    part, _ = await resolve_definition_at(surface, spec_id=spec_id)
    read = resolved_spec(part)
    kept = {key: block[key] for key in SHOWING_KEYS if key in block} if block is not None else {}
    return {spec_id: {**read, **kept}}


def build_discover_source(*, surface: ToolSurface) -> Callable[..., Awaitable[dict[str, object]]]:
    async def discover_source(  # noqa: PLR0911 -- one return per way an answer is refused
        requirement_id: str,
        state: SessionState,
    ) -> dict[str, object]:
        """Find what data exists for one dataset requirement.

        An answer that is not `definite` has an `action` to follow, unless the requirement pins a
        `source_spec_id` the answer confirms: that pin is then the source, settled.
        """
        reservations = _reservations(state)
        started = await _discovery_start(state, requirement_id, reservations, surface=surface)
        if isinstance(started, dict):
            return started
        plan, requirement, revision, key = started

        variable = requirement.measure
        held = load_log(state).named_open_pin(requirement)
        part = search_part(
            requirement,
            variable,
            kept=() if held is None else kept_scope(plan, requirement, held),
        )

        async def _finish(
            record: DiscoveryRecord, sources: Sequence[SelectedSource] = ()
        ) -> DiscoveryLog:
            return await _record_search(
                state,
                record,
                sources,
                reservations=reservations,
                revision=revision,
                requirement_id=requirement_id,
            )

        try:
            answer = await search_within_entry(surface, {"parts": [part]})
        except ToolSurfaceUnavailableError as exc:
            if isinstance(exc, NoTimeLeftError):
                # Never issued, so nothing is spent.
                async with discovery_lock(state):
                    reservations.release(revision, requirement_id)
                    log = load_log(state)
            else:
                # A timeout still spends the call, and `transport_failed` means it can never be
                # selected.
                log = await _finish(
                    DiscoveryRecord(
                        revision=revision,
                        tool="search",
                        requirement_id=requirement_id,
                        requirement_key=key,
                        variable_sent=variable,
                        detail=str(exc),
                        transport_failed=True,
                    )
                )
            return _unavailable(
                requirement,
                str(exc),
                isinstance(exc, NoTimeLeftError),
                detail={"budget_remaining": DISCOVERY_CALL_BUDGET - log.calls(revision)},
            )
        except BaseException:
            # An unexpected exception spends nothing, so its reservation must not linger, or a
            # following call would be refused for a budget nothing was spent from.
            async with discovery_lock(state):
                reservations.release(revision, requirement_id)
            raise

        record = DiscoveryRecord(
            revision=revision,
            tool="search",
            requirement_id=requirement_id,
            requirement_key=key,
            variable_sent=variable,
        )
        if answer.is_error:
            unreached = refusal_retryable(answer)
            log = await _finish(
                record.model_copy(
                    update={"detail": "search refused", "transport_failed": unreached}
                )
            )
            if unreached:
                return _unavailable(
                    requirement,
                    "data-mcp could not reach a service this search needs.",
                    False,
                    detail={"budget_remaining": DISCOVERY_CALL_BUDGET - log.calls(revision)},
                )
            return problem(
                ProblemCode.SEARCH_REFUSED,
                "data-mcp refused this search.",
                outcome=Outcome.REFUSED,
                detail={
                    "refusal": answer.structured_content,
                    "budget_remaining": DISCOVERY_CALL_BUDGET - log.calls(revision),
                },
            )
        read: DiscoveryOutcome | None = None
        dropped: StatedDropAnswer | None = None
        try:
            read = await _searched_outcome(
                answer.meta or {},
                entities=[
                    EntityKey(name=entity.name, role=entity.role) for entity in requirement.entities
                ],
                request=part,
            )
            # Read off the search's blocks: a block resolved again over the licensed window reads no
            # words, so it states no drop of what the words asked for.
            dropped = (
                stated_drop_answer(
                    read.sources[0].spec_id, read.blocks[0], accepted=accepted_drops(state)
                )
                if read.status is DiscoveryStatus.DEFINITE
                and requirement.source_spec_id is None
                and len(read.blocks) == 1
                else None
            )
            outcome = await _licensed_outcome(surface, read, plan=plan, requirement=requirement)
        except (DefinitionNotResolvedError, PartNotResolvedError, ValueError) as exc:
            # An answer read but not licensed may serve years the user's words do not license, so it
            # is spent and never selected.
            log = await _finish(
                record.model_copy(update={"detail": str(exc), "transport_failed": read is not None})
            )
            budget = DISCOVERY_CALL_BUDGET - log.calls(revision)
            return (
                problem(
                    ProblemCode.SEARCH_REFUSED,
                    "data-mcp answered with an envelope that could not be read.",
                    outcome=Outcome.REFUSED,
                    detail={"parse_error": str(exc), "budget_remaining": budget},
                )
                if read is None
                else _unavailable(
                    requirement,
                    f"Search could not be asked for {requirement.id!r} over the years the "
                    f"user's words license: {exc}",
                    isinstance(exc, DefinitionNotResolvedError) and exc.not_issued,
                    detail={"budget_remaining": budget},
                )
            )

        sources = tuple(
            source.model_copy(update={"searched_as": variable}) for source in outcome.sources
        )
        narrowed_by = tuple(
            dict.fromkeys(w.code for w in outcome.warnings if w.code in BLOCKING_WARNING_CODES)
        )
        # An answer counting another option than the words state is never a source for the
        # requirement, so its record is blocked too.
        blocked_by = (
            narrowed_by
            if dropped is None
            else (*narrowed_by, ProblemCode.STATED_CHOICE_NOT_APPLIED.value)
        )
        log = await _finish(
            record.model_copy(
                update={
                    "status": outcome.status,
                    "spec_ids": tuple(s.spec_id for s in sources),
                    "detail": outcome.detail,
                    "reason": outcome.reason,
                    "gap": outcome.gap,
                    "ambiguous_sources": outcome.ambiguous_sources,
                    "ambiguous_entities": outcome.ambiguous_entities,
                    "warnings": outcome.warnings,
                    "blocked_by": blocked_by,
                }
            ),
            sources,
        )
        warnings = [w.model_dump(mode="json", exclude_none=True) for w in outcome.warnings]
        budget_remaining = DISCOVERY_CALL_BUDGET - log.calls(revision)

        if narrowed_by:
            return _ask_not_understood(
                requirement,
                part,
                blocked_by=narrowed_by,
                warnings=warnings,
                budget_remaining=budget_remaining,
            )
        if dropped is not None:
            (source,) = sources
            return _stated_choice_dropped(
                requirement,
                dropped._replace(
                    spec_id=source.spec_id,
                    current_prices=offers_current_prices(
                        requirement.id, plan.evidence_requirements
                    ),
                ),
                state=state,
                budget_remaining=budget_remaining,
            )

        # A pinned `spec_id` among a `no_data` answer's nearest series has not been found: saying
        # otherwise sends the model back for a source discovery will not hand it.
        honoured = {s.spec_id for s in sources} if outcome.status in PIN_HONOURING else set[str]()
        pin_honoured = (
            requirement.source_spec_id is not None and requirement.source_spec_id in honoured
        )
        # A refused `source_code` is not a missing pin: no dataset can serve the code, so the
        # answer's hint reaches the planner. Nor is a pin judged while Search cannot tell which node
        # an entity names: the entity is settled first.
        code_refused = (
            requirement.source_code is not None and outcome.reason in SOURCE_CODE_REFUSALS
        )
        pinned_not_found = (
            requirement.source_spec_id is not None
            and not pin_honoured
            and not code_refused
            and not outcome.ambiguous_entities
        )

        # An honoured pin has settled this requirement, so no hint is due even for a `candidates`
        # status: one would pin the same `spec_id` again, get the same answer and refer it back
        # forever.
        action: Action | None = None
        if not pin_honoured:
            hint_kind = (
                ReferralKind.SOURCE_NAME_AMBIGUOUS
                if outcome.ambiguous_sources
                else ReferralKind.ENTITY_NAME_AMBIGUOUS
                if outcome.ambiguous_entities
                else _HINT_KIND.get(outcome.status)
            )
            if hint_kind is not None:
                # Search's detail can say there is no data where it did not read it all.
                unread = outcome.gap if outcome.gap in UNREAD_IN_FULL else None
                answered = unread or outcome.status
                reason = f"discover_source answered {answered.value} for {requirement_id!r}"
                if outcome.detail and unread is None:
                    reason = f"{reason}: {outcome.detail}"
                action = Action(
                    call="return_to_planner",
                    arguments={
                        "kind": hint_kind.value,
                        "requirement_id": requirement_id,
                        "reason": reason,
                    },
                )
        if pinned_not_found:
            # The number of sources this call found tells the planner the question can still be
            # answered.
            instead = f" This search found {len(honoured)} source(s) instead." if honoured else ""
            scope = log.scope_kept(plan, requirement, [s for s in sources if s.spec_id in honoured])
            if scope.withheld:
                instead += (
                    f" {len(scope.withheld)} of them drop the scope the pinned source held and "
                    "are withheld; "
                    + (
                        f"{len(scope.offered)} keep it."
                        if scope.offered
                        else f"none keeps it, so {scope.repair}."
                        if scope.repair
                        else "none keeps it, so ask the user how to proceed."
                    )
                )
            action = Action(
                call="return_to_planner",
                arguments={
                    "kind": ReferralKind.PINNED_SOURCE_NOT_FOUND.value,
                    "requirement_id": requirement_id,
                    "reason": (
                        f"{requirement_id!r} pins {requirement.source_spec_id!r}, which "
                        f"this revision's discovery did not find.{instead}"
                    ),
                },
            )

        # A pin of a source a referral offers reads its block as a shown one's, so the blocks of
        # every answer a referral can offer by `spec_id` are kept. A `no_data` answer's nearest
        # series are offered with no `spec_id` to pin.
        referable = not pin_honoured and (
            requirement.source_spec_id is not None or outcome.status is DiscoveryStatus.CANDIDATES
        )
        if honoured and (referable or requirement.source is not None):
            blocks = found_blocks(outcome)
            save_searched_sources(
                state, {s.spec_id: blocks[s.spec_id] for s in sources}, revision=revision
            )

        fields: dict[str, object] = {
            "requirement_id": requirement_id,
            "status": outcome.status.value,
            "searched_as": variable,
            "sources": [
                compact_source(
                    s,
                    selectable=(
                        outcome.status is DiscoveryStatus.DEFINITE
                        or (pin_honoured and s.spec_id == requirement.source_spec_id)
                    ),
                )
                for s in sources
            ],
            "detail": outcome.detail,
            "ambiguous_sources": [
                group.model_dump(mode="json") for group in outcome.ambiguous_sources
            ],
            "ambiguous_entities": [
                group.model_dump(mode="json") for group in outcome.ambiguous_entities
            ],
            "warnings": warnings,
            "budget_remaining": budget_remaining,
        }
        if action is not None:
            fields["action"] = action.model_dump(mode="json", exclude_none=True)
        return ok(**fields)

    return discover_source
