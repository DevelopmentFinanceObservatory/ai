"""The translator's read-only look at what data exists, before anything is retrieved.

One tool, built over the same `ToolSurface` the compiler reads and the
executor will call: `discover_source` wraps data-mcp's `search`, one part per
call. Nothing here wraps `get_data`
or an analysis verb, so observations and computation are out of reach by
construction rather than by instruction.

`discover_source` takes only a requirement id: the search itself -- the
variable, the entities and their roles, the time window, the unit and its
price basis -- is built from the requirement the plan already states, never
from fields a model could supply that contradict it. A `no_data` or
`unsupported` answer refers straight back to the planner: rewording the
search is a second model judgement, and the planner is where the requirement
itself changes instead, carrying the reason and, for `no_data`, the nearest
real sources search found. Whatever phrase is sent is stamped on every source
the call returns as `searched_as`, so the workflow the user approves shows
the words the source answered.

`search` may drop a phrase it does not recognise -- a role, a time window --
and answer the narrower ask, saying so only in a warning. An answer carrying
one of those warnings is refused as `ask_not_understood` and its record is
never selectable, pinned or not: the source found is a source for a different
question. So is a `definite` answer to a requirement with no pin whose part left
out scope choices the requirement's words state and counts other options in their
place (`harness.pipeline.translation.stated_drop`), unless the user accepted those drops this turn:
it is refused as `stated_choice_not_applied` and its record blocked the same way.

Every `search` call is counted against `DISCOVERY_CALL_BUDGET` for the plan
*revision* it serves, and a second, narrower ceiling,
`DISCOVERY_CALL_BUDGET_PER_REQUIREMENT`, bounds what any one requirement may
spend of it, so a single requirement repeatedly searching cannot drain the
budget a whole revision's several requirements share. A `resolve` or
`code_paths` record does not count against either ceiling: it adds a fact to a
source the compile loop already chose, not a model spending the budget. Both
budgets reset together when the plan is
amended into a fresh revision. Selectability and a requirement's candidates
are scoped
differently: by `requirement_revision`, a content hash of the requirement's
own searched fields (`measure`, `entities`,
`period`, `unit`, `source_spec_id`), not by the plan's own revision. An edit
to a different requirement or to a decision changes the plan's `revision` --
and so gives the whole revision a fresh call budget -- without changing an
untouched requirement's own key, so what discovery already found for it stays
selectable rather than needing to be re-found. A retrieval may name only a
`spec_id` a `definite` record named for its own requirement, and a referral's
candidates come from the log, so a model can neither invent a source nor pick
one quietly from several, nor borrow a source discovered for a different
requirement -- the log keeps each requirement's own view of a source, even one
two requirements both found.

Pydantic AI runs several function calls from one model response concurrently
over one shared session state mapping, so two concurrent `discover_source`
calls can each want to spend the same slice of `DISCOVERY_CALL_BUDGET` before
either has written a record for it. `discovery_lock` serialises only the budget check,
the reservation it makes, and the log's own read-modify-write; the `search`
call to data-mcp runs with the lock released, so several calls reach the server
at once. A
reservation is in-process bookkeeping, never persisted: it holds a caller's
claim on the budget between the moment its check passes and the moment its
record settles that claim, so a sibling's own check inside the same wave
counts it too and the two cannot both spend the same last slot. The lock and
its reservations are per session and live only in the process, the same
place mid-turn session state already lives, so neither one serialises a
call across processes. A call whose deadline elapses raises
`ToolSurfaceUnavailableError` (`harness.pipeline.surface.tool_surface`'s per-tool timeout), and
that call is always recorded, marked `transport_failed`, so a search can
never make a source selectable that way. A search's own timeout is counted
against `DISCOVERY_CALL_BUDGET` exactly like an answered search, so a
persistently slow server cannot buy the model unbounded retries. The worst case the lock and the search budget buy
together is one `search` deadline, 60 s (the `call_timeout_s` of the `search`
capability row), per wave of concurrent calls
the budget admits, rather than one deadline per call. A turn discovering
`DISCOVERY_CALL_BUDGET` requirements at once waits out that one deadline
together. Inside a planner entry a call is also cut off at the request's
wall-clock bound (`call_within_entry`), and recorded as a
timeout. A search the entry had no time left to issue (`NoTimeLeftError`)
is not recorded and spends nothing, and refers the requirement back marked
`not_issued`. A cut `resolve_definition` keeps running for the entry's next
proposal to be served (`CutCalls`). Once the search budget is spent, a caller sees the same
`budget_exhausted` refusal (`_budget_error`, action `return_to_planner`)
whether it was spent on answers or on timeouts. The referral it names is
the transient `discovery_unavailable` when the most recent call that spent
it timed out and `discovery_budget_exhausted` otherwise (`_budget_referral`).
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

# How many `search` calls one plan revision may make in total; only `search`
# records spend this budget (`DiscoveryLog.calls`).
# Typical plans carry one to three requirements, each needing one search, so
# 8 leaves headroom for a requirement's own referral rounds -- a
# `candidates`, `no_data` or `unsupported` answer sends the planner back to
# rephrase and search again, and each round is its own spend whether it runs
# alone or alongside a sibling requirement's own search.
DISCOVERY_CALL_BUDGET = 8

# How many of `DISCOVERY_CALL_BUDGET`'s `search` calls any one requirement
# may spend within the same revision -- half, so a requirement stuck in
# referral rounds, rephrasing and searching again, cannot spend what the
# revision's other requirements still need of their own share.
DISCOVERY_CALL_BUDGET_PER_REQUIREMENT = 4

# The data-mcp ops discovery calls, by their catalogue names.

# The referral kind to point at for each answer that is not `definite`. A
# `definite` answer carries no hint: it names the source.
_HINT_KIND: dict[DiscoveryStatus, ReferralKind] = {
    DiscoveryStatus.CANDIDATES: ReferralKind.SOURCE_AMBIGUOUS,
    DiscoveryStatus.NO_DATA: ReferralKind.NO_DATA,
    DiscoveryStatus.UNSUPPORTED: ReferralKind.UNSUPPORTED_ASK,
}


class _Reservations:
    """One session's own in-flight `search` counters, per revision and per requirement.

    Not persisted: an in-flight call has reserved a slot of
    `DISCOVERY_CALL_BUDGET` nobody's record yet reflects, so `_budget_error`
    and `_requirement_budget_error` count these counters alongside
    `DiscoveryLog.calls` and `DiscoveryLog.requirement_calls`. `reserve` and
    `release` are called with `discovery_lock` held, the same discipline the
    log's own read-modify-write follows, so two concurrent calls' checks
    never both pass for the budget's last slot.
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


# One `_Reservations` per session token, the same weak, per-process discipline
# `_LOCKS` follows: a session's reservations are collected once no call holds
# a reference to them, and a waiter keeps its own reference alive regardless.
_RESERVATIONS: WeakValueDictionary[str, _Reservations] = WeakValueDictionary()


def _reservations(state: SessionState) -> _Reservations:
    """This session's in-flight search counters; see `discovery_lock` and `_Reservations`."""
    token = session_token(state)
    reservations = _RESERVATIONS.get(token)
    if reservations is None:
        reservations = _Reservations()
        _RESERVATIONS[token] = reservations
    return reservations


def _budget_error(
    log: DiscoveryLog, revision: str, requirement_id: str, reservations: _Reservations
) -> dict[str, object] | None:
    """The problem a call is refused with once `revision` has spent every call its budget allows.

    Counts `log.calls(revision)` -- committed search records -- plus
    `reservations.in_flight(revision)`, every concurrent call's own claim on
    the budget that has passed this check but not yet written its record, so
    two calls racing for the budget's last slot cannot both pass.
    """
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
    """The problem a call is refused with once `requirement_id` alone has spent half the revision's budget.

    Counts committed calls plus this requirement's own in-flight
    reservations, the same reasoning `_budget_error` applies to the
    revision's total.
    """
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
    """The referral a spent budget makes, by how the most recent `search` call that spent it ended.

    When that call timed out (`timed_out_requirement` names its
    requirement), the referral is `discovery_unavailable` about that
    requirement, marked `budget_spent`. A retry of the same revision is
    refused before it searches, so the planner entry ends on it. When that call was answered, the referral is
    `discovery_budget_exhausted`, whatever earlier calls did, and the
    planner may correct the plan. The budget refuses the call either way,
    which keeps the number of `search` calls a revision makes bounded.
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
    """The phrases of `part` that `search` dropped, keyed by the warning code that says so."""
    dropped: dict[str, list[str]] = {}
    if "role_text_not_recognised" in blocked_by:
        dropped["role_text_not_recognised"] = [
            entity.role for entity in requirement.entities if entity.role is not None
        ]
    if "time_text_not_parsed" in blocked_by:
        dropped["time_text_not_parsed"] = [str(part["time"])]
    return dropped


def _dataset_requirement(plan: Plan, requirement_id: str) -> DatasetRequirement | dict[str, object]:
    """Return the dataset requirement `requirement_id` names, or the problem that says why not."""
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
    """Return the draft plan, the requirement to search for, its revision, and its key; or the problem.

    Needs a draft plan, a dataset requirement the plan states by
    `requirement_id`, and budget left for the plan's revision and for this
    requirement's own share of it, counting `reservations` alongside the
    committed log so two concurrent calls cannot both pass for the same
    slot.
    """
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
    """Reload the log fresh, append `record` and `sources`, save, and release this call's reservation -- a search's closing phase.

    Reloads under the lock rather than reusing whatever `_ready_to_search`
    read before the network call: a sibling may have written its own record
    in between, and only a fresh read plus an in-lock write keeps both.
    Releasing the reservation this call made happens after `save_log`, inside
    the same `discovery_lock` acquisition: a sibling's own budget check
    between the release and the commit would count the slot as free while it
    is still unrecorded, so the two are one critical section rather than two.
    The `BaseException` path, where nothing is ever recorded, releases alone
    under the lock instead of calling this function.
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
    """The source of the dataset `requirement` pins, read from Search's answer for its identity on record.

    A copy over the requirement's period that `propose_plan`
    (`harness.agents.planner.tools.propose`) pinned
    (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`) is read from the route 4
    answer route 5 stored it with (`_minted_copy_source`), with no call. A copy a
    conversation stored before route 5 copied windows holds no such answer, and its
    id names no dataset dfo-apis answers: `move_stored_copies` moves its requirement
    onto route 5's copy before discovery, and one still pinned to it is `None`.

    Otherwise the identity is
    the one on record for the pin itself (`harness.plan.state.plan_slots.identity_on_record`:
    a search in the conversation, this session's discovery, or the block of
    the pin the planner was shown), else for a `/v2` dataset the definition dfo-apis
    stores for it (`_version_2_definition`), when its window (`_identity_window`) is
    that period, or
    a range with no end year for a requirement stating `period_end_open`,
    from `first_year` where the plan reads its dataset's whole history
    (`harness.plan.state.plan_slots.retrieves_period`). It
    is resolved through data-mcp (`resolve_definition`), which stores the
    definition for the plan's `get_data`, and the source is read from
    Search's part (`resolved_spec`), so its sentence, coverage and member
    counts are the ones Search states for that period. An identity has no
    words, so the source keeps the rows Search bound for the words of the
    search that found the dataset (`_named_on_record`, `named_by_part`), or,
    for a compile admission holds, the dataset it was compiled from
    (`_compiled_from`), which name its sets; the named sets the records of the
    dataset state where the describe states none (`_with_recorded_sets`); and
    the roles it leaves open from the definition dfo-apis stores for the dataset (`read_dataset_definition`). `revision` is the `plan_revision` of the draft being
    translated, whose own searches `_named_on_record` passes over.

    `None` for a requirement with no pin, when no such identity is on record, or when
    Search does not answer it with that one dataset: the caller then searches as for a pin
    with nothing on record. When data-mcp or Search could not be reached it
    is `SURFACE_UNAVAILABLE` with no `action`, which the translator refers
    back as `discovery_unavailable`, since the same plan can succeed later.
    """
    spec_id = requirement.source_spec_id
    copy = records.copies.get(spec_id) if spec_id is not None else None
    if spec_id is None or copy is not None:
        # A requirement with no pin has no pin source to read.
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
        # The rows are read after the resolve, from the record of the search that
        # found the pin, which may be the discovery log, and carried with its
        # entity refs (`_named_on_record`, `named_by_part`).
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
        # Resolving an immutable pin may restate the canonical source label.
        # Keep the original aliases/exclusions that produced this identity, and those
        # of the dataset a compile admission holds was made from, since an edit has
        # no words.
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
    """The pins a compile admission holds as `spec_id` was made from
    (`harness.plan.state.plan_slots.AlignedPin.origin`)."""
    return list(dict.fromkeys(pin.origin for pin in records.compiled if pin.spec_id == spec_id))


def _confirmed_sources(records: _PinRecords, spec_id: str) -> tuple[ResolvedSourceMention, ...]:
    """The source mentions the search that found the pin `spec_id` confirmed: those of
    the definition on record for it where it keeps them (a windowed copy or a log
    entry), else those its held block states (`_resolved_sources`, else the sources its
    `/v2` part was asked for, `source_from_spec_block`). None when neither holds any or
    the block does not read as a source."""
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
    """The sources on record for the dataset `spec_id`, nearest first, whose named sets
    its describe (`_with_recorded_sets`) and a copy of it (`_minted_copy_source`) keep:
    its block as the planner was shown it or a compile aligned it, and the block of the
    dataset a compile was made from (`_copied_blocks`), the source holding the rows that name it
    (`named`), the source this session's discovery log last named it with
    (`DiscoveryLog.recorded_source`), and its found block. A block that cannot be read
    is passed over."""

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
    """`source`, the describe of a dataset with no words, with the named sets the sources
    on record (`recorded`, nearest first) state on each role column `source` states
    none on, the nearest source's set on each.

    dfo-apis' describe states a group only where the graph holds a node for it, so a set
    a search read with its registry id alone ("OECD Development Assistance Committee",
    `groups/OECD.DAC`) is absent from it. A record of the same dataset read its sets
    over the same parties, so each stands as recorded. A record of the dataset a compile
    or copy was made from lends a set only where `source` binds it (`with_sets_of`)."""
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
    """Whether `plan` reads `requirement`'s pin, whose definition is `identity`, over the
    years `identity` states (`_identity_window`): the requirement's period, or a range with
    no end year from `first_year` for one stating `period_end_open`
    (`harness.plan.state.plan_slots.retrieves_period`), with the held-back years the plan
    licenses read against the block admission's `_window_pins` read (`include_block`)."""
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
    """Search could not be asked for route 5's copy of a stored copy the requirement
    `requirement_id` pins (`move_stored_copies`): the same plan can succeed later.
    `not_issued` is whether the call was never made, the planner entry having no time
    left for it."""

    def __init__(self, message: str, *, requirement_id: str, not_issued: bool) -> None:
        super().__init__(message)
        self.requirement_id = requirement_id
        self.not_issued = not_issued


async def move_stored_copies(state: SessionState, *, surface: ToolSurface) -> dict[str, str]:
    """Pin each requirement of the draft that pins a copy a conversation stored before
    route 5 copied windows to the dataset route 5 stores for that window, and return
    the new pin by requirement id.

    Such a copy (`WindowedPin` with no `block`) was built in the harness from its
    origin's identity, so its id names no dataset dfo-apis answers. Route 5's edit
    setting the origin's window to the copy's (`resolve_definition`) stores the dataset
    under the id dfo-apis mints, which is held as a copy of the origin
    (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`) with the route 4 answer's block,
    the definition route 6 stores for it, and the old copy's `resolved_sources`. The
    requirement and each decision fixing its old pin are pinned to it
    (`harness.plan.model.plan.pins_moved`), admission's verdict on the old pin is
    stamped with it (`harness.plan.state.plan_slots.PinVerdict`), and the draft is saved
    in place, so discovery
    honours the copy from its block with no further call (`_minted_copy_source`) and
    records it under that id, and the plan the user approves and every later round name
    the dataset `get_data` reads.

    A copy the plan reads over other years than its own (`_read_over_its_window`) is
    left, as is one Search refuses or answers with no copy route 6 stores, which is
    logged: discovery searches for its requirement. Returns an empty mapping when
    there is no draft or nothing moved.

    Raises:
        StoredCopyUnaskedError: If data-mcp or Search could not be reached for a copy,
            or the planner entry had no time left to ask; the draft is left as it was.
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
    """The dataset route 5 stores for the edit setting the window of `copy`'s origin to
    `copy`'s, held as a copy of the origin with the route 4 answer's block and its stored
    definition; `None`, logged, where Search refuses the edit or answers it with no
    dataset route 6 stores.

    Raises:
        DefinitionNotResolvedError: If the call did not complete and can succeed later
            (`DefinitionNotResolvedError.retryable`).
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
    """The definition dfo-apis stores for `spec_id` where it is a `/v2` dataset, such as
    a series a fetch stored, read from route 6 (`read_dataset_definition`): dfo-apis
    describes such a dataset on route 4 with no record of a search in the session.
    `None` for any other dataset, or where dfo-apis did not serve it."""
    definition = await read_dataset_definition(spec_id)
    if definition is None or not is_version_2(definition):
        return None
    return definition


def _minted_copy_source(
    records: _PinRecords, copy: WindowedPin, *, requirement: DatasetRequirement, revision: str
) -> SelectedSource | None:
    """The source of `copy`, dfo-apis' copy of a `/v2` dataset over `requirement`'s period
    (`WindowedPin.block`), read from the route 4 answer describing it with its stored
    definition, with no call: route 5 stored it over that period, so it is honoured as
    Search's answer for a resolve copy is. It keeps the rows Search bound for the words
    of the search that found the dataset it copies (`_named_on_record`), as
    `_recorded_source` does, and the named sets the records of the dataset it copies
    state (`_recorded_sets`) where the copy binds them (`with_sets_of`). `None` when its
    block does not read as a source."""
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
    """The source on record for `spec_id` that holds the rows Search bound for the
    words that found it (`SelectedSource.bound_refs`), or `None` when none does.

    Search answers an identity (`resolve_definition`) with no words, so its
    source binds no rows and a named set is read by these. The sources read,
    in this order, are:

    - `block`, `spec_id`'s block as the planner was shown it or a compile
      aligned it (`_shown_block`);
    - the source this session's discovery `log` holds with rows a record for a
      draft other than `revision`, the one being translated, bound
      (`DiscoveryLog.bound_source`);
    - `found`, `spec_id`'s found block (`harness.plan.state.plan_slots.FOUND_SOURCES_SLOT`), unless
      a search for `revision` wrote its rows (`FOUND_BY_BLOCK_KEY`).

    Of those with rows, the one whose rows bind most of `entities`, the
    requirement's own (`harness.pipeline.evidence.entities.bound_refs_of`), is read, the first
    on a tie. The draft's own searches are passed over: its requirements are
    discovered concurrently, so whether a sibling's search is on record yet
    depends on timing, and two translations of one draft would read different
    rows. A block that cannot be read is logged and passed over.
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
    """The block of the pin `spec_id` as the planner was shown it or a compile
    aligned it: for a windowed copy, the block of the pin it was copied from
    (`harness.plan.state.standing.include_block`). `None` when neither holds one."""
    return include_block(
        spec_id, blocks=held_blocks(records.shown, records.compiled, {}), copies=records.copies
    )


def _copied_blocks(records: _PinRecords, spec_id: str) -> list[Mapping[str, Any]]:
    """The blocks a copy of the pin `spec_id` was made from, nearest first: the pin's
    own as the planner was shown it or a compile aligned it (`_shown_block`), then, for
    a pin a compile aligned, the block of the pin it was compiled from
    (`harness.plan.state.plan_slots.AlignedPin.origin`)."""
    origins = [spec_id, *_compiled_from(records, spec_id)]
    return [block for origin in dict.fromkeys(origins) if (block := _shown_block(records, origin))]


def _block_rows(block: Mapping[str, Any] | None, spec_id: str) -> SelectedSource | None:
    """The source of `block`, `spec_id`'s spec block, when it binds rows
    (`SelectedSource.bound_refs`); `None` when it binds none or is `None`. A
    block that cannot be read is logged and read as binding none."""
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
    """`outcome`, a `definite` answer for `requirement`, which pins no dataset,
    with each source's window opting into the held-back classes a plan's
    retrieval of its years would (`harness.plan.terms.licence.include_for`, over the runs
    the source's block states and the plan's licence, `Plan.named_years` and
    `Plan.projection_asked`).

    Search reads the requirement's time words (`search_part`) and may opt into
    a partly reported or projected year they name, which the planner wrote and
    the user may not have. A source whose window's `include` differs is copied
    over the licensed window (`resolve_definition`, a route 5 edit setting the
    window), so its retrieval serves a held-back year only where the user's words
    license it. The copy's source and block keep the rows Search bound for the
    requirement's words in the first answer (`named_by_part`, `_bound_refs`),
    and the source mentions it confirmed (`resolved_sources`,
    `_resolved_sources`), since an edit has no words. Any other answer is
    returned as it is.

    Raises:
        DefinitionNotResolvedError: If data-mcp's `resolve_definition` call did
            not complete.
        PartNotResolvedError: If Search did not answer the licensed window with
            one dataset.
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
        # The source's rows and entity refs are carried after the edit (`named_by_part`).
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
    """The spec block of the dataset `requirement` pins, when the planner was shown it or admission compiled it, else `None`, with the definition dfo-apis stores for a `/v2` dataset (`PinSource.definition`, `AlignedPin.definition`), `None` for any other.

    A requirement admission pinned to a compile (`harness.plan.state.plan_slots.ALIGNMENTS_SLOT`)
    reads the block Search answered the compile with
    (`harness.plan.state.plan_slots.AlignedPin`). Any other pin is the planner's
    assertion that the dataset answers the
    requirement, so a dataset it was shown this entry
    (`harness.plan.state.plan_slots.PIN_SOURCES_SLOT`) is reused when `requirement` is the only
    dataset requirement in `plan` pinning it as its own. With several, nothing tells
    which one the search that returned it was about. `None` too when no
    block was carried forward for it. An earlier
    turn's source reads the block that turn stored (`PinSource.spec_block`).
    The compiler checks the reused source's entities and window against the requirement.

    A pin admission moved to a copy over the requirement's period
    (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`) is neither shown nor compiled. A
    copy of a `/v2` dataset reads the block of the route 4 answer describing it, with
    its definition (`WindowedPin.block`, `WindowedPin.identity`); a copy a conversation
    stored before route 5 copied windows reads `None` (`move_stored_copies`).
    `pin_source` reads neither for a pin that answers a narrower question
    (`narrowed_pin`).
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
    """What session state records of the pins a plan states, each read on first use for one requirement's pin.

    `copies` are `harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`, `ALIGNMENTS_SLOT`
    `harness.plan.state.plan_slots.ALIGNMENTS_SLOT`, `shown` `harness.plan.state.plan_slots.PIN_SOURCES_SLOT`,
    `compiled` `harness.plan.state.plan_slots.aligned_pins`, `found`
    `harness.plan.state.plan_slots.FOUND_SOURCES_SLOT`, `compile_warnings`
    `harness.plan.state.standing.compile_warnings`, `verdicts`
    `harness.plan.state.plan_slots.PIN_VERDICTS_SLOT`, and `log` the discovery log. A record is parsed
    and validated only when a reader asks for it, and once: a pin that admission's verdict settles
    reads neither the log nor the blocks.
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
    """Whether the pin `requirement` states answers a narrower question (`narrowed_pin`).

    Admission's verdict on the pin stands (`harness.plan.state.plan_slots.PinVerdict`), so
    admission and the translator never disagree on one. The verdict is
    stamped with the requirement's final pin, which may be a copy over the
    requirement's period (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`); one stored before
    that is stamped with the pin the copy copies. Either reads. A pin
    admission gave no verdict on, as in a plan recorded before verdicts were
    or one whose pin moved since, is judged from the records held now.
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
    """The source of the pinned dataset's block as the planner was shown it, when it covers `requirement.period` exactly; `None` otherwise.

    A copy route 5 stored over the requirement's period is `None` here: its block is
    the describe of the copy, which states no words, and names a set only where the
    graph holds a node for it, so `_recorded_source` reads it with the rows and named sets of the dataset it
    copies (`_minted_copy_source`), with no call."""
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
    """Build and record `requirement`'s source from what this turn already holds, no `search` call.

    The source is the pinned dataset's block as the planner was
    shown it (`_block_source`), when it parses as a source whose
    `coverage_kind` is `exact` and whose `coverage_window` equals
    `requirement.period`. That check exists because a search's identity
    carries the question's own window and the
    plan's retrieval writes no `scope`
    (`harness.pipeline.compilation.program.arguments.ArgumentWriter._retrieve_arguments`), so a
    requirement over other years needs another spec. A `breadth`, `bare` or `latest` block states no
    window to compare.

    Otherwise the source is Search's answer for the pin's identity on record
    over the requirement's period (`_recorded_source`), which is how a pin
    `propose_plan` moved to a copy over that period is honoured. Returns
    `None`, not a raised problem, when none of these holds a source. The
    caller falls through to a fresh `search`, the path for a pin with
    nothing on record, which `search` itself must confirm.

    A requirement whose `across` asks for every member of a side of a flow
    (`requirement_open_roles`) takes the source only when it leaves open every
    party `across` covers (`harness.pipeline.evidence.entities.open_axes_for`). Otherwise the source
    is recorded as set aside (`DiscoveryLog.set_aside_pin`) and this returns `None` too,
    and the fresh `search` asks for the side as an open role, which elects
    a source broken down by it where one exists. A source that search finds
    in the pin's place and that drops the set-aside source's scope is
    withheld from the referral when every reader sums the side away
    (`DiscoveryLog.scope_kept`).

    A source that leaves open the side an entity `requirement` names sits on,
    and so binds none of those names (`harness.pipeline.evidence.entities.named_on_open_axes`),
    is not honoured either. It is recorded as set aside too, and the fresh
    `search` sends the names with their roles, beside the parties the source
    holds its other sides to (`kept_scope`), so the source it finds binds
    the names and keeps the pin's scope, and the plan approved holds the
    entities its run resolves. "ODA of the United States and Germany" pinned
    to a source holding every donor open is that case. A source found in its
    place that drops the scope is withheld whatever reads the requirement
    (`DiscoveryLog.scope_kept`), so "Japan's ODA to Kenya" pinned to every
    donor's aid to Kenya may not take Japan's aid to every recipient.

    When none of the readers above holds the pin's source, the source a
    search recorded for its `spec_id` (`DiscoveryLog.recorded_source`) is
    read for that check alone, so a pin of a source the translator found
    itself is set aside too. It never honours the pin: its identity carries
    the window of the search that found it.

    A whole (`DatasetRequirement.whole_of`) is never searched for
    (`_settled_whole`), and one with no pin, or pinned to a compile of another
    dataset than its part's, is referred back before any reader runs
    (`_whole_referral`).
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
    """The source of the whole `requirement` from its pin, with no search (`pin_source`'s `read`).

    `propose_plan` pins a whole to the total Search derives from its part on
    the widened axis (`harness.agents.planner.reads.source_reads.compile_whole`), so that pin is its
    source, whatever it holds on that side: a whole covers what its part
    covers (`harness.plan.model.requirements.whole_read`), and a search for it could only find
    another population. The caller has already referred back a whole with no
    pin or one compiled from another dataset (`_whole_referral`). A problem a
    reader met is returned as it is. The whole is referred back as unmeetable
    (`_unsettled_whole`) where no reader holds its pin over its period, a pin
    read only off the discovery log included, whose identity carries the
    window of the search that found it. A pin whose spec block is on record
    and does not read as a source, as one naming a class of party this
    release does not know, is refused (`SEARCH_REFUSED`), which ends the turn
    as Search not answering (`harness.pipeline.translation.mechanical._settle_discovery`): the
    part's block carries the same field, so settling the part again cannot
    help.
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
    """The whole `requirement` referred back (`_unsettled_whole`) where it states no
    pin, or where its pin was compiled from another dataset than the one its part is
    pinned to; `None` otherwise. Neither needs a reader, so a compile of the
    part's own dataset is asked for before any reader's answer about this one."""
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
    """The refusal for the pin of `requirement` whose spec block on record
    (`_resolve_pin_block`) does not read as a source; `None` where none is on record
    or it reads."""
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
    """The whole `requirement` referred back as unmeetable for `reason`, with the fix
    to settle its part and propose the plan again, so the whole is compiled from it."""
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
    """The pin of its part the whole `whole` was compiled from (`AlignedInput.origin`),
    `None` where nothing records admission compiling it."""
    entry = records.alignments.get(whole.id)
    return entry.origin if entry is not None and entry.whole_axis is not None else None


def _settled_part_pins(records: _PinRecords, plan: Plan, part_id: str) -> set[str]:
    """The pins the part `part_id` of `plan` is settled on: the pin it states, and the
    pin that one copies over its window (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`), the pin a
    whole of it is compiled from."""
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
    """The source `requirement`'s pin names, and whether it is honoured, read as `_source_from_resolve_pin` describes.

    `first_year` is the year `plan`'s split reads `requirement` from
    (`HistorySplit.whole_history`), `None` when it reads the stated period.
    `revision` is the `plan_revision` of the draft being translated, which
    discovery's records carry; `plan` may be that draft as the model wrote it
    (`authored`), whose revision differs.
    The source is stamped with the requirement's `measure` as `searched_as`.
    Honoured means the block or identity reader holds it over the
    requirement's period. Neither reader is asked for a pin that answers a
    narrower question than the one asked (`narrowed_pin`), whether the
    requirement pins it or a copy of it. A source read
    only off the discovery log (`DiscoveryLog.recorded_source`) is not
    honoured, and serves the scope
    check alone. A source that does not confirm the `source` or the
    `source_code` the requirement states
    (`harness.pipeline.evidence.matching.source_requirement_matches`) is not honoured either,
    so the caller searches again with them. Nor is a pin whose source leaves
    a set the requirement reads as members unbound (`_unbound_sets`): with no
    row for its words a set is named by Search's label alone, so "DAC countries"
    names nothing on a block stored before blocks carried rows, on a pin
    whose only rows a search for this draft bound (`_named_on_record`), or
    on rows another search bound for other words. The caller searches with
    the requirement's own words, whose answer binds them.
    `None` when no reader holds a source; a problem a reader met is returned
    as it is.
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
        # Read again: the requirements beside this one record what they find
        # while Search answers this one's identity.
        source = load_log(state).recorded_source(requirement.source_spec_id)
    if source is None:
        return None
    if (
        requirement.source is not None or requirement.source_code is not None
    ) and not source_requirement_matches(requirement=requirement, source=source):
        # Refresh an unconfirmed source constraint or series code while
        # retaining the pin's scope, so a replacement cannot silently widen a
        # closed group.
        honoured = False
    elif honoured and _unbound_sets(requirement, source):
        honoured = False
    return source.model_copy(update={"searched_as": requirement.measure}), honoured


def _unbound_sets(requirement: DatasetRequirement, source: SelectedSource) -> tuple[Entity, ...]:
    """The sets `requirement` names by their members that `source` leaves unbound:
    each entity read as a set's members (`Entity.members`) with no `dcid`, on a role
    column holding a named set (`harness.pipeline.evidence.check.sets_on_role`), that no row of
    `source` binds (`harness.pipeline.evidence.entities.bound_refs_of`) and that names neither a set
    nor an entity (`harness.pipeline.evidence.entities.named_members`).

    A name a row binds is Search's reading of it, and one with a `dcid` names its
    node. An entity not read as members may be a country written other than its
    label, as "US" beside "United States of America", which is resolved through
    the graph (`resolve_entity_refs`).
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
    """Record `source` as the `definite` source of `requirement`'s pin in `plan`, no `search` spent."""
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
    """Ready to search: the draft plan, the requirement, its revision, and its key, with
    this call's reservation already made; the source already honoured from
    this turn's own resolve pin, with no `search` spent; or the problem
    that stopped either.

    The pin check (`_source_from_resolve_pin`) runs before the budget check
    below: it spends no call, so a pin naming this turn's own resolve id
    must never be refused for a budget it does not touch. The budget check
    and the reservation it makes are one critical section once a fresh
    `search` is needed: two concurrent calls' checks must never both pass
    for the same slot. The `search` call itself runs with the lock released.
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
    """The refusal for a `search` answer no retrieval may take a source from,
    referring `requirement` back to the planner as `kind` with `message`."""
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
    """The problem for a data-service call about `requirement` that did not complete.

    A call the planner entry had no time left to issue (`not_issued`)
    refers the requirement back as `discovery_unavailable` marked
    `not_issued`, which the planner adapter takes as the request's wall-clock
    bound spent and ends the entry on. Any other failure names no `action`, and `harness.pipeline.translation.mechanical` refers
    it back as `discovery_unavailable` unmarked.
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
    """The refusal for an answer `search` gave with part of the ask dropped
    (`blocked_by`, the warning codes it dropped it under)."""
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
    """The refusal for a definite answer that left out choices the requirement's
    words state (`harness.pipeline.translation.stated_drop.stated_drop_answer`), held for the planner to
    put to the user (`harness.pipeline.translation.stated_drop.note_stated_drop`).

    No dataset found counts the requirement as its words state, so the user picks a
    reading (`requirement_unmeetable`, which `harness.agents.planner.tools.declare_ready` holds the
    plan over until the user answers).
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
    """`outcome`, a `/v2` answer read without definitions (`outcome_from_answer`), with
    each `definite` source read with the definition dfo-apis stores for its dataset
    (`read_dataset_definition`, `block_source`) as its `identity`, so the evidence check
    and the window licence read the dataset as route 6 states it. A source whose
    dataset route 6 does not serve, or whose definition does not read as a source (one
    binding a slot in a form no reader reads), keeps no identity, and the evidence check
    refuses it; an answer that is not `definite` is returned as it is."""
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
    """`source`, read from `block`, with `definition` as its identity; `source` as it is
    with no definition or one that does not read as a source (`block_source`)."""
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
    """What discovery's `search` answered, from the result's `_meta`: the `/v2` answer
    under `SEARCH_ANSWER_META_KEY` (`outcome_from_answer`, its ambiguous rows read as
    `entities`, the requirement's entity rows in the order the part sent them, and its
    rows and source mentions as `request`, the part sent), each `definite` source with
    its dataset's stored definition (`_with_definitions`).

    Raises:
        ValueError: If the result carries no answer, or the answer is not readable as an
            outcome.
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
    """The block of each source `outcome`, an answer to discovery's search, names,
    by spec_id, held so a pin of one a referral offers reads its block as a
    shown one's (`harness.plan.state.standing.held_sources`).

    Discovery searches the planner's own words, so each axis a block's scope
    choices settled other than by default is marked as the planner's
    (`harness.plan.search.alternatives.mark_searched_axes`), as for a search the planner
    makes itself (`harness.agents.planner.reads.source_reads.pin_by_search`). A block whose scope
    choices this release cannot read marks none.
    A block of an answer that is not definite, a candidate or a nearest
    series, is marked unread as any such block is (`harness.plan.state.plan_slots.scope_unread`).
    A source read with the version 2 definition dfo-apis stores for its dataset
    (`_with_definitions`) holds it under `DEFINITION_BLOCK_KEY`.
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
    """The block on record for `spec_id`, a source held with no scope choices
    (`SCOPE_UNREAD_BLOCK_KEY`), read again as route 4 describes its dataset, by spec_id.

    `held` is the blocks on record (`harness.plan.state.standing.held_sources`), and both it
    and `state` are read before the call waits on Search, so reads made at
    once read none of each other's writes
    (`harness.agents.planner.reads.source_reads._held_in_order`).

    The describe states the part's scope alternatives, so it says how the source
    counts its flow, or that it has no choice. One call, made once a turn
    (`resolve_definition_at`). The answer describes the dataset as stored, which no
    words of the planner's chose, so it marks no axis as the planner's. The described
    block stands in place of the one on record, keeping that block's record of the
    search that served it (`harness.plan.state.standing.SHOWING_KEYS`).

    Raises:
        DefinitionNotResolvedError: If the call did not complete or Search
            refused it.
        PartNotResolvedError: If Search does not answer it as the one
            dataset `spec_id` names (`resolved_spec`).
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
    """Build `discover_source`, closing over `surface` for the call."""

    async def discover_source(  # noqa: PLR0911 -- one return per way an answer is refused
        requirement_id: str,
        state: SessionState,
    ) -> dict[str, object]:
        """Find what data exists for one dataset requirement.

        The search is built from the requirement itself: its measure, its
        entities and their roles, its period, and its unit if it states one.
        Call this once per dataset requirement. A `definite` answer names the
        one source a retrieval of that requirement may use. `candidates`,
        `no_data` and `unsupported` are not yours to resolve: follow the
        `action` this returns, which names `return_to_planner` and the kind
        of referral to make -- unless the requirement already pins a
        `source_spec_id` and this answer confirms it among its sources, in
        which case there is no `action` at all: that pin is the source,
        settled, the same as a `definite` answer's. A pin naming the exact id
        this turn's own resolve settled on is honoured straight from that
        resolve (`_source_from_resolve_pin`), with no `search` call at all,
        and so is a pin naming a dataset the user handed over from Search.
        Any other pin is confirmed the usual way, from a fresh search's own
        answer.

        Args:
            requirement_id: The dataset requirement this search serves.

        Returns:
            The answer's status, the sources it names, and how many discovery
            calls this plan revision has left; or the problem that stopped it.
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
            """Record `record` (and any `sources`) and release this call's reservation.

            Binds `_record_search`'s `reservations`/`revision`/`requirement_id`
            to this call, the same three for every record this call may write.
            """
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
                # Never issued, so nothing is spent: no record, and the
                # reservation is released alone, under the lock.
                async with discovery_lock(state):
                    reservations.release(revision, requirement_id)
                    log = load_log(state)
            else:
                # A timeout still spends the call: recorded, so it counts
                # against the budget exactly like an answer, and marked
                # `transport_failed` so it can never be selected. The
                # reservation this call made is released in the same locked
                # section as that record's commit, inside `_record_search`.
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
            # An unexpected exception spends nothing: no record is ever
            # written for it, so the reservation it made must not linger
            # either, or a following call would be refused for a budget
            # nothing was actually spent from. There is no record to commit
            # here, so this releases alone, under the lock.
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
            # Read off the search's own blocks: a block resolved again over the
            # licensed window answers a resubmit, which reads no words, so it states
            # no drop of what the words asked for.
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
            # An answer read but not licensed may serve years the user's words do
            # not license, so it is spent and never selected, as a search that
            # timed out is.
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
        # An answer counting another option than the words state is never a source
        # for the requirement as its words stand, so its record is blocked too.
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

        # A pin is only honoured from an answer a pin may be taken from, the
        # same statuses `selectable` accepts it from. A pinned spec_id that
        # turns up among a `no_data` answer's nearest series has not been
        # found: saying otherwise sends the model back for a source discovery
        # will not hand it.
        honoured = {s.spec_id for s in sources} if outcome.status in PIN_HONOURING else set[str]()
        pin_honoured = (
            requirement.source_spec_id is not None and requirement.source_spec_id in honoured
        )
        # A refused `source_code` is not a missing pin: the pin's source was
        # read, and the code cannot be served under any dataset, so the
        # answer's own hint reaches the planner. Nor is a pin judged while
        # Search cannot tell which node an entity names: the entity is
        # settled first, and the pin read again with it.
        code_refused = (
            requirement.source_code is not None and outcome.reason in SOURCE_CODE_REFUSALS
        )
        pinned_not_found = (
            requirement.source_spec_id is not None
            and not pin_honoured
            and not code_refused
            and not outcome.ambiguous_entities
        )

        # An honoured pin has already settled this requirement --
        # `selectable` (this module) resolves it from the log the same
        # way a `definite` answer would -- so no hint is due even for a
        # `candidates` or other non-`definite` status. Setting one here
        # unconditionally on `outcome.status` alone would re-pin a settled
        # requirement to the same spec_id, get the same answer again, and
        # refer it back forever, with only the guard downstream ever
        # stopping the loop.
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
                # Search's own detail can say there is no data where it did not read it all.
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
            # `honoured` is what this call actually found among the
            # statuses a pin may be taken from -- the same sources
            # `return_to_planner` attaches to the referral as
            # `candidates` (`DiscoveryLog.pinnable_for`). Naming how many here tells the planner this
            # question can still be answered: a `candidates` answer's
            # two-plus sources are the real alternative worth naming when
            # this action replaces the `source_ambiguous` hint.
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

        # A re-pin to a source a referral offers by spec_id reads its block
        # as a shown one's (`harness.plan.state.standing.held_sources`). Each such referral
        # offers the sources of the latest answer a pin may be taken from
        # (`DiscoveryLog.candidates_for`, `pinnable_for` and
        # `stale_pin_sources`): a `pinned_source_not_found` one or a stale
        # pin beside another referral, for a pin this answer does not name;
        # a `source_ambiguous` one, for a `candidates` answer to a
        # requirement with no pin it names; and a `source_mismatch` one,
        # which arises only for a requirement stating a `source`. A `no_data`
        # answer's nearest series are offered with no spec_id to pin. The
        # next admission drops the blocks its plan neither pins nor can be
        # offered again (`harness.plan.state.held_plan.keep_found_sources`).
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
