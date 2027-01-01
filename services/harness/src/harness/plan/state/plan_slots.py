"""The session-state slot keys with their load and save functions, and the pin, alignment and history records they hold."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Final, NamedTuple, Protocol

import rfc8785
from common.apis.identity_view import (
    definition_window,
    engine_view,
    identity_window,
    is_version_2,
    without_window,
)
from data_mcp.definitions.identity import IdentityMismatch
from data_mcp.definitions.writes import IdentityUnusable, caller_definition
from pydantic import Field

from harness.plan.model.asks import AskBreakdown
from harness.plan.model.requirements import (
    AlignedInput,
    DatasetRequirement,
    UnsupportedOperation,
    open_window,
)
from harness.plan.search.alternatives import DatasetWhole, answered_part
from harness.plan.search.answer import served_years, source_mentions, whole
from harness.plan.search.envelope import warning_code
from harness.plan.state.slot import (
    SessionState,
    Slot,
    tuple_of,
    tuple_of_list,
    valid_entries,
    view_of_dict,
)
from harness.plan.terms.records import (
    Period,
    ResolvedSourceMention,
    SpecId,
    StrictModel,
    TitlelessEnum,
)
from harness.plan.terms.workflow import ResolvedGroup

logger = logging.getLogger(__name__)


def _operations(raw: Any) -> frozenset[UnsupportedOperation]:
    """The operations a declines slot stores as their codes."""
    return frozenset(UnsupportedOperation(code) for code in raw or ())


def _codes(operations: Iterable[UnsupportedOperation]) -> list[str]:
    """The codes of `operations`, sorted, as a declines slot stores them."""
    return sorted(operation.value for operation in operations)


# The session-state slot holding the current `Plan`. One key, because a plan is
# filled in stages by more than one agent and each stage reads the last.
PLAN_STATE_KEY = "planner:plan"
PLAN_SLOT: Final[Slot[str | None]] = Slot(PLAN_STATE_KEY)

# The session-state slot counting how many plans the planner has proposed in its
# current entry (see `MAX_PLAN_ROUNDS`). Kept beside the plan rather than on it:
# a count on `Plan` would enter `plan_revision`, and every re-proposal would
# change the very hash it counts. Unset, no plan was proposed.
PLAN_ROUNDS_STATE_KEY = "planner:rounds"
PLAN_ROUNDS_SLOT: Final[Slot[int]] = Slot(
    PLAN_ROUNDS_STATE_KEY, load=lambda raw: int(raw) if raw else 0
)

# The session-state slot holding the `UnsupportedOperation` of every
# `unsupported` answer `propose_plan` or its `translation` gave in the
# planner's current entry, each of which the recorded plan has to decline.
# Cleared with `PLAN_ROUNDS_STATE_KEY` when an entry starts, so an
# ask-the-user resume inside one entry keeps it.
UNSUPPORTED_STATE_KEY = "planner:unsupported"
UNSUPPORTED_SLOT: Final[Slot[frozenset[UnsupportedOperation], Iterable[UnsupportedOperation]]] = (
    Slot(UNSUPPORTED_STATE_KEY, load=_operations, dump=_codes)
)


class OwedAsk(NamedTuple):
    """An ask an `unsupported` answer left owed, by its text: the operation the answer named,
    and the refused step's `calculation` (`harness.agents.planner.submit.pins.owed_asks`),
    `None` where only a decline settles the ask."""

    operation: UnsupportedOperation
    ask: str
    calculation: tuple[str, ...] | None


def _owed_asks(raw: Any) -> tuple[OwedAsk, ...]:
    """The asks `OWED_ASKS_SLOT` stores, each as its operation's code, text and calculation."""
    return tuple(
        OwedAsk(UnsupportedOperation(code), ask, None if parts is None else tuple(parts))
        for code, ask, parts in raw or ()
    )


# The session-state slot holding the asks each operation in `UNSUPPORTED_SLOT` is owed
# by. An operation it holds none for, as when a refusal named no ask or the session
# stored only the operation, is owed by the plan as a whole. Unset while empty.
OWED_ASKS_STATE_KEY = "planner:owed_asks"
OWED_ASKS_SLOT: Final[Slot[tuple[OwedAsk, ...], Iterable[OwedAsk] | None]] = Slot(
    OWED_ASKS_STATE_KEY,
    load=_owed_asks,
    dump=lambda owed: [[each.operation.value, each.ask, each.calculation] for each in owed or ()],
)

# The session-state slot saying whether the planner's current entry opened
# with the user's own amendment of the plan at the approval card.
# `harness.agents.host.adapter.PlannerAdapter` writes it with `PLAN_ROUNDS_STATE_KEY`
# when an entry starts, so an ask-the-user resume inside one entry keeps it.
# Unset, the entry carries no amendment.
AMENDMENT_ENTRY_STATE_KEY = "planner:amendment_entry"
AMENDMENT_ENTRY_SLOT: Final[Slot[bool]] = Slot(AMENDMENT_ENTRY_STATE_KEY, load=bool)
# The steps holding a user's pick that a draft of the planner's current entry left
# out, each named once in a problem on an amendment
# (`harness.agents.planner.carried.carried_picks`); an entry that opens clears it
# (`harness.agents.host.answers.open_entry`).
PICKS_WARNED_STATE_KEY = "planner:picks_warned"
PICKS_WARNED_SLOT: Final[Slot[Sequence[str] | None, Sequence[str]]] = Slot(PICKS_WARNED_STATE_KEY)
# The steps holding a user's picked share denominator that a draft of the current
# entry made a share of one total, each named once in a problem on an amendment
# (`harness.agents.planner.carried.carried_picks`). An entry that opens clears it, and so does
# a run resumed on the user's answer, whose model never read those problems
# (`harness.agents.host.adapter.PlannerAdapter._run_planner`).
PICKS_WARNED_ONE_TOTAL_STATE_KEY = "planner:picks_warned_one_total"
PICKS_WARNED_ONE_TOTAL_SLOT: Final[Slot[Sequence[str] | None, Sequence[str]]] = Slot(
    PICKS_WARNED_ONE_TOTAL_STATE_KEY
)

# The spec ids of the series the turn plans with, in the order first named
# (`harness.agents.planner.run`): an entry adds those the orchestrator's brief names,
# each program sent adds its reads', and one that compiles leaves its own alone. A turn's record keeps their blocks
# (`harness.turn.conversation.state.ConversationState.close_turn`), so a later turn can
# plan with them when no program compiled.
PLANNED_SPECS_STATE_KEY = "planner:planned_specs"
PLANNED_SPECS_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(
    PLANNED_SPECS_STATE_KEY, load=tuple_of_list, dump=list
)

# The session-state slot holding the option the user picked for a planner
# decision on the plan card, as a `DecisionPick` dump, when the planner's
# current entry replans to hold that pick. `harness.agents.host.adapter.PlannerAdapter`
# writes it, or clears it, with `AMENDMENT_ENTRY_STATE_KEY` when an entry
# starts, so an ask-the-user resume inside one entry keeps it. Admission
# refuses a plan that does not state the pick (`harness.agents.planner.submit.chain.admit`).
DECISION_PICK_STATE_KEY = "planner:decision_pick"
DECISION_PICK_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(DECISION_PICK_STATE_KEY)

# The session-state slot holding the `UnsupportedOperation` of every decline
# earned in the planner's current entry that the recorded plan may make but
# need not: a first-draft entry or a translation that refers a requirement
# back as unmeetable (`harness.agents.planner.translate.repairs._earned_decline`) earns one. It
# holds for the rest of the entry, whatever later plans change, and no plan owes it. Cleared and
# kept with `UNSUPPORTED_STATE_KEY`.
OPTIONAL_DECLINES_STATE_KEY = "planner:optional_declines"
OPTIONAL_DECLINES_SLOT: Final[
    Slot[frozenset[UnsupportedOperation], Iterable[UnsupportedOperation]]
] = Slot(OPTIONAL_DECLINES_STATE_KEY, load=_operations, dump=_codes)

# Optional declines that may end the entry when every ask is declined and
# no evidence requirements remain, including first-draft asks no kind states.
TERMINAL_DECLINES_STATE_KEY = "planner:terminal_declines"
TERMINAL_DECLINES_SLOT: Final[
    Slot[frozenset[UnsupportedOperation], Iterable[UnsupportedOperation]]
] = Slot(TERMINAL_DECLINES_STATE_KEY, load=_operations, dump=_codes)


def _by_ask(raw: Any) -> dict[int, str]:
    """The text a slot stores for each ask, by the ask's number."""
    return {int(ask): str(text) for ask, text in (raw or {}).items()}


def _by_ask_stored(texts: Mapping[int, str]) -> dict[str, str]:
    return {str(ask): str(text) for ask, text in sorted(texts.items())}


# The session-state slot holding why Search gave no series for a read of the entry's
# last draft, or why a share or ratio of it was refused (`YEARS_APART_REASON`), as `DECLINE_REASONS_SLOT` words it, by the number of each ask that rests on the read. Cleared and kept with `UNSUPPORTED_STATE_KEY`.
READ_GAPS_STATE_KEY = "planner:read_gaps"
READ_GAPS_SLOT: Final[Slot[dict[int, str], Mapping[int, str]]] = Slot(
    READ_GAPS_STATE_KEY, load=_by_ask, dump=_by_ask_stored
)

# What `DECLINE_REASONS_SLOT` holds for a decline whose reason nothing states.
UNSTATED_REASON = "unstated"
# What it holds where the ask is by sector and the reading it needs holds one sector with none
# below it (`CompileIssueCode.SECTOR_UNDIVIDED`).
ONE_SECTOR_REASON = "one_sector"
# What it holds where the ask is by sector and the reading it needs names one sector with others
# below it, and has all its amounts under one code (`CompileIssueCode.SECTOR_UNSPLIT`).
UNSPLIT_SECTOR_REASON = "unsplit_sector"
# What it holds where the reads the ask rests on cannot be had in one unit
# (`HarnessCode.UNIT_NOT_SERVED`), as a ratio's two amounts in constant prices.
UNITS_APART_REASON = "units_apart"
# What it holds where they cannot be had in one unit in current prices either.
NO_SHARED_UNIT_REASON = "no_shared_unit"
# What it holds where the ask is a share or ratio, and a draft was refused because its two
# amounts cover different years (`harness.plan.model.requirements.YearsApartError`,
# `harness.agents.planner.draft.paired_years.shares_apart`).
YEARS_APART_REASON = "years_apart"
# What it opens with where dfo-apis says why it cannot serve the unit the user chose; its
# reason follows.
UNIT_REFUSED_REASON = "unit_refused: "

# The session-state slot holding why the recorded plan declines an ask, by the ask's
# number, where `UnsupportedOperation` has no code for it: a
# `common.mcp.search_gap.Gap`, `ONE_SECTOR_REASON`, `UNSPLIT_SECTOR_REASON`,
# `UNITS_APART_REASON`, `NO_SHARED_UNIT_REASON`, `YEARS_APART_REASON`, a reason opening with
# `UNIT_REFUSED_REASON`, or `UNSTATED_REASON`. The plan states
# `unsupported_ask` for such a decline. The reason sits beside the plan because a release rejects a stored plan
# that holds a code or a field it does not know (`harness.plan.model.plan.stored_plan`),
# and reads past a state key it does not know. Cleared with the plan (`clear_plan`).
DECLINE_REASONS_STATE_KEY = "planner:decline_reasons"
DECLINE_REASONS_SLOT: Final[Slot[dict[int, str], Mapping[int, str]]] = Slot(
    DECLINE_REASONS_STATE_KEY, load=_by_ask, dump=_by_ask_stored
)

# The session-state slot holding the unit the plan being edited reads each part of money in, as
# `UnitChoice` JSON, by the part's key and spec_ids (`harness.turn.price_gate.plan_prices`): an
# edit keeps them (`harness.turn.price_gate.price_plan_reads`). Written as an entry edits a plan,
# and cleared with the plan (`clear_plan`).
EDITED_PRICES_STATE_KEY = "planner:edited_prices"
EDITED_PRICES_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    EDITED_PRICES_STATE_KEY, load=view_of_dict
)
# The session-state slot holding, for the reader, a sentence on each unit the recorded plan
# moved figures of the plan it edits out of. Cleared with the plan (`clear_plan`).
PRICES_MOVED_STATE_KEY = "planner:prices_moved"
PRICES_MOVED_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(
    PRICES_MOVED_STATE_KEY, load=tuple_of_list
)

# The asks a `period_reduction_unstated` refusal named in the planner's
# current entry, by number. No optional decline covers one of them
# (`harness.agents.planner.submit.pins._declinable`). Cleared and kept with
# `UNSUPPORTED_STATE_KEY`.
REDUCTION_REFUSED_ASKS_STATE_KEY = "planner:reduction_refused_asks"
REDUCTION_REFUSED_ASKS_SLOT: Final[Slot[frozenset[int], Iterable[int]]] = Slot(
    REDUCTION_REFUSED_ASKS_STATE_KEY, load=lambda raw: frozenset(raw or ()), dump=sorted
)

# Every spec_id the executor refused since the session's last first-draft
# entry, as a list of bare spec_ids. `harness.agents.host.adapter.PlannerAdapter` writes
# it on each entry and clears it on a first draft, and admission refuses a plan
# pinning one still in force (`harness.agents.planner.submit.chain.refused_in_force`,
# `harness.agents.planner.submit.chain.admit`).
REFUSED_SPECS_STATE_KEY = "planner:refused_spec_ids"
REFUSED_SPECS_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(
    REFUSED_SPECS_STATE_KEY, load=tuple_of_list
)
# Each refused spec_id's `RefusedSpec`, its code and time, by spec_id. Kept
# under a key of its own so `REFUSED_SPECS_STATE_KEY` keeps the shape a build
# that reads only the ids expects; a spec_id with no entry here reads as
# refused with no code or time (`load_refused_specs`).
REFUSAL_DETAILS_STATE_KEY = "planner:refused_spec_details"
REFUSAL_DETAILS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    REFUSAL_DETAILS_STATE_KEY, load=view_of_dict
)
# The time of the latest Search call made that settled on each spec_id, by
# spec_id: the search for an input the planner pinned no dataset for
# (`harness.agents.planner.reads.source_reads.pin_by_search`) and each compile
# (`harness.agents.planner.reads.source_reads.compile_on_basis`, `compile_whole`). An answer served
# again keeps the time of the call that made it
# (`harness.pipeline.translation.discovery.resolution.answered_once_at`), so it
# moves nothing (`record_spec_searched`). Kept beside the pins, whose stored
# shape it leaves as it was.
SPEC_SEARCHED_STATE_KEY = "planner:spec_searched_at"
SPEC_SEARCHED_SLOT: Final[Slot[dict[str, datetime], Mapping[str, datetime]]] = Slot(
    SPEC_SEARCHED_STATE_KEY,
    load=lambda raw: {spec_id: datetime.fromisoformat(at) for spec_id, at in (raw or {}).items()},
    dump=lambda held: {spec_id: at.isoformat() for spec_id, at in held.items()},
)

# The session-state slot holding a `PinSource` for every spec_id the
# planner was shown this entry, keyed by spec_id in the order it was shown.
# `harness.agents.host.adapter` writes it from the search
# readings its first message renders, one entry per spec_id they name.
# `propose_plan` (`harness.agents.planner.tools`) reads a settled entry's measure choice and
# the identity its block carries, and
# `harness.pipeline.translation.discovery.discover_source.build_discover_source` builds a pinned
# requirement's source from an entry with no `search` call.
PIN_SOURCES_STATE_KEY = "planner:pin_sources"
PIN_SOURCES_SLOT: Final[Slot[dict[str, PinSource], Mapping[str, PinSource]]] = Slot(
    PIN_SOURCES_STATE_KEY,
    load=lambda raw: {
        spec_id: PinSource.model_validate(source) for spec_id, source in (raw or {}).items()
    },
    dump=lambda sources: {
        spec_id: source.model_dump(mode="json") for spec_id, source in sources.items()
    },
)

# The session-state slot holding a `WindowedPin` for every pin of a dataset
# whose identity a search in the conversation recorded
# (`recorded_identity`), that the plan `propose_plan` (`harness.agents.planner.tools.propose`) last
# recorded moves to that identity over a dataset requirement's own period.
# `harness.pipeline.translation.discovery.discover_source.build_discover_source` takes such a
# requirement's source from Search's answer for the copy's identity, with no `search` call. Each
# is stored whole, its identity included.
# Unset until a plan pins such a copy. A copy stored in a shape `WindowedPin`
# rejects, one a release with other fields wrote, is left out, and the omission
# is logged; a requirement pinned to it is then discovered through `search`.
WINDOWED_PINS_STATE_KEY = "planner:windowed_pins"
# The session-state slot holding each `MintedWindow`, dfo-apis' answer to a route 5
# edit setting the window of a `/v2` dataset a plan pins
# (`harness.agents.planner.reads.source_reads.mint_window`), by `MintedWindow.key`, so a
# dataset is copied over one window once a session, and a refused copy is asked once.
# Unset until a plan pins a `/v2` dataset over another window than its own.
MINTED_WINDOWS_STATE_KEY = "planner:minted_windows"
WINDOWED_PINS_SLOT: Final[Slot[dict[str, WindowedPin], Iterable[WindowedPin]]] = Slot(
    WINDOWED_PINS_STATE_KEY,
    load=lambda raw: {
        pin.spec_id: pin
        for pin in valid_entries(raw, WindowedPin, logger=logger, state_key=WINDOWED_PINS_STATE_KEY)
    },
    dump=lambda pins: [pin.model_dump(mode="json") for pin in pins],
)
MINTED_WINDOWS_SLOT: Final[Slot[dict[str, MintedWindow], Iterable[MintedWindow]]] = Slot(
    MINTED_WINDOWS_STATE_KEY,
    load=lambda raw: {
        minted.key: minted
        for minted in valid_entries(
            raw, MintedWindow, logger=logger, state_key=MINTED_WINDOWS_STATE_KEY
        )
    },
    dump=lambda minted: [entry.model_dump(mode="json") for entry in minted],
)

# The session-state slot holding each pin compiled to put a calculation's
# inputs on one measure basis or provider scope, or a declared whole over its
# part (`AlignedPin`), which `harness.agents.planner.submit.alignment.derivations.aligned_bases`
# reads and `harness.agents.planner.reads.source_reads.with_source_reads` writes
# (`harness.agents.planner.submit.alignment.pins.save_aligned_pin`).
ALIGNED_PINS_STATE_KEY = "planner:aligned_pins"
ALIGNED_PINS_SLOT: Final[Slot[tuple[AlignedPin, ...], Iterable[AlignedPin]]] = Slot(
    ALIGNED_PINS_STATE_KEY,
    load=lambda raw: tuple(AlignedPin.model_validate(pin) for pin in raw or ()),
    dump=lambda pins: [pin.model_dump(mode="json") for pin in pins],
)

# The session-state slot holding the spec block of each source a referral
# offers the planner in place of a pin
# (`harness.pipeline.translation.discovery.discover_source.build_discover_source`), or that a scope
# read answered (`harness.agents.planner.reads.source_reads.read_scope`), by spec_id. `held_sources`
# reads it. Recording a plan drops each block it cannot pin (`keep_found_sources`).
FOUND_SOURCES_STATE_KEY = "planner:found_sources"
FOUND_SOURCES_SLOT: Final[Slot[dict[str, dict[str, Any]], Mapping[str, Mapping[str, Any]]]] = Slot(
    FOUND_SOURCES_STATE_KEY, load=lambda raw: dict(raw or {})
)

# The key a spec block carries when Search served it other than as a definite
# search part's own spec, as a candidate, a nearest series or a resolve posting
# no scope entries, and it states no `resolved.scope_choices` (`scope_unread`):
# whether its series has any is unknown until its identity is resolved
# (`harness.agents.planner.submit.alignment.derivations.aligned_bases`).
SCOPE_UNREAD_BLOCK_KEY = "_scope_unread"

# The session-state slot holding, for each pin compiled (`AlignedPin.key`),
# the warning codes on its origin's record when it was compiled
# (`CompileWarnings`), written beside it by
# `harness.agents.planner.submit.alignment.pins.save_aligned_pin`, an empty list included. Kept off
# `AlignedPin`, so a build that predates it still loads the compiles. A
# compile with no entry was held before the slot existed.
ALIGNED_PIN_WARNINGS_STATE_KEY = "planner:aligned_pin_warnings"
ALIGNED_PIN_WARNINGS_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ALIGNED_PIN_WARNINGS_STATE_KEY, load=tuple_of_list
)

# The session-state slot holding an `AlignedInput` for every dataset
# requirement of the plan `propose_plan` (`harness.agents.planner.tools.propose`) last recorded that
# admission pinned to a compiled pin (`AlignedPin`) in place of the pin it
# states. Unset until a plan holds one. An entry stored in a shape
# `AlignedInput` rejects is left out, and the omission is logged; its
# requirement then reads as pinned to the compile.
ALIGNMENTS_STATE_KEY = "planner:alignments"
ALIGNMENTS_SLOT: Final[Slot[dict[str, AlignedInput], Iterable[AlignedInput]]] = Slot(
    ALIGNMENTS_STATE_KEY,
    load=lambda raw: {
        entry.requirement_id: entry
        for entry in valid_entries(raw, AlignedInput, logger=logger, state_key=ALIGNMENTS_STATE_KEY)
    },
    dump=lambda entries: [entry.model_dump(mode="json") for entry in entries],
)

# The session-state slot holding a `PinVerdict` for every pinned dataset
# requirement of the plan `propose_plan` (`harness.agents.planner.tools.propose`) last
# recorded: whether admission judged its pin to answer a narrower question
# than the one asked
# (`harness.agents.planner.submit.chain._pin_verdicts`), which the translator reads in place
# of judging it again. Unset until a plan is recorded with them. An entry
# stored in a shape `PinVerdict` rejects is left out, and the omission is
# logged; the translator then judges that pin itself.
PIN_VERDICTS_STATE_KEY = "planner:pin_verdicts"
PIN_VERDICTS_SLOT: Final[Slot[dict[str, PinVerdict], Iterable[PinVerdict]]] = Slot(
    PIN_VERDICTS_STATE_KEY,
    load=lambda raw: {
        verdict.requirement_id: verdict
        for verdict in valid_entries(
            raw, PinVerdict, logger=logger, state_key=PIN_VERDICTS_STATE_KEY
        )
    },
    dump=lambda verdicts: [verdict.model_dump(mode="json") for verdict in verdicts],
)

# The session-state slot holding what `propose_plan` (`harness.agents.planner.tools.propose`)
# read about every year a pinned dataset holds, by the pin's spec_id, as its
# first year and its rows, or null when Search's answer over no window stated
# no first year.
# One read answers every requirement and every later proposal of the turn that
# pins the dataset. Unset until a start that follows the newest data needs one.
FULL_HISTORIES_STATE_KEY = "planner:full_histories"
FULL_HISTORIES_SLOT: Final[
    Slot[dict[str, FullHistory | None], Mapping[str, FullHistory | None]]
] = Slot(
    FULL_HISTORIES_STATE_KEY,
    load=lambda raw: {
        spec_id: None if history is None else FullHistory(history["first_year"], history["rows"])
        for spec_id, history in (raw or {}).items()
    },
    dump=lambda held: {spec_id: _stored_history(history) for spec_id, history in held.items()},
)


def _stored_history(history: FullHistory | None) -> dict[str, Any] | None:
    """`history` as `FULL_HISTORIES_STATE_KEY` stores it."""
    return None if history is None else history._asdict()


# The session-state slot holding the outputs the user asked for, as a JSON
# list of strings numbered by position, at most `MAX_PLAN_ASKS` of at most
# `MAX_ASK_CHARS` characters each (`ASKS_SLOT`). The orchestrator's
# `plan_start` node writes it beside the brief on every plan call, and the
# `plan` tool refuses a call that lists none
# (`harness.tools.asks.asks_refusal`). `harness.agents.host.adapter` lists the asks in the
# planner's first message, and `propose_plan` (`harness.agents.planner.tools.propose`) copies them onto
# every plan it records, so `Plan` refuses one that does not account for each
# exactly once. Unset, a plan carries no asks and no ask is accounted for.
ASKS_STATE_KEY = "orchestrator:asks"
ASKS_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(ASKS_STATE_KEY, load=tuple_of)

# The session-state slot holding the parties the asks break down by, as a JSON
# list of `AskBreakdown`, one per ask that names any (`ASK_BREAKDOWNS_SLOT`).
# `plan_start` writes it beside `ASKS_STATE_KEY`, and `propose_plan` copies it
# onto every plan it records beside the asks. Unset, no ask breaks down by a
# party.
ASK_BREAKDOWNS_STATE_KEY = "orchestrator:ask_breakdowns"
ASK_BREAKDOWNS_SLOT: Final[Slot[tuple[AskBreakdown, ...], Sequence[Mapping[str, Any]] | None]] = (
    Slot(
        ASK_BREAKDOWNS_STATE_KEY,
        load=lambda raw: tuple(AskBreakdown.model_validate(breakdown) for breakdown in raw or ()),
    )
)

# The session-state slot holding the numbers of the asks the user put to one
# figure, or one ranking, over several years taken together, as a JSON list of
# ints (`ASKS_ACROSS_YEARS_SLOT`). `plan_start` writes it beside
# `ASKS_STATE_KEY`, and `propose_plan` copies it onto every plan it records
# beside the asks. Unset, no ask is across years.
ASKS_ACROSS_YEARS_STATE_KEY = "orchestrator:asks_across_years"
ASKS_ACROSS_YEARS_SLOT: Final[Slot[tuple[int, ...], Sequence[int] | None]] = Slot(
    ASKS_ACROSS_YEARS_STATE_KEY, load=tuple_of
)

# How many plans one entry into the planner may propose -- a first draft and
# three more, each patching the recorded plan. Each proposal
# opens a fresh discovery budget, so without a cap a refer-and-repropose loop
# is unbounded in calls and spend. The count starts over on every entry into
# the planner (a new turn, a user amendment, a replan), while `Plan.version`
# keeps climbing across entries, so a plan's version can exceed this.
MAX_PLAN_ROUNDS = 4


# The window of a dataset that is its own latest year, in the engine form.
LATEST_WINDOW: Final[Mapping[str, object]] = {"kind": "latest"}


def period_window(
    period: Period, *, end_open: bool = False, include: Iterable[str] = ()
) -> dict[str, object]:
    """`period` as an identity's `requested_window`.

    With `end_open` the range states `start_year` alone, the form apis
    ends at the current year at every mint
    (`datasets_api.adapter.window_to_identity` writes no `end_year` key
    either), so the definition reaches years published after the plan.

    `include` names the held-back classes (`"partial"`, `"projected"`) the
    window opts into, in the identity's normal form: sorted, de-duplicated,
    and omitted when empty. An open window never carries it, since apis
    leaves held-back rows out of open reads.
    """
    if end_open:
        return open_window(period.start)
    window: dict[str, object] = {
        "kind": "range",
        "start_year": period.start,
        "end_year": period.end,
    }
    if classes := sorted(set(include)):
        window["include"] = classes
    return window


def retrieves_period(
    window: object,
    requirement: DatasetRequirement,
    *,
    first_year: int | None,
    include: Iterable[str] = (),
) -> bool:
    """Whether `window`, an identity's `requested_window`, is one `requirement` is retrieved over.

    A closed requirement is retrieved over its `period` exactly, opting into
    the held-back classes `include` names (`licensed_include`). One stating
    `period_end_open` is retrieved over a range with no end year, from
    `first_year` where it reads its dataset's whole history, the year the
    plan's split reads it from (`HistorySplit.whole_history`), and from its
    period's start otherwise (`harness.agents.planner.submit.chain._window_pins`).
    One stating `period_latest` is retrieved over the latest year (`LATEST_WINDOW`).
    """
    if requirement.period_latest:
        return window == LATEST_WINDOW
    if not requirement.period_end_open:
        return window == period_window(requirement.period, include=include)
    start = requirement.period.start if first_year is None else first_year
    return window == open_window(start)


class FullHistory(NamedTuple):
    """The first year a dataset holds, and the rows of every year it holds when Search counted them."""

    first_year: int
    rows: int | None


def _whole_year(value: object) -> int | None:
    """`value` as a year when it is one: an integer, or the text of one."""
    if isinstance(value, bool) or not isinstance(value, int | str):
        return None
    try:
        return int(value)
    except ValueError:
        return None


def full_history(block: Mapping[str, Any]) -> FullHistory | None:
    """What Search's answer `block` states about every year its dataset holds: the
    `/v2` part it keeps (`answered_part`) read with the version 2 definition a search in
    the conversation recorded for its dataset (`recorded_identity`), as
    `answer_full_history` reads it. `None` when the block keeps no part, none is on
    record, or the definition is over a window.
    """
    part = answered_part(block)
    if part is None:
        return None
    spec_id = block.get("spec_id")
    recorded = recorded_identity(spec_id) if isinstance(spec_id, str) else None
    if recorded is None or not is_version_2(recorded.identity):
        return None
    return answer_full_history(part, recorded.identity)


def answer_full_history(
    part: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> FullHistory | None:
    """What the `/v2` part `part`, whose dataset's stored definition is `definition`,
    states about every year its dataset holds.

    Only a part over a definition with no window (`window` of kind `all`) states it:
    the first year is its coverage's `from`, the rows its coverage's `rows`. `None`
    when the definition is not read, is over a window, or the coverage states no first
    year.
    """
    window = identity_window(definition) if definition is not None else None
    if window is None or window.get("kind") != "all":
        return None
    return coverage_history(part)


def coverage_history(part: Mapping[str, Any]) -> FullHistory | None:
    """What the `/v2` part `part`, describing a dataset over every year it holds,
    states about those years: the first year is its coverage's `from`, the rows its
    coverage's `rows`. `None` when the coverage states no first year."""
    years = served_years(part)
    if years is None:
        return None
    rows = (part.get("coverage") or {}).get("rows")
    return FullHistory(first_year=years[0], rows=rows if whole(rows) else None)


class RecordedDefinition(Protocol):
    """A dataset's definition as a search in the conversation recorded it (`recorded_identity`).

    `identity` is the identity document its spec_id hashes from, and
    `groups` the sets a role's places were asked for as.
    """

    @property
    def identity(self) -> Mapping[str, Any]: ...

    @property
    def groups(self) -> tuple[ResolvedGroup, ...]: ...


class WindowedPin(StrictModel):
    """A pinned dataset whose identity is on record, copied over a requirement's window.

    The copy is the dataset dfo-apis' route 5 stores for the edit setting the window of
    `windowed_from` (`dataset_window`): `spec_id` is its id, `identity` the definition
    dfo-apis stores for it, and `block` the spec block of the route 4 answer describing
    it (`harness.plan.search.answer.spec_block_view`), from which discovery reads its
    source with no further call. The window is the requirement's period, or a range
    with no end year for a requirement stating `period_end_open`.

    A copy a conversation stored before route 5 copied windows was built in the
    harness from its origin's identity (`data_mcp.definitions.writes.windowed_identity`):
    it holds no `block`, and `groups` are the sets its places were asked for as, posted
    again beside the copy.
    """

    spec_id: SpecId
    identity: dict[str, Any]
    windowed_from: SpecId
    resolved_sources: tuple[ResolvedSourceMention, ...] = Field(
        default=(), exclude_if=lambda mentions: not mentions
    )
    groups: tuple[ResolvedGroup, ...] = Field(default=(), exclude_if=lambda groups: not groups)
    block: dict[str, Any] | None = Field(default=None, exclude_if=lambda block: block is None)


class MintedWindow(StrictModel):
    """dfo-apis' answer to the route 5 edit setting the window of the `/v2` dataset
    `origin` to `window` (`dataset_window`), and its `party_totals` and `open_roles`
    where they are set: the copy it stored (`windowed`), or, where dfo-apis refused the edit or its describe
    or definition could not be read, no copy and the `reason`. A dataset with no copy
    over a window alone keeps its own window, as a pin with no identity on record
    does, and a plan wanting one without its party totals, or with a side open, is refused
    (`harness.agents.planner.submit.chain._window_pins`)."""

    origin: SpecId
    window: dict[str, Any]
    party_totals: str | None = Field(default=None, exclude_if=lambda totals: totals is None)
    open_roles: tuple[str, ...] = Field(default=(), exclude_if=lambda roles: not roles)
    windowed: WindowedPin | None = None
    reason: str | None = None

    @property
    def key(self) -> str:
        """The key the edit is held under (`minted_window_key`)."""
        return minted_window_key(
            self.origin,
            self.window,
            party_totals=self.party_totals,
            open_roles=self.open_roles,
        )


def minted_window_key(
    origin: str,
    window: Mapping[str, Any],
    *,
    party_totals: str | None = None,
    open_roles: Sequence[str] = (),
) -> str:
    """The key `MINTED_WINDOWS_SLOT` holds the copy of `origin` over `window` under,
    with `party_totals` and `open_roles` where the edit sets them."""
    key = f"{origin} {json.dumps(dict(window), sort_keys=True)}"
    if party_totals is not None:
        key += f" party_totals={party_totals}"
    return f"{key} open_roles={','.join(open_roles)}" if open_roles else key


def dataset_window(window: Mapping[str, Any]) -> dict[str, Any]:
    """`window`, a window of the engine form (`period_window`,
    `common.apis.identity_view.identity_window`), as the `window` of a `/v2`
    definition, which route 5's `set` replaces whole: a range from its start year to
    its end year, with no end year where it states none, any other kind by its kind,
    and either with the held-back classes it opts into."""
    kind = window.get("kind") or "all"
    stated: dict[str, Any] = {"kind": kind}
    if kind == "range":
        stated["from"] = window.get("start_year")
        if window.get("end_year") is not None:
            stated["to"] = window["end_year"]
    if include := window.get("include"):
        stated["include"] = list(include)
    return stated


def requested_window(window: object) -> dict[str, Any] | None:
    """`window`, the `window` of a `/v2` definition, in the engine form
    (`common.apis.identity_view.definition_window`), the inverse of `dataset_window`.
    `None` for a window that is not a mapping stating its kind."""
    if not isinstance(window, Mapping) or not isinstance(window.get("kind"), str):
        return None
    return definition_window(window)


def definition_unit_request(definition: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The unit `definition`, a source's `/v2` definition, binds by request, as its engine
    view states it (`common.apis.identity_view.engine_view`, `facets.unit.request`);
    `None` when it binds its unit by ref or binds none."""
    unit = (engine_view(definition or {}).get("facets") or {}).get("unit")
    request = unit.get("request") if isinstance(unit, Mapping) else None
    return request if isinstance(request, Mapping) else None


def save_full_history(state: SessionState, spec_id: str, history: FullHistory | None) -> None:
    """Record `history` as what a read of the dataset `spec_id` over no window
    stated. Every other entry is kept as stored."""
    stored = dict(state.get(FULL_HISTORIES_STATE_KEY) or {})
    stored[spec_id] = _stored_history(history)
    state[FULL_HISTORIES_STATE_KEY] = stored


def windowed_origins(state: SessionState) -> dict[str, str]:
    """Each windowed copy's spec_id and the origin it was copied from (`WINDOWED_PINS_SLOT`)."""
    return {pin.spec_id: pin.windowed_from for pin in WINDOWED_PINS_SLOT.read(state).values()}


# The spec block an earlier turn of a conversation stored, by spec_id: a
# lookup over the earlier turns' ledger as it stood when the lookup was made.
type EarlierBlocks = Callable[[str], Mapping[str, Any] | None]

# The current conversation's index of the spec blocks earlier turns stored
# (`harness.turn.conversation.state.ConversationState.earlier_blocks`), set by
# `harness.studio.routes.segment.set_turn_context` for each segment. Each call builds the index over the
# turns closed by then. A turn's session state holds no earlier turn's block,
# so a pin or a fetch of one reads it here.
current_earlier_blocks: ContextVar[Callable[[], EarlierBlocks] | None] = ContextVar(
    "earlier_blocks", default=None
)


def earlier_blocks() -> EarlierBlocks:
    """The current conversation's lookup of the spec block an earlier turn
    stored for a spec_id. It answers `None` outside a conversation or when no
    earlier turn stored one. The earlier turns' ledger is indexed once, at
    the first lookup, so a caller resolving many spec_ids takes one lookup
    and asks it each."""
    build = current_earlier_blocks.get()
    if build is None:
        return _no_earlier_block
    index: EarlierBlocks | None = None

    def lookup(spec_id: str) -> Mapping[str, Any] | None:
        nonlocal index
        if index is None:
            index = build()
        return index(spec_id)

    return lookup


def _no_earlier_block(spec_id: str) -> Mapping[str, Any] | None:
    """No block: the lookup outside a conversation (`earlier_blocks`)."""
    return None


def earlier_block(spec_id: str) -> Mapping[str, Any] | None:
    """The spec block an earlier turn of the current conversation stored for
    `spec_id` (`earlier_blocks`); `None` outside a conversation or when no
    earlier turn stored one."""
    return earlier_blocks()(spec_id)


# The current conversation's lookup of the definition a search in it
# recorded for a spec_id, this turn or an earlier one
# (`harness.turn.conversation.state.ConversationState.recorded_identity`), set by
# `harness.studio.routes.segment.set_turn_context` for each segment beside `current_earlier_blocks`. Every
# identity it returns hashes to its spec_id.
current_recorded_identity: ContextVar[Callable[[str], RecordedDefinition | None] | None] = (
    ContextVar("recorded_identity", default=None)
)


def recorded_identity(spec_id: str) -> RecordedDefinition | None:
    """The definition a search in the current conversation recorded for
    `spec_id`; `None` outside a conversation or when none recorded one."""
    lookup = current_recorded_identity.get()
    return lookup(spec_id) if lookup is not None else None


class _ShownDefinition(NamedTuple):
    """The definition of a dataset the planner was shown, the one dfo-apis stores for
    its `/v2` dataset, with the sets its places were asked for as and the sources its
    part was asked for or to leave out."""

    identity: Mapping[str, Any]
    groups: tuple[ResolvedGroup, ...] = ()
    resolved_sources: tuple[ResolvedSourceMention, ...] = ()


class DefinitionOnRecord(NamedTuple):
    """Whether a dataset's definition can be put on record, and if not, why.

    `definition` is the definition on record. `reason` says why none is when
    a pin source holds a definition that cannot be put on record. Both are
    `None` when no definition is on record and none is refused.
    """

    definition: RecordedDefinition | None = None
    reason: str | None = None


def answer_definition(
    spec_id: str, part: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> DefinitionOnRecord:
    """The definition a pin source holding `part`, the `/v2` part that settled on
    `spec_id`, puts on record: `definition`, the one dfo-apis stores for the dataset
    (`PinSource.definition`), with the sources the part was asked for or to leave out.

    Neither field is set when no definition was read. `reason` is set when data-mcp
    would refuse the definition (`caller_definition`).
    """
    if definition is None:
        return DefinitionOnRecord()
    try:
        caller_definition({"schema_version": 1, "spec_id": spec_id, "identity": definition})
    except (IdentityMismatch, IdentityUnusable) as exc:
        return DefinitionOnRecord(reason=str(exc))
    mentions = tuple(
        ResolvedSourceMention.model_validate(mention) for mention in source_mentions(part)
    )
    return DefinitionOnRecord(_ShownDefinition(definition, (), mentions))


def identity_or_refusal(
    pin: str,
    *,
    shown: Mapping[str, PinSource],
    definition_lookup: Callable[[str], RecordedDefinition | None] | None = None,
) -> DefinitionOnRecord:
    """The definition on record for `pin`, and why none is when `pin`'s source in `shown`
    holds one that cannot be.

    The definition is the one a search in the conversation recorded
    (`recorded_identity`), else the one `definition_lookup` answers:
    `harness.agents.planner.submit.chain.admit` and the translator pass the discovery log's
    (`harness.pipeline.translation.discovery.log.DiscoveryLog.recorded_definition`), which holds
    each source the translator offered. Otherwise it is, for a pin whose source in
    `shown` holds a `/v2` part (`PinSource.answer`, else the part its block keeps),
    the one dfo-apis stores for its dataset (`answer_definition`). A scope choice
    switched on the plan card (`harness.graph.nodes.switch`) or an input put on its
    calculation's basis (`harness.agents.planner.reads.source_reads.compile_on_basis`,
    `harness.agents.planner.reads.source_reads.compile_whole`) is held in `held_sources`
    and in no search record.

    The reason is `None` with a definition, and when none is on record
    because no search recorded one and `pin`'s source holds none.
    """
    recorded: RecordedDefinition | None = recorded_identity(pin)
    if recorded is None and definition_lookup is not None:
        recorded = definition_lookup(pin)
    if recorded is not None or pin not in shown:
        return DefinitionOnRecord(recorded)
    source = shown[pin]
    block = source.spec_block(pin)
    part = source.answer or answered_part(block)
    if part is not None:
        return answer_definition(pin, part, source.definition)
    return DefinitionOnRecord()


def identity_on_record(
    pin: str,
    *,
    shown: Mapping[str, PinSource],
    definition_lookup: Callable[[str], RecordedDefinition | None] | None = None,
) -> RecordedDefinition | None:
    """The definition on record for `pin`; `None` when none is (`identity_or_refusal`)."""
    return identity_or_refusal(pin, shown=shown, definition_lookup=definition_lookup).definition


# The seconds a discovery call made now may take inside a planner entry. That is
# what remains of the request's wall-clock bound (`harness.turn.budget.TurnBudget`).
# Set by `harness.agents.host.adapter` for each planner run inside a request. Unset
# otherwise, where a call takes its capability row's own timeout.
current_discovery_time_left: ContextVar[Callable[[], float] | None] = ContextVar(
    "discovery_time_left", default=None
)


def discovery_time_left() -> float | None:
    """The seconds a discovery call made now may take; `None` outside a planner entry."""
    time_left = current_discovery_time_left.get()
    return time_left() if time_left is not None else None


class PinSource(StrictModel):
    """A dataset the planner was shown this entry, as a pin of it is honoured.

    `block` is the spec block this turn's search returned for it, `None` when
    none was carried forward. `warnings` are the warning codes of the search
    part that returned it. `settled` says the search settled on it: a
    `definite` part, or a candidate or nearest series the orchestrator
    fetched (`chosen`); a pin of a settled source's measure states the
    measure decision `propose_plan` writes (`harness.agents.planner.submit.chain.measure_choices`).
    `earlier_turn` says an earlier turn of the conversation
    read it and no search this turn returned it; its block is then not held
    here but read through `earlier_block` (`spec_block`). `other_count_of`
    is the spec_id of the source that offered this one as another way of
    counting its flow, when only a `fetch` of it settled it
    (`harness.cards.records.text.SearchReading.other_count_of`): its block then
    names its own measure, which search did not elect. `asked_roles` are the
    flow parties the search part that settled on it asked for, each a
    `harness.plan.terms.parties.PARTY_ROLES` word, empty when it named none.
    `answer` is the `/v2` part that settled on it when data-mcp's `search` reads the
    `/v2` answer, held in place of `block`; `None` for a source of the resolve route.
    `definition` is the definition dfo-apis stores for that part's dataset
    (`harness.plan.search.dataset_definition.read_dataset_definition`), `None` when
    none was read. The currencies dfo-apis converts that dataset to are held once per
    dataset in the conversation's state (`harness.turn.slots.units.held_currency_offers`).
    """

    provenance_ref: str | None = None
    provenance_account: str | None = None
    block: dict[str, Any] | None = None
    answer: dict[str, Any] | None = Field(default=None, exclude_if=lambda answer: answer is None)
    definition: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda definition: definition is None
    )
    warnings: tuple[str, ...] = ()
    settled: bool = False
    earlier_turn: bool = False
    other_count_of: str | None = None
    asked_roles: tuple[str, ...] = Field(default=(), exclude_if=lambda roles: not roles)

    def spec_block(
        self, spec_id: str, earlier: EarlierBlocks | None = None
    ) -> Mapping[str, Any] | None:
        """The spec block a pin of `spec_id`, this source, reuses. An earlier
        turn's is read through `earlier`, a lookup the caller took once for
        every source it resolves, else `earlier_block`."""
        if not self.earlier_turn:
            return self.block
        return (earlier or earlier_block)(spec_id)


def warning_codes(warnings: object) -> tuple[str, ...]:
    """The `warning_code` of each warning dict in `warnings`, a list as search returns it.

    Every pin source reads its warnings here, whether `pin_by_search` took
    them from a digest or the orchestrator's stored block did, so a warning
    stating no code is `unspecified` on both.
    """
    if not isinstance(warnings, list):
        return ()
    return tuple(warning_code(warning) for warning in warnings if isinstance(warning, Mapping))


class PinVerdict(StrictModel):
    """Whether admission judged the pin `spec_id` of the dataset requirement
    `requirement_id` to answer a narrower question than the one asked
    (`narrowed`, `harness.pipeline.translation.discovery.pins.narrowed_pin`). `spec_id` is the pin
    the requirement holds in the plan recorded with the verdict: the copy
    (`WindowedPin`) or the dataset on record admission moved it to."""

    requirement_id: str
    spec_id: SpecId
    narrowed: bool


class AlignedPin(StrictModel):
    """A pin compiled from the pin `origin` on the options `option_ids`, which Search answered as `spec_id`.

    `option_ids` holds one option per axis moved, measure basis or provider
    scope, sorted (`harness.agents.planner.submit.alignment.pins.Realignment.option_ids`). `digest`
    is Search's answer as a search's digest
    (`harness.pipeline.answer_digest.answer_digest`), which the planner adapter stores
    as a reading of the conversation.

    A declared whole (`whole_axis` set, `DatasetRequirement.whole_of`) is
    the total dfo-apis' route 5 mints from the part pinned to `origin` on `whole_axis`,
    every other choice held on the part's options, and moves no option
    (`option_ids` empty, `harness.agents.planner.submit.alignment.pins.Realignment.whole_axis`).
    `whole` is route 5's statement of how it took the whole
    (`harness.plan.search.alternatives.DatasetWhole`), and `release` the release
    the describe of the whole answered under, set only for the whole of a part over
    the latest year, which a later release can move: such a pin is held for the
    planner entry it was minted in alone (`drop_release_tied_wholes`).

    A pin dfo-apis stored as a `/v2` dataset (an edit or a whole) keeps the route 4
    part describing it in its block, and `definition` holds the definition dfo-apis
    stores for that dataset (`harness.plan.search.dataset_definition.read_dataset_definition`),
    as `PinSource.definition` does for a shown part; `None` for a pin of the resolve
    route, or where dfo-apis served none.

    The warning codes on the origin's record when it was compiled are held
    beside it (`compile_warnings`).
    """

    origin: str
    option_ids: tuple[str, ...]
    spec_id: str
    digest: dict[str, Any]
    whole_axis: str | None = None
    whole: DatasetWhole | None = Field(default=None, exclude_if=lambda whole: whole is None)
    release: str | None = Field(default=None, exclude_if=lambda release: release is None)
    definition: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda definition: definition is None
    )

    @property
    def key(self) -> tuple[str, tuple[str, ...], str | None]:
        """What this pin was compiled for: its origin, its options and the axis it leaves open."""
        return self.origin, self.option_ids, self.whole_axis

    @property
    def block(self) -> Mapping[str, Any] | None:
        """The spec block Search answered the compile with, `None` where it states none."""
        block = self.digest.get("spec_block")
        return block if isinstance(block, Mapping) else None

    @property
    def current(self) -> bool:
        """Whether this release reads the pin: any pin but a declared whole, and a
        whole holding route 5's statement of how it was taken (`whole`). A whole an
        earlier release compiled through the resolve route states none."""
        return self.whole_axis is None or self.whole is not None


def aligned_pins(state: SessionState) -> tuple[AlignedPin, ...]:
    """The pins `ALIGNED_PINS_STATE_KEY` holds that this release reads
    (`AlignedPin.current`), oldest first; empty when unset.

    A declared whole compiled by an earlier release is left out, and the
    omission is logged at debug level, since every reader of a turn reads the
    pins again, so every reader holds the same pins: admission asks
    route 5 for the whole again (`harness.agents.planner.submit.alignment.bases.declared_wholes`),
    and its compile replaces the old pin
    (`harness.agents.planner.submit.alignment.pins.save_aligned_pin`).
    """
    pins = ALIGNED_PINS_SLOT.read(state)
    stale = [pin.spec_id for pin in pins if not pin.current]
    if stale:
        logger.debug(
            "left out %d whole pins of %s that state no route 5 whole: %s",
            len(stale),
            ALIGNED_PINS_STATE_KEY,
            stale,
        )
    return tuple(pin for pin in pins if pin.current)


def drop_release_tied_wholes(state: SessionState) -> None:
    """Drop each whole `ALIGNED_PINS_STATE_KEY` holds that is tied to the release it
    was minted under (`AlignedPin.release`), as a new planner entry starts.

    The whole of a part over the latest year can take a fixed year the part's next
    release moves past, so its pin is kept no longer than the entry that minted it.
    Admission asks route 5 for it again, with no model call
    (`harness.agents.planner.submit.alignment.bases.declared_wholes`)."""
    pins = ALIGNED_PINS_SLOT.read(state)
    kept = tuple(pin for pin in pins if pin.release is None)
    if len(kept) != len(pins):
        ALIGNED_PINS_SLOT.write(state, kept)


def stale_whole_pins(state: SessionState) -> frozenset[str]:
    """The spec_ids of the whole pins `ALIGNED_PINS_STATE_KEY` holds that
    `aligned_pins` leaves out, as compiled by an earlier release
    (`AlignedPin.current`)."""
    return frozenset(pin.spec_id for pin in ALIGNED_PINS_SLOT.read(state) if not pin.current)


def states_scope_choices(block: Mapping[str, Any]) -> bool:
    """Whether `block` says how its series is counted on each scope axis, as a choice,
    or as no choice where it has none: a block keeping a `/v2` part (`answered_part`)
    that is a part, stating its `status`, whose alternatives list every rule axis it
    offers. A candidate or alternative a `/v2` part offers states none."""
    part = answered_part(block)
    return part is not None and part.get("status") is not None


def scope_unread(block: Mapping[str, Any]) -> dict[str, Any]:
    """`block`, a spec block Search served other than as a `definite` search
    part's own spec, marked `SCOPE_UNREAD_BLOCK_KEY` where it states no scope
    choices (`states_scope_choices`).

    Search states a part's scope choices on a `/v2` part alone. A candidate or a
    nearest series states none whatever choices its series has, so admission
    reads them first
    (`harness.agents.planner.submit.alignment.derivations.aligned_bases`). A block stating them says
    how it is counted wherever it came from.
    """
    if states_scope_choices(block):
        return dict(block)
    return {**block, SCOPE_UNREAD_BLOCK_KEY: True}


type CompileKey = tuple[str, tuple[str, ...], str | None]


class CompileWarnings(StrictModel):
    """The warning codes under which Search dropped part of the ask for the
    origin of the compile `origin`, `option_ids`, `whole_axis` names
    (`AlignedPin.key`), as the origin's record held them when it was compiled
    (`harness.pipeline.translation.discovery.pins.pin_warnings`). A compile from a part that
    answered a narrower question answers that narrower question too."""

    origin: str
    option_ids: tuple[str, ...]
    whole_axis: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def key(self) -> CompileKey:
        """The compile these warnings are for (`AlignedPin.key`)."""
        return self.origin, self.option_ids, self.whole_axis


def aligned_input(requirement: DatasetRequirement, pin: AlignedPin) -> AlignedInput:
    """`requirement`, as stated, pinned to the compiled `pin`."""
    return AlignedInput(
        requirement_id=requirement.id,
        spec_id=pin.spec_id,
        origin=pin.origin,
        option_ids=pin.option_ids,
        whole_axis=pin.whole_axis,
        stated_pin=requirement.source_spec_id,
        source=requirement.source,
        source_ref=requirement.source_ref,
        source_exclude=requirement.source_exclude,
        source_code=requirement.source_code,
    )


def aligned_stated_pins(state: SessionState) -> dict[str, set[str]]:
    """The pins the inputs alignment moved onto each compile state, by the
    compile's spec_id (`ALIGNMENTS_SLOT`, `AlignedInput.stated_pin`)."""
    stated: dict[str, set[str]] = {}
    for entry in ALIGNMENTS_SLOT.read(state).values():
        if entry.stated_pin is not None:
            stated.setdefault(entry.spec_id, set()).add(entry.stated_pin)
    return stated


def compiled_pin(state: SessionState, entry: AlignedInput) -> AlignedPin | None:
    """The compile `entry` pins its requirement to (`AlignedInput.key`), `None` when none is held."""
    return next((pin for pin in aligned_pins(state) if pin.key == entry.key), None)


def dataset_of(identity: Mapping[str, Any]) -> dict[str, Any]:
    """`identity` without its years: what a dataset and every copy of it over another window share."""
    return without_window(identity)


def series_key(identity: Mapping[str, Any] | None, *, dataset: str) -> str:
    """The series of the dataset `dataset`, whose stored definition is `identity`, as one
    comparable key: the definition without its years (`dataset_of`), or `dataset` where no
    definition is on record.

    An id is the hash of the whole definition, so what two searches over different years
    found of one series has two ids. A reader that tells years apart compares the years
    its requirements read beside this key."""
    if identity is None:
        return dataset
    return rfc8785.dumps(dataset_of(identity)).decode()


def clear_plan(state: MutableMapping[str, Any]) -> None:
    """Clear the plan `state` holds and remove the alignments that belong to it
    (`ALIGNMENTS_STATE_KEY`), the reasons of its declines
    (`DECLINE_REASONS_STATE_KEY`) and what it kept of an edited plan's prices
    (`EDITED_PRICES_STATE_KEY`, `PRICES_MOVED_STATE_KEY`), so the next plan reads none of
    them. A state with none holds no such key."""
    PLAN_SLOT.write(state, None)
    state.pop(ALIGNMENTS_STATE_KEY, None)
    state.pop(DECLINE_REASONS_STATE_KEY, None)
    state.pop(EDITED_PRICES_STATE_KEY, None)
    state.pop(PRICES_MOVED_STATE_KEY, None)


class NewQuestionSource(TitlelessEnum):
    """Which of the user's messages asks the new question when the planner reads
    the user's amendment as a different question (`harness.agents.planner.run`'s
    `new_question` hand-back): `amendment`, the change they asked for on the
    plan card, or `answer`, their own-words answer to the question the planner
    asked about it, which the harness hands on, as stored, as the next turn
    (`harness.graph.nodes.planning`)."""

    AMENDMENT = "amendment"
    ANSWER = "answer"


def record_unsupported(
    state: SessionState, operation: UnsupportedOperation, owed: Sequence[OwedAsk] = ()
) -> None:
    """Add `operation` to the `unsupported` answers of the planner's current entry, owed by
    the asks `owed`. The plan as a whole owes it once any answer naming it gave no ask."""
    earlier = UNSUPPORTED_SLOT.read(state)
    held = OWED_ASKS_SLOT.read(state)
    by_ask = bool(owed) and (
        operation not in earlier or any(each.operation is operation for each in held)
    )
    asks = [*held, *owed] if by_ask else [e for e in held if e.operation is not operation]
    if tuple(asks) != held:
        OWED_ASKS_SLOT.write(state, list(dict.fromkeys(asks)))
    UNSUPPORTED_SLOT.write(state, earlier | {operation})


def record_optional_decline(
    state: SessionState, operation: UnsupportedOperation, *, terminal: bool = False
) -> None:
    """Permit `operation` optionally, and with `terminal` allow it to close the entry alone."""
    OPTIONAL_DECLINES_SLOT.write(state, OPTIONAL_DECLINES_SLOT.read(state) | {operation})
    if terminal:
        TERMINAL_DECLINES_SLOT.write(state, TERMINAL_DECLINES_SLOT.read(state) | {operation})


def record_reduction_refused_asks(state: SessionState, asks: Iterable[int]) -> None:
    """Add `asks` to those a `period_reduction_unstated` refusal named in the planner's current entry."""
    REDUCTION_REFUSED_ASKS_SLOT.write(state, REDUCTION_REFUSED_ASKS_SLOT.read(state) | set(asks))


class RefusedSpec(StrictModel):
    """A spec_id the executor refused, with the refusal's `code` and the time the planner entry answering it began.

    `code` and `refused_at` are `None` for a spec_id `REFUSAL_DETAILS_STATE_KEY`
    holds nothing for, which `harness.cards.records.search.refusals_in_force` holds in
    force for good.
    """

    spec_id: str
    code: str | None = None
    refused_at: datetime | None = None


def load_refused_specs(state: SessionState) -> tuple[RefusedSpec, ...]:
    """Return every spec_id the executor refused since the session's last first-draft entry, with its code and time where held."""
    details = REFUSAL_DETAILS_SLOT.read(state)
    return tuple(
        RefusedSpec.model_validate(details[spec_id])
        if spec_id in details
        else RefusedSpec(spec_id=spec_id)
        for spec_id in REFUSED_SPECS_SLOT.read(state)
    )


def save_refused_specs(state: SessionState, refused: Iterable[RefusedSpec]) -> None:
    """Hold `refused` as every spec_id the executor refused since the session's last first-draft entry.

    The ids go under `REFUSED_SPECS_STATE_KEY` and each one's code and time
    under `REFUSAL_DETAILS_STATE_KEY`.
    """
    ordered = sorted(refused, key=lambda spec: spec.spec_id)
    REFUSED_SPECS_SLOT.write(state, [spec.spec_id for spec in ordered])
    REFUSAL_DETAILS_SLOT.write(
        state,
        {
            spec.spec_id: spec.model_dump(mode="json")
            for spec in ordered
            if spec.code is not None or spec.refused_at is not None
        },
    )


def record_spec_searched(state: SessionState, spec_id: str, at: datetime | None) -> None:
    """Hold that a Search call made at `at` settled on `spec_id`, unless a later one is held; `None` holds nothing."""
    if at is None:
        return
    held = SPEC_SEARCHED_SLOT.read(state)
    if spec_id in held and held[spec_id] >= at:
        return
    # Every other entry is kept as stored.
    state[SPEC_SEARCHED_STATE_KEY] = {
        **(state.get(SPEC_SEARCHED_STATE_KEY) or {}),
        spec_id: at.isoformat(),
    }


def clear_unsupported(state: SessionState) -> None:
    """Forget the `unsupported` answers, optional declines, refused asks and read gaps, as a new planner entry starts."""
    UNSUPPORTED_SLOT.write(state, ())
    OPTIONAL_DECLINES_SLOT.write(state, ())
    TERMINAL_DECLINES_SLOT.write(state, ())
    REDUCTION_REFUSED_ASKS_SLOT.write(state, ())
    READ_GAPS_SLOT.write(state, {})
    if OWED_ASKS_SLOT.read(state):
        OWED_ASKS_SLOT.write(state, ())
