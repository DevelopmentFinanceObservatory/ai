"""The session-state slots a plan is built through, and the records they store."""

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
from data_mcp.definitions.edits import IdentityUnusable, caller_definition
from data_mcp.definitions.identity import IdentityMismatch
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
    return frozenset(UnsupportedOperation(code) for code in raw or ())


def _codes(operations: Iterable[UnsupportedOperation]) -> list[str]:
    return sorted(operation.value for operation in operations)


PLAN_STATE_KEY = "planner:plan"
PLAN_SLOT: Final[Slot[str | None]] = Slot(PLAN_STATE_KEY)

# Plans proposed in the current entry. Kept beside the plan, since a count on `Plan` would enter
# `plan_revision` and change the hash it counts.
PLAN_ROUNDS_STATE_KEY = "planner:rounds"
PLAN_ROUNDS_SLOT: Final[Slot[int]] = Slot(
    PLAN_ROUNDS_STATE_KEY, load=lambda raw: int(raw) if raw else 0
)

# Every `unsupported` answer of the current entry, each of which the plan has to decline. Cleared
# when an entry starts, so an ask-the-user resume inside one keeps it.
UNSUPPORTED_STATE_KEY = "planner:unsupported"
UNSUPPORTED_SLOT: Final[Slot[frozenset[UnsupportedOperation], Iterable[UnsupportedOperation]]] = (
    Slot(UNSUPPORTED_STATE_KEY, load=_operations, dump=_codes)
)


class OwedAsk(NamedTuple):
    """An ask an `unsupported` answer left owed. `calculation` is `None` where only a decline
    settles it.
    """

    operation: UnsupportedOperation
    ask: str
    calculation: tuple[str, ...] | None


def _owed_asks(raw: Any) -> tuple[OwedAsk, ...]:
    return tuple(
        OwedAsk(UnsupportedOperation(code), ask, None if parts is None else tuple(parts))
        for code, ask, parts in raw or ()
    )


# An operation in `UNSUPPORTED_SLOT` with no ask here is owed by the plan as a whole.
OWED_ASKS_STATE_KEY = "planner:owed_asks"
OWED_ASKS_SLOT: Final[Slot[tuple[OwedAsk, ...], Iterable[OwedAsk] | None]] = Slot(
    OWED_ASKS_STATE_KEY,
    load=_owed_asks,
    dump=lambda owed: [[each.operation.value, each.ask, each.calculation] for each in owed or ()],
)

# Whether the current entry opened with the user's amendment of the plan. An ask-the-user resume
# inside one entry keeps it.
AMENDMENT_ENTRY_STATE_KEY = "planner:amendment_entry"
AMENDMENT_ENTRY_SLOT: Final[Slot[bool]] = Slot(AMENDMENT_ENTRY_STATE_KEY, load=bool)
# The steps with a user's pick that a draft of the current entry left out, so each is named once in
# a problem on an amendment.
PICKS_WARNED_STATE_KEY = "planner:picks_warned"
PICKS_WARNED_SLOT: Final[Slot[Sequence[str] | None, Sequence[str]]] = Slot(PICKS_WARNED_STATE_KEY)
# The steps whose picked share denominator a draft made one total, so each is named once. Also
# cleared on a resume from the user's answer, whose model never read those problems.
PICKS_WARNED_ONE_TOTAL_STATE_KEY = "planner:picks_warned_one_total"
PICKS_WARNED_ONE_TOTAL_SLOT: Final[Slot[Sequence[str] | None, Sequence[str]]] = Slot(
    PICKS_WARNED_ONE_TOTAL_STATE_KEY
)

# The spec ids the turn plans with. A turn's record keeps their blocks, so a later turn can plan
# with them when no program compiled.
PLANNED_SPECS_STATE_KEY = "planner:planned_specs"
PLANNED_SPECS_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(
    PLANNED_SPECS_STATE_KEY, load=tuple_of_list, dump=list
)

# The `DecisionPick` the current entry replans to keep. Admission refuses a plan that does not state
# it. An ask-the-user resume inside one entry keeps it.
DECISION_PICK_STATE_KEY = "planner:decision_pick"
DECISION_PICK_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(DECISION_PICK_STATE_KEY)

# Declines the plan may make but does not owe. They last for the rest of the entry, whatever later
# plans change, and are cleared with `UNSUPPORTED_STATE_KEY`.
OPTIONAL_DECLINES_STATE_KEY = "planner:optional_declines"
OPTIONAL_DECLINES_SLOT: Final[
    Slot[frozenset[UnsupportedOperation], Iterable[UnsupportedOperation]]
] = Slot(OPTIONAL_DECLINES_STATE_KEY, load=_operations, dump=_codes)

# Optional declines that may end the entry when every ask is declined and no requirement is left.
TERMINAL_DECLINES_STATE_KEY = "planner:terminal_declines"
TERMINAL_DECLINES_SLOT: Final[
    Slot[frozenset[UnsupportedOperation], Iterable[UnsupportedOperation]]
] = Slot(TERMINAL_DECLINES_STATE_KEY, load=_operations, dump=_codes)


def _by_ask(raw: Any) -> dict[int, str]:
    return {int(ask): str(text) for ask, text in (raw or {}).items()}


def _by_ask_stored(texts: Mapping[int, str]) -> dict[str, str]:
    return {str(ask): str(text) for ask, text in sorted(texts.items())}


# Why Search gave no series for a read of the entry's last draft, or a share or ratio of it was
# refused, by ask number. Cleared with `UNSUPPORTED_STATE_KEY`.
READ_GAPS_STATE_KEY = "planner:read_gaps"
READ_GAPS_SLOT: Final[Slot[dict[int, str], Mapping[int, str]]] = Slot(
    READ_GAPS_STATE_KEY, load=_by_ask, dump=_by_ask_stored
)

# A decline whose reason nothing states.
UNSTATED_REASON = "unstated"
# The ask is by sector, and the reading has one sector with none below it.
ONE_SECTOR_REASON = "one_sector"
# The ask is by sector, and all amounts of the reading are under one code that has others below it.
UNSPLIT_SECTOR_REASON = "unsplit_sector"
# The reads cannot be had in one unit, as a ratio's two amounts in constant prices.
UNITS_APART_REASON = "units_apart"
# They cannot be had in one unit in current prices either.
NO_SHARED_UNIT_REASON = "no_shared_unit"
# A share or ratio was refused because its two amounts cover different years.
YEARS_APART_REASON = "years_apart"
# Followed by dfo-apis' reason for not serving the unit the user chose.
UNIT_REFUSED_REASON = "unit_refused: "

# Why the plan declines an ask `UnsupportedOperation` has no code for, by ask number. It is beside
# the plan because a release rejects a stored plan with a code or a field it does not know, and
# ignores an unknown state key. Cleared with the plan.
DECLINE_REASONS_STATE_KEY = "planner:decline_reasons"
DECLINE_REASONS_SLOT: Final[Slot[dict[int, str], Mapping[int, str]]] = Slot(
    DECLINE_REASONS_STATE_KEY, load=_by_ask, dump=_by_ask_stored
)

# The unit the edited plan reads each part of money in, by the part's key and spec_ids. An edit
# keeps them. Cleared with the plan.
EDITED_PRICES_STATE_KEY = "planner:edited_prices"
EDITED_PRICES_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    EDITED_PRICES_STATE_KEY, load=view_of_dict
)
# A sentence for the reader on each unit an edit moved figures out of. Cleared with the plan.
PRICES_MOVED_STATE_KEY = "planner:prices_moved"
PRICES_MOVED_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(
    PRICES_MOVED_STATE_KEY, load=tuple_of_list
)

# The asks a `period_reduction_unstated` refusal named, which no optional decline may cover. Cleared
# with `UNSUPPORTED_STATE_KEY`.
REDUCTION_REFUSED_ASKS_STATE_KEY = "planner:reduction_refused_asks"
REDUCTION_REFUSED_ASKS_SLOT: Final[Slot[frozenset[int], Iterable[int]]] = Slot(
    REDUCTION_REFUSED_ASKS_STATE_KEY, load=lambda raw: frozenset(raw or ()), dump=sorted
)

# Every spec_id the executor refused since the last first-draft entry, as bare ids. Admission
# refuses a plan pinning one still in force.
REFUSED_SPECS_STATE_KEY = "planner:refused_spec_ids"
REFUSED_SPECS_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(
    REFUSED_SPECS_STATE_KEY, load=tuple_of_list
)
# Under a separate key so `REFUSED_SPECS_STATE_KEY` keeps the shape older builds read. A spec_id
# with no entry here was refused with no code or time.
REFUSAL_DETAILS_STATE_KEY = "planner:refused_spec_details"
REFUSAL_DETAILS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(
    REFUSAL_DETAILS_STATE_KEY, load=view_of_dict
)
# The time of the latest Search call made that settled on each spec_id. An answer served again keeps
# the time of the call that made it, so it moves nothing.
SPEC_SEARCHED_STATE_KEY = "planner:spec_searched_at"
SPEC_SEARCHED_SLOT: Final[Slot[dict[str, datetime], Mapping[str, datetime]]] = Slot(
    SPEC_SEARCHED_STATE_KEY,
    load=lambda raw: {spec_id: datetime.fromisoformat(at) for spec_id, at in (raw or {}).items()},
    dump=lambda held: {spec_id: at.isoformat() for spec_id, at in held.items()},
)

# A `PinSource` for every spec_id the planner was shown this entry, in the order shown.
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

# Each `WindowedPin` of the recorded plan: a pinned dataset moved to a requirement's period. One
# `WindowedPin` rejects is left out with a log line, and the requirement is then discovered through
# `search`.
WINDOWED_PINS_STATE_KEY = "planner:windowed_pins"
# Each `MintedWindow`, by its key, so a dataset is copied over one window once a session and a
# refused copy is asked once.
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

# Pins compiled to put a calculation's inputs on one basis or provider scope, or a whole over its
# part.
ALIGNED_PINS_STATE_KEY = "planner:aligned_pins"
ALIGNED_PINS_SLOT: Final[Slot[tuple[AlignedPin, ...], Iterable[AlignedPin]]] = Slot(
    ALIGNED_PINS_STATE_KEY,
    load=lambda raw: tuple(AlignedPin.model_validate(pin) for pin in raw or ()),
    dump=lambda pins: [pin.model_dump(mode="json") for pin in pins],
)

# The spec block of each source a referral offers in place of a pin, or a scope read answered, by
# spec_id. Recording a plan drops each block it cannot pin.
FOUND_SOURCES_STATE_KEY = "planner:found_sources"
FOUND_SOURCES_SLOT: Final[Slot[dict[str, dict[str, Any]], Mapping[str, Mapping[str, Any]]]] = Slot(
    FOUND_SOURCES_STATE_KEY, load=lambda raw: dict(raw or {})
)

# Marks a block that states no scope choices though its series may have some: Search served it other
# than as a definite part's spec, so its identity has to be resolved to know.
SCOPE_UNREAD_BLOCK_KEY = "_scope_unread"

# The warning codes on each compiled pin's origin when it was compiled. Kept off `AlignedPin`, so an
# older build still loads the compiles. A compile with no entry predates the slot.
ALIGNED_PIN_WARNINGS_STATE_KEY = "planner:aligned_pin_warnings"
ALIGNED_PIN_WARNINGS_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ALIGNED_PIN_WARNINGS_STATE_KEY, load=tuple_of_list
)

# An `AlignedInput` for every requirement admission pinned to a compiled pin in place of the one it
# states. One `AlignedInput` rejects is left out with a log line, and its requirement then reads as
# pinned to the compile.
ALIGNMENTS_STATE_KEY = "planner:alignments"
ALIGNMENTS_SLOT: Final[Slot[dict[str, AlignedInput], Iterable[AlignedInput]]] = Slot(
    ALIGNMENTS_STATE_KEY,
    load=lambda raw: {
        entry.requirement_id: entry
        for entry in valid_entries(raw, AlignedInput, logger=logger, state_key=ALIGNMENTS_STATE_KEY)
    },
    dump=lambda entries: [entry.model_dump(mode="json") for entry in entries],
)

# Whether admission judged each pin to answer a narrower question than the one asked, so the
# translator does not judge it again. It does for an entry left out because `PinVerdict` rejects it.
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

# The first year and rows of each pinned dataset over every year, or null when Search stated no
# first year. One read answers every requirement and later proposal of the turn.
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
    return None if history is None else history._asdict()


# The outputs the user asked for, numbered by position. A plan has to account for each exactly once.
# Unset, a plan has no asks.
ASKS_STATE_KEY = "orchestrator:asks"
ASKS_SLOT: Final[Slot[tuple[str, ...], Sequence[str]]] = Slot(ASKS_STATE_KEY, load=tuple_of)

# A list of `AskBreakdown`, one per ask that names a party to break down by.
ASK_BREAKDOWNS_STATE_KEY = "orchestrator:ask_breakdowns"
ASK_BREAKDOWNS_SLOT: Final[Slot[tuple[AskBreakdown, ...], Sequence[Mapping[str, Any]] | None]] = (
    Slot(
        ASK_BREAKDOWNS_STATE_KEY,
        load=lambda raw: tuple(AskBreakdown.model_validate(breakdown) for breakdown in raw or ()),
    )
)

# The numbers of the asks for one figure, or one ranking, over several years taken together.
ASKS_ACROSS_YEARS_STATE_KEY = "orchestrator:asks_across_years"
ASKS_ACROSS_YEARS_SLOT: Final[Slot[tuple[int, ...], Sequence[int] | None]] = Slot(
    ASKS_ACROSS_YEARS_STATE_KEY, load=tuple_of
)

# The most plans one entry may propose. Each opens a fresh discovery budget, so without a cap a
# refer-and-repropose loop is unbounded in spend. `Plan.version` counts across entries, so it can
# exceed this.
MAX_PLAN_ROUNDS = 4


LATEST_WINDOW: Final[Mapping[str, object]] = {"kind": "latest"}


def period_window(
    period: Period, *, end_open: bool = False, include: Iterable[str] = ()
) -> dict[str, object]:
    """`period` as an identity's `requested_window`.

    With `end_open` it states no end year, so apis ends it at the current year at every mint.
    `include` names the held-back classes to opt into. An open window never has any, since apis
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

    `first_year` is the start of a read of the dataset's whole history, `None` for one from the
    period's start.
    """
    if requirement.period_latest:
        return window == LATEST_WINDOW
    if not requirement.period_end_open:
        return window == period_window(requirement.period, include=include)
    start = requirement.period.start if first_year is None else first_year
    return window == open_window(start)


class FullHistory(NamedTuple):
    first_year: int
    rows: int | None


def _whole_year(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | str):
        return None
    try:
        return int(value)
    except ValueError:
        return None


def full_history(block: Mapping[str, Any]) -> FullHistory | None:
    """What `block` states about every year its dataset has, `None` when no definition is on record."""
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
    """The first year and rows `part` states, `None` unless its definition has no window.

    Only such a part covers every year the dataset has.
    """
    window = identity_window(definition) if definition is not None else None
    if window is None or window.get("kind") != "all":
        return None
    return coverage_history(part)


def coverage_history(part: Mapping[str, Any]) -> FullHistory | None:
    """The first year and rows of `part`, which has to describe a dataset over every year it has."""
    years = served_years(part)
    if years is None:
        return None
    rows = (part.get("coverage") or {}).get("rows")
    return FullHistory(first_year=years[0], rows=rows if whole(rows) else None)


class RecordedDefinition(Protocol):
    """A dataset's definition as a search in the conversation recorded it."""

    @property
    def identity(self) -> Mapping[str, Any]: ...

    @property
    def groups(self) -> tuple[ResolvedGroup, ...]: ...


class WindowedPin(StrictModel):
    """A pinned dataset whose identity is on record, copied over a requirement's window.

    The copy is the dataset dfo-apis' route 5 stores for the edit setting the window of
    `windowed_from` (`dataset_window`): `spec_id` is its id, `identity` the definition
    dfo-apis stores for it, and `block` the spec block of the route 4 answer describing
    it (`harness.plan.search.answer.entry_block`), from which discovery reads its
    source with no further call. The window is the requirement's period, or a range
    with no end year for a requirement stating `period_end_open`.

    A copy a conversation stored before route 5 copied windows was built in the
    harness from its origin's identity (`data_mcp.definitions.edits.windowed_identity`):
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
    key = f"{origin} {json.dumps(dict(window), sort_keys=True)}"
    if party_totals is not None:
        key += f" party_totals={party_totals}"
    return f"{key} open_roles={','.join(open_roles)}" if open_roles else key


def dataset_window(window: Mapping[str, Any]) -> dict[str, Any]:
    """`window`, in the engine form, as a `/v2` definition states it.

    Route 5's `set` replaces the definition's window whole.
    """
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
    """The inverse of `dataset_window`, `None` for a window that does not state its kind."""
    if not isinstance(window, Mapping) or not isinstance(window.get("kind"), str):
        return None
    return definition_window(window)


def definition_unit_request(definition: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The unit `definition` binds by request, `None` when it binds it by ref or not at all."""
    unit = (engine_view(definition or {}).get("facets") or {}).get("unit")
    request = unit.get("request") if isinstance(unit, Mapping) else None
    return request if isinstance(request, Mapping) else None


def save_full_history(state: SessionState, spec_id: str, history: FullHistory | None) -> None:
    stored = dict(state.get(FULL_HISTORIES_STATE_KEY) or {})
    stored[spec_id] = _stored_history(history)
    state[FULL_HISTORIES_STATE_KEY] = stored


def windowed_origins(state: SessionState) -> dict[str, str]:
    """Each windowed copy's spec_id and the origin it was copied from."""
    return {pin.spec_id: pin.windowed_from for pin in WINDOWED_PINS_SLOT.read(state).values()}


# A lookup over the earlier turns' ledger as it stood when the lookup was made.
type EarlierBlocks = Callable[[str], Mapping[str, Any] | None]

# A turn's session state has no earlier turn's block, so a pin or a fetch of one reads it here. Each
# call builds the index over the turns closed by then.
current_earlier_blocks: ContextVar[Callable[[], EarlierBlocks] | None] = ContextVar(
    "earlier_blocks", default=None
)


def earlier_blocks() -> EarlierBlocks:
    """The current conversation's lookup of an earlier turn's spec block, by spec_id.

    The ledger is indexed once per lookup, so a caller resolving many ids takes one lookup.
    """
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
    return None


def earlier_block(spec_id: str) -> Mapping[str, Any] | None:
    """The spec block an earlier turn stored for `spec_id`, `None` outside a conversation."""
    return earlier_blocks()(spec_id)


# Every identity it returns hashes to its spec_id.
current_recorded_identity: ContextVar[Callable[[str], RecordedDefinition | None] | None] = (
    ContextVar("recorded_identity", default=None)
)


def recorded_identity(spec_id: str) -> RecordedDefinition | None:
    """The definition a search in the current conversation recorded, `None` outside a conversation."""
    lookup = current_recorded_identity.get()
    return lookup(spec_id) if lookup is not None else None


class _ShownDefinition(NamedTuple):
    identity: Mapping[str, Any]
    groups: tuple[ResolvedGroup, ...] = ()
    resolved_sources: tuple[ResolvedSourceMention, ...] = ()


class DefinitionOnRecord(NamedTuple):
    """A dataset's definition on record, or the `reason` a pin source's cannot be put there.

    Both are `None` when none is on record and none is refused.
    """

    definition: RecordedDefinition | None = None
    reason: str | None = None


def answer_definition(
    spec_id: str, part: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> DefinitionOnRecord:
    """The definition a pin source with `part` puts on record, with the sources the part was asked
    for.

    `reason` is set when data-mcp would refuse the definition.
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
    """The definition on record for `pin`, and why none is when its source's cannot be used.

    A search's record comes first, then `definition_lookup`, then the definition dfo-apis stores for
    the `/v2` part in `shown`. A switched scope or a compiled input is in no search record, so only
    the last finds it.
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
    return identity_or_refusal(pin, shown=shown, definition_lookup=definition_lookup).definition


# What is left of the request's wall-clock bound. Unset outside a planner run, where a call takes
# its capability row's timeout.
current_discovery_time_left: ContextVar[Callable[[], float] | None] = ContextVar(
    "discovery_time_left", default=None
)


def discovery_time_left() -> float | None:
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
        """The spec block a pin of this source reuses.

        `earlier` is a lookup taken once for every source resolved, else the ledger is indexed
        again.
        """
        if not self.earlier_turn:
            return self.block
        return (earlier or earlier_block)(spec_id)


def warning_codes(warnings: object) -> tuple[str, ...]:
    """The `warning_code` of each warning in `warnings`, a list as search returns it."""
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
        return self.origin, self.option_ids, self.whole_axis

    @property
    def block(self) -> Mapping[str, Any] | None:
        block = self.digest.get("spec_block")
        return block if isinstance(block, Mapping) else None

    @property
    def current(self) -> bool:
        """Whether this release reads the pin: a whole compiled through the resolve route has no
        `whole`.
        """
        return self.whole_axis is None or self.whole is not None


def aligned_pins(state: SessionState) -> tuple[AlignedPin, ...]:
    """The compiled pins this release reads, oldest first.

    An earlier release's whole is left out, so admission asks route 5 for it again. Logged at debug
    level, since every reader of a turn reads the pins again.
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
    """Drop each whole tied to the release it was minted under, as a new planner entry starts.

    The whole of a part over the latest year can take a fixed year that the part's next release
    moves past.
    """
    pins = ALIGNED_PINS_SLOT.read(state)
    kept = tuple(pin for pin in pins if pin.release is None)
    if len(kept) != len(pins):
        ALIGNED_PINS_SLOT.write(state, kept)


def stale_whole_pins(state: SessionState) -> frozenset[str]:
    """The spec_ids of the whole pins `aligned_pins` leaves out."""
    return frozenset(pin.spec_id for pin in ALIGNED_PINS_SLOT.read(state) if not pin.current)


def states_scope_choices(block: Mapping[str, Any]) -> bool:
    """Whether `block` says how its series is counted on each scope axis, which only a `/v2` part
    does.
    """
    part = answered_part(block)
    return part is not None and part.get("status") is not None


def scope_unread(block: Mapping[str, Any]) -> dict[str, Any]:
    """`block`, served other than as a definite part's spec, marked where it states no scope
    choices.

    A candidate or a nearest series states none whatever choices its series has, so admission reads
    them first.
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
        return self.origin, self.option_ids, self.whole_axis


def aligned_input(requirement: DatasetRequirement, pin: AlignedPin) -> AlignedInput:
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
    """The stated pins of the inputs alignment moved onto each compile, by the compile's spec_id."""
    stated: dict[str, set[str]] = {}
    for entry in ALIGNMENTS_SLOT.read(state).values():
        if entry.stated_pin is not None:
            stated.setdefault(entry.spec_id, set()).add(entry.stated_pin)
    return stated


def compiled_pin(state: SessionState, entry: AlignedInput) -> AlignedPin | None:
    return next((pin for pin in aligned_pins(state) if pin.key == entry.key), None)


def dataset_of(identity: Mapping[str, Any]) -> dict[str, Any]:
    """What a dataset and every copy of it over another window share."""
    return without_window(identity)


def series_key(identity: Mapping[str, Any] | None, *, dataset: str) -> str:
    """One comparable key for a series: its definition without years, or `dataset` with none on
    record.

    An id hashes the whole definition, so searches over different years give one series two ids.
    """
    if identity is None:
        return dataset
    return rfc8785.dumps(dataset_of(identity)).decode()


def clear_plan(state: MutableMapping[str, Any]) -> None:
    """Clear the plan and the alignments, decline reasons and edited prices that belong to it."""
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
    """Add `operation` to the entry's `unsupported` answers, owed by the asks `owed`.

    The plan as a whole owes it once any answer naming it gave no ask.
    """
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
    details = REFUSAL_DETAILS_SLOT.read(state)
    return tuple(
        RefusedSpec.model_validate(details[spec_id])
        if spec_id in details
        else RefusedSpec(spec_id=spec_id)
        for spec_id in REFUSED_SPECS_SLOT.read(state)
    )


def save_refused_specs(state: SessionState, refused: Iterable[RefusedSpec]) -> None:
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
    """Record a Search call made at `at`, unless a later one is recorded or `at` is `None`."""
    if at is None:
        return
    held = SPEC_SEARCHED_SLOT.read(state)
    if spec_id in held and held[spec_id] >= at:
        return
    state[SPEC_SEARCHED_STATE_KEY] = {
        **(state.get(SPEC_SEARCHED_STATE_KEY) or {}),
        spec_id: at.isoformat(),
    }


def clear_unsupported(state: SessionState) -> None:
    UNSUPPORTED_SLOT.write(state, ())
    OPTIONAL_DECLINES_SLOT.write(state, ())
    TERMINAL_DECLINES_SLOT.write(state, ())
    REDUCTION_REFUSED_ASKS_SLOT.write(state, ())
    READ_GAPS_SLOT.write(state, {})
    if OWED_ASKS_SLOT.read(state):
        OWED_ASKS_SLOT.write(state, ())
