"""The one gate every read of a part's data goes through: `serve_part`.

A part's prices are decided once per conversation, by part identity
(`harness.cards.units.price_decisions.part_identity`), in the decision record
(`harness.turn.slots.keys.ORCHESTRATOR_PRICE_DECISIONS_KEY`). `serve_part` reads
that decision before anything else and says how `get_data` reads the part:
as asked, or through the series that serves it in the decided unit
(`harness.cards.units.series.resolve_series`). With no decision and the prices the
harness's to choose, the read decides (`default` or `default_refused`).
`fetch` (`harness.tools.fetch`) and a card's change of years or places
(`harness.studio.edit`) call it; nothing else calls `get_data` for a part.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
from collections.abc import Awaitable, Callable, Container, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, NamedTuple, cast

from common.apis.identity_view import identity_window, is_version_2
from common.mcp.refusal import RetryMode
from pydantic import ValidationError

from harness.cards.units.offer import (
    ref_unit,
    served_unit,
    unit_offer,
    unit_phrase,
    unit_words,
)
from harness.cards.units.price_decisions import Part, decided
from harness.cards.units.prices import NoPriceDefault, PriceDefault, price_default
from harness.cards.units.series import (
    PART_FAULTS,
    RESOLVE_AGAIN,
    SERIES_REFUSALS,
    Refused,
    Served,
    default_entry,
    edited_part,
    read_unit_edit,
    ref_facets,
    refused_entry,
    resolve_series,
    searched_entry,
    series_args,
    series_scope,
)
from harness.pipeline.compilation.unit_pairs import quotient_sides, unit_groups
from harness.pipeline.contracts import HarnessCode, settled_window
from harness.pipeline.prices import source_unit
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import (
    PartNotResolvedError,
    engine_refusal,
    resolved_spec,
    unserved_cause,
)
from harness.pipeline.window_copy import EDIT_ARG
from harness.plan.model.decisions import Decision
from harness.plan.model.plan import Plan, pins_moved
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.alternatives import answered_part, settled_alternatives
from harness.plan.search.answer import block_source
from harness.plan.search.dataset_definition import (
    NO_HELD_CURRENCIES,
    HeldCurrencies,
    read_dataset_definition,
)
from harness.plan.search.part_reads import prices_bound, unit_label
from harness.plan.state.plan_slots import (
    WINDOWED_PINS_SLOT,
    WindowedPin,
    dataset_window,
    definition_unit_request,
    requested_window,
    scope_unread,
    windowed_origins,
)
from harness.plan.state.slot import SessionState, Slot, view_of
from harness.plan.state.source_saves import save_read_sources
from harness.plan.state.standing import with_blocks
from harness.plan.terms.licence import closed_range
from harness.plan.terms.operations import RetrieveOperation, Translation
from harness.plan.terms.workflow import SelectedSource
from harness.turn.budget import current_turn_budget
from harness.turn.slots.keys import ORCHESTRATOR_SPECS_SLOT
from harness.turn.slots.units import (
    decide_price,
    held_currency_offers,
    keep_price_decision,
    own_block,
    price_decision,
    prices_before_decisions,
    read_price_decision,
    record_unit_default,
    resolve_part,
    unit_defaults,
)
from harness.wire.units import UnitChoice, UnitPrices

logger = logging.getLogger(__name__)

# The series each part is served through this turn: part spec_id -> the JSON
# of the unit and facets it was resolved with (`_link_key`) ->
# `{"spec_id", "link"}`, or `None` for one `get_data` refused as not held or
# stale (`_held_series`).
PRICE_SERIES_KEY = "orchestrator:price_series"
PRICE_SERIES_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(PRICE_SERIES_KEY, load=view_of)

# `get_data` for a part: its arguments and the seconds it may take (`None`
# for no bound); raises as the caller's executor does.
GetData = Callable[[dict[str, Any], float | None], Awaitable[dict[str, Any]]]
# The result of a read this turn that retrieved what `get_data` with these
# arguments would, the block the same-data key reads beside them (`None` for
# a series, named by its spec_id alone); `None` for none.
AnsweredEarlier = Callable[[dict[str, Any], Mapping[str, Any] | None], Any]
# The block of a spec_id the conversation holds, `None` when it holds none.
BlockOf = Callable[[str], Mapping[str, Any] | None]

# Why a part whose first read named its unit in the scope is served in it.
_NAMED_UNIT = "The fetch named its unit, so every fetch of it this turn is served as searched."


@dataclass(frozen=True)
class Gated:
    """How the gate read a part: `args`, the `get_data` arguments sent;
    `key_block`, the block the same-data key reads beside them, `None` for a
    series; `entry`, the result's `unit_served` member or nothing;
    `served`, the series that served the part, `None` for the part as
    asked; and one of `data`, `get_data`'s answer, `replayed`, the result
    of the read this turn that retrieved the same data
    (`AnsweredEarlier`), `refusal`, the part's own refusal with no call
    made, or `error`, what the call raised."""

    args: dict[str, Any]
    key_block: Mapping[str, Any] | None
    entry: dict[str, Any] = field(default_factory=dict)
    served: Served | None = None
    data: dict[str, Any] | None = None
    replayed: Any = None
    refusal: dict[str, Any] | None = None
    error: BaseException | None = None


@dataclass(frozen=True)
class _SeriesFailed:
    """A series that served no data: why; `get_data`'s refusal code, `None`
    for a resolve Search refused or a call that raised; whether the same
    call may succeed again shortly (`retryable`); whether `get_data` was
    called (`fetched`); and for a `get_data` refusal, the refusal itself
    (`refused`), the arguments sent and the series refused."""

    reason: str
    code: str | None = None
    retryable: bool = False
    fetched: bool = True
    refused: dict[str, Any] | None = None
    sent: dict[str, Any] | None = None
    served: Served | None = None


@dataclass(frozen=True)
class _SeriesServed:
    """`get_data`'s answer from a series, or the earlier read it replays."""

    args: dict[str, Any]
    served: Served
    data: dict[str, Any] | None = None
    replayed: Any = None


@dataclass(frozen=True)
class PartRead:
    """What a reader knows of one read of a part: `spec_id`, the part read
    (a fetch's or a card's part, a plan read's pin origin or source); the
    caller's `block` of it, when it holds one; a plan read's settled
    `source`; and `scope`, the read's `get_data` scope, its window and any
    unit it names."""

    spec_id: str
    block: Mapping[str, Any] | None = None
    source: SelectedSource | None = None
    scope: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Unread:
    """A part with no block, and no identity from a plan read's source: never
    decided, read as asked. A part with a block but no identity is judged by
    its block and decided under its spec_id, as `serve_part` always has."""


@dataclass(frozen=True)
class AsSearched:
    """A first read that decides the part `default_refused`, in `unit`, for
    `reason`: a scope naming the unit, or one period of a part that would
    default."""

    unit: UnitChoice | None
    reason: str


@dataclass(frozen=True)
class Open:
    """A first read whose prices are the harness's to choose; `wanted` is the
    default a fetch takes (`price_wanted`)."""

    wanted: PriceDefault


@dataclass(frozen=True)
class Fixed:
    """A part whose prices no read of it chooses, held in `unit`, its
    searched unit: no price bases listed, a unitless measure, no constant
    unit served, or no surface to read Search on. It records nothing."""

    unit: UnitChoice | None


@dataclass(frozen=True)
class SourceOnly:
    """A plan read of a part known only by its `source`, no block of it on
    record: held in `unit`, the unit the source is served in, and recorded
    `default_refused` by a plan, since no read of it can choose its prices."""

    unit: UnitChoice | None


type Verdict = Unread | AsSearched | Open | Fixed | SourceOnly


@dataclass(frozen=True)
class PartUnit:
    """What the conversation reads a part in: the resolved `part` (key and
    block, `harness.turn.slots.units.resolve_part`), the `decision` held on it
    and the key it is `held_under` (`harness.turn.slots.units.read_price_decision`),
    and the `verdict` its first read takes when it is
    undecided (`first_read`). `wanted` is the default the read would take
    with any unit its scope names left out."""

    part: Part
    decision: dict[str, Any] | None
    held_under: str | None
    verdict: Verdict
    wanted: PriceDefault | NoPriceDefault | None


def first_read(
    part: Part,
    read: PartRead,
    surface: ToolSurface | None,
    *,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> tuple[Verdict, PriceDefault | NoPriceDefault | None]:
    """The verdict of a first read of `part` as `read` (`Verdict`), defined
    once for every reader, and the default the read would take with any
    unit its scope names left out (`price_wanted`, over `currencies`, the held map).
    Prices are open where a read would default, or covers one period of data that
    would (`_open`)."""
    if part.block is None:
        if read.source is None or not part.key.startswith("part_"):
            return Unread(), None
        return SourceOnly(source_served_unit(read.source)), None
    block = part.block
    wanted = price_wanted(
        block=block, scope=_without_unit(read.scope), surface=surface, currencies=currencies
    )
    if not _open(wanted):
        return Fixed(served_unit(block)), wanted
    if _names_unit(read.scope):
        return AsSearched(_scope_unit(read.scope) or served_unit(block), _NAMED_UNIT), wanted
    if isinstance(wanted, PriceDefault):
        return Open(wanted), wanted
    reason = single_period_reason(block, currencies=currencies)
    return AsSearched(served_unit(block), reason), wanted


def part_unit(state: SessionState, read: PartRead, surface: ToolSurface | None) -> PartUnit:
    """The unit the conversation reads the part of `read` in, for every
    reader of it: the part resolved once (`resolve_part`), its decision read
    by the one read rule over its key, its spec_id and a plan read's source
    spec_id (`read_price_decision`), and its first-read verdict
    (`first_read`)."""
    part = resolve_part(state, read.spec_id, block=read.block, source=read.source)
    keys = [part.key, part.spec_id, *((read.source.spec_id,) if read.source else ())]
    held = read_price_decision(state, keys)
    verdict, wanted = first_read(part, read, surface, currencies=held_currency_offers(state))
    decision, held_under = held if held is not None else (None, None)
    return PartUnit(part, decision, held_under, verdict, wanted)


def may_record(state: SessionState, *, decides: bool) -> bool:
    """Whether a reader may record a first read's decision: one that decides
    (a card change does not), in a conversation whose parts take a default
    (`prices_before_decisions`)."""
    return decides and not prices_before_decisions(state)


def source_served_unit(source: SelectedSource) -> UnitChoice | None:
    """The unit `source` is served in (`harness.pipeline.prices.source_unit`);
    `None` when it states none the harness reads."""
    reading = source_unit(source)
    try:
        return UnitChoice.model_validate(
            {"currency": reading.currency, "prices": reading.prices, "base_year": reading.base_year}
        )
    except ValidationError:
        return None


def turn_time_left() -> float | None:
    """The seconds left before the request's wall-clock bound
    (`harness.turn.budget.TurnBudget.wall_left`), `None` with no budget."""
    budget = current_turn_budget.get()
    return budget.wall_left() if budget is not None else None


def gate_scope(args: Mapping[str, Any]) -> dict[str, Any] | None:
    """What the gate reads of the years and unit `args`, a part's `get_data` arguments,
    ask for, as a `get_data` scope: the card's `scope`, else, for a fetch's edit of the
    dataset (`EDIT_ARG`), the window it sets (`requested_window`) and each facet it
    binds to one node, which a series in another unit binds beside its unit
    (`harness.cards.units.series.series_args`). `None` when neither states one."""
    if (scope := args.get("scope")) is not None:
        return dict(scope)
    edit_set = (args.get(EDIT_ARG) or {}).get("set") or {}
    read: dict[str, Any] = {}
    if (window := requested_window(edit_set.get("window"))) is not None:
        read["window"] = window
    facets = edit_set.get("facets") or {}
    if bound := {axis: {"ref": node} for axis, node in facets.items() if isinstance(node, str)}:
        read["facets"] = bound
    return read or None


def _without_unit(scope: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`scope` less its unit facet."""
    if scope is None:
        return None
    facets = {axis: facet for axis, facet in (scope.get("facets") or {}).items() if axis != "unit"}
    kept = {member: value for member, value in scope.items() if member != "facets"}
    return {**kept, **({"facets": facets} if facets else {})}


def _names_unit(scope: Mapping[str, Any] | None) -> bool:
    """Whether `scope`'s facets name the unit."""
    return "unit" in ((scope or {}).get("facets") or {})


def _scope_unit(scope: Mapping[str, Any] | None) -> UnitChoice | None:
    """The unit `scope`'s unit facet names, `None` when it names none the
    harness reads (`harness.cards.units.offer.ref_unit`)."""
    facet = ((scope or {}).get("facets") or {}).get("unit")
    return ref_unit(facet.get("ref") if isinstance(facet, Mapping) else facet)


def price_wanted(
    *,
    block: Mapping[str, Any] | None,
    scope: Mapping[str, Any] | None,
    surface: ToolSurface | None,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> PriceDefault | NoPriceDefault | None:
    """The default a read of the part whose block is `block`, over `scope`,
    its `get_data` scope less any unit it names, would take on its own
    (`harness.cards.units.prices.price_default`): over the years the scope's window
    names where it is a range with both ends (`closed_range`), `"source": "requested"`,
    else the years the part is served across (`settled_window`); `None` with no
    `surface` to read Search on, or no block."""
    if surface is None or not block:
        return None
    asked = (scope or {}).get("window")
    years = closed_range(asked) if isinstance(asked, Mapping) else None
    window = (
        {"start": years[0], "end": years[1], "source": "requested"}
        if years is not None
        else settled_window(block)
    )
    return price_default([block], window=window, currencies=currencies)


def _open(wanted: PriceDefault | NoPriceDefault | None) -> bool:
    """Whether the prices of a read wanting `wanted` are the harness's to
    choose: it would default, or covers one period of data that would."""
    return isinstance(wanted, PriceDefault) or (
        isinstance(wanted, NoPriceDefault) and wanted.reason == "single_period"
    )


def _unit(decision: Mapping[str, Any]) -> UnitChoice | None:
    """The unit `decision` names, `None` when it names none the harness reads."""
    try:
        return UnitChoice.model_validate(decision["unit"]) if decision.get("unit") else None
    except ValidationError:
        return None


def single_period_reason(
    block: Mapping[str, Any], *, currencies: HeldCurrencies = NO_HELD_CURRENCIES
) -> str:
    """Why a part whose first read this turn covered one period is served
    as searched over several, its unit named as its offer names it (`currencies` the
    held map)."""
    served = served_unit(block)
    offer = unit_offer([block], currencies=currencies)
    words = unit_words(served, offer) if served is not None else "its own unit"
    return (
        f"An earlier fetch of this data this turn covered one period in "
        f"{words[:1].lower()}{words[1:]}, so every fetch of it this turn is served in them."
    )


def unit_refusal(
    spec_id: str,
    block: Mapping[str, Any] | None,
    unit: UnitChoice | None,
    reason: str,
    *,
    retryable: bool,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> dict[str, Any]:
    """The refusal of a read of `spec_id`, decided in `unit` (`None` for a
    unit the harness cannot read), that could not be served in it, for
    `reason`: the part is served in that unit or not at all. `currencies`, the held
    map, names the unit's currency as its offer does."""
    words = (
        unit_phrase(unit, unit_offer([block], currencies=currencies) if block else None)
        if unit is not None
        else "the unit decided for it"
    )
    retry = RetryMode.RETRY_AFTER_DELAY if retryable else RetryMode.DO_NOT_RETRY
    return {
        "spec_id": spec_id,
        "refusal": f"This data is served in {words} in this conversation, and it could not be "
        f"fetched in them over this scope: {reason.rstrip('.')}. Fetch it over the scope "
        "an earlier fetch used, or answer without it.",
        "code": HarnessCode.UNIT_NOT_SERVED.value,
        "retry_mode": retry.value,
    }


def _wanted_link(part: str, scope: Mapping[str, Any] | None, unit: UnitChoice) -> dict[str, Any]:
    """The link of a series serving `part` in `unit` over `scope`'s facets
    (`harness.cards.units.series.Served.link`)."""
    return {
        "part": part,
        "unit": unit.model_dump(mode="json", exclude_none=True),
        "facets": ref_facets((scope or {}).get("facets")),
    }


def _link_key(link: Mapping[str, Any]) -> str:
    """The JSON of what a series is resolved with, from its `link`: the
    unit and the scope's facets. A part's series this turn are
    held under it (`PRICE_SERIES_KEY`), so a decision on another unit never
    finds the series held for the first."""
    return json.dumps({key: link.get(key) for key in ("unit", "facets")}, sort_keys=True)


# What discovery adds to a source beyond its block: the entities and groups
# its places were asked for as, the entity refs and bound refs it resolved,
# and the code paths it climbed. A source moved to the series serving its part
# in another unit keeps these, and takes everything else from the series' block.
_DISCOVERED_FIELDS = (
    "searched_as",
    "entities",
    "groups",
    "entity_refs",
    "bound_refs",
    "code_paths",
    "leaf_codes",
)


async def moved_source(source: SelectedSource, series_block: Mapping[str, Any]) -> SelectedSource:
    """`source` moved to the series whose block is `series_block`: the series' own
    source (`harness.plan.search.answer.block_source`), with only what discovery added
    to `source` (`_DISCOVERED_FIELDS`) kept. A block keeping a `/v2` part reads the
    definition dfo-apis stores for its dataset as the series' identity
    (`read_dataset_definition`), as discovery reads a `/v2` source; a resolve block
    carries its own.

    Raises:
        ValueError: If `series_block` is not readable as a source.
    """
    spec_id = series_block.get("spec_id")
    definition = (
        await read_dataset_definition(spec_id)
        if isinstance(spec_id, str) and answered_part(series_block) is not None
        else None
    )
    series = block_source(series_block, definition=definition)
    return series.model_copy(update={name: getattr(source, name) for name in _DISCOVERED_FIELDS})


@dataclass(frozen=True)
class _PlanRead:
    """A plan's retrieval of a part: the dataset `requirement`, the `source`
    discovery selected for it, `unit`, what the conversation reads its part
    in (`part_unit` of its origin, `_origin`), and `stated`, the unit its
    requirement states, which it keeps."""

    requirement: DatasetRequirement
    source: SelectedSource
    unit: PartUnit
    stated: UnitChoice | None

    @property
    def part(self) -> Part:
        return self.unit.part

    @property
    def block(self) -> Mapping[str, Any] | None:
        """The block of the part's origin: the block its searched unit and its
        wording are read from."""
        return self.unit.part.block


# How a key's verdict over its unstated reads is taken: the most restrictive.
_RESTRICTIVE = (AsSearched, SourceOnly, Fixed, Unread, Open)


@dataclass
class _KeyUnit:
    """The one unit every unstated read of a part is read in, solved for its
    key: `reads`, the plan's reads of it; `decision`, the decision held on
    it, read once over `keys` (`harness.turn.slots.units.read_price_decision`);
    `verdict`, the first-read verdict over its unstated reads, the most
    restrictive (`_RESTRICTIVE`); `searched`, its searched unit (`_searched`).
    `unit` is the unit solved, `beside` the requirement it was taken from;
    `fixed` whether it was settled before pairing; `decided` whether its
    unit is one the conversation chose, a held `user` or `default` decision
    or its one stated unit; `pairs` the units operations pair a free key
    with, each beside the requirement it came from (`None` for a seed);
    `record` the decision the plan records on it, if any; `divided` whether its
    unit is the one a division of two amounts reads both in (`_divided`); `alike` whether
    a division left it in the unit the conversation holds both amounts in."""

    reads: list[_PlanRead]
    keys: tuple[str, ...]
    decision: dict[str, Any] | None
    verdict: Verdict
    searched: UnitChoice | None
    unit: UnitChoice | None = None
    beside: str | None = None
    fixed: bool = False
    pairs: dict[str, tuple[UnitChoice, str | None]] = field(default_factory=dict)
    record: dict[str, Any] | None = None
    decided: bool = False
    divided: bool = False
    alike: bool = False

    @property
    def unstated(self) -> list[_PlanRead]:
        return [read for read in self.reads if read.stated is None]

    @property
    def free(self) -> bool:
        return not self.fixed and isinstance(self.verdict, Open)


@dataclass(frozen=True)
class UnitNotServed:
    """A plan's retrieval of `requirement_id` that cannot be read in one unit
    with the rest of its part's reads, for `reason`, a sentence for the
    planner; `partners`, the requirements an operation reads it beside whose
    units it was paired with; `retryable` when Search or data-mcp could not
    be reached, and `not_issued` when the planner entry had no time left to
    call it."""

    requirement_id: str
    reason: str
    partners: tuple[str, ...] = ()
    retryable: bool = False
    not_issued: bool = False


@dataclass(frozen=True)
class PricedPlan:
    """`plan`, `translation` and `discovered` with each retrieval reading its
    part in its part's one unit (`price_plan_reads`), and what to keep once
    the plan compiles (`keep`): the `decisions` its reads make, by part key,
    the `copies` that move a pin to its series, and the `series` that serve
    the moved reads. A series that is a dataset on record is pinned as
    itself, with no copy, and its block is held as a found source (`found`),
    so a later round's translation reads the pin as one on record. `assumed`
    holds, by part key, the keys each decision was read over and the
    decision pricing read (`moved`)."""

    plan: Plan
    translation: Translation
    discovered: dict[str, SelectedSource]
    decisions: Mapping[str, dict[str, Any]] = field(default_factory=dict)
    copies: tuple[WindowedPin, ...] = ()
    series: tuple[Served, ...] = ()
    found: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    assumed: Mapping[str, tuple[tuple[str, ...], dict[str, Any] | None]] = field(
        default_factory=dict
    )
    reads: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def moved(self, state: SessionState) -> list[str]:
        """The requirements reading a part whose decision is no longer the
        one pricing read: a fetch may decide a part between pricing and the
        plan's record."""
        return [
            requirement_id
            for key, (keys, decision) in self.assumed.items()
            if (held[0] if (held := read_price_decision(state, keys)) else None) != decision
            for requirement_id in self.reads.get(key, ())
        ]

    def keep(self, state: SessionState, plan: Plan) -> None:
        """Write the decisions, each held under its part's key where it was
        read under one of the part's spec_ids, and keep each series as a
        fetch that served it does (`_keep_series`). With copies, the
        windowed copies held become the ones `plan`, the plan recorded, pins
        through its requirements or its decisions, as admission keeps them,
        a copy this pricing made replacing the one its requirement pinned
        before."""
        for key, (keys, decision) in self.assumed.items():
            held = read_price_decision(state, keys) if decision is not None else None
            if held is not None and held[1] != key:
                keep_price_decision(state, key, held[0])
        for key, decision in self.decisions.items():
            decide_price(state, key, decision)
        if self.copies:
            pinned = {
                requirement.source_spec_id
                for requirement in plan.evidence_requirements
                if isinstance(requirement, DatasetRequirement)
            } | {
                decision.fixes.source_spec_id
                for decision in plan.decisions
                if decision.fixes is not None
            }
            held_copies = {
                **WINDOWED_PINS_SLOT.read(state),
                **{copy.spec_id: copy for copy in self.copies},
            }
            WINDOWED_PINS_SLOT.write(
                state, [copy for spec_id, copy in held_copies.items() if spec_id in pinned]
            )
        if self.found:
            save_read_sources(state, self.found)
        for served in self.series:
            _keep_series(state, served, lambda spec_id: own_block(state, spec_id))


# Why a plan read of a part known only by the source Search stated, with no
# block of it on record, is served as searched for the turn.
_SOURCE_ONLY = (
    "A plan read this data as Search found it, with no record of its prices, so every "
    "fetch of it this turn is served as searched."
)


# Why a part a plan read only in a unit it stated is served as searched for the turn.
_STATED_ONLY = (
    "A plan read this data only in the unit it stated, so every fetch of it this turn "
    "is served as searched."
)


def _origin(state: SessionState, spec_id: str) -> str:
    """The part `spec_id` is read as: itself, or the part a `unit_defaults`
    link names for a series a read served it through and a plan pins as
    itself."""
    for link in unit_defaults(state).get(spec_id) or ():
        part = link.get("part")
        if isinstance(part, str) and part != spec_id:
            return part
    return spec_id


def _plan_read(
    state: SessionState,
    requirement: DatasetRequirement,
    source: SelectedSource,
    *,
    origins: Mapping[str, str],
    surface: ToolSurface,
) -> _PlanRead:
    """`requirement`'s retrieval of `source`, its part read as every reader
    reads it (`part_unit`) from its origin: the windowed origin of its pin,
    else the part its pin or source is a series of (`_origin`), else the
    pin or source itself. A plan read names no unit to `first_read`; its
    stated unit enters the solve on its own."""
    pin = requirement.source_spec_id
    spec_id = _origin(state, origins.get(pin, pin) if pin is not None else source.spec_id)
    window = identity_window(source.identity or {})
    scope = {"window": window} if window is not None else None
    read = PartRead(spec_id, source=source, scope=scope)
    stated = (
        UnitChoice.model_validate(requirement.unit.model_dump(mode="json"))
        if requirement.unit is not None
        else None
    )
    return _PlanRead(requirement, source, part_unit(state, read, surface), stated)


def _searched(reads: Sequence[_PlanRead]) -> UnitChoice | None:
    """A key's searched unit: the served unit of its origin's block, else
    the unit an unstated read's source is served in. A stated read's source
    never supplies it."""
    unstated = [read for read in reads if read.stated is None]
    for read in unstated:
        if read.block:
            return served_unit(read.block)
    return source_served_unit(unstated[0].source) if unstated else None


def _own_unit(state: SessionState, read: _PlanRead) -> UnitChoice | None:
    """The unit `read`'s own source is served in: its block on record, else
    the unit it states. A read pinned to a pricing copy is the copy's."""
    block = own_block(state, read.source.spec_id)
    return served_unit(block) if block else source_served_unit(read.source)


def _key_units(
    state: SessionState, reads: Sequence[_PlanRead], *, choosing: bool
) -> dict[str, _KeyUnit] | UnitNotServed:
    """The plan's reads by part key, each key's decision read once and the
    unit its unstated reads take before pairing:

    - a `user` or `default` decision: its unit, which the conversation
      fixed (`_KeyUnit.decided`); one whose unit cannot be read refuses on
      the first unstated read, as `serve_part` refuses any read of such a
      part, and a key read only in stated units is read as stated;
    - a `default_refused` decision: the searched unit;
    - stated reads only: no unit; the key records `default_refused` in its
      one stated unit where a first read of it would record (`Open` or
      `AsSearched`, on a part with a part key);
    - an `Unread` verdict, or any undecided key in a conversation whose
      parts take no default (`choosing` unset): no unit, nothing recorded,
      so such a conversation prices the parts the user picked and no other;
    - an `AsSearched`, `SourceOnly` or `Fixed` verdict: the searched unit,
      recording `default_refused` for the first two;
    - an open key with one stated unit: that unit, fixed and recorded
      `default`;
    - any other open key is free, for pairing (`_paired`)."""
    by_key: dict[str, list[_PlanRead]] = {}
    for read in reads:
        by_key.setdefault(read.part.key, []).append(read)
    keyed: dict[str, _KeyUnit] = {}
    for key, of_part in by_key.items():
        unstated = [read for read in of_part if read.stated is None]
        spec_ids = (s for read in of_part for s in (read.part.spec_id, read.source.spec_id))
        keys = tuple(dict.fromkeys((key, *spec_ids)))
        held = read_price_decision(state, keys)
        verdict = _most_restrictive([read.unit.verdict for read in unstated])
        entry = _KeyUnit(of_part, keys, held[0] if held else None, verdict, _searched(of_part))
        keyed[key] = entry
        decision = entry.decision
        source = (decision or {}).get("source")
        if source in ("default", "user"):
            entry.unit, entry.fixed = _unit(cast("dict[str, Any]", decision)), True
            entry.decided = True
            if entry.unit is None and unstated:
                requirement_id = unstated[0].requirement.id
                return UnitNotServed(
                    requirement_id,
                    f"requirement {requirement_id!r} reads data the conversation decided to "
                    "read in a unit that cannot be read",
                )
            continue
        if source is not None:
            entry.unit, entry.fixed = entry.searched, True
            continue
        stated = {read.stated.model_dump_json(): read for read in of_part if read.stated}
        if not unstated:
            entry.fixed = True
            first = _most_restrictive([read.unit.verdict for read in of_part])
            if choosing and key.startswith("part_") and isinstance(first, Open | AsSearched):
                (only,) = stated.values() if len(stated) == 1 else (None,)
                entry.record = decided(
                    only.stated if only else None, source="default_refused", reason=_STATED_ONLY
                )
            continue
        if isinstance(verdict, Unread) or not choosing:
            # A conversation whose parts take no default reads an undecided
            # part as discovered: no unit, no move, nothing recorded.
            entry.fixed = True
            continue
        if isinstance(verdict, AsSearched | SourceOnly | Fixed):
            entry.unit, entry.fixed = entry.searched, True
            if choosing and isinstance(verdict, AsSearched | SourceOnly):
                reason = verdict.reason if isinstance(verdict, AsSearched) else _SOURCE_ONLY
                entry.record = decided(entry.unit, source="default_refused", reason=reason)
            continue
        if len(stated) == 1:
            (read,) = stated.values()
            entry.unit, entry.beside, entry.fixed = read.stated, read.requirement.id, True
            entry.decided = True
            entry.record = decided(cast("UnitChoice", read.stated), source="default")
    return keyed


def _most_restrictive(verdicts: Sequence[Verdict]) -> Verdict:
    """The verdict a key takes over `verdicts`, its reads' (`_RESTRICTIVE`)."""
    return next((v for kind in _RESTRICTIVE for v in verdicts if isinstance(v, kind)), Unread())


def _groups(
    translation: Translation, keyed: Mapping[str, _KeyUnit]
) -> list[list[tuple[str, _PlanRead]]]:
    """The reads each operation holds to one unit
    (`harness.pipeline.compilation.unit_pairs.unit_groups`),
    each with its key, in plan order."""
    by_requirement = {
        read.requirement.id: (key, read) for key, entry in keyed.items() for read in entry.reads
    }
    operations = {operation.id: operation for operation in translation.operations}
    return [
        [by_requirement[i] for i in by_requirement if i in group]
        for group in unit_groups(operations)
    ]


def _member_units(
    keyed: Mapping[str, _KeyUnit], key: str, read: _PlanRead
) -> list[tuple[UnitChoice, str]]:
    """The units a member of an operation is read in: a stated read's own;
    an unstated read's key's unit, or the units its free key is paired with."""
    if read.stated is not None:
        return [(read.stated, read.requirement.id)]
    entry = keyed[key]
    if entry.free:
        return [(unit, read.requirement.id) for unit, _ in entry.pairs.values()]
    return [(entry.unit, read.requirement.id)] if entry.unit is not None else []


def _paired(
    groups: Sequence[Sequence[tuple[str, _PlanRead]]], keyed: Mapping[str, _KeyUnit]
) -> None:
    """Pair each free key with every unit another member of an operation
    reading it is in, until no pairing adds one; then, while a free key in a
    group has no unit, seed the first such key in plan order with its
    searched unit and pair again."""

    def pair() -> None:
        moved = True
        while moved:
            moved = False
            for members in groups:
                for key, member in members:
                    entry = keyed[key]
                    if not entry.free or member.stated is not None:
                        continue
                    for other_key, other in members:
                        if other is member:
                            continue
                        for unit, beside in _member_units(keyed, other_key, other):
                            if unit.model_dump_json() not in entry.pairs:
                                entry.pairs[unit.model_dump_json()] = (unit, beside)
                                moved = True

    pair()
    while seed := next(
        (
            keyed[key]
            for members in groups
            for key, member in members
            if keyed[key].free and not keyed[key].pairs and keyed[key].searched is not None
        ),
        None,
    ):
        assert seed.searched is not None
        seed.pairs[seed.searched.model_dump_json()] = (seed.searched, None)
        pair()


type _Members = list[tuple[str, _PlanRead]]


def _divisions(
    translation: Translation, keyed: Mapping[str, _KeyUnit]
) -> list[tuple[_Members, _Members]]:
    """The reads of money on each side of each division of money by money
    (`harness.pipeline.compilation.unit_pairs.quotient_sides`), each with its key. A division
    by a number that is no money has none, and neither has one of a part by itself, as
    aid in one year over the same aid in another, whose sides already share the part's
    one unit."""
    of_money = {
        read.requirement.id: (key, read)
        for key, entry in keyed.items()
        for read in entry.reads
        if (read.stated or entry.searched) is not None
    }
    divisions = []
    for sides in quotient_sides({op.id: op for op in translation.operations}):
        numerator, denominator = ([of_money[i] for i in of_money if i in side] for side in sides)
        keys = {key for key, _ in (*numerator, *denominator)}
        if numerator and denominator and len(keys) > 1:
            divisions.append((numerator, denominator))
    return divisions


def _units_chosen(entry: _KeyUnit) -> list[tuple[UnitChoice, _PlanRead]]:
    """The units the user chose for `entry`'s part, each with a read of it: those its
    requirements state, the unit picked for it, and the one the question's words fixed
    (`prices_bound`)."""
    chosen = [(read.stated, read) for read in entry.reads if read.stated is not None]
    for read in entry.unstated[:1]:
        picked = (
            _unit(entry.decision or {})
            if (entry.decision or {}).get("source") == "user"
            else entry.searched
            if entry.decision is None and prices_bound(read.block)
            else None
        )
        if picked is not None:
            chosen.append((picked, read))
    return chosen


def _divided(
    divisions: Sequence[tuple[_Members, _Members]],
    groups: Sequence[_Members],
    keyed: Mapping[str, _KeyUnit],
    *,
    choosing: bool,
    alike: bool,
) -> UnitNotServed | None:
    """Read both sides of each division of money by money in one unit, with every part an
    operation holds to one unit with either (`_groups`): the unit the user chose for one
    of them (`_units_chosen`); else, with `alike`, the one unit the conversation holds them
    all in already (`_KeyUnit.alike`); else current prices. Amounts of one year in current
    prices divide exactly, while constant prices of one base year can come from different
    deflators, as aid's do from the provider's and debt service's from the recipient's.
    Refuses parts the user chose two units for."""
    linked = [{key for key, _ in (*top, *bottom)} for top, bottom in divisions]
    for held in ({key for key, _ in group} for group in groups):
        touching = [keys for keys in linked if keys & held]
        if touching:
            linked = [keys for keys in linked if not keys & held]
            linked.append(held.union(*touching))
    merged: list[set[str]] = []
    for keys in linked:
        apart = [other for other in merged if not other & keys]
        merged = [*apart, keys.union(*(other for other in merged if other & keys))]
    for keys in merged:
        entries = [keyed[key] for key in keyed if key in keys and keyed[key].searched is not None]
        chosen = {
            unit.model_dump_json(): (unit, read)
            for key in keyed
            if key in keys
            for unit, read in _units_chosen(keyed[key])
        }
        if len(chosen) > 1:
            (first, one), (second, other) = list(chosen.values())[:2]
            return UnitNotServed(
                one.requirement.id,
                f"the plan divides {one.requirement.id!r}, which the user wants in "
                f"{unit_phrase(first)}, and {other.requirement.id!r}, wanted in "
                f"{unit_phrase(second)}, and a ratio needs both in one unit. {_CURRENT_BOTH}",
                partners=(other.requirement.id,)
                if other.requirement.id != one.requirement.id
                else (),
            )
        if chosen:
            ((unit, read),) = chosen.values()
            beside = read.requirement.id
        elif alike and entries and _held_alike(entries):
            for entry in entries:
                entry.alike = True
            continue
        else:
            currencies = [entry.searched.currency for entry in entries if entry.searched]
            unit = UnitChoice(
                currency="USD" if "USD" in currencies else currencies[0],
                prices=UnitPrices.CURRENT,
            )
            beside = None
        for entry in entries:
            if not entry.unstated:
                continue
            free = entry.free
            entry.unit, entry.beside, entry.fixed = unit, beside, True
            entry.divided, entry.decided = True, False
            if choosing and free:
                entry.record = decided(unit, source="default")
    return None


def _held_alike(entries: Sequence[_KeyUnit]) -> bool:
    """Whether the conversation holds the parts of all `entries` in one unit."""
    units = {entry.unit.model_dump_json() if entry.unit else None for entry in entries}
    return len(units) == 1 and None not in units


_CURRENT_BOTH = (
    "Ask the user whether to read both in current prices, or leave the ratio out and show "
    "the two amounts"
)


def _priced_apart(
    divisions: Sequence[tuple[_Members, _Members]],
    keyed: Mapping[str, _KeyUnit],
    moves: _Moves,
) -> UnitNotServed | None:
    """The refusal of the first division in constant prices whose
    two sides Search words in different ones, as "donor prices" on one and "recipient
    prices" on the other: dfo-apis divides no amounts deflated by different prices."""

    def worded(key: str, read: _PlanRead) -> str | None:
        unit = read.stated or keyed[key].unit
        if unit is None or unit.prices is not UnitPrices.CONSTANT:
            return None
        return unit_label(moves.blocks.get(read.requirement.id, read.block))

    for numerator, denominator in divisions:
        for (top_key, top), (bottom_key, bottom) in itertools.product(numerator, denominator):
            above, below = worded(top_key, top), worded(bottom_key, bottom)
            if above is None or below is None or above == below:
                continue
            return UnitNotServed(
                top.requirement.id,
                f"the plan divides {top.requirement.id!r}, in {above}, by "
                f"{bottom.requirement.id!r}, in {below}, and amounts deflated by different "
                f"prices make no ratio. {_CURRENT_BOTH}",
                partners=(bottom.requirement.id,),
            )
    return None


def _chosen_by(entry: _KeyUnit) -> str:
    """Who chose `entry`'s unit, in words: the user, the conversation's
    default, or the plan's statement beside the part's other reads."""
    source = (entry.decision or {}).get("source")
    if source == "user":
        return "the user picked for its data"
    if source == "default":
        return "the conversation decided by default for its data"
    return "the plan states for its data elsewhere"


def _fixed_apart(
    groups: Sequence[Sequence[tuple[str, _PlanRead]]], keyed: Mapping[str, _KeyUnit]
) -> UnitNotServed | None:
    """The refusal of the first operation whose members are fixed in two
    units, one of them a unit the conversation chose (`_KeyUnit.decided`),
    which the planner cannot repair by editing the plan's units alone: on
    an unstated read in that unit, its partners the members in the other.
    Any other difference is the compiler's to refer, with its own repair."""
    for members in groups:
        units: dict[str, list[tuple[_PlanRead, _KeyUnit | None]]] = {}
        for key, read in members:
            entry = keyed[key]
            if read.stated is None and (entry.free or entry.unit is None):
                continue
            unit = read.stated if read.stated is not None else entry.unit
            assert unit is not None
            chosen = entry if read.stated is None and entry.decided else None
            units.setdefault(unit.model_dump_json(), []).append((read, chosen))
        if len(units) < 2:
            continue
        found = next(
            (
                (unit, read, chosen)
                for unit, held in units.items()
                for read, chosen in held
                if chosen is not None
            ),
            None,
        )
        if found is None:
            continue
        unit, read, chosen = found
        partners = tuple(
            other.requirement.id
            for other_unit, held in units.items()
            if other_unit != unit
            for other, _ in held
        )
        requirement_id = read.requirement.id
        return UnitNotServed(
            requirement_id,
            f"requirement {requirement_id!r} is read in the unit {_chosen_by(chosen)}, and is "
            f"combined with {', '.join(map(repr, partners))}, read in another unit; state the "
            "same unit on both requirements",
            partners=partners,
        )
    return None


def _two_units(
    read: _PlanRead, pairs: Mapping[str, tuple[UnitChoice, str | None]]
) -> UnitNotServed:
    """The refusal of `read`, whose part operations pair with two units; a
    seeded unit is the part's own searched unit, and the read is never its
    own partner."""
    (first, first_beside), (second, second_beside) = list(pairs.values())[:2]
    own = read.requirement.id

    def beside(requirement_id: str | None, unit: UnitChoice) -> str:
        if requirement_id is None or requirement_id == own:
            return f"its own searched unit, {unit_phrase(unit)}"
        return f"{requirement_id!r}, read in {unit_phrase(unit)}"

    return UnitNotServed(
        own,
        f"requirement {own!r} reads data the plan combines with {beside(first_beside, first)}, "
        f"and with {beside(second_beside, second)}; one dataset is read in one unit, so those "
        "calculations cannot all be read in one unit",
        partners=tuple(
            requirement_id
            for requirement_id in dict.fromkeys((first_beside, second_beside))
            if requirement_id is not None and requirement_id != own
        ),
    )


@dataclass(frozen=True)
class _Why:
    """Why a read is moved to another series, which its refusal names
    (`_not_served`). `unit` says why it is read in its unit:

    - `stated`: the plan states the unit on it;
    - `decided`: the conversation decided its part's unit;
    - `paired`: an operation combines it with `beside`, read in the unit;
    - `stated_elsewhere`: the plan states the unit on `beside`, another read
      of its part that no operation combines with it;
    - `paired_elsewhere`: its part's unit was paired from `beside`, which an
      operation combines with another read of the part;
    - `divided`: a division of two amounts reads both in the unit, `beside` the read
      the user chose it for, if any;
    - `form`: it is already in the unit, and moves only to be read by request.

    `form` names the member of its operations read by request whose form it
    takes, if any."""

    unit: Literal[
        "stated", "decided", "paired", "stated_elsewhere", "paired_elsewhere", "divided", "form"
    ] = "decided"
    beside: str | None = None
    form: str | None = None


def _not_served(
    read: _PlanRead,
    unit: UnitChoice,
    because: _Why,
    cause: str,
    *,
    by_request: bool = False,
    retryable: bool = False,
    not_issued: bool = False,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> UnitNotServed:
    """The refusal of `read`, which no series serves in `unit`, by request
    when `by_request`, for `cause`: naming why it is read there (`_Why`) and,
    as its partners, the requirements an operation combines it with that
    gave it its unit or form."""
    requirement_id = read.requirement.id
    words = unit_phrase(
        unit, unit_offer([read.block], currencies=currencies) if read.block else None
    )
    beside, form = because.beside, because.form
    match because.unit:
        case "stated":
            why = "the plan states them for it"
        case "decided":
            why = f"the conversation decided to read its data in {words}"
        case "paired":
            why = f"it is combined with {beside!r}, read in {words}"
        case "stated_elsewhere":
            why = "the plan states them for its data elsewhere"
        case "paired_elsewhere":
            why = f"its data is combined with {beside!r} elsewhere in the plan, read in {words}"
        case "divided":
            why = "a ratio needs both its amounts in one unit"
            if beside is not None and beside != requirement_id:
                why += f", and {beside!r} is wanted in {words}"
        case "form":
            why = f"it is combined with {form!r}, read by request in {words}"
    if form is not None and because.unit != "form":
        why += f", and it is combined with {form!r}, read by request in them"
    served = (
        "no series requesting them serves its data"
        if by_request
        else ("no series serves its data in them")
    )
    partners = (beside if because.unit in ("paired", "divided") else None, form)
    way_on = ""
    if because.unit == "divided":
        way_on = (
            f". {_CURRENT_BOTH}"
            if unit.prices is UnitPrices.CONSTANT
            else ". Leave the ratio out and show the two amounts, or read data in current prices"
        )
    return UnitNotServed(
        requirement_id,
        f"requirement {requirement_id!r} must be read in {words}, since {why}, and {served} "
        f"over its years: {cause.rstrip('.')}{way_on}",
        partners=tuple(dict.fromkeys(p for p in partners if p not in (None, requirement_id))),
        retryable=retryable,
        not_issued=not_issued,
    )


async def _series_wanted(
    read: _PlanRead,
    unit: UnitChoice,
    searched: UnitChoice | None,
    *,
    currencies: HeldCurrencies,
    by_request: bool = False,
) -> dict[str, Any]:
    """The route 5 edit that stores the series serving `read`'s part in `unit` over its
    source's window. In the part's `searched` unit it is the part itself with the
    window of a `/v2` source set, `include` kept on every kind. Else it is the source's
    dataset in `unit` (`harness.cards.units.series.read_unit_edit`, over `currencies`, the held map): the
    ready edit route 7 lists for the source's dataset in `unit`, a base year other than
    the one an unnamed one completes to read from route 7 then, else the ready edit of
    the part's unit alternative in `unit` where the source is the part itself, else
    `{base, set: {unit}}`. `by_request` takes the request whatever the part offers. An edit of a
    `base` alone is that dataset as it stands.

    Raises:
        ValueError: If `unit` is not one Search states, or the source names no dataset.
    """
    identity = read.source.identity or {}
    # A version 1 source sets no window, so the part keeps its own years.
    window = identity_window(identity) if is_version_2(identity) else None
    windowed = {"set": {"window": dataset_window(window)}} if window is not None else {}
    if unit == searched and read.block:
        # Back to the part as searched, over the read's years: a read whose
        # source is a series in another unit, a pricing copy among them.
        return {"base": read.part.spec_id, **windowed}
    own = read.source.spec_id == read.part.spec_id and read.block and not by_request
    target = read.block if own and read.block else {"spec_id": read.source.spec_id}
    return await read_unit_edit(target, unit, currencies=currencies)


async def _series_source(
    state: SessionState,
    read: _PlanRead,
    unit: UnitChoice,
    surface: ToolSurface,
    *,
    because: _Why,
    searched: UnitChoice | None = None,
    by_request: bool = False,
) -> _SeriesRead | UnitNotServed:
    """`read`'s source as the series serving its part in `unit`
    (`_series_wanted`), read with no call where it is on record: a dataset as it
    stands, and a series the turn holds for the very edit (`_held_for_edit`), since
    route 5 stores one dataset per definition, are read from the block on record for
    them (`own_block`). Every other series is the dataset route 5 stores for its edit,
    which data-mcp's `resolve_definition` posts and describes
    (`harness.cards.units.series.edited_part`) once a turn
    (`harness.pipeline.translation.discovery.resolution.resolving_once`), so a later
    round of the planner entry reads the part it answered with no second call; one
    whose answer is a dataset on record is on record too. The source is the series'
    own (`moved_source`). `UnitNotServed` when none serves it, naming why it is read
    in `unit` (`_not_served`)."""
    currencies = held_currency_offers(state)
    try:
        edit = await _series_wanted(
            read, unit, searched, currencies=currencies, by_request=by_request
        )
    except ValueError as exc:
        return _not_served(
            read, unit, because, str(exc), by_request=by_request, currencies=currencies
        )
    standing = str(edit["base"]) if edit.keys() == {"base"} else _held_for_edit(state, edit)
    held = own_block(state, standing) if standing is not None else None
    source: SelectedSource | None = None
    kept: Mapping[str, Any] | None = None
    if held is not None:
        with suppress(ValueError):
            source = await moved_source(read.source, held)
    on_record = source is not None
    if source is None:
        try:
            resolved = resolved_spec(await edited_part(surface, edit))
            source = await moved_source(read.source, resolved)
        except DefinitionNotResolvedError as exc:
            return _not_served(
                read,
                unit,
                because,
                unserved_cause(exc),
                by_request=by_request,
                retryable=exc.retryable and not exc.not_issued,
                not_issued=exc.not_issued,
                currencies=currencies,
            )
        except PartNotResolvedError as exc:
            return _not_served(
                read,
                unit,
                because,
                engine_refusal(exc) or PART_FAULTS[exc.fault],
                by_request=by_request,
                currencies=currencies,
            )
        except ValueError as exc:
            return _not_served(
                read, unit, because, str(exc), by_request=by_request, currencies=currencies
            )
        kept = scope_unread(resolved)
        on_record = own_block(state, source.spec_id) is not None
    link = _wanted_link(read.part.spec_id, None, unit)
    return _SeriesRead(source, Served(source.spec_id, kept, None, link, edit=edit), on_record)


class _SeriesRead(NamedTuple):
    """A plan read moved to a series (`_series_source`): the series' `source`, the
    `served` series to keep, with the route 5 edit that stores it (`Served.edit`), and
    whether it is a dataset `on_record`."""

    source: SelectedSource
    served: Served
    on_record: bool


def _by_request(source: SelectedSource) -> bool:
    """Whether `source` states its unit by request (`definition_unit_request`), the
    form its frame's `unit` cells take (`harness.pipeline.compilation.readings.frame_unit`),
    rather than by ref."""
    return definition_unit_request(source.identity) is not None


@dataclass
class _Moves:
    """The reads a plan's pricing moves to another series, and what keeping
    each move needs: `moved` sources by requirement, `pins` by pinned
    requirement, the `copies` and `series` and the `found` blocks of series
    on record (`PricedPlan`), and each moved requirement's series' block (`blocks`)."""

    moved: dict[str, SelectedSource] = field(default_factory=dict)
    pins: dict[str, str] = field(default_factory=dict)
    copies: list[WindowedPin] = field(default_factory=list)
    series: list[Served] = field(default_factory=list)
    found: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    blocks: dict[str, Mapping[str, Any]] = field(default_factory=dict)

    def source_of(self, read: _PlanRead) -> SelectedSource:
        return self.moved.get(read.requirement.id, read.source)

    async def move(
        self,
        state: SessionState,
        read: _PlanRead,
        entry: _KeyUnit,
        target: _Target,
        surface: ToolSurface,
    ) -> Served | UnitNotServed:
        """Move `read` to the series serving its part in `target`'s unit
        (`_series_source`), by request when the target says so."""
        unit, by_request = target.unit, target.by_request
        priced = await _series_source(
            state,
            read,
            unit,
            surface,
            because=target.because,
            searched=None if by_request else entry.searched,
            by_request=by_request,
        )
        if isinstance(priced, UnitNotServed):
            return priced
        source, served, on_record = priced
        self.moved[read.requirement.id] = source
        block = served.block if served.block is not None else own_block(state, source.spec_id)
        if block is not None:
            self.blocks[read.requirement.id] = block
        if by_request or unit != entry.searched:
            self.series.append(served)
        if read.requirement.source_spec_id is None:
            return served
        self.pins[read.requirement.id] = source.spec_id
        # A series on record is that dataset, pinned as itself, as admission
        # pins a copy equal to a dataset on record (`_window_pins`).
        if on_record:
            if block is not None:
                self.found[source.spec_id] = block
        else:
            self.copies.append(
                WindowedPin(
                    spec_id=source.spec_id,
                    identity=dict(source.identity or {}),
                    windowed_from=read.part.spec_id,
                    groups=source.groups,
                    resolved_sources=source.resolved_sources,
                )
            )
        return served


def _scopes_as_served(plan: Plan, blocks: Mapping[str, Mapping[str, Any]]) -> Plan:
    """`plan` with each scope decision on reads moved to other series worded as those
    series label its options, so a card row naming the unit names the one served. `blocks`
    holds each moved read's series' block, by requirement. A decision an unmoved read cites
    too, or whose options the series do not all label alike and apart, keeps its words."""
    readers: dict[str, set[str]] = {}
    for requirement in plan.evidence_requirements:
        if isinstance(requirement, DatasetRequirement):
            for slot in requirement.decision_ids:
                readers.setdefault(slot, set()).add(requirement.id)

    def served(decision: Decision) -> Decision:
        scope, reads = decision.scope, readers.get(decision.slot, set())
        if scope is None or not reads or not reads <= blocks.keys():
            return decision
        worded = set()
        for read in reads:
            options = settled_alternatives(blocks[read])
            axis = options.axis(scope.axis) if options is not None else None
            labels = {option.id: option.label for option in axis.options} if axis else {}
            worded.add(tuple(labels.get(state.option_id) for state in scope.options))
        (labels, *others) = worded
        if others or None in labels or len(set(labels)) != len(labels):
            return decision
        chosen = labels[decision.options.index(decision.chosen)]
        return decision.model_copy(
            update={
                "options": labels,
                "chosen": chosen,
                "rationale": decision.rationale.replace(decision.chosen, cast("str", chosen)),
            }
        )

    decisions = tuple(served(decision) for decision in plan.decisions)
    return plan if decisions == plan.decisions else plan.model_copy(update={"decisions": decisions})


def _components(
    groups: Sequence[Sequence[tuple[str, _PlanRead]]], carried: Container[str]
) -> list[list[tuple[str, _PlanRead]]]:
    """The groups' members whose requirement ids are `carried`, the reads
    that carry a unit, merged where groups share such a member (union-find
    over requirement ids): the reads that must all be read in one form,
    since a requirement is one retrieval in one form. A read with no unit
    keeps its form, so it joins no component and links none."""
    parent: dict[str, str] = {}

    def root(requirement_id: str) -> str:
        while parent.setdefault(requirement_id, requirement_id) != requirement_id:
            parent[requirement_id] = parent[parent[requirement_id]]
            requirement_id = parent[requirement_id]
        return requirement_id

    members: dict[str, tuple[str, _PlanRead]] = {}
    for group in groups:
        held = [(key, read) for key, read in group if read.requirement.id in carried]
        for key, read in held:
            members[read.requirement.id] = (key, read)
            parent[root(read.requirement.id)] = root(held[0][1].requirement.id)
    components: dict[str, list[tuple[str, _PlanRead]]] = {}
    for requirement_id, member in members.items():
        components.setdefault(root(requirement_id), []).append(member)
    return list(components.values())


@dataclass(frozen=True)
class _Target:
    """The `unit` a read is moved to, whether `by_request`, and why
    (`_Why`)."""

    unit: UnitChoice
    by_request: bool
    because: _Why


def _targets(
    state: SessionState,
    groups: Sequence[Sequence[tuple[str, _PlanRead]]],
    keyed: Mapping[str, _KeyUnit],
    *,
    choosing: bool,
) -> dict[str, _Target]:
    """The unit and form each read is moved to, by requirement, for the reads
    that move; each read moves at most once.

    A read's unit is its stated unit, else its key's. A read with no unit,
    or whose own source's unit cannot be read (`_own_unit`), keeps its form
    and links no reads. In a component (`_components`) of two or more
    reads with a unit, holding one unit, every member is read in one form:
    by ref where each is already in the unit by ref, so none moves;
    otherwise by request, each not already read by request in the unit
    moving onto the series requesting it, a stated read included, into the
    unit it states. A component holding two units moves no read by form;
    the compile refers it. Any other unstated read with a unit moves where
    its own source is not known to be in it, by the part's own route
    (`_series_wanted`), as a fetch of the part does (`serve_part`), and any
    other stated read moves the same way where its own source is known to
    be in another unit. A conversation whose parts take no default
    (`choosing` unset) forms only components holding a part the user
    picked, moves no stated read outside them, and reads any other as
    discovered.

    Each move carries why (`_Why`). A read out of its unit moves for the
    plan's statement or its key's unit (`_key_why`), and names a member of
    its operations read by request, if any, whose form it takes too. One in
    its unit by ref moves for its form only, beside a member of its
    operations read by request, else one moving in from another unit, else
    its nearest neighbour with a unit, which moves onto the request too."""
    neighbours: dict[str, list[str]] = {}
    for group in groups:
        for _, read in group:
            near = neighbours.setdefault(read.requirement.id, [])
            near.extend(
                other.requirement.id
                for _, other in group
                if other is not read and other.requirement.id not in near
            )
    unit_of: dict[str, tuple[_PlanRead, UnitChoice]] = {}
    why_of: dict[str, _Why] = {}
    for entry in keyed.values():
        for read in entry.reads:
            unit = read.stated if read.stated is not None else entry.unit
            if unit is not None:
                unit_of[read.requirement.id] = (read, unit)
                why_of[read.requirement.id] = (
                    _Why("stated")
                    if read.stated is not None
                    else _key_why(entry, neighbours.get(read.requirement.id, ()))
                )
    own = {rid: _own_unit(state, read) for rid, (read, _) in unit_of.items()}
    # A read whose own source's unit cannot be read cannot be judged in or
    # out of its unit, so pricing settles no form for it or through it.
    placed = {rid for rid, unit in own.items() if unit is not None}
    targets: dict[str, _Target] = {}
    formed: set[str] = set()
    for component in _components(groups, placed):
        if len(component) < 2:
            continue
        if not choosing and not any(
            read.stated is None and (keyed[key].decision or {}).get("source") == "user"
            for key, read in component
        ):
            continue
        held = [
            unit_of[read.requirement.id] for _, read in component if read.requirement.id in unit_of
        ]
        if len({unit.model_dump_json() for _, unit in held}) != 1:
            continue
        at = {
            read.requirement.id: (own[read.requirement.id] == unit, _by_request(read.source))
            for read, unit in held
        }
        formed.update(at)
        if all(in_unit and not by_request for in_unit, by_request in at.values()):
            continue
        # The members that make the component read by request: those read so,
        # then those moving in from another unit.
        forcing = [rid for rid, (_, by_request) in at.items() if by_request] + [
            rid for rid, (in_unit, by_request) in at.items() if not in_unit and not by_request
        ]
        for read, unit in held:
            requirement_id = read.requirement.id
            in_unit, by_request = at[requirement_id]
            if in_unit and by_request:
                continue
            near = [rid for rid in neighbours.get(requirement_id, ()) if rid in at]
            by_request_near = [rid for rid in near if at[rid][1]]
            if in_unit:
                forcing_near = [rid for rid in forcing if rid in near]
                partner = (forcing_near or near)[0]
                because = _Why("form", form=partner)
            else:
                because = replace(why_of[requirement_id], form=next(iter(by_request_near), None))
            targets[requirement_id] = _Target(unit, True, because)
    for requirement_id, (read, unit) in unit_of.items():
        if requirement_id in formed:
            continue
        # A stated read moves only from a source known to be in another unit,
        # and in a conversation whose parts take no default it is unpicked.
        if read.stated is not None and (not choosing or own[requirement_id] is None):
            continue
        if own[requirement_id] != unit:
            targets[requirement_id] = _Target(unit, False, why_of[requirement_id])
    return targets


def _key_why(entry: _KeyUnit, near: Sequence[str]) -> _Why:
    """Why an unstated read of `entry`'s key, combined by the plan's
    operations with the requirements `near`, is read in the key's unit: the
    conversation's decision where no requirement gave it; else the
    requirement `beside` it was taken from, which an operation combines
    with the read, or which reads the part elsewhere stating the unit, or
    which another read of the part is combined with elsewhere. A part a division
    reads in its unit (`_divided`) says so."""
    beside = entry.beside
    if entry.divided:
        return _Why("divided", beside=beside)
    if beside is None:
        return _Why("decided")
    if beside in near:
        return _Why("paired", beside=beside)
    if any(read.requirement.id == beside for read in entry.reads):
        return _Why("stated_elsewhere", beside=beside)
    return _Why("paired_elsewhere", beside=beside)


def _solved(
    divisions: Sequence[tuple[_Members, _Members]],
    groups: Sequence[_Members],
    keyed: Mapping[str, _KeyUnit],
    *,
    choosing: bool,
    alike: bool,
) -> UnitNotServed | None:
    """Settle the one unit each key is read in: the unit its divisions take (`_divided`),
    the unit its pairings give it (`_paired`), else its searched unit; or the refusal of
    the first part or operation no one unit fits."""
    if (apart := _divided(divisions, groups, keyed, choosing=choosing, alike=alike)) is not None:
        return apart
    _paired(groups, keyed)
    for entry in keyed.values():
        if not entry.free:
            continue
        if len(entry.pairs) > 1:
            return _two_units(entry.unstated[0], entry.pairs)
        if entry.pairs:
            ((entry.unit, entry.beside),) = entry.pairs.values()
        else:
            entry.unit = entry.searched
    return _fixed_apart(groups, keyed)


async def _read_in_units(
    state: SessionState,
    reads: Sequence[_PlanRead],
    translation: Translation,
    surface: ToolSurface,
    *,
    choosing: bool,
) -> tuple[dict[str, _KeyUnit], _Moves] | UnitNotServed:
    """Each key of `reads` with the unit it is read in (`_solved`) and the reads moved to
    the series serving them in it, or the refusal of the first that cannot be. Where a
    division left in the unit the conversation holds cannot be read so, as amounts
    deflated by different prices cannot (`_priced_apart`), the plan is settled once more
    with both its sides in current prices."""

    async def settled(*, alike: bool) -> tuple[bool, _Moves | UnitNotServed, dict[str, _KeyUnit]]:
        keyed = _key_units(state, reads, choosing=choosing)
        if isinstance(keyed, UnitNotServed):
            return False, keyed, {}
        moves = _Moves()
        found = await _moved(
            state, translation, keyed, moves, surface, choosing=choosing, alike=alike
        )
        return any(entry.alike for entry in keyed.values()), found or moves, keyed

    again, found, keyed = await settled(alike=True)
    if isinstance(found, UnitNotServed) and again and not found.retryable:
        _, found, keyed = await settled(alike=False)
    return found if isinstance(found, UnitNotServed) else (keyed, found)


async def _moved(
    state: SessionState,
    translation: Translation,
    keyed: Mapping[str, _KeyUnit],
    moves: _Moves,
    surface: ToolSurface,
    *,
    choosing: bool,
    alike: bool,
) -> UnitNotServed | None:
    """Settle the units of `keyed` and move its reads to them on `moves`, or the refusal
    of the first read or division that cannot be."""
    groups, divisions = _groups(translation, keyed), _divisions(translation, keyed)
    if (apart := _solved(divisions, groups, keyed, choosing=choosing, alike=alike)) is not None:
        return apart
    targets = _targets(state, groups, keyed, choosing=choosing)
    for entry in keyed.values():
        for read in entry.reads:
            if (target := targets.get(read.requirement.id)) is None:
                continue
            served = await moves.move(state, read, entry, target, surface)
            if isinstance(served, UnitNotServed):
                return served
    return _priced_apart(divisions, keyed, moves)


async def price_plan_reads(
    state: SessionState,
    *,
    plan: Plan,
    translation: Translation,
    discovered: Mapping[str, SelectedSource],
    surface: ToolSurface,
) -> PricedPlan | UnitNotServed:
    """`plan`'s retrievals, translated as `translation` over the sources
    `discovered`, each reading its part in the part's one unit, as every
    other reader of the part reads it (`part_unit`).

    Reads are grouped by part key and each key's decision is read once
    (`_key_units`). Every unstated read of a key takes one unit: a `user`
    or `default` decision's; the searched unit (`_searched`) for a
    `default_refused` part, a first read that decides as searched, a part
    known only by its source, or a part whose prices are never open; for an
    open part, the one unit its stated reads state, else the units
    operations pair it with (`_paired`, seeded where free parts pair only
    each other), else its searched unit. A stated read keeps its own unit.
    The two sides of a division of money by money are read in the unit the user chose for
    one, else in the unit the conversation holds both in where their prices match, else
    both in current prices (`_divided`).
    An undecided part the plan reads records the decision the first fetch
    of it would: `default` in the unit its open reads take, `default_refused`
    for a part read as searched or stated only, and nothing for a part
    whose prices are never open. A part paired with two units, or an
    operation over two units the conversation fixed, refers the plan back.
    A conversation whose parts take no default (`may_record`) has its
    decided parts priced and nothing else.

    A read whose own source (`_own_unit`) is not in its unit reads the
    series serving its part in it (`_series_source`). A pinned requirement
    moves to a series it resolves through a copy whose origin is the
    pin's (`harness.plan.state.plan_slots.WindowedPin`), so the plan as the planner states it
    (`harness.agents.planner.submit.pins.statement`) still pins the dataset it chose; a
    series that is a dataset on record is pinned as itself. The scope decisions of
    a moved read take the series' own labels (`_scopes_as_served`). No unit is
    written into the plan.

    `UnitNotServed` for the first read that cannot be read in its part's
    one unit; the part is read in that unit or not at all, and nothing is
    written.
    """
    origins = windowed_origins(state)
    reads = [
        _plan_read(state, requirement, discovered[requirement.id], origins=origins, surface=surface)
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement) and requirement.id in discovered
    ]
    choosing = may_record(state, decides=True)
    settled = await _read_in_units(state, reads, translation, surface, choosing=choosing)
    if isinstance(settled, UnitNotServed):
        return settled
    keyed, moves = settled
    decisions: dict[str, dict[str, Any]] = {}
    for key, entry in keyed.items():
        if entry.decision is not None or not choosing:
            continue
        if entry.free and entry.unit is not None:
            decisions[key] = decided(entry.unit, source="default")
        elif entry.record is not None:
            record = entry.record
            if record.get("source") == "default" and record.get("unit"):
                unit = UnitChoice.model_validate(record["unit"])
                record = decided(unit, source="default")
            decisions[key] = record
    moved, pins = moves.moved, moves.pins
    priced_plan = _scopes_as_served(pins_moved(plan, pins) if pins else plan, moves.blocks)
    operations = tuple(
        operation.model_copy(update={"spec_id": moved[operation.requirement_id].spec_id})
        if isinstance(operation, RetrieveOperation) and operation.requirement_id in moved
        else operation
        for operation in translation.operations
    )
    return PricedPlan(
        priced_plan,
        translation.model_copy(update={"operations": operations}) if moved else translation,
        {**discovered, **moved},
        decisions,
        tuple(moves.copies),
        tuple(moves.series),
        moves.found,
        {key: (entry.keys, entry.decision) for key, entry in keyed.items()},
        {key: tuple(read.requirement.id for read in entry.reads) for key, entry in keyed.items()},
    )


def _held_series(
    state: SessionState,
    part: str,
    scope: Mapping[str, Any] | None,
    unit: UnitChoice,
) -> Served | None:
    """The series that serves `part` in `unit` over `scope`'s facets: the one this
    turn resolved (`PRICE_SERIES_KEY`), with the route 5 edit that stored it, else
    the newest one a read linked to the part with that unit and facets, this turn or
    an earlier one (`unit_defaults`); `None` for none, or one `get_data` refused as
    stale this turn (`_drop_series`)."""
    wanted = _wanted_link(part, scope, unit)
    turn = PRICE_SERIES_SLOT.read(state).get(part) or {}
    key = _link_key(wanted)
    if key in turn:
        held = turn[key]
        if held is None:
            return None
        edit = json.loads(held["edit"]) if isinstance(held.get("edit"), str) else None
        return Served(held["spec_id"], None, series_scope(scope), held["link"], edit=edit)
    for series, links in reversed(list(unit_defaults(state).items())):
        if wanted in links:
            return Served(series, None, series_scope(scope), wanted)
    return None


def _keep_series(state: SessionState, served: Served, block_of: BlockOf) -> None:
    """Keep `served` for the turn (`PRICE_SERIES_KEY`), under its part and
    what it was resolved with (`_link_key`), beside the route 5 edit that
    stores it (`Served.edit`, read by `_held_for_edit`), where known; its block with the turn's
    (`ORCHESTRATOR_SPECS_KEY`), read through `block_of` for a series reused
    by its link, since a card drawn on it reads its changes from it; and its
    link with the conversation's (`record_unit_default`)."""
    part = served.link["part"]
    series = PRICE_SERIES_SLOT.read(state)
    kept: dict[str, Any] = {"spec_id": served.spec_id, "link": dict(served.link)}
    if served.edit is not None:
        kept["edit"] = _edit_key(served.edit)
    PRICE_SERIES_SLOT.write(
        state,
        {
            **series,
            part: {**(series.get(part) or {}), _link_key(served.link): kept},
        },
    )
    block = served.block if served.block is not None else block_of(served.spec_id)
    if block is not None:
        ORCHESTRATOR_SPECS_SLOT.write(
            state, with_blocks(ORCHESTRATOR_SPECS_SLOT.read(state), {served.spec_id: block})
        )
    record_unit_default(state, series=served.spec_id, link=served.link)


def _edit_key(edit: Mapping[str, Any]) -> str:
    """The JSON of a route 5 edit, its keys sorted, as a held series states it."""
    return json.dumps(edit, sort_keys=True)


def _held_for_edit(state: SessionState, edit: Mapping[str, Any]) -> str | None:
    """The series the turn holds for `edit`, a route 5 edit (`PRICE_SERIES_KEY`): route
    5 stores one dataset per definition, so the dataset an earlier post of the same
    edit answered is its answer. `None` when the turn holds none, or `get_data`
    refused the one it held (`_drop_series`)."""
    key = _edit_key(edit)
    return next(
        (
            str(entry["spec_id"])
            for by_link in PRICE_SERIES_SLOT.read(state).values()
            for entry in (by_link or {}).values()
            if entry and entry.get("edit") == key
        ),
        None,
    )


def _drop_series(state: SessionState, served: Served) -> None:
    """Forget `served`, which `get_data` refused as not held or stale
    (`RESOLVE_AGAIN`): the next read of its part in its unit over its
    facets resolves it, an earlier turn's link to it passed over."""
    part = served.link["part"]
    series = PRICE_SERIES_SLOT.read(state)
    PRICE_SERIES_SLOT.write(
        state,
        {
            **series,
            part: {**(series.get(part) or {}), _link_key(served.link): None},
        },
    )


async def _series_outcome(
    get_data: GetData, args: dict[str, Any]
) -> dict[str, Any] | _SeriesFailed:
    """`get_data`'s answer to `args`, a read of a series, one with no
    observations included, or `_SeriesFailed` for a refusal or a call that
    raised."""
    try:
        data = await get_data(args, None)
    except Exception as exc:
        logger.info("series get_data(%s) raised: %r", args.get("spec_id"), exc)
        return _SeriesFailed(f"get_data did not answer ({type(exc).__name__}).", retryable=True)
    if data.get("outcome") == "ok":
        return data
    refusal = data.get("refusal") or {}
    code = refusal.get("code")
    return _SeriesFailed(
        refusal.get("message") or "get_data gave no reason",
        str(code) if code is not None else None,
        retryable=refusal.get("retry_mode") == RetryMode.RETRY_AFTER_DELAY.value,
        refused=data,
    )


def _scope_refusal(failed: _SeriesFailed) -> bool:
    """Whether `failed` is a `get_data` refusal of what the read asked, which
    the part would meet as well, rather than of the series: any refusal but
    one that resolving the series again could not mend (`RESOLVE_AGAIN`,
    after its one retry) or that names the series itself
    (`harness.cards.units.series.SERIES_REFUSALS`). A resolve Search refused and a
    call that raised are the series'."""
    return (
        failed.refused is not None
        and failed.served is not None
        and failed.code not in RESOLVE_AGAIN
        and failed.code not in SERIES_REFUSALS
    )


async def _serve_series(
    state: SessionState,
    *,
    part: str,
    block: Mapping[str, Any],
    unit: UnitChoice,
    args: dict[str, Any],
    surface: ToolSurface | None,
    get_data: GetData,
    answered_earlier: AnsweredEarlier | None,
    block_of: BlockOf,
) -> _SeriesServed | _SeriesFailed:
    """Serve `part`, whose block is `block`, in `unit` as `args`, the part's
    `get_data` arguments, read it: through the series held for the scope's
    facets (`_held_series`), else the one `resolve_series` answers, linked
    to the part once it serves or replays a read this turn. A refusal naming
    a stale or unheld series (`RESOLVE_AGAIN`) resolves it again, once."""
    scope = gate_scope(args)
    failed: _SeriesFailed | None = None
    for _ in range(2):
        served = _held_series(state, part, scope, unit)
        if served is None:
            if surface is None:
                return _SeriesFailed("Search cannot be read here.", fetched=False)
            resolved = await resolve_series(
                surface,
                part=part,
                part_block=block,
                unit=unit,
                scope=scope,
                currencies=held_currency_offers(state),
            )
            if isinstance(resolved, Refused):
                return _SeriesFailed(resolved.reason, retryable=resolved.retryable, fetched=False)
            served = resolved
        sent = series_args(served, args)
        found = answered_earlier(sent, None) if answered_earlier is not None else None
        if found is not None:
            _keep_series(state, served, block_of)
            return _SeriesServed(sent, served, replayed=found)
        outcome = await _series_outcome(get_data, sent)
        if not isinstance(outcome, _SeriesFailed):
            _keep_series(state, served, block_of)
            return _SeriesServed(sent, served, data=outcome)
        logger.info("series %s failed: %s", served.spec_id, outcome.reason)
        failed = replace(
            outcome, reason=outcome.reason.replace(served.spec_id, part), sent=sent, served=served
        )
        if outcome.code not in RESOLVE_AGAIN:
            break
        _drop_series(state, served)
    assert failed is not None
    return failed


async def _as_asked(
    args: dict[str, Any],
    block: Mapping[str, Any] | None,
    entry: dict[str, Any],
    *,
    get_data: GetData,
    answered_earlier: AnsweredEarlier | None,
    deadline: float | None = None,
) -> Gated:
    """The part read as `args` ask, its result carrying `entry`."""
    found = answered_earlier(args, block) if answered_earlier is not None else None
    if found is not None:
        return Gated(args, block, entry, replayed=found)
    try:
        data = await get_data(args, deadline)
    except Exception as exc:
        return Gated(args, block, entry, error=exc)
    return Gated(args, block, entry, data=data)


async def serve_part(
    state: SessionState,
    *,
    part: str,
    block: Mapping[str, Any] | None,
    args: dict[str, Any],
    surface: ToolSurface | None,
    get_data: GetData,
    block_of: BlockOf,
    decides: bool = True,
    deciding: dict[tuple[str, str], asyncio.Future[None]] | None = None,
    turn: str = "",
    answered_earlier: AnsweredEarlier | None = None,
) -> Gated:
    """Read `part`, whose block is `block`, as `args`, its `get_data`
    arguments, ask it, in the unit its decision names.

    The part, its decision and its first-read verdict are read as every
    reader of a part reads them (`part_unit`): the part's block is the one
    its key was resolved by, which may be one on record where the caller
    holds none.

    - `user` or `default`: the unit decided, on every read of the part. A
      block, or a scope naming the unit, in it is read as asked; another
      scope unit refuses `unit_not_served`; else the part is read through
      the series in that unit, or refused `unit_not_served` when none
      serves it (a resolve refused, a call that raised, a stale series
      after its retry, or a refusal naming the series,
      `harness.cards.units.series.SERIES_REFUSALS`), when no block is held to resolve one, or when
      the unit decided cannot be read. Any other refusal of the series is the
      part's own, its code, fix and mode kept. A `default` result names the
      unit served.
    - `default_refused`: read as asked, the result saying why where it
      would have defaulted.
    - none: when this reader may record (`may_record`), a first read that
      decides (`first_read`) records, the first of the turn's reads of the
      part waiting on none (`deciding`, keyed by `turn` and key): a scope
      naming the unit, or one period, decides `default_refused`; a default
      whose series serves decides `default`, an answer with no observations
      included, and one whose series fails `default_refused`, the part then
      read as asked within what is left of the turn. A read that loses the
      write to another (`decide_price` returns the decision held) is read by
      that decision. Any other read is as asked.

    A series answer with no observations is the part's answer, with no
    second `get_data`. Every series that serves is linked to the part, its block kept.
    """
    scope = gate_scope(args)
    held = part_unit(state, PartRead(part, block=block, scope=scope), surface)
    # The block the part's key and verdict were read by is the one it is read by.
    block = held.part.block
    identity = held.part.key
    wanted = held.wanted
    currencies = held_currency_offers(state)

    async def by_decision(  # noqa: PLR0911 -- one read per decision source
        decision: Mapping[str, Any],
    ) -> Gated:
        """The read of the part by `decision`, held on it."""
        unit = _unit(decision)
        source = decision.get("source")
        if source == "default_refused":
            entry = (
                {
                    "unit_served": searched_entry(
                        block, str(decision["reason"]), currencies=currencies
                    )
                }
                if block
                and isinstance(wanted, PriceDefault)
                and decision.get("reason")
                and not _names_unit(scope)
                else {}
            )
            return await _as_asked(
                args, block, entry, get_data=get_data, answered_earlier=answered_earlier
            )
        if unit is None:
            return Gated(
                args,
                block,
                refusal=unit_refusal(
                    part,
                    block,
                    None,
                    "the unit decided for it cannot be read",
                    retryable=False,
                    currencies=currencies,
                ),
            )
        if _names_unit(scope):
            if _scope_unit(scope) == unit:
                return await _as_asked(
                    args, block, {}, get_data=get_data, answered_earlier=answered_earlier
                )
            return Gated(
                args,
                block,
                refusal=unit_refusal(
                    part,
                    block,
                    unit,
                    "a scope that names another unit cannot fetch it in them",
                    retryable=False,
                    currencies=currencies,
                ),
            )
        if block and served_unit(block) == unit:
            return await _as_asked(
                args, block, {}, get_data=get_data, answered_earlier=answered_earlier
            )
        if not block:
            return Gated(
                args,
                block,
                refusal=unit_refusal(
                    part,
                    block,
                    unit,
                    "no block of it is held to read it in them",
                    retryable=False,
                    currencies=currencies,
                ),
            )
        attempt = await _serve_series(
            state,
            part=part,
            block=block,
            unit=unit,
            args=args,
            surface=surface,
            get_data=get_data,
            answered_earlier=answered_earlier,
            block_of=block_of,
        )
        entry = (
            {"unit_served": default_entry(block, unit, currencies=currencies)}
            if source == "default"
            else {}
        )
        if isinstance(attempt, _SeriesFailed):
            if _scope_refusal(attempt):
                # The series refused the scope, as the part would: the part's
                # own refusal, the series named as the part where the model reads it.
                return Gated(attempt.sent or args, None, entry, attempt.served, attempt.refused)
            return Gated(
                args,
                block,
                refusal=unit_refusal(
                    part,
                    block,
                    unit,
                    attempt.reason,
                    retryable=attempt.retryable,
                    currencies=currencies,
                ),
            )
        return Gated(
            attempt.args, None, entry, attempt.served, attempt.data, replayed=attempt.replayed
        )

    async def first(verdict: AsSearched | Open) -> Gated:
        if isinstance(verdict, AsSearched):
            written = decided(verdict.unit, source="default_refused", reason=verdict.reason)
            if (kept := decide_price(state, identity, written, part)) != written:
                return await by_decision(kept)
            return await _as_asked(
                args, block, {}, get_data=get_data, answered_earlier=answered_earlier
            )
        assert block, "a read with no block is never open"
        default = verdict.wanted
        attempt = await _serve_series(
            state,
            part=part,
            block=block,
            unit=default.unit,
            args=args,
            surface=surface,
            get_data=get_data,
            answered_earlier=answered_earlier,
            block_of=block_of,
        )
        if isinstance(attempt, _SeriesFailed):
            entry = refused_entry(block, default.unit, attempt.reason, currencies=currencies)
            written = decided(served_unit(block), source="default_refused", reason=entry["reason"])
            if (kept := decide_price(state, identity, written, part)) != written:
                return await by_decision(kept)
            # Read as searched once, within what is left of the turn.
            deadline = turn_time_left() if attempt.fetched else None
            return await _as_asked(
                args,
                block,
                {"unit_served": entry},
                get_data=get_data,
                answered_earlier=answered_earlier,
                deadline=deadline,
            )
        written = decided(default.unit, source="default")
        if (kept := decide_price(state, identity, written, part)) != written:
            # Another read decided the part while this one read its series:
            # the part is read by the decision held.
            return await by_decision(kept)
        entry = {"unit_served": default_entry(block, default.unit, currencies=currencies)}
        return Gated(
            attempt.args, None, entry, attempt.served, attempt.data, replayed=attempt.replayed
        )

    decision = held.decision
    verdict = held.verdict
    if (
        decision is None
        and isinstance(verdict, AsSearched | Open)
        and may_record(state, decides=decides)
    ):
        key = (turn, identity)
        pending = (deciding or {}).get(key)
        while decision is None and pending is not None:
            await asyncio.shield(pending)
            decision = price_decision(state, identity, part)
            pending = (deciding or {}).get(key)
        if decision is None:
            future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            if deciding is not None:
                deciding[key] = future
            try:
                return await first(verdict)
            finally:
                if deciding is not None:
                    del deciding[key]
                future.set_result(None)
    if decision is None:
        return await _as_asked(
            args, block, {}, get_data=get_data, answered_earlier=answered_earlier
        )
    return await by_decision(decision)
