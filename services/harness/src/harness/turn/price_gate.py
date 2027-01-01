"""The one gate every read of a part's data goes through: no other code calls `get_data` for a part.

A part's prices are decided once per conversation, by part identity. `serve_part` reads that
decision before anything else, and reads the part as asked or through the series that serves it in
the decided unit. A first read whose prices are the harness's to choose decides them.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Container, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, NamedTuple, cast

from common.apis.definition_roles import kept_apart, open_roles, word_of
from common.apis.identity_view import identity_window, is_version_2
from common.mcp.refusal import RetryMode
from common.mcp.search_gap import Gap
from pydantic import ValidationError

from harness.cards.units.offer import (
    constant_unit,
    converts_both_bases,
    offered_unit_refusal,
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
from harness.pipeline.compilation.unit_pairs import (
    money_read,
    money_taken,
    quotient_sides,
    unit_groups,
)
from harness.pipeline.contracts import HarnessCode, settled_window
from harness.pipeline.evidence.chosen_prices import prices_chosen
from harness.pipeline.evidence.named_prices import NamedPrices, named_prices, words_so_far
from harness.pipeline.evidence.spoken import names_other_money
from harness.pipeline.prices import USER_PRICES_SLOT_PREFIXES, source_unit
from harness.pipeline.surface.context import current_user_message
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import (
    PartNotResolvedError,
    engine_refusal,
    resolved_spec,
    unserved_cause,
)
from harness.pipeline.translation.mechanical import build_translation
from harness.pipeline.translation.referral import UnitRefused
from harness.pipeline.window_copy import EDIT_ARG
from harness.plan.model.decisions import Decision
from harness.plan.model.plan import (
    Plan,
    pins_moved,
    read_by_shares,
    share_ids,
    with_share_copies,
)
from harness.plan.model.requirements import (
    DatasetRequirement,
    MoneyShare,
    dataset_roots,
    divides_change,
)
from harness.plan.model.text import authored_text, authored_words
from harness.plan.search.alternatives import answered_part, settled_alternatives
from harness.plan.search.answer import block_source
from harness.plan.search.dataset_definition import (
    NO_HELD_CURRENCIES,
    HeldCurrencies,
    read_dataset_definition,
)
from harness.plan.search.part_reads import heading, prices_bound, unit_label
from harness.plan.state.held_plan import stored_source
from harness.plan.state.plan_slots import (
    EDITED_PRICES_SLOT,
    EDITED_PRICES_STATE_KEY,
    NO_SHARED_UNIT_REASON,
    PRICES_MOVED_SLOT,
    UNIT_REFUSED_REASON,
    UNITS_APART_REASON,
    WINDOWED_PINS_SLOT,
    WindowedPin,
    dataset_window,
    definition_unit_request,
    recorded_identity,
    requested_window,
    scope_unread,
    windowed_origins,
)
from harness.plan.state.slot import SessionState, Slot, view_of
from harness.plan.state.source_saves import save_read_sources
from harness.plan.state.standing import with_blocks
from harness.plan.terms.licence import closed_range
from harness.plan.terms.operations import JoinOperation, RetrieveOperation, Translation
from harness.plan.terms.workflow import SelectedSource
from harness.turn.budget import current_turn_budget
from harness.turn.slots.keys import (
    ORCHESTRATOR_PRICE_DECISIONS_SLOT,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_SEARCHES_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
)
from harness.turn.slots.units import (
    PartMoney,
    ShownMoney,
    choosing_money,
    decide_price,
    held_currency_offers,
    hold_unshown,
    keep_price_decision,
    last_money,
    last_seen,
    own_block,
    price_decision,
    price_decision_order,
    prices_before_decisions,
    read_price_decision,
    record_unit_default,
    resolve_part,
    spec_price_decision,
    unit_defaults,
    user_prices,
)
from harness.wire.units import UnitChoice, UnitPrices

logger = logging.getLogger(__name__)

# The part's spec_id, then `_link_key`, to `{"spec_id", "link"}`, or to `None` for a series
# `get_data` refused as not held or stale.
PRICE_SERIES_KEY = "orchestrator:price_series"
PRICE_SERIES_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(PRICE_SERIES_KEY, load=view_of)

# The arguments, and the seconds the call may take (`None` for no bound).
GetData = Callable[[dict[str, Any], float | None], Awaitable[dict[str, Any]]]
# The result of a read this turn that retrieved what these arguments would. The second argument is
# the block the same-data key reads, `None` for a series.
AnsweredEarlier = Callable[[dict[str, Any], Mapping[str, Any] | None], Any]
BlockOf = Callable[[str], Mapping[str, Any] | None]

_NAMED_UNIT = "The fetch named its unit, so every fetch of it this turn is served as searched."


@dataclass(frozen=True)
class Gated:
    """How the gate read a part. It has one of `data`, `replayed`, `refusal` (the part's, with no
    call made) and `error`. `served` is `None` for the part as asked.
    """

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
    """`code` is `None` for a resolve Search refused or a call that raised."""

    reason: str
    code: str | None = None
    retryable: bool = False
    fetched: bool = True
    refused: dict[str, Any] | None = None
    sent: dict[str, Any] | None = None
    served: Served | None = None


@dataclass(frozen=True)
class _SeriesServed:
    args: dict[str, Any]
    served: Served
    data: dict[str, Any] | None = None
    replayed: Any = None


@dataclass(frozen=True)
class PartRead:
    """What a reader knows of one read of a part."""

    spec_id: str
    block: Mapping[str, Any] | None = None
    source: SelectedSource | None = None
    scope: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Unread:
    """A part with no block, and no identity from a plan read's source: read as asked."""


@dataclass(frozen=True)
class AsSearched:
    """A first read that decides the part `default_refused`, in `unit`."""

    unit: UnitChoice | None
    reason: str


@dataclass(frozen=True)
class Open:
    """A first read whose prices are the harness's to choose."""

    wanted: PriceDefault


@dataclass(frozen=True)
class Fixed:
    """A part whose prices no read of it chooses. It records nothing."""

    unit: UnitChoice | None


@dataclass(frozen=True)
class SourceOnly:
    """A part a plan read knows only by its `source`, so that no read of it can choose its prices."""

    unit: UnitChoice | None


type Verdict = Unread | AsSearched | Open | Fixed | SourceOnly


@dataclass(frozen=True)
class PartUnit:
    """`wanted` is the default the first read would take with any unit its scope names left out."""

    part: Part
    decision: dict[str, Any] | None
    held_under: str | None
    verdict: Verdict
    wanted: PriceDefault | NoPriceDefault | None


def first_read(
    part: Part,
    read: PartRead,
    *,
    readable: bool = True,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> tuple[Verdict, PriceDefault | NoPriceDefault | None]:
    """The verdict of a first read of `part`, defined once for every reader, and its default."""
    if part.block is None:
        if read.source is None or not part.key.startswith("part_"):
            return Unread(), None
        return SourceOnly(source_served_unit(read.source)), None
    block = part.block
    wanted = price_wanted(
        block=block, scope=_without_unit(read.scope), readable=readable, currencies=currencies
    )
    if not _open(wanted):
        return Fixed(served_unit(block)), wanted
    if _names_unit(read.scope):
        return AsSearched(_scope_unit(read.scope) or served_unit(block), _NAMED_UNIT), wanted
    if isinstance(wanted, PriceDefault):
        return Open(wanted), wanted
    reason = single_period_reason(block, currencies=currencies)
    return AsSearched(served_unit(block), reason), wanted


def part_unit(state: SessionState, read: PartRead, *, readable: bool = True) -> PartUnit:
    """The unit the conversation reads the part in, for every reader of it."""
    part = resolve_part(state, read.spec_id, block=read.block, source=read.source)
    keys = [part.key, part.spec_id, *((read.source.spec_id,) if read.source else ())]
    held = read_price_decision(state, keys)
    currencies = held_currency_offers(state)
    verdict, wanted = first_read(part, read, readable=readable, currencies=currencies)
    decision, held_under = held if held is not None else (None, None)
    return PartUnit(part, decision, held_under, verdict, wanted)


def may_record(state: SessionState, *, decides: bool) -> bool:
    return decides and not prices_before_decisions(state)


def source_served_unit(source: SelectedSource) -> UnitChoice | None:
    reading = source_unit(source)
    try:
        return UnitChoice.model_validate(
            {"currency": reading.currency, "prices": reading.prices, "base_year": reading.base_year}
        )
    except ValidationError:
        return None


def turn_time_left() -> float | None:
    budget = current_turn_budget.get()
    return budget.wall_left() if budget is not None else None


def gate_scope(args: Mapping[str, Any]) -> dict[str, Any] | None:
    """What `get_data` arguments ask for, as a scope. A fetch's edit gives its facets too, since a
    series in another unit must bind them beside its unit.
    """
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
    if scope is None:
        return None
    facets = {axis: facet for axis, facet in (scope.get("facets") or {}).items() if axis != "unit"}
    kept = {member: value for member, value in scope.items() if member != "facets"}
    return {**kept, **({"facets": facets} if facets else {})}


def _names_unit(scope: Mapping[str, Any] | None) -> bool:
    return "unit" in ((scope or {}).get("facets") or {})


def _scope_unit(scope: Mapping[str, Any] | None) -> UnitChoice | None:
    """`None` when `scope` names no unit the harness reads."""
    facet = ((scope or {}).get("facets") or {}).get("unit")
    return ref_unit(facet.get("ref") if isinstance(facet, Mapping) else facet)


def price_wanted(
    *,
    block: Mapping[str, Any] | None,
    scope: Mapping[str, Any] | None,
    readable: bool = True,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> PriceDefault | NoPriceDefault | None:
    """The default a read over `scope` would take. `None` where Search is not `readable`."""
    if not readable or not block:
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
    """Whether the read would default, or covers one period of data that would."""
    return isinstance(wanted, PriceDefault) or (
        isinstance(wanted, NoPriceDefault) and wanted.reason == "single_period"
    )


def _unit(decision: Mapping[str, Any]) -> UnitChoice | None:
    try:
        return UnitChoice.model_validate(decision["unit"]) if decision.get("unit") else None
    except ValidationError:
        return None


def single_period_reason(
    block: Mapping[str, Any], *, currencies: HeldCurrencies = NO_HELD_CURRENCIES
) -> str:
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
    words = (
        unit_phrase(unit, unit_offer([block], currencies=currencies) if block else None)
        if unit is not None
        else "the unit decided for it"
    )
    retry = RetryMode.RETRY_AFTER_DELAY if retryable else RetryMode.DO_NOT_RETRY
    way_on = "Fetch it over the scope an earlier fetch used, or answer without it."
    if retryable:
        way_on = "Asking again may help: make the same fetch once more, or answer without it."
    return {
        "spec_id": spec_id,
        "refusal": f"This data is served in {words} in this conversation, and it could not be "
        f"fetched in them over this scope: {reason.rstrip('.')}. {way_on}",
        "code": HarnessCode.UNIT_NOT_SERVED.value,
        "retry_mode": retry.value,
    }


def unit_kept(
    spec_id: str,
    block: Mapping[str, Any] | None,
    unit: UnitChoice,
    asked: UnitChoice | None,
    *,
    said: str | None,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> dict[str, Any]:
    offer = unit_offer([block], currencies=currencies) if block else None
    kept = unit_phrase(unit, offer)
    if asked is None:
        told = (
            f"This conversation keeps this data in {kept}, and the unit this scope names could "
            "not be read. Its prices change when the user asks for the figures in others, or "
            "picks them with Change unit in the card's menu."
        )
    else:
        told = f"This conversation keeps this data in {kept}, so it was not read in another unit."
    if asked is not None and offer is not None and offered_unit_refusal(offer, asked) is None:
        way = "Change unit in the card's menu"
        if said is not None:
            way = f'asking for the figures "{said}" or using {way}'
        told += (
            f" The data can be shown in {unit_phrase(asked, offer)}. Tell the user that the "
            f"prices were kept, and that {way} switches them."
        )
    return {
        "spec_id": spec_id,
        "refusal": f"{told} A fetch that names no unit reads it in {kept}.",
        "code": HarnessCode.UNIT_NOT_SERVED.value,
        "retry_mode": RetryMode.DO_NOT_RETRY.value,
    }


def _wanted_link(part: str, scope: Mapping[str, Any] | None, unit: UnitChoice) -> dict[str, Any]:
    return {
        "part": part,
        "unit": unit.model_dump(mode="json", exclude_none=True),
        "facets": ref_facets((scope or {}).get("facets")),
    }


def _link_key(link: Mapping[str, Any]) -> str:
    """The unit and facets a series was resolved with, so that a decision on another unit never
    finds the series of the first.
    """
    return json.dumps({key: link.get(key) for key in ("unit", "facets")}, sort_keys=True)


# What a source moved to a series keeps. The rest comes from the series' block.
_DISCOVERED_FIELDS = (
    "searched_as",
    "entities",
    "groups",
    "entity_refs",
    "bound_refs",
    "left_out_nodes",
    "code_paths",
    "leaf_codes",
)


async def moved_source(source: SelectedSource, series_block: Mapping[str, Any]) -> SelectedSource:
    """`source` moved to the series of `series_block`. Raises `ValueError` if that is not readable."""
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
    """A plan's retrieval of a part, or a fetch's of one alone, which has no `selected` source.
    `measure` is the requirement's words for what is read.
    """

    id: str
    selected: SelectedSource | None
    unit: PartUnit
    stated: UnitChoice | None = None
    picked: bool = False
    pin: str | None = None
    measure: str = ""

    @property
    def source(self) -> SelectedSource:
        assert self.selected is not None, "a fetch of one part has no selected source"
        return self.selected

    @property
    def part(self) -> Part:
        return self.unit.part

    @property
    def spec_ids(self) -> tuple[str, ...]:
        return (self.part.spec_id, *(() if self.selected is None else (self.selected.spec_id,)))

    @property
    def block(self) -> Mapping[str, Any] | None:
        return self.unit.part.block


# A key takes the most restrictive verdict of its unstated reads, in this order.
_RESTRICTIVE = (AsSearched, SourceOnly, Fixed, Unread, Open)


@dataclass
class _KeyUnit:
    """The one unit every unstated read of a part is read in.

    `rank` is the decision's place in the order the conversation made them. `on_record` is the
    decision the conversation has, which later words of the user replace. `share` marks reads only
    shares in current prices are worked out from, which decide nothing.
    """

    reads: list[_PlanRead]
    keys: tuple[str, ...]
    decision: dict[str, Any] | None
    rank: int
    verdict: Verdict
    searched: UnitChoice | None
    edited: UnitChoice | None = None
    unit: UnitChoice | None = None
    beside: str | None = None
    on_record: dict[str, Any] | None = None
    share: bool = False

    @property
    def unstated(self) -> list[_PlanRead]:
        return [read for read in self.reads if read.stated is None]

    @property
    def source(self) -> str | None:
        return (self.decision or {}).get("source")

    @property
    def held(self) -> UnitChoice | None:
        """For a `default_refused` decision, the searched unit."""
        if self.decision is None:
            return None
        return self.searched if self.source == "default_refused" else _unit(self.decision)

    @property
    def worded(self) -> UnitChoice | None:
        """The unit the question's words fixed for this part alone, as "nominal GDP" does."""
        bound = any(prices_bound(read.block) for read in self.unstated)
        return self.searched if bound and self.held in (None, self.searched) else None

    @property
    def picked(self) -> UnitChoice | None:
        return self.held if self.source == "user" else None

    @property
    def governing(self) -> list[UnitChoice]:
        """The units the user chose that every other amount of the plan follows. Words that fix the
        prices of one dataset govern that dataset alone.
        """
        stated = [read.stated for read in self.reads if read.stated is not None and read.picked]
        picked = self.picked if self.worded is None else None
        return stated + [picked for _ in self.unstated[:1] if picked is not None]

    @property
    def chosen(self) -> list[tuple[UnitChoice, _PlanRead]]:
        stated = [(read.stated, read) for read in self.reads if read.stated is not None]
        picked = self.picked
        return stated + [(picked, read) for read in self.unstated[:1] if picked is not None]

    @property
    def undecidable(self) -> bool:
        known = self.decision is not None or not self.unstated
        return not known and isinstance(self.verdict, Unread)


@dataclass(frozen=True)
class UnitNotServed:
    """A retrieval that cannot be read in one unit with the rest of its part's reads. `not_issued`
    means the planner entry had no time left to call Search or data-mcp. `told` is what a decline
    tells the reader, for a refusal that asking again does not settle.
    """

    requirement_id: str
    reason: str
    partners: tuple[str, ...] = ()
    retryable: bool = False
    not_issued: bool = False
    told: UnitRefused | None = None


@dataclass(frozen=True)
class PricedPlan:
    """A series the plan states as a dataset is pinned as itself, with no copy, and its block is
    kept as `found`, so that a later round reads the pin as one on record.
    """

    plan: Plan
    translation: Translation
    discovered: dict[str, SelectedSource]
    decisions: Mapping[str, dict[str, Any]] = field(default_factory=dict)
    copies: tuple[WindowedPin, ...] = ()
    series: tuple[Served, ...] = ()
    found: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    repriced: tuple[str, ...] = ()
    assumed: Mapping[str, tuple[tuple[str, ...], dict[str, Any] | None]] = field(
        default_factory=dict
    )
    reads: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def moved(self, state: SessionState) -> list[str]:
        """The requirements whose part was decided otherwise since pricing read it, as by a fetch."""
        return [
            requirement_id
            for key, (keys, decision) in self.assumed.items()
            if (held[0] if (held := read_price_decision(state, keys)) else None) != decision
            for requirement_id in self.reads.get(key, ())
        ]

    def keep(self, state: SessionState, plan: Plan) -> None:
        """Write the decisions, and keep each series and the windowed copies the recorded `plan`
        pins.
        """
        for key, (keys, decision) in self.assumed.items():
            held = read_price_decision(state, keys) if decision is not None else None
            if held is not None and held[1] != key:
                keep_price_decision(state, key, held[0])
        before = {key: price_decision(state, key) or {} for key in self.decisions}
        for key, decision in self.decisions.items():
            keep_price_decision(state, key, decision)
        hold_unshown(
            state,
            [
                key
                for key, decision in self.decisions.items()
                if decision["source"] == "default" and before[key].get("unit") != decision["unit"]
            ],
        )
        if self.repriced or PRICES_MOVED_SLOT.read(state):
            PRICES_MOVED_SLOT.write(state, list(self.repriced))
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


_SOURCE_ONLY = (
    "A plan read this data as Search found it, with no record of its prices, so every "
    "fetch of it this turn is served as searched."
)


_STATED_ONLY = (
    "A plan read this data only in the unit it stated, so every fetch of it this turn "
    "is served as searched."
)


def _origin(state: SessionState, spec_id: str) -> str:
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
) -> _PlanRead:
    pin = requirement.source_spec_id
    spec_id = _origin(state, origins.get(pin, pin) if pin is not None else source.spec_id)
    window = identity_window(source.identity or {})
    scope = {"window": window} if window is not None else None
    read = PartRead(spec_id, source=source, scope=scope)
    return _PlanRead(
        requirement.id,
        source,
        part_unit(state, read),
        _stated_unit(requirement),
        picked=any(s.startswith(USER_PRICES_SLOT_PREFIXES) for s in requirement.decision_ids),
        pin=pin,
        measure=requirement.measure,
    )


def _searched(reads: Sequence[_PlanRead]) -> UnitChoice | None:
    """A key's searched unit, which a stated read's source never supplies."""
    unstated = [read for read in reads if read.stated is None]
    for read in unstated:
        if read.block:
            return served_unit(read.block)
    first = unstated[0].selected if unstated else None
    return None if first is None else source_served_unit(first)


def _own_unit(state: SessionState, read: _PlanRead) -> UnitChoice | None:
    block = own_block(state, read.source.spec_id)
    return served_unit(block) if block else source_served_unit(read.source)


def plan_prices(state: SessionState, plan: Plan | None) -> dict[str, dict[str, Any]]:
    """The unit an edited `plan` reads each part of money in, by part key and spec_id. What only a
    share reads is left out.
    """
    if plan is None:
        return {}
    shares = read_by_shares(plan)
    origins = windowed_origins(state)
    units: dict[str, dict[str, Any]] = {}
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.id in shares:
            continue
        source = stored_source(plan, requirement.id)
        if source is None:
            continue
        unit = _stated_unit(requirement) or source_served_unit(source)
        if unit is None:
            continue
        pin = requirement.source_spec_id
        spec_id = _origin(state, origins.get(pin, pin) if pin is not None else source.spec_id)
        part = resolve_part(state, spec_id, source=source)
        read_in = unit.model_dump(mode="json", exclude_none=True)
        units |= dict.fromkeys((part.key, spec_id, source.spec_id), read_in)
    return units


def plan_money(state: SessionState, plan: Plan, stopped: Container[str]) -> list[PartMoney]:
    """The money the answers of a plan that ran are in. What only a share reads is left out, since
    its prices are no choice for any other figure.
    """
    if plan.translation is None:
        return []
    shares = read_by_shares(plan)
    units = {
        requirement.id: (requirement, source, unit)
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
        and requirement.id not in shares
        and (source := stored_source(plan, requirement.id)) is not None
        and (unit := source_served_unit(source)) is not None
    }
    operations = {operation.id: operation for operation in plan.translation.operations}
    ran = [step for step in plan.translation.terminal if step not in stopped]
    read = {each for step in ran for each in money_read(operations, step, money=units)}
    taken = not read
    if taken:
        read = {each for step in ran for each in money_taken(operations, step, money=units)}
    origins = windowed_origins(state)
    money = []
    for requirement, source, unit in (units[each] for each in units if each in read):
        pin = requirement.source_spec_id
        spec_id = _origin(state, origins.get(pin, pin) if pin is not None else source.spec_id)
        window = identity_window(source.identity or {})
        shown = _shown_money(
            state,
            resolve_part(state, spec_id, source=source),
            spec_id,
            unit,
            window=window,
            stated=requirement.unit is not None,
        )
        if taken:
            shown = shown._replace(shown=ShownMoney(unit=unit, taken=True))
        money.append(shown)
    return money


def fetched_money(
    state: SessionState, gated: Gated, spec_id: str, block: Mapping[str, Any] | None
) -> list[PartMoney]:
    scope = gate_scope(gated.args)
    if gated.served is not None:
        unit = UnitChoice.model_validate(gated.served.link["unit"])
    elif _names_unit(scope):
        unit = _scope_unit(scope)
    else:
        unit = served_unit(block) if block else None
    if unit is None:
        return []
    part = resolve_part(state, spec_id, block=block)
    window = (scope or {}).get("window")
    return [_shown_money(state, part, spec_id, unit, window=window, stated=_names_unit(scope))]


def moved_prices(state: SessionState, money: Sequence[PartMoney]) -> tuple[str, ...]:
    """What the reader is told where new figures are in other prices than they last saw in an
    earlier turn, or are in current prices though another unit is the part's default.
    """
    money = [each for each in money if not each.shown.taken]
    last = last_seen(state)
    before = [each.unit for each in last]
    fallen = [(each, unit) for each in money if (unit := _fallen_back(state, each)) is not None]
    moved = [each for each in money if before and each.shown.unit not in before]
    currencies = held_currency_offers(state)

    def words(units: Iterable[tuple[UnitChoice, PartMoney]]) -> str:
        named: dict[str, str] = {}
        for unit, of in units:
            block = of.part.block
            offer = unit_offer([block], currencies=currencies) if block else None
            said = unit_phrase(unit, offer)
            if said != unit_phrase(unit) or unit.model_dump_json() not in named:
                named[unit.model_dump_json()] = said
        return " and ".join(named.values())

    def said(of: Sequence[PartMoney], rest: str = "") -> str:
        figures = "These figures are" if len(of) == len(money) else "Some of these figures are"
        return f"{figures} in {words((each.shown.unit, each) for each in of)}{rest}."

    def because(told: str, of: Sequence[PartMoney]) -> str:
        return " ".join(filter(None, [told, _why_moved(state, of, money, last)]))

    fell = [each for each, _ in fallen]
    changed = [each for each in money if each in moved or each in fell]
    kept = [each for each in money if before and each not in changed and _by_rule(state, each)]
    which = "some of the last ones shown were" if len(before) > 1 else "the last ones shown were"
    earlier = "the last calculation took its amounts" if last and last[0].taken else which
    as_before = [said(kept, f", as {earlier}")] if kept else []
    if len(before) == 1 and changed and changed == moved:
        rest = f", while {earlier} in {words([(before[0], moved[0])])}"
        return (because(said(moved, rest), moved), *as_before)
    by_default = words((unit, each) for each, unit in fallen)
    others = [each for each in moved if each not in fell]
    return (
        *(
            [because(said(fell, f", not the {by_default} this data is read in by default"), fell)]
            if fell
            else []
        ),
        *([because(said(others), others)] if others else []),
        *as_before,
    )


def lacked_prices(state: SessionState, money: Sequence[PartMoney]) -> tuple[str, ...]:
    """What the reader is told where `money` is not in the prices they named last. Prices named in
    an earlier turn are mentioned only where the figures differ from those last seen.
    """
    currencies = held_currency_offers(state)
    seen = [each.unit for each in last_seen(state)]
    lacking: dict[str, dict[str, None]] = {}
    for each in money:
        unit, block = each.shown.unit, each.part.block
        named = prices_asked(state, each.part)
        if named is None or each.shown.taken or not block or _named(named, unit):
            continue
        if not named.now and unit in seen:
            continue
        asked = _asked_units(named, unit.currency)
        offer = unit_offer([block], currencies=currencies)
        served = [
            one
            for one in asked
            if one == served_unit(block)
            or (offer is not None and offered_unit_refusal(offer, one) is None)
        ]
        if served or (
            not asked
            and constant_unit([block], currency=unit.currency, currencies=currencies) is not None
        ):
            continue
        prices = f"{asked[0].prices.value} {asked[0].base_year or ''}".strip() if asked else None
        lacking.setdefault(prices or "constant", {})[heading(block) or "this data"] = None
    return tuple(
        f"You asked for {prices} prices, which are not published for: {'; '.join(figures)}."
        for prices, figures in lacking.items()
    )


def _by_rule(state: SessionState, money: PartMoney) -> bool:
    """Whether the harness's rule, and not the user, the read, its search or an edited plan, chose
    the unit.
    """
    unit, part = money.shown.unit, money.part
    held = price_decision(state, part.key, part.spec_id) or {}
    named = prices_asked(state)
    return not (
        held.get("source") == "user"
        or (named is not None and named.names(unit.prices.value))
        or money.stated
        or prices_bound(part.block)
        or _edited_unit(state, part.key) == unit
    )


_CHOSEN_PRICES = "You chose these prices."
_TREND_PRICES = "They cover several years, which are shown in constant prices by default."


def _why_moved(
    state: SessionState,
    moved: Sequence[PartMoney],
    money: Sequence[PartMoney],
    last: Sequence[ShownMoney],
) -> str | None:
    """Why `moved` is in other prices than `last`, where only one rule can have decided it. `None`
    wherever another rule of `_plan_basis` and `_solved` could have.
    """
    units = [each.shown.unit for each in moved]
    named = prices_asked(state)

    def chosen(unit: UnitChoice) -> bool:
        if named is not None and named.names(unit.prices.value):
            return True
        of = [each.part for each in money if each.shown.unit == unit]
        held = [price_decision(state, part.key, part.spec_id) or {} for part in of]
        return any(each.get("source") == "user" and _unit(each) == unit for each in held)

    if all(chosen(unit) for unit in units):
        return _CHOSEN_PRICES
    shown = [*last, *(each for each in last_money(state) if each.unit not in units)]
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("price_decisions") or {}
    this_turn = ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state)
    held = [
        *(_unit(each) for each in earlier.values()),
        *(_unit(each) for each in this_turn.values() if each.get("source") == "user"),
        *map(UnitChoice.model_validate, EDITED_PRICES_SLOT.read(state).values()),
    ]
    by_trend = (
        bool(shown)
        and all(each.by_default and each.unit.prices is UnitPrices.CURRENT for each in shown)
        and all(each.trend and each.shown.unit.prices is UnitPrices.CONSTANT for each in moved)
        and all(_by_rule(state, each) for each in money if each.shown.unit in units)
        and not any(unit in units for unit in held)
    )
    return _TREND_PRICES if by_trend else None


def _fallen_back(state: SessionState, money: PartMoney) -> UnitChoice | None:
    """The part's default unit, where its figures are in current prices and no read stated them."""
    if money.stated or money.shown.unit.prices is not UnitPrices.CURRENT:
        return None
    held = price_decision(state, money.part.key, money.part.spec_id) or {}
    unit = _unit(held) if held.get("source") == "default" else None
    return unit if unit != money.shown.unit else None


def edited_money(
    state: SessionState, read: PartRead, unit: UnitChoice, years: tuple[int, int] | None
) -> PartMoney:
    part = resolve_part(state, read.spec_id, block=read.block)
    window = years and {"kind": "range", "start_year": years[0], "end_year": years[1]}
    return _shown_money(state, part, read.spec_id, unit, window=window, stated=False)


def _shown_money(
    state: SessionState,
    part: Part,
    spec_id: str,
    unit: UnitChoice,
    *,
    window: Mapping[str, Any] | None,
    stated: bool,
) -> PartMoney:
    """`unit` as an answer showed `part` in. It is `by_default` only where neither the user nor the
    read named the prices, and no earlier choice or trend brought them over.
    """
    scope = {"window": window} if window is not None else None
    wanted = price_wanted(block=part.block, scope=scope, currencies=held_currency_offers(state))
    chosen = (spec_price_decision(state, spec_id) or {}).get("source") == "user"
    named = prices_asked(state)
    chosen = chosen or (named is not None and _named(named, unit))
    carried = any(each.unit == unit and not each.by_default for each in last_money(state))
    by_default = (
        unit.prices is UnitPrices.CURRENT
        and _open(wanted)
        and not (chosen or stated or carried or prices_bound(part.block))
    )
    shown = ShownMoney(unit=unit, by_default=by_default)
    return PartMoney(part, shown, stated=stated, trend=isinstance(wanted, PriceDefault))


def _edited_unit(state: SessionState, key: str) -> UnitChoice | None:
    held = EDITED_PRICES_SLOT.read(state).get(key)
    return UnitChoice.model_validate(held) if held is not None else None


def _stated_unit(requirement: DatasetRequirement) -> UnitChoice | None:
    if requirement.unit is None:
        return None
    return UnitChoice.model_validate(requirement.unit.model_dump(mode="json"))


def _for_shares(
    reads: Sequence[_PlanRead], shares: Collection[str]
) -> tuple[list[_PlanRead], dict[str, _KeyUnit]]:
    """`reads` less those only shares are worked out from, and these under separate keys. A share is
    in current prices whatever its amounts are asked in.
    """
    amounts: list[_PlanRead] = []
    by_key: dict[str, list[_PlanRead]] = {}
    for read in reads:
        if read.id in shares:
            by_key.setdefault(f"{read.part.key}|share", []).append(replace(read, stated=None))
        else:
            amounts.append(read)
    return amounts, {
        key: _KeyUnit(
            of_part,
            (),
            None,
            0,
            _most_restrictive([read.unit.verdict for read in of_part]),
            _searched(of_part),
            share=True,
        )
        for key, of_part in by_key.items()
    }


def _key_units(
    state: SessionState,
    reads: Sequence[_PlanRead],
    named: NamedPrices | None,
    *,
    shares: Collection[str] = (),
) -> dict[str, _KeyUnit] | UnitNotServed:
    reads, of_shares = _for_shares(reads, shares)
    by_key: dict[str, list[_PlanRead]] = {}
    for read in reads:
        by_key.setdefault(read.part.key, []).append(read)
    order = price_decision_order(state)
    keyed: dict[str, _KeyUnit] = {}
    for key, of_part in by_key.items():
        unstated = [read for read in of_part if read.stated is None]
        spec_ids = (spec_id for read in of_part for spec_id in read.spec_ids)
        keys = tuple(dict.fromkeys((key, *spec_ids)))
        held = read_price_decision(state, keys)
        entry = keyed[key] = _KeyUnit(
            of_part,
            keys,
            held[0] if held else None,
            order.index(held[1]) if held else len(order),
            _most_restrictive([read.unit.verdict for read in unstated]),
            _searched(of_part),
            next((unit for spec in keys if (unit := _edited_unit(state, spec))), None),
            on_record=held[0] if held else None,
        )
        if entry.source in ("default", "user") and entry.held is None and unstated:
            requirement_id = unstated[0].id
            return UnitNotServed(
                requirement_id,
                f"requirement {requirement_id!r} reads data the conversation decided to "
                "read in a unit that cannot be read",
            )
    _by_the_newest_words(keyed.values(), named, held_currency_offers(state))
    return keyed | of_shares


def _by_the_newest_words(
    entries: Iterable[_KeyUnit], named: NamedPrices | None, currencies: HeldCurrencies
) -> None:
    """Replace each price choice of the user that is older than the prices they `named`, where every
    amount without a later pick offers those.
    """
    if named is None:
        return
    older: list[_KeyUnit] = []
    free: list[_KeyUnit] = []
    for entry in entries:
        if not entry.unstated or entry.searched is None:
            continue
        worded = entry.worded
        if entry.source == "user":
            replaced = named.replace(entry.decision or {})
        else:
            replaced = named.now and worded is not None and not _named(named, worded)
        if replaced:
            older.append(entry)
        if replaced or entry.source != "user":
            free.append(entry)
    units = {id(entry): _named_unit(named, [entry], currencies) for entry in free}
    offered = {key: unit for key, unit in units.items() if unit is not None}
    if len(offered) < len(units):
        return
    for entry in older:
        entry.decision = decided(offered[id(entry)], source="user", after=named.at)


def _named(named: NamedPrices, unit: UnitChoice) -> bool:
    return named.names(unit.prices.value, unit.base_year if named.said.years else None)


def _record(key: str, entry: _KeyUnit) -> dict[str, Any] | None:
    """The decision the plan records on `entry`'s part, so that every later read takes the same
    unit. What only a share reads records none, since current prices serve that result alone.
    """
    if entry.share:
        return None
    if entry.source in ("default", "user") or entry.undecidable:
        return entry.decision if entry.decision is not entry.on_record else None
    if not entry.unstated:
        return _stated_record(key, entry)
    if entry.unit is None:
        return None
    if entry.unit != entry.searched:
        return decided(entry.unit, source="default")
    return _searched_record(entry.unit, entry.verdict) if entry.decision is None else None


def _stated_record(key: str, entry: _KeyUnit) -> dict[str, Any] | None:
    first = _most_restrictive([read.unit.verdict for read in entry.reads])
    if entry.decision or not (key.startswith("part_") and isinstance(first, Open | AsSearched)):
        return None
    stated = _shared([read.stated for read in entry.reads])
    return decided(stated[0] if stated else None, source="default_refused", reason=_STATED_ONLY)


def _searched_record(unit: UnitChoice, verdict: Verdict) -> dict[str, Any] | None:
    match verdict:
        case Open():
            return decided(unit, source="default")
        case AsSearched(reason=reason):
            return decided(unit, source="default_refused", reason=reason)
        case SourceOnly():
            return decided(unit, source="default_refused", reason=_SOURCE_ONLY)
        case _:
            return None


def _repriced(keyed: Mapping[str, _KeyUnit], currencies: HeldCurrencies) -> tuple[str, ...]:
    """What the reader is told of the units the plan moves figures out of, except one the user
    picked.
    """
    moved: dict[tuple[str, str], list[_KeyUnit]] = {}
    kept = False
    for entry in keyed.values():
        if entry.edited is None or entry.unit is None or not entry.unstated:
            continue
        if entry.unit == entry.edited or entry.picked is not None:
            kept = True
            continue
        block = entry.unstated[0].block
        offer = unit_offer([block], currencies=currencies) if block else None
        words = (unit_phrase(entry.edited, offer), unit_phrase(entry.unit, offer))
        moved.setdefault(words, []).append(entry)

    def figures(entries: Sequence[_KeyUnit]) -> str:
        if not kept and len(moved) == 1:
            return "the figures"
        names = dict.fromkeys(entry.unstated[0].measure for entry in entries)
        return f"the figures for {' and '.join(names)}"

    return tuple(
        f"The change to the plan moved {figures(entries)} from {before} to {after}."
        for (before, after), entries in moved.items()
    )


def _most_restrictive(verdicts: Sequence[Verdict]) -> Verdict:
    return next((v for kind in _RESTRICTIVE for v in verdicts if isinstance(v, kind)), Unread())


def _groups(
    combined: Sequence[Container[str]], keyed: Mapping[str, _KeyUnit]
) -> list[list[tuple[str, _PlanRead]]]:
    by_requirement = {read.id: (key, read) for key, entry in keyed.items() for read in entry.reads}
    return [[by_requirement[i] for i in by_requirement if i in group] for group in combined]


type _Members = list[tuple[str, _PlanRead]]


class _Basis(NamedTuple):
    """Whether the user `chose` the unit for data of the plan, and whether their message `named` its
    prices.
    """

    unit: UnitChoice
    chosen: bool
    named: bool = False


def _prevailing(units: Sequence[tuple[int, UnitChoice]]) -> UnitChoice:
    """Constant prices before current ones, then the latest decided."""
    return max(units, key=lambda held: (held[1].prices is UnitPrices.CONSTANT, held[0]))[1]


def _current(entries: Sequence[_KeyUnit]) -> UnitChoice | None:
    codes = [entry.searched.currency for entry in entries if entry.searched is not None]
    if not codes:
        return None
    return UnitChoice(currency="USD" if "USD" in codes else codes[0], prices=UnitPrices.CURRENT)


def _offers(entry: _KeyUnit, unit: UnitChoice, currencies: HeldCurrencies) -> bool:
    if unit == entry.searched:
        return True
    block = entry.unstated[0].block
    offer = unit_offer([block], currencies=currencies) if block else None
    return offer is not None and offered_unit_refusal(offer, unit) is None


def _followed(last: Sequence[ShownMoney]) -> ShownMoney | None:
    if not last:
        return None
    unit = _prevailing([(rank, each.unit) for rank, each in enumerate(last)])
    return next(each for each in last if each.unit == unit)


def prices_asked(state: SessionState, part: Part | None = None) -> NamedPrices | None:
    """The prices the user's newest words name for the money of the turn, or for `part`, whose later
    pick wins over them. This turn's message may name those of one amount, and then gives none to
    the others.
    """
    named = named_prices()
    if named is None:
        return None
    held = (price_decision(state, part.key, part.spec_id) if part else None) or {}
    if held.get("source") == "user" and not named.later_than(held):
        return None
    if not named.now:
        return named
    for reading in ORCHESTRATOR_SEARCHES_SLOT.read(state):
        block = own_block(state, str(reading["spec_id"])) if reading.get("spec_id") else None
        unit = served_unit(block) if block and prices_bound(block) else None
        if unit is not None and _named(named, unit):
            return None
    return named


def _asked_units(named: NamedPrices, currency: str) -> list[UnitChoice]:
    if not named.names("constant"):
        return [UnitChoice(currency=currency, prices=UnitPrices.CURRENT)]
    if named.said.current:
        return []
    return [
        UnitChoice(currency=currency, prices=UnitPrices.CONSTANT, base_year=year)
        for year in sorted(named.said.years, reverse=True)
    ]


def _named_unit(
    named: NamedPrices | None, entries: Sequence[_KeyUnit], currencies: HeldCurrencies
) -> UnitChoice | None:
    """The unit of the prices the user named that every one of `entries` offers. `None` where they
    named none or both, or where an amount lacks them.
    """
    current = _current(entries)
    free = [entry for entry in entries if entry.unstated]
    if named is None or current is None or not free:
        return None
    units: list[UnitChoice | None] = [*_asked_units(named, current.currency)]
    if named.names("constant") and not named.said.current:
        blocks = [block for entry in free if (block := entry.unstated[0].block)]
        units.append(constant_unit(blocks, currency=current.currency, currencies=currencies))
    return next(
        (
            unit
            for unit in units
            if unit is not None and all(_offers(entry, unit, currencies) for entry in free)
        ),
        None,
    )


def _wanted(entries: Sequence[_KeyUnit]) -> list[UnitChoice]:
    return [
        unit
        for entry in entries
        for read in entry.unstated
        if (unit := _trend_unit(entry, read)) is not None
    ]


def _trend_unit(entry: _KeyUnit, read: _PlanRead) -> UnitChoice | None:
    """`None` for one year, or where the part's prices are not the harness's to choose."""
    if isinstance(read.unit.verdict, Open):
        return read.unit.verdict.wanted.unit
    # The reason given for one year comes before this one, so these are several.
    closed = read.unit.wanted == NoPriceDefault("not_current_money")
    found = entry.searched
    constant = found is not None and found.prices is UnitPrices.CONSTANT
    return found if closed and constant else None


def _alone(state: SessionState, held: PartUnit, named: NamedPrices | None) -> _KeyUnit | None:
    spec_id = held.part.spec_id
    read = _PlanRead(spec_id, None, held)
    keyed = _key_units(state, [read], named)
    return None if isinstance(keyed, UnitNotServed) else next(iter(keyed.values()))


def _in_other_money(words: str | None, unit: UnitChoice | None) -> bool:
    """Whether the user's `words` name another currency than that of `unit`."""
    return unit is not None and names_other_money(words or "", unit.currency)


def _switching_words(state: SessionState, held: PartUnit, asked: UnitChoice | None) -> str | None:
    """The words that, sent by the user, switch the part to `asked`."""
    block = held.part.block
    if asked is None or not block:
        return None
    currencies = held_currency_offers(state)
    said = f"in {unit_phrase(asked, unit_offer([block], currencies=currencies))}"
    named = NamedPrices(prices_chosen(said), at=words_so_far(), now=True)
    entry = _alone(state, held, named)
    switched = None if entry is None else _named_unit(named, [entry], currencies)
    return said if switched == asked and not _in_other_money(said, asked) else None


def _take_the_newest_words(state: SessionState, held: PartUnit) -> bool:
    """Move the part to the prices the user named, where they replace its decision: an older choice
    of the user's, or a default when they were named in this turn's message. Returns whether it
    did.
    """
    named = prices_asked(state)
    entry = _alone(state, held, named)
    if entry is None or entry.held is None:
        return False
    unit = entry.held
    if entry.source == "default" and named is not None and named.now and not _named(named, unit):
        unit = _named_unit(named, [entry], held_currency_offers(state))
        if unit in (None, entry.held) or _in_other_money(current_user_message.get(), unit):
            return False
    elif entry.decision is entry.on_record:
        return False
    user_prices(state, [held.part.spec_id], unit)
    return True


def _fetch_unit(
    state: SessionState, held: PartUnit, named: NamedPrices | None
) -> UnitChoice | None:
    """The unit of a fetch's first read of a part, as in a plan reading it alone. A part searched in
    another currency than the last money shown keeps its currency.
    """
    entry = _alone(state, held, named)
    assert entry is not None, "an undecided part names no unreadable unit"
    if entry.searched is None or entry.worded is not None:
        return entry.searched
    currencies = held_currency_offers(state)
    basis = _plan_basis([entry], currencies, last_money(state), named)
    if basis is None:
        return entry.searched
    return next(
        (
            unit
            for unit in _alone_in(entry, basis, currencies)
            if unit == entry.edited or _offers(entry, unit, currencies)
        ),
        entry.searched,
    )


def hold_edited_unit(state: SessionState, read: PartRead, own: UnitChoice) -> None:
    """Keep the part in the unit the card draws for one card change, unless the user picked one for
    it. Prices named for other figures leave the card's as they are.
    """
    held = part_unit(state, read, readable=False)
    source = (held.decision or {}).get("source")
    if source == "user" and _unit(held.decision or {}) is not None:
        named = named_prices()
        if named is not None and named.replace(held.decision or {}):
            user_prices(state, [held.part.spec_id], own)
    if source == "user" or (source == "default" and _unit(held.decision or {}) is None):
        return
    EDITED_PRICES_SLOT.write(state, {held.part.key: own.model_dump(mode="json")})
    if (unit := _fetch_unit(state, held, None)) is not None:
        ORCHESTRATOR_PRICE_DECISIONS_SLOT.write(
            state,
            {
                **ORCHESTRATOR_PRICE_DECISIONS_SLOT.read(state),
                held.part.key: decided(unit, source="default"),
            },
        )


def _plan_basis(
    entries: Sequence[_KeyUnit],
    currencies: HeldCurrencies,
    last: Sequence[ShownMoney],
    named: NamedPrices | None,
) -> _Basis | None:
    """The one unit a plan, or a fetch of one part, reads its money in, `None` for none. In order:
    the unit the user chose, the prices they named last, the unit the edited plan reads, the unit
    the conversation has, and the unit of `last` or the default (`_open_basis`). The named prices
    count only where every amount whose search fixed none offers them.
    """
    if chosen := [(entry.rank, unit) for entry in entries for unit in entry.governing]:
        return _Basis(_prevailing(chosen), True)
    unworded = [entry for entry in entries if entry.worded is None]
    if (unit := _named_unit(named, unworded, currencies)) is not None:
        return _Basis(unit, False, named=True)
    for held in (
        [(entry.rank, entry.edited) for entry in unworded if entry.edited is not None],
        [(entry.rank, entry.held) for entry in unworded if entry.held is not None],
    ):
        if held:
            return _Basis(_prevailing(held), False)
    return _open_basis(entries, unworded, currencies, last)


def _open_basis(
    entries: Sequence[_KeyUnit],
    unworded: Sequence[_KeyUnit],
    currencies: HeldCurrencies,
    last: Sequence[ShownMoney],
) -> _Basis | None:
    """The unit of money nobody has decided yet: that of `last`, else the default of constant prices
    over several years and current ones otherwise. A `last` that was itself only a default gives
    way to constant prices.
    """
    current = _current(entries)
    if current is None:
        return None
    wanted = _wanted(entries)
    shown = _followed(last)
    if shown is not None and not (shown.by_default and wanted):
        free = [entry for entry in unworded if entry.unstated]
        if free and all(_offers(entry, shown.unit, currencies) for entry in free):
            return _Basis(shown.unit, False)
    if not wanted:
        return _Basis(current, False)
    blocks = [
        block
        for entry in entries
        if entry.unstated
        and (block := entry.unstated[0].block)
        and converts_both_bases(block, currencies=currencies)
    ]
    shared = constant_unit(blocks, currency=current.currency, currencies=currencies)
    return _Basis(shared or wanted[0], False)


def _alone_in(entry: _KeyUnit, basis: _Basis, currencies: HeldCurrencies) -> list[UnitChoice]:
    if entry.edited is not None and not (basis.chosen or basis.named):
        return [entry.edited, *_alone_in(replace(entry, edited=None), basis, currencies)]
    own = entry.held or entry.searched
    if own is None:
        return []
    if basis.chosen or own.currency == basis.unit.currency:
        return [basis.unit, own]
    if basis.unit.prices is UnitPrices.CURRENT:
        return [UnitChoice(currency=own.currency, prices=UnitPrices.CURRENT), own]
    block = entry.unstated[0].block
    constant = (
        constant_unit([block], currency=own.currency, currencies=currencies) if block else None
    )
    return [constant, own] if constant is not None else [own]


def _in_words(entries: Sequence[_KeyUnit]) -> list[UnitChoice]:
    units = [(entry.rank, unit) for entry in entries if (unit := entry.worded) is not None]
    if not units:
        return []
    best = _prevailing(units)
    return [best, *(unit for _, unit in units if unit != best)]


def _shared(units: Sequence[UnitChoice | None]) -> list[UnitChoice]:
    first = units[0] if units else None
    return [first] if first is not None and all(unit == first for unit in units) else []


type _Barred = dict[tuple[str, str], UnitNotServed]


def _first_served(
    ladder: Sequence[UnitChoice],
    members: Mapping[str, _KeyUnit],
    barred: _Barred,
    currencies: HeldCurrencies,
) -> UnitChoice | UnitNotServed:
    def reaches(entry: _KeyUnit, unit: UnitChoice) -> bool:
        block = entry.reads[0].block
        return (
            unit == entry.searched or not block or converts_both_bases(block, currencies=currencies)
        )

    left = [
        unit
        for unit in ladder
        if not any((key, unit.model_dump_json()) in barred for key in members)
    ]
    if not left:
        return [refusal for (key, _), refusal in barred.items() if key in members][-1]
    listed = [unit for unit in left if all(reaches(entry, unit) for entry in members.values())]
    return (listed or left)[0]


def _joined_keys(sets: Sequence[set[str]]) -> list[set[str]]:
    merged: list[set[str]] = []
    for keys in sets:
        touching = [other for other in merged if other & keys]
        merged = [other for other in merged if not other & keys]
        merged.append(keys.union(*touching))
    return merged


def _level_tables(
    tables: Sequence[_Members],
    grouped: Sequence[set[str]],
    keyed: Mapping[str, _KeyUnit],
    barred: _Barred,
    currencies: HeldCurrencies,
) -> None:
    """Move to current prices the amounts one table shows side by side in different prices, with
    those joined to them. All move, or none where one is not served in them or is in constant
    prices that the user or the plan chose.
    """
    unit_of = {
        key: unit
        for key, entry in keyed.items()
        if not entry.share and (unit := entry.unit or entry.searched) is not None
    }
    rows = [{key for key, _ in table if key in unit_of} for table in tables]
    for keys in _joined_keys([*grouped, *(row for row in rows if row)]):
        shown = [row for row in rows if row <= keys]
        if all(len({(unit_of[k].prices, unit_of[k].base_year) for k in row}) < 2 for row in shown):
            continue
        moved = {
            key: UnitChoice(currency=unit_of[key].currency, prices=UnitPrices.CURRENT)
            for key in keys
            if key in unit_of and unit_of[key].prices is not UnitPrices.CURRENT
        }
        if all(
            not keyed[key].chosen
            and keyed[key].worded is None
            and (key, unit.model_dump_json()) not in barred
            and _offers(keyed[key], unit, currencies)
            for key, unit in moved.items()
        ):
            for key, unit in moved.items():
                keyed[key].unit, keyed[key].beside = unit, None


def _solved(
    groups: Sequence[_Members],
    keyed: Mapping[str, _KeyUnit],
    barred: _Barred,
    *,
    tables: Sequence[_Members] = (),
    choosing: bool,
    currencies: HeldCurrencies,
    last: Sequence[ShownMoney],
    named: NamedPrices | None,
) -> UnitNotServed | None:
    """Settle the unit each part is read in. Parts an operation combines or a ratio of money divides
    are read in one unit, and one the user chose for them gives way to no other.

    What only shares and ratios of money read is in current prices: constant prices use a price
    index of each provider or country, so a share of them is another share.

    With `choosing` unset, in a conversation whose parts take no default, only the parts with a
    decision and those a share reads take a unit.
    """
    priced = {
        key: entry
        for key, entry in keyed.items()
        if not entry.share
        and (
            entry.held is not None
            or entry.chosen
            or (entry.searched is not None and not entry.undecidable)
        )
    }
    basis = _plan_basis(list(priced.values()), currencies, last, named)
    grouped = [{key for key, _ in group} for group in groups]
    for keys in _joined_keys([*grouped, *({key} for key in keyed)]):
        if shares := [keyed[key] for key in keyed if key in keys and keyed[key].share]:
            unit = _current(shares)
            for entry in shares:
                entry.unit = unit
            continue
        members = {key: entry for key, entry in priced.items() if key in keys}
        if not members or basis is None:
            continue
        entries = list(members.values())
        if not choosing:
            for entry in entries:
                entry.unit = entry.held
            continue
        chosen = {unit.model_dump_json(): (unit, read) for e in entries for unit, read in e.chosen}
        if len(chosen) > 1:
            for entry in entries:
                own = [entry] if entry.chosen else entries
                entry.unit = entry.picked or _prevailing(
                    [(each.rank, unit) for each in own for unit, _ in each.chosen]
                )
            tried = ((key, e.unit.model_dump_json()) for key, e in members.items() if e.unit)
            if refusal := next((barred[pair] for pair in tried if pair in barred), None):
                return refusal
            continue
        current = _current(entries)
        beside = None
        if chosen:
            ((unit, read),) = chosen.values()
            ladder, beside = [unit], read.id
        elif worded := _in_words(entries):
            ladder = [*worded, basis.unit]
        elif len(entries) > 1:
            ladder = [basis.unit]
        else:
            ladder = _alone_in(entries[0], basis, currencies)
        if not chosen and len(entries) > 1:
            ladder += [current] if current is not None else []
            ladder += _shared([e.searched for e in entries if isinstance(e.verdict, Fixed)])
        served = _first_served(ladder, members, barred, currencies)
        if isinstance(served, UnitNotServed) and not chosen and current is not None:
            served = _first_served([current], members, barred, currencies)
        if isinstance(served, UnitNotServed):
            return served
        for entry in entries:
            entry.unit, entry.beside = served, beside
    if choosing:
        _level_tables(tables, grouped, keyed, barred, currencies)
    return _fixed_apart(groups, keyed)


# It asks the user nothing, since no answer is read as a choice of prices.
_LEFT_OUT = "Leave the calculation out and show the amounts apart"
_ASK_CURRENT = "or decline the ask; the reader is told that they can ask for current prices"
_NO_CURRENT = "or decline the ask; the reader is told that current prices do not work either"
_DECLINE = "Decline the ask; the reader is told why"


def _told_apart(cause: str, units: Sequence[UnitChoice]) -> UnitRefused:
    constant = any(unit.prices is UnitPrices.CONSTANT for unit in units)
    return UnitRefused(
        cause=cause,
        way_on=f"{_LEFT_OUT}, {_ASK_CURRENT if constant else _NO_CURRENT}",
        gap=UNITS_APART_REASON if constant else NO_SHARED_UNIT_REASON,
    )


def _priced_apart(
    groups: Sequence[_Members],
    keyed: Mapping[str, _KeyUnit],
    moves: _Moves,
) -> UnitNotServed | None:
    """The refusal of two amounts that Search words in different prices of one base year, as "donor
    prices" and "recipient prices". dfo-apis does not compute over them.
    """

    def read_in(key: str, read: _PlanRead) -> tuple[UnitChoice, str] | None:
        unit = read.stated or keyed[key].unit
        if unit is None or unit.prices is not UnitPrices.CONSTANT:
            return None
        words = unit_label(moves.blocks.get(read.id, read.block))
        return (unit, words) if words is not None else None

    combined = [pair for group in groups for pair in itertools.combinations(group, 2)]
    for (one_key, one), (other_key, other) in combined:
        first, second = read_in(one_key, one), read_in(other_key, other)
        if first is None or second is None or first[0] != second[0] or first[1] == second[1]:
            continue
        return UnitNotServed(
            one.id,
            f"the plan combines {one.id!r}, in {first[1]}, with "
            f"{other.id!r}, in {second[1]}, and amounts deflated by different prices "
            "make no total or ratio",
            partners=(other.id,),
            told=_told_apart(
                f"its amounts are in {first[1]} and in {second[1]}, deflated by different prices",
                [first[0]],
            ),
        )
    return None


def _fixed_apart(groups: Sequence[_Members], keyed: Mapping[str, _KeyUnit]) -> UnitNotServed | None:
    """The refusal of an operation over amounts the user chose two units for, one by a pick. Two
    units the plan states are the compiler's to refer.
    """
    for members in groups:
        units = [(read, read.stated or keyed[key].unit) for key, read in members]
        for key, read in members:
            unit = keyed[key].picked if read.stated is None else None
            apart = [other for other, theirs in units if theirs not in (None, unit)]
            if unit is None or not apart:
                continue
            names = tuple(other.id for other in apart)
            return UnitNotServed(
                read.id,
                f"requirement {read.id!r} is read in the {unit_phrase(unit)} the user "
                f"picked for its data, and is combined with {', '.join(map(repr, names))}, read "
                "in another unit",
                partners=names,
                told=_told_apart(
                    f"the user wants {read.id} in {unit_phrase(unit)} and "
                    f"{', '.join(names)} in another unit",
                    [each for _, each in units if each is not None],
                ),
            )
    return None


@dataclass(frozen=True)
class _Why:
    """Why a read is moved to another series, which its refusal names. The `unit` value
    `form` is for a read already in the unit, whose source does not state it whole. The field `form`
    names the member of its operations whose form it takes.
    """

    unit: Literal["stated", "decided", "paired", "stated_elsewhere", "plan", "share", "form"] = (
        "decided"
    )
    beside: str | None = None
    form: str | None = None
    combined: bool = False


def _not_served(
    read: _PlanRead,
    unit: UnitChoice,
    because: _Why,
    cause: str,
    *,
    engine: str | None = None,
    by_request: bool = False,
    retryable: bool = False,
    not_issued: bool = False,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> UnitNotServed:
    requirement_id = read.id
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
        case "plan":
            why = f"the plan reads its amounts of money in {words}"
        case "share":
            why = "a share or a ratio of money is worked out in them"
        case "form":
            why = f"it is combined with {form!r}, read by request in {words}"
    if form is not None and because.unit != "form":
        why += f", and it is combined with {form!r}, read by request in them"
    served = (
        "no series requesting them serves its data"
        if by_request
        else ("no series serves its data in them")
    )
    partners = (beside if because.unit == "paired" else None, form)
    why_not = engine or f"no series serves its data in {words}"
    if because.combined:
        told = _told_apart(why_not, [unit])
    else:
        gap = f"{UNIT_REFUSED_REASON}{engine}" if engine else Gap.UNIT_NOT_AVAILABLE.value
        told = UnitRefused(cause=why_not, way_on=_DECLINE, gap=gap)
    return UnitNotServed(
        requirement_id,
        f"requirement {requirement_id!r} must be read in {words}, since {why}, and {served} "
        f"over its years: {cause.rstrip('.')}",
        partners=tuple(dict.fromkeys(p for p in partners if p not in (None, requirement_id))),
        retryable=retryable,
        not_issued=not_issued,
        told=None if retryable or not_issued else told,
    )


async def _series_wanted(
    read: _PlanRead,
    unit: UnitChoice,
    searched: UnitChoice | None,
    *,
    currencies: HeldCurrencies,
    by_request: bool = False,
) -> dict[str, Any]:
    """The route 5 edit that stores the series serving `read`'s part in `unit`. An edit of a `base`
    alone is that dataset as it stands. Raises `ValueError` if `unit` is not one Search states,
    or the source names no dataset.
    """
    identity = read.source.identity or {}
    # A version 1 source sets no window, so the part keeps its years.
    window = identity_window(identity) if is_version_2(identity) else None
    windowed = {"set": {"window": dataset_window(window)}} if window is not None else {}
    if unit == searched and read.block:
        # Back to the part as searched. A side the read's dataset opens and the part's definition
        # does not state stays open.
        part = recorded_identity(read.part.spec_id)
        opened = list(open_roles(identity))
        if part is not None and {word_of(role) for role in opened} - set(kept_apart(part.identity)):
            windowed = {"set": {**windowed.get("set", {}), "open_roles": opened}}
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
    """`read`'s source as the series serving its part in `unit`. It makes no call for a series the
    turn has for the same edit, since route 5 stores one dataset per definition.
    """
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
                engine=engine_refusal(exc),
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
                engine=engine_refusal(exc),
                by_request=by_request,
                currencies=currencies,
            )
        except ValueError as exc:
            return _not_served(
                read, unit, because, str(exc), by_request=by_request, currencies=currencies
            )
        kept = scope_unread(resolved)
    link = _wanted_link(read.part.spec_id, None, unit)
    return _SeriesRead(source, Served(source.spec_id, kept, None, link, edit=edit))


class _SeriesRead(NamedTuple):
    source: SelectedSource
    served: Served


def _by_request(source: SelectedSource) -> bool:
    return definition_unit_request(source.identity) is not None


@dataclass
class _Moves:
    """The reads a plan's pricing moves to another series, and what keeping each move takes."""

    stated: Collection[str | None]
    moved: dict[str, SelectedSource] = field(default_factory=dict)
    pins: dict[str, str] = field(default_factory=dict)
    copies: list[WindowedPin] = field(default_factory=list)
    series: list[Served] = field(default_factory=list)
    found: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    blocks: dict[str, Mapping[str, Any]] = field(default_factory=dict)

    def rename(self, names: Mapping[str, str | None]) -> None:
        def renamed[T](held: Mapping[str, T]) -> dict[str, T]:
            return {
                new: value
                for name, value in held.items()
                if (new := names.get(name, name)) is not None
            }

        self.moved, self.pins = renamed(self.moved), renamed(self.pins)
        self.blocks = renamed(self.blocks)

    def source_of(self, read: _PlanRead) -> SelectedSource:
        return self.moved.get(read.id, read.source)

    def move(
        self,
        state: SessionState,
        read: _PlanRead,
        entry: _KeyUnit,
        target: _Target,
        priced: _SeriesRead,
    ) -> None:
        source, served = priced
        self.moved[read.id] = source
        block = served.block if served.block is not None else own_block(state, source.spec_id)
        if block is not None:
            self.blocks[read.id] = block
        if target.by_request or target.unit != entry.searched:
            self.series.append(served)
        if read.pin is None:
            return
        self.pins[read.id] = source.spec_id
        # The plan has one origin for each pin, so a series it states is pinned as itself.
        if source.spec_id in self.stated:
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


def _scopes_as_served(plan: Plan, blocks: Mapping[str, Mapping[str, Any]]) -> Plan:
    """`plan` with its scope decisions on moved reads worded as their series label the options, so
    that a card row names the unit served. A decision an unmoved read cites too keeps its words.
    """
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
    """The reads that must be read in one form, since a requirement is one retrieval in one form."""
    parent: dict[str, str] = {}

    def root(requirement_id: str) -> str:
        while parent.setdefault(requirement_id, requirement_id) != requirement_id:
            parent[requirement_id] = parent[parent[requirement_id]]
            requirement_id = parent[requirement_id]
        return requirement_id

    members: dict[str, tuple[str, _PlanRead]] = {}
    for group in groups:
        held = [(key, read) for key, read in group if read.id in carried]
        for key, read in held:
            members[read.id] = (key, read)
            parent[root(read.id)] = root(held[0][1].id)
    components: dict[str, list[tuple[str, _PlanRead]]] = {}
    for requirement_id, member in members.items():
        components.setdefault(root(requirement_id), []).append(member)
    return list(components.values())


@dataclass(frozen=True)
class _Target:
    unit: UnitChoice
    by_request: bool
    because: _Why


def _targets(
    state: SessionState,
    groups: Sequence[_Members],
    divisions: Sequence[_Members],
    keyed: Mapping[str, _KeyUnit],
    *,
    choosing: bool,
) -> dict[str, _Target]:
    """The unit and form each read is moved to, by requirement, for the reads that move.

    In a component, a member whose source is already in the unit stays, since `CurrencyUSD`,
    `USDollar` and a request for current US dollars are one unit. Any other moves onto the series
    requesting the unit, also one whose source names a currency and not its prices, which no
    operation pairs. A component with two units moves no read by form, and the compile refers it.

    With `choosing` unset, only components with a part the user picked form, and no stated read
    moves outside them.
    """
    neighbours: dict[str, list[str]] = {}
    for group in (*groups, *divisions):
        for _, read in group:
            near = neighbours.setdefault(read.id, [])
            near.extend(
                other.id for _, other in group if other is not read and other.id not in near
            )
    unit_of: dict[str, tuple[_PlanRead, UnitChoice]] = {}
    why_of: dict[str, _Why] = {}
    for entry in keyed.values():
        for read in entry.reads:
            unit = read.stated if read.stated is not None else entry.unit
            if unit is not None:
                unit_of[read.id] = (read, unit)
                near = neighbours.get(read.id, ())
                why = _Why("stated") if read.stated is not None else _key_why(entry, near)
                why_of[read.id] = replace(why, combined=bool(near) or entry.share)
    own = {rid: _own_unit(state, read) for rid, (read, _) in unit_of.items()}
    # Such a read cannot be judged in or out of its unit, so pricing settles no form through it.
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
        held = [unit_of[read.id] for _, read in component if read.id in unit_of]
        if len({unit.model_dump_json() for _, unit in held}) != 1:
            continue
        at = {read.id: (own[read.id] == unit, _by_request(read.source)) for read, unit in held}
        formed.update(at)
        refs = {read.source.unit_ref for read, _ in held}
        by_ref = all(in_unit and not by_request for in_unit, by_request in at.values())
        if by_ref and len(refs) == 1:
            continue
        # Those read by request, then those moving in from another unit.
        forcing = [rid for rid, (_, by_request) in at.items() if by_request] + [
            rid for rid, (in_unit, by_request) in at.items() if not in_unit and not by_request
        ]
        for read, unit in held:
            requirement_id = read.id
            in_unit, by_request = at[requirement_id]
            if in_unit and (by_request or source_served_unit(read.source) == unit):
                continue
            near = [rid for rid in neighbours.get(requirement_id, ()) if rid in at]
            by_request_near = [rid for rid in near if at[rid][1]]
            if in_unit:
                forcing_near = [rid for rid in forcing if rid in near]
                partner = (forcing_near or near)[0]
                because = _Why("form", form=partner, combined=True)
            else:
                because = replace(why_of[requirement_id], form=next(iter(by_request_near), None))
            targets[requirement_id] = _Target(unit, True, because)
    for requirement_id, (read, unit) in unit_of.items():
        if requirement_id in formed:
            continue
        # A stated read moves only from a source known to be in another unit, and in a conversation
        # whose parts take no default it is unpicked.
        if read.stated is not None and (not choosing or own[requirement_id] is None):
            continue
        if own[requirement_id] != unit:
            targets[requirement_id] = _Target(unit, False, why_of[requirement_id])
    return targets


def _key_why(entry: _KeyUnit, near: Sequence[str]) -> _Why:
    if entry.share:
        return _Why("share")
    if entry.held == entry.unit:
        return _Why("decided")
    own = {read.id for read in entry.reads}
    if entry.beside in own and entry.beside not in near:
        return _Why("stated_elsewhere", beside=entry.beside)
    if near:
        return _Why("paired", beside=entry.beside if entry.beside in near else near[0])
    return _Why("plan")


async def _read_in_units(
    state: SessionState,
    reads: Sequence[_PlanRead],
    translation: Translation,
    surface: ToolSurface,
    *,
    choosing: bool,
    ratios: Collection[str] = (),
    shares: frozenset[str] = frozenset(),
) -> tuple[dict[str, _KeyUnit], _Moves] | UnitNotServed:
    """Each key with its unit and the reads moved to it. Only Search knows whether it serves a part
    in a unit, or deflates two parts by the same prices, so a refused unit is barred for the part
    and the plan is settled again.
    """
    currencies = held_currency_offers(state)
    operations = {operation.id: operation for operation in translation.operations}
    combined = unit_groups(operations)
    divided = [
        top | bottom
        for ratio, (top, bottom) in quotient_sides(operations).items()
        if ratio in ratios
    ]
    money = {read.id for read in reads if _of_money(read)}
    joined = [
        money_read(operations, operation.id, money=money)
        for operation in operations.values()
        if isinstance(operation, JoinOperation)
    ]
    origins = windowed_origins(state)
    pins = {read.pin for read in reads} - {None}
    stated = {origins.get(pin, pin) for pin in pins}
    barred: _Barred = {}
    while True:
        keyed = _key_units(state, reads, prices_asked(state), shares=shares)
        if isinstance(keyed, UnitNotServed):
            return keyed
        groups, divisions = _groups(combined, keyed), _groups(divided, keyed)
        together = [*groups, *divisions]
        apart = _solved(
            together,
            keyed,
            barred,
            tables=_groups(joined, keyed),
            choosing=choosing,
            currencies=currencies,
            last=last_money(state),
            named=prices_asked(state),
        )
        if apart is not None:
            return apart
        moves = _Moves(stated)
        refused = await _moved(state, groups, divisions, keyed, moves, surface, choosing=choosing)
        refused = refused or _priced_apart(together, keyed, moves)
        if refused is None:
            return keyed, moves
        key, unit = next(
            (key, None if read.stated is not None else entry.unit)
            for key, entry in keyed.items()
            for read in entry.reads
            if read.id == refused.requirement_id
        )
        if refused.retryable or refused.not_issued or unit is None:
            return refused
        if keyed[key].share:
            grouped = [{k for k, _ in group} for group in together]
            (keys,) = [each for each in _joined_keys([*grouped, {key}]) if key in each]
            shares -= {read.id for each in keys for read in keyed[each].reads}
            continue
        pair = (key, unit.model_dump_json())
        if pair in barred:
            return refused
        barred[pair] = refused


@dataclass(frozen=True)
class DraftedRead:
    id: str
    spec_id: str
    source: SelectedSource
    years: tuple[int, int] | None = None
    picked: UnitChoice | None = None


def drafted_units(
    state: SessionState,
    reads: Sequence[DraftedRead],
    *,
    combined: Sequence[Container[str]] = (),
    tabled: Sequence[Container[str]] = (),
    editing: Plan | None = None,
) -> dict[str, tuple[UnitChoice, str | None]]:
    """The unit a plan over `reads` settles each in, before Search is asked, as `price_plan_reads`
    does. Empty where the plan is refused.
    """
    held = {
        **cast("Mapping[str, Any]", state),
        EDITED_PRICES_STATE_KEY: plan_prices(state, editing),
    }
    view = cast("SessionState", held)
    drafted = []
    for read in reads:
        window = read.years and {
            "kind": "range",
            "start_year": read.years[0],
            "end_year": read.years[1],
        }
        part = PartRead(
            _origin(view, read.spec_id),
            source=read.source,
            scope={"window": window} if window else None,
        )
        drafted.append(
            _PlanRead(
                read.id,
                read.source,
                part_unit(view, part),
                read.picked,
                picked=read.picked is not None,
            )
        )
    keyed = _key_units(view, drafted, prices_asked(view))
    if isinstance(keyed, UnitNotServed):
        return {}
    refused = _solved(
        _groups(combined, keyed),
        keyed,
        {},
        tables=_groups(tabled, keyed),
        choosing=may_record(view, decides=True),
        currencies=held_currency_offers(view),
        last=last_money(view),
        named=prices_asked(view),
    )
    if refused is not None:
        return {}
    settled: dict[str, tuple[UnitChoice, str | None]] = {}
    for entry in keyed.values():
        for read in entry.reads:
            unit = read.stated or entry.unit or entry.searched
            if unit is not None:
                words = unit_label(read.block) if unit == entry.searched else None
                settled[read.id] = (unit, words)
    return settled


async def _moved(
    state: SessionState,
    groups: Sequence[_Members],
    divisions: Sequence[_Members],
    keyed: Mapping[str, _KeyUnit],
    moves: _Moves,
    surface: ToolSurface,
    *,
    choosing: bool,
) -> UnitNotServed | None:
    targets = _targets(state, groups, divisions, keyed, choosing=choosing)
    moving = [
        (read, entry, target)
        for entry in keyed.values()
        for read in entry.reads
        if (target := targets.get(read.id)) is not None
    ]
    series = await asyncio.gather(
        *(
            _series_source(
                state,
                read,
                target.unit,
                surface,
                because=target.because,
                searched=None if target.by_request else entry.searched,
                by_request=target.by_request,
            )
            for read, entry, target in moving
        )
    )
    for (read, entry, target), priced in zip(moving, series, strict=True):
        if isinstance(priced, UnitNotServed):
            return priced
        moves.move(state, read, entry, target, priced)
    return None


def _of_money(read: _PlanRead) -> bool:
    return read.stated is not None or _searched([read]) is not None


def _money_ratios(translation: Translation, reads: Sequence[_PlanRead]) -> frozenset[str]:
    """The ratios that divide money by money. Money per person is none, and neither is the same aid
    in two years, which is a change over time.
    """
    parts = {read.id: read.part.key for read in reads if _of_money(read)}
    operations = {operation.id: operation for operation in translation.operations}
    ratios = set()
    for ratio, sides in quotient_sides(operations).items():
        top, bottom = ({parts[each] for each in side if each in parts} for side in sides)
        if top and bottom and top != bottom:
            ratios.add(ratio)
    return frozenset(ratios)


def _split_for_shares(plan: Plan, reads: Sequence[_PlanRead], ratios: Collection[str]) -> Plan:
    """`plan` with each amount of money that both a share or ratio and something else read copied
    for the share. A share of a change over time reads the amounts of that change.
    """
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    return with_share_copies(
        plan,
        [read.id for read in reads if _of_money(read)],
        [
            MoneyShare(requirement_id=ratio, in_current=True)
            for ratio in sorted(ratios)
            if not divides_change(by_id, ratio)
        ],
    )


def _money_shares(
    split: Plan, money: Collection[str], keyed: Mapping[str, _KeyUnit]
) -> list[MoneyShare]:
    by_id = {requirement.id: requirement for requirement in split.evidence_requirements}
    in_current = {read.id for entry in keyed.values() if entry.share for read in entry.reads}
    return [
        MoneyShare(requirement_id=share, in_current=amounts <= in_current)
        for share in by_id
        if share in share_ids(split) and (amounts := dataset_roots(by_id, share) & set(money))
    ]


def _translated(
    plan: Plan, translation: Translation, discovered: Mapping[str, SelectedSource]
) -> Translation:
    if not plan.share_copies:
        return translation
    origins = {copy.copy_id: copy.origin_id for copy in plan.share_copies}
    return build_translation(
        plan,
        {
            requirement.id: discovered[origins.get(requirement.id, requirement.id)].spec_id
            for requirement in plan.evidence_requirements
            if isinstance(requirement, DatasetRequirement)
        },
    )


def _named_by_origin(refused: UnitNotServed, copies: Mapping[str, str]) -> UnitNotServed:
    partners = (copies.get(partner, partner) for partner in refused.partners)
    requirement_id = copies.get(refused.requirement_id, refused.requirement_id)
    told = refused.told
    return replace(
        refused,
        requirement_id=requirement_id,
        reason=authored_text(refused.reason, copies),
        partners=tuple(dict.fromkeys(p for p in partners if p != requirement_id)),
        told=told
        and type(told).model_validate(authored_words(told.model_dump(mode="json"), copies)),
    )


def _priced_twice(keyed: Mapping[str, _KeyUnit], copies: Mapping[str, str]) -> set[str]:
    unit_of = {
        read.id: read.stated or entry.unit or entry.searched
        for entry in keyed.values()
        for read in entry.reads
    }
    return {origin for copy, origin in copies.items() if unit_of[copy] != unit_of[origin]}


async def price_plan_reads(
    state: SessionState,
    *,
    plan: Plan,
    translation: Translation,
    discovered: Mapping[str, SelectedSource],
    surface: ToolSurface,
) -> PricedPlan | UnitNotServed:
    """`plan`'s retrievals, each reading its part in the part's one unit. Each part undecided before
    records its unit, so that a later read shows the same prices.

    An amount the plan shows and also divides in a share is copied for the share where the two are
    in different units. A pinned requirement moves through a copy whose origin is the pin's, so the
    stated plan still pins the dataset it chose.

    Returns `UnitNotServed`, and writes nothing, when a read cannot be read in its part's unit.
    """
    origins = windowed_origins(state)
    reads = [
        _plan_read(state, requirement, discovered[requirement.id], origins=origins)
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement) and requirement.id in discovered
    ]
    choosing = may_record(state, decides=True)
    ratios = _money_ratios(translation, reads)
    split = _split_for_shares(plan, reads, ratios)
    by_id = {read.id: read for read in reads}
    copies = {
        copy.copy_id: copy.origin_id for copy in split.share_copies if copy.origin_id in by_id
    }
    reads += [replace(by_id[origin], id=copy) for copy, origin in copies.items()]
    money = {read.id for read in reads if _of_money(read)}
    settled = await _read_in_units(
        state,
        reads,
        _translated(split, translation, discovered),
        surface,
        choosing=choosing,
        ratios=ratios,
        shares=read_by_shares(split) & money,
    )
    if isinstance(settled, UnitNotServed):
        return _named_by_origin(settled, copies)
    keyed, moves = settled
    plan = with_share_copies(plan, _priced_twice(keyed, copies), _money_shares(split, money, keyed))
    if copies:
        kept = {copy.origin_id: copy.copy_id for copy in plan.share_copies}
        moves.rename({copy: kept.get(origin) for copy, origin in copies.items()})
        translation = _translated(plan, translation, discovered)
        discovered = {
            **discovered,
            **{copy: discovered[origin] for origin, copy in kept.items() if origin in by_id},
        }
    of_amounts = {key: entry for key, entry in keyed.items() if not entry.share}
    currencies = held_currency_offers(state)
    decisions: dict[str, dict[str, Any]] = {}
    for key, entry in keyed.items():
        if choosing and (record := _record(key, entry)) is not None:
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
        _repriced(keyed, currencies),
        {key: (entry.keys, entry.on_record) for key, entry in of_amounts.items()},
        {key: tuple(read.id for read in entry.reads) for key, entry in of_amounts.items()},
    )


def _held_series(
    state: SessionState,
    part: str,
    scope: Mapping[str, Any] | None,
    unit: UnitChoice,
) -> Served | None:
    """The series on record for `part` in `unit` over `scope`'s facets. `None` also for one
    `get_data` refused as stale this turn.
    """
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
    """Keep `served` for the turn and its link for the conversation, with the block a card drawn on
    it reads its changes from.
    """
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
    return json.dumps(edit, sort_keys=True)


def _held_for_edit(state: SessionState, edit: Mapping[str, Any]) -> str | None:
    """Route 5 stores one dataset per definition, so the answer to an earlier post of `edit` is its
    answer.
    """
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
    """Forget a series `get_data` refused as not held or stale, so that the next read resolves it."""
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
    get_data: GetData, args: dict[str, Any], deadline: float | None
) -> dict[str, Any] | _SeriesFailed:
    try:
        data = await get_data(args, deadline)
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
    """Whether `failed` refuses what the read asked, which the part would meet as well, and not the
    series.
    """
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
    again: bool = False,
) -> _SeriesServed | _SeriesFailed:
    """Serve `part` in `unit` through a series. A stale or unheld series is resolved again, once.
    With `again`, an earlier read came before, and this one keeps to what is left of the turn.
    """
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
        outcome = await _series_outcome(get_data, sent, turn_time_left() if again else None)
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
    """Read `part` as `args` ask, in the unit its decision names.

    A `user` or `default` decision applies to every read, and the part is refused where no series
    serves it. There is one exception: a new answer reads a `default` part in current prices and
    says so, while a card change is refused. `default_refused` is read as asked.

    An undecided part is decided by the first of the turn's reads of it, and the others wait on that
    one (`deciding`, by `turn` and key). A read that loses the write is read by the decision on
    record.
    """
    scope = gate_scope(args)
    read, readable = PartRead(part, block=block, scope=scope), surface is not None
    held = part_unit(state, read, readable=readable)
    if decides and _take_the_newest_words(state, held):
        held = part_unit(state, read, readable=readable)
    block = held.part.block
    identity = held.part.key
    wanted = held.wanted
    currencies = held_currency_offers(state)

    async def in_current(unit: UnitChoice, failed: _SeriesFailed) -> Gated | None:
        own = served_unit(block) if block else None
        if own is None or not block or unit.prices is UnitPrices.CURRENT:
            return None
        refused = refused_entry(block, unit, failed.reason, currencies=currencies)
        if own.prices is UnitPrices.CURRENT:
            return await _as_asked(
                args,
                block,
                {"unit_served": refused},
                get_data=get_data,
                answered_earlier=answered_earlier,
                deadline=turn_time_left() if failed.fetched else None,
            )
        current = UnitChoice(currency=own.currency, prices=UnitPrices.CURRENT)
        read = await _serve_series(
            state,
            part=part,
            block=block,
            unit=current,
            args=args,
            surface=surface,
            get_data=get_data,
            answered_earlier=answered_earlier,
            block_of=block_of,
            again=failed.fetched,
        )
        told = {key: refused[key] for key in ("source", "reason")}
        entry = {"unit_served": {**default_entry(block, current, currencies=currencies), **told}}
        if isinstance(read, _SeriesFailed):
            if _scope_refusal(read):
                return Gated(read.sent or args, None, entry, read.served, read.refused)
            if not read.retryable:
                return None
            both = f"{failed.reason.rstrip('.')}, and in current prices: {read.reason}"
            refusal = unit_refusal(part, block, unit, both, retryable=True, currencies=currencies)
            return Gated(args, block, refusal=refusal)
        return Gated(read.args, None, entry, read.served, read.data, replayed=read.replayed)

    async def by_decision(  # noqa: PLR0911 -- one read per decision source
        decision: Mapping[str, Any],
    ) -> Gated:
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
                refusal=unit_kept(
                    part,
                    block,
                    unit,
                    asked := _scope_unit(scope),
                    said=_switching_words(state, held, asked),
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
                # The series refused the scope, as the part would, so this is the part's refusal.
                return Gated(attempt.sent or args, None, entry, attempt.served, attempt.refused)
            if (
                source == "default"
                and decides
                and not attempt.retryable
                and (found := await in_current(unit, attempt)) is not None
            ):
                return found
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
        named = _names_unit(scope)
        unit = None if named else _fetch_unit(state, held, prices_asked(state))
        if unit is None or not block or unit == served_unit(block):
            written = (
                decided(unit, source="default")
                if isinstance(verdict, Open) and unit is not None
                else decided(
                    verdict.unit if isinstance(verdict, AsSearched) else None,
                    source="default_refused",
                    reason=getattr(verdict, "reason", None),
                )
            )
            if (kept := decide_price(state, identity, written, part)) != written:
                return await by_decision(kept)
            return await _as_asked(
                args, block, {}, get_data=get_data, answered_earlier=answered_earlier
            )
        withdraw = choosing_money(state, unit)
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
        if isinstance(attempt, _SeriesFailed):
            withdraw()
            entry = refused_entry(block, unit, attempt.reason, currencies=currencies)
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
        written = decided(unit, source="default")
        if (kept := decide_price(state, identity, written, part)) != written:
            return await by_decision(kept)
        entry = {"unit_served": default_entry(block, unit, currencies=currencies)}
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
