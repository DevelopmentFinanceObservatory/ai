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
from harness.pipeline.evidence.named_prices import (
    NamedPrices,
    named_prices,
    prices_for_data,
    words_so_far,
)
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
    (`refused`), the arguments sent and the series refused; `unsent` where the turn had no
    time left to resolve it."""

    reason: str
    code: str | None = None
    retryable: bool = False
    fetched: bool = True
    refused: dict[str, Any] | None = None
    sent: dict[str, Any] | None = None
    served: Served | None = None
    unsent: bool = False

    @property
    def again(self) -> bool:
        """Whether the same read may serve if made again: `retryable`, or a stale series."""
        return self.retryable or self.code in RESOLVE_AGAIN

    @property
    def passing(self) -> bool:
        """Whether nothing says that the data lacks the unit: the read may serve `again`, or the
        turn had no time for it."""
        return self.again or self.unsent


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
    *,
    readable: bool = True,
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
    """The unit the conversation reads the part of `read` in, for every
    reader of it: the part resolved once (`resolve_part`), its decision read
    by the one read rule over its key, its spec_id and a plan read's source
    spec_id (`read_price_decision`), and its first-read verdict
    (`first_read`), `readable` where Search can be read."""
    part = resolve_part(state, read.spec_id, block=read.block, source=read.source)
    keys = [part.key, part.spec_id, *((read.source.spec_id,) if read.source else ())]
    held = read_price_decision(state, keys)
    currencies = held_currency_offers(state)
    verdict, wanted = first_read(part, read, readable=readable, currencies=currencies)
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
    readable: bool = True,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> PriceDefault | NoPriceDefault | None:
    """The default a read of the part whose block is `block`, over `scope`,
    its `get_data` scope less any unit it names, would take on its own
    (`harness.cards.units.prices.price_default`): over the years the scope's window
    names where it is a range with both ends (`closed_range`), `"source": "requested"`,
    else the years the part is served across (`settled_window`); `None` where
    Search is not `readable`, or with no block."""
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
    """The refusal of a read of `spec_id` whose scope names `asked`, `None` for a unit the
    harness cannot read, where the conversation keeps the part in `unit`: that the prices are
    the conversation's, whether the data is offered in the unit asked, and what switches them,
    `said` the user's words that do (`_switching_words`), `None` where none do."""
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
# its places were asked for as, the entity refs and bound refs it resolved, the
# nodes of the members a step leaves out or keeps, and the code paths it climbed.
# A source moved to the series serving its part in another unit keeps these, and
# takes everything else from the series' block.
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
    """A plan's retrieval of a part, or a fetch's of one alone (`_alone`): the `id` of its
    requirement, the source discovery `selected` for it, `None` for a fetch, `unit`, what the conversation reads its part
    in (`part_unit` of its origin, `_origin`), and `stated`, the unit its
    requirement states, which it keeps, `picked` where the user chose that one for
    its data or on the plan card. `pin` is the dataset the requirement names, if any, and
    `measure` its words for what is read."""

    id: str
    selected: SelectedSource | None
    unit: PartUnit
    stated: UnitChoice | None = None
    picked: bool = False
    pin: str | None = None
    measure: str = ""

    @property
    def source(self) -> SelectedSource:
        """The source of a plan's read, whose compiler selects one for each."""
        assert self.selected is not None, "a fetch of one part has no selected source"
        return self.selected

    @property
    def part(self) -> Part:
        return self.unit.part

    @property
    def spec_ids(self) -> tuple[str, ...]:
        """The dataset of the part, then that of the selected source."""
        return (self.part.spec_id, *(() if self.selected is None else (self.selected.spec_id,)))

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
    it, read once over `keys` (`harness.turn.slots.units.read_price_decision`),
    and `rank`, its place among the conversation's in the order they were made;
    `verdict`, the first-read verdict over its unstated reads, the most
    restrictive (`_RESTRICTIVE`); `searched`, its searched unit (`_searched`).
    `edited` is the unit the plan being edited reads the part in (`plan_prices`). `on_record`
    is the decision the conversation holds, which later words of the user's replace
    (`_by_the_newest_words`).
    `unit` is the unit solved (`_solved`), `beside` the requirement the user chose it
    on, if any. `share` marks the reads only shares in current prices are worked out from
    (`_for_shares`), which decide none."""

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
        """Who made the decision held on the part."""
        return (self.decision or {}).get("source")

    @property
    def held(self) -> UnitChoice | None:
        """The unit the conversation holds the part in: its decision's, or for a
        `default_refused` one the searched unit."""
        if self.decision is None:
            return None
        return self.searched if self.source == "default_refused" else _unit(self.decision)

    @property
    def worded(self) -> UnitChoice | None:
        """The unit the question's words fixed for the part's unstated reads (`prices_bound`),
        as "nominal GDP" does, for this part alone: the user's choice where their own message
        named them, held as one (`harness.turn.slots.units.prices_in_words`), else a default."""
        bound = any(prices_bound(read.block) for read in self.unstated)
        return self.searched if bound and self.held in (None, self.searched) else None

    @property
    def picked(self) -> UnitChoice | None:
        """The unit the user chose for the part's unstated reads: picked for it, or named in
        their message."""
        return self.held if self.source == "user" else None

    @property
    def governing(self) -> list[UnitChoice]:
        """The units the user chose for the part that every other amount of the plan follows:
        a pick for its data, or one on the plan card that a requirement states. Words that fix
        the prices of one dataset, a unit the plan states from them included, govern that one
        alone."""
        stated = [read.stated for read in self.reads if read.stated is not None and read.picked]
        picked = self.picked if self.worded is None else None
        return stated + [picked for _ in self.unstated[:1] if picked is not None]

    @property
    def chosen(self) -> list[tuple[UnitChoice, _PlanRead]]:
        """The units the user chose for the part, each with a read of it: those its
        requirements state, and the one `picked`."""
        stated = [(read.stated, read) for read in self.reads if read.stated is not None]
        picked = self.picked
        return stated + [(picked, read) for read in self.unstated[:1] if picked is not None]

    @property
    def undecidable(self) -> bool:
        """Whether nothing is known of the prices of the part's unstated reads (`Unread`)."""
        known = self.decision is not None or not self.unstated
        return not known and isinstance(self.verdict, Unread)


@dataclass(frozen=True)
class UnitNotServed:
    """A plan's retrieval of `requirement_id` that cannot be read in one unit
    with the rest of its part's reads, for `reason`, a sentence for the
    planner; `partners`, the requirements an operation reads it beside whose
    units it was paired with; `retryable` when Search or data-mcp could not
    be reached, and `not_issued` when the planner entry had no time left to
    call it. `told` holds its cause and the way on apart from `reason`, and what a decline
    tells the reader, for a refusal that asking again does not settle."""

    requirement_id: str
    reason: str
    partners: tuple[str, ...] = ()
    retryable: bool = False
    not_issued: bool = False
    told: UnitRefused | None = None


@dataclass(frozen=True)
class PricedPlan:
    """`plan`, `translation` and `discovered` with each retrieval reading its
    part in its part's one unit (`price_plan_reads`), and what to keep once
    the plan compiles (`keep`): the `decisions` its reads make, by part key,
    the `copies` that move a pin to its series, and the `series` that serve
    the moved reads. A series the plan states as a dataset of its own is pinned as
    itself, with no copy, and its block is held as a found source (`found`),
    so a later round's translation reads the pin as one on record. `repriced` tells the reader
    which figures of an edited plan are in other prices than before (`_repriced`). `assumed`
    holds, by part key, the keys each decision was read over and the
    decision pricing read (`moved`)."""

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
    """A key's searched unit: the served unit of its origin's block, else
    the unit an unstated read's source is served in. A stated read's source
    never supplies it."""
    unstated = [read for read in reads if read.stated is None]
    for read in unstated:
        if read.block:
            return served_unit(read.block)
    first = unstated[0].selected if unstated else None
    return None if first is None else source_served_unit(first)


def _own_unit(state: SessionState, read: _PlanRead) -> UnitChoice | None:
    """The unit `read`'s own source is served in: its block on record, else
    the unit it states. A read pinned to a pricing copy is the copy's."""
    block = own_block(state, read.source.spec_id)
    return served_unit(block) if block else source_served_unit(read.source)


def plan_prices(state: SessionState, plan: Plan | None) -> dict[str, dict[str, Any]]:
    """The unit `plan`, one the user edits, reads each part of money in, by the part's key and
    each spec_id it is read under (`harness.plan.state.plan_slots.EDITED_PRICES_SLOT`): the
    unit a requirement states, else the one its compiled source is served in. None for a plan
    that never compiled, or for what only a share reads (`read_by_shares`)."""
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
    """The money the answers of `plan`, a plan that ran, are in
    (`harness.pipeline.compilation.unit_pairs.money_read`), less the steps `stopped`. Where
    they are in none, the money they were worked out from (`money_taken`), marked
    `ShownMoney.taken`. What only a share reads (`read_by_shares`) is left out: its prices are
    no choice for any other figure."""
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
    """The money the figures `gated`, a fetch of the part `spec_id` that `block` describes,
    returned are in."""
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
    """What the reader is told of the prices of `money`, that of new figures, against those they
    last saw, in an earlier turn (`last_seen`): a sentence where any is in none of those units,
    and one where any is in current prices though the conversation holds its data in another
    unit by default (`_fallen_back`), whatever they last saw. One sentence serves both where
    they saw a single other unit. Each is followed by the reason, where it is plain
    (`_why_moved`). A last sentence says which figures keep the prices they last saw, a choice
    of the user's or a read's own aside (`_by_rule`)."""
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
            # A part whose offer has no name for the currency words it by its code.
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
    """What the reader is told where some of `money` does not come in the prices the user named
    last (`prices_asked`): which figures lack them. The prices of an earlier turn are told of
    only where the figures are in others than the reader last saw."""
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
    """Whether `money` is in its unit by the harness's rule: the user did not choose it, and
    neither the read, the search for it nor an edited plan named it."""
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


# Why figures are in the prices they are in, for the reader.
_CHOSEN_PRICES = "You chose these prices."
_TREND_PRICES = "They cover several years, which are shown in constant prices by default."


def _why_moved(
    state: SessionState,
    moved: Sequence[PartMoney],
    money: Sequence[PartMoney],
    last: Sequence[ShownMoney],
) -> str | None:
    """Why `moved`, some of the `money` of one answer, are in other prices than `last`, the money
    the reader last saw, where only one rule can have decided it: the user chose each of these
    units for a part of the answer, or a trend's default did, since all the money shown before
    was a single year's default and nothing the conversation holds is in these prices.
    `None` wherever another rule of `_plan_basis` and `_solved` could have."""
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
    # A fetch counts among the money of its own turn before its figures are described.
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
    """The unit the conversation holds the part of `money` in by default, where its figures are
    in current prices instead and no read stated them; else `None`."""
    if money.stated or money.shown.unit.prices is not UnitPrices.CURRENT:
        return None
    held = price_decision(state, money.part.key, money.part.spec_id) or {}
    unit = _unit(held) if held.get("source") == "default" else None
    return unit if unit != money.shown.unit else None


def edited_money(
    state: SessionState, read: PartRead, unit: UnitChoice, years: tuple[int, int] | None
) -> PartMoney:
    """The money a card changed to draw the part of `read` in `unit` over `years` shows."""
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
    """`unit` as an answer showed `part` in over `window`, else over the years the part is
    served across. It is current `by_default` where the prices were the harness's to choose
    (`_open`): the user did not choose them, the read did not name them (`stated`), and no
    earlier choice or trend carried them over (`last_money`)."""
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
    """The unit the plan being edited reads the part under `key` in (`plan_prices`)."""
    held = EDITED_PRICES_SLOT.read(state).get(key)
    return UnitChoice.model_validate(held) if held is not None else None


def _stated_unit(requirement: DatasetRequirement) -> UnitChoice | None:
    """The unit `requirement` states."""
    if requirement.unit is None:
        return None
    return UnitChoice.model_validate(requirement.unit.model_dump(mode="json"))


def _for_shares(
    reads: Sequence[_PlanRead], shares: Collection[str]
) -> tuple[list[_PlanRead], dict[str, _KeyUnit]]:
    """`reads` less those of the requirements `shares`, which only shares are worked out from,
    and each part these read under a key of its own. Neither a decision on the part nor a unit
    its requirement states holds there: such a share is in current prices whatever its amounts
    are asked in."""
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
    """The plan's reads by part key, each key's decision read once, a pick older than the
    prices the user `named` replaced by them (`_by_the_newest_words`). The reads of the
    requirements `shares` have keys of their own (`_for_shares`). A `user` or `default`
    decision whose unit cannot be read refuses the first unstated read, as `serve_part`
    refuses any read of such a part."""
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
    """Decide each of `entries` whose prices the user chose before they `named` others in the
    prices named, where every amount without a later pick offers them. The choice is a pick
    (`NamedPrices.replace`), or the words of a search of this turn (`_KeyUnit.worded`)."""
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
    """Whether `named` names the prices of `unit`, and its base year where they give any."""
    return named.names(unit.prices.value, unit.base_year if named.said.years else None)


def _record(key: str, entry: _KeyUnit) -> dict[str, Any] | None:
    """The decision the plan records on `entry`'s part, so every later read of it takes the
    unit the plan read it in, `None` for none:

    - on a part whose pick later words of the user's replaced: their choice;
    - on a part held by a `user` or `default` decision, or one nothing is known of: none;
    - on one only a share reads: none, since current prices serve that result alone;
    - on one read only in units the plan states: `default_refused`, in its one stated unit,
      where a first read of it would record;
    - on one read in its searched unit: `default` where its prices are open,
      `default_refused` where its first read decides it as searched, and none where no
      read chooses its prices;
    - on one read in another unit: `default` in it."""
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
    """`_record` for a part read only in units the plan states."""
    first = _most_restrictive([read.unit.verdict for read in entry.reads])
    if entry.decision or not (key.startswith("part_") and isinstance(first, Open | AsSearched)):
        return None
    stated = _shared([read.stated for read in entry.reads])
    return decided(stated[0] if stated else None, source="default_refused", reason=_STATED_ONLY)


def _searched_record(unit: UnitChoice, verdict: Verdict) -> dict[str, Any] | None:
    """`_record` for a part read in `unit`, its searched one, by its first read's `verdict`."""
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
    """A sentence for the reader on each unit the plan moves figures out of that the plan it
    edits read them in, one the user picked for them aside. It names the data only where the
    plan leaves other money in the prices it had."""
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
    """The verdict a key takes over `verdicts`, its reads' (`_RESTRICTIVE`)."""
    return next((v for kind in _RESTRICTIVE for v in verdicts if isinstance(v, kind)), Unread())


def _groups(
    combined: Sequence[Container[str]], keyed: Mapping[str, _KeyUnit]
) -> list[list[tuple[str, _PlanRead]]]:
    """The reads of each set of requirements read in one unit, `combined`, those an operation
    holds to one (`harness.pipeline.compilation.unit_pairs.unit_groups`) or a ratio of money
    divides (`_money_ratios`), each with its key, in plan order."""
    by_requirement = {read.id: (key, read) for key, entry in keyed.items() for read in entry.reads}
    return [[by_requirement[i] for i in by_requirement if i in group] for group in combined]


type _Members = list[tuple[str, _PlanRead]]


class _Basis(NamedTuple):
    """The `unit` a plan reads its amounts of money in, whether the user `chose` it for data of
    the plan, and whether a message of theirs `named` its prices."""

    unit: UnitChoice
    chosen: bool
    named: bool = False


def _prevailing(units: Sequence[tuple[int, UnitChoice]]) -> UnitChoice:
    """The unit a plan takes of several held for its data, each with the rank of its
    decision: constant prices before current ones, then the latest decided."""
    return max(units, key=lambda held: (held[1].prices is UnitPrices.CONSTANT, held[0]))[1]


def _current(entries: Sequence[_KeyUnit]) -> UnitChoice | None:
    """Current prices in the currency `entries` are searched in, US dollars where any is;
    `None` where none is money."""
    codes = [entry.searched.currency for entry in entries if entry.searched is not None]
    if not codes:
        return None
    return UnitChoice(currency="USD" if "USD" in codes else codes[0], prices=UnitPrices.CURRENT)


def _offers(entry: _KeyUnit, unit: UnitChoice, currencies: HeldCurrencies) -> bool:
    """Whether the part is served in exactly `unit`, or converts into it."""
    if unit == entry.searched:
        return True
    block = entry.unstated[0].block
    offer = unit_offer([block], currencies=currencies) if block else None
    return offer is not None and offered_unit_refusal(offer, unit) is None


def _followed(last: Sequence[ShownMoney]) -> ShownMoney | None:
    """The one of `last`, the money the last turn showed, a new plan follows (`_prevailing`)."""
    if not last:
        return None
    unit = _prevailing([(rank, each.unit) for rank, each in enumerate(last)])
    return next(each for each in last if each.unit == unit)


def prices_asked(state: SessionState, part: Part | None = None) -> NamedPrices | None:
    """The prices the user's newest words name (`named_prices`) for the money of the turn, or
    for `part` alone, whose later pick wins over them; `None` where they name none. This turn's
    message names those of one amount where a search of the turn holds them for it
    (`prices_bound`), and so gives none to the others."""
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
    """The units in `currency` the words of `named` settle whole: current prices, or constant
    ones at each base year named, the latest first. None where they name both kinds."""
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
    """The unit of the prices the user named that every one of `entries` offers: current ones, or
    constant ones at the latest base year named, else at the default one. `None` where they
    named none or both, or where an amount lacks them."""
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
    """The constant units the reads of `entries` over several years take by default: the one a
    fetch chooses, or the one a search found the part in where nobody asked for it."""
    return [
        unit
        for entry in entries
        for read in entry.unstated
        if (unit := _trend_unit(entry, read)) is not None
    ]


def _trend_unit(entry: _KeyUnit, read: _PlanRead) -> UnitChoice | None:
    """The constant unit `read`, one of `entry`, takes by default; `None` for one year, or
    where the part's prices are not the harness's to choose."""
    if isinstance(read.unit.verdict, Open):
        return read.unit.verdict.wanted.unit
    # The reason given for one year comes before this one, so these are several.
    closed = read.unit.wanted == NoPriceDefault("not_current_money")
    found = entry.searched
    constant = found is not None and found.prices is UnitPrices.CONSTANT
    return found if closed and constant else None


def _alone(state: SessionState, held: PartUnit, named: NamedPrices | None) -> _KeyUnit | None:
    """The part of `held` as a plan reading it alone keys it (`_key_units`); `None` where its
    decision names no readable unit."""
    spec_id = held.part.spec_id
    read = _PlanRead(spec_id, None, held)
    keyed = _key_units(state, [read], named)
    return None if isinstance(keyed, UnitNotServed) else next(iter(keyed.values()))


def _in_other_money(words: str | None, unit: UnitChoice | None) -> bool:
    """Whether the user's `words` name another currency than that of `unit`. The prices they
    name are read in the currency of the search (`_current`), whichever they name."""
    return unit is not None and names_other_money(words or "", unit.currency)


def _switching_words(state: SessionState, held: PartUnit, asked: UnitChoice | None) -> str | None:
    """The words that, sent by the user, have the conversation hold the part of `held` in
    `asked` (`_named_unit`), `None` where none do, as for a currency it was not searched in."""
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
    """Whether the prices the user named replace the choice of theirs `held` holds, or, named in
    this turn's message, a default, which nobody chose. The conversation then holds the part in
    them."""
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
    """The unit the first read of a part a fetch makes, `held`, is read in: as in a plan reading
    it alone, with the prices the user `named`: the first of `_alone_in` the part offers, so that
    a part searched in another currency than the last money shown keeps it; else its searched
    one."""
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
    """Hold the part of `read` in `state`, the view of one card change, in the unit the
    change reads it in: as an edited plan starts from the plan's prices, the change starts from
    `own`, the unit the card draws, and only the user's pick for the part comes before it
    (`_fetch_unit`), since prices named for other figures leave the card's as they are. A pick
    older than such words gives way to `own` too. A decision whose unit cannot be read is left
    as it is, and `serve_part` refuses by it."""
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
    """The one unit a plan, or a fetch of one part, reads its money, `entries`, in: the unit the
    user chose for them (`governing`); else the prices they `named` in their latest message
    naming any, where every one of `entries` offers them (`_named_unit`); else the unit the plan
    it edits reads one in; else the unit the conversation holds one in; else the unit of `last`,
    those the last turn that showed money used, where each of `entries` offers exactly it; else,
    as a fetch chooses, constant prices where one with constant prices to offer is read over
    several years, and current prices where none is. That fetch rule comes first where `last`
    was only the default for one year and it chooses constant prices.
    `None` for a plan reading no money."""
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
    """The unit of money nobody has decided yet: that of `last` where each of `unworded`, the
    `entries` whose search names no prices, offers it, else the default (`_plan_basis`)."""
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
    """The units a part no operation combines with another may be read in, best first: the
    one the plan being edited reads it in, the plan's, then its own. Without a choice of the
    user's, a part in another currency keeps it and takes the plan's prices in it."""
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
    """The units the words of a search fixed for `entries` (`_KeyUnit.worded`), best first."""
    units = [(entry.rank, unit) for entry in entries if (unit := entry.worded) is not None]
    if not units:
        return []
    best = _prevailing(units)
    return [best, *(unit for _, unit in units if unit != best)]


def _shared(units: Sequence[UnitChoice | None]) -> list[UnitChoice]:
    """The one unit all of `units` are, or none."""
    first = units[0] if units else None
    return [first] if first is not None and all(unit == first for unit in units) else []


# The units a part could not be read in, each with the refusal that said so.
type _Barred = dict[tuple[str, str], UnitNotServed]


def _first_served(
    ladder: Sequence[UnitChoice],
    members: Mapping[str, _KeyUnit],
    barred: _Barred,
    currencies: HeldCurrencies,
) -> UnitChoice | UnitNotServed:
    """The first unit of `ladder` that every one of `members` can be read in. One no member
    is known to lack comes before one that a part lists no way to. The last refusal
    where every unit is `barred`."""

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
    """`sets` of part keys, those sharing a key merged."""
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
    """Move to current prices, each in its own currency, the amounts of each of `tables`, those
    one table shows side by side, that `_solved` left in different prices, with the amounts
    `grouped` holds them to and those other tables show beside them. All of these move, or
    none where one is not served in current prices, or is in constant ones that the user or
    the plan chose."""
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
    """Settle the unit each part is read in, one for the plan (`_plan_basis`). Parts that
    operations hold to one unit, or a ratio of money divides (`_groups`), are read in one:

    - the one unit the user chose for them, or a refusal;
    - the unit the words of a search fixed for one of them (`_in_words`), else as below;
    - the plan's unit, else current prices, else the one unit the parts whose
      prices no read chooses are served in.

    Amounts only shares and ratios of money read (`_KeyUnit.share`) are read in current
    prices, and leave the plan's unit to the other amounts: constant prices use a price index of
    each provider's or country's own, so a share of them is another share.

    Any other part is read in the plan's unit, else its own, else current prices. Amounts one
    of `tables` shows side by side that come out in different prices are read in current ones
    (`_level_tables`). `barred` holds the units a part could not be read in. In a conversation whose parts take no default
    (`choosing` unset) only the parts with a decision and those a share reads take a unit."""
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


# What the planner can do where amounts cannot be combined. No answer to a question of the
# planner's is read as a choice of prices, so it asks none and the reader is told what to ask for.
_LEFT_OUT = "Leave the calculation out and show the amounts apart"
_ASK_CURRENT = "or decline the ask; the reader is told that they can ask for current prices"
_NO_CURRENT = "or decline the ask; the reader is told that current prices do not work either"
_DECLINE = "Decline the ask; the reader is told why"


def _told_apart(cause: str, units: Sequence[UnitChoice]) -> UnitRefused:
    """What the refusal of a calculation over amounts wanted in `units` tells, for `cause`:
    current prices are the reader's way on where any amount was wanted in constant ones, and
    none where they were what failed."""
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
    """The refusal of the first two amounts in constant prices of one base year that an
    operation combines or a ratio divides and Search words in different ones, as "donor prices" on
    one and "recipient prices" on the other: dfo-apis computes over no amounts deflated by
    different prices."""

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
    """The refusal of the first operation over amounts the user chose two units for, one of
    them by a pick (`_KeyUnit.picked`), on the read it was picked for. Two units the plan
    states are the compiler's to refer, with its own repair."""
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
    """Why a read is moved to another series, which its refusal names
    (`_not_served`). `unit` says why it is read in its unit:

    - `stated`: the plan states the unit on it;
    - `decided`: the conversation decided its part's unit;
    - `paired`: an operation combines it with `beside`, read in the unit;
    - `stated_elsewhere`: the plan states the unit on `beside`, another read
      of its part that no operation combines with it;
    - `plan`: the plan reads its amounts of money in the unit;
    - `share`: only shares and ratios of money read it, in current prices;
    - `form`: it is already in the unit, which its source does not state whole, and moves only
      to be read by request.

    `form` names the member of its operations read by request whose form it
    takes, if any, and `combined` says whether an operation combines the read with another
    amount."""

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
    """The refusal of `read`, which no series serves in `unit`, by request
    when `by_request`, for `cause`, and `engine`, dfo-apis' own reason, where it gives one:
    naming why it is read there (`_Why`) and,
    as its partners, the requirements an operation combines it with that
    gave it its unit or form."""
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
    """The route 5 edit that stores the series serving `read`'s part in `unit` over its
    source's window. In the part's `searched` unit it is the part itself with the
    window of a `/v2` source set, `include` kept on every kind, and the source's
    `open_roles` where the part's definition leaves one of them unstated. Else it is the source's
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
        # source is a series in another unit, a pricing copy among them. A side the read's
        # dataset opens and the part's definition does not state stays open.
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
    """A plan read moved to a series (`_series_source`): the series' `source`, and the
    `served` series to keep, with the route 5 edit that stores it (`Served.edit`)."""

    source: SelectedSource
    served: Served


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
    the plan states (`PricedPlan`), and each moved requirement's series' block (`blocks`).
    `stated` holds the datasets the plan's requirements state."""

    stated: Collection[str | None]
    moved: dict[str, SelectedSource] = field(default_factory=dict)
    pins: dict[str, str] = field(default_factory=dict)
    copies: list[WindowedPin] = field(default_factory=list)
    series: list[Served] = field(default_factory=list)
    found: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    blocks: dict[str, Mapping[str, Any]] = field(default_factory=dict)

    def rename(self, names: Mapping[str, str | None]) -> None:
        """Hold what each requirement of `names` moved to under the name it maps to, and drop it
        where that is `None`."""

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
        """Move `read` to `priced`, the series serving its part in `target`'s unit."""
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
        # A series the plan itself states is that dataset, pinned as itself, since the plan
        # holds one origin for each pin. Any other is a copy of the read's part.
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
    """The `unit` a read is moved to, whether `by_request`, and why
    (`_Why`)."""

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
    """The unit and form each read is moved to, by requirement, for the reads
    that move; each read moves at most once.

    A read's unit is its stated unit, else its key's. A read with no unit,
    or whose own source's unit cannot be read (`_own_unit`), keeps its form
    and links no reads. In a component (`_components`) of two or more
    reads with a unit, holding one unit, a member whose own source says it is in the unit
    stays, whatever form its source states the unit in (`source_served_unit`): `CurrencyUSD`,
    `USDollar` and a request for current US dollars are one unit. Where every member is
    in the unit by one ref, none moves. Any other member moves onto the series requesting
    the unit, a stated read included, into the unit it states: one out of the unit, or one
    whose source names a currency and not its prices, which no operation pairs. A
    component holding two units moves no read by form; the compile refers it. Any
    other unstated read with a unit moves where its own source is not known to be in it, by the part's own route
    (`_series_wanted`), as a fetch of the part does (`serve_part`), and any
    other stated read moves the same way where its own source is known to
    be in another unit. A conversation whose parts take no default
    (`choosing` unset) forms only components holding a part the user
    picked, moves no stated read outside them, and reads any other as
    discovered.

    Each move carries why (`_Why`). A read out of its unit moves for the
    plan's statement or its key's unit (`_key_why`), and names a member of
    its operations read by request, if any, whose form it takes too. One in
    its unit whose source leaves its prices unstated moves for its form only, beside a
    member of its operations read by request, else one moving in from another unit, else
    its nearest neighbour with a unit, which moves onto the request too."""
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
        held = [unit_of[read.id] for _, read in component if read.id in unit_of]
        if len({unit.model_dump_json() for _, unit in held}) != 1:
            continue
        at = {read.id: (own[read.id] == unit, _by_request(read.source)) for read, unit in held}
        formed.update(at)
        refs = {read.source.unit_ref for read, _ in held}
        by_ref = all(in_unit and not by_request for in_unit, by_request in at.values())
        if by_ref and len(refs) == 1:
            continue
        # The members that make the component read by request: those read so,
        # then those moving in from another unit.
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
        # A stated read moves only from a source known to be in another unit,
        # and in a conversation whose parts take no default it is unpicked.
        if read.stated is not None and (not choosing or own[requirement_id] is None):
            continue
        if own[requirement_id] != unit:
            targets[requirement_id] = _Target(unit, False, why_of[requirement_id])
    return targets


def _key_why(entry: _KeyUnit, near: Sequence[str]) -> _Why:
    """Why an unstated read of `entry`'s part, combined by the plan's operations with the
    requirements `near`, is read in the part's unit: only shares read it;
    the conversation holds the part in it; the plan states it on a read of the part
    elsewhere; an operation combines the read with another part's; or the plan reads its
    amounts of money in it (`_plan_basis`)."""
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
    """Each key of `reads` with the unit it is read in (`_solved`) and the reads moved to
    the series serving them in it, or the refusal of the first that cannot be. Search alone
    knows whether it serves a part in a unit, or deflates two parts by the same prices
    (`_priced_apart`), so a unit refused for a part is barred for it and the plan is settled
    again with the next one. `ratios` are the plan's ratios of money (`_money_ratios`), whose
    amounts are read in one unit, and `shares` the requirements only shares and these read.
    Where one of them has no current prices, it and those its share pairs it with are settled
    as other amounts are."""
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
    """A read of a reading a draft makes: its step `id`, the dataset `spec_id` and its
    `source`, the `years` it covers where known, and the unit the user `picked` for it."""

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
    """The unit a plan over `reads` settles each in before Search is asked, by step id, as
    `price_plan_reads` settles them (`_solved`), with Search's words for it where the dataset is
    served in it, which name whose prices deflated it (`unit_label`). `combined` holds the
    reads each operation holds to one unit, `tabled` those each join sets side by side, and `editing` is the plan a draft edits. None for a read of no money, or for any where the
    plan is refused."""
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
    """Move the reads of `keyed` to their units on `moves`, or the refusal of the first, in
    the order of `keyed`, that cannot be. Their series are read at once (`_series_source`), by
    request where a target says so."""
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
    """Whether `read` is an amount of money, in a unit its requirement states or its own."""
    return read.stated is not None or _searched([read]) is not None


def _money_ratios(translation: Translation, reads: Sequence[_PlanRead]) -> frozenset[str]:
    """The ratios of `translation` that divide money by money, whose two amounts are read in one
    unit. One of money per person, or per any other count, does not, and neither does one of the
    same parts on both sides, as aid in one year over the same aid in another: that is a change
    over time."""
    parts = {read.id: read.part.key for read in reads if _of_money(read)}
    operations = {operation.id: operation for operation in translation.operations}
    ratios = set()
    for ratio, sides in quotient_sides(operations).items():
        top, bottom = ({parts[each] for each in side if each in parts} for side in sides)
        if top and bottom and top != bottom:
            ratios.add(ratio)
    return frozenset(ratios)


def _split_for_shares(plan: Plan, reads: Sequence[_PlanRead], ratios: Collection[str]) -> Plan:
    """`plan` with each amount of money among `reads` that a share, or one of `ratios`, and
    something else both read copied for the share (`with_share_copies`). A share or a ratio of a
    change over time (`divides_change`) reads the amounts of that change."""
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
    """Each share and ratio of money in `split` (`share_ids`), whose amounts are among `money`,
    with whether `keyed` settled all of these in current prices for it."""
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
    """`translation`, or that of `plan` where it holds copies for its shares, each reading the
    source `discovered` for the requirement it copies."""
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
    """`refused` naming each of `copies` by the requirement it copies, the one the planner
    wrote."""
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
    """The requirements `copies` maps a copy to that are read in another unit than it."""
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
    """`plan`'s retrievals, translated as `translation` over the sources
    `discovered`, each reading its part in the part's one unit, as every
    other reader of the part reads it (`part_unit`).

    The plan reads its amounts of money in one unit (`_plan_basis`): the one the user
    chose; else, where it edits a plan, the one that plan reads; else the one the
    conversation holds data of the plan in, constant prices before current ones and the
    latest decided first; else the one the last turn that showed money used, where every
    amount offers it; else, as a fetch chooses, constant prices over several years and
    current prices over one. Three things leave it (`_solved`).
    Amounts compared or added that cannot all be read in the plan's unit are read in current
    prices. An amount nothing combines that cannot be read in it keeps its own, or is read in
    current prices where that is not served either. Amounts a join shows side by side in one
    table that would be in different prices are read in current prices too, where each is served
    in them and the user chose constant prices for none. A requirement stating a unit keeps it, and a unit the user chose for a part gives way to
    no other: the plan is referred back where it cannot be served.

    A share, or a ratio of two amounts of money (`_money_ratios`), is worked out in current
    prices (`harness.plan.model.plan.Plan.money_shares`), whatever unit the user, the
    conversation, or the
    plan gives its amounts. An amount the plan also shows, or calculates from otherwise, is
    copied for the share (`harness.plan.model.plan.Plan.share_copies`) where the two are read
    in different units. A share or a ratio of a change over time (`divides_change`) reads the
    amounts of that change instead, in the change's prices, so it is what dividing the changes
    shown gives.

    Reads are grouped by part key, a part is read in one unit, and each part undecided
    before the plan records the unit it was read in (`_record`), so a later read of it shows
    the same prices. A conversation whose parts take no default (`may_record`) has its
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
    get_data: GetData, args: dict[str, Any], deadline: float | None
) -> dict[str, Any] | _SeriesFailed:
    """`get_data`'s answer to `args`, a read of a series within `deadline` seconds, one with no
    observations included, or `_SeriesFailed` for a refusal or a call that
    raised."""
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
    again: bool = False,
) -> _SeriesServed | _SeriesFailed:
    """Serve `part`, whose block is `block`, in `unit` as `args`, the part's
    `get_data` arguments, read it: through the series held for the scope's
    facets (`_held_series`), else the one `resolve_series` answers, linked
    to the part once it serves or replays a read this turn. A refusal naming
    a stale or unheld series (`RESOLVE_AGAIN`) resolves it again, once. With `again`, a read
    of the part in another unit came before, and this one keeps to what is left of the turn."""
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
                return _SeriesFailed(
                    resolved.reason,
                    retryable=resolved.retryable,
                    fetched=False,
                    unsent=resolved.unsent,
                )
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

    - `user` or `default`: the unit decided, on every read of the part, a pick older than
      other prices the user named replaced by those first (`_take_the_newest_words`). A
      block, or a scope naming the unit, in it is read as asked; another
      scope unit refuses `unit_not_served`; else the part is read through
      the series in that unit, or refused `unit_not_served` when none
      serves it (a resolve refused, a call that raised, a stale series
      after its retry, or a refusal naming the series,
      `harness.cards.units.series.SERIES_REFUSALS`), when no block is held to resolve one, or when
      the unit decided cannot be read. A new answer reads a `default` part no series
      serves in current prices, saying so, as a plan does; a card change is refused.
      Any other refusal of the series is the part's own, its code, fix and mode kept. A `default` result names the
      unit served.
    - `default_refused`: read as asked, the result saying why where it
      would have defaulted.
    - none: when this reader may record (`may_record`), a first read that
      decides (`first_read`) records, the first of the turn's reads of the
      part waiting on none (`deciding`, keyed by `turn` and key): a scope
      naming the unit decides `default_refused`; any other is read in the unit a
      plan would choose for the part (`_fetch_unit`), where that is its searched
      one decided `default_refused` over one period and `default` over several; another
      unit whose series serves decides `default`, an answer with no observations
      included, and one whose series fails `default_refused`, the part then
      read as asked within what is left of the turn. Figures do not
      leave the prices the reader last saw for less: a passing fault of the series refuses
      the read, and so does a scope naming other prices that the user did not
      (`kept_from`). A read that loses the
      write to another (`decide_price` returns the decision held) is read by
      that decision. Any other read is as asked.

    A series answer with no observations is the part's answer, with no
    second `get_data`. Every series that serves is linked to the part, its block kept.
    """
    scope = gate_scope(args)
    read, readable = PartRead(part, block=block, scope=scope), surface is not None
    held = part_unit(state, read, readable=readable)
    if decides and _take_the_newest_words(state, held):
        held = part_unit(state, read, readable=readable)
    # The block the part's key and verdict were read by is the one it is read by.
    block = held.part.block
    identity = held.part.key
    wanted = held.wanted
    currencies = held_currency_offers(state)

    async def in_current(unit: UnitChoice, failed: _SeriesFailed) -> Gated | None:
        """The read of the part in current prices, its result saying why it is not in `unit`,
        its default, which `failed`; a refusal asking again may settle where a passing fault
        stopped it; `None` where no current prices serve the part either."""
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
                # The series refused the scope, as the part would: the part's
                # own refusal, the series named as the part where the model reads it.
                return Gated(attempt.sent or args, None, entry, attempt.served, attempt.refused)
            if (
                source == "default"
                and decides
                and not attempt.passing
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
                    retryable=attempt.again,
                    currencies=currencies,
                ),
            )
        return Gated(
            attempt.args, None, entry, attempt.served, attempt.data, replayed=attempt.replayed
        )

    def shown(prices: UnitPrices) -> bool:
        """Whether the last money the reader saw is in `prices`, whatever its currency."""
        return any(each.unit.prices is prices for each in last_seen(state))

    def kept_from(asked: UnitChoice) -> UnitChoice | None:
        """The unit a fetch naming no unit reads the part in, in the prices last shown, where the
        scope names `asked`, a unit the reader did not see and no words of the user's name. `None` for
        none, and where the user names another currency, which that unit would not show."""
        named = prices_for_data()
        if named is not None and _named(named, asked):
            return None
        if any(each.unit == asked for each in last_seen(state)):
            return None
        unnamed = part_unit(state, replace(read, scope=_without_unit(scope)), readable=readable)
        unit = _fetch_unit(state, unnamed, prices_asked(state))
        if unit is None or unit == asked:
            return None
        if unit.currency != asked.currency and _in_other_money(current_user_message.get(), unit):
            return None
        return unit if shown(unit.prices) else None

    async def first(  # noqa: PLR0911 -- one read per way the first fetch of a part is settled
        verdict: AsSearched | Open,
    ) -> Gated:
        named = _names_unit(scope)
        asked = _scope_unit(scope)
        if asked is not None and (kept_unit := kept_from(asked)) is not None:
            said = _switching_words(state, held, asked)
            return Gated(
                args,
                block,
                refusal=unit_kept(part, block, kept_unit, asked, said=said, currencies=currencies),
            )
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
            if attempt.passing and shown(unit.prices):
                return Gated(
                    args,
                    block,
                    refusal=unit_refusal(
                        part,
                        block,
                        unit,
                        attempt.reason,
                        retryable=attempt.again,
                        currencies=currencies,
                    ),
                )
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
            # Another read decided the part while this one read its series:
            # the part is read by the decision held.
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
