"""Turn record prices: the prices form a plan card offers and the price default it falls back to."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple

from harness.cards.units.offer import constant_unit, converts_both_bases, served_unit
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.search.dataset_definition import NO_HELD_CURRENCIES, HeldCurrencies
from harness.plan.search.part_reads import states_price_bases
from harness.wire.units import UnitChoice, UnitPrices

type PricesForm = Literal["unit", "options", "closed"]


# Why a part's prices take no default (`price_default`): its window covers one
# period or none (`single_period`), the request bound the prices
# (`prices_bound`), the part is not money in current prices
# (`not_current_money`), the block keeps no `/v2` part stating the price bases
# (`bases_not_listed`) or the part serves no constant route the harness can read
# (`constant_not_served`), the parts share no constant unit in the currency they
# are served in (`no_shared_unit`), or the constant reading offered is one whose
# unit no block on record states (`sibling_unit_unread`).
type PriceDefaultOff = Literal[
    "single_period",
    "prices_bound",
    "not_current_money",
    "bases_not_listed",
    "constant_not_served",
    "no_shared_unit",
    "sibling_unit_unread",
]


def single_period(window: Mapping[str, Any] | None) -> bool:
    """Whether `window`, a settled window (`harness.pipeline.contracts.settled_window`),
    covers one period or none: figures over it take no price default."""
    return not isinstance(window, Mapping) or window.get("start") == window.get("end")


def _prices_closed(
    block: Mapping[str, Any], window: Mapping[str, Any] | None
) -> PriceDefaultOff | None:
    """Why the part's prices are closed by its window or its unit, `None` when the
    window spans several years of money served in current prices (`served_unit`)."""
    if single_period(window):
        return "single_period"
    unit = served_unit(block)
    if unit is None or unit.prices is UnitPrices.CONSTANT:
        return "not_current_money"
    return None


def _prices_open(block: Mapping[str, Any], window: Mapping[str, Any] | None) -> bool:
    """True when the part's window spans several years of money the request left in
    current prices."""
    return _prices_closed(block, window) is None


def prices_form(
    block: Mapping[str, Any],
    *,
    window: Mapping[str, Any] | None,
    other_prices: Sequence[Mapping[str, Any]],
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> PricesForm:
    """How a `definite` part's prices question is asked: "unit", "options" or "closed".
    `currencies` is the conversation's held map of route 7's currencies by dataset
    (`harness.plan.search.part_reads.dataset_currencies`).

    Prices are open when the part's `window` (`harness.pipeline.contracts.settled_window`)
    spans more than one year and the `/v2` part its spec block keeps is served in money
    at current prices (`harness.cards.units.offer.served_unit`). An open part is still
    closed unless its block states the price bases (`states_price_bases`). Then:

    - "unit": a currency the part converts into serves both bases
      (`harness.cards.units.offer.converts_both_bases`): route 7's held currencies of
      its dataset, else the units its unit axis lists.
    - "options": otherwise, an `other_prices` offer (`harness.pipeline.contracts.measure_choice`)
      carries the spec_id of the constant reading.
    - "closed": otherwise.
    """
    if not _prices_open(block, window) or not states_price_bases(block):
        return "closed"
    if converts_both_bases(block, currencies=currencies):
        return "unit"
    if any(offer.get("spec_id") for offer in other_prices):
        return "options"
    return "closed"


class PriceDefault(NamedTuple):
    """The unit figures read over several years default to (`price_default`):
    `unit`, constant prices at a base year, and `route`, how its series is
    read: `unit_request`, the part re-read in `unit` through Search's request
    form (`harness.cards.units.series.resolve_series`), or `sibling`, the
    constant reading Search offered beside the part, `spec_id`."""

    unit: UnitChoice
    route: Literal["unit_request", "sibling"]
    spec_id: str | None = None


class NoPriceDefault(NamedTuple):
    """Figures that keep the prices they are served in, and why (`PriceDefaultOff`)."""

    reason: PriceDefaultOff


def price_default(
    blocks: Sequence[Mapping[str, Any]],
    *,
    window: Mapping[str, Any] | None,
    other_prices: Sequence[Mapping[str, Any]],
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> PriceDefault | NoPriceDefault:
    """The unit the parts `blocks`, which must share one unit, are read in when
    the user left their prices open, DFO's house basis for figures read over
    several years: constant prices at the latest base year.

    It fires when `window` spans more than one period and every part's prices
    are open in the "unit" form (`prices_form`): money in current prices, with
    the part listing both bases. A part whose unit the user settled is the caller's to leave
    out, since a choice the user made replaces the default.

    - "unit" form: constant prices in the currency the parts are served in
      (`harness.cards.units.offer.served_unit`), at the base year the first part
      completes an unnamed one to, clamped into the base years every part serves
      (`harness.cards.units.offer.constant_unit`, with `currencies`, the held map),
      read by `unit_request`.
    - "options" form: no default (`sibling_unit_unread`): a constant reading
      `other_prices` offers is a dataset whose unit no block on record states.

    The parts move together or not at all: one part closed or on the options
    route, parts served in different currencies, or no constant unit every part
    serves leaves every part in its own prices.
    """
    for block in blocks:
        if (closed := _prices_closed(block, window)) is not None:
            return NoPriceDefault(closed)
        if not states_price_bases(block):
            return NoPriceDefault("bases_not_listed")
    offered = other_prices if len(blocks) == 1 else ()
    forms = [
        prices_form(block, window=window, other_prices=offered, currencies=currencies)
        for block in blocks
    ]
    if not forms or "closed" in forms:
        return NoPriceDefault("constant_not_served")
    if forms == ["options"]:
        return NoPriceDefault("sibling_unit_unread")
    served = [served_unit(block) for block in blocks]
    served_in = {unit.currency for unit in served if unit is not None}
    shared = None not in served and len(served_in) == 1
    unit = (
        constant_unit(blocks, currency=served_in.pop(), currencies=currencies) if shared else None
    )
    if unit is None:
        return NoPriceDefault("no_shared_unit")
    return PriceDefault(unit, "unit_request")


def open_prices(
    block: Mapping[str, Any],
    *,
    window: Mapping[str, Any] | None,
    other_prices: Sequence[Mapping[str, Any]],
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> list[dict[str, str]]:
    """The options of the prices choice a `definite` part leaves open, empty when its prices are closed (`prices_form`).

    The first option is the prices search read, with no spec_id. Each of
    the part's `other_prices` follows with its spec_id, or constant prices
    with none when search offers no other prices.
    """
    form = prices_form(block, window=window, other_prices=other_prices, currencies=currencies)
    if form == "closed":
        return []
    others = [dict(offer) for offer in other_prices] or [{"label": CONSTANT_PRICES}]
    return [{"label": CURRENT_PRICES}, *others]
