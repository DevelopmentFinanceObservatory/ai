"""Turn record prices: the prices form a plan card offers and the price default it falls back to."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple

from harness.cards.units.offer import constant_unit, converts_both_bases, served_unit
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.search.dataset_definition import NO_HELD_CURRENCIES, HeldCurrencies
from harness.plan.search.part_reads import prices_assumed, prices_bound
from harness.wire.units import UnitChoice, UnitPrices

type PricesForm = Literal["unit", "closed"]


# Why a part's prices take no default (`price_default`): its window covers one
# period or none (`single_period`), the question's words fixed its price basis
# (`prices_bound`), the part is not money in current prices
# (`not_current_money`), no currency the part converts into serves both bases
# (`constant_not_served`), or the parts share no constant unit in the currency they
# are served in (`no_shared_unit`).
type PriceDefaultOff = Literal[
    "single_period",
    "prices_bound",
    "not_current_money",
    "constant_not_served",
    "no_shared_unit",
]


def single_period(window: Mapping[str, Any] | None) -> bool:
    """Whether `window`, a settled window (`harness.pipeline.contracts.settled_window`),
    covers one period or none: figures over it take no price default."""
    return not isinstance(window, Mapping) or window.get("start") == window.get("end")


def _prices_closed(
    block: Mapping[str, Any], window: Mapping[str, Any] | None
) -> PriceDefaultOff | None:
    """Why the part's prices are closed by its window, its question's words or its
    unit, `None` when the window spans several years of money served in current prices
    (`served_unit`) at a price basis the words left open (`prices_bound`)."""
    if single_period(window):
        return "single_period"
    if prices_bound(block):
        return "prices_bound"
    unit = served_unit(block)
    if unit is None or unit.prices is UnitPrices.CONSTANT:
        return "not_current_money"
    return None


def prices_form(
    block: Mapping[str, Any],
    *,
    window: Mapping[str, Any] | None,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> PricesForm:
    """Whether a `definite` part's prices are asked as a unit ("unit") or not at all
    ("closed"). `currencies` is the conversation's held map of route 7's currencies by
    dataset (`harness.plan.search.part_reads.dataset_currencies`).

    The part is asked its unit when its `window`
    (`harness.pipeline.contracts.settled_window`) spans more than one year, the `/v2`
    part its spec block keeps is served in money at current prices
    (`harness.cards.units.offer.served_unit`) at a price basis the question's words
    left open (`harness.plan.search.part_reads.prices_bound`), and a currency the part converts into
    serves both bases (`harness.cards.units.offer.converts_both_bases`): route 7's held
    currencies of its dataset, else the units its unit axis lists.
    """
    if _prices_closed(block, window) is not None:
        return "closed"
    return "unit" if converts_both_bases(block, currencies=currencies) else "closed"


class PriceDefault(NamedTuple):
    """The unit figures read over several years default to (`price_default`):
    `unit`, constant prices at a base year, read by re-reading the part in `unit`
    through a route 5 edit (`harness.cards.units.series.resolve_series`)."""

    unit: UnitChoice


class NoPriceDefault(NamedTuple):
    """Figures that keep the prices they are served in, and why (`PriceDefaultOff`)."""

    reason: PriceDefaultOff


def price_default(
    blocks: Sequence[Mapping[str, Any]],
    *,
    window: Mapping[str, Any] | None,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> PriceDefault | NoPriceDefault:
    """The unit the parts `blocks`, which must share one unit, are read in when
    the user left their prices open, DFO's house basis for figures read over
    several years: constant prices at the latest base year.

    It fires when `window` spans more than one period and every part's prices
    are open: money at a price basis the user's words left open, in current prices
    (`prices_form`) or in constant ones nobody asked for, with the part listing both bases. A currency alone, as in "in
    euros", leaves the basis open. A part whose unit the user settled is the caller's to leave out, since a
    choice the user made replaces the default. The unit is constant prices in the
    currency the parts are served in (`harness.cards.units.offer.served_unit`), at
    the base year the first part completes an unnamed one to, or the nearest
    every part serves (`harness.cards.units.offer.constant_unit`, with
    `currencies`, the held map).

    The parts move together or not at all: one part closed, parts served in
    different currencies, or no constant unit every part serves leaves every part in
    its own prices.
    """
    for block in blocks:
        closed = _prices_closed(block, window)
        # Constant prices nobody asked for, as a search the model worded finds, take the default
        # base year.
        if closed is not None and (closed != "not_current_money" or not prices_assumed(block)):
            return NoPriceDefault(closed)
    if not blocks or not all(converts_both_bases(b, currencies=currencies) for b in blocks):
        return NoPriceDefault("constant_not_served")
    served = [served_unit(block) for block in blocks]
    served_in = {unit.currency for unit in served if unit is not None}
    shared = None not in served and len(served_in) == 1
    unit = (
        constant_unit(blocks, currency=served_in.pop(), currencies=currencies) if shared else None
    )
    if unit is None:
        return NoPriceDefault("no_shared_unit")
    return PriceDefault(unit)


def open_prices(
    block: Mapping[str, Any],
    *,
    window: Mapping[str, Any] | None,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> list[dict[str, str]]:
    """The prices a `definite` part's unit question can ask about, empty when its
    prices are closed (`prices_form`): the prices search read, current, then
    constant prices."""
    if prices_form(block, window=window, currencies=currencies) == "closed":
        return []
    return [{"label": CURRENT_PRICES}, {"label": CONSTANT_PRICES}]
