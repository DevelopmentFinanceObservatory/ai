"""The prices form a part is asked in, and the unit it defaults to when the user left its prices
open.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple

from harness.cards.units.offer import constant_unit, converts_both_bases, served_unit
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.search.dataset_definition import NO_HELD_CURRENCIES, HeldCurrencies
from harness.plan.search.part_reads import prices_assumed, prices_bound
from harness.wire.units import UnitChoice, UnitPrices

type PricesForm = Literal["unit", "closed"]


# Why a part's prices take no default. `prices_bound` is a price basis the question's words fixed.
type PriceDefaultOff = Literal[
    "single_period",
    "prices_bound",
    "not_current_money",
    "constant_not_served",
    "no_shared_unit",
]


def single_period(window: Mapping[str, Any] | None) -> bool:
    """Whether `window` covers one period or none: figures over it take no price default."""
    return not isinstance(window, Mapping) or window.get("start") == window.get("end")


def _prices_closed(
    block: Mapping[str, Any], window: Mapping[str, Any] | None
) -> PriceDefaultOff | None:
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
    """ "unit" for money in current prices over several years, where the words left the basis open
    and some currency serves both bases.
    """
    if _prices_closed(block, window) is not None:
        return "closed"
    return "unit" if converts_both_bases(block, currencies=currencies) else "closed"


class PriceDefault(NamedTuple):
    """Constant prices at a base year, which re-reading the part through a route 5 edit gives."""

    unit: UnitChoice


class NoPriceDefault(NamedTuple):
    """Figures that keep the prices they are served in, and why."""

    reason: PriceDefaultOff


def price_default(
    blocks: Sequence[Mapping[str, Any]],
    *,
    window: Mapping[str, Any] | None,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> PriceDefault | NoPriceDefault:
    """The unit `blocks`, parts that must share one, are read in when the user left their prices
    open: constant prices at the latest base year, DFO's house basis for figures over several
    years.

    The parts move together or not at all. A currency alone, as in "in euros", leaves the basis
    open. The caller leaves out a part whose unit the user settled, since that choice replaces the
    default.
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
    """The prices a `definite` part's unit question can ask about, empty when they are closed."""
    if prices_form(block, window=window, currencies=currencies) == "closed":
        return []
    return [{"label": CURRENT_PRICES}, {"label": CONSTANT_PRICES}]
