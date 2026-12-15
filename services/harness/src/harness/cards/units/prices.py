"""Turn record prices: the prices form a plan card offers and the price default it falls back to."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple

from harness.cards.units.offer import (
    constant_unit,
    converts_both_bases,
    held_currencies,
    served_unit,
)
from harness.pipeline.evidence.units import read_unit_dcid
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.search.alternatives import answered_part
from harness.plan.search.dataset_definition import NO_HELD_CURRENCIES, HeldCurrencies
from harness.wire.units import UnitChoice, UnitPrices

type PricesForm = Literal["unit", "options", "closed"]


def _bases_listed(block: Mapping[str, Any]) -> bool:
    """True when `block` states which price bases its series is served in: a `/v2`
    part always does, on its unit axis; a resolve block does with a
    `resolved.price_bases` list."""
    if answered_part(block) is not None:
        return True
    routes = (block.get("resolved") or {}).get("price_bases")
    return isinstance(routes, Sequence) and not isinstance(routes, str)


def _lists_both_bases(block: Mapping[str, Any], currencies: HeldCurrencies) -> bool:
    """True when `block` serves its series in current and in constant prices: a `/v2`
    part lists units in both on its unit axis (`converts_both_bases`); a resolve block's
    `resolved.price_bases` lists a current and a constant route.

    An absent list (search does not know the served bases) and an empty one
    (not money) both read as False, so prices are offered only on a listed route.
    """
    if answered_part(block) is not None:
        return converts_both_bases(block, currencies=currencies)
    routes = (block.get("resolved") or {}).get("price_bases")
    if not isinstance(routes, Sequence) or isinstance(routes, str):
        return False
    bases = {route.get("prices") for route in routes if isinstance(route, Mapping)}
    return {"current", "constant"} <= bases


def _converts_both_bases(block: Mapping[str, Any], currencies: HeldCurrencies) -> bool:
    """True when some currency `block` converts into serves current years and constant
    years with a base-year range: as route 7's currencies `currencies` holds for its
    dataset state it, else on a `/v2` part's unit axis (`converts_both_bases`), else on
    `resolved.unit_conversion`, read for a version 1 reading with no import link that
    holds route 7's currencies."""
    if answered_part(block) is not None or held_currencies(block, currencies) is not None:
        return converts_both_bases(block, currencies=currencies)
    resolved = block.get("resolved") or {}
    conversion = resolved.get("unit_conversion")
    listed = conversion.get("currencies") if isinstance(conversion, Mapping) else None
    return any(
        isinstance(currency, Mapping)
        and currency.get("current_years") is not None
        and currency.get("constant_years") is not None
        and currency.get("base_year_min") is not None
        and currency.get("base_year_max") is not None
        for currency in listed or ()
    )


# Why a part's prices take no default (`price_default`): its window covers one
# period or none (`single_period`), the request bound the prices
# (`prices_bound`), the part is not money in current prices
# (`not_current_money`), Search states no `price_bases` (`bases_not_listed`)
# or serves no constant route the harness can read (`constant_not_served`),
# the parts share no constant unit in the currency they are served in
# (`no_shared_unit`), or the constant reading offered names no base year in
# its unit id (`sibling_unit_unread`).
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
    """Why the part's prices are closed by its window, its request or its unit,
    `None` when the window spans several years of money the request left in
    current prices."""
    if single_period(window):
        return "single_period"
    unit = ((block.get("resolved") or {}).get("facets") or {}).get("unit") or {}
    if (unit.get("request_basis") or {}).get("prices") == "bound":
        return "prices_bound"
    identity = (block.get("definition") or {}).get("identity") or {}
    request = ((identity.get("facets") or {}).get("unit") or {}).get("request")
    if isinstance(request, Mapping) and request.get("prices") is not None:
        return None if request["prices"] == "current" else "not_current_money"
    ref = unit.get("ref")
    reading = read_unit_dcid(ref if isinstance(ref, str) else None)
    if reading.currency in (None, "PPP") or reading.prices == "constant":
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
    (`harness.cards.units.offer.held_currencies`).

    Prices are open when the part's `window` (`harness.pipeline.contracts.settled_window`)
    spans more than one year, its spec block's unit is money in current
    prices, and the request did not bind the prices. The unit's prices are
    the request's (`definition.identity.facets.unit.request.prices`) when
    search bound the unit through the request form, and otherwise the
    native unit's own: a currency unit id with no constant base year
    (`harness.pipeline.evidence.units.read_unit_dcid` on `resolved.facets.unit.ref`). The
    request bound the prices when `resolved.facets.unit.request_basis.prices`
    is `bound`.

    An open part is still closed unless the harness holds a concrete way to
    serve both bases. A `/v2` part must list a unit in current and one in constant
    prices of one currency on its unit axis, and takes the "unit" form. A resolve
    block's `resolved.price_bases` must list a current and a constant route; an absent
    list is closed. Then:

    - "unit": `resolved.unit_conversion` has a currency serving both bases.
    - "options": otherwise, an `other_prices` offer (`harness.pipeline.contracts.measure_choice`)
      carries the spec_id of the constant reading.
    - "closed": otherwise.
    """
    if not _prices_open(block, window):
        return "closed"
    if not _lists_both_bases(block, currencies):
        return "closed"
    if _converts_both_bases(block, currencies):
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
    are open in the "unit" or "options" form (`prices_form`): money in
    current prices whose request did not bind the prices, with Search listing
    both bases. A part whose unit the user settled is the caller's to leave
    out, since a choice the user made replaces the default.

    - "unit" form: constant prices in the currency the parts are served in
      (`harness.cards.units.offer.served_unit`), at the base year the first part
      completes an unnamed one to, clamped into the base years every part serves
      (`harness.cards.units.offer.constant_unit`, with `currencies`, the held map),
      read by `unit_request`.
    - "options" form, for one part: the first reading of `other_prices` whose
      unit id (`harness.pipeline.evidence.units.read_unit_dcid` on its identity's unit
      facet) names constant prices, at that base year, read as that `sibling`.

    The parts move together or not at all: one part closed, a part on the
    options route beside others, parts served in different currencies, or no
    constant unit every part serves leaves every part in its own prices.
    """
    for block in blocks:
        if (closed := _prices_closed(block, window)) is not None:
            return NoPriceDefault(closed)
        if not _bases_listed(block):
            return NoPriceDefault("bases_not_listed")
    offered = other_prices if len(blocks) == 1 else ()
    forms = [
        prices_form(block, window=window, other_prices=offered, currencies=currencies)
        for block in blocks
    ]
    if not forms or "closed" in forms:
        return NoPriceDefault("constant_not_served")
    if forms == ["options"]:
        return _sibling_default(blocks[0], other_prices)
    served = [served_unit(block) for block in blocks]
    served_in = {unit.currency for unit in served if unit is not None}
    shared = None not in served and len(served_in) == 1
    unit = (
        constant_unit(blocks, currency=served_in.pop(), currencies=currencies) if shared else None
    )
    if unit is None:
        return NoPriceDefault("no_shared_unit")
    return PriceDefault(unit, "unit_request")


def _sibling_default(
    block: Mapping[str, Any], other_prices: Sequence[Mapping[str, Any]]
) -> PriceDefault | NoPriceDefault:
    """The first of `other_prices` whose definition among `block`'s
    `resolved.alternative_measures` states constant prices at a base year in
    its unit id."""
    definitions = {
        definition.get("spec_id"): definition
        for alternative in (block.get("resolved") or {}).get("alternative_measures") or ()
        if isinstance(alternative, Mapping)
        and isinstance(definition := alternative.get("definition"), Mapping)
    }
    for offer in other_prices:
        definition = definitions.get(offer.get("spec_id"))
        if definition is None:
            continue
        identity = definition.get("identity") or {}
        ref = ((identity.get("facets") or {}).get("unit") or {}).get("ref")
        reading = read_unit_dcid(ref if isinstance(ref, str) else None)
        if reading.currency is None or reading.prices != "constant" or reading.base_year is None:
            continue
        unit = UnitChoice(
            currency=reading.currency, prices=UnitPrices.CONSTANT, base_year=reading.base_year
        )
        return PriceDefault(unit, "sibling", str(offer["spec_id"]))
    return NoPriceDefault("sibling_unit_unread")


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
