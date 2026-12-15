"""The units a question or a card offers for money DFO converts, read off Search's spec blocks.

The currencies dfo-apis converts a dataset to, route 7's `role=currency` items, are held
once per dataset in the conversation's state
(`harness.turn.slots.units.held_currency_offers`), never on a block, and each reader
here takes that map (`HeldCurrencies`) beside the blocks: each currency's code and
noun, the roles whose one place has it as national currency, and its conversion at
current and at constant prices, with the base-year range and the base year an unnamed
one completes to, each with the ready route 5 edit stating it (`held_edit`). A block
whose dataset has none held, as a `/v2` part whose route 7 read failed or a series'
block a unit edit described, states what its dataset converts into on the part's unit
alternatives (`harness.plan.search.alternatives.unit_alternatives`): the unit it is
served in, marked active, and each other unit with the ready route 5 edit storing the
dataset in it, each stating its unit and the currency's noun on `params.unit`. A
currency serves the prices those units list, and constant prices over the base years
they list, first to last. A resolve block, a version 1 reading a stored conversation
kept, states it on `resolved.unit_conversion`, read only where no import link of the
dataset holds route 7's currencies:
each currency with the years it serves in current and in constant prices,
the base-year range of its constant prices, the base year an unnamed one
completes to (`default_base_year`) and the national currency of each role's
one place (`role_currencies`). `unit_offer` turns one or more blocks into a
`harness.wire.units.UnitOffer`, keeping only what every block serves, so a unit the
user picks is one Search serves for each part the offer covers.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from pydantic import ValidationError

from harness.pipeline.evidence.units import read_unit_dcid
from harness.plan.search.alternatives import answered_part, unit_alternatives
from harness.plan.search.dataset_definition import (
    NO_HELD_CURRENCIES,
    ConversionPrices,
    CurrencyOption,
    HeldCurrencies,
)
from harness.plan.search.groups import mapping
from harness.wire.units import UnitChoice, UnitCurrency, UnitOffer, UnitPrices

logger = logging.getLogger(__name__)

# The currency the chips start on when it is offered, listed first.
_FIRST_CURRENCY = "USD"


def _conversion(block: Mapping[str, Any]) -> Mapping[str, Any]:
    resolved = block.get("resolved")
    conversion = resolved.get("unit_conversion") if isinstance(resolved, Mapping) else None
    return conversion if isinstance(conversion, Mapping) else {}


def offered_unit(edit: Mapping[str, Any]) -> dict[str, Any] | None:
    """The unit a unit alternative's ready `edit` stores its dataset in, as
    `harness.cards.units.series.unit_request` states one: the `unit` it sets, else the
    unit its `facets.unit` ref names (`ref_unit`); `None` when it sets neither."""
    edit_set = mapping(edit.get("set"))
    stated = mapping(edit_set.get("unit"))
    if stated:
        return dict(stated)
    ref = mapping(edit_set.get("facets")).get("unit")
    unit = ref_unit(ref) if isinstance(ref, str) else None
    return unit.model_dump(mode="json", exclude_none=True) if unit is not None else None


def _listed_units(
    block: Mapping[str, Any], part: Mapping[str, Any]
) -> list[tuple[UnitChoice, str | None]]:
    """The units `part`, the `/v2` part `block` keeps, lists on its unit axis, each with
    its currency's noun: the unit each option's `params.unit` states, with its `noun`.
    An option stating none stands for the unit `block` is served in where it is active,
    else the unit its ready edit stores (`offered_unit`), and names no noun. An option
    that is not active and carries no edit, one route 5 cannot store, or naming no unit
    the harness reads, is left out."""
    listed: list[tuple[UnitChoice, str | None]] = []
    for alternative in unit_alternatives(part):
        if not alternative.active and alternative.edit is None:
            continue
        stated = alternative.unit or {}
        noun = stated.get("noun")
        if stated:
            wanted: Mapping[str, Any] | None = {k: v for k, v in stated.items() if k != "noun"}
        elif alternative.edit is not None:
            wanted = offered_unit(alternative.edit)
        else:
            wanted = None
        if wanted is None and alternative.active:
            unit = served_unit(block)
        else:
            try:
                unit = UnitChoice.model_validate(wanted) if wanted is not None else None
            except ValidationError:
                logger.warning("unit alternative %r states no unit", alternative.label)
                unit = None
        if unit is not None:
            listed.append((unit, noun if isinstance(noun, str) and noun else None))
    return listed


def _part_currencies(block: Mapping[str, Any], part: Mapping[str, Any]) -> dict[str, UnitCurrency]:
    """The currencies `part`, the `/v2` part `block` keeps, lists units in
    (`_listed_units`), by code, each named by the noun its options state, else its
    code, with the prices listed in it and, with constant prices, the first and last
    base year listed."""
    listed: dict[str, list[UnitChoice]] = {}
    nouns: dict[str, str] = {}
    for unit, noun in _listed_units(block, part):
        listed.setdefault(unit.currency, []).append(unit)
        if noun is not None:
            nouns.setdefault(unit.currency, noun)
    offered: dict[str, UnitCurrency] = {}
    for code, units in listed.items():
        years = [u.base_year for u in units if u.prices is UnitPrices.CONSTANT and u.base_year]
        prices = [
            *([UnitPrices.CURRENT] if any(u.prices is UnitPrices.CURRENT for u in units) else []),
            *([UnitPrices.CONSTANT] if years else []),
        ]
        if prices:
            offered[code] = UnitCurrency(
                code=code,
                name=nouns.get(code, code),
                prices=prices,
                base_year_min=min(years) if years else None,
                base_year_max=max(years) if years else None,
            )
    return offered


def held_currencies(
    block: Mapping[str, Any], currencies: HeldCurrencies
) -> Mapping[str, CurrencyOption] | None:
    """The currencies dfo-apis converts the dataset of `block` to, as `currencies`, the
    conversation's held map, holds them under the block's spec_id, by code in route 7's
    order; `None` when it holds none."""
    spec_id = block.get("spec_id")
    return currencies.get(spec_id) if isinstance(spec_id, str) else None


def _offered(prices: ConversionPrices | None) -> bool:
    """Whether a currency's conversion at one price basis is offered: it converts there,
    and route 5 stores it (`edit`) or it is the unit in force (`active`)."""
    return prices is not None and (prices.edit is not None or prices.active)


def _held_currencies(held: Mapping[str, CurrencyOption]) -> dict[str, UnitCurrency]:
    """`held`, a dataset's currencies (`held_currencies`), as the offer lists them: each
    named by its noun, with the price bases it offers (`_offered`), and constant prices
    over their base-year range, which they count only with."""
    offered: dict[str, UnitCurrency] = {}
    for code, option in held.items():
        constant = option.constant
        years = constant.base_years if constant is not None and _offered(constant) else None
        prices = [
            *([UnitPrices.CURRENT] if _offered(option.current) else []),
            *([UnitPrices.CONSTANT] if years is not None else []),
        ]
        if not prices:
            continue
        try:
            offered[code] = UnitCurrency(
                code=code,
                name=option.label or code,
                prices=prices,
                base_year_min=years.start if years is not None else None,
                base_year_max=years.end if years is not None else None,
            )
        except ValidationError as error:
            logger.warning("held currency %s left out: %s", code, error)
    return offered


def held_edit(
    block: Mapping[str, Any], unit: UnitChoice, *, currencies: HeldCurrencies
) -> dict[str, Any] | None:
    """The ready route 5 edit storing the dataset of `block` in `unit`, as the currencies
    `currencies` holds for it state it (`held_currencies`): its currency's edit at current prices,
    or at constant prices at the base year an unnamed one completes to. `None` for
    another base year, which route 7 lists on demand
    (`harness.plan.search.dataset_definition.read_base_year_edit`), and where the block
    holds no edit in `unit`."""
    option = (held_currencies(block, currencies) or {}).get(unit.currency)
    if option is None:
        return None
    if unit.prices is UnitPrices.CURRENT:
        prices = option.current
    elif option.constant is not None and option.constant.base_year == unit.base_year:
        prices = option.constant
    else:
        return None
    return dict(prices.edit) if prices is not None and prices.edit is not None else None


def _default_base_year(
    block: Mapping[str, Any], currency: str, currencies: HeldCurrencies
) -> int | None:
    """The base year a constant-price request for `block`'s dataset in `currency` that
    names none completes to: the held currency's (`held_currencies`), else the
    `default_base_year` of its `resolved.unit_conversion`."""
    if (held := held_currencies(block, currencies)) is not None:
        constant = held[currency].constant if currency in held else None
        return constant.base_year if constant is not None else None
    default = _conversion(block).get("default_base_year")
    return default if isinstance(default, int) else None


def _role_currencies(block: Mapping[str, Any], currencies: HeldCurrencies) -> list[str]:
    """The currencies that are the national currency of one of `block`'s roles' places:
    the held currencies naming a role (`held_currencies`), in route 7's order, else
    the `role_currencies` of its `resolved.unit_conversion`."""
    if (held := held_currencies(block, currencies)) is not None:
        return [code for code, option in held.items() if option.roles]
    return [str(code) for code in (_conversion(block).get("role_currencies") or {}).values()]


def _currencies(block: Mapping[str, Any], currencies: HeldCurrencies) -> dict[str, UnitCurrency]:
    """The currencies `block` converts into, by code, each with the bases it serves:
    the currencies `currencies` holds for its dataset (`held_currencies`); else, for a block keeping a
    `/v2` part, the units its unit alternatives list (`_part_currencies`); else its
    `resolved.unit_conversion`.

    Constant prices count only with a base-year range. A currency whose
    entry does not make a `UnitCurrency` (an inverted or non-integer range)
    is left out and logged, so a Search defect narrows the offer.
    """
    if (held := held_currencies(block, currencies)) is not None:
        return _held_currencies(held)
    if (part := answered_part(block)) is not None:
        return _part_currencies(block, part)
    # A version 1 reading reaches `unit_conversion` only with no import link holding
    # route 7's currencies: a stored reading dfo-apis refused to import, was not asked
    # to import, or whose import's route 7 read failed.
    offered: dict[str, UnitCurrency] = {}
    for currency in _conversion(block).get("currencies") or ():
        if not isinstance(currency, Mapping) or not currency.get("code"):
            continue
        low, high = currency.get("base_year_min"), currency.get("base_year_max")
        constant = currency.get("constant_years") is not None and None not in (low, high)
        prices = [
            *([UnitPrices.CURRENT] if currency.get("current_years") is not None else []),
            *([UnitPrices.CONSTANT] if constant else []),
        ]
        if not prices:
            continue
        code = str(currency["code"])
        try:
            offered[code] = UnitCurrency(
                code=code,
                name=str(currency.get("noun") or code),
                prices=prices,
                base_year_min=low if constant else None,
                base_year_max=high if constant else None,
            )
        except ValidationError as error:
            logger.warning("unit_conversion currency %s left out: %s", code, error)
    return offered


def converts_both_bases(
    block: Mapping[str, Any], *, currencies: HeldCurrencies = NO_HELD_CURRENCIES
) -> bool:
    """True when some currency `block` converts into (`_currencies`, `currencies` the
    held map) serves current and constant prices."""
    return any(len(currency.prices) == 2 for currency in _currencies(block, currencies).values())


def _shared(first: UnitCurrency, other: UnitCurrency) -> UnitCurrency | None:
    """What `first` and `other`, one currency of two blocks, both serve; `None` when nothing."""
    prices = [basis for basis in first.prices if basis in other.prices]
    low = high = None
    if UnitPrices.CONSTANT in prices:
        assert first.base_year_min is not None and other.base_year_min is not None
        assert first.base_year_max is not None and other.base_year_max is not None
        low = max(first.base_year_min, other.base_year_min)
        high = min(first.base_year_max, other.base_year_max)
        if low > high:
            prices.remove(UnitPrices.CONSTANT)
            low = high = None
    if not prices:
        return None
    return first.model_copy(update={"prices": prices, "base_year_min": low, "base_year_max": high})


def _start(
    currency: UnitCurrency, *, prefer: Literal["current", "constant"] | None, base_year: int | None
) -> UnitChoice:
    """Where the chips start in `currency`: `prefer` when served, else constant when served, else
    current; a constant start takes `base_year` clamped into the currency's range."""
    if prefer is not None and UnitPrices(prefer) in currency.prices:
        prices = UnitPrices(prefer)
    elif UnitPrices.CONSTANT in currency.prices:
        prices = UnitPrices.CONSTANT
    else:
        prices = UnitPrices.CURRENT
    if prices is UnitPrices.CURRENT:
        return UnitChoice(currency=currency.code, prices=prices)
    low, high = currency.base_year_min, currency.base_year_max
    assert low is not None and high is not None
    year = high if base_year is None else min(max(base_year, low), high)
    return UnitChoice(currency=currency.code, prices=prices, base_year=year)


def unit_offer(
    blocks: Sequence[Mapping[str, Any]],
    *,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
    prefer: Literal["current", "constant"] | None = None,
) -> UnitOffer | None:
    """The units every one of `blocks` converts into, or `None` when they share no currency
    serving both current and constant prices. `currencies` is the conversation's held map
    of route 7's currencies by dataset (`held_currencies`).

    A currency is offered when every block offers it, with the bases every
    block serves in it and the base years every block's range holds.
    `presets` lists US dollars first, then each role's currency
    (`_role_currencies`), each offered and once. The chips start on US dollars
    when offered, else the first preset, else the first currency; on `prefer`,
    the prices a skill prefers, when that currency serves it, else constant
    prices when it does, else current; and, for constant, on the base year the
    first block completes an unnamed one to in that currency
    (`_default_base_year`), clamped into the currency's range.
    """
    if not blocks:
        return None
    shared = _currencies(blocks[0], currencies)
    for block in blocks[1:]:
        theirs = _currencies(block, currencies)
        shared = {
            code: kept
            for code, currency in shared.items()
            if code in theirs and (kept := _shared(currency, theirs[code])) is not None
        }
    if not any(len(currency.prices) == 2 for currency in shared.values()):
        return None
    roles = [code for block in blocks for code in _role_currencies(block, currencies)]
    presets = list(dict.fromkeys(c for c in (_FIRST_CURRENCY, *roles) if c in shared))
    start_code = presets[0] if presets else next(iter(shared))
    return UnitOffer(
        currencies=list(shared.values()),
        presets=presets,
        start=_start(
            shared[start_code],
            prefer=prefer,
            base_year=_default_base_year(blocks[0], start_code, currencies),
        ),
    )


def constant_unit(
    blocks: Sequence[Mapping[str, Any]],
    *,
    currency: str,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> UnitChoice | None:
    """Constant prices in `currency` that every one of `blocks` serves, as `currencies`,
    the held map, and the blocks state them (`_currencies`), `None` when
    one serves no constant prices in it or their base-year ranges share no year.

    The base year is the one the first block completes an unnamed one to in
    `currency` (`_default_base_year`) clamped into the range every block
    serves, the year a unit question's chips start on (`unit_offer`), else the
    latest year of that range.
    """
    shared: UnitCurrency | None = None
    for block in blocks:
        theirs = _currencies(block, currencies).get(currency)
        if theirs is None:
            return None
        shared = theirs if shared is None else _shared(shared, theirs)
        if shared is None:
            return None
    if shared is None or UnitPrices.CONSTANT not in shared.prices:
        return None
    return _start(
        shared,
        prefer="constant",
        base_year=_default_base_year(blocks[0], currency, currencies),
    )


def served_unit(block: Mapping[str, Any]) -> UnitChoice | None:
    """The unit `block`'s series is served in, `None` when its currency cannot be read.

    The unit its identity requests, else the one its unit facet's id names. A
    request that does not make a `UnitChoice` reads as `None`.
    """
    identity = (block.get("definition") or {}).get("identity") or {}
    request = ((identity.get("facets") or {}).get("unit") or {}).get("request")
    if isinstance(request, Mapping) and request.get("currency") and request.get("prices"):
        try:
            return UnitChoice.model_validate(
                {key: request.get(key) for key in ("currency", "prices", "base_year")}
            )
        except ValidationError:
            logger.warning("unit request %r is not a unit", dict(request))
            return None
    unit = ((block.get("resolved") or {}).get("facets") or {}).get("unit") or {}
    ref = unit.get("ref")
    reading = read_unit_dcid(ref if isinstance(ref, str) else None)
    currency = reading.currency or unit.get("currency")
    if not isinstance(currency, str) or currency == "PPP":
        return None
    if reading.prices == "constant" and reading.base_year is not None:
        return UnitChoice(
            currency=currency, prices=UnitPrices.CONSTANT, base_year=reading.base_year
        )
    return UnitChoice(currency=currency, prices=UnitPrices.CURRENT)


def ref_unit(ref: object) -> UnitChoice | None:
    """The unit the unit id `ref` names whole, `None` when it names no
    currency the harness reads, or constant prices with no base year."""
    reading = read_unit_dcid(ref if isinstance(ref, str) else None)
    if reading.currency is None:
        return None
    if reading.prices == "constant":
        if reading.base_year is None:
            return None
        return UnitChoice(
            currency=reading.currency, prices=UnitPrices.CONSTANT, base_year=reading.base_year
        )
    return UnitChoice(currency=reading.currency, prices=UnitPrices.CURRENT)


def alternatives(block: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """The definitions of `block`'s `resolved.alternative_measures`, by spec_id."""
    return {
        str(definition.get("spec_id")): definition
        for alternative in (block.get("resolved") or {}).get("alternative_measures") or ()
        if isinstance(alternative, Mapping)
        and isinstance(definition := alternative.get("definition"), Mapping)
        and definition.get("spec_id")
    }


def definition_unit(definition: Mapping[str, Any]) -> UnitChoice | None:
    """The unit the unit facet of `definition`'s identity names (`ref_unit`)."""
    facet = ((definition.get("identity") or {}).get("facets") or {}).get("unit")
    return ref_unit(facet.get("ref") if isinstance(facet, Mapping) else facet)


def priced_unit(
    block: Mapping[str, Any],
    prices: str,
    *,
    spec_id: str | None,
    block_of: Callable[[str], Mapping[str, Any] | None],
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
) -> UnitChoice | None:
    """The unit an option offering `prices` on the part whose block is
    `block` names. An option naming a reading (`spec_id`) names the unit
    that reading is served in: its block's, read through `block_of`, else
    the unit of its definition among `block`'s `alternatives`. Any other
    names the part's own unit (`served_unit`) when it is in `prices`, else
    `prices` in the part's currency as `block` converts it (`constant_unit`, with
    `currencies`, the held map)
    or as the first of its `alternatives` in that currency and those prices
    is served. `None` when none of these reads."""
    if spec_id is not None:
        held = block_of(spec_id)
        if held:
            return served_unit(held)
        definition = alternatives(block).get(spec_id)
        return definition_unit(definition) if definition is not None else None
    own = served_unit(block)
    if own is None:
        return None
    if own.prices.value == prices:
        return own
    if prices == UnitPrices.CONSTANT.value and (
        converted := constant_unit([block], currency=own.currency, currencies=currencies)
    ):
        return converted
    return next(
        (
            unit
            for definition in alternatives(block).values()
            if (unit := definition_unit(definition)) is not None
            and unit.currency == own.currency
            and unit.prices.value == prices
        ),
        None,
    )


def unit_words(unit: UnitChoice, offer: UnitOffer | None = None) -> str:
    """`unit` in words, "Constant 2023 US dollars" or "Current US dollars", the currency
    named as `offer` names it, else by its code."""
    names = {currency.code: currency.name for currency in offer.currencies} if offer else {}
    name = names.get(unit.currency, unit.currency)
    if unit.prices is UnitPrices.CONSTANT:
        return f"Constant {unit.base_year} {name}"
    return f"Current {name}"


def unit_phrase(unit: UnitChoice, offer: UnitOffer | None = None) -> str:
    """`unit_words` inside a sentence: "constant 2023 US dollars"."""
    words = unit_words(unit, offer)
    return words[:1].lower() + words[1:]


def offered_unit_refusal(offer: UnitOffer, unit: UnitChoice) -> str | None:
    """Why `unit` lies outside `offer`, or `None` when the offer holds it."""
    currency = next((c for c in offer.currencies if c.code == unit.currency), None)
    if currency is None:
        return f"currency {unit.currency!r} is not offered"
    if unit.prices not in currency.prices:
        return f"{unit.currency} is not offered in {unit.prices.value} prices"
    if unit.base_year is not None:
        assert currency.base_year_min is not None and currency.base_year_max is not None
        if not currency.base_year_min <= unit.base_year <= currency.base_year_max:
            return (
                f"base year {unit.base_year} is outside {currency.base_year_min} to "
                f"{currency.base_year_max} for {unit.currency}"
            )
    return None


def offers_another_unit(offer: UnitOffer) -> bool:
    """Whether `offer` holds a unit other than its `start`: another currency,
    the start's currency on another price basis, or constant prices at
    another base year."""
    start = offer.start
    for currency in offer.currencies:
        if currency.code != start.currency or len(currency.prices) > 1:
            return True
        if (
            UnitPrices.CONSTANT in currency.prices
            and currency.base_year_min is not None
            and currency.base_year_max is not None
            and currency.base_year_min < currency.base_year_max
        ):
            return True
    return False


def whole_units(offer: UnitOffer) -> dict[str, UnitChoice]:
    """The whole units a client that renders no unit question picks among, by option id.

    Each basis of one currency: the start's when it serves both bases, else
    the first offered currency that does, else the start's alone. The unit on
    the start's basis comes first, the start itself when its currency is the
    one. A constant unit takes the start's base year when the currency's
    range holds it, else the currency's latest. Each id is `unit_option_id`'s.
    """
    start = offer.start
    own = next(c for c in offer.currencies if c.code == start.currency)
    both = next((c for c in (own, *offer.currencies) if set(c.prices) == set(UnitPrices)), own)
    ordered = sorted(both.prices, key=lambda prices: prices is not start.prices)
    units = []
    for prices in ordered:
        if prices is UnitPrices.CURRENT:
            units.append(UnitChoice(currency=both.code, prices=prices))
            continue
        assert both.base_year_min is not None and both.base_year_max is not None
        year = start.base_year
        if year is None or not both.base_year_min <= year <= both.base_year_max:
            year = both.base_year_max
        units.append(UnitChoice(currency=both.code, prices=prices, base_year=year))
    return {unit_option_id(unit): unit for unit in units}


def whole_unit_options(offer: UnitOffer) -> dict[str, str]:
    """The options a unit question offering `offer` lists for a page that answers it
    with a pick, by option id: its whole units (`whole_units`) in the user's words."""
    return {option_id: unit_words(unit, offer) for option_id, unit in whole_units(offer).items()}


def row_units(offer: UnitOffer) -> dict[str, UnitChoice]:
    """The units a plan card's unit row offering `offer` lists as options, by
    option id: its `whole_units`, the start first when they leave it out, as
    when its currency serves one basis."""
    units = whole_units(offer)
    start = unit_option_id(offer.start)
    return units if start in units else {start: offer.start, **units}


def unit_option_id(unit: UnitChoice) -> str:
    """The option id naming `unit`: "USD-current" or "USD-constant-2023"."""
    return "-".join(
        str(part) for part in (unit.currency, unit.prices.value, unit.base_year) if part is not None
    )
