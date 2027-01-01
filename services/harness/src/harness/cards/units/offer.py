"""The units a question or a card offers for money DFO converts. An offer keeps only what every one
of its blocks serves, so Search serves a picked unit for each part it covers.

A dataset's currencies are route 7's, which the conversation keeps once per dataset and never on a
block (`HeldCurrencies`). Where it has none, they are read off the part's unit alternatives.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, Literal

from common.reading.periods import span_words
from pydantic import ValidationError

from harness.pipeline.evidence.units import read_unit_dcid
from harness.plan.search.dataset_definition import (
    NO_HELD_CURRENCIES,
    CurrencyOption,
    HeldCurrencies,
)
from harness.plan.search.groups import mapping
from harness.plan.search.part_reads import (
    dataset_currencies,
    served_unit_facts,
    unit_options,
)
from harness.wire.units import BaseYearSpan, UnitChoice, UnitCurrency, UnitOffer, UnitPrices

logger = logging.getLogger(__name__)

_FIRST_CURRENCY = "USD"


def offered_unit(edit: Mapping[str, Any]) -> dict[str, Any] | None:
    """The unit a ready `edit` stores its dataset in, `None` when it sets none."""
    edit_set = mapping(edit.get("set"))
    stated = mapping(edit_set.get("unit"))
    if stated:
        return dict(stated)
    ref = mapping(edit_set.get("facets")).get("unit")
    unit = ref_unit(ref) if isinstance(ref, str) else None
    return unit.model_dump(mode="json", exclude_none=True) if unit is not None else None


def _listed_units(block: Mapping[str, Any]) -> list[tuple[UnitChoice, str | None]]:
    """An option with no edit that is not active is left out, since route 5 cannot store it."""
    listed: list[tuple[UnitChoice, str | None]] = []
    for alternative in unit_options(block):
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


def _part_currencies(block: Mapping[str, Any]) -> dict[str, UnitCurrency]:
    """The currencies the block's part lists units in, by code."""
    listed: dict[str, list[UnitChoice]] = {}
    nouns: dict[str, str] = {}
    for unit, noun in _listed_units(block):
        listed.setdefault(unit.currency, []).append(unit)
        if noun is not None:
            nouns.setdefault(unit.currency, noun)
    offered: dict[str, UnitCurrency] = {}
    for code, units in listed.items():
        years = _spans(u.base_year for u in units if u.base_year is not None)
        prices = [
            *([UnitPrices.CURRENT] if any(u.prices is UnitPrices.CURRENT for u in units) else []),
            *([UnitPrices.CONSTANT] if years else []),
        ]
        if prices:
            offered[code] = UnitCurrency(
                code=code,
                name=nouns.get(code, code),
                prices=prices,
                base_years=years or None,
            )
    return offered


def _offered(option: CurrencyOption, prices: UnitPrices) -> bool:
    """Whether route 5 stores the conversion (`edits`), or it is the unit in force (`active`)."""
    basis = option.current if prices is UnitPrices.CURRENT else option.constant
    return basis is not None and (option.edit(prices) is not None or basis.active)


def _held_currencies(held: Mapping[str, CurrencyOption]) -> dict[str, UnitCurrency]:
    """`held` as the offer lists it. Constant prices count only with their base years."""
    offered: dict[str, UnitCurrency] = {}
    for code, option in held.items():
        constant = option.constant
        years = (
            constant.base_years
            if constant is not None and _offered(option, UnitPrices.CONSTANT)
            else None
        )
        prices = [
            *([UnitPrices.CURRENT] if _offered(option, UnitPrices.CURRENT) else []),
            *([UnitPrices.CONSTANT] if years is not None else []),
        ]
        if not prices:
            continue
        try:
            offered[code] = UnitCurrency(
                code=code,
                name=option.label or code,
                prices=prices,
                base_years=[
                    BaseYearSpan.model_validate({"from": y.start, "to": y.end}) for y in years
                ]
                if years is not None
                else None,
            )
        except ValidationError as error:
            logger.warning("held currency %s left out: %s", code, error)
    return offered


def held_edit(
    block: Mapping[str, Any], unit: UnitChoice, *, currencies: HeldCurrencies
) -> dict[str, Any] | None:
    """`None` also for a base year route 7 lists on demand (`read_base_year_edit`)."""
    option = (dataset_currencies(block, currencies) or {}).get(unit.currency)
    if option is None:
        return None
    if unit.prices is UnitPrices.CONSTANT and (
        option.constant is None or option.constant.base_year != unit.base_year
    ):
        return None
    edit = option.edit(unit.prices)
    return dict(edit) if edit is not None else None


def _default_base_year(
    block: Mapping[str, Any], currency: str, currencies: HeldCurrencies
) -> int | None:
    """The base year a constant-price request that names none completes to."""
    held = dataset_currencies(block, currencies) or {}
    constant = held[currency].constant if currency in held else None
    return constant.base_year if constant is not None else None


def _role_currencies(block: Mapping[str, Any], currencies: HeldCurrencies) -> list[str]:
    """The currencies that are national currency of one of the block's places, in route 7's order."""
    held = dataset_currencies(block, currencies) or {}
    return [code for code, option in held.items() if option.roles]


def _currencies(block: Mapping[str, Any], currencies: HeldCurrencies) -> dict[str, UnitCurrency]:
    """One that does not make a `UnitCurrency` is left out, so a Search defect narrows the offer."""
    if (held := dataset_currencies(block, currencies)) is not None:
        return _held_currencies(held)
    return _part_currencies(block)


def converts_both_bases(
    block: Mapping[str, Any], *, currencies: HeldCurrencies = NO_HELD_CURRENCIES
) -> bool:
    return any(len(currency.prices) == 2 for currency in _currencies(block, currencies).values())


def _shared(first: UnitCurrency, other: UnitCurrency) -> UnitCurrency | None:
    years = _spans(set(_base_years(first)) & set(_base_years(other)))
    prices = [
        basis
        for basis in first.prices
        if basis in other.prices and (years or basis is UnitPrices.CURRENT)
    ]
    if not prices:
        return None
    return first.model_copy(update={"prices": prices, "base_years": years or None})


def _start(
    currency: UnitCurrency, *, prefer: Literal["current", "constant"] | None, base_year: int | None
) -> UnitChoice:
    """Where the chips start in `currency`: `prefer` when served, else constant, else current.
    Constant starts at the served base year nearest `base_year`, the later of two as near, or the
    latest.
    """
    if prefer is not None and UnitPrices(prefer) in currency.prices:
        prices = UnitPrices(prefer)
    elif UnitPrices.CONSTANT in currency.prices:
        prices = UnitPrices.CONSTANT
    else:
        prices = UnitPrices.CURRENT
    if prices is UnitPrices.CURRENT:
        return UnitChoice(currency=currency.code, prices=prices)
    years = _base_years(currency)
    year = years[-1]
    if base_year is not None:
        year = min(years, key=lambda served: (abs(served - base_year), -served))
    return UnitChoice(currency=currency.code, prices=prices, base_year=year)


def unit_offer(
    blocks: Sequence[Mapping[str, Any]],
    *,
    currencies: HeldCurrencies = NO_HELD_CURRENCIES,
    prefer: Literal["current", "constant"] | None = None,
) -> UnitOffer | None:
    """The units every one of `blocks` converts into, or `None` when no shared currency serves both
    current and constant prices.

    `presets` lists US dollars first, then each place's currency. The chips start on the first
    preset, at `prefer`, the prices a skill prefers, or else constant prices.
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
    """Constant prices in `currency` that every one of `blocks` serves, or `None`. The base year has
    to be the one a unit question's chips start on (`unit_offer`).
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
    """`None` when the currency cannot be read, as for purchasing power parity."""
    facts = served_unit_facts(block)
    stated = facts.stated
    if stated is not None and stated.get("currency") and stated.get("prices"):
        try:
            return UnitChoice.model_validate(
                {key: stated.get(key) for key in ("currency", "prices", "base_year")}
            )
        except ValidationError:
            logger.warning("served unit %r is not a unit", stated)
            return None
    reading = read_unit_dcid(facts.node)
    if reading.currency is None or reading.currency == "PPP":
        return None
    if reading.prices == "constant" and reading.base_year is not None:
        return UnitChoice(
            currency=reading.currency, prices=UnitPrices.CONSTANT, base_year=reading.base_year
        )
    return UnitChoice(currency=reading.currency, prices=UnitPrices.CURRENT)


def ref_unit(ref: object) -> UnitChoice | None:
    """The unit the unit id `ref` names whole, `None` for constant prices with no base year."""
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


def unit_words(unit: UnitChoice, offer: UnitOffer | None = None) -> str:
    """`unit` in words: "Constant 2023 US dollars"."""
    names = {currency.code: currency.name for currency in offer.currencies} if offer else {}
    name = names.get(unit.currency, unit.currency)
    if unit.prices is UnitPrices.CONSTANT:
        return f"Constant {unit.base_year} {name}"
    return f"Current {name}"


def unit_phrase(unit: UnitChoice, offer: UnitOffer | None = None) -> str:
    words = unit_words(unit, offer)
    return words[:1].lower() + words[1:]


def _spans(years: Iterable[int]) -> list[BaseYearSpan]:
    spans: list[BaseYearSpan] = []
    for year in sorted(set(years)):
        first = spans.pop().first if spans and spans[-1].last == year - 1 else year
        spans.append(BaseYearSpan.model_validate({"from": first, "to": year}))
    return spans


def _base_years(currency: UnitCurrency) -> list[int]:
    return [year for span in currency.base_years or () for year in range(span.first, span.last + 1)]


def served_base_years(block: Mapping[str, Any], *, currencies: HeldCurrencies) -> str | None:
    """The base years constant prices are offered at in the currency the block is served in, in
    words. Read from route 7's currencies alone, since the units the part lists name one base
    year of many.
    """
    unit = served_unit(block)
    held = dataset_currencies(block, currencies)
    if unit is None or held is None or unit.currency not in held:
        return None
    code = unit.currency
    currency = _held_currencies({code: held[code]}).get(code)
    years = _base_years(currency) if currency is not None else []
    if not years:
        return None
    spans = [span_words(span.first, span.last) for span in _spans(years)]
    listed = " and ".join(filter(None, [", ".join(spans[:-1]), spans[-1]]))
    return f"base {'year' if len(years) == 1 else 'years'} {listed}"


def unserved_base_year(currency: str, asked: int, years: Collection[int]) -> str | None:
    """Why `currency` cannot state the base year `asked`, naming the nearest it serves on each side."""
    if asked in years:
        return None
    before = max((year for year in years if year < asked), default=None)
    after = min((year for year in years if year > asked), default=None)
    nearest = [str(year) for year in (before, after) if year is not None]
    words = "that works is" if len(nearest) == 1 else "that work are"
    return (
        f"base year {asked} is not offered for {currency}, and the nearest {words} "
        f"{' and '.join(nearest)}"
    )


def held_base_year_refusal(
    block: Mapping[str, Any], unit: UnitChoice, *, currencies: HeldCurrencies
) -> str | None:
    """Why `unit`'s base year is not served, `None` also where the conversation has none to check."""
    option = (dataset_currencies(block, currencies) or {}).get(unit.currency)
    spans = option.constant.base_years if option is not None and option.constant else None
    if unit.base_year is None or not spans:
        return None
    years = [year for span in spans for year in range(span.start, span.end + 1)]
    return unserved_base_year(unit.currency, unit.base_year, years)


def offered_unit_refusal(offer: UnitOffer, unit: UnitChoice) -> str | None:
    currency = next((c for c in offer.currencies if c.code == unit.currency), None)
    if currency is None:
        return f"currency {unit.currency!r} is not offered"
    if unit.prices not in currency.prices:
        return f"{unit.currency} is not offered in {unit.prices.value} prices"
    if unit.base_year is None:
        return None
    return unserved_base_year(unit.currency, unit.base_year, _base_years(currency))


def offers_another_unit(offer: UnitOffer) -> bool:
    start = offer.start
    for currency in offer.currencies:
        if currency.code != start.currency or len(currency.prices) > 1:
            return True
        if len(_base_years(currency)) > 1:
            return True
    return False


def whole_units(offer: UnitOffer) -> dict[str, UnitChoice]:
    """The whole units a client that renders no unit question picks among, by option id: each basis
    of one currency, the start's if it serves both, with the start's basis first.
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
        years = _base_years(both)
        year = start.base_year if start.base_year in years else years[-1]
        units.append(UnitChoice(currency=both.code, prices=prices, base_year=year))
    return {unit_option_id(unit): unit for unit in units}


def whole_unit_options(offer: UnitOffer) -> dict[str, str]:
    return {option_id: unit_words(unit, offer) for option_id, unit in whole_units(offer).items()}


def row_units(offer: UnitOffer) -> dict[str, UnitChoice]:
    """A plan card's unit row: `whole_units`, with the start first when they leave it out."""
    units = whole_units(offer)
    start = unit_option_id(offer.start)
    return units if start in units else {start: offer.start, **units}


def unit_option_id(unit: UnitChoice) -> str:
    """The option id naming `unit`: "USD-current" or "USD-constant-2023"."""
    return "-".join(
        str(part) for part in (unit.currency, unit.prices.value, unit.base_year) if part is not None
    )
