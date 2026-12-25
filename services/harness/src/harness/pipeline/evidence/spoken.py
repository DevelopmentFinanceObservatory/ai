"""The money a sentence names: its prices (`prices_said`) and its currencies
(`currencies_said`), and whether they are those of a unit (`money_agrees`)."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from typing import Final, NamedTuple

from harness.pipeline.evidence.units import UnitReading
from harness.wire.units import UnitPrices

# What a message prices with a basis or a base year, less a currency's own name.
_CURRENCY_WORDS: Final = ("dollar", "euro", "pound", "yen")
_SIGN: Final = r"(?:u\.?s\.? ?)?[$\u20ac\u00a3]"

# The words that name current prices and those that name constant ones, alone; and the words
# that do so before what they price, as "current" in "current dollars" and "real" in "real GDP".
# "Current GDP" and "today's value" may ask for the newest figure, so they name no prices.
_NOT_ADJUSTED: Final = (
    r"\b(?:unadjusted|(?:not|non|no|without)[ -]"
    r"(?:adjust\w* for inflation|inflation[ -]adjust\w+|deflat\w+))\b"
)
# "Switch to current" names prices where it is a request and nothing they could belong to
# follows. "How did aid change from 2010 to current?" and "change the period to current" name
# years.
_NO_REQUEST: Final = (
    r"\b(?:how|did|does|has|have|what|which|why|period|years?|dates?|from (?:the year )?\d{4})\b"
)
_TO_CURRENT: Final = (
    rf"(?:^|[.;?!])(?:(?!{_NO_REQUEST})[^.;?!])*?"
    rf"\b(?:switch|change|convert|move|go|put|turn)(?:ing)?\b"
    rf"(?:(?!{_NO_REQUEST})[^.;?!]){{0,40}}? (?:in)?to current"
    r"(?=\s*(?:$|[.,;?!]|(?:ones?|instead|please|and|again)\b))"
)
_CURRENT_ALONE: Final = rf"\bnominal\b|{_NOT_ADJUSTED}|{_TO_CURRENT}"
_CURRENT_BEFORE: Final = (r"(?:current|today['\u2019]s)", r"prices?|money|terms")
_CONSTANT_ALONE: Final = (
    r"\b(?:constant|deflat\w+|inflation[ -]adjusted|adjust\w* for inflation"
    r"|(?:without|net of|excluding) inflation)\b"
)
_CONSTANT_BEFORE: Final = (r"(?:constant|real)", r"prices?|money|terms|values?|gdp")
# A base year, or several, as in "2015 dollars", "at 2015 or 2020 prices", "prices of 2015" and
# "base year 2015".
_YEARS: Final = r"(\d{4}(?:(?:, \d{4})*,? (?:or|and) \d{4})?)"
_YEAR_ALONE: Final = rf"\b(?:prices? (?:of|from|in)|base years?(?: of)?) {_YEARS}\b"
_YEAR_BEFORE: Final = (_YEARS, r"prices?|money|terms")


class PricesSaid(NamedTuple):
    """The prices a sentence names: `current` ones, `constant` ones, and the base `years` it
    names, which name constant prices with or without the word."""

    current: bool
    constant: bool
    years: frozenset[int]


def prices_said(
    message: str, *, nouns: Iterable[str] = (), codes: Iterable[str] = ()
) -> PricesSaid:
    """The prices `message` names: current ones, as "in current U.S. dollars" does, constant
    ones, as "real GDP" does, and base years, as "in 2015 dollars" does. A currency is one of
    `_CURRENCY_WORDS` or `nouns`, one of `codes`, or "USD", "EUR" or "GBP" in any case."""
    named = "|".join(map(re.escape, sorted(noun for noun in {*_CURRENCY_WORDS, *nouns} if noun)))
    coded = "|".join(["(?i:USD|EUR|GBP)", *map(re.escape, sorted(codes))])

    def said(alone: str, before: tuple[str, str], words: str = message) -> list[re.Match[str]]:
        basis, priced = before
        # One or two words may stand between, as in "current Canadian dollars", though
        # "2020 in dollars" gives a year and a currency, and another year is its own base year.
        between = r"(?:(?!in\b|\d{4}\b)[\w.]+[ -]){0,2}"
        patterns = [
            rf"\b(?i:{basis})[ -](?i:(?:{priced})\b|{between}(?:{named})s?\b)",
            rf"\b(?i:{basis})[ -](?:{coded})\b",
            rf"\b(?i:{basis}) (?i:{_SIGN})",
            f"(?i:{alone})",
        ]
        return [found for pattern in patterns for found in re.finditer(pattern, words)]

    adjusted = re.sub(f"(?i:{_NOT_ADJUSTED})", " ", message)
    years = [found[1] for found in said(_YEAR_ALONE, _YEAR_BEFORE)]
    return PricesSaid(
        current=bool(said(_CURRENT_ALONE, _CURRENT_BEFORE)),
        constant=bool(said(_CONSTANT_ALONE, _CONSTANT_BEFORE, adjusted)),
        years=frozenset(int(year) for each in years for year in re.findall(r"\d{4}", each)),
    )


# The codes a sentence can name a currency by, each the currency's own.
_CODES: Final = (
    r"(?i:USD|EUR|GBP)|JPY|CNY|CHF|CAD|AUD|NZD|SEK|NOK|DKK|KRW|INR|BRL|MXN|ZAR|KES|NGN|GHS|TZS|UGX"
    r"|ETB|XOF|XAF|EGP|SAR|AED|TRY|PLN|HUF|CZK"
)
# A currency's noun, with the word before it, which can say whose it is ("Canadian dollars").
# "Euro area" and "franc zone" name countries.
_NOUNS: Final = (
    r"dollars?|euros?|pounds?|sterling|yen|yuan|renminbi|francs?|kron[ae]r?|kron[ao]s|kronor"
    r"|pesos?|rands?|rupees?|rupiah|ri[ya]als?|dinars?|dirhams?|shillings?|naira|cedis?|birr"
    r"|kwacha|lira|baht|ringgit|zloty|forint|koruna|shekels?|taka|rou?bles?|hryvnia|tenge|dong"
)
_NAMED: Final = re.compile(
    rf"(?:([\w.]+)[ -])?\b((?i:{_NOUNS}))\b(?![ -](?i:area|zone))"
    r"|([A-Za-z.]*)([$\u20ac\u00a3\u00a5])"
    rf"|\b({_CODES}|RMB)(?:\d|\b)"
    r"|\b((?i:korean won|(?:local|national|domestic|own|donor|recipient) currenc(?:y|ies))|(?i:PPP)|LCU|SDRs?"
    r"|CFA(?! (?:francs? )?(?:area|zone)))\b"
)
# The currency of a noun or sign alone, and the words before it that name the same one.
_ALONE: Final = {
    "dollar": ("USD", {"us", "u.s", "u.s.", "states", "american"}),
    "yen": ("JPY", {"japanese"}),
    "$": ("USD", {"us", "u.s", "u.s."}),
    "euro": ("EUR", set[str]()),
    "\u20ac": ("EUR", set[str]()),
    "pound": ("GBP", {"british", "uk"}),
    "sterling": ("GBP", {"british", "uk", "pound", "pounds"}),
    "\u00a3": ("GBP", {"uk"}),
}
# The words before a noun that say nothing of whose currency it is.
_NEUTRAL: Final = frozenset(
    [
        "a",
        "the",
        "in",
        "of",
        "at",
        "to",
        "by",
        "per",
        "and",
        "or",
        "with",
        "from",
        "for",
        "than",
        "many",
        "much",
        "current",
        "constant",
        "nominal",
        "real",
        "s",
        "hundred",
        "thousand",
        "million",
        "billion",
        "trillion",
    ]
)


def currencies_said(message: str) -> list[str | None]:
    """The code of each currency `message` names, `None` for one it does not settle: a noun of
    several countries' currencies ("shillings"), or one of a country not read ("Canadian
    dollars")."""
    found: list[str | None] = []
    for match in _NAMED.finditer(message):
        whose, noun, prefix, sign, code, unread = match.groups()
        if code or unread:
            found.append("CNY" if code == "RMB" else code and code.upper())
            continue
        name = sign or noun.lower().rstrip("s")
        currency, own = _ALONE.get(name, (None, set[str]()))
        before = (prefix if sign else whose or "").lower()
        plain = not before or before in own or before in _NEUTRAL or before.isdigit()
        found.append(currency if plain else None)
    return found


# The words of prices `prices_said` may leave unread, as "real aid" or "after inflation".
_PRICES_UNREAD: Final = re.compile(
    r"(?i)\b(?:real(?! (?:estate|exchange|interest|effective|time))"
    r"|(?:after|(?:corrected|allowing|accounting) for) inflation)\b"
)


def money_agrees(message: str, units: Collection[UnitReading]) -> bool:
    """Whether all the money `message` names is that of each of `units`. Words that name no
    currency and no kind of prices, as "food prices", agree with any. A currency or prices the
    readers cannot settle agree with none, as do any where there are no `units`."""
    prices = prices_said(message)
    constant = prices.constant or bool(prices.years)
    currencies = currencies_said(message)
    if not (prices.current or constant) and _PRICES_UNREAD.search(message):
        return False
    if not (prices.current or constant or currencies):
        return True
    return bool(units) and all(
        all(currency == unit.currency for currency in currencies)
        and (not prices.current or unit.prices == UnitPrices.CURRENT)
        and (not constant or unit.prices == UnitPrices.CONSTANT)
        and (not prices.years or prices.years == {unit.base_year})
        for unit in units
    )
