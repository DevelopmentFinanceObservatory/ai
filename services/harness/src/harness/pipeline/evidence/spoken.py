"""The money and the years a sentence names: its prices (`prices_said`), whether its money is
that of a unit (`money_agrees`), and whether its years are those of a period (`years_agree`).

The last two fail closed. A sentence with a word of money or prices outside what the reader
settled agrees with no unit, and one whose years it cannot settle with no period but the one the
sentence itself made."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Sequence
from typing import Final, NamedTuple

from dfo_spec_kit.units import CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS

from harness.pipeline.evidence.units import PPP, PPP_TEXT, UnitReading
from harness.wire.units import UnitPrices

# --- Currencies ---------------------------------------------------------------


def _any(words: Collection[str]) -> str:
    """A pattern of any of `words`, the longest first."""
    return "|".join(re.escape(word) for word in sorted(words, key=lambda word: (-len(word), word)))


# The code of each currency by its whole name, as "kenyan shillings", in the plural and the
# singular, and the codes that share its noun alone, as "shillings".
_BY_NAME: Final = {
    name.lower(): code
    for nouns in (CURRENCY_NOUNS, CURRENCY_SINGULAR_NOUNS)
    for code, name in nouns.items()
}
_BY_NOUN: Final[dict[str, set[str]]] = defaultdict(set)
for _name, _code in _BY_NAME.items():
    _BY_NOUN[_name.split()[-1]].add(_code)
# "Real" is a kind of prices, and "won", "mark" and "som" are other words too, so each names a
# currency only by its whole name.
for _word in ("real", "won", "mark", "marks", "som", "soms"):
    _BY_NOUN.pop(_word, None)
_BY_NOUN["sterling"] = _BY_NOUN["renminbi"] = set()
# The last two words of a longer name, as "korean won", which may be the end of several.
_BY_END: Final = {" ".join(name.split()[-2:]) for name in _BY_NAME if name.count(" ") > 1}

# The currency of a noun or sign that several share, and the words before it that name the same
# one.
_ALONE: Final = {
    "dollar": ("USD", {"us", "u.s", "u.s.", "states", "american"}),
    "yen": ("JPY", set[str]()),
    "$": ("USD", {"us", "u.s", "u.s.", "usd"}),
    "euro": ("EUR", set[str]()),
    "\u20ac": ("EUR", {"eur"}),
    "pound": ("GBP", {"uk"}),
    "sterling": ("GBP", {"british", "uk", "pound", "pounds"}),
    "\u00a3": ("GBP", {"uk", "gbp"}),
}
_NOUNS: Final = _any(_BY_NOUN)
# After a kind of prices, as in "current won", the words left out above are currencies too.
_PRICED: Final = rf"{_NOUNS}|won|mark|som"
_SIGNS: Final = "".join(c for c in map(chr, range(0x24, 0x20D0)) if unicodedata.category(c) == "Sc")
_CODES: Final = rf"(?i:USD|EUR|GBP)|{_any(CURRENCY_NOUNS)}"
# A code in small letters can be another word ("all", "top"), so it names a currency only where
# a phrase ends on it, as in "aid in kes".
_SMALL_CODE: Final = (
    rf"(?<=\bin )(?:{_any([code.lower() for code in CURRENCY_NOUNS])}|won)(?=\s*(?:$|[.,;?!)]))"
)
_PARITY: Final = rf"(?:{PPP_TEXT.pattern})(?: (?:US )?dollars?)?"
# The letters of an amount joined to a code, as in "EURm" and "USDbn".
_AMOUNT: Final = "(?:[Mm]n?|[Bb]n?|[Tt]n|[Kk])"
# "Euro area" and "franc zone" name countries.
_NAMED: Final = re.compile(
    rf"(?P<ppp>(?i:{_PARITY}))"
    rf"|\b(?P<name>(?i:{_any(_BY_NAME)}))\b(?! (?i:area|zone))"
    rf"|\b(?P<end>(?i:{_any(_BY_END)}))\b(?! (?i:area|zone))"
    rf"|(?:(?P<whose>[\w.]+)[ -])?\b(?P<noun>(?i:(?:{_NOUNS})s?))\b(?![ -](?i:area|zone))"
    rf"|(?P<prefix>[A-Za-z.]*)(?P<sign>[{re.escape(_SIGNS)}])"
    rf"|(?<![A-Za-z])(?:{_AMOUNT}(?=(?i:USD|EUR|GBP)))?"
    rf"(?P<code>{_CODES}|RMB|{_SMALL_CODE}){_AMOUNT}?(?![A-Za-z])"
)
# The words before a noun that say nothing of whose currency it is.
_NEUTRAL: Final = re.compile(
    "a|the|in|of|at|to|by|per|and|or|with|from|for|than|many|much|s|current|constant|nominal|real"
    "|hundred|thousand|million|billion|trillion"
)


def _currency(match: re.Match[str]) -> str | None:
    """The code `match`, one of `_NAMED`, names, `None` where it does not settle one."""
    if match["ppp"]:
        return PPP
    if name := match["name"]:
        return _BY_NAME[name.lower()]
    if match["end"]:
        return None
    if code := match["code"]:
        return {"RMB": "CNY", "WON": None}.get(code.upper(), code.upper())
    if sign := match["sign"]:
        currency, own = _ALONE.get(sign, (None, set[str]()))
        return currency if match["prefix"].lower() in {"", *own} else None
    noun = match["noun"].lower()
    currency, own = _ALONE.get(noun.rstrip("s"), (None, set[str]()))
    if currency is None:
        shared = _BY_NOUN.get(noun) or _BY_NOUN.get(noun.removesuffix("s")) or set()
        currency = next(iter(shared)) if len(shared) == 1 else None
    before = (match["whose"] or "").lower()
    plain = (
        not before or before in own or _NEUTRAL.fullmatch(before) is not None or before.isdigit()
    )
    return currency if plain else None


# --- Prices -------------------------------------------------------------------

_SIGN: Final = r"(?:u\.?s\.? ?)?[$\u20ac\u00a3]"
# The words that name current prices and those that name constant ones, alone; and the words
# that do so before what they price, as "current" in "current dollars" and "real" in "real GDP".
# "Current GDP" and "today's value" may ask for the newest figure, and aid can stay "constant",
# so they name no prices.
# "As before adjusted for inflation" asks for constant prices again.
_NOT: Final = (
    r"\b(?:not|non|no|without|never|(?<!as )before|\w+n['\u2019]t)[ -](?:be |been |being |any )?"
)
NOT_ADJUSTED: Final = (
    rf"(?:\bunadjusted|{_NOT}"
    r"(?:adjust\w*(?: \w+){0,3}? for inflation|inflation[ -]adjust\w+|deflat\w+"
    r"|in (?:constant|real)(?: \w+)? (?:prices?|money|terms)))\b"
)
# "Switch to current" names prices where it is a request and nothing they could belong to
# follows. "How did aid change from 2010 to current?", "change the period to current" and "move
# the end to current" name years.
_NO_REQUEST: Final = (
    r"\b(?:how|did|does|has|have|what|which|why|period|years?|dates?|start|end"
    r"|from (?:the year )?\d{4})\b"
)
_TO_CURRENT: Final = (
    rf"(?:^|[.;?!])(?:(?!{_NO_REQUEST})[^.;?!])*?"
    rf"\b(?:switch|change|convert|move|go|put|turn)(?:ing)?\b"
    rf"(?:(?!{_NO_REQUEST})[^.;?!]){{0,40}}? (?:in)?to current"
    r"(?=\s*(?:$|[.,;?!]|(?:ones?|instead|please|and|again)\b))"
)
_CURRENT_ALONE: Final = rf"\bnominal\b|{NOT_ADJUSTED}|{_TO_CURRENT}"
_CURRENT_BEFORE: Final = (r"(?:current|today['\u2019]s)", r"prices?|money|terms")
_CONSTANT_ALONE: Final = (
    r"\b(?:deflat\w+|inflation[ -]adjusted|adjust\w*(?: \w+){0,3}? for inflation"
    r"|(?:without|net of|excluding) inflation)\b"
)
_CONSTANT_BEFORE: Final = (r"(?:constant|real)", r"prices?|money|terms|values?|gdp")
# A base year, or several, as in "2015 dollars", "at 2015 or 2020 prices", "prices of 2015" and
# "base year 2015". "Over 2000 dollars" is an amount, and "oil prices in 2022" names the year of
# the figures.
YEAR: Final = r"(?:19|20)\d\d"
_YEARS: Final = rf"({YEAR}(?:(?:, {YEAR})*,? (?:or|and) {YEAR})?)"
_YEAR_ALONE: Final = rf"\b(?:prices? (?:of|from)|base years?(?: of)?|deflat\w+ to) {_YEARS}\b"
_YEAR_BEFORE: Final = (
    r"(?<!over )(?<!above )(?<!under )(?<!below )(?<!than )(?<!least )(?<!most )"
    rf"(?:constant )?{_YEARS}(?:['\u2019]s)?",
    r"prices?|money|terms",
)


class PricesSaid(NamedTuple):
    """The prices a sentence names: `current` ones, `constant` ones, and the base `years` it
    names, which name constant prices with or without the word."""

    current: bool
    constant: bool
    years: frozenset[int]


class PricePhrases(NamedTuple):
    """The matches in a sentence that name current prices, constant ones and base years."""

    current: list[re.Match[str]]
    constant: list[re.Match[str]]
    years: list[re.Match[str]]


def priced(message: str) -> PricePhrases:
    """Every phrase of `message` that names prices, by their kind. A denial that a figure is
    adjusted (`NOT_ADJUSTED`) names current ones."""

    def said(alone: str, before: tuple[str, str], words: str = message) -> list[re.Match[str]]:
        basis, priced = before
        # One or two words may stand between, as in "current Canadian dollars", though
        # "2020 in dollars" gives a year and a currency, another year is its own base year, and
        # "2015 million dollars" is an amount.
        between = r"(?:(?!in\b|\d{4}\b|(?:thous|mill|bill|trill)\w+\b)[\w.]+[ -]){0,2}"
        patterns = [
            rf"\b(?i:{basis})[ -](?i:(?:{priced})\b|{between}(?:{_PRICED})s?\b)",
            rf"\b(?i:{basis})[ -](?:{_CODES})\b",
            rf"\b(?i:{basis}) (?i:{_SIGN})",
            f"(?i:{alone})",
        ]
        return [found for pattern in patterns for found in re.finditer(pattern, words)]

    # Blanked at their own length, so a match keeps its place in `message`.
    adjusted = re.sub(f"(?i:{NOT_ADJUSTED})", lambda found: " " * len(found[0]), message)
    return PricePhrases(
        current=said(_CURRENT_ALONE, _CURRENT_BEFORE),
        constant=said(_CONSTANT_ALONE, _CONSTANT_BEFORE, adjusted),
        years=said(_YEAR_ALONE, _YEAR_BEFORE),
    )


def prices_said(message: str) -> PricesSaid:
    """The prices `message` names: current ones, as "in current U.S. dollars" does, constant
    ones, as "real GDP" does, and base years, as "in 2015 dollars" does. The currencies it can
    name are those of `dfo_spec_kit.units`."""
    found = priced(message)
    return PricesSaid(
        current=bool(found.current),
        constant=bool(found.constant),
        years=frozenset(int(year) for each in found.years for year in re.findall(YEAR, each[1])),
    )


# What stands for each settled phrase of money in the words left to read.
_SETTLED: Final = "\ufffc"
# The words of money and prices that settle nothing where they stand outside such a phrase. A
# denial of prices ("not in constant prices") and a year beside money that is no range
# ("constant prices (2015)", "dollars of 2015", "2015 constant USD") settle nothing either.
_UNSETTLED: Final = re.compile(
    r"(?i)\b(?:constant(?! (?:rate|share|level)\b)|deflat\w+|re-?based?|base|cash terms|in cash"
    r"|parity|purchasing[ -]power|lcu|sdrs?|drawing rights|f?cfa(?! (?:francs? )?(?:area|zone)\b)"
    r"|currenc(?:y|ies)|k?shs?|rs|(?:at|in) (?:\w+ )?(?:prices|values)"
    r"|real(?! (?:estate|exchange|interest|effective|time)\b)"
    r"|adjust(?:ed|ing)?(?! (?:net|savings)\b)|today['\u2019]s|current (?:values?|costs?)"
    r"|correct(?:ed|ing|ions?)|for (?:\w+ )?price (?:rises?|changes?|increases?|growth)"
    r"|(?:after|before|for) inflation|exchange rates? of (?=\d)|international(?= ?"
    + _SETTLED
    + r"))\b"
    r"|= ?100\b"
    rf"|\b(?:not|never|nor|neither|\w+n['\u2019]t|rather than|instead of)\b[^.;]*{_SETTLED}"
    rf"|{_SETTLED}[ (]*(?:(?:of|from) )?{YEAR}(?! ?(?:to|and|or|through|until|[-\u2013/,])(?:\W|\d))"
    rf"|(?<!to )(?<!and )(?<![-\u2013]){YEAR}[ -]?{_SETTLED}"
)


class _Read(NamedTuple):
    """What the reader settles of a sentence's money, and the words `left` with each settled
    phrase as `_SETTLED`."""

    prices: PricesSaid
    currencies: list[str | None]
    left: str


def _read(message: str) -> _Read:
    currencies = list(_NAMED.finditer(message))
    spans = [found.span() for each in priced(message) for found in each]
    spans += [
        (start + len(whose) + 1 if whose and not whose.isdigit() else start, end)
        for match in currencies
        for whose, (start, end) in [(match["whose"], match.span())]
    ]
    left, at = "", 0
    for start, end in sorted(spans):
        if start >= at:
            left += message[at:start] + _SETTLED
        at = max(at, end)
    return _Read(prices_said(message), [*map(_currency, currencies)], left + message[at:])


def names_other_money(message: str, currency: str) -> bool:
    """Whether `message` names a currency other than `currency`, or one the reader cannot
    settle."""
    return any(each != currency for each in _read(message).currencies)


def money_agrees(message: str, units: Collection[UnitReading]) -> bool:
    """Whether all the money `message` names is that of each of `units`. Words that name no
    currency and no kind of prices, as "food prices", agree with any. Money the reader cannot
    settle (`_UNSETTLED`) agrees with none, as does any where there are no `units`."""
    prices, currencies, left = _read(message)
    if _UNSETTLED.search(left):
        return False
    constant = prices.constant or bool(prices.years)
    if not (prices.current or constant or currencies):
        return True
    return bool(units) and all(
        all(currency == unit.currency for currency in currencies)
        and (not prices.current or unit.prices == UnitPrices.CURRENT)
        and (not constant or unit.prices == UnitPrices.CONSTANT)
        and (not prices.years or prices.years == {unit.base_year})
        for unit in units
    )


# --- Years --------------------------------------------------------------------

# "2015-22" and "2015/16", "'15", and "the 2010s".
_SHORT_RANGE: Final = re.compile(rf"\b({YEAR})([-\u2013/])(\d\d)\b(?![-\u2013/]?\d)")
_SHORT_YEAR: Final = re.compile(r"(?<![\w'\u2019])['\u2018\u2019](\d\d)(?![\d'\u2019]|s\b)")
_DECADE: Final = re.compile(rf"\b({YEAR[:-2]})0['\u2019]?s\b")
# The words that place years without naming both ends, as "since 2015", "FY15", "the noughties"
# and "the last five years". "Years" does after any count, though not in "years of schooling".
_OPEN_YEARS: Final = re.compile(
    r"(?i)\b(?:since|after|before|until|till|onwards?|recent\w*|(?:lat|new|earli)est|last|past"
    r"|previous|prior|now(?:adays)?|today|to date|so far|present|decades?|ever|histor\w+|on record"
    r"|all years|this year|current(?:ly)?(?! account)|fiscal|quarters?|century|early|mid|late|era"
    r"|years(?! of (?:age|education|school\w*)\b)|(?:\d\d? |\w+-)year(?!-)|fy ?(?:\d\d){1,2}"
    r"|\d0['\u2019]?s|(?:twen|thir|for|fif|six|seven|eigh|nine|nough|augh)ties)\b"
)
_EACH_YEAR: Final = re.compile(r"(?i)\b(?:(?:each|every|by) year|year by year|over time|trends?)\b")


def years_agree(message: str, periods: Sequence[tuple[int, int]], *, edited: bool) -> bool:
    """Whether all `message` says of years holds of `periods`, the first and last years of the
    results that answer it. Base years are prices (`money_agrees`).

    Several years must be the ends of `periods`, with every end among them: "2015 to 2022" agrees
    with that period alone, and "the 2010s" with 2010 to 2019. One year must lie inside a plan
    never `edited`, where a step can answer an ask of one year beside others, and be the whole
    period of an edited one. "Each year" agrees with a period of several. Words that leave an end
    open, as "since 2015", "the last five years" and "latest", agree only where the plan was never
    edited, since they made its period then, and with the years they do name inside it."""
    left = _read(message).left
    left = _SHORT_RANGE.sub(lambda m: f"{m[1]}{m[2]}{m[1][:2]}{m[3]}", left)
    left = _SHORT_YEAR.sub(lambda m: f"{19 if m[1] > '50' else 20}{m[1]}", left)
    left = _DECADE.sub(lambda m: f"{m[1]}0-{m[1]}9", left)
    named = {int(year) for year in re.findall(rf"(?<!\d){YEAR}(?!\d)", left)}
    ends = {year for period in periods for year in period}
    inside = all(ends and min(ends) <= year <= max(ends) for year in named)
    if _OPEN_YEARS.search(left):
        return inside and not edited
    if _EACH_YEAR.search(left) and ends and all(start == end for start, end in periods):
        return False
    if len(named) == 1 and not edited:
        return inside
    return not named or (bool(ends) and ends <= named and {min(named), max(named)} <= ends)
