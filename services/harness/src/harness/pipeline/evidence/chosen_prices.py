"""The prices a user's words choose for the figures they ask for (`prices_chosen`), and those the
name of a series in them states (`series_prices`).

`harness.pipeline.evidence.spoken` finds every phrase that names prices. A phrase is a choice only
in one of the forms of a request:

- it says how the figures asked for are shown, as in "US aid in constant prices";
- it is what a request asks for, as in "use current prices";
- it is all the user says, as in "constant 2015 dollars, please".

A denial in one of the same forms, as "don't use constant prices", chooses the other kind. In any
other place the phrase chooses nothing: a question about prices ("what are constant prices?"), a
remark on the figures shown ("these are in constant prices"), and a denial of something else. So a
wording this module does not know leaves the prices to the defaults.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from enum import Enum, auto
from typing import Final, NamedTuple

from harness.pipeline.evidence.spoken import NOT_ADJUSTED, YEAR, PricesSaid, priced

NO_PRICES: Final = PricesSaid(current=False, constant=False, years=frozenset())

_I: Final = re.IGNORECASE
_NT: Final = r"n['\u2019]?t"
# The full stop of "U.S." ends no sentence. A request ends the remark before it, as in "that's in
# constant prices, I asked for current ones".
_SENTENCE: Final = re.compile(
    r"(?:(?<!\b[A-Za-z])[.]|[?!;\n])(?=\s|$)"
    r"|(?:,|(?=\s(?:but|and)\s))(?=\s+(?:(?:but|and)\s+)?(?:i (?:want|need|asked)|please (?!$)|use\b))",
    _I,
)

# The figures an answer holds, whatever they measure, and the words that point at them.
_SHOWN: Final = (
    r"(?:figures?|numbers?|amounts?|values?|data|charts?|tables?|graphs?|cards?|answers?|results?"
    r"|totals?|series|units?|prices?)"
)
_THESE: Final = (
    rf"(?:(?:it|this|that|these|those|they|them|all|any|the|your|its|their|{_SHOWN})\b ?)"
)

# --- Sentences that ask for no figures ------------------------------------------

_KIND: Final = r"(?:current|constant|real|nominal|inflation|deflat\w+)"
_ABOUT_PRICES: Final = re.compile(
    rf"\bwhy\b|\bexplain\w*|\bdefin\w+|\bunderst\w+|\bwonder\w*|\bconfus\w+|\bmeaning\b"
    rf"|\bmeans?\W*$|\bmeans? by\b|\bdo(?:es)? .*\bmean\b"
    rf"|\bdiffer\w*(?: \w+){{0,2}}? between (?:the )?{_KIND}\b"
    rf"|\bhow (?:(?:do|did|does|are|is|were|was) (?:you|{_KIND})|(?:are|is|were|was) {_THESE})"
    rf"|\bwhat(?:['\u2019]s| is| are| was| were)(?: the| a| an)? {_KIND}\b"
    # A question that a yes or a no answers, and a remark, on what the figures shown are.
    rf"|^\W*(?:so |and |but )?(?:is|are|am|was|were)(?:{_NT}| not)?\b"
    rf"|^\W*(?:so |and |but )?(?:has|have) {_THESE}{{1,3}}been\b"
    rf"|^\W*(?:so |and |but )?(?:do|does|did|has|have)(?:{_NT}| not)? you\b"
    rf"|^\W*(?:so |and |but )?{_THESE}{{1,3}}(?:is|are|was|were|seems?|looks?)(?:{_NT}| not)?\b"
    rf"|^\W*(?:so |and |but )?(?:it|that|they)['\u2019](?:s|re) (?:not )?(?:in )?(?:{_KIND}|\d{{4}})\b"
    r"|^\W*(?:so |and |but )?you (?!should|can|could|must|need|may)\b"
    r"|\bif\b(?! possible)|\bwhether\b",
    _I,
)
_QUESTION: Final = re.compile(
    rf"^\W*(?:and |but |so )?(?:what|which|who|whose|where|when|how|do|does|did|has|have|should"
    rf"|shall|can|could|would|will|may)(?:{_NT}|['\u2019]s)?\b|\?\W*$",
    _I,
)
# The words of a question that name nothing to measure.
_NO_MEASURE: Final = re.compile(
    rf"(?:what|which|how|do|does|did|has|have|should|shall|can|could|would|will|may|be|been|i|you|we"
    rf"|me|us|my|our|a|an|in|at|to|of|for|by|with|on|and|or|then|now|so|but|just|only|also|about|use"
    rf"|used|using|show|shown|showing|given|expressed|reported|calculated|measured|better|best|right"
    rf"|{_THESE}|{_KIND})",
    _I,
)

# --- The words before a phrase of prices ----------------------------------------

_FILL: Final = (
    r"(?:(?:the|both|their|its|local|terms of|(?:thousand|million|billion)s? of)\s+)*[\"'\u201c(]?"
)
_IN: Final = r"(?:in|at|using|with)"
# Money is measured in the prices that stand beside a measure, a year or a mark.
_BESIDE: Final = (
    rf"(?:[,(:\u2013\u2014-]|\b{YEAR}|\b(?:aid|oda|gdp|gni|debt|flows|disbursements|commitments"
    rf"|grants|spending|exports|imports|revenues?|{_SHOWN}))"
)
_SHOWS: Final = re.compile(rf"(?:\b{_IN}|{_BESIDE})\s*{_FILL}$", _I)
# "Convert the aid to Kenya to constant prices."
_TURNS: Final = re.compile(
    rf"\b(?:switch|change|convert|move|go|put|turn|adjust|deflate)\b[^,;]*\b(?:in)?to\s+{_FILL}$",
    _I,
)
_VERB: Final = (
    r"(?:use|show|give|get|want|need|prefer|like|love|choose|pick|take|apply|switch|change|convert"
    r"|move|go|put|turn|make|set|keep|stick|express|report|plot|draw|display|try|do|have|adjust"
    r"|deflate|return|compare)"
)
_REQUESTS: Final = re.compile(
    rf"\b(?:{_VERB}(?:ing)?|asked for|wanted|said|meant)"
    rf"(?: (?:me|us|it|back|over|to|into|for|as|{_IN}|please|only|just|{_THESE}))*\s*{_FILL}$",
    _I,
)
_ALONE: Final = re.compile(
    r"^(?:\W|\b(?:and|or|now|but|ok(?:ay)?|no|yes|please|just|only|then|so|again|also|sorry|thanks"
    r"|thank you|hi|actually|instead|same|the same|(?:what|how) about)\b)*$",
    _I,
)
_ASKED_ON: Final = re.compile(r"\b(?:and|or|now|but|then|same|about)\b", _I)
# "Constant prices are confusing" says something of them.
_SAID_OF: Final = re.compile(
    rf"^\W*(?:is|are|was|were|do|does|did|can|could|will|would|have|has|seem|look|make|work|sound"
    rf"|mean|show|give|hide)(?:s|{_NT})?\b",
    _I,
)

_NO: Final = re.compile(
    r"\b(?:not|no|never|without|nor|neither|cannot|stop\w*|avoid\w*|instead of|rather than"
    r"|\w+n['\u2019]t|dont|doesnt|didnt)\b",
    _I,
)
_CLAUSE: Final = re.compile(r"[,;:]|\b(?:but|and|then)\b", _I)
_DENIED: Final = re.compile(
    rf"(?:\b(?:do not|do{_NT}|never|should not|should{_NT}|must not|must{_NT}|stop|avoid|quit)"
    rf"(?: please)?(?: {_VERB}(?:t?ing)?)?"
    rf"|\bi (?:do not|do{_NT}|did not|did{_NT}|never) (?:want|need|like|ask for|asked for|mean)"
    rf"|\b(?:not|no|no more|without|instead of|rather than|as opposed to|drop|remove|skip"
    rf"|ditch)(?: (?:use|using))?)"
    rf" (?:{_THESE}|be |been )*(?:(?:{_IN}|to|into)\s+)?{_FILL}$",
    _I,
)
# "I prefer constant prices to current prices."
_LESS_LIKED: Final = re.compile(rf"\bprefer\w*\b.*\b(?:to|over)\s+{_FILL}$", _I)
_FROM: Final = re.compile(rf"\bfrom\s+{_FILL}$", _I)

_ASKS_FOR: Final = re.compile(r"^\W*(?:\w+ )?(?:can|could|would|will|may|shall) (?:you|we|i)\b", _I)
_LEADING_IN: Final = re.compile(rf"\b{_IN}\s*{_FILL}$", _I)
_SWITCHED: Final = re.compile(r"\b(?:in)?to current$", _I)
_JOINED: Final = re.compile(r"^\W*(?:(?:and|or|vs|versus)\b\W*)?(?:(?:in|at) )?$", _I)
# The words that say of a figure that it is, or is not, adjusted, wherever they stand.
_ADJECTIVE: Final = re.compile(
    rf"(?:nominal|deflat\w+|adjust\w*|inflation|(?:without|net of|excluding) inflation"
    rf"|{NOT_ADJUSTED})\b",
    _I,
)

# --- Series ---------------------------------------------------------------------

# What is published under a name that states its prices, as "real GDP" and "nominal wages".
_SERIES: Final = re.compile(
    rf"^\W*(?:(?:and|or|vs|versus)\W+{_KIND} )?(?:per capita )?"
    r"(?:gdp|gni|gnp|gross|national|income|output|growth|wages?|earnings|(?:\w+ ){0,2}rates?)\b",
    _I,
)
# "In current and constant prices": the first word leaves its noun to the second.
_FIRST_OF_TWO: Final = re.compile(
    r"\b(?P<kind>current|nominal|constant|real)\s*(?:,|/|and|or|and/or|vs\.?|versus)\s*(?:in )?$",
    _I,
)


class _Kind(Enum):
    CURRENT = auto()
    CONSTANT = auto()


class _Place(Enum):
    """What the words around a phrase of prices make of it."""

    CHOSEN = auto()
    DENIED = auto()
    NOTHING = auto()


class _Phrase(NamedTuple):
    """One phrase of prices in a sentence: its kind, its base years, its span, and whether it is
    an `adjective` of what it prices, as "nominal" and "adjusted for inflation" are."""

    kind: _Kind
    years: frozenset[int]
    start: int
    end: int
    adjective: bool


def prices_chosen(message: str) -> PricesSaid:
    """The prices `message` asks for its figures in, none where its words settle none. Current
    and constant ones both, where it asks for each."""
    return _read(message)[0]


def series_prices(message: str) -> PricesSaid:
    """The prices of the series `message` names, as "nominal GDP" does. They are those of its data
    alone, and no choice for any other."""
    return _read(message)[1]


def _read(message: str) -> tuple[PricesSaid, PricesSaid]:
    asked: list[_Phrase] = []
    denied: list[_Phrase] = []
    series: list[_Phrase] = []
    for sentence in _sentences(message):
        for phrase, place in _placed(sentence):
            named = phrase.adjective or sentence[phrase.end - 3 : phrase.end].lower() == "gdp"
            tail = sentence[phrase.end :]
            if named and (not phrase.adjective or _SERIES.match(tail)):
                if place is not _Place.DENIED:
                    series.append(phrase)
            elif place is _Place.CHOSEN:
                asked.append(phrase)
            elif place is _Place.DENIED:
                denied.append(phrase)
    return _said(asked) if asked else _other_than(denied), _said(series)


def _sentences(message: str) -> Iterator[str]:
    at = 0
    for end in _SENTENCE.finditer(message):
        yield message[at : end.end()]
        at = end.end()
    yield message[at:]


def _said(phrases: list[_Phrase]) -> PricesSaid:
    return PricesSaid(
        current=any(each.kind is _Kind.CURRENT for each in phrases),
        constant=any(each.kind is _Kind.CONSTANT and not each.years for each in phrases),
        years=frozenset(year for each in phrases for year in each.years),
    )


def _other_than(denied: list[_Phrase]) -> PricesSaid:
    """The one kind left where every one of `denied` is of the other. A denial of one base year
    leaves the others open, so it settles nothing."""
    kinds = {each.kind for each in denied}
    if len(kinds) != 1 or any(each.years for each in denied):
        return NO_PRICES
    constant = kinds == {_Kind.CURRENT}
    return PricesSaid(current=not constant, constant=constant, years=frozenset())


def _phrases(sentence: str) -> list[_Phrase]:
    found = priced(sentence)
    years = [
        _Phrase(
            _Kind.CONSTANT,
            frozenset(int(year) for year in re.findall(YEAR, each[1])),
            *each.span(),
            adjective=_ADJECTIVE.match(each[0]) is not None,
        )
        for each in found.years
    ]
    others = [
        _Phrase(kind, frozenset(), *each.span(), adjective=_ADJECTIVE.match(each[0]) is not None)
        for kind, matches in (
            (_Kind.CURRENT, found.current),
            (_Kind.CONSTANT, found.constant),
        )
        for each in matches
    ]
    # "Not in constant 2015 prices" denies one base year, and names no other prices.
    kept = [
        each
        for each in others
        if not any(each.start < year.start < each.end for year in years)
        or not re.match(NOT_ADJUSTED, sentence[each.start : each.end], _I)
    ]
    return sorted([*years, *kept], key=lambda each: (each.start, each.end))


def _placed(sentence: str) -> Iterator[tuple[_Phrase, _Place]]:
    """Each phrase of prices in `sentence` with what its place makes of it."""
    phrases = _phrases(sentence)
    asks_figures = _ABOUT_PRICES.search(sentence) is None
    before: tuple[_Phrase, _Place] | None = None
    for phrase in phrases:
        words = sentence[: phrase.start]
        other = _FIRST_OF_TWO.search(words)
        if other:
            words = words[: other.start()]
        if not asks_figures:
            place = _Place.NOTHING
        elif before is not None and _JOINED.match(sentence[before[0].end : phrase.start]):
            place, other = before[1], None
        else:
            place = _place(sentence, phrase, words, preceded=before is not None)
        if other and other["kind"].lower() in ("constant", "real"):
            yield phrase._replace(kind=_Kind.CONSTANT, years=frozenset()), place
        elif other:
            yield phrase._replace(kind=_Kind.CURRENT, years=frozenset()), place
        before = phrase, place
        yield before


def _place(sentence: str, phrase: _Phrase, words: str, *, preceded: bool) -> _Place:
    """What the `words` before `phrase` make of it, in a sentence that is not about prices."""
    said = sentence[phrase.start : phrase.end]
    if _SWITCHED.search(said):
        return _Place.DENIED if _NO.search(said) else _Place.CHOSEN
    if _DENIED.search(words) or (preceded and _LESS_LIKED.search(words)):
        return _Place.DENIED
    unsettled = _NO.search(_CLAUSE.split(words)[-1]) or _FROM.search(words)
    chosen = not unsettled and _asked_for(sentence, phrase, words)
    return _Place.CHOSEN if chosen else _Place.NOTHING


def _asked_for(sentence: str, phrase: _Phrase, words: str) -> bool:
    question = _QUESTION.search(sentence) is not None
    lead = _LEADING_IN.sub("", words)
    if _ALONE.match(lead):
        if not phrase.adjective and _SAID_OF.match(sentence[phrase.end :]):
            return False
        # "Constant prices?" asks something of them, and "and constant prices?" asks for them.
        if not question or lead != words or _ASKED_ON.search(lead):
            return True
    if (_REQUESTS.search(words) or _TURNS.search(words)) and (
        not question or _ASKS_FOR.match(sentence)
    ):
        return True
    if not phrase.adjective and not _SHOWS.search(words):
        return False
    return not question or _names_a_measure(sentence)


def _names_a_measure(question: str) -> bool:
    """Whether `question` has a word beyond those that point at figures shown or name prices."""
    return any(
        word == "US" or not (word.isdigit() or _NO_MEASURE.fullmatch(word))
        for word in re.findall(r"\w+", question)
    )
