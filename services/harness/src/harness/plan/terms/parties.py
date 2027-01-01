"""The party words a plan states, and the side of a flow each names.

Words about one source or one output name one party when on the same side. Across sources they keep
their kind of flow: "donor" and "creditor" are two parties there.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal, get_args

# A copy of apis' role-text lexicon (`_ROLE_TEXT_TO_AXIS` in `search/engine/role_text.py`) with the
# role columns it resolves to. `tests/pipeline/evidence/test_evidence.py` holds it to that lexicon.
_GIVING_ROLES = frozenset(
    {
        "origin",
        "from",
        "donor",
        "provider",
        "funder",
        "source",
        "creditor",
        "lender",
        "exporter",
        "financingprovider",
    }
)
_RECEIVING_ROLES = frozenset(
    {
        "destination",
        "to",
        "recipient",
        "beneficiary",
        "debtor",
        "borrower",
        "importer",
        "target",
        "financingrecipient",
    }
)
_PLACE_NOUNS = frozenset({"country", "economy", "nation", "place"})

FlowSide = Literal["giving", "receiving"]
Party = Literal["giving", "receiving", "place"]

# One giving and one receiving word per kind of flow. Each is in `search`'s lexicon, so a
# requirement's role reaches `search` as written.
PartyRole = Literal["donor", "recipient", "creditor", "debtor", "exporter", "importer"]
PARTY_ROLES: tuple[PartyRole, ...] = get_args(PartyRole)

# For a measure with no flow. An entity's `role` and an ask's `over` do not take it.
COUNTRY: Literal["country"] = "country"
BreakdownWord = Literal[
    "donor", "recipient", "creditor", "debtor", "exporter", "importer", "country"
]
BREAKDOWN_WORDS: tuple[BreakdownWord, ...] = get_args(BreakdownWord)

# "Aid by country" lists recipients.
COUNTRY_OF_FLOW: PartyRole = "recipient"

_PARTY_ROLE_OF: dict[str, PartyRole] = {
    **dict.fromkeys(
        ("donor", "origin", "from", "provider", "funder", "source", "financingprovider"),
        "donor",
    ),
    **dict.fromkeys(
        ("recipient", "destination", "to", "beneficiary", "target", "financingrecipient"),
        "recipient",
    ),
    "creditor": "creditor",
    "lender": "creditor",
    "debtor": "debtor",
    "borrower": "debtor",
    "exporter": "exporter",
    "importer": "importer",
}

_PARTY_ROLES_OF_COLUMN: dict[str, tuple[PartyRole, ...]] = {
    "origin": ("donor", "creditor", "exporter"),
    "destination": ("recipient", "debtor", "importer"),
}

# The words that name a side alone, and no kind of flow.
_COLUMN_OF_SIDE_WORD = {
    "origin": "origin",
    "from": "origin",
    "destination": "destination",
    "to": "destination",
}


def flow_side(word: str) -> FlowSide | None:
    """Which side of a flow `word` names, `None` when its tokens are on both sides or on none.

    Tokens are casefolded and may be plural: "Donor countries" is the giving side.
    """
    sides = {side for token in _tokens(word) if (side := _token_side(token))}
    return sides.pop() if len(sides) == 1 else None


def same_party(first: str, second: str) -> bool:
    """Whether two party words are on one side of a flow, and so name one party of one source.

    A word `flow_side` cannot place matches no word.
    """
    side = flow_side(first)
    return side is not None and side == flow_side(second)


def party_among(word: str, words: Iterable[str]) -> bool:
    return any(same_party(word, other) for other in words)


def words_for_one_party[Word: str](words: Iterable[Word]) -> tuple[Word, ...]:
    """The distinct words of `words` that name a party another of them names.

    ("creditor", "recipient", "debtor") gives ("recipient", "debtor").
    """
    distinct = tuple(dict.fromkeys(words))
    return tuple(
        word
        for word in distinct
        if party_among(word, (other for other in distinct if other != word))
    )


def flow_word(word: BreakdownWord) -> PartyRole:
    return COUNTRY_OF_FLOW if word == COUNTRY else word


def on_side(role: str | None, word: BreakdownWord) -> bool:
    """Whether a party named in `role` is on the side of `word`. A place with no role is on
    `country`'s.
    """
    if role in (None, COUNTRY):
        return word == COUNTRY
    return same_party(flow_word(word), role)


def without_repeated_country(by: Iterable[BreakdownWord]) -> tuple[BreakdownWord, ...]:
    """`by` without `country` where a receiving word is beside it, since both name one party."""
    words = tuple(by)
    if not party_among(COUNTRY_OF_FLOW, words):
        return words
    return tuple(word for word in words if word != COUNTRY)


def across_party(word: str) -> Party | None:
    """The party an `across` word names whole, or `None` when it names no such party.

    Every token has to be on one side, or every token a place noun. "Donor countries" narrows the
    side, and "African country" or "bilateral donor" describes a population no open axis covers
    whole.
    """
    tokens = _tokens(word)
    if tokens and all(_is_place_noun(token) for token in tokens):
        return "place"
    sides = {side for token in tokens if (side := _token_side(token))}
    if len(sides) != 1 or not all(_token_side(token) for token in tokens):
        return None
    return sides.pop()


def place_qualified_party(word: str) -> str | None:
    """The party word of an `across` with a place noun beside it ("donor" for "donor countries")."""
    tokens = _tokens(word)
    parties = [singular(token) for token in tokens if _token_side(token)]
    places = [token for token in tokens if _is_place_noun(token)]
    unread = len(parties) + len(places) != len(tokens)
    if not parties or not places or unread or flow_side(word) is None:
        return None
    return " ".join(parties)


def role_party(role: str) -> Party | None:
    return flow_side(role) or across_party(role)


def party_role(phrase: str) -> PartyRole | None:
    """The `PARTY_ROLES` word `phrase` stands for, or `None` when it stands for none or several.

    "lender" gives "creditor", "bilateral donor" gives "donor", and so does "origin".
    """
    roles = {
        role
        for token in _tokens(phrase)
        if (role := _PARTY_ROLE_OF.get(token) or _PARTY_ROLE_OF.get(singular(token)))
    }
    return roles.pop() if len(roles) == 1 else None


def open_party(word: str) -> str | None:
    """The party a search's `open_roles` word asks to keep open, or `None` for none or several.

    A word naming a side alone ("origin", "from") gives the role column, which has the donor of one
    flow and the creditor of another.
    """
    role = party_role(word)
    if role is None:
        return None
    columns = {
        _COLUMN_OF_SIDE_WORD.get(form)
        for token in _tokens(word)
        for form in (token, singular(token))
        if form in _PARTY_ROLE_OF
    }
    column = columns.pop() if len(columns) == 1 else None
    return column or role


def column_party_roles(column: str) -> str:
    """A role column in the words an entity's `role` takes: `origin` as "donor/creditor/exporter"."""
    roles = _PARTY_ROLES_OF_COLUMN.get(column)
    return "/".join(roles) if roles else column


def singular(phrase: str) -> str:
    if phrase.endswith("ies"):
        return phrase[:-3] + "y"
    return phrase.removesuffix("s")


def _tokens(word: str) -> list[str]:
    return re.findall(r"[^\W_]+", word.casefold())


def _token_side(token: str) -> FlowSide | None:
    for form in (token, singular(token)):
        if form in _GIVING_ROLES:
            return "giving"
        if form in _RECEIVING_ROLES:
            return "receiving"
    return None


def _is_place_noun(token: str) -> bool:
    return token in _PLACE_NOUNS or singular(token) in _PLACE_NOUNS
