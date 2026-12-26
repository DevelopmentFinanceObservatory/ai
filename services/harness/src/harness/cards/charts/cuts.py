"""Which members a cut chart lists and in what order: the direction it ranks in, the words
that name the members it kept, the title that states them, a plan's ranking of them, and
the order a card's user chose."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, get_args

from harness.cards.frames.derived import Direction


class Ranking(StrEnum):
    """Which members a cut lists, as a title, a note and a reply name them. A cut that
    follows neither a plan's ranking nor an order its request states lists the `LARGEST`.
    One that follows either lists the largest or the smallest of values of zero or more,
    and the highest or the lowest where a value is negative."""

    LARGEST = "largest"
    SMALLEST = "smallest"
    HIGHEST = "highest"
    LOWEST = "lowest"

    @property
    def direction(self) -> Direction:
        """The order by value the members are drawn in."""
        return "ascending" if self in {Ranking.SMALLEST, Ranking.LOWEST} else "descending"


# How a cut is stated whose members a plan ranked by a value its card does not draw.
ANOTHER_MEASURE = "ranked by another measure"

# The longest title a card takes.
TITLE_CHARS = 120

# The words a title states a cut in (`harness.cards.charts.binding.TopMembers.words`), with
# the period the card shows before them.
_CUT_STATED = re.compile(
    r"(?P<period>, [\d/-]+(?: to [\d/-]+)?)? \(\d+ (?:(?:"
    + "|".join(Ranking)
    + r") of \d+ in [^()]+|of \d+ in [^()]+, "
    + ANOTHER_MEASURE
    + r")\)"
)


def cut_ending(words: str | None, *, period: str | None) -> str:
    """How a card's title ends: the `period` the card shows, then the `words` of its cut,
    each left out when None."""
    return ("" if period is None else f", {period}") + ("" if words is None else f" ({words})")


def without_cut(title: str) -> str:
    """`title` without the cut it states and the period before it."""
    return _CUT_STATED.sub("", title)


def recut_title(title: str, words: str | None, *, period: str | None) -> str:
    """`title` with the cut it states replaced by the `words` and the `period` of the card
    drawn now, its other words shortened to fit `TITLE_CHARS`. With no `words`, for a card
    that is not cut, the statement is dropped and the period before it stays. A title that
    states no cut is `title` as it is."""
    stated = _CUT_STATED.search(title)
    if stated is None:
        return title
    ending = (stated["period"] or "") if words is None else cut_ending(words, period=period)
    after = ending + title[stated.end() :]
    return title[: stated.start()][: max(0, TITLE_CHARS - len(after))] + after


@dataclass(frozen=True, kw_only=True)
class RankedMembers:
    """The `members` of the frame column `column` in the order a plan's ranking places
    them, first place first, and the `direction` it ranks values in."""

    column: str
    direction: Direction
    members: tuple[str, ...]


# The order a card's user chose: a direction, or `unordered` for no order.
type ChosenOrder = Literal["ascending", "descending", "unordered"]


@dataclass(frozen=True, kw_only=True)
class CardRecord:
    """What a card keeps of how it was drawn that its stored intent does not say: the
    order its user chose (`chosen_order`), None where its user chose none and DFO or the
    plan behind its frame orders it."""

    chosen_order: ChosenOrder | None = None

    def as_json(self) -> dict[str, Any]:
        return {} if self.chosen_order is None else {"chosen_order": self.chosen_order}

    @classmethod
    def from_json(cls, stored: Any) -> CardRecord:
        """The `CardRecord` `as_json` wrote; an empty one for a card that keeps none."""
        chosen = stored.get("chosen_order") if isinstance(stored, Mapping) else None
        return cls(chosen_order=chosen if chosen in get_args(ChosenOrder.__value__) else None)


# The record of a card that keeps none.
NO_RECORD = CardRecord()
