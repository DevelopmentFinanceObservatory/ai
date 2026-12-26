"""Which members a cut chart lists and in what order: the direction it ranks in, the words
that name the members it kept, a plan's ranking of them, and the order a card's user
chose."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, get_args

type Direction = Literal["ascending", "descending"]


class Ranking(StrEnum):
    """Which members a cut lists, as a title, a note and a reply name them. A cut that
    follows neither a plan's ranking nor an order its request states lists the `LARGEST`.
    One that follows either lists the
    largest or the smallest of values of zero or more, and the highest or the lowest
    where a value is negative."""

    LARGEST = "largest"
    SMALLEST = "smallest"
    HIGHEST = "highest"
    LOWEST = "lowest"

    @property
    def direction(self) -> Direction:
        """The order by value the members are drawn in."""
        return "ascending" if self in {Ranking.SMALLEST, Ranking.LOWEST} else "descending"


@dataclass(frozen=True, kw_only=True)
class RankedMembers:
    """The `members` of the frame column `column` in the order a plan's ranking places
    them, first place first, and the `direction` it ranks values in."""

    column: str
    direction: Direction
    members: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class CardRecord:
    """What a card keeps of how it was drawn that its stored intent does not say: the
    direction of the order its user chose (`chosen_order`), None where DFO ordered it or
    nothing does."""

    chosen_order: Direction | None = None

    def as_json(self) -> dict[str, Any]:
        return {} if self.chosen_order is None else {"chosen_order": self.chosen_order}

    @classmethod
    def from_json(cls, stored: Any) -> CardRecord:
        """The `CardRecord` `as_json` wrote; an empty one for a card that keeps none."""
        chosen = stored.get("chosen_order") if isinstance(stored, Mapping) else None
        return cls(chosen_order=chosen if chosen in get_args(Direction.__value__) else None)


# The record of a card that keeps none.
NO_RECORD = CardRecord()
