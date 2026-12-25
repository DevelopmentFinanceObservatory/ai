"""The prices the user named in their own messages, which every reader of prices takes as their
choice. A search and a plan are in the model's words, whose prices are no choice."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, NamedTuple

from harness.pipeline.evidence.spoken import PricesSaid, prices_said
from harness.pipeline.surface.context import (
    ADDED_LINE,
    current_earlier_words,
    current_user_message,
)


class NamedPrices(NamedTuple):
    """The prices the user's latest words naming any `said`, their place `at` among the user's
    words (`words_so_far`), and whether this turn's message holds them (`now`)."""

    said: PricesSaid
    at: tuple[int, int]
    now: bool

    def names(self, prices: object, base_year: object = None) -> bool:
        """Whether the words name the prices of a unit: current ones, or constant ones, at
        `base_year` where either gives a year."""
        if prices != "constant":
            return self.said.current
        if base_year is not None:
            return base_year in self.said.years
        return self.said.constant or bool(self.said.years)

    def later_than(self, decision: Mapping[str, Any]) -> bool:
        """Whether the words come after `decision`, the user's pick of a unit
        (`harness.cards.units.price_decisions.decided`). One with no place among the user's
        words is of an earlier turn."""
        after = decision.get("after")
        return self.at >= tuple(after) if after else self.now

    def replace(self, decision: Mapping[str, Any]) -> bool:
        """Whether the words come after `decision` and name other prices than it."""
        unit = decision.get("unit") or {}
        year = unit.get("base_year") if self.said.years else None
        return self.later_than(decision) and not self.names(unit.get("prices"), year)


def _lines(message: str) -> list[str]:
    """The question of a turn and each line the user added to it, in order
    (`harness.turn.conversation.state.ConversationState.add_to_turn`)."""
    return message.split(ADDED_LINE) if message else []


def words_so_far() -> tuple[int, int]:
    """The place of the user's next words: how many earlier turns hold words of theirs, and how
    many lines this turn's message has. A pick made now comes after every word before it."""
    return len(current_earlier_words.get()), len(_lines(current_user_message.get() or ""))


def named_prices() -> NamedPrices | None:
    """The prices the user named last, in the newest line of theirs that names any, whichever
    turn it is of; `None` where none does."""
    turns = [*current_earlier_words.get(), current_user_message.get() or ""]
    for turn, message in reversed(list(enumerate(turns))):
        for line, words in reversed(list(enumerate(_lines(message)))):
            if any(said := prices_said(words)):
                return NamedPrices(said, at=(turn, line), now=turn == len(turns) - 1)
    return None


def years_in(words: object) -> set[int]:
    """The years `words`, the unit a search asks for, give."""
    return {int(year) for year in re.findall(r"\b(?:19|20)\d\d\b", str(words or ""))}
