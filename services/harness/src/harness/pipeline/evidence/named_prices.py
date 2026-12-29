"""The prices the user chose in their own messages (`named_prices`), which every reader of prices
takes as their choice, and those their words give one dataset (`prices_for_data`). A search and a
plan are in the model's words, whose prices are no choice."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from harness.pipeline.evidence.chosen_prices import prices_chosen, series_prices
from harness.pipeline.evidence.spoken import PricesSaid
from harness.pipeline.surface.context import (
    ADDED_LINE,
    current_earlier_words,
    current_user_message,
)


class NamedPrices(NamedTuple):
    """The prices the user's latest words choosing any `said`, their place `at` among the user's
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


def _turns() -> list[str]:
    """The user's words of each earlier turn that holds any, oldest first, then this turn's."""
    return [*current_earlier_words.get(), current_user_message.get() or ""]


def named_prices(turns: Sequence[str] | None = None) -> NamedPrices | None:
    """The prices the user chose last, in the newest line of theirs that chooses any
    (`harness.pipeline.evidence.chosen_prices.prices_chosen`), whichever turn it is of; `None`
    where none does. Words of an earlier turn that ask for current and constant prices both, as a
    comparison of the two does, leave no one choice for later figures. `turns` are the user's words
    of each turn, the one read last, and those of the turn being answered where not given."""
    turns = _turns() if turns is None else turns
    for turn, message in reversed(list(enumerate(turns))):
        now = turn == len(turns) - 1
        for line, words in reversed(list(enumerate(_lines(message)))):
            said = prices_chosen(words)
            if any(said) and (now or not (said.current and (said.constant or said.years))):
                return NamedPrices(said, at=(turn, line), now=now)
    return None


def prices_for_data(turns: Sequence[str] | None = None) -> NamedPrices | None:
    """The prices the user's words give a dataset searched or read this turn: those they chose
    (`named_prices`) and those of a series this turn's message names since, as "nominal GDP" does.
    The name of a series fixes the prices of its own data, so a caller holds these to the prices
    the data was asked in, and takes `named_prices` for any other money. `turns` is as
    `named_prices` takes it."""
    turns = _turns() if turns is None else turns
    chosen = named_prices(turns)
    turn = len(turns) - 1
    lines = _lines(turns[-1])
    since = chosen.at[1] if chosen is not None and chosen.now else 0
    named = [
        (line, said)
        for line, words in enumerate(lines)
        if line >= since and any(said := series_prices(words))
    ]
    if not named:
        return chosen
    of_series = [said for _, said in named]
    if chosen is not None and chosen.now:
        of_series.append(chosen.said)
    said = PricesSaid(
        current=any(each.current for each in of_series),
        constant=any(each.constant for each in of_series),
        years=frozenset(year for each in of_series for year in each.years),
    )
    return NamedPrices(said, at=(turn, named[-1][0]), now=True)


def years_in(words: object) -> set[int]:
    """The years `words`, the unit a search asks for, give."""
    return {int(year) for year in re.findall(r"\b(?:19|20)\d\d\b", str(words or ""))}
