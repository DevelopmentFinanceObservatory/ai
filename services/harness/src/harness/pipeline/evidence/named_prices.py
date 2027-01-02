"""The prices the user chose in their messages. A search and a plan are in the model's words, whose
prices are no choice.
"""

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
    said: PricesSaid
    at: tuple[int, int]
    now: bool

    def names(self, prices: object, base_year: object = None) -> bool:
        """Whether the words name the prices of a unit: current ones, or constant ones, at
        `base_year` where either gives a year.
        """
        if prices != "constant":
            return self.said.current
        if base_year is not None:
            return base_year in self.said.years
        return self.said.constant or bool(self.said.years)

    def later_than(self, decision: Mapping[str, Any]) -> bool:
        """Whether the words come after `decision`, the user's pick of a unit. One with no place
        among the user's words is of an earlier turn.
        """
        after = decision.get("after")
        return self.at >= tuple(after) if after else self.now

    def replace(self, decision: Mapping[str, Any]) -> bool:
        unit = decision.get("unit") or {}
        year = unit.get("base_year") if self.said.years else None
        return self.later_than(decision) and not self.names(unit.get("prices"), year)


def _lines(message: str) -> list[str]:
    return message.split(ADDED_LINE) if message else []


def words_so_far() -> tuple[int, int]:
    """How many earlier turns have words of the user's, and how many lines this turn's message has.
    A pick made now comes after every word before it.
    """
    return len(current_earlier_words.get()), len(_lines(current_user_message.get() or ""))


def _turns() -> list[str]:
    return [*current_earlier_words.get(), current_user_message.get() or ""]


def named_prices(turns: Sequence[str] | None = None) -> NamedPrices | None:
    """The prices chosen in the newest line of the user's that chooses any, `None` where none does.

    Words of an earlier turn that ask for current and constant prices both, as a comparison of the
    two does, leave no one choice for later figures.
    """
    turns = _turns() if turns is None else turns
    for turn, message in reversed(list(enumerate(turns))):
        now = turn == len(turns) - 1
        for line, words in reversed(list(enumerate(_lines(message)))):
            said = prices_chosen(words)
            if any(said) and (now or not (said.current and (said.constant or said.years))):
                return NamedPrices(said, at=(turn, line), now=now)
    return None


def prices_for_data(turns: Sequence[str] | None = None) -> NamedPrices | None:
    """The prices the user chose, or those of a series this turn's message names since, as "nominal
    GDP" does.

    The name of a series fixes the prices of its data alone, so a caller holds these to the prices
    the data was asked in, and takes `named_prices` for any other money.
    """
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
    return {int(year) for year in re.findall(r"\b(?:19|20)\d\d\b", str(words or ""))}
