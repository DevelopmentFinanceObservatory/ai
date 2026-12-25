"""The prices the user named in their own messages, which every reader of prices takes as their
choice. A search and a plan are in the model's words, whose prices are no choice."""

from __future__ import annotations

import re
from typing import NamedTuple

from harness.pipeline.evidence.spoken import PricesSaid, prices_said
from harness.pipeline.surface.context import current_earlier_words, current_user_message


class NamedPrices(NamedTuple):
    """The prices the latest message naming any `said`, and whether that is the message of
    this turn (`now`) or of an earlier one."""

    said: PricesSaid
    now: bool

    def names(self, prices: object, base_year: object = None) -> bool:
        """Whether the message names the prices of a unit: current ones, or constant ones, at
        `base_year` where either gives a year."""
        if prices != "constant":
            return self.said.current
        if base_year is not None:
            return base_year in self.said.years
        return self.said.constant or bool(self.said.years)


def named_prices() -> NamedPrices | None:
    """The prices the user named last: those of the turn's message, else of the latest earlier
    one that names any; `None` where none does."""
    words = [current_user_message.get() or "", *reversed(current_earlier_words.get())]
    for at, message in enumerate(words):
        said = prices_said(message)
        if any(said):
            return NamedPrices(said, now=at == 0)
    return None


def years_in(words: object) -> set[int]:
    """The years `words`, the unit a search asks for, give."""
    return {int(year) for year in re.findall(r"\b(?:19|20)\d\d\b", str(words or ""))}
