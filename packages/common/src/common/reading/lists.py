"""English lists for reader-facing sentences."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal


def joined(
    items: Sequence[str], *, conjunction: Literal["and", "or"] = "and", oxford: bool = True
) -> str:
    """`items` as an English list: "", "a", "a and b", then "a, b, and c", or
    "a, b and c" when `oxford` is false. The items keep their order and repeats."""
    words = list(items)
    if len(words) <= 2:
        return f" {conjunction} ".join(words)
    comma = "," if oxford else ""
    return f"{', '.join(words[:-1])}{comma} {conjunction} {words[-1]}"


def listed_first(items: Sequence[str], *, shown: int = 5) -> str:
    """`items` as a quoted list of the first `shown`, with how many more there are: a
    refusal naming a long population stays short enough to be read whole."""
    held = list(items)
    left = len(held) - shown
    return f"{held[:shown]!r} and {left} more" if left > 0 else f"{held!r}"


def listed(items: Sequence[str], *, conjunction: Literal["and", "or"] = "and") -> str:
    """`items` as an English list (`joined`), in their order, or, when one of them holds
    a comma, separated by semicolons: "Gavi, the Vaccine Alliance; International
    Development Association; or Germany"."""
    if not any("," in item for item in items) or len(items) < 2:
        return joined(items, conjunction=conjunction)
    return f"{'; '.join(items[:-1])}; {conjunction} {items[-1]}"
