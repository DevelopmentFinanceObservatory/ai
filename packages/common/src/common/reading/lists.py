from __future__ import annotations

from collections.abc import Sequence
from typing import Literal


def joined(
    items: Sequence[str], *, conjunction: Literal["and", "or"] = "and", oxford: bool = True
) -> str:
    words = list(items)
    if len(words) <= 2:
        return f" {conjunction} ".join(words)
    comma = "," if oxford else ""
    return f"{', '.join(words[:-1])}{comma} {conjunction} {words[-1]}"


def listed_first(items: Sequence[str], *, shown: int = 5) -> str:
    """So that a refusal naming a long population stays short enough to be read whole."""
    held = list(items)
    left = len(held) - shown
    return f"{held[:shown]!r} and {left} more" if left > 0 else f"{held!r}"


def listed(items: Sequence[str], *, conjunction: Literal["and", "or"] = "and") -> str:
    """As `joined`, but separated by semicolons when an item contains a comma."""
    if not any("," in item for item in items) or len(items) < 2:
        return joined(items, conjunction=conjunction)
    return f"{'; '.join(items[:-1])}; {conjunction} {items[-1]}"
