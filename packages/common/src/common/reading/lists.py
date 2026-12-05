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
