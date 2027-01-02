"""A public refusal's message must state each value its `fix` has, since `/mcp` shows a model the
message alone.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from common.reading.figures import printed, unit_reading
from dfo_analysis_engine.vocabulary.unit_refs import RELATIVE_CHANGE_UNIT

_FRACTION = unit_reading(RELATIVE_CHANGE_UNIT)

# The `fix` keys that name the public tool and its arguments, which the tool's listing states.
LISTED_KEYS = frozenset({"tool", "op", "accepted"})


def leaves(value: Any) -> list[str | int | float]:
    if isinstance(value, Mapping):
        return [leaf for one in value.values() for leaf in leaves(one)]
    if isinstance(value, list | tuple):
        return [leaf for one in value for leaf in leaves(one)]
    if isinstance(value, bool) or value is None:
        return []
    return [value]


def stated(leaf: str | int | float, message: str) -> bool:
    """Whether `message` states `leaf`: a whole number as a word, a fraction as a word or as its per
    cent.
    """
    if isinstance(leaf, str):
        return leaf in message
    words = {str(leaf), f"{leaf:,}"} | (
        {printed(leaf, unit=_FRACTION).text} if isinstance(leaf, float) else set()
    )
    return any(re.search(rf"(?<![\w.]){re.escape(word)}(?![\w]|\.\d)", message) for word in words)


def unstated(message: str, fix: Mapping[str, Any]) -> list[tuple[str, Any]]:
    return [
        (key, leaf)
        for key, value in fix.items()
        if key not in LISTED_KEYS
        for leaf in leaves(value)
        if not stated(leaf, message)
    ]
