"""Key sets and a key walk for checking what a model-facing tool result holds."""

from __future__ import annotations

from typing import Any

# A `ToolCallResult`'s own field names, and the key an upstream payload would
# arrive under if a tool returned its answer object rather than a typed shape.
ENVELOPE_KEYS = frozenset(
    {"structured_content", "structuredContent", "meta", "_meta", "is_error", "isError", "text"}
)


def flat_keys(value: Any) -> set[str]:
    """Every mapping key reachable in `value`, at any depth."""
    keys: set[str] = set()
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            keys.update(str(key) for key in current)
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return keys
