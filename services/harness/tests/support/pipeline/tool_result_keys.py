from __future__ import annotations

from typing import Any

# A `ToolCallResult`'s field names, and the key an upstream payload would have if a tool returned
# its answer object.
ENVELOPE_KEYS = frozenset(
    {"structured_content", "structuredContent", "meta", "_meta", "is_error", "isError", "text"}
)


def flat_keys(value: Any) -> set[str]:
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
