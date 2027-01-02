"""How the combined MCP server lists and calls a tool whose public form differs from its child's.

Text about a hidden argument belongs in that argument's description, so hiding it takes the text
with it. The public parent cuts each description to its first sentence and lists a public text
whole, so a public text states the rule the cut would drop.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

_PUBLIC_SURFACE: ContextVar[bool] = ContextVar("public_surface", default=False)


@contextmanager
def on_public_surface() -> Generator[None]:
    token = _PUBLIC_SURFACE.set(True)
    try:
        yield
    finally:
        _PUBLIC_SURFACE.reset(token)


def is_public_surface() -> bool:
    """For a child that serves one resource to both surfaces, which list tools under different
    names.
    """
    return _PUBLIC_SURFACE.get()


@dataclass(frozen=True, kw_only=True)
class PublicShape:
    """`forced` is written over the caller's arguments on every call."""

    summary: str | None = None
    paragraphs: tuple[str, ...] = ()
    hidden: frozenset[str] = frozenset()
    forced: Mapping[str, Any] = field(default_factory=dict)
    # By dotted path from the schema's root. A path steps into an array's `items` by itself, so
    # "parts.entities.members" names `members` in each entity of each part.
    fields: Mapping[str, str] = field(default_factory=dict)

    def parameters(self, schema: Any) -> Any:
        """Raises `ValueError` for a path in `fields` that `schema` lists nowhere, so a renamed
        argument fails when the tool is first listed.
        """
        listed = _without_properties(schema, self.hidden)
        for path, text in self.fields.items():
            _described(listed, path)["description"] = text
        return listed


def _described(schema: Any, path: str) -> dict[str, Any]:
    node = schema
    for name in path.split("."):
        while isinstance(node, dict) and isinstance(node.get("items"), dict):
            node = node["items"]
        properties = node.get("properties") if isinstance(node, dict) else None
        if not isinstance(properties, dict) or not isinstance(properties.get(name), dict):
            raise ValueError(f"the schema lists no property {path!r}")
        node = properties[name]
    return node


def _without_properties(node: Any, hidden: frozenset[str]) -> Any:
    if isinstance(node, list):
        return [_without_properties(item, hidden) for item in node]
    if not isinstance(node, dict):
        return node
    kept: dict[str, Any] = {}
    for key, value in node.items():
        if key == "properties" and isinstance(value, dict):
            kept[key] = {
                name: _without_properties(prop, hidden)
                for name, prop in value.items()
                if name not in hidden
            }
        elif key == "required" and isinstance(value, list):
            kept[key] = [name for name in value if name not in hidden]
        else:
            kept[key] = _without_properties(value, hidden)
    return kept
