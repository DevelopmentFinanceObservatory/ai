"""How the combined MCP server lists and calls a tool whose public form differs from
the form its child server declares.

A child server module exports `PUBLIC_SHAPES`, mapping a tool name to its
`PublicShape`, and `harness.public_mcp.server.middleware.public_tool` applies each the same way:
`summary` takes the place of the child's description, `paragraphs` are appended to it,
every property named in `hidden` is left out of `properties` and `required`, each
property `fields` names is described by its public text, and `forced` is written over
the caller's arguments on every call. Text about a hidden argument belongs in that
argument's own description, so hiding it takes the text with it.

The public parent lists each description cut to its first sentence; a public text is
written whole for the listing, so it states the rule the cut would drop.

`on_public_surface` marks work a public parent does for a request, so a child serving
the same resource to Studio can tell the two apart (`is_public_surface`):
presentation-mcp's view page names the tool its view calls, which the two surfaces list
under different names.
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
    """Run the block as a request a public parent serves (`is_public_surface`)."""
    token = _PUBLIC_SURFACE.set(True)
    try:
        yield
    finally:
        _PUBLIC_SURFACE.reset(token)


def is_public_surface() -> bool:
    """Whether the request running now came through a public parent."""
    return _PUBLIC_SURFACE.get()


@dataclass(frozen=True, kw_only=True)
class PublicShape:
    """One tool's public form, as `harness.public_mcp.server.parent` lists and calls it."""

    summary: str | None = None
    paragraphs: tuple[str, ...] = ()
    hidden: frozenset[str] = frozenset()
    forced: Mapping[str, Any] = field(default_factory=dict)
    # The public description of a property, by its dotted path from the schema's root,
    # such as "scope.facets". A path steps into an array's `items` by itself, so
    # "parts.entities.members" names `members` in each entity of each part.
    fields: Mapping[str, str] = field(default_factory=dict)

    def parameters(self, schema: Any) -> Any:
        """The input schema `schema` as the public form lists it: every property named
        in `hidden` left out, wherever a `properties` holds one, and from `required`
        beside it, then each property `fields` names described by its text.

        Raises:
            ValueError: a path in `fields` names a property `schema` lists nowhere, so
                a renamed argument fails when the tool is first listed.
        """
        listed = _without_properties(schema, self.hidden)
        for path, text in self.fields.items():
            _described(listed, path)["description"] = text
        return listed


def _described(schema: Any, path: str) -> dict[str, Any]:
    """The property `path` names in `schema`, stepping into `items` wherever a node
    is an array."""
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
