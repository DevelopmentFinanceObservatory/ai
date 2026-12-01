"""How the combined MCP server lists and calls a tool whose public form differs
from its per-server mount's.

A child server module exports `PUBLIC_SHAPES`, mapping a tool's name to its
`PublicShape`, and `harness.combined_mcp` applies every shape the same way:

- `paragraphs` are appended to the mount's description, so the public text is
  the mount's text plus what holds only for public calls;
- every property named in `hidden` is left out, wherever the schema's
  `properties` hold one, and from `required` beside it;
- `forced` is written over the caller's arguments on every call.

A text about a hidden argument belongs in that argument's own description, so
hiding the argument takes the text with it.

The process that serves the combined list records each listed tool's input schema
(`set_public_schemas`), and a `Next:` line checks its calls against them
(`common.next_moves.within_schemas`). A process that serves no combined list, such as a
standalone data-mcp or analysis-mcp, records none (`public_schemas` is `None`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, kw_only=True)
class PublicShape:
    """One tool's public form, as `harness.combined_mcp` lists and calls it."""

    paragraphs: tuple[str, ...] = ()
    hidden: frozenset[str] = frozenset()
    forced: Mapping[str, Any] = field(default_factory=dict)

    def parameters(self, schema: Any) -> Any:
        """The input schema `schema` as the public form lists it: every property named
        in `hidden` left out, wherever a `properties` holds one, and from `required`
        beside it."""
        return _without_properties(schema, self.hidden)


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


# Each tool's input schema as the combined server lists it, by tool name; `None` until
# a process serving that list records it.
_public_schemas: Mapping[str, Mapping[str, Any]] | None = None


def set_public_schemas(schemas: Mapping[str, Mapping[str, Any]] | None) -> None:
    """Record `schemas`, each listed tool's input schema by tool name, as the combined
    server lists them; `None` clears the record."""
    global _public_schemas  # noqa: PLW0603 -- one record per process, set at startup
    _public_schemas = schemas


def public_schemas() -> Mapping[str, Mapping[str, Any]] | None:
    """The input schemas `set_public_schemas` last recorded, or `None` when this process
    lists no combined server."""
    return _public_schemas
