"""How the combined MCP server lists and calls a tool whose public form differs
from the form its child server declares.

A child server module exports `PUBLIC_SHAPES`, mapping a tool's name to its
`PublicShape`, and `harness.public_parent.public_tool` applies every shape the same way:

- `paragraphs` are appended to the child's description, so the public text is
  the child's text plus what holds only for public calls;
- every property named in `hidden` is left out, wherever the schema's
  `properties` hold one, and from `required` beside it;
- `forced` is written over the caller's arguments on every call.

A text about a hidden argument belongs in that argument's own description, so
hiding the argument takes the text with it.

`on_public_surface` marks the work a public parent does for a request, such as a
resource read, so a child serving the same resource to Studio can tell the two
apart (`is_public_surface`): presentation-mcp's view page names the tool its view
calls, which the two surfaces list under different names.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

# Whether the request running now came through a public parent.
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
    """One tool's public form, as `harness.public_parent` lists and calls it."""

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
