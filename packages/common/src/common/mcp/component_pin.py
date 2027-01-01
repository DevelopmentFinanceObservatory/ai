"""The words naming one revision of a component in a reply a model reads."""

from __future__ import annotations


def component_pin(*, component_id: str, revision: int) -> str:
    """On a host that drops `structuredContent` and `_meta`, `pinFromText` in
    `presentation_mcp/views/view_hydration.js` reads the pair back from this text, so this is the
    one writer of the form.
    """
    return f"`{component_id}`, revision {revision}"
