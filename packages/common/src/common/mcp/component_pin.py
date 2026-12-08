"""The words naming one revision of a component in a reply a model reads."""

from __future__ import annotations


def component_pin(*, component_id: str, revision: int) -> str:
    """`component_id` at `revision` as a chart's lead names it: `` `cmp_1`, revision 3 ``.

    A view on a host that drops both `structuredContent` and `_meta` from a result
    reads the pair back from this text (`presentation_mcp/views/view_hydration.js`,
    `pinFromText`), so this function is the one writer of the form.
    """
    return f"`{component_id}`, revision {revision}"
