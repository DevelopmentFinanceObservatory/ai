"""The MCP annotations of DFO's catalogue tools.

`READ_ONLY_CATALOGUE` covers `get_data` too: what it has built and stored is a copy of published
data, keyed by its content, that no caller owns. `STORES_NEW_PUBLIC_COPIES` is for a tool that
stores a component, which has a public address. dfo-apis answers a repeated create with the same
component for 24 hours only, so such a tool is not idempotent.

`destructive_hint` is stated as false on every tool, since a directory can require all three hints
as explicit booleans. `idempotent_hint` means something only on a tool that writes.
"""

from __future__ import annotations

from mcp.types import ToolAnnotations

READ_ONLY_CATALOGUE = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    open_world_hint=False,
)

STORES_NEW_PUBLIC_COPIES = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)
