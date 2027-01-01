"""The MCP annotations DFO's catalogue tools declare, defined once.

`READ_ONLY_CATALOGUE` labels a tool that reads DFO's own, bounded catalogue and
leaves nothing a caller can see behind it. `download_data` writes nothing: it returns
the link to a file a dfo-apis dataset version already holds, and it never asks
dfo-apis to build or pin one. `get_data` has dfo-apis build a dataset's latest version
where none is current, which can spend the caller's daily allowance, and stores its frame:
both are copies of published data, keyed by their content, that no caller owns and any later
call may reuse.

`STORES_NEW_PUBLIC_COPIES` labels a tool that stores a component, which has a public address
and which whoever made the call shares:

- The public `chart` (`harness.public_mcp.tools.chart`) stores one on its first call,
  and spends a card unit.
- The public `run_steps` (`harness.public_mcp.tools.steps`) stores one for each chart
  step, as `chart` does. Annotations are of a tool, whatever steps a call has.

dfo-apis stores a component through `/v2/components`. It answers the same create with the
component it stored for 24 hours, and stores another after that, so the tool is not
idempotent. Neither changes or removes anything a caller already holds, so neither is
destructive.

`destructive_hint` is stated as false on every tool so a directory that requires
all three hints finds each as an explicit boolean. On a read-only tool
`idempotent_hint` is left unset, because it means something only on a tool that
writes.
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
