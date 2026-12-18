"""The MCP annotations DFO's catalogue tools declare, defined once.

`READ_ONLY_CATALOGUE` labels a tool that reads DFO's own, bounded catalogue and
leaves nothing a caller can see behind it. `search` writes the definitions it
resolves to into the definition store (`data_mcp.definitions.writes`), and the
analysis tools store the mint record of each Spec root they read
(`analysis_mcp.runner.tree.record_spec_reads`); each record is keyed by a hash of
its content and serves only as a cache. `download_data` writes nothing: it returns
the link to a file a dfo-apis dataset version already holds, and it never asks
dfo-apis to build or pin one.

`STORES_PUBLIC_COPIES` labels a tool that stores a copy of public data and can
spend the caller's daily allowance:

- `get_data` asks dfo-apis for a dataset's latest version, which dfo-apis builds as a
  job that keeps running after the caller's call has ended
  (`data_mcp.get_data.version_path`), and stores the frame in the frame store.
- The public `chart` (`harness.public_mcp.tools.chart`) stores a component on its
  first call, and spends a card unit.
- The public `run_steps` (`harness.public_mcp.tools.steps`) stores the frames its
  steps derive, and a chart step stores a component as `chart` does.

Each store is keyed by the content of the call, so the same call returns the same
id and adds nothing new: the tool is idempotent. None changes or removes anything a
caller already holds, so none is destructive.

`STORES_NEW_PUBLIC_COPIES` labels `chart` and `run_steps` where dfo-apis stores their
components through `/v2/components` (`V2_COMPONENTS_ENABLED`). It answers the same create
with the component it stored for 24 hours, and stores another after that, so the tool is
not idempotent.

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

STORES_PUBLIC_COPIES = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

STORES_NEW_PUBLIC_COPIES = STORES_PUBLIC_COPIES.model_copy(update={"idempotent_hint": False})
