"""The MCP annotations the read-only tools declare, defined once.

Every tool that reads DFO's own, bounded catalogue shares this value.
These tools store content they derive, each keyed by a hash of that content:

- `search` writes the definitions it resolves to into the definition store
  (`data_mcp.definitions.writes`).
- `get_data` asks dfo-apis for a dataset's latest version, which dfo-apis builds as a
  job that keeps running after the caller's call has ended
  (`data_mcp.get_data.version_path`). It stores the frame in the frame store.
- The analysis tools store the mint record of each Spec root they read
  (`analysis_mcp.runner.tree.record_spec_reads`), and `resolve_anchor` stores
  the anchor record it resolves.

`download_data` writes nothing: it returns the link to a file a dfo-apis dataset
version already holds, and it never asks dfo-apis to build or pin one.

The public `run_steps` and `chart` (`harness.public_mcp`) state the same hints.
`run_steps` stores the frames its steps derive. `chart` renders a chart keyed by
the content of the call: the same call returns the same chart, held under one id.

The label stays read-only because none of these changes or removes anything a
caller already holds, and none makes anything readable to a caller who does not
already hold the id.
`destructive_hint` is stated as false on a read-only tool so a directory that
requires all three hints finds each as an explicit boolean. `idempotent_hint`
is left unset, because it means something only on a tool that writes.
"""

from __future__ import annotations

from mcp.types import ToolAnnotations

READ_ONLY_CATALOGUE = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    open_world_hint=False,
)
