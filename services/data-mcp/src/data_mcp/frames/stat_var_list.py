"""The StatVar list a `get_data` result carries, bounded.

A manifest's `trace.resolved_stat_vars` holds one entry for every StatVar in
the definition's family, about 220 bytes each, so a large family would grow
the result past what one server-sent event can carry
(`data_mcp.refusals.result_bound`). `without_long_stat_var_list` drops a list longer
than `MAX_LISTED_STAT_VARS` from the result and records how many entries it
held under `STAT_VARS_OMITTED_KEY`, beside the manifest. No model
ever reads the list.

A composite frame's `trace.components` lists each component's members too
(`common.apis.composite.ManifestComponent.stat_vars`), so the same bound applies to
the members of every component together: past it, each component's list is
emptied, and their count goes under `COMPONENT_STAT_VARS_OMITTED_KEY`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.apis.composite import COMPONENTS_KEY

# The most `trace.resolved_stat_vars` entries a `get_data` result carries:
# about 46 KB of JSON.
MAX_LISTED_STAT_VARS = 200

# The key beside the manifest that counts the `trace.resolved_stat_vars`
# entries the result left out.
STAT_VARS_OMITTED_KEY = "resolved_stat_vars_omitted"

# The key beside the manifest that counts the members `trace.components` left out.
COMPONENT_STAT_VARS_OMITTED_KEY = "component_stat_vars_omitted"


def without_long_stat_var_list(result: Mapping[str, Any]) -> dict[str, Any]:
    """`result` with a `trace.resolved_stat_vars` longer than `MAX_LISTED_STAT_VARS`
    removed and its length under `STAT_VARS_OMITTED_KEY`, and the members of
    `trace.components`, when they number more than `MAX_LISTED_STAT_VARS` together,
    emptied and counted under `COMPONENT_STAT_VARS_OMITTED_KEY`; otherwise `result` as is."""
    trace = result.get("trace")
    if not isinstance(trace, Mapping):
        return dict(result)
    bounded = dict(result)
    kept = dict(trace)
    listed = trace.get("resolved_stat_vars")
    if isinstance(listed, list) and len(listed) > MAX_LISTED_STAT_VARS:
        del kept["resolved_stat_vars"]
        bounded[STAT_VARS_OMITTED_KEY] = len(listed)
    components = _components(trace)
    members = sum(len(component.get("stat_vars") or ()) for component in components)
    if members > MAX_LISTED_STAT_VARS:
        kept[COMPONENTS_KEY] = [{**component, "stat_vars": []} for component in components]
        bounded[COMPONENT_STAT_VARS_OMITTED_KEY] = members
    bounded["trace"] = kept
    return bounded


def _components(trace: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """`trace`'s components as apis wrote them, every field kept, since the bound
    rewrites them and hands the trace on whole; `common.apis.composite.manifest_components`
    would drop the fields it does not read."""
    listed = trace.get(COMPONENTS_KEY)
    if not isinstance(listed, list):
        return []
    return [component for component in listed if isinstance(component, Mapping)]
