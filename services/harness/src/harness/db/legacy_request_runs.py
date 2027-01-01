"""Recomputes the digest a removed writer keyed its request runs by.

The direct-recipe route ran one reviewed recipe without a plan approval and stored its workflow's
digest as `revision`, as `graph_digest` and as the key of its `run_plans` row.
"""

from __future__ import annotations

from common.canonical import canonical_digest
from pydantic import JsonValue

# Shared, so a request run's digest reads a stored workflow as a plan's revision reads it.
from harness.db.legacy_steps import walked


def legacy_graph_digest(workflow: JsonValue) -> str:
    """The SHA-256 of the canonical JSON of `workflow`, each field hashed only once set left out at
    its default, as the writer computed it.

    Raises `UnreadablePlanError` when `workflow` has a value canonical JSON cannot encode or nests
    too deeply.
    """
    return canonical_digest(
        walked(workflow, "Workflow", "workflow", 0, drop_unset=True, canonical=True)
    )
