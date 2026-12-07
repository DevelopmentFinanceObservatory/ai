"""The digest a removed writer keyed its request runs by.

The direct-recipe route ran one reviewed recipe without a plan approval. It
stored each run's submission with `revision` set to its workflow's digest,
named the same digest as its authorisation's `graph_digest`, and stored the
recipe's plan in `run_plans` under it. `legacy_graph_digest` recomputes that
digest from a stored workflow, as the writer's `graph_digest` computed it: the
SHA-256 of the canonical JSON of the workflow's revision content, each field
hashed only once set left out while it holds its default.

The workflow is read against the shapes `harness.db.legacy_steps` freezes.
"""

from __future__ import annotations

from common.canonical import canonical_digest
from pydantic import JsonValue

# The frozen walk of `harness.db.legacy_steps`, shared so a request run's
# digest reads a stored workflow as a plan's revision reads it.
from harness.db.legacy_steps import walked


def legacy_graph_digest(workflow: JsonValue) -> str:
    """The digest the direct-recipe route keyed a run of `workflow`, a stored
    workflow, by (`Submission.revision`, `RequestAuthorisation.graph_digest` and
    its `run_plans` row).

    Raises:
        UnreadablePlanError: If `workflow` holds a value canonical JSON cannot
            encode or nests too deeply.
    """
    return canonical_digest(
        walked(workflow, "Workflow", "workflow", 0, drop_unset=True, canonical=True)
    )
