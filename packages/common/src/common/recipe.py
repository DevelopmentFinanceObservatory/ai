"""A derived frame's recipe as dfo-apis' analysis runner stores it, and the replay
key apis indexes a replay by.

A recipe is the JSON object apis serves for a derived frame
(`GET /api/datasets/frames/{spec_id}/{content_version}/recipe`): its `tree` of
op-specs down to its roots' mint records, its `normal_form_hash` and its
`replay_key`. Its `schema_version` says whether dfo-apis' recipe migration has made
it canonical (`recipe_migration`): `RECIPE_SCHEMA_VERSION`, 2, is the canonical form,
which only apis' recipe write path and its migration sweep produce, and the only
form this build replays. `RECIPE_UNMIGRATED_SCHEMA_VERSION`, 1, or no version at
all, is a stored row the migration has not made canonical. Such a row holding the
top-level member `frozen` is one whose owner accepted that the migration cannot
settle it: its card keeps the frame it has. Any other version 1 row waits on the
migration. Any other version is invalid.

`replay_key` is `rpk_` and 32 hex digits of the SHA-256 of the RFC 8785 form of
`{"identity_version": "rpk1", "normal_form_hash", "roots", "execution_identities"}`.
`roots` holds each root's identity (`root_identity`) in `roots` order: its apis
pair, and the enrichment stamp its frame was named under when it has one. A root
with no stamp is identified by its pair alone. `execution_identities` holds every
distinct `ExecutionIdentity.canonical_string()` in the tree, sorted. A live refresh
computes the key before it replays: the hash from the stored recipe, the roots'
current identities, and the identity of the runner's engine
(`harness.live_refresh`). apis computes the same key for the replays its runner
stores (`dfo_analysis_engine.recipe.replay_key`, which this module re-exports with
`root_identity`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from dfo_analysis_engine.recipe import replay_key, root_identity

__all__ = [
    "RECIPE_SCHEMA_VERSION",
    "RECIPE_UNMIGRATED_SCHEMA_VERSION",
    "read_roots",
    "recipe_migration",
    "replay_key",
    "root_identity",
]

RECIPE_SCHEMA_VERSION = 2
RECIPE_UNMIGRATED_SCHEMA_VERSION = 1


def recipe_migration(
    recipe: Mapping[str, Any],
) -> Literal["migrated", "frozen", "unmigrated", "invalid"]:
    """Where `recipe` stands with dfo-apis' recipe migration, by its `schema_version`
    and its `frozen` member: `migrated` at `RECIPE_SCHEMA_VERSION`; at
    `RECIPE_UNMIGRATED_SCHEMA_VERSION` or with no version, `frozen` when the body
    holds `frozen`, the mark dfo-apis' `normalise-recipes --accept` writes on a row
    the migration cannot settle, and `unmigrated` otherwise; and `invalid` for any
    other version."""
    version = recipe.get("schema_version", RECIPE_UNMIGRATED_SCHEMA_VERSION)
    if type(version) is not int:
        return "invalid"
    if version == RECIPE_SCHEMA_VERSION:
        return "migrated"
    if version != RECIPE_UNMIGRATED_SCHEMA_VERSION:
        return "invalid"
    return "frozen" if "frozen" in recipe else "unmigrated"


def read_roots(tree: Mapping[str, Any]) -> set[int]:
    """The index of every root node `tree` reads through its inputs, rolling or not.
    A root a stored `anchor_roots` names and no input reaches is not among them."""
    if "root" in tree:
        return {tree["root"]}
    return {index for node in tree["inputs"].values() for index in read_roots(node)}
