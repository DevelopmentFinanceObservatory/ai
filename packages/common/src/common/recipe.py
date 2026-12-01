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
stores (`dfo_analysis_engine.recipe.replay_key`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import rfc8785

__all__ = [
    "RECIPE_SCHEMA_VERSION",
    "RECIPE_UNMIGRATED_SCHEMA_VERSION",
    "recipe_migration",
    "replay_key",
    "root_identity",
]

RECIPE_SCHEMA_VERSION = 2
RECIPE_UNMIGRATED_SCHEMA_VERSION = 1

REPLAY_KEY_IDENTITY_VERSION = "rpk1"
REPLAY_KEY_PREFIX = "rpk_"

_DIGEST_HEX_LENGTH = 32


def _digest(preimage: Mapping[str, Any], *, prefix: str) -> str:
    return f"{prefix}{hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:_DIGEST_HEX_LENGTH]}"


def root_identity(dataset: Mapping[str, str], *, enrichment_stamp: str | None) -> dict[str, str]:
    """A root's identity: the apis `{spec_id, content_version}` its frame was
    minted from, and the enrichment stamp the frame was named under
    (`MintRecord.enrichment_stamp`) when it has one. apis keeps a version's
    `content_version` across a change of party kinds, so the stamp tells apart the
    frames of one version read before and after such a change. A frame's name also
    holds the digest of the file it was read from (`common.materialisation.frame_ref_for`),
    which this identity does not, so two files apis rendered for one version under one
    stamp share an identity. Without a stamp the identity is the pair alone."""
    identity = {"spec_id": dataset["spec_id"], "content_version": dataset["content_version"]}
    if enrichment_stamp is not None:
        identity["enrichment_stamp"] = enrichment_stamp
    return identity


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


def replay_key(
    *,
    normal_form_hash: str,
    root_datasets: Sequence[Mapping[str, str]],
    execution_identities: Iterable[str],
) -> str:
    """`rpk_` and 32 hex digits naming one replay of a recipe.

    Args:
        normal_form_hash: The recipe's `normal_form_hash`.
        root_datasets: Each root's identity (`root_identity`), in the recipe's
            `roots` order. A bare `{spec_id, content_version}` is a root with no stamp.
        execution_identities: The `ExecutionIdentity.canonical_string()` of every
            frame in the tree. Order and repeats do not matter.
    """
    return _digest(
        {
            "identity_version": REPLAY_KEY_IDENTITY_VERSION,
            "normal_form_hash": normal_form_hash,
            "roots": [
                root_identity(root, enrichment_stamp=root.get("enrichment_stamp"))
                for root in root_datasets
            ],
            "execution_identities": sorted(set(execution_identities)),
        },
        prefix=REPLAY_KEY_PREFIX,
    )
