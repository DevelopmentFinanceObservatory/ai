"""A derived frame's recipe as dfo-apis stores it, and where it stands in apis' recipe migration.

Only version 2 recipes, which apis' recipe write path and its migration sweep produce, are replayed.
A version 1 row with the member `frozen` is one whose owner accepted that the migration cannot
settle it, so its card keeps the frame it has. Any other waits on the migration.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

__all__ = [
    "RECIPE_SCHEMA_VERSION",
    "RECIPE_UNMIGRATED_SCHEMA_VERSION",
    "read_roots",
    "recipe_migration",
]

RECIPE_SCHEMA_VERSION = 2
RECIPE_UNMIGRATED_SCHEMA_VERSION = 1


def recipe_migration(
    recipe: Mapping[str, Any],
) -> Literal["migrated", "frozen", "unmigrated", "invalid"]:
    """A recipe with no version counts as version 1. Any version but 1 and 2 is `invalid`."""
    version = recipe.get("schema_version", RECIPE_UNMIGRATED_SCHEMA_VERSION)
    if type(version) is not int:
        return "invalid"
    if version == RECIPE_SCHEMA_VERSION:
        return "migrated"
    if version != RECIPE_UNMIGRATED_SCHEMA_VERSION:
        return "invalid"
    return "frozen" if "frozen" in recipe else "unmigrated"


def read_roots(tree: Mapping[str, Any]) -> set[int]:
    """A root that a stored `anchor_roots` names and no input reaches is not among them."""
    if "root" in tree:
        return {tree["root"]}
    return {index for node in tree["inputs"].values() for index in read_roots(node)}
