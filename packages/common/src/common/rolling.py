"""`read_roots`: the root indices a recipe tree reads through its inputs.

Rolling populations, anchor keys and their errors are `dfo_analysis_engine.rolling`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["read_roots"]


def read_roots(tree: Mapping[str, Any]) -> set[int]:
    """The index of every root node `tree` reads through its inputs, rolling or not.
    A root a stored `anchor_roots` names and no input reaches is not among them."""
    if "root" in tree:
        return {tree["root"]}
    return {index for node in tree["inputs"].values() for index in read_roots(node)}
