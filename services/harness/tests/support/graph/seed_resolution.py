"""Seed-resolution test constants, search seeds and the definition store."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_FIXTURES = Path(__file__).parents[2] / "fixtures"


# The Spec block the dev Search API served for "top 5 donors of education aid
# to Kenya": a CRS flow with Kenya bound under `destination`.
KENYA = json.loads((_FIXTURES / "studio" / "seed_education_aid_kenya.json").read_text())["spec"]


QUESTION = "top 5 donors of education aid"


RANK = {"verb": "rank", "phrase": "top 5 donors", "over": "origin"}


def seeds(
    blocks: Sequence[Mapping[str, Any]], operations: Sequence[Mapping[str, Any]] = (RANK,)
) -> list[dict[str, Any]]:
    """`seed_spec` handing over `blocks`, each with `operations`."""
    return [{"spec": block, "operations": list(operations)} for block in blocks]
