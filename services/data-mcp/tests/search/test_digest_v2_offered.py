"""The digest offers the same things from a `/v2` answer as from the v1 envelope it projects.

Tier 2 of the consumer-equality rule: per part, the set of things the digest offers, keyed by
kind and id or code (`support.consumer_equality.digest_keys`), read from `collect(v1)` and from
`collect_v2(v2)`, over every valid fixture pair in `tests/fixtures-v2/`. A pair whose sets
differ is marked xfail naming the register rows of the kinds that differ, when one of those
rows is not equal on the pair. A difference whose rows are all equal fails.

`support.consumer_equality.ai_digest_keys` mirrors dfo-apis's `offered_sets(...)["ai_digest"]`
over the raw envelope and answer; its differing pairs equal the ones the manifest counts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from data_mcp.search.digest import collect
from data_mcp.search.digest_v2 import collect_v2

from ..support import consumer_equality as eq

_ROOT = Path(__file__).resolve().parents[4]
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures-v2"
_MANIFEST = json.loads((_FIXTURES / "manifest.json").read_text())
_BY_MEMBER = {
    row["member"]: row for row in json.loads((_FIXTURES / "equality.json").read_text())["rows"]
}
_VALID = [row for row in _MANIFEST["rows"] if row["status"] == "valid"]

# The register rows each offered kind reads, and the row a part count reads. A refused
# part offers only the warnings about the refusal, and an unresolved ask refuses.
_KIND_ROWS: Mapping[str, tuple[str, ...]] = {
    "dataset": ("Spec.spec_id",),
    "candidate": ("CandidateSet.specs",),
    "measure": ("SpecAlternativeMeasure.definition",),
    "nearest": ("NoData.nearest_real",),
    "scope": ("ScopeChoice.active",),
    "warning": ("Warning.code", "Unresolved.ask"),
}
_PARTS_ROW = "Resolution.parts"


def _at(document: Any, pointer: str) -> Any:
    for token in pointer.split("/")[1:] if pointer else []:
        key = token.replace("~1", "/").replace("~0", "~")
        document = document[int(key)] if isinstance(document, list) else document[key]
    return document


@cache
def _source(path: str) -> Any:
    return json.loads((_ROOT / path).read_text())


def _pair(row: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    v1 = _at(_source(row["source"]), row["pointer"])
    return v1, json.loads((_FIXTURES / row["v2"]).read_text())


def _skill_descriptions(v1: Mapping[str, Any]) -> dict[str, str]:
    return {
        skill_id: str(skill.get("description") or "")
        for skill_id, skill in (v1.get("skills") or {}).items()
    }


def offered(
    v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> tuple[list[list[eq.Key]], list[list[eq.Key]]]:
    """The digest's offered keys per part, from the v1 envelope and from the v2 answer.

    Warnings compare as the register's `Warning.code` row does: every v1 warning must be
    among the v2 warnings, and a warning only v2 states is not a difference."""
    left = eq.digest_keys(collect(v1))
    right = eq.digest_keys(collect_v2(v2, skill_descriptions=_skill_descriptions(v1)))
    if len(left) == len(right):
        right = [
            [key for key in b if key[0] != "warning" or key in a]
            for a, b in zip(left, right, strict=True)
        ]
    return left, right


def _differing_rows(left: list[list[eq.Key]], right: list[list[eq.Key]]) -> set[str]:
    if len(left) != len(right):
        return {_PARTS_ROW}
    return {
        member
        for a, b in zip(left, right, strict=True)
        for kind, _ in set(a) ^ set(b)
        for member in _KIND_ROWS[kind]
    }


def _why(member: str, v1: Mapping[str, Any], v2: Mapping[str, Any]) -> str | None:
    """Why `member`'s row lets the set differ on this pair, or None when the row is equal."""
    row = _BY_MEMBER[member]
    if row["blocked"]:
        return f"{member} ({row['blocked']})"
    result, text_differs = eq.outcome(row, v1, v2)
    if result != "equal":
        return f"{member} ({result.replace('_', ' ')})"
    return f"{member} (label differs)" if text_differs else None


def test_the_ai_digest_mirror_differs_on_the_pairs_the_manifest_counts() -> None:
    different = sorted(
        row["v2"]
        for row in _VALID
        if any(sorted(a) != sorted(b) for a, b in eq.ai_digest_keys(*_pair(row)))
    )

    assert different == _MANIFEST["surfaces"]["ai_digest"]["different_pairs"]


@pytest.mark.parametrize("row", _VALID, ids=[row["v2"] for row in _VALID])
def test_the_digest_offers_the_same_things_from_both(row: dict[str, Any]) -> None:
    v1, v2 = _pair(row)
    left, right = offered(v1, v2)
    if left == right:
        return
    rows = _differing_rows(left, right)
    reasons = sorted(why for member in rows if (why := _why(member, v1, v2)))
    assert reasons, f"the offered sets differ while their rows are equal: {sorted(rows)}"
    pytest.xfail("; ".join(reasons))
