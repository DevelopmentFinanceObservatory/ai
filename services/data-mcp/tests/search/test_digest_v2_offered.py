"""The digest offers the same things from a `/v2` answer as from the v1 envelope it projects,
but for the keys `equality.json` says it may offer on one side only.

Per part, what the digest offers is read as `kind:id` keys (`support.consumer_equality.
digest_keys`) from the entries `render` writes: the entries v1's digest gathered from the v1
envelope (`support.v1_digest_entries`) on one side and `collect_v2(v2)`, given the years each
v1 part asked (`support.consumer_equality.years_asked`), on the other, over every valid fixture
pair in `tests/fixtures-v2/`. dfo-apis's fixture
generator writes, per pair and part, the keys the `digest` surface may offer on one side only
(`may_differ`), each tied to the approved-list entry whose relation gives it from that pair.
Every key one side alone offers must be among them, on that side; any other key fails the
pair. A part only one side has licenses nothing.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from data_mcp.search.digest_v2 import collect_v2

from ..support import consumer_equality as eq
from ..support.v1_digest_entries import v1_entries

_ROOT = Path(__file__).resolve().parents[4]
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures-v2"
_MANIFEST = json.loads((_FIXTURES / "manifest.json").read_text())
_MAY_DIFFER: Mapping[str, Sequence[Mapping[str, Any]]] = json.loads(
    (_FIXTURES / "equality.json").read_text()
)["may_differ"]
_VALID = [row for row in _MANIFEST["rows"] if row["status"] == "valid"]
_SURFACE = "digest"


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


def unlicensed(
    name: str,
    v1: Mapping[str, Any],
    v2: Mapping[str, Any],
    licences: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Each key the digest offers on one side only of the pair whose v2 file is `name` that
    `licences` (the pair's `may_differ`) does not list on that side and no exact relation
    pairs (`support.consumer_equality.related_keys`, `unit_axis_offered`), as
    `part <n> <side> <key>`."""
    left = eq.digest_keys(v1_entries(name))
    right = eq.digest_keys(
        collect_v2(v2, skill_descriptions=_skill_descriptions(v1), years_asked=eq.years_asked(v1))
    )
    out: list[str] = []
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else set()
        b = right[index] if index < len(right) else set()
        licence = (licences[index] if index < len(licences) else {}).get(_SURFACE) or {}
        related_v1, related_v2 = eq.related_keys(v1, v2, index)
        if related_v1 <= a - b and related_v2 <= b - a:
            # An exact relation pairs these keys; v2's statement is the truer one.
            a, b = a - related_v1, b - related_v2
        if (unit := eq.unit_axis_offered(v1, v2, index)) is not None:
            # v2 states the part's unit axis, which v1 did not offer.
            b = b - {f"scope:unit:{unit}"}
        for side, keys in (("v1_only", a - b), ("v2_only", b - a)):
            allowed = licence.get(side) or {}
            out += [f"part {index} {side} {key}" for key in sorted(keys) if key not in allowed]
    return out


@pytest.mark.parametrize("row", _VALID, ids=[row["v2"] for row in _VALID])
def test_the_digest_differs_only_by_the_keys_equality_json_licenses(
    row: dict[str, Any],
) -> None:
    v1, v2 = _pair(row)

    assert unlicensed(row["v2"], v1, v2, _MAY_DIFFER.get(row["v2"], [])) == []


def _licensed_definite_pair() -> tuple[str, dict[str, Any], dict[str, Any], int]:
    """A valid pair whose `may_differ` licenses a digest key on a definite part, with the
    index of that part."""
    for row in _VALID:
        v1, v2 = _pair(row)
        for index, licence in enumerate(_MAY_DIFFER.get(row["v2"], [])):
            part = (v2.get("parts") or [])[index]
            if licence.get(_SURFACE) and part.get("status") == "definite":
                return row["v2"], v1, v2, index
    raise AssertionError("no fixture pair licenses a digest key on a definite part")


def test_a_licence_for_one_key_does_not_cover_a_changed_dataset() -> None:
    name, v1, v2, index = _licensed_definite_pair()
    changed = copy.deepcopy(v2)
    changed["parts"][index]["dataset"]["id"] = "spec_" + "0" * 32

    assert unlicensed(name, v1, changed, _MAY_DIFFER[name]) == [
        f"part {index} v1_only dataset:{v2['parts'][index]['dataset']['id']}",
        f"part {index} v2_only dataset:spec_{'0' * 32}",
    ]
