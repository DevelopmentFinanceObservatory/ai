"""Version 2 identities in tests come from the dfo-apis contract (`testkit.identity_v2`).

Each contract vector is one the schema admits, a version 1 identity marked version 2 is
not, and no test source in the repository writes `"identity_version": 2` by hand.
"""

from __future__ import annotations

import ast
from pathlib import Path

import jsonschema
import pytest
from testkit import identity_v2

_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("name", identity_v2.vector_names())
def test_each_contract_vector_is_one_the_schema_admits(name: str) -> None:
    identity_v2.validate(identity_v2.vector(name))


def test_a_version_1_identity_marked_version_2_is_refused() -> None:
    hybrid = {
        "identity_version": 2,
        "stat_var": "NetODA",
        "requested_window": {"kind": "range", "start_year": 2023, "end_year": 2025},
    }

    with pytest.raises(jsonschema.ValidationError):
        identity_v2.validate(hybrid)


def test_an_edit_the_schema_does_not_admit_is_refused() -> None:
    with pytest.raises(jsonschema.ValidationError):
        identity_v2.edited("no-family", requested_window={"kind": "all"})


def _is_two(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value == 2 and type(node.value) is int


def _is_version_key(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value == "identity_version"


def _hand_made(source: str) -> list[int]:
    """The lines of `source` that state `identity_version` 2 in a dict literal, a
    subscript assignment, or a `dict(identity_version=2)` call."""
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Dict):
            lines += [
                node.lineno
                for key, value in zip(node.keys, node.values, strict=True)
                if _is_version_key(key) and _is_two(value)
            ]
        elif isinstance(node, ast.Assign) and _is_two(node.value):
            lines += [
                node.lineno
                for target in node.targets
                if isinstance(target, ast.Subscript) and _is_version_key(target.slice)
            ]
        elif isinstance(node, ast.Call):
            lines += [
                node.lineno
                for keyword in node.keywords
                if keyword.arg == "identity_version" and _is_two(keyword.value)
            ]
    return lines


@pytest.mark.parametrize(
    "source",
    [
        'identity = {"identity_version": 2, "window": {"kind": "all"}}',
        'identity = {**base, "identity_version": 2}',
        'identity["identity_version"] = 2',
        "identity = dict(base, identity_version=2)",
    ],
    ids=["literal", "spread", "subscript", "keyword"],
)
def test_a_hand_made_version_2_identity_is_found(source: str) -> None:
    assert _hand_made(source) == [1]


def test_no_test_writes_a_version_2_identity_by_hand() -> None:
    """Build one with `testkit.identity_v2.vector` or `edited` instead."""
    roots = [*_ROOT.glob("services/*/tests"), *_ROOT.glob("packages/*/tests")]
    files = [path for root in roots for path in root.rglob("*.py")]
    assert files
    found = [
        f"{path.relative_to(_ROOT)}:{line}"
        for path in files
        for line in _hand_made(path.read_text())
        if path != Path(__file__).resolve()
    ]

    assert found == []
