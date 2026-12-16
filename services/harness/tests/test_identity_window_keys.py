"""No source file names an identity's window member but `common.apis.identity_window`.

A version 1 identity states its years under `requested_window`, a version 2 one under
`window`, and a reader naming either member reads one version only. So no module but
the accessor names `requested_window` at all, and none uses `window` as a member key of
an expression that reads as an identity: one whose text names `identity`, a dict
literal stating `identity_version`, or a comprehension over such an expression.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_ACCESSOR = _ROOT / "packages/common/src/common/apis/identity_window.py"

_V1 = "requested_window"
_V2 = "window"


def _is(node: ast.AST | None, value: str) -> bool:
    return isinstance(node, ast.Constant) and node.value == value


def _names_identity(node: ast.AST | None) -> bool:
    return node is not None and "identity" in ast.unparse(node).lower()


def _docstrings(tree: ast.Module) -> set[int]:
    """The ids of the docstring constants in `tree`, which may name either member."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                found.add(id(body[0].value))
    return found


def _parents(tree: ast.Module) -> dict[int, ast.AST]:
    return {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _in_identity_comprehension(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    current = parents.get(id(node))
    while current is not None:
        if isinstance(current, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
            return any(_names_identity(generator.iter) for generator in current.generators)
        current = parents.get(id(current))
    return False


def _v2_key_sites(tree: ast.Module, parents: dict[int, ast.AST]) -> list[int]:
    """The lines using `window` as a member key of an expression reading as an identity."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and _is(node.slice, _V2):
            if _names_identity(node.value):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            keyed = node.func.attr in {"get", "pop", "setdefault"} and node.args
            if keyed and _is(node.args[0], _V2) and _names_identity(node.func.value):
                lines.append(node.lineno)
        elif isinstance(node, ast.Dict):
            keys = node.keys
            if any(_is(k, _V2) for k in keys) and any(_is(k, "identity_version") for k in keys):
                lines.append(node.lineno)
        elif isinstance(node, ast.Compare):
            membership = any(isinstance(op, ast.In | ast.NotIn) for op in node.ops)
            if membership and _is(node.left, _V2):
                if any(_names_identity(c) for c in node.comparators):
                    lines.append(node.lineno)
            elif any(_is(side, _V2) for side in (node.left, *node.comparators)) and (
                _in_identity_comprehension(node, parents)
            ):
                lines.append(node.lineno)
    return lines


def _sites(source: str) -> list[int]:
    tree = ast.parse(source)
    skipped = _docstrings(tree)
    v1 = [node.lineno for node in ast.walk(tree) if _is(node, _V1) and id(node) not in skipped]
    return sorted(set(v1 + _v2_key_sites(tree, _parents(tree))))


@pytest.mark.parametrize(
    "source",
    [
        'window = identity.get("requested_window")',
        'identity["requested_window"] = window',
        'block["definition"]["identity"].pop("window", None)',
        'kept = {k: v for k, v in identity.items() if k != "window"}',
        'held = "window" in identity',
        'identity = {"identity_version": 2, "window": {"kind": "all"}}',
        'replaces = {"window": "requested_window"}',
    ],
    ids=["v1_get", "v1_set", "v2_pop", "v2_strip", "v2_in", "v2_literal", "v1_mapping"],
)
def test_the_guard_finds_a_window_member_named_outside_the_accessor(source: str) -> None:
    assert _sites(source) == [1]


def test_the_guard_passes_a_window_that_is_no_identity_member() -> None:
    source = (
        "def f(resolved, scope):\n"
        '    """Reads `requested_window`."""\n'
        '    return resolved["download"].get("window"), "window" in scope\n'
    )

    assert _sites(source) == []


def test_no_source_file_names_an_identity_window_member() -> None:
    files = sorted([*_ROOT.glob("services/*/src/**/*.py"), *_ROOT.glob("packages/*/src/**/*.py")])
    assert len(files) > 100

    found = {
        f"{path.relative_to(_ROOT)}:{line}"
        for path in files
        if path != _ACCESSOR
        for line in _sites(path.read_text(encoding="utf-8"))
    }

    assert found == set()
