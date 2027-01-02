"""No source file names an identity's members but `common.apis.identity_view`.

A version 1 identity and a version 2 one state their members under different names and
shapes (`requested_window` against `window`, `entities` against `roles`, `facets.unit`
against `unit`, `slots` inside `shape`), so a reader naming a member reads one version
only. Every reader goes through the view (`engine_view`, `dataset_view`).

So no module but the view names `requested_window` at all, and none uses `window`,
`entities`, `slots`, `facets`, `open_roles` or `shape` as a member key of an expression
that reads as an identity, one whose text names `identity`, a dict literal stating
`identity_version`, or a comprehension over such an expression, unless the expression is
the view, or in a local edit that writes version 1 members (`_V1_EDITS`). A frozen
reader (`_FROZEN`) may name any member.

`requested_window` is the one member name banned outright. The others are also members
of resolved blocks, scopes and Search requests (`open_roles` is a search part's member).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_ACCESSOR = _ROOT / "packages/common/src/common/apis/identity_view.py"

_V1 = "requested_window"
_MEMBERS = frozenset({"window", "entities", "slots", "facets", "open_roles", "shape"})

# The views a member key may be read on.
_VIEWS = frozenset({"engine_view", "dataset_view"})

# The local edits that write version 1 members, by file. Each runs on a version 1
# identity only: it refuses a version 2 one (`EditNeedsServer`, or `_scope_over`'s
# version check), or only such an edit calls it (`open_roles_left_open`).
_V1_EDITS = {
    "services/data-mcp/src/data_mcp/definitions/writes.py": {"unit_identity"},
    "services/harness/src/harness/cards/units/card.py": {"_scope_over", "open_roles_left_open"},
    "services/harness/src/harness/cards/units/changes.py": {"effective_identity"},
    "services/harness/src/harness/cards/units/series.py": {"series_identity"},
}

# The frozen readers, by file: each computes keys stored decisions hold and must read
# the members as they were read when those keys were written, so a change to the view
# cannot move them. They may name any member, `requested_window` included.
_FROZEN = {
    "services/harness/src/harness/db/price_key_rewrite.py": {
        "_old_priceless",
        "_old_requested_unit",
        "_old_source_unit",
    },
}


def _is(node: ast.AST | None, value: str) -> bool:
    return isinstance(node, ast.Constant) and node.value == value


def _member(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value in _MEMBERS


def _names_identity(node: ast.AST | None) -> bool:
    """Whether `node` reads as an identity and is not its view."""
    if node is None or "identity" not in ast.unparse(node).lower():
        return False
    head = node
    while isinstance(head, ast.BoolOp):
        head = head.values[0]
    return not (
        isinstance(head, ast.Call) and isinstance(head.func, ast.Name) and head.func.id in _VIEWS
    )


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


def _function_of(node: ast.AST, parents: dict[int, ast.AST]) -> str | None:
    current = parents.get(id(node))
    while current is not None:
        if isinstance(current, ast.FunctionDef | ast.AsyncFunctionDef):
            return current.name
        current = parents.get(id(current))
    return None


def _member_key_sites(tree: ast.Module, parents: dict[int, ast.AST]) -> list[ast.AST]:
    """The nodes using a member name as a key of an expression reading as an identity."""
    found: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and _member(node.slice):
            if _names_identity(node.value):
                found.append(node)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            keyed = node.func.attr in {"get", "pop", "setdefault"} and node.args
            if keyed and _member(node.args[0]) and _names_identity(node.func.value):
                found.append(node)
        elif isinstance(node, ast.Dict):
            keys = node.keys
            if any(_member(k) for k in keys) and any(_is(k, "identity_version") for k in keys):
                found.append(node)
        elif isinstance(node, ast.Compare):
            membership = any(isinstance(op, ast.In | ast.NotIn) for op in node.ops)
            if membership and _member(node.left):
                if any(_names_identity(c) for c in node.comparators):
                    found.append(node)
            elif any(_member(side) for side in (node.left, *node.comparators)) and (
                _in_identity_comprehension(node, parents)
            ):
                found.append(node)
    return found


def _sites(
    source: str, *, edits: frozenset[str] = frozenset(), frozen: frozenset[str] = frozenset()
) -> list[int]:
    """The lines of `source` naming an identity's member outside the view, but in a
    function of `edits`, or anywhere in a function of `frozen`."""
    tree = ast.parse(source)
    skipped = _docstrings(tree)
    parents = _parents(tree)
    v1 = [
        node.lineno
        for node in ast.walk(tree)
        if _is(node, _V1) and id(node) not in skipped and _function_of(node, parents) not in frozen
    ]
    keyed = [
        getattr(node, "lineno", 0)
        for node in _member_key_sites(tree, parents)
        if _function_of(node, parents) not in edits | frozen
    ]
    return sorted(set(v1 + keyed))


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
        'roles = (source.identity or {}).get("entities")',
        'for slot in identity["slots"]: pass',
        'unit = identity.get("facets", {}).get("unit")',
        'opened = "open_roles" in identity',
        'kind = {k: v for k, v in block_identity.items() if k == "shape"}',
    ],
    ids=[
        "v1_get",
        "v1_set",
        "v2_pop",
        "v2_strip",
        "v2_in",
        "v2_literal",
        "v1_mapping",
        "entities_get",
        "slots_subscript",
        "facets_get",
        "open_roles_in",
        "shape_strip",
    ],
)
def test_the_guard_finds_a_member_named_outside_the_view(source: str) -> None:
    assert _sites(source) == [1]


def test_the_guard_passes_members_read_through_the_view_or_off_an_identity() -> None:
    source = (
        "def f(resolved, scope, identity):\n"
        '    """Reads `requested_window`."""\n'
        '    entities = engine_view(identity).get("entities")\n'
        '    shape = (dataset_view(identity or {}) or {}).get("shape")\n'
        '    return resolved["download"].get("window"), "window" in scope\n'
    )

    assert _sites(source) == []


def test_the_guard_passes_a_version_1_edit_by_name() -> None:
    source = 'def edit(identity):\n    return identity.get("entities")\n'

    assert _sites(source, edits=frozenset({"edit"})) == []
    assert _sites(source) == [2]


def test_the_guard_passes_a_frozen_reader_by_name() -> None:
    source = 'def old(identity):\n    return identity.get("requested_window")\n'

    assert _sites(source, frozen=frozenset({"old"})) == []
    assert _sites(source, edits=frozenset({"old"})) == [2]


def test_no_source_file_names_an_identity_member() -> None:
    files = sorted([*_ROOT.glob("services/*/src/**/*.py"), *_ROOT.glob("packages/*/src/**/*.py")])
    assert len(files) > 100

    found = {
        f"{path.relative_to(_ROOT)}:{line}"
        for path in files
        if path != _ACCESSOR
        for line in _sites(
            path.read_text(encoding="utf-8"),
            edits=frozenset(_V1_EDITS.get(str(path.relative_to(_ROOT)), ())),
            frozen=frozenset(_FROZEN.get(str(path.relative_to(_ROOT)), ())),
        )
    }

    assert found == set()
