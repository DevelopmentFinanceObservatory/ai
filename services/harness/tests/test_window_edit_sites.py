"""No source file catches the failure of a window edit and goes on.

A window edit of a version 2 identity has one handler,
`data_mcp.definitions.writes.unapplied_window`, which refuses. A `try` around a window
edit whose handler catches that refusal, or the errors it descends from, could keep the
identity's own window in use, so none may exist in any workspace member's source. A
caller handles the refusal around the function that asks for the edit, by name
(`WindowEditNeedsServer`), and stops there.
"""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]

# The functions that make a window edit.
_WINDOW_EDITS = frozenset(
    {"window_edit", "edit_of", "windowed_identity", "windowed_pin", "unapplied_window"}
)

# The handler types that catch a refused window edit.
_CATCHING = frozenset(
    {
        "WindowEditNeedsServer",
        "EditNeedsServer",
        "IdentityUnusable",
        "ValueError",
        "Exception",
        "BaseException",
    }
)


def _called(node: ast.AST) -> set[str]:
    names = set()
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            func = call.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


def _caught(handler: ast.ExceptHandler) -> set[str]:
    if handler.type is None:
        return {"BaseException"}
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return {t.id if isinstance(t, ast.Name) else ast.unparse(t).split(".")[-1] for t in types}


def _sites(source: str) -> list[int]:
    """The line of each `try` in `source` whose body makes a window edit and whose
    handlers catch its refusal."""
    sites = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Try | ast.TryStar):
            continue
        edits = set().union(*(_called(statement) for statement in node.body)) & _WINDOW_EDITS
        if edits and any(_caught(handler) & _CATCHING for handler in node.handlers):
            sites.append(node.lineno)
    return sites


def test_the_guard_finds_a_caught_window_edit() -> None:
    source = (
        "try:\n"
        "    spec_id, edited = windowed_identity(identity, window)\n"
        "except IdentityUnusable:\n"
        "    spec_id = pin\n"
    )

    assert _sites(source) == [1]


def test_no_window_edit_is_caught_in_any_source_file() -> None:
    files = sorted([*_ROOT.glob("services/*/src/**/*.py"), *_ROOT.glob("packages/*/src/**/*.py")])
    assert len(files) > 100

    caught = {
        f"{path.relative_to(_ROOT)}:{line}"
        for path in files
        for line in _sites(path.read_text(encoding="utf-8"))
    }

    assert caught == set()
