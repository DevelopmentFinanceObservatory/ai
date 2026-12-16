"""No source file catches the failure of a window edit and goes on.

A window edit of a version 2 identity has one handler,
`data_mcp.definitions.writes.unapplied_window`, which refuses. A `try` or a
`contextlib.suppress` around a window edit, or around a direct `edited_spec_id` hash of an
edited identity, that catches that refusal, or the errors it descends from, could keep
the identity's own window in use, so none may exist in any
workspace member's source. Neither may a `try` around a function that makes a window edit
(a wrapper) whose handlers catch the refusal under a wider type before naming it. A caller
handles the refusal around the wrapper, by name (`WindowEditNeedsServer`), and stops
there. `NeedsServer`, the edit the handler takes, is named only in `writes.py`, so no
caller can branch on it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_WRITES = _ROOT / "services/data-mcp/src/data_mcp/definitions/writes.py"

# The functions that make a window edit.
_WINDOW_EDITS = frozenset(
    {"window_edit", "edit_of", "windowed_identity", "windowed_pin", "unapplied_window"}
)

# The hash of an edited identity, which a window edit could take directly. A unit edit
# takes it too, so a function calling it is no wrapper of a window edit.
_HASH = "edited_spec_id"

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

# The refusal's own name, which a handler around a wrapper catches it by.
_BY_NAME = frozenset({"WindowEditNeedsServer"})

# Wrappers a `try` in a file may catch under a wider type, each with the reason no
# refused window edit reaches that handler.
_REVIEWED = {
    "services/harness/src/harness/turn/conversation/state.py": {
        # `copied_sources` passes over a version 2 candidate before `window_edit`.
        "_turn_record",
    },
}

# The edit only `writes.py` names.
_WRITES_ONLY = "NeedsServer"


def _name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _called(nodes: list[ast.stmt]) -> set[str]:
    return {
        _name(call.func)
        for statement in nodes
        for call in ast.walk(statement)
        if isinstance(call, ast.Call)
    }


def _caught(handler: ast.ExceptHandler) -> list[str]:
    if handler.type is None:
        return ["BaseException"]
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return [_name(t) for t in types]


def _functions(tree: ast.Module) -> dict[str, set[str]]:
    return {
        node.name: _called(node.body)
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name not in _WINDOW_EDITS
    }


def wrappers(trees: list[ast.Module]) -> frozenset[str]:
    """The functions in `trees` whose own body makes a window edit."""
    return frozenset(
        name
        for tree in trees
        for name, called in _functions(tree).items()
        if called & _WINDOW_EDITS
    )


def module_wrappers(tree: ast.Module, wrapping: frozenset[str]) -> frozenset[str]:
    """`wrapping` with each function of `tree` that calls one of them or another such
    function of `tree`. Calls are followed by name within the module only, where a name
    is one function."""
    calls = _functions(tree)
    reaching = set(wrapping) | _WINDOW_EDITS
    while new := {name for name, called in calls.items() if called & reaching} - reaching:
        reaching |= new
    return frozenset(reaching - _WINDOW_EDITS)


def _catches_wider_first(handlers: list[ast.ExceptHandler]) -> bool:
    """Whether a handler catches the refusal under a wider type before one names it."""
    for handler in handlers:
        caught = _caught(handler)
        if _BY_NAME & set(caught):
            return False
        if set(caught) & _CATCHING:
            return True
    return False


def _suppressed(item: ast.withitem) -> bool:
    call = item.context_expr
    return (
        isinstance(call, ast.Call)
        and _name(call.func) == "suppress"
        and any(_name(arg) in _CATCHING for arg in call.args)
    )


def _sites(tree: ast.Module, *, wrapping: frozenset[str] = frozenset()) -> list[int]:
    """The line of each place in `tree` that could go on past a refused window edit:
    a `try` around an edit whose handlers catch the refusal, a `try` around a wrapper in
    `wrapping` that catches it under a wider type first, a `suppress` around either, and
    a name of `NeedsServer`."""
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Try | ast.TryStar):
            called = _called(node.body)
            edits = called & (_WINDOW_EDITS | {_HASH})
            if (edits and any(set(_caught(h)) & _CATCHING for h in node.handlers)) or (
                called & wrapping and _catches_wider_first(node.handlers)
            ):
                sites.append(node.lineno)
        elif isinstance(node, ast.With | ast.AsyncWith):
            if any(_suppressed(item) for item in node.items) and _called(node.body) & (
                _WINDOW_EDITS | wrapping
            ):
                sites.append(node.lineno)
        elif (
            (isinstance(node, ast.Name) and node.id == _WRITES_ONLY)
            or (isinstance(node, ast.alias) and node.name.split(".")[-1] == _WRITES_ONLY)
            or (isinstance(node, ast.MatchClass) and _name(node.cls) == _WRITES_ONLY)
        ):
            sites.append(node.lineno)
    return sorted(set(sites))


def _found(source: str) -> list[int]:
    tree = ast.parse(source)
    return _sites(tree, wrapping=module_wrappers(tree, wrappers([tree])))


@pytest.mark.parametrize(
    "source",
    [
        "try:\n"
        "    spec_id, edited = windowed_identity(identity, window)\n"
        "except IdentityUnusable:\n"
        "    spec_id = pin\n",
        "try:\n"
        '    spec_id = edited_spec_id({**identity, "requested_window": window})\n'
        "except IdentityUnusable:\n"
        "    spec_id = pin\n",
        "with suppress(ValueError):\n    spec_id, edited = windowed_identity(identity, window)\n",
        "with contextlib.suppress(WindowEditNeedsServer):\n"
        "    edit = window_edit(identity, window)\n",
        "def wanted(identity, window):\n"
        "    return windowed_identity(identity, window)\n"
        "try:\n"
        "    spec_id, edited = wanted(identity, window)\n"
        "except ValueError:\n"
        "    spec_id = pin\n",
        "def over(identity, window):\n"
        "    return windowed_identity(identity, window)\n"
        "def wanted(identity, window):\n"
        "    return over(identity, window)\n"
        "try:\n"
        "    spec_id, edited = wanted(identity, window)\n"
        "except ValueError:\n"
        "    spec_id = pin\n",
        "match edit:\n    case NeedsServer():\n        spec_id = pin\n",
    ],
    ids=[
        "try",
        "edited_spec_id",
        "suppress",
        "contextlib_suppress",
        "wrapper",
        "wrapper_of_wrapper",
        "match_arm",
    ],
)
def test_the_guard_finds_a_window_edit_that_goes_on(source: str) -> None:
    assert _found(source)


def test_the_guard_passes_a_wrapper_whose_refusal_is_caught_by_name_first() -> None:
    source = (
        "def wanted(identity, window):\n"
        "    return windowed_identity(identity, window)\n"
        "try:\n"
        "    spec_id, edited = wanted(identity, window)\n"
        "except WindowEditNeedsServer as exc:\n"
        "    spec_id = refused(exc)\n"
        "except ValueError:\n"
        "    spec_id = unavailable()\n"
    )

    assert _found(source) == []


def test_no_window_edit_goes_on_in_any_source_file() -> None:
    files = sorted([*_ROOT.glob("services/*/src/**/*.py"), *_ROOT.glob("packages/*/src/**/*.py")])
    assert len(files) > 100
    trees = {path: ast.parse(path.read_text(encoding="utf-8")) for path in files}
    wrapping = wrappers(list(trees.values()))
    in_module = {path: module_wrappers(tree, wrapping) for path, tree in trees.items()}
    assert "_series_wanted" in in_module[_ROOT / "services/harness/src/harness/turn/price_gate.py"]

    found = {
        f"{path.relative_to(_ROOT)}:{line}"
        for path, tree in trees.items()
        if path != _WRITES
        for line in _sites(
            tree,
            wrapping=in_module[path] - _REVIEWED.get(str(path.relative_to(_ROOT)), set()),
        )
    }

    assert found == set()
