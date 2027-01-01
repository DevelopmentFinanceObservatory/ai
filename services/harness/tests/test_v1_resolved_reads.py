"""Only the listed modules read a spec block's version 1 members, `resolved` and
`definition.identity`, since Studio reads `/v2` parts only. Adding a module to a list is a choice
made in review.

A read of `definition` off a retrieval's `manifest` does not count, since that is the definition the
retrieval was served under.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

_SRC = Path(__file__).parents[1] / "src"

_RESOLVED_READERS = frozenset({"harness/db/version_1.py"})

# Each module reading a block's `definition.identity`, by its path under `src`:
#
# - `conversion.py`, for the frozen part key the stored price decisions were written under.
# - `identity_references_export.py`, for the move to `/v2` ids.
# - `wire/seed.py`, for an older page's spec block seed, which route 5 imports.
_IDENTITY_READERS = frozenset(
    {
        "harness/db/conversion.py",
        "harness/db/version_1.py",
        "harness/identity_references_export.py",
        "harness/wire/seed.py",
    }
)


def _read_from(node: ast.AST, member: str) -> ast.expr | None:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Load)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == member
    ):
        return node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == member
    ):
        return node.func.value
    return None


def _is_manifest(node: ast.expr) -> bool:
    return (isinstance(node, ast.Name) and node.id == "manifest") or (
        isinstance(node, ast.Attribute) and node.attr == "manifest"
    )


def _reads_resolved(tree: ast.AST) -> bool:
    return any(_read_from(node, "resolved") is not None for node in ast.walk(tree))


def _reads_identity(tree: ast.AST) -> bool:
    definitions = (_read_from(node, "definition") for node in ast.walk(tree))
    return any(read is not None and not _is_manifest(read) for read in definitions) and any(
        _read_from(node, "identity") is not None for node in ast.walk(tree)
    )


def _readers(reads: Callable[[ast.AST], bool]) -> set[str]:
    return {
        path.relative_to(_SRC).as_posix()
        for path in sorted(_SRC.rglob("*.py"))
        if reads(ast.parse(path.read_text(), filename=str(path)))
    }


def test_only_the_listed_modules_read_a_block_s_resolved_member() -> None:
    assert _readers(_reads_resolved) == _RESOLVED_READERS


def test_only_the_listed_modules_read_a_block_s_definition_identity() -> None:
    assert _readers(_reads_identity) == _IDENTITY_READERS


def test_a_read_through_a_variable_counts_and_a_manifest_read_does_not() -> None:
    through = ast.parse(
        'definition = block.get("definition") or {}\nidentity = definition.get("identity")'
    )
    manifest = ast.parse('identity = (member.manifest.get("definition") or {}).get("identity")')

    assert (_reads_identity(through), _reads_identity(manifest)) == (True, False)
