"""`testkit.harness.guards.__all__` names every autouse fixture the module
defines, so the conftests that star-import it run each one."""

from __future__ import annotations

import ast
from pathlib import Path

from testkit.harness import guards


def _autouse(decorator: ast.expr) -> bool:
    return (
        isinstance(decorator, ast.Call)
        and ast.unparse(decorator.func) == "pytest.fixture"
        and any(
            keyword.arg == "autouse"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in decorator.keywords
        )
    )


def test_all_names_exactly_the_autouse_fixtures() -> None:
    tree = ast.parse(Path(guards.__file__).read_text())
    defined = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and any(_autouse(decorator) for decorator in node.decorator_list)
    ]
    assert defined
    assert sorted(guards.__all__) == sorted(defined)
