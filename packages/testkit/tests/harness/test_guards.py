"""`testkit.harness.guards.__all__` names every autouse fixture the module
defines, so the conftests that star-import it run each one."""

from __future__ import annotations

import ast
import contextlib
import contextvars
from pathlib import Path

from common.service.caller import current_end_caller, set_supplied_end_caller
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


def test_the_identity_guard_leaves_no_end_caller_set() -> None:
    """A sync test that names an end caller leaves none for the tests after it."""

    def run_test_and_guard() -> str | None:
        set_supplied_end_caller("user:" + "0123456789abcdef" * 2)
        guard = guards._reset_conversation_identity.__wrapped__()
        next(guard)
        with contextlib.suppress(StopIteration):
            next(guard)
        return current_end_caller()

    assert contextvars.copy_context().run(run_test_and_guard) is None
