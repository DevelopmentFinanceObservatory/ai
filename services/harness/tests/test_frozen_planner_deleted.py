"""A guard: no module of the harness imports a deleted planner.

`PlannerAgent` and `PlannerAgentError` are banned by name, since `harness.agents.host.adapter`, the
module that had them, is in use by their replacement.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_PROPOSE_PLAN_MODULES = {
    "planner.specs",
    "planner.tool_spec",
    "planner.declaration",
    "planner.instruction",
}
_DELETED_MODULES = {*_PROPOSE_PLAN_MODULES, "harness.minimal_planner"}
_BANNED_MODULES = {
    "harness.studio_planner",
    "harness.studio_plan",
    "planner.agent",
    *_DELETED_MODULES,
}
_BANNED_SYMBOLS = {
    "PlannerAgent",
    "PlannerAgentError",
    "create_planner_agent",
    "SpecTool",
    "prepend_brief",
    "ToolSpec",
    "planner_specs",
    "planner_tool_specs",
    "planner_instruction",
    "PlannerRun",
    "MinimalPlannerAdapter",
}

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


def _frozen_adapter_refs(source: str) -> set[str]:
    tree = ast.parse(source)
    refs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module in _BANNED_MODULES:
                refs.add(node.module)
            refs.update(alias.name for alias in node.names if alias.name in _BANNED_SYMBOLS)
            refs.update(
                f"{node.module}.{alias.name}"
                for alias in node.names
                if f"{node.module}.{alias.name}" in _BANNED_MODULES
            )
        elif isinstance(node, ast.Import):
            refs.update(alias.name for alias in node.names if alias.name in _BANNED_MODULES)
    return refs


def _banned_imports_under(root: Path) -> dict[Path, set[str]]:
    offenders: dict[Path, set[str]] = {}
    for path in root.rglob("*.py"):
        hit = _frozen_adapter_refs(path.read_text())
        if hit:
            offenders[path] = hit
    return offenders


def test_no_module_imports_the_frozen_planner_path() -> None:
    assert _banned_imports_under(_SRC_ROOT) == {}


@pytest.mark.parametrize("module", sorted(_DELETED_MODULES))
def test_the_deleted_planner_modules_are_gone(module: str) -> None:
    assert not (_SRC_ROOT / f"{module.replace('.', '/')}.py").exists()


@pytest.mark.parametrize(
    ("source", "module"),
    [
        ("from harness.studio_planner import plan\n", "harness.studio_planner"),
        ("import planner.agent\n", "planner.agent"),
        ("from planner import agent\n", "planner.agent"),
        ("from planner.specs import PROPOSE_PLAN\n", "planner.specs"),
        ("from planner import tool_spec\n", "planner.tool_spec"),
        ("from harness import minimal_planner\n", "harness.minimal_planner"),
    ],
)
def test_the_guard_catches_a_banned_module_import(tmp_path: Path, source: str, module: str) -> None:
    scratch = tmp_path / "offender.py"
    scratch.write_text(source)

    assert _banned_imports_under(tmp_path) == {scratch: {module}}


@pytest.mark.parametrize("symbol", ["PlannerAgent", "MinimalPlannerAdapter"])
def test_the_guard_catches_a_banned_symbol_import(tmp_path: Path, symbol: str) -> None:
    scratch = tmp_path / "offender.py"
    scratch.write_text(f"from some.other.module import {symbol}\n")

    assert _banned_imports_under(tmp_path) == {scratch: {symbol}}
