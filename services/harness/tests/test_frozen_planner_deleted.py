"""A guard: the deleted planners stay deleted.

`harness.studio_planner` and `harness.studio_plan` were the studio's own
pinned planner agent and its plan contract. The frozen adapter that drove
them, `harness.planner_adapter`, exported `PlannerAgent` and
`PlannerAgentError`. That module path now names its replacement instead
(`harness.planner_adapter.PlannerAdapter`, over `planner.pydantic_agent` and
`translator.tool`), so banning the path would also ban legitimate use of
the current adapter. Banning `PlannerAgent`/`PlannerAgentError` by name is
strictly stronger than banning the old path was: it catches the frozen
adapter reintroduced under any module, not only the one it used to live at.

The guard also bans the `planner.agent` module and the names
`create_planner_agent`, `SpecTool` and `prepend_brief`. Each belonged to the
planner that ran on Google ADK: its agent builder, its tool wrapper, and the model
callback that showed the brief. The planner runs on Pydantic AI alone
(`planner.pydantic_agent`).

It bans the modules of the planner that drafted a plan through `propose_plan`
too: `planner.specs`, `planner.tool_spec`, `planner.declaration` and
`planner.instruction`, its tool specs, their declarations and its instruction, and
the names `ToolSpec`, `planner_specs`, `planner_tool_specs`, `planner_instruction`
and `PlannerRun`. The planner drafts a program through `plan`
(`planner.minimal`), and none of those modules exists.

It bans `harness.minimal_planner` and `MinimalPlannerAdapter`, the subclass that
hosted that planner beside the old one. The one adapter is
`harness.planner_adapter.PlannerAdapter`.

This walks every module under `services/harness/src` and asserts none of
the banned names is imported, so a reintroduced import fails loudly here
instead of resurfacing as a stale docstring.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

# The modules of the planner that drafted a plan through `propose_plan`.
_PROPOSE_PLAN_MODULES = {
    "planner.specs",
    "planner.tool_spec",
    "planner.declaration",
    "planner.instruction",
}
# The deleted planner modules, which must not come back.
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
    """`_banned_imports_under` is provably failable: a scratch module naming
    one of the banned modules is caught, not silently passed."""
    scratch = tmp_path / "offender.py"
    scratch.write_text(source)

    assert _banned_imports_under(tmp_path) == {scratch: {module}}


@pytest.mark.parametrize("symbol", ["PlannerAgent", "MinimalPlannerAdapter"])
def test_the_guard_catches_a_banned_symbol_import(tmp_path: Path, symbol: str) -> None:
    """The symbol ban is provably failable too: `PlannerAgent` imported from
    any module, not only the old `harness.planner_adapter` path, is caught --
    the coverage a module-path ban on that path alone could not offer, since
    the path is now legitimately in use by its replacement."""
    scratch = tmp_path / "offender.py"
    scratch.write_text(f"from some.other.module import {symbol}\n")

    assert _banned_imports_under(tmp_path) == {scratch: {symbol}}
