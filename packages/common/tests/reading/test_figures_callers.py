"""Every module outside `common.reading.figures` prints and derives through its public
layers: none builds a `Printed`, imports a private name, or uses a name the module has
deleted."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_FIGURES = _ROOT / "packages/common/src/common/reading/figures.py"
_MODULE = "common.reading.figures"
# Names the module once exported as string and number wrappers. A name here that is
# defined or imported again fails the test.
_DELETED = frozenset(
    {
        "figure",
        "figures",
        "percent",
        "change_figures",
        "sum_figures",
        "printed_change",
        "printed_figures",
        "share_figures",
        "percent_change",
        "ChangeFigures",
        "SumFigures",
    }
)


def _sources() -> list[Path]:
    paths = [
        *_ROOT.glob("services/*/src/**/*.py"),
        *_ROOT.glob("packages/*/src/**/*.py"),
    ]
    return sorted(path for path in paths if path != _FIGURES)


def _top_level_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
            names.add(node.name.id)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def violations(path: Path, tree: ast.Module, *, public: set[str]) -> list[str]:
    """What in `tree` breaks the rule, each as `file:line what`."""
    found: list[str] = []
    where = f"{path.relative_to(_ROOT)}"
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == _MODULE:
            for alias in node.names:
                if alias.name.startswith("_"):
                    found.append(f"{where}:{node.lineno} imports private {alias.name}")
                elif alias.name in _DELETED or alias.name not in public:
                    found.append(f"{where}:{node.lineno} imports {alias.name}, not public")
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name == "Printed":
                found.append(f"{where}:{node.lineno} builds Printed")
    return found


def test_the_module_defines_none_of_the_deleted_names() -> None:
    tree = ast.parse(_FIGURES.read_text())

    assert _top_level_names(tree) & _DELETED == set()


def test_no_module_outside_figures_builds_printed_or_reaches_past_its_public_names() -> None:
    public = {n for n in _top_level_names(ast.parse(_FIGURES.read_text())) if not n.startswith("_")}
    sources = _sources()
    assert len(sources) > 100, "the source glob found too few modules"

    found = [
        line
        for path in sources
        for line in violations(path, ast.parse(path.read_text()), public=public)
    ]

    assert found == []


@pytest.mark.parametrize(
    "code",
    [
        "from common.reading.figures import Printed\nPrinted('a', None)",
        "from common.reading.figures import _render",
        "from common.reading.figures import sum_figures",
    ],
    ids=["builds-printed", "private-name", "deleted-name"],
)
def test_the_check_flags_each_kind_of_violation(code: str) -> None:
    tree = ast.parse(code)
    public = {n for n in _top_level_names(ast.parse(_FIGURES.read_text())) if not n.startswith("_")}

    assert violations(_ROOT / "services/x/src/x.py", tree, public=public)
