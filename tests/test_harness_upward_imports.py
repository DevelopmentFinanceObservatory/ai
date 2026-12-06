"""Guards the layer boundary that import-linter cannot see.

`exclude_type_checking_imports = true` hides `TYPE_CHECKING` imports from every
import-linter contract (the option is global, not per contract). This test parses
the source instead, so `TYPE_CHECKING` blocks and function-level imports count.
`harness.turn` and `harness.cards` may import `harness.studio`, `harness.graph` and
`harness.agents` only through the edges in `ALLOWED`; a new edge fails the test.
"""

from __future__ import annotations

import ast
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1] / "services" / "harness" / "src" / "harness"
SOURCES = ("turn", "cards")
TARGETS = ("studio", "graph", "agents")

# (importing module, imported module): three annotation-only imports of StudioStore and
# the function-level import of StoredHistory that the layers contract also ignores.
ALLOWED = {
    ("harness.turn.loop", "harness.studio.store.store"),
    ("harness.turn.ledger", "harness.studio.store.store"),
    ("harness.turn.conversation.state", "harness.studio.store.store"),
    ("harness.turn.conversation.usage", "harness.agents.orchestrator.run"),
}


def _module_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_target(module: str) -> bool:
    return any(module == f"harness.{t}" or module.startswith(f"harness.{t}.") for t in TARGETS)


def upward_edges(root: Path = HARNESS, sources: tuple[str, ...] = SOURCES) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    for package in sources:
        for path in sorted((root / package).rglob("*.py")):
            source = _module_name(path, root)
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    imported = [node.module]
                    if node.module == "harness":
                        imported += [f"harness.{alias.name}" for alias in node.names]
                else:
                    continue
                edges |= {(source, name) for name in imported if _is_target(name)}
    return edges


def test_turn_and_cards_import_nothing_above_them_beyond_the_allowed_edges() -> None:
    assert upward_edges() - ALLOWED == set()


def test_allowed_edges_all_exist() -> None:
    assert ALLOWED - upward_edges() == set()


def test_a_planted_edge_is_found(tmp_path: Path) -> None:
    module = tmp_path / "harness" / "cards" / "planted.py"
    module.parent.mkdir(parents=True)
    module.write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from harness.graph.x import Y\n"
    )
    assert upward_edges(tmp_path / "harness") == {("harness.cards.planted", "harness.graph.x")}
