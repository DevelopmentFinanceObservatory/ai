"""`common.mcp.meta_keys` declares every `_meta` key, and no other source module spells one."""

from __future__ import annotations

import ast
from pathlib import Path

from common.mcp import meta_keys
from common.mcp.meta_keys import DECLARED, HARNESS_ONLY, HOST_KEYS, Audience

_ROOT = Path(__file__).resolve().parents[4]
# Every declared key but `STEPS_META_KEY` starts so; that one is matched exactly, so a
# dataset ref such as "dfo/crs" is no key.
_KEY_PREFIX = "org.one.dfo/"


def test_every_key_constant_is_declared_once_with_an_audience() -> None:
    constants = {value for name, value in vars(meta_keys).items() if name.endswith("_META_KEY")}
    assert constants == set(DECLARED)
    assert all(isinstance(audience, Audience) for audience in DECLARED.values())
    assert {key for key, audience in DECLARED.items() if audience == "harness"} == HARNESS_ONLY
    assert {key for key, audience in DECLARED.items() if audience == "host"} == HOST_KEYS


def test_no_source_module_but_meta_keys_spells_a_key() -> None:
    sources = [
        path
        for tree in ("services", "packages")
        for path in sorted((_ROOT / tree).glob("*/src/**/*.py"))
    ]
    assert len(sources) > 100
    own = Path(meta_keys.__file__).resolve()
    spelled = [
        f"{path.relative_to(_ROOT)}:{node.lineno}: {node.value}"
        for path in sources
        if path.resolve() != own
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and (node.value.startswith(_KEY_PREFIX) or node.value in DECLARED)
    ]
    assert spelled == []
