"""`deploy/release_pair_check.py` knows every tool the public `/mcp` lists, so a renamed
or added public tool fails here rather than in the release check."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from harness.public_mcp.catalogue import TOOL_ORDER

_SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "release_pair_check.py"
_spec = importlib.util.spec_from_file_location("release_pair_check", _SCRIPT)
assert _spec is not None and _spec.loader is not None
pair_check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pair_check
_spec.loader.exec_module(pair_check)


def test_the_check_knows_every_tool_the_public_mcp_lists() -> None:
    assert pair_check.unknown_tools(TOOL_ORDER) == []


def test_the_check_flags_a_tool_it_does_not_know() -> None:
    assert pair_check.unknown_tools([*TOOL_ORDER, "get_guide"]) == ["get_guide"]
