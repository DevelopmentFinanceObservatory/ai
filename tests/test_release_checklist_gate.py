"""`.github/scripts/release_checklist_gate.py`: a pull request from `v2` into `dev` or `main`
passes only with every release 11 checklist item ticked under its heading."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "release_checklist_gate.py"
_spec = importlib.util.spec_from_file_location("release_checklist_gate", _SCRIPT)
assert _spec is not None and _spec.loader is not None
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def _event(body: str | None, *, head: str = "v2", base: str = "dev") -> dict[str, Any]:
    return {"pull_request": {"head": {"ref": head}, "base": {"ref": base}, "body": body}}


def _ticked(items: tuple[str, ...] = gate.ITEMS, mark: str = "x") -> str:
    return "\n".join(
        ["## What and why", "Merge v2.", "", gate.CHECKLIST_HEADING, ""]
        + [f"- [{mark}] {item}" for item in items]
        + ["", "## Verification", "- [x] unrelated"]
    )


def _run(tmp_path: Path, event: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "event.json"
    path.write_text(json.dumps(event))
    return subprocess.run(
        [sys.executable, str(_SCRIPT), str(path)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("base", ["dev", "main"])
def test_a_v2_merge_with_every_item_ticked_passes(tmp_path: Path, base: str) -> None:
    assert _run(tmp_path, _event(_ticked(mark="X"), base=base)).returncode == 0


@pytest.mark.parametrize(
    ("body", "left"),
    [
        pytest.param(None, gate.ITEMS, id="no body"),
        pytest.param("## What and why\n", gate.ITEMS, id="no heading"),
        pytest.param(_ticked(mark=" "), gate.ITEMS, id="unticked"),
        pytest.param(_ticked(gate.ITEMS[:-1]), gate.ITEMS[-1:], id="an item missing"),
        pytest.param(
            _ticked().replace(gate.CHECKLIST_HEADING, "## Checklist"),
            gate.ITEMS,
            id="items under another heading",
        ),
    ],
)
def test_a_v2_merge_without_the_ticked_checklist_fails(
    tmp_path: Path, body: str | None, left: tuple[str, ...]
) -> None:
    assert gate.missing(_event(body)) == list(left)
    result = _run(tmp_path, _event(body))
    assert result.returncode == 1
    assert result.stdout.startswith("::error::")
    assert gate.CHECKLIST_HEADING in result.stdout


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(_event(None, head="cc/feature"), id="another head"),
        pytest.param(_event(None, base="v2"), id="another base"),
        pytest.param({"ref": "refs/heads/dev"}, id="a push"),
    ],
)
def test_any_other_event_passes(tmp_path: Path, event: dict[str, Any]) -> None:
    assert _run(tmp_path, event).returncode == 0


def test_a_missing_payload_is_a_usage_error(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), str(tmp_path / "absent.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
