"""The eval scripts load on a checkout that sets no `PRESENTATION_PUBLIC_URL`.

presentation-mcp's server refuses to import without it, and `harness.public_mcp.ops`
imports that server, so an eval module that imports `vouched_executor` at module
level fails before it can print its own `--help`. Each check runs a fresh
interpreter, since this process has long since imported presentation-mcp; each
takes a few seconds of imports.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[3] / "evals"


def _run(args: list[str], *, path: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run this interpreter on `args` from `cwd`, with `path` on `sys.path` and
    no `PRESENTATION_PUBLIC_URL`."""
    env = {key: value for key, value in os.environ.items() if key != "PRESENTATION_PUBLIC_URL"}
    env["PYTHONPATH"] = str(path)
    return subprocess.run(
        [sys.executable, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize(
    ("directory", "modules"),
    [
        (
            "planner_entry",
            ["run", "entry", "validate", "record", "refresh", "live_surface", "replay_drafts"],
        ),
        ("rolling_anchor", ["run", "generator"]),
        ("studio", ["run", "checks", "orchestrator_scripted"]),
    ],
)
def test_an_eval_module_imports_without_the_presentation_url(
    directory: str, modules: list[str], tmp_path: Path
) -> None:
    done = _run(["-c", f"import {', '.join(modules)}"], path=EVALS / directory, cwd=tmp_path)

    assert done.returncode == 0, done.stderr


def test_validate_prints_its_help_without_the_presentation_url(tmp_path: Path) -> None:
    script = EVALS / "planner_entry" / "validate.py"

    done = _run([str(script), "--help"], path=script.parent, cwd=tmp_path)

    assert done.returncode == 0, done.stderr
    assert "usage:" in done.stdout
