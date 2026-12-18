"""`.github/scripts/v2_hold.sh`, run in a temporary directory with and without
`.github/v2-hold`: which ci.yml runs the hold fails."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "v2_hold.sh"


def _held(tmp_path: Path, *, held: bool, event: str, target: str) -> int:
    if held:
        (tmp_path / ".github").mkdir()
        (tmp_path / ".github" / "v2-hold").write_text("held\n")
    return subprocess.run(
        [str(_SCRIPT)],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "EVENT": event, "TARGET": target},
        capture_output=True,
        check=False,
    ).returncode


@pytest.mark.parametrize(
    ("event", "target", "fails"),
    [
        # A pull request into dev or main.
        ("pull_request", "dev", True),
        ("pull_request", "main", True),
        # Plain CI on the held branches.
        ("pull_request", "v2", False),
        ("pull_request", "cc/step-5-ai-int", False),
        ("push", "v2", False),
        # A deploy workflow's call, on a push to dev or main or dispatched from any
        # branch, the held one included.
        ("push", "dev", True),
        ("push", "main", True),
        ("workflow_dispatch", "dev", True),
        ("workflow_dispatch", "v2", True),
        ("workflow_dispatch", "cc/step-5-ai-int", True),
    ],
)
def test_the_hold_fails_every_deploy_call_and_every_pull_request_into_dev_or_main(
    tmp_path: Path, event: str, target: str, fails: bool
) -> None:
    assert _held(tmp_path, held=True, event=event, target=target) == (1 if fails else 0)


@pytest.mark.parametrize("event", ["pull_request", "push", "workflow_dispatch"])
def test_no_hold_file_holds_nothing(tmp_path: Path, event: str) -> None:
    assert _held(tmp_path, held=False, event=event, target="dev") == 0
