"""`.github/scripts/move_maintenance_jobs.sh`, run with `gcloud` stubbed on PATH: which Cloud
Run Jobs a deploy points at its image."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / ".github" / "scripts" / "move_maintenance_jobs.sh"
_RESTORE = "services/harness/src/harness/db/conversion_restore.py"
_IMAGE = "europe-west1-docker.pkg.dev/project/repo/dfo-ai:" + "a" * 40

# Logs each call, and fails for a job absent from $STUB_JOBS, as gcloud does.
_GCLOUD = """#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
[ "$1 $2 $3" = "run jobs update" ] || exit 1
case " $STUB_JOBS " in *" $4 "*) ;; *) exit 1 ;; esac
"""


@pytest.mark.parametrize(
    ("named", "existing", "restore", "status", "asked"),
    [
        pytest.param("a-restore b-rewrite", "a-restore b-rewrite", True, 0, 2, id="every-job"),
        pytest.param("", "a-restore", True, 0, 0, id="variable-not-set"),
        pytest.param("a-restore", "a-restore", False, 0, 0, id="commit-without-the-module"),
        pytest.param("a-restore b-rewrite", "b-rewrite", True, 1, 1, id="job-missing"),
    ],
)
def test_a_deploy_moves_each_named_job_or_fails(
    tmp_path: Path, named: str, existing: str, restore: bool, status: int, asked: int
) -> None:
    """Every named job moves to the image. With none named, or on a commit without the
    restore, whose jobs must keep the image that has it, no call is made. A named job that
    does not exist fails the run."""
    gcloud = tmp_path / "bin" / "gcloud"
    gcloud.parent.mkdir()
    gcloud.write_text(_GCLOUD)
    gcloud.chmod(0o755)
    log = tmp_path / "gcloud.log"
    log.touch()
    checkout = tmp_path / "checkout"
    (checkout / _RESTORE).parent.mkdir(parents=True)
    if restore:
        (checkout / _RESTORE).touch()

    done = subprocess.run(
        ["bash", str(_SCRIPT)],
        cwd=checkout,
        env={
            "PATH": f"{gcloud.parent}{os.pathsep}{os.environ['PATH']}",
            "STUB_LOG": str(log),
            "STUB_JOBS": existing,
            "JOBS": named,
            "IMAGE": _IMAGE,
            "REGION": "europe-west1",
            "PROJECT_ID": "project",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert done.returncode == status, done.stderr
    assert done.stdout.strip()
    assert log.read_text().splitlines() == [
        f"run jobs update {job} --image={_IMAGE} --region=europe-west1 --project=project --quiet"
        for job in named.split()[:asked]
    ]


def test_the_module_the_script_looks_for_is_in_this_checkout() -> None:
    """The script leaves the jobs alone on a commit without this file, so moving the module
    must move the path there too."""
    assert (_ROOT / _RESTORE).is_file()
    assert _RESTORE in _SCRIPT.read_text()
