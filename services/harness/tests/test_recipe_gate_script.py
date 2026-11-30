"""`.github/scripts/recipe_gate.sh`, run with `gcloud` stubbed on PATH: the command it executes
dfo-apis' reference gate job with, and the exit status it derives from that execution."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / ".github" / "scripts" / "recipe_gate.sh"

# `run services describe` fails, so the script cannot read what serves and runs the gate; every
# other call is logged one argv per line and exits with $STUB_RC.
_GCLOUD = """#!/usr/bin/env bash
if [ "$1 $2 $3" = "run services describe" ]; then exit 1; fi
printf '%q ' "$@" >> "$STUB_LOG"
echo >> "$STUB_LOG"
exit "${STUB_RC:-0}"
"""


def _run(tmp_path: Path, *, stub_rc: int = 0, **env: str) -> tuple[int, list[list[str]], str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    gcloud = bin_dir / "gcloud"
    gcloud.write_text(_GCLOUD)
    gcloud.chmod(0o755)
    log = tmp_path / "gcloud.log"
    log.write_text("")
    base = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "STUB_LOG": str(log),
        "STUB_RC": str(stub_rc),
        "ENVIRONMENT": "dev",
        "TARGET_LEVEL": "2",
        "SERVICE_AI": "dfo-dev-ai",
        "REGION": "northamerica-northeast1",
        "PROJECT_ID": "dev-fin-observatory",
        "JOB_DATASETS_REFERENCE_GATE": "dfo-dev-datasets-reference-gate",
    }
    done = subprocess.run(
        ["bash", str(_SCRIPT)],
        env={**base, **env},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    calls = [shlex.split(line) for line in log.read_text().splitlines() if line.strip()]
    return done.returncode, calls, done.stdout


@pytest.mark.parametrize(("stub_rc", "code"), [(0, 0), (1, 1)], ids=["job-passes", "job-fails"])
def test_a_crossing_executes_the_gate_job_without_an_override(
    tmp_path: Path, stub_rc: int, code: int
):
    returned, calls, _ = _run(tmp_path, stub_rc=stub_rc)

    # The job holds its command and exceptions, so the execution names nothing else: an
    # `--args` or `--update-env-vars` would need run.jobs.runWithOverrides, which the deployer
    # does not hold.
    assert calls == [
        [
            "run",
            "jobs",
            "execute",
            "dfo-dev-datasets-reference-gate",
            "--region=northamerica-northeast1",
            "--project=dev-fin-observatory",
            "--wait",
        ]
    ]
    assert returned == code


def test_a_missing_job_variable_refuses_before_any_execution(tmp_path: Path):
    returned, calls, out = _run(tmp_path, JOB_DATASETS_REFERENCE_GATE="")

    assert (returned, calls) == (1, [])
    assert "::error::" in out


@pytest.mark.parametrize(
    ("level", "code", "executions"),
    [("1", 0, 0), ("2", 0, 1), ("3", 1, 0)],
    ids=["replays-both-versions", "replays-version-2-alone", "newer-floor"],
)
def test_the_gate_job_runs_for_level_2_alone_and_a_higher_level_refuses(
    tmp_path: Path, level: str, code: int, executions: int
):
    """Level 1 crosses nothing, level 2 waits on the job, and a higher level fails without
    executing it, since the job proves the version 2 floor alone."""
    returned, calls, out = _run(tmp_path, TARGET_LEVEL=level)

    assert (returned, len(calls)) == (code, executions)
    assert ("::error::" in out) == (code == 1)
