"""`.github/scripts/recipe_gate.sh`, run with `gcloud` and `docker` stubbed on PATH: the command
it executes dfo-apis' reference gate job with, the exit status it derives from that execution,
and how it reads the recipe reader level of each revision the service's traffic split serves."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / ".github" / "scripts" / "recipe_gate.sh"

# `run services describe` prints $STUB_DIR/service.json, and fails when it is absent;
# `run revisions describe REV` prints the image in $STUB_DIR/revisions/REV, and fails when it
# is absent. Every other call is logged one argv per line and exits with $STUB_RC.
_GCLOUD = """#!/usr/bin/env bash
if [ "$1 $2 $3" = "run services describe" ]; then
  exec cat "$STUB_DIR/service.json" 2>/dev/null
fi
if [ "$1 $2 $3" = "run revisions describe" ]; then
  exec cat "$STUB_DIR/revisions/$4" 2>/dev/null
fi
printf '%q ' "$@" >> "$STUB_LOG"
echo >> "$STUB_LOG"
exit "${STUB_RC:-0}"
"""

# `buildx imagetools inspect IMAGE` prints the labels JSON in $STUB_DIR/labels/<IMAGE with `/`
# and `:` as `_`>, and fails when it is absent.
_DOCKER = """#!/usr/bin/env bash
name="$(printf '%s' "$4" | tr '/:@' '___')"
exec cat "$STUB_DIR/labels/$name" 2>/dev/null
"""

_LABEL = "org.developmentfinance.ai.recipe-reader-version"


def _serving(
    tmp_path: Path,
    traffic: list[dict[str, Any]] | None,
    images: dict[str, str],
    labels: dict[str, dict[str, str] | None],
) -> None:
    """Write what the stubs answer: a service whose `status.traffic` is `traffic` (no
    `traffic` member when `None`), each revision's image, and each image's labels (an
    image whose labels are `None` cannot be inspected)."""
    status = {} if traffic is None else {"traffic": traffic}
    (tmp_path / "service.json").write_text(json.dumps({"status": status}))
    (tmp_path / "revisions").mkdir()
    for revision, image in images.items():
        (tmp_path / "revisions" / revision).write_text(image + "\n")
    (tmp_path / "labels").mkdir()
    for image, held in labels.items():
        if held is not None:
            name = image.replace("/", "_").replace(":", "_").replace("@", "_")
            (tmp_path / "labels" / name).write_text(json.dumps(held))


def _run(tmp_path: Path, *, stub_rc: int = 0, **env: str) -> tuple[int, list[list[str]], str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in (("gcloud", _GCLOUD), ("docker", _DOCKER)):
        stub = bin_dir / name
        stub.write_text(body)
        stub.chmod(0o755)
    log = tmp_path / "gcloud.log"
    log.write_text("")
    base = {
        "STUB_DIR": str(tmp_path),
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
    ids=["replays-version-1-alone", "replays-version-2-alone", "newer-floor"],
)
def test_the_gate_job_runs_for_level_2_alone_and_a_higher_level_refuses(
    tmp_path: Path, level: str, code: int, executions: int
):
    """Level 1 before the cutover crosses nothing, level 2 waits on the job, and a higher
    level fails without executing it, since the job proves the version 2 floor alone."""
    _serving(tmp_path, [{"revisionName": "ai-00001", "percent": 100}], _IMAGES, _LABELS)

    returned, calls, out = _run(tmp_path, TARGET_LEVEL=level)

    assert (returned, len(calls)) == (code, executions)
    assert ("::error::" in out) == (code == 1)


_OLD = "registry/dfo-ai@sha256:old"
_NEW = "registry/dfo-ai@sha256:new"
_UNLABELLED = "registry/dfo-ai@sha256:unlabelled"
_IMAGES = {"ai-00001": _OLD, "ai-00002": _NEW, "ai-00003": _UNLABELLED}
_LABELS: dict[str, dict[str, str] | None] = {
    _OLD: {_LABEL: "1"},
    _NEW: {_LABEL: "2"},
    _UNLABELLED: {},
}


@pytest.mark.parametrize(
    ("traffic", "labels", "executions"),
    [
        pytest.param([{"revisionName": "ai-00002", "percent": 100}], _LABELS, 0, id="cut-over"),
        pytest.param(
            [
                {"revisionName": "ai-00002", "percent": 100, "latestRevision": True},
                {"revisionName": "ai-00002", "percent": 0, "tag": "canary"},
                {"revisionName": "ai-00001", "percent": 0, "tag": "old"},
            ],
            _LABELS,
            0,
            id="unserving-revisions-ignored",
        ),
        pytest.param(
            [
                {"revisionName": "ai-00002", "percent": 90, "latestRevision": True},
                {"revisionName": "ai-00001", "percent": 10},
            ],
            _LABELS,
            1,
            id="mixed-traffic",
        ),
        pytest.param(
            [{"revisionName": "ai-00003", "percent": 100}], _LABELS, 1, id="missing-label"
        ),
        pytest.param(
            [{"revisionName": "ai-00002", "percent": 100}],
            {**_LABELS, _NEW: None},
            1,
            id="image-unreadable",
        ),
        pytest.param(
            [{"revisionName": "ai-00009", "percent": 100}], _LABELS, 1, id="revision-unreadable"
        ),
        pytest.param([], _LABELS, 1, id="no-serving-revision"),
    ],
)
def test_the_gate_job_is_skipped_only_when_every_serving_revision_reads_level_2(
    tmp_path: Path,
    traffic: list[dict[str, Any]],
    labels: dict[str, dict[str, str] | None],
    executions: int,
):
    """Each revision the traffic split serves is read for its own image's label. An image
    with no label reads level 1, as every image built before the label does, and one that
    cannot be read counts as not cut over, so the gate job runs."""
    _serving(tmp_path, traffic, _IMAGES, labels)

    returned, calls, _ = _run(tmp_path)

    assert (returned, len(calls)) == (0, executions)
    assert all(call[:3] == ["run", "jobs", "execute"] for call in calls)


def test_a_service_that_describes_no_traffic_split_refuses_without_the_gate_job(
    tmp_path: Path,
):
    _serving(tmp_path, None, _IMAGES, _LABELS)

    returned, calls, out = _run(tmp_path)

    assert (returned, calls) == (1, [])
    assert "::error::" in out


@pytest.mark.parametrize(
    ("traffic", "labels", "code"),
    [
        pytest.param(
            [{"revisionName": "ai-00001", "percent": 100}], _LABELS, 0, id="before-the-cutover"
        ),
        pytest.param(
            [{"revisionName": "ai-00003", "percent": 100}], _LABELS, 0, id="unlabelled-reads-1"
        ),
        pytest.param(
            [{"revisionName": "ai-00002", "percent": 100}], _LABELS, 1, id="cut-over-rollback"
        ),
        pytest.param(
            [
                {"revisionName": "ai-00001", "percent": 90},
                {"revisionName": "ai-00002", "percent": 10},
            ],
            _LABELS,
            1,
            id="mid-cutover-rollback",
        ),
        pytest.param(
            [{"revisionName": "ai-00002", "percent": 100}],
            {**_LABELS, _NEW: None},
            1,
            id="image-unreadable",
        ),
        pytest.param(None, _LABELS, 1, id="no-traffic-split"),
    ],
)
def test_a_level_1_image_is_refused_once_any_serving_image_reads_level_2(
    tmp_path: Path,
    traffic: list[dict[str, Any]] | None,
    labels: dict[str, dict[str, str] | None],
    code: int,
):
    """A level 1 image deployed where a level 2 image serves is a rollback that would
    refuse every migrated recipe, and one deployed where the levels cannot be read may
    be. Either refuses, naming the override, and runs no gate job."""
    _serving(tmp_path, traffic, _IMAGES, labels)

    returned, calls, out = _run(tmp_path, TARGET_LEVEL="1")

    assert (returned, calls) == (code, [])
    assert ("::error::" in out and "recipe_gate_override" in out) == (code == 1)


def test_the_override_lets_a_level_1_rollback_through(tmp_path: Path):
    _serving(tmp_path, [{"revisionName": "ai-00002", "percent": 100}], _IMAGES, _LABELS)

    returned, calls, out = _run(tmp_path, TARGET_LEVEL="1", OVERRIDE="dev")

    assert (returned, calls) == (0, [])
    assert "::warning::" in out
