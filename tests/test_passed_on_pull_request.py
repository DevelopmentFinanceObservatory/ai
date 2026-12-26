"""When a push to v2 may skip ci.yml: the lookup in
`.github/scripts/passed_on_pull_request.py`, run with `gh` stubbed on PATH, and the job
conditions in deploy-v2.yml that read its answer."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / ".github" / "scripts" / "passed_on_pull_request.py"
_WORKFLOW = _ROOT / ".github" / "workflows" / "deploy-v2.yml"

# Answers `gh api PATH` from the JSON file $STUB_ANSWERS, and fails on a path it lacks.
_GH = f"""#!{sys.executable}
import json, os, sys
answers = json.load(open(os.environ["STUB_ANSWERS"]))
if sys.argv[1] != "api" or sys.argv[2] not in answers:
    sys.exit("HTTP 404")
answer = answers[sys.argv[2]]
print(answer if isinstance(answer, str) else json.dumps(answer))
"""

_PULLS = "repos/o/r/commits/pushed/pulls?per_page=100"
_PUSHED = "repos/o/r/commits/pushed"
_HEAD = "repos/o/r/commits/head"
_COMPARE = "repos/o/r/compare/before...head"
_SHARING = "repos/o/r/commits/head/pulls?per_page=100"
_RUNS = "repos/o/r/actions/workflows/ci.yml/runs?head_sha=head&event=pull_request&per_page=100"


def _run(number: int, conclusion: str | None = "success", *, days: float = 1) -> dict[str, Any]:
    created = datetime.now(UTC) - timedelta(days=days)
    return {
        "id": number,
        "run_number": number,
        "status": "completed" if conclusion else "in_progress",
        "conclusion": conclusion,
        "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _pull(**changes: Any) -> dict[str, Any]:
    return {
        "number": 7,
        "merged_at": "2026-01-01T00:00:00Z",
        "merge_commit_sha": "pushed",
        "base": {"ref": "v2"},
        "head": {"sha": "head"},
        **changes,
    }


def _answers() -> dict[str, Any]:
    """A pull request level with v2 whose newest run passed."""
    return {
        _PULLS: [_pull(), _pull(number=6, merge_commit_sha="before")],
        _PUSHED: {"commit": {"tree": {"sha": "tree"}}, "parents": [{"sha": "before"}]},
        _HEAD: {"commit": {"tree": {"sha": "tree"}}},
        _COMPARE: {"behind_by": 0},
        _SHARING: [_pull(), _pull(number=6, head={"sha": "earlier"})],
        _RUNS: {"workflow_runs": [_run(2), _run(1, "failure")]},
    }


def _lookup(tmp_path: Path, answers: dict[str, Any]) -> str:
    stub = tmp_path / "gh"
    stub.write_text(_GH)
    stub.chmod(0o755)
    (tmp_path / "answers.json").write_text(json.dumps(answers))
    output = tmp_path / "output"
    subprocess.run(
        [sys.executable, str(_SCRIPT)],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "STUB_ANSWERS": str(tmp_path / "answers.json"),
            "GITHUB_REPOSITORY": "o/r",
            "GITHUB_SHA": "pushed",
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
    )
    return output.read_text()


def test_a_tree_that_passed_on_its_pull_request_skips_ci(tmp_path: Path) -> None:
    assert _lookup(tmp_path, _answers()) == "passed=true\n"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({_PULLS: []}, id="direct push"),
        pytest.param({_PULLS: [_pull(merged_at=None)]}, id="unmerged"),
        pytest.param({_PULLS: [_pull(merge_commit_sha="other")]}, id="merged as another commit"),
        pytest.param({_PULLS: [_pull(base={"ref": "dev"})]}, id="another base"),
        pytest.param({_PULLS: [_pull(), _pull(number=8)]}, id="two pull requests"),
        pytest.param({_HEAD: {"commit": {"tree": {"sha": "other"}}}}, id="another tree"),
        pytest.param({_COMPARE: {"behind_by": 1}}, id="head behind v2"),
        pytest.param({_SHARING: [_pull(), _pull(number=8)]}, id="shared head"),
        pytest.param({_RUNS: {"workflow_runs": []}}, id="no run"),
        pytest.param({_RUNS: {"workflow_runs": [_run(1), _run(2, "failure")]}}, id="failed"),
        pytest.param({_RUNS: {"workflow_runs": [_run(1), _run(2, "cancelled")]}}, id="cancelled"),
        pytest.param({_RUNS: {"workflow_runs": [_run(1), _run(2, "skipped")]}}, id="skipped"),
        pytest.param({_RUNS: {"workflow_runs": [_run(1), _run(2, None)]}}, id="still running"),
        pytest.param({_RUNS: {"workflow_runs": [_run(1, days=7.01)]}}, id="too old"),
    ],
)
def test_a_doubt_runs_ci(tmp_path: Path, change: dict[str, Any]) -> None:
    assert _lookup(tmp_path, _answers() | change) == "passed=false\n"


@pytest.mark.parametrize("path", [_PULLS, _PUSHED, _HEAD, _COMPARE, _SHARING, _RUNS])
@pytest.mark.parametrize("answer", [None, "not json", {"message": "error"}])
def test_a_failed_or_unreadable_answer_runs_ci(tmp_path: Path, path: str, answer: Any) -> None:
    """None stands for a call that fails."""
    answers = _answers()
    del answers[path]
    if answer is not None:
        answers[path] = answer
    assert _lookup(tmp_path, answers) == "passed=false\n"


def _condition(job: str) -> Callable[[dict[str, str]], bool]:
    """The job's `if` as a function of the contexts it reads, in a run nobody cancelled. A
    context the test leaves out raises KeyError."""
    text = yaml.safe_load(_WORKFLOW.read_text())["jobs"][job]["if"]
    text = text.removeprefix("${{").removesuffix("}}").replace("!cancelled()", "True")
    text = re.sub(r"\b(?:needs|vars|github)\.[\w.-]+", lambda name: f"at[{name[0]!r}]", text)
    text = text.replace("&&", " and ").replace("||", " or ").replace("!(", "not (")
    return lambda at: bool(eval(text.strip(), {"at": at, "__builtins__": {}}))


_RESULTS = ("success", "failure", "cancelled", "skipped")
# The lookup job's result and output, and whether together they say the tree passed.
_LOOKUPS = [
    ("success", "true", True),
    ("success", "false", False),
    ("success", "", False),
    ("failure", "true", False),
    ("cancelled", "", False),
]


@pytest.mark.parametrize(("result", "passed", "proved"), _LOOKUPS)
def test_ci_runs_unless_the_lookup_proved_the_tree(result: str, passed: str, proved: bool) -> None:
    at = {"needs.tested.result": result, "needs.tested.outputs.passed": passed}
    assert _condition("ci")(at) is not proved


@pytest.mark.parametrize("ci", _RESULTS)
@pytest.mark.parametrize(("result", "passed", "proved"), _LOOKUPS)
def test_the_deploy_needs_a_passed_ci_or_a_proved_tree(
    ci: str, result: str, passed: str, proved: bool
) -> None:
    at = {
        "vars.DEPLOY_V2": "true",
        "github.ref": "refs/heads/v2",
        "needs.outside-tree.result": "success",
        "needs.ci.result": ci,
        "needs.tested.result": result,
        "needs.tested.outputs.passed": passed,
    }
    deploys = _condition("deploy")
    assert deploys(at) is (ci == "success" or (ci == "skipped" and proved))
    for outside in ("failure", "cancelled", "skipped"):
        assert not deploys(at | {"needs.outside-tree.result": outside})
    assert not deploys(at | {"vars.DEPLOY_V2": ""})
    assert not deploys(at | {"github.ref": "refs/heads/other"})
