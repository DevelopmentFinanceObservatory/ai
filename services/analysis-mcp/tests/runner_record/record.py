"""Record dfo-apis' runner answers for the requests these tests send.

    uv run --package analysis_mcp python services/analysis-mcp/tests/runner_record/record.py \\
        <dfo-apis checkout> <scratch dir>

The dfo-apis checkout is a clean tree at the commit the package's pyproject pins
`dfo-analysis-engine` at (`git worktree add --detach <path> <commit>`), since the
fixture names that commit and `test_fixtures` refuses any other. Before recording,
sync it from its root with
`uv sync --frozen --extra engine --extra eval --extra datasets --extra graph`
and export `SEARCH_GRAPH_BASE=https://graph.offline.invalid`, which dfo-apis'
search config needs to import.

Each run starts with empty staged replies. Tests may use the committed
examples for their own setup, but no replay uses them as recorded answers.
The fixture is replaced only after a successful final round. Use a distinct
`--fixture` output when recording a subset of the tests. Each round runs the analysis-mcp tests with
`RUNNER_RECORD` set, so each request with no recorded answer is written with the
frames its roots name (`runner_replay`). The round's new requests join the accumulated ones in the
scratch dir, `answer.py` answers every one of them in the dfo-apis checkout, and
the answers are staged with the checkout's revision and selected-code setting. A request that needs the
answer to an earlier one, such as a call on the frame a call returned, is first
sent in a later round, so rounds run until one sends no new request.

Another suite records its own replies with `--package`, `--fixture` and the
test paths to run, as the harness does:

    uv run --package harness python services/analysis-mcp/tests/runner_record/record.py \\
        <dfo-apis checkout> <scratch dir> --package harness \\
        --fixture services/harness/tests/fixtures/runner_replies.json services/harness/tests

Sync this workspace with `uv sync --frozen --all-packages` first. The harness tests
take their database from `testkit.postgres`, whose fixture needs pytest-xdist, a
dependency of the workspace root alone. After `uv sync --package harness` every test
that uses the database fails at setup.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__:
    from .pins import engine_pin
else:
    from pins import engine_pin

_TESTS = Path(__file__).resolve().parents[1]
_WORKSPACE = _TESTS.parents[2]
_FIXTURE = _TESTS / "fixtures" / "runner_replies.json"
_ANSWER = Path(__file__).resolve().with_name("answer.py")
_MAX_ROUNDS = 20
# `runner_replay.RECORDED_WITH`: this script runs outside the test package.
_RECORDED_WITH = "recorded_with"


@dataclass(frozen=True, kw_only=True)
class _Suite:
    """What a round runs, and where its answers go."""

    package: str
    fixture: Path
    tests: tuple[str, ...]
    workers: int


def _revisions(apis: Path) -> dict[str, object]:
    """Return the clean dfo-apis revision that supplies both engine and contract."""
    if subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=apis,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip():
        raise SystemExit(f"{apis} has uncommitted changes; record from a clean checkout")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=apis, check=True, capture_output=True, text=True
    ).stdout.strip()
    expected = engine_pin()
    if commit != expected:
        raise SystemExit(f"{apis} is at {commit}, expected {expected}")
    return {"dfo_apis": commit, "sum_selected_codes": False}


def _write(fixture: Path, revisions: Mapping[str, object], answers: Mapping[str, Any]) -> None:
    replies = {_RECORDED_WITH: dict(revisions), **dict(sorted(answers.items()))}
    with tempfile.NamedTemporaryFile(dir=fixture.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(json.dumps(replies, indent=2) + "\n")
        temporary.replace(fixture)
    finally:
        temporary.unlink(missing_ok=True)


def _round(apis: Path, scratch: Path, suite: _Suite, revisions: Mapping[str, object]) -> int:
    """One round; the number of requests it added."""
    recorded = scratch / "record.json"
    for stale in scratch.glob("record.json*"):
        stale.unlink()
    spread = ["-n", str(suite.workers)] if suite.workers else []
    staged = scratch / "replies.json"
    result = subprocess.run(
        [
            "uv",
            "run",
            "--package",
            suite.package,
            "pytest",
            *suite.tests,
            *spread,
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=_WORKSPACE,
        # pytest-xdist workers must collect parameters in one order.
        env={
            **os.environ,
            "RUNNER_RECORD": str(recorded),
            "RUNNER_STAGED_REPLIES": str(staged),
            "RUNNER_RECORD_PACKAGE": suite.package,
            "PYTHONHASHSEED": "0",
        },
        check=False,
        capture_output=True,
    )
    written: dict[str, Any] = {}
    for part in sorted(scratch.glob("record.json*")):
        written.update(json.loads(part.read_text()))
    accumulated_path = scratch / "requests.json"
    accumulated = json.loads(accumulated_path.read_text()) if accumulated_path.exists() else {}
    number = 1 + max((entry["round"] for entry in accumulated.values()), default=0)
    new = {key: entry for key, entry in written.items() if key not in accumulated}
    # Unrecorded requests make tests fail until the next round. Collection,
    # usage and internal errors can never be repaired by adding answers.
    if result.returncode not in (0, 1) or (result.returncode and not new):
        sys.stderr.buffer.write(result.stdout + result.stderr)
        raise SystemExit(f"pytest exited {result.returncode}. Keeping the previous fixture.")
    if not new:
        if not accumulated:
            raise SystemExit("No requests recorded. Keeping the previous fixture.")
        answers = json.loads(staged.read_text())
        answers.pop(_RECORDED_WITH)
        if answers.keys() != accumulated.keys():
            raise SystemExit("Incomplete runner replies. Keeping the previous fixture.")
        _write(suite.fixture, revisions, answers)
        return 0
    for entry in new.values():
        entry["round"] = number
    accumulated.update(new)
    accumulated_path.write_text(json.dumps(accumulated))
    subprocess.run(
        ["uv", "run", "--no-sync", "python", str(_ANSWER), str(accumulated_path), str(staged)],
        cwd=apis,
        env={**os.environ, "PYTHONPATH": "."},
        check=True,
    )
    _write(staged, revisions, json.loads(staged.read_text()))
    return len(new)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("apis", type=Path, help="a dfo-apis checkout")
    parser.add_argument("scratch", type=Path, help="where the rounds keep their requests")
    parser.add_argument("tests", nargs="*", default=[str(_TESTS)], help="the test paths to run")
    parser.add_argument("--package", default="analysis_mcp", help="the package to run them in")
    parser.add_argument("--fixture", type=Path, default=_FIXTURE, help="the replies to write")
    parser.add_argument(
        "--workers", type=int, default=0, help="pytest-xdist workers per round, none when 0"
    )
    args = parser.parse_args()
    apis, scratch = args.apis.resolve(), args.scratch.resolve()
    suite = _Suite(
        package=args.package,
        fixture=(_WORKSPACE / args.fixture).resolve(),
        tests=tuple(args.tests),
        workers=args.workers,
    )
    if suite.fixture.parent == scratch and (
        suite.fixture.name in {"requests.json", "replies.json"}
        or suite.fixture.name.startswith("record.json")
    ):
        parser.error("--fixture overlaps the recorder's scratch files")
    revisions = _revisions(apis)
    subprocess.run(
        ["uv", "run", "--no-sync", "python", str(_ANSWER.with_name("check_renderings.py"))],
        cwd=apis,
        env={**os.environ, "PYTHONPATH": "."},
        check=True,
    )
    scratch.mkdir(parents=True, exist_ok=True)
    # Every reply is recorded afresh: a request an old reply answers would be sent
    # with no new answer, and keep a reply dfo-apis no longer gives.
    for stale in ("requests.json", "replies.json"):
        (scratch / stale).unlink(missing_ok=True)
    _write(scratch / "replies.json", revisions, {})
    for number in range(1, _MAX_ROUNDS + 1):
        added = _round(apis, scratch, suite, revisions)
        print(f"round {number}: {added} new request(s)")
        if added == 0:
            return
    raise SystemExit(f"requests still new after {_MAX_ROUNDS} rounds")


if __name__ == "__main__":
    main()
