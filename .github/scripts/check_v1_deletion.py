"""Run the native service proof on the exact checkout produced by --write."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from remove_v1 import edit_readers

ROOT = Path(__file__).resolve().parents[2]
TESTS = {
    "test_native_mcp_boots_and_calculates",
    "test_wire_guard_rejects_a_v1_redirect",
    "test_native_transports_reject_v1_before_network[analysis]",
    "test_native_transports_reject_v1_before_network[presentation]",
}
SHARED = (
    "packages/common/tests/apis",
    "packages/common/tests/materialisation",
    "packages/common/tests/reading",
    "services/analysis-mcp/tests",
    "services/data-mcp/tests/upstream",
    "services/presentation-mcp/tests/test_component_credentials.py",
    "services/harness/tests/cards/rolling",
    "services/harness/tests/cards/charts",
    "services/harness/tests/public_mcp/tools/test_chart.py",
    "services/harness/tests/test_wiring.py",
    "services/harness/tests/test_v2_deletion.py",
)


def _paths(root: Path) -> list[Path]:
    folders = (root / "v1-folders.txt").read_text().splitlines()
    tests = (root / "v1-tests.txt").read_text().splitlines()
    paths = [Path(name) for name in folders + tests]
    if not folders or not tests or len(paths) != len(set(paths)):
        raise ValueError("Both manifests must name distinct paths")
    for path in paths:
        if (
            len(path.parts) < 4
            or path.parts[0] not in {"packages", "services"}
            or ".." in path.parts
            or (root / path).resolve() != root / path
        ):
            raise ValueError(f"Invalid deletion path: {path}")
        if path.as_posix() in folders:
            if path.parts[2] != "src" or path.name != "legacy":
                raise ValueError(f"Expected a legacy package: {path}")
        elif path.parts[2] != "tests" or not path.match("test_legacy_*.py"):
            raise ValueError(f"Expected a rollback test: {path}")
    return paths


def _copy_checkout(target: Path) -> None:
    names = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).split(b"\0")
    for name in filter(None, names):
        path = Path(os.fsdecode(name))
        source = ROOT / path
        if source.is_symlink():
            raise ValueError(f"Refusing a linked source: {path}")
        if source.is_file():
            destination = target / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


def _remove(root: Path) -> None:
    paths = _paths(root)
    missing = [path for path in paths if not (root / path).exists()]
    if len(missing) == len(paths):
        # A deletion PR already contains the result. Prove that tree as checked in.
        return
    if missing:
        raise ValueError(f"Partial deletion, missing {missing}")
    edit_readers(root, sys.executable)
    for path in paths:
        target = root / path
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    print(f"Removed {len(paths)} legacy packages and rollback tests", flush=True)


def _verify(target: Path, suite: str | None) -> None:
    inherited = {
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "PYTHONPATH",
        "PYTEST_ADDOPTS",
        "PYTEST_SHARD",
    }
    env = {key: value for key, value in os.environ.items() if key not in inherited}
    env.update(
        DFO_V1_DELETION_CHECK="1",
        V2_GRAPH_ENABLED="true",
        V2_PRESENTATION_ENABLED="true",
        V2_COMPONENTS_ENABLED="true",
        LIVE_REFRESH_PRINCIPAL="deletion-check-refresh",
    )

    def run(*args: str) -> None:
        subprocess.run(["uv", *args], cwd=target, env=env, check=True)

    run("sync", "--frozen", "--all-packages")
    if suite is not None:
        if suite == "browser":
            run("run", "--no-sync", "pytest", "-m", "browser")
        else:
            if shard := os.environ.get("PYTEST_SHARD"):
                env["PYTEST_SHARD"] = shard
            run("run", "--no-sync", "pytest", "-m", "not browser", "-n", "auto", "--durations=10")
        return
    sources = sorted(
        [target / "evals/src", *target.glob("services/*/src"), *target.glob("packages/*/src")]
    )
    run("run", "--no-sync", "ty", "check", *(str(path) for path in sources))
    run("run", "--no-sync", "python", ".github/scripts/import_sources.py")
    run("run", "--no-sync", "lint-imports")
    report = target / "deletion-results.xml"
    run("run", "--no-sync", "pytest", "-q", "--junitxml", str(report), *SHARED)
    cases = ElementTree.parse(report).getroot().findall(".//testcase")
    passed = {case.get("name") for case in cases if not len(case)}
    if missing := TESTS - passed:
        raise RuntimeError(f"Native deletion checks did not pass: {sorted(missing)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--suite",
        choices=["browser", "shared"],
        help="Run the retained browser or non-browser suite. The shared suite honours PYTEST_SHARD.",
    )
    modes.add_argument("--write", action="store_true", help="Apply the recipe in a clean worktree")
    args = parser.parse_args()
    if args.write:
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
            raise RuntimeError("Use a clean worktree to prepare a deletion")
        for path in _paths(ROOT):
            ignored = subprocess.check_output(
                ["git", "ls-files", "--others", "--", str(path)], cwd=ROOT
            )
            if ignored:
                raise RuntimeError(f"Untracked files under {path}. Use a fresh checkout.")
        _remove(ROOT)
        return
    with TemporaryDirectory(prefix="ai-v1-deletion-") as temporary:
        target = Path(temporary).resolve()
        _copy_checkout(target)
        _remove(target)
        _verify(target, args.suite)


if __name__ == "__main__":
    main()
