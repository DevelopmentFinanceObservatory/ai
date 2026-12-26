"""Remove the v1 source packages in a disposable copy and exercise the native MCP stack."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
TEST_FILE = "services/harness/tests/test_v2_deletion.py"
TESTS = {"test_native_mcp_boots_and_calculates", "test_wire_guard_rejects_a_v1_redirect"}


def _paths() -> list[Path]:
    listed = (ROOT / "v1-folders.txt").read_text().splitlines()
    paths = [Path(name) for name in listed]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("v1-folders.txt must name distinct source directories")
    for path in paths:
        if (
            len(path.parts) < 4
            or path.parts[0] not in {"packages", "services"}
            or path.parts[2] != "src"
            or path.name != "legacy"
            or ".." in path.parts
            or (ROOT / path).resolve() != ROOT / path
            or not (ROOT / path).is_dir()
        ):
            raise ValueError(f"Invalid v1 source directory: {path}")
    return paths


def _copy_checkout(target: Path) -> None:
    names = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).split(b"\0")
    for name in filter(None, names):
        path = Path(os.fsdecode(name))
        source = ROOT / path
        if source.is_file() or source.is_symlink():
            destination = target / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination, follow_symlinks=False)


def main() -> None:
    paths = _paths()
    with TemporaryDirectory(prefix="ai-v1-deletion-") as temporary:
        target = Path(temporary).resolve()
        _copy_checkout(target)
        for path in paths:
            shutil.rmtree(target / path)
            print(f"Removed {path}", flush=True)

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
        subprocess.run(
            ["uv", "sync", "--frozen", "--all-packages"], cwd=target, env=env, check=True
        )
        report = target / "deletion-results.xml"
        subprocess.run(
            ["uv", "run", "--no-sync", "pytest", "-q", "--junitxml", str(report), TEST_FILE],
            cwd=target,
            env=env,
            check=True,
        )
        cases = ElementTree.parse(report).getroot().findall(".//testcase")
        passed = {case.get("name") for case in cases if not len(case)}
        if len(cases) != len(TESTS) or passed != TESTS:
            raise RuntimeError("The native deletion proof and its negative control must both pass")


if __name__ == "__main__":
    main()
