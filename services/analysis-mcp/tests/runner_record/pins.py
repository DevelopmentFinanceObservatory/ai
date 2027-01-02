"""Verify the analysis engine and contract sources used by recordings and installs."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

WORKSPACE = Path(__file__).resolve().parents[4]
API_REPO = "https://github.com/DevelopmentFinanceObservatory/apis.git"
API_PACKAGES = {
    "dfo-analysis-engine": "packages/dfo-analysis-engine",
    "dfo-spec-kit": "packages/spec-kit",
    "dfo-spec-kit-frame-grammar": "packages/frame-grammar",
    "dfo-spec-kit-client-contract": "packages/client-contract",
}


def apis_pins(pyproject: Path) -> set[str]:
    """Collect API pins, rejecting an unexpected source or package directory."""
    project = tomllib.loads(pyproject.read_text())
    sources = {
        canonicalize_name(name): source
        for name, source in project.get("tool", {}).get("uv", {}).get("sources", {}).items()
    }
    names = {canonicalize_name(Requirement(d).name) for d in project["project"]["dependencies"]}
    pins = set()
    for name in sorted(names | sources.keys()):
        if name != "dfo-analysis-engine" and not name.startswith("dfo-spec-kit"):
            continue
        source = sources.get(name)
        if (
            name not in API_PACKAGES
            or not isinstance(source, dict)
            or source.get("git") != API_REPO
            or source.get("subdirectory") != API_PACKAGES[name]
            or not re.fullmatch("[0-9a-f]{40}", source.get("rev", ""))
        ):
            raise ValueError(
                f"{pyproject}: {name} must come from its pinned directory in {API_REPO}"
            )
        pins.add(source["rev"])
    return pins


def check_lock(lock: Path, revision: str) -> None:
    """Check both the requested revision and the commit uv actually installs."""
    seen = set()
    for package in tomllib.loads(lock.read_text())["package"]:
        name = canonicalize_name(package["name"])
        if name not in API_PACKAGES:
            continue
        url = urlsplit(package["source"].get("git", ""))
        if (
            name in seen
            or url._replace(query="", fragment="").geturl() != API_REPO
            or parse_qs(url.query, keep_blank_values=True)
            != {"subdirectory": [API_PACKAGES[name]], "rev": [revision]}
            or url.fragment != revision
        ):
            raise ValueError(
                f"{lock}: expected {name} from {API_REPO}/{API_PACKAGES[name]} at {revision}"
            )
        seen.add(name)
    if missing := API_PACKAGES.keys() - seen:
        raise ValueError(f"{lock}: missing packages {sorted(missing)}")


def engine_pin(workspace: Path = WORKSPACE) -> str:
    """Return the one revision shared by every member and the frozen install."""
    manifest = workspace / "pyproject.toml"
    members = tomllib.loads(manifest.read_text())["tool"]["uv"]["workspace"]["members"]
    pins = apis_pins(manifest)
    for pattern in members:
        for project in workspace.glob(f"{pattern}/pyproject.toml"):
            pins.update(apis_pins(project))
    if len(pins) != 1:
        raise ValueError(f"Expected a single API revision, found {sorted(pins)}")
    revision = pins.pop()
    check_lock(workspace / "uv.lock", revision)
    return revision


if __name__ == "__main__":
    print(engine_pin())
