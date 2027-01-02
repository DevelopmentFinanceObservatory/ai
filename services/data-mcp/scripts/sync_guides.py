"""Vendor the public guides and the DFO FAQ from an exact, local official Git revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

_ORIGIN = "https://github.com/DevelopmentFinanceObservatory/skills.git"
_GUIDES = Path(__file__).resolve().parents[1] / "src/data_mcp/skills/guides"
_SEGMENT = r"[a-z0-9]+(?:-[a-z0-9]+)*"
_GUIDE = re.compile(rf"skills/{_SEGMENT}/(?:SKILL.md|(?:{_SEGMENT}/)*{_SEGMENT}\.md)")
_FAQ_PATH = "_internal/dfo-faq/SKILL.md"
_FAQ_SOURCE = "internal/skills/dfo-faq/SKILL.md"


def _git(source: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(source), *args])


def _content(source: Path, revision: str) -> dict[str, bytes]:
    origin = _git(source, "remote", "get-url", "origin").decode().strip()
    if origin not in {_ORIGIN, "git@github.com:DevelopmentFinanceObservatory/skills.git"}:
        raise ValueError(
            "the guide repository must use the official DevelopmentFinanceObservatory origin"
        )
    commit = _git(source, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    entries = _git(source, "ls-tree", "-r", "--name-only", commit, "--", "skills").decode()
    files = {
        source_path.removeprefix("skills/"): _git(source, "show", f"{commit}:{source_path}")
        for source_path in entries.splitlines()
        if _GUIDE.fullmatch(source_path)
    }
    if not any(path.endswith("/SKILL.md") for path in files):
        raise ValueError("the revision contains no public skills")
    files[_FAQ_PATH] = _git(source, "show", f"{commit}:{_FAQ_SOURCE}")
    files["LICENSE"] = _git(source, "show", f"{commit}:LICENSE")
    index = {
        "source": _ORIGIN,
        "revision": commit,
        "files": {path: hashlib.sha256(body).hexdigest() for path, body in sorted(files.items())},
    }
    files["UPSTREAM.json"] = (json.dumps(index, indent=2) + "\n").encode()
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Local checkout of DevelopmentFinanceObservatory/skills"
    )
    parser.add_argument("revision", help="Exact guide revision or a local remote-tracking ref")
    parser.add_argument("--check", action="store_true", help="Check bytes without writing")
    args = parser.parse_args()
    expected = _content(args.source, args.revision)
    held = {
        path.relative_to(_GUIDES).as_posix(): path.read_bytes()
        for path in _GUIDES.rglob("*")
        if path.is_file()
    }
    if args.check:
        if held != expected:
            parser.error("the bundled guides differ from the selected revision")
        return
    for name in set(held) - expected.keys():
        if name not in {"LICENSE", _FAQ_PATH} and not _GUIDE.fullmatch(f"skills/{name}"):
            parser.error(f"unexpected file in the bundle: {name}")
        (_GUIDES / name).unlink()
    for name, body in expected.items():
        path = _GUIDES / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)


if __name__ == "__main__":
    main()
