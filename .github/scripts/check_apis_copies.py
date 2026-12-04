"""Fail when a fixture copied from dfo-apis differs from dfo-apis at the pinned rev.

    uv run python .github/scripts/check_apis_copies.py [--copy PATH]

The rev is the `rev=` of the dfo-analysis-engine git source in `uv.lock`. The copy's
`copied_from` key is a note about the copy and is left out of the comparison. A failed
fetch fails the check.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_COPY = _ROOT / "services/harness/tests/fixtures/chart_count_vectors.json"
_SOURCE_PATH = "tests/fixtures/chart_count_vectors.json"
_RAW = "https://raw.githubusercontent.com/DevelopmentFinanceObservatory/apis/{rev}/{path}"
_MISSING = "<absent>"
_REV = re.compile(r'name = "dfo-analysis-engine", git = "[^"]*[?&]rev=([0-9a-f]{40})"')


def pinned_rev(lock: Path) -> str:
    revs = set(_REV.findall(lock.read_text()))
    if len(revs) != 1:
        raise SystemExit(f"expected one dfo-analysis-engine rev in {lock}, found {sorted(revs)}")
    return revs.pop()


def first_difference(left: object, right: object, path: str = "$") -> str | None:
    if isinstance(left, dict) and isinstance(right, dict):
        pairs = {
            key: (left.get(key, _MISSING), right.get(key, _MISSING)) for key in sorted(left | right)
        }
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return f"{path}: length {len(left)} against {len(right)}"
        pairs = {f"[{i}]": pair for i, pair in enumerate(zip(left, right, strict=True))}
    elif left == right and type(left) is type(right):
        return None
    else:
        return f"{path}: {left!r} against {right!r}"
    for key, (a, b) in pairs.items():
        step = key if key.startswith("[") else f".{key}"
        if found := first_difference(a, b, path + step):
            return found
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copy", type=Path, default=_COPY, help="the copy to check")
    args = parser.parse_args()
    rev = pinned_rev(_ROOT / "uv.lock")
    url = _RAW.format(rev=rev, path=_SOURCE_PATH)
    try:
        with urllib.request.urlopen(url, timeout=30) as answer:
            upstream = json.load(answer)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        print(f"could not fetch {url}: {error}", file=sys.stderr)
        return 2
    copy = json.loads(args.copy.read_text())
    copy.pop("copied_from", None)
    upstream.pop("copied_from", None)
    if found := first_difference(upstream, copy):
        print(f"{args.copy} differs from dfo-apis at {rev}, first at {found}", file=sys.stderr)
        return 1
    print(f"{args.copy.name} matches dfo-apis at {rev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
