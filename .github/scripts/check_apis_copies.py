"""Fail when a file copied from dfo-apis differs from dfo-apis at the pinned rev.

    uv run python .github/scripts/check_apis_copies.py

Both OpenAPI snapshots and the scenario answers use the exact API revision in
`contract-v2/SOURCE`. The identity schemas, vectors, and counts use the engine revision from
`uv.lock`. The count vectors' `copied_from` note is excluded from the comparison.
Pass `--apis-checkout` to read the pinned commits from a local API checkout. By default,
read from the official repository. A missing file or commit fails the check.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_ANSWERS = "services/harness/tests/fixtures/answers_v2"
_IDENTITY = "packages/testkit/src/testkit/identity_v2"
_OPENAPI = "services/data-mcp/tests/contract-v2"
_CONTRACT_COPIES = {
    f"{_OPENAPI}/openapi.strict.json": "contract/v2/openapi.strict.json",
    f"{_OPENAPI}/openapi.json": "src/dfo_apis/v2/openapi.json",
    **{
        str(answer.relative_to(_ROOT)): f"contract/client/scenarios-v2/{answer.name}"
        for answer in sorted((_ROOT / _ANSWERS).rglob("*.json"))
    },
}
_COUNT_VECTORS = "services/harness/tests/fixtures/chart_count_vectors.json"
_ENGINE_COPIES = {
    _COUNT_VECTORS: "tests/fixtures/chart_count_vectors.json",
    **{
        f"{_IDENTITY}/{name}": f"contract/identity-v2/{name}"
        for name in ("definition.schema.json", "derived.schema.json", "vectors.json")
    },
}
_RAW = "https://raw.githubusercontent.com/DevelopmentFinanceObservatory/apis/{rev}/{path}"
_MISSING = "<absent>"
_WAITS_S = (2, 5, 15)
_BUSY = range(500, 600)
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


def fetched(url: str) -> object:
    for wait in (*_WAITS_S, None):
        try:
            with urllib.request.urlopen(url, timeout=30) as answer:
                return json.load(answer)
        except (urllib.error.URLError, TimeoutError) as error:
            refused = isinstance(error, urllib.error.HTTPError) and error.code not in (429, *_BUSY)
            if wait is None or refused:
                raise
        time.sleep(wait)
    raise AssertionError("the last wait is None")


def check(rev: str, source: str, copy: str, *, checkout: Path | None) -> int:
    """0 when `copy` matches dfo-apis' `source` at `rev`, 1 when it differs and 2 when the
    source cannot be read."""
    location = (
        _RAW.format(rev=rev, path=source) if checkout is None else f"{checkout}@{rev}:{source}"
    )
    try:
        if checkout is None:
            upstream = fetched(location)
        else:
            upstream = json.loads(
                subprocess.check_output(["git", "show", f"{rev}:{source}"], cwd=checkout)
            )
    except (OSError, TimeoutError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        print(f"could not read {location}: {error}", file=sys.stderr)
        return 2
    held = json.loads((_ROOT / copy).read_text())
    if copy == _COUNT_VECTORS:
        for body in (held, upstream):
            if isinstance(body, dict):
                body.pop("copied_from", None)
    if found := first_difference(upstream, held):
        print(f"{copy} differs from dfo-apis at {rev}, first at {found}", file=sys.stderr)
        return 1
    print(f"{copy} matches dfo-apis at {rev}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apis-checkout", type=Path, help="Read from this local API checkout")
    args = parser.parse_args()
    snapshot_rev = (_ROOT / _OPENAPI / "SOURCE").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", snapshot_rev):
        parser.error("The OpenAPI snapshot must name one full API commit SHA")
    pins = ((_CONTRACT_COPIES, snapshot_rev), (_ENGINE_COPIES, pinned_rev(_ROOT / "uv.lock")))
    return max(
        check(rev, source, copy, checkout=args.apis_checkout)
        for copies, rev in pins
        for copy, source in copies.items()
    )


if __name__ == "__main__":
    raise SystemExit(main())
