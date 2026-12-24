"""Fail when a file copied from dfo-apis differs from dfo-apis at the pinned rev.

    uv run python .github/scripts/check_apis_copies.py

The files are the two forms of the `/v2` contract, the version 2 identity schemas and
vectors, the chart count vectors and the scenario answers the harness tests read (`_COPIES`).
The rev is the `rev=` of the dfo-analysis-engine git source in `uv.lock`. The chart count
vectors' `copied_from` key is a note about the copy and is left out of the comparison. A
fetch that a busy server refuses is made again after each of `_WAITS_S`. One that still fails,
or names a missing file, fails the check.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_ANSWERS = "services/harness/tests/fixtures/answers_v2"
_IDENTITY = "packages/testkit/src/testkit/identity_v2"
# The path of each copy's source in dfo-apis, by the copy.
_COPIES = {
    "services/data-mcp/tests/contract-v2/openapi.strict.json": "contract/v2/openapi.strict.json",
    "services/data-mcp/tests/contract-v2/openapi.json": "src/dfo_apis/v2/openapi.json",
    "services/harness/tests/fixtures/chart_count_vectors.json": (
        "tests/fixtures/chart_count_vectors.json"
    ),
    **{
        f"{_IDENTITY}/{name}": f"contract/identity-v2/{name}"
        for name in ("definition.schema.json", "derived.schema.json", "vectors.json")
    },
    **{
        str(answer.relative_to(_ROOT)): f"contract/client/scenarios-v2/{answer.name}"
        for answer in sorted((_ROOT / _ANSWERS).rglob("*.json"))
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


def check(rev: str, source: str, copy: str) -> int:
    """0 when `copy` matches dfo-apis' `source` at `rev`, 1 when it differs and 2 when the
    source cannot be read."""
    url = _RAW.format(rev=rev, path=source)
    try:
        upstream = fetched(url)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        print(f"could not fetch {url}: {error}", file=sys.stderr)
        return 2
    held = json.loads((_ROOT / copy).read_text())
    for body in (held, upstream):
        if isinstance(body, dict):
            body.pop("copied_from", None)
    if found := first_difference(upstream, held):
        print(f"{copy} differs from dfo-apis at {rev}, first at {found}", file=sys.stderr)
        return 1
    print(f"{copy} matches dfo-apis at {rev}")
    return 0


def main() -> int:
    rev = pinned_rev(_ROOT / "uv.lock")
    return max(check(rev, source, copy) for copy, source in _COPIES.items())


if __name__ == "__main__":
    raise SystemExit(main())
