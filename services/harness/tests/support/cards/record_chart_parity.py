"""Record the v2 environment's replies for `cards/charts/test_intent_parity.py` into
`fixtures/cards/chart_parity/`.

    gcloud run services proxy dfo-v2-apis --project v2-fin-observatory \\
        --region northamerica-northeast1 --port 8083
    uv run --package harness python services/harness/tests/support/cards/record_chart_parity.py \\
        --origin http://localhost:8083 [--fresh]

The parity tests run serially with `CHART_PARITY_RECORD=1`, so each request with no
recorded reply goes to dfo-apis through the proxy and its reply joins the fixture
(`chart_parity_platform`). `--fresh` deletes the fixture first, so every reply is today's;
without it only the requests the fixture lacks are sent. `--origin` names the dfo-apis to
record from, such as that proxy or a local dfo-apis on a free port. It has no default,
since the recording writes to it.

Every reply is held to the pinned `/v2` contract, so the origin must serve it. The frames'
datasets are stored there first through route 5's restore, which keeps their ids and
changes nothing where one is stored. The recording also stores the closed-window dataset
through `POST /v2/datasets`, builds a version of each dataset it fetches, and creates the
cards it asks for, so it writes to the origin it records from.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[2]
_WORKSPACE = _TESTS.parents[2]
_FIXTURE = _TESTS / "fixtures" / "cards" / "chart_parity"
# The definitions of the datasets the frames are fetched from, by id.
_DEFINITIONS = _WORKSPACE / "services" / "data-mcp" / "tests" / "fixtures-v2" / "imports.json"


def _store_datasets(origin: str) -> None:
    """Store each dataset `chart_parity` names, under its id."""
    definitions = json.loads(_DEFINITIONS.read_text())["datasets"]
    named = re.findall(
        r"spec_[0-9a-f]{32}", Path(__file__).with_name("chart_parity.py").read_text()
    )
    for dataset_id in named:
        body = json.dumps({"id": dataset_id, "definition": definitions[dataset_id]}).encode()
        request = urllib.request.Request(
            f"{origin}/v2/datasets", data=body, headers={"content-type": "application/json"}
        )
        urllib.request.urlopen(request, timeout=60).close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--origin", required=True, help="the dfo-apis to record from and write to")
    parser.add_argument("--fresh", action="store_true", help="delete the fixture first")
    args = parser.parse_args()
    origin = args.origin.rstrip("/")
    if not origin:
        parser.error("--origin is empty; name the dfo-apis to record from and write to")
    with urllib.request.urlopen(f"{origin}/docs", timeout=10) as answer:
        if answer.status != 200:
            raise SystemExit(f"dfo-apis does not answer at {origin}")
    _store_datasets(origin)
    if args.fresh:
        shutil.rmtree(_FIXTURE, ignore_errors=True)
    env = {**os.environ, "CHART_PARITY_RECORD": "1", "CHART_PARITY_APIS_URL": origin}
    test = _TESTS / "cards" / "charts" / "test_intent_parity.py"
    return subprocess.run(
        [sys.executable, "-m", "pytest", str(test), "-n", "0", "-p", "no:randomly", "-q"],
        cwd=_WORKSPACE,
        env=env,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
