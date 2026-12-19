"""Record dev's replies for `cards/charts/test_intent_parity.py` into `fixtures/cards/chart_parity/`.

    gcloud run services proxy dfo-dev-apis --project dev-fin-observatory \\
        --region northamerica-northeast1 --port 8083
    uv run --package harness python services/harness/tests/support/cards/record_chart_parity.py [--fresh]

The parity tests run serially with `CHART_PARITY_RECORD=1`, so each request with no
recorded reply goes to dev's dfo-apis through the proxy and its reply joins the fixture
(`chart_parity_platform`). `--fresh` deletes the fixture first, so every reply is dev's
of today; without it only the requests the fixture lacks are sent.
`CHART_PARITY_APIS_URL` records from another dfo-apis origin, such as a local dfo-apis on
a free port.

Dev serves an older `/v2` contract than the pin, so the fixture's `/v2` bodies are dev's
replies projected onto the pinned contract, and every replayed reply is held to it. The
fixture is recorded from the v2 environment's dfo-apis, with `--fresh` and
`CHART_PARITY_APIS_URL` naming its proxy, once that environment serves the pinned
contract.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[2]
_WORKSPACE = _TESTS.parents[2]
_FIXTURE = _TESTS / "fixtures" / "cards" / "chart_parity"
_DEV_APIS = os.environ.get("CHART_PARITY_APIS_URL", "http://localhost:8083").rstrip("/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fresh", action="store_true", help="delete the fixture first")
    args = parser.parse_args()
    with urllib.request.urlopen(f"{_DEV_APIS}/docs", timeout=10) as answer:
        if answer.status != 200:
            raise SystemExit(f"dev's apis does not answer at {_DEV_APIS}")
    if args.fresh:
        shutil.rmtree(_FIXTURE, ignore_errors=True)
    env = {**os.environ, "CHART_PARITY_RECORD": "1"}
    test = _TESTS / "cards" / "charts" / "test_intent_parity.py"
    return subprocess.run(
        [sys.executable, "-m", "pytest", str(test), "-n", "0", "-p", "no:randomly", "-q"],
        cwd=_WORKSPACE,
        env=env,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
