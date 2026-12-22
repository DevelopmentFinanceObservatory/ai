"""Capture `evals/src/evals/planner_entry/graph_v2_fixture.json` from dfo-apis' graph
TestClient at the pinned commit.

The module runs as a test inside a dfo-apis checkout at the pin, beside the fixture it
imports, and writes the fixture `GRAPH_V2_FIXTURE` names:

    cp evals/tests/planner_entry/graph_v2_capture.py $A/tests/apis/v2/test_ai_graph_capture.py
    cd $A && GRAPH_V2_FIXTURE=$W/evals/src/evals/planner_entry/graph_v2_fixture.json \\
        PYTHONPATH=. uv run --no-sync pytest tests/apis/v2/test_ai_graph_capture.py \\
        -p no:randomly -o addopts=""
    rm $A/tests/apis/v2/test_ai_graph_capture.py

For each CRS purpose code the archived sector cases plan over, it reads the typed node
batch under the first-party principal and the children page the node's `children` link
names, as `graph_v2_fixture.replay` sends them. The fixture's `capture`, `fixture_route`
and `tasks` are kept; `apis_commit` and `exchanges` are written again.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import httpx

from .test_graph_routes import _FIRST_PARTY, graph_client  # noqa: F401  # the fixture

_CODES = ("CRSPurposeCode100", "CRSPurposeCode120", "CRSPurposeCode130")
_TYPED_NODES = "/internal/graph/nodes"


def test_capture(graph_client: Any) -> None:  # noqa: F811  # the fixture imported above
    client, _, _ = graph_client
    exchanges = []
    for code in _CODES:
        query = [["id", code]]
        response = client.get(_TYPED_NODES, params=query, headers=_FIRST_PARTY)
        assert response.status_code == 200, response.text
        body = response.json()
        exchanges.append({"path": _TYPED_NODES, "query": query, "body": body})
        children = httpx.URL(body["items"][0]["detail"]["links"]["children"])
        members = [list(pair) for pair in children.params.multi_items()]
        page = client.get(children.path, params=members)
        assert page.status_code == 200, page.text
        exchanges.append({"path": children.path, "query": members, "body": page.json()})
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    fixture = Path(os.environ["GRAPH_V2_FIXTURE"])
    kept = json.loads(fixture.read_text())
    written = {
        "apis_commit": commit,
        "capture": kept["capture"],
        "fixture_route": kept["fixture_route"],
        "tasks": kept["tasks"],
        "exchanges": exchanges,
    }
    fixture.write_text(json.dumps(written, indent=2) + "\n")
