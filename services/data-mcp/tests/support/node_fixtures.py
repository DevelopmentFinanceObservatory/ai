"""Loader for the node envelope fixtures.

Each fixture is one node envelope of apis' Graph wire: `node_stat_var`, `node_group`,
`node_continent` and `node_country` are the response examples of apis'
`src/graph_api/README.md`, served by the app its `tests/graph_api` fixtures build;
`node_source` and `node_other` follow the same schema, and `node_code` is a CRS purpose
code as dev's `POST /api/graph/nodes` answers it, its description and synonyms shortened. Every fixture validates through the
generated `data_mcp.upstream.graph_wire` models, so a schema change that a fixture no longer meets
fails the tests that load it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
from data_mcp.upstream.graph_wire import NodeResponse
from data_mcp.upstream.nodes import HeldNode

from .upstream_client import SyncHandler

_FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "upstream"

NODE_FIXTURES = (
    "node_stat_var",
    "node_group",
    "node_continent",
    "node_country",
    "node_source",
    "node_other",
    "node_code",
)


def load_node_fixture(name: str) -> dict[str, Any]:
    """Load one node envelope payload by its file stem, e.g. `"node_stat_var"`."""
    return json.loads((_FIXTURES_DIR / f"{name}.json").read_text())


def node_fixture(name: str, **overrides: Any) -> HeldNode:
    """The validated envelope of fixture `name`, with `overrides` replacing its members."""
    return NodeResponse.model_validate({**load_node_fixture(name), **overrides}).root


def country_node(dcid: str) -> dict[str, Any]:
    """The `node_country` envelope relabelled as `dcid`."""
    return {**load_node_fixture("node_country"), "ref": dcid, "label": dcid}


def nodes_handler(
    entry_for: Callable[[str], dict[str, Any]], requests: list[list[str]] | None = None
) -> SyncHandler:
    """Answer each node batch request with `entry_for(dcid)` per requested dcid, in order,
    recording each batch's dcids in `requests` when given."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        dcids = json.loads(request.content)["dcids"]
        if requests is not None:
            requests.append(dcids)
        return httpx2.Response(200, json={"nodes": [entry_for(dcid) for dcid in dcids]})

    return handler


def typed_node_item(entry: dict[str, Any]) -> dict[str, Any]:
    """The typed Graph item enclosing these recorded node facts."""
    if entry.get("status") == "not_held":
        return {"id": entry["ref"], "status": "not_held"}
    kind = {"continent": "place", "country": "place", "stat_var": "indicator"}.get(
        entry["kind"], entry["kind"]
    )
    return {
        "id": entry["ref"],
        "kind": kind,
        "entity_kind": entry["kind"],
        "label": entry["label"] or entry["ref"],
        "origin": "base",
        "detail": entry,
    }


def typed_nodes_handler(
    entry_for: Callable[[str], dict[str, Any]], requests: list[list[str]] | None = None
) -> SyncHandler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert (request.method, request.url.path) == ("GET", "/internal/graph/nodes")
        assert request.headers["x-dfo-principal"] == "offline-refresh"
        ids = request.url.params.get_list("id")
        if requests is not None:
            requests.append(ids)
        return httpx2.Response(
            200, json={"mode": "batch", "items": [typed_node_item(entry_for(id_)) for id_ in ids]}
        )

    return handler
