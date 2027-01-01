"""The response examples of apis' `src/graph_api/README.md`, and dev's answer for `node_code`. Each
validates through the generated `graph_wire` models.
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
    return json.loads((_FIXTURES_DIR / f"{name}.json").read_text())


def node_fixture(name: str, **overrides: Any) -> HeldNode:
    return NodeResponse.model_validate({**load_node_fixture(name), **overrides}).root


def country_node(dcid: str) -> dict[str, Any]:
    return {**load_node_fixture("node_country"), "ref": dcid, "label": dcid}


def nodes_handler(
    entry_for: Callable[[str], dict[str, Any]], requests: list[list[str]] | None = None
) -> SyncHandler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        dcids = json.loads(request.content)["dcids"]
        if requests is not None:
            requests.append(dcids)
        return httpx2.Response(200, json={"nodes": [entry_for(dcid) for dcid in dcids]})

    return handler


def typed_node_item(entry: dict[str, Any]) -> dict[str, Any]:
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
