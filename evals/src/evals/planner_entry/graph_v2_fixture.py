"""Offline replay of the archived planner cases' Graph reads against a local API capture."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx2
from common.service.settings import Readers
from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.graph_v2 import MEMBERS, TYPED_NODES, Page
from data_mcp.upstream.nodes import describe_nodes
from testkit.stub_transport import StubTransport

_FIXTURE = Path(__file__).with_name("graph_v2_fixture.json")


async def replay() -> dict[str, Any]:
    """Use the production v2 lookup and verify every advertised children page."""
    fixture = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    exchanges = {
        (entry["path"], tuple(map(tuple, entry["query"]))): entry["body"]
        for entry in fixture["exchanges"]
    }

    def reply(request: httpx2.Request) -> httpx2.Response:
        key = (request.url.path, tuple(request.url.params.multi_items()))
        if request.method != "GET" or key not in exchanges:
            raise ValueError(f"the local Graph fixture holds no answer for {key!r}")
        return httpx2.Response(200, json=exchanges.pop(key))

    dcids = [dict(query)["id"] for path, query in exchanges if path == TYPED_NODES]
    nodes: dict[str, Any] = {}
    async with UpstreamClient(
        settings=Settings(
            dfo_apis_url="https://offline.invalid",
            api_readers=Readers(native=True),
            # The typed node batch is a first-party read; the capture holds no secret.
            live_refresh_principal="offline-replay",
        ),
        transport=StubTransport(reply, apis="https://offline.invalid"),
    ) as client:
        for dcid in dcids:
            node = (await describe_nodes([dcid], client=client))[dcid]
            item = node.model_dump(mode="json", by_alias=True)
            target = httpx2.URL(item["links"]["children"])
            if target.host or target.path != MEMBERS:
                raise ValueError(f"{dcid} has no v2 children link")
            response = await client.request("GET", MEMBERS, route=MEMBERS, params=target.params)
            page = Page.model_validate(response.json())
            if page.next_page_token or any(member.get("parent") != dcid for member in page.items):
                raise ValueError(f"{dcid} has an incomplete or unrelated children page")
            nodes[dcid] = item
    if exchanges:
        raise ValueError("the local Graph fixture holds unused exchanges")
    return dict.fromkeys(fixture["tasks"], nodes)


def project(translation: Mapping[str, Any], graph_nodes: Mapping[str, Any]) -> dict[str, Any]:
    """Overlay only the actual Graph envelopes recorded for a planner case."""
    old = translation.get("nodes") or {}
    for key in graph_nodes:
        if key not in old or old[key].get("ref") != key:
            raise ValueError(f"the archived planner fixture does not hold {key}")
    return {**translation, "nodes": {**old, **graph_nodes}}
