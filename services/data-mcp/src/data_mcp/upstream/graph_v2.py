"""The summary, lookup, detail and membership shapes consumed from Graph v2."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any, Literal

from pydantic import BaseModel

from data_mcp.upstream.client import GRAPH_V2_PREFIX, UpstreamClient
from data_mcp.upstream.deadline import CallDeadline
from data_mcp.upstream.graph_wire import ResolveResult

NODE = f"{GRAPH_V2_PREFIX}/node"
DETAIL = f"{NODE}/detail"
MEMBERS = f"{NODE}/members"
_MAX_PAGES = 100


class LabelledNode(BaseModel):
    id: str
    label: str


class Node(LabelledNode):
    kind: str
    entity_kind: str | None = None
    detail: dict[str, Any] | None = None
    description: str | None = None
    catalogue: dict[str, Any] | None = None


class NotHeldNode(BaseModel):
    id: str
    status: Literal["not_held"]


class NodeBatch(BaseModel):
    items: list[Node | NotHeldNode]


class FoundName(BaseModel):
    name: str
    status: Literal["found"]
    node: Node
    resolution: ResolveResult | None = None


class AmbiguousName(BaseModel):
    name: str
    status: Literal["ambiguous"]
    choices: list[Node]
    resolution: ResolveResult | None = None


class UnheldName(BaseModel):
    name: str
    status: Literal["not_held", "not_found"]
    near_matches: list[LabelledNode] | None = None
    node: Node | None = None
    resolution: ResolveResult | None = None


class NameLookup(BaseModel):
    items: list[FoundName | AmbiguousName | UnheldName]


class Page(BaseModel):
    items: list[dict[str, Any]]
    next_page_token: str | None = None


async def pages(
    client: UpstreamClient,
    route: str,
    *,
    params: Mapping[str, object],
    deadline: CallDeadline | None = None,
) -> AsyncIterator[list[dict[str, Any]]]:
    """Walk a Graph listing as one bounded, cursor-checked read."""
    query = dict(params)
    cursors: set[str] = set()
    for _ in range(_MAX_PAGES):
        response = await client.request("GET", route, route=route, params=query, deadline=deadline)
        page = Page.model_validate(response.json())
        yield page.items
        if page.next_page_token is None:
            return
        if page.next_page_token in cursors:
            raise ValueError("the Graph listing repeated its cursor")
        cursors.add(page.next_page_token)
        query["page_token"] = page.next_page_token
    raise ValueError("the Graph listing exceeded its page budget")
