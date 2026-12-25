"""The node, lookup and membership shapes consumed from Graph v2.

Routes 13 and 14 (`NODE`, `DETAIL`, `MEMBERS`) are public. The typed forms are first-party
reads under the live-refresh principal (`UpstreamClient.request`): `TYPED_NODES` answers
route 13's id batch with each held node's facts in `detail` (`TypedNodeBatch`), and
`TYPED_NAMES` answers its name lookup over places, organisations and groups, each name with
the resolver's `resolution` (`TypedNameLookup`). A lookup item's status the client does not
know reads as `not_held`, and a resolution's as `not_found`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Discriminator, Tag

from data_mcp.upstream.client import GRAPH_V2_PREFIX, UpstreamClient
from data_mcp.upstream.deadline import CallDeadline
from data_mcp.upstream.graph_wire import EntityRef, NodeRef

NODE = f"{GRAPH_V2_PREFIX}/node"
DETAIL = f"{NODE}/detail"
MEMBERS = f"{NODE}/members"
TYPED_NODES = "/internal/graph/nodes"
TYPED_NAMES = "/internal/graph/names"
_MAX_PAGES = 100


class LabelledNode(BaseModel):
    id: str
    label: str


class Node(LabelledNode):
    """A node as routes 13 and 14 list it, with a source root's `catalogue` entry."""

    kind: str
    description: str | None = None
    catalogue: dict[str, Any] | None = None


class TypedNode(Node):
    """A node of the typed reads, with its exact entity kind and its public facts."""

    entity_kind: str | None = None
    detail: dict[str, Any] | None = None


class NotHeldNode(BaseModel):
    id: str
    status: Literal["not_held"]


class TypedNodeBatch(BaseModel):
    items: list[TypedNode | NotHeldNode]


class NameResolution(BaseModel):
    """The resolver's match for a looked-up name (`NameResolution`). `members` is a
    route 14 link, or the members inline when the lookup expanded them."""

    input: str
    status: str
    entity: EntityRef | None
    member_count: int | None
    members: str | list[NodeRef] | None
    candidates: list[EntityRef] | None
    near_matches: list[EntityRef] | None


class FoundName(BaseModel):
    name: str
    status: Literal["found"]
    node: TypedNode
    resolution: NameResolution | None = None


class AmbiguousName(BaseModel):
    name: str
    status: Literal["ambiguous"]
    choices: list[TypedNode]
    resolution: NameResolution | None = None


class UnheldName(BaseModel):
    """A name the graph holds no node for: `not_held`, or a status the client does not
    know. `node` is a known id the graph does not hold, else `near_matches` hint."""

    name: str
    status: str
    near_matches: list[LabelledNode] | None = None
    node: TypedNode | None = None
    resolution: NameResolution | None = None


def _lookup_status(item: object) -> str:
    status = item.get("status") if isinstance(item, Mapping) else getattr(item, "status", None)
    return status if status in ("found", "ambiguous") else "not_held"


type LookupItem = Annotated[
    Annotated[FoundName, Tag("found")]
    | Annotated[AmbiguousName, Tag("ambiguous")]
    | Annotated[UnheldName, Tag("not_held")],
    Discriminator(_lookup_status),
]


class TypedNameLookup(BaseModel):
    items: list[LookupItem]


class Page(BaseModel):
    items: list[dict[str, Any]]
    next_page_token: str | None = None
    # Codes for what the listing leaves out, such as `membership_incomplete`.
    gaps: list[str] = []


async def pages(
    client: UpstreamClient,
    route: str,
    *,
    params: Mapping[str, object],
    deadline: CallDeadline | None = None,
) -> AsyncIterator[list[dict[str, Any]]]:
    """The items of each page of a Graph listing (`walk`)."""
    async for page in walk(client, route, params=params, deadline=deadline):
        yield page.items


async def walk(
    client: UpstreamClient,
    route: str,
    *,
    params: Mapping[str, object],
    deadline: CallDeadline | None = None,
) -> AsyncIterator[Page]:
    """Walk a Graph listing as one bounded, cursor-checked read."""
    query = dict(params)
    cursors: set[str] = set()
    for _ in range(_MAX_PAGES):
        response = await client.request("GET", route, route=route, params=query, deadline=deadline)
        page = Page.model_validate(response.json())
        yield page
        if page.next_page_token is None:
            return
        if page.next_page_token in cursors:
            raise ValueError("the Graph listing repeated its cursor")
        cursors.add(page.next_page_token)
        query["page_token"] = page.next_page_token
    raise ValueError("the Graph listing exceeded its page budget")
