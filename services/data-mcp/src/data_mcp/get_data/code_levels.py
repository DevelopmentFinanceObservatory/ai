"""Where one code sits in the hierarchy of its code system.

`code_level` finds the code's system through the node batch route
(`data_mcp.upstream.nodes.describe_nodes`) and lists the system's codes, each with its parent,
through Graph route 14: two requests while the list fits one page of `_PAGE_SIZE`.
"""

from __future__ import annotations

from dataclasses import dataclass

from common.mcp.refusal import shape_mismatch_detail

from data_mcp.get_data.version_path import Refused
from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import CallDeadline
from data_mcp.upstream.graph_v2 import MEMBERS, pages
from data_mcp.upstream.graph_wire import CodeNode
from data_mcp.upstream.nodes import describe_nodes

_PAGE_SIZE = 500


@dataclass(frozen=True, kw_only=True)
class CodeLevel:
    """A code's `label`, its `level`, counted from 0 at the top of its hierarchy, and whether
    it has codes `below` it."""

    label: str
    level: int
    below: bool


async def code_level(
    client: UpstreamClient, code: str, *, deadline: CallDeadline
) -> CodeLevel | None:
    """The place of `code` in its hierarchy, `None` where the graph does not state it.

    Raises:
        Refused: The graph answered outside its contract.
        UpstreamError: A dfo-apis call failed.
    """
    try:
        node = (await describe_nodes([code], client=client))[code]
        if not isinstance(node, CodeNode) or node.code.code_system is None:
            return None
        system = {"id": node.code.code_system.ref, "relation": "code", "page_size": _PAGE_SIZE}
        listed = {
            str(entry["id"]): entry
            async for page in pages(client, MEMBERS, params=system, deadline=deadline)
            for entry in page
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise Refused(
            ToolRefusal.upstream_response_unusable(
                detail=shape_mismatch_detail("code hierarchy", exc)
            )
        ) from exc
    if node.ref not in listed:
        return None
    parents = {ref: entry.get("parent") for ref, entry in listed.items()}
    above: list[str] = []
    parent = parents[node.ref]
    while parent is not None and parent not in above:
        above.append(parent)
        parent = parents.get(parent)
    return CodeLevel(
        label=str(listed[node.ref].get("label") or code),
        level=len(above),
        below=node.ref in parents.values(),
    )
