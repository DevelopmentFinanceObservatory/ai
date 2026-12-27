"""Rollback routes for the source catalogue and documentation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from data_mcp.legacy.transport import GRAPH_PREFIX

if TYPE_CHECKING:
    import httpx2
    from common.service.call_limit import CallDeadline

    from data_mcp.upstream.client import UpstreamClient

_CATALOGUE = f"{GRAPH_PREFIX}/sources"
_DOCUMENTATION = f"{GRAPH_PREFIX}/documentation/{{dcid}}"
_COUNTS = "/api/search/catalogue"


async def read_source_catalogue(
    client: UpstreamClient, *, deadline: CallDeadline | None
) -> httpx2.Response:
    """Read the rollback catalogue document."""
    return await client.request("GET", _CATALOGUE, route=_CATALOGUE, deadline=deadline)


async def read_source_documentation(
    client: UpstreamClient, ref: str, *, deadline: CallDeadline | None
) -> httpx2.Response:
    """Read documentation for the source ref validated by the caller."""
    return await client.request(
        "GET", _DOCUMENTATION.format(dcid=ref), route=_DOCUMENTATION, deadline=deadline
    )


async def read_counts(client: UpstreamClient, *, deadline: CallDeadline | None) -> httpx2.Response:
    """Read the rollback counts once."""
    return await client.request("GET", _COUNTS, route=_COUNTS, retry=False, deadline=deadline)
