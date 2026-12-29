"""The call limit of the combined server (`CallLimit`) over a resource read."""

from __future__ import annotations

import asyncio
import re

import pytest
from fastmcp import Client, FastMCP
from harness.public_mcp.server.admission import CallLimit
from mcp import MCPError

_URI = "skill://dfo-faq/SKILL.md"


async def test_a_stalled_resource_read_is_stopped_at_the_limit() -> None:
    """The read is cancelled at the limit, and its error says when to read it again."""
    cancelled: list[str] = []
    server = FastMCP("resources", middleware=[CallLimit(limit_s=0.05)])

    @server.resource(_URI)
    async def stalled() -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(_URI)
            raise
        return "never read"

    expected = (
        "service_unavailable: reading this resource did not finish within the 0.05 seconds this "
        "server allows a request, so it was stopped. Read it again after 5 seconds."
    )
    async with asyncio.timeout(10), Client(server) as client:
        with pytest.raises(MCPError, match=re.escape(expected)):
            await client.read_resource(_URI)

    assert cancelled == [_URI]
