"""The public parent at `/mcp/v2/`: a second public MCP surface over the same children.

`build_mcp_v2` builds a public parent (`harness.public_parent`) over the very
data-mcp, analysis-mcp and presentation-mcp objects `/mcp/` mounts, and lists only
the tools in `V2_TOOLS`. Its `Next:` line offers a move only as one of those tools
(`harness.next_line.listed_catalogue`). Both parents draw on one `PublicLimits`, so the instance
keeps one in-flight cap and one token bucket whichever path a call enters by.
`harness.server.create_app` mounts it at `MCP_V2_MOUNT_PATH`, before `/mcp`, behind
the same bearer gate.
"""

from __future__ import annotations

from common.call_limit import EXTERNAL_CALL_LIMIT_S
from fastmcp import FastMCP

from harness.next_line import NextLine, listed_catalogue
from harness.public_parent import (
    UNIT_TOOL_COST,
    PublicLimits,
    ToolCost,
    build_public_parent,
    public_tool,
)

MCP_V2_NAME = "dfo"

# What a client reads when it connects, before it lists a tool. It names every tool
# the server lists.
MCP_V2_INSTRUCTIONS = (
    "The Development Finance Observatory serves development-finance data, such as aid, "
    "debt and economic indicators. `search` turns a data question into dataset "
    "definitions, each identified by a spec_id, and `get_data` fetches one as a frame, "
    "with its source. `export_data` turns a frame into a CSV, Excel, Parquet or zip file "
    "and returns a lasting link to it. A `search` result can list skills: `get_skill` "
    "loads one, or a file it lists."
)

# Every tool the server lists, with its admission cost.
V2_TOOLS: dict[str, ToolCost] = {
    "search": UNIT_TOOL_COST,
    "get_data": UNIT_TOOL_COST,
    "get_skill": UNIT_TOOL_COST,
    "export_data": UNIT_TOOL_COST,
}

# Each name no tool carries whose work a listed tool does: `get_skill` reads one
# file of a skill when `path` is set.
_MERGED_NAMES: dict[str, tuple[str, str | None]] = {"get_skill_file": ("get_skill", None)}


def build_mcp_v2(*, limits: PublicLimits, call_limit_s: float = EXTERNAL_CALL_LIMIT_S) -> FastMCP:
    """Build the `/mcp/v2/` parent, drawing on `limits`, which `/mcp/`'s parent shares.

    `call_limit_s` is the longest a tool call or resource read runs; tests shorten
    it. Call `common.auth.apply_gate` on the result before building its app.
    """
    parent = build_public_parent(
        name=MCP_V2_NAME,
        instructions=MCP_V2_INSTRUCTIONS,
        limits=limits,
        costs=V2_TOOLS,
        merged_names=_MERGED_NAMES,
        next_line=lambda parent: NextLine(
            surface="v2", catalogue=listed_catalogue(parent, public=public_tool)
        ),
        call_limit_s=call_limit_s,
    )
    # An allowlist, since presentation-mcp mounts its tools at startup.
    parent.disable(components={"tool"})
    parent.enable(names=set(V2_TOOLS), components={"tool"})
    return parent
