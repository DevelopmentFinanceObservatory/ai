"""The public parent at `/mcp/v2/`: a second public MCP surface over the same children.

`build_mcp_v2` builds a public parent (`harness.public_parent`) over the very
data-mcp, analysis-mcp and presentation-mcp objects `/mcp/` mounts, and lists only
the tools in `V2_TOOLS`. Its `Next:` line offers a move only as one of those tools
(`harness.next_line.listed_catalogue`). Both parents draw on one `PublicLimits`, so the instance
keeps one in-flight cap and one token bucket whichever path a call enters by.
`harness.server.create_app` mounts it at `MCP_V2_MOUNT_PATH`, before `/mcp`, behind
the same bearer gate.

The parent registers `run_steps` (`harness.mcp_v2.steps`) itself. Its ops run in process
on the mounted children through a `harness.mcp_v2.ops.ChildExecutor`, and its listing
reads the S2 catalogue (`harness.mcp_v2.catalogue`) over the children's tools as
`public_tool` lists them, once, on first use.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from analysis_mcp.server import mcp as analysis_mcp
from common.call_limit import EXTERNAL_CALL_LIMIT_S
from data_mcp.server import mcp as data_mcp
from fastmcp import FastMCP
from presentation_mcp.server import mcp as presentation_mcp

from harness.mcp_v2.catalogue import VERBS, Catalogue
from harness.mcp_v2.macros import macro_handlers, stated_facts
from harness.mcp_v2.ops import ChildExecutor, OpHandler, verb_handler
from harness.mcp_v2.steps import RUN_STEPS, RUN_STEPS_COST, RunStepsListing, RunStepsTool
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
    "with its source. `run_steps` runs a short plan of analysis steps over the frames "
    "`get_data` returns. `export_data` turns a frame into a CSV, Excel, Parquet or zip file "
    "and returns a lasting link to it. A `search` result can list skills: `get_skill` "
    "loads one, or a file it lists."
)

# Every tool the server lists, with its admission cost.
V2_TOOLS: dict[str, ToolCost] = {
    "search": UNIT_TOOL_COST,
    "get_data": UNIT_TOOL_COST,
    "get_skill": UNIT_TOOL_COST,
    "export_data": UNIT_TOOL_COST,
    RUN_STEPS: RUN_STEPS_COST,
}

# The children whose tools a step runs, in process.
_CHILDREN = (data_mcp, analysis_mcp, presentation_mcp)

# The op each `run_steps` step can name, with the handler that runs it. A macro reads
# each frame's move facts from dfo-apis' snapshot of it (`stated_facts`).
_HANDLERS: dict[str, OpHandler] = {
    **{verb: verb_handler(verb) for verb in VERBS},
    **macro_handlers(facts_of=stated_facts),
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
    catalogue = _catalogue_once()
    parent.add_tool(
        RunStepsTool.build(
            catalogue=catalogue, handlers=_HANDLERS, executor=ChildExecutor(servers=_CHILDREN)
        )
    )
    parent.add_middleware(RunStepsListing(catalogue=catalogue))
    # An allowlist, since presentation-mcp mounts its tools at startup.
    parent.disable(components={"tool"})
    parent.enable(names=set(V2_TOOLS), components={"tool"})
    return parent


def _catalogue_once() -> Callable[[], Awaitable[Catalogue]]:
    """The S2 catalogue over the mounted children's tools as `public_tool` lists them,
    read on first use, once every child has its tools, and kept."""
    read: Catalogue | None = None

    async def catalogue() -> Catalogue:
        nonlocal read
        if read is None:
            tools = [
                public_tool(tool)
                for child in _CHILDREN
                for tool in await child.list_tools(run_middleware=False)
            ]
            read = Catalogue.from_public_tools(tools)
        return read

    return catalogue
