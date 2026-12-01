"""The combined MCP server at `/mcp/`: the endpoint shipped MCP clients connect to.

`build_combined_mcp` builds a public parent (`harness.public_parent`) that serves
every data, analysis and presentation tool data-mcp, analysis-mcp and
presentation-mcp declare, and presentation-mcp's `ui://` renderer resource. The
tools only the harness calls (`HARNESS_ONLY_TOOLS`) are left out: an outside client
neither lists nor calls them. Every tool costs one in-flight slot and one token
(`harness.public_parent.UNIT_COST`).

`harness.server.create_app` serves the parent at `COMBINED_MCP_MOUNT_PATH` beside the
three per-server mounts, which the harness's own clients keep calling and which
answer loopback clients alone. presentation-mcp's per-server mount also serves the
theme stylesheet a view's iframe loads, which the parent does not.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from common.call_limit import EXTERNAL_CALL_LIMIT_S
from common.public_shape import set_public_schemas
from fastmcp import FastMCP
from starlette.types import StatelessLifespan

from harness.public_parent import PublicLimits, build_public_parent, public_tool
from harness.settings import Settings

COMBINED_MCP_NAME = "dfo"

# What a client reads when it connects, before it lists a tool. It names every
# tool the combined server lists.
COMBINED_MCP_INSTRUCTIONS = (
    "The Development Finance Observatory serves development-finance data, such as aid, "
    "debt and economic indicators. `search` turns a data question into dataset "
    "definitions, each identified by a spec_id, and `get_data` fetches one as a frame, "
    "with its source. `sources` lists what DFO holds and how a dataset is made; "
    "`describe` explains graph ids read from a result. The analysis tools "
    "(`aggregate`, `compare`, `growth`, `rank`, `share_of`, `filter`, `join`) take frames "
    "and return a new frame. `describe_frame` summarises a frame, and "
    "`write_component` turns a frame into a chart, table or card, which "
    "`describe_component` reads back. `export_data` turns a frame into a CSV, Excel, "
    "Parquet or zip file and returns a lasting link to it. A `search` result can list "
    "skills: `get_skill` loads one, or a file it lists."
)

# data-mcp's `resolve_definition`, which resolves each Search result a Studio
# turn starts from, and a seed's identity over a plan's years, again through
# Search and stores its definition, and `catalogue_counts`, the counts
# `explain_dfo` quotes. `sources` gives an outside client the same counts. The
# harness calls both at `DATA_MCP_URL`
# (`translator.discovery.resolve_definition`,
# `harness.dfo_faq.read_catalogue_counts`). The harness also calls
# `sum_of` and `quotient_of`, whose work an outside client
# reaches through `compare` and `share_of` (`_MERGED_NAMES`), and
# `resolve_anchor`, which writes the `rolling` and `anchor_key` arguments the
# public list leaves out (`analysis_mcp.server.PUBLIC_SHAPES`).
HARNESS_ONLY_TOOLS = frozenset(
    {
        "resolve_definition",
        "catalogue_counts",
        "sum_of",
        "quotient_of",
        "resolve_anchor",
    }
)

# Each name no tool carries whose work a listed tool does, with that tool and the
# `operation` that picks the form, or `None` for `get_skill_file`, which `get_skill`
# does with a `path`. A call to one refuses `tool_not_found` naming the listed call.
_MERGED_NAMES: dict[str, tuple[str, str | None]] = {
    "sum_of": ("compare", "sum"),
    "quotient_of": ("share_of", "quotient"),
    "get_skill_file": ("get_skill", None),
}


def build_combined_mcp(
    *,
    settings: Settings,
    limits: PublicLimits | None = None,
    call_limit_s: float = EXTERNAL_CALL_LIMIT_S,
) -> FastMCP:
    """Build the combined server over data-mcp's, analysis-mcp's and presentation-mcp's
    server objects.

    `limits` is the in-flight count and token bucket this parent shares with every
    other public parent in the process. Without one it gets limits of its own, sized
    by `settings`. `call_limit_s` is the longest a tool call or resource read runs;
    tests shorten it.
    """
    combined = build_public_parent(
        name=COMBINED_MCP_NAME,
        instructions=COMBINED_MCP_INSTRUCTIONS,
        limits=limits or PublicLimits.from_settings(settings),
        costs={},
        merged_names=_MERGED_NAMES,
        call_limit_s=call_limit_s,
    )
    combined.disable(names=set(HARNESS_ONLY_TOOLS), components={"tool"})
    return combined


def lists_public_schemas[AppT](combined: FastMCP) -> StatelessLifespan[AppT]:
    """A lifespan that records each tool `combined` lists, by name, with its input schema
    as `public_tool` lists it (`common.public_shape.set_public_schemas`), and clears the
    record at shutdown. A `Next:` line served in this process checks its calls against
    these (`common.next_moves.within_schemas`).

    Enter it after `combined`'s own lifespan, once every mounted child has its tools."""

    @asynccontextmanager
    async def recorded(app: AppT) -> AsyncIterator[None]:
        tools = await combined.list_tools(run_middleware=False)
        set_public_schemas({tool.name: public_tool(tool).parameters for tool in tools})
        try:
            yield
        finally:
            set_public_schemas(None)

    return recorded
