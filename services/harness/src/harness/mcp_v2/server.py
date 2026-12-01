"""The public parent at `/mcp/v2/`: a second public MCP surface over the same children.

`build_mcp_v2` builds a public parent (`harness.public_parent`) over the very
data-mcp, analysis-mcp and presentation-mcp objects `/mcp/` mounts, and lists only
the tools in `V2_TOOLS`. Its `Next:` line offers a frame's moves as S2 operations,
complete calls as ready `run_steps` steps (`harness.mcp_v2.next_projection`): after
`get_data` through the parent's `harness.next_line.NextLine`, and after `run_steps` once
per returned frame. Both parents draw on one `PublicLimits`, so the instance
keeps one in-flight cap and one token bucket whichever path a call enters by.
`harness.server.create_app` mounts it at `MCP_V2_MOUNT_PATH`, before `/mcp`, behind
the same bearer gate.

The parent registers `run_steps` (`harness.mcp_v2.steps`), `chart`
(`harness.mcp_v2.chart`) and `describe` (`harness.mcp_v2.describe`) itself; its
`describe` takes the place of data-mcp's, which its mount renames out of the listing. Their child calls run in process on the
mounted children through a `harness.mcp_v2.ops.ChildExecutor`, and `run_steps`' listing
reads the S2 catalogue (`harness.mcp_v2.catalogue`) over the children's tools as
`public_tool` lists them, once, on first use.

The parent serves the `dfo` skill (`harness.mcp_v2.skill`), generated from that
catalogue: through `get_skill`, `describe("skill:dfo")`, the `skill://dfo/...`
resources and the Skills over MCP extension. Every other skill id reads the Skills API
as on `/mcp/`, which has no `dfo` skill.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from analysis_mcp.server import mcp as analysis_mcp
from common.call_limit import EXTERNAL_CALL_LIMIT_S
from data_mcp.server import mcp as data_mcp
from fastmcp import FastMCP
from fastmcp.server.providers.fastmcp_provider import FastMCPProvider
from fastmcp.server.transforms import ToolTransform
from fastmcp.tools.tool_transform import ToolTransformConfig
from presentation_mcp.server import mcp as presentation_mcp

from harness.mcp_v2.catalogue import CHART, VERBS, Catalogue
from harness.mcp_v2.chart import ChartTool, chart_handler
from harness.mcp_v2.describe import DESCRIBE, DescribeTool
from harness.mcp_v2.macros import macro_handlers, stated_facts
from harness.mcp_v2.next_projection import SURFACE, step_line, v2_offer
from harness.mcp_v2.ops import ChildExecutor, OpHandler, verb_handler
from harness.mcp_v2.skill.serve import (
    DfoGetSkill,
    DfoSkill,
    DfoSkillExecutor,
    DfoSkillResources,
    DfoSkillsExtension,
)
from harness.mcp_v2.steps import RUN_STEPS, RUN_STEPS_COST, RunStepsListing, RunStepsTool
from harness.next_line import NextLine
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
    "`get_data` returns, and `chart` draws a frame as a chart, table or headline card. "
    "`describe` explains any id a result names, or an operation. `export_data` turns a frame into a CSV, Excel, Parquet or zip file "
    "and returns a lasting link to it. `get_skill` loads the dfo skill, which shows how "
    "these tools fit together, with worked plans. A `search` result can list other "
    "skills: `get_skill` loads one, or a file it lists."
)

# Every tool the server lists, with its admission cost.
V2_TOOLS: dict[str, ToolCost] = {
    "search": UNIT_TOOL_COST,
    "get_data": UNIT_TOOL_COST,
    "get_skill": UNIT_TOOL_COST,
    "export_data": UNIT_TOOL_COST,
    RUN_STEPS: RUN_STEPS_COST,
    CHART: UNIT_TOOL_COST,
    DESCRIBE: UNIT_TOOL_COST,
}

# The children whose tools a step runs, in process.
_CHILDREN = (data_mcp, analysis_mcp, presentation_mcp)

# The op each `run_steps` step can name, with the handler that runs it. A macro and a
# chart read each frame's move facts through `stated_facts`.
_HANDLERS: dict[str, OpHandler] = {
    **{verb: verb_handler(verb) for verb in VERBS},
    **macro_handlers(facts_of=stated_facts),
    CHART: chart_handler(facts_of=stated_facts),
}

# The name data-mcp's `describe` takes on this parent, where it is never listed.
_DATA_MCP_DESCRIBE = "data_mcp_describe"

# Each name no tool carries whose work a listed tool does: `get_skill` reads one
# file of a skill when `path` is set.
_MERGED_NAMES: dict[str, tuple[str, str | None]] = {"get_skill_file": ("get_skill", None)}


def build_mcp_v2(*, limits: PublicLimits, call_limit_s: float = EXTERNAL_CALL_LIMIT_S) -> FastMCP:
    """Build the `/mcp/v2/` parent, drawing on `limits`, which `/mcp/`'s parent shares.

    `call_limit_s` is the longest a tool call or resource read runs; tests shorten
    it. Call `common.auth.apply_gate` on the result before building its app.
    """
    catalogue = _catalogue_once()
    skill = DfoSkill(catalogue=catalogue)
    parent = build_public_parent(
        name=MCP_V2_NAME,
        surface=SURFACE,
        instructions=MCP_V2_INSTRUCTIONS,
        limits=limits,
        costs=V2_TOOLS,
        merged_names=_MERGED_NAMES,
        next_line=lambda _: NextLine(surface=SURFACE, offer=v2_offer(catalogue)),
        call_limit_s=call_limit_s,
        skills_extension=lambda guard: DfoSkillsExtension(skill=skill, guard=guard),
    )
    executor = ChildExecutor(servers=_CHILDREN)
    parent.add_tool(
        RunStepsTool.build(
            catalogue=catalogue,
            handlers=_HANDLERS,
            executor=executor,
            line=step_line(catalogue),
        )
    )
    parent.add_tool(ChartTool.build(executor=executor, facts_of=stated_facts))
    parent.add_tool(
        DescribeTool.build(
            catalogue=catalogue, executor=DfoSkillExecutor(skill=skill, inner=executor)
        )
    )
    _hide_data_mcp_describe(parent)
    parent.add_middleware(RunStepsListing(catalogue=catalogue))
    parent.add_middleware(DfoGetSkill(skill=skill))
    parent.add_transform(DfoSkillResources(skill=skill))
    # An allowlist, since presentation-mcp mounts its tools at startup.
    parent.disable(components={"tool"})
    parent.enable(names=set(V2_TOOLS), components={"tool"})
    return parent


def _hide_data_mcp_describe(parent: FastMCP) -> None:
    """Rename data-mcp's `describe` on `parent`'s mount of it to a name the allowlist
    leaves out, so the parent's own `describe` is the only one listed and called. The
    parent's `describe` still reaches data-mcp's for graph ids, on the child itself."""
    rename = ToolTransform({DESCRIBE: ToolTransformConfig(name=_DATA_MCP_DESCRIBE)})
    for provider in parent.providers:
        if isinstance(provider, FastMCPProvider) and provider.server is data_mcp:
            provider.add_transform(rename)
            return
    raise ValueError("the public parent mounts no data-mcp")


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
