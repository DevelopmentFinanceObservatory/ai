"""The public MCP server at `/mcp/`: the endpoint outside MCP clients connect to.

`build_combined_mcp` builds a public parent (`harness.public_mcp.server.parent`) over
data-mcp's, analysis-mcp's and presentation-mcp's server objects, and lists only the
tools in `PUBLIC_TOOLS`: `search`, `get_data`, `get_skill` and `export_data` as the
children serve them, and `run_steps`, `chart` and `describe`, which the parent
registers itself (`harness.public_mcp`). The analysis verbs and the presentation
tools are listed nowhere: Studio calls them in process, and an outside client
reaches their work through `run_steps` and `chart`.

`run_steps` (`harness.public_mcp.tools.steps`), `chart` (`harness.public_mcp.tools.chart`)
and `describe` (`harness.public_mcp.tools.describe`) run their child calls in process on
the mounted children through a `harness.public_mcp.ops.executor.ChildExecutor`. The parent's
`describe` takes the place of data-mcp's, which the parent's mount renames out of the
listing.
`run_steps`' listing reads the catalogue (`harness.public_mcp.catalogue`) over the
children's tools as `public_tool` lists them, once, on first use.

`chart` is registered when the parent starts (`_ChartAtStartup`), as presentation-mcp
registers its own tools from the release it admits: its schema states the chart limits
of that release (`harness.public_mcp.catalogue.chart_schema` over
`harness.cards.charts.limits.limits`). `harness.server.create_app` starts
presentation-mcp's mount before the parent, so the release is admitted by then, and the
tool list is complete before the first request is served. The catalogue's `chart` op,
which `describe("op:chart")` and a `chart` step read, is built on the same schema.

The `Next:` line offers a frame's moves as `run_steps` operations, complete calls as
ready steps (`harness.public_mcp.tools.steps.next_projection`): after `get_data` through the
parent's `harness.public_mcp.server.next_line.NextLine`, and after `run_steps` once per
returned frame, each over the facts the macros read (`harness.public_mcp.tools.steps.macros.stated_facts`).

`search`, `get_data`, `get_skill` and `export_data` are listed shorter than their
children declare them (`PassthroughListing`): each description cut to its first
sentence, at most `PASSTHROUGH_DESCRIPTION_WORDS` words, and each schema description
to its first sentence, with names, types, `required`, enums and bounds unchanged.
`get_data`'s `facets` keeps the shape of its value (`FACETS_DESCRIPTION`), which its
first sentence leaves out. The child's public shape
(`harness.public_mcp.server.middleware.public_tool`) applies after the transform, so a shape's
paragraphs, such as `get_data`'s type columns, stay.

The parent serves the `dfo` skill (`harness.public_mcp.skill`), generated from the
catalogue: through `get_skill`, `describe("skill:dfo")`, the `skill://dfo/...`
resources and the Skills over MCP extension. Every other skill id reads the Skills
API.

`harness.server.create_app` serves the parent at `COMBINED_MCP_MOUNT_PATH`, the one
MCP endpoint the harness serves; Studio calls the children in process.
`PRESENTATION_MCP_MOUNT_PATH` serves the theme stylesheet a view's iframe loads,
which the parent does not.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Any, override

from analysis_mcp.server import mcp as analysis_mcp
from common.service.call_limit import EXTERNAL_CALL_LIMIT_S
from common.service.caller import MCP_SURFACE
from data_mcp.server import mcp as data_mcp
from fastmcp import FastMCP
from fastmcp.server.providers.fastmcp_provider import FastMCPProvider
from fastmcp.server.transforms import ToolTransform, Transform
from fastmcp.tools.base import Tool
from fastmcp.tools.tool_transform import ToolTransformConfig
from presentation_mcp.assembler.holder import held_release
from presentation_mcp.server import mcp as presentation_mcp

from harness.cards.rolling.cards import RollingCards
from harness.public_mcp.catalogue import (
    CHART,
    DESCRIBE,
    PASSTHROUGH_TOOLS,
    VERBS,
    Catalogue,
    chart_schema,
    first_sentence,
    read_catalogue,
    trim_descriptions,
)
from harness.public_mcp.ops.executor import ChildExecutor, OpHandler, verb_handler
from harness.public_mcp.server.admission import (
    UNIT_TOOL_COST,
    PublicLimits,
    ToolCost,
    external_deadline_s,
)
from harness.public_mcp.server.middleware import MergedName, public_tool
from harness.public_mcp.server.next_line import NextLine
from harness.public_mcp.server.parent import build_public_parent
from harness.public_mcp.skill.serve import (
    DfoGetSkill,
    DfoSkill,
    DfoSkillExecutor,
    DfoSkillResources,
    DfoSkillsExtension,
)
from harness.public_mcp.tools.chart.run import ChartTool, chart_handler
from harness.public_mcp.tools.describe import DescribeTool
from harness.public_mcp.tools.steps.macros import macro_handlers, stated_facts
from harness.public_mcp.tools.steps.next_projection import fetched_offer, step_line
from harness.public_mcp.tools.steps.run import RUN_STEPS_COST, RunStepsListing, RunStepsTool
from harness.public_mcp.tools.steps.validate import RUN_STEPS
from harness.settings import Settings

logger = logging.getLogger("harness.combined_mcp")

COMBINED_MCP_NAME = "dfo"

# What a client reads when it connects, before it lists a tool. It names every tool
# the server lists.
COMBINED_MCP_INSTRUCTIONS = (
    "The Development Finance Observatory serves development-finance data, such as aid, "
    "debt and economic indicators. `search` turns a data question into dataset "
    "definitions, each identified by a spec_id, and `get_data` fetches one as a frame, "
    "with its source. `run_steps` runs a short plan of analysis steps over the frames "
    "`get_data` returns, and `chart` draws a frame as a chart, table or headline card. "
    "`describe` explains any id a result names, or an operation. `export_data` turns a "
    "frame into a CSV, Excel, Parquet or zip file and returns a lasting link to it. "
    "`get_skill` loads the dfo skill, which shows how these tools fit together, with "
    "worked plans. A `search` result names other skills by id: `get_skill` loads one, "
    "or a file it lists."
)

# Every tool the server lists, with its admission cost.
PUBLIC_TOOLS: dict[str, ToolCost] = {
    "search": UNIT_TOOL_COST,
    "get_data": UNIT_TOOL_COST,
    "get_skill": UNIT_TOOL_COST,
    "export_data": UNIT_TOOL_COST,
    RUN_STEPS: RUN_STEPS_COST,
    CHART: UNIT_TOOL_COST,
    DESCRIBE: UNIT_TOOL_COST,
}

# The children whose tools a step runs, in process.
CHILDREN = (data_mcp, analysis_mcp, presentation_mcp)

# The op each `run_steps` step can name, with the handler that runs it, but for `chart`,
# whose handler holds the server's card rules and deadline and is built with them
# (`build_combined_mcp`). A macro reads each frame's move facts through `stated_facts`.
HANDLERS: dict[str, OpHandler] = {
    **{verb: verb_handler(verb) for verb in VERBS},
    **macro_handlers(facts_of=stated_facts),
}

# The most words a passthrough tool's listed description keeps.
PASSTHROUGH_DESCRIPTION_WORDS = 30
# `get_data`'s `facets` member as listed: its first sentence names the axes and
# leaves out the `{"ref": ...}` shape each value takes.
FACETS = "facets"
FACETS_DESCRIPTION = (
    'Replaces the whole facets member, keyed by axis, e.g. {"unit":{"ref":"CurrencyUSD"}}.'
)

# The name data-mcp's `describe` takes on this parent, where it is never listed.
_DATA_MCP_DESCRIBE = "data_mcp_describe"

# Each name no tool carries whose work a listed tool does: `get_skill` reads one file
# of a skill when `path` is set, and `run_steps`, `chart` and `describe` do the work of
# the tools `/mcp` once listed.
_MERGED_NAMES: dict[str, MergedName] = {
    "get_skill_file": MergedName(
        call="Call get_skill with the same skill_id, path, offset and digest.",
        fix={"tool": "get_skill", "argument": "path"},
    ),
    "rank": MergedName(
        call=(
            'Call run_steps with a step {"op":"rank","args":{...}}, the same arguments '
            'inside args; describe(ref="op:rank") gives them.'
        ),
        fix={"tool": "run_steps", "op": "rank"},
    ),
    "growth": MergedName(
        call=(
            'Call run_steps with a step {"op":"growth","args":{...}}, the same arguments '
            'inside args; describe(ref="op:growth") gives them.'
        ),
        fix={"tool": "run_steps", "op": "growth"},
    ),
    "write_component": MergedName(
        call=(
            "Call chart with frame_ref, the frame to draw, and a recipe; to revise a chart, "
            "pass its component_id and write_token."
        ),
        fix={"tool": "chart"},
    ),
    "describe_frame": MergedName(
        call="Call describe with ref set to the frame's {spec_id, content_version} pair.",
        fix={"tool": "describe", "argument": "ref"},
    ),
    "describe_component": MergedName(
        call="Call describe with ref set to the component's cmp_ id.",
        fix={"tool": "describe", "argument": "ref"},
    ),
    "sources": MergedName(
        call=(
            'Call describe with ref "sources" for what DFO holds, or "provenance/<dataset>" '
            "for one dataset's sources."
        ),
        fix={"tool": "describe", "argument": "ref"},
    ),
}


def build_combined_mcp(
    *,
    settings: Settings,
    limits: PublicLimits | None = None,
    call_limit_s: float = EXTERNAL_CALL_LIMIT_S,
    rolling_cards: RollingCards | None = None,
) -> FastMCP:
    """Build the `/mcp/` parent.

    `limits` is the in-flight count and token bucket the parent admits calls under;
    without one it gets limits sized by `settings` (`PublicLimits.from_settings`).
    Tests pass their own to read the in-flight count. `call_limit_s` is the longest a
    tool call or resource read runs; tests shorten it. Every `chart` write, and a
    `run_steps` chart step's, passes `rolling_cards`, the rules for a card whose period
    follows the latest data, built for `MCP_SURFACE` and closed by their owner
    (`harness.studio.refresh.LiveRefresh.rolling_cards`). Without them the parent builds
    its own with no replay, so such a card refuses `rolling_replay_not_configured`. Call
    `common.service.auth.apply_gate` on the result before building its app.
    """
    executor = ChildExecutor(servers=CHILDREN)
    # Always built, so a deployment with no replay refuses `rolling_replay_not_configured`
    # for a card whose period follows the latest data, as Studio does, instead of drawing it.
    rolling = (
        rolling_cards
        if rolling_cards is not None
        else RollingCards(
            replay=None, surface=MCP_SURFACE, max_replays=settings.live_refresh_max_in_flight
        )
    )
    deadline_s = external_deadline_s(call_limit_s)
    chart = _ChartAtStartup(
        executor=executor,
        rolling=rolling,
        # The call's deadline ends before the limit that stops it, as `get_data`'s does.
        deadline_s=deadline_s,
    )
    catalogue = chart.catalogue
    skill = DfoSkill(catalogue=catalogue)
    parent = build_public_parent(
        name=COMBINED_MCP_NAME,
        instructions=COMBINED_MCP_INSTRUCTIONS,
        limits=limits or PublicLimits.from_settings(settings),
        costs=PUBLIC_TOOLS,
        merged_names=_MERGED_NAMES,
        next_line=NextLine(offer=fetched_offer(catalogue, facts_of=stated_facts)),
        call_limit_s=call_limit_s,
        skills_extension=lambda guard: DfoSkillsExtension(skill=skill, guard=guard),
        registered_tools=frozenset(PASSTHROUGH_TOOLS),
        lifespan=chart.lifespan,
    )
    parent.add_tool(
        RunStepsTool.build(
            catalogue=catalogue,
            handlers={
                **HANDLERS,
                CHART: chart_handler(rolling=rolling, deadline_s=deadline_s),
            },
            executor=executor,
            line=step_line(catalogue, facts_of=stated_facts),
            deadline_s=deadline_s,
        )
    )
    parent.add_tool(
        DescribeTool.build(
            catalogue=catalogue, executor=DfoSkillExecutor(skill=skill, inner=executor)
        )
    )
    _hide_data_mcp_describe(parent)
    parent.add_middleware(RunStepsListing(catalogue=catalogue))
    parent.add_middleware(DfoGetSkill(skill=skill))
    parent.add_transform(DfoSkillResources(skill=skill))
    parent.add_transform(PassthroughListing())
    # An allowlist, since presentation-mcp mounts its tools at startup.
    parent.disable(components={"tool"})
    parent.enable(names=set(PUBLIC_TOOLS), components={"tool"})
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


class _ChartAtStartup:
    """The `chart` tool, which the parent's lifespan registers with `chart_schema` over
    the release presentation-mcp admitted, and removes on shutdown. Shutdown also clears
    the schema and the catalogue read on it, so the next startup builds both from the
    release admitted then.

    With no release admitted, as when presentation-mcp started without its tools
    because `PRESENTATION_RELEASE_REQUIRED` is false, the parent starts without
    `chart` and logs the cause at ERROR, and the catalogue has no `chart` op, so
    `run_steps`, `describe` and the skill serve the rest."""

    def __init__(
        self, *, executor: ChildExecutor, rolling: RollingCards, deadline_s: float
    ) -> None:
        self._executor = executor
        self._rolling = rolling
        self._deadline_s = deadline_s
        # The schema `chart` lists, set when the parent starts with a release admitted.
        self.schema: dict[str, Any] | None = None
        # The parent's catalogue, its `chart` op built on `schema`.
        self.catalogue = _CatalogueOnce(lambda: self.schema)

    @asynccontextmanager
    async def lifespan(self, server: FastMCP) -> AsyncGenerator[None]:
        release = held_release()
        if release is None:
            logger.error(
                "the /mcp server starts without chart: no release is admitted, so the "
                "chart limits its schema states could not be read"
            )
            try:
                yield
            finally:
                self.catalogue.clear()
            return
        self.schema = chart_schema(release.limits)
        server.add_tool(
            ChartTool.build(
                executor=self._executor,
                catalogue=self.catalogue,
                rolling=self._rolling,
                deadline_s=self._deadline_s,
                schema=self.schema,
            )
        )
        try:
            yield
        finally:
            server.local_provider.remove_tool(CHART)
            self.schema = None
            self.catalogue.clear()


class _CatalogueOnce:
    """The catalogue over the mounted children's tools as `public_tool` lists them, its
    `chart` op built on the schema `chart` returns, and none when it returns `None`
    (`read_catalogue`), read on first use, once every child has its tools, and kept
    until `clear`."""

    def __init__(self, chart: Callable[[], dict[str, Any] | None]) -> None:
        self._chart = chart
        self._read: Catalogue | None = None

    async def __call__(self) -> Catalogue:
        if self._read is None:
            self._read = await read_catalogue(CHILDREN, shape=public_tool, chart=self._chart())
        return self._read

    def clear(self) -> None:
        """Drop the kept catalogue, so the next use reads it again."""
        self._read = None


class PassthroughListing(Transform):
    """Lists each tool of `PASSTHROUGH_TOOLS` with its description cut to its first
    sentence and its schema's descriptions to theirs (`trim_descriptions`). A lookup
    by name returns the tool as its child declares it, since only the listing is
    shorter."""

    @override
    async def list_tools(self, tools: Sequence[Tool]) -> Sequence[Tool]:
        return [_shorter(tool) if tool.name in PASSTHROUGH_TOOLS else tool for tool in tools]


def _shorter(tool: Tool) -> Tool:
    description = first_sentence(tool.description or "", cap=PASSTHROUGH_DESCRIPTION_WORDS)
    parameters = _with_facets_shape(trim_descriptions(tool.parameters))
    return tool.model_copy(update={"description": description, "parameters": parameters})


def _with_facets_shape(schema: Any) -> Any:
    """`schema` with every `facets` property described by `FACETS_DESCRIPTION`."""
    if isinstance(schema, list):
        return [_with_facets_shape(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = {key: _with_facets_shape(value) for key, value in schema.items()}
    properties = out.get("properties")
    if isinstance(properties, dict) and isinstance(properties.get(FACETS), dict):
        properties[FACETS] = {**properties[FACETS], "description": FACETS_DESCRIPTION}
    return out
