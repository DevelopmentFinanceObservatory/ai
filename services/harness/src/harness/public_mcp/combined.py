"""The public MCP server at `/mcp/`: the endpoint outside MCP clients connect to.

`build_combined_mcp` builds a public parent (`harness.public_mcp.server.parent`) over
data-mcp's, analysis-mcp's and presentation-mcp's server objects, and lists only the
tools in `PUBLIC_TOOLS`: `search`, `get_data`, `get_methodology` and `download_data` as
the children serve them, and `run_steps`, `chart` and `describe`, which the parent
registers itself (`harness.public_mcp`). `get_methodology` is data-mcp's `get_skill`,
which the parent's mount renames (`_rename_data_mcp_tools`) and which reads the
methodology guides alone (`harness.public_mcp.skill.serve.MethodologyCalls`). The analysis verbs and the presentation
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

`search`, `get_data`, `get_methodology` and `download_data` are listed shorter than their
children declare them (`PassthroughListing`): each description cut to its first
sentence, at most `PASSTHROUGH_DESCRIPTION_WORDS` words, and each schema description
to its first sentence, with names, types, `required`, enums and bounds unchanged.
The child's public shape (`harness.public_mcp.server.middleware.public_tool`) applies
after the transform, so a shape's paragraphs, such as `get_data`'s type columns, and its
public field texts, such as `get_data`'s `scope.facets`, are listed whole.

The parent serves the `dfo` skill (`harness.public_mcp.skill`), its plan reference
generated from the catalogue: through `describe("skill:dfo")`, the `skill://dfo/...`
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
from fastmcp.tools.tool_transform import ArgTransformConfig, ToolTransformConfig
from presentation_mcp.assembler.holder import held_release
from presentation_mcp.server import mcp as presentation_mcp

from harness.cards.rolling.cards import RollingCards
from harness.public_mcp.catalogue import (
    CHART,
    DESCRIBE,
    GET_METHODOLOGY,
    PASSTHROUGH_TOOLS,
    RENAMED_TOOLS,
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
    DfoSkill,
    DfoSkillExecutor,
    DfoSkillResources,
    DfoSkillsExtension,
    MethodologyCalls,
)
from harness.public_mcp.tools.chart.run import ChartTool, chart_handler
from harness.public_mcp.tools.describe import DescribeTool
from harness.public_mcp.tools.steps.macros import macro_handlers, stated_facts
from harness.public_mcp.tools.steps.native_rank import rank_handler
from harness.public_mcp.tools.steps.next_projection import fetched_offer, step_line
from harness.public_mcp.tools.steps.run import RUN_STEPS_COST, RunStepsListing, RunStepsTool
from harness.public_mcp.tools.steps.validate import RUN_STEPS
from harness.settings import Settings

logger = logging.getLogger("harness.combined_mcp")

COMBINED_MCP_NAME = "dfo"

# What a client reads when it connects, before it lists a tool. It names every tool
# the server lists.
COMBINED_MCP_INSTRUCTIONS = (
    "The Development Finance Observatory serves development-finance data: aid, debt and "
    "economic indicators. `search` turns a data question into dataset definitions, each "
    "with a spec_id. `get_data` fetches one as a frame and returns a summary to cite: "
    "coverage, source, and for each line of data its first, latest, lowest and highest "
    "value and its change. The rows stay on the server. `run_steps` computes rankings, "
    "totals, shares and growth over frames, so no figure needs working out by hand. To "
    "show values, `chart` draws a chart or table the user sees, and `download_data` links "
    "a file of every row of a dataset version DFO holds. `describe` explains any id a "
    'result prints, or an operation; with ref "skill:dfo" it returns the guide to these '
    "tools. `get_methodology` returns a methodology guide a result names."
)

# Every tool the server lists, with its admission cost.
PUBLIC_TOOLS: dict[str, ToolCost] = {
    "search": UNIT_TOOL_COST,
    "get_data": UNIT_TOOL_COST,
    GET_METHODOLOGY: UNIT_TOOL_COST,
    "download_data": UNIT_TOOL_COST,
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

# The name data-mcp's `describe` takes on this parent, where it is never listed.
_DATA_MCP_DESCRIBE = "data_mcp_describe"

# data-mcp's `get_skill` as this parent lists it: a methodology guide by id, since
# `describe("skill:dfo")` reads the guide to the tools. Each text is one sentence, so the
# listing (`PassthroughListing`) keeps it whole.
_METHODOLOGY = ToolTransformConfig(
    name=GET_METHODOLOGY,
    title="Get a methodology guide",
    description=(
        "Returns a DFO methodology guide by the id a search result lists: its SKILL.md "
        "verbatim and its file list, or one file when `path` is given."
    ),
    arguments={
        "skill_id": ArgTransformConfig(
            description="A methodology guide id, exactly as a search result lists it."
        ),
        "digest": ArgTransformConfig(description="The digest a page's closing line names."),
    },
)

# Each name no tool carries whose work a listed tool does: `get_methodology` does the
# work of data-mcp's `get_skill` and reads one file of a guide when `path` is set, and
# `run_steps`, `chart` and `describe` do the work of the tools `/mcp` once listed.
_MERGED_NAMES: dict[str, MergedName] = {
    "get_skill": MergedName(
        call=(
            "Call get_methodology with the same skill_id for a methodology guide a search "
            'result lists, or describe with ref "skill:dfo" for the guide to these tools.'
        ),
        fix={"tool": GET_METHODOLOGY, "argument": "skill_id"},
    ),
    "get_skill_file": MergedName(
        call="Call get_methodology with the same skill_id, path, offset and digest.",
        fix={"tool": GET_METHODOLOGY, "argument": "path"},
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
            "Call chart with frame_ref, the frame to draw, and a recipe; to change a chart, "
            "call chart again with the changed arguments."
        ),
        fix={"tool": "chart"},
    ),
    "export_data": MergedName(
        call=(
            "Call download_data with frame_ref, the {spec_id, content_version} pair of a "
            "dataset get_data fetched."
        ),
        fix={"tool": "download_data", "argument": "frame_ref"},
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
        # download_data reads only a file a version already holds and refuses a bare
        # `spec_` id itself, so a call to it imports nothing to `/v2` first.
        imported_tools=frozenset(PASSTHROUGH_TOOLS) - {"download_data"},
        lifespan=chart.lifespan,
    )
    parent.add_tool(
        RunStepsTool.build(
            catalogue=catalogue,
            handlers={
                **HANDLERS,
                "rank": rank_handler("rank", HANDLERS["rank"]),
                "top_n": rank_handler("top_n", HANDLERS["top_n"]),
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
    _rename_data_mcp_tools(parent)
    parent.add_middleware(RunStepsListing(catalogue=catalogue))
    parent.add_middleware(MethodologyCalls())
    parent.add_transform(DfoSkillResources(skill=skill))
    parent.add_transform(PassthroughListing())
    # An allowlist, since presentation-mcp mounts its tools at startup.
    parent.disable(components={"tool"})
    parent.enable(names=set(PUBLIC_TOOLS), components={"tool"})
    return parent


def _rename_data_mcp_tools(parent: FastMCP) -> None:
    """Rename data-mcp's tools on `parent`'s mount of it: `describe` to a name the
    allowlist leaves out, so the parent's own `describe` is the only one listed and
    called, and `get_skill` to `get_methodology` (`_METHODOLOGY`). The parent's
    `describe` still reaches data-mcp's `describe` for graph ids and its `get_skill` for
    skills, on the child itself, and Studio calls both under their own names."""
    rename = ToolTransform(
        {
            DESCRIBE: ToolTransformConfig(name=_DATA_MCP_DESCRIBE),
            RENAMED_TOOLS[GET_METHODOLOGY]: _METHODOLOGY,
        }
    )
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
    parameters = trim_descriptions(tool.parameters)
    return tool.model_copy(update={"description": description, "parameters": parameters})
