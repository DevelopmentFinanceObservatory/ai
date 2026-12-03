"""The tool surface the planner's translation discovers on and compiles
against, and the planner reads skills through (`build_studio_surface`).

`harness.planner_adapter.PlannerAdapter` builds the planner on it with translation
attached to `propose_plan`, so the planner and translation meet there.
`planner.specs.planner_specs` takes a translation to run and the surface it
reads skills through, `translator.tool` takes the same surface to discover on
and compile against, and neither imports `harness`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from compiler.surface import McpSurface

from harness.conversation import current_caller_turn
from harness.mcp_deadlines import McpTimeoutPolicy
from harness.settings import Settings

if TYPE_CHECKING:
    from compiler.parent_surface import ParentSurface


def build_tool_surface(*, settings: Settings) -> McpSurface:
    """Build the loopback surface over data-mcp and analysis-mcp.

    Covers both, over the same URLs `harness.mcp_client` calls tools on: a plan
    retrieves before it computes, so it needs both, and reading the surface the way
    the executor reaches it stops the two compiling and running against different
    schemas. Constructing this opens no connection -- `McpSurface` reads each server
    when asked. `build_studio_surface` builds it under
    `studio_tool_transport="loopback"`, for Studio and for live refresh.

    Deadlines come from `harness.mcp_deadlines.McpTimeoutPolicy` -- the same
    policy `harness.mcp_client`'s `McpResolver` and `McpExecutor` build their
    own clients from, so the two paths can't drift apart. A surface built any
    other way -- `tests/translator/discovery_stub.py`,
    `tests/test_executor_integration.py` -- gets the 60 s default for every
    tool, `get_data` included, which only matters against a transport slower
    than an in-memory one.

    Calls carry the current conversation's caller and Studio turn, as
    `harness.mcp_client`'s do, so a verb the executor runs names the same
    conversation and turn as the `get_data` before it.
    """
    policy = McpTimeoutPolicy(settings=settings)
    return McpSurface(
        sources={"data-mcp": settings.data_mcp_url, "analysis-mcp": settings.analysis_mcp_url},
        call_timeouts=policy.call_timeouts,
        default_call_timeout_s=policy.default_call_timeout_s,
        list_timeout_s=policy.list_timeout_s,
        init_timeout_s=policy.init_timeout_s,
        caller=current_caller_turn,
    )


def build_studio_surface(*, settings: Settings) -> McpSurface | ParentSurface:
    """Build the surface translation discovers on, the compiler checks against,
    the planner reads skills through and the `execute` node runs plans on.

    `settings.studio_tool_transport` names how it reaches data-mcp and analysis-mcp:
    `loopback`, the per-server mounts over streamable HTTP (`build_tool_surface`), or
    `in_process`, the child servers the public parent mounts, under the vouched
    argument profile (`ParentSurface`), with the same per-tool deadlines and the
    current conversation's caller and turn. Constructing either opens no connection.
    The child servers are imported on the `in_process` branch alone, so a loopback
    process imports none of them through this module.
    """
    if settings.studio_tool_transport == "loopback":
        return build_tool_surface(settings=settings)
    # Imported here: they import every child server (see the docstring).
    from analysis_mcp.server import mcp as analysis_mcp  # noqa: PLC0415
    from compiler.parent_surface import ParentSurface  # noqa: PLC0415
    from data_mcp.server import mcp as data_mcp  # noqa: PLC0415

    from harness.public_mcp.ops import vouched_executor  # noqa: PLC0415

    policy = McpTimeoutPolicy(settings=settings)
    return ParentSurface(
        servers=(data_mcp, analysis_mcp),
        executor=vouched_executor,
        call_timeouts=policy.call_timeouts,
        default_call_timeout_s=policy.default_call_timeout_s,
        list_timeout_s=policy.list_timeout_s,
        caller=current_caller_turn,
        # The URLs `build_tool_surface` calls, which name this process's own
        # mounts under `in_process` (`Settings`).
        labels={"data-mcp": settings.data_mcp_url, "analysis-mcp": settings.analysis_mcp_url},
    )
