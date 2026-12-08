"""Each harness reader of a presentation-mcp reply reads `_meta` or `structuredContent`,
never the model's text (`harness.public_mcp.tools.chart.revise`,
`harness.public_mcp.tools.chart.run`, `harness.public_mcp.tools.steps.macros`,
`harness.public_mcp.ops.executor`).

Each reply is the one presentation-mcp's own tool code builds, and each reader must
return what it returns with every text block replaced by `"x"`. A step line's caveats
are read the same way (`tests/public_mcp/tools/test_steps.py`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from common.mcp.refusal import RetryMode
from fastmcp.tools import ToolResult
from harness.public_mcp.ops.executor import OpResult, op_result
from harness.public_mcp.tools.chart import revise
from harness.public_mcp.tools.chart import run as chart_run
from harness.public_mcp.tools.chart.words import FrameView
from harness.public_mcp.tools.steps import macros
from mcp.types import TextContent
from presentation_mcp import tools as presentation_tools
from presentation_mcp.assembler.contract import Refusal, WriteReply
from presentation_mcp.tools import ViewSupport
from presentation_mcp.views.app_view import notice_view

from ...support.resolved_revision import resolved_revision

_COMPONENT = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
_FRAME = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "2" * 32}
_STORED_INTENT = {"type": "line_chart", "frame_ref": _FRAME, "select": {}, "title": "Aid"}
_VIEW = {
    "dimensions": [
        {"name": "stat_var", "values": ["dcid:Oda"], "total_count": 1},
        {"name": "financingProvider", "values": ["country/DEU"], "total_count": 1},
    ],
    "coverage": ["2015", "2024"],
    "series_count": 1,
}


async def _written() -> ToolResult:
    """write_component's create, as presentation-mcp answers an MCP Apps host."""
    reply = WriteReply(
        component_id=_COMPONENT,
        revision=1,
        fact_summary={"window": {"start": "2015", "end": "2024"}},
        resolved_payload=resolved_revision("line_chart", component_id=_COMPONENT, revision=1),
        write_token="cmw_Su0XPAJuAnbLHSi2OA4haA",
    )
    return await presentation_tools._component_reply(
        reply, tool="write_component", views=ViewSupport.DECLARED, include_projection="auto"
    )


async def _described() -> ToolResult:
    """describe_component's read of the component `_written` stored, at revision 2."""
    body = {
        "component_id": _COMPONENT,
        "revision": 2,
        "stored_intent": _STORED_INTENT,
        "fact_summary": {"window": {"start": "2015", "end": "2024"}},
        "resolved_payload": resolved_revision("line_chart", component_id=_COMPONENT, revision=2),
    }
    return await presentation_tools._component_reply(
        body, tool="describe_component", views=ViewSupport.DECLARED, include_projection="auto"
    )


async def _frame_described() -> ToolResult:
    return presentation_tools._reply(_VIEW, tool="describe_frame")


async def _refused_as_a_view() -> ToolResult:
    """write_component's refusal, as presentation-mcp answers an MCP Apps host: a notice
    view in `_meta`."""
    refusal = Refusal(error="write_refused", retry=RetryMode.DO_NOT_RETRY, detail="No.")
    view = notice_view("The request was refused.", base_url="https://example.org")
    return presentation_tools._refusal_result(refusal, tool="write_component", view=view)


def _with_text_x(result: ToolResult) -> ToolResult:
    """`result` with every text block's text replaced by `"x"`."""
    content = [
        TextContent(type="text", text="x") if isinstance(block, TextContent) else block
        for block in result.content
    ]
    return ToolResult(
        content=content,
        structured_content=result.structured_content,
        meta=result.meta,
        is_error=result.is_error,
    )


def _frame_view(result: OpResult) -> Any:
    return FrameView.parse(_FRAME, result.structured_content or {}).dimensions


_READERS: list[tuple[str, Callable[[], Any], str, Callable[[OpResult], Any]]] = [
    ("component_of", _written, "write_component", revise.component_of),
    ("stored_body", _described, "describe_component", revise.stored_body),
    ("stored_intent", _described, "describe_component", revise.stored_intent),
    ("stored_revision", _described, "describe_component", revise.stored_revision),
    ("drawn_periods", _written, "write_component", chart_run._drawn_periods),
    ("frame_view", _frame_described, "describe_frame", _frame_view),
    ("macros_view", _frame_described, "describe_frame", macros._view),
    ("child_envelope", _refused_as_a_view, "write_component", lambda r: r.child),
]


@pytest.mark.parametrize(
    ("build", "tool", "reader"),
    [pytest.param(build, tool, reader, id=name) for name, build, tool, reader in _READERS],
)
async def test_a_reader_returns_the_same_with_every_text_block_replaced(
    build: Callable[[], Any], tool: str, reader: Callable[[OpResult], Any]
) -> None:
    result = await build()

    read = reader(op_result(tool, result))

    assert read
    assert reader(op_result(tool, _with_text_x(result))) == read
