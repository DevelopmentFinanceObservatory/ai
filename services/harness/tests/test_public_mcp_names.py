"""Every tool a `/mcp` result names is a tool `/mcp` lists or a `run_steps` op.

The corpus is the recorded replies the repo holds, each served as `/mcp` serves it:

- `fixtures/public_mcp_chart_replies.json`, the `describe_frame`, `rank` and
  `write_component` replies deployed dev gave to charts: each as a chart's answer, a
  refusal as the chart's own (`harness.public_mcp.ops.public_refusal`) and a success in
  `/mcp`'s words (`harness.public_mcp.chart.in_public_words`), and each frame read as
  `describe`'s;
- presentation-mcp's recorded `describe_component` result, taken with
  `include_projection` left at `auto`, whose projection is the one a chart's write
  carries to a host that draws views: as a chart's answer;
- data-mcp's recorded Search answers (`resolve_*.json`, and `search_climate_finance_weak.json`
  here), as `search`'s digest (`data_mcp.digest.render_digest`).

A name counts where a refusal's `fix.tool` or `fix.op` holds it, at any depth, where a
refusal's text holds it as a word, and where a success's text puts it in backticks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from data_mcp.digest import render_digest
from fastmcp.tools.base import ToolResult
from harness.combined_mcp import CHILDREN
from harness.public_mcp.catalogue import CHART, OPS, TOOL_ORDER
from harness.public_mcp.chart import CHART_SCHEMA, CHART_TOOL, in_public_words
from harness.public_mcp.describe import CALLER as DESCRIBE_CALLER
from harness.public_mcp.ops import OpResult, op_result, public_refusal
from mcp.types import TextContent
from presentation_mcp.server import PUBLIC_SHAPES as PRESENTATION_SHAPES

_FIXTURES = Path(__file__).parent / "fixtures"
_DATA_FIXTURES = Path(__file__).resolve().parents[2] / "data-mcp/tests/fixtures"
_PRESENTATION_FIXTURES = Path(__file__).resolve().parents[2] / "presentation-mcp/tests/fixtures"

# What a caller of `/mcp` can call: its tools, and the ops of a `run_steps` step.
CALLABLE = frozenset((*TOOL_ORDER, *OPS))
_BACKTICKED = re.compile(r"`([a-z_]+)`")
_WORD = re.compile(r"\b([a-z_]+)\b")


async def _child_tools() -> frozenset[str]:
    """Every tool the mounted children serve. presentation-mcp registers its tools at
    startup, so its names are those its public shapes and `describe_component` cover."""
    served = {tool.name for child in CHILDREN for tool in await child.list_tools()}
    return frozenset({*served, *PRESENTATION_SHAPES, "describe_component"})


def _served(reply: Mapping[str, Any]) -> OpResult:
    return op_result(
        reply["tool"],
        _tool_result(
            content=[block["text"] for block in reply["content"]],
            structured=reply.get("structured"),
            is_error=reply["is_error"],
        ),
    )


def _tool_result(*, content: list[str], structured: Any, is_error: bool) -> ToolResult:
    return ToolResult(
        content=[TextContent(type="text", text=text) for text in content],
        structured_content=structured,
        is_error=is_error,
    )


def _as_chart(result: OpResult) -> OpResult:
    """`result` as a chart answers it: a refusal as the chart's own, and a success in
    `/mcp`'s words."""
    if not result.ok:
        return public_refusal(result, caller=CHART_TOOL)
    return OpResult(op=CHART, content=[in_public_words(block) for block in result.content])


def _corpus() -> Iterator[tuple[str, OpResult]]:
    chart_replies = json.loads((_FIXTURES / "public_mcp_chart_replies.json").read_text())
    for index, reply in enumerate(chart_replies):
        result = _served(reply)
        yield f"chart_replies[{index}]({reply['tool']}) as chart", _as_chart(result)
        if reply["tool"] == "describe_frame":
            described = public_refusal(result, caller=DESCRIBE_CALLER)
            yield f"chart_replies[{index}] as describe", described
    component = json.loads((_PRESENTATION_FIXTURES / "describe_component_result.json").read_text())
    written = op_result(
        "write_component",
        _tool_result(
            content=[block["text"] for block in component["content"]],
            structured=component.get("structuredContent"),
            is_error=bool(component.get("isError")),
        ),
    )
    yield "describe_component_result as chart", _as_chart(written)
    searches = sorted(_DATA_FIXTURES.glob("resolve_*.json"))
    searches.append(_FIXTURES / "search_climate_finance_weak.json")
    for path in searches:
        digest = render_digest(json.loads(path.read_text()))
        yield (
            f"{path.name} as search",
            OpResult(op="search", content=[TextContent(type="text", text=digest)]),
        )


def _fix_names(node: Any) -> Iterator[str]:
    if isinstance(node, Mapping):
        fix = node.get("fix")
        if isinstance(fix, Mapping):
            for key in ("tool", "op"):
                if isinstance(fix.get(key), str):
                    yield fix[key]
        for value in node.values():
            yield from _fix_names(value)
    elif isinstance(node, list):
        for value in node:
            yield from _fix_names(value)


_CORPUS = list(_corpus())


def test_the_corpus_holds_refusals_and_texts() -> None:
    assert len(_CORPUS) >= 30
    assert sum(not result.ok for _, result in _CORPUS) >= 2


@pytest.mark.parametrize(("name", "result"), _CORPUS, ids=[name for name, _ in _CORPUS])
async def test_a_served_result_names_only_what_mcp_lists(name: str, result: OpResult) -> None:
    tools = await _child_tools()
    blocks = [json.loads(_last_line(result))] if not result.ok else []
    words = _WORD if not result.ok else _BACKTICKED
    named = {
        *_fix_names(result.refusal or {}),
        *_fix_names(blocks),
        *(
            word
            for block in result.content
            if isinstance(block, TextContent)
            for word in words.findall(block.text)
            if word in tools
        ),
    }

    assert named <= CALLABLE, name


def _last_line(result: OpResult) -> str:
    return result.text.rstrip().splitlines()[-1]


def test_a_childs_refusal_fix_names_the_public_tool_and_its_arguments() -> None:
    """The recorded `rank` refusal, served by `chart`, names `chart` and lists `chart`'s
    arguments, in its envelope and in the JSON line its text ends with."""
    chart_replies = json.loads((_FIXTURES / "public_mcp_chart_replies.json").read_text())
    [reply] = [r for r in chart_replies if r["tool"] == "rank" and r["is_error"]]

    served = public_refusal(_served(reply), caller=CHART_TOOL)

    accepted = list(CHART_SCHEMA["properties"])
    assert (served.refusal or {})["fix"]["tool"] == CHART
    assert (served.refusal or {})["fix"]["accepted"] == accepted
    assert json.loads(_last_line(served))["fix"] == (served.refusal or {})["fix"]
    assert served.code == "request_invalid"
