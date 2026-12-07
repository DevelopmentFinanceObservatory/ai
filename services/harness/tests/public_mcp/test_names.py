"""Every tool a `/mcp` result names is a tool `/mcp` lists or a `run_steps` op.

The corpus is the recorded replies the repo holds, each served as `/mcp` serves it:

- `fixtures/public_mcp/public_mcp_chart_replies.json`, the `describe_frame`, `rank` and
  `write_component` replies deployed dev gave to charts: each as the `chart` tool answers
  it (`harness.public_mcp.ops.answers.as_tool_result`), a refusal as the chart's own and a success
  with the text `chart` writes (`harness.public_mcp.tools.chart.run.answer_text`), and each
  frame read as the `describe` tool answers it;
- presentation-mcp's recorded `describe_component` result, taken with
  `include_projection` left at `auto`, whose projection is the one a chart's write
  carries to a host that draws views: as a chart's answer;
- data-mcp's recorded Search answers (`resolve_*.json`, and `search_climate_finance_weak.json`
  here), as `search`'s digest on `/mcp` (`data_mcp.search.digest.render_digest` with
  `harness.public_mcp.server.middleware.PUBLIC_SOURCES_POINTER`, as `shape_result` renders it);
- the recorded mint manifests (data-mcp's `mint_composite_kenya_education.json` and
  `mint_crs_health_every_party.json`, and `mint_manifest_*.json` here), as `get_data`'s
  digest (`data_mcp.get_data.statistics_digest.render_get_data_digest`);
- dfo-apis' recorded problem documents, parsed as data-mcp's client parses them: the
  datasets service's (data-mcp's `failed_operation_problems.json`) as `get_data` and
  `export_data` refuse them, and Search's (data-mcp's `resubmit_scope_switch.json` and
  `share_wholes_through_search.json` here) as `search` refuses them. `/mcp` serves these
  three tools' refusals with their envelope in `_meta` (`shape_result`).

A name counts where a refusal's envelope (`envelope_of`) holds it in `fix.tool` or
`fix.op`, at any depth, where a refusal's text or `_meta` holds it as a word, and where
a success's text or `_meta` puts it in backticks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.mcp.meta_keys import (
    REFUSAL_META_KEY,
    SEARCH_DOCUMENTS_META_KEY,
    SEARCH_ENVELOPE_META_KEY,
)
from data_mcp.export.tool import _refusal as export_refusal
from data_mcp.get_data.manifest import strip_manifest
from data_mcp.get_data.statistics_digest import render_get_data_digest
from data_mcp.refusals.refusal import from_upstream_error, to_tool_result
from data_mcp.search.digest import render_digest
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings
from data_mcp.sources import named as sources_named
from data_mcp.upstream.client import UpstreamClient
from fastmcp.tools.base import ToolResult
from harness.public_mcp.catalogue import (
    CHART,
    DESCRIBE,
    DESCRIBE_SCHEMA,
    OPS,
    TOOL_ORDER,
    chart_schema,
)
from harness.public_mcp.combined import CHILDREN
from harness.public_mcp.ops.answers import as_tool_result
from harness.public_mcp.ops.executor import OpResult, op_result
from harness.public_mcp.server.middleware import PUBLIC_SOURCES_POINTER, shape_result
from harness.public_mcp.tools.chart.run import answer_text
from mcp.types import TextContent
from presentation_mcp.server import PUBLIC_SHAPES as PRESENTATION_SHAPES
from presentation_mcp.tools import ViewSupport
from testkit.harness.chart_limits import LIMITS

from ..support.public_mcp.public_mcp_server import envelope_of

_FIXTURES = Path(__file__).parents[1] / "fixtures"
_DATA_FIXTURES = Path(__file__).resolve().parents[3] / "data-mcp/tests/fixtures"
_PRESENTATION_FIXTURES = Path(__file__).resolve().parents[3] / "presentation-mcp/tests/fixtures"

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
            meta=reply.get("meta"),
        ),
    )


def _tool_result(
    *, content: list[str], structured: Any, is_error: bool, meta: dict[str, Any] | None = None
) -> ToolResult:
    return ToolResult(
        content=[TextContent(type="text", text=text) for text in content],
        structured_content=structured,
        meta=meta,
        is_error=is_error,
    )


def _as_chart(result: OpResult) -> ToolResult:
    """`result` as the `chart` tool answers it: a refusal as the chart's own, and a
    success as a create's text (`answer_text`) for a client the server cannot see the
    capabilities of, with its `structuredContent` and `_meta`."""
    if result.ok:
        text = answer_text(result, action="create", views=ViewSupport.UNKNOWN)
        result = OpResult(
            op=CHART,
            content=[TextContent(type="text", text=text)],
            meta=result.meta,
            structured_content=result.structured_content,
        )
    return as_tool_result(result, tool=CHART, accepted=list(chart_schema(LIMITS)["properties"]))


def _as_describe(result: OpResult) -> ToolResult:
    return as_tool_result(result, tool=DESCRIBE, accepted=list(DESCRIBE_SCHEMA["properties"]))


def _text_result(text: str) -> ToolResult:
    return ToolResult(content=[TextContent(type="text", text=text)])


def _corpus() -> Iterator[tuple[str, ToolResult]]:
    chart_replies = json.loads(
        (_FIXTURES / "public_mcp" / "public_mcp_chart_replies.json").read_text()
    )
    for index, reply in enumerate(chart_replies):
        result = _served(reply)
        yield f"chart_replies[{index}]({reply['tool']}) as chart", _as_chart(result)
        if reply["tool"] == "describe_frame":
            yield f"chart_replies[{index}] as describe", _as_describe(result)
    component = json.loads((_PRESENTATION_FIXTURES / "describe_component_result.json").read_text())
    written = op_result(
        "write_component",
        _tool_result(
            content=[block["text"] for block in component["content"]],
            structured=component.get("structuredContent"),
            is_error=bool(component.get("isError")),
            meta=component.get("_meta"),
        ),
    )
    yield "describe_component_result as chart", _as_chart(written)
    searches = sorted(_DATA_FIXTURES.glob("definitions/resolve_*.json"))
    searches.append(_FIXTURES / "public_mcp" / "search_climate_finance_weak.json")
    for path in searches:
        digest = render_digest(json.loads(path.read_text()), sources_pointer=PUBLIC_SOURCES_POINTER)
        yield f"{path.name} as search", _text_result(digest)
    for name, manifest in _mint_manifests():
        digest = render_get_data_digest(
            manifest=manifest,
            entity_labels={},
            dropped_roles=[],
        )
        yield f"{name} as get_data", _text_result(digest)
    for name, problem in _problems(
        _DATA_FIXTURES / "definitions" / "failed_operation_problems.json"
    ):
        error = _parsed(problem)
        yield (
            f"{name} as get_data",
            _passed("get_data", from_upstream_error(error, tool="get_data")),
        )
        exported = export_refusal(error, frame=_EXPORTED, export_format="csv")
        yield f"{name} as export_data", _passed("export_data", exported)
    for name, problem in _search_problems():
        yield (
            f"{name} as search",
            _passed("search", from_upstream_error(_parsed(problem), tool="search")),
        )


_EXPORTED = {
    "spec_id": "spec_00000000000000000000000000000000",
    "content_version": "cv_00000000000000000000000000000000",
}


def _mint_manifests() -> Iterator[tuple[str, Any]]:
    every_party = json.loads(
        (_DATA_FIXTURES / "get_data" / "mint_crs_health_every_party.json").read_text()
    )
    payloads = {
        "mint_composite_kenya_education": json.loads(
            (_DATA_FIXTURES / "get_data" / "mint_composite_kenya_education.json").read_text()
        ),
        **{f"mint_crs_health_every_party[{k}]": v["manifest"] for k, v in every_party.items()},
        "mint_manifest_recent_years": json.loads(
            (_FIXTURES / "studio" / "mint_manifest_recent_years.json").read_text()
        ),
        "mint_manifest_donor_open_axis": json.loads(
            (_FIXTURES / "public_mcp" / "mint_manifest_donor_open_axis.json").read_text()
        )["manifest"],
    }
    for name, payload in payloads.items():
        yield name, strip_manifest(payload)


def _problems(path: Path) -> Iterator[tuple[str, Mapping[str, Any]]]:
    for case, bodies in json.loads(path.read_text()).items():
        for stage, body in bodies.items():
            yield f"{path.stem}[{case}.{stage}]", body


def _search_problems() -> Iterator[tuple[str, Mapping[str, Any]]]:
    switch = json.loads((_DATA_FIXTURES / "definitions" / "resubmit_scope_switch.json").read_text())
    yield "resubmit_scope_switch", switch["refusal"]
    wholes = json.loads((_FIXTURES / "turn" / "share_wholes_through_search.json").read_text())
    for case, answers in wholes.items():
        if isinstance(answers, Mapping) and "refused" in answers:
            yield f"share_wholes_through_search[{case}]", answers["refused"]


def _parsed(problem: Mapping[str, Any]) -> Any:
    """`problem` as data-mcp's client reads it off a response (`UpstreamError`)."""
    client = UpstreamClient(settings=Settings())
    response = httpx2.Response(problem["status"], json=dict(problem))
    return client._to_upstream_error(response)


def _passed(tool: str, refusal: Any) -> ToolResult:
    """`refusal` as `/mcp` serves `tool`'s refusal (`shape_result`)."""
    return shape_result(to_tool_result(refusal), tool=None)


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
    assert sum(bool(result.is_error) for _, result in _CORPUS) >= 2


@pytest.mark.parametrize(("name", "result"), _CORPUS, ids=[name for name, _ in _CORPUS])
async def test_a_served_result_names_only_what_mcp_lists(name: str, result: ToolResult) -> None:
    tools = await _child_tools()
    blocks = [envelope_of(result)] if result.is_error else []
    words = _WORD if result.is_error else _BACKTICKED
    texts = [block.text for block in result.content if isinstance(block, TextContent)]
    texts.append(json.dumps(result.meta or {}))
    named = {
        *_fix_names(result.structured_content or {}),
        *_fix_names(blocks),
        *(word for text in texts for word in words.findall(text) if word in tools),
    }

    assert named <= CALLABLE, name


def test_a_childs_refusal_fix_names_the_public_tool_and_its_arguments() -> None:
    """The recorded `rank` refusal, served by `chart` on `/mcp` (`shape_result`), names
    `chart` and lists `chart`'s arguments in the envelope its `_meta` carries, and sends
    no `structuredContent`."""
    chart_replies = json.loads(
        (_FIXTURES / "public_mcp" / "public_mcp_chart_replies.json").read_text()
    )
    [reply] = [r for r in chart_replies if r["tool"] == "rank" and r["is_error"]]

    served = shape_result(_as_chart(_served(reply)), tool=None)

    envelope = envelope_of(served)
    assert envelope["fix"]["tool"] == CHART
    assert envelope["fix"]["accepted"] == list(chart_schema(LIMITS)["properties"])
    assert envelope["code"] == "request_invalid"
    assert (served.meta or {})[REFUSAL_META_KEY]["code"] == "request_invalid"
    assert served.structured_content is None


async def test_a_catalogue_answer_on_mcp_keeps_its_named_documentation() -> None:
    """`search`'s digest rendered again on `/mcp` keeps the documentation data-mcp read
    for each source a catalogue answer names, and its `_meta` key stays off the wire."""
    census = {
        "ref": "dc/d/OpenDataForAfrica_KenyaCensus",
        "label": "Kenya Census",
        "kind": "dataset",
    }
    envelope = {"kind": "catalogue", "scope": {"sources": [census]}}
    child = ToolResult(
        content="unused",
        meta={
            SEARCH_ENVELOPE_META_KEY: envelope,
            SEARCH_DOCUMENTS_META_KEY: {census["ref"]: "# Kenya Census"},
        },
    )

    served = shape_result(child, tool=await data_mcp.get_tool("search"))

    [text] = served.content
    assert isinstance(text, TextContent)
    assert text.text.endswith(f"\n\n# Kenya Census\n\n{PUBLIC_SOURCES_POINTER}")
    assert served.meta is None


async def test_a_catalogue_answers_summaries_on_mcp_name_only_describe() -> None:
    """The summaries data-mcp builds for a named dataset and a named publisher name
    no tool, so `/mcp`, which serves no `sources`, points at `describe` alone."""
    census = {"ref": "dc/d/KenyaCensus", "label": "Kenya Census", "kind": "dataset"}
    knbs = {"ref": "dc/s/KNBS", "label": "KNBS", "kind": "source"}
    doc = sources_named._Documentation.model_validate(
        {"details": {"name_of_source": "Kenya Census"}, "license": {"type": "CC BY 4.0"}}
    )
    entry = sources_named.CatalogueEntry.model_validate(
        {
            "source": {"ref": knbs["ref"], "label": "KNBS"},
            "data_commons": {"id": "base", "label": "Base"},
            "datasets": [{"ref": f"dc/d/D{n}", "label": f"D{n}"} for n in range(25)],
        }
    )
    documents = {
        census["ref"]: sources_named._documentation_summary(
            census["ref"], doc, today=date(2026, 12, 2)
        ),
        knbs["ref"]: sources_named.publisher_summary(knbs["ref"], "KNBS", [entry]),
    }
    child = ToolResult(
        content="unused",
        meta={
            SEARCH_ENVELOPE_META_KEY: {"kind": "catalogue", "scope": {"sources": [census, knbs]}},
            SEARCH_DOCUMENTS_META_KEY: documents,
        },
    )

    served = shape_result(child, tool=await data_mcp.get_tool("search"))

    [text] = served.content
    assert isinstance(text, TextContent)
    # The publisher's summary lists every one of its 25 datasets, each on its own line.
    listed = [line for line in text.text.splitlines() if line.startswith("- D")]
    assert listed == [f"- D{n} [dc/d/D{n}]" for n in range(25)]
    assert " more." not in text.text
    assert "`sources`" not in text.text
    assert text.text.endswith(PUBLIC_SOURCES_POINTER)
