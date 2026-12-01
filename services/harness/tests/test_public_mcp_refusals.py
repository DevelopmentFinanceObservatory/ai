"""The public refusal a tool or op of `/mcp` answers a child's refusal with
(`harness.public_mcp.refusals`, `harness.public_mcp.ops.public_refusal`).

The table is checked against every code each child tool behind a public tool can refuse
with, enumerated from each child's own registry where it keeps one and from its refusal
constructors where it does not:

- data-mcp's `describe`, `get_skill` and `sources`, which `describe` calls: its
  `ToolErrorCode`;
- analysis-mcp's verbs, which `run_steps` runs and the macros and `chart` call: its
  `ToolErrorCode`, and `RUNNER_CODES`, the codes the platform code registry maps to the
  analysis runner, which a verb passes through;
- presentation-mcp's `describe_frame`, `describe_component` and `write_component`, which
  `chart` and `describe` call: every `Refusal(error=...)` its source builds, and the
  registry's codes for the platform routes it calls, which it passes through;
- every child tool: the refusals `ChildExecutor` builds itself, and, for a tool taking a
  frame, the refusal of a bare `spec_` id dfo-apis would not register.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import presentation_mcp
import pytest
from analysis_mcp.runner_client import RUNNER_CODES
from analysis_mcp.tool_errors import ToolErrorCode as AnalysisCode
from common.refusal import REFUSAL_META_KEY, RetryMode
from common.refusal_result import refusal_result
from data_mcp.tool_errors import ToolErrorCode as DataCode
from data_mcp.tool_errors import ToolRefusal, to_tool_result
from dfo_spec_kit.registry import REGISTRY
from harness import public_mcp
from harness.combined_mcp import CHILDREN
from harness.public_mcp.catalogue import (
    DESCRIBE,
    DESCRIBE_SCHEMA,
    OPS,
    TOOL_ORDER,
    VERBS,
    Catalogue,
    read_catalogue,
)
from harness.public_mcp.chart import CHART_TOOL
from harness.public_mcp.describe import describe_ref
from harness.public_mcp.ops import OpResult, op_result, public_refusal, refused_op
from harness.public_mcp.refusals import (
    CHILD_ONLY_TOOLS,
    DATA_TOOLS,
    PRESENTATION_TOOLS,
    PUBLIC_REFUSALS,
    UNMAPPED,
    public_message,
)
from harness.public_parent import public_tool
from mcp.types import TextContent
from presentation_mcp.server import PUBLIC_SHAPES as PRESENTATION_SHAPES

# The platform routes presentation-mcp calls, as the code registry names them.
_PRESENTATION_ENDPOINTS = frozenset(
    {"presentation.write", "presentation.component_read", "presentation.frames", "platform.any"}
)
# What `/mcp` lists: its tools, and the ops of a `run_steps` step.
_CALLABLE = frozenset((*TOOL_ORDER, *OPS))
_ACCEPTED = list(DESCRIBE_SCHEMA["properties"])


def _keyword_strings(path: Path, *, call: str, keyword: str) -> set[str]:
    """Every string literal passed as `keyword` to a call of `call` in `path`."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if name != call:
            continue
        for kw in node.keywords:
            if (
                kw.arg == keyword
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
            ):
                found.add(kw.value.value)
    return found


def _presentation_codes() -> set[str]:
    source = Path(presentation_mcp.__file__).parent
    built = set().union(
        *(_keyword_strings(path, call="Refusal", keyword="error") for path in source.glob("*.py"))
    )
    passed = {
        entry.code
        for entry in REGISTRY
        if entry.classification == "refusal"
        and any(mapping.endpoint in _PRESENTATION_ENDPOINTS for mapping in entry.mappings)
    }
    return built | passed


def _emitted() -> dict[str, set[str]]:
    """Every code each child tool behind a public tool can refuse with."""
    executor = _keyword_strings(
        Path(public_mcp.__file__).parent / "ops.py", call="refused_op", keyword="code"
    )
    unregistered = str(
        ToolRefusal.spec_not_registered(tool="t", spec_id="s", upstream_code=None, detail=None).code
    )
    data = {str(code) for code in DataCode} | executor
    analysis = {str(code) for code in AnalysisCode} | set(RUNNER_CODES) | executor | {unregistered}
    presentation = _presentation_codes() | executor | {unregistered}
    return {
        **dict.fromkeys(DATA_TOOLS, data),
        **dict.fromkeys(VERBS, analysis),
        **dict.fromkeys(PRESENTATION_TOOLS, presentation),
    }


def test_the_enumeration_reads_every_source() -> None:
    """Each source the enumeration reads gives codes, so a scan that finds nothing
    fails here rather than passing the table vacuously."""
    emitted = _emitted()

    assert {"tool_not_found", "request_invalid", "internal_error"} <= emitted["rank"]
    assert {"write_refused", "transient_unavailable", "frame_ref_incomplete"} <= emitted[
        "write_component"
    ]
    assert "skill_not_found" in emitted["get_skill"]
    assert "recipe_frozen" in emitted["growth"]


def test_every_code_a_child_tool_behind_mcp_emits_has_a_public_refusal() -> None:
    missing = sorted(
        (tool, code)
        for tool, codes in _emitted().items()
        for code in codes
        if (tool, code) not in PUBLIC_REFUSALS
    )

    assert missing == []


async def test_no_public_refusal_names_a_tool_mcp_does_not_list() -> None:
    served = {tool.name for child in CHILDREN for tool in await child.list_tools()}
    unlisted = {*served, *PRESENTATION_SHAPES, "describe_component"} - _CALLABLE
    names = re.compile(r"\b(" + "|".join(sorted(unlisted)) + r")\b")

    assert unlisted == CHILD_ONLY_TOOLS
    named = {
        (tool, code): found
        for (tool, code), message in {**PUBLIC_REFUSALS, ("", ""): UNMAPPED}.items()
        if (found := names.findall(message))
    }
    assert named == {}


@pytest.fixture
async def catalogue() -> Catalogue:
    return await read_catalogue(CHILDREN, shape=public_tool)


class _Answering:
    """An executor answering every call with `answer`, recording each call."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.calls: list[str] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append(tool)
        return op_result(tool, self.answer)


@pytest.mark.parametrize(
    ("ref", "child_fix"),
    [
        pytest.param(
            "country/KEN",
            {"tool": "describe", "problems": ["ids: too many ids"], "accepted": ["ids"]},
            id="data-mcp-describe",
        ),
        pytest.param(
            "skill:dfo",
            {
                "tool": "get_skill",
                "problems": ["skill_id: not an id"],
                "accepted": ["skill_id", "path"],
            },
            id="get-skill",
        ),
    ],
)
async def test_describe_answers_a_childs_refusal_naming_its_own_arguments(
    ref: str, child_fix: dict[str, Any], catalogue: Catalogue
) -> None:
    """A child's `accepted` and problems name the child's arguments; `describe` takes
    each of them as `ref`."""
    refused = refusal_result(
        code="request_invalid",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message="The request was invalid at /ids: describe_frame said no.",
        fix=child_fix,
    )
    executor = _Answering(refused)

    result = await describe_ref({"ref": ref}, catalogue=catalogue, executor=executor)

    envelope = result.refusal or {}
    assert envelope["fix"] == {"tool": DESCRIBE, "accepted": _ACCEPTED, "problems": ["ref"]}
    assert json.loads(result.text.splitlines()[-1])["fix"] == envelope["fix"]
    assert "said no" not in result.text


async def test_describe_keeps_what_resolved_before_a_refusal(catalogue: Catalogue) -> None:
    """data-mcp's `describe` answers ids it holds before refusing the rest; the public
    refusal keeps that preamble and drops the child's message."""
    child = ToolRefusal.node_not_held(dcids=["country/XXX"])
    refused = to_tool_result(child, preamble="Kenya (country/KEN): a country.")
    executor = _Answering(refused)

    result = await describe_ref(
        {"ref": ["country/KEN", "country/XXX"]},
        catalogue=catalogue,
        executor=executor,
    )

    first, last = result.content
    assert isinstance(first, TextContent) and isinstance(last, TextContent)
    assert first.text == "Kenya (country/KEN): a country."
    assert last.text.startswith(public_message("describe", "node_not_held", name=DESCRIBE))
    assert child.message not in result.text
    assert result.code == "node_not_held"


async def test_describe_refuses_a_bare_ops_id_before_any_call(catalogue: Catalogue) -> None:
    executor = _Answering(None)

    result = await describe_ref(
        {"ref": "ops_" + "2" * 32},
        catalogue=catalogue,
        executor=executor,
    )

    assert executor.calls == []
    assert result.code == "frame_ref_incomplete"
    assert (result.refusal or {})["fix"] == {"tool": DESCRIBE, "argument": "ref"}
    assert "pass ref as the {spec_id, content_version} pair" in result.text


def test_a_refusal_drawn_as_a_view_is_read_from_its_envelope() -> None:
    """presentation-mcp answers a client that draws views with a notice view in
    `structuredContent`; the refusal is read from its envelope line and `_meta`, and the
    chart answers it with the table's message."""
    view = {"view": "notice", "text": "The request was refused: use write_component."}
    child_fix = {"pointer": "/intent/select", "values": {"donor": ["country/USA"]}}
    refused = refusal_result(
        code="binding_invalid",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message="The select names no donor; call write_component again.",
        fix=child_fix,
        structured_content=view,
    )

    read = op_result("write_component", refused)
    served = public_refusal(read, caller=CHART_TOOL)

    assert read.refusal == {
        "code": "binding_invalid",
        "retry_mode": "correct_and_retry",
        "fix": child_fix,
    }
    envelope = served.refusal or {}
    assert envelope["message"] == public_message("write_component", "binding_invalid", name="chart")
    assert envelope["fix"] == {
        "tool": "chart",
        "accepted": list(CHART_TOOL.accepted or ()),
        "values": {"donor": ["country/USA"]},
        "expanded_call": {"pointer": "/intent/select"},
    }
    assert "write_component" not in served.text
    assert (refused.meta or {})[REFUSAL_META_KEY]["code"] == served.code


def test_a_childs_prose_and_unlisted_names_stay_out_of_the_public_fix() -> None:
    refused = refused_op(
        "rank",
        code="role_ambiguous",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message="Call describe_frame for the columns.",
        fix={
            "tool": "rank",
            "detail": "call describe_frame first",
            "columns": ["donor", "recipient"],
            "next": "describe_frame",
        },
    )

    served = public_refusal(refused, caller=CHART_TOOL)

    assert (served.refusal or {})["fix"] == {
        "tool": "chart",
        "accepted": list(CHART_TOOL.accepted or ()),
        "columns": ["donor", "recipient"],
    }
    assert "describe_frame" not in served.text


def test_a_code_outside_the_table_answers_the_unmapped_message() -> None:
    refused = refused_op(
        "rank",
        code="new_runner_code",
        retry_mode=RetryMode.DO_NOT_RETRY,
        message="rank refused.",
        fix={},
    )

    served = public_refusal(refused, caller=CHART_TOOL)

    assert (served.refusal or {})["message"] == UNMAPPED.replace("{name}", "chart")
    assert served.code == "new_runner_code"
