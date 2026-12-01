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

Each key a child's refusal `fix` can carry is classed as data or prose
(`refusals.DATA_KEYS`, `refusals.PROSE_KEYS`). The keys are enumerated from every dict
the children's sources, and the analysis engine's that dfo-apis' runner refuses with,
build as a `fix` or as a `context` merged into one, and from every refusal envelope the
repo's recorded fixtures hold.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import analysis_mcp
import data_mcp
import dfo_analysis_engine
import httpx2
import presentation_mcp
import pytest
from analysis_mcp.runner_client import RUNNER_CODES, refusal_for
from analysis_mcp.tool_errors import ToolErrorCode as AnalysisCode
from analysis_mcp.tool_errors import to_tool_result as analysis_result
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
from harness.public_mcp.ops import OpResult, op_result, public_refusal, refused_op, verb_handler
from harness.public_mcp.refusals import (
    CHILD_ONLY_TOOLS,
    DATA_KEYS,
    DATA_TOOLS,
    OWN_KEYS,
    PRESENTATION_TOOLS,
    PROSE_KEYS,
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


_SERVICES = Path(__file__).resolve().parents[2]
# The names a refusal's `fix` is built under.
_FIX_NAMES = frozenset({"fix", "context"})


def _module_strings(trees: list[ast.Module]) -> dict[str, str]:
    """Every module-level string constant in `trees`, by name, so a key written as a
    constant reads as its value."""
    return {
        target.id: node.value.value
        for tree in trees
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _dict_keys(node: ast.AST, strings: Mapping[str, str]) -> set[str]:
    """The keys of the dict `node` builds, those it unpacks included."""
    if isinstance(node, ast.BinOp):
        return _dict_keys(node.left, strings) | _dict_keys(node.right, strings)
    if isinstance(node, ast.IfExp):
        return _dict_keys(node.body, strings) | _dict_keys(node.orelse, strings)
    if not isinstance(node, ast.Dict):
        return set()
    keys: set[str] = set()
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None:
            keys |= _dict_keys(value, strings)
        elif isinstance(key, ast.Constant) and isinstance(key.value, str):
            keys.add(key.value)
        elif isinstance(key, ast.Name) and key.id in strings:
            keys.add(strings[key.id])
    return keys


def _source_fix_keys() -> set[str]:
    """Every key the sources build a refusal `fix` with: a dict passed as `fix=` or
    `context=`, assigned to `fix` or `context`, or stored as `fix[key]`."""
    roots = [Path(module.__file__).parent for module in (data_mcp, analysis_mcp, presentation_mcp)]
    roots.append(Path(dfo_analysis_engine.__file__).parent)
    trees = [ast.parse(path.read_text()) for root in roots for path in root.rglob("*.py")]
    trees.append(ast.parse((Path(public_mcp.__file__).parent / "ops.py").read_text()))
    strings = _module_strings(trees)
    keys: set[str] = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg in _FIX_NAMES:
                keys |= _dict_keys(node.value, strings)
            elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(t, ast.Name) and t.id in _FIX_NAMES for t in targets):
                    keys |= _dict_keys(node.value, strings)
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.ctx, ast.Store)
                and isinstance(node.value, ast.Name)
                and node.value.id in _FIX_NAMES
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                keys.add(node.slice.value)
    return keys


def _envelopes(node: Any) -> list[Mapping[str, Any]]:
    """Every refusal envelope, `{code, fix, ...}`, `node` holds at any depth, a JSON
    string or a refusal text's last line included."""
    if isinstance(node, Mapping):
        own = (
            [node]
            if isinstance(node.get("code"), str) and isinstance(node.get("fix"), Mapping)
            else []
        )
        return own + [found for value in node.values() for found in _envelopes(value)]
    if isinstance(node, list):
        return [found for value in node for found in _envelopes(value)]
    if isinstance(node, str) and '"fix"' in node:
        for text in (node, node.rstrip().rpartition("\n\n")[2]):
            try:
                return _envelopes(json.loads(text))
            except ValueError:
                continue
    return []


def _recorded_envelopes() -> list[Mapping[str, Any]]:
    paths = sorted(_SERVICES.glob("*/tests/**/*.json"))
    return [found for path in paths for found in _envelopes(json.loads(path.read_text()))]


def test_every_fix_key_a_child_writes_is_data_or_prose() -> None:
    written = _source_fix_keys()
    recorded = {key for envelope in _recorded_envelopes() for key in envelope["fix"]}

    assert {"detail", "candidates", "columns", "disambiguation"} <= written
    assert {"available", "suggested_window"} <= recorded
    assert set() == DATA_KEYS & PROSE_KEYS
    assert sorted((written | recorded) - DATA_KEYS - PROSE_KEYS - OWN_KEYS) == []


def _recorded_runner_refusals() -> list[tuple[str, httpx2.Response]]:
    """Each refusal dfo-apis' runner answered in the recorded replies, with the verb
    the request ran."""
    found = []
    for path in sorted(_SERVICES.glob("*/tests/fixtures/runner_replies.json")):
        for key, reply in json.loads(path.read_text()).items():
            route, _, body = key.partition(" ")
            if route != "/api/datasets/analysis" or not isinstance(reply, Mapping):
                continue
            if reply.get("status", 200) < 400 or not isinstance(reply.get("body"), Mapping):
                continue
            verb = json.loads(body)["tree"]["verb"]
            found.append((verb, httpx2.Response(reply["status"], json=reply["body"])))
    return found


async def test_a_verb_keeps_the_data_of_each_recorded_runner_refusal() -> None:
    """Every data key of the refusal analysis-mcp makes of a recorded runner refusal
    reaches the op's public refusal whole, labels with spaces in them included, unless
    it names a tool `/mcp` does not list; its prose does not. A runner verb `/mcp` runs
    no op of, such as `quotient_of`, is served as `rank`: the op names the message, not
    the data."""
    names = re.compile(r"\b(?:" + "|".join(sorted(CHILD_ONLY_TOOLS)) + r")\b")
    kept: dict[str, Any] = {}
    dropped: set[str] = set()
    recorded = _recorded_runner_refusals()
    for verb, response in recorded:
        child = analysis_result(await refusal_for(response, refs_by_root={}))
        op = verb if verb in VERBS else "rank"
        served = await verb_handler(op)({}, _Answering(child))
        child_fix = (child.structured_content or {})["fix"]
        public_fix = (served.refusal or {})["fix"]
        for key, value in child_fix.items():
            if key in PROSE_KEYS or names.search(json.dumps(value)):
                assert key not in public_fix or public_fix[key] != value, (verb, key)
                dropped.add(key)
            elif key in DATA_KEYS and key != "problems":
                assert public_fix[key] == value, (verb, key)
                kept[key] = value

    assert len(recorded) >= 10
    labels = [c["label"] for c in kept["disambiguation"]["candidates"]]
    assert any(" " in label for label in labels)
    assert {"available", "suggested_window", "distinct_stat_vars"} <= kept.keys()
    assert {"reason", "verb"} <= dropped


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


def test_a_childs_fix_keeps_its_data_whole_and_drops_its_prose() -> None:
    """Data keys travel whole, a label with spaces in it included; prose keys, keys of
    neither kind and a value naming a tool `/mcp` does not list do not."""
    candidates = [{"ref": "country/GBR", "label": "United Kingdom"}]
    refused = refused_op(
        "rank",
        code="entity_ambiguous",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message="Call describe_frame for the columns.",
        fix={
            "tool": "rank",
            "detail": "call describe_frame first",
            "columns": ["donor", "recipient"],
            "candidates": candidates,
            "next_step": "describe_frame",
            "unclassified": "kept nowhere",
        },
    )

    served = public_refusal(refused, caller=CHART_TOOL)

    assert (served.refusal or {})["fix"] == {
        "tool": "chart",
        "accepted": list(CHART_TOOL.accepted or ()),
        "columns": ["donor", "recipient"],
        "candidates": candidates,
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
