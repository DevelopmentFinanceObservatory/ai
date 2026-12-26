"""The public refusal a tool or op of `/mcp` answers a child's refusal with
(`harness.public_mcp.ops.refusals`, `harness.public_mcp.ops.answers.public_refusal`).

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

The data a row carries (`Row.data`) is checked against the refusals dfo-apis' runner
answered in the recorded replies. The non-interference test serves two child refusals
that agree on what a public refusal may read and differ in everything else through every
boundary a caller of `/mcp` meets, and checks the two answers are the same bytes.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import json
import logging
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import httpx2
import pytest
from analysis_mcp.errors.codes import ToolErrorCode as AnalysisCode
from analysis_mcp.errors.refusal import ToolRefusal as AnalysisRefusal
from analysis_mcp.errors.refusal import to_tool_result as analysis_result
from analysis_mcp.runner.legacy.client import RUNNER_CODES, refusal_for
from common.mcp.meta_keys import REFUSAL_META_KEY, STEPS_META_KEY
from common.mcp.refusal import RefusalEnvelope, RetryMode
from common.mcp.refusal_result import refusal_result
from common.service.call_limit import CallDeadline, use_call_deadline
from common.service.lifecycle import LIFECYCLE
from data_mcp.refusals.codes import ToolErrorCode as DataCode
from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.refusals.refusal import to_tool_result as data_result
from dfo_spec_kit.registry import REGISTRY
from fastmcp import Client, FastMCP
from fastmcp.tools.base import ToolResult
from harness import public_mcp
from harness.public_mcp.catalogue import (
    CHART,
    DATA_TOOLS,
    DESCRIBE,
    DESCRIBE_SCHEMA,
    OP_ARGUMENTS,
    OPS,
    PRESENTATION_TOOLS,
    TOOL_ORDER,
    VERBS,
    Catalogue,
    read_catalogue,
)
from harness.public_mcp.codes import PUBLIC_CODES
from harness.public_mcp.combined import CHILDREN, build_combined_mcp
from harness.public_mcp.ops.answers import as_tool_result, public_refusal
from harness.public_mcp.ops.executor import (
    ChildExecutor,
    OpExecutor,
    OpResult,
    op_result,
    recording_writes,
    verb_handler,
)
from harness.public_mcp.ops.refusals import (
    DIRECT_VERBS,
    OP_ROWS,
    PUBLIC_REFUSALS,
    RESERVED,
    UNMAPPED,
    ChildRefusal,
    Row,
    narrowed,
    public_envelope,
    row_of,
    stamped,
)
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.tools.chart.run import ChartTool, chart_handler
from harness.public_mcp.tools.describe import DescribeTool, describe_ref
from harness.public_mcp.tools.steps.macros import macro_handlers
from harness.public_mcp.tools.steps.run import run_steps
from harness.public_mcp.tools.steps.validate import schema_problems
from harness.settings import Settings
from mcp.types import TextContent
from presentation_mcp import server as presentation_mcp_server
from presentation_mcp.server import PUBLIC_SHAPES as PRESENTATION_SHAPES
from testkit.v2_contract import contract, route_codes

from ...support.public_mcp.presentation_refusal_codes import presentation_refusal_codes
from ...support.public_mcp.public_mcp_macros import stated_move_facts
from ...support.public_mcp.public_mcp_server import recorded_release_platform
from ...support.public_mcp.refusal_leaves import unstated

# The platform routes presentation-mcp calls, as the code registry names them.
_PRESENTATION_ENDPOINTS = frozenset(
    {"presentation.write", "presentation.component_read", "presentation.frames", "platform.any"}
)
# What `/mcp` lists: its tools, and the ops of a `run_steps` step.
_CALLABLE = frozenset((*TOOL_ORDER, *OPS))
_SERVICES = Path(__file__).resolve().parents[4]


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


def _executor_codes() -> set[str]:
    """Every code `ChildExecutor` refuses a call with itself: the second argument of
    each `_refused_child` call in `ops/executor.py`."""
    tree = ast.parse((Path(public_mcp.__file__).parent / "ops" / "executor.py").read_text())
    return {
        node.args[1].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_refused_child"
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    }


_V2_ROUTES = (
    ("POST", "/v2/components"),
    ("GET", "/v2/components/{id}"),
    ("GET", "/v2/datasets/{id}/versions/{cv}"),
)


def _presentation_codes() -> set[str]:
    passed = {
        entry.code
        for entry in REGISTRY
        if entry.classification == "refusal"
        and any(mapping.endpoint in _PRESENTATION_ENDPOINTS for mapping in entry.mappings)
    }
    # `/v2/components` and its frame views answer these under `V2_COMPONENTS_ENABLED`.
    # A rebuild's refusal reaches the caller under one of them.
    return (
        presentation_refusal_codes()
        | passed
        | set().union(*(route_codes(*route) for route in _V2_ROUTES))
    )


def _emitted() -> dict[str, set[str]]:
    """Every code each child tool behind a public tool can refuse with."""
    executor = _executor_codes()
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


# The keys of each recorded runner refusal's `fix` its row does not carry: prose, the
# child's own argument names and pointers, and values a caller already holds.
_NOT_CARRIED = {
    "composed_unit_sum_unsupported": {"side", "verb"},
    "growth_gap_year": set(),
    "place_levels_mixed": set(),
    "quotient_of_side_unit_unsupported": {"reason", "side", "unit"},
    "role_ambiguous": {"parameter"},
    "snapshot_not_found": {"spec_id", "content_version", "latest"},
    "unit_heterogeneous": {"parameter", "disambiguation"},
    "coverage_insufficient": set(),
}


async def test_a_verb_carries_its_rows_data_of_each_recorded_runner_refusal() -> None:
    """Each data key a code's row names reaches the op's public refusal whole, labels
    with spaces in them included, and the keys of the recorded refusals it leaves out
    are the ones `_NOT_CARRIED` lists, so a new recorded key fails here until it is
    placed. A runner verb `/mcp` runs no op of, such as `quotient_of`, is served as
    `rank`: the op names the message, not the data."""
    recorded = _recorded_runner_refusals()
    left_out: dict[str, set[str]] = {}
    for verb, response in recorded:
        child = analysis_result(await refusal_for(response, refs_by_root={}))
        op = verb if verb in VERBS else "rank"
        served = public_refusal(await verb_handler(op)({}, _Answering(child)), name=op)
        child_fix = (child.structured_content or {})["fix"]
        code = (child.structured_content or {})["code"]
        public_fix = (served.refusal or {})["fix"]
        data = PUBLIC_REFUSALS[(op, code)].data
        # A place type column and its types cross as the levels they name, in nouns.
        worded = {"column", "types"} if "place_levels" in public_fix else set()
        for key in data:
            if key in child_fix and key not in worded:
                assert public_fix[key] == child_fix[key], (verb, key)
        left_out.setdefault(code, set()).update(set(child_fix) - set(data))

    assert len(recorded) >= 10
    assert left_out == _NOT_CARRIED


# Values for the constructor arguments whose value picks a branch, each tried.
_CONSTRUCTOR_VALUES: dict[str, tuple[Any, ...]] = {
    "column": ("place", "financingProvider_party_kind"),
    "types": ((), ("Country", "Continent")),
    "action": ("retry", "fix", "stop"),
    "available": ((), ("financingProvider_type",)),
    "code": (AnalysisCode("compare_no_key_matched"), AnalysisCode("sum_of_no_key_matched")),
}


def _constructor_values(name: str, annotation: str) -> tuple[Any, ...]:
    """The values tried for a constructor argument: `_CONSTRUCTOR_VALUES`, else one of
    its annotated type, and `None` too where it is optional. A runner `fix` passed
    through is empty, since the recordings cover its keys."""
    if name in _CONSTRUCTOR_VALUES:
        values = _CONSTRUCTOR_VALUES[name]
    elif annotation.startswith("bool"):
        values = (True, False)
    elif annotation.startswith("Sequence[Mapping"):
        values = ([{"spec_id": "spec_1", "content_version": "cv_1"}],)
    elif annotation.startswith("Mapping"):
        values = ({},)
    elif annotation.startswith(("Sequence", "list")):
        values = (["x"],)
    elif annotation.startswith("float"):
        values = (1.0,)
    elif annotation.startswith("int"):
        values = (2,)
    else:
        values = ("x",)
    return (*values, None) if annotation.endswith("| None") else values


def _constructor_fixes() -> dict[str, set[str]]:
    """The keys of the `fix` each of analysis-mcp's refusal constructors writes, by
    code, over every combination of `_constructor_values`."""
    fixes: dict[str, set[str]] = {}
    for name, member in vars(AnalysisRefusal).items():
        if not isinstance(member, classmethod):
            continue
        build = getattr(AnalysisRefusal, name)
        parameters = inspect.signature(build).parameters.values()
        choices = [_constructor_values(p.name, str(p.annotation)) for p in parameters]
        for values in itertools.product(*choices):
            refusal = build(**dict(zip((p.name for p in parameters), values, strict=True)))
            fixes.setdefault(str(refusal.code), set()).update(refusal.fix)
    return fixes


# The keys analysis-mcp's refusal constructors write that no verb's row carries: the
# caller's own ids, prose and service names. A refusal's `argument` crosses as
# `ChildRefusal.argument`.
_CONSTRUCTOR_NOT_CARRIED = {
    "allowance_exhausted": {"resets_in"},
    "calculation_too_long": {"detail", "reason"},
    "derived_dataset_unavailable": {"content_version"},
    "derived_input_unrecoverable": {"frame_refs", "root"},
    "frame_expired": {"spec_id", "content_version", "spec_ids", "tool"},
    "frame_integrity_failed": {"spec_id", "content_version", "reason"},
    "frame_not_held": {"spec_id", "content_version", "spec_ids", "tool"},
    "frame_ref_incomplete": {"argument", "spec_id"},
    "internal_error": {"tool"},
    "op_spec_invalid": {"detail"},
    "rendering_not_recorded": {"tool"},
    "role_ambiguous": {"parameter"},
    "rolling_anchor_unresolved": {"detail"},
    "rolling_reanchor_unavailable": {"frame_refs", "tool"},
    "service_unavailable": {"spec_id", "content_version", "service", "operations"},
    "snapshot_revoked": {"spec_id", "content_version", "tool"},
    "upstream_error": {"detail", "kind"},
}


def test_a_verb_row_carries_each_key_analysis_mcps_refusal_constructors_write() -> None:
    """Each key a constructor writes is in the data of some verb's row of its code, or
    is one `_CONSTRUCTOR_NOT_CARRIED` lists, so a key a constructor gains fails here
    until it is placed."""
    fixes = _constructor_fixes()
    left_out = {
        code: missing
        for code, keys in fixes.items()
        if (
            missing := keys
            - {
                key
                for verb in VERBS
                if (row := PUBLIC_REFUSALS.get((verb, code))) is not None
                for key in row.data
            }
        )
    }

    assert {"place_levels_mixed", "cross_frame_unit_mismatch", "role_ambiguous"} <= set(fixes)
    assert left_out == _CONSTRUCTOR_NOT_CARRIED


def test_the_enumeration_reads_every_source() -> None:
    """Each source the enumeration reads gives codes, so a scan that finds nothing
    fails here rather than passing the table vacuously."""
    emitted = _emitted()

    assert {"capability_unavailable", "request_invalid", "internal_error"} <= emitted["rank"]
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


async def _child_only_tools() -> frozenset[str]:
    """Every tool the children serve that `/mcp` lists neither as a tool nor as an op.
    presentation-mcp registers its tools at startup, so its names are those its public
    shapes and `describe_component` cover."""
    served = {tool.name for child in CHILDREN for tool in await child.list_tools()}
    return frozenset({*served, *PRESENTATION_SHAPES, "describe_component"} - _CALLABLE)


async def test_no_public_refusal_names_a_tool_mcp_does_not_list() -> None:
    unlisted = await _child_only_tools()
    names = re.compile(r"\b(" + "|".join(sorted(unlisted)) + r")\b")

    assert {"describe_frame", "write_component", "sources", "sum_of"} <= unlisted
    named = {
        (tool, code): found
        for (tool, code), message in {
            **{key: row.template for key, row in {**PUBLIC_REFUSALS, **OP_ROWS}.items()},
            ("", ""): UNMAPPED,
        }.items()
        if (found := names.findall(message))
    }
    assert named == {}


@pytest.mark.parametrize("mode", [None, *RetryMode])
def test_a_worded_row_leaves_no_placeholder(mode: RetryMode | None) -> None:
    """Every row read through `Row.worded`, the one reader of its template, fills each
    placeholder in every retry mode, so no `{retry}` reaches a model."""
    rows = {**PUBLIC_REFUSALS, **OP_ROWS}

    assert {
        key: worded
        for key, row in rows.items()
        if re.search(r"\{\w+\}", worded := row.worded(name="rank", mode=mode, wait=3.0))
    } == {}


def test_a_row_carries_only_child_keys_and_its_message_never_points_at_fix() -> None:
    """A row's data keys are the child's, never the keys a public tool writes itself,
    and no message sends a caller to `fix`, which `/mcp` shows no model."""
    rows = {**PUBLIC_REFUSALS, **OP_ROWS}.items()

    assert {key: row.data for key, row in rows if set(row.data) & RESERVED} == {}
    assert [key for key, row in rows if re.search(r"\bfix\b", row.template)] == []
    assert {code for (_, code), row in rows if row.data} >= {
        "unit_heterogeneous",
        "entity_ambiguous",
        "node_not_held",
        "coverage_insufficient",
    }


# A value of each data key some row carries, in the shape its child writes it, each leaf
# distinct so that a leaf found in the message was written from this key.
_UNIT_EUR = {"currency": "EUR", "prices": "constant", "base_year": 2020, "deflation_basis": "donor"}
_DATA_SAMPLES: dict[str, Any] = {
    "left_members": ["country/LFA", "country/LFB"],
    "left_member_count": 17,
    "right_members": ["country/RTA"],
    "right_member_count": 1,
    "candidates": [
        {
            "dcid": "country/COD",
            "label": "Congo DR",
            "type": "Country",
            "entity": "dcid:country/COD",
        },
        {"dcid": "crsPurpose/51010", "label": "General budget support"},
    ],
    "candidate_count": 9,
    "truncated": True,
    "dcids": ["dcid:NoNodeOne", "dcid:NoNodeTwo"],
    "spec_id": "spec_samplespec",
    "content_version": "cv_sampleversion",
    "options": ["groupby", "price_basis"],
    "distinct_stat_vars": ["dcid:OdaGrants", "dcid:OdaLoans"],
    "columns": ["reporter"],
    "available": ["financingProvider", "financingRecipient"],
    "retry_without": "place_level",
    "units": [_UNIT_EUR, "dcid:USDollar"],
    "pinned_unit": {"currency": "GBP", "prices": "current"},
    "axis": "measurementMethod",
    "values": ["OECD_DAC2A", "OECD_CRS"],
    "realised_coverage_fraction": 0.3333333333333333,
    "floor": 0.5,
    "skipped_cell_count": 6,
    "breakdown_columns": ["stat_var_crsPurpose"],
    "allow_sparse_breakdowns": True,
    "window_start": "2015",
    "window_end": "2022",
    "entity_count": 11,
    "missing_start": 8,
    "missing_end": 2,
    "suggested_window": ["2017", "2021"],
    "suggested_window_entities": 7,
    "left": {
        "currency": "USD",
        "prices": "constant",
        "base_year": 2024,
        "deflation_basis": "donor",
    },
    "right": {"currency": "JPY", "prices": "current"},
    "operation": "quotient",
    "numerator": {"currency": "CAD", "prices": "current"},
    "denominator": "dcid:SquareKilometer",
    "unit": {"numerator": "dcid:USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
    "place_levels": ["countries", "the world"],
    "column": "financingProvider_party_kind",
    "types": ["party", "total"],
    "filters": [
        {"column": "financingProvider_is_whole", "values": ["true"]},
        {"column": "financingProvider_party_kind", "values": ["party", "residual"]},
    ],
    "member_kinds": ["party", "official"],
    "place_level": "Country",
    "whole_total": "DACCountries",
    "whole_class": "public",
    "member_count": 31,
    "example_members": ["country/USA", "country/FRA"],
    "value": "GBS",
    "period": "2024",
    "component_id": "cmp_01SAMPLECOMPONENT0000000000",
    "stored_component": "comp_01SAMPLECOMPONENT000000000",
    "url": "https://apis.example/v2/components/comp_01SAMPLECOMPONENT000000000",
    "write_token": "cmw_sampletokensampletoken",
    "end_year": 2019,
    "member": "country/LUX",
    "group": "groups/SampleGroup",
    "held_by": ["country/BEL", "country/NLD"],
    "held_by_count": 14,
}


def _unstated(envelope: Mapping[str, Any]) -> list[tuple[str, Any]]:
    return unstated(envelope["message"], envelope["fix"])


def _envelope(
    child_tool: str,
    code: str,
    *,
    name: str,
    mode: RetryMode = RetryMode.CORRECT_AND_RETRY,
    retry_after_s: float | None = None,
) -> dict[str, Any]:
    """The refusal `name` answers a refusal `code` of `child_tool` with, the child's
    `fix` holding a sample of each key its row names and an argument, stamped as the
    boundary stamps it. The child refuses in `mode`, waiting `retry_after_s`."""
    row = PUBLIC_REFUSALS[(child_tool, code)]
    child = ChildRefusal(
        tool=child_tool,
        code=code,
        retry_mode=mode,
        retry_after_s=retry_after_s,
        upstream_code=None,
        data=MappingProxyType({key: _DATA_SAMPLES[key] for key in row.data}),
        argument=None,
    )
    envelope = public_envelope(child, name=name, argument="frame_ref")
    return stamped(envelope, kind="op", name=name, accepted=["frame_ref"])


@pytest.mark.parametrize(("child_tool", "code"), sorted(PUBLIC_REFUSALS))
def test_a_public_refusal_states_every_value_its_fix_holds(child_tool: str, code: str) -> None:
    """A model reads a public refusal's message alone, so the message states each value
    of its `fix` but the tool's own name and arguments."""
    envelope = _envelope(child_tool, code, name=child_tool)

    assert _unstated(envelope) == []
    assert "argument" in envelope["fix"]


@pytest.mark.parametrize(
    "mode",
    [RetryMode.RETRY_AFTER_DELAY, RetryMode.CORRECT_AND_RETRY, RetryMode.DO_NOT_RETRY],
)
@pytest.mark.parametrize(("child_tool", "code"), sorted(PUBLIC_REFUSALS))
def test_a_public_refusal_that_keeps_a_wait_states_it_in_seconds(
    child_tool: str, code: str, mode: RetryMode
) -> None:
    """`/mcp` shows no model the envelope's `retry_after_s`, so a refusal that keeps a
    child's wait states it in its message; a wait is kept only where the refusal asks
    the caller to wait and repeat."""
    envelope = _envelope(child_tool, code, name=child_tool, mode=mode, retry_after_s=16.2)

    waits = envelope["retry_mode"] == RetryMode.RETRY_AFTER_DELAY
    assert ("retry_after_s" in envelope) is waits

    assert ("17 seconds" in envelope["message"]) is ("retry_after_s" in envelope)


@pytest.mark.parametrize(("child_tool", "code"), sorted(PUBLIC_REFUSALS))
def test_a_public_refusal_with_a_zero_wait_states_no_wait(child_tool: str, code: str) -> None:
    """A child that asks for no wait (`Retry-After: 0`) gets no "Wait 0 seconds" or
    "Wait 1 second" sentence."""
    envelope = _envelope(
        child_tool, code, name=child_tool, mode=RetryMode.RETRY_AFTER_DELAY, retry_after_s=0.0
    )

    assert re.search(r"\b\d+ seconds?\b", envelope["message"]) is None, envelope["message"]


@pytest.mark.parametrize(
    "child_tool", sorted(tool for tool, code in PUBLIC_REFUSALS if code == "allowance_exhausted")
)
def test_a_spent_allowance_names_its_reset_and_asks_for_no_repeat(child_tool: str) -> None:
    """dfo-apis waits until the next UTC midnight, hours away, so the refusal names the
    reset and does not ask the caller to repeat after a wait."""
    envelope = _envelope(
        child_tool,
        "allowance_exhausted",
        name=child_tool,
        mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=52_200.0,
    )

    assert envelope["retry_mode"] == RetryMode.DO_NOT_RETRY
    assert "retry_after_s" not in envelope
    assert "resets at midnight UTC" in envelope["message"]
    assert "Wait" not in envelope["message"]


# Each op's own row a child refusal is served as, with that child: a verb whose row of the
# code names an argument the op does not take (`row_of`).
_SERVED_OP_ROWS = sorted(
    (op, code, verb)
    for op, code in OP_ROWS
    for verb in VERBS
    if (row := PUBLIC_REFUSALS.get((verb, code))) is not None
    and not OP_ARGUMENTS[op].issuperset(row.arguments)
)


@pytest.mark.parametrize(
    ("op", "code", "child_tool"),
    [
        pytest.param(op, code, verb, id=f"{op}-{code}")
        for op, code, verb in {
            (op, code): (op, code, verb) for op, code, verb in _SERVED_OP_ROWS
        }.values()
    ],
)
def test_an_ops_own_refusal_states_every_value_its_fix_holds(
    op: str, code: str, child_tool: str
) -> None:
    """The same for an op's own row (`OP_ROWS`), served for a child row naming an argument
    the op does not take; a macro names the verb to call directly (`fix.verb`) too."""
    assert row_of(child_tool, code, name=op) is OP_ROWS[(op, code)]

    envelope = _envelope(child_tool, code, name=op)

    assert _unstated(envelope) == []
    if op in DIRECT_VERBS:
        assert re.search(rf"\b{DIRECT_VERBS[op]}\b", envelope["message"])


@pytest.fixture
async def catalogue(monkeypatch: pytest.MonkeyPatch) -> Catalogue:
    """The catalogue as `/mcp` reads it once every child has its tools, presentation-mcp's
    assembled from its recorded release."""
    monkeypatch.setattr(presentation_mcp_server, "PlatformAssembler", recorded_release_platform())
    async with Client(build_combined_mcp(settings=Settings(mcp_api_token="t"))):
        read = await read_catalogue(CHILDREN, shape=public_tool)
    # The server's lifespan closed the process lifecycle as it ended, which cancels any
    # work kept after it. The tests run the ops in a process whose lifecycle is open.
    LIFECYCLE.open()
    assert set(read.child_schemas) == {*DATA_TOOLS, *PRESENTATION_TOOLS}
    return read


class _Answering:
    """An executor answering every call with `answer`, recording each call."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.calls: list[str] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append(tool)
        return op_result(tool, self.answer)


async def test_describe_of_a_mixed_list_refuses_the_ids_dfo_does_not_hold(
    catalogue: Catalogue,
) -> None:
    """data-mcp's `describe` answers the ids it holds before refusing the rest; the
    public refusal carries its row's message and the ids alone, and drops the child's
    text, the answered ids' included."""
    child = ToolRefusal.node_not_held(dcids=["country/XXX"])
    executor = _Answering(data_result(child, preamble="Kenya (country/KEN): a country."))

    result = await describe_ref(
        {"ref": ["country/KEN", "country/XXX"]}, catalogue=catalogue, executor=executor
    )

    refusal = result.refusal or {}
    assert (result.code, refusal["fix"]) == ("node_not_held", {"dcids": ["country/XXX"]})
    assert refusal["message"].endswith(
        "Call describe again without them. DFO holds nothing under country/XXX."
    )
    wire = as_tool_result(result, tool=DESCRIBE, accepted=list(DESCRIBE_SCHEMA["properties"]))
    assert "Kenya" not in json.dumps(_wire(wire))
    assert executor.calls == ["describe"]


def test_a_refusal_drawn_as_a_view_is_read_from_its_envelope() -> None:
    """presentation-mcp answers a client that draws views with a notice view in
    `structuredContent`; the refusal is read from its envelope line and `_meta`."""
    view = {"view": "notice", "text": "The request was refused: use write_component."}
    refused = refusal_result(
        RefusalEnvelope(
            code="edit_conflict",
            retry_mode=RetryMode.REFRESH_THEN_RETRY,
            message="The select names no donor; call write_component again.",
            fix={"pointer": "/intent/select"},
            upstream_code="revision_stale",
        ),
        structured_content=view,
    )

    read = op_result("write_component", refused)

    assert read.child == ChildRefusal(
        tool="write_component",
        code="edit_conflict",
        retry_mode=RetryMode.REFRESH_THEN_RETRY,
        retry_after_s=None,
        upstream_code="revision_stale",
        data={},
        argument=None,
    )
    assert read.content == []


@pytest.mark.parametrize(
    ("code", "mode", "retry_after_s"),
    [
        pytest.param("schema_invalid", "do_not_retry", None, id="row-states-another-mode"),
        pytest.param("upstream_error", "retry_after_delay", 5.0, id="no-row-mode"),
    ],
)
def test_a_childs_wait_crosses_unless_the_row_states_another_mode(
    code: str, mode: str, retry_after_s: float | None
) -> None:
    """A child's `retry_after_s` reaches the caller beside the child's own mode, and is
    dropped when the row overrides that mode with one that is not a wait."""
    child = ChildRefusal(
        tool="write_component",
        code=code,
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        retry_after_s=5.0,
        upstream_code=None,
        data={},
        argument=None,
    )

    envelope = public_envelope(child, name="chart")

    assert (envelope["retry_mode"], envelope.get("retry_after_s")) == (mode, retry_after_s)


def test_a_stored_chart_that_cannot_be_read_back_is_named_to_the_caller() -> None:
    """A write presentation-mcp stored but could not read back names the caller's own
    component, its id and URL, in the fix and the message, and the public read tool."""
    component = "comp_" + "7" * 26
    url = f"https://apis.example/v2/components/{component}"
    child = narrowed(
        "write_component",
        {
            "code": "component_stored_unread",
            "retry_mode": "do_not_retry",
            "message": "stored",
            "fix": {"stored_component": component, "url": url, "tool": "describe_component"},
        },
        upstream_code=None,
    )

    envelope = public_envelope(child, name="chart")

    assert envelope["retry_mode"] == "do_not_retry"
    assert envelope["fix"] == {"stored_component": component, "url": url}
    assert f"The chart is {component} at {url}." in envelope["message"]
    assert "describe as ref" in envelope["message"]


def test_a_childs_fix_crosses_as_its_rows_data_alone() -> None:
    """The keys the row names travel whole, a label with spaces in it included; every
    other key of the child's `fix` stays behind."""
    units = ["CurrencyUSD", {"currency": "EUR", "prices": "constant", "label": "Euro, 2020"}]
    refused = op_result(
        "rank",
        refusal_result(
            RefusalEnvelope(
                code="unit_heterogeneous",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message="Call describe_frame for the units.",
                fix={
                    "tool": "rank",
                    "detail": "call describe_frame first",
                    "units": units,
                    "pinned_unit": "CurrencyUSD",
                    "disambiguation": {"candidates": [{"id": "CurrencyUSD", "label": "US dollar"}]},
                    "next_step": "describe_frame",
                },
            )
        ),
    )

    served = public_refusal(refused, name="chart")

    assert (served.refusal or {})["fix"] == {"units": units, "pinned_unit": "CurrencyUSD"}


@pytest.mark.parametrize("count", [pytest.param(3, id="whole"), pytest.param(40, id="cut")])
def test_a_list_of_members_crosses_whole_or_as_its_count_alone(count: int) -> None:
    """`place_levels_mixed` names the members pooled beside a whole total. The public
    refusal names every one of a list it can name whole, and of a longer list the
    count alone, so no message names part of a list."""
    members = [f"country/C{index:02d}" for index in range(count)]
    refused = AnalysisRefusal.place_levels_mixed(
        column="financingProvider_party_kind",
        types=["party", "total"],
        whole_total="DACCountries",
        member_count=len(members),
        members=members,
    )

    served = public_refusal(op_result("rank", analysis_result(refused)), name="rank")

    refusal = served.refusal or {}
    whole = count == 3
    assert refusal["fix"]["member_count"] == count
    assert refusal["fix"].get("example_members") == (members if whole else None)
    assert all(member in refusal["message"] for member in members) is whole
    assert "country/C00" in refusal["message"] or f"{count} parties" in refusal["message"]


def test_places_at_several_levels_are_named_by_plain_nouns() -> None:
    """A rank over every place reads its levels in nouns and the level to keep, and
    names neither the type column nor a Data Commons type."""
    types = [
        "AdministrativeArea,Country",
        "AdministrativeArea1,City,Country,SpecialAdministrativeRegion",
        "AdministrativeArea1,Country",
        "Country",
        "Country,Place",
        "Place",
        "UNGeoRegion",
    ]
    refused = AnalysisRefusal.place_levels_mixed(column="observationAbout_type", types=types)

    served = public_refusal(op_result("rank", analysis_result(refused)), name="rank")

    refusal = served.refusal or {}
    assert refusal["fix"]["place_levels"] == [
        "countries",
        "states or provinces",
        "cities",
        "UN regions",
        "the world",
    ]
    assert refusal["fix"]["place_level"] == "Country"
    assert {"column", "types"}.isdisjoint(refusal["fix"])
    assert "observationAbout_type" not in refusal["message"]
    assert "UNGeoRegion" not in refusal["message"]
    assert _unstated(refusal) == []


@pytest.mark.parametrize(
    ("types", "levels", "said"),
    [
        pytest.param(
            ["AdministrativeArea", "Region"],
            ["administrative areas", "regions"],
            "The places sit at several levels: administrative areas and regions.",
            id="types-no-table-names",
        ),
        pytest.param(
            ["UNGeoRegion", "UNGeoRegion,Region"],
            ["UN regions", "regions"],
            "The places sit at several levels: UN regions and regions.",
            id="a-table-noun-beside-a-type-of-its-own",
        ),
        pytest.param(
            ["Country", "SpecialAdministrativeRegion,Region"],
            ["countries", "regions", "special administrative regions"],
            "The places sit at several levels: countries, regions, and special "
            "administrative regions.",
            id="a-level-beside-types-of-their-own",
        ),
        pytest.param(
            ["ProvisionalNode"],
            ["World Bank groups"],
            "The places are all World Bank groups, which share no level.",
            id="one-type-at-no-level",
        ),
    ],
)
def test_places_of_types_no_table_names_read_as_plain_nouns_of_their_own(
    types: list[str], levels: list[str], said: str
) -> None:
    """Each place type reads as a noun of its own, so places at several levels never
    read as one noun, and neither the type column nor a type name reaches the model."""
    refused = AnalysisRefusal.place_levels_mixed(column="observationAbout_type", types=types)

    served = public_refusal(op_result("rank", analysis_result(refused)), name="rank")

    refusal = served.refusal or {}
    assert refusal["fix"]["place_levels"] == levels
    assert {"column", "types"}.isdisjoint(refusal["fix"])
    assert said in refusal["message"]
    # The level to keep is an argument value; no other type name is printed.
    names = {name for cell in types for name in cell.split(",")} - {"Country"}
    assert not any(name in refusal["message"] for name in ("observationAbout_type", *names))
    assert _unstated(refusal) == []


def _ambiguous(count: int | None) -> ToolResult:
    """An `entity_ambiguous` refusal of a name matching `count` entities, listing at most
    five, or, with `count` None, a refusal listing five that states no count."""
    shown = min(count or 5, 5)
    candidates = [
        {
            "dcid": f"country/C{n}",
            "label": f"Congo {n}",
            "type": "Country",
            "entity": f"dcid:country/C{n}",
        }
        for n in range(shown)
    ]
    named = [f"{one['label']} ({one['entity']})" for one in candidates]
    fix: dict[str, Any] = {"role": "to", "candidates": candidates}
    if count is not None:
        fix |= {"candidate_count": count, "truncated": count > shown}
    return refusal_result(
        RefusalEnvelope(
            code=DataCode.ENTITY_AMBIGUOUS.value,
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message=f"'Congo' as to is ambiguous among {shown} candidates: {named}.",
            fix=fix,
        )
    )


@pytest.mark.parametrize(
    ("count", "listed", "says"),
    [
        pytest.param(9, 0, "The name matches 9 entities. Narrow it", id="capped"),
        pytest.param(3, 3, "The name matches 3 entities:", id="whole"),
        pytest.param(None, 0, "The name matches several entities. Narrow it", id="count-unknown"),
    ],
)
def test_an_ambiguous_name_lists_its_candidates_whole_or_counts_them(
    count: int | None, listed: int, says: str
) -> None:
    """data-mcp lists at most five candidates. The refusal names each with the id a call
    takes when that is all of them, and otherwise their count and how to narrow the name,
    naming none of them."""
    served = public_refusal(op_result("describe", _ambiguous(count)), name="describe")

    refusal = served.refusal or {}
    candidates = refusal["fix"].get("candidates", [])
    assert len(candidates) == listed
    assert refusal["fix"].get("candidate_count") == count
    assert says in refusal["message"]
    assert all(one["entity"] in refusal["message"] for one in candidates)
    assert ("Congo" in refusal["message"]) is (listed > 0)


def _refused(
    tool: str,
    code: str,
    *,
    mode: RetryMode,
    retry_after_s: float | None = None,
) -> OpResult:
    """`tool`'s refusal of `code`, which names an upstream service's code of its own."""
    return op_result(
        tool,
        refusal_result(
            RefusalEnvelope(
                code=code,
                retry_mode=mode,
                message="refused.",
                fix={},
                retry_after_s=retry_after_s,
                upstream_code="upstream_gone",
            )
        ),
    )


@pytest.mark.parametrize(
    ("code", "mode", "wait", "sent", "upstream"),
    [
        pytest.param(
            "title_empty",
            RetryMode.CORRECT_AND_RETRY,
            None,
            ("title_empty", "correct_and_retry", None),
            "upstream_gone",
            id="registered-for-tools",
        ),
        pytest.param(
            "new_runner_code",
            RetryMode.RETRY_AFTER_DELAY,
            12.0,
            ("service_unavailable", "retry_after_delay", 12.0),
            "new_runner_code",
            id="to-repeat-after-a-wait",
        ),
        pytest.param(
            "new_runner_code",
            RetryMode.CORRECT_AND_RETRY,
            None,
            ("internal_error", "do_not_retry", None),
            "new_runner_code",
            id="any-other-mode",
        ),
    ],
)
def test_a_code_outside_the_table_goes_out_only_when_registered_for_tools(
    code: str,
    mode: RetryMode,
    wait: float | None,
    sent: tuple[str, str, float | None],
    upstream: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    refused = _refused("rank", code, mode=mode, retry_after_s=wait)

    with caplog.at_level(logging.WARNING, logger="harness.public_mcp.ops"):
        served = public_refusal(refused, name="chart")

    refusal = served.refusal or {}
    assert (refusal["code"], refusal["retry_mode"], refusal.get("retry_after_s")) == sent
    assert (served.child_code, served.upstream_code) == (code, upstream)
    assert refusal["message"].startswith("chart could not complete this call.")
    # One record names a code no row answers, an error when `/mcp` cannot send it.
    levels = [r.levelno for r in caplog.records if "no public" in r.getMessage()]
    assert levels == [logging.WARNING if sent[0] == code else logging.ERROR]


_CALLERS = "correct_and_retry"
_FOR_GOOD = "do_not_retry"
# Each child code whose definition does not hold for a caller of a tool, with the code and
# the retry mode that go out in its place.
_REPLACED = {
    ("write_component", "invalid_api_key"): ("internal_error", _FOR_GOOD),
    ("write_component", "unauthenticated"): ("internal_error", _FOR_GOOD),
    ("write_component", "unsupported_media_type"): ("internal_error", _FOR_GOOD),
    ("write_component", "method_not_allowed"): ("internal_error", _FOR_GOOD),
    ("write_component", "schema_invalid"): ("internal_error", _FOR_GOOD),
    ("write_component", "edit_conflict"): ("internal_error", _FOR_GOOD),
    ("write_component", "precondition_required"): ("internal_error", _FOR_GOOD),
    ("write_component", "write_refused"): ("forbidden", _FOR_GOOD),
    ("write_component", "subject_inactive"): ("forbidden", _FOR_GOOD),
    ("rank", "verify_not_permitted"): ("forbidden", _FOR_GOOD),
    ("rank", "version_replaced"): ("snapshot_revoked", _CALLERS),
    ("write_component", "version_replaced"): ("snapshot_revoked", _CALLERS),
    ("write_component", "unsupported_schema_version"): ("release_mismatch", _CALLERS),
    ("write_component", "idempotency_key_reused"): ("chart_call_conflict", _CALLERS),
    ("write_component", "payload_too_large"): ("chart_too_large", _CALLERS),
    ("write_component", "dataset_unknown"): ("definition_not_held", _CALLERS),
    ("write_component", "version_unknown"): ("definition_not_held", _CALLERS),
    ("write_component", "dataset_not_carried_over"): ("definition_not_held", _CALLERS),
    ("rank", "period_ends_before_it_starts"): ("op_spec_invalid", _CALLERS),
    ("rank", "series_counted_twice"): ("op_spec_invalid", _CALLERS),
    ("rank", "stock_added_over_years"): ("op_spec_invalid", _CALLERS),
    ("rank", "share_part_outside"): ("op_spec_invalid", _CALLERS),
    ("rank", "calculation_too_long"): ("op_spec_invalid", _CALLERS),
    ("rank", "excluded_by_registry"): ("definition_not_servable", _CALLERS),
    ("rank", "members_not_held"): ("definition_not_servable", _CALLERS),
    ("rank", "snapshot_not_found"): ("frame_not_held", _CALLERS),
    ("rank", "spec_not_found"): ("frame_not_held", _CALLERS),
    ("chart_window", "snapshot_not_found"): ("frame_not_held", _CALLERS),
    ("chart_window", "spec_not_found"): ("frame_not_held", _CALLERS),
}


@pytest.mark.parametrize("verb", VERBS)
def test_each_cause_of_a_refused_calculation_has_a_row_of_every_verb(verb: str) -> None:
    causes = contract()["x-problem-registry"]["derive_step_invalid"]["causes"]

    assert [cause for cause in causes if (verb, cause) not in PUBLIC_REFUSALS] == []


@pytest.mark.parametrize(("tool", "code"), sorted(_REPLACED))
def test_a_child_code_not_defined_for_tools_is_replaced_and_kept_upstream(
    tool: str, code: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The mode is the row's whatever the child states, and the child's own code takes the
    place of the upstream service's, which is logged."""
    refused = _refused(tool, code, mode=RetryMode.REFRESH_THEN_RETRY)

    with caplog.at_level(logging.WARNING, logger="harness.public_mcp.ops.answers"):
        served = public_refusal(refused, name="chart")

    refusal = served.refusal or {}
    assert (refusal["code"], refusal["retry_mode"]) == _REPLACED[(tool, code)]
    assert (served.child_code, served.upstream_code) == (code, code)
    assert any("upstream_gone" in r.getMessage() for r in caplog.records)
    wire = as_tool_result(served, tool=CHART, accepted=[])
    assert (wire.structured_content or {})["code"] == refusal["code"]
    assert (wire.meta or {})[REFUSAL_META_KEY] == {"code": refusal["code"], "upstream_code": code}


def test_every_row_sends_a_code_registered_for_tools() -> None:
    """A row either replaces its child's code or sends one the registry defines for a
    caller of a tool, and the codes replaced are the ones `_REPLACED` lists."""
    rows = {**PUBLIC_REFUSALS, **OP_ROWS}
    answering = [
        (code, one)
        for (_, code), row in rows.items()
        for one in (row, row.minted)
        if one is not None
    ]

    assert {code for code, row in answering if (row.sends or code) not in PUBLIC_CODES} == set()
    assert {code for code, row in answering if row.sends is not None} == {
        code for _, code in _REPLACED
    }


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("share_of_total", "The part is in US dollars (USD). The whole is in euros"),
        ("compare", "The left frame is in US dollars (USD). The right frame is in"),
    ],
)
def test_a_unit_mismatch_names_each_side_as_the_op_calls_it(name: str, said: str) -> None:
    """A share's sides are its part and whole; any other two-frame op's are its left
    and right frames."""
    child = ChildRefusal(
        tool="share_of" if name == "share_of_total" else name,
        code="cross_frame_unit_mismatch",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        retry_after_s=None,
        upstream_code=None,
        data={"left": "USD", "right": "EUR"},
        argument=None,
    )

    message = public_envelope(child, name=name)["message"]

    assert said in message
    assert ("left frame" in message) is (name != "share_of_total")


@pytest.mark.parametrize(
    ("code", "mode", "retry_after_s", "said"),
    [
        pytest.param(
            "new_runner_code",
            RetryMode.RETRY_AFTER_DELAY,
            12.0,
            "rank could not complete this call. Wait 12 seconds, then repeat the call.",
            id="unmapped-wait",
        ),
        pytest.param(
            "new_runner_code",
            RetryMode.RETRY_AFTER_DELAY,
            1.0,
            "rank could not complete this call. Wait 1 second, then repeat the call.",
            id="unmapped-one-second",
        ),
        pytest.param(
            "new_runner_code",
            RetryMode.RETRY_AFTER_DELAY,
            12.3457,
            "rank could not complete this call. Wait 13 seconds, then repeat the call.",
            id="unmapped-fractional-wait-rounds-up",
        ),
        pytest.param(
            "new_runner_code",
            RetryMode.RETRY_AFTER_DELAY,
            52_200.0,
            "rank could not complete this call. Wait about 15 hours, then repeat the call.",
            id="unmapped-long-wait-in-hours",
        ),
        pytest.param(
            "upstream_error",
            RetryMode.RETRY_AFTER_DELAY,
            None,
            "A service rank calls failed or refused the call. Wait a moment, then repeat the call.",
            id="upstream-wait",
        ),
        pytest.param(
            "upstream_error",
            RetryMode.DO_NOT_RETRY,
            None,
            "A service rank calls failed or refused the call. Repeating the call will not help.",
            id="upstream-for-good",
        ),
    ],
)
def test_a_message_that_defers_to_the_retry_mode_states_it_in_words(
    code: str, mode: RetryMode, retry_after_s: float | None, said: str
) -> None:
    """`/mcp` shows no model the envelope's `retry_mode` or `retry_after_s`, so a row that
    defers to them, and the unmapped message, state them in words."""
    child = ChildRefusal(
        tool="rank",
        code=code,
        retry_mode=mode,
        retry_after_s=retry_after_s,
        upstream_code=None,
        data={},
        argument=None,
    )

    assert public_envelope(child, name="rank")["message"] == said


@pytest.mark.parametrize(("code", "logged"), [("request_invalid", True), ("frame_not_held", False)])
def test_a_prevalidated_code_from_a_child_is_logged_as_a_seam_gap(
    code: str, logged: bool, caplog: pytest.LogCaptureFixture
) -> None:
    refused = op_result(
        "rank",
        refusal_result(
            RefusalEnvelope(
                code=code, retry_mode=RetryMode.CORRECT_AND_RETRY, message="no.", fix={}
            )
        ),
    )

    with caplog.at_level(logging.WARNING, logger="harness.public_mcp.ops.answers"):
        public_refusal(refused, name="rank")

    gaps = [r.getMessage() for r in caplog.records if "public seam gap" in r.getMessage()]
    assert gaps == (
        ["public seam gap tool=rank code=request_invalid caller=rank"] if logged else []
    )


async def test_the_executor_refuses_a_tool_no_child_serves_as_unavailable() -> None:
    result = await ChildExecutor(servers=[FastMCP("empty")]).call("rank", {})

    assert result.child is not None
    assert (result.child.code, result.child.retry_mode) == (
        "capability_unavailable",
        RetryMode.DO_NOT_RETRY,
    )


class _WriteServer:
    """A child server serving `write_component`, recording the writes noted by the time
    each of its calls arrives."""

    def __init__(self, noted: list[str]) -> None:
        self.noted = noted
        self.seen: list[list[str]] = []

    async def get_tool(self, name: str) -> object | None:
        return object() if name == "write_component" else None

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        self.seen.append(list(self.noted))
        return ToolResult(content=[TextContent(type="text", text="written")])


async def test_the_executor_notes_a_write_only_as_it_goes_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step cut while the executor still checks a write, such as while it imports
    the write's bare frames, sent nothing, so the write is noted only as the call goes
    to the child."""
    noted: list[str] = []
    at_import: list[list[str]] = []

    async def importing(tool: str, sent: Mapping[str, Any]) -> dict[str, Any]:
        at_import.append(list(noted))
        return dict(sent)

    monkeypatch.setattr(public_mcp.ops.executor, "import_bare_specs", importing)
    server = _WriteServer(noted)

    with recording_writes(lambda: noted.append("write")):
        await ChildExecutor(servers=[server]).call(
            "write_component", {"intent": {"type": "line_chart"}}
        )

    assert at_import == [[]]
    assert server.seen == [["write"]]


# ----------------------------------------------------------------------------
# Non-interference: a public refusal is a function of the child's code, retry mode,
# `retry_after_s`, `upstream_code` and the row's data alone


_PAIR = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
_RANKED = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}
_FILTERED = {"spec_id": "ops_" + "3" * 32, "content_version": "ocv_" + "3" * 32}
_WHOLE = {"spec_id": "ops_" + "4" * 32, "content_version": "ocv_" + "4" * 32}
_PROVIDER = "financingProvider"
_DONORS = [f"country/C{n:02d}" for n in range(30)]
_COMPONENT = "cmp_01ABCDEFGHJKMNPQRSTVWXYZ00"
_TOKEN = "cmw_abcdefghijklmnopqrstuv"
# A code no row of the table holds.
_UNMAPPED_CODE = "new_child_code"
_SHAPES = ("envelope", "view", "bare")


def _text(value: Any) -> ToolResult:
    """A reply of `value`: text alone, or a view sent as JSON text and as
    `structuredContent`, as `describe_frame` sends it."""
    if isinstance(value, str):
        return ToolResult(content=[TextContent(type="text", text=value)])
    return ToolResult(
        content=[TextContent(type="text", text=json.dumps(value))], structured_content=value
    )


def _frame_view(values: list[str]) -> ToolResult:
    return _text(
        {
            "dimensions": [
                {"name": _PROVIDER, "values": values, "total_count": len(values)},
                {"name": "stat_var", "values": ["sv"], "total_count": 1},
            ],
            "coverage": ["2015", "2022"],
            "series_count": len(values),
        }
    )


def _verb_frame(pair: Mapping[str, str]) -> ToolResult:
    return ToolResult(
        content=[TextContent(type="text", text="digest")], structured_content=dict(pair)
    )


_WRITTEN = _text(f"Line chart (`{_COMPONENT}`, revision 2).")
_WHOLE_MARKED = _text(
    {
        "dimensions": [
            {"name": _PROVIDER, "values": ["country/USA", "DAC"], "total_count": 2},
            {"name": f"{_PROVIDER}_party_whole", "values": ["false", "true"], "total_count": 2},
        ]
    }
)

# The child calls a chart sends over a frame holding more donors than a trend draws,
# whose rows no store holds: the frame's read and the write.
_CHART_CREATE = (
    ("describe_frame", _frame_view(_DONORS)),
    ("write_component", _WRITTEN),
)
_CREATE_ARGS = {"frame_ref": _PAIR}
_VERB_ARGS: dict[str, dict[str, Any]] = {
    "filter": {"frame_ref": _PAIR},
    "aggregate": {"frame_ref": _PAIR, "aggregation": "sum"},
    "rank": {"frame_ref": _PAIR, "rank_by": [_PROVIDER]},
    "share_of": {"frame_ref": _PAIR},
    "growth": {"frame_ref": _PAIR, "window_start": "2015", "window_end": "2022"},
    "compare": {"frame_ref": _PAIR},
    "join": {"frame_ref": _PAIR, "right_frame_ref": _RANKED},
}


class _Scripted:
    """An executor answering the call at `refuse_at` with `refusal` and every other
    call with the next of `successes`, recording each tool called. Each call must fit
    the listed schema of the child tool it names (`Catalogue.child_schema`, or a verb's
    op schema), as the public tools build them to."""

    def __init__(
        self,
        successes: Sequence[tuple[str, ToolResult]],
        *,
        refuse_at: int,
        refusal: ToolResult,
        catalogue: Catalogue,
    ) -> None:
        self.successes = successes
        self.refuse_at = refuse_at
        self.refusal = refusal
        self.catalogue = catalogue
        self.calls: list[str] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        index = len(self.calls)
        self.calls.append(tool)
        schema = self.catalogue.child_schema(tool) or self.catalogue.op_schema(tool)
        assert schema_problems(schema, dict(arguments), prefix=tool) == [], arguments
        if index == self.refuse_at:
            return op_result(tool, self.refusal)
        expected, success = self.successes[index]
        assert tool == expected, (index, tool, expected)
        return op_result(tool, success)


type _Serve = Callable[[OpExecutor, Catalogue], Awaitable[ToolResult]]


def _steps(plan: Mapping[str, Any]) -> _Serve:
    async def serve(executor: OpExecutor, catalogue: Catalogue) -> ToolResult:
        facts = _macro_facts()

        async def facts_of(frame: Mapping[str, str]) -> Any:
            return facts

        handlers = {
            **{verb: verb_handler(verb) for verb in VERBS},
            **macro_handlers(facts_of=facts_of),
            "chart": chart_handler(),
        }
        return await run_steps(plan, catalogue=catalogue, handlers=handlers, executor=executor)

    return serve


def _step(op: str, args: Mapping[str, Any]) -> _Serve:
    return _steps({"steps": [{"id": "s", "op": op, "args": dict(args)}]})


def _chart_tool(args: Mapping[str, Any]) -> _Serve:
    async def serve(executor: OpExecutor, catalogue: Catalogue) -> ToolResult:
        async def source() -> Catalogue:
            return catalogue

        tool = ChartTool.build(executor=executor, catalogue=source)
        return await tool.run(dict(args))

    return serve


def _describe_tool(ref: Any) -> _Serve:
    async def serve(executor: OpExecutor, catalogue: Catalogue) -> ToolResult:
        async def source() -> Catalogue:
            return catalogue

        return await DescribeTool.build(catalogue=source, executor=executor).run({"ref": ref})

    return serve


_SHARE_ARGS = {"frame_ref": _PAIR, "part": {"donor": "country/USA"}, "over": "donor"}
# The part's column, which `resolve_labels` reads before the step runs; it holds the
# part's value, so no label is read.
_PART_VALUES = _text({"dimension": "donor", "values": ["country/USA"]})
# The child refusals a boundary passes on rather than answers, by the index of the call
# and the code: a label read whose column the frame does not declare reads the role
# word's column next, and the step runs on (`resolve_labels`).
_PASSED_ON: dict[str, frozenset[tuple[int, str]]] = {
    "share_of_total step over a marked whole": frozenset({(0, "binding_invalid")}),
    "share_of_total step over a whole frame": frozenset({(0, "binding_invalid")}),
}

# Every boundary a child's refusal reaches a caller of `/mcp` through, with the child
# calls it sends in order and the answer each gives when it does not refuse.
_BOUNDARIES: dict[str, tuple[Sequence[tuple[str, ToolResult]], _Serve]] = {
    **{
        f"{verb} step": (((verb, _verb_frame(_RANKED)),), _step(verb, _VERB_ARGS[verb]))
        for verb in VERBS
    },
    "top_n step": (
        (("rank", _verb_frame(_RANKED)),),
        _step("top_n", {"frame_ref": _PAIR, "by": "donor"}),
    ),
    "change_over step": (
        (("growth", _verb_frame(_RANKED)),),
        _step("change_over", {"frame_ref": _PAIR}),
    ),
    "total_by step": (
        (("aggregate", _verb_frame(_RANKED)),),
        _step("total_by", {"frame_ref": _PAIR}),
    ),
    "share_of_total step over a marked whole": (
        (
            ("describe_frame", _PART_VALUES),
            ("describe_frame", _WHOLE_MARKED),
            ("filter", _verb_frame(_FILTERED)),
            ("describe_frame", _text({"dimension": _PROVIDER, "values": ["DAC"]})),
            ("share_of", _verb_frame(_RANKED)),
        ),
        _step("share_of_total", _SHARE_ARGS),
    ),
    "share_of_total step over a whole frame": (
        (("describe_frame", _PART_VALUES), ("share_of", _verb_frame(_RANKED))),
        _step("share_of_total", {**_SHARE_ARGS, "whole_frame_ref": _WHOLE}),
    ),
    "chart tool create": (_CHART_CREATE, _chart_tool(_CREATE_ARGS)),
    "chart step create": (_CHART_CREATE, _step("chart", _CREATE_ARGS)),
    **{
        f"describe {json.dumps(ref)}": (((tool, _text("{}")),), _describe_tool(ref))
        for ref, tool in (
            (_PAIR, "describe_frame"),
            (_PAIR["spec_id"], "describe_frame"),
            (_COMPONENT, "describe_component"),
            (["country/KEN", "country/XXX"], "describe"),
            ("country/KEN", "describe"),
            ("skill:oda", "get_skill"),
            ("skill:oda/references/a.md", "get_skill"),
            ("sources", "sources"),
            ("provenance/oecd", "sources"),
        )
    },
}


def _macro_facts() -> Any:
    return stated_move_facts()


def _row_data(tool: str, code: str) -> tuple[str, ...]:
    row = PUBLIC_REFUSALS.get((tool, code))
    return () if row is None else row.data


def _child_refusal(
    tool: str, code: str, *, shape: str, variant: int, mode: RetryMode, names: str
) -> ToolResult:
    """A child's refusal of `code`, whose code, retry mode, `retry_after_s`,
    `upstream_code` and row data are the same for each `variant`, and whose message,
    preamble, other blocks, other fix keys and `_meta` extras differ. Each prose string
    names every tool `/mcp` does not list; the argument paths name none, since a value
    naming one could be dropped whole and hide that it crossed."""
    noise = f"variant {variant} of {tool} says: call {names}"
    data = {key: [f"{key} one", f"{key} two"] for key in _row_data(tool, code)}
    fix = {
        **data,
        "problems": [
            f"argument_{variant}: {noise}",
            f"{names.split()[variant]}: {noise}",
            {"path": f"/argument_{variant}", "problem": noise},
        ],
        "path": f"steps[{variant}].argument_{variant}",
        "pointer": f"/argument_{variant}/x",
        "detail": noise,
        "tool": names.split()[variant],
        "accepted": [f"argument_{variant}", *names.split()],
    }
    retry_after_s = 5.0 if mode == RetryMode.RETRY_AFTER_DELAY else None
    meta_extra = {"detail": noise, "advice": noise, "values": [noise], "limit_name": noise}
    if shape == "bare":
        refused = ToolResult(
            content=[TextContent(type="text", text=noise)],
            meta={REFUSAL_META_KEY: {"code": code, "upstream_code": "upstream_gone", **meta_extra}},
            is_error=True,
        )
    else:
        refused = refusal_result(
            RefusalEnvelope(
                code=code,
                retry_mode=mode,
                message=f"{noise}.",
                fix=fix,
                retry_after_s=retry_after_s,
                upstream_code="upstream_gone",
            ),
            preamble=noise if variant else None,
            meta_extra=meta_extra,
            structured_content={"view": "notice", "text": noise} if shape == "view" else None,
        )
    extra = [TextContent(type="text", text=noise)] * (variant + 1)
    blocks = [*extra, *refused.content] if variant else [*refused.content, *extra]
    return ToolResult(
        content=blocks,
        structured_content=refused.structured_content,
        meta=refused.meta,
        is_error=True,
    )


def _wire(result: ToolResult) -> dict[str, Any]:
    """`result` as the JSON a client of `/mcp` reads."""
    return {
        "content": [block.model_dump(mode="json", exclude_none=True) for block in result.content],
        "structuredContent": result.structured_content,
        "_meta": result.meta,
        "isError": result.is_error,
    }


def _assert_steps_name_ops_alone(wire: Mapping[str, Any]) -> None:
    """A `run_steps` answer's accounts list only the analysis verbs a step ran, and its
    envelope's steps carry no path into a step's calls."""
    for account in (wire["_meta"] or {}).get(STEPS_META_KEY, []):
        assert set(account["expansion"]) <= set(VERBS), account
    for step in (wire["structuredContent"] or {}).get("steps", []):
        assert "path" not in step, step


@pytest.fixture
async def child_only_names() -> str:
    return " ".join(sorted(await _child_only_tools()))


@pytest.mark.parametrize("boundary", list(_BOUNDARIES))
async def test_a_public_refusal_depends_only_on_the_childs_code_mode_and_row_data(
    boundary: str, catalogue: Catalogue, child_only_names: str
) -> None:
    """Two child refusals that agree on code, retry mode, `retry_after_s`,
    `upstream_code` and the row's data, and differ in everything else, give the same
    public result, byte for byte, through every boundary, for every code of every child
    tool behind it and one code outside the table."""
    calls, serve = _BOUNDARIES[boundary]
    modes = list(RetryMode)
    names = re.compile(r"\b(?:" + child_only_names.replace(" ", "|") + r")\b")
    differing: list[tuple[str, str, str, str]] = []
    served = 0
    for index, (tool, _) in enumerate(calls):
        codes = sorted(code for child, code in PUBLIC_REFUSALS if child == tool)
        for number, code in enumerate([*codes, _UNMAPPED_CODE]):
            if (index, code) in _PASSED_ON.get(boundary, frozenset()):
                continue
            for shape in _SHAPES:
                wires = []
                for variant in (0, 1):
                    refusal = _child_refusal(
                        tool,
                        code,
                        shape=shape,
                        variant=variant,
                        mode=modes[number % len(modes)],
                        names=child_only_names,
                    )
                    executor = _Scripted(
                        calls, refuse_at=index, refusal=refusal, catalogue=catalogue
                    )
                    wire = _wire(await serve(executor, catalogue))
                    assert executor.calls[index:] == [tool], (index, executor.calls)
                    _assert_steps_name_ops_alone(wire)
                    # The upstream service's code reaches `_meta` with the child's own
                    # code, on a plan too.
                    stated = wire["_meta"][REFUSAL_META_KEY]
                    kept = "upstream_gone" if stated["code"] == code else code
                    assert stated["code"] in PUBLIC_CODES, (boundary, code)
                    assert stated.get("upstream_code") == kept, (boundary, code)
                    assert (wire["structuredContent"] or stated)["code"] == stated["code"]
                    for account in wire["_meta"].get(STEPS_META_KEY, []):
                        assert account["code"] == stated["code"], (boundary, code)
                    wires.append(wire)
                    served += 1
                first, second = wires
                differing.extend(
                    (f"{tool}[{index}]", code, shape, channel)
                    for channel in first
                    if first[channel] != second[channel]
                )
                dump = json.dumps(first)
                if found := names.findall(dump):
                    differing.append((f"{tool}[{index}]", code, shape, f"names {found[0]}"))

    assert served > 0
    channels = Counter(channel for *_, channel in differing)
    assert differing == [], (dict(channels), differing[:5])


class _OneRefusing:
    """An executor answering `aggregate` with a refusal and every other verb with a
    frame, calling `after_each` once each call ends."""

    def __init__(self, after_each: Callable[[], None] = lambda: None) -> None:
        self.after_each = after_each

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        try:
            if tool == "aggregate":
                refused = refusal_result(
                    RefusalEnvelope(
                        code="frame_not_held",
                        retry_mode=RetryMode.CORRECT_AND_RETRY,
                        message="Not held.",
                        fix={},
                    )
                )
                return op_result(tool, refused)
            return op_result(tool, _verb_frame(_RANKED))
        finally:
            self.after_each()


_UNFINISHED_PLANS: dict[str, tuple[list[dict[str, Any]], str]] = {
    "refused": (
        [
            {"id": "a", "op": "filter", "args": {"frame_ref": _PAIR}},
            {"id": "r", "op": "aggregate", "args": {"frame_ref": _PAIR, "aggregation": "sum"}},
        ],
        "frame_not_held",
    ),
    "skipped": (
        [
            {"id": "a", "op": "filter", "args": {"frame_ref": _PAIR}},
            {"id": "r", "op": "aggregate", "args": {"frame_ref": _PAIR, "aggregation": "sum"}},
            {"id": "s", "op": "filter", "args": {"frame_ref": "r"}},
        ],
        "frame_not_held",
    ),
    "not_run": (
        [
            {"id": "a", "op": "filter", "args": {"frame_ref": _PAIR}},
            {"id": "n", "op": "filter", "args": {"frame_ref": "a"}},
        ],
        "steps_not_run",
    ),
}


@pytest.mark.parametrize("state", list(_UNFINISHED_PLANS))
async def test_a_plan_with_an_unfinished_step_beside_an_ok_one_is_an_error_on_the_wire(
    state: str, catalogue: Catalogue
) -> None:
    """A plan one of whose steps ends `refused`, `skipped` or `not_run` is an error even
    when another step ended `ok`: the wire carries the first unfinished step's code and
    the ids of the steps that finished, whose digests stay in the content."""
    steps, code = _UNFINISHED_PLANS[state]
    now = [0.0]

    def cross_the_deadline() -> None:
        now[0] = 43.0

    executor = _OneRefusing(cross_the_deadline if state == "not_run" else lambda: None)
    deadline = CallDeadline.after(42.0, clock=lambda: now[0])
    plan = {"steps": steps, "return": ["a"]}

    with use_call_deadline(deadline):
        wire = _wire(await _steps(plan)(executor, catalogue))

    states = {s["id"]: s["state"] for s in wire["_meta"][STEPS_META_KEY]}
    assert states["a"] == "ok"
    assert state in states.values()
    assert wire["isError"] is True
    assert wire["structuredContent"]["code"] == code
    assert wire["structuredContent"]["completed"] == {"a": _RANKED}
    assert wire["_meta"][REFUSAL_META_KEY]["code"] == code
    assert "\n\n[a]\ndigest\nFrame: " in wire["content"][0]["text"]
    _assert_steps_name_ops_alone(wire)


# ----------------------------------------------------------------------------
# Refused before any child call

# A value of each JSON type, the first a schema refuses standing for a wrong type.
_WRONG_TYPES: tuple[Any, ...] = (12345.5, "x", ["x"], {"x": 1}, True)


def _mutations(schema: Mapping[str, Any], valid: Mapping[str, Any]) -> list[tuple[str, dict]]:
    """Each call `valid` becomes with one fault the schema refuses: a required argument
    dropped, an unknown one added, and, per property, a wrong type, a value outside its
    enum and one item over its `maxItems`."""
    properties = schema.get("properties", {})
    candidates: list[tuple[str, dict[str, Any]]] = [
        (f"without {key}", {k: v for k, v in valid.items() if k != key})
        for key in schema.get("required", [])
    ]
    candidates.append(("an unknown argument", {**valid, "unknown_argument": 1}))
    for key, prop in properties.items():
        wrong = next(
            (
                value
                for value in _WRONG_TYPES
                if schema_problems(schema, {**valid, key: value}, prefix="")
            ),
            None,
        )
        if wrong is not None:
            candidates.append((f"{key} of a wrong type", {**valid, key: wrong}))
        if "enum" in prop:
            candidates.append((f"{key} outside its enum", {**valid, key: "not_a_value"}))
        if "maxItems" in prop:
            candidates.append(
                (f"{key} over its maxItems", {**valid, key: ["x"] * (prop["maxItems"] + 1)})
            )
    return [(name, call) for name, call in candidates if schema_problems(schema, call, prefix="")]


class _Refusing:
    """An executor that records each call and answers none."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append(tool)
        raise AssertionError(f"{tool} was called")


_STEP_ARGS: dict[str, dict[str, Any]] = {
    **_VERB_ARGS,
    "top_n": {"frame_ref": _PAIR, "by": "donor"},
    "change_over": {"frame_ref": _PAIR},
    "total_by": {"frame_ref": _PAIR},
    "share_of_total": _SHARE_ARGS,
    "chart": _CREATE_ARGS,
}
_CHART_ARGS = {
    "frame_ref": _PAIR,
    "recipe": "trend",
    "compare": "donor",
    "show": ["country/USA"],
    "window": {"start": "2015", "end": "2020"},
    "title": "Aid",
}
# The chart calls its own checks refuse past its schema, and the revise handles its
# schema refuses, which no `_mutations` call names, with the code each answers.
_CHART_ID_FAULTS = [
    ({"frame_ref": {"spec_id": "spec_1", "content_version": "cv_1"}}, "frame_invalid"),
    ({"frame_ref": _PAIR, "show": {"spec_id": "ops_1", "content_version": "x"}}, "frame_invalid"),
    ({"frame_ref": _PAIR, "component_id": _COMPONENT}, "request_invalid"),
    ({"frame_ref": _PAIR, "write_token": _TOKEN}, "request_invalid"),
    ({"frame_ref": {"spec_id": _PAIR["spec_id"]}}, "frame_ref_incomplete"),
    ({"frame_ref": _PAIR["spec_id"]}, "frame_ref_incomplete"),
    ({"frame_ref": _PAIR, "window": {"start": "2015-01"}}, "request_invalid"),
    ({"frame_ref": _PAIR, "window": {"end": {"anchor": "latest", "offset": 1}}}, "request_invalid"),
]


async def test_each_run_steps_op_refuses_a_faulty_call_before_any_child_call(
    catalogue: Catalogue,
) -> None:
    refused: dict[str, int] = {}
    for op, valid in _STEP_ARGS.items():
        assert schema_problems(catalogue.op_schema(op), valid, prefix="") == [], op
        for name, call in _mutations(catalogue.op_schema(op), valid):
            executor = _Refusing()
            result = await _step(op, call)(executor, catalogue)
            assert (result.structured_content or {}).get("code") == "steps_invalid", (op, name)
            assert executor.calls == [], (op, name)
            refused[op] = refused.get(op, 0) + 1

    assert set(refused) == set(_STEP_ARGS)
    assert min(refused.values()) >= 3


async def test_chart_refuses_a_faulty_call_with_its_own_code_before_any_child_call(
    catalogue: Catalogue,
) -> None:
    faults = [
        *(
            (call, "request_invalid")
            for _, call in _mutations(catalogue.op_schema(CHART), _CHART_ARGS)
        ),
        *_CHART_ID_FAULTS,
    ]
    for call, code in faults:
        executor = _Refusing()
        result = await _chart_tool(call)(executor, catalogue)
        assert (result.structured_content or {}).get("code") == code, call
        assert (result.structured_content or {})["fix"]["tool"] == CHART, call
        assert executor.calls == [], call
        stepped = await _step(CHART, call)(executor, catalogue)
        assert stepped.is_error, call
        assert executor.calls == [], call

    assert len(faults) >= 12


# The `describe` references its own checks refuse past its schema: a form no child
# explains, then a call the child's listed schema refuses, with the code each answers.
_DESCRIBE_FAULTS = [
    ({"spec_id": "spec_1", "content_version": "cv_1"}, "request_invalid"),
    ({"spec_id": _PAIR["spec_id"], "content_version": "cv_1"}, "request_invalid"),
    ("spec_123", "request_invalid"),
    ("ops_" + "2" * 32, "frame_ref_incomplete"),
    ("cmp_ bad id", "request_invalid"),
    ("skill:", "request_invalid"),
    ("skill:" + "x" * 65, "request_invalid"),
    ("provenance/" + "x" * 600, "request_invalid"),
]


# A call naming an argument its reference's form does not take, and that argument.
_DESCRIBE_STRAYS: list[tuple[dict[str, Any], str]] = [
    ({"ref": "country/KEN", "revision": 2}, "revision"),
    ({"ref": ["country/KEN"], "dimension": "donor"}, "dimension"),
    ({"ref": "op:rank", "query": "fund"}, "query"),
    ({"ref": "sources", "revision": 1}, "revision"),
    ({"ref": "cmp_01M6GWWZ42CJ68FDEDEY0VGK0Z", "dimension": "donor"}, "dimension"),
    ({"ref": "spec_" + "1" * 32, "revision": 1}, "revision"),
    ({"ref": _PAIR, "revision": 1}, "revision"),
]


async def test_describe_refuses_a_faulty_call_with_its_own_code_before_any_child_call(
    catalogue: Catalogue,
) -> None:
    """A call its schema refuses names no argument; a reference its own checks refuse
    names `ref`; an argument the reference's form does not take names that argument."""

    async def source() -> Catalogue:
        return catalogue

    valid = {"ref": "cmp_01M6GWWZ42CJ68FDEDEY0VGK0Z", "revision": 1}
    faults = [
        *((call, "request_invalid", None) for _, call in _mutations(DESCRIBE_SCHEMA, valid)),
        *(({"ref": ref}, code, "ref") for ref, code in _DESCRIBE_FAULTS),
        *((call, "request_invalid", argument) for call, argument in _DESCRIBE_STRAYS),
    ]
    for call, code, argument in faults:
        executor = _Refusing()
        result = await DescribeTool.build(catalogue=source, executor=executor).run(call)

        envelope = result.structured_content or {}
        assert (envelope.get("code"), envelope["fix"].get("argument")) == (code, argument), call
        assert envelope["fix"]["tool"] == DESCRIBE, call
        assert executor.calls == [], call

    assert len(faults) >= 12


# ----------------------------------------------------------------------------
# The row an op answers a child's refusal with

# Data keys that hold a value under a child argument's name, such as a ratio's unit.
_VALUE_KEYS = frozenset({"unit"})
# Child argument names the messages use as plain words: "a unit predicate", "that
# aggregation", "no operation", "its revision". A message naming one of them as an
# argument would pass the scan.
_PLAIN_WORDS = frozenset({"unit", "aggregation", "operation", "revision"})


def _unnamed_arguments(row: Row, arguments: set[str], takes: frozenset[str]) -> set[str]:
    """The child `arguments` `row`'s message names by word that the op, taking `takes`,
    does not take and `row` does not declare."""
    named = {
        word
        for word in arguments - _PLAIN_WORDS
        if re.search(rf"\b{re.escape(word)}\b", row.template)
    }
    return named - takes - set(row.arguments)


def test_the_message_scan_finds_an_argument_a_row_does_not_declare() -> None:
    planted = Row(template="Set rank_by to a column the frame holds.")

    assert _unnamed_arguments(planted, {"rank_by", "limit"}, OP_ARGUMENTS["top_n"]) == {"rank_by"}


async def _op_children(catalogue: Catalogue) -> dict[str, set[str]]:
    """The child tools each op of `OP_ARGUMENTS` calls, read off a run of each of its
    boundaries with every call answered."""
    children: dict[str, set[str]] = {}
    unused = ToolResult(content=[TextContent(type="text", text="unused")])
    for boundary, (calls, serve) in _BOUNDARIES.items():
        op = boundary.split()[0]
        if op not in OP_ARGUMENTS:
            continue
        executor = _Scripted(calls, refuse_at=-1, refusal=unused, catalogue=catalogue)
        await serve(executor, catalogue)
        children.setdefault(op, set()).update(executor.calls)
    return children


async def test_a_verb_names_leave_out_only_where_it_takes_it(catalogue: Catalogue) -> None:
    """A verb that reads a frame a sum with members left out made can meet that sum's
    refusal, and its row names `leave_out` only where the verb takes it."""
    takes = {verb for verb in VERBS if "leave_out" in catalogue.op_schema(verb)["properties"]}
    names = {
        verb
        for (verb, _), row in PUBLIC_REFUSALS.items()
        if "leave_out" in row.arguments or re.search(r"\bleave_out\b", row.template)
    }

    assert takes == names == {"aggregate"}


async def test_an_op_answers_a_childs_refusal_naming_only_arguments_it_takes(
    catalogue: Catalogue,
) -> None:
    """For each op of `OP_ARGUMENTS`, each child tool a run of it calls, and each code
    that tool can refuse with, the row the op answers with (`row_of`) names only
    arguments the op takes: its declared `arguments`, and each data key that is an
    argument of the child, unless it holds a value. A child's own row declares every
    argument its data keys name, its message names none outside them by word, and the
    stamped envelope keeps no argument the op lacks."""
    children = await _op_children(catalogue)
    emitted = _emitted()
    assert set(children) == set(OP_ARGUMENTS)
    foreign: list[tuple[str, str, str, str]] = []
    triples = 0
    for op, tools in sorted(children.items()):
        takes = OP_ARGUMENTS[op]
        for tool in sorted(tools):
            schema = catalogue.child_schema(tool) or catalogue.op_schema(tool)
            arguments = set(schema["properties"])
            for code in sorted(emitted[tool]):
                triples += 1
                child_row = PUBLIC_REFUSALS[(tool, code)]
                named = set(child_row.data) & arguments - _VALUE_KEYS
                assert named <= set(child_row.arguments), (tool, code, named)
                row = row_of(tool, code, name=op)
                assert row is not None
                stray = next(iter(sorted(arguments - takes)), None)
                child = ChildRefusal(
                    tool=tool,
                    code=code,
                    retry_mode=RetryMode.CORRECT_AND_RETRY,
                    retry_after_s=None,
                    upstream_code=None,
                    data=MappingProxyType(dict.fromkeys(child_row.data, "x")),
                    argument=stray,
                )
                envelope = public_envelope(child, name=op, argument=stray)
                fix = stamped(envelope, kind="op", name=op, accepted=sorted(takes))["fix"]
                foreign.extend(
                    (op, tool, code, name)
                    for name in sorted(
                        set(row.arguments)
                        | (set(fix) & arguments - _VALUE_KEYS)
                        | {fix.get("argument")} - {None}
                        | _unnamed_arguments(row, arguments, takes)
                    )
                    if name not in takes
                )

    assert foreign == [], foreign
    assert triples > 400
