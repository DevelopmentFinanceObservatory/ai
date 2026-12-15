"""Tests for `harness.studio.clients.resolver.McpResolver` and `McpExecutor`, which call
data-mcp and presentation-mcp in process (`harness.pipeline.surface.parent.call_child`).

Most tests answer each child call from a stand-in client
(`tests.support.studio.stand_in_child`), so one script drives the executor's real call path: the
vouched executor, the call's deadline, caller and `_meta`. Tests that need a
child's own reading serve a probe server, or the real one, in its place
(`_serve`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import ssl
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, override

import harness.pipeline.surface.tool_surface as surface_module
import harness.studio.clients.executor as mcp_client_module
import httpx2
import mcp.types as mt
import pytest
from analysis_mcp.runner.derived import DerivedUnread
from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import (
    COMPONENT_REPLY_META_KEY,
    PERIOD_META_KEY,
    RESOLVED_PAYLOAD_META_KEY,
    SEARCH_ANSWER_META_KEY,
    SEARCH_ENVELOPE_META_KEY,
    SESSION_META_KEY,
    TAGS_META_KEY,
    USER_META_KEY,
)
from common.mcp.refusal import RetryMode
from common.reading.period_note import period_note
from common.service.caller import (
    conversation_caller,
    current_caller,
    current_mcp_client,
    current_turn,
)
from common.service.supplied_call import HARNESS_MCP_CLIENT, supplied_progress
from common.telemetry import tracing as telemetry
from common.telemetry.mcp_middleware import (
    WRITE_TOKEN_KEY,
    _harness_call_attributes,
    from_harness,
)
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.protocol import DefinitionStoreUnavailable
from data_mcp.frames import stat_var_list
from data_mcp.frames.stat_var_list import STAT_VARS_OMITTED_KEY
from data_mcp.get_data import admission as mint_admission
from data_mcp.get_data import tool as get_data_tool
from data_mcp.get_data.manifest import Manifest
from data_mcp.search import tool as search_tool
from data_mcp.search.answer import render_answer
from data_mcp.search.tool import SearchContext
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.operations import PollUpdate
from fastmcp import FastMCP
from fastmcp.server.dependencies import get_context
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from harness.agents.host.surface import child_executor, studio_deadlines
from harness.cards.frames.provenance import (
    CARD_FRAME_KEY,
    CARD_LINEAGE_KEY,
    CardLineage,
    CardLineageDecodeError,
    ProvenanceStore,
)
from harness.cards.rolling.cards import AdmittedWrite, RollingCards
from harness.pipeline.contracts import HarnessCode, ResolverError, graph_envelope
from harness.pipeline.execution.classify import MAX_ATTEMPTS_PER_STEP
from harness.pipeline.surface.context import (
    current_conversation_id,
    current_conversation_key,
    current_turn_id,
)
from harness.pipeline.surface.parent import CallDeadlines, CallerTurn, ParentSurface
from harness.pipeline.surface.tool_surface import (
    ProgressReport,
    current_spec_uses,
    transient,
)
from harness.server import create_app
from harness.settings import Settings
from harness.studio.clients import executor as mcp_client
from harness.studio.clients import resolver as resolver_
from harness.studio.clients import resolver as resolver__
from harness.studio.clients import summaries
from harness.studio.clients import summaries as summaries_
from harness.studio.clients.executor import McpExecutor
from harness.studio.clients.resolver import McpResolver, _McpTimeoutError, _raise_call_tool_error
from harness.studio.clients.summaries import (
    manifest_summary,
    presentation_refusal_outcome,
    refusal_outcome,
    withheld_card,
)
from harness.turn.conversation.state import ConversationState, land_component
from harness.turn.segment import DatabaseUnavailable
from harness.wire.cards import FactSummary
from harness.wire.frames import (
    STREAM_PERIOD_KEY,
    component_created,
    component_fault,
    component_revised,
)
from mcp import MCPError
from mcp.types import INTERNAL_ERROR, INVALID_PARAMS, REQUEST_TIMEOUT, ErrorData
from opentelemetry import context as otel_context
from presentation_mcp import server as presentation_mcp_server
from presentation_mcp import tools
from presentation_mcp.assembler.contract import Caller, Ceiling, Refusal
from pydantic import TypeAdapter, ValidationError
from testkit.clock import FakeClock, until

from ...support.cards.rolling_cards import (
    WindowDefinitions,
)
from ...support.cards.turn_records import (
    served_identity,
    served_manifest,
)
from ...support.resolved_revision import resolved_revision
from ...support.studio.stand_in_child import serve_children

# --- a call's request timeout is raised tagged so `stream_fatal` can recognise it --


def test_a_request_timeout_is_raised_tagged_with_its_tool_name() -> None:
    error = MCPError(code=REQUEST_TIMEOUT, message="Timed out")

    with pytest.raises(MCPError) as excinfo:
        _raise_call_tool_error(error, tool="search", arguments={"parts": [{"variable": "oda"}]})

    assert excinfo.value is not error  # re-raised as its own _McpTimeoutError, not mutated in place
    assert excinfo.value.error == error.error
    assert excinfo.value.timeout_tool == "search"  # type: ignore[attr-defined]
    assert excinfo.value.timeout_key == 'search:{"parts":[{"variable":"oda"}]}'  # type: ignore[attr-defined]


def test_a_request_timeout_is_keyed_by_its_arguments_too() -> None:
    """Two different calls to the same tool must not collide in the
    conversation's repeat-timeout memory -- only the identical call again
    should."""
    same_a = MCPError(code=REQUEST_TIMEOUT, message="Timed out")
    same_b = MCPError(code=REQUEST_TIMEOUT, message="Timed out")
    different = MCPError(code=REQUEST_TIMEOUT, message="Timed out")

    with pytest.raises(MCPError) as first:
        _raise_call_tool_error(same_a, tool="search", arguments={"parts": [{"variable": "kenya"}]})
    with pytest.raises(MCPError) as second:
        _raise_call_tool_error(same_b, tool="search", arguments={"parts": [{"variable": "kenya"}]})
    with pytest.raises(MCPError) as third:
        _raise_call_tool_error(
            different, tool="search", arguments={"parts": [{"variable": "mali"}]}
        )

    assert first.value.timeout_key == second.value.timeout_key  # type: ignore[attr-defined]
    assert first.value.timeout_key != third.value.timeout_key  # type: ignore[attr-defined]


def test_a_non_timeout_mcp_error_is_raised_untouched() -> None:
    error = MCPError(code=INVALID_PARAMS, message="bad arguments")

    with pytest.raises(MCPError) as excinfo:
        _raise_call_tool_error(error, tool="search", arguments={})

    assert excinfo.value is error
    assert getattr(excinfo.value, "timeout_tool", None) is None


async def test_empty_parts_list_refuses_before_the_search_call(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """`search` must not be sent an empty `parts`, which its schema rejects
    with a raw MCP validation failure. The refusal carries a usable code
    instead, and fires before any call to data-mcp."""
    client = scripted_presentation_client([])
    resolver = McpResolver(settings=Settings())

    with pytest.raises(ResolverError) as excinfo:
        await resolver(parts=[])

    assert client.calls == []
    assert excinfo.value.refusal.get("code") == "no_search_parts"


async def test_a_search_sends_its_parts_alone(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """`search` is sent `parts` and nothing else, so no words ride beside them
    for Search to echo."""
    client = scripted_presentation_client(
        [SimpleNamespace(is_error=True, structured_content={"code": "stop"}, meta=None)]
    )
    resolver = McpResolver(settings=Settings())

    with pytest.raises(ResolverError):
        await resolver(parts=[{"variable": "ODA"}])

    assert client.calls == ["search"]
    assert client.arguments == [{"parts": [{"variable": "ODA"}]}]


async def test_a_parsed_search_carries_its_context_through_data_mcp_to_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The context rides the call's `_meta` to data-mcp's own `search`, which
    posts it to Search as the parsed input's members."""
    monkeypatch.setenv("SEARCH_SENDS_CONVERSATION_CONTEXT", "true")
    envelope = json.loads(
        (
            Path(__file__).parents[4]
            / "data-mcp/tests/fixtures/definitions/resolve_aid_france_kenya.json"
        ).read_text()
    )
    posted: list[dict[str, Any]] = []

    def search_api(request: httpx2.Request) -> httpx2.Response:
        posted.append(json.loads(request.content))
        return httpx2.Response(200, json=envelope)

    carried = {
        "axis": "region",
        "option_id": "region:members_only",
        "provenance": "carried",
        "origin": {"kind": "choice", "choice_id": "spec_0123:region"},
    }
    context = SearchContext(
        user_message="aid to Africa\n(then: now Kenya)", carried_entries=[carried]
    )
    client_holder.set_client(
        UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(search_api))
    )
    _serve(monkeypatch, data_mcp)
    resolver = McpResolver(settings=Settings())
    try:
        digest = await resolver(parts=[{"variable": "aid"}], context=context)
    finally:
        client_holder.set_client(None)

    (body,) = posted
    assert body["input"]["user_message"] == "aid to Africa\n(then: now Kenya)"
    assert body["input"]["carried_entries"] == [carried]
    assert digest["part_digests"]


async def _in_process_search(caller: str) -> Mapping[str, Any] | None:
    """The `_meta` of a `search` for aid that `caller` makes in process: `InProcessCalls`
    (the Studio resolver) or the Studio surface (discovery and the planner's reads)."""
    arguments = {"parts": [{"variable": "aid"}]}
    if caller == "in_process_calls":
        calls = resolver_.InProcessCalls(
            "data-mcp", deadlines=studio_deadlines(settings=Settings())
        )
        return (await calls.call("search", arguments)).meta
    surface = ParentSurface(servers=(data_mcp,), executor=child_executor)
    return (await surface.call_tool(op="search", arguments=arguments)).meta


_V2_ANSWER = (
    Path(__file__).parents[4]
    / "data-mcp/tests/fixtures-v2/share_of--share-uk-of-dac-total-oda-over-time--recording"
    ".searches_0_envelope.json"
)


def _serving_v2_answer(
    monkeypatch: pytest.MonkeyPatch, answer: Mapping[str, Any]
) -> list[httpx2.Request]:
    """Turn data-mcp's `search_reads_v2_answer` on and answer route 4 with `answer`, the
    resolve route with an envelope, and every other route with a 404; the requests
    made, in order."""
    monkeypatch.setenv("SEARCH_READS_V2_ANSWER", "true")
    monkeypatch.setenv("GET_DATA_READS_V2_VERSIONS", "true")
    monkeypatch.setenv("SEARCH_SENDS_CONVERSATION_CONTEXT", "true")
    envelope = json.loads(
        (
            Path(__file__).parents[4]
            / "data-mcp/tests/fixtures/definitions/resolve_aid_france_kenya.json"
        ).read_text()
    )
    seen: list[httpx2.Request] = []

    def dfo_apis(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.path == "/v2/search/resolve":
            return httpx2.Response(200, json=answer)
        if request.url.path == "/api/search/resolve":
            return httpx2.Response(200, json=envelope)
        return httpx2.Response(404, json={})

    client_holder.set_client(
        UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(dfo_apis))
    )
    _serve(monkeypatch, data_mcp)
    return seen


@pytest.mark.parametrize("caller", ["in_process_calls", "studio_surface"])
async def test_an_in_process_search_reads_the_answer_route_with_the_v2_answer_on(
    monkeypatch: pytest.MonkeyPatch, caller: str
) -> None:
    """With data-mcp's `search` reading the `/v2` answer route, the harness's own calls of
    it, the Studio resolver's and the surface discovery calls on, post route 4 and carry
    its answer."""
    answer = json.loads(_V2_ANSWER.read_text())
    seen = _serving_v2_answer(monkeypatch, answer)
    try:
        meta = await _in_process_search(caller)
    finally:
        client_holder.set_client(None)

    assert [r.url.path for r in seen if "search" in r.url.path] == ["/v2/search/resolve"]
    assert (meta or {}).get(SEARCH_ANSWER_META_KEY) == answer
    assert SEARCH_ENVELOPE_META_KEY not in (meta or {})


async def test_the_resolver_digests_the_v2_answer_and_sends_the_context_as_its_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the `/v2` answer on, the Studio resolver posts its context as route 4's
    `context` and digests the answer: the part's dataset id, sentence and served years."""
    answer = json.loads(_V2_ANSWER.read_text())
    seen = _serving_v2_answer(monkeypatch, answer)
    carried = {
        "axis": "region",
        "option_id": "region:members_only",
        "provenance": "carried",
        "origin": {"kind": "choice", "choice_id": "spec_0123:region"},
    }
    context = SearchContext(user_message="UK aid\n(then: over time)", carried_entries=[carried])
    resolver = McpResolver(settings=Settings())
    try:
        digest = await resolver(parts=[{"variable": "ODA"}], context=context)
    finally:
        client_holder.set_client(None)

    (post,) = [r for r in seen if r.url.path == "/v2/search/resolve"]
    assert json.loads(post.content)["context"] == {
        "user_message": "UK aid\n(then: over time)",
        "carried_entries": [carried],
    }
    (part,) = answer["parts"]
    (summary,) = digest["part_digests"]
    assert (digest["status"], digest["spec_id"]) == ("definite", part["dataset"]["id"])
    assert summary["resolved"] == part["sentence"]
    assert summary["spec_block"]["spec_id"] == part["dataset"]["id"]
    assert digest["window"] == {
        "start": part["coverage"]["from"],
        "end": part["coverage"]["to"],
        "source": "coverage",
    }
    assert [skill["id"] for skill in digest["skills"]] == answer["guides"]


async def test_the_executor_refuses_an_analysis_tool_as_unknown(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """Analysis verbs (`aggregate` and friends) reach analysis-mcp through the
    execute node's `ToolSurface`, not through `McpExecutor` -- this module
    never routes them. Asked for one anyway, it refuses cleanly and calls no
    child."""
    client = scripted_presentation_client([])
    executor = McpExecutor(settings=Settings())

    result = await executor(tool="aggregate", args={"frame_ref": {}})

    assert client.calls == []
    assert result == {
        "outcome": "refusal",
        "refusal": {
            "code": "unknown_tool",
            "retry_mode": "do_not_retry",
            "fix": None,
            "origin": "harness",
            "message": "the plan named a tool this executor does not route: 'aggregate'",
        },
    }


def _presentation_result(refusal: Refusal, *, tool: str = "write_component") -> SimpleNamespace:
    """`refusal` as presentation-mcp's server answers it, in the shape the
    executor's client reads."""
    result = tools._refusal_result(refusal, tool=tool)
    return SimpleNamespace(
        is_error=True,
        structured_content=result.structured_content,
        content=result.content,
        meta=result.meta,
    )


@pytest.mark.parametrize(
    "refusal",
    [
        Refusal(
            error="constraint_violation",
            retry=RetryMode.CORRECT_AND_RETRY,
            detail="the chart breaks a display rule",
            fix="violates constraint 'comparable_units_required'",
            pointer="/series/0",
        ),
        Refusal(
            error="request_invalid",
            retry=RetryMode.DO_NOT_RETRY,
            detail="write_token must be the token this component's create returned.",
            fix="Create a new component.",
            pointer="/write_token",
        ),
    ],
    ids=["constraint", "request-invalid"],
)
def test_a_platform_refusal_is_stamped_as_a_service_refusal_and_keeps_its_advice_text(
    refusal: Refusal,
) -> None:
    """The violated constraint id lives only in presentation-mcp's display text,
    which its envelope writes into the message. It rides along as `advice`
    beside the platform's own detail, and `fix` holds only mergeable values,
    none here, so nothing that merges mapping fixes sees a request_invalid's
    arguments or a string. A pointer the envelope states rides beside it."""
    result = _presentation_result(refusal)

    outcome = presentation_refusal_outcome(result.structured_content, result.meta, fallback_text="")

    assert outcome == {
        "outcome": "refusal",
        "refusal": {
            "code": refusal.error,
            "retry_mode": refusal.retry.value,
            "origin": "service",
            "fix": None,
            "advice": refusal.fix,
            "message": refusal.detail,
            # A request_invalid's envelope names the problem in its fix and no pointer.
            **({} if refusal.error == "request_invalid" else {"pointer": refusal.pointer}),
        },
    }


def test_a_presentation_refusal_carries_its_ceiling_and_limit_name() -> None:
    ceiling = {"kind": "publish_body_bytes", "cap": 33_554_432, "count": 40_000_000}
    refusal = Refusal(
        error="over_ceiling",
        retry=RetryMode.CORRECT_AND_RETRY,
        detail="Narrow the frame.",
        limit_name="PUBLISH",
        ceiling=Ceiling(kind="publish_body_bytes", cap=33_554_432, count=40_000_000),
    )
    result = _presentation_result(refusal)

    outcome = presentation_refusal_outcome(result.structured_content, result.meta, fallback_text="")

    assert outcome["refusal"]["ceiling"] == ceiling
    assert outcome["refusal"]["limit_name"] == "PUBLISH"


def test_a_mapping_fix_stays_a_fix_and_carries_no_advice() -> None:
    fix = {"parameter": "entity_by", "columns": ["country"]}

    refusal = refusal_outcome(
        {"code": "role_ambiguous", "retry_mode": "correct_and_retry", "fix": fix, "message": "m"}
    )["refusal"]

    assert refusal["fix"] == fix
    assert refusal["advice"] is None
    assert refusal["origin"] == "service"


def test_a_refusal_with_no_structured_body_is_still_a_service_refusal() -> None:
    refusal = refusal_outcome(None, fallback_text="argument validation failed")["refusal"]

    assert refusal["code"] == "unspecified"
    assert refusal["origin"] == "service"
    assert refusal["message"] == "argument validation failed"


# The stand-in each child answers through (`_answer_with`), read at each call.
_STAND_IN: dict[str, Any] = {}


@pytest.fixture(autouse=True)
def _children_answer_as_the_stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every child a resolver or executor calls answers through the stand-in client
    the test installs (`_answer_with`), unless the test serves a server of its own
    (`_serve`)."""
    serve_children(monkeypatch, lambda: _STAND_IN["client"])


def _answer_with(monkeypatch: pytest.MonkeyPatch, client: Any) -> None:
    """Answer every child call from `client`, a `Client.call_tool` stand-in."""
    monkeypatch.setitem(_STAND_IN, "client", client)


def _serve(monkeypatch: pytest.MonkeyPatch, server: FastMCP) -> None:
    """Serve every child call from `server`, as the child the executor calls
    through its vouched executor. A resolver or executor picks its children as it
    is built."""
    monkeypatch.setattr(resolver_, "_child_server", lambda _name: server)


@pytest.fixture
def scripted_presentation_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[list[Any]], _ScriptedMcpClient]:
    """Makes every child answer as a `_ScriptedMcpClient` that answers `script`,
    one result per call, and returns it."""

    def _install(script: list[Any]) -> _ScriptedMcpClient:
        client = _ScriptedMcpClient(script)
        _answer_with(monkeypatch, client)
        return client

    return _install


def _tool_result(body: dict[str, Any], *, meta: dict[str, Any] | None = None) -> SimpleNamespace:
    return SimpleNamespace(is_error=False, structured_content=body, content=[], meta=meta)


def _component_result(
    body: dict[str, Any], *, meta: dict[str, Any] | None = None
) -> SimpleNamespace:
    """A `write_component` or `describe_component` result, as presentation-mcp answers
    one: `body` in `_meta` under `COMPONENT_REPLY_META_KEY` beside `meta`, and no
    `structuredContent`."""
    return SimpleNamespace(
        is_error=False,
        structured_content=None,
        content=[],
        meta={**(meta or {}), COMPONENT_REPLY_META_KEY: body},
    )


def _write_result(envelope: dict[str, Any] | None) -> SimpleNamespace:
    """A `write_component` result, with the payload and the resolved revision (when
    given) in `_meta`."""
    return _component_result(
        {"component_id": "cmp_1", "revision": 1, "fact_summary": {}},
        meta=None if envelope is None else {RESOLVED_PAYLOAD_META_KEY: envelope},
    )


async def test_the_executor_puts_the_resolved_revision_in_the_payload_verbatim(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """A revise patch names neither type nor frame. The envelope answers
    both, becomes the wire `payload` unchanged, and no second presentation
    call is made."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    envelope = resolved_revision(
        "line_chart", component_id="cmp_1", revision=1, frame_ref=frame_ref
    )
    client = scripted_presentation_client([_write_result(envelope)])
    store = ProvenanceStore()
    store.put(conversation=current_conversation_id.get(), manifest={}, **frame_ref)
    executor = McpExecutor(settings=Settings(), provenance=store)

    result = await executor(
        tool="write_component", args={"component_id": "cmp_1", "intent": {"scale": "log"}}
    )

    assert client.calls == ["write_component"]
    assert result["outcome"] == "ok"
    component = result["component"]
    assert component["payload"] == resolved_revision(
        "line_chart", component_id="cmp_1", revision=1, frame_ref=frame_ref
    )
    assert component["type"] == "line_chart"
    assert component["catalog_version"] == envelope["catalog_version"]
    assert component["provenance"]["inputs"][0]["spec_id"] == frame_ref["spec_id"]
    assert result["summary"] == "line_chart: Malaria grant disbursements to Ethiopia"


@pytest.mark.parametrize(
    ("snapshot", "stored_refs"),
    [
        (
            httpx2.Response(
                200, json={"trace": {"resolved_stat_vars": [{"ref": "dcid:A"}, {"ref": "dcid:B"}]}}
            ),
            ["dcid:A", "dcid:B"],
        ),
        # A list that cannot be read back leaves the manifest as it came.
        (httpx2.Response(404, json={"code": "not_found"}), None),
    ],
)
async def test_the_executor_stores_a_retrievals_stat_var_list_the_result_left_out(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
    snapshot: httpx2.Response,
    stored_refs: list[str] | None,
) -> None:
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    result = {
        "definition": {"spec_id": frame_ref["spec_id"]},
        "content_version": frame_ref["content_version"],
        "trace": {},
        "frame_ref": frame_ref,
        STAT_VARS_OMITTED_KEY: 2,
    }
    scripted_presentation_client([_tool_result(result)])
    upstream = UpstreamClient(
        settings=DataMcpSettings(upstream_max_attempts=1),
        transport=httpx2.MockTransport(lambda request: snapshot),
    )
    monkeypatch.setattr(stat_var_list, "get_client", lambda: upstream)
    store = ProvenanceStore()
    executor = McpExecutor(settings=Settings(), provenance=store)

    # A retrieval over a scope is served under another spec than it asked for.
    asked = "spec_" + "9" * 32
    outcome = await executor(tool="get_data", args={"spec_id": asked})

    assert outcome["outcome"] == "ok"
    lineage = store.get(conversation=current_conversation_id.get(), **frame_ref)
    assert lineage is not None
    assert lineage[0].requested_spec_id == asked
    stored = lineage[0].manifest
    listed = stored["trace"].get("resolved_stat_vars")
    assert (None if listed is None else [entry["ref"] for entry in listed]) == stored_refs


def _period_mode_bar_chart(frame_ref: dict[str, Any]) -> dict[str, Any]:
    envelope = resolved_revision("bar_chart", component_id="cmp_1", frame_ref=frame_ref)
    envelope["component"]["category_axis"] = {
        "mode": "period",
        "window": {"start": "2015", "end": "2024"},
    }
    return envelope


def _span_bar_chart(frame_ref: dict[str, Any]) -> dict[str, Any]:
    envelope = resolved_revision("bar_chart", component_id="cmp_1", frame_ref=frame_ref)
    envelope["component"]["category_axis"]["period"] = "2018/2022"
    return envelope


@pytest.mark.parametrize(
    ("envelope_for", "platform_window", "window"),
    [
        pytest.param(
            lambda ref: resolved_revision("bar_chart", component_id="cmp_1", frame_ref=ref),
            None,
            {"start": "2024", "end": "2024"},
            id="entity-bar-draws-its-period",
        ),
        pytest.param(
            _period_mode_bar_chart, None, {"start": "2015", "end": "2024"}, id="period-mode-bar"
        ),
        pytest.param(
            _span_bar_chart, None, {"start": "2018", "end": "2022"}, id="entity-bar-over-a-span"
        ),
        pytest.param(
            lambda ref: resolved_revision("line_chart", component_id="cmp_1", frame_ref=ref),
            None,
            {"start": "2015", "end": "2024"},
            id="line-chart",
        ),
        pytest.param(
            lambda ref: resolved_revision("line_chart", component_id="cmp_1", frame_ref=ref),
            {"start": "2016", "end": "2023"},
            {"start": "2016", "end": "2023"},
            id="the-platforms-window-wins",
        ),
        pytest.param(
            lambda ref: resolved_revision("table", component_id="cmp_1", frame_ref=ref),
            None,
            None,
            id="table-has-none",
        ),
        pytest.param(
            lambda ref: resolved_revision("stat_card", component_id="cmp_1", frame_ref=ref),
            None,
            None,
            id="stat-card-has-none",
        ),
    ],
)
async def test_the_wire_window_is_the_platforms_or_the_periods_the_chart_draws(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    envelope_for: Callable[[dict[str, Any]], dict[str, Any]],
    platform_window: dict[str, str] | None,
    window: dict[str, str] | None,
) -> None:
    """The platform states no window for a bar chart of entities at one
    period. The wire fact summary then reads one from the chart's own axis,
    so a client that plots from the fact summary has the period to plot. A
    window the platform states is kept, and a card with no axis has none."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    written = _write_result(envelope_for(frame_ref))
    if platform_window is not None:
        written.meta[COMPONENT_REPLY_META_KEY]["fact_summary"] = {"window": platform_window}
    scripted_presentation_client([written])
    store = ProvenanceStore()
    store.put(conversation=current_conversation_id.get(), manifest={}, **frame_ref)
    executor = McpExecutor(settings=Settings(), provenance=store)

    result = await executor(tool="write_component", args={"intent": {"type": "line_chart"}})

    assert result["component"]["fact_summary"].get("window") == window


async def test_a_card_on_a_retrieval_read_with_place_types_lists_the_pair_dfo_apis_serves(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """A retrieval read with place types is held under a `content_version` of its own,
    which the datasets door does not serve. The card lists the pair its manifest was
    minted as."""
    minted = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    typed = {"spec_id": minted["spec_id"], "content_version": "cv_" + "2" * 32}
    envelope = resolved_revision("line_chart", component_id="cmp_1", revision=1, frame_ref=typed)
    scripted_presentation_client([_write_result(envelope)])
    store = ProvenanceStore()
    store.put(
        conversation=current_conversation_id.get(),
        manifest={
            "definition": {"spec_id": minted["spec_id"]},
            "content_version": minted["content_version"],
        },
        **typed,
    )
    executor = McpExecutor(settings=Settings(), provenance=store)

    result = await executor(tool="write_component", args={"component_id": "cmp_1", "intent": {}})

    assert result["outcome"] == "ok"
    assert result["component"]["provenance"]["inputs"] == [minted]
    assert result["component"]["payload"]["provenance"]["inputs"] == [typed]


async def test_a_card_on_a_fetched_place_types_retrieval_is_drawn_on_the_pair_dfo_apis_serves(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """`get_data` names a retrieval read with place types by its manifest's own pair,
    beside the pair the store holds it under, and a card drawn on the manifest's
    pair finds the retrieval's lineage. The turn hears the spec fetched, then
    drawn."""
    minted = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    typed = {"spec_id": minted["spec_id"], "content_version": "cv_" + "2" * 32}
    manifest = {
        "definition": {"spec_id": minted["spec_id"]},
        "content_version": minted["content_version"],
        "trace": {},
        "frame_ref": typed,
    }
    envelope = resolved_revision("line_chart", component_id="cmp_1", revision=1, frame_ref=minted)
    scripted_presentation_client([_tool_result(manifest), _write_result(envelope)])
    store = ProvenanceStore()
    executor = McpExecutor(settings=Settings(), provenance=store)
    uses: list[tuple[str, str]] = []
    token = current_spec_uses.set(lambda use, spec_id: uses.append((use, spec_id)))

    try:
        fetched = await executor(tool="get_data", args={"spec_id": minted["spec_id"]})
        drawn = await executor(tool="write_component", args={"component_id": "cmp_1", "intent": {}})
    finally:
        current_spec_uses.reset(token)

    assert uses == [("fetched", minted["spec_id"]), ("drawn", minted["spec_id"])]
    assert fetched["frame_refs"] == [minted]
    assert fetched["store_refs"] == [typed]
    assert drawn["outcome"] == "ok", drawn
    assert drawn["component"]["provenance"]["inputs"] == [minted]
    conversation = current_conversation_id.get()
    assert store.get(conversation=conversation, **typed) == store.get(
        conversation=conversation, **minted
    )


async def test_a_fetch_states_how_its_frame_was_counted_from_the_manifest(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """`get_data` hands on the minted definition's entities, measure and
    netting and the covered window as `served`, for the `fetch` tool to keep."""
    spec_id = "spec_" + "1" * 32
    identity = served_identity(residuals=False)
    manifest = {
        **served_manifest(identity, spec_id=spec_id),
        "content_version": "cv_" + "1" * 32,
        "trace": {},
    }
    scripted_presentation_client([_tool_result(manifest)])
    executor = McpExecutor(settings=Settings(), provenance=ProvenanceStore())

    fetched = await executor(tool="get_data", args={"spec_id": spec_id})

    assert fetched["served"] == {
        "spec_id": spec_id,
        "entities": {"origin": ["country/USA"], "destination": ["country/GHA", "country/KEN"]},
        "measured_property": "amount",
        "netting_basis": "Gross",
        "components": [{"role": "whole", "periods": [[2015, 2024]]}],
    }


async def test_a_fetch_that_states_no_frame_ref_logs_which_spec_was_read_by_its_served_pair(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A `get_data` result with no `frame_ref` leaves the store pair unstated, so
    the frame is opened by the pair apis serves, and the executor warns."""
    spec_id = "spec_" + "1" * 32
    manifest = {
        "definition": {"spec_id": spec_id},
        "content_version": "cv_" + "1" * 32,
        "trace": {},
    }
    scripted_presentation_client([_tool_result(manifest)])
    executor = McpExecutor(settings=Settings(), provenance=ProvenanceStore())

    with caplog.at_level(logging.WARNING, logger="harness.studio.clients.executor"):
        fetched = await executor(tool="get_data", args={"spec_id": spec_id})

    assert fetched["store_refs"] == [{"spec_id": None, "content_version": None}]
    warned = [r for r in caplog.records if r.name == "harness.studio.clients.executor"]
    assert [r.levelno for r in warned] == [logging.WARNING]
    assert spec_id in warned[0].getMessage()


async def test_the_executor_reads_a_creates_body_and_write_token_from_meta(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """presentation-mcp carries a create's payload and its token in `_meta` alone, with
    no `structuredContent` and only model text in `content`. The token rides beside
    the component on the outcome, for the recorder to store, and is not in the
    component or the result's own `_meta`."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    envelope = resolved_revision("line_chart", component_id="cmp_1", frame_ref=frame_ref)
    written = _write_result(envelope)
    written.meta[COMPONENT_REPLY_META_KEY]["write_token"] = "cmw_secret"
    written.content = [SimpleNamespace(type="text", text="Line chart (`cmp_1`, revision 1).")]
    scripted_presentation_client([written])
    store = ProvenanceStore()
    store.put(conversation=current_conversation_id.get(), manifest={}, **frame_ref)
    executor = McpExecutor(settings=Settings(), provenance=store)

    result = await executor(tool="write_component", args={"intent": {"type": "line_chart"}})

    assert written.structured_content is None
    assert result["write_token"] == "cmw_secret"
    assert "cmw_" not in json.dumps(written.meta)
    assert result["component"]["component_id"] == "cmp_1"
    assert "cmw_" not in json.dumps(result["component"])


def test_a_timeout_key_leaves_the_write_token_out() -> None:
    error = _McpTimeoutError(
        ErrorData(code=REQUEST_TIMEOUT, message="timed out"),
        tool="write_component",
        arguments={"component_id": "cmp_1", "write_token": "cmw_secret"},
    )

    assert "cmw_" not in error.timeout_key


async def test_the_executor_asks_presentation_mcp_for_no_text_projection_on_every_write(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """The event stream carries the render, so every write, create or
    revise, sends `include_projection: none` beside the caller's own args."""
    client = scripted_presentation_client([_write_result(None), _write_result(None)])
    executor = McpExecutor(settings=Settings())
    create = {"intent": {"type": "line_chart", "title": "t"}}
    revise = {"component_id": "cmp_1", "intent": {"scale": "log"}}

    await executor(tool="write_component", args=create)
    await executor(tool="write_component", args=revise)

    assert client.arguments == [
        {**create, "include_projection": "none"},
        {**revise, "include_projection": "none"},
    ]
    assert "include_projection" not in create


async def test_the_executor_asks_presentation_mcp_for_no_projection_or_image_on_a_describe(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """The harness reads a describe's structured content alone, so the text
    lead and the chart image presentation-mcp sends its undeclared client
    are switched off, as they are for a write."""
    client = scripted_presentation_client([_write_result(None)])
    executor = McpExecutor(settings=Settings())
    args = {"component_id": "cmp_1"}

    await executor(tool="describe_component", args=args)

    assert client.arguments == [{**args, "include_projection": "none"}]
    assert "include_projection" not in args


@pytest.fixture
def definitions_without_window() -> Iterator[None]:
    """A definition store whose every definition states no window, so a card stating a
    relative period on any frame passes the closed-window rule."""
    set_definition_store(WindowDefinitions(None))
    yield
    set_definition_store(None)


@pytest.mark.usefixtures("definitions_without_window")
async def test_a_revise_is_held_to_the_basis_the_stored_revision_resolved(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """`describe_component` carries the stored revision's resolved payload in
    `_meta`, and its `change.basis` labels are the periods a title may not
    name when the stored intent states that basis against the latest data."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    envelope = resolved_revision("stat_card", component_id="cmp_1", frame_ref=frame_ref)
    latest = envelope["component"]["change"]["basis"][1]
    relative = [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}]
    stored = _component_result(
        {
            "component_id": "cmp_1",
            "revision": 1,
            "stored_intent": {
                "type": "stat_card",
                "frame_ref": frame_ref,
                "change": {"basis": relative},
            },
        },
        meta={RESOLVED_PAYLOAD_META_KEY: envelope},
    )
    client = scripted_presentation_client([stored])
    executor = McpExecutor(settings=Settings())

    result = await executor(
        tool="write_component",
        args={"component_id": "cmp_1", "intent": {"title": f"Aid in {latest[:4]}"}},
    )

    assert client.calls == ["describe_component"]
    assert result["refusal"]["code"] == "title_quotes_rolling_period"


@pytest.mark.usefixtures("definitions_without_window")
async def test_a_revise_stating_a_new_basis_is_held_to_the_basis_it_resolved(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """A patch that replaces `change` with a relative basis keeps the stored
    title, and is refused after the write when that title names a period the
    new revision resolved."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    envelope = resolved_revision(
        "stat_card", component_id="cmp_1", frame_ref=frame_ref, title="Aid in 2024"
    )
    stored = _component_result(
        {
            "component_id": "cmp_1",
            "revision": 1,
            "stored_intent": {"type": "stat_card", "frame_ref": frame_ref, "title": "Aid in 2024"},
        }
    )
    scripted_presentation_client([stored, _write_result(envelope)])
    store = ProvenanceStore()
    store.put(conversation=current_conversation_id.get(), manifest={}, **frame_ref)
    executor = McpExecutor(settings=Settings(), provenance=store)
    relative = [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}]

    result = await executor(
        tool="write_component",
        args={"component_id": "cmp_1", "intent": {"change": {"basis": relative}}},
    )

    assert result["outcome"] == "refusal"
    assert result["refusal"]["fix"] == {"period": "2024"}


@pytest.mark.usefixtures("definitions_without_window")
async def test_a_revise_changing_only_the_select_is_held_to_the_window_it_resolved(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """Another select can move the latest period of a card whose window is
    relative, so the stored title is judged after the write against the window
    the new revision resolved, which the stored one did not reach."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    envelope = resolved_revision("line_chart", component_id="cmp_1", frame_ref=frame_ref)
    relative = {
        "start": {"anchor": "latest", "offset": -5},
        "end": {"anchor": "latest", "offset": 0},
    }
    stored = _component_result(
        {
            "component_id": "cmp_1",
            "revision": 1,
            "stored_intent": {
                "type": "line_chart",
                "frame_ref": frame_ref,
                "title": "Aid to 2023",
                "window": relative,
            },
            "fact_summary": {"window": {"start": "2017", "end": "2022"}},
        },
        meta={RESOLVED_PAYLOAD_META_KEY: envelope},
    )
    written = _write_result(envelope)
    written.meta[COMPONENT_REPLY_META_KEY]["fact_summary"] = {
        "window": {"start": "2018", "end": "2023"}
    }
    client = scripted_presentation_client([stored, written])
    store = ProvenanceStore()
    store.put(conversation=current_conversation_id.get(), manifest={}, **frame_ref)
    executor = McpExecutor(settings=Settings(), provenance=store)

    result = await executor(
        tool="write_component",
        args={"component_id": "cmp_1", "intent": {"select": {"reporter": "FRA"}}},
    )

    assert client.calls == ["describe_component", "write_component"]
    assert result["outcome"] == "refusal"
    assert result["refusal"]["fix"] == {"period": "2023"}


class _UnreachableDefinitions:
    """A definition store whose backend cannot be reached."""

    async def get(self, spec_id: str, *, schema_version: int) -> None:
        raise DefinitionStoreUnavailable(spec_id)


@pytest.mark.parametrize(
    ("store", "code", "message"),
    [
        pytest.param("held", HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW, None, id="held"),
        pytest.param(
            "missing",
            "frame_unavailable",
            resolver__.WINDOW_UNKNOWN_MESSAGE,
            id="nothing-held",
        ),
        pytest.param(
            "unreachable",
            "service_unavailable",
            resolver__.WINDOW_PENDING_MESSAGE,
            id="store-unreachable",
        ),
    ],
)
async def test_a_card_after_a_restart_meets_the_closed_window(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    store: str,
    code: str,
    message: str | None,
) -> None:
    """An executor that never saw the frame fetched, as after a restart or on another
    instance, reads the frame's window from the stored definition. A relative period on a
    definition ending at 2020 is refused before any write. With no stored object stating
    the window the card is refused in Studio's words for a window not known, and with a
    store that cannot be read in its words for one to ask about again shortly."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    closed = {"kind": "range", "start_year": 2010, "end_year": 2020}
    client = scripted_presentation_client([])
    set_definition_store(
        _UnreachableDefinitions()
        if store == "unreachable"
        else WindowDefinitions(closed, held=store == "held")
    )
    try:
        result = await McpExecutor(settings=Settings())(
            tool="write_component",
            args={
                "intent": {
                    "type": "line_chart",
                    "frame_ref": frame_ref,
                    "window": {
                        "start": {"anchor": "latest", "offset": -4},
                        "end": {"anchor": "latest", "offset": 0},
                    },
                }
            },
        )
    finally:
        set_definition_store(None)

    assert client.calls == []
    assert result["outcome"] == "refusal"
    assert result["refusal"]["code"] == code
    if message is not None:
        assert result["refusal"]["message"] == message


async def test_the_executor_refuses_a_write_whose_result_carries_no_resolved_revision(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """A platform that stores the card but sends no envelope leaves nothing
    to draw, so the card is withheld under the harness's own code."""
    client = scripted_presentation_client([_write_result(None)])
    executor = McpExecutor(settings=Settings())

    result = await executor(
        tool="write_component", args={"intent": {"type": "line_chart", "title": "t"}}
    )

    assert client.calls == ["write_component"]
    assert result["outcome"] == "refusal"
    refusal = result["refusal"]
    assert refusal["code"] == "resolved_revision_unavailable"
    assert refusal["origin"] == "harness"
    assert refusal["retry_mode"] == "do_not_retry"


async def test_the_executor_withholds_a_card_with_no_linked_lineage_as_a_harness_refusal(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """The platform accepts the write, but no source manifest is linked to the
    frame it names, so the card is withheld. The refusal is the harness's own
    decision and carries origin `harness`."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    client = scripted_presentation_client(
        [_write_result(resolved_revision("line_chart", frame_ref=frame_ref))]
    )
    executor = McpExecutor(settings=Settings())  # an empty `ProvenanceStore`

    result = await executor(
        tool="write_component",
        args={"intent": {"type": "line_chart", "title": "t", "frame_ref": frame_ref}},
    )

    assert client.calls == ["write_component"]
    assert result["outcome"] == "refusal"
    refusal = result["refusal"]
    assert refusal["code"] == "provenance_unavailable"
    assert refusal["origin"] == "harness"
    assert refusal["retry_mode"] == "do_not_retry"


class _CardLineages:
    """The lineages a conversation's card writes commit, read back as
    `StudioStore.card_lineage` reads them: card `component_id`'s own row, else
    one drawn from `frame`, else one whose write named it, latest first."""

    def __init__(self) -> None:
        self.committed: list[CardLineage] = []
        self.reads: list[dict[str, Any]] = []
        # Raised by every read when set: a row that does not decode, a fault.
        self.raises: Exception | None = None
        # How long each read takes.
        self.delay_s = 0.0

    def commit(self, card: CardLineage) -> None:
        """A card write's commit: the first row for a card stands."""
        if all(row.component_id != card.component_id for row in self.committed):
            self.committed.append(card)

    async def card_lineage(
        self,
        principal: str,
        conversation_id: str,
        *,
        component_id: str | None = None,
        frame: tuple[str | None, str | None] | None = None,
    ) -> CardLineage | None:
        del principal, conversation_id
        self.reads.append({"component_id": component_id, "frame": frame})
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.raises is not None:
            raise self.raises
        latest = list(reversed(self.committed))
        for matches in (
            lambda card: component_id is not None and card.component_id == component_id,
            lambda card: frame is not None and card.frame == frame,
            lambda card: frame is not None and card.requested == frame,
        ):
            found = next((card for card in latest if matches(card)), None)
            if found is not None:
                return found
        return None


_FRAME_F = {"spec_id": "ops_" + "6" * 32, "content_version": "ocv_" + "6" * 32}
_KEY_F = (_FRAME_F["spec_id"], _FRAME_F["content_version"])
# A frame no card was drawn from.
_FRAME_G = {"spec_id": "ops_" + "b" * 32, "content_version": "ocv_" + "b" * 32}


def _drawn_on_f() -> ProvenanceStore:
    """A store holding frame F, resting on two retrievals whose step declared one StatVar."""
    conversation = current_conversation_id.get()
    store = ProvenanceStore()
    sources = []
    for n in (7, 8):
        ref = {"spec_id": "spec_" + str(n) * 32, "content_version": "cv_" + str(n) * 32}
        citation = {"text": f"src:{n}", "sources": [{"ref": f"src:{n}", "label": f"src:{n}"}]}
        store.put(conversation=conversation, manifest={"citation": citation}, **ref)
        sources.append((ref["spec_id"], ref["content_version"]))
    assert store.alias(conversation=conversation, **_FRAME_F, sources=sources, stat_var_count=1)
    return store


def _written_on_f(component_id: str, *, revision: int = 1) -> SimpleNamespace:
    return _component_result(
        {"component_id": component_id, "revision": revision, "fact_summary": {}},
        meta={
            RESOLVED_PAYLOAD_META_KEY: resolved_revision(
                "line_chart", component_id=component_id, revision=revision, frame_ref=_FRAME_F
            )
        },
    )


async def test_a_revise_of_a_card_with_no_lineage_row_borrows_the_row_of_a_card_on_its_frame(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """Card X was drawn on frame F before lineages were stored, and card Y
    later drawn on F stored F's. A fresh executor revises X, naming F as Edit
    Card does: one read finds no row of X's and Y's row for F, and X is drawn
    with Y's sources and count. A revise of Y on the instance that drew it,
    which holds F, reads nothing and carries no lineage. X's revise, whose
    read found no row of X's own, carries X's for its write to commit."""
    client = scripted_presentation_client(
        [
            _written_on_f("cmp_y"),
            _written_on_f("cmp_x", revision=2),
            _written_on_f("cmp_y", revision=2),
        ]
    )
    current_conversation_key.set(("principal", current_conversation_id.get()))
    lineages = _CardLineages()
    drawing = McpExecutor(settings=Settings(), provenance=_drawn_on_f(), card_lineages=lineages)
    drawn_y = await drawing(
        tool="write_component",
        args={"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_F}},
    )
    lineages.commit(drawn_y.pop(CARD_LINEAGE_KEY))
    fresh = McpExecutor(settings=Settings(), provenance=ProvenanceStore(), card_lineages=lineages)
    revise = {"intent": {"title": "New"}, CARD_FRAME_KEY: _FRAME_F}

    revised_x = await fresh(tool="write_component", args={"component_id": "cmp_x", **revise})
    revised_y = await drawing(tool="write_component", args={"component_id": "cmp_y", **revise})

    # The frame the caller read rides no call to the platform.
    assert client.calls == ["write_component"] * 3
    assert all(CARD_FRAME_KEY not in arguments for arguments in client.arguments)
    assert lineages.reads == [{"component_id": "cmp_x", "frame": _KEY_F}]
    assert revised_x["outcome"] == "ok", revised_x
    drawn, revised = drawn_y["component"], revised_x["component"]
    assert [source["id"] for source in drawn["provenance"]["sources"]] == ["src:7", "src:8"]
    assert revised["provenance"]["sources"] == drawn["provenance"]["sources"]
    assert revised["fact_summary"]["attribution"] == drawn["fact_summary"]["attribution"]
    assert revised_x[CARD_LINEAGE_KEY].component_id == "cmp_x"
    assert revised_x[CARD_LINEAGE_KEY].lineage == lineages.committed[0].lineage
    assert revised_y["outcome"] == "ok", revised_y
    assert CARD_LINEAGE_KEY not in revised_y


async def test_a_card_on_a_bare_spec_id_the_platform_resolves_to_a_held_frame_draws(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """An intent naming a bare `spec_` id names no pair the executor can look
    up, so nothing is read and the write goes on. The platform resolves it to
    a frame the store holds, and the card draws."""
    scripted_presentation_client([_written_on_f("cmp_1")])
    current_conversation_key.set(("principal", current_conversation_id.get()))
    lineages = _CardLineages()
    executor = McpExecutor(settings=Settings(), provenance=_drawn_on_f(), card_lineages=lineages)

    drawn = await executor(
        tool="write_component",
        args={"intent": {"type": "line_chart", "title": "t", "frame_ref": {"spec_id": "spec_1"}}},
    )

    assert drawn["outcome"] == "ok", drawn
    assert lineages.reads == []
    assert drawn[CARD_LINEAGE_KEY].frame == _KEY_F


@pytest.mark.parametrize(
    ("args", "fault"),
    [
        pytest.param(
            {"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_G}},
            None,
            id="create-on-a-frame-no-card-holds",
        ),
        pytest.param(
            {"component_id": "cmp_x", "intent": {"title": "New"}, CARD_FRAME_KEY: _FRAME_G},
            None,
            id="revise-on-a-frame-no-card-holds",
        ),
        pytest.param(
            {"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_G}},
            CardLineageDecodeError("members do not decode"),
            id="row-that-does-not-decode",
        ),
        pytest.param(
            {"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_G}},
            DatabaseUnavailable("unreachable"),
            id="store-unreachable",
        ),
        pytest.param(
            {"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_G}},
            LookupError("not loaded"),
            id="not-loaded",
        ),
        pytest.param(
            {"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_G}},
            "hangs",
            id="past-the-budget",
        ),
    ],
)
async def test_a_write_whose_lineage_cannot_be_restored_goes_on_as_with_no_lineage_store(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
    args: dict[str, Any],
    fault: Exception | str | None,
) -> None:
    """Restoring is best effort. Whether no card on the frame has a row or the
    read fails, however it fails, the write is sent and comes back exactly as
    it does from an executor with no lineage store: here, a card withheld
    for a frame with no lineage."""
    monkeypatch.setattr(mcp_client, "LINEAGE_READ_BUDGET_S", 0.05)
    client = scripted_presentation_client([_written_on_f("cmp_1"), _written_on_f("cmp_1")])
    current_conversation_key.set(("principal", current_conversation_id.get()))
    lineages = _CardLineages()
    if fault == "hangs":
        lineages.delay_s = 60.0
    elif isinstance(fault, Exception):
        lineages.raises = fault
    with_store = McpExecutor(
        settings=Settings(), provenance=ProvenanceStore(), card_lineages=lineages
    )
    without = McpExecutor(settings=Settings(), provenance=ProvenanceStore())

    async with asyncio.timeout(5):
        written = await with_store(tool="write_component", args=dict(args))
    expected = await without(tool="write_component", args=dict(args))

    assert client.calls == ["write_component", "write_component"]
    assert written == expected
    assert written["refusal"]["code"] == HarnessCode.PROVENANCE_UNAVAILABLE
    assert len(lineages.reads) == 2


async def test_a_card_whose_resolved_frame_the_store_lacks_reads_it_once_after_the_write(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """The write names frame N, which the store holds, and the platform draws
    the card from F, which it lacks (evicted, or never held here). Once the
    write returns, one read by F restores the stored lineage and the card
    draws with it."""
    scripted_presentation_client([_written_on_f("cmp_2")])
    current_conversation_key.set(("principal", current_conversation_id.get()))
    conversation = current_conversation_id.get()
    lineages = _CardLineages()
    on_f = _drawn_on_f()
    lineage_f = on_f.get(conversation=conversation, **_FRAME_F)
    assert lineage_f is not None
    lineages.commit(
        CardLineage(component_id="cmp_1", frame=_KEY_F, lineage=lineage_f, stat_var_count=1)
    )
    store = ProvenanceStore()
    store.put(conversation=conversation, manifest={}, **_FRAME_G)
    executor = McpExecutor(settings=Settings(), provenance=store, card_lineages=lineages)

    drawn = await executor(
        tool="write_component",
        args={"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_G}},
    )

    assert drawn["outcome"] == "ok", drawn
    assert lineages.reads == [{"component_id": None, "frame": _KEY_F}]
    assert [source["id"] for source in drawn["component"]["provenance"]["sources"]] == [
        "src:7",
        "src:8",
    ]
    assert drawn["component"]["fact_summary"]["attribution"]["indicator_count"] == 1


async def test_a_card_drawn_after_a_restore_states_the_warnings_its_frames_step_raised(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card drawn on frame F, whose step raised `reporters_summed`, commits
    that warning with its lineage. A second card on F, drawn by an executor
    whose store lacks F, restores the stored lineage and states the warning
    when the read of F's derived-manifest warnings fails."""
    scripted_presentation_client([_written_on_f("cmp_1"), _written_on_f("cmp_2")])
    current_conversation_key.set(("principal", current_conversation_id.get()))
    conversation = current_conversation_id.get()

    async def read_warnings(ref: FrameRef) -> list[dict[str, Any]]:
        raise DerivedUnread(code="upstream_error", retryable=True, detail="no answer")

    monkeypatch.setattr(summaries_, "derived_warnings", read_warnings)
    drawn = _drawn_on_f()
    lineage_f = drawn.get(conversation=conversation, **_FRAME_F)
    assert lineage_f is not None
    sources = [(member.spec_id, member.content_version) for member in lineage_f]
    assert drawn.alias(
        conversation=conversation,
        **_FRAME_F,
        sources=sources,
        stat_var_count=1,
        warnings=[_REPORTERS_SUMMED],
    )
    lineages = _CardLineages()
    first = McpExecutor(settings=Settings(), provenance=drawn, card_lineages=lineages)
    second = McpExecutor(settings=Settings(), provenance=ProvenanceStore(), card_lineages=lineages)
    args = {"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_F}}

    one = await first(tool="write_component", args=dict(args))
    lineages.commit(one.pop(CARD_LINEAGE_KEY))
    two = await second(tool="write_component", args=dict(args))

    assert two["outcome"] == "ok", two
    assert lineages.reads[-1] == {"component_id": None, "frame": _KEY_F}
    for card in (one, two):
        assert [warning["code"] for warning in card["component"]["provenance"]["warnings"]] == [
            "reporters_summed"
        ]


async def test_a_write_reads_a_frame_it_already_read_and_missed_only_once(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """The write names F, which neither the store nor any card holds, and the
    platform draws the card from F: the read before the write found nothing,
    so none follows it."""
    scripted_presentation_client([_written_on_f("cmp_2")])
    current_conversation_key.set(("principal", current_conversation_id.get()))
    lineages = _CardLineages()
    executor = McpExecutor(
        settings=Settings(), provenance=ProvenanceStore(), card_lineages=lineages
    )

    written = await executor(
        tool="write_component",
        args={"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_F}},
    )

    assert written["refusal"]["code"] == HarnessCode.PROVENANCE_UNAVAILABLE
    assert lineages.reads == [{"component_id": None, "frame": _KEY_F}]


class _StalledLineages(_CardLineages):
    """A store whose connection stalls: the read hangs, and so does its
    cleanup once the read is cancelled."""

    def __init__(self) -> None:
        super().__init__()
        self.cleaned_up = asyncio.Event()

    async def card_lineage(self, *args: Any, **kwargs: Any) -> CardLineage | None:
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.5)
            self.cleaned_up.set()
        return None  # pragma: no cover -- the read is always cancelled


async def test_a_lineage_read_on_a_stalled_connection_returns_at_its_budget(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The write waits for the read at most its budget, however long the
    cancelled read takes to clean up; the cleanup runs on in the
    background."""
    monkeypatch.setattr(mcp_client, "LINEAGE_READ_BUDGET_S", 0.05)
    scripted_presentation_client([_written_on_f("cmp_2")])
    current_conversation_key.set(("principal", current_conversation_id.get()))
    lineages = _StalledLineages()
    executor = McpExecutor(
        settings=Settings(), provenance=ProvenanceStore(), card_lineages=lineages
    )

    started = time.monotonic()
    written = await executor(
        tool="write_component",
        args={"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_F}},
    )

    assert time.monotonic() - started < 0.4
    assert written["refusal"]["code"] == HarnessCode.PROVENANCE_UNAVAILABLE
    assert not lineages.cleaned_up.is_set()
    await asyncio.wait_for(lineages.cleaned_up.wait(), timeout=5)
    await asyncio.sleep(0)
    assert executor._abandoned_reads == set()


async def test_the_resolved_frames_read_runs_outside_the_write_retrys_deadline(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retried write the platform stored with 0.05 s of its call deadline
    left draws its card even when the read of its resolved frame takes
    longer: the read runs once the retried call has returned."""
    monkeypatch.setattr(mcp_client, "LINEAGE_READ_BUDGET_S", 2.0)
    scripted_presentation_client(
        [
            _presentation_refusal("retry_after_delay", fix={"rows_requested": 250_000}),
            _written_on_f("cmp_2"),
        ]
    )
    current_conversation_key.set(("principal", current_conversation_id.get()))
    conversation = current_conversation_id.get()
    lineages = _CardLineages()
    lineage_f = _drawn_on_f().get(conversation=conversation, **_FRAME_F)
    assert lineage_f is not None
    lineages.commit(
        CardLineage(component_id="cmp_1", frame=_KEY_F, lineage=lineage_f, stat_var_count=1)
    )
    lineages.delay_s = 0.3
    store = ProvenanceStore()
    store.put(conversation=conversation, manifest={}, **_FRAME_G)
    clock = FakeClock()
    deadline_s = studio_deadlines(settings=Settings()).call_timeout_s("write_component")

    async def wait(seconds: float) -> None:
        clock.now = deadline_s - 0.05

    executor = McpExecutor(
        settings=Settings(),
        provenance=store,
        card_lineages=lineages,
        sleep=wait,
        jitter=random.Random(7).uniform,
        clock=clock,
    )

    drawn = await executor(
        tool="write_component",
        args={"intent": {"type": "line_chart", "title": "t", "frame_ref": _FRAME_G}},
    )

    assert drawn["outcome"] == "ok", drawn
    assert lineages.reads == [{"component_id": None, "frame": _KEY_F}]


async def test_a_revise_that_read_its_cards_own_row_commits_no_lineage(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """The restore read found card X's own row, so X's lineage is stored and
    its write carries none. A card whose read found another card's row
    carries its own (`test_a_revise_of_a_card_with_no_lineage_row_...`)."""
    scripted_presentation_client([_written_on_f("cmp_x", revision=2)])
    current_conversation_key.set(("principal", current_conversation_id.get()))
    lineage_f = _drawn_on_f().get(conversation=current_conversation_id.get(), **_FRAME_F)
    assert lineage_f is not None
    lineages = _CardLineages()
    lineages.commit(
        CardLineage(component_id="cmp_x", frame=_KEY_F, lineage=lineage_f, stat_var_count=1)
    )
    executor = McpExecutor(
        settings=Settings(), provenance=ProvenanceStore(), card_lineages=lineages
    )

    revised = await executor(
        tool="write_component",
        args={"component_id": "cmp_x", "intent": {"title": "New"}, CARD_FRAME_KEY: _FRAME_F},
    )

    assert revised["outcome"] == "ok", revised
    assert lineages.reads == [{"component_id": "cmp_x", "frame": _KEY_F}]
    assert CARD_LINEAGE_KEY not in revised


async def test_a_card_on_a_retrieval_served_under_another_pair_restores_by_either_pair(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """A retrieval minted with extra columns is named by its `frame_ref` and
    served under the manifest's own pair, which the platform draws the card
    from. The card's row keeps both, so a fresh executor writing on either
    pair restores the card's lineage."""
    served = {"spec_id": "spec_" + "9" * 32, "content_version": "cv_" + "9" * 32}
    named = {"spec_id": served["spec_id"], "content_version": "cv_" + "a" * 32}
    citation = {"text": "src:9", "sources": [{"ref": "src:9", "label": "src:9"}]}
    manifest = {
        "definition": {"spec_id": served["spec_id"]},
        "content_version": served["content_version"],
        "frame_ref": named,
        "citation": citation,
    }

    def written(component_id: str) -> SimpleNamespace:
        return _component_result(
            {"component_id": component_id, "revision": 1, "fact_summary": {}},
            meta={
                RESOLVED_PAYLOAD_META_KEY: resolved_revision(
                    "line_chart", component_id=component_id, revision=1, frame_ref=served
                )
            },
        )

    scripted_presentation_client([written("cmp_1"), written("cmp_2"), written("cmp_3")])
    current_conversation_key.set(("principal", current_conversation_id.get()))
    drawn = ProvenanceStore()
    drawn.put_retrieval(conversation=current_conversation_id.get(), manifest=manifest)
    lineages = _CardLineages()
    first = McpExecutor(settings=Settings(), provenance=drawn, card_lineages=lineages)
    card = await first(
        tool="write_component",
        args={"intent": {"type": "line_chart", "title": "t", "frame_ref": named}},
    )
    stored = card.pop(CARD_LINEAGE_KEY)
    lineages.commit(stored)

    redrawn = []
    for frame_ref in (named, served):
        fresh = McpExecutor(
            settings=Settings(), provenance=ProvenanceStore(), card_lineages=lineages
        )
        redrawn.append(
            await fresh(
                tool="write_component",
                args={"intent": {"type": "line_chart", "title": "t", "frame_ref": frame_ref}},
            )
        )

    assert stored.frame == (served["spec_id"], served["content_version"])
    assert stored.requested == (named["spec_id"], named["content_version"])
    assert [outcome["outcome"] for outcome in redrawn] == ["ok", "ok"], redrawn
    for outcome in redrawn:
        assert (
            outcome["component"]["provenance"]["sources"]
            == (card["component"]["provenance"]["sources"])
        )


@pytest.mark.parametrize(
    "asked",
    [
        pytest.param("replayed", id="recreate-on-the-stored-intents-frame"),
        pytest.param("named", id="redraw-on-the-frame-the-first-create-named"),
    ],
)
async def test_a_rolling_recreate_on_a_fresh_executor_states_the_first_draws_sources_and_count(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
    asked: str,
) -> None:
    """A rolling card asked for on frame N is drawn on N's replay R from a
    frame resting on two retrievals whose step declared one StatVar. A second
    executor, its provenance store empty, writes a card asking for R (an Edit
    Card recreate from the stored intent), which the rolling rules replay onto
    R2, or for N (a redraw from the canvas), replayed onto R again. It reads the first card's stored
    lineage before the write, so the new card states the same sources and
    indicator count."""
    named = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}
    replayed = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}
    replayed_again = {"spec_id": "ops_" + "3" * 32, "content_version": "ocv_" + "3" * 32}
    moves = {
        (named["spec_id"], named["content_version"]): replayed,
        (replayed["spec_id"], replayed["content_version"]): replayed_again,
    }

    async def admit(self: RollingCards, args: dict[str, Any], **_: Any) -> AdmittedWrite:
        intent = args["intent"]
        frame = intent["frame_ref"]
        target = moves[(frame["spec_id"], frame["content_version"])]
        return AdmittedWrite(
            args={**args, "intent": {**intent, "frame_ref": target}}, replayed_from=dict(frame)
        )

    monkeypatch.setattr(RollingCards, "admit", admit)
    redraw_frame = replayed if asked == "replayed" else named
    written_on = moves[(redraw_frame["spec_id"], redraw_frame["content_version"])]
    scripted_presentation_client(
        [
            _component_result(
                {"component_id": component_id, "revision": 1, "fact_summary": {}},
                meta={
                    RESOLVED_PAYLOAD_META_KEY: resolved_revision(
                        "line_chart", component_id=component_id, revision=1, frame_ref=frame_ref
                    )
                },
            )
            for component_id, frame_ref in (("cmp_1", replayed), ("cmp_2", written_on))
        ]
    )
    conversation = current_conversation_id.get()
    current_conversation_key.set(("principal", conversation))
    drawn = ProvenanceStore()
    sources = []
    for n in (4, 5):
        ref = {"spec_id": "spec_" + str(n) * 32, "content_version": "cv_" + str(n) * 32}
        citation = {"text": f"src:{n}", "sources": [{"ref": f"src:{n}", "label": f"src:{n}"}]}
        drawn.put(conversation=conversation, manifest={"citation": citation}, **ref)
        sources.append((ref["spec_id"], ref["content_version"]))
    assert drawn.alias(conversation=conversation, **named, sources=sources, stat_var_count=1)
    lineages = _CardLineages()
    first = McpExecutor(settings=Settings(), provenance=drawn, card_lineages=lineages)
    drawn_card = await first(
        tool="write_component",
        args={"intent": {"type": "line_chart", "title": "t", "frame_ref": named}},
    )
    lineages.commit(drawn_card.pop(CARD_LINEAGE_KEY))

    second = McpExecutor(settings=Settings(), provenance=ProvenanceStore(), card_lineages=lineages)
    redrawn = await second(
        tool="write_component",
        args={
            "intent": {
                "type": "line_chart",
                "title": "t",
                "frame_ref": redraw_frame,
            }
        },
    )

    assert redrawn["outcome"] == "ok", redrawn
    first_card, new_card = drawn_card["component"], redrawn["component"]
    assert [source["id"] for source in first_card["provenance"]["sources"]] == ["src:4", "src:5"]
    assert new_card["provenance"]["sources"] == first_card["provenance"]["sources"]
    assert first_card["fact_summary"]["attribution"]["indicator_count"] == 1
    assert new_card["fact_summary"]["attribution"] == first_card["fact_summary"]["attribution"]
    assert new_card["provenance"]["inputs"][0] == written_on


async def test_the_executor_relays_a_platform_write_refusal_as_a_service_refusal(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    scripted_presentation_client(
        [
            _presentation_result(
                Refusal(
                    error="constraint_violation",
                    retry=RetryMode.CORRECT_AND_RETRY,
                    detail="the chart breaks a display rule",
                    fix="violates constraint 'comparable_units_required'",
                )
            )
        ]
    )
    executor = McpExecutor(settings=Settings())

    result = await executor(tool="write_component", args={"intent": {"type": "line_chart"}})

    refusal = result["refusal"]
    assert refusal["code"] == "constraint_violation"
    assert refusal["origin"] == "service"
    assert "comparable_units_required" in refusal["advice"]


async def test_describe_frame_refuses_a_frame_whose_recipe_read_may_mend_as_transient(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whether a derived frame rolls is unknown while its recipe read fails in a
    way a retry may mend, so the description is refused as a transient failure of
    the description, not of a card."""

    async def unread(ref: Any) -> None:
        raise DerivedUnread(code="upstream_error", retryable=True, detail="dfo-apis timed out")

    monkeypatch.setattr("harness.cards.rolling.cards.derived_recipe", unread)
    scripted_presentation_client([_tool_result({"columns": []}) for _ in range(5)])
    # The executor retries a refusal of this mode; the sleeps are not waited.
    executor = McpExecutor(settings=Settings(), sleep=_Sleeps())
    frame_ref = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}

    result = await executor(tool="describe_frame", args={"frame_ref": frame_ref})

    assert result["outcome"] == "refusal"
    refusal = result["refusal"]
    assert (refusal["code"], refusal["retry_mode"]) == (
        "transient_unavailable",
        "retry_after_delay",
    )
    assert "card" not in refusal["message"]


async def test_describe_frame_refuses_a_rolling_frame_with_no_anchor_as_a_card_on_it(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rolling recipe with a null anchor is refused for good to a card written
    on it (`RollingCards.frame`), and its description meets the same refusal."""
    spec = "spec_" + "a" * 32
    root = {"spec_id": spec, "content_version": "cv_" + "1" * 32}
    recipe = {
        "tree": {
            "op_spec": {
                "verb": "filter",
                "parameters": {"rolling": {"population": [{"spec_id": spec, "bindings": {}}]}},
            },
            "inputs": {"frame_ref": {"root": 0, "frame": root}},
        },
        "roots": [{"dataset": root, "frame": root, "options": {}}],
        "anchor": None,
    }

    async def anchorless(ref: Any) -> dict[str, Any]:
        del ref
        return recipe

    monkeypatch.setattr("harness.cards.rolling.cards.derived_recipe", anchorless)
    scripted_presentation_client([_tool_result({"columns": []})])
    executor = McpExecutor(settings=Settings())
    frame_ref = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}

    result = await executor(tool="describe_frame", args={"frame_ref": frame_ref})

    assert result["outcome"] == "refusal"
    assert result["refusal"]["code"] == "rolling_replay_refused"
    written = await executor(tool="write_component", args={"intent": {"frame_ref": frame_ref}})
    assert written["refusal"]["code"] == result["refusal"]["code"]


class _ScriptedMcpClient:
    """A `Client.call_tool` stand-in that runs through a scripted list of
    outcomes, one per call: an exception is raised, anything else is
    returned."""

    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.calls: list[str] = []
        self.arguments: list[dict[str, Any]] = []

    async def call_tool(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        meta: dict[str, str],
        progress_handler: Any,
        raise_on_error: bool,
    ) -> Any:
        self.calls.append(tool)
        self.arguments.append(arguments)
        outcome = self._script.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.mark.parametrize("background", [False, True], ids=["foreground", "background"])
@pytest.mark.parametrize(
    ("raised", "on_connect", "outcome"),
    [
        (MCPError(code=REQUEST_TIMEOUT, message="slow"), False, "timeout"),
        (RuntimeError("transport closed"), False, "transport_failed"),
        (RuntimeError("connection refused"), True, "transport_failed"),
        (asyncio.CancelledError(), False, "cancelled"),
    ],
    ids=["timeout", "transport", "connect", "cancelled"],
)
async def test_a_get_data_call_with_no_result_still_leaves_one_tool_result(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
    raised: BaseException,
    on_connect: bool,
    outcome: str,
    background: bool,
) -> None:
    """A `get_data` that times out, whose child fails, or that is cancelled
    raises and adds one `dfo.tool_result` observation naming how it ended. That
    holds for a run's call and an early mint's (`get_data_in_background`, marked
    background) alike, and for one whose caller cannot be named
    (`transport_failed`). An early mint whose segment has ended starts a flush of
    its root and does not wait for it. A timeout is the call's own deadline
    expiring, and a cancel is its caller's."""
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    flushes: list[str] = []

    @contextmanager
    def rooted(_name: str) -> Iterator[bool]:
        yield True

    monkeypatch.setattr(resolver_, "root_if_span_ended", rooted)
    monkeypatch.setattr(resolver_, "start_telemetry_flush", lambda: flushes.append("started"))
    if outcome == "timeout":
        monkeypatch.setattr(CallDeadlines, "call_timeout_s", lambda self, tool: 0.05)
    # The caller's cancel is the one a call hears: the child hangs until it.
    hangs = outcome == "cancelled"
    client = scripted_presentation_client(
        [] if on_connect else [MCPError(code=REQUEST_TIMEOUT, message="hang") if hangs else raised]
    )
    executor = McpExecutor(settings=Settings())
    if on_connect:

        def unnamed() -> CallerTurn:
            raise raised

        monkeypatch.setattr(resolver_, "current_caller_turn", unnamed)

    call = executor.get_data_in_background if background else executor._get_data
    raises: tuple[type[BaseException], ...] = (
        _McpTimeoutError,
        RuntimeError,
        asyncio.CancelledError,
    )
    if outcome == "transport_failed" and not on_connect:
        # The scripted fault, raised in the child, reaches the call as the
        # server's internal error, as an exception escaping a child's tool does.
        raises = (MCPError,)
    with pytest.raises(raises) as raised_info:
        if hangs:
            step = asyncio.create_task(call({"spec_id": "spec_" + "1" * 32}))
            await until(lambda: bool(client.calls), timeout=1.0)
            step.cancel()
            await step
        else:
            await call({"spec_id": "spec_" + "1" * 32})

    if raises == (MCPError,):
        assert type(raised_info.value) is MCPError
        assert raised_info.value.error.code == INTERNAL_ERROR
    marked = {"mint": "background"} if background else {}
    assert events == [("dfo.tool_result", {"tool": "get_data", "outcome": outcome, **marked})]
    flushed = ["started"] if background else []
    assert flushes == flushed


async def test_an_early_mint_answer_leaves_one_tool_result_and_no_fetched_spec(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An early mint's answer adds one `dfo.tool_result` marked background,
    naming its spec, and the turn hears no fetched spec from it. The call
    only warms the frame its run fetches later."""
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    spec_id = "spec_" + "1" * 32
    scripted_presentation_client(
        [_tool_result({"spec_id": spec_id, mint_admission.BACKGROUND_OUTCOME_KEY: "posted"})]
    )
    uses: list[tuple[str, str]] = []
    token = current_spec_uses.set(lambda use, spec: uses.append((use, spec)))
    try:
        outcome = await McpExecutor(settings=Settings()).get_data_in_background(
            {"spec_id": spec_id}
        )
    finally:
        current_spec_uses.reset(token)

    assert outcome == "posted"
    assert events == [
        (
            "dfo.tool_result",
            {"tool": "get_data", "outcome": "ok", "spec_id": spec_id, "mint": "background"},
        )
    ]
    assert uses == []


def _assembled_summary(
    *, drawn: int, resolved: int, series_cut: int
) -> tuple[ProvenanceStore, dict[str, Any], dict[str, Any]]:
    """Assemble a card over a manifest of `resolved` StatVars whose chart
    draws the first `drawn`; returns the store, the envelope and the platform facts."""
    refs = [f"dcid:Count_{i}" for i in range(resolved)]
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    store = ProvenanceStore()
    manifest = {"trace": {"resolved_stat_vars": [{"ref": ref, "roles": []} for ref in refs]}}
    store.put(conversation=current_conversation_id.get(), manifest=manifest, **frame_ref)
    envelope = resolved_revision(
        "line_chart", component_id="cmp_1", revision=1, frame_ref=frame_ref
    )
    facts = {
        "series": [
            {"id": f"s{i}", "coordinates": {"stat_var": refs[i], "unit": "n"}} for i in range(drawn)
        ],
        "series_cut": series_cut,
    }
    return store, envelope, facts


async def _assembled_component(
    executor: McpExecutor, *, reply: dict[str, Any], envelope: dict[str, Any]
) -> dict[str, Any] | None:
    """The wire component `_assemble_component` builds, or `None` when it
    refuses."""
    assembled = await executor._assemble_component(reply=reply, envelope=envelope)
    return assembled.component if assembled is not None else None


async def test_a_cut_series_list_leaves_the_attribution_counting_every_stat_var() -> None:
    store, envelope, facts = _assembled_summary(drawn=20, resolved=3000, series_cut=40)
    executor = McpExecutor(settings=Settings(), provenance=store)

    component = await _assembled_component(
        executor,
        reply={"component_id": "cmp_1", "revision": 1, "fact_summary": facts},
        envelope=envelope,
    )

    assert component is not None
    summary = component["fact_summary"]
    assert summary["attribution"]["label"].endswith(" · 3000 indicator(s)")
    assert " of " not in summary["attribution"]["label"]
    assert summary["attribution"]["indicator_count"] == 3000


async def test_a_cut_series_list_states_how_many_of_the_series_it_shows() -> None:
    store, envelope, facts = _assembled_summary(drawn=20, resolved=3000, series_cut=40)
    executor = McpExecutor(settings=Settings(), provenance=store)
    reply = {"component_id": "cmp_1", "revision": 1, "fact_summary": facts}

    cut = await _assembled_component(executor, reply=reply, envelope=envelope)
    facts["series_cut"] = 0
    whole = await _assembled_component(executor, reply=reply, envelope=envelope)

    assert cut is not None and whole is not None
    assert cut["fact_summary"]["series_truncated"] == {"showing": 20, "total": 60}
    FactSummary.model_validate(cut["fact_summary"])
    assert "series_truncated" not in whole["fact_summary"]


_REPORTERS_SUMMED = {
    "code": "reporters_summed",
    "severity": "warning",
    "message": "Values add the rows of two or more reporting organisations.",
}
_COVERAGE_GAP = {"code": "coverage_gap", "severity": "warn", "message": "2023 is provisional"}


_READ_FAILS = DerivedUnread(code="upstream_error", retryable=True, detail="no answer")


@pytest.mark.parametrize(
    ("retrieval_warnings", "recorded", "served", "codes"),
    [
        pytest.param([], [], [_REPORTERS_SUMMED], ["reporters_summed"], id="frame-warns"),
        pytest.param([_COVERAGE_GAP], [], [], ["coverage_gap"], id="frame-warns-none"),
        pytest.param(
            [_REPORTERS_SUMMED, _COVERAGE_GAP],
            [],
            [_REPORTERS_SUMMED],
            ["reporters_summed", "coverage_gap"],
            id="both-raise-the-code",
        ),
        pytest.param([_COVERAGE_GAP], [], _READ_FAILS, ["coverage_gap"], id="read-fails"),
        pytest.param(
            [_COVERAGE_GAP],
            [_REPORTERS_SUMMED],
            _READ_FAILS,
            ["coverage_gap", "reporters_summed"],
            id="read-fails-step-raised",
        ),
        pytest.param(
            [],
            [_REPORTERS_SUMMED],
            [_REPORTERS_SUMMED],
            ["reporters_summed"],
            id="step-and-manifest-raise-the-code",
        ),
    ],
)
async def test_a_card_over_a_derived_frame_states_the_warnings_its_manifest_serves(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    retrieval_warnings: list[dict[str, Any]],
    recorded: list[dict[str, Any]],
    served: list[dict[str, Any]] | DerivedUnread,
    codes: list[str],
) -> None:
    """A card over an analysis (`ops_`) frame states the warnings dfo-apis serves
    in the frame's derived manifest, then those the step that produced the
    frame raised, after its retrievals' own, each code once, reading the
    manifest once. A failed read still renders the card, with its retrievals'
    warnings and the step's, and logs the frame."""
    retrieval = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    derived = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}
    store = ProvenanceStore()
    conversation = current_conversation_id.get()
    store.put(conversation=conversation, manifest={"warnings": retrieval_warnings}, **retrieval)
    assert store.alias(
        conversation=conversation,
        sources=[(retrieval["spec_id"], retrieval["content_version"])],
        warnings=recorded,
        **derived,
    )
    reads: list[FrameRef] = []

    async def read_manifest(ref: FrameRef) -> dict[str, Any]:
        reads.append(ref)
        if isinstance(served, DerivedUnread):
            raise served
        return {"recipe": None, "warnings": served}

    monkeypatch.setattr("harness.cards.frames.derived.read_derived_manifest", read_manifest)
    executor = McpExecutor(settings=Settings(), provenance=store)
    envelope = resolved_revision("line_chart", component_id="cmp_1", revision=1, frame_ref=derived)

    with caplog.at_level(logging.WARNING, logger=summaries.logger.name):
        component = await _assembled_component(
            executor, reply={"component_id": "cmp_1", "revision": 1}, envelope=envelope
        )

    assert component is not None
    assert [warning["code"] for warning in component["provenance"]["warnings"]] == codes
    assert reads == [FrameRef.model_validate(derived)]
    logged = [record for record in caplog.records if derived["spec_id"] in record.getMessage()]
    assert bool(logged) is isinstance(served, DerivedUnread)


async def test_a_card_over_a_retrieval_frame_reads_no_derived_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieval = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    store = ProvenanceStore()
    store.put(
        conversation=current_conversation_id.get(),
        manifest={"warnings": [_COVERAGE_GAP]},
        **retrieval,
    )

    async def read_manifest(ref: FrameRef) -> dict[str, Any]:
        raise AssertionError(f"read the derived manifest of {ref}")

    monkeypatch.setattr("harness.cards.frames.derived.read_derived_manifest", read_manifest)
    executor = McpExecutor(settings=Settings(), provenance=store)
    envelope = resolved_revision(
        "line_chart", component_id="cmp_1", revision=1, frame_ref=retrieval
    )

    component = await _assembled_component(
        executor, reply={"component_id": "cmp_1", "revision": 1}, envelope=envelope
    )

    assert component is not None
    assert [warning["code"] for warning in component["provenance"]["warnings"]] == ["coverage_gap"]


async def test_a_card_drawn_from_a_derived_frame_names_the_retrieval_behind_it(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """A card over a frame an analysis verb derived from one retrieval tells
    the turn it drew the retrieval's spec, the one the datasets door serves,
    and not the derived frame's own."""
    retrieval = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    derived = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}
    store = ProvenanceStore()
    conversation = current_conversation_id.get()
    store.put(
        conversation=conversation,
        manifest={"definition": {"spec_id": retrieval["spec_id"]}, **retrieval},
        **retrieval,
    )
    assert store.alias(
        conversation=conversation,
        sources=[(retrieval["spec_id"], retrieval["content_version"])],
        stat_var_count=1,
        **derived,
    )
    envelope = resolved_revision("line_chart", component_id="cmp_1", revision=1, frame_ref=derived)
    scripted_presentation_client([_write_result(envelope)])
    executor = McpExecutor(settings=Settings(), provenance=store)
    uses: list[tuple[str, str]] = []
    token = current_spec_uses.set(lambda use, spec_id: uses.append((use, spec_id)))

    try:
        drawn = await executor(tool="write_component", args={"component_id": "cmp_1", "intent": {}})
    finally:
        current_spec_uses.reset(token)

    assert drawn["outcome"] == "ok", drawn
    assert uses == [("drawn", retrieval["spec_id"])]


async def test_a_card_over_a_derived_frame_counts_that_frames_stat_vars() -> None:
    """A family frame of 461 StatVars filtered to one: the card over the
    derived frame counts the one StatVar its producing step declared, and a
    card over the retrieval's own frame counts the manifest's 461."""
    store, root_envelope, facts = _assembled_summary(drawn=1, resolved=461, series_cut=0)
    root = root_envelope["provenance"]["inputs"][0]
    derived = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}
    linked = store.alias(
        conversation=current_conversation_id.get(),
        sources=[(root["spec_id"], root["content_version"])],
        stat_var_count=1,
        **derived,
    )
    assert linked
    executor = McpExecutor(settings=Settings(), provenance=store)
    reply = {"component_id": "cmp_1", "revision": 1, "fact_summary": facts}

    over_derived = await _assembled_component(
        executor,
        reply=reply,
        envelope=resolved_revision(
            "line_chart", component_id="cmp_1", revision=1, frame_ref=derived
        ),
    )
    over_root = await _assembled_component(executor, reply=reply, envelope=root_envelope)

    assert over_derived is not None
    assert over_root is not None
    derived_summary = over_derived["fact_summary"]
    assert derived_summary["attribution"]["indicator_count"] == 1
    assert derived_summary["attribution"]["label"].endswith(" · 1 indicator(s)")
    assert over_root["fact_summary"]["attribution"]["indicator_count"] == 461


async def test_a_card_over_a_summed_family_counts_the_stat_vars_the_sum_added() -> None:
    """A summed retrieval of 74 StatVars, with the apis service's trace still naming
    all 80 the definition resolved, and its frame aggregated by period: a
    card over either frame counts the 74 the sum added, not the one family
    ref the frame holds or the trace's 80."""
    store, root_envelope, facts = _assembled_summary(drawn=0, resolved=80, series_cut=0)
    root = root_envelope["provenance"]["inputs"][0]
    lineage = store.get(conversation=current_conversation_id.get(), **root)
    assert lineage is not None
    lineage[0].manifest["summed_stat_var_count"] = 74
    derived = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}
    root_key = (root["spec_id"], root["content_version"])
    assert store.alias(
        conversation=current_conversation_id.get(),
        sources=[root_key],
        stat_var_count=1,
        carried=[root_key],
        **derived,
    )
    executor = McpExecutor(settings=Settings(), provenance=store)
    reply = {"component_id": "cmp_1", "revision": 1, "fact_summary": facts}

    over_derived = await _assembled_component(
        executor,
        reply=reply,
        envelope=resolved_revision(
            "line_chart", component_id="cmp_1", revision=1, frame_ref=derived
        ),
    )
    over_root = await _assembled_component(executor, reply=reply, envelope=root_envelope)

    assert over_derived is not None
    assert over_root is not None
    assert over_derived["fact_summary"]["attribution"]["indicator_count"] == 74
    assert over_root["fact_summary"]["attribution"]["indicator_count"] == 74


async def test_the_platform_defaults_reach_the_wire_fact_summary() -> None:
    store, envelope, facts = _assembled_summary(drawn=1, resolved=1, series_cut=0)
    executor = McpExecutor(settings=Settings(), provenance=store)
    reply = {"component_id": "cmp_1", "revision": 1, "fact_summary": facts}

    without = await _assembled_component(executor, reply=reply, envelope=envelope)
    facts["defaults"] = [{"pointer": "/intent/select", "detail": "Drew every recipient."}]
    facts["a_member_the_platform_adds_later"] = {"x": 1}
    with_defaults = await _assembled_component(executor, reply=reply, envelope=envelope)

    assert without is not None
    assert "defaults" not in without["fact_summary"]
    assert with_defaults is not None
    assert with_defaults["fact_summary"]["defaults"] == [
        {"pointer": "/intent/select", "detail": "Drew every recipient."}
    ]
    # The strict wire model sees only the members `wire_fact_summary` names, so a
    # member the platform adds later does not break the frame.
    FactSummary.model_validate(with_defaults["fact_summary"])


_PERIOD = {
    "period_mode": "rolling",
    "period_start": "2020",
    "period_end": "2024",
    "latest_periods": 5,
    "period_grain": "year",
}
_PERIOD_KEYS = tuple(_PERIOD)


@pytest.mark.parametrize(
    ("meta_period", "body_period", "frame_period"),
    [
        (_PERIOD, {}, _PERIOD),
        (
            {
                "period_mode": "fixed",
                "period_start": "2023-01",
                "period_end": "2023-06",
                "latest_periods": None,
                "period_grain": "month",
            },
            {},
            {
                "period_mode": "fixed",
                "period_start": "2023-01",
                "period_end": "2023-06",
                "period_grain": "month",
            },
        ),
        (None, {}, {}),
        (None, _PERIOD, {}),
    ],
    ids=["latest-five-years", "fixed-months", "absent", "in-the-model-vocabulary"],
)
async def test_the_period_members_reach_the_card_frames_alone(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    meta_period: dict[str, object] | None,
    body_period: dict[str, object],
    frame_period: dict[str, object],
) -> None:
    """The period members a `write_component` result carries in `_meta` under
    `PERIOD_META_KEY` ride the `component.created` and `component.revised`
    frames' `fact_summary`, and neither the stored entry nor the planner's
    canvas digest holds them. Members in the model vocabulary are not read."""
    store, envelope, facts = _assembled_summary(drawn=1, resolved=1, series_cut=0)
    meta: dict[str, Any] = {RESOLVED_PAYLOAD_META_KEY: envelope}
    if meta_period is not None:
        meta[PERIOD_META_KEY] = meta_period
    scripted_presentation_client(
        [
            _component_result(
                {"component_id": "cmp_1", "revision": 1, "fact_summary": facts, **body_period},
                meta=meta,
            )
        ]
    )
    executor = McpExecutor(settings=Settings(), provenance=store)

    result = await executor(
        tool="write_component", args={"component_id": "cmp_1", "intent": {"title": "t"}}
    )
    assert result["outcome"] == "ok"
    component = result["component"]
    created = component_created(component, step_id="s1").model_dump(mode="json", exclude_none=True)
    revised = component_revised({**component, "revision": 2}, "cmp_1", {"title": "t"}).model_dump(
        mode="json", exclude_none=True
    )
    state = ConversationState(conversation_id="conv_1")
    land_component(state, component)

    def period(summary: dict[str, object]) -> dict[str, object]:
        return {key: summary[key] for key in _PERIOD_KEYS if key in summary}

    assert period(created["fact_summary"]) == period(revised["fact_summary"]) == frame_period
    held = json.dumps(
        [state.components, state.canvas_summary_state(), state.conversation_digest_state()]
    )
    assert not any(f'"{key}"' in held for key in (*_PERIOD_KEYS, STREAM_PERIOD_KEY))


@pytest.mark.parametrize(
    "unit",
    [
        None,
        "US Dollar",
        {"currency": "USD", "prices": "constant", "base_year": 2023},
        {
            "numerator": {"currency": "USD", "prices": "current"},
            "denominator": {"stat_var": "dcid:Count_Person", "label": "Total population"},
        },
    ],
    ids=["none", "name", "structured", "composed"],
)
async def test_the_platform_unit_reaches_the_wire_fact_summary_as_it_is(unit: object) -> None:
    store, envelope, facts = _assembled_summary(drawn=1, resolved=1, series_cut=0)
    executor = McpExecutor(settings=Settings(), provenance=store)
    facts["unit"] = unit

    component = await _assembled_component(
        executor,
        reply={"component_id": "cmp_1", "revision": 1, "fact_summary": facts},
        envelope=envelope,
    )

    assert component is not None
    assert component["fact_summary"].get("unit") == unit
    assert component_fault(component) is None


@pytest.mark.parametrize(
    ("args", "fault", "refused"),
    [
        pytest.param({"intent": {}}, {}, False, id="create-readable"),
        pytest.param(
            {"intent": {}}, {"type": "no_such_component_type"}, True, id="create-bad-type"
        ),
        pytest.param(
            {"component_id": "cmp_1", "intent": {"title": "t"}},
            {"fact_summary": None},
            True,
            id="revise-lacks-what-its-frame-carries",
        ),
        pytest.param(
            {"component_id": "cmp_1", "intent": {"title": "t"}},
            {"revision": 2, "type": "no_such_component_type"},
            False,
            id="revise-is-judged-on-component-revised-only",
        ),
        pytest.param(
            {"component_id": "cmp_1", "intent": {"title": "t"}},
            {"revision": 1, "type": "no_such_component_type"},
            False,
            id="no-op-revise-at-revision-1-is-not-judged",
        ),
    ],
)
async def test_a_stored_card_the_frame_cannot_be_built_from_is_refused_naming_the_card(
    args: dict[str, Any], fault: dict[str, Any], refused: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A create must satisfy `component.created`, a revise `component.revised`.
    The refusal is `do_not_retry`, names the component and is logged once at
    ERROR without the stored values."""
    store, envelope, facts = _assembled_summary(drawn=1, resolved=1, series_cut=0)
    executor = McpExecutor(settings=Settings(), provenance=store)
    component = await _assembled_component(
        executor,
        reply={"component_id": "cmp_1", "revision": 1, "fact_summary": facts},
        envelope=envelope,
    )
    assert component is not None
    component = {**component, **fault}

    with caplog.at_level(logging.ERROR, logger="harness.studio.clients.summaries"):
        outcome = withheld_card(component, args)

    if not refused:
        assert outcome is None
        assert not caplog.records
        return
    assert outcome is not None
    refusal = outcome["refusal"]
    assert outcome["outcome"] == "refusal"
    assert (refusal["code"], refusal["retry_mode"]) == ("stored_card_unreadable", "do_not_retry")
    assert refusal["component_id"] == "cmp_1"
    (record,) = caplog.records
    assert "cmp_1" in record.getMessage()
    assert "no_such_component_type" not in record.getMessage()


async def test_each_series_states_the_periods_of_its_first_and_last_values() -> None:
    store, envelope, facts = _assembled_summary(drawn=4, resolved=4, series_cut=0)
    facts["series"][0] |= {"point_count": 3, "first_value": "173.6", "last_value": "60.1"}
    envelope["component"]["series"] = [
        {
            # Missing points at both ends: the first and last values fall inside
            # the window, and only their two periods leave the points.
            "id": "s0",
            "points": [
                {"period": "1960", "status": "missing"},
                {"period": "1964", "value": 173.6},
                {"period": "1990", "value": 125.0},
                {"period": "2023", "value": 60.1},
                {"period": "2024", "status": "missing"},
            ],
        },
        # The first observed point carries no period: its period is withheld,
        # never borrowed from the next point.
        {"id": "s1", "points": [{"value": 10.0}, {"period": "2020", "value": 20.0}]},
        # A repeated id cannot say which series a period belongs to.
        {"id": "s2", "points": [{"period": "2001", "value": 1.0}]},
        {"id": "s2", "points": [{"period": "2002", "value": 2.0}]},
        # No point carries a period.
        {"id": "s3", "points": [{"category": "Health", "value": 4.0}]},
    ]
    executor = McpExecutor(settings=Settings(), provenance=store)

    component = await _assembled_component(
        executor,
        reply={"component_id": "cmp_1", "revision": 1, "fact_summary": facts},
        envelope=envelope,
    )

    assert component is not None
    gapped, partly_dated, repeated, undated = component["fact_summary"]["series"]
    assert {key: gapped[key] for key in ("first", "first_period", "last", "last_period")} == {
        "first": 173.6,
        "first_period": "1964",
        "last": 60.1,
        "last_period": "2023",
    }
    assert "first_period" not in partly_dated and partly_dated["last_period"] == "2020"
    for series in (repeated, undated):
        assert "first_period" not in series and "last_period" not in series
    FactSummary.model_validate(component["fact_summary"])


# --- progress: a get_data call's progress reaches the caller ----------------


def _reporting_data_mcp() -> FastMCP:
    """A data-mcp stand-in whose `get_data` reports twice before it answers, to the
    in-process call's sink, as data-mcp's `get_data` does
    (`common.service.supplied_call.supplied_progress`)."""
    server = FastMCP(name="data-mcp")

    @server.tool(name="get_data")
    async def get_data(spec_id: str) -> ToolResult:
        report = supplied_progress()
        assert report is not None
        await report(0, None, "submitted")
        await report(4.0, None, "running")
        return ToolResult(
            content="fetched",
            structured_content={"definition": {"spec_id": spec_id}, "content_version": "v1"},
        )

    return server


async def test_the_executor_hands_a_get_data_steps_progress_to_on_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The direct-fetch path: `McpExecutor` passes `on_progress` to the
    `get_data` call."""
    _serve(monkeypatch, _reporting_data_mcp())
    executor = McpExecutor(settings=Settings())
    reports: list[ProgressReport] = []
    outcome = await executor(
        tool="get_data", args={"spec_id": "spec_" + "1" * 32}, on_progress=reports.append
    )

    assert outcome["outcome"] == "ok"
    assert reports == [
        ProgressReport(progress=0, total=None, message="submitted"),
        ProgressReport(progress=4.0, total=None, message="running"),
    ]


@pytest.mark.parametrize(
    ("status", "problem", "outcome"),
    [
        (
            503,
            {"code": "service_unavailable", "constraint_id": "mint_background_declined"},
            "declined",
        ),
        (503, {"code": "service_unavailable"}, "service_unavailable"),
    ],
    ids=["declined", "unavailable"],
)
async def test_a_background_get_data_marks_its_mint_post_and_is_sent_once(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    problem: dict[str, Any],
    outcome: str,
) -> None:
    """Through the real data-mcp to a fake apis: the background call's mint POST
    carries the admission header and is not retried, apis' decline reads as
    `declined`, and a run's own `get_data` call sends no header."""
    posts: list[str | None] = []

    def apis(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/datasets", request.url.path
        posts.append(request.headers.get("X-DFO-Mint-Admission"))
        body = {"title": "refused", "detail": "busy", "retryable": True, **problem}
        return httpx2.Response(status, json=body, headers={"Retry-After": "1"})

    _serve(monkeypatch, data_mcp)
    client_holder.set_client(
        UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(apis))
    )
    executor = McpExecutor(settings=Settings(), sleep=_no_sleep)
    try:
        background = await executor.get_data_in_background({"spec_id": "spec_" + "1" * 32})
        assert posts == ["background"]
        await executor(tool="get_data", args={"spec_id": "spec_" + "1" * 32})
    finally:
        client_holder.set_client(None)

    assert background == outcome
    assert set(posts[1:]) == {None}


async def _no_sleep(_seconds: float) -> None:
    return None


# --- the period note a get_data result carries ------------------------------

_YEAR_COUNTS_MANIFEST = (
    Path(__file__).parents[2] / "fixtures" / "studio" / "mint_manifest_recent_years.json"
)


@pytest.mark.parametrize("stated", [True, False], ids=["year_counts", "no_year_counts"])
async def test_get_data_carries_the_period_note_of_a_mint_that_states_its_year_counts(
    monkeypatch: pytest.MonkeyPatch, stated: bool
) -> None:
    """The mint's `coverage.recent_years` and the noun of its counted
    dimension pass data-mcp's manifest model, and the executor's result
    states the note built from them. A mint without the year counts gives a
    result with no `period_note` key."""
    minted = json.loads(_YEAR_COUNTS_MANIFEST.read_text())
    minted["coverage"]["dimensions"][0]["noun"] = {"singular": "provider", "plural": "providers"}
    if not stated:
        del minted["coverage"]["recent_years"]
    server = FastMCP(name="data-mcp")

    @server.tool(name="get_data")
    async def get_data(spec_id: str) -> ToolResult:
        return ToolResult(
            content="fetched",
            structured_content=Manifest.model_validate(minted).model_dump(mode="json"),
        )

    _serve(monkeypatch, server)
    executor = McpExecutor(settings=Settings())
    outcome = await executor(tool="get_data", args={"spec_id": minted["definition"]["spec_id"]})

    assert outcome["outcome"] == "ok"
    assert outcome["summary"].startswith("8 observations, 2024")
    if stated:
        assert outcome["period_note"] == period_note(minted["coverage"])
        assert all(
            stated in outcome["period_note"]
            for stated in ("2024", "8 providers", "2025", "2 providers")
        )
    else:
        assert "period_note" not in outcome


# --- the Activity feed's one-line get_data summary --------------------------

_MINT_MANIFEST = (
    Path(__file__).parents[2] / "fixtures" / "studio" / "mint_statvar_set_guatemala.json"
)


def _wire_manifest() -> dict[str, Any]:
    """The `get_data` structuredContent for the recorded mint response."""
    return Manifest.model_validate(json.loads(_MINT_MANIFEST.read_text())).model_dump(mode="json")


def test_manifest_summary_reads_the_wire_manifests_coverage_and_citation() -> None:
    assert (
        manifest_summary(_wire_manifest())
        == "15 observations, 2010\u20132024 \u00b7 WorldDevelopmentIndicators"
    )


def test_manifest_summary_names_the_series_count_when_there_are_several() -> None:
    manifest = _wire_manifest() | {"series_count": 3}

    assert (
        manifest_summary(manifest)
        == "15 observations, 2010\u20132024 \u00b7 WorldDevelopmentIndicators \u00b7 3 series"
    )


def test_manifest_summary_without_a_window_keeps_the_count_and_citation() -> None:
    manifest = _wire_manifest()
    manifest["coverage"] = {**manifest["coverage"], "window": None}

    assert manifest_summary(manifest) == "15 observations \u00b7 WorldDevelopmentIndicators"


def test_manifest_summary_collapses_a_single_year_window() -> None:
    manifest = _wire_manifest()
    manifest["coverage"] = {
        **manifest["coverage"],
        "window": {"kind": "range", "start_year": 2015, "end_year": 2015},
    }

    assert manifest_summary(manifest).startswith("15 observations, 2015 \u00b7")


def test_manifest_summary_without_a_citation_keeps_the_count_and_window() -> None:
    manifest = _wire_manifest()
    del manifest["citation"]

    assert manifest_summary(manifest) == "15 observations, 2010\u20132024"


def test_manifest_summary_is_none_when_the_manifest_carries_nothing_to_say() -> None:
    assert manifest_summary({}) is None


# --- a `search` success carries its envelope in `_meta`. --------------------------
# `structuredContent` is the small answer a host may show a model, and the
# resolver never reads it.

_SEARCH_FIXTURES = (
    "resolve_population_guatemala",
    "resolve_gdp_per_capita_guatemala",
    "resolve_health_spending_broad",
)
_DATA_MCP_FIXTURES = Path(__file__).parents[4] / "data-mcp" / "tests" / "fixtures"


def _search_success(envelope: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        is_error=False,
        structured_content=render_answer(envelope),
        content=[],
        meta={SEARCH_ENVELOPE_META_KEY: envelope},
    )


@pytest.mark.parametrize("fixture", _SEARCH_FIXTURES)
async def test_the_resolver_reads_a_search_envelope_from_meta_whole(
    fixture: str,
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """The digest and the whole `spec` block the planner receives are the ones
    the envelope alone determines, whatever `structuredContent` holds."""
    envelope = json.loads((_DATA_MCP_FIXTURES / "definitions" / f"{fixture}.json").read_text())
    scripted_presentation_client([_search_success(envelope)])
    resolver = McpResolver(settings=Settings())

    digest = await resolver(parts=[{"variable": "x"}])

    expected = graph_envelope(envelope)
    expected["spec_block"] = envelope["parts"][0]["spec"]
    for part, summary in zip(envelope["parts"], expected["part_digests"], strict=True):
        summary["spec_block"] = part.get("spec") if summary["status"] == "definite" else None
        summary["candidate_blocks"] = {
            spec["spec_id"]: spec for spec in (part.get("candidates") or {}).get("specs") or []
        }
    assert digest == expected
    assert all("spec_block" in summary for summary in digest["part_digests"])


async def test_the_resolver_puts_each_parts_block_and_skills_on_the_digest(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """A three-part envelope: the definite part's own block rides on its
    digest, a candidates part and a `no_data` part carry none, each carries
    the blocks of the series it offers (a `no_data` part's nearest real
    series, which `fetch` and a pin read), and the envelope's `skills` map
    reaches the digest as `graph_envelope`'s
    `{"id", "description"}` list."""
    first = json.loads(
        (_DATA_MCP_FIXTURES / "definitions" / f"{_SEARCH_FIXTURES[0]}.json").read_text()
    )
    definite = first["parts"][0]
    candidates = {
        "variable_text": "GDP",
        "status": "candidates",
        # A skill reaches the digest only where a spec the result shows names it.
        "candidates": {
            "specs": [{"spec_id": "spec_" + "c" * 32, "resolved": {"skills": ["oda-measures"]}}]
        },
    }
    nearest = {"spec_id": "spec_" + "d" * 32, "resolved": {}}
    no_data = {
        "variable_text": "net flows",
        "status": "no_data",
        "no_data": {"reason": "no_observations", "nearest_real": [nearest]},
    }
    envelope = {
        **first,
        "kind": "resolution",
        "parts": [definite, candidates, no_data],
        "skills": {"oda-measures": {"name": "ODA measures", "description": "What counts."}},
    }
    scripted_presentation_client([_search_success(envelope)])
    resolver = McpResolver(settings=Settings())

    digest = await resolver(
        parts=[{"variable": "x"}, {"variable": "GDP"}, {"variable": "net flows"}]
    )

    assert [part["status"] for part in digest["part_digests"]] == [
        "definite",
        "candidates",
        "no_data",
    ]
    assert digest["part_digests"][0]["spec_block"] == definite["spec"]
    assert digest["part_digests"][1]["spec_block"] is None
    assert digest["part_digests"][1]["candidate_blocks"] == {
        "spec_" + "c" * 32: candidates["candidates"]["specs"][0]
    }
    assert digest["part_digests"][2]["spec_block"] is None
    assert digest["part_digests"][2]["candidate_blocks"] == {nearest["spec_id"]: nearest}
    assert digest["skills"] == [{"id": "oda-measures", "description": "What counts."}]
    assert digest["spec_block"] == definite["spec"]


async def test_the_resolver_refuses_a_search_success_that_carries_no_envelope(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    only_the_answer = SimpleNamespace(
        is_error=False,
        structured_content={"status": "definite", "parts": []},
        content=[],
        meta=None,
    )
    scripted_presentation_client([only_the_answer])
    resolver = McpResolver(settings=Settings())

    with pytest.raises(ResolverError, match="no envelope"):
        await resolver(parts=[{"variable": "x"}])


# --- a `retry_after_delay` refusal is retried on the executor's own policy ---


class _Sleeps:
    """Records the waits the executor asks for instead of waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def _data_refusal(retry_mode: str, *, retry_after_s: float | None = 2.0) -> SimpleNamespace:
    """A data-mcp refusal as the MCP client returns it: an error result
    whose structured content is the refusal body."""
    body: dict[str, Any] = {
        "code": "service_unavailable",
        "retry_mode": retry_mode,
        "message": "the frame row budget is full",
    }
    if retry_after_s is not None:
        body["retry_after_s"] = retry_after_s
    return SimpleNamespace(is_error=True, structured_content=body, content=[], meta=None)


def _presentation_refusal(
    retry: str, *, code: str = "service_unavailable", fix: dict[str, Any] | None = None
) -> SimpleNamespace:
    """A presentation-mcp refusal as its server answers it."""
    return _presentation_result(
        Refusal(
            error=code,
            retry=RetryMode(retry),
            detail="the frame row budget is full",
            fix=fix,
            retry_after_s=2.0,
        )
    )


async def test_the_executor_retries_a_get_data_refusal_that_asks_for_a_delay(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    # A frame minted with extra columns is held under a content_version of its own,
    # which `get_data` states as `frame_ref` beside the manifest. The result names the
    # manifest's own pair, which apis serves to describe_frame and charts.
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_typed"}
    manifest = {
        "definition": {"spec_id": "spec_" + "1" * 32},
        "content_version": "cv_1",
        "frame_ref": frame_ref,
    }
    client = scripted_presentation_client(
        [_data_refusal("retry_after_delay"), _tool_result(manifest)]
    )
    sleeps = _Sleeps()
    heard: list[ProgressReport] = []
    executor = McpExecutor(settings=Settings(), sleep=sleeps, jitter=random.Random(7).uniform)

    result = await executor(
        tool="get_data", args={"spec_id": "spec_" + "1" * 32}, on_progress=heard.append
    )

    assert result["outcome"] == "ok"
    assert result["frame_refs"] == [{"spec_id": "spec_" + "1" * 32, "content_version": "cv_1"}]
    assert client.calls == ["get_data", "get_data"]
    (delay,) = sleeps.delays
    # At least the named 2s, and at most twice it.
    assert 2.0 <= delay <= 4.0
    assert [report.message for report in heard] == [
        f"Retrying in {delay:.3g}s (attempt 2 of {MAX_ATTEMPTS_PER_STEP})"
    ]


async def test_the_executor_retries_a_write_refused_by_the_row_budget(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    envelope = resolved_revision("line_chart", component_id="cmp_1", frame_ref=frame_ref)
    client = scripted_presentation_client(
        [
            _presentation_refusal("retry_after_delay", fix={"rows_requested": 250_000}),
            _write_result(envelope),
        ]
    )
    store = ProvenanceStore()
    store.put(conversation=current_conversation_id.get(), manifest={}, **frame_ref)
    sleeps = _Sleeps()
    executor = McpExecutor(
        settings=Settings(), provenance=store, sleep=sleeps, jitter=random.Random(7).uniform
    )

    result = await executor(tool="write_component", args={"intent": {"type": "line_chart"}})

    assert result["outcome"] == "ok"
    assert result["component"]["type"] == "line_chart"
    assert client.calls == ["write_component", "write_component"]
    assert len(sleeps.delays) == 1


async def test_the_executor_does_not_retry_a_write_the_platform_may_have_committed(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    client = scripted_presentation_client(
        [_presentation_refusal("retry_after_delay", code="transient_unavailable"), _tool_result({})]
    )
    sleeps = _Sleeps()
    executor = McpExecutor(settings=Settings(), sleep=sleeps, jitter=random.Random(7).uniform)

    result = await executor(tool="write_component", args={"intent": {}})

    assert result["outcome"] == "refusal"
    assert result["refusal"]["code"] == "transient_unavailable"
    assert client.calls == ["write_component"]
    assert sleeps.delays == []


async def test_the_executor_returns_the_refusal_once_every_attempt_is_spent(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    client = scripted_presentation_client(
        [_data_refusal("retry_after_delay")] * MAX_ATTEMPTS_PER_STEP
    )
    sleeps = _Sleeps()
    executor = McpExecutor(settings=Settings(), sleep=sleeps, jitter=random.Random(7).uniform)

    result = await executor(tool="get_data", args={"spec_id": "spec_" + "1" * 32})

    assert result["outcome"] == "refusal"
    assert result["refusal"]["code"] == "service_unavailable"
    assert result["refusal"]["retry_mode"] == "retry_after_delay"
    assert client.calls == ["get_data"] * MAX_ATTEMPTS_PER_STEP
    assert len(sleeps.delays) == MAX_ATTEMPTS_PER_STEP - 1


@pytest.mark.parametrize("retry_mode", ["correct_and_retry", "do_not_retry", "refresh_then_retry"])
@pytest.mark.parametrize("tool", ["get_data", "write_component"])
async def test_the_executor_retries_no_other_retry_mode(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
    tool: str,
    retry_mode: str,
) -> None:
    refused = _data_refusal(retry_mode) if tool == "get_data" else _presentation_refusal(retry_mode)
    client = scripted_presentation_client([refused, _tool_result({})])
    sleeps = _Sleeps()
    executor = McpExecutor(settings=Settings(), sleep=sleeps, jitter=random.Random(7).uniform)

    result = await executor(tool=tool, args={"spec_id": "spec_" + "1" * 32, "intent": {}})

    assert result["outcome"] == "refusal"
    assert result["refusal"]["retry_mode"] == retry_mode
    assert client.calls == [tool]
    assert sleeps.delays == []


class _SlowRefusalClient(_ScriptedMcpClient):
    """`_ScriptedMcpClient`, whose every call moves `clock` on by `seconds`
    before it answers."""

    def __init__(self, script: list[Any], *, clock: FakeClock, seconds: float) -> None:
        super().__init__(script)
        self._clock = clock
        self._seconds = seconds

    async def call_tool(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        meta: dict[str, str],
        progress_handler: Any,
        raise_on_error: bool,
    ) -> Any:
        self._clock.now += self._seconds
        return await super().call_tool(
            tool,
            arguments,
            meta=meta,
            progress_handler=progress_handler,
            raise_on_error=raise_on_error,
        )


@pytest.mark.parametrize(
    ("call_seconds", "calls"),
    [
        # A row-budget refusal answers at once: 0.2 s spent, and a 2-4 s wait
        # fits the 180 s deadline many times over.
        pytest.param(0.2, 2, id="a-fast-refusal-is-retried"),
        # An unanswered mint answers near the deadline: 179 s spent, and no
        # wait of at least 2 s fits in the second left.
        pytest.param(179.0, 1, id="a-refusal-near-the-deadline-is-not"),
    ],
)
async def test_the_executor_retries_only_within_the_tools_own_call_deadline(
    monkeypatch: pytest.MonkeyPatch, call_seconds: float, calls: int
) -> None:
    clock = FakeClock()
    manifest = {"definition": {"spec_id": "spec_" + "1" * 32}, "content_version": "cv_1"}
    client = _SlowRefusalClient(
        [_data_refusal("retry_after_delay"), _tool_result(manifest)],
        clock=clock,
        seconds=call_seconds,
    )
    _answer_with(monkeypatch, client)
    sleeps = _Sleeps()
    executor = McpExecutor(
        settings=Settings(), sleep=sleeps, jitter=random.Random(7).uniform, clock=clock
    )
    assert studio_deadlines(settings=Settings()).call_timeout_s("get_data") == 180.0

    result = await executor(tool="get_data", args={"spec_id": "spec_" + "1" * 32})

    assert client.calls == ["get_data"] * calls
    assert len(sleeps.delays) == calls - 1
    assert result["outcome"] == ("ok" if calls == 2 else "refusal")


class _HangingRetryClient(_ScriptedMcpClient):
    """Answers its first call from the script and hangs on every later one."""

    async def call_tool(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        meta: dict[str, str],
        progress_handler: Any,
        raise_on_error: bool,
    ) -> Any:
        if self.calls:
            self.calls.append(tool)
            await asyncio.Event().wait()
        return await super().call_tool(
            tool,
            arguments,
            meta=meta,
            progress_handler=progress_handler,
            raise_on_error=raise_on_error,
        )


async def test_a_retry_still_running_at_the_call_deadline_is_cut_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cut-off attempt leaves a `timeout` `dfo.tool_result` beside the
    first attempt's refusal, so every `get_data` attempt is recorded."""
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    clock = FakeClock()
    client = _HangingRetryClient([_data_refusal("retry_after_delay")])
    _answer_with(monkeypatch, client)

    async def wait(seconds: float) -> None:
        # The wait leaves 0.05 s of the 180 s deadline.
        clock.now = 180.0 - 0.05

    executor = McpExecutor(
        settings=Settings(), sleep=wait, jitter=random.Random(7).uniform, clock=clock
    )

    result = await asyncio.wait_for(
        executor(tool="get_data", args={"spec_id": "spec_" + "1" * 32}), timeout=5
    )

    assert client.calls == ["get_data", "get_data"]
    assert result["outcome"] == "refusal"
    assert result["refusal"]["code"] == "service_unavailable"
    assert [metadata["outcome"] for _, metadata in events] == ["refusal", "timeout"]
    assert events[-1] == ("dfo.tool_result", {"tool": "get_data", "outcome": "timeout"})


async def test_a_retry_cut_off_after_its_result_is_recorded_adds_no_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retry's `ok` is recorded when its result arrives. A deadline that
    expires while the manifest is still being read discards the outcome but
    leaves that one observation, so the call adds no `timeout` and the turn
    hears no fetched spec from it."""
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )

    async def hang(_content: Any) -> Any:
        await asyncio.Event().wait()

    monkeypatch.setattr(mcp_client_module, "manifest_with_stat_vars", hang)
    clock = FakeClock()
    spec_id = "spec_" + "1" * 32
    ok = SimpleNamespace(
        is_error=False, structured_content={"spec_id": spec_id}, content=[], meta=None
    )
    client = _ScriptedMcpClient([_data_refusal("retry_after_delay"), ok])
    _answer_with(monkeypatch, client)

    async def wait(seconds: float) -> None:
        clock.now = 180.0 - 0.05

    executor = McpExecutor(
        settings=Settings(), sleep=wait, jitter=random.Random(7).uniform, clock=clock
    )
    uses: list[tuple[str, str]] = []
    token = current_spec_uses.set(lambda use, spec: uses.append((use, spec)))
    try:
        result = await asyncio.wait_for(
            executor(tool="get_data", args={"spec_id": spec_id}), timeout=5
        )
    finally:
        current_spec_uses.reset(token)

    assert result["outcome"] == "refusal"
    assert [metadata["outcome"] for _, metadata in events] == ["refusal", "ok"]
    assert uses == []


async def test_a_write_retry_cut_off_at_the_call_deadline_raises_the_timeout_not_the_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cut-off retry was sent, so the platform may have stored the write: the
    call ends as a first attempt's timeout does, never with the earlier busy refusal."""
    clock = FakeClock()
    client = _HangingRetryClient(
        [_presentation_refusal("retry_after_delay", fix={"rows_requested": 250_000})]
    )
    _answer_with(monkeypatch, client)
    deadline_s = studio_deadlines(settings=Settings()).call_timeout_s("write_component")

    async def wait(seconds: float) -> None:
        clock.now = deadline_s - 0.05

    executor = McpExecutor(
        settings=Settings(), sleep=wait, jitter=random.Random(7).uniform, clock=clock
    )

    with pytest.raises(_McpTimeoutError) as excinfo:
        await asyncio.wait_for(
            executor(tool="write_component", args={"intent": {"type": "line_chart"}}),
            timeout=5,
        )

    assert client.calls == ["write_component", "write_component"]
    assert excinfo.value.timeout_tool == "write_component"
    assert excinfo.value.error.code == REQUEST_TIMEOUT


async def test_a_retrieval_with_no_observations_reports_its_row_count_and_warnings(
    scripted_presentation_client: Callable[[list[Any]], _ScriptedMcpClient],
) -> None:
    """apis serves a mint whose places or window hold nothing as 200 with zero rows
    and an `empty_result` warning; the outcome carries both, so a caller can tell it
    from data."""
    frame_ref = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32}
    warning = {
        "code": "empty_result",
        "severity": "warn",
        "message": "The materialised frame holds zero observations.",
    }
    result = {
        "definition": {"spec_id": frame_ref["spec_id"]},
        "content_version": frame_ref["content_version"],
        "coverage": {"rows": 0, "dimensions": []},
        "warnings": [warning],
        "trace": {},
        "frame_ref": frame_ref,
    }
    scripted_presentation_client([_tool_result(result)])

    outcome = await McpExecutor(settings=Settings(), provenance=ProvenanceStore())(
        tool="get_data", args={"spec_id": frame_ref["spec_id"]}
    )

    assert outcome["outcome"] == "ok"
    assert outcome["rows"] == 0
    assert outcome["warnings"] == [warning]


# --- each call's deadline, timeout and child readings ---------------------


@pytest.mark.parametrize(
    ("tool", "args", "deadline_s"),
    [
        ("search", None, 60.0),
        ("get_data", {"spec_id": "spec_" + "1" * 32}, 180.0),
        ("describe_frame", {"frame_ref": {"spec_id": "s", "content_version": "c"}}, 42.0),
    ],
    ids=["search", "get_data", "presentation"],
)
async def test_a_call_runs_under_its_tools_own_deadline(
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    args: dict[str, Any] | None,
    deadline_s: float,
) -> None:
    """Each call is bounded by its tool's pinned deadline, else the configured
    default (`harness.agents.host.surface.studio_deadlines`)."""
    deadlines: list[float] = []
    real_call_child = resolver_.call_child

    async def spied(*args: Any, timeout_s: float, **kwargs: Any) -> Any:
        deadlines.append(timeout_s)
        return await real_call_child(*args, timeout_s=timeout_s, **kwargs)

    monkeypatch.setattr(resolver_, "call_child", spied)
    refused = SimpleNamespace(
        is_error=True, structured_content={"code": "stop"}, content=[], meta=None
    )
    _answer_with(monkeypatch, _ScriptedMcpClient([refused]))
    settings = Settings(mcp_call_timeout_s=42.0)

    if args is None:
        with pytest.raises(ResolverError):
            await McpResolver(settings=settings)(parts=[{"variable": "x"}])
    else:
        await McpExecutor(settings=settings)(tool=tool, args=args)

    assert deadlines == [deadline_s]


async def test_a_call_past_its_deadline_raises_the_timeout_and_cancels_the_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deadline ends the call with an `_McpTimeoutError` naming the tool and
    the call, which `harness.studio.translate.fatal` reads, and the child's tool is
    cancelled."""
    ended: list[str] = []
    presentation = FastMCP(name="presentation-mcp")

    @presentation.tool(name="describe_frame")
    async def describe_frame(frame_ref: dict[str, Any]) -> ToolResult:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            ended.append("cancelled")
            raise
        return ToolResult(content="never")

    _serve(monkeypatch, presentation)
    frame_ref = {"spec_id": "s", "content_version": "c"}

    with pytest.raises(_McpTimeoutError) as raised:
        await McpExecutor(settings=Settings(mcp_call_timeout_s=0.05))(
            tool="describe_frame", args={"frame_ref": frame_ref}
        )

    assert raised.value.error.code == REQUEST_TIMEOUT
    assert raised.value.timeout_tool == "describe_frame"
    assert (
        raised.value.timeout_key
        == _McpTimeoutError(
            raised.value.error, tool="describe_frame", arguments={"frame_ref": frame_ref}
        ).timeout_key
    )
    await until(lambda: bool(ended), timeout=1.0)
    assert ended == ["cancelled"]


_PARITY_TOKEN = "parity-token"
_PARITY_TURN = "tr_" + "4" * 16
_PARITY_CONVERSATION = "user-1/conv-mcp-client-parity"
_PARITY_SPEC = "spec_" + "4" * 32
_PARITY_FRAME = {"spec_id": _PARITY_SPEC, "content_version": "cv_1"}
_PARITY_WRITE_TOKEN = "wt_" + "4" * 32


class _ChildSees(Middleware):
    """Outermost on a child: records what each call carries as the child's own
    readers read it, then answers as the test scripts it without running the tool.
    A foreground `get_data` reports progress through the relay the real tool uses."""

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        name = context.message.name
        ctx = get_context()
        seen = {
            "tool": name,
            "arguments": dict(context.message.arguments or {}),
            "caller": (current_caller(), current_turn(), current_mcp_client()),
            "from_harness": from_harness(),
            "session": _harness_call_attributes(),
            "search_context": search_tool._request_context(),
            "admission": mint_admission.requested_admission(),
            "writer": tools._transport_caller(),
            "views": tools._view_support(ctx),
        }
        self.seen.append(seen)
        if name == "get_data" and seen["admission"] is None:
            update = PollUpdate(operation_id="op", status="running", elapsed_s=4.0, poll_attempts=1)
            await get_data_tool._report_progress(ctx)(update)
        return _parity_answer(name, seen)


def _parity_answer(tool: str, seen: Mapping[str, Any]) -> ToolResult:
    """What the scripted child answers `tool` with."""
    if tool == "search":
        envelope = json.loads(
            (_DATA_MCP_FIXTURES / "definitions" / "resolve_population_guatemala.json").read_text()
        )
        return ToolResult(
            structured_content=render_answer(envelope), meta={SEARCH_ENVELOPE_META_KEY: envelope}
        )
    if tool == "get_data":
        if seen["admission"] is not None:
            outcome = {"spec_id": _PARITY_SPEC, mint_admission.BACKGROUND_OUTCOME_KEY: "posted"}
            return ToolResult(content="posted", structured_content=outcome)
        manifest = {"definition": {"spec_id": _PARITY_SPEC}, "content_version": "cv_1"}
        return ToolResult(content="fetched", structured_content=manifest)
    revise = "component_id" in seen["arguments"]
    revision = 2 if revise else 1
    body: dict[str, Any] = {"component_id": "cmp_1", "revision": revision, "fact_summary": {}}
    if not revise:
        body[WRITE_TOKEN_KEY] = _PARITY_WRITE_TOKEN
    payload = resolved_revision(
        "line_chart", component_id="cmp_1", revision=revision, frame_ref=_PARITY_FRAME
    )
    return ToolResult(
        content=[], meta={RESOLVED_PAYLOAD_META_KEY: payload, COMPONENT_REPLY_META_KEY: body}
    )


@contextmanager
def _turn_session() -> Iterator[None]:
    """Run the block as a turn whose Langfuse session, user and tags ride each MCP
    call's `_meta` (`common.telemetry.tracing.turn_call_meta`), as a turn segment on the
    Langfuse backend holds them."""
    meta = {
        SESSION_META_KEY: "sess-1",
        USER_META_KEY: "user-1",
        TAGS_META_KEY: ["studio"],
    }
    token = otel_context.attach(otel_context.set_value(telemetry._turn_call_meta_key(), meta))
    try:
        yield
    finally:
        otel_context.detach(token)


def _without_clock(outcome: dict[str, Any]) -> dict[str, Any]:
    """`outcome` without the time its card's provenance was generated at."""
    component = outcome.get("component")
    if not isinstance(component, dict):
        return outcome
    provenance = dict(component["provenance"])
    provenance.pop("generated_at")
    return {**outcome, "component": {**component, "provenance": provenance}}


def _real_child(name: str) -> FastMCP:
    """The real child server `name`, which the composed app's lifespan starts."""
    return data_mcp if name == "data-mcp" else presentation_mcp_server.mcp


async def test_one_turn_sends_each_child_what_its_readers_read(
    monkeypatch: pytest.MonkeyPatch, running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    """One scripted turn, a search with conversation context, a fetch, an early mint,
    and a card's create and revise, runs on the composed app's real children. Each
    child reads the caller, turn, harness mark, Langfuse session, search context,
    mint admission, writer and view support the call carries, and the caller gets
    the results and progress."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=_PARITY_TOKEN))
    monkeypatch.setattr(resolver_, "_child_server", _real_child)
    settings = Settings(mcp_api_token=_PARITY_TOKEN)
    context = SearchContext(
        user_message="aid to Africa\n(then: now Kenya)",
        carried_entries=[
            {
                "axis": "region",
                "option_id": "region:members_only",
                "provenance": "carried",
                "origin": {"kind": "choice", "choice_id": "spec_0123:region"},
            }
        ],
    )
    recorder = _ChildSees()
    heard: list[ProgressReport] = []

    async with running_lifespan(app):
        current_conversation_id.set(_PARITY_CONVERSATION)
        current_turn_id.set(_PARITY_TURN)
        servers = (data_mcp, presentation_mcp_server.mcp)
        for server in servers:
            server.middleware.insert(0, recorder)
        resolver = McpResolver(settings=settings)
        executor = McpExecutor(settings=settings)
        try:
            with _turn_session():
                await resolver(parts=[{"variable": "population"}], context=context)
                fetched = await executor(
                    tool="get_data", args={"spec_id": _PARITY_SPEC}, on_progress=heard.append
                )
                minted = await executor.get_data_in_background({"spec_id": _PARITY_SPEC})
                created = await executor(
                    tool="write_component",
                    args={"intent": {"type": "line_chart", "frame_ref": _PARITY_FRAME}},
                )
                revised = await executor(
                    tool="write_component",
                    args={
                        "component_id": "cmp_1",
                        "write_token": _PARITY_WRITE_TOKEN,
                        "intent": {"scale": "log"},
                    },
                )
        finally:
            for server in servers:
                server.middleware.remove(recorder)

    calls = recorder.seen
    assert [call["tool"] for call in calls] == [
        "search",
        "get_data",
        "get_data",
        "write_component",
        "write_component",
    ]
    search, fetch, mint, create, revise = calls
    assert {call["caller"] for call in calls} == {
        (conversation_caller(_PARITY_CONVERSATION), _PARITY_TURN, HARNESS_MCP_CLIENT)
    }
    assert all(call["from_harness"] for call in calls)
    assert search["session"] == {"session_id": "sess-1", "user_id": "user-1", "tags": ["studio"]}
    assert search["search_context"] == context.model_dump(mode="json", exclude_none=True)
    assert (fetch["admission"], mint["admission"]) == (None, "background")
    assert create["writer"] == Caller.FIRST_PARTY
    assert create["arguments"]["include_projection"] == "none"
    assert [report.message for report in heard] == ["Preparing the dataset (in progress, 4s)"]
    assert fetched["outcome"] == "ok"
    assert minted == "posted"
    assert created["outcome"] == "ok"
    assert created[WRITE_TOKEN_KEY] == _PARITY_WRITE_TOKEN
    assert revise["arguments"]["write_token"] == _PARITY_WRITE_TOKEN
    assert revised["outcome"] == "ok"


class _Raises(Middleware):
    """Raises `raised` on every call, as a fault in a child's own middleware would."""

    def __init__(self, raised: BaseException) -> None:
        self.raised = raised

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        raise self.raised


class _Hangs(Middleware):
    """Holds every call until it is cancelled, and notes the cancel. With
    `answers_the_cancel`, it then raises a `RuntimeError` in the cancel's place."""

    def __init__(self, *, answers_the_cancel: bool = False) -> None:
        self.cancelled = 0
        self.answers_the_cancel = answers_the_cancel

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            if self.answers_the_cancel:
                raise RuntimeError("the child's cleanup failed") from None
            raise
        return await call_next(context)


def _raising_tool() -> None:
    raise RuntimeError("the child's tool failed")


def _raising_describe_frame(frame_ref: dict[str, Any]) -> None:
    raise RuntimeError("the child's tool failed")


async def _classified(call: Callable[[], Awaitable[Any]]) -> tuple[Any, ...]:
    """How `call` ended, as its caller classifies it: the outcome it returned, or
    the class of what it raised, its MCP error code, its text and whether it is
    transient."""
    try:
        return ("returned", await call())
    except (Exception, asyncio.CancelledError) as exc:
        error = getattr(exc, "error", None)
        return (type(exc).__name__, getattr(error, "code", None), str(exc), transient(exc))


def _validation_error() -> ValidationError:
    try:
        TypeAdapter(int).validate_python("not a number")
    except ValidationError as exc:
        return exc
    raise AssertionError("validated")


def _unnamed_caller() -> CallerTurn:
    raise LookupError("no conversation turn is set")


# What each fault in the parity test raises in the child's middleware, by name.
_MIDDLEWARE_RAISES: dict[str, Callable[[], BaseException]] = {
    "middleware-raises": lambda: RuntimeError("the child's middleware failed"),
    "middleware-raises-timeout-error": lambda: TimeoutError("an upstream read timed out"),
    "middleware-raises-connection-error": lambda: ConnectionError("upstream refused"),
    "middleware-raises-request-timeout": lambda: MCPError(
        code=REQUEST_TIMEOUT, message="the child's own deadline"
    ),
    "middleware-raises-its-own-code": lambda: MCPError(code=-32021, message="the child's code"),
    "middleware-raises-validation-error": _validation_error,
    "middleware-raises-a-permanent-fault": lambda: ssl.SSLCertVerificationError(
        "certificate verify failed"
    ),
    "middleware-cancels-itself": asyncio.CancelledError,
}

_FAULTS = (
    "data-tool-raises",
    "presentation-tool-raises",
    "data-middleware-raises",
    "presentation-middleware-raises",
    "data-middleware-raises-timeout-error",
    "data-middleware-raises-connection-error",
    "data-middleware-raises-request-timeout",
    "data-middleware-raises-its-own-code",
    "data-middleware-raises-validation-error",
    "data-middleware-raises-a-permanent-fault",
    "data-middleware-cancels-itself",
    "data-caller-unnamed",
    "data-hangs-past-its-deadline",
    "presentation-hangs-past-its-deadline",
    "data-hangs-past-its-deadline-and-raises-on-the-cancel",
)


async def _classified_call(
    fault: str, base: Settings, monkeypatch: pytest.MonkeyPatch
) -> tuple[tuple[Any, ...], int]:
    """How a call to a real child with `fault` ends, and how many times the child
    saw the call cancelled."""
    child, kind = fault.split("-", 1)
    server = data_mcp if child == "data" else presentation_mcp_server.mcp
    # Short only where the call is held: a refused call's traceback is logged
    # before it answers, which can take longer.
    held = kind.startswith("hangs-past-its-deadline")
    deadline_s = 0.3 if held else 30.0
    hangs = _Hangs(answers_the_cancel=kind.endswith("raises-on-the-cancel"))
    with monkeypatch.context() as patch:
        patch.setattr(CallDeadlines, "call_timeout_s", lambda self, tool: deadline_s)
        events: list[str] = []
        patch.setattr(
            surface_module,
            "record_event",
            lambda name, *, level, metadata: events.append(metadata.get("outcome")),
        )
        added: Middleware | None = None
        if kind == "tool-raises" and child == "data":
            patch.setattr(search_tool, "get_client", _raising_tool)
        elif kind == "tool-raises":
            # Tests start presentation-mcp with no platform, so it mounts no tools.
            presentation_mcp_server.mcp.tool(name="describe_frame")(_raising_describe_frame)
        elif kind == "caller-unnamed":
            patch.setattr(resolver_, "current_caller_turn", _unnamed_caller)
        else:
            added = _MIDDLEWARE_RAISES[kind]() if kind in _MIDDLEWARE_RAISES else hangs
            if not isinstance(added, Middleware):
                added = _Raises(added)
            server.middleware.append(added)
        try:
            settings = base.model_copy(update={"mcp_call_timeout_s": deadline_s})
            resolver = McpResolver(settings=settings)
            executor = McpExecutor(settings=settings)
            if child == "data" and kind == "tool-raises":
                call = partial(resolver, parts=[{"variable": "aid"}])
            elif child == "data":
                call = partial(executor, tool="get_data", args={"spec_id": _PARITY_SPEC})
            else:
                call = partial(executor, tool="describe_frame", args={"frame_ref": _PARITY_FRAME})
            classified = (*await _classified(call), tuple(events))
            if held:
                await until(lambda: hangs.cancelled > 0, timeout=1.0)
        finally:
            if kind == "tool-raises" and child == "presentation":
                presentation_mcp_server.mcp.local_provider.remove_tool("describe_frame")
            if added is not None:
                server.middleware.remove(added)
    return classified, hangs.cancelled


async def test_a_failing_child_is_classified_by_how_it_failed(
    monkeypatch: pytest.MonkeyPatch, running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    """The real data-mcp and presentation-mcp children, in the composed app: a tool
    that raises answers as an error result, an
    exception that escapes a child's middleware raises the server's JSON-RPC
    internal error, which is no transient fault whatever was raised, an `MCPError`
    that escapes it keeps its code (`REQUEST_TIMEOUT` as `_McpTimeoutError`), a
    caller that cannot be named raises what naming it raised, and a call held past
    its deadline raises `_McpTimeoutError` and is cancelled in the child. One app serves every
    case, since each app's start and stop costs seconds; the 22 calls take about 5 s."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=_PARITY_TOKEN))
    monkeypatch.setattr(resolver_, "_child_server", _real_child)
    base = Settings(mcp_api_token=_PARITY_TOKEN)
    outcomes: dict[str, tuple[tuple[Any, ...], int]] = {}
    async with running_lifespan(app):
        current_conversation_id.set(_PARITY_CONVERSATION)
        current_turn_id.set(_PARITY_TURN)
        for fault in _FAULTS:
            outcomes[fault] = await _classified_call(fault, base, monkeypatch)

    # The class raised, its MCP error code, whether it is transient, and the
    # `dfo.tool_result` outcomes recorded (`get_data` records its failures).
    internal_error = ("MCPError", INTERNAL_ERROR, False)
    timed_out = ("_McpTimeoutError", REQUEST_TIMEOUT, True)
    failed = ("transport_failed",)
    expected = {
        "data-tool-raises": ("ResolverError", None, False, ()),
        "presentation-tool-raises": "returned",
        "data-middleware-raises": (*internal_error, failed),
        "presentation-middleware-raises": (*internal_error, ()),
        "data-middleware-raises-timeout-error": (*internal_error, failed),
        "data-middleware-raises-connection-error": (*internal_error, failed),
        "data-middleware-raises-a-permanent-fault": (*internal_error, failed),
        "data-middleware-raises-request-timeout": (*timed_out, ("timeout",)),
        "data-middleware-raises-its-own-code": ("MCPError", -32021, False, failed),
        "data-middleware-raises-validation-error": ("MCPError", INVALID_PARAMS, False, failed),
        # Its handler ends with no answer, which a server answers with an
        # HTTP error.
        "data-middleware-cancels-itself": (*internal_error, failed),
        "data-caller-unnamed": ("LookupError", None, False, failed),
        "data-hangs-past-its-deadline": (*timed_out, ("timeout",)),
        "presentation-hangs-past-its-deadline": (*timed_out, ()),
        # Past the deadline the call has timed out, whatever the child then
        # raises.
        "data-hangs-past-its-deadline-and-raises-on-the-cancel": (*timed_out, ("timeout",)),
    }
    for fault, (classified, cancelled) in outcomes.items():
        if expected[fault] == "returned":
            assert (classified[0], classified[1]["outcome"]) == ("returned", "refusal"), fault
        else:
            kind, code, _text, is_transient, recorded = classified
            assert (kind, code, is_transient, recorded) == expected[fault], fault
        assert cancelled == (1 if "past-its-deadline" in fault else 0), fault
