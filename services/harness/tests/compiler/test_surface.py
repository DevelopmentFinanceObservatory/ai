"""Tests for `compiler.surface`, including against the real tool surface.

The `test_the_real_surface_*` cases read data-mcp and analysis-mcp in process
through `compiler.parent_surface.ParentSurface`, the surface Studio runs on. They
fail when a tool the compiler builds calls for is renamed or changes its
required arguments. The other call tests run on `ParentSurface` over probe
servers.
"""

from __future__ import annotations

import asyncio
import copy
import errno
import logging
import pickle
import ssl
from collections.abc import Callable
from typing import Any

import compiler.surface as surface_module
import httpx2
import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.supplied_call import supplied_progress
from compiler.parent_surface import ParentSurface
from compiler.surface import (
    DuplicateToolNameError,
    FixtureSurface,
    ProgressReport,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
    UnhashableSchemaError,
    schema_hash,
    schema_hash_error,
    transient,
)
from data_mcp.server import mcp as data_mcp
from fastmcp import Client, FastMCP
from fastmcp.server.middleware import Middleware
from fastmcp.tools import ToolResult
from harness.public_mcp.ops import vouched_executor
from planner.workflow import ToolId

from ..unreachable_surface import refusing_data_mcp, unreachable_surface


def _real_surface() -> ParentSurface:
    return ParentSurface(servers=(data_mcp, analysis_mcp), executor=vouched_executor)


def _surface(*servers: FastMCP, **kwargs: Any) -> ParentSurface:
    """`ParentSurface` over `servers`, under the vouched profile Studio calls with."""
    return ParentSurface(servers=servers, executor=vouched_executor, **kwargs)


async def test_the_real_surface_covers_retrieval_and_the_analysis_verbs() -> None:
    names = sorted(schema.name for schema in await _real_surface().list_tools())

    assert names == [
        "aggregate",
        "compare",
        "describe",
        "export_data",
        "filter",
        "get_data",
        "get_skill",
        "growth",
        "join",
        "quotient_of",
        "rank",
        "resolve_anchor",
        "resolve_definition",
        "search",
        "share_of",
        "sources",
        "sum_of",
    ]


async def test_the_real_surface_names_each_tools_server() -> None:
    by_name = {schema.name: schema.server for schema in await _real_surface().list_tools()}

    assert by_name["get_data"] == "data-mcp"
    assert by_name["aggregate"] == "analysis-mcp"


async def test_the_real_surface_carries_usable_json_schemas() -> None:
    schemas = {schema.name: schema for schema in await _real_surface().list_tools()}

    aggregate = schemas["aggregate"].parameters

    # What the compiler relies on: the required arguments to hold out or
    # validate, and the closed-object rule that makes an invented argument fail.
    assert aggregate["required"] == ["frame_ref", "aggregation"]
    assert aggregate["additionalProperties"] is False
    assert "frame_ref" in aggregate["properties"]
    assert schemas["get_data"].parameters["required"] == ["spec_id"]


async def test_the_real_surface_declares_a_version_on_every_tool_and_output_schema_on_the_verbs() -> (
    None
):
    # Every tool states its own implementation version. Only the
    # analysis-mcp tools also declare a typed output schema -- data-mcp's
    # structured result is the full `Manifest`, which `server.py`'s own risk
    # note leaves undeclared: deriving and validating that on every call is
    # a risk left untaken.
    schemas = await _real_surface().list_tools()

    assert all(schema.version is not None for schema in schemas)
    analysis_verbs = {schema.name for schema in schemas if schema.server == "analysis-mcp"}
    assert analysis_verbs == {
        "aggregate",
        "compare",
        "filter",
        "growth",
        "join",
        "quotient_of",
        "rank",
        "resolve_anchor",
        "share_of",
        "sum_of",
    }
    for schema in schemas:
        if schema.server == "analysis-mcp":
            assert schema.output_schema is not None, schema.name
        else:
            assert schema.output_schema is None, schema.name


def test_a_schema_hash_sees_content_and_not_key_order() -> None:
    assert schema_hash({"a": 1, "b": [1, 2]}) == schema_hash({"b": [1, 2], "a": 1})
    assert schema_hash({"a": 1}) != schema_hash({"a": 2})


# Shaped like a schema pydantic derives for a tool: titles everywhere, a
# description from a docstring `Args:` line, a nullable member as `anyOf`,
# and a property whose own name is `description`.
_TOOL_SCHEMA: dict[str, object] = {
    "type": "object",
    "title": "rankArguments",
    "description": "Rank the frame.",
    "properties": {
        "frame_ref": {"type": "string", "title": "Frame Ref", "description": "The frame."},
        "order": {
            "enum": ["asc", "desc"],
            "type": "string",
            "title": "Order",
            "description": "Which end comes first.",
            "default": "desc",
        },
        "limit": {
            "anyOf": [
                {"type": "integer", "minimum": 1, "description": "How many."},
                {"type": "null"},
            ],
            "title": "Limit",
            "examples": [5],
        },
        "keys": {"type": "array", "items": {"type": "string", "title": "Key"}},
        "description": {"type": "string", "title": "Description"},
    },
    "required": ["frame_ref"],
    "additionalProperties": False,
    "$comment": "Derived from the op-spec.",
}


def _edit(change: Callable[[dict], object]) -> dict[str, object]:
    edited = copy.deepcopy(_TOOL_SCHEMA)
    change(edited)
    return edited


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.update(description="Rank the frame by value."),
        lambda s: s["properties"]["frame_ref"].update(description="The frame to rank."),
        lambda s: s["properties"]["order"].update(title="Sort order"),
        lambda s: s["properties"]["limit"]["anyOf"][0].update(description="At most this many."),
        lambda s: s["properties"]["limit"].update(examples=[10]),
        lambda s: s["properties"]["keys"]["items"].pop("title"),
        lambda s: s.pop("$comment"),
    ],
    ids=["tool", "property", "title", "union-member", "examples", "items", "comment"],
)
def test_a_wording_change_leaves_the_schema_hash_alone(change: Callable[[dict], object]) -> None:
    assert schema_hash(_edit(change)) == schema_hash(_TOOL_SCHEMA)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s["properties"].update(frame=s["properties"].pop("frame_ref")),
        lambda s: s["properties"]["description"].update(type="integer"),
        lambda s: s["properties"]["frame_ref"].update(type="object"),
        lambda s: s.update(required=["frame_ref", "order"]),
        lambda s: s["properties"]["order"].update(enum=["asc", "desc", "none"]),
        lambda s: s["properties"]["order"].update(default="asc"),
        lambda s: s["properties"]["limit"]["anyOf"][0].update(minimum=0),
        lambda s: s["properties"]["keys"]["items"].update(type="integer"),
        lambda s: s.update(additionalProperties=True),
    ],
    ids=[
        "rename",
        "a-property-named-description",
        "type",
        "required",
        "enum",
        "default",
        "union-member-bound",
        "items-type",
        "additional-properties",
    ],
)
def test_a_structural_change_moves_the_schema_hash(change: Callable[[dict], object]) -> None:
    assert schema_hash(_edit(change)) != schema_hash(_TOOL_SCHEMA)


def test_input_and_output_hashes_drop_the_same_prose() -> None:
    reworded = _edit(lambda s: s["properties"]["frame_ref"].update(description="Reworded."))
    served = ToolSchema(server="s", name="t", parameters=_TOOL_SCHEMA, output_schema=_TOOL_SCHEMA)
    edited = ToolSchema(server="s", name="t", parameters=reworded, output_schema=reworded)

    assert edited.input_schema_hash == served.input_schema_hash
    assert edited.output_schema_hash == served.output_schema_hash


def test_a_tool_schema_hashes_its_own_parameters() -> None:
    schema = ToolSchema(server="s", name="t", parameters={"type": "object"})

    assert schema.input_schema_hash == schema_hash({"type": "object"})


def test_a_schema_with_an_out_of_range_integer_cannot_be_hashed() -> None:
    # 2**53 is the first integer IEEE 754 double precision cannot represent
    # exactly, so it has no canonical JCS encoding (RFC 8785).
    with pytest.raises(UnhashableSchemaError):
        schema_hash({"maximum": 2**53})

    assert schema_hash({"maximum": 2**53 - 1})


def test_schema_hash_error_names_the_unhashable_schema() -> None:
    assert schema_hash_error({"maximum": 2**53}) is not None
    assert schema_hash_error({"maximum": 2**53 - 1}) is None
    assert schema_hash_error(None) is None


async def test_a_name_served_by_two_servers_raises() -> None:
    first = FastMCP(name="first")
    second = FastMCP(name="second")
    for server in (first, second):

        @server.tool(name="aggregate")
        async def aggregate(frame_ref: dict[str, str]) -> str:
            """Group a stored frame."""
            return "x"

    with pytest.raises(DuplicateToolNameError, match="aggregate"):
        await _surface(first, second).list_tools()


@pytest.mark.parametrize("retryable", [True, False])
@pytest.mark.parametrize(
    "rebuild",
    [lambda exc: pickle.loads(pickle.dumps(exc)), copy.copy, copy.deepcopy],
    ids=["pickle", "copy", "deepcopy"],
)
def test_an_unavailable_error_keeps_its_retryable_mark_through_pickle_and_copy(
    rebuild: Callable[[ToolSurfaceUnavailableError], ToolSurfaceUnavailableError], retryable: bool
) -> None:
    rebuilt = rebuild(ToolSurfaceUnavailableError("gone", retryable=retryable))

    assert (type(rebuilt), rebuilt.args, rebuilt.retryable) == (
        ToolSurfaceUnavailableError,
        ("gone",),
        retryable,
    )


class _TimedOutError(ToolSurfaceUnavailableError):
    def __init__(self, tool: str) -> None:
        super().__init__(f"{tool} timed out", retryable=True)


def test_a_subclass_with_its_own_signature_rebuilds_as_itself() -> None:
    rebuilt = pickle.loads(pickle.dumps(_TimedOutError("search")))

    assert (type(rebuilt), rebuilt.args, rebuilt.retryable) == (
        _TimedOutError,
        ("search timed out",),
        True,
    )


async def test_a_server_that_cannot_be_read_raises_naming_it() -> None:
    with pytest.raises(ToolSurfaceUnavailableError, match="'data-mcp'") as excinfo:
        await unreachable_surface().list_tools()

    # A refused connection: a later attempt may find the server up.
    assert isinstance(excinfo.value.__cause__, ConnectionRefusedError)
    assert excinfo.value.retryable is True


async def test_one_unreadable_server_fails_the_whole_read() -> None:
    # Returning the servers that happened to answer would let a workflow
    # compile against a partial surface, and refuse a step a missing server
    # actually serves.
    with pytest.raises(ToolSurfaceUnavailableError):
        await _surface(analysis_mcp, refusing_data_mcp()).list_tools()


def _listing_server(name: str) -> FastMCP:
    server = FastMCP(name=name)

    @server.tool(name=f"{name}_tool")
    async def _tool() -> str:
        return "x"

    return server


class _RaisesOnCall(Middleware):
    """Raises `fault` on every call the server is sent."""

    def __init__(self, fault: Exception) -> None:
        self._fault = fault

    async def on_call_tool(self, context, call_next):
        raise self._fault


class _RaisesOnList(Middleware):
    """Raises `fault` on every listing of the server's tools."""

    def __init__(self, fault: Exception) -> None:
        self._fault = fault

    async def on_list_tools(self, context, call_next):
        raise self._fault


def _surface_with_a_slow_tool() -> FastMCP:
    server = FastMCP(name="data-mcp")

    @server.tool(name="get_data")
    async def get_data() -> str:
        await asyncio.sleep(0.2)
        return "slow"

    @server.tool(name="search")
    async def search() -> str:
        return "fast"

    return server


async def test_a_per_tool_call_timeout_override_bounds_its_call() -> None:
    surface = _surface(
        _surface_with_a_slow_tool(),
        call_timeouts={"get_data": 0.01},
    )

    with pytest.raises(ToolSurfaceUnavailableError, match="get_data"):
        await surface.call_tool(tool=ToolId(server="data-mcp", name="get_data"), arguments={})

    # A tool with no override, on the same surface, still answers at the default.
    result = await surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={})
    assert result.is_error is False


@pytest.mark.parametrize(
    ("ends_by", "outcome"),
    [("deadline", "timeout"), ("raise", "transport_failed")],
    ids=["past-its-deadline", "child-raises"],
)
async def test_a_call_with_no_result_still_leaves_one_tool_result(
    monkeypatch: pytest.MonkeyPatch, ends_by: str, outcome: str
) -> None:
    """A call that runs past its deadline or whose child raises raises and adds
    one `dfo.tool_result` observation naming how it ended."""
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    server = _surface_with_a_slow_tool()
    if ends_by == "raise":
        server.add_middleware(_RaisesOnCall(RuntimeError("the child failed")))
    surface = _surface(server, call_timeouts={"get_data": 0.01})

    with pytest.raises(ToolSurfaceUnavailableError):
        await surface.call_tool(tool=ToolId(server="data-mcp", name="get_data"), arguments={})

    assert events == [("dfo.tool_result", {"tool": "get_data", "outcome": outcome})]


@pytest.mark.parametrize(("cut_by", "outcome"), [("budget", "timeout"), ("cancel", "cancelled")])
async def test_a_cancelled_call_leaves_one_tool_result_and_still_raises(
    monkeypatch: pytest.MonkeyPatch, cut_by: str, outcome: str
) -> None:
    """A call the step budget cuts off records `timeout`. One cancelled any
    other way records `cancelled`. Both let the cancellation through."""
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    surface = _surface(_surface_with_a_slow_tool())
    call = surface.call_tool(tool=ToolId(server="data-mcp", name="get_data"), arguments={})

    if cut_by == "budget":
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.02) as budget:
                token = surface_module.step_budget.set(budget)
                try:
                    await call
                finally:
                    surface_module.step_budget.reset(token)
    else:
        task = asyncio.ensure_future(call)
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert events == [("dfo.tool_result", {"tool": "get_data", "outcome": outcome})]


async def test_a_call_to_an_op_no_server_lists_records_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call to an op no covered server lists leaves one `dfo.tool_result`,
    `unrouted_op`."""
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    surface = _surface(_answering_server())

    with pytest.raises(ToolSurfaceUnavailableError):
        await surface.call_tool(tool=ToolId(server="analysis-mcp", name="aggregate"), arguments={})

    assert [(name, meta["outcome"]) for name, meta in events] == [
        ("dfo.tool_result", "unrouted_op")
    ]


@pytest.mark.parametrize("op", ["search", "aggregate"], ids=["answers", "unrouted"])
async def test_a_recorder_that_raises_leaves_the_call_as_it_was(
    monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """A trace recorder that raises changes nothing about the call. An
    answered call returns its result, and a call to an op no server lists
    raises `ToolSurfaceUnavailableError`."""

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("exporter broken")

    monkeypatch.setattr(surface_module, "record_event", fail)
    surface = _surface(_answering_server())
    call = surface.call_tool(tool=ToolId(server="data-mcp", name=op), arguments={"parts": []})

    if op == "search":
        assert not (await call).is_error
    else:
        with pytest.raises(ToolSurfaceUnavailableError):
            await call


def _raised_from(outer: BaseException, cause: BaseException) -> BaseException:
    outer.__cause__ = cause
    return outer


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (httpx2.ConnectError("All connection attempts failed"), True),
        (
            _raised_from(
                RuntimeError("Client failed to connect: All connection attempts failed"),
                httpx2.ConnectError("All connection attempts failed"),
            ),
            True,
        ),
        (RuntimeError("Client failed to connect: bad request"), False),
        (
            _raised_from(
                RuntimeError("Client failed to connect: certificate"),
                _raised_from(
                    httpx2.ConnectError("certificate"), ssl.SSLCertVerificationError("expired")
                ),
            ),
            False,
        ),
        (ExceptionGroup("tasks", [httpx2.ConnectError("down"), TimeoutError()]), True),
        (ExceptionGroup("tasks", [httpx2.ConnectError("down"), ValueError("bug")]), False),
        (ToolSurfaceUnavailableError("cut off", retryable=True), True),
        (ToolSurfaceUnavailableError("not covered", retryable=False), False),
        (
            _raised_from(
                ToolSurfaceUnavailableError("not covered", retryable=False), TimeoutError()
            ),
            False,
        ),
        (httpx2.UnsupportedProtocol("unsupported protocol 'ftp://'"), False),
        (ValueError("a bug"), False),
        (OSError(errno.EHOSTUNREACH, "No route to host"), True),
        (OSError(errno.ENETDOWN, "Network is down"), True),
        (OSError(errno.EMFILE, "Too many open files"), False),
    ],
    ids=[
        "connect-error",
        "fastmcp-connect-failure",
        "other-runtime-error",
        "failed-certificate",
        "group-of-transient",
        "group-with-a-bug",
        "marked-retryable",
        "marked-final",
        "marked-final-over-a-timeout",
        "unsupported-protocol",
        "bug",
        "unreachable-host",
        "network-down",
        "too-many-open-files",
    ],
)
def test_transient_reads_the_whole_cause_chain(raised: BaseException, expected: bool) -> None:
    assert transient(raised) is expected


async def test_the_error_fastmcp_raises_when_its_session_task_ends_is_retryable() -> None:
    """The text `transient` matches is the one the installed
    fastmcp raises: a finished session task under a call, built here by
    replacing the task with one that completed without an exception."""
    async with Client(_answering_server()) as client:
        ended = asyncio.get_running_loop().create_future()
        ended.set_result(None)
        client._session_state.session_task = ended  # type: ignore[assignment]

        with pytest.raises(RuntimeError) as excinfo:
            await client.call_tool("search", {"parts": []})

    assert transient(excinfo.value) is True


@pytest.mark.parametrize(
    ("raised", "retryable"),
    [
        (RuntimeError("Session task completed unexpectedly"), True),
        (httpx2.UnsupportedProtocol("unsupported protocol 'ftp://'"), False),
    ],
    ids=["session-ended", "unsupported-protocol"],
)
async def test_a_failed_read_is_marked_retryable_by_the_type_that_failed_it(
    raised: Exception, retryable: bool
) -> None:
    server = _answering_server()
    server.add_middleware(_RaisesOnList(raised))

    with pytest.raises(ToolSurfaceUnavailableError) as excinfo:
        await _surface(server).list_tools()

    assert excinfo.value.retryable is retryable


class _MeetsOnList(Middleware):
    """Lists the server's tools only once every server sharing `barrier` has
    started listing."""

    def __init__(self, barrier: asyncio.Barrier) -> None:
        self._barrier = barrier

    async def on_list_tools(self, context, call_next):
        await self._barrier.wait()
        return await call_next(context)


async def test_the_servers_are_listed_at_once() -> None:
    """Each server's listing waits for the other's to start, so a surface that
    listed them one after the other would run out its listing deadline."""
    barrier = asyncio.Barrier(2)
    data, analysis = _answering_server(), FastMCP(name="analysis-mcp")

    @analysis.tool(name="aggregate")
    async def aggregate() -> str:
        return "ok"

    for server in (data, analysis):
        server.add_middleware(_MeetsOnList(barrier))

    listed = await _surface(data, analysis, list_timeout_s=1).list_tools()

    assert {"search", "aggregate"} <= {schema.name for schema in listed}


async def test_the_fixture_surface_serves_what_it_was_given() -> None:
    schema = ToolSchema(server="s", name="aggregate", parameters={"type": "object"})

    served = await FixtureSurface(schemas=[schema]).list_tools()

    assert served == [schema]


def _answering_server() -> FastMCP:
    server = FastMCP(name="data-mcp")

    @server.tool(name="search")
    async def search(parts: list[dict[str, str]]) -> ToolResult:
        """Answer with a digest, a structured answer and a `_meta` envelope."""
        return ToolResult(
            content="one reading",
            structured_content={"status": "definite", "n": len(parts)},
            meta={"org.example/envelope": {"parts": parts}},
        )

    @server.tool(name="describe")
    async def describe(ids: list[str]) -> ToolResult:
        """Refuse, the way a data-mcp tool does."""
        return ToolResult(
            content="refused", structured_content={"code": "node_not_held"}, is_error=True
        )

    return server


async def test_call_tool_returns_the_digest_the_structured_content_and_the_meta() -> None:
    surface = _surface(_answering_server())

    result = await surface.call_tool(
        tool=ToolId(server="data-mcp", name="search"), arguments={"parts": [{"variable": "x"}]}
    )

    assert result.is_error is False
    assert result.structured_content == {"status": "definite", "n": 1}
    assert result.text == "one reading"
    assert result.meta is not None
    assert result.meta["org.example/envelope"] == {"parts": [{"variable": "x"}]}


async def test_call_tool_returns_a_refusal_rather_than_raising() -> None:
    # A refusal is the tool's answer; its typed detail is what a caller acts on.
    surface = _surface(_answering_server())

    result = await surface.call_tool(
        tool=ToolId(server="data-mcp", name="describe"), arguments={"ids": ["x"]}
    )

    assert result.is_error is True
    assert result.structured_content == {"code": "node_not_held"}
    assert "org.example/envelope" not in (result.meta or {})


async def test_call_tool_on_an_op_no_server_lists_raises_naming_the_covered_ones() -> None:
    surface = _surface(_answering_server())

    with pytest.raises(
        ToolSurfaceUnavailableError, match=r"no covered server lists 'aggregate'.*'data-mcp'"
    ) as excinfo:
        await surface.call_tool(tool=ToolId(server="analysis-mcp", name="aggregate"), arguments={})

    assert excinfo.value.retryable is False


async def test_call_tool_on_an_unreachable_server_raises_naming_the_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    surface = unreachable_surface()

    with pytest.raises(ToolSurfaceUnavailableError, match="could not call 'search'") as excinfo:
        await surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={})

    assert excinfo.value.retryable is True
    assert events == [("dfo.tool_result", {"tool": "search", "outcome": "transport_failed"})]


async def test_the_fixture_surface_answers_from_its_canned_responses() -> None:
    canned = ToolCallResult(is_error=False, structured_content={"status": "definite"})
    surface = FixtureSurface(schemas=[], responses={"search": canned})

    assert (
        await surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={})
        == canned
    )
    with pytest.raises(
        ToolSurfaceUnavailableError, match="no canned answer for 'describe'"
    ) as excinfo:
        await surface.call_tool(tool=ToolId(server="data-mcp", name="describe"), arguments={})
    assert excinfo.value.retryable is False


def _reporting_server() -> FastMCP:
    """A data-mcp stand-in whose `get_data` reports twice while it waits, then
    answers. It reports to the in-process call's sink, as data-mcp's `get_data`
    does (`common.supplied_call.supplied_progress`)."""
    server = FastMCP(name="data-mcp")

    @server.tool(name="get_data")
    async def get_data() -> ToolResult:
        report = supplied_progress()
        assert report is not None
        await report(0, None, "submitted")
        await report(12.5, None, "running")
        return ToolResult(content="fetched", structured_content={"status": "ok"})

    return server


async def test_call_tool_hands_the_servers_progress_reports_to_on_progress() -> None:
    surface = _surface(_reporting_server())
    reports: list[ProgressReport] = []

    result = await surface.call_tool(
        tool=ToolId(server="data-mcp", name="get_data"),
        arguments={},
        on_progress=reports.append,
    )

    assert reports == [
        ProgressReport(progress=0, total=None, message="submitted"),
        ProgressReport(progress=12.5, total=None, message="running"),
    ]
    assert result.structured_content == {"status": "ok"}


async def test_a_raising_progress_callback_does_not_fail_the_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    surface = _surface(_reporting_server())
    heard: list[ProgressReport] = []

    def _raises(report: ProgressReport) -> None:
        heard.append(report)
        raise RuntimeError("relay closed")

    with caplog.at_level(logging.WARNING, logger="compiler.surface"):
        result = await surface.call_tool(
            tool=ToolId(server="data-mcp", name="get_data"), arguments={}, on_progress=_raises
        )

    assert result.is_error is False
    assert result.structured_content == {"status": "ok"}
    assert [report.message for report in heard] == ["submitted", "running"]
    # The surface's own guard caught both, not the MCP session's fallback.
    assert [record.getMessage() for record in caplog.records] == [
        "a progress callback raised; dropping its report"
    ] * 2
