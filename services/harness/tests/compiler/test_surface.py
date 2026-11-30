"""Tests for `compiler.surface`, including against the real tool surface.

The `test_the_real_surface_*` cases read data-mcp and analysis-mcp through
`fastmcp.Client`'s in-memory transport, so they exercise the MCP protocol
in-process. They fail when a tool the compiler builds calls for is renamed or
changes its required arguments.
"""

from __future__ import annotations

import asyncio
import copy
import errno
import logging
import pickle
import ssl
from collections.abc import Awaitable, Callable

import compiler.surface as surface_module
import httpx2
import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.auth import apply_gate
from compiler.caller_clients import CallerTurn
from compiler.surface import (
    DuplicateToolNameError,
    FixtureSurface,
    McpSurface,
    ProgressReport,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
    UnhashableSchemaError,
    _auth_for,
    schema_hash,
    schema_hash_error,
    transient,
)
from data_mcp.server import mcp as data_mcp
from fastmcp import Client, Context, FastMCP
from fastmcp.server.middleware import Middleware
from fastmcp.tools import ToolResult
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED, INTERNAL_ERROR, INVALID_REQUEST, REQUEST_TIMEOUT
from planner.workflow import ToolId

from ..unreachable_surface import UNREACHABLE_URL


def _held(surface: McpSurface, server: str, caller: str | None = None) -> Client | None:
    """The client `surface` holds for `server` and `caller`, or `None`."""
    held = surface._call_clients[server]._clients.get(CallerTurn(caller))
    return held.client if held is not None else None


def _real_surface() -> McpSurface:
    return McpSurface(sources={"data-mcp": data_mcp, "analysis-mcp": analysis_mcp})


async def test_the_real_surface_covers_retrieval_and_the_analysis_verbs() -> None:
    names = sorted(schema.name for schema in await _real_surface().list_tools())

    assert names == [
        "aggregate",
        "catalogue_counts",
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
        await McpSurface(sources={"first": first, "second": second}).list_tools()


def test_an_in_memory_server_must_be_keyed_by_its_own_name() -> None:
    # The key is what a `ToolId` names the server by, so a mismatch would
    # compile steps against one name and call another.
    with pytest.raises(ValueError, match="named 'analysis-mcp'"):
        McpSurface(sources={"data-mcp": analysis_mcp})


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
    with pytest.raises(ToolSurfaceUnavailableError, match=UNREACHABLE_URL) as excinfo:
        await McpSurface(sources={"data-mcp": UNREACHABLE_URL}).list_tools()

    # fastmcp's `RuntimeError('Client failed to connect: ...')` over the
    # transport's `ConnectError`: a later attempt may find the server up.
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert isinstance(excinfo.value.__cause__.__cause__, httpx2.ConnectError)
    assert excinfo.value.retryable is True


async def test_one_unreadable_server_fails_the_whole_read() -> None:
    # Returning the servers that happened to answer would let a workflow
    # compile against a partial surface, and refuse a step a missing server
    # actually serves.
    with pytest.raises(ToolSurfaceUnavailableError):
        await McpSurface(
            sources={"analysis-mcp": analysis_mcp, "data-mcp": UNREACHABLE_URL}
        ).list_tools()


class _Rendezvous:
    """Holds each caller until `parties` have arrived, or `timeout_s` passes.

    `stranded` is set when a caller gave up waiting, which is what happens to
    the first arrival when the others only start after it has finished.
    """

    def __init__(self, parties: int, *, timeout_s: float = 5.0) -> None:
        self._parties = parties
        self._timeout_s = timeout_s
        self._arrived = 0
        self._met = asyncio.Event()
        self.stranded = False

    async def arrive(self) -> None:
        self._arrived += 1
        if self._arrived == self._parties:
            self._met.set()
        try:
            await asyncio.wait_for(self._met.wait(), self._timeout_s)
        except TimeoutError:
            self.stranded = True


class _BeforeListing(Middleware):
    """Runs `hook` before a server's own `tools/list` answer."""

    def __init__(self, hook: Callable[[], Awaitable[None]]) -> None:
        self._hook = hook

    async def on_list_tools(self, context, call_next):
        await self._hook()
        return await call_next(context)


def _listing_server(
    name: str, *, before_listing: Callable[[], Awaitable[None]] | None = None
) -> FastMCP:
    server = FastMCP(name=name)
    if before_listing is not None:
        server.add_middleware(_BeforeListing(before_listing))

    @server.tool(name=f"{name}_tool")
    async def _tool() -> str:
        return "x"

    return server


async def test_list_tools_reads_every_source_concurrently() -> None:
    # Each server holds its listing until the other has started its own, so a
    # surface that read the sources one after the other would never meet.
    rendezvous = _Rendezvous(parties=2)
    first = _listing_server("first", before_listing=rendezvous.arrive)
    second = _listing_server("second", before_listing=rendezvous.arrive)

    tools = await McpSurface(sources={"first": first, "second": second}).list_tools()

    assert not rendezvous.stranded
    assert sorted(tool.name for tool in tools) == ["first_tool", "second_tool"]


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


async def test_a_per_tool_call_timeout_override_reaches_the_client() -> None:
    server = _surface_with_a_slow_tool()
    surface = McpSurface(
        sources={"data-mcp": server},
        call_timeouts={ToolId(server="data-mcp", name="get_data"): 0.01},
    )

    with pytest.raises(ToolSurfaceUnavailableError, match="get_data"):
        await surface.call_tool(tool=ToolId(server="data-mcp", name="get_data"), arguments={})

    # A tool with no override, on the same surface, still answers at the default.
    result = await surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={})
    assert result.is_error is False


async def test_a_per_tool_timeout_does_not_discard_the_held_client() -> None:
    """The previous test proves the held client still answers after a
    timeout; this one asserts on the internal identity directly, so a
    regression that discarded and reconnected -- silently paying back the
    round trips this held client exists to avoid -- would fail here even if
    it still happened to answer correctly."""
    server = _surface_with_a_slow_tool()
    surface = McpSurface(
        sources={"data-mcp": server},
        call_timeouts={ToolId(server="data-mcp", name="get_data"): 0.01},
    )

    with pytest.raises(ToolSurfaceUnavailableError):
        await surface.call_tool(tool=ToolId(server="data-mcp", name="get_data"), arguments={})
    held = _held(surface, "data-mcp")

    await surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={})

    assert held is not None
    assert _held(surface, "data-mcp") is held


async def test_a_non_timeout_failure_discards_the_held_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session that is actually broken -- not just slow -- must not keep
    answering every later call with the same failure, so `call_tool`
    discards it and the next call reconnects."""
    surface = McpSurface(sources={"data-mcp": _answering_server()})
    await surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={"parts": []})
    broken = _held(surface, "data-mcp")

    real_call_tool = Client.call_tool
    calls = 0

    async def _fails_once(self: Client, *args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transport closed")
        return await real_call_tool(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Client, "call_tool", _fails_once)

    with pytest.raises(ToolSurfaceUnavailableError, match="transport closed"):
        await surface.call_tool(
            tool=ToolId(server="data-mcp", name="search"), arguments={"parts": []}
        )
    assert _held(surface, "data-mcp") is None  # discarded, not yet replaced

    # The next call reconnects a fresh client and actually serves it.
    result = await surface.call_tool(
        tool=ToolId(server="data-mcp", name="search"), arguments={"parts": []}
    )
    assert result.is_error is False
    assert _held(surface, "data-mcp") is not broken


@pytest.mark.parametrize(
    ("raised", "outcome"),
    [
        (MCPError(code=REQUEST_TIMEOUT, message="Timed out"), "timeout"),
        (MCPError(code=CONNECTION_CLOSED, message="Connection closed"), "transport_failed"),
        (RuntimeError("transport closed"), "transport_failed"),
    ],
    ids=["mcp-request-timeout", "mcp-connection-closed", "transport-closed"],
)
async def test_a_call_with_no_result_still_leaves_one_tool_result(
    monkeypatch: pytest.MonkeyPatch, raised: Exception, outcome: str
) -> None:
    """A call that times out or whose transport fails raises and adds one
    `dfo.tool_result` observation naming how it ended."""
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    surface = McpSurface(sources={"data-mcp": _answering_server()})

    async def _fails(self: Client, *args: object, **kwargs: object) -> object:
        raise raised

    monkeypatch.setattr(Client, "call_tool", _fails)

    with pytest.raises(ToolSurfaceUnavailableError):
        await surface.call_tool(
            tool=ToolId(server="data-mcp", name="search"), arguments={"parts": []}
        )

    assert events == [("dfo.tool_result", {"tool": "search", "outcome": outcome})]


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
    surface = McpSurface(sources={"data-mcp": _surface_with_a_slow_tool()})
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


@pytest.mark.parametrize("fails_at", ["uncovered", "connect", "release"])
async def test_a_call_records_only_what_call_tool_did(
    monkeypatch: pytest.MonkeyPatch, fails_at: str
) -> None:
    """A call to a server the surface does not cover records
    `uncovered_server`, and one that cannot get a client records
    `transport_failed`. A call whose release is cancelled after `call_tool`
    answered has already recorded its result. In each case the call leaves
    one `dfo.tool_result`."""
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    surface = McpSurface(sources={"data-mcp": _answering_server()})
    clients = surface._call_clients["data-mcp"]
    server = "analysis-mcp" if fails_at == "uncovered" else "data-mcp"
    if fails_at == "connect":

        async def refuse() -> None:
            raise RuntimeError("connection refused")

        monkeypatch.setattr(clients, "get", refuse)
    elif fails_at == "release":
        real_release = clients.release

        async def cancelled_release(client: Client) -> None:
            await real_release(client)
            raise asyncio.CancelledError

        monkeypatch.setattr(clients, "release", cancelled_release)

    with pytest.raises((ToolSurfaceUnavailableError, asyncio.CancelledError)):
        await surface.call_tool(tool=ToolId(server=server, name="search"), arguments={"parts": []})

    expected = {
        "uncovered": "uncovered_server",
        "connect": "transport_failed",
        "release": "ok",
    }[fails_at]
    assert [(name, meta["outcome"]) for name, meta in events] == [("dfo.tool_result", expected)]


@pytest.mark.parametrize("server", ["data-mcp", "analysis-mcp"], ids=["answers", "uncovered"])
async def test_a_recorder_that_raises_leaves_the_call_as_it_was(
    monkeypatch: pytest.MonkeyPatch, server: str
) -> None:
    """A trace recorder that raises changes nothing about the call. An
    answered call returns its result, and a call to an uncovered server
    raises `ToolSurfaceUnavailableError`."""

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("exporter broken")

    monkeypatch.setattr(surface_module, "record_event", fail)
    surface = McpSurface(sources={"data-mcp": _answering_server()})
    call = surface.call_tool(tool=ToolId(server=server, name="search"), arguments={"parts": []})

    if server == "data-mcp":
        assert not (await call).is_error
    else:
        with pytest.raises(ToolSurfaceUnavailableError):
            await call


def _raised_from(outer: BaseException, cause: BaseException) -> BaseException:
    outer.__cause__ = cause
    return outer


@pytest.mark.parametrize(
    ("raised", "retryable"),
    [
        (RuntimeError("Session task completed unexpectedly"), True),
        (RuntimeError("transport closed"), True),
        (MCPError(code=CONNECTION_CLOSED, message="Connection closed"), True),
        (MCPError(code=REQUEST_TIMEOUT, message="Timed out"), True),
        (MCPError(code=INTERNAL_ERROR, message="Server returned an error response"), True),
        (MCPError(code=INVALID_REQUEST, message="Session terminated"), True),
        (TimeoutError(), True),
        (ConnectionRefusedError(), True),
        (ValueError("a bug"), True),
        (httpx2.UnsupportedProtocol("Request URL has an unsupported protocol 'ftp://'"), False),
        (httpx2.LocalProtocolError("Illegal header value"), False),
        (httpx2.InvalidURL("Invalid non-printable ASCII character in URL"), False),
        (
            _raised_from(
                RuntimeError("Client failed to connect: certificate"),
                _raised_from(
                    httpx2.ConnectError("certificate"), ssl.SSLCertVerificationError("expired")
                ),
            ),
            False,
        ),
    ],
    ids=[
        "session-ended",
        "other-runtime-error",
        "mcp-connection-closed",
        "mcp-request-timeout",
        "mcp-server-error",
        "mcp-session-terminated",
        "timeout",
        "connection-refused",
        "bug",
        "unsupported-protocol",
        "local-protocol-error",
        "invalid-url",
        "failed-certificate",
    ],
)
async def test_a_failed_call_is_retryable_unless_a_permanent_fault_caused_it(
    monkeypatch: pytest.MonkeyPatch, raised: Exception, retryable: bool
) -> None:
    surface = McpSurface(sources={"data-mcp": _answering_server()})

    async def _fails(self: Client, *args: object, **kwargs: object) -> object:
        raise raised

    monkeypatch.setattr(Client, "call_tool", _fails)

    with pytest.raises(ToolSurfaceUnavailableError) as excinfo:
        await surface.call_tool(
            tool=ToolId(server="data-mcp", name="search"), arguments={"parts": []}
        )

    assert excinfo.value.retryable is retryable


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


async def test_a_failed_read_is_marked_retryable_by_the_type_that_failed_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _session_ends(self: Client) -> object:
        raise RuntimeError("Session task completed unexpectedly")

    monkeypatch.setattr(Client, "list_tools", _session_ends)

    with pytest.raises(ToolSurfaceUnavailableError) as excinfo:
        await McpSurface(sources={"data-mcp": _answering_server()}).list_tools()

    assert excinfo.value.retryable is True


async def test_a_non_timeout_failure_does_not_tear_down_a_concurrent_call_on_the_same_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two calls to one server in flight at once on the shared held client:
    `describe` fails for a reason other than its own timeout while `search`
    is still awaiting the transport. `_discard_call_client`'s
    `client.__aexit__` must not tear the session down under `search` --
    only once `search` itself is done with it."""
    surface = McpSurface(sources={"data-mcp": _answering_server()})
    # Warm the held client first, so both calls below share one session.
    await surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={"parts": []})

    real_call_tool = Client.call_tool
    search_started = asyncio.Event()
    release_search = asyncio.Event()

    async def _scripted(self: Client, name: str, *args: object, **kwargs: object) -> object:
        if name == "search":
            search_started.set()
            await release_search.wait()
            return await real_call_tool(self, name, *args, **kwargs)  # type: ignore[arg-type]
        if name == "describe":
            await search_started.wait()
            raise RuntimeError("transport closed")
        return await real_call_tool(self, name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Client, "call_tool", _scripted)

    async def _run_describe() -> None:
        with pytest.raises(ToolSurfaceUnavailableError, match="transport closed"):
            await surface.call_tool(
                tool=ToolId(server="data-mcp", name="describe"), arguments={"ids": []}
            )
        # By now the failed call has done whatever teardown it is going to
        # do; only release `search` after that, so a buggy teardown lands
        # while `search` is still mid-call rather than before it starts.
        release_search.set()

    search_task = asyncio.create_task(
        surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={"parts": []})
    )
    describe_task = asyncio.create_task(_run_describe())

    result = await asyncio.wait_for(search_task, timeout=5)
    await describe_task

    assert result.is_error is False


async def test_call_tool_holds_one_client_per_source_across_calls() -> None:
    """`call_tool` reads no staleness benefit from a fresh session -- the
    tool it invokes was already resolved by an earlier `list_tools` -- so it
    holds one `Client` per source instead of opening one per call."""
    surface = McpSurface(sources={"data-mcp": _answering_server()})

    await surface.call_tool(
        tool=ToolId(server="data-mcp", name="search"), arguments={"parts": [{"variable": "x"}]}
    )
    first = _held(surface, "data-mcp")
    await surface.call_tool(
        tool=ToolId(server="data-mcp", name="search"), arguments={"parts": [{"variable": "y"}]}
    )

    assert first is not None
    assert _held(surface, "data-mcp") is first


async def test_call_tool_gives_each_source_its_own_held_client() -> None:
    # `ToolId.server` is a `Literal["data-mcp", "analysis-mcp"]`, so the two
    # sources have to be named that way even though this test only cares
    # that each gets its own client.
    data_server = _listing_server("data-mcp")
    analysis_server = _listing_server("analysis-mcp")
    surface = McpSurface(sources={"data-mcp": data_server, "analysis-mcp": analysis_server})

    await surface.call_tool(tool=ToolId(server="data-mcp", name="data-mcp_tool"), arguments={})
    await surface.call_tool(
        tool=ToolId(server="analysis-mcp", name="analysis-mcp_tool"), arguments={}
    )

    data_client = _held(surface, "data-mcp")
    analysis_client = _held(surface, "analysis-mcp")
    assert data_client is not None
    assert analysis_client is not None
    assert data_client is not analysis_client


async def test_call_tool_holds_one_client_per_caller() -> None:
    callers = iter(["conversation:a", "conversation:b", "conversation:a"])
    surface = McpSurface(
        sources={"data-mcp": _answering_server()}, caller=lambda: CallerTurn(next(callers))
    )

    for _ in range(3):
        await surface.call_tool(
            tool=ToolId(server="data-mcp", name="search"), arguments={"parts": []}
        )

    a = _held(surface, "data-mcp", "conversation:a")
    b = _held(surface, "data-mcp", "conversation:b")
    assert a is not None
    assert b is not None
    assert a is not b


async def test_aclose_disconnects_and_forgets_every_held_call_client() -> None:
    surface = McpSurface(sources={"data-mcp": _answering_server()})
    await surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={"parts": []})
    client = _held(surface, "data-mcp")

    await surface.aclose()

    assert client is not None
    assert _held(surface, "data-mcp") is None
    assert client.is_connected() is False


def test_a_url_source_is_accepted_without_connecting() -> None:
    assert McpSurface(sources={"data-mcp": UNREACHABLE_URL}) is not None


def test_a_url_source_carries_the_resolved_bearer_token() -> None:
    # A URL source is the real, gated mount (`harness.agents.build_tool_surface`
    # builds one from `settings.data_mcp_url` / `settings.analysis_mcp_url`); it
    # must carry the same token `common.auth.apply_gate` resolved for the process.
    apply_gate(FastMCP(), token="test-token", disabled=False)

    assert _auth_for(UNREACHABLE_URL) == "test-token"


def test_an_in_memory_source_carries_no_auth() -> None:
    # The in-memory transport bypasses HTTP entirely, so it bypasses the gate
    # too; passing it a bearer would only make `fastmcp.Client` raise, since
    # that transport doesn't support `auth=`.
    apply_gate(FastMCP(), token="test-token", disabled=False)

    assert _auth_for(_answering_server()) is None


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
    surface = McpSurface(sources={"data-mcp": _answering_server()})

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
    surface = McpSurface(sources={"data-mcp": _answering_server()})

    result = await surface.call_tool(
        tool=ToolId(server="data-mcp", name="describe"), arguments={"ids": ["x"]}
    )

    assert result.is_error is True
    assert result.structured_content == {"code": "node_not_held"}
    assert "org.example/envelope" not in (result.meta or {})


async def test_call_tool_on_an_uncovered_server_raises_naming_the_covered_ones() -> None:
    surface = McpSurface(sources={"data-mcp": _answering_server()})

    with pytest.raises(
        ToolSurfaceUnavailableError, match=r"no server named 'analysis-mcp'.*'data-mcp'"
    ) as excinfo:
        await surface.call_tool(tool=ToolId(server="analysis-mcp", name="aggregate"), arguments={})

    assert excinfo.value.retryable is False


async def test_call_tool_on_an_unreachable_server_raises_naming_the_tool() -> None:
    surface = McpSurface(sources={"data-mcp": UNREACHABLE_URL})

    with pytest.raises(ToolSurfaceUnavailableError, match="could not call 'search'") as excinfo:
        await surface.call_tool(tool=ToolId(server="data-mcp", name="search"), arguments={})

    assert excinfo.value.retryable is True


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
    """A data-mcp stand-in whose `get_data` reports twice while it waits, then answers."""
    server = FastMCP(name="data-mcp")

    @server.tool(name="get_data")
    async def get_data(ctx: Context) -> ToolResult:
        await ctx.report_progress(progress=0, total=None, message="submitted")
        await ctx.report_progress(progress=12.5, total=None, message="running")
        return ToolResult(content="fetched", structured_content={"status": "ok"})

    return server


async def test_call_tool_hands_the_servers_progress_reports_to_on_progress() -> None:
    surface = McpSurface(sources={"data-mcp": _reporting_server()})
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
    surface = McpSurface(sources={"data-mcp": _reporting_server()})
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


async def test_a_call_without_on_progress_leaves_the_clients_default_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    surface = McpSurface(sources={"data-mcp": _reporting_server()})
    real_call_tool = Client.call_tool
    handlers: list[object] = []

    async def _spy(self: Client, *args: object, **kwargs: object) -> object:
        handlers.append(kwargs.get("progress_handler"))
        return await real_call_tool(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Client, "call_tool", _spy)

    result = await surface.call_tool(tool=ToolId(server="data-mcp", name="get_data"), arguments={})

    assert handlers == [None]
    assert result.is_error is False
    assert result.structured_content == {"status": "ok"}
