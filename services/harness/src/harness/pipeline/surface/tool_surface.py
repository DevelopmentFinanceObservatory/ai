"""The MCP tool surface, as the compiler reads it."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import logging
import socket
import ssl
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, Self

import aiohttp
import anyio
import asyncpg
import httpx2
import rfc8785
from common.mcp.refusal import refusal_code
from common.telemetry.tracing import record_event
from fastmcp.client.progress import ProgressHandler
from google.auth import exceptions as google_auth_errors
from google.genai import errors as genai_errors
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT, Tool
from pydantic import BaseModel, Field
from sqlalchemy import exc as sa_exc

from harness.pipeline.surface.retrieved import Retrieved, RetrievedError, parse_retrieved

logger = logging.getLogger(__name__)


class UnhashableSchemaError(ValueError):
    """A tool's JSON Schema has a value with no canonical RFC 8785 encoding, such as an integer
    outside double precision or a non-finite float, so `schema_hash` cannot pin it.
    """


# No JSON Schema validator and no compiler check reads these annotations.
_PROSE_KEYWORDS: Final = frozenset({"title", "description", "examples", "$comment"})
_SUBSCHEMA_KEYWORDS: Final = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "allOf",
        "anyOf",
        "contains",
        "else",
        "if",
        "items",
        "not",
        "oneOf",
        "prefixItems",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
# The names these map to subschemas are structure.
_SUBSCHEMA_MAP_KEYWORDS: Final = frozenset(
    {"$defs", "definitions", "dependencies", "dependentSchemas", "patternProperties", "properties"}
)


def structural_schema(schema: Mapping[str, object]) -> dict[str, object]:
    """`schema` without its prose, the structure a capability pin hashes.

    Only an annotation of a subschema goes: a property named `description`, or an `enum` member with
    one, is structure. `default` stays because a compiled call that omits an argument runs on it.
    """
    return {
        keyword: _structural(keyword, value)
        for keyword, value in schema.items()
        if keyword not in _PROSE_KEYWORDS
    }


def _structural(keyword: object, value: object) -> object:
    if keyword in _SUBSCHEMA_MAP_KEYWORDS and isinstance(value, Mapping):
        return {name: _subschema(member) for name, member in value.items()}
    if keyword in _SUBSCHEMA_KEYWORDS and isinstance(value, list):
        return [_subschema(member) for member in value]
    if keyword in _SUBSCHEMA_KEYWORDS:
        return _subschema(value)
    return value


def _subschema(node: object) -> object:
    """A boolean schema, or a list of names under `dependencies`, passes as it is."""
    if not isinstance(node, Mapping):
        return node
    return {
        keyword: _structural(keyword, value)
        for keyword, value in node.items()
        if keyword not in _PROSE_KEYWORDS
    }


def schema_hash(schema: Mapping[str, object]) -> str:
    """The SHA-256 of `structural_schema(schema)` as canonical JSON, so neither a wording change nor
    the order a server serialised it in moves a pin.

    Raises:
        UnhashableSchemaError: If `schema` has a value RFC 8785 cannot encode.
    """
    return _canonical_hash(structural_schema(schema))


def schema_matches_pin(schema: Mapping[str, object] | None, pinned: str | None) -> bool:
    """Whether `schema` is the one `pinned`: its `schema_hash`, or, in a plan compiled before pins
    went structural, the hash of the whole schema, prose included.

    A whole-schema match implies a structural one, so accepting either admits no change. A tool
    declaring no schema matches only a missing pin.

    Raises:
        UnhashableSchemaError: If `schema` has a value RFC 8785 cannot encode.
    """
    if schema is None or pinned is None:
        return schema is None and pinned is None
    return pinned in {schema_hash(schema), _canonical_hash(schema)}


def _canonical_hash(schema: Mapping[str, Any]) -> str:
    try:
        encoded = rfc8785.dumps(dict(schema))
    except ValueError as exc:
        raise UnhashableSchemaError(str(exc)) from exc
    return hashlib.sha256(encoded).hexdigest()


def schema_hash_error(schema: Mapping[str, object] | None) -> str | None:
    if schema is None:
        return None
    try:
        schema_hash(schema)
    except UnhashableSchemaError as exc:
        return str(exc)
    return None


class ToolSchema(BaseModel):
    """One tool as the compiler sees it.

    `parameters` is the tool's own `inputSchema`, carried verbatim off the
    wire: arguments are validated against it directly, so any narrowing here
    would be a second, drifting description of the same contract.
    `output_schema` and `version` are carried when the server declares them.
    """

    server: str
    name: str
    description: str = ""
    parameters: dict[str, object] = Field(default_factory=dict)
    output_schema: dict[str, object] | None = None
    version: str | None = None

    @property
    def input_schema_hash(self) -> str:
        return schema_hash(self.parameters)

    @property
    def output_schema_hash(self) -> str | None:
        return schema_hash(self.output_schema) if self.output_schema is not None else None


class ToolCallResult(BaseModel):
    """What one tool call returned, in the forms a caller reads.

    `structured_content` is the machine-readable result. `text` is the digest
    the tool renders for a model. `meta` is the result's `_meta`, where a tool
    puts what code reads and a model does not (`search`'s `/v2` answer, under
    `common.mcp.meta_keys.SEARCH_ANSWER_META_KEY`). A refusal arrives with
    `is_error` set and its typed detail in `structured_content`.
    """

    is_error: bool
    structured_content: dict[str, object] | None = None
    text: str = ""
    meta: dict[str, object] | None = None


@dataclass(frozen=True)
class ProgressReport:
    """One MCP progress notification. `total` is `None` when the server cannot say how much is left."""

    progress: float
    total: float | None = None
    message: str | None = None


# Runs on the client's message loop, so it must return promptly.
type ProgressCallback = Callable[[ProgressReport], None]


def deliver_progress(on_progress: ProgressCallback, report: ProgressReport) -> None:
    """Hand `report` to `on_progress`. A failing callback is logged and never fails the call it
    reports on.
    """
    try:
        on_progress(report)
    except Exception:
        logger.warning("a progress callback raised; dropping its report", exc_info=True)


def mcp_progress_handler(on_progress: ProgressCallback | None) -> ProgressHandler | None:
    """Adapt `on_progress` to the handler `fastmcp.Client.call_tool` takes. `None` leaves the
    client's default handler in place.
    """
    if on_progress is None:
        return None

    async def handle(progress: float, total: float | None, message: str | None) -> None:
        deliver_progress(
            on_progress, ProgressReport(progress=progress, total=total, message=message)
        )

    return handle


# Where a turn hears each spec it used: `"fetched"` for one a foreground `get_data` call retrieved
# and its caller accepted, `"drawn"` for one a card on the canvas rests on.
type SpecUse = Literal["fetched", "drawn"]
current_spec_uses: ContextVar[Callable[[SpecUse, str], None] | None] = ContextVar(
    "current_spec_uses", default=None
)

# The running step's budget, stopped while an attempt is recorded, so a slow ledger write is never
# read as a call that ran past its time.
step_budget: ContextVar[asyncio.Timeout | None] = ContextVar("executor_step_budget", default=None)

# Whether the current task runs an early load. Its calls are recorded as background ones, so a count
# of a turn's calls leaves out those the model never asked for.
early_call: ContextVar[bool] = ContextVar("early_call", default=False)

TOOL_RESULT_EVENT = "dfo.tool_result"


def note_spec_use(use: SpecUse, spec_id: object) -> None:
    """Tell the current turn it used `spec_id`. Never raises, so a turn's record of what it used
    cannot fail the call that used it.
    """
    sink = current_spec_uses.get()
    if sink is None or not isinstance(spec_id, str) or not spec_id:
        return
    try:
        sink(use, spec_id)
    except Exception:
        logger.warning("recording a %s spec failed; the turn will not list it", use, exc_info=True)


def stated_spec_id(body: Mapping[str, object]) -> object:
    """The spec a tool result states: at the top level for an analysis verb, and
    `version.dataset.id` for `get_data`.
    """
    spec_id = body.get("spec_id")
    if spec_id is None and (retrieved := _version_result(body)) is not None:
        return retrieved.version.dataset.id
    return spec_id


def _version_result(body: Mapping[str, object]) -> Retrieved | None:
    try:
        return parse_retrieved(body)
    except RetrievedError:
        return None


def record_tool_result(
    tool: str,
    *,
    is_error: bool,
    structured_content: Mapping[str, object] | None,
    background: bool = False,
) -> None:
    """Add one `TOOL_RESULT_EVENT` observation for a finished tool call to the current trace.

    A `background` call only warms a frame, so its observation has `mint: background`. The output
    stays on the tool's spans. Never raises, so the trace's record of a call cannot fail the call.
    """
    try:
        _record_tool_result(
            tool,
            is_error=is_error,
            body=structured_content or {},
            background=background or early_call.get(),
        )
    except Exception:
        logger.debug(
            "recording the %s result failed; the trace will not show it", tool, exc_info=True
        )


def _record_tool_result(
    tool: str, *, is_error: bool, body: Mapping[str, object], background: bool
) -> None:
    retrieved = None if is_error else _version_result(body)
    rows = body.get("rows")
    content_version = body.get("content_version")
    if retrieved is not None:
        rows = retrieved.version.coverage.rows
        content_version = retrieved.version.id
    metadata: dict[str, object] = {
        "tool": tool,
        "outcome": "refusal" if is_error else "ok",
        "code": refusal_code(body) if is_error else None,
        "spec_id": stated_spec_id(body),
        "content_version": content_version,
        "frame_content_version": body.get("frame_content_version"),
        "stat_var_count": body.get("stat_var_count"),
        "rows": rows,
        "mint": "background" if background else None,
    }
    record_event(
        TOOL_RESULT_EVENT,
        level="DEFAULT",
        metadata={
            key: value
            for key, value in metadata.items()
            if isinstance(value, str | int) and not isinstance(value, bool)
        },
    )


type CallFailure = Literal["timeout", "cancelled", "transport_failed", "unrouted_op"]


def failure_outcome(exc: BaseException) -> CallFailure:
    """How a `call_tool` that raised `exc` ended. A cancel by the step's expired budget is a
    `timeout`, any other `cancelled`.
    """
    if isinstance(exc, asyncio.CancelledError):
        budget = step_budget.get()
        return "timeout" if budget is not None and budget.expired() else "cancelled"
    if isinstance(exc, ListingTimeoutError) or (
        isinstance(exc, MCPError) and exc.error.code == REQUEST_TIMEOUT
    ):
        return "timeout"
    return "transport_failed"


def record_call_failure(tool: str, exc: BaseException) -> None:
    record_tool_failure(tool, outcome=failure_outcome(exc))


def record_tool_failure(
    tool: str,
    *,
    outcome: CallFailure,
    background: bool = False,
) -> None:
    """Add one `TOOL_RESULT_EVENT` observation for a tool call that produced no result. Never
    raises.
    """
    try:
        metadata = {"tool": tool, "outcome": outcome}
        if background or early_call.get():
            metadata["mint"] = "background"
        record_event(TOOL_RESULT_EVENT, level="WARNING", metadata=metadata)
    except Exception:
        logger.debug(
            "recording the %s failure failed; the trace will not show it", tool, exc_info=True
        )


class ToolSurface(Protocol):
    async def list_tools(self) -> list[ToolSchema]: ...

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        """Call the op `op` and return what it answered, refusal included."""
        ...


class DuplicateToolNameError(ValueError):
    """Two covered servers serve one tool name, which leaves a proposal's lookup by name alone
    ambiguous.
    """


class ToolSurfaceUnavailableError(RuntimeError):
    """A covered server cannot be read or called, or no single one lists a call's op.

    `retryable` is `True` exactly when a later attempt can succeed, and an explicit `False` is
    final. A raise site that wraps an exception it did not classify sets it to
    `retryable_failure(cause)`.
    """

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable

    def __reduce__(self) -> tuple[Callable[..., Self], tuple[object, ...], dict[str, object]]:
        # `BaseException.__reduce__` rebuilds as `cls(*args)`, which fails for the required
        # keyword-only `retryable` and for a subclass with another signature.
        return _rebuild, (type(self), *self.args), self.__dict__


class ListingTimeoutError(ToolSurfaceUnavailableError):
    """A server's tools were not read within `list_timeout_s`. Retryable."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


class TransientFaultError(Exception):
    """A fault its raise site knows a later attempt may not meet, though it is no transport error,
    such as an empty model response.
    """


def _rebuild[E: BaseException](cls: type[E], *args: object) -> E:
    return cls.__new__(cls, *args)


# The server may answer the same call later.
TRANSIENT_MCP_CODES = frozenset({CONNECTION_CLOSED, REQUEST_TIMEOUT})

# fastmcp 4 raises this as a bare `RuntimeError` when the server closed the stream while a call
# waits, and offers no other signal: `Client.is_connected()` stays true and the session task is
# private. `test_surface.py` pins the message against the real client.
_FASTMCP_SESSION_ENDED = "Session task completed unexpectedly"


# The Postgres errors that end the connection, so a later attempt opens a new one.
_POSTGRES_CONNECTION_ENDED = (
    asyncpg.AdminShutdownError,
    asyncpg.CrashShutdownError,
    asyncpg.CannotConnectNowError,
    asyncpg.IdleSessionTimeoutError,
)


# A socket raises these as a plain `OSError` when the network cannot reach the peer.
_NETWORK_DOWN_ERRNOS = frozenset(
    {errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ENETDOWN, errno.EHOSTDOWN}
)


def transient_status(status: int | None) -> bool:
    """Whether an HTTP `status` says to try again later. Any 4xx but 429 repeats for the same
    request.
    """
    return status is not None and (status == httpx2.codes.TOO_MANY_REQUESTS or status >= 500)


# The faults a retry meets again: a certificate that failed verification, a URL no client can send
# to, and a request httpx2 itself refused to write.
_PERMANENT_FAULTS = (
    ssl.SSLCertVerificationError,
    httpx2.UnsupportedProtocol,
    httpx2.LocalProtocolError,
    httpx2.InvalidURL,
)


def permanent_fault(exc: BaseException) -> bool:
    """Whether `exc`, its `__cause__` chain or a member of an exception group among them is a fault
    the next attempt meets again. A transport wraps one in an error that reads as a dropped
    connection. An exception merely raised while another was handled is its own fault.
    """
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        if isinstance(link, _PERMANENT_FAULTS):
            return True
        if isinstance(link, BaseExceptionGroup) and any(
            permanent_fault(member) for member in link.exceptions
        ):
            return True
        seen.add(id(link))
        link = link.__cause__
    return False


def retryable_failure(exc: BaseException) -> bool:
    """Whether a call that failed with `exc`, which its site does not classify further, can succeed
    later: it can unless the cause chain has a permanent fault.
    """
    return not permanent_fault(exc)


def transient(exc: BaseException) -> bool:
    """Whether `exc`, or an exception it was raised from (`__cause__`), is a fault a later attempt
    may not meet.

    An exception merely raised while another was handled is its own fault, such as a bug in an
    `except` block. An exception group is transient only when every exception in it is, so one bug
    among dropped connections still reads as a fault. A permanent fault anywhere in the chain makes
    it not transient. A `ToolSurfaceUnavailableError` states its answer, `retryable`, which is
    final.
    """
    if permanent_fault(exc):
        return False
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        if isinstance(link, ToolSurfaceUnavailableError):
            return link.retryable
        if isinstance(link, BaseExceptionGroup):
            return all(transient(leaf) for leaf in link.exceptions)
        if _transient_link(link):
            return True
        seen.add(id(link))
        link = link.__cause__
    return False


def _transient_link(exc: BaseException) -> bool:
    """Whether `exc` alone is transient. `transient` refuses a permanent fault before this reads the
    link.

    Under the Gemini SDK's transport a peer's reset reads as `ClientPayloadError`. Any other
    `OSError`, such as `FileNotFoundError`, and any other aiohttp error, such as `InvalidURL`, is a
    fault in this code. Any other `DBAPIError` is read by the asyncpg error it was raised from, so a
    connection error under it is transient and a SQL error a fault.
    """
    match exc:
        case (
            genai_errors.APIError(code=status)
            | aiohttp.ClientResponseError(status=status)
            | httpx2.HTTPStatusError(response=httpx2.Response(status_code=status))
        ):
            return transient_status(status)
    if isinstance(exc, sa_exc.DBAPIError):
        return exc.connection_invalidated
    if isinstance(exc, MCPError):
        return exc.error.code in TRANSIENT_MCP_CODES
    if type(exc) is RuntimeError and exc.args == (_FASTMCP_SESSION_ENDED,):
        return True
    if isinstance(exc, OSError) and exc.errno in _NETWORK_DOWN_ERRNOS:
        return True
    return isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            socket.gaierror,
            ssl.SSLError,
            asyncpg.PostgresConnectionError,
            asyncpg.TooManyConnectionsError,
            *_POSTGRES_CONNECTION_ENDED,
            sa_exc.TimeoutError,
            httpx2.TransportError,
            aiohttp.ClientConnectionError,
            aiohttp.ClientPayloadError,
            google_auth_errors.TransportError,
            anyio.ClosedResourceError,
            anyio.BrokenResourceError,
            TransientFaultError,
        ),
    )


# Short deliberately: a surface built without the per-tool deadlines fails loudly on a slow mint
# rather than stretching every call to cover it.
DEFAULT_CALL_TIMEOUT_S = 60.0
DEFAULT_LIST_TIMEOUT_S = 15.0


def tool_schema(server: str, tool: Tool) -> ToolSchema:
    return ToolSchema(
        server=server,
        name=tool.name,
        description=tool.description or "",
        parameters=dict(tool.input_schema),
        output_schema=dict(tool.output_schema) if tool.output_schema else None,
        version=_declared_version(tool),
    )


def _declared_version(tool: Tool) -> str | None:
    fastmcp_meta = (tool.meta or {}).get("fastmcp")
    if not isinstance(fastmcp_meta, Mapping):
        return None
    version = fastmcp_meta.get("version")
    return version if isinstance(version, str) else None


class FixtureSurface:
    """A `ToolSurface` over fixed schemas and canned answers. A tool with no answer in `responses`
    is one whose server cannot be reached.
    """

    def __init__(
        self,
        *,
        schemas: Sequence[ToolSchema],
        responses: Mapping[str, ToolCallResult] | None = None,
    ) -> None:
        self._schemas = list(schemas)
        self._responses = dict(responses or {})

    async def list_tools(self) -> list[ToolSchema]:
        return list(self._schemas)

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        del arguments, on_progress  # a canned answer depends on neither
        if op not in self._responses:
            raise ToolSurfaceUnavailableError(f"no canned answer for {op!r}", retryable=False)
        return self._responses[op]
