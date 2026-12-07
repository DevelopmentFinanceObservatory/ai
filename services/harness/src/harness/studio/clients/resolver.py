"""`McpResolver`, the `search` tool's Resolver over data-mcp, and the in-process calls and timeouts the child servers share."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any, Literal, NoReturn

from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from common.telemetry.tracing import root_if_span_ended, start_telemetry_flush, turn_call_meta
from data_mcp.search.result import (
    SEARCH_CONTEXT_META_KEY,
    SEARCH_DOCUMENTS_META_KEY,
    SEARCH_ENVELOPE_META_KEY,
    SEARCH_REFUSED_META_KEY,
)
from data_mcp.search.tool import SearchContext
from data_mcp.server import mcp as data_mcp
from fastmcp import FastMCP
from mcp import MCPError
from mcp.types import REQUEST_TIMEOUT, ErrorData
from presentation_mcp.server import mcp as presentation_mcp

from harness.agents.host.surface import studio_deadlines
from harness.pipeline.contracts import HarnessCode, ResolverError, resolver_digest
from harness.pipeline.surface.context import current_caller_turn
from harness.pipeline.surface.parent import CallDeadlines, ChildCaller, ChildCallError, call_child
from harness.pipeline.surface.tool_surface import ProgressCallback
from harness.pipeline.surface.vouched import vouched_executor
from harness.settings import Settings

# Whether the `get_data` attempt `_retried` is running under its deadline has
# left its `dfo.tool_result` observation; `_recorded_get_data` sets it once it
# has. An attempt the deadline cancels before then is recorded as `timeout` by
# `_retried`.
attempt_recorded: ContextVar[bool] = ContextVar("_attempt_recorded", default=False)

# The deadline budget `_retried` runs a retried attempt under, or `None` for a
# first attempt. A cancel that budget made is the attempt's `timeout`, which
# `_retried` records; `_recorded_get_data` records any other cancel as
# `cancelled`.
attempt_budget: ContextVar[asyncio.Timeout | None] = ContextVar("_attempt_budget", default=None)

# The root an early mint's `dfo.tool_result` goes into when the mint ends after
# the segment of the stream that offered it (`record_get_data`).
EARLY_MINT_SPAN_NAME = "turn.early_mint"


# A `describe_frame` whose frame's recipe could not be read just now.
DESCRIBE_PENDING_MESSAGE = (
    "Whether this frame follows the latest data could not be worked out just now, so it "
    "was not described. Asking again shortly may work."
)
# A `describe_frame` whose frame follows the latest data with no latest period stored.
DESCRIBE_REFUSED_MESSAGE = (
    "The latest period of this frame's series could not be worked out, so it was not "
    "described, and no card can be drawn on it."
)

# A card stating a relative period whose frame's window could not be read just now
# (`RollingCards.window`), and one whose window no stored object states.
WINDOW_PENDING_MESSAGE = (
    "The years this data was fetched for could not be read just now, so a chart counted "
    "from the latest period was not drawn. Asking again shortly may work."
)
WINDOW_UNKNOWN_MESSAGE = (
    "The years this data was fetched for could not be read, so name the chart's periods "
    "outright or fetch the data again."
)

# The longest one read of a card's stored lineage may take
# (`McpExecutor._read_card_lineage`). The read is best effort and sits in front
# of the write, so it is bounded on its own, well inside the write's budget.
LINEAGE_READ_BUDGET_S = 2.0

# The source the card names when neither the manifest nor the chart names one.
UNKNOWN_SOURCE = "Unknown source"

# The licence a card's source states when its manifest citation carries none.
LICENCE_NOT_STATED = "not stated by the platform"

# The last line of the content block presentation-mcp appends to a create's
# text, the same token as the structured content's `WRITE_TOKEN_KEY`.
_WRITE_TOKEN_LINE = re.compile(rf"{WRITE_TOKEN_KEY}: \S+\s*$")


def without_write_token_text(content: list[Any]) -> list[Any]:
    """`content` without the text block that carries a create's write token
    on its last line, so no summary or refusal text read from the content
    can repeat the token."""
    return [
        block for block in content if not _WRITE_TOKEN_LINE.search(getattr(block, "text", "") or "")
    ]


def _canonical_arguments(arguments: dict[str, Any]) -> str:
    """A stable string for "the same call again": sorted keys, no
    whitespace, and no write token, which is a secret and names nothing
    about the call. Good enough to key a repeat-timeout memory by, not
    meant to be read back."""
    keyed = {key: value for key, value in arguments.items() if key != WRITE_TOKEN_KEY}
    return json.dumps(keyed, sort_keys=True, separators=(",", ":"), default=str)


class _McpTimeoutError(MCPError):
    """`MCPError` re-raised with which tool hit its pinned deadline, and a
    key identifying the call itself (tool + its own arguments).
    `harness.studio.translate.fatal.stream_fatal` reads `timeout_tool`/
    `timeout_key` (duck typed, the same way it reads
    `ResolverError`/`PlanInvalidError`'s `.refusal`) to tell a timeout apart
    from an unclassifiable crash and to remember, per conversation, whether
    the SAME call has timed out before -- two different `search` calls
    timing out is evidence the service itself is slow, still worth a wait;
    the identical call timing out twice means the wait already didn't help."""

    def __init__(self, error: ErrorData, *, tool: str, arguments: dict[str, Any]) -> None:
        super().__init__(code=error.code, message=error.message, data=error.data)
        self.timeout_tool = tool
        self.timeout_key = f"{tool}:{_canonical_arguments(arguments)}"


def _raise_call_tool_error(exc: BaseException, *, tool: str, arguments: dict[str, Any]) -> NoReturn:
    """Raise what a call of `tool` with `arguments` raises for `exc`, the MCP
    client's exception for how the call ended
    (`harness.pipeline.surface.parent.ChildCallError.client_error`): `_McpTimeoutError`
    for an `MCPError` with the `REQUEST_TIMEOUT` code, and `exc` itself
    otherwise."""
    if isinstance(exc, MCPError) and exc.error.code == REQUEST_TIMEOUT:
        raise _McpTimeoutError(exc.error, tool=tool, arguments=arguments) from exc
    raise exc


def record_get_data(record: Callable[..., None], *, background: bool) -> None:
    """Add a `get_data` call's `dfo.tool_result` with `record`. A background
    call (an early mint) can finish after the stream that offered it ended
    its segment, so its observation goes into a short-lived root on the
    turn's trace (`common.telemetry.tracing.root_if_span_ended`), and no flush of
    that stream is left to export it. The call starts a flush and does not
    wait for it (`start_telemetry_flush`). A mint that ends while its
    response waits for it (`harness.pipeline.early_mint.EarlyMints.settle`) then
    finishes inside that wait, whose own flush exports it."""
    if not background:
        record()
        return
    with root_if_span_ended(EARLY_MINT_SPAN_NAME) as rooted:
        record(background=True)
    if rooted:
        start_telemetry_flush()


# A child server this module calls: data-mcp (`search`, `get_data`) or
# presentation-mcp (`describe_frame`, `write_component`, `describe_component`).
type _ChildName = Literal["data-mcp", "presentation-mcp"]


def _child_server(name: _ChildName) -> FastMCP:
    """The child server `harness.server.create_app` runs as `name`."""
    return data_mcp if name == "data-mcp" else presentation_mcp


class InProcessCalls:
    """Calls one child server's tools in process (`harness.pipeline.surface.parent.call_child`):
    each bounded by its tool's deadline
    (`CallDeadlines.call_timeout_s`), named for the current conversation turn
    (`current_caller_turn`), its `_meta` the turn's Langfuse session plus the
    call's own, and a call past its deadline raised as `_McpTimeoutError`. A
    refusal is the child's whole result."""

    def __init__(self, name: _ChildName, *, deadlines: CallDeadlines) -> None:
        self._executor: ChildCaller = vouched_executor(_child_server(name))
        self._deadlines = deadlines

    async def call(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        on_progress: ProgressCallback | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Any:
        """Run `tool` with `arguments` on the child; `on_progress` hears its
        progress and `meta` joins the request's `_meta` beside the turn's session.

        Raises:
            What naming the caller raised, or the MCP client's exception for how
            the call ended (`ChildCallError.client_error`), as
            `_raise_call_tool_error` raises it.
        """
        try:
            return await call_child(
                self._executor,
                tool=tool,
                arguments=arguments,
                timeout_s=self._deadlines.call_timeout_s(tool),
                caller=current_caller_turn,
                meta={**turn_call_meta(), **(meta or {})},
                on_progress=on_progress,
            )
        except ChildCallError as exc:
            failed = exc
        # Raised outside the handler, so no `ChildCallError` rides along as the
        # context of what the call raises.
        if not failed.reached_child:
            raise failed.client_error
        _raise_call_tool_error(failed.client_error, tool=tool, arguments=arguments)


class McpResolver:
    """data-mcp `search` behind the `search` tool's `Resolver` protocol
    (`harness.tools.search`)."""

    def __init__(self, *, settings: Settings) -> None:
        self._calls = InProcessCalls("data-mcp", deadlines=studio_deadlines(settings=settings))

    async def __call__(
        self,
        *,
        question: str | None,
        parts: list[dict[str, Any]],
        raw_text: bool = False,
        context: SearchContext | None = None,
    ) -> dict[str, Any]:
        """Call data-mcp `search` and digest the envelope it returns.

        A raw-text search (`raw_text`) sends `question` alone, for Search to
        read itself. A parsed search sends `parts`, and `question`, when set,
        beside them as `raw_query`, which Search echoes and does not read.

        `context` rides in the request's `_meta` under
        `SEARCH_CONTEXT_META_KEY`, where data-mcp reads it and the tool's
        input schema, which outside clients see, does not name it.
        """
        if raw_text:
            # The orchestrator's `text` search: Search reads `question` itself
            # through its raw-text door, so no decomposition is sent.
            arguments: dict[str, Any] = {"raw_query": question}
        elif not parts:
            # Refused here rather than sending `search` an empty `parts`, which
            # the tool's own schema rejects with a raw MCP validation failure
            # the caller cannot present.
            raise ResolverError(
                "search needs at least one decomposed part; none were supplied",
                refusal={
                    "code": HarnessCode.NO_SEARCH_PARTS.value,
                    "retry_mode": "do_not_retry",
                    "fix": {"detail": "the question could not be decomposed into search parts"},
                },
            )
        else:
            arguments = {"parts": parts}
            if question is not None:
                arguments["raw_query"] = question
        meta = (
            {SEARCH_CONTEXT_META_KEY: context.model_dump(mode="json", exclude_none=True)}
            if context is not None
            else None
        )
        result = await self._calls.call("search", arguments, meta=meta)
        if result.is_error:
            refusal = result.structured_content or {}
            raise ResolverError(f"search refused: {refusal}", refusal=refusal)
        # `structuredContent` is the small answer a host may show a model.
        # The upstream envelope this reads rides in `_meta`.
        envelope = (result.meta or {}).get(SEARCH_ENVELOPE_META_KEY)
        if not isinstance(envelope, dict):
            raise ResolverError(
                f"search succeeded but carried no envelope under _meta[{SEARCH_ENVELOPE_META_KEY!r}]"
            )
        documents = (result.meta or {}).get(SEARCH_DOCUMENTS_META_KEY)
        refused = (result.meta or {}).get(SEARCH_REFUSED_META_KEY)
        return resolver_digest(
            envelope,
            documents=documents if isinstance(documents, Mapping) else None,
            refused=refused if isinstance(refused, Mapping) else None,
        )
