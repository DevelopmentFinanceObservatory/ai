"""The `search` tool's Resolver over data-mcp, and the calls and timeouts the child servers share."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any, Literal, NoReturn

from common.mcp.meta_keys import (
    SEARCH_ANSWER_META_KEY,
    SEARCH_CONTEXT_META_KEY,
    SEARCH_SKILL_DESCRIPTIONS_META_KEY,
)
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from common.telemetry.tracing import root_if_span_ended, start_telemetry_flush, turn_call_meta
from data_mcp.search.tool import SearchContext
from data_mcp.server import mcp as data_mcp
from fastmcp import FastMCP
from mcp import MCPError
from mcp.types import REQUEST_TIMEOUT, ErrorData
from presentation_mcp.server import mcp as presentation_mcp

from harness.agents.host.surface import child_executor, studio_deadlines
from harness.pipeline.answer_digest import recorded_answer_digest
from harness.pipeline.contracts import HarnessCode, ResolverError
from harness.pipeline.surface.context import current_caller_turn
from harness.pipeline.surface.parent import CallDeadlines, ChildCaller, ChildCallError, call_child
from harness.pipeline.surface.tool_surface import ProgressCallback
from harness.plan.search.dataset_definition import PartRecords
from harness.settings import Settings

# Whether the attempt left its observation. `_retried` records one the deadline cancels before then
# as `timeout`.
attempt_recorded: ContextVar[bool] = ContextVar("_attempt_recorded", default=False)

# The deadline budget of a retried attempt. A cancel it made is recorded by `_retried` as `timeout`,
# and any other by `_recorded_get_data` as `cancelled`.
attempt_budget: ContextVar[asyncio.Timeout | None] = ContextVar("_attempt_budget", default=None)

# The root for an early mint that ends after the stream segment that offered it.
EARLY_MINT_SPAN_NAME = "turn.early_mint"


# For a frame whose recipe could not be read just now.
DESCRIBE_PENDING_MESSAGE = (
    "Whether this frame follows the latest data could not be worked out just now, so it "
    "was not described. Asking again shortly may work."
)
# For a frame that follows the latest data with no latest period stored.
DESCRIBE_REFUSED_MESSAGE = (
    "The latest period of this frame's series could not be worked out, so it was not "
    "described, and no card can be drawn on it."
)

# For a card stating a relative period whose window could not be read or no stored object states.
WINDOW_PENDING_MESSAGE = (
    "The years this data was fetched for could not be read just now, so a chart counted "
    "from the latest period was not drawn. Asking again shortly may work."
)
WINDOW_UNKNOWN_MESSAGE = (
    "The years this data was fetched for could not be read, so name the chart's periods "
    "outright or fetch the data again."
)

# The read is best effort and sits in front of the write, so it is bounded well inside the write's
# budget.
LINEAGE_READ_BUDGET_S = 2.0

UNKNOWN_SOURCE = "Unknown source"

LICENCE_NOT_STATED = "not stated by the platform"


def _canonical_arguments(arguments: dict[str, Any]) -> str:
    """Leaves out the write token, which is a secret and names nothing about the call."""
    keyed = {key: value for key, value in arguments.items() if key != WRITE_TOKEN_KEY}
    return json.dumps(keyed, sort_keys=True, separators=(",", ":"), default=str)


class _McpTimeoutError(MCPError):
    """A call that hit its deadline. `stream_fatal` reads `timeout_tool` and `timeout_key` by duck
    typing. Two different calls timing out means the service is slow and still worth a wait,
    while the identical call timing out twice means the wait did not help.
    """

    def __init__(self, error: ErrorData, *, tool: str, arguments: dict[str, Any]) -> None:
        super().__init__(code=error.code, message=error.message, data=error.data)
        self.timeout_tool = tool
        self.timeout_key = f"{tool}:{_canonical_arguments(arguments)}"


def _raise_call_tool_error(exc: BaseException, *, tool: str, arguments: dict[str, Any]) -> NoReturn:
    if isinstance(exc, MCPError) and exc.error.code == REQUEST_TIMEOUT:
        raise _McpTimeoutError(exc.error, tool=tool, arguments=arguments) from exc
    raise exc


def record_get_data(
    record: Callable[..., None], *, background: bool, root: str = EARLY_MINT_SPAN_NAME
) -> None:
    """A background call can finish after its stream ended, so its observation goes into a
    short-lived root on the turn's trace and the call starts the flush that exports it.
    """
    if not background:
        record()
        return
    with root_if_span_ended(root) as rooted:
        record(background=True)
    if rooted:
        start_telemetry_flush()


type _ChildName = Literal["data-mcp", "presentation-mcp"]


def _child_server(name: _ChildName) -> FastMCP:
    return data_mcp if name == "data-mcp" else presentation_mcp


class InProcessCalls:
    """Each call is bounded by its tool's deadline. A refusal is the child's whole result."""

    def __init__(self, name: _ChildName, *, deadlines: CallDeadlines) -> None:
        self._executor: ChildCaller = child_executor(_child_server(name))
        self._deadlines = deadlines

    async def call(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        on_progress: ProgressCallback | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Any:
        """Raises `_McpTimeoutError` past the deadline, else what naming the caller raised or the
        MCP client's exception.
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
        # Raised outside the handler, so the exception has no `ChildCallError` as its context.
        if not failed.reached_child:
            raise failed.client_error
        _raise_call_tool_error(failed.client_error, tool=tool, arguments=arguments)


class McpResolver:
    def __init__(self, *, settings: Settings) -> None:
        self._calls = InProcessCalls("data-mcp", deadlines=studio_deadlines(settings=settings))

    async def __call__(
        self,
        *,
        parts: list[dict[str, Any]],
        context: SearchContext | None = None,
        held: PartRecords | None = None,
    ) -> dict[str, Any]:
        """Call data-mcp `search` and digest its `/v2` answer. A success without an answer is
        refused. `context` goes in the request's `_meta`, since outside clients see the tool's
        input schema.
        """
        if not parts:
            # An empty `parts` gets a raw MCP validation failure the caller cannot present.
            raise ResolverError(
                "search needs at least one decomposed part; none were supplied",
                refusal={
                    "code": HarnessCode.NO_SEARCH_PARTS.value,
                    "retry_mode": "do_not_retry",
                    "fix": {"detail": "the question could not be decomposed into search parts"},
                },
            )
        arguments: dict[str, Any] = {"parts": parts}
        meta = (
            {SEARCH_CONTEXT_META_KEY: context.model_dump(mode="json", exclude_none=True)}
            if context is not None
            else None
        )
        result = await self._calls.call("search", arguments, meta=meta)
        if result.is_error:
            refusal = result.structured_content or {}
            raise ResolverError(f"search refused: {refusal}", refusal=refusal)
        # `structuredContent` is the small answer a host may show a model. The `/v2` answer is in
        # `_meta`.
        meta = result.meta or {}
        answer = meta.get(SEARCH_ANSWER_META_KEY)
        if not isinstance(answer, dict):
            raise ResolverError(
                f"search succeeded but carried no answer under _meta[{SEARCH_ANSWER_META_KEY!r}]"
            )
        descriptions = meta.get(SEARCH_SKILL_DESCRIPTIONS_META_KEY)
        try:
            return await recorded_answer_digest(
                answer,
                skill_descriptions=descriptions if isinstance(descriptions, dict) else {},
                request_parts=parts,
                held=held,
            )
        except ValueError as exc:
            raise ResolverError(f"search answered unreadably: {exc}") from exc
