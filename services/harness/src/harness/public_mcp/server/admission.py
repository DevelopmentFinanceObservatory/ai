"""The public parent's admission limits: tool costs, in-flight slots, the call limits and
the external-call budget."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, override

from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import (
    RefusalEnvelope,
    RetryMode,
    internal_error_message,
    log_unexpected_error,
)
from common.mcp.refusal_result import refusal_result
from common.reading.waits import wait_words
from common.service.call_limit import EXTERNAL_CALL_MARGIN_S
from common.service.caller import current_caller
from common.telemetry.tracing import use_request_span
from data_mcp.upstream.deadline import (
    DEADLINE_RETRY_AFTER_S,
    EXTERNAL_CALL_BUDGET,
    CallBudget,
    use_call_budget,
)
from fastmcp.exceptions import ResourceError
from fastmcp.resources.base import Resource, ResourceResult
from fastmcp.server.extensions import ExtensionRequestHandler
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.server.middleware.rate_limiting import TokenBucketRateLimiter
from fastmcp.tools.base import ToolResult
from mcp import types as mt
from mcp.server.context import ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp_types import INTERNAL_ERROR

from harness.public_mcp.catalogue import CHART, MAYBE_STORED
from harness.public_mcp.codes import PublicCode
from harness.settings import Settings

# The logger name is fixed: readers select `/mcp`'s request lines by it.
logger = logging.getLogger("harness.combined_mcp")

# The wait a caller is told before repeating a call the in-flight cap refused. A call
# runs for up to `EXTERNAL_CALL_LIMIT_S`, and most finish within a few seconds.
_IN_FLIGHT_RETRY_AFTER_S = 5.0

# The longest an extension method or a `resources/list` runs. Each makes one Skills
# API GET, which data-mcp does not cache, so this sits well above a slow read and
# well below the call limit. Omitting the token bucket holds because the in-flight
# count and this limit bound the reads a caller can have open, and a host lists once
# per session.
_SKILLS_READ_LIMIT_S = 10.0

# The part of the token bucket one named caller may draw. A connector's users share a few
# provider addresses, so one caller can be many people.
_CALLER_SHARE = 0.5


@dataclass(frozen=True, slots=True)
class AdmissionCost:
    """What one tool call takes from the shared limits before it runs: `slots` of the
    in-flight count, held until it returns, and `tokens` from the token bucket."""

    slots: int = 1
    tokens: int = 1

    def __post_init__(self) -> None:
        if self.slots < 1 or self.tokens < 1:
            raise ValueError(f"an admission cost takes at least one of each, not {self}")


UNIT_COST = AdmissionCost()


@dataclass(frozen=True, slots=True)
class ToolCost:
    """A tool's admission cost: `most`, the most one call to it can take, and `of`,
    which reads a call's cost from the arguments its caller sent, before they are
    validated against the tool's input schema. Without `of`, every call costs `most`.

    `build_public_parent` refuses a cost whose `most` does not fit the shared limits,
    since every call to that tool would be refused. A call `of` prices over `most`
    raises `ValueError`.
    """

    most: AdmissionCost
    of: Callable[[Mapping[str, Any]], AdmissionCost] | None = None

    def __call__(self, arguments: Mapping[str, Any]) -> AdmissionCost:
        if self.of is None:
            return self.most
        cost = self.of(arguments)
        if cost.slots > self.most.slots or cost.tokens > self.most.tokens:
            raise ValueError(f"a call priced {cost} is over its tool's most, {self.most}")
        return cost


# The cost of a tool that runs one piece of work: one slot and one token, whatever the
# arguments.
UNIT_TOOL_COST = ToolCost(most=UNIT_COST)


@dataclass(frozen=True, slots=True)
class PublicLimits:
    """The admission limits the public parent draws from: one in-flight count and one
    token bucket."""

    in_flight: InFlightSlots
    bucket: TokenBucketRateLimiter

    @classmethod
    def from_settings(cls, settings: Settings) -> PublicLimits:
        """Limits sized by `settings`' `combined_mcp_max_in_flight`,
        `combined_mcp_requests_per_s` and `combined_mcp_burst`."""
        return cls(
            in_flight=InFlightSlots(max_in_flight=settings.combined_mcp_max_in_flight),
            bucket=TokenBucketRateLimiter(
                capacity=settings.combined_mcp_burst,
                refill_rate=settings.combined_mcp_requests_per_s,
            ),
        )


def check_costs_fit(costs: Mapping[str, ToolCost], limits: PublicLimits) -> None:
    """Raise `ValueError` naming the first tool in `costs` whose most takes more
    in-flight slots than `limits` holds or more tokens than its bucket holds."""
    max_in_flight = limits.in_flight.max_in_flight
    burst = limits.bucket.capacity
    for tool, cost in costs.items():
        if cost.most.slots > max_in_flight:
            raise ValueError(
                f"tool {tool!r} can take {cost.most.slots} in-flight slots, more than "
                f"combined_mcp_max_in_flight ({max_in_flight}), so it would always be refused"
            )
        if cost.most.tokens > burst:
            raise ValueError(
                f"tool {tool!r} can draw {cost.most.tokens} tokens, more than "
                f"combined_mcp_burst ({burst}), so it would always be refused"
            )


def _cost_of(
    costs: Mapping[str, ToolCost], context: MiddlewareContext[mt.CallToolRequestParams]
) -> AdmissionCost:
    """The admission cost of the call `context` carries."""
    return costs.get(context.message.name, UNIT_TOOL_COST)(context.message.arguments or {})


def refusal(
    *,
    code: PublicCode,
    retry_mode: RetryMode,
    message: str,
    fix: dict[str, Any],
    retry_after_s: float | None = None,
) -> ToolResult:
    """A refusal the parent writes itself, built by
    `common.mcp.refusal_result.refusal_result` as the children's `to_tool_result` build
    theirs, in its public form (`envelope_in_meta`)."""
    return envelope_in_meta(
        refusal_result(
            RefusalEnvelope(
                code=code,
                retry_mode=retry_mode,
                message=message,
                fix=fix,
                retry_after_s=retry_after_s,
            )
        )
    )


def envelope_in_meta(result: ToolResult) -> ToolResult:
    """`result`, a refusal, as a public parent answers it: with no `structuredContent`,
    and its envelope in `_meta` under `REFUSAL_META_KEY`.

    A `structuredContent` holding the envelope, with `code` and `retry_mode`, is merged
    under the entry `_meta` already states, whose keys win: its `code` is the one every
    reader takes. Any other `structuredContent`, such as presentation-mcp's notice view,
    is dropped, and the entry `_meta` states stands alone. The content is kept as it
    is: the refusal's message alone (`common.mcp.refusal.refusal_text`), so a model
    reads only the message."""
    meta = dict(result.meta or {})
    structured = result.structured_content
    if isinstance(structured, Mapping) and "code" in structured and "retry_mode" in structured:
        meta[REFUSAL_META_KEY] = {**structured, **(meta.get(REFUSAL_META_KEY) or {})}
    return ToolResult(content=result.content, meta=meta or None, is_error=True)


def external_deadline_s(call_limit_s: float) -> float:
    """The deadline of a call through the server, which ends `EXTERNAL_CALL_MARGIN_S`
    before `call_limit_s` (half of it for a limit under twice the margin), so the
    refusal of what ran to the deadline reaches the caller before `CallLimit` cancels the
    call. `get_data`'s budget and the chart's default deadline both follow it."""
    return max(call_limit_s - EXTERNAL_CALL_MARGIN_S, call_limit_s / 2)


class ExternalCallBudget(Middleware):
    """Runs each tool call under `EXTERNAL_CALL_BUDGET` with the deadline `deadline_s`,
    which `get_data` reads to size its own. Studio's in-process call keeps the
    direct budget.

    That deadline ends `EXTERNAL_CALL_MARGIN_S` before the call limit, so `get_data`'s
    own refusal at its deadline reaches the caller before `CallLimit` cancels the
    call."""

    def __init__(self, *, deadline_s: float) -> None:
        # The deadline is the server's own, never longer than its limit, so the standard
        # budget's reserves are scaled to fit it (all of them, so the standard deadline
        # keeps the standard reserves). `CallBudget` raises for a deadline no budget fits,
        # when the server is built.
        standard = EXTERNAL_CALL_BUDGET
        assert standard.deadline_s is not None
        scale = deadline_s / standard.deadline_s
        self._budget = CallBudget(
            deadline_s=deadline_s,
            pre_mint_reserve_s=standard.pre_mint_reserve_s * scale,
            post_mint_reserve_s=standard.post_mint_reserve_s * scale,
        )

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        with use_call_budget(self._budget):
            return await call_next(context)


class InFlightSlots:
    """The count of calls running on this instance, out of `max_in_flight`.

    The check and the count's update run on the event loop with no await between
    them, so concurrent calls need no lock. Every public parent in a process holds
    the same one (`PublicLimits`).
    """

    def __init__(self, *, max_in_flight: int) -> None:
        self.max_in_flight = max_in_flight
        self.count = 0

    def fits(self, slots: int = 1) -> bool:
        """Whether `slots` more fit beside the calls running."""
        return self.count + slots <= self.max_in_flight

    def full_prose(self) -> str:
        """The sentence a refusal over the cap opens with."""
        return (
            f"This server is already running as many calls as it runs at once "
            f"({self.max_in_flight})."
        )

    def refused(self, *, retry: str) -> MCPError:
        """The `-32603` a JSON-RPC request over the cap fails with; `retry` opens
        the sentence naming the wait."""
        return MCPError(
            code=INTERNAL_ERROR,
            message=f"rate_limited: {self.full_prose()} {retry} after "
            f"{wait_words(_IN_FLIGHT_RETRY_AFTER_S)}.",
        )

    @contextmanager
    def slot(self, slots: int = 1) -> Generator[None]:
        """Count the block as `slots` calls in flight."""
        self.count += slots
        try:
            yield
        finally:
            self.count -= slots


class InFlightLimit(Middleware):
    """Refuses a tool call whose slots do not fit in `slots`, and a resource read or
    resource listing while it is full.

    The token bucket limits how often calls start; this limits how many run at
    once on this instance. A tool call holds the slots its `ToolCost` in `costs`
    names. Over the cap, a tool call refuses `rate_limited` and a resource read fails
    with a `ResourceError` marked `rate_limited`. A resource listing fails with
    `-32603` marked the same way, as does an extension method, which takes its slot
    through `guard_extension_method`. FastMCP answers any other exception a listing
    raises with fixed text. None waits for a slot, since a queued call would spend
    its own time limit waiting.
    """

    def __init__(self, *, slots: InFlightSlots, costs: Mapping[str, ToolCost]) -> None:
        self._slots = slots
        self._costs = costs

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        slots = _cost_of(self._costs, context).slots
        if not self._slots.fits(slots):
            return refusal(
                code="rate_limited",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
                message=f"{self._slots.full_prose()} Repeat the call unchanged after "
                f"{wait_words(_IN_FLIGHT_RETRY_AFTER_S)}.",
                fix={"max_in_flight": self._slots.max_in_flight},
                retry_after_s=_IN_FLIGHT_RETRY_AFTER_S,
            )
        with self._slots.slot(slots):
            return await call_next(context)

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        if not self._slots.fits():
            raise ResourceError(
                f"rate_limited: {self._slots.full_prose()} Read the resource again after "
                f"{wait_words(_IN_FLIGHT_RETRY_AFTER_S)}."
            )
        with self._slots.slot():
            return await call_next(context)

    @override
    async def on_list_resources(
        self,
        context: MiddlewareContext[mt.ListResourcesRequest],
        call_next: CallNext[mt.ListResourcesRequest, Sequence[Resource]],
    ) -> Sequence[Resource]:
        if not self._slots.fits():
            logger.warning("combined mcp: resources/list refused over the in-flight cap")
            raise self._slots.refused(retry="List the resources again")
        with self._slots.slot():
            return await call_next(context)


def guard_extension_method(
    handler: ExtensionRequestHandler, *, method: str, in_flight: InFlightSlots
) -> ExtensionRequestHandler:
    """`handler` run as middleware runs a resource read: in a request span, in a slot of
    `in_flight`, and within `_SKILLS_READ_LIMIT_S`.

    Over the in-flight cap it fails at once with `-32603`, as does a call the
    limit stops. An exception that is not an `MCPError`, which the handler
    raises with text written for the caller, fails with fixed `internal_error`
    text, and the exception is logged under a trace id.
    """

    async def guarded(ctx: ServerRequestContext[Any, Any], params: Any) -> Any:
        with use_request_span(f"combined mcp {method}"):
            if not in_flight.fits():
                raise in_flight.refused(retry="Repeat the request")
            with in_flight.slot():
                limit = asyncio.timeout(_SKILLS_READ_LIMIT_S)
                try:
                    async with limit:
                        return await handler(ctx, params)
                except MCPError:
                    raise
                except Exception as exc:
                    if isinstance(exc, TimeoutError) and limit.expired():
                        raise _extension_method_stopped(method) from None
                    log_unexpected_error(logger, f"combined mcp: {method}")
                    raise MCPError(
                        code=INTERNAL_ERROR,
                        message="internal_error: " + internal_error_message(subject=method),
                    ) from None

    return guarded


def _extension_method_stopped(method: str) -> MCPError:
    logger.warning("combined mcp: %s stopped at the %gs limit", method, _SKILLS_READ_LIMIT_S)
    return MCPError(
        code=INTERNAL_ERROR,
        message=(
            f"service_unavailable: {method} did not finish within the "
            f"{_SKILLS_READ_LIMIT_S:g} seconds this server allows it, so it was stopped. "
            f"Repeat it after {wait_words(DEADLINE_RETRY_AFTER_S)}."
        ),
    )


class CallerShares:
    """A token bucket for each caller, holding at most `capacity` and refilled at
    `refill_rate`. A bucket that has refilled is the same as none, so it is dropped.
    Nothing here awaits, so concurrent calls need no lock."""

    def __init__(self, *, capacity: float, refill_rate: float) -> None:
        self._capacity = capacity
        self._refill_rate = refill_rate
        self._held: dict[str, float] = {}
        self._refilled_at = time.monotonic()

    def draw(self, caller: str, tokens: int) -> float:
        """Take `tokens` from `caller`'s bucket and return 0, or take none and return the
        seconds until it holds them."""
        self._refill()
        held = self._held.get(caller, self._capacity)
        if held < tokens:
            return (tokens - held) / self._refill_rate
        self._held[caller] = held - tokens
        return 0.0

    def give_back(self, caller: str, tokens: int) -> None:
        """Return the tokens of a call that did not run."""
        if caller in self._held:
            self._held[caller] = min(self._capacity, self._held[caller] + tokens)

    def _refill(self) -> None:
        now = time.monotonic()
        gained = (now - self._refilled_at) * self._refill_rate
        self._refilled_at = now
        self._held = {
            caller: held + gained
            for caller, held in self._held.items()
            if held + gained < self._capacity
        }


class ToolCallRateLimit(Middleware):
    """Draws each tool call's tokens from `bucket`, and refuses a call whose tokens
    the bucket does not hold `rate_limited`. The call draws all of them or none.

    The bucket is shared by every caller on this instance, and a caller the website named
    draws at most `_CALLER_SHARE` of it, or its dearest tool's cost where that is more, so
    no one caller empties it for the others. Only `tools/call`
    draws on it. Initialize, `tools/list`, resource reads and pings pass
    untouched, since a host sends several of them around each tool call, and
    a session DELETE never reaches middleware.
    """

    def __init__(self, *, bucket: TokenBucketRateLimiter, costs: Mapping[str, ToolCost]) -> None:
        self._bucket = bucket
        self._costs = costs
        self._shares = CallerShares(
            capacity=max(
                bucket.capacity * _CALLER_SHARE, *(c.most.tokens for c in costs.values()), 1
            ),
            refill_rate=bucket.refill_rate * _CALLER_SHARE,
        )

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        tokens = _cost_of(self._costs, context).tokens
        caller = current_caller()
        if caller is not None and (wait_s := self._shares.draw(caller, tokens)):
            return self._refused(
                "This server is receiving more calls from you than it accepts from one caller.",
                retry_after_s=max(1.0, wait_s),
            )
        if not await self._bucket.consume(tokens):
            if caller is not None:
                self._shares.give_back(caller, tokens)
            return self._refused(
                "This server is receiving more calls than it accepts across all of its callers.",
                retry_after_s=max(1.0, 1 / self._bucket.refill_rate),
            )
        return await call_next(context)

    @staticmethod
    def _refused(reason: str, *, retry_after_s: float) -> ToolResult:
        return refusal(
            code="rate_limited",
            retry_mode=RetryMode.RETRY_AFTER_DELAY,
            message=f"{reason} Repeat the call unchanged after {wait_words(retry_after_s)}.",
            fix={},
            retry_after_s=retry_after_s,
        )


class CallLimit(Middleware):
    """Cancels a tool call or resource read still running after `limit_s` seconds,
    and a resource listing after `_SKILLS_READ_LIMIT_S`.

    A tool call over the limit refuses `service_unavailable` with
    `retry_after_delay`, naming the tool and the limit, as data-mcp refuses
    work its own deadline left no time for. A resource read over it fails with
    a `ResourceError` marked `service_unavailable`, and a listing with `-32603`
    marked the same way.

    A listing's one slow part is data-mcp's read of the skill catalogue, the
    same Skills API read an extension method makes, so it shares that
    method's limit and stays well inside the upstream client's 120 s retry budget.

    Cancelling unwinds the call. The upstream client's connection pool closes
    the connection a cancelled request held, and a `get_data` version build
    dfo-apis started keeps running there as a job. Work a tool handed to
    a thread runs to its end, and its result is dropped.
    """

    def __init__(self, *, limit_s: float) -> None:
        self._limit_s = limit_s

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        result = await self._within_limit(call_next(context))
        if not isinstance(result, _Stopped):
            return result
        name = context.message.name
        logger.warning("combined mcp: tool %s stopped at the %gs call limit", name, self._limit_s)
        return refusal(
            code="service_unavailable",
            retry_mode=RetryMode.RETRY_AFTER_DELAY,
            message=(
                f"{name} did not finish within the {self._limit_s:g} seconds this server allows "
                f"a call, so the call was stopped. Repeat it unchanged after "
                f"{wait_words(DEADLINE_RETRY_AFTER_S)}."
                # The limit can stop a chart after it sent its write.
                + (f" {MAYBE_STORED}" if name == CHART else "")
            ),
            fix={"tool": name, "limit_s": self._limit_s},
            retry_after_s=DEADLINE_RETRY_AFTER_S,
        )

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        result = await self._within_limit(call_next(context))
        if not isinstance(result, _Stopped):
            return result
        logger.warning("combined mcp: resource read stopped at the %gs call limit", self._limit_s)
        raise ResourceError(
            f"service_unavailable: reading this resource did not finish within the "
            f"{self._limit_s:g} seconds this server allows a request, so it was stopped. Read it "
            f"again after {wait_words(DEADLINE_RETRY_AFTER_S)}."
        )

    @override
    async def on_list_resources(
        self,
        context: MiddlewareContext[mt.ListResourcesRequest],
        call_next: CallNext[mt.ListResourcesRequest, Sequence[Resource]],
    ) -> Sequence[Resource]:
        result = await self._within_limit(call_next(context), limit_s=_SKILLS_READ_LIMIT_S)
        if not isinstance(result, _Stopped):
            return result
        logger.warning(
            "combined mcp: resources/list stopped at the %gs limit", _SKILLS_READ_LIMIT_S
        )
        raise MCPError(
            code=INTERNAL_ERROR,
            message=f"service_unavailable: listing resources did not finish within the "
            f"{_SKILLS_READ_LIMIT_S:g} seconds this server allows it, so it was stopped. List them "
            f"again after {wait_words(DEADLINE_RETRY_AFTER_S)}.",
        )

    async def _within_limit[T](
        self, call: Awaitable[T], *, limit_s: float | None = None
    ) -> T | _Stopped:
        """`call`'s result, or `_Stopped` when the limit cancelled it. `limit_s`
        defaults to this middleware's call limit.

        A `TimeoutError` the call raised itself, rather than the limit's, is
        re-raised.
        """
        timeout = asyncio.timeout(self._limit_s if limit_s is None else limit_s)
        try:
            async with timeout:
                return await call
        except TimeoutError:
            if not timeout.expired():
                raise
        return _Stopped()


class _Stopped:
    """What `CallLimit._within_limit` returns for a call the limit cancelled."""
