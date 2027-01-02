"""Async HTTP client for the apis surfaces. The retry budget is wall-clock and covers all attempts
of one call together.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import replace
from typing import Any, Self

import httpx2
from common.apis.auth import ApisAuthError, AuthProvider
from common.apis.client import live_refresh_headers
from common.apis.errors import LiveApisError, LiveApisNotConfigured
from common.apis.guard import native_request_guard
from common.apis.parsers import transient_status
from common.apis.v2_problem import read_v2_problem
from common.http import default_sleep, retry_pause_s, stated_wait_s
from common.service.call_limit import CallDeadline
from common.service.caller import vouched_caller_headers
from common.service.logging import JSON_FIELDS
from opentelemetry import trace

from data_mcp.settings import Settings
from data_mcp.upstream.errors import (
    UpstreamAuthUnavailable,
    UpstreamError,
    UpstreamNotConfigured,
    UpstreamSurfaceUnavailable,
    UpstreamTransportError,
    v2_upstream_error,
)

logger = logging.getLogger(__name__)
# A fixed scope name, so spans keep one instrumentation scope when the module moves.
tracer = trace.get_tracer("data_mcp.client")

# Suffixes of the `httpcore` trace events, over HTTP/1.1 or HTTP/2. Once the body's write has begun
# apis may receive all of it, whether or not the write reports `.complete`. A pooled connection that
# is reused reports no `connection.` events.
_BODY_WRITE_EVENTS = ("send_request_body.started", "send_request_body.complete")
_RESPONSE_HEADERS_EVENT = "receive_response_headers.complete"
_CONNECTION_EVENT_PREFIX = "connection."

# How an attempt ends when the far end closed the connection, as apis may have closed a pooled one
# while it sat idle.
_CONNECTION_DROPPED_ERRORS = (httpx2.ReadError, httpx2.RemoteProtocolError)

BODY_UNANSWERED_EVENT = "upstream.body_unanswered"


class _AttemptTrace:
    """Calls `on_sent` once, when the request body's write begins."""

    def __init__(self, on_sent: Callable[[], None] | None) -> None:
        self._on_sent = on_sent
        self.reused_connection = True
        self.body_sent = False
        self.headers_received = False

    async def __call__(self, event: str, _info: dict[str, Any]) -> None:
        if event.startswith(_CONNECTION_EVENT_PREFIX):
            self.reused_connection = False
        elif event.endswith(_BODY_WRITE_EVENTS):
            if not self.body_sent:
                self.body_sent = True
                if self._on_sent is not None:
                    self._on_sent()
        elif event.endswith(_RESPONSE_HEADERS_EVENT):
            self.headers_received = True


def _log_body_unanswered(
    *, method: str, route: str, attempt: _AttemptTrace, error: Exception
) -> None:
    """On a reused pooled connection apis may have received nothing, yet the caller counts the body
    as sent (`on_sent`).
    """
    logger.warning(
        "%s method=%s route=%s reused_connection=%s error=%s",
        BODY_UNANSWERED_EVENT,
        method,
        route,
        attempt.reused_connection,
        type(error).__name__,
        extra={
            JSON_FIELDS: {
                "event": BODY_UNANSWERED_EVENT,
                "method": method,
                "route": route,
                "reused_connection": attempt.reused_connection,
                "error": type(error).__name__,
            }
        },
    )


GRAPH_V2_PREFIX = "/v2/graph"
# apis' first-party routes, which take the live-refresh principal.
INTERNAL_PREFIX = "/internal/"
INTERNAL_GRAPH_PREFIX = f"{INTERNAL_PREFIX}graph"

# A 404 on these control paths identifies an unmounted Graph surface.
_GRAPH_SURFACE_PROBES = {
    GRAPH_V2_PREFIX: "/v2",
    INTERNAL_GRAPH_PREFIX: f"{GRAPH_V2_PREFIX}/node",
}


# The refusal of `upstream_version_changed` asks the caller for the whole request again after a
# wait.
NON_RETRYABLE_CODES = frozenset({"upstream_version_changed"})

# A 500 and a 429 of a `/v2` route also state `retry`, and are left to the caller with the wait they
# name.
_V2_RETRIED_STATUSES = frozenset({502, 503, 504})

# Bounds what is kept on the error. The body is parsed in full.
_ERROR_BODY_CAP_BYTES = 64 * 1024

# The probe runs after the retry loop, outside `upstream_retry_budget_s`.
_PROBE_TIMEOUT_S = 5.0

# apis' parsed door serves SSE or a buffered body from one route, chosen by `Accept`. httpx2 merges
# a per-request header over this default.
DEFAULT_ACCEPT_HEADER = "application/json"

CLIENT_LABEL = "dfo-data-mcp/2"
"""dfo-apis logs the `X-DFO-Client` on each delivery line, which tells a `get_data` from a
`run_steps` that asks for a version of the same dataset.
"""

SleepFn = Callable[[float], Awaitable[None]]


def _time_left(budget: CallDeadline, deadline: CallDeadline | None) -> float:
    if deadline is None:
        return budget.remaining()
    return min(budget.remaining(), deadline.remaining())


def _spent_limit(budget: CallDeadline, deadline: CallDeadline | None, budget_s: float) -> str:
    if deadline is not None and deadline.remaining() <= budget.remaining():
        return "the call deadline"
    return f"the call's {budget_s:.1f}s retry budget"


def is_retryable(error: UpstreamError) -> bool:
    """Any caller that repeats a request itself must use this test."""
    if isinstance(error, UpstreamTransportError):
        return True
    if error.action is not None:
        return error.retryable and error.status in _V2_RETRIED_STATUSES
    if error.code in NON_RETRYABLE_CODES:
        return False
    # A 4xx problem describes the request, so repeating it reproduces it. 501
    # `capability_unavailable` falls to the `retryable` check.
    if error.code is not None and error.status is not None and error.status < 500:
        return False
    return error.retryable


class UpstreamClient:
    def __init__(
        self,
        *,
        settings: Settings,
        auth: AuthProvider | None = None,
        sleep: SleepFn = default_sleep,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        """`auth` is called once per call rather than per attempt, and the surface probe sends its
        headers too. Without `auth`, no credential is sent. Tests replace `sleep` and
        `transport`.
        """
        self._retry_budget_s = settings.upstream_retry_budget_s
        self._max_attempts = settings.upstream_max_attempts
        self._backoff_base_s = settings.upstream_backoff_base_s
        self._read_timeout_s = settings.upstream_read_timeout_s
        self._connect_timeout_s = settings.upstream_connect_timeout_s
        self._auth = auth
        self._sleep = sleep
        self._public_origin = settings.dfo_site_origin
        self._caller_principal = (
            None
            if settings.dfo_caller_principal is None
            else settings.dfo_caller_principal.get_secret_value()
        )
        self._live_refresh_principal = (
            None
            if settings.live_refresh_principal is None
            else settings.live_refresh_principal.get_secret_value()
        )
        self._surface_probes = dict(_GRAPH_SURFACE_PROBES)
        self._client = httpx2.AsyncClient(
            base_url=settings.dfo_apis_url,
            timeout=httpx2.Timeout(
                settings.upstream_connect_timeout_s, read=settings.upstream_read_timeout_s
            ),
            transport=transport,
            headers={"Accept": DEFAULT_ACCEPT_HEADER, "X-DFO-Client": CLIENT_LABEL},
            event_hooks={"request": [self._guard_request]},
        )
        # Prefix to whether apis has that surface unmounted. Absent means unprobed.
        self._surface_missing: dict[str, bool] = {}
        self._probe_lock = asyncio.Lock()
        self._probe_epoch = 0

    async def _guard_request(self, request: httpx2.Request) -> None:
        await native_request_guard(request)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    @property
    def read_timeout_s(self) -> float:
        return self._read_timeout_s

    def public_url(self, link: str) -> str:
        """`link`, a root-relative apis path, as a caller outside this service reaches it: on
        `Settings.dfo_site_origin`, the website that proxies apis' paths, else on the apis
        origin.
        """
        base = self._client.base_url if self._public_origin is None else self._public_origin
        return str(httpx2.URL(base).join(link))

    def caller_headers(
        self, *, caller_required: bool = False, path: str | None = None
    ) -> dict[str, str]:
        """The headers that name the current request's caller to dfo-apis.

        Shared work, such as a series-statistics fetch, names no caller. It gets no header on a
        `/v2` path or a `caller_required` call, which count an allowance against the caller named.
        With no headers, dfo-apis counts the call against this service.
        """
        return vouched_caller_headers(
            self._caller_principal, caller_required=caller_required, path=path
        )

    async def request(
        self,
        method: str,
        path: str,
        *,
        route: str,
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        retry: bool = True,
        deadline: CallDeadline | None = None,
        headers: Mapping[str, str] | None = None,
        on_sent: Callable[[], None] | None = None,
        caller_required: bool = False,
        redirects: bool = False,
    ) -> httpx2.Response:
        """Issue one apis call, retried within a wall-clock budget.

        `route` is the path template, which bounds span cardinality. Pass `retry=False` for a
        request apis may keep running after a timeout. `deadline` cuts every attempt, the retry
        budget and the probe. `on_sent` is called once per attempt as the body's write begins, since
        apis may receive the whole body from then on. `redirects` returns a 3xx with `Location`
        unfollowed, which otherwise raises.

        Raises `UpstreamError`, whose subclasses tell a call never sent, one that got no response,
        and an unmounted surface from a refusal.
        """
        attempt_timeout = timeout if timeout is not None else self._read_timeout_s
        internal = path.startswith(INTERNAL_PREFIX)
        try:
            auth = dict(await self._auth()) if self._auth else {}
        except ApisAuthError as exc:
            raise UpstreamAuthUnavailable(detail=f"no dfo-apis ID token: {exc}") from exc
        try:
            proof = (
                live_refresh_headers(auth, principal=self._live_refresh_principal)
                if internal
                else {}
            )
        except LiveApisNotConfigured as exc:
            logger.error("%s %s was not sent: %s", method, route, exc)
            raise UpstreamNotConfigured from exc
        sent_headers = {
            **(headers or {}),
            **self.caller_headers(caller_required=caller_required, path=path),
            **auth,
            **proof,
        }
        # The budget bounds retrying, so an attempt whose asked timeout exceeds it still gets that
        # timeout.
        call_budget_s = max(self._retry_budget_s, attempt_timeout)

        with tracer.start_as_current_span(
            "upstream.request",
            attributes={"http.request.method": method, "url.template": route},
        ) as call_span:
            start = time.monotonic()
            budget = CallDeadline(expires_at=start + call_budget_s)
            attempt = 0
            result: UpstreamError | None = None

            while True:
                remaining = _time_left(budget, deadline)
                if remaining <= 0:
                    break
                attempt += 1
                with tracer.start_as_current_span(
                    "upstream.attempt",
                    attributes={"http.request.resend_count": attempt - 1},
                ) as attempt_span:
                    try:
                        async with asyncio.timeout(remaining):
                            attempted = await self._attempt(
                                method,
                                path,
                                route=route,
                                json=json,
                                params=params,
                                headers=sent_headers,
                                timeout=min(attempt_timeout, remaining),
                                on_sent=on_sent,
                                redirects=redirects,
                            )
                    except TimeoutError:
                        # `asyncio.timeout` bounds the whole attempt, so one that keeps trickling
                        # bytes cannot outlive the budget. Its `TimeoutError` is the builtin,
                        # distinct from `httpx2.TimeoutException`.
                        limit = _spent_limit(budget, deadline, call_budget_s)
                        attempted = UpstreamTransportError(detail=f"attempt exceeded {limit}")
                    if isinstance(attempted, httpx2.Response):
                        attempt_span.set_attribute(
                            "http.response.status_code", attempted.status_code
                        )
                        call_span.set_attribute("http.response.status_code", attempted.status_code)
                        call_span.set_attribute("http.request.resend_count", attempt - 1)
                        return attempted
                    result = attempted
                    if result.status is not None:
                        attempt_span.set_attribute("http.response.status_code", result.status)

                should_retry = (
                    self._should_retry(result, retry=retry) and attempt < self._max_attempts
                )
                backoff = 0.0
                if should_retry:
                    # A `/v2` problem, and an answer with no problem document, name the wait their
                    # repeat needs.
                    pause = retry_pause_s(
                        attempt=attempt,
                        base_s=self._backoff_base_s,
                        stated_s=(
                            result.retry_after_s
                            if result.action is not None or result.code is None
                            else None
                        ),
                    )
                    if pause is None or pause >= _time_left(budget, deadline):
                        should_retry = False
                    else:
                        backoff = pause

                if not should_retry:
                    break
                await self._sleep(backoff)

            if result is None:
                # Only on a zero or negative budget, or a deadline already passed.
                limit = _spent_limit(budget, deadline, call_budget_s)
                result = UpstreamTransportError(detail=f"{limit} expired before any attempt")
            call_span.set_attribute("http.request.resend_count", attempt - 1)
            if result.status is not None:
                call_span.set_attribute("http.response.status_code", result.status)
            # The wait of a `retry_after_delay` refusal is derived from these.
            result.attempts = attempt
            result.elapsed_s = time.monotonic() - start
            raise await self._translate_gated_surface_404(
                path, result, headers=auth, deadline=deadline
            )

    async def _attempt(
        self,
        method: str,
        path: str,
        *,
        route: str,
        json: Any | None,
        params: Mapping[str, Any] | None,
        headers: Mapping[str, str],
        timeout: float,
        on_sent: Callable[[], None] | None = None,
        redirects: bool = False,
    ) -> httpx2.Response | UpstreamError:
        """Transport errors and non-2xx responses are returned, so the retry loop decides what to do
        with them.
        """
        attempt_trace = _AttemptTrace(on_sent)
        try:
            response = await self._client.request(
                method,
                path,
                json=json,
                params=params,
                headers=headers,
                timeout=self._attempt_timeout(timeout),
                extensions={"trace": attempt_trace},
            )
        except LiveApisError as exc:
            return UpstreamError(status=exc.status, code=exc.code, detail=exc.detail)
        except httpx2.TransportError as exc:
            if (
                on_sent is not None
                and isinstance(exc, _CONNECTION_DROPPED_ERRORS)
                and attempt_trace.body_sent
                and not attempt_trace.headers_received
            ):
                _log_body_unanswered(method=method, route=route, attempt=attempt_trace, error=exc)
            return UpstreamTransportError(detail=str(exc))
        if response.is_success or (redirects and response.is_redirect):
            return response
        return self._to_upstream_error(response)

    def _attempt_timeout(self, read: float) -> httpx2.Timeout:
        """`httpx2` expands a bare float into all four deadlines, which would discard
        `upstream_connect_timeout_s` and leave an unreachable apis hanging a full read timeout
        per attempt.
        """
        return httpx2.Timeout(self._connect_timeout_s, read=read)

    def _to_upstream_error(self, response: httpx2.Response) -> UpstreamError:
        """`code` is only ever the problem's `code`, and `None` for a body that is no problem
        document, which is read by its status and `Retry-After`. A `cause` member lands in
        `extensions`.
        """
        # Parse in full, cap only what is kept. Capping first truncates an oversized problem
        # mid-JSON and loses the `code`.
        body = response.content[:_ERROR_BODY_CAP_BYTES]
        v2 = read_v2_problem(
            response.content,
            status=response.status_code,
            retry_after=response.headers.get("Retry-After"),
        )
        if v2 is not None:
            if len(response.content) > _ERROR_BODY_CAP_BYTES:
                v2 = replace(v2, document={})
            return v2_upstream_error(v2, body=body)
        return UpstreamError(
            status=response.status_code,
            code=None,
            retryable=transient_status(response.status_code),
            body=body,
            retry_after_s=stated_wait_s(response.headers),
        )

    def _should_retry(self, error: UpstreamError, *, retry: bool) -> bool:
        return retry and is_retryable(error)

    async def _translate_gated_surface_404(
        self,
        path: str,
        error: UpstreamError,
        *,
        headers: Mapping[str, str],
        deadline: CallDeadline | None,
    ) -> UpstreamError:
        """Separate an unmounted surface from a genuine "no such id" refusal, which both answer
        `not_found`, `retryable: false`.

        `headers` has the call's auth headers: an unauthenticated probe would answer 401 and read as
        "the surface is fine". A probe that fails, or that `deadline` leaves no time for, returns
        the original error untouched.
        """
        if error.code != "not_found":
            return error
        prefix = next((p for p in self._surface_probes if path.startswith(p)), None)
        if prefix is None:
            return error
        if prefix not in self._surface_missing:
            if deadline is None:
                await self._probe_surface(prefix, headers=headers, timeout_s=_PROBE_TIMEOUT_S)
            elif (time_left := deadline.remaining()) > 0:
                with suppress(TimeoutError):
                    async with asyncio.timeout(time_left):
                        await self._probe_surface(
                            prefix, headers=headers, timeout_s=min(_PROBE_TIMEOUT_S, time_left)
                        )
        if not self._surface_missing.get(prefix):
            return error
        return UpstreamSurfaceUnavailable(
            prefix=prefix,
            probe_path=self._surface_probes[prefix],
            trace_id=error.trace_id,
            attempts=error.attempts,
            elapsed_s=error.elapsed_s,
        )

    async def _probe_surface(
        self, prefix: str, *, headers: Mapping[str, str], timeout_s: float
    ) -> None:
        """Probe `prefix` once at a time, caching only a conclusive verdict.

        The lock stops concurrent callers each firing a probe, and the epoch stops them firing one
        in turn once the first is inconclusive. Recording "present" off a 401 would disable the
        diagnosis for the client's lifetime. A probe cancelled by its caller's deadline is
        inconclusive and still closes the wave.
        """
        epoch = self._probe_epoch
        async with self._probe_lock:
            if prefix in self._surface_missing:
                return
            if self._probe_epoch != epoch:
                return
            try:
                probe = await self._client.get(
                    self._surface_probes[prefix],
                    headers=headers,
                    timeout=self._attempt_timeout(timeout_s),
                )
            except (httpx2.TransportError, LiveApisError):
                logger.debug("%s surface probe failed; leaving the refusal as it arrived", prefix)
                return
            finally:
                self._probe_epoch += 1
            if probe.status_code == 404:
                self._surface_missing[prefix] = True
            elif probe.is_success:
                self._surface_missing[prefix] = False
