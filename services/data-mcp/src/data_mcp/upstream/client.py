"""Async HTTP client for the apis surfaces.

One `httpx2.AsyncClient` behind a retry loop bounded by wall-clock, problem-body
parsing that keeps a refusal's `code` intact for #26, a span per call, and a
lazy probe that separates an unmounted surface from a missing id.

The retry budget is wall-clock and covers all attempts of one call together.
A caller's `CallDeadline` shortens it and bounds the probe as well.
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
from common.apis.auth import ApisAuthError, AuthProvider, service_token_headers
from common.apis.client import live_refresh_headers
from common.apis.errors import LiveApisError, LiveApisNotConfigured
from common.apis.guard import native_request_guard
from common.apis.parsers import transient_status
from common.apis.v2_problem import read_v2_problem
from common.http import default_sleep, parse_problem_json, retry_pause_s, stated_wait_s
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
# A fixed scope name, independent of this module's path, so spans keep one
# instrumentation scope when the module moves.
tracer = trace.get_tracer("data_mcp.client")

# Suffixes of the `httpcore` trace events, over HTTP/1.1 (`http11.`) or HTTP/2
# (`http2.`), that mark a request body's write begun and ended and the response headers
# read. Once the write has begun, bytes of the body may be in the socket and apis may
# receive all of it, whether or not the write then reports `.complete`: a cancellation
# or timeout in between leaves that unknown. A connection the attempt opens itself
# reports `connection.` events first (`connect_tcp`, `start_tls`); a pooled connection
# it reuses reports none.
_BODY_WRITE_EVENTS = ("send_request_body.started", "send_request_body.complete")
_RESPONSE_HEADERS_EVENT = "receive_response_headers.complete"
_CONNECTION_EVENT_PREFIX = "connection."

# The failures by which a connection the far end closed ends an attempt, as a pooled
# keep-alive connection does when apis closed it while it sat idle.
_CONNECTION_DROPPED_ERRORS = (httpx2.ReadError, httpx2.RemoteProtocolError)

# The log line of a request whose body write began and whose connection then dropped
# before any response header (`_AttemptTrace`).
BODY_UNANSWERED_EVENT = "upstream.body_unanswered"


class _AttemptTrace:
    """The `httpcore` trace extension of one attempt: calls `on_sent` once, when the
    request body's write begins, and records whether the attempt reused a pooled
    connection and whether response headers arrived."""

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
    """Write the `upstream.body_unanswered` line for a request whose body was written
    out and whose connection dropped before any response header. On a reused pooled
    connection apis may have closed it idle and received nothing, yet the caller counts
    the body as sent (`on_sent`)."""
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
# apis' first-party routes, which take the live-refresh principal (`UpstreamClient.request`).
INTERNAL_PREFIX = "/internal/"
INTERNAL_GRAPH_PREFIX = f"{INTERNAL_PREFIX}graph"

# A 404 on these control paths identifies an unmounted Graph surface.
_GRAPH_SURFACE_PROBES = {
    GRAPH_V2_PREFIX: "/v2",
    INTERNAL_GRAPH_PREFIX: f"{GRAPH_V2_PREFIX}/node",
}


# Codes that reproduce identically on retry, whatever `retryable` the body
# carries. `upstream_version_changed` is a 503 with `retryable: true`
# (doors/mint.py:423, materialise/errors.py:148, version.py:149), which #26
# handles as `refresh_then_retry`. `operation_failed` is the poll route's
# answer for an operation that has ended: its `retryable` says whether
# submitting the mint again could succeed, and every further poll of the same
# operation returns the same problem.
NON_RETRYABLE_CODES = frozenset({"upstream_version_changed", "operation_failed"})

# The statuses of a `/v2` problem the client repeats itself. A 500 and a 429 also state
# `retry`, and are left to the caller with the wait they name.
_V2_RETRIED_STATUSES = frozenset({502, 503, 504})

# Bounds what is kept on the error, not what is parsed.
_ERROR_BODY_CAP_BYTES = 64 * 1024

# The six fields `UpstreamError.__init__` already reads off a problem, plus
# RFC 9457's other core members (`type`, `status`, `instance`), so nothing
# from the problem document lands twice under two different names.
_KNOWN_PROBLEM_FIELDS = frozenset(
    {
        "type",
        "status",
        "code",
        "title",
        "detail",
        "instance",
        "retryable",
        "trace_id",
        "capability_version",
    }
)

# The probe runs after the retry loop, outside `upstream_retry_budget_s`, so
# it carries a timeout of its own, clipped to a caller's deadline.
_PROBE_TIMEOUT_S = 5.0

# apis' parsed door serves SSE or a buffered body from one route, chosen
# by `Accept`. Every caller here wants the buffered body, so this rides as a
# client default rather than a `request()` parameter — httpx2 merges a
# per-request header over a client default, so a future caller that genuinely
# needs SSE can still override it.
DEFAULT_ACCEPT_HEADER = "application/json"

CLIENT_LABEL = "dfo-data-mcp/2"
"""The `X-DFO-Client` of every call. dfo-apis logs it on each delivery line, where the usage
counts tell a `get_data` from a `run_steps` that asks for a version of the same dataset."""

SleepFn = Callable[[float], Awaitable[None]]


def _time_left(budget: CallDeadline, deadline: CallDeadline | None) -> float:
    """Seconds left before the retry budget or the caller's deadline, whichever ends first."""
    if deadline is None:
        return budget.remaining()
    return min(budget.remaining(), deadline.remaining())


def _spent_limit(budget: CallDeadline, deadline: CallDeadline | None, budget_s: float) -> str:
    """Name the bound that ran out, for an error's `detail`."""
    if deadline is not None and deadline.remaining() <= budget.remaining():
        return "the call deadline"
    return f"the call's {budget_s:.1f}s retry budget"


def is_retryable(error: UpstreamError) -> bool:
    """Whether repeating the request that failed with `error` could succeed.

    A transport error, a 5xx reporting `retryable: true` with a `code` outside
    `NON_RETRYABLE_CODES`, or an answer with no problem document whose status says so
    (`common.apis.parsers.transient_status`). A `/v2` problem is repeated when its action is `retry`
    and its status is in `_V2_RETRIED_STATUSES`, once the wait it names has passed
    (`common.http.retry_pause_s`). The client's own retry loop and any caller that repeats a
    request itself use this one test.
    """
    if isinstance(error, UpstreamTransportError):
        return True
    if error.action is not None:
        return error.retryable and error.status in _V2_RETRIED_STATUSES
    if error.code in NON_RETRYABLE_CODES:
        return False
    # A 4xx problem describes the request, so repeating it reproduces it. 501
    # `capability_unavailable` is 5xx and falls to the `retryable` check.
    if error.code is not None and error.status is not None and error.status < 500:
        return False
    return error.retryable


class UpstreamClient:
    """Async client over apis' surfaces.

    Holds one `httpx2.AsyncClient` and, per gated surface, the cached
    verdict of its probe once that has fired. Use as an async context
    manager or call `aclose()` directly to release the connection pool.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        auth: AuthProvider | None = None,
        sleep: SleepFn = default_sleep,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        """Build a client from `settings`.

        Args:
            settings: The service's `Settings`, supplying the base URL and
                the `upstream_*` timeout/retry knobs.
            auth: Async credential provider, called once per call rather than
                per attempt. The surface probe sends its headers too. The
                deployed client gets `common.apis.auth.apis_auth_provider`'s
                Cloud Run ID token. Injects nothing by default.
            sleep: Backoff sleep, which tests replace to avoid waiting.
            transport: `httpx2` transport override, `httpx2.MockTransport` in
                tests.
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
        self.api_readers = settings.api_readers
        self._surface_probes = dict(_GRAPH_SURFACE_PROBES)
        if not self.api_readers.native:
            from data_mcp.legacy.transport import (  # noqa: PLC0415 -- load probes only in rollback
                LEGACY_SKILLS_PROBE,
                LEGACY_SURFACE_PROBES,
                SKILLS_PREFIX,
            )

            self._surface_probes.update(LEGACY_SURFACE_PROBES)
            if not settings.use_bundled_skills:
                self._surface_probes[SKILLS_PREFIX] = LEGACY_SKILLS_PROBE
        self._client = httpx2.AsyncClient(
            base_url=settings.dfo_apis_url,
            timeout=httpx2.Timeout(
                settings.upstream_connect_timeout_s, read=settings.upstream_read_timeout_s
            ),
            transport=transport,
            headers={"Accept": DEFAULT_ACCEPT_HEADER, "X-DFO-Client": CLIENT_LABEL},
            event_hooks={"request": [self._guard_request]},
        )
        # Prefix -> whether apis has that surface unmounted. Absent means
        # unprobed. See `_probe_surface`.
        self._surface_missing: dict[str, bool] = {}
        self._probe_lock = asyncio.Lock()
        self._probe_epoch = 0

    async def _guard_request(self, request: httpx2.Request) -> None:
        if self.api_readers.native:
            await native_request_guard(request)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release the underlying connection pool."""
        await self._client.aclose()

    @property
    def read_timeout_s(self) -> float:
        """The read timeout of an attempt that passes no `timeout` (`request`)."""
        return self._read_timeout_s

    def public_url(self, link: str) -> str:
        """`link`, a root-relative apis path, as a caller outside this service reaches it.

        On `Settings.dfo_site_origin` when set, the website that proxies apis'
        paths with its own ID token, else on the apis origin this client calls.
        """
        base = self._client.base_url if self._public_origin is None else self._public_origin
        return str(httpx2.URL(base).join(link))

    def caller_headers(
        self, *, caller_required: bool = False, path: str | None = None
    ) -> dict[str, str]:
        """The headers that name the current request's caller to dfo-apis, sent on
        every `request`.

        `common.service.caller.vouched_caller_headers` of `Settings.dfo_caller_principal`.
        For an `ip:` or `user:` caller the website named, they are `x-dfo-caller-principal`,
        `x-dfo-caller`, `x-dfo-surface: mcp`, `x-dfo-user-agent`, the whole
        User-Agent clipped to 256 characters, and `x-dfo-mcp-client`, the name
        in the client's `clientInfo` when the call carries one. For a harness `conversation:`
        caller they are the principal, the caller, the Studio turn's id as
        `x-dfo-turn` when the harness names one, and as `x-dfo-end-caller` the
        `user:` account or `ip:` visitor the turn serves, whose allowance dfo-apis's
        `/v2` routes count the call under, when the harness names one. In shared work, such as a
        series-statistics fetch, they are the principal and `x-dfo-surface` as
        the surface the work serves, except on a `/v2` path or a
        `caller_required` call, to a door that names the caller an allowance
        counts against, which gets none. Empty otherwise, and dfo-apis counts the call against this service.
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

        Args:
            method: HTTP method, e.g. "GET" or "POST".
            path: The interpolated request path, e.g. `/v2/datasets/spec_abc123`.
            route: The path *template*, e.g. `/v2/datasets/{id}`. Kept
                separate from `path` because it lands on the span as
                `url.template`, which bounds span cardinality.
            json: JSON request body.
            params: Query parameters.
            timeout: Read-timeout override in seconds, defaulting to
                `Settings.upstream_read_timeout_s`. Mint passes `125.0`.
            retry: Whether transient failures may be retried. Mint passes
                `False`, because a timed-out mint upstream refuses
                cancellation and holds one of four concurrency permits until
                it finishes.
            deadline: The caller's deadline for the whole call. Every
                attempt's timeout and the retry budget are cut to the time it
                leaves, and the surface probe is clipped to it, or skipped
                once it has passed. `None` bounds the call by the retry budget
                alone.
            headers: Headers sent on every attempt beside `caller_headers` and
                the auth provider's, which win over a header of the same name.
            on_sent: Called once per attempt when the request body's write to
                the connection begins (`httpcore`'s `send_request_body.started`
                trace event), since apis may receive the whole body from then
                on, even when a cancellation or timeout ends the write before
                it reports complete. An attempt whose body write began and whose
                connection then dropped before any response header logs
                `upstream.body_unanswered`.
            caller_required: The door names the caller an allowance counts
                against, as the exports prepare does (`caller_headers`).
            redirects: Return a redirect (a 3xx with `Location`) as an answer,
                unfollowed, for a caller that reads its target. Otherwise a
                redirect raises `UpstreamError` as any other non-2xx does.

        Returns:
            The 2xx `httpx2.Response`, or with `redirects` a 3xx one.

        Raises:
            UpstreamError: apis returned a non-2xx response.
            UpstreamAuthUnavailable: the auth provider could not mint a token, so
                nothing was sent. A subclass of `UpstreamTransportError`.
            UpstreamNotConfigured: an `/internal/` call has no
                `Settings.live_refresh_principal` to present, so nothing was sent.
            UpstreamTransportError: no response was ever received, including
                when `deadline` passed before or during an attempt.
            UpstreamSurfaceUnavailable: a gated-prefix call 404d and the probe
                confirmed the surface is unmounted.
        """
        attempt_timeout = timeout if timeout is not None else self._read_timeout_s
        internal = path.startswith(INTERNAL_PREFIX)
        try:
            proof = live_refresh_headers(self._live_refresh_principal) if internal else {}
        except LiveApisNotConfigured as exc:
            logger.error("%s %s was not sent: %s", method, route, exc)
            raise UpstreamNotConfigured from exc
        try:
            auth = dict(await self._auth()) if self._auth else {}
        except ApisAuthError as exc:
            raise UpstreamAuthUnavailable(detail=f"no dfo-apis ID token: {exc}") from exc
        sent_headers = {
            **(headers or {}),
            **self.caller_headers(caller_required=caller_required, path=path),
            **proof,
            **auth,
            # The workload's token beside the principal: dfo-apis takes either as proof.
            **(service_token_headers(auth) if internal else {}),
        }
        # The budget bounds retrying, not one attempt a caller asked for.
        # Mint's 125s exceeds the 120s budget and must survive it.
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
                        # `asyncio.timeout` bounds connect, write and pool as
                        # well as read, so an attempt that keeps trickling
                        # bytes cannot outlive the budget. Builtin
                        # `TimeoutError`, distinct from
                        # `httpx2.TimeoutException`.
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
                    # A `/v2` problem, and an answer with no problem document, name the
                    # wait their repeat needs.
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
                # Only on a zero or negative budget, or a deadline already
                # passed. A typed error keeps every failure leaving here an
                # `UpstreamError`.
                limit = _spent_limit(budget, deadline, call_budget_s)
                result = UpstreamTransportError(detail=f"{limit} expired before any attempt")
            call_span.set_attribute("http.request.resend_count", attempt - 1)
            if result.status is not None:
                call_span.set_attribute("http.response.status_code", result.status)
            # #26 derives `retry_after_delay`'s interval from these.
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
        """Issue one HTTP attempt, returning the response or a classified error.

        Never raises for ordinary failure modes (transport errors, non-2xx
        responses). Those become the return value, so `request()`'s retry
        loop decides what to do with them.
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
        """Build the per-attempt timeout, varying only the read deadline.

        `httpx2` expands a bare float into all four deadlines, so passing
        mint's 125s would discard `upstream_connect_timeout_s` and leave an
        unreachable apis hanging a full read timeout per attempt.
        """
        return httpx2.Timeout(self._connect_timeout_s, read=read)

    def _to_upstream_error(self, response: httpx2.Response) -> UpstreamError:
        """Classify a non-2xx response into an `UpstreamError`.

        A `/v2` problem is read by its `action` (`v2_upstream_error`).
        A body that is no problem document is read by its status
        (`common.apis.parsers.transient_status`) and the wait its
        `Retry-After` states, leaving `code` as `None`. `code` is only ever the
        problem's own `code`, read off the wire. A `cause` member (a failed
        operation names the refusal that failed it) lands in `extensions`
        with every other extension member.
        """
        # Parse in full, cap only what is kept. Capping first truncates an
        # oversized problem mid-JSON and loses the `code` #26 reads.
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
        problem = parse_problem_json(response.content)
        if problem is None:
            return UpstreamError(
                status=response.status_code,
                code=None,
                retryable=transient_status(response.status_code),
                body=body,
                retry_after_s=stated_wait_s(response.headers),
            )
        # Only within the body cap: an oversized problem's extensions would
        # otherwise carry the full, uncapped dict onto the exception even
        # though `body` itself got truncated above.
        extensions = (
            {k: v for k, v in problem.items() if k not in _KNOWN_PROBLEM_FIELDS}
            if len(response.content) <= _ERROR_BODY_CAP_BYTES
            else {}
        )
        return UpstreamError(
            status=response.status_code,
            code=problem.get("code"),
            title=problem.get("title"),
            detail=problem.get("detail"),
            retryable=bool(problem.get("retryable", False)),
            trace_id=problem.get("trace_id"),
            capability_version=problem.get("capability_version"),
            body=body,
            extensions=extensions,
            retry_after_s=stated_wait_s(response.headers),
        )

    def _should_retry(self, error: UpstreamError, *, retry: bool) -> bool:
        """Whether `error` is eligible for another attempt on a call that did not opt out."""
        return retry and is_retryable(error)

    async def _translate_gated_surface_404(
        self,
        path: str,
        error: UpstreamError,
        *,
        headers: Mapping[str, str],
        deadline: CallDeadline | None,
    ) -> UpstreamError:
        """Separate an unmounted surface from a genuine "no such id" refusal.

        Both answer `not_found`, `retryable: false`, so a probe of the path
        the configured probes name for the prefix is what tells them apart. It
        runs on the error path only, never at startup.

        `headers` carries the call's own auth headers, so the probe
        authenticates as the call it diagnoses. An unauthenticated probe would
        answer 401 rather than 404 once the auth provider is set, and read as
        "the surface is fine".

        A failed probe returns the original error untouched. This exists to
        improve an error, so it must never replace one with its own failure.
        So does a probe that `deadline` leaves no time for: the wait for
        another caller's probe and the probe itself both end with it.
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
            capability_version=error.capability_version,
            attempts=error.attempts,
            elapsed_s=error.elapsed_s,
        )

    async def _probe_surface(
        self, prefix: str, *, headers: Mapping[str, str], timeout_s: float
    ) -> None:
        """Probe `prefix` once, caching a conclusive verdict and sharing an inconclusive one.

        The lock stops concurrent callers each firing a probe. The epoch stops
        them firing one *in turn* once the first comes back inconclusive, which
        would cost a 5s round trip per caller. A call arriving after the wave
        snapshots a fresh epoch and stays free to probe again.

        An inconclusive outcome records no verdict. Recording "present" off a
        401 would disable the diagnosis for the client's whole lifetime. A
        probe cancelled by its caller's deadline counts as inconclusive and
        still closes the wave.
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
