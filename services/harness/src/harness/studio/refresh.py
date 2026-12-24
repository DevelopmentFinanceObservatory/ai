"""`POST /api/studio/refresh`: one card of a live share, as dfo-apis last drew it.

The website calls this server to server. The request names a component revision,
`{"component_id", "revision"}`, and carries `Authorization: Bearer <LIVE_REFRESH_PRINCIPAL>`
(`harness.studio.auth.live_refresh_admits`). No conversation, model, or session is involved,
and nothing about a refresh is kept between requests.

dfo-apis keeps live cards on current data itself: when an input of a card's dataset moves, it
builds the dataset again, a calculated one included, and redraws the card. So one refresh
(`LiveRefresh._refresh`) reads the drawing of the revision and answers `current` when it is
drawn on the version it was saved on, else `redrawn` with the drawing. No step of a
calculation runs on this side.

A card saved before `/v2` has a `cmp_` id. dfo-apis moves the read of one it carried over to
the component it became. One it did not carry over has no drawing there: it answers
`component_not_found`, which is permanent, and keeps the picture it was saved with.

Time. A run is cancelled `Settings.live_refresh_deadline_s` after it starts and answers
`pending`.

Load. Refreshes draw on a token bucket and an in-flight cap of their own, apart
from the combined MCP server's. A request over either answers `pending`. Requests for one `(component_id, revision)`
share one run in this process, and the cap counts runs: a run holds its slot
until it ends, even after every request waiting on it has gone, and a request
that joins a run takes none.

Traces. A run belongs to no one request, so it records on none of their traces. It
opens a span of its own, `RUN_SPAN`, the root of a trace that holds the run's calls,
and names the trace of the request that started it. Each request that gets the run's
answer, the one that started it or one that joined it, names the run's trace on its
own (`RUN_TRACE_SPAN`).

`REFRESH_CODES` lists every refusal this route answers, with its HTTP status and
whether repeating the request can succeed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from common.apis.auth import apis_auth_provider
from common.apis.client import LiveApisClient, component_render
from common.apis.components import COMPONENT_ID, COMPONENT_ID_RE
from common.apis.errors import LiveApisError, LiveApisNotConfigured, LiveApisTransportError
from common.mcp.refusal import fenced_detail
from common.service.caller import WEBSITE_SURFACE, shared_work_context
from common.service.flight import FlightClosedError, SingleFlight
from common.service.lifecycle import LIFECYCLE
from common.telemetry.tracing import (
    EventLevel,
    current_trace_id,
    record_span,
    use_request_span,
    work_span,
)
from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse
from fastmcp.server.middleware.rate_limiting import TokenBucketRateLimiter
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness.settings import Settings
from harness.studio.auth import live_refresh_admits

__all__ = [
    "REFRESH_CODES",
    "RUN_SPAN",
    "RUN_TRACE_SPAN",
    "LiveRefresh",
    "RefreshCode",
    "build_live_refresh",
    "create_live_refresh_router",
]

logger = logging.getLogger(__name__)

# The span each run opens, the root of the trace its calls record on.
RUN_SPAN: Final = "studio.refresh.run"

# The span each request that waited on a run records on its own trace, naming the
# run's trace (`dfo.run_trace_id`).
RUN_TRACE_SPAN: Final = "studio.refresh.run_trace"

# The wait a `pending` names when the in-flight cap is full, or the run was cut or could not
# start. A refresh is one read, which ends in a second or two.
RETRY_AFTER_S: Final = 2.0


@dataclass(frozen=True, kw_only=True)
class RefreshCode:
    """One refusal code of the route: the HTTP status it is answered under, and
    whether the same request can succeed later with nothing else changed."""

    code: str
    status: int
    retry_can_succeed: bool
    when: str


UNAUTHORIZED: Final = "unauthorized"
REQUEST_INVALID: Final = "request_invalid"
COMPONENT_NOT_FOUND: Final = "component_not_found"
DFO_APIS_REFUSED: Final = "dfo_apis_refused"
UPSTREAM_UNAVAILABLE: Final = "upstream_unavailable"
NOT_CONFIGURED: Final = "refresh_not_configured"

# Every refusal the route writes under a code of its own. Any other code in a 422 answer is
# dfo-apis' own for a read it refused for good, passed through unchanged, and is permanent.
# `upstream_unavailable` is the refusal a retry can clear. A wait is a 200 `pending`, not a
# refusal.
REFRESH_CODES: Final[tuple[RefreshCode, ...]] = (
    RefreshCode(
        code=UNAUTHORIZED,
        status=401,
        retry_can_succeed=False,
        when="the bearer is missing or is not LIVE_REFRESH_PRINCIPAL, or that setting is unset",
    ),
    RefreshCode(
        code=REQUEST_INVALID,
        status=422,
        retry_can_succeed=False,
        when="the body is not {component_id, revision} with a cmp_ or comp_ id and a revision "
        "of 1 or more",
    ),
    RefreshCode(
        code=COMPONENT_NOT_FOUND,
        status=422,
        retry_can_succeed=False,
        when=(
            "dfo-apis holds no such component or revision, or the card was saved before /v2 "
            "and was not carried over, so it keeps the picture it was saved with"
        ),
    ),
    RefreshCode(
        code=DFO_APIS_REFUSED,
        status=422,
        retry_can_succeed=False,
        when="dfo-apis refused for good with a body that names no code",
    ),
    RefreshCode(
        code=UPSTREAM_UNAVAILABLE,
        status=503,
        retry_can_succeed=True,
        when="dfo-apis did not answer, answered 5xx, or marked its refusal retryable",
    ),
    RefreshCode(
        code=NOT_CONFIGURED,
        status=503,
        retry_can_succeed=False,
        when="this deployment presents no principal to dfo-apis, so no drawing can be read",
    ),
)
# The detail of a `cmp_` card dfo-apis did not carry over, in words a page can show. The page
# holds the picture, and the date of its data with it.
NOT_CARRIED_OVER: Final = (
    "This chart was made with an earlier version of the site, and its data can no longer be "
    "updated. It shows the data as it stood when the chart was last drawn."
)
_STATUS_OF: Final = {row.code: row.status for row in REFRESH_CODES}
_PASSED_THROUGH_STATUS: Final = 422


class _RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    component_id: str = Field(pattern=rf"^(?:cmp_[A-Za-z0-9_-]{{1,64}}|{COMPONENT_ID_RE})$")
    revision: int = Field(ge=1)


@dataclass(frozen=True, kw_only=True)
class _Ran:
    """What a run ended with: its `answer`, and the id of the trace it recorded on."""

    answer: _Answer
    trace_id: str


@dataclass(frozen=True, kw_only=True)
class _Answer:
    """What one refresh answers: the HTTP status, the JSON body, and the word the
    log line and the span carry for it (a status or a refusal code)."""

    status: int
    body: dict[str, Any]
    outcome: str

    def response(self) -> JSONResponse:
        return JSONResponse(
            self.body, status_code=self.status, headers={"Cache-Control": "no-store"}
        )


def _refusal(code: str, detail: str) -> _Answer:
    return _Answer(
        status=_STATUS_OF.get(code, _PASSED_THROUGH_STATUS),
        body={"code": code, "detail": detail},
        outcome=code,
    )


def _pending(retry_after_s: float, *, reason: str) -> _Answer:
    return _Answer(
        status=200,
        body={"status": "pending", "retry_after_s": retry_after_s},
        outcome=f"pending:{reason}",
    )


_CURRENT: Final = _Answer(status=200, body={"status": "current"}, outcome="current")


def _apis_refusal(exc: LiveApisError) -> _Answer:
    """What a failed apis call makes of the refresh: `upstream_unavailable` for
    no answer, a 5xx, or a refusal apis marks retryable, else its own code, an answer
    that cannot be read (`LiveApisUnreadableAnswerError`) `response_invalid` among them.
    A `/v2` problem's detail is capped and fenced (`common.mcp.refusal.fenced_detail`)."""
    if (
        isinstance(exc, LiveApisTransportError)
        or exc.retryable
        or (exc.status is not None and exc.status >= 500)
    ):
        return _refusal(UPSTREAM_UNAVAILABLE, f"dfo-apis did not serve the call: {exc}")
    detail = exc.detail or str(exc)
    if exc.action is not None and exc.detail:
        detail = fenced_detail(exc.detail)
    return _refusal(exc.code or DFO_APIS_REFUSED, detail)


def _level(answer: _Answer) -> EventLevel:
    if answer.status >= 500:
        return "ERROR"
    return "WARNING" if answer.status >= 400 else "DEFAULT"


def _log_failed_run(key: tuple[str, int], exc: BaseException) -> None:
    """Log a run that failed, once, as it ends: `_run` turns every expected failure
    into an answer, so this is a fault. Every request still waiting on the run also
    raises it to its route, which logs its own request."""
    logger.error("refresh run of %s %s failed", *key, exc_info=exc)


class LiveRefresh:
    """The refresh of one card, and the limits every refresh in this process shares."""

    def __init__(
        self,
        *,
        apis: LiveApisClient,
        deadline_s: float,
        requests_per_s: float,
        burst: int,
        max_in_flight: int,
        closers: Sequence[Callable[[], Awaitable[None]]] = (),
    ) -> None:
        """Build the refresh over its dependencies.

        Args:
            apis: The apis client, holding the live-refresh principal.
            deadline_s: Seconds after which a run is cancelled.
            requests_per_s: Refill rate of the route's token bucket.
            burst: Capacity of that bucket.
            max_in_flight: Refresh runs the route executes at once.
            closers: Called by `aclose`, to release what the dependencies hold.
        """
        self._apis = apis
        self._deadline_s = deadline_s
        self._bucket = TokenBucketRateLimiter(capacity=burst, refill_rate=requests_per_s)
        self._max_in_flight = max_in_flight
        self._closers = closers
        # The run of each card being refreshed now, so concurrent requests for one
        # card read it once. Its size is the count the in-flight cap checks: a run
        # stays in it until it ends.
        self._runs: SingleFlight[tuple[str, int], _Ran] = SingleFlight(on_failure=_log_failed_run)

    async def aclose(self) -> None:
        """Release the dependencies' connections. The process lifecycle's shutdown has
        ended every run that calls through them."""
        for close in self._closers:
            await close()

    async def answer(self, *, component_id: str, revision: int) -> _Answer:
        """The answer to one admitted request, drawing on the route's rate bucket
        and joining a run already under way for the card. A new run takes a
        slot of the in-flight cap, which it holds until it ends, whether or not
        anybody still waits on it. A run the process's shutdown cancels under a
        waiting request answers it pending (`pending:run_cancelled`). A request once
        the process lifecycle's gate has shut starts no run and answers pending
        (`pending:closed`), before it takes a rate token."""
        if not LIFECYCLE.admitting:
            return _pending(RETRY_AFTER_S, reason="closed")
        if not await self._bucket.consume():
            return _pending(max(1.0, 1 / self._bucket.refill_rate), reason="rate")
        key = (component_id, revision)
        # The map's read, the cap's check and the run's start have no await
        # between them, so concurrent requests on the event loop need no lock.
        if key not in self._runs and len(self._runs) >= self._max_in_flight:
            return _pending(RETRY_AFTER_S, reason="in_flight")
        # Every request for the card joins the run, so it names no caller and
        # serves the website, where the share is viewed: its read names
        # `x-dfo-surface: website` to dfo-apis. Shielded, so a caller
        # that goes away leaves the run to the others waiting on it. The run ends
        # itself at its deadline.
        try:
            ran = await self._runs.join(
                key,
                lambda: self._run(
                    component_id=component_id,
                    revision=revision,
                    started_by=current_trace_id(),
                ),
                context=lambda: shared_work_context(surface=WEBSITE_SURFACE),
            )
        except FlightClosedError as exc:
            # The gate shut, and the refresh's clients close next: no run starts, and
            # one the shutdown cancelled under this request ends. A retry reads the card
            # on another instance.
            reason = "run_cancelled" if exc.cancelled_work else "closed"
            return _pending(RETRY_AFTER_S, reason=reason)
        record_span(RUN_TRACE_SPAN, {"dfo.run_trace_id": ran.trace_id})
        return ran.answer

    async def _run(self, *, component_id: str, revision: int, started_by: str) -> _Ran:
        """One refresh under its deadline, with every expected
        failure turned into an answer, in a span of its own (`RUN_SPAN`) that names
        the trace of the request that started it, `started_by`."""
        attributes = {
            "dfo.component_id": component_id,
            "dfo.revision": revision,
            "dfo.started_by_trace_id": started_by,
        }
        with work_span(RUN_SPAN, attributes):
            answer = await self._answered(component_id=component_id, revision=revision)
            return _Ran(answer=answer, trace_id=current_trace_id())

    async def _answered(self, *, component_id: str, revision: int) -> _Answer:
        """`_run`'s refresh, under its deadline."""
        try:
            async with asyncio.timeout(self._deadline_s) as limit:
                return await self._refresh(component_id=component_id, revision=revision)
        except TimeoutError:
            if not limit.expired():
                raise
            return _pending(RETRY_AFTER_S, reason="deadline")
        except LiveApisNotConfigured as exc:
            return _refusal(NOT_CONFIGURED, str(exc))
        except LiveApisError as exc:
            return _apis_refusal(exc)

    async def _refresh(self, *, component_id: str, revision: int) -> _Answer:
        """The drawing dfo-apis' own pass left, `current` on the version it was saved on."""
        try:
            component = await self._apis.read_drawing(component_id=component_id, revision=revision)
        except LiveApisError as exc:
            if exc.status == 404:
                old = component_id.startswith("cmp_")
                missing = f"No readable revision {revision} of {component_id}."
                return _refusal(COMPONENT_NOT_FOUND, NOT_CARRIED_OVER if old else missing)
            raise
        if component.frame_ref is None or "drawn_on" not in component.body:
            return _CURRENT
        known = component.body.get("revisions")
        # The drawing's own number, since a card carried over can have another there.
        drawn = component.body.get("revision")
        saved_on = next(
            (
                item.get("version")
                for item in (known if isinstance(known, list) else ())
                if isinstance(item, Mapping) and item.get("revision") == drawn
            ),
            None,
        )
        if saved_on is None or saved_on == component.frame_ref.content_version:
            return _CURRENT
        return _Answer(
            status=200,
            body={"status": "redrawn", "render": component_render(component)},
            outcome="redrawn",
        )


def build_live_refresh(*, settings: Settings) -> LiveRefresh:
    """The process's `LiveRefresh`, built from settings. Opens no connection."""
    apis = LiveApisClient(
        base_url=settings.dfo_apis_url,
        live_refresh_principal=settings.live_refresh_principal,
        auth=apis_auth_provider(base_url=settings.dfo_apis_url),
    )
    return LiveRefresh(
        apis=apis,
        deadline_s=settings.live_refresh_deadline_s,
        requests_per_s=settings.live_refresh_requests_per_s,
        burst=settings.live_refresh_burst,
        max_in_flight=settings.live_refresh_max_in_flight,
        closers=(apis.aclose,),
    )


def create_live_refresh_router(*, settings: Settings) -> APIRouter:
    """The router of `POST /api/studio/refresh`.

    The route reads the `LiveRefresh` from `app.state.live_refresh` on each
    request. It takes only the live-refresh principal. `harness.studio.auth.principal_for`,
    which the other `/api/studio` routes call, is not consulted, so
    `STUDIO_API_TOKEN` does not open it.
    """
    router = APIRouter(prefix="/api/studio")

    @router.post("/refresh")
    async def refresh(request: Request, authorization: str | None = Header(default=None)) -> Any:
        if not live_refresh_admits(authorization, settings=settings):
            answer = _refusal(UNAUTHORIZED, "this route takes the live-refresh principal")
            response = answer.response()
            response.headers["WWW-Authenticate"] = "Bearer"
            return response
        try:
            body = _RefreshRequest.model_validate_json(await request.body())
        except ValidationError as exc:
            return _refusal(
                REQUEST_INVALID,
                f"the body is not {{component_id, revision}}: {exc.error_count()} error(s)",
            ).response()

        service: LiveRefresh = request.app.state.live_refresh
        started = time.monotonic()
        with use_request_span("studio.refresh") as span:
            if COMPONENT_ID.fullmatch(body.component_id) and not settings.v2_components_enabled:
                return _refusal(
                    REQUEST_INVALID, "This refresh requests a disabled component kind."
                ).response()
            answer = await service.answer(component_id=body.component_id, revision=body.revision)
            span.record_outcome(level=_level(answer), status_message=answer.outcome)
        logger.info(
            "studio refresh: component=%s revision=%d status=%d outcome=%s elapsed_ms=%d",
            body.component_id,
            body.revision,
            answer.status,
            answer.outcome,
            (time.monotonic() - started) * 1000,
        )
        return answer.response()

    return router
