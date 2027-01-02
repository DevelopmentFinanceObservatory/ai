"""The HTTP `Assembler` over apis' presentation routes.

`caller` decides what a create is keyed on, and never goes on the wire.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from typing import Any, Self

import httpx2
from common.apis.auth import TOKEN_HEADER, ApisAuthError, AuthProvider
from common.apis.client import live_refresh_headers
from common.apis.components import COMPONENT_ID
from common.apis.errors import LiveApisError, LiveApisNotConfigured
from common.apis.frame_reference import OPS_ID, read_saved_frame
from common.apis.guard import native_request_guard
from common.apis.parsers import transient_status
from common.apis.v2_problem import read_v2_problem
from common.http import default_sleep, retry_pause_s, stated_wait_s
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import RecordVerdict, Verdict, frame_verdict
from common.mcp.refusal import RETRY_MODE_BY_ACTION, RetryMode, relayed_problem
from opentelemetry import trace

from presentation_mcp.assembler.content_key import chart_key
from presentation_mcp.assembler.contract import (
    Caller,
    Refusal,
    WriteReply,
    period_members,
)
from presentation_mcp.assembler.errors import PlatformError, PlatformTransportError
from presentation_mcp.assembler.holder import held_release
from presentation_mcp.assembler.native import (
    chart_create,
    native_create,
)
from presentation_mcp.assembler.refusals import (
    DEFAULT_ACCEPT_HEADER,
    FETCH_AGAIN_FIX,
    VERSION_REFETCHED,
    Sent,
    SleepFn,
    component_id_refusal,
    frame_pair_required,
    frame_ref_incomplete,
    frame_ref_or_refusal,
    resolves_alone,
    verdict_refusal,
)
from presentation_mcp.assembler.v2_client import V2PresentationClient, _validator
from presentation_mcp.settings import Settings

logger = logging.getLogger(__name__)
# A fixed scope name, so that moving this module does not change the spans' instrumentation scope.
tracer = trace.get_tracer("presentation_mcp.client")

_INTERNAL_PREFIX = "/internal/"


def _render_fix(exc: PlatformError) -> str | None:
    labels = [str(alt["label"]) for alt in exc.alternatives if alt.get("label") is not None]
    return f"legal values: {', '.join(labels)}" if labels else None


def _retry_mode(exc: PlatformError) -> RetryMode:
    if exc.action is not None:
        return RETRY_MODE_BY_ACTION[exc.action]
    return RetryMode.RETRY_AFTER_DELAY if exc.retryable else RetryMode.DO_NOT_RETRY


def _checked_create_frame_ref(
    frame_ref: object, *, content_keyed: bool
) -> tuple[str, str | None] | Refusal | None:
    """Check a create's frame reference and return the pair it routes by.

    The platform resolves a `spec_` id with no `content_version` to its newest version, so only
    another id alone is refused. A content-keyed create needs the whole pair, since the newest
    version changes.
    """
    spec_id = frame_ref.get("spec_id") if isinstance(frame_ref, Mapping) else None
    content_version = frame_ref.get("content_version") if isinstance(frame_ref, Mapping) else None
    if content_keyed and not (isinstance(spec_id, str) and isinstance(content_version, str)):
        return frame_pair_required(spec_id if isinstance(spec_id, str) else None)
    if isinstance(frame_ref, Mapping):
        return frame_ref_or_refusal(frame_ref, allow_ops_alone=True)
    if isinstance(spec_id, str) and content_version is None and not resolves_alone(spec_id):
        return frame_ref_incomplete(spec_id)
    return None


class PlatformAssembler:
    """`Assembler` over apis' `/v2/components` and `/internal/presentation/*` routes. Call `aclose`
    to release the connection pool, or use it as an async context manager.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        auth: AuthProvider | None = None,
        sleep: SleepFn = default_sleep,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        """`auth` is called once per call, not per attempt."""
        self._v2 = V2PresentationClient(self)
        self._retry_budget_s = settings.upstream_retry_budget_s
        self._max_attempts = settings.upstream_max_attempts
        self._backoff_base_s = settings.upstream_backoff_base_s
        self._read_timeout_s = settings.upstream_read_timeout_s
        self._connect_timeout_s = settings.upstream_connect_timeout_s
        self._live_refresh_principal = (
            None
            if settings.live_refresh_principal is None
            else settings.live_refresh_principal.get_secret_value()
        )
        self._caller_principal = (
            None
            if settings.dfo_caller_principal is None
            else settings.dfo_caller_principal.get_secret_value()
        )
        self._chart_key = (
            None if self._caller_principal is None else chart_key(self._caller_principal)
        )
        self._auth = auth
        self._sleep = sleep
        self._site_origin = settings.dfo_site_origin
        self._client = httpx2.AsyncClient(
            base_url=settings.dfo_apis_url,
            timeout=httpx2.Timeout(
                settings.upstream_connect_timeout_s, read=settings.upstream_read_timeout_s
            ),
            transport=transport,
            headers={"Accept": DEFAULT_ACCEPT_HEADER},
            event_hooks={"request": [native_request_guard]},
        )
        # The `catalog_version` values already logged as differing from the admitted release's.
        self._unadmitted: set[str] = set()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def create_component(
        self,
        *,
        intent: Mapping[str, Any],
        caller: Caller,
        rebuild_lost_frames: bool = False,
        content_keyed: bool = False,
    ) -> WriteReply | Refusal:
        """Create a component. The `Idempotency-Key` comes from what is posted, so a retry, or the
        same call made again, answers the component the first one stored, for a Studio create
        within one turn.

        With `content_keyed`, a `frame_ref` that is no whole pair is refused, since an identical
        create would not draw the same chart. With `rebuild_lost_frames`, a version whose files
        dfo-apis no longer has is built again, and `frame_note` names both versions.
        """
        if "kind" in intent:
            if content_keyed:
                return frame_pair_required(None)
            return await self._v2.create_component(native_create(intent), caller=caller)
        return await self._create_catalogue(
            intent, caller=caller, rebuild=rebuild_lost_frames, content_keyed=content_keyed
        )

    async def _create_catalogue(
        self, intent: Mapping[str, Any], *, caller: Caller, rebuild: bool, content_keyed: bool
    ) -> WriteReply | Refusal:
        checked = _checked_create_frame_ref(
            intent.get("frame_ref"),
            content_keyed=content_keyed,
        )
        if isinstance(checked, Refusal):
            return checked
        presentable = await self._presentable(intent)
        if isinstance(presentable, Refusal):
            return presentable
        body, sent = presentable
        if checked is not None and checked[1] is None:
            latest = await self._v2.resolve_bare_frame(checked[0])
            if isinstance(latest, Refusal):
                return latest
            dataset, version = latest
            body = {
                **body,
                "frame_ref": {**body["frame_ref"], "spec_id": dataset, "content_version": version},
            }
        native = chart_create(body)
        if native is None:
            return Refusal(
                error="request_invalid",
                retry=RetryMode.CORRECT_AND_RETRY,
                detail="This component intent cannot be created through the v2 route.",
                pointer="/intent",
            )
        return await self._v2.create_chart(
            native, caller=caller, rebuild=rebuild and not (sent and sent.mapped)
        )

    async def revise_component(
        self,
        *,
        component_id: str,
        patch: Mapping[str, Any],
        write_token: str,
        caller: Caller,
    ) -> WriteReply | Refusal:
        # The platform treats a repeated identical patch as no change, so a revise is safe to retry.
        if not COMPONENT_ID.fullmatch(component_id):
            if (refusal := component_id_refusal(component_id)) is not None:
                return refusal
            try:
                component_id, _ = await self._v2.component_alias(component_id, revision=None)
            except PlatformError as exc:
                return self._refusal(exc)
        return await self._v2.revise_component(component_id, patch)

    async def get_frame_view(
        self,
        *,
        frame_ref: Mapping[str, Any],
        dimension: str | None = None,
        query: str | None = None,
        rebuild_lost_frames: bool = False,
    ) -> Mapping[str, Any] | Refusal:
        if "dataset" in frame_ref:
            return await self._v2.read_dataset_facts(frame_ref, dimension=dimension, query=query)
        checked = frame_ref_or_refusal(frame_ref, allow_ops_alone=True)
        if isinstance(checked, Refusal):
            return checked
        spec_id, content_version = checked
        if content_version is None:
            pair = await self._v2.resolve_bare_frame(spec_id)
            if isinstance(pair, Refusal):
                return pair
            mapped = False
        else:
            sent = await self._platform_pair(spec_id, content_version)
            if isinstance(sent, Refusal):
                return sent
            pair = sent.pair
            mapped = sent.mapped
        return await self._v2.read_frame_view(
            *pair,
            dimension=dimension,
            query=query,
            rebuild_lost_frames=rebuild_lost_frames and not mapped,
            remember_bare=content_version is None,
            exact=mapped,
        )

    async def get_component(
        self,
        *,
        component_id: str,
        revision: int | None = None,
    ) -> Mapping[str, Any] | Refusal:
        if (
            not COMPONENT_ID.fullmatch(component_id)
            and (refusal := component_id_refusal(component_id)) is not None
        ):
            return refusal
        try:
            return await self._v2.draw_component(component_id, revision=revision)
        except PlatformError as exc:
            return self._refusal(exc)

    async def release(self) -> Mapping[str, Any]:
        """The platform's release document, fetched on every call. It raises on failure, where the
        other calls return a `Refusal`.
        """
        return await self._v2.release()

    def _write_reply(self, body: Mapping[str, Any], *, stored: bool = False) -> WriteReply:
        """The reply as a `WriteReply`, without the wire's `affordance`, which names REST routes.

        A revision minted under another `catalog_version` than the admitted one logs an ERROR, once
        per value, because the harness counts charts against the admitted release's limits. A
        `stored` revision minted nothing.
        """
        if not stored:
            self._check_catalog_version(body.get("catalog_version"))
        return WriteReply(
            component_id=body["component_id"],
            revision=body["revision"],
            changed=tuple(body.get("changed") or ()),
            fact_summary=body.get("fact_summary", {}),
            resolved_payload=body.get("resolved_payload"),
            write_token=body.get("write_token"),
            warnings=body.get("warnings"),
            caller_text=body.get("caller_text"),
            tokenless=body.get("tokenless"),
            native_component=body.get("native_component"),
            description=body.get("description"),
            **period_members(body),
        )

    def _check_catalog_version(self, minted: object) -> None:
        held = held_release()
        # Keyed by repr, since a malformed reply may state an unhashable value.
        if (
            held is None
            or minted is None
            or minted == held.catalog_version
            or repr(minted) in self._unadmitted
        ):
            return
        self._unadmitted.add(repr(minted))
        logger.error(
            "platform call minted catalog_version %r, not the admitted %r; the harness "
            "counts charts against the admitted release's limits until it restarts",
            minted,
            held.catalog_version,
        )

    def _refusal(self, exc: PlatformError) -> Refusal:
        if isinstance(exc, PlatformTransportError):
            return Refusal(
                error="transient_unavailable",
                retry=RetryMode.RETRY_AFTER_DELAY,
                detail=exc.detail or "The platform call failed before a response arrived.",
            )
        if exc.code is None:
            # No problem body parsed, so the status alone classifies it. `detail` is prose for an
            # integrator, so the status is logged here.
            logger.debug("platform call answered %s with no problem body", exc.status)
            if not exc.retryable:
                detail = exc.detail or "The platform rejected this call and returned no reason."
                return Refusal(error="request_invalid", retry=RetryMode.DO_NOT_RETRY, detail=detail)
            detail = exc.detail or "The platform failed to answer this call."
            return Refusal(
                error="transient_unavailable",
                retry=RetryMode.RETRY_AFTER_DELAY,
                detail=detail,
                retry_after_s=exc.retry_after_s,
            )
        detail, fix = exc.detail or "The platform refused this call.", _render_fix(exc)
        if fix is None and exc.code in VERSION_REFETCHED:
            fix = FETCH_AGAIN_FIX
        if isinstance(exc.trace_id, str) and exc.trace_id:
            logger.warning(
                "platform refused a call code=%s status=%s platform_trace_id=%s",
                exc.code,
                exc.status,
                exc.trace_id,
            )
        return Refusal(
            error=exc.code,
            retry=_retry_mode(exc),
            detail=detail,
            fix=fix,
            pointer=exc.pointer,
            parameter=exc.parameter,
            retry_after_s=exc.retry_after_s,
        )

    async def _presentable(
        self, body: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], Sent | None] | Refusal:
        """`body` with its `frame_ref` turned into the pair the platform has, and what was sent for
        it. A `frame_ref` that is no pair of strings goes through as given, for the platform to
        judge.
        """
        frame_ref = body.get("frame_ref")
        if not isinstance(frame_ref, Mapping):
            return body, None
        spec_id = frame_ref.get("spec_id")
        content_version = frame_ref.get("content_version")
        if not isinstance(spec_id, str) or not isinstance(content_version, str):
            return body, None
        sent = await self._platform_pair(spec_id, content_version)
        if isinstance(sent, Refusal):
            return sent
        if sent.pair == (spec_id, content_version):
            return body, sent
        platform_spec_id, platform_content_version = sent.pair
        return {
            **body,
            "frame_ref": {
                **frame_ref,
                "spec_id": platform_spec_id,
                "content_version": platform_content_version,
            },
        }, sent

    async def _platform_pair(self, spec_id: str, content_version: str) -> Sent | Refusal:
        if OPS_ID.fullmatch(spec_id):
            read = RecordVerdict(verdict=Verdict.SEND_AS_GIVEN, legacy=True)
        else:
            read = await frame_verdict(spec_id, content_version, logger=logger)
        if read.needs_saved_reference:
            try:
                pair = await read_saved_frame(
                    self, FrameRef(spec_id=spec_id, content_version=content_version)
                )
            except (LiveApisError, PlatformError) as exc:
                return self._refusal(
                    exc
                    if isinstance(exc, PlatformError)
                    else PlatformError(
                        status=exc.status,
                        code=exc.code,
                        retryable=exc.retryable,
                        detail=exc.detail,
                    )
                )
            return Sent(pair=(pair.spec_id, pair.content_version), read=read, mapped=True)
        if (refusal := verdict_refusal(spec_id, content_version, read)) is not None:
            return refusal
        if read.version is not None:
            return Sent(pair=(read.version.spec_id, read.version.content_version), read=read)
        if read.verdict is Verdict.UNDECODABLE:
            return Refusal(
                error="frame_unavailable",
                retry=RetryMode.DO_NOT_RETRY,
                detail="The stored frame could not be verified.",
            )
        return Sent(pair=read.held or (spec_id, content_version), read=read)

    async def request(
        self,
        method: str,
        path: str,
        *,
        route: str,
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        retry: bool = True,
        redirect: bool = False,
    ) -> httpx2.Response:
        """One apis presentation call, retried within a wall-clock budget. `route` is the path
        template, which bounds span cardinality. `redirect` returns a 308 as it came.

        Only here does a path under `/internal/` get its first-party proof. On `/v2` and
        `/internal/` the auth hook's `Authorization` moves to `TOKEN_HEADER`, since `Authorization`
        there is the visitor's.

        Raises:
            PlatformError: a non-2xx response, or `not_configured` for an `/internal/` path with no proof.
            PlatformTransportError: no response, or the auth provider could not mint a token.
        """
        internal = path.startswith(_INTERNAL_PREFIX)
        try:
            request_headers = dict(await self._auth()) if self._auth else {}
        except ApisAuthError as exc:
            raise PlatformTransportError(detail=f"no dfo-apis ID token: {exc}") from exc
        v2 = path == "/v2" or path.startswith("/v2/")
        if (v2 or internal) and "Authorization" in request_headers:
            request_headers.setdefault(TOKEN_HEADER, request_headers.pop("Authorization"))
        try:
            proof = (
                live_refresh_headers(request_headers, principal=self._live_refresh_principal)
                if internal
                else {}
            )
        except LiveApisNotConfigured as exc:
            logger.error("%s cannot be read: %s", route, exc)
            raise PlatformError(
                status=None,
                code="not_configured",
                retryable=False,
                detail="This deployment is not set up to read charts from DFO.",
            ) from exc
        request_headers.update(headers or {})
        request_headers.update(proof)
        call_budget_s = max(self._retry_budget_s, self._read_timeout_s)

        with tracer.start_as_current_span(
            "platform.request",
            attributes={"http.request.method": method, "url.template": route},
        ) as call_span:
            start = time.monotonic()
            deadline = start + call_budget_s
            attempt = 0
            result: PlatformError | None = None

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                attempt += 1
                with tracer.start_as_current_span(
                    "platform.attempt",
                    attributes={"http.request.resend_count": attempt - 1},
                ) as attempt_span:
                    try:
                        async with asyncio.timeout(remaining):
                            attempted = await self._attempt(
                                method,
                                path,
                                json=json,
                                params=params,
                                headers=request_headers,
                                timeout=min(self._read_timeout_s, remaining),
                                redirect=redirect,
                            )
                    except TimeoutError:
                        # Builtin `TimeoutError`, distinct from `httpx2.TimeoutException`.
                        # `asyncio.timeout` bounds the whole attempt, so one that keeps trickling
                        # bytes cannot outlive the budget.
                        attempted = PlatformTransportError(
                            detail=f"attempt exceeded the call's {call_budget_s:.1f}s retry budget"
                        )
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

                should_retry = retry and self._should_retry(result) and attempt < self._max_attempts
                backoff = 0.0
                if should_retry:
                    pause = retry_pause_s(
                        attempt=attempt, base_s=self._backoff_base_s, stated_s=result.retry_after_s
                    )
                    if pause is None or time.monotonic() + pause >= deadline:
                        should_retry = False
                    else:
                        backoff = pause

                if not should_retry:
                    break
                await self._sleep(backoff)

            if result is None:
                # Only on a zero or negative budget. Every failure must leave here as a
                # `PlatformError`.
                result = PlatformTransportError(
                    detail=f"the call's {call_budget_s:.1f}s budget expired before any attempt"
                )
            call_span.set_attribute("http.request.resend_count", attempt - 1)
            if result.status is not None:
                call_span.set_attribute("http.response.status_code", result.status)
            raise result

    async def _attempt(
        self,
        method: str,
        path: str,
        *,
        json: Any | None,
        params: Mapping[str, Any] | None,
        headers: Mapping[str, str],
        timeout: float,
        redirect: bool = False,
    ) -> httpx2.Response | PlatformError:
        """One HTTP attempt. Ordinary failures are returned, so that the retry loop decides."""
        try:
            response = await self._client.request(
                method,
                path,
                json=json,
                params=params,
                headers=headers,
                timeout=self._attempt_timeout(timeout),
            )
        except httpx2.TransportError as exc:
            return PlatformTransportError(detail=str(exc))
        if response.is_success or (
            redirect and response.status_code == httpx2.codes.PERMANENT_REDIRECT
        ):
            return response
        return self._to_platform_error(response)

    def _attempt_timeout(self, read: float) -> httpx2.Timeout:
        return httpx2.Timeout(self._connect_timeout_s, read=read)

    def _to_platform_error(self, response: httpx2.Response) -> PlatformError:
        """Classify a non-2xx response, with a problem's text fenced. `code` is only read off the
        wire, so it is `None` for a body that is no problem document.
        """
        v2 = read_v2_problem(
            response.content,
            status=response.status_code,
            retry_after=response.headers.get("Retry-After"),
        )
        if v2 is not None:
            v2 = relayed_problem(v2)
            return PlatformError(
                status=response.status_code,
                code=v2.code,
                retryable=v2.retryable,
                detail=v2.detail,
                pointer=v2.pointer,
                parameter=v2.parameter,
                alternatives=v2.alternatives,
                trace_id=v2.trace_id,
                action=v2.action,
                retry_after_s=v2.retry_after_s,
                validator=_validator(response, v2.document),
            )
        return PlatformError(
            status=response.status_code,
            code=None,
            retryable=transient_status(response.status_code),
            retry_after_s=stated_wait_s(response.headers),
        )

    def _should_retry(self, error: PlatformError) -> bool:
        """Whether `error` is eligible for another attempt. Every call here is safe to repeat, so a
        transport error and a retryable 5xx are. A 4xx problem would recur, but a 408 or 429 with
        no problem body is a proxy's and can pass.
        """
        if isinstance(error, PlatformTransportError):
            return True
        if error.code is not None and error.status is not None and error.status < 500:
            return False
        return error.retryable
