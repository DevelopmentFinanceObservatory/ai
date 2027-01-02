"""The studio endpoints: the wire contract of `docs/studio-contract-v1.md` served over the turn
loop.

The client mints `conversation_id`, and the bearer token resolves to a principal. The store and the
turn's cursor are keyed on the pair. Each `/turn` opens a turn whose state starts empty, so its
planner drafts with no plan left over from the last one. Earlier turns reach the models as digests
in the turn's inputs.

The proxy's `x-dfo-account` and `x-dfo-caller` are read only on a request the bearer check admitted
with `STUDIO_API_TOKEN` set. dfo-apis counts each call under that caller's allowance.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any, ClassVar, override

from common.mcp.refusal import RetryMode
from common.service.caller import current_studio_address, current_visitor_token
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from fastapi.routing import APIRoute
from starlette.types import Receive, Scope, Send

from harness.settings import Settings
from harness.studio.routes.cancel import build_cancel
from harness.studio.routes.composition import build_composition
from harness.studio.routes.erase import build_erase
from harness.studio.routes.interrupt import build_interrupt
from harness.studio.routes.reads import build_places, build_state
from harness.studio.routes.resume import build_resume
from harness.studio.routes.turn import build_turn
from harness.studio.runner import StudioRunner
from harness.turn.conversation.state import tool_error_response
from harness.turn.conversation.store.convert import ConversionPendingError
from harness.wire.base import ErrorCode, ToolError
from harness.wire.requests import (
    MAX_CANCEL_REQUEST_BYTES,
    MAX_COMPOSITION_REQUEST_BYTES,
    MAX_ERASE_REQUEST_BYTES,
    MAX_INTERRUPT_REQUEST_BYTES,
    MAX_RESUME_REQUEST_BYTES,
    MAX_TURN_REQUEST_BYTES,
)


class _BodyTooLarge(HTTPException):
    """An `HTTPException`, since FastAPI re-raises those from its body read and turns any other
    exception there into a 400.
    """

    def __init__(self, size: str, cap: int) -> None:
        super().__init__(
            status_code=413,
            detail=f"the request body is {size} bytes, past the {cap:,}-byte cap",
        )


class _BoundedRequest(Request):
    """A request whose body read stops at `cap` bytes, with or without a declared `Content-Length`."""

    def __init__(self, scope: Scope, receive: Receive, *, cap: int) -> None:
        super().__init__(scope, receive)
        self._cap = cap

    async def body(self) -> bytes:
        if not hasattr(self, "_body"):
            declared = self.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > self._cap:
                raise _BodyTooLarge(f"{int(declared):,}", self._cap)
            chunks: list[bytes] = []
            size = 0
            async for chunk in self.stream():
                size += len(chunk)
                if size > self._cap:
                    raise _BodyTooLarge(f"more than {self._cap:,}", self._cap)
                chunks.append(chunk)
            # Starlette's cache for the body, which `Request.body` reads back.
            self._body = b"".join(chunks)
        return self._body


def conversion_pending_response(exc: ConversionPendingError) -> Response:
    """The 503 for a conversation its load could not convert to `/v2` datasets, retried only where a
    later load can convert it.
    """
    if exc.retryable:
        error = ToolError(
            error=ErrorCode.TRANSIENT_UNAVAILABLE,
            retry=RetryMode.RETRY_AFTER_DELAY,
            constraint_id=exc.code,
            detail="This conversation is being updated. Try again in a moment.",
            retry_after_seconds=2,
        )
    else:
        error = ToolError(
            error=ErrorCode.CAPABILITY_UNAVAILABLE,
            retry=RetryMode.DO_NOT_RETRY,
            constraint_id=exc.code,
            detail="This conversation cannot be opened. Start a new one.",
        )
    return tool_error_response(error, status_code=503)


class _StudioRoute(APIRoute):
    """A studio route, which answers a `ConversionPendingError` wherever the handler loaded the
    conversation.
    """

    @override
    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        token = current_visitor_token.set(None)
        address = current_studio_address.set(None)
        try:
            await super().handle(scope, receive, send)
        finally:
            current_visitor_token.reset(token)
            current_studio_address.reset(address)

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def converted(request: Request) -> Response:
            try:
                return await handler(request)
            except ConversionPendingError as exc:
                return conversion_pending_response(exc)

        return converted


class _BoundedRoute(_StudioRoute):
    """Refuses a body past `max_body_bytes` with 413 before FastAPI parses it."""

    max_body_bytes: ClassVar[int]

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()
        cap = self.max_body_bytes

        async def bounded(request: Request) -> Response:
            try:
                return await handler(_BoundedRequest(request.scope, request.receive, cap=cap))
            except _BodyTooLarge as exc:
                return tool_error_response(
                    ToolError(
                        error=ErrorCode.RESOURCE_EXHAUSTED,
                        retry=RetryMode.DO_NOT_RETRY,
                        detail=str(exc.detail),
                    ),
                    status_code=exc.status_code,
                )

        return bounded


class _BoundedTurnRoute(_BoundedRoute):
    max_body_bytes = MAX_TURN_REQUEST_BYTES


class _BoundedInterruptRoute(_BoundedRoute):
    max_body_bytes = MAX_INTERRUPT_REQUEST_BYTES


class _BoundedCancelRoute(_BoundedRoute):
    max_body_bytes = MAX_CANCEL_REQUEST_BYTES


class _BoundedResumeRoute(_BoundedRoute):
    max_body_bytes = MAX_RESUME_REQUEST_BYTES


class _BoundedCompositionRoute(_BoundedRoute):
    max_body_bytes = MAX_COMPOSITION_REQUEST_BYTES


class _BoundedEraseRoute(_BoundedRoute):
    max_body_bytes = MAX_ERASE_REQUEST_BYTES


def create_studio_router(studio: StudioRunner, *, settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/api/studio", route_class=_StudioRoute)
    turn = build_turn(studio, settings=settings)
    cancel = build_cancel(studio, settings=settings)
    interrupt = build_interrupt(studio, settings=settings)
    resume = build_resume(studio, settings=settings, interrupt=interrupt)
    composition = build_composition(studio, settings=settings)

    router.add_api_route("/turn", turn, methods=["POST"], route_class_override=_BoundedTurnRoute)
    router.add_api_route(
        "/interrupt", interrupt, methods=["POST"], route_class_override=_BoundedInterruptRoute
    )
    router.get("/state")(build_state(studio, settings=settings))
    router.get("/places")(build_places(studio, settings=settings))
    router.add_api_route(
        "/cancel", cancel, methods=["POST"], route_class_override=_BoundedCancelRoute
    )
    router.add_api_route(
        "/resume", resume, methods=["POST"], route_class_override=_BoundedResumeRoute
    )
    router.add_api_route(
        "/composition", composition, methods=["POST"], route_class_override=_BoundedCompositionRoute
    )
    router.add_api_route(
        "/erase",
        build_erase(studio, settings=settings),
        methods=["POST"],
        route_class_override=_BoundedEraseRoute,
    )

    return router
