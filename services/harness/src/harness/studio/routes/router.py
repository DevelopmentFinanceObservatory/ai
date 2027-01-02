"""The studio endpoints: the studio wire contract served over the turn loop.

The routes (`docs/studio-contract-v1.md`):

* `POST /api/studio/turn`: runs one turn and streams frames as SSE.
* `POST /api/studio/interrupt`: resumes a paused turn; the response is a
  NEW SSE stream continuing it.
* `POST /api/studio/resume`: carries on a running turn no segment holds,
  one whose client left; the response is a NEW SSE stream continuing it.
* `POST /api/studio/cancel`: stops the conversation's turn.
* `POST /api/studio/composition`: applies canvas mutations and returns the
  new manifest as plain JSON.
* `POST /api/studio/erase`: erases conversations for good, for the website's
  server and never a browser.
* `GET /api/studio/state`: the conversation as stored, read with no lease.
* `GET /api/studio/places`: the places one role of a card can change to,
  read from route 7 (`harness.cards.units.place_options`), with no lease.

A turn runs on the turn loop (`harness.turn`) over the graph
`harness.graph.workflow.studio_graph` builds: `/turn` opens it at the
graph's start and runs its first segment, and `/interrupt` answers its
open pause and runs the next. The translator from the segment's events to
frames is `harness.studio.translate`; per-conversation state and the
composition rules are `harness.turn.conversation.state`; the Edit Card route is
`harness.studio.edit`. This module builds the router from one handler module
per route; `harness.studio.runner.StudioRunner` runs a segment. Every stream (a segment of the turn loop, from `/turn`
or `/interrupt`; an `/interrupt` that rejects the plan; an Edit Card) runs
through an owner and a response of its own (`harness.studio.stream.stream`), with
`harness.studio.runner`'s `SegmentWork`, `RejectWork` or `EditWork` as the work.

Conversation identity: the client mints
`conversation_id`; the bearer token resolves to a principal
(`harness.studio.auth`); the store and the turn's cursor are keyed on the pair.
Each `turn.request` opens a FRESH turn whose state starts empty. Turn 2's
planner drafts from a clean state, with no plan left over from turn 1,
while the composition manifest and the turn records persist across turns
in the store. Cross-turn context reaches the models as the turn's inputs:
the canvas digest (block titles + fact summaries) and the conversation
digest (the newest turn records); anything past their bounds is served on
demand by the recall function
(`harness.turn.conversation.store.live.make_recall_part`).

Who asks (`harness.studio.routes.claim.studio_identity`): the website's proxy names a signed-in account in
`x-dfo-account`, and in `x-dfo-caller` the caller it identified, the account as a
`user:` key or else the visitor's address as an `ip:` key. The harness reads
both only on a request the bearer check admitted with `STUDIO_API_TOKEN` set,
keeps them on the turn (`harness.turn.conversation.usage.TurnUsage`), and writes them on
the turn's spans and its `studio.turn` log line. Every dfo-apis call the turn makes
names the `x-dfo-caller` caller as the one it serves
(`harness.studio.routes.claim.studio_caller`), so dfo-apis counts the call under that
account's or visitor's allowance, and names the conversation as its caller.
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
    """A body past its route's cap (`_BoundedRoute.max_body_bytes`). An
    `HTTPException`, since FastAPI re-raises those from its body read and turns
    any other exception there into a 400."""

    def __init__(self, size: str, cap: int) -> None:
        super().__init__(
            status_code=413,
            detail=f"the request body is {size} bytes, past the {cap:,}-byte cap",
        )


class _BoundedRequest(Request):
    """A request whose body read stops at `cap` bytes.

    A declared `Content-Length` past the cap is refused before anything is
    read; a body sent without one is refused as soon as it crosses the cap.
    """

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
            # Starlette's own cache for the body, which `Request.body` reads back.
            self._body = b"".join(chunks)
        return self._body


def conversion_pending_response(exc: ConversionPendingError) -> Response:
    """The refusal of a request on a conversation its load could not convert to `/v2`
    datasets (`ConversionPendingError`): 503 `transient_unavailable`, retried after a
    delay, where a later load can convert it (`conversation_converting`), else
    `capability_unavailable` and not retried (`conversation_unconvertible`)."""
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
    """A studio route, which answers a request on a conversation its load could not
    convert to `/v2` datasets with `conversion_pending_response`, wherever the
    handler loaded it."""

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
    """A route whose body is read through `_BoundedRequest`, so a request past
    `max_body_bytes` is refused 413 `resource_exhausted` before FastAPI parses it."""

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
    """The `/turn` route, bounded at `MAX_TURN_REQUEST_BYTES`. Each seed is
    checked on its own (`harness.graph.seeds.seeds_slot`) and refused in its own
    step; this bound is what keeps an oversized request from being parsed at
    all."""

    max_body_bytes = MAX_TURN_REQUEST_BYTES


class _BoundedInterruptRoute(_BoundedRoute):
    """The `/interrupt` route, bounded at `MAX_INTERRUPT_REQUEST_BYTES`, so the
    answers, the amendment text and the lists a client posts are bounded before
    they are parsed."""

    max_body_bytes = MAX_INTERRUPT_REQUEST_BYTES


class _BoundedCancelRoute(_BoundedRoute):
    """The `/cancel` route, bounded at `MAX_CANCEL_REQUEST_BYTES`."""

    max_body_bytes = MAX_CANCEL_REQUEST_BYTES


class _BoundedResumeRoute(_BoundedRoute):
    """The `/resume` route, bounded at `MAX_RESUME_REQUEST_BYTES`."""

    max_body_bytes = MAX_RESUME_REQUEST_BYTES


class _BoundedCompositionRoute(_BoundedRoute):
    """The `/composition` route, bounded at `MAX_COMPOSITION_REQUEST_BYTES`, so the
    operations a client posts are bounded before they are parsed."""

    max_body_bytes = MAX_COMPOSITION_REQUEST_BYTES


class _BoundedEraseRoute(_BoundedRoute):
    """The `/erase` route, bounded at `MAX_ERASE_REQUEST_BYTES`."""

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
    # Each body is bounded before it is parsed (`_BoundedRoute`).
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
