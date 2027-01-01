"""A request's visitor bearer stays inside its admitted Studio turn."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import harness.studio.routes.turn as turn_route
import httpx2
import pytest
from common.service.caller import (
    VISITOR_TOKEN_HEADER,
    conversation_caller,
    current_studio_address,
    current_visitor_token,
    set_supplied_caller,
    shared_work_context,
    vouched_caller_headers,
)
from common.service.settings import Readers
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from harness.settings import Settings
from harness.studio.routes.claim import name_visitor
from harness.studio.routes.router import create_studio_router
from harness.studio.runner import StudioRunner
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.contract import Caller, Refusal, WriteReply
from presentation_mcp.settings import Settings as PresentationSettings
from pydantic import SecretStr
from testkit.stub_transport import StubTransport
from testkit.v2_contract import component


def _no_conversation() -> SimpleNamespace:
    return SimpleNamespace(stored_principal=AsyncMock(return_value=None))


def _created() -> httpx2.Response:
    component_id = "comp_" + "7" * 26
    return httpx2.Response(
        201,
        json=component(component_id, kind="note"),
        headers={"location": f"/v2/components/{component_id}", "etag": '"0000000000000001"'},
    )


def _token(ttl: int, tier: str = "user") -> str:
    payload = json.dumps({"exp": int(time.time()) + ttl, "tier": tier}).encode()
    return f"header.{base64.urlsafe_b64encode(payload).decode().rstrip('=')}.signature"


@pytest.mark.parametrize(
    ("ttl", "tier", "enforced", "duplicate", "forwarded"),
    [
        (120, "user", True, False, True),
        (120, "guest", True, False, True),
        (30, "user", True, False, False),
        (-1, "user", True, False, False),
        (120, "first-party", True, False, False),
        (120, "user", False, False, False),
        (120, "user", True, True, False),
    ],
)
async def test_studio_keeps_a_visitor_token_only_on_v2_with_time_left(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ttl: int,
    tier: str,
    enforced: bool,
    duplicate: bool,
    forwarded: bool,
) -> None:
    seen: list[dict[str, str]] = []

    async def probe(*_args: object) -> JSONResponse:
        set_supplied_caller(conversation_caller("test"))
        seen.extend(
            vouched_caller_headers("relay", path=path)
            for path in [
                "/v2/components",
                "/api/presentation/components",
                "/v2/../v1/components",
                "https://outside.invalid/v2/components",
            ]
        )
        seen.append(
            shared_work_context(surface="studio").run(
                vouched_caller_headers, "relay", path="/v2/components"
            )
        )
        return JSONResponse({"ok": True})

    monkeypatch.setattr(turn_route, "acquire_or_conflict", probe)
    settings = Settings(studio_api_token="internal" if enforced else None)
    studio = cast("StudioRunner", SimpleNamespace(store=_no_conversation()))
    app = FastAPI()
    app.include_router(create_studio_router(studio, settings=settings))
    token = _token(ttl, tier)
    headers = [("authorization", "Bearer internal"), (VISITOR_TOKEN_HEADER, token)]
    if duplicate:
        headers.append((VISITOR_TOKEN_HEADER, token))

    with caplog.at_level(logging.DEBUG):
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="https://harness.test"
        ) as client:
            response = await client.post(
                "/api/studio/turn",
                json={
                    "kind": "turn.request",
                    "schema_version": 1,
                    "conversation_id": "test",
                    "message": "Question",
                },
                headers=headers,
            )

    assert response.status_code == 200, response.text
    assert seen[0].get("Authorization") == (f"Bearer {token}" if forwarded else None)
    assert all("Authorization" not in request for request in seen[1:])
    assert current_visitor_token.get() is None
    assert token not in caplog.text


@pytest.mark.parametrize(
    ("values", "saved"),
    [([], True), ([""], False), (["not-a-token"], False), ([_token(120), _token(120)], False)],
    ids=["none", "blank", "malformed", "repeated"],
)
async def test_only_a_request_that_sends_no_sign_in_makes_a_component_with_no_owner(
    values: list[str], saved: bool
) -> None:
    posted: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        posted.append(request)
        return _created()

    async def turn() -> WriteReply | Refusal:
        name_visitor(values or None, None, settings=Settings(studio_api_token="internal"))
        set_supplied_caller(conversation_caller("test"))
        async with PlatformAssembler(
            settings=PresentationSettings(
                api_readers=Readers(native=True),
                dfo_caller_principal=SecretStr("relay"),
                live_refresh_principal=SecretStr("live-refresh"),
            ),
            transport=StubTransport(reply, apis=PresentationSettings().dfo_apis_url),
        ) as assembler:
            return await assembler.create_component(
                intent={"kind": "note", "text": "A note"}, caller=Caller.FIRST_PARTY
            )

    # A task of its own, so the request's context variables end with it.
    written = await asyncio.create_task(turn())

    assert len(posted) == saved
    if saved:
        assert isinstance(written, WriteReply)
        assert written.tokenless is True
    else:
        assert isinstance(written, Refusal)
        assert written.error == "authentication_required"


@pytest.mark.parametrize(
    ("ttl", "address_headers", "enforced", "uses_address"),
    [
        (120, ["trusted"], True, False),
        (None, ["trusted"], True, True),
        (None, ["trusted", "trusted"], True, False),
        (None, ["user:invalid"], True, False),
        # A process with no Studio token trusts neither header, so the visitor's sign-in
        # is unread and the component has no owner.
        (10, ["trusted"], False, False),
    ],
)
async def test_studio_component_uses_address_only_for_a_visitor_with_no_sign_in(
    monkeypatch: pytest.MonkeyPatch,
    ttl: int | None,
    address_headers: list[str],
    enforced: bool,
    uses_address: bool,
) -> None:
    account = "user:" + "a" * 32
    address = "ip:" + "b" * 32
    token = None if ttl is None else _token(ttl)
    observed: list[httpx2.Request] = []
    other_routes: list[dict[str, str]] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        observed.append(request)
        return _created()

    async def probe(_store: object, principal: str, conversation_id: str) -> JSONResponse:
        turn_route.name_callers(principal, conversation_id, account if enforced else None)
        async with PlatformAssembler(
            settings=PresentationSettings(
                api_readers=Readers(native=True),
                dfo_caller_principal=SecretStr("relay"),
                live_refresh_principal=SecretStr("live-refresh"),
            ),
            transport=StubTransport(reply, apis=PresentationSettings().dfo_apis_url),
        ) as assembler:
            written = await assembler.create_component(
                intent={"kind": "note", "text": "A note"}, caller=Caller.FIRST_PARTY
            )
        assert isinstance(written, WriteReply)
        other_routes.extend(
            vouched_caller_headers("relay", path=path)
            for path in (
                "/v2/components",
                "/api/presentation/components",
            )
        )
        return JSONResponse({"ok": True})

    monkeypatch.setattr(turn_route, "acquire_or_conflict", probe)
    settings = Settings(studio_api_token="internal" if enforced else None)
    studio = cast("StudioRunner", SimpleNamespace(store=_no_conversation()))
    app = FastAPI()
    app.include_router(create_studio_router(studio, settings=settings))
    headers = [
        ("authorization", "Bearer internal"),
        ("x-dfo-caller", account),
    ]
    if token is not None:
        headers.append((VISITOR_TOKEN_HEADER, token))
    headers += [
        ("x-dfo-studio-address", address if value == "trusted" else value)
        for value in address_headers
    ]
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://harness"
    ) as client:
        response = await client.post(
            "/api/studio/turn",
            headers=headers,
            json={
                "kind": "turn.request",
                "schema_version": 1,
                "conversation_id": "test",
                "message": "Question",
            },
        )

    assert response.status_code == 200, response.text
    (request,) = observed
    assert request.method == "POST" and request.url.path == "/v2/components"
    expected = address if uses_address else account if enforced else None
    assert request.headers.get("x-dfo-end-caller") == expected
    assert request.headers.get("authorization") == (
        f"Bearer {token}" if token is not None and enforced else None
    )
    assert all(
        item.get("x-dfo-end-caller") == (account if enforced else None) for item in other_routes
    )
    assert current_studio_address.get() is None
