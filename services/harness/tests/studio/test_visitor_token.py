"""A request's visitor bearer stays inside its admitted Studio turn."""

from __future__ import annotations

import base64
import json
import logging
import time
from types import SimpleNamespace
from typing import cast

import harness.studio.routes.turn as turn_route
import httpx2
import pytest
from common.service.caller import (
    VISITOR_TOKEN_HEADER,
    conversation_caller,
    current_visitor_token,
    set_supplied_caller,
    shared_work_context,
    vouched_caller_headers,
)
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from harness.settings import Settings
from harness.studio.routes.router import create_studio_router
from harness.studio.runner import StudioRunner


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
    studio = cast("StudioRunner", SimpleNamespace(store=object()))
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
