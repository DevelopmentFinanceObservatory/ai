"""Studio resume helpers: the resume body, frame decoding and the leaving poster."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI
from testkit.harness.studio_routes import AUTH
from testkit.harness.turn_driver import CONVERSATION

# Every wait in this file is bounded by this, so a turn that hangs fails.
DEADLINE_S = 10.0


def decoded_frames(chunks: list[bytes]) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for chunk in chunks
        for line in chunk.decode().splitlines()
        if line.startswith("data: ")
    ]


async def post_then_leave(
    app: FastAPI, path: str, body: Mapping[str, Any], leave: asyncio.Event
) -> list[dict[str, Any]]:
    """POST `body` to `path` over the ASGI interface and read the stream
    until `leave` is set, when the client disconnects. Returns the frames
    read once the response has returned, which it does only after the
    stream's owner has made its closing write."""
    chunks: list[bytes] = []
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        await leave.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"studio.test"),
            (b"content-type", b"application/json"),
            (b"authorization", AUTH["Authorization"].encode()),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("studio.test", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=DEADLINE_S)
    return decoded_frames(chunks)


async def leave_once(
    app: FastAPI, path: str, body: Mapping[str, Any], entered: asyncio.Event
) -> list[dict[str, Any]]:
    """POST `body` and leave once `entered` is set: the client closes the page
    while the turn waits on a call."""
    leave = asyncio.Event()
    posting = asyncio.ensure_future(post_then_leave(app, path, body, leave))
    await asyncio.wait_for(entered.wait(), timeout=DEADLINE_S)
    leave.set()
    return await posting


def resume_body(turn_index: int, conversation_id: str = CONVERSATION) -> dict[str, Any]:
    return {
        "kind": "turn.resume",
        "schema_version": 1,
        "conversation_id": conversation_id,
        "turn_index": turn_index,
    }
