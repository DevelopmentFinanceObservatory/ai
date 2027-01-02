"""The response of a Studio stream, which relays the frames its owner puts on a channel as SSE. It
imports neither the conversation nor the store.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from typing import override

from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.types import Receive, Scope, Send

SSE_MEDIA_TYPE = "text/event-stream"

# Seconds without a frame before a `: ka` comment goes out.
KEEPALIVE_S = 5.0

# `None` ends the channel.
type Channel = asyncio.Queue[BaseModel | None]


class StudioStream(StreamingResponse):
    """However its ASGI call ends, it sets the client-gone flag and waits, shielded, for the owner
    to finish.
    """

    def __init__(
        self,
        *,
        channel: Channel,
        owner: asyncio.Task[None],
        gone: asyncio.Event,
        headers: Mapping[str, str] | None = None,
        keepalive_s: float = KEEPALIVE_S,
    ) -> None:
        super().__init__(self._serialised(), headers=headers, media_type=SSE_MEDIA_TYPE)
        self._channel = channel
        self._owner = owner
        self._gone = gone
        self._keepalive_s = keepalive_s

    async def _serialised(self) -> AsyncIterator[str]:
        while True:
            try:
                frame = await asyncio.wait_for(self._channel.get(), timeout=self._keepalive_s)
            except TimeoutError:
                yield ": ka\n\n"
                continue
            if frame is None:
                return
            yield f"data: {frame.model_dump_json(exclude_none=True)}\n\n"

    @override
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._gone.set()
            await asyncio.shield(self._owner)
