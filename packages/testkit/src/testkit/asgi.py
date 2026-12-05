"""Drive an ASGI app's lifespan by hand."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, MutableMapping
from contextlib import asynccontextmanager
from typing import Any

type Asgi = Callable[[MutableMapping[str, Any], Callable[..., Any], Callable[..., Any]], Any]


@asynccontextmanager
async def run_lifespan(app: Asgi) -> AsyncGenerator[None]:
    """Run `app`'s ASGI lifespan for the length of the block.

    `httpx2.ASGITransport` forwards no lifespan events, but a mounted FastMCP app's
    session manager and the services' stores start inside the app's lifespan, so an
    in-process MCP handshake needs the lifespan run explicitly. This replays the
    startup and shutdown events, including the `state` key Starlette's lifespan
    handling requires.
    """
    receive_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    startup_complete = asyncio.Event()
    shutdown_complete = asyncio.Event()

    async def receive() -> MutableMapping[str, Any]:
        return await receive_queue.get()

    async def send(message: MutableMapping[str, Any]) -> None:
        if message["type"] == "lifespan.startup.complete":
            startup_complete.set()
        elif message["type"] == "lifespan.shutdown.complete":
            shutdown_complete.set()

    task = asyncio.create_task(app({"type": "lifespan", "state": {}}, receive, send))
    await receive_queue.put({"type": "lifespan.startup"})
    await asyncio.wait(
        {task, asyncio.ensure_future(startup_complete.wait())},
        return_when=asyncio.FIRST_COMPLETED,
    )
    if task.done():
        task.result()  # surface a startup failure instead of hanging forever
    try:
        yield
    finally:
        await receive_queue.put({"type": "lifespan.shutdown"})
        await asyncio.wait(
            {task, asyncio.ensure_future(shutdown_complete.wait())},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not task.done():
            await task
