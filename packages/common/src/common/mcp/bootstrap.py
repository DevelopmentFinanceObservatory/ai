"""Process bootstrap shared by the three MCP services: middleware, `/healthz` and `main`."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from common.service.auth import apply_gate
from common.service.logging import configure_logging
from common.service.settings import BaseServiceSettings
from common.telemetry.mcp_middleware import LangfuseSessionMiddleware, LangfuseToolIoMiddleware
from common.telemetry.tracing import init_telemetry


def install_middleware(mcp: FastMCP) -> None:
    """Add the Langfuse session and tool-I/O middleware, ahead of any the service adds."""
    mcp.add_middleware(LangfuseSessionMiddleware())
    mcp.add_middleware(LangfuseToolIoMiddleware())


def add_healthz(mcp: FastMCP) -> Callable[[Request], Awaitable[JSONResponse]]:
    """Register a `GET /healthz` that answers `{"status": "ok"}`, and return the handler,
    which the harness's parent `/healthz` calls per mounted child."""

    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    mcp.custom_route("/healthz", methods=["GET"])(healthz)
    return healthz


def start_process(*, service_name: str) -> None:
    """Configure logging and telemetry for a service started from its console script."""
    configure_logging()
    init_telemetry(service_name=service_name)


def serve(
    mcp: FastMCP,
    *,
    settings: BaseServiceSettings,
    logger: logging.Logger,
    start_message: str,
) -> None:
    """Gate `mcp`, log `start_message` (formatted with the port) on `logger`, and serve
    `mcp` over streamable HTTP."""
    # A service served here on its own spends up to 0.2 s of uvicorn's ticks, the 2 s
    # FastMCP gives open responses, and `SHUTDOWN_BUDGET_S` (7.5 s) of waits: 9.7 s,
    # which leaves 0.3 s of Cloud Run's 10 s for the closes no deadline bounds. Only the
    # harness image (`deploy/Dockerfile.ai`) is deployed; it runs every service in one
    # process, timed at `harness.server.GRACEFUL_SHUTDOWN_S`.
    apply_gate(mcp, token=settings.mcp_api_token, disabled=settings.mcp_auth_disabled)
    logger.info(start_message, settings.port)
    mcp.run(transport="streamable-http", host="0.0.0.0", port=settings.port)
