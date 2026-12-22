"""Helpers the upstream/test_client tests share with other test modules."""

import json
from collections.abc import Awaitable, Callable, Coroutine, Mapping

import httpx2
from common.apis.auth import TOKEN_HEADER, ApisAuthError, AuthProvider
from data_mcp.settings import Settings
from data_mcp.upstream.client import (
    UpstreamClient,
)
from fastmcp.client.client import CallToolResult
from mcp.types import TextContent
from testkit.stub_transport import StubTransport

SyncHandler = Callable[[httpx2.Request], httpx2.Response]
Handler = SyncHandler | Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]


def _settings(**overrides: object) -> Settings:
    """Settings tuned for fast tests, with short timeouts, near-zero backoff, and a generous budget."""
    defaults: dict[str, object] = {
        "upstream_connect_timeout_s": 1.0,
        "upstream_read_timeout_s": 1.0,
        "upstream_retry_budget_s": 10.0,
        "upstream_max_attempts": 3,
        "upstream_backoff_base_s": 0.01,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _recording_sleep() -> tuple[list[float], Callable[[float], Awaitable[None]]]:
    delays: list[float] = []

    async def sleep(seconds: float) -> None:
        delays.append(seconds)

    return delays, sleep


def _client(
    handler: Handler, *, settings: Settings | None = None, **kwargs: object
) -> UpstreamClient:
    settings = settings or _settings()
    return UpstreamClient(
        settings=settings,
        transport=StubTransport(handler, apis=settings.dfo_apis_url),
        **kwargs,
    )


ID_TOKEN = "Bearer test-id-token"


def id_token_auth(*, mints: int | None = None) -> AuthProvider:
    """An auth hook sending `ID_TOKEN` in `TOKEN_HEADER`, which fails with
    `ApisAuthError` once it has answered `mints` calls, when `mints` is set."""
    answered = 0

    async def auth() -> Mapping[str, str]:
        nonlocal answered
        if mints is not None and answered >= mints:
            raise ApisAuthError("metadata server unreachable: ConnectError")
        answered += 1
        return {TOKEN_HEADER: ID_TOKEN}

    return auth


def _problem_body(*, code: str, retryable: bool, **extra: object) -> bytes:
    payload: dict[str, object] = {
        "code": code,
        "title": "refused",
        "detail": "because",
        "retryable": retryable,
        "trace_id": "trace-1",
        "capability_version": "v1",
        **extra,
    }
    return json.dumps(payload).encode()


def text_of(result: CallToolResult) -> str:
    """The text of a tool result's first content block.

    `CallToolResult.content` is a union of five block types and only `TextContent`
    carries `.text`; every test here expects a text response, so narrow once here
    instead of asserting `isinstance` at each call site.
    """
    block = result.content[0]
    assert isinstance(block, TextContent), f"expected text content, got {type(block).__name__}"
    return block.text


def _counting_handler(response: httpx2.Response) -> tuple[list[httpx2.Request], Handler]:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return response

    return requests, handler
