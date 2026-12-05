"""Helpers the search/test_tool tests share with other test modules."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

import httpx2

Handler = (
    Callable[[httpx2.Request], httpx2.Response]
    | Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]
)


def _json_handler(status: int, payload: dict[str, Any]) -> Handler:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=payload)

    return handler
