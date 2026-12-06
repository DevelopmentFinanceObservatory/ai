"""Helpers the search/test_tool tests share with other test modules."""

from __future__ import annotations

from typing import Any

import httpx2

from .upstream_client import Handler


def _json_handler(status: int, payload: dict[str, Any]) -> Handler:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=payload)

    return handler
