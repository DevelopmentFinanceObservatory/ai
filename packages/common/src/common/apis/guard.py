"""Reject legacy route targets on a native transport."""

from __future__ import annotations

import posixpath
from urllib.parse import unquote

import httpx2

from common.apis.errors import LiveApisError


def forbid_legacy_api(url: httpx2.URL) -> None:
    """Refuse a legacy destination before a client sends credentials or a body."""
    path = url.path
    # Request hooks see the final URL of every hop before the HTTP transport sends it.
    # Check escaped path separators and dot segments as well as a literal /api path.
    for _ in range(4):
        rooted = "/" + path.replace("\\", "/").lstrip("/").lower()
        if any(
            candidate == "/api" or candidate.startswith(("/api/", "/api;"))
            for candidate in (rooted, posixpath.normpath(rooted))
        ):
            break
        decoded = unquote(path)
        if decoded == path:
            return
        path = decoded
    raise LiveApisError(
        status=None,
        code="legacy_route_disabled",
        retryable=False,
        detail="The native API reader cannot send a legacy request.",
    )


async def native_request_guard(request: httpx2.Request) -> None:
    """The request hook of every dfo-apis client."""
    forbid_legacy_api(request.url)
