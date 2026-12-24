"""data-mcp's upstream client over a handler, for tests that serve its dfo-apis answers."""

from __future__ import annotations

import re
from collections.abc import Callable

import httpx2
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream.client import DATASETS_PREFIX, GATED_PREFIXES, UpstreamClient
from testkit.stub_transport import StubTransport

_DESCRIPTION_PATH = re.compile(r"/api/datasets/[^/]+/[^/]+/description")
DATASETS_CAPABILITIES = GATED_PREFIXES[DATASETS_PREFIX]


def problem(status: int, code: str, **members: object) -> httpx2.Response:
    return httpx2.Response(
        status,
        json={"code": code, "retryable": False, "detail": "refused", **members},
        headers={"content-type": "application/problem+json"},
    )


def data_mcp_client(
    handler: Callable[[httpx2.Request], httpx2.Response], *, caller_principal: str | None = None
) -> UpstreamClient:
    """data-mcp's upstream client over `handler`, holding `caller_principal` as
    `DFO_CALLER_PRINCIPAL` when one is given.

    A version's description (`GET /api/datasets/{id}/{content_version}/description`)
    answers 404 `not_found`, as apis does for a version stored without a record, so
    `get_data` renders its digest without a description. The Datasets capabilities route
    answers 200, so the client's probe after that 404 finds the surface mounted. Every
    other request reaches `handler`.
    """

    def answer(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if path == DATASETS_CAPABILITIES:
            return httpx2.Response(200, json={})
        if request.method == "GET" and _DESCRIPTION_PATH.fullmatch(path):
            return problem(404, "not_found")
        return handler(request)

    settings = DataMcpSettings(dfo_caller_principal=caller_principal)
    return UpstreamClient(
        settings=settings, transport=StubTransport(answer, apis=settings.dfo_apis_url)
    )
