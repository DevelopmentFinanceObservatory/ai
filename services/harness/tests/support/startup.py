"""Serve the mounted API contract and the two authenticated startup controls."""

from collections.abc import Callable

import httpx2
from common.apis.client import PRINCIPAL_HEADER
from testkit.v2_contract import contract, problem_response

GRANT_CHECK = "/internal/presentation/datasets/none/versions/none/recipe"


def startup_handler(
    seen: list[str], *, publish: str, refresh: str, missing: str | None = None
) -> Callable[[httpx2.Request], httpx2.Response]:
    paths = {
        path: methods
        for path, methods in contract()["paths"].items()
        if path.startswith("/internal/")
        and not any(
            isinstance(op, dict) and op.get("operationId") == missing for op in methods.values()
        )
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.path)
        if request.url.path == "/v2/openapi.json":
            return httpx2.Response(200, json={"paths": paths})
        if request.url.path == GRANT_CHECK:
            if missing == "refresh_grant" or request.headers[PRINCIPAL_HEADER] != refresh:
                return problem_response("forbidden")
            return problem_response("version_unknown")
        assert request.url.path == "/internal/search/stated-scope"
        assert request.headers[PRINCIPAL_HEADER] == publish
        return httpx2.Response(
            200,
            json={
                "readings": [
                    {
                        "entries": [],
                        "total": True,
                        "sums_providers": False,
                        "mentions": [],
                        "named_years": [],
                        "projection": False,
                    }
                ]
            },
        )

    return handler
