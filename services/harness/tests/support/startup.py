"""Serve the mounted API contract and the two authenticated startup controls."""

from collections.abc import Callable

import httpx2
from common.apis.client import PRINCIPAL_HEADER
from testkit.v2_contract import contract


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
        if request.url.path == "/internal/graph/nodes":
            assert request.headers[PRINCIPAL_HEADER] == refresh
            assert request.url.params["id"] == "country/KEN"
            if missing == "unrecognised_place":
                return httpx2.Response(
                    200,
                    json={"mode": "batch", "items": [{"id": "country/KEN", "status": "not_held"}]},
                )
            return httpx2.Response(
                200,
                json={
                    "mode": "batch",
                    "items": [
                        {
                            "id": "country/KEN",
                            "kind": "place",
                            "label": "Kenya",
                            "origin": "base",
                            "description": "A country in East Africa.",
                            "detail": {
                                "ref": "country/KEN",
                                "label": "Kenya",
                                "types": ["Country"],
                                "description": "A country in East Africa.",
                                "links": {},
                                "gaps": [],
                                "built_from": {
                                    "code_index": "4cca1fe7ac6b4a9c7b91f7d445f7917f77ae0dac6d6bf8200d68fbc364b2ceb5"
                                },
                                "kind": "country",
                                "country": {"contained_in": [], "membership": None},
                            },
                        }
                    ],
                },
            )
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
