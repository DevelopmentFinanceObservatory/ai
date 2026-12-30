"""Serve the two authenticated reads the harness makes at startup."""

from collections.abc import Callable

import httpx2
from common.apis.client import PRINCIPAL_HEADER
from testkit.v2_contract import problem_response

STATED_SCOPE = "/internal/search/stated-scope"
GRANT_CHECK = "/internal/presentation/datasets/none/versions/none/recipe"


def startup_handler(
    seen: list[str], *, publish: str, refresh: str, missing: str | None = None
) -> Callable[[httpx2.Request], httpx2.Response]:
    """Answer both reads, recording each path in `seen`. `missing` names the path dfo-apis
    does not serve, or the grant it refuses."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.path)
        if request.url.path == missing:
            return problem_response("not_found")
        if request.url.path == GRANT_CHECK:
            if missing == "refresh_grant" or request.headers[PRINCIPAL_HEADER] != refresh:
                return problem_response("forbidden")
            return problem_response("version_unknown")
        assert request.url.path == STATED_SCOPE
        if missing == "publish_grant" or request.headers[PRINCIPAL_HEADER] != publish:
            return problem_response("forbidden")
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
