"""Serve the reads the harness makes at startup."""

from collections.abc import Callable

import httpx2
from common.apis.client import PRINCIPAL_HEADER
from testkit.v2_contract import problem_response

STATED_SCOPE = "/internal/search/stated-scope"
GRANT_CHECK = "/internal/presentation/datasets/none/versions/none/recipe"
GRAPH_CHECK = "/internal/graph/codes"
COMPONENT_CHECK = "/v2/components"
# The parameter each read of an optional route group is refused for, and what it sends.
_REFUSED_READS = {
    GRAPH_CHECK: ("code_system", {}),
    COMPONENT_CHECK: ("page_size", {"page_size": "0"}),
}


def startup_handler(
    seen: list[str], *, publish: str, refresh: str, missing: str | None = None
) -> Callable[[httpx2.Request], httpx2.Response]:
    """Answer each read, recording each path in `seen`. `missing` names the path dfo-apis
    does not serve, or the grant it refuses."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.path)
        if request.url.path == missing:
            return problem_response("not_found")
        if request.url.path == GRANT_CHECK:
            if missing == "refresh_grant" or request.headers[PRINCIPAL_HEADER] != refresh:
                return problem_response("forbidden")
            return problem_response("version_unknown")
        if request.url.path in _REFUSED_READS:
            parameter, sent = _REFUSED_READS[request.url.path]
            assert (request.method, dict(request.url.params)) == ("GET", sent)
            if request.url.path == GRAPH_CHECK:
                assert request.headers[PRINCIPAL_HEADER] == refresh
            return problem_response("request_invalid", parameter=parameter)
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
