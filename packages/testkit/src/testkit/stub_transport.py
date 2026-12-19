"""The one transport the suites serve stub replies through.

`StubTransport` is an `httpx2.MockTransport` that holds each reply it serves to a path the
pinned dfo-apis contract covers (`/v2`, `/v/`, `/internal/`) to that contract, by operation
and status (`v2_contract.check_reply`): the body, its media type, the headers dfo-ai reads
and, on a problem, its `code` and `status`. A reply to any other path, such as a model
API's or the graph's, is served as the handler returns it. A test that serves a reply
outside the contract on purpose, such as an unknown status or a malformed body, declares it
with `off_contract`, which names the reason. `tests/test_stub_transport_sweep.py` refuses
any other way of serving replies in the suites.
"""

from __future__ import annotations

import json
import os
from typing import override

import httpx2

from testkit.v2_contract import check_reply

# The paths the contract covers.
_CONTRACT_PATHS = ("/v2/", "/v/", "/internal/")
# The response extension `off_contract` sets.
_OFF_CONTRACT = "testkit_off_contract"
# Set to a file path, each reply the contract refuses is appended there as a JSON line and
# served, so one run lists every refusal; unset, a refused reply fails its test.
REPORT_ENV = "STUB_TRANSPORT_REPORT"


def off_contract(response: httpx2.Response, *, reason: str) -> httpx2.Response:
    """`response`, served unchecked because it is outside the contract on purpose, for
    `reason`."""
    if not reason.strip():
        raise ValueError("an off-contract reply names its reason")
    response.extensions[_OFF_CONTRACT] = reason
    return response


def _checked(request: httpx2.Request, response: httpx2.Response) -> httpx2.Response:
    # The path as sent, so an id with an escaped `/` stays one segment.
    path = request.url.raw_path.split(b"?", 1)[0].decode()
    if (path == "/v2" or path.startswith(_CONTRACT_PATHS)) and _OFF_CONTRACT not in (
        response.extensions
    ):
        try:
            check_reply(request.method, path, response)
        except AssertionError as refused:
            report = os.environ.get(REPORT_ENV)
            if not report:
                raise
            line = {
                "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
                "method": request.method,
                "path": path,
                "status": response.status_code,
                "error": str(refused)[:600],
            }
            with open(report, "a") as file:
                file.write(json.dumps(line) + "\n")
    return response


class StubTransport(httpx2.MockTransport):
    """`httpx2.MockTransport` whose replies to contract paths are held to the contract."""

    @override
    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        response = super().handle_request(request)
        if _json(response):
            response.read()
        return _checked(request, response)

    @override
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        response = await super().handle_async_request(request)
        if _json(response):
            await response.aread()
        return _checked(request, response)


def _json(response: httpx2.Response) -> bool:
    """Whether `response` is JSON, the one kind of body the check reads: an event stream
    or file body is served as the handler streams it."""
    return response.headers.get("content-type", "").split(";")[0].strip().endswith("json")
