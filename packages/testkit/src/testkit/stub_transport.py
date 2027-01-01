"""The transport the suites serve stub replies through, and the check each reply meets.

Replies to the dfo-apis origin are checked against the pinned contract, except under `/api/`.
Replies to any other origin are served as the handler returns them.

Two environment variables turn the check into a lister for one run, appending JSON lines to the file
they name and serving every reply. `STUB_TRANSPORT_REPORT` lists each refusal.
`STUB_TRANSPORT_AUDIT` ignores `off_contract` marks and lists every reply from dfo-apis.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Coroutine
from typing import override

import httpx2

from testkit.refusals import refuse
from testkit.v2_contract import reply_refusal

_OFF_CONTRACT = "testkit_off_contract"
# Each method and path a reply was admitted or listed for, so it is checked and listed once for
# each.
_CHECKED = "testkit_checked"
REPORT_ENV = "STUB_TRANSPORT_REPORT"
AUDIT_ENV = "STUB_TRANSPORT_AUDIT"
_DEFAULT_PORTS = {"http": 80, "https": 443}
# dfo-apis' version 1 routes, which the version 2 contract does not describe.
_V1_SURFACE = "/api/"


type Handler = (
    Callable[[httpx2.Request], httpx2.Response]
    | Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]
)


def off_contract(response: httpx2.Response, *, reason: str) -> httpx2.Response:
    if not reason.strip():
        raise ValueError("an off-contract reply names its reason")
    response.extensions[_OFF_CONTRACT] = reason
    return response


def origin(url: str | httpx2.URL) -> tuple[str, str, int]:
    parsed = httpx2.URL(url)
    return parsed.scheme, parsed.host, parsed.port or _DEFAULT_PORTS.get(parsed.scheme, 0)


def _append(file: str, line: dict[str, object]) -> None:
    with open(file, "a") as handle:
        handle.write(json.dumps(line) + "\n")


async def checked_reply(request: httpx2.Request, response: httpx2.Response) -> None:
    if _json(response):
        await response.aread()
    hold_reply(request, response)


def hold_reply(
    request: httpx2.Request, response: httpx2.Response, *, body_alone: bool = False
) -> httpx2.Response:
    """Checks once for each method and path. The caller reads the body of a JSON `response` first.
    Raises `AssertionError` when the operation does not admit `response` and nothing marks it
    `off_contract`.
    """
    # The path as sent, so an id with an escaped `/` stays one segment.
    path = request.url.raw_path.split(b"?", 1)[0].decode()
    held: set[tuple[str, str]] = response.extensions.setdefault(_CHECKED, set())
    if path.startswith(_V1_SURFACE) or (request.method, path) in held:
        return response
    mark = response.extensions.get(_OFF_CONTRACT)
    line = {
        "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
        "method": request.method,
        "path": path,
        "status": response.status_code,
    }
    if audit := os.environ.get(AUDIT_ENV):
        refusal = reply_refusal(request.method, path, response, body_alone=body_alone)
        _append(audit, {**line, "mark": mark, "error": refusal and refusal[:600]})
    elif (
        mark is None
        and (refusal := reply_refusal(request.method, path, response, body_alone=body_alone))
        is not None
    ):
        if not (report := os.environ.get(REPORT_ENV)):
            refuse(refusal)
        _append(report, {**line, "error": refusal[:600]})
    held.add((request.method, path))
    return response


class StubTransport(httpx2.MockTransport):
    """`apis` is the dfo-apis origin the client under test uses, or `None` for a transport that
    serves no dfo-apis origin. `handler` answers every request, to any origin.
    """

    def __init__(self, handler: Handler, *, apis: str | httpx2.URL | None) -> None:
        super().__init__(handler)
        self._apis = None if apis is None else origin(apis)

    @override
    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        response = super().handle_request(request)
        if origin(request.url) != self._apis:
            return response
        if _json(response):
            response.read()
        return hold_reply(request, response)

    @override
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        response = await super().handle_async_request(request)
        if origin(request.url) != self._apis:
            return response
        await checked_reply(request, response)
        return response


def _json(response: httpx2.Response) -> bool:
    """JSON is the one kind of body the check reads. An event stream or file body is served as the
    handler streams it.
    """
    return response.headers.get("content-type", "").split(";")[0].strip().endswith("json")


def checked_body[T](
    method: str, path: str, status: int, body: T, *, off_contract_reason: str | None = None
) -> T:
    """`body` checked as the JSON reply `status` to `method path`, for a fake client that returns
    parsed bodies, so a stale shape fails as it would through the transport.
    """
    media = "application/problem+json" if status >= 400 else "application/json"
    request = httpx2.Request(method, f"http://apis.fake{path}")
    response = httpx2.Response(status, json=body, headers={"content-type": media})
    if off_contract_reason is not None:
        off_contract(response, reason=off_contract_reason)
    hold_reply(request, response, body_alone=True)
    return body
