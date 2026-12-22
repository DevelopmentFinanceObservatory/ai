"""The transport the suites serve stub replies through, and the check each reply meets.

`StubTransport` is an `httpx2.MockTransport` built with the dfo-apis origin the client under
test uses (`apis`), or `apis=None` for a transport that stands in for another service alone,
such as Jev, a metadata server or a storage bucket. It holds each reply to that origin to
the pinned contract, by operation and status (`v2_contract.check_reply`): a JSON body, the
media type, the headers dfo-ai reads and, on a problem, its `code` and `status`. A path on
that origin the contract has no operation for is refused, except under `/api/`, dfo-apis'
version 1 surface, which the version 2 contract does not describe (`_V1_SURFACE`). A reply
to any other origin, such as the graph's `/v2/node` or a model API's, is served as the
handler returns it. A test that serves a reply outside the contract on purpose, such as an
unknown status or a malformed body, declares it with `off_contract`, which names the reason.

`testkit.apis_clients` runs the same check where dfo-ai's clients receive a reply, so a
reply served another way is held to the contract too.

Two environment variables turn the check into a lister for one run. Under
`STUB_TRANSPORT_REPORT`, each refusal is appended to that file as a JSON line and the reply
is served. Under `STUB_TRANSPORT_AUDIT`, marks are ignored, and every reply from dfo-apis is
checked and appended to that file with its mark's reason, or `null`, beside the violation,
or `null` when the contract admits it; the reply is served. `testkit.refusals_plugin` says
so in the run's output and refuses both variables in CI.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Coroutine
from typing import override

import httpx2

from testkit.refusals import refuse
from testkit.v2_contract import reply_refusal

# The response extension `off_contract` sets.
_OFF_CONTRACT = "testkit_off_contract"
# The response extension holding each method and path a reply was admitted or listed for, so
# it is checked and listed once for each.
_CHECKED = "testkit_checked"
REPORT_ENV = "STUB_TRANSPORT_REPORT"
AUDIT_ENV = "STUB_TRANSPORT_AUDIT"
_DEFAULT_PORTS = {"http": 80, "https": 443}
# dfo-apis' version 1 routes, outside the version 2 contract the check reads.
_V1_SURFACE = "/api/"


type Handler = (
    Callable[[httpx2.Request], httpx2.Response]
    | Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]
)


def off_contract(response: httpx2.Response, *, reason: str) -> httpx2.Response:
    """`response`, served unchecked because it is outside the contract on purpose, for
    `reason`."""
    if not reason.strip():
        raise ValueError("an off-contract reply names its reason")
    response.extensions[_OFF_CONTRACT] = reason
    return response


def origin(url: str | httpx2.URL) -> tuple[str, str, int]:
    """The scheme, host and port of `url`, the port its scheme's default where unstated."""
    parsed = httpx2.URL(url)
    return parsed.scheme, parsed.host, parsed.port or _DEFAULT_PORTS.get(parsed.scheme, 0)


def _append(file: str, line: dict[str, object]) -> None:
    with open(file, "a") as handle:
        handle.write(json.dumps(line) + "\n")


async def checked_reply(request: httpx2.Request, response: httpx2.Response) -> None:
    """`hold_reply`, once a JSON `response` is read.

    Raises:
        AssertionError: the operation does not admit `response`, and nothing marks it
            `off_contract`.
    """
    if _json(response):
        await response.aread()
    hold_reply(request, response)


def hold_reply(
    request: httpx2.Request, response: httpx2.Response, *, body_alone: bool = False
) -> httpx2.Response:
    """`response`, which dfo-apis answers `request` with, held to the contract, unless it was
    held to it for that method and path already. The caller reads the body of a
    JSON `response` first. `body_alone` is `reply_refusal`'s.

    Raises:
        AssertionError: the operation does not admit `response`, and nothing marks it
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
    """`httpx2.MockTransport` whose replies to the dfo-apis origin `apis` are held to the
    contract; `handler` answers every request, to any origin. `apis=None` states that the
    transport serves no dfo-apis origin."""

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
    """Whether `response` is JSON, the one kind of body the check reads: an event stream
    or file body is served as the handler streams it."""
    return response.headers.get("content-type", "").split(";")[0].strip().endswith("json")


def checked_body[T](
    method: str, path: str, status: int, body: T, *, off_contract_reason: str | None = None
) -> T:
    """`body`, held to the contract as the JSON reply `status` to `method path`, as
    `StubTransport` holds a reply.

    A fake that stands in for the dfo-apis client and returns parsed bodies calls this on
    each body it returns, so a stale shape fails as it would through the transport. A body
    outside the contract on purpose names its reason (`off_contract_reason`), as
    `off_contract` does for a reply.

    Raises:
        AssertionError: the operation does not admit `body` under `status`.
    """
    media = "application/problem+json" if status >= 400 else "application/json"
    request = httpx2.Request(method, f"http://apis.fake{path}")
    response = httpx2.Response(status, json=body, headers={"content-type": media})
    if off_contract_reason is not None:
        off_contract(response, reason=off_contract_reason)
    hold_reply(request, response, body_alone=True)
    return body
