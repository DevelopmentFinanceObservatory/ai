"""`StubTransport` holds each reply to a contract path to the pinned contract."""

from __future__ import annotations

from collections.abc import Callable

import httpx2
import pytest
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem

_DATASET = "/v2/datasets/spec_" + "0" * 32
_COMPONENT = "/v2/components/comp_" + "0" * 26
_PROBLEM = {"content-type": "application/problem+json"}


def _component(**members: object) -> dict[str, object]:
    return {"id": "comp_" + "0" * 26, "kind": "note", "revision": 1, **members}


def _served(path: str, reply: Callable[[], httpx2.Response], method: str = "GET") -> int:
    with httpx2.Client(transport=StubTransport(lambda _: reply()), base_url="http://apis") as c:
        return c.request(method, path).status_code


@pytest.mark.parametrize(
    ("path", "reply"),
    [
        (_DATASET, lambda: httpx2.Response(404, json=problem("not_found"), headers=_PROBLEM)),
        (_COMPONENT, lambda: httpx2.Response(200, json=_component())),
        ("/api/presentation/release", lambda: httpx2.Response(200, json={"any": "body"})),
        (
            _DATASET,
            lambda: off_contract(httpx2.Response(418, json={}), reason="an unknown status"),
        ),
    ],
    ids=["problem", "component", "outside-the-contract", "declared-off-contract"],
)
def test_a_reply_the_contract_admits_is_served(
    path: str, reply: Callable[[], httpx2.Response]
) -> None:
    assert _served(path, reply) == reply().status_code


@pytest.mark.parametrize(
    ("path", "reply", "method"),
    [
        (_DATASET, lambda: httpx2.Response(418, json={}), "GET"),
        (_DATASET, lambda: httpx2.Response(200, json={"id": 7}), "GET"),
        (_DATASET, lambda: httpx2.Response(200, text="<html>"), "GET"),
        (
            _DATASET,
            lambda: httpx2.Response(
                404, json={**problem("not_found"), "status": 500}, headers=_PROBLEM
            ),
            "GET",
        ),
        (
            _DATASET,
            lambda: httpx2.Response(400, json=problem("request_invalid"), headers=_PROBLEM),
            "GET",
        ),
        (_DATASET, lambda: httpx2.Response(308), "GET"),
        (_COMPONENT, lambda: httpx2.Response(200, json=_component(cite={})), "GET"),
        (
            _COMPONENT,
            lambda: httpx2.Response(200, json=_component(payload={"chart": {}})),
            "GET",
        ),
        ("/v2/unheard-of", lambda: httpx2.Response(200, json={}), "GET"),
    ],
    ids=[
        "undeclared-status",
        "wrong-body",
        "wrong-media-type",
        "problem-status-differs",
        "code-off-the-route",
        "no-location",
        "removed-cite",
        "removed-payload-chart",
        "no-such-operation",
    ],
)
def test_a_reply_the_contract_refuses_fails_the_test(
    path: str, reply: Callable[[], httpx2.Response], method: str
) -> None:
    with pytest.raises(AssertionError):
        _served(path, reply, method)


def test_an_off_contract_reply_names_its_reason() -> None:
    with pytest.raises(ValueError, match="reason"):
        off_contract(httpx2.Response(418), reason=" ")


async def test_an_event_stream_is_served_unread() -> None:
    async def events():
        yield b"event: answer\n"
        raise httpx2.ReadError("cut")

    transport = StubTransport(
        lambda _: httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=events()
        )
    )
    async with (
        httpx2.AsyncClient(transport=transport, base_url="http://apis") as client,
        client.stream("POST", "/v2/search/resolve") as response,
    ):
        assert response.status_code == 200
        with pytest.raises(httpx2.ReadError):
            await response.aread()
