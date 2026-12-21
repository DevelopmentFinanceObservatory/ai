"""`StubTransport` holds each reply to a contract path to the pinned contract."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx2
import pytest
from testkit.stub_transport import (
    AUDIT_ENV,
    REPORT_ENV,
    StubTransport,
    off_contract,
    taken_refusals,
)
from testkit.v2_contract import problem

_DATASET = "/v2/datasets/spec_" + "0" * 32
_COMPONENT = "/v2/components/comp_" + "0" * 26
_JSON = {"content-type": "application/json"}
_PROBLEM = {"content-type": "application/problem+json"}


@pytest.fixture(autouse=True)
def _enforcing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The check refuses here, whatever mode the run lists replies in, and each refusal is
    the test's own."""
    monkeypatch.delenv(REPORT_ENV, raising=False)
    monkeypatch.delenv(AUDIT_ENV, raising=False)
    yield
    taken_refusals()


def _component(**members: object) -> dict[str, object]:
    return {"id": "comp_" + "0" * 26, "kind": "note", "revision": 1, **members}


def _served(
    path: str,
    reply: Callable[[], httpx2.Response],
    method: str = "GET",
    *,
    base_url: str = "http://apis",
) -> int:
    transport = StubTransport(lambda _: reply(), apis="http://apis")
    with httpx2.Client(transport=transport, base_url=base_url) as c:
        return c.request(method, path).status_code


@pytest.mark.parametrize(
    ("path", "reply"),
    [
        (_DATASET, lambda: httpx2.Response(404, json=problem("not_found"), headers=_PROBLEM)),
        (_COMPONENT, lambda: httpx2.Response(200, json=_component())),
        ("/api/presentation/release", lambda: httpx2.Response(200, json={"any": "body"})),
        ("http://graph.test/v2/node", lambda: httpx2.Response(200, json={"data": {}})),
        ("http://apis:8080/v2/unheard-of", lambda: httpx2.Response(200, json={})),
        (
            _DATASET,
            lambda: off_contract(httpx2.Response(418, json={}), reason="an unknown status"),
        ),
    ],
    ids=[
        "problem",
        "component",
        "version-1-surface",
        "graph-origin",
        "another-port",
        "declared-off-contract",
    ],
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
        (_DATASET, lambda: httpx2.Response(200), "GET"),
        (_DATASET, lambda: httpx2.Response(200, headers=_JSON), "GET"),
        ("/v2/datasets", lambda: httpx2.Response(201, headers=_JSON), "POST"),
        (_DATASET, lambda: httpx2.Response(404, headers=_PROBLEM), "GET"),
        (_DATASET, lambda: httpx2.Response(200, json={}), "HEAD"),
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
        "empty-200",
        "empty-json-200",
        "empty-201",
        "empty-404",
        "head-with-a-body",
    ],
)
def test_a_reply_the_contract_refuses_fails_the_test(
    path: str, reply: Callable[[], httpx2.Response], method: str
) -> None:
    with pytest.raises(AssertionError):
        _served(path, reply, method)


def test_a_head_is_answered_with_no_body() -> None:
    assert _served(_DATASET, lambda: httpx2.Response(200, headers=_JSON), "HEAD") == 200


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
        ),
        apis="http://apis",
    )
    async with (
        httpx2.AsyncClient(transport=transport, base_url="http://apis") as client,
        client.stream("POST", "/v2/search/resolve") as response,
    ):
        assert response.status_code == 200
        with pytest.raises(httpx2.ReadError):
            await response.aread()


def test_the_audit_checks_marked_replies_and_fails_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv(AUDIT_ENV, str(audit))
    marked = off_contract(httpx2.Response(418, json={}), reason="an unknown status")
    assert _served(_DATASET, lambda: marked) == 418
    assert _served(_DATASET, lambda: httpx2.Response(200, json={"id": 7})) == 200
    lines = [json.loads(line) for line in audit.read_text().splitlines()]
    assert [(line["mark"], line["error"] is not None) for line in lines] == [
        ("an unknown status", True),
        (None, True),
    ]
