"""dfo-apis' HTTP replies for `test_chart_intent_parity`, replayed or recorded.

`fixtures/cards/chart_parity/` maps each HTTP request the in-process servers send
dfo-apis (data-mcp's mints, artifact and graph reads, presentation-mcp's frame views and
writes, analysis-mcp's runner calls, the harness's recipe reads) to the replies deployed
dfo-apis gave it, in the order dfo-apis gave them. `platform` patches `httpx2.AsyncHTTPTransport`,
the transport every one of those clients sends through, so each server runs its own code
end to end and only dfo-apis' replies are replayed. It also puts back the graph reads the
suite's conftest replaces (`_REAL_GRAPH`), so they go to the recorded graph too.

A request is keyed by its method, its path and query with dfo-apis' origin left out, the
`x-dfo-` headers dfo-apis branches on (a secret one by presence, never by value), and its
body (`request_key`): a JSON body by its RFC 8785 form, less the members a client mints
afresh for each send at the one route it mints them for (`_MINTED`), any other body by
its SHA-256. A test answers a key's recorded replies in turn and refuses the next send
of it with 599 `unrecorded`, as it refuses a key with none, unless the key's route is a
poll (`_POLLED`), whose last reply repeats. Every client refuses a 599 as a transport
failure, so a test that sends a request more often than it was recorded fails. The
fixture keeps no credential, and a recording client is handed the same redacted reply:
an object-store redirect loses its signed query (a recording sends the read that follows
to the signed link dfo-apis gave), and a create's write token is replaced by a stand-in.

The fixture is a folder. `replies.json` maps each key to its replies, each a status, the
headers a client reads and the name of its body's file under `bodies/`. A body file is
named by the SHA-256 of its bytes, so a body dfo-apis gave more than once is stored once: a
JSON body as indented JSON (`.json`), any other body as the bytes dfo-apis sent (`.bin`), and
either gzip-compressed (`.gz`) where its bytes exceed `_PLAIN_LIMIT`, so every file stays
under the 5 MB the repository's pre-commit hook admits. A body is read byte for byte
(`.gitattributes` marks the folder `-text`, and the pre-commit fixers skip it), and a
body whose bytes no longer hash to its name refuses to replay. Each reply to a path the
pinned `/v2` contract covers is held to it as it is replayed or recorded
(`testkit.stub_transport.hold_reply`), so a reply the contract has moved past fails the test
that is served it.

Each test starts from empty process state: a conversation id of its own, no
materialisation or definition store (the servers' lifespans install fresh ones), no
series statistics held, no runner client and no data-mcp client, so the requests a test
sends do not hang on which tests ran before it in its process.

To record, run `record_chart_parity.py --origin` with the dfo-apis to record from, which
it passes on as `CHART_PARITY_APIS_URL`; recording without that variable is refused, and a
replay stands in `http://localhost:8083`. It runs the tests serially with
`CHART_PARITY_RECORD=1`: a send past a key's recorded replies goes to dfo-apis and its reply
joins them, and the fixture is written again at the end of each test, which then waits for as long as
its requests take at fifteen a minute. Recording under
xdist is refused, since each worker would write its own fixture.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import harness.pipeline.execution.statistics as executor_statistics
import httpx2
import pytest
import rfc8785
from analysis_mcp.runner import derived
from analysis_mcp.runner.derived import runner_holder
from common.materialisation.stores.holder import set_store as set_frame_store
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream import resolution
from data_mcp.upstream.holder import set_client as set_data_client
from presentation_mcp.settings import settings as presentation_settings
from testkit.stub_transport import hold_reply, off_contract

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "cards" / "chart_parity"
# The fixture's index, and the folder of reply bodies it names.
_INDEX = "replies.json"
_BODIES = "bodies"
# The size past which a body file is stored gzip-compressed, below the 5,000 KB
# `check-added-large-files` admits.
_PLAIN_LIMIT = 4_000_000
RECORD_ENV = "CHART_PARITY_RECORD"
# dfo-apis' origin, which keys leave out. Recording takes it from `CHART_PARITY_APIS_URL`;
# a replay sends nothing, and stands in the origin every service's settings default to.
APIS_URL_ENV = "CHART_PARITY_APIS_URL"
_APIS_ORIGIN = os.environ.get(APIS_URL_ENV, "http://localhost:8083").rstrip("/")
# The members a client draws afresh for each send, by the route it sends them to:
# presentation-mcp's write token for a create.
_MINTED = {("POST", "/api/presentation/components"): frozenset({"write_token"})}
# The routes a client polls, whose last recorded reply answers every later send. No
# request these tests send is a poll today.
_POLLED: frozenset[tuple[str, str]] = frozenset()
# The `x-dfo-` headers that carry a secret, keyed by presence alone.
_SECRET_HEADERS = frozenset(
    {
        "x-dfo-principal",
        "x-dfo-caller-principal",
        "x-dfo-write-token",
        "x-dfo-service-token",
        "x-dfo-visitor-token",
    }
)
# The object store dfo-apis' artifact links redirect to: its signed query is a
# credential until it expires, so it is neither kept nor keyed.
_SIGNED_HOST = "storage.googleapis.com"
# A create's write token, kept in the fixture as `_RECORDED_TOKEN`.
_TOKEN_KEY = "write_token"
_RECORDED_TOKEN = "cmw_recorded"
# The paths the pinned `/v2` contract covers, whose replies are held to it as they are
# replayed or recorded (`hold_reply`).
_CONTRACT_PATHS = ("/v2/", "/v/", "/internal/")
# The wait after a recorded test for each request it sent, under fifteen a minute in all.
_RECORDED_SEND_S = 4.5
# The reply headers a client reads.
_KEPT_HEADERS = ("content-type", "location", "retry-after")
_REAL_SEND = httpx2.AsyncHTTPTransport.handle_async_request
# What the suite's conftest replaces for every test, as production calls it: the runner
# client the analysis verbs build, and the graph reads that resolve and name entities.
_REAL_RUNNER_CLIENT = derived._default_client
_REAL_GRAPH = (
    (resolution, "resolve_entities", resolution.resolve_entities),
    (node_lookup, "describe_nodes", node_lookup.describe_nodes),
    (executor_statistics, "describe_nodes", executor_statistics.describe_nodes),
)


def _without(body: Any, minted: frozenset[str]) -> Any:
    if isinstance(body, dict):
        return {key: _without(value, minted) for key, value in body.items() if key not in minted}
    if isinstance(body, list):
        return [_without(value, minted) for value in body]
    return body


def _route(request: httpx2.Request) -> tuple[str, str]:
    return request.method, request.url.path


def request_key(request: httpx2.Request) -> str:
    """`request`'s key: its method, its URL less dfo-apis' origin (and less the signed
    query of an object-store read), its `x-dfo-` headers and its body."""
    content = request.content
    if not content:
        body = ""
    else:
        try:
            parsed = json.loads(content)
        except ValueError:
            body = "sha256:" + hashlib.sha256(content).hexdigest()
        else:
            minted = _MINTED.get(_route(request), frozenset())
            body = rfc8785.dumps(_without(parsed, minted)).decode()
    url = request.url.copy_with(query=None) if request.url.host == _SIGNED_HOST else request.url
    where = str(url).removeprefix(_APIS_ORIGIN)
    headers = sorted(
        f"{name}=<set>" if name in _SECRET_HEADERS else f"{name}={value}"
        for name, value in request.headers.items()
        if name.startswith("x-dfo-")
    )
    return " ".join([request.method, where, ",".join(headers), body])


@dataclass(frozen=True, kw_only=True)
class Exchange:
    """One request a test sent dfo-apis: its method, path and JSON body, and the
    status it was answered with."""

    method: str
    path: str
    body: Any
    status: int


class Platform:
    """dfo-apis as recorded: `replies` holds each key's replies in the order dfo-apis gave
    them, as the fixture's index names them (`recorded` reads one key's in full),
    `exchanges` each request a test sent, in order, with the status it was answered,
    and `conversation` the conversation id of the test running."""

    def __init__(self, path: Path = FIXTURE, *, record: bool = False) -> None:
        self.path = path
        self.record = record
        index = path / _INDEX
        self.replies: dict[str, list[dict[str, Any]]] = (
            json.loads(index.read_text()) if index.exists() else {}
        )
        # Each body read or recorded, by its file name.
        self._bodies: dict[str, bytes] = {}
        self._served: dict[str, int] = {}
        self.exchanges: list[Exchange] = []
        self.unrecorded: list[str] = []
        # The requests this test sent dfo-apis itself, not the file store.
        self.sent = 0
        self.conversation = "conv-chart-parity"
        # While recording, each object-store link the client was handed unsigned, with the
        # signed link dfo-apis gave, which the read that follows is sent to.
        self._signatures: dict[str, str] = {}

    def reset(self, *, conversation: str) -> None:
        """Start a test under `conversation`: no request sent yet."""
        self.conversation = conversation
        self._served.clear()
        self.exchanges.clear()
        self.unrecorded.clear()
        self.sent = 0

    async def handle(
        self, transport: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        await request.aread()
        key = request_key(request)
        served = self._served.get(key, 0)
        recorded = self.replies.get(key, [])
        if served < len(recorded) or (recorded and _route(request) in _POLLED):
            self._served[key] = served + 1
            entry = recorded[min(served, len(recorded) - 1)]
            return self._answered(request, self._reply_of(entry))
        if not self.record:
            self.unrecorded.append(key)
            return off_contract(
                httpx2.Response(599, json={"code": "unrecorded", "detail": key}),
                reason="no dfo-apis reply: the request is past its recorded ones",
            )
        self.sent += request.url.host != _SIGNED_HOST
        response = await _REAL_SEND(transport, self._signed_again(request))
        raw = await _reply(response)
        reply = _kept(raw)
        if (location := raw["headers"].get("location")) is not None:
            self._signatures[reply["headers"]["location"]] = location
        self.replies.setdefault(key, []).append(self._entry_of(reply))
        self._served[key] = served + 1
        return self._answered(request, reply)

    def recorded(self, key: str) -> list[dict[str, Any]]:
        """`key`'s replies in the order dfo-apis gave them, each its status, headers and
        `json` body or `content` bytes."""
        return [self._reply_of(entry) for entry in self.replies[key]]

    def _reply_of(self, entry: dict[str, Any]) -> dict[str, Any]:
        name = entry["body"]
        if name not in self._bodies:
            stored = (self.path / _BODIES / name).read_bytes()
            body = gzip.decompress(stored) if name.endswith(".gz") else stored
            # A body rewritten since it was recorded, such as by a line-ending fix,
            # no longer matches its name and would replay bytes dfo-apis never sent.
            if not name.startswith(hashlib.sha256(body).hexdigest() + "."):
                raise ValueError(f"chart parity body {name} does not hash to its name")
            self._bodies[name] = body
        body = self._bodies[name]
        reply = {"status": entry["status"], "headers": entry["headers"]}
        if name.removesuffix(".gz").endswith(".json"):
            return {**reply, "json": json.loads(body)}
        return {**reply, "content": body}

    def _entry_of(self, reply: dict[str, Any]) -> dict[str, Any]:
        if "json" in reply:
            body = (json.dumps(reply["json"], indent=2, sort_keys=True) + "\n").encode()
            suffix = ".json"
        else:
            body, suffix = reply["content"], ".bin"
        name = hashlib.sha256(body).hexdigest() + suffix
        if len(body) > _PLAIN_LIMIT:
            name += ".gz"
        self._bodies[name] = body
        return {"status": reply["status"], "headers": reply["headers"], "body": name}

    def _signed_again(self, request: httpx2.Request) -> httpx2.Request:
        signed = self._signatures.get(str(request.url))
        if signed is None:
            return request
        return httpx2.Request(request.method, signed, headers=request.headers)

    def _answered(self, request: httpx2.Request, reply: dict[str, Any]) -> httpx2.Response:
        body = json.loads(request.content) if request.content.startswith(b"{") else None
        self.exchanges.append(
            Exchange(
                method=request.method, path=request.url.path, body=body, status=reply["status"]
            )
        )
        response = _response(reply)
        if request.url.path.startswith(_CONTRACT_PATHS):
            hold_reply(request, response)
        return response

    def write(self) -> None:
        """Write the index, each body it names that the folder lacks, and delete any
        body it no longer names."""
        bodies = self.path / _BODIES
        bodies.mkdir(parents=True, exist_ok=True)
        named = {entry["body"] for entries in self.replies.values() for entry in entries}
        for stale in {file.name for file in bodies.iterdir()} - named:
            (bodies / stale).unlink()
        for name in sorted(named):
            file = bodies / name
            if file.exists():
                continue
            body = self._bodies[name]
            file.write_bytes(gzip.compress(body, mtime=0) if name.endswith(".gz") else body)
        index = json.dumps(self.replies, indent=2, sort_keys=True) + "\n"
        (self.path / _INDEX).write_text(index)


async def _reply(response: httpx2.Response) -> dict[str, Any]:
    content = await response.aread()
    headers = {name: response.headers[name] for name in _KEPT_HEADERS if name in response.headers}
    reply: dict[str, Any] = {"status": response.status_code, "headers": headers}
    if "json" in headers.get("content-type", ""):
        reply["json"] = json.loads(content) if content else None
    else:
        reply["content"] = content
    return reply


def _without_tokens(body: Any) -> Any:
    if isinstance(body, dict):
        return {
            key: _RECORDED_TOKEN if key == _TOKEN_KEY else _without_tokens(value)
            for key, value in body.items()
        }
    if isinstance(body, list):
        return [_without_tokens(value) for value in body]
    return body


def _kept(reply: dict[str, Any]) -> dict[str, Any]:
    """`reply` as the fixture keeps it: a redirect to the object store stripped of its
    signed query, and a create's write token, which revises the card on dfo-apis, replaced
    by a stand-in."""
    if "json" in reply:
        reply = {**reply, "json": _without_tokens(reply["json"])}
    location = reply["headers"].get("location")
    if location is None or httpx2.URL(location).host != _SIGNED_HOST:
        return reply
    unsigned = str(httpx2.URL(location).copy_with(query=None))
    return {**reply, "headers": {**reply["headers"], "location": unsigned}}


def _response(reply: dict[str, Any]) -> httpx2.Response:
    headers = reply["headers"]
    if "json" in reply:
        content = b"" if reply["json"] is None else json.dumps(reply["json"]).encode()
    else:
        content = reply["content"]
    return httpx2.Response(reply["status"], headers=headers, content=content)


_SESSION: Platform | None = None


def session_platform() -> Platform:
    """The run's one `Platform`: recording when `CHART_PARITY_RECORD` is set, which a
    worker of an xdist run refuses."""
    global _SESSION  # noqa: PLW0603
    if _SESSION is None:
        record = bool(os.environ.get(RECORD_ENV))
        if record and os.environ.get("PYTEST_XDIST_WORKER"):
            pytest.fail(f"{RECORD_ENV} records serially; run without xdist (-n 0)")
        if record and not os.environ.get(APIS_URL_ENV):
            pytest.fail(
                f"{RECORD_ENV} writes to the dfo-apis it records; name it in {APIS_URL_ENV}"
            )
        _SESSION = Platform(record=record)
    return _SESSION


def _fresh_state() -> None:
    set_data_client(None)
    set_frame_store(None)
    set_definition_store(None)
    runner_holder.set(None)


@pytest.fixture
def platform(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[Platform]:
    """The run's `Platform`, answering every request to dfo-apis at the origin it was
    recorded from (`DFO_APIS_URL` pinned, and presentation-mcp's cached settings cleared
    before and after so they read it), with the calls the
    suite's conftest replaces put back as production makes them, under a conversation of
    the test's own and empty process state. A test that sent a request past its recorded
    replies fails."""
    replayed = session_platform()

    async def send(self: httpx2.AsyncHTTPTransport, sent: httpx2.Request) -> httpx2.Response:
        return await replayed.handle(self, sent)

    monkeypatch.setenv("DFO_APIS_URL", _APIS_ORIGIN)
    presentation_settings.set(None)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr(derived, "_default_client", _REAL_RUNNER_CLIENT)
    for owner, name, real in _REAL_GRAPH:
        monkeypatch.setattr(owner, name, real)
    _fresh_state()
    digest = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:12]
    replayed.reset(conversation=f"conv-{digest}")
    yield replayed
    presentation_settings.set(None)
    _fresh_state()
    if replayed.record:
        replayed.write()
        # The replies in between are recorded, so the wait falls here and no call's deadline
        # runs through it.
        time.sleep(replayed.sent * _RECORDED_SEND_S)
    assert not replayed.unrecorded, f"requests past their recorded replies: {replayed.unrecorded}"
