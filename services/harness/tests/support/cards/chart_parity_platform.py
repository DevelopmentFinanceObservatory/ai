"""dfo-apis' HTTP replies for `test_chart_intent_parity`, replayed or recorded at
`httpx2.AsyncHTTPTransport`, so each in-process server runs its real code.

A key's recorded replies answer in turn, and one send more gets 599 `unrecorded`, which every client
treats as a transport failure. Signed queries and write tokens are removed from the fixture. Files
under `bodies/` are named by the SHA-256 of their bytes, so no formatter may touch them.

To record, run `record_chart_parity.py --origin` with the dfo-apis to record from. It runs serially,
since each xdist worker would write a different fixture.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import harness.cards.rolling.cards as rolling_cards
import harness.pipeline.execution.statistics as executor_statistics
import harness.tools.charts as studio_charts
import httpx2
import pytest
import rfc8785
from analysis_mcp.runner import derived
from analysis_mcp.runner import pipeline as runner_pipeline
from analysis_mcp.runner.derived import runner_holder
from common.apis.frame_reference import FrameTiming
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store as set_frame_store
from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream import resolution
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.graph_wire import NodesResponse
from data_mcp.upstream.holder import set_client as set_data_client
from presentation_mcp.settings import settings as presentation_settings
from testkit.stub_transport import hold_reply, off_contract

FIXTURE_ENV = "CHART_PARITY_FIXTURE"
FIXTURE = Path(
    os.environ.get(FIXTURE_ENV)
    or Path(__file__).resolve().parents[2] / "fixtures" / "cards" / "chart_parity"
)
_INDEX = "replies.json"
_BODIES = "bodies"
_PLAIN_LIMIT = 4_000_000
RECORD_ENV = "CHART_PARITY_RECORD"
APIS_URL_ENV = "CHART_PARITY_APIS_URL"
_APIS_ORIGIN = os.environ.get(APIS_URL_ENV, "http://localhost:8083").rstrip("/")
# The members a client draws afresh for each send, by route, which keys leave out.
_MINTED = {("POST", "/api/presentation/components"): frozenset({"write_token"})}
# The routes a client polls, whose last recorded reply answers every later send.
_POLLED: frozenset[tuple[str, str]] = frozenset()
_SECRET_HEADERS = frozenset(
    {
        "x-dfo-principal",
        "x-dfo-caller-principal",
        "x-dfo-write-token",
        "x-dfo-service-token",
        "x-dfo-visitor-token",
    }
)
# A caller or turn, keyed by its kind alone, since each test and each recording has different ones.
_CALLER = re.compile(r"(conversation:|ip:)[0-9a-f]{32}|(tr_)[0-9a-f]{16}")
# The signed query of the object store's links is a credential until it expires, so it is neither
# kept nor keyed.
_SIGNED_HOST = "storage.googleapis.com"
# The origin of a local dfo-apis' file links, which are kept as object-store links.
LINK_ORIGIN_ENV = "CHART_PARITY_LINK_ORIGIN"
_LINK_ORIGIN = os.environ.get(LINK_ORIGIN_ENV, "").rstrip("/")
_SIGNATURE = re.compile(rb"(?i)x-goog-(?:signature|credential)|googleaccessid|[?&]signature=")
_TOKEN_KEY = "write_token"
_RECORDED_TOKEN = "cmw_recorded"
_CONTRACT_PATHS = ("/v2/", "/v/", "/internal/")
# dfo-apis' routes, so a link to one on `_LINK_ORIGIN` is no file.
_API_PATHS = (*_CONTRACT_PATHS, "/api/")
# The wait after a recorded test for each request it sent, to stay under fifteen a minute.
_RECORDED_SEND_S = 4.5
_KEPT_HEADERS = ("content-type", "etag", "location", "retry-after")
_REAL_SEND = httpx2.AsyncHTTPTransport.handle_async_request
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
        f"{name}=<set>" if name in _SECRET_HEADERS else f"{name}={_CALLER.sub(r'\1\2<set>', value)}"
        for name, value in request.headers.items()
        if name.startswith("x-dfo-") and name != "x-dfo-client"
    )
    return " ".join([request.method, where, ",".join(headers), body])


@dataclass(frozen=True, kw_only=True)
class Exchange:
    method: str
    path: str
    body: Any
    status: int


class Platform:
    def __init__(self, path: Path = FIXTURE, *, record: bool = False) -> None:
        self.path = path
        self.record = record
        index = path / _INDEX
        self.replies: dict[str, list[dict[str, Any]]] = (
            json.loads(index.read_text()) if index.exists() else {}
        )
        self._bodies: dict[str, bytes] = {}
        self._served: dict[str, int] = {}
        self.exchanges: list[Exchange] = []
        self.unrecorded: list[str] = []
        self.sent = 0
        self.conversation = "conv-chart-parity"
        # While recording, the link dfo-apis gave for each file link the client was given, to which
        # the next read is sent.
        self._signatures: dict[str, str] = {}
        self._secrets: set[bytes] = set()

    def reset(self, *, conversation: str) -> None:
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
        self._secrets |= _secrets_of(request)
        response = await _REAL_SEND(transport, self._signed_again(request))
        reply = _kept(await _reply(response), self._unsigned)
        self.replies.setdefault(key, []).append(self._entry_of(reply))
        self._served[key] = served + 1
        return self._answered(request, reply)

    def recorded(self, key: str) -> list[dict[str, Any]]:
        return [self._reply_of(entry) for entry in self.replies[key]]

    def _reply_of(self, entry: dict[str, Any]) -> dict[str, Any]:
        name = entry["body"]
        if name not in self._bodies:
            stored = (self.path / _BODIES / name).read_bytes()
            body = gzip.decompress(stored) if name.endswith(".gz") else stored
            # A body rewritten since it was recorded, such as by a line-ending fix, would replay
            # bytes dfo-apis never sent.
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

    def _unsigned(self, text: str) -> str:
        """`text`, or for a link to a file the object-store link with no query. The signed link is
        remembered for the read that follows.
        """
        if not text.startswith(("https://", "http://")):
            return text
        try:
            url = httpx2.URL(text)
        except httpx2.InvalidURL:
            return text
        local = bool(_LINK_ORIGIN) and text.startswith(f"{_LINK_ORIGIN}/")
        if url.host != _SIGNED_HOST and (not local or url.path.startswith(_API_PATHS)):
            return text
        kept = url.copy_with(query=None)
        if local:
            kept = kept.copy_with(scheme="https", host=_SIGNED_HOST, port=None)
        self._signatures[str(kept)] = text
        return str(kept)

    def _signed_again(self, request: httpx2.Request) -> httpx2.Request:
        signed = self._signatures.get(str(request.url))
        if signed is None:
            return request
        headers = [(name, value) for name, value in request.headers.items() if name != "host"]
        return httpx2.Request(request.method, signed, headers=headers)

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
        """Write the index and each new body, and delete any body the index does not name.

        Raises:
            ValueError: A key, header or body has a secret or a signed link.
                Nothing is written.
        """
        self._refuse_secrets()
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

    def _refuse_secrets(self) -> None:
        """Refuse a recording that contains a secret or the query of a signed link. The error names
        where it is, never what it is.
        """
        signed = {httpx2.URL(link).query for link in self._signatures.values()}
        # A query with no signature, such as an emulator's `alt=media`, is no secret.
        secrets = self._secrets | {query for query in signed if _SIGNATURE.search(b"?" + query)}
        texts = {"replies.json": json.dumps(self.replies, ensure_ascii=False).encode()}
        for name, body in {**texts, **self._bodies}.items():
            if _SIGNATURE.search(body) or any(secret in body for secret in secrets):
                raise ValueError(f"the recording holds a secret or a signed link in {name}")


def _secrets_of(request: httpx2.Request) -> set[bytes]:
    values = [
        value
        for name, value in request.headers.items()
        if name in _SECRET_HEADERS or name == "authorization"
    ]
    return {value.removeprefix("Bearer ").encode() for value in values if value}


async def _reply(response: httpx2.Response) -> dict[str, Any]:
    content = await response.aread()
    headers = {name: response.headers[name] for name in _KEPT_HEADERS if name in response.headers}
    reply: dict[str, Any] = {"status": response.status_code, "headers": headers}
    if "json" in headers.get("content-type", ""):
        reply["json"] = json.loads(content) if content else None
    else:
        reply["content"] = content
    return reply


def _redacted(body: Any, unsigned: Callable[[str], str]) -> Any:
    if isinstance(body, dict):
        return {
            key: _RECORDED_TOKEN if key == _TOKEN_KEY else _redacted(value, unsigned)
            for key, value in body.items()
        }
    if isinstance(body, list):
        return [_redacted(value, unsigned) for value in body]
    return unsigned(body) if isinstance(body, str) else body


def _kept(reply: dict[str, Any], unsigned: Callable[[str], str]) -> dict[str, Any]:
    """`reply` as the fixture keeps it. A create's write token is replaced, since it can revise the
    card on dfo-apis.
    """
    if "json" in reply:
        reply = {**reply, "json": _redacted(reply["json"], unsigned)}
    headers = reply["headers"]
    if "location" not in headers:
        return reply
    return {**reply, "headers": {**headers, "location": unsigned(headers["location"])}}


def _response(reply: dict[str, Any]) -> httpx2.Response:
    headers = reply["headers"]
    if "json" in reply:
        content = b"" if reply["json"] is None else json.dumps(reply["json"]).encode()
    else:
        content = reply["content"]
    return httpx2.Response(reply["status"], headers=headers, content=content)


_SESSION: Platform | None = None


def session_platform() -> Platform:
    """The run's one `Platform`. Recording under xdist is refused, since each worker would write a
    different fixture.
    """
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
    runner_holder.set(None)


_ALL_WINDOW = {"kind": "all"}
_CLOSED_WINDOW = {"kind": "range", "start_year": 2015, "end_year": 2022}
_TIMING_CASES = (
    ("8c851d498d3e806d71b21abb3f785f47", "d9a8cdaf6687242d195ad02c1d5c33ea", (), _ALL_WINDOW),
    ("0b64f10a976ac8da64ef99607f42221d", "ffea5c1cf277e598b86922bc6f82d65b", (), _CLOSED_WINDOW),
    (
        "0872fd83056ed373b6ae549fba8a8dfd",
        "270ebd5e9a287bbe60e14020b9202857",
        ("2022", "2025"),
        _ALL_WINDOW,
    ),
    ("91fbbc91bc406359560d87f4f17d3094", "ce2a073f5aa2a14bc3ba518ddd3a83c0", (), _ALL_WINDOW),
    ("4787550e7cdf05c64099f7f687ecaa3b", "a7fa02796ebfab2bcd237c7326c8b025", (), _CLOSED_WINDOW),
    ("e981a29d28836708bb1cf57018d81bd3", "07b74286b1222d1b49a46452b0fc4a2b", (), _CLOSED_WINDOW),
    ("24814e19149ab217a81cf55cf2c6fbc8", "9088d3e9a2f9120e76a3040fc198f9c3", (), _ALL_WINDOW),
    ("5f1973deba513a335a36788de1c166ae", "a99d01db155d474af2b1603fab7f55b3", (), _ALL_WINDOW),
    ("999860e798252a3368e08288150a61bc", "68c9c196d7e43cf2f61fe1fe0df78348", (), _ALL_WINDOW),
)
_TEST_TIMING = {
    (f"spec_{dataset}", f"cv_{version}"): (periods, window)
    for dataset, version, periods, window in _TIMING_CASES
}


def _replay_chart_facts(monkeypatch: pytest.MonkeyPatch, replayed: Platform) -> None:
    async def exact_timing(client: UpstreamClient, ref: FrameRef) -> FrameTiming:
        pair = (ref.spec_id, ref.content_version)
        assert pair in _TEST_TIMING, f"chart parity has no timing control for {ref}"
        periods, window = _TEST_TIMING[pair]
        return FrameTiming(canonical=ref, periods=frozenset(periods), window=dict(window))

    nodes: dict[str, node_lookup.NodeOutcome] = {}
    for key in replayed.replies:
        if not key.startswith("POST /api/graph/nodes "):
            continue
        dcids = json.loads(key[key.index("{") :])["dcids"]
        for reply in replayed.recorded(key):
            assert reply["status"] == 200, key
            parsed = NodesResponse.model_validate(reply["json"])
            for dcid, node in zip(dcids, parsed.nodes, strict=True):
                assert node.ref == dcid, key
                assert dcid not in nodes or nodes[dcid] == node, dcid
                nodes[dcid] = node

    def recorded_nodes(dcids: list[str]) -> list[node_lookup.NodeOutcome]:
        if missing := sorted(set(dcids) - nodes.keys()):
            detail = f"chart parity has no recorded nodes for {missing}"
            replayed.unrecorded.append(detail)
            raise AssertionError(detail)
        return [nodes[dcid] for dcid in dcids]

    async def typed_nodes(
        client: UpstreamClient, dcids: list[str]
    ) -> list[node_lookup.NodeOutcome]:
        return recorded_nodes(dcids)

    async def labels(dcids: list[str]) -> list[dict[str, Any]]:
        return [node.model_dump(mode="json") for node in recorded_nodes(dcids)]

    monkeypatch.setattr(rolling_cards, "read_frame_timing", exact_timing)
    monkeypatch.setattr(node_lookup, "_batch", typed_nodes)
    monkeypatch.setattr(studio_charts, "read_graph_nodes", labels)
    monkeypatch.setattr(runner_pipeline, "read_graph_nodes", labels)


@pytest.fixture
def platform(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Iterator[Platform]:
    """The run's `Platform`, at the origin it was recorded from, with the calls conftest replaces
    put back.

    Each test gets a new conversation and empty process state, so its requests do not depend on
    which tests ran before. A test that sent a request past its recorded replies fails.
    """
    replayed = session_platform()

    async def send(self: httpx2.AsyncHTTPTransport, sent: httpx2.Request) -> httpx2.Response:
        return await replayed.handle(self, sent)

    monkeypatch.setenv("DFO_APIS_URL", _APIS_ORIGIN)
    presentation_settings.set(None)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr(derived, "_default_client", _REAL_RUNNER_CLIENT)
    for owner, name, real in _REAL_GRAPH:
        monkeypatch.setattr(owner, name, real)
    if not replayed.record:
        _replay_chart_facts(monkeypatch, replayed)
    _fresh_state()
    digest = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:12]
    replayed.reset(conversation=f"conv-{digest}")
    yield replayed
    presentation_settings.set(None)
    _fresh_state()
    if replayed.record:
        replayed.write()
        # The wait falls here so that no call's deadline runs through it.
        time.sleep(replayed.sent * _RECORDED_SEND_S)
    assert not replayed.unrecorded, f"requests past their recorded replies: {replayed.unrecorded}"
    legacy = [exchange.path for exchange in replayed.exchanges if exchange.path.startswith("/api/")]
    assert not legacy, f"native chart parity sent legacy requests: {legacy}"
