"""dfo-apis' HTTP replies for `test_chart_intent_parity`, replayed or recorded.

`fixtures/cards/chart_parity/` maps each HTTP request the in-process servers send
dfo-apis (data-mcp's mints, artifact and graph reads, presentation-mcp's frame views and
writes, analysis-mcp's runner calls, the harness's recipe reads) to the replies deployed
dfo-apis gave it, in the order dfo-apis gave them. `platform` patches `httpx2.AsyncHTTPTransport`,
the transport every one of those clients sends through, so each server runs its own code
end to end and only dfo-apis' replies are replayed. It also puts back the graph reads the
suite's conftest replaces (`_REAL_GRAPH`), so recording reads the real graph.
Replay supplies the recorded graph facts by exact node ID through the native readers
and provides explicit chart timing controls for the known fixture pairs. The chart
reads and writes still use the recorded requests. The rolling-card suite covers
the native timing operation and its refusals.

A request is keyed by its method, its path and query with dfo-apis' origin left out, the
`x-dfo-` headers dfo-apis branches on (a secret one by presence, never by value), and its
body (`request_key`): a JSON body by its RFC 8785 form, less the members a client mints
afresh for each send at the one route it mints them for (`_MINTED`), any other body by
its SHA-256. A caller and a turn are keyed by their kind (`_CALLER`), since a test has its
own conversation and a recording its own visitors, so every test of a request shares its
replies. A test answers a key's recorded replies in turn and refuses the next send
of it with 599 `unrecorded`, as it refuses a key with none, unless the key's route is a
poll (`_POLLED`), whose last reply repeats. Every client refuses a 599 as a transport
failure, so a test that sends a request more often than it was recorded fails.

The fixture keeps no credential, and a recording client is handed the same redacted reply.
A link to a file, in a redirect or a JSON body, loses its signed query, and one on a local
file host (`CHART_PARITY_LINK_ORIGIN`) is kept as a link to the object store, so a
recording reads the same whichever host served it; the read that follows is sent to the
link dfo-apis gave. A create's write token is replaced by a stand-in. `write` then looks
for the secret of every request sent (`_SECRET_HEADERS`, `Authorization`), for the query
of every signed link and for a signature's parameters in each key, header and body, and
writes nothing when it finds one.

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
xdist is refused, since each worker would write its own fixture. A recording signs its
requests with the two principals the environment holds (`chart_parity.surfaces`).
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
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream import resolution
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.graph_wire import NodesResponse
from data_mcp.upstream.holder import set_client as set_data_client
from presentation_mcp.settings import settings as presentation_settings
from testkit.stub_transport import hold_reply, off_contract

# The folder replayed, or recorded into: the committed one unless `CHART_PARITY_FIXTURE`
# names another.
FIXTURE_ENV = "CHART_PARITY_FIXTURE"
FIXTURE = Path(
    os.environ.get(FIXTURE_ENV)
    or Path(__file__).resolve().parents[2] / "fixtures" / "cards" / "chart_parity"
)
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
# A caller or turn, which `request_key` keeps as its kind alone.
_CALLER = re.compile(r"(conversation:|ip:)[0-9a-f]{32}|(tr_)[0-9a-f]{16}")
# The object store dfo-apis' artifact links redirect to: its signed query is a
# credential until it expires, so it is neither kept nor keyed.
_SIGNED_HOST = "storage.googleapis.com"
# The origin of a local dfo-apis' file links, which stand in for the object store's.
LINK_ORIGIN_ENV = "CHART_PARITY_LINK_ORIGIN"
_LINK_ORIGIN = os.environ.get(LINK_ORIGIN_ENV, "").rstrip("/")
# The parameters and assignments that make a link a signed one.
_SIGNATURE = re.compile(rb"(?i)x-goog-(?:signature|credential)|googleaccessid|[?&]signature=")
# A create's write token, kept in the fixture as `_RECORDED_TOKEN`.
_TOKEN_KEY = "write_token"
_RECORDED_TOKEN = "cmw_recorded"
# The paths the pinned `/v2` contract covers, whose replies are held to it as they are
# replayed or recorded (`hold_reply`).
_CONTRACT_PATHS = ("/v2/", "/v/", "/internal/")
# The paths of dfo-apis' own routes, so a link to one on `_LINK_ORIGIN` is no file.
_API_PATHS = (*_CONTRACT_PATHS, "/api/")
# The wait after a recorded test for each request it sent, under fifteen a minute in all.
_RECORDED_SEND_S = 4.5
# The reply headers a client reads, or the contract requires of a reply it reads.
_KEPT_HEADERS = ("content-type", "etag", "location", "retry-after")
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
        f"{name}=<set>" if name in _SECRET_HEADERS else f"{name}={_CALLER.sub(r'\1\2<set>', value)}"
        for name, value in request.headers.items()
        # dfo-apis only logs the client.
        if name.startswith("x-dfo-") and name != "x-dfo-client"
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
        # While recording, each file link the client was handed, with the link dfo-apis
        # gave, which the read that follows is sent to.
        self._signatures: dict[str, str] = {}
        # While recording, the secret of every request sent.
        self._secrets: set[bytes] = set()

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
        self._secrets |= _secrets_of(request)
        response = await _REAL_SEND(transport, self._signed_again(request))
        reply = _kept(await _reply(response), self._unsigned)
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

    def _unsigned(self, text: str) -> str:
        """`text`, or the object-store link with no query it is kept as when it is a link
        to a file, whose own link the read that follows is sent to."""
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
        # The link's own host, which the request built for it names.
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
        """Write the index, each body it names that the folder lacks, and delete any
        body it no longer names.

        Raises:
            ValueError: A key, header or body holds a secret or a signed link
                (`_refuse_secrets`). Nothing is written.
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
        """Refuse a recording that holds a secret one of its requests carried, or the query
        of a signed link. The error names where it is, never what it is."""
        signed = {httpx2.URL(link).query for link in self._signatures.values()}
        # A query with no signature, such as an emulator's `alt=media`, is no secret.
        secrets = self._secrets | {query for query in signed if _SIGNATURE.search(b"?" + query)}
        texts = {"replies.json": json.dumps(self.replies, ensure_ascii=False).encode()}
        for name, body in {**texts, **self._bodies}.items():
            if _SIGNATURE.search(body) or any(secret in body for secret in secrets):
                raise ValueError(f"the recording holds a secret or a signed link in {name}")


def _secrets_of(request: httpx2.Request) -> set[bytes]:
    """The value of each header of `request` that carries a secret, a bearer's token alone."""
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
    """`reply` as the fixture keeps it: each link to a file as `unsigned` gives it, and a
    create's write token, which revises the card on dfo-apis, replaced by a stand-in."""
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


# Timing controls for the chart matrix. The old recording predates the exact
# timing route. Fixed and rolling cases are declared here as test inputs.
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
        assert client.api_readers.native
        pair = (ref.spec_id, ref.content_version)
        assert pair in _TEST_TIMING, f"chart parity has no timing control for {ref}"
        periods, window = _TEST_TIMING[pair]
        return FrameTiming(canonical=ref, periods=frozenset(periods), window=dict(window))

    # These are the recorded node facts, with the old transport left in the
    # recording. The native reader seam supplies those same facts by exact id.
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
        assert client.api_readers.native
        return recorded_nodes(dcids)

    async def labels(dcids: list[str]) -> list[dict[str, Any]]:
        assert runner_holder.get().api_readers.native
        return [node.model_dump(mode="json") for node in recorded_nodes(dcids)]

    monkeypatch.setattr(rolling_cards, "read_frame_timing", exact_timing)
    monkeypatch.setattr(node_lookup, "_batch", typed_nodes)
    monkeypatch.setattr(studio_charts, "read_graph_nodes", labels)
    monkeypatch.setattr(runner_pipeline, "read_graph_nodes", labels)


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
        # The replies in between are recorded, so the wait falls here and no call's deadline
        # runs through it.
        time.sleep(replayed.sent * _RECORDED_SEND_S)
    assert not replayed.unrecorded, f"requests past their recorded replies: {replayed.unrecorded}"
    legacy = [exchange.path for exchange in replayed.exchanges if exchange.path.startswith("/api/")]
    assert not legacy, f"native chart parity sent legacy requests: {legacy}"
