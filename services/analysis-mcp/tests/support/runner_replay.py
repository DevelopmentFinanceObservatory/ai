"""dfo-apis' analysis runner, replayed from its recorded answers.

`fixtures/runner_replies.json` maps each request the registered tools send in
these tests to the answer dfo-apis' runner gave it: its status, its
`Retry-After` and its JSON body. A request is keyed by its path and the RFC
8785 form of its body, so a test passes only when the tools send the exact tree
the runner was recorded answering. A read of a frame the runner stored (`GET
/api/datasets/derived/...`) is keyed by its path and query, and its answer is
the manifest as JSON or the file as base64 `content`. Another suite replays
its own file through `replayed_runner(..., replies_path=...)`.

The answers are recorded from dfo-apis' own runner (`run_analysis` in
`dfo_apis.datasets.analysis.runner` and its door's refusal bodies) over the frames these
tests seed, under the pairs they seed them at. To record new ones, run the tests with
`RUNNER_RECORD=<path>`: each request with no recorded answer is written there
with the frames its roots name, as base64 Parquet under the root's pair and the
rendering it is read with, and answers 409 `unrecorded`. `runner_record/record.py`
drives those runs and computes the answers in a dfo-apis checkout.

A replies file holds only what dfo-apis answered, under `recorded_with`: the
dfo-apis commit the answers came from.
`test_fixtures` refuses a file whose revision differs from the engine and contract pins
in its package's pyproject, so a pin move re-records every reply and no reply is
edited by hand.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pytest
import rfc8785
from analysis_mcp.runner import derived
from analysis_mcp.runner.derived import RunnerClient, runner_holder
from common.materialisation.frame_codec import frame_to_parquet_bytes
from common.materialisation.frame_name import KIND_COLUMNS
from common.materialisation.frame_ref import FrameRef
from common.materialisation.rendering import root_rendering
from common.materialisation.stores.holder import get_store
from common.reading.breakdown_labels import NODES_PATH
from dfo_analysis_engine.vocabulary.place_type import (
    IDENTITY_KEY_AXES,
    PARTY_ROLES,
    TYPED_ROLES,
    type_column,
)
from dfo_frame_grammar import Frame, canonical_frame_bytes
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

REPLIES_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "runner_replies.json"
# The path of a `/v2` dataset read (route 6).
_V2_DATASET = re.compile(r"/v2/datasets/[^/]+")
RUNNER_URL = "http://runner.test"
# The route in the recorded requests, including when its client is absent.
ANALYSIS_PATH = "/api/datasets/analysis"
# The member of a replies file naming the revisions its replies were recorded at
# (`runner_record/record.py` writes it); no request key takes this form.
RECORDED_WITH = "recorded_with"


def request_key(path: str, body: dict[str, Any]) -> str:
    """The key of a request: its path and the RFC 8785 form of its body."""
    return f"{path} {rfc8785.dumps(body).decode()}"


def read_key(path: str, query: str) -> str:
    """The key of a GET: its method, path and query."""
    return f"GET {path}?{query}"


def recorded_replies(path: Path = REPLIES_PATH) -> dict[str, Any]:
    """The replies recorded at `path`, by request key, without `recorded_with`."""
    replies = json.loads(path.read_text()) if path.exists() else {}
    replies.pop(RECORDED_WITH, None)
    # Bootstrap the examples from staged replies if no fixture exists yet.
    if (
        not replies
        and path == REPLIES_PATH
        and os.getenv("RUNNER_RECORD_PACKAGE") == "analysis_mcp"
    ):
        return recorded_replies(Path(os.environ["RUNNER_STAGED_REPLIES"]))
    return replies


def recorded_with(path: Path) -> dict[str, object]:
    """The recording revision, or nothing for a file `record.py` did not write."""
    return json.loads(path.read_text()).get(RECORDED_WITH, {})


def _roots(body: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Every dataset root a request names, its anchor roots included."""
    if "roots" in body:
        yield from body["roots"]
        return
    stack = [body["tree"], *body.get("anchor_roots", ())]
    while stack:
        node = stack.pop()
        if "verb" in node:
            stack.extend(node["inputs"].values())
        elif str(node.get("spec_id", "")).startswith("spec_"):
            yield node


def _default_columns(frame: Frame) -> list[str]:
    """Mirror the pinned API's default enrichment of a version's roles."""
    roles = set(frame.table.column_names)
    columns = {type_column(role) for role in roles.intersection(TYPED_ROLES)}
    if roles.intersection(PARTY_ROLES):
        columns.update(KIND_COLUMNS)
    return sorted(columns)


def _checked_frame(frame: Frame, columns: list[str]) -> Frame:
    """A mint must actually carry its type columns and each party's fields."""
    names = set(frame.table.column_names)
    expected = set(columns) - set(KIND_COLUMNS)
    parties = {role for role in names if IDENTITY_KEY_AXES.get(role) in {"origin", "destination"}}
    for field in set(columns).intersection(KIND_COLUMNS):
        expected.update(f"{role}_{field}" for role in parties)
    if missing := expected - names:
        raise ValueError(f"Missing recorded rendering columns {sorted(missing)}")
    return frame


async def _held_root(ref: FrameRef, rendering: Mapping[str, Any]) -> Frame | None:
    """Resolve omitted columns against the dataset before choosing its mint."""
    store = get_store()
    dataset = await store.get(ref)
    expected: dict[str, Any] = {"without_party_totals": False, **rendering}
    if expected.get("columns") is not None:
        expected["columns"] = sorted(set(expected["columns"]))
    elif dataset is not None:
        expected["columns"] = _default_columns(dataset[0])
    for listing in await store.list_frames():
        record = await store.get_mint_record(listing.ref)
        if record is None or record.dataset != ref:
            continue
        held = await store.get(listing.ref)
        if held is None:
            continue
        # A store can hold only the mint. In that case the version's
        # roles are the ones in that mint's frame.
        requested = expected
        if expected.get("columns") is None:
            requested = {**expected, "columns": _default_columns(held[0])}
        if root_rendering(record) == requested:
            return _checked_frame(held[0], requested["columns"])
    if expected["without_party_totals"] or expected.get("groupby") or dataset is None:
        return None
    # A bare Spec can leave a mint record after its materialised frame was
    # flushed. The pinned runner checks all physical columns before indexing.
    return _checked_frame(dataset[0], expected["columns"])


async def _newest(spec_id: str) -> FrameRef | None:
    """The dataset version a Spec root reads: the dataset a mint record of `spec_id`
    names, else a frame the store holds under `spec_id`."""
    store = get_store()
    listed = [listing.ref for listing in await store.list_frames()]
    for ref in listed:
        record = await store.get_mint_record(ref)
        if record is not None and record.dataset.spec_id == spec_id:
            return record.dataset
    return next((ref for ref in listed if ref.spec_id == spec_id), None)


async def _record(key: str, entry: dict[str, Any]) -> None:
    """Write the unrecorded request `entry` under `key` to `RUNNER_RECORD`, with the
    frames its roots name, each under its pair and the full rendering. A
    Spec root's frame is recorded under the version `_newest` finds, which the
    answering runner reads as the Spec's newest."""
    frames: dict[str, str] = {}
    for root in _roots(entry["body"]) if "body" in entry else ():
        if "content_version" in root:
            ref = FrameRef(spec_id=root["spec_id"], content_version=root["content_version"])
        elif (newest := await _newest(root["spec_id"])) is not None:
            ref = newest
        else:
            continue
        rendering = root.get("rendering") or {}
        held = await _held_root(ref, rendering)
        if held is not None:
            frames[
                f"{ref.spec_id} {ref.content_version} {json.dumps(rendering, sort_keys=True)}"
            ] = base64.b64encode(frame_to_parquet_bytes(held)).decode()
    # Each pytest-xdist worker writes a file of its own beside the named one.
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    record = Path(os.environ["RUNNER_RECORD"] + (f".{worker}" if worker else ""))
    written = json.loads(record.read_text()) if record.exists() else {}
    written[key] = {**entry, "frames": frames}
    record.write_text(json.dumps(written, indent=1, sort_keys=True))


class ReplayedRunner:
    """A transport answering each request from the recorded replies at
    `replies_path`. `requests` keeps every POST body but a graph nodes read, in
    order, and `stored` the pair of each frame an answer named, by its recipe's
    replay key, so a fake of dfo-apis can hold what the runner stored for this
    test alone.

    A graph nodes read (`common.reading.breakdown_labels.NODES_PATH`), which labels a
    digest's breakdown cells, answers every dcid as not held, so each cell keeps
    its value, and is kept in `node_reads`. A `/v2` dataset read (route 6) answers
    404 `dataset_unknown` for every id, as dfo-apis answers for the version 1
    datasets these tests seed (`analysis_mcp.runner.legacy.tree.v2_frames`). An
    unrecorded request answers 409 with the problem code
    `unrecorded`, which the tools refuse at once and no caller retries."""

    def __init__(self, replies_path: Path = REPLIES_PATH) -> None:
        # Record into scratch. Test examples still read the committed file.
        staged = os.environ.get("RUNNER_STAGED_REPLIES")
        self.replies = recorded_replies(Path(staged) if staged else replies_path)
        self.requests: list[dict[str, Any]] = []
        self.node_reads: list[list[str]] = []
        self.stored: dict[str, tuple[str, str]] = {}

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if path == NODES_PATH:
            dcids = json.loads(request.content)["dcids"]
            self.node_reads.append(dcids)
            held = [{"ref": dcid, "status": "not_held"} for dcid in dcids]
            return httpx2.Response(200, json={"nodes": held})
        if request.method == "GET" and _V2_DATASET.fullmatch(path):
            return problem_response("dataset_unknown")
        if request.method == "GET":
            query = request.url.query.decode()
            key = read_key(path, query)
            entry: dict[str, Any] = {"method": "GET", "path": path, "query": query}
        else:
            body = json.loads(request.content)
            self.requests.append(body)
            key = request_key(path, body)
            entry = {"path": path, "body": body}
        reply = self.replies.get(key)
        if reply is None:
            if os.environ.get("RUNNER_RECORD"):
                await _record(key, entry)
            return httpx2.Response(
                409, json={"code": "unrecorded", "retryable": False, "detail": key}
            )
        headers = {"retry-after": reply["retry_after"]} if reply.get("retry_after") else {}
        if path == ANALYSIS_PATH and reply["status"] == httpx2.codes.OK:
            for member in reply["body"]["ref"]["members"]:
                pair = (member["spec"]["spec_id"], member["content_version"])
                self.stored[member["spec"]["recipe"]["replay_key"]] = pair
        if "content" in reply:
            return httpx2.Response(
                reply["status"], content=base64.b64decode(reply["content"]), headers=headers
            )
        return httpx2.Response(reply["status"], json=reply["body"], headers=headers)


async def _no_token() -> Mapping[str, str]:
    return {}


def replayed_runner(
    monkeypatch: pytest.MonkeyPatch, *, replies_path: Path = REPLIES_PATH
) -> ReplayedRunner:
    """Make every runner client the registered tools build answer from the
    replies recorded at `replies_path`, through one `ReplayedRunner`. A server's
    lifespan closes its client on shutdown, and the next call builds another the
    same way."""
    replayed = ReplayedRunner(replies_path)

    def client() -> RunnerClient:
        return RunnerClient(
            base_url=RUNNER_URL,
            timeout_s=5.0,
            read_timeout_s=5.0,
            caller_principal=None,
            auth=_no_token,
            transport=StubTransport(replayed.handle, apis=RUNNER_URL),
        )

    monkeypatch.setattr(derived, "_default_client", client)
    runner_holder.set(None)
    return replayed


def frame_digest(frame: Frame) -> str:
    """32 hex digits naming `frame` by its canonical bytes: a seeded pair that is
    the same on every run, so its request matches its recorded reply."""
    return hashlib.sha256(canonical_frame_bytes(frame)).hexdigest()[:32]
