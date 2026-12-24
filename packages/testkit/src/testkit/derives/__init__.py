"""dfo-apis' derived datasets as the suites fake them: replies recorded from its `/v2`.

`recording(name)` is one calculation, its derive body and what dfo-apis answered at each
step: the dataset (route 5), the version request (route 8), the build job (route 12), the
version (route 10), and the canonical file with the bytes behind its link (route 11).
`python -m testkit.derives.record` records them again.

`RecordedDerives` serves every recording at once, matched on the posted derive body and the
ids that follow from it, so a body no recording holds fails the test by name. Its
`transport` stands in for dfo-apis and its `storage` for the store the file links point to.
`answer_next` puts a reply ahead of the recording's for a refusal no build gives on demand,
such as a 410, 429 or 503 (`testkit.v2_contract.problem_response`).

A recorded reply is held to the pinned contract as any other, apart from one that lists the
version's `frame` file, which the pinned contract does not state.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import httpx2

from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import operation

RECORDINGS = Path(__file__).parent / "recordings"
APIS = "http://apis.fake"

# A request as the fake matches it: its method, its path with its query, and its body.
type _Asked = tuple[str, str, str]


@dataclass(frozen=True, kw_only=True)
class Recording:
    """One recorded calculation. `read` holds the version each input had when it was built,
    by input name, and `dataset_id` and `version_id` what dfo-apis named the result, `None`
    where it refused it."""

    name: str
    derive: Mapping[str, Any]
    read: Mapping[str, str]
    dataset_id: str | None
    version_id: str | None
    exchanges: tuple[Mapping[str, Any], ...]
    files: Mapping[str, bytes]


@cache
def recording_names() -> tuple[str, ...]:
    return tuple(sorted(path.stem for path in RECORDINGS.glob("*.json")))


@cache
def recording(name: str) -> Recording:
    stored = json.loads((RECORDINGS / f"{name}.json").read_text())
    files = {url: base64.b64decode(data) for url, data in stored.pop("files").items()}
    exchanges = tuple(stored.pop("exchanges"))
    return Recording(name=name, exchanges=exchanges, files=files, **stored)


def _body(content: bytes) -> str:
    return json.dumps(json.loads(content), sort_keys=True) if content else ""


class RecordedDerives:
    """A fake of dfo-apis' derived dataset routes over the recordings. `calls` holds each
    request dfo-apis received, in order. Replies to one request asked again come in the order
    recorded, the last one from then on."""

    def __init__(self) -> None:
        self.calls: list[httpx2.Request] = []
        self._replies: dict[_Asked, list[Mapping[str, Any]]] = {}
        self._files: dict[str, bytes] = {}
        self._next: dict[tuple[str, str], list[httpx2.Response]] = {}
        for name in recording_names():
            held = recording(name)
            self._files |= held.files
            for exchange in held.exchanges:
                body = exchange["body"]
                asked = (
                    exchange["method"],
                    exchange["path"],
                    "" if body is None else json.dumps(body, sort_keys=True),
                )
                self._replies.setdefault(asked, []).append(exchange["reply"])
        self.transport = StubTransport(self._answer, apis=APIS)
        self.storage = StubTransport(self._file, apis=None)

    def answer_next(self, method: str, route: str, *replies: httpx2.Response) -> None:
        """Answer the next requests of `method` to the contract path `route`, such as
        `/v2/datasets/{id}/versions`, with `replies`, one each."""
        self._next.setdefault((method, route), []).extend(replies)

    def routes(self) -> list[str]:
        """The method and contract path of each request received."""
        return [f"{call.method} {operation(call.method, call.url.path)[0]}" for call in self.calls]

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.calls.append(request)
        route, _ = operation(request.method, request.url.path)
        if queued := self._next.get((request.method, route)):
            return queued.pop(0)
        path = request.url.raw_path.decode()
        replies = self._replies.get((request.method, path, _body(request.content)))
        if not replies:
            raise AssertionError(
                f"no recording of {request.method} {path} {request.content.decode()}"
            )
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        return _response(reply)

    def _file(self, request: httpx2.Request) -> httpx2.Response:
        data = self._files.get(str(request.url))
        return httpx2.Response(404) if data is None else httpx2.Response(200, content=data)


def _response(reply: Mapping[str, Any]) -> httpx2.Response:
    body = reply["body"]
    response = httpx2.Response(
        reply["status"],
        headers=reply["headers"],
        content=b"" if body is None else json.dumps(body).encode(),
    )
    result = body.get("result") if isinstance(body, dict) else None
    listed = [part.get("files") for part in (body, result) if isinstance(part, dict)]
    if any(files and "frame" in files for files in listed):
        return off_contract(response, reason="the pinned contract states no `frame` file")
    return response
