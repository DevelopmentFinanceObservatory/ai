"""dfo-apis' derived datasets as the suites fake them: replies recorded from its `/v2` by `python -m
testkit.derives.record`.

`RecordedDerives` matches on the posted derive body and the ids that follow from it, so a body
without a recording fails the test by name. `answer_next` puts a reply ahead of the recording's for
a refusal no build gives on demand, such as a 410, 429 or 503.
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

from testkit.stub_transport import StubTransport
from testkit.v2_contract import operation

RECORDINGS = Path(__file__).parent / "recordings"
APIS = "http://apis.fake"

type _Asked = tuple[str, str, str]


@dataclass(frozen=True, kw_only=True)
class Recording:
    """`read` has the version each input had when it was built, by input name. `dataset_id` and
    `version_id` are `None` where dfo-apis refused the calculation.
    """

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
        self._next.setdefault((method, route), []).extend(replies)

    def routes(self) -> list[str]:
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
    return httpx2.Response(
        reply["status"],
        headers=reply["headers"],
        content=b"" if body is None else json.dumps(body).encode(),
    )
