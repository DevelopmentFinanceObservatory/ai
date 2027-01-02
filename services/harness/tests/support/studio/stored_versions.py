"""apis' `/v2` version routes for the harness tests' fake dfo-apis. The storage GET of a file goes
to a signed URL, with no dfo-apis credential.
"""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx2
import pytest
from common.apis import versions
from common.materialisation.frame_codec import frame_to_parquet_bytes
from data_mcp.frames import parse
from data_mcp.get_data import version_path
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from testkit.stub_transport import StubTransport
from testkit.v2_contract import version_facts

_STORAGE = "https://storage.test/working"

type Handler = Callable[[httpx2.Request], httpx2.Response]


@dataclass
class StoredVersions:
    facts: dict[str, dict[str, Any]] = field(default_factory=dict)
    files: dict[str, bytes] = field(default_factory=dict)
    read: list[str] = field(default_factory=list)

    def add(
        self,
        *,
        spec_id: str,
        frame_file: bytes,
        enrichment: Mapping[str, Mapping[str, str]] | None = None,
        citation: tuple[str, ...] = (),
        **facts: Any,
    ) -> str:
        """Store the frame of `frame_file`, a Parquet file, as the latest version of `spec_id`, and
        return its `content_version`.

        `enrichment` maps a column suffix (`type`, `party_kind`) to each party's cell, which the
        version's CSV file has as `{role}_{suffix}`.
        """
        frame = parse.frame_from_parquet_bytes(frame_file)
        rows_sha256 = frame_sha256(frame)
        cv = mint_content_version(frame_sha256=rows_sha256)
        stored = {"parquet": frame_to_parquet_bytes(frame)}
        if enrichment is not None:
            stored["csv"] = _csv_of(frame, enrichment)
        files = {}
        for file_format, data in stored.items():
            self.files[f"{_STORAGE}/{spec_id}/{cv}.{file_format}"] = data
            files[file_format] = {
                "href": f"{versions.ROWS_ROUTE.format(id=spec_id, cv=cv)}?format={file_format}",
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "state": "stored",
            }
        stated = {
            "sentence": f"Retrieved dataset {spec_id}.",
            "rows_sha256": rows_sha256,
            "coverage": {"rows": frame.num_rows},
            "series_total": 0,
            "citation": [{"source": source} for source in citation],
            "files": files,
            **facts,
        }
        self.facts[spec_id] = version_facts(spec_id, cv, **stated)
        return cv

    def answer(self, request: httpx2.Request) -> httpx2.Response | None:
        path = request.url.path
        for spec_id, facts in self.facts.items():
            if request.method == "POST" and path == versions.VERSIONS_ROUTE.format(id=spec_id):
                return httpx2.Response(200, json=facts)
            if request.method == "GET" and path == versions.ROWS_ROUTE.format(
                id=spec_id, cv=facts["id"]
            ):
                location = f"{_STORAGE}/{spec_id}/{facts['id']}.{request.url.params['format']}"
                return httpx2.Response(302, headers={"Location": location})
        return None

    def around(self, handler: Handler) -> Handler:
        def answer(request: httpx2.Request) -> httpx2.Response:
            stored = self.answer(request)
            return handler(request) if stored is None else stored

        return answer


def stored_versions(monkeypatch: pytest.MonkeyPatch) -> StoredVersions:
    versions = StoredVersions()

    def storage(request: httpx2.Request) -> httpx2.Response:
        data = versions.files.get(str(request.url.copy_with(query=None)))
        if data is None:
            return httpx2.Response(404)
        versions.read.append(request.url.path.rsplit(".", 1)[-1])
        return httpx2.Response(200, content=data)

    monkeypatch.setattr(version_path, "storage_transport", StubTransport(storage, apis=None))
    return versions


def _csv_of(frame: Frame, enrichment: Mapping[str, Mapping[str, str]]) -> bytes:
    """The CSV apis writes beside `frame`'s Parquet file: the same rows in the same order, then each
    role's enrichment cells.
    """
    columns = list(frame.columns)
    roles = list(parse.observed_shape(frame)[0])
    text = io.StringIO()
    writer = csv.writer(text)
    added = [(role, suffix) for role in roles for suffix in enrichment]
    writer.writerow([*columns, *(f"{role}_{suffix}" for role, suffix in added)])
    for row in frame.table.to_pylist():
        cells = ["" if row[column] is None else row[column] for column in columns]
        writer.writerow(
            [*cells, *(enrichment[suffix].get(row[role], "") for role, suffix in added)]
        )
    return text.getvalue().encode()
