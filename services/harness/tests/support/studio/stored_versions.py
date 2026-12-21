"""apis' `/v2` version routes for the harness tests' fake dfo-apis.

`get_data` with no scope reads a dataset's latest version through dfo-apis' `/v2`
version routes (`data_mcp.get_data.version_path`): the version request
(`POST /v2/datasets/{id}/versions`) answers the version's facts, which link its files,
the rows route answers 302 to a signed storage URL, and the storage GET reads the file
with no dfo-apis credential. `StoredVersions` holds one version per dataset and answers
both dfo-apis routes in front of a test's own handler (`around`); `stored_versions`
serves the files at their signed URLs through `version_path.storage_transport`.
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
from common.materialisation.frame_codec import frame_to_parquet_bytes
from data_mcp.frames import parse
from data_mcp.get_data import version_path
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from testkit.stub_transport import StubTransport

_STORAGE = "https://storage.test/working"

type Handler = Callable[[httpx2.Request], httpx2.Response]


@dataclass
class StoredVersions:
    """The latest version of each dataset `add` stores, as dfo-apis' `/v2` routes serve it."""

    facts: dict[str, dict[str, Any]] = field(default_factory=dict)
    files: dict[str, bytes] = field(default_factory=dict)
    # The format of each file the storage GET read, in order.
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
        """Store the frame data-mcp parses out of `frame_file`, a Parquet file, in the
        canonical layout as the latest version of `spec_id`, and return the version's
        `content_version`, the token of that frame (as `version_of` names it).

        `enrichment` maps an enrichment column's suffix (`type`, `party_kind`) to each
        party's cell, which the version's CSV file holds per role as `{role}_{suffix}`,
        empty for a party it does not name. `facts` adds to or overrides the version's
        facts.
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
                "href": f"{version_path.ROWS_ROUTE.format(id=spec_id, cv=cv)}?format={file_format}",
                "sha256": hashlib.sha256(data).hexdigest(),
                "state": "stored",
            }
        self.facts[spec_id] = {
            "id": cv,
            "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
            "retention": "temporary",
            "expires_at": "2027-01-15T00:00:00Z",
            "built_at": "2026-12-14T10:00:00Z",
            "sentence": f"Retrieved dataset {spec_id}.",
            "rows_sha256": rows_sha256,
            "coverage": {"rows": frame.num_rows},
            "series": [],
            "series_total": 0,
            "citation": [{"source": source} for source in citation],
            "files": files,
            **facts,
        }
        return cv

    def answer(self, request: httpx2.Request) -> httpx2.Response | None:
        """dfo-apis' answer to `request` when it is a version request or a rows read
        of a stored version, else `None`."""
        path = request.url.path
        for spec_id, facts in self.facts.items():
            if request.method == "POST" and path == version_path.VERSIONS_ROUTE.format(id=spec_id):
                return httpx2.Response(200, json=facts)
            if request.method == "GET" and path == version_path.ROWS_ROUTE.format(
                id=spec_id, cv=facts["id"]
            ):
                location = f"{_STORAGE}/{spec_id}/{facts['id']}.{request.url.params['format']}"
                return httpx2.Response(302, headers={"Location": location})
        return None

    def around(self, handler: Handler) -> Handler:
        """`handler` behind the version routes of the stored versions."""

        def answer(request: httpx2.Request) -> httpx2.Response:
            stored = self.answer(request)
            return handler(request) if stored is None else stored

        return answer


def stored_versions(monkeypatch: pytest.MonkeyPatch) -> StoredVersions:
    """An empty `StoredVersions` whose files `version_path`'s storage GET reads."""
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
    """The CSV apis writes beside `frame`'s Parquet file: the same rows in the same
    order, then each role's enrichment cells."""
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
