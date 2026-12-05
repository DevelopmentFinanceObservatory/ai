"""Tests for `data_mcp.series_statistics`: finding and reading the
`series-statistics/1` artifact.
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import io
import json
import logging
import random
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.apis.auth import TOKEN_HEADER
from common.service.call_limit import CallDeadline
from common.service.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    SURFACE_HEADER,
    TURN_HEADER,
    set_supplied_caller,
    set_supplied_turn,
)
from data_mcp.frames import series_statistics
from data_mcp.frames.series_statistics import (
    SERIES_STATISTICS_ARROW_SCHEMA,
    SERIES_STATISTICS_SCHEMA,
    SeriesStatisticsSchemaError,
    _read_bounded,
    _series_count,
    _TableKey,
    _VerifiedTables,
    clear_series_statistics_cache,
    continuing_method,
    fetch_series_statistics,
    fetch_series_statistics_table,
    find_statistics_artifact,
    series_index,
    series_statistics_table,
)
from data_mcp.get_data.manifest import Manifest, strip_manifest
from data_mcp.upstream import holder as client_holder
from fastmcp.exceptions import ResourceError
from fastmcp.server.http import set_http_request
from starlette.requests import Request
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.upstream_client import ID_TOKEN, _client, _settings, id_token_auth

_SPEC_ID = "spec_" + "1" * 32
_MEMBER_SPEC_ID = "spec_" + "4" * 32
_CONTENT_VERSION = "cv_" + "2" * 32
_ARTIFACT_DIGEST = "sha256:" + "3" * 64
_LINK = f"/api/datasets/{_SPEC_ID}/{_CONTENT_VERSION}/files/{_ARTIFACT_DIGEST}"

_ENTITIES_TYPE = pa.list_(pa.struct([("role", pa.string()), ("ref", pa.string())]))


def _row(
    *,
    stat_var: str = "dcid:MalariaGrantDisbursements",
    entities: list[dict[str, str]] | None = None,
    facet: dict[str, Any] | None = None,
    observations: int = 2,
    first: tuple[float, str] = (12_400_000.0, "2015"),
    latest: tuple[float, str] = (9_800_000.0, "2024"),
    minimum: tuple[float, str] = (7_100_000.0, "2020"),
    maximum: tuple[float, str] = (14_200_000.0, "2017"),
    change: tuple[float, float | None] | None = (-2_600_000.0, -21.0),
) -> dict[str, Any]:
    """One `series-statistics/1` row, as a plain dict -- fed to `_parquet_bytes`."""
    change_absolute, change_percent = change if change is not None else (None, None)
    return {
        "stat_var": stat_var,
        "entities": entities
        if entities is not None
        else [{"role": "recipient", "ref": "country/TGO"}],
        "facet": json.dumps(
            facet if facet is not None else {"unit": "dcid:USDollar"}, sort_keys=True
        ),
        "observations": observations,
        "first_value": first[0],
        "first_period": first[1],
        "latest_value": latest[0],
        "latest_period": latest[1],
        "minimum_value": minimum[0],
        "minimum_period": minimum[1],
        "maximum_value": maximum[0],
        "maximum_period": maximum[1],
        "change_absolute": change_absolute,
        "change_percent": change_percent,
    }


def _parquet_bytes(
    rows: list[dict[str, Any]], *, schema_name: str | None = SERIES_STATISTICS_SCHEMA
) -> bytes:
    """A `series-statistics/1`-shaped Parquet file from `rows` (`_row`'s own shape).

    `schema_name=None` omits the `dfo.schema` metadata key entirely, standing
    in for a file some other producer wrote; a string sets it to whatever a
    test wants to check `_decode`'s own refusal against.
    """
    table = pa.table(
        {
            "stat_var": pa.array([r["stat_var"] for r in rows], type=pa.string()),
            "entities": pa.array([r["entities"] for r in rows], type=_ENTITIES_TYPE),
            "facet": pa.array([r["facet"] for r in rows], type=pa.string()),
            "observations": pa.array([r["observations"] for r in rows], type=pa.int64()),
            "first_value": pa.array([r["first_value"] for r in rows], type=pa.float64()),
            "latest_value": pa.array([r["latest_value"] for r in rows], type=pa.float64()),
            "minimum_value": pa.array([r["minimum_value"] for r in rows], type=pa.float64()),
            "maximum_value": pa.array([r["maximum_value"] for r in rows], type=pa.float64()),
            "first_period": pa.array([r["first_period"] for r in rows], type=pa.string()),
            "latest_period": pa.array([r["latest_period"] for r in rows], type=pa.string()),
            "minimum_period": pa.array([r["minimum_period"] for r in rows], type=pa.string()),
            "maximum_period": pa.array([r["maximum_period"] for r in rows], type=pa.string()),
            "change_absolute": pa.array([r["change_absolute"] for r in rows], type=pa.float64()),
            "change_percent": pa.array([r["change_percent"] for r in rows], type=pa.float64()),
        }
    )
    if schema_name is not None:
        table = table.replace_schema_metadata({"dfo.schema": schema_name})
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


class _ChunkedStream(httpx2.AsyncByteStream):
    """Yields exactly the given chunks, in order -- `MockTransport` otherwise hands the
    whole body back as one chunk, which can't exercise a check that runs per chunk.
    """

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _ExplodingStream(httpx2.AsyncByteStream):
    """A body `_read_bounded` must never read once `Content-Length` alone refuses it."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        raise AssertionError("the body must never be read once Content-Length already refuses it")
        yield b""  # pragma: no cover -- unreachable; keeps this an async generator


def _digest_for(data: bytes) -> str:
    """The `sha256:`-prefixed digest `fetch_series_statistics` computes over `data`.

    Tests that expect a fetch to reach past the digest check pass this
    (rather than the fixed `_ARTIFACT_DIGEST`) as both the manifest's and
    the snapshot payload's `artifact_digest`, matching what a real mint
    would advertise for these exact bytes.
    """
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _manifest(
    *,
    rendering: dict[str, Any],
    artifact_digest: str = _ARTIFACT_DIGEST,
    spec_id: str = _SPEC_ID,
    content_version: str = _CONTENT_VERSION,
    # Comfortably over any Parquet fixture this module's own tests write
    # (fixed-overhead-dominated even at zero rows), so a test that doesn't
    # care about the size bound never trips it.
    bytes_advertised: int = 10_000,
) -> Manifest:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": {}},
        "content_version": content_version,
        "coverage": {"rows": 1, "dimensions": []},
        "citation": {"text": "OECD DAC2a", "sources": []},
        "trace": {},
        "warnings": [],
        "series_count": 1,
        "artifacts": [
            {
                "artifact_digest": artifact_digest,
                "rendering": rendering,
                "bytes": bytes_advertised,
                "media_type": "application/vnd.apache.parquet",
                "created_at": "2026-08-11T00:00:00+00:00",
                "tier": "working",
            }
        ],
    }
    return strip_manifest(payload)


def _snapshot_payload(
    *,
    subject_id: str = _SPEC_ID,
    content_version: str = _CONTENT_VERSION,
    artifact_digest: str = _ARTIFACT_DIGEST,
    url: str = _LINK,
    rendering: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The snapshot route's own response shape `read_artifact` re-validates and reads the link from."""
    return {
        "schema_version": 1,
        "definition": {"schema_version": 1, "spec_id": subject_id, "identity": {}},
        "content_version": content_version,
        "coverage": {"rows": 1, "dimensions": []},
        "citation": {"text": "OECD DAC2a", "sources": []},
        "trace": {},
        "warnings": [],
        "series_count": 1,
        "artifacts": [
            {
                "artifact_digest": artifact_digest,
                "rendering": rendering if rendering is not None else {"statistics": "series"},
                "bytes": 100,
                "media_type": "application/vnd.apache.parquet",
                "created_at": "2026-08-11T00:00:00+00:00",
                "tier": "working",
                "url": url,
            }
        ],
    }


# find_statistics_artifact


def test_find_statistics_artifact_matches_the_definition_rendering() -> None:
    manifest = _manifest(rendering={"statistics": "series"})

    artifact = find_statistics_artifact(manifest)

    assert artifact is not None
    assert artifact.artifact_digest == _ARTIFACT_DIGEST


def test_find_statistics_artifact_ignores_a_member_scoped_rendering() -> None:
    manifest = _manifest(rendering={"statistics": "series", "member": _MEMBER_SPEC_ID})

    assert find_statistics_artifact(manifest) is None


def test_find_statistics_artifact_none_when_absent() -> None:
    manifest = _manifest(rendering={"bundle": False, "format": "parquet", "layout": "frame"})

    assert find_statistics_artifact(manifest) is None


# fetch_series_statistics -- success


async def test_fetch_series_statistics_decodes_every_row() -> None:
    rows = [
        _row(stat_var="dcid:VarA", entities=[{"role": "recipient", "ref": "country/AAA"}]),
        _row(
            stat_var="dcid:VarB",
            entities=[{"role": "recipient", "ref": "country/BBB"}],
            change=None,
        ),
    ]
    data = _parquet_bytes(rows)
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        result = await fetch_series_statistics(
            subject_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            artifact=artifact,
            expected_series=2,
            continuing=None,
            transport=httpx2.MockTransport(get_handler),
        )

    assert [series.stat_var for series in result] == ["dcid:VarA", "dcid:VarB"]
    assert result[0].entities[0].ref == "country/AAA"
    assert result[0].facet == {"unit": "dcid:USDollar"}
    assert result[0].change is not None
    assert result[0].change.absolute == -2_600_000.0
    assert result[0].change.percent == -21.0
    assert result[1].change is None


async def test_fetch_series_statistics_follows_the_links_redirect_without_credentials() -> None:
    data = _parquet_bytes([])
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]
    seen: list[httpx2.Request] = []

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.host == "storage.example":
            return httpx2.Response(200, content=data)
        return httpx2.Response(
            302, headers={"Location": "https://storage.example/signed?X-Goog-Signature=abc"}
        )

    # The site origin is the model-facing one. This fetch must not use it.
    settings = _settings(dfo_site_origin="https://site.example")
    async with _client(snapshot_handler, settings=settings, auth=id_token_auth()) as upstream:
        client_holder.set_client(upstream)
        result = await fetch_series_statistics(
            subject_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            artifact=artifact,
            expected_series=0,
            continuing=None,
            transport=httpx2.MockTransport(get_handler),
        )

    assert result == []
    assert [(r.url.host, r.url.path) for r in seen] == [
        ("localhost", _LINK),
        ("storage.example", "/signed"),
    ]
    assert seen[0].headers[TOKEN_HEADER] == ID_TOKEN
    assert TOKEN_HEADER not in seen[1].headers
    credential_headers = {"authorization", "cookie", "x-dfo-principal"}
    for request in seen:
        assert credential_headers.isdisjoint(request.headers.keys())


async def test_fetch_series_statistics_fails_as_a_transport_error_when_no_id_token_mints() -> None:
    """The snapshot read takes the first token and the mint for the link GET fails, so
    `get_data` drops the statistics as it does for any failed GET."""
    manifest = _manifest(rendering={"statistics": "series"})
    seen: list[httpx2.Request] = []

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload())

    def get_handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(500)

    async with _client(snapshot_handler, auth=id_token_auth(mints=1)) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(httpx2.TransportError, match="no dfo-apis ID token"):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=manifest.artifacts[0],
                expected_series=0,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )

    assert seen == []


async def test_fetch_series_statistics_zero_rows() -> None:
    data = _parquet_bytes([])
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        result = await fetch_series_statistics(
            subject_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            artifact=artifact,
            expected_series=0,
            continuing=None,
            transport=httpx2.MockTransport(get_handler),
        )

    assert result == []


async def test_fetch_series_statistics_with_no_expected_series_skips_the_count_check() -> None:
    """A manifest that carries the artifact but no `series_count` has no count to
    promise; the digest and schema checks still run."""
    data = _parquet_bytes([_row(stat_var="dcid:VarA"), _row(stat_var="dcid:VarB")])
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        result = await fetch_series_statistics(
            subject_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            artifact=artifact,
            expected_series=None,
            continuing=None,
            transport=httpx2.MockTransport(get_handler),
        )

    assert [series.stat_var for series in result] == ["dcid:VarA", "dcid:VarB"]


# fetch_series_statistics -- oversized body refuses


async def test_fetch_series_statistics_refuses_a_body_over_the_advertised_size() -> None:
    data = _parquet_bytes([_row(), _row(stat_var="dcid:VarB")])
    digest = _digest_for(data)
    manifest = _manifest(
        rendering={"statistics": "series"},
        artifact_digest=digest,
        bytes_advertised=len(data) - 1,
    )
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(SeriesStatisticsSchemaError, match="advertised size"):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=2,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


async def test_fetch_series_statistics_sends_accept_encoding_identity() -> None:
    """A compressed response could decode one small wire read into a chunk far bigger than
    what was actually read, before the per-chunk size check ever sees it; refusing
    compression on the request keeps a chunk `aiter_bytes` yields no larger than the bytes
    that came off the wire for it.
    """
    data = _parquet_bytes([_row()])
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]
    requests: list[httpx2.Request] = []

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        await fetch_series_statistics(
            subject_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            artifact=artifact,
            expected_series=1,
            continuing=None,
            transport=httpx2.MockTransport(get_handler),
        )

    assert requests[0].headers.get("accept-encoding") == "identity"


async def test_fetch_series_statistics_refuses_on_content_length_before_reading_the_body() -> None:
    """A `Content-Length` over `artifact.bytes` refuses before a single byte of the body is
    read: `_ExplodingStream` raises if anything ever iterates it, proving the check runs
    first rather than after the stream starts.
    """
    manifest = _manifest(rendering={"statistics": "series"}, bytes_advertised=100)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload())

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, stream=_ExplodingStream(), headers={"Content-Length": "1000000"}
        )

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(SeriesStatisticsSchemaError, match="Content-Length"):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


# _read_bounded -- the running total is checked before a chunk is appended, not after


async def test_read_bounded_accepts_a_body_landing_exactly_on_max_bytes() -> None:
    data = b"a" * 10

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client,
        client.stream("GET", "https://artifact.example/blob") as response,
    ):
        fetched = await _read_bounded(response, max_bytes=len(data))

    assert fetched == data


async def test_read_bounded_refuses_the_chunk_that_would_cross_max_bytes() -> None:
    """A first chunk landing exactly on `max_bytes` is kept; a second chunk of one more byte
    is refused. Checking `len(fetched) + len(chunk) > max_bytes` before the `+=` means the
    buffer never grows past `max_bytes` even transiently -- unlike checking after appending,
    which would briefly hold `max_bytes + len(chunk)` bytes before raising.
    """
    first, second = b"a" * 10, b"b"

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=_ChunkedStream([first, second]))

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client,
        client.stream("GET", "https://artifact.example/blob") as response,
    ):
        with pytest.raises(SeriesStatisticsSchemaError, match="advertised size of 10"):
            await _read_bounded(response, max_bytes=len(first))


# fetch_series_statistics -- artifact-digest mismatch refuses


@pytest.mark.parametrize("expected_series", [1, None])
async def test_fetch_series_statistics_refuses_a_digest_mismatch(
    expected_series: int | None,
) -> None:
    data = _parquet_bytes([_row()])
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=_ARTIFACT_DIGEST)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=_ARTIFACT_DIGEST))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(SeriesStatisticsSchemaError, match="artifact_digest"):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=expected_series,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


# fetch_series_statistics -- schema-metadata mismatch refuses


async def test_fetch_series_statistics_refuses_a_wrong_schema_tag() -> None:
    data = _parquet_bytes([_row()], schema_name="series-statistics/2")
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(SeriesStatisticsSchemaError, match="series-statistics/2"):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


async def test_fetch_series_statistics_refuses_a_missing_schema_tag() -> None:
    data = _parquet_bytes([_row()], schema_name=None)
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(SeriesStatisticsSchemaError):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


# fetch_series_statistics -- row decode failure refuses


async def test_fetch_series_statistics_refuses_a_malformed_facet_cell() -> None:
    rows = [_row(), _row(stat_var="dcid:VarB")]
    rows[1]["facet"] = "{not valid json"
    data = _parquet_bytes(rows)
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(SeriesStatisticsSchemaError, match="does not fit its schema"):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=2,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


# fetch_series_statistics -- row-count mismatch refuses


async def test_fetch_series_statistics_refuses_a_row_count_mismatch() -> None:
    data = _parquet_bytes([_row(), _row(stat_var="dcid:VarB")])
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(SeriesStatisticsSchemaError, match="carries 2 row"):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=3,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


async def test_fetch_series_statistics_checks_row_count_before_converting_rows() -> None:
    """A row-count mismatch is caught from Parquet metadata, before any row --

    including a malformed one -- is decoded. `rows[1]`'s `facet` cell would fail
    `_row_to_model` if conversion were reached, so a row-count-mismatch error
    (not a row-decode error) proves the count was checked first.
    """
    rows = [_row(), _row(stat_var="dcid:VarB")]
    rows[1]["facet"] = "{not valid json"
    data = _parquet_bytes(rows)
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(SeriesStatisticsSchemaError, match="carries 2 row"):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=3,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


async def test_fetch_series_statistics_never_decodes_columns_on_a_row_count_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row count comes off `ParquetFile.metadata` alone. `ParquetFile.read()`, which
    decompresses every column, is never called once that count already disqualifies the
    artifact -- proven here by making `.read()` raise if it is ever reached, the way it
    would for a manifest naming five series over an honest artifact that actually holds
    hundreds of thousands.
    """
    data = _parquet_bytes([_row(), _row(stat_var="dcid:VarB")])
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def explode(self: pq.ParquetFile) -> pa.Table:
        raise AssertionError("a row-count mismatch must refuse before any column is decoded")

    monkeypatch.setattr(pq.ParquetFile, "read", explode)

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(SeriesStatisticsSchemaError, match="carries 2 row"):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=3,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


# fetch_series_statistics -- fetch failure


async def test_fetch_series_statistics_raises_on_a_get_failure() -> None:
    manifest = _manifest(rendering={"statistics": "series"})
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload())

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, text="server error")

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(httpx2.HTTPStatusError):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


async def test_fetch_series_statistics_raises_on_malformed_bytes() -> None:
    data = b"not a parquet file"
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(pa.ArrowException):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


# fetch_series_statistics -- deadline


async def test_fetch_series_statistics_raises_timeout_when_signing_outruns_its_deadline() -> None:
    artifact = _manifest(rendering={"statistics": "series"}).artifacts[0]

    async def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(1.0)
        return httpx2.Response(200, json=_snapshot_payload())

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("no GET is expected once signing has outrun the deadline")

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(TimeoutError):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
                deadline=CallDeadline.after(0.05),
            )


async def test_fetch_series_statistics_raises_timeout_when_the_get_outruns_its_deadline() -> None:
    artifact = _manifest(rendering={"statistics": "series"}).artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload())

    async def get_handler(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(1.0)
        return httpx2.Response(200, content=b"")

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(TimeoutError):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
                deadline=CallDeadline.after(0.05),
            )


async def test_fetch_series_statistics_past_its_deadline_starts_no_fetch() -> None:
    artifact = _manifest(rendering={"statistics": "series"}).artifacts[0]

    async def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(1.0)
        return httpx2.Response(200, json=_snapshot_payload())

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("no GET is expected once the deadline has passed")

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(TimeoutError):
            await fetch_series_statistics(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
                deadline=CallDeadline.after(-1.0),
            )
        assert series_statistics._TABLES._flights == {}


# fetch_series_statistics_table -- the checked Arrow table


async def _fetch_table(
    data: bytes, *, expected_series: int, continuing: str | None = None
) -> pa.Table:
    """`fetch_series_statistics_table` over `data`, served as the artifact's bytes."""
    digest = _digest_for(data)
    manifest = _manifest(rendering={"statistics": "series"}, artifact_digest=digest)
    artifact = manifest.artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        return await fetch_series_statistics_table(
            subject_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            artifact=artifact,
            expected_series=expected_series,
            continuing=continuing,
            transport=httpx2.MockTransport(get_handler),
        )


async def _read_twice(
    data: bytes, *, statuses: tuple[int, int] = (200, 200)
) -> tuple[list[pa.Table | BaseException], list[str]]:
    """Read one artifact as `get_data`'s digest does (`fetch_series_statistics`), then as
    the executor's evidence check does (`fetch_series_statistics_table`), with the GET
    answering `statuses` in turn. Returns each read's table (the digest's models rebuilt
    as one) or error, and every request the link route and the GET received."""
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]
    requests: list[str] = []
    answers = iter(statuses)

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        requests.append("link")
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        requests.append("get")
        return httpx2.Response(next(answers), content=data)

    arguments: dict[str, Any] = {
        "subject_id": _SPEC_ID,
        "content_version": _CONTENT_VERSION,
        "artifact": artifact,
        "expected_series": 1,
        "continuing": None,
        "transport": httpx2.MockTransport(get_handler),
    }
    results: list[pa.Table | BaseException] = []
    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        try:
            results.append(series_statistics_table(await fetch_series_statistics(**arguments)))
        except httpx2.HTTPStatusError as exc:
            results.append(exc)
        try:
            results.append(await fetch_series_statistics_table(**arguments))
        except httpx2.HTTPStatusError as exc:
            results.append(exc)
    return results, requests


async def test_a_second_read_of_one_artifact_fetches_nothing() -> None:
    results, requests = await _read_twice(_parquet_bytes([_row(stat_var="dcid:VarA")]))

    assert requests == ["link", "get"]
    first, second = results
    assert isinstance(first, pa.Table)
    assert isinstance(second, pa.Table)
    assert second.equals(first)


async def test_a_failed_read_is_not_kept() -> None:
    results, requests = await _read_twice(
        _parquet_bytes([_row(stat_var="dcid:VarA")]), statuses=(503, 200)
    )

    assert requests == ["link", "get", "link", "get"]
    assert isinstance(results[0], httpx2.HTTPStatusError)
    assert isinstance(results[1], pa.Table)
    assert results[1]["stat_var"].to_pylist() == ["dcid:VarA"]


async def test_another_artifact_is_fetched_on_its_own() -> None:
    _, first = await _read_twice(_parquet_bytes([_row(stat_var="dcid:VarA")]))
    _, second = await _read_twice(_parquet_bytes([_row(stat_var="dcid:VarB")]))

    assert first == ["link", "get"]
    assert second == ["link", "get"]


async def test_concurrent_reads_of_one_artifact_fetch_it_once() -> None:
    """Three reads of one artifact that all miss the cache at once reach the
    link route and the GET once. The others wait for the first's table."""
    data = _parquet_bytes([_row(stat_var="dcid:VarA")])
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]
    requests: list[str] = []

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        requests.append("link")
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    async def get_handler(_request: httpx2.Request) -> httpx2.Response:
        requests.append("get")
        # Yield, so the other reads reach the cache while this GET is in flight.
        await asyncio.sleep(0.01)
        return httpx2.Response(200, content=data)

    transport = httpx2.MockTransport(get_handler)
    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        tables = await asyncio.gather(
            *(
                fetch_series_statistics_table(
                    subject_id=_SPEC_ID,
                    content_version=_CONTENT_VERSION,
                    artifact=artifact,
                    expected_series=1,
                    continuing=None,
                    transport=transport,
                )
                for _ in range(3)
            )
        )

    assert requests == ["link", "get"]
    assert all(table is tables[0] for table in tables)


async def test_concurrent_reads_of_one_artifact_share_a_failed_fetch() -> None:
    """Three reads of one artifact that all miss the cache at once share the one
    fetch's failure. None of them fetches again on its own."""
    data = _parquet_bytes([_row(stat_var="dcid:VarA")])
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]
    requests: list[str] = []
    statuses = iter((503, 200, 200))

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        requests.append("link")
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    async def get_handler(_request: httpx2.Request) -> httpx2.Response:
        requests.append("get")
        # Yield, so the other reads miss the cache while this GET is in flight.
        await asyncio.sleep(0.01)
        return httpx2.Response(next(statuses), content=data)

    transport = httpx2.MockTransport(get_handler)
    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        results = await asyncio.gather(
            *(
                fetch_series_statistics_table(
                    subject_id=_SPEC_ID,
                    content_version=_CONTENT_VERSION,
                    artifact=artifact,
                    expected_series=1,
                    continuing=None,
                    transport=transport,
                )
                for _ in range(3)
            ),
            return_exceptions=True,
        )

    assert requests == ["link", "get"]
    assert all(isinstance(result, httpx2.HTTPStatusError) for result in results), results


async def test_concurrent_reads_of_one_artifact_through_other_links_fetch_on_their_own() -> None:
    """Two reads of one artifact under different content versions miss the cache at
    once. The one whose link lookup fails does not fail the other."""
    data = _parquet_bytes([_row(stat_var="dcid:VarA")])
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]
    expired = "cv_" + "5" * 32

    def snapshot_handler(request: httpx2.Request) -> httpx2.Response:
        if expired in request.url.path:
            return httpx2.Response(410, json={"code": "artifact_expired"})
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    transport = httpx2.MockTransport(lambda _request: httpx2.Response(200, content=data))
    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        failed, read = await asyncio.gather(
            *(
                fetch_series_statistics_table(
                    subject_id=_SPEC_ID,
                    content_version=content_version,
                    artifact=artifact,
                    expected_series=1,
                    continuing=None,
                    transport=transport,
                )
                for content_version in (expired, _CONTENT_VERSION)
            ),
            return_exceptions=True,
        )

    assert isinstance(failed, ResourceError), failed
    assert isinstance(read, pa.Table), read
    assert read["stat_var"].to_pylist() == ["dcid:VarA"]


async def test_a_fetch_that_runs_past_its_own_bound_fails_a_read_with_no_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GET that never finishes ends the shared fetch at `_FLIGHT_TIMEOUT_S`, so a
    caller with no deadline of its own is not left waiting on it."""
    monkeypatch.setattr(series_statistics, "_FLIGHT_TIMEOUT_S", 0.05)
    data = _parquet_bytes([_row(stat_var="dcid:VarA")])
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    async def get_handler(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(1.0)
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        with pytest.raises(TimeoutError):
            await fetch_series_statistics_table(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )


async def test_a_fetch_failing_after_its_caller_gave_up_is_logged_and_retrieved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A caller's deadline passes while the shared fetch goes on, and the fetch then
    fails. The failure is logged, and the loop reports no task exception left
    unretrieved."""
    data = _parquet_bytes([_row(stat_var="dcid:VarA")])
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]
    unretrieved: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: unretrieved.append(context))

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    async def get_handler(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(0.05)
        return httpx2.Response(503, content=data)

    try:
        async with _client(snapshot_handler) as upstream:
            client_holder.set_client(upstream)
            with pytest.raises(TimeoutError):
                await fetch_series_statistics_table(
                    subject_id=_SPEC_ID,
                    content_version=_CONTENT_VERSION,
                    artifact=artifact,
                    expected_series=1,
                    continuing=None,
                    transport=httpx2.MockTransport(get_handler),
                    deadline=CallDeadline.after(0.01),
                )
            flights = list(series_statistics._TABLES._flights.values())
            with caplog.at_level(logging.WARNING, logger=series_statistics.__name__):
                await asyncio.wait(flights)
                del flights
                gc.collect()
    finally:
        loop.set_exception_handler(None)

    assert unretrieved == []
    logged = [r.levelno for r in caplog.records if r.name == series_statistics.__name__]
    assert logged == [logging.WARNING]


async def test_clearing_the_cache_cancels_the_fetch_in_flight() -> None:
    """A read after `clear_series_statistics_cache` fetches again rather than join the
    fetch that was in flight when the cache was cleared, which ends cancelled."""
    data = _parquet_bytes([_row(stat_var="dcid:VarA")])
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]
    requests: list[str] = []
    stalls = iter((True, False))

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        requests.append("link")
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    async def get_handler(_request: httpx2.Request) -> httpx2.Response:
        requests.append("get")
        if next(stalls):
            await asyncio.sleep(1.0)
        return httpx2.Response(200, content=data)

    arguments: dict[str, Any] = {
        "subject_id": _SPEC_ID,
        "content_version": _CONTENT_VERSION,
        "artifact": artifact,
        "expected_series": 1,
        "continuing": None,
        "transport": httpx2.MockTransport(get_handler),
    }
    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        stalled = asyncio.create_task(fetch_series_statistics_table(**arguments))
        while requests != ["link", "get"]:
            await asyncio.sleep(0)
        clear_series_statistics_cache()
        table = await fetch_series_statistics_table(**arguments)
        with pytest.raises(asyncio.CancelledError):
            await stalled

    assert requests == ["link", "get", "link", "get"]
    assert table["stat_var"].to_pylist() == ["dcid:VarA"]


def test_a_slice_counts_every_buffer_it_keeps_alive() -> None:
    """A one-row slice of a large table holds the large table's buffers, so it is
    sized by them and a budget below them does not keep it."""
    whole = pa.table({"value": pa.array(range(100_000), type=pa.int64())})
    one_row = whole.slice(0, 1)
    tables = _VerifiedTables(max_bytes=whole.get_total_buffer_size() - 1)
    key = _TableKey("sha256:" + "0" * 64, 1, None)

    tables.put(key, one_row)

    assert one_row.nbytes < tables.max_bytes
    assert tables.get(key) is None


def _with_column(data: bytes, name: str, column: pa.Array) -> bytes:
    """`data` with column `name` replaced by `column`, schema metadata kept."""
    table = pq.read_table(io.BytesIO(data))
    table = table.set_column(table.schema.get_field_index(name), name, column)
    buf = io.BytesIO()
    pq.write_table(table.replace_schema_metadata({"dfo.schema": SERIES_STATISTICS_SCHEMA}), buf)
    return buf.getvalue()


async def test_the_table_carries_every_row_in_the_producers_schema() -> None:
    rows = [_row(stat_var="dcid:VarA"), _row(stat_var="dcid:VarB", change=None)]

    table = await _fetch_table(_parquet_bytes(rows), expected_series=2)

    assert table.schema.equals(SERIES_STATISTICS_ARROW_SCHEMA)
    assert table["stat_var"].to_pylist() == ["dcid:VarA", "dcid:VarB"]
    assert table["change_absolute"].to_pylist() == [-2_600_000.0, None]


async def test_the_table_accepts_a_column_its_type_can_hold() -> None:
    # A producer writing int32 observations still fits: the cast widens it.
    rows = [_row(observations=7)]
    data = _with_column(_parquet_bytes(rows), "observations", pa.array([7], pa.int32()))

    table = await _fetch_table(data, expected_series=1)

    assert table["observations"].to_pylist() == [7]


@pytest.mark.parametrize(
    ("column", "values"),
    [
        pytest.param("stat_var", pa.array([None], pa.string()), id="null-stat-var"),
        pytest.param("first_period", pa.array([None], pa.string()), id="null-period"),
        pytest.param("latest_value", pa.array([None], pa.float64()), id="null-value"),
        pytest.param("observations", pa.array([2.5], pa.float64()), id="fractional-count"),
        pytest.param(
            "entities",
            pa.array([[{"role": None, "ref": "country/TGO"}]], _ENTITIES_TYPE),
            id="null-role",
        ),
        pytest.param("entities", pa.array([[None]], _ENTITIES_TYPE), id="null-entity"),
        pytest.param("entities", pa.array([None], _ENTITIES_TYPE), id="null-entities"),
        pytest.param("facet", pa.array(['["unit"]']), id="facet-not-an-object"),
        pytest.param("facet", pa.array(['{"unit": 5}']), id="facet-value-not-text"),
    ],
)
async def test_the_table_refuses_a_row_no_series_model_could_hold(
    column: str, values: pa.Array
) -> None:
    data = _with_column(_parquet_bytes([_row()]), column, values)

    with pytest.raises(SeriesStatisticsSchemaError):
        await _fetch_table(data, expected_series=1)


async def test_the_table_refuses_a_missing_column() -> None:
    table = pq.read_table(io.BytesIO(_parquet_bytes([_row()]))).drop_columns(["latest_period"])
    buf = io.BytesIO()
    pq.write_table(table.replace_schema_metadata({"dfo.schema": SERIES_STATISTICS_SCHEMA}), buf)

    with pytest.raises(SeriesStatisticsSchemaError):
        await _fetch_table(buf.getvalue(), expected_series=1)


async def test_a_table_built_from_models_reads_back_as_the_same_models() -> None:
    data = _parquet_bytes([_row(stat_var="dcid:VarA"), _row(stat_var="dcid:VarB", change=None)])
    table = await _fetch_table(data, expected_series=2)
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]

    def snapshot_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=data)

    async with _client(snapshot_handler) as upstream:
        client_holder.set_client(upstream)
        models = await fetch_series_statistics(
            subject_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            artifact=artifact,
            expected_series=2,
            continuing=None,
            transport=httpx2.MockTransport(get_handler),
        )

    assert series_statistics_table(models).equals(table)


# A continued series: a row for its reported method and a row for its estimates

_IMF = {"unit": "Percent", "provenance": "provenance/IMFWorldEconomicOutlook"}
_ZAMBIA = [{"role": "observationAbout", "ref": "country/ZMB"}]
_REPORTED = _row(stat_var="dcid:Debt", entities=_ZAMBIA, facet=_IMF, observations=10)
_ESTIMATED = _row(
    stat_var="dcid:Debt",
    entities=_ZAMBIA,
    facet={**_IMF, "measurementMethod": "Estimated"},
    observations=2,
)


@pytest.mark.parametrize(
    ("rows", "expected_series"),
    [
        pytest.param([_REPORTED, _ESTIMATED], 1, id="a-series-and-its-estimates-count-once"),
        pytest.param(
            [_REPORTED, _ESTIMATED, _row(stat_var="dcid:Other", entities=_ZAMBIA, facet=_IMF)],
            2,
            id="beside-an-uncontinued-series",
        ),
        pytest.param([_ESTIMATED], 1, id="estimates-continuing-no-row-are-a-series"),
    ],
)
async def test_a_continued_series_rows_read_as_the_manifests_series(
    rows: list[dict[str, Any]], expected_series: int
) -> None:
    """The series-statistics/1 file of a frame Datasets continued with its source's
    estimates holds a row per method, and its manifest counts the series once."""
    table = await _fetch_table(
        _parquet_bytes(rows), expected_series=expected_series, continuing="Estimated"
    )

    assert table.num_rows == len(rows)


@pytest.mark.parametrize(
    ("rows", "expected_series", "continuing", "message"),
    [
        pytest.param(
            [_REPORTED, _ESTIMATED], 1, None, "carries 2 row", id="no-continuation-on-the-manifest"
        ),
        pytest.param(
            [_REPORTED, _ESTIMATED],
            2,
            "Estimated",
            "holding 1 series",
            id="more-series-than-the-file-holds",
        ),
        pytest.param(
            [_REPORTED, {**_ESTIMATED, "stat_var": "dcid:Other"}],
            1,
            "Estimated",
            "holding 2 series",
            id="estimates-of-another-variable",
        ),
        pytest.param(
            [_REPORTED, _ESTIMATED],
            1,
            "Provisional",
            "holding 2 series",
            id="another-continuing-method",
        ),
    ],
)
async def test_a_file_not_holding_the_manifests_series_refuses(
    rows: list[dict[str, Any]], expected_series: int, continuing: str | None, message: str
) -> None:
    with pytest.raises(SeriesStatisticsSchemaError, match=message):
        await _fetch_table(
            _parquet_bytes(rows), expected_series=expected_series, continuing=continuing
        )


@pytest.mark.parametrize(
    ("trace", "method"),
    [
        pytest.param(
            {
                "continuations": [
                    {
                        "axis": "measurementMethod",
                        "method": "Estimated",
                        "periods": ["2025", "2026"],
                    }
                ]
            },
            "Estimated",
            id="continued",
        ),
        pytest.param({"continuations": []}, None, id="nothing-continued"),
        pytest.param({}, None, id="no-continuations-member"),
    ],
)
def test_continuing_method_reads_the_trace(trace: dict[str, Any], method: str | None) -> None:
    manifest = _manifest(rendering={"statistics": "series"}).model_copy(update={"trace": trace})

    assert continuing_method(manifest) == method


_CONVERSATION_A = "conversation:" + "a" * 32
_ADDRESS_A = "ip:" + "a" * 32
_TURN_A = "tr_" + "a" * 16


@pytest.mark.parametrize(
    ("named_by", "caller", "turn", "surface"),
    [
        ("header", _CONVERSATION_A, _TURN_A, "studio"),
        ("supplied", _CONVERSATION_A, _TURN_A, "studio"),
        ("header", _ADDRESS_A, None, "mcp"),
    ],
    ids=["studio-header", "studio-supplied", "public-mcp-client"],
)
async def test_a_shared_fetch_names_neither_the_caller_nor_the_turn_that_started_it(
    named_by: str, caller: str, turn: str | None, surface: str
) -> None:
    """Every read missing the table joins one fetch, so the fetch's dfo-apis calls
    name no caller and no turn, whether the starting request named them in its
    headers or the process supplied them. They carry the principal and the
    surface of the request that started the fetch: Studio for a conversation,
    MCP for a public client the website named by address, as the public
    `get_data` tool's statistics read is. The control: a dfo-apis call the
    request makes itself names its caller."""
    clear_series_statistics_cache()
    data = _parquet_bytes([_row(stat_var="dcid:VarA")])
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]
    seen: list[httpx2.Request] = []

    def snapshot_handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    def get_handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, content=data)

    named = [(CALLER_HEADER, caller), (TURN_HEADER, turn)]
    inbound = Request(
        {
            "type": "http",
            "headers": [(k.encode(), v.encode()) for k, v in named if v is not None],
        }
    )
    settings = _settings(dfo_caller_principal="caller-principal-secret")
    async with _client(snapshot_handler, settings=settings) as upstream:
        client_holder.set_client(upstream)

        async def as_the_caller() -> None:
            if named_by == "supplied":
                set_supplied_caller(caller)
                set_supplied_turn(turn)
            await upstream.request("GET", "/api/control", route="/api/control")
            await fetch_series_statistics_table(
                subject_id=_SPEC_ID,
                content_version=_CONTENT_VERSION,
                artifact=artifact,
                expected_series=1,
                continuing=None,
                transport=httpx2.MockTransport(get_handler),
            )

        if named_by == "header":
            with set_http_request(inbound):
                await as_the_caller()
        else:
            await asyncio.create_task(as_the_caller())

    control, *shared = seen
    assert (control.headers[CALLER_HEADER], control.headers.get(TURN_HEADER)) == (caller, turn)
    assert len(shared) == 2  # the link and the GET
    for request in shared:
        assert not {CALLER_HEADER, TURN_HEADER} & set(request.headers.keys()), request.url
        assert (request.headers[CALLER_PRINCIPAL_HEADER], request.headers[SURFACE_HEADER]) == (
            "caller-principal-secret",
            surface,
        ), request.url


async def test_reads_of_two_surfaces_never_join_one_fetch() -> None:
    """A Studio read and a public MCP read of one table, both in flight at once,
    each fetch through a flight of their own, so neither's dfo-apis calls log
    under the other's surface."""
    clear_series_statistics_cache()
    data = _parquet_bytes([_row(stat_var="dcid:VarA")])
    digest = _digest_for(data)
    artifact = _manifest(rendering={"statistics": "series"}, artifact_digest=digest).artifacts[0]
    gets: list[httpx2.Request] = []
    release = asyncio.Event()

    def snapshot_handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_snapshot_payload(artifact_digest=digest))

    async def get_handler(request: httpx2.Request) -> httpx2.Response:
        gets.append(request)
        await release.wait()
        return httpx2.Response(200, content=data)

    transport = httpx2.MockTransport(get_handler)
    settings = _settings(dfo_caller_principal="caller-principal-secret")
    async with _client(snapshot_handler, settings=settings) as upstream:
        client_holder.set_client(upstream)

        def read_as(caller: str) -> asyncio.Task[pa.Table]:
            inbound = Request(
                {"type": "http", "headers": [(CALLER_HEADER.encode(), caller.encode())]}
            )
            with set_http_request(inbound):
                return asyncio.create_task(
                    fetch_series_statistics_table(
                        subject_id=_SPEC_ID,
                        content_version=_CONTENT_VERSION,
                        artifact=artifact,
                        expected_series=1,
                        continuing=None,
                        transport=transport,
                    )
                )

        reads = [read_as(_CONVERSATION_A), read_as(_ADDRESS_A)]
        # A shared flight would send one GET and hold it; poll rather than wait
        # on an event the failing case never sets.
        async with asyncio.timeout(5):
            while len(gets) < 2:
                await asyncio.sleep(0.01)
        release.set()
        await asyncio.gather(*reads)

    assert sorted(request.headers[SURFACE_HEADER] for request in gets) == ["mcp", "studio"]


def _oracle_series_index(table: pa.Table, *, continuing: str | None) -> list[int]:
    """Each row's series head, read row by row. A row's identity is the JSON of
    its stat_var, entities and facet less `measurementMethod`, and the head is
    the first row of that identity whose method is not `continuing`."""

    def identity(
        stat_var: str, entities: Sequence[Mapping[str, str]], facet: Mapping[str, Any]
    ) -> tuple[str, str | None]:
        rest = {key: value for key, value in facet.items() if key != "measurementMethod"}
        method = facet.get("measurementMethod")
        return (
            json.dumps([stat_var, list(entities), rest], sort_keys=True),
            method if isinstance(method, str) else None,
        )

    keys = [
        identity(stat_var, entities, json.loads(text))
        for stat_var, entities, text in zip(
            table.column("stat_var").to_pylist(),
            table.column("entities").to_pylist(),
            table.column("facet").to_pylist(),
            strict=True,
        )
    ]
    leads: dict[str, int] = {}
    for index, (key, method) in enumerate(keys):
        if continuing is None or method != continuing:
            leads.setdefault(key, index)
    return [
        leads.get(key, index) if continuing is not None and method == continuing else index
        for index, (key, method) in enumerate(keys)
    ]


# The three columns `series_index` reads, nullable throughout so a table can
# hold the nulls `SERIES_STATISTICS_ARROW_SCHEMA` refuses.
_INDEX_SCHEMA = pa.schema(
    [("stat_var", pa.string()), ("entities", _ENTITIES_TYPE), ("facet", pa.string())]
)
_ENTITY_POOL: list[dict[str, str | None] | None] = [
    {"role": "provider", "ref": "country/FRA"},
    {"role": "provider", "ref": "country/DEU"},
    {"role": "recipient", "ref": "country/TGO"},
    {"role": "recipient", "ref": "country/FRA"},
    {"role": None, "ref": "country/TGO"},
    {"role": None, "ref": None},
    None,
]
# Spellings that decode to equal facets (key order, whitespace) sit beside
# ones that differ only in method, a null method, a non-string method and no
# method at all.
_FACET_POOL = [
    '{"measurementMethod": "reported", "unit": "dcid:USDollar"}',
    '{"unit": "dcid:USDollar", "measurementMethod": "reported"}',
    '{"unit":"dcid:USDollar","measurementMethod":"estimated"}',
    '{"measurementMethod": "estimated", "unit": "dcid:USDollar"}',
    '{"unit": "dcid:USDollar"}',
    '{"measurementMethod": null, "unit": "dcid:USDollar"}',
    '{"measurementMethod": 3, "unit": "dcid:USDollar"}',
    '{"measurementMethod": "estimated", "unit": "dcid:EUR"}',
    '{"measurementMethod": "reported", "unit": "dcid:EUR", "basis": "net"}',
    '{"unit": "dcid:EUR", "basis": "net", "measurementMethod": "estimated"}',
]


def _random_index_table(seed: int, rows: int, *, stat_vars: int = 4) -> pa.Table:
    """A seeded table of repeated variables, facets and entity lists, the lists
    drawn in varying orders and lengths and with null elements and fields."""
    rng = random.Random(seed)
    stat_var_pool: list[str | None] = [f"dcid:Var{index}" for index in range(stat_vars)]
    stat_var_pool.append(None)
    batch = {
        "stat_var": [rng.choice(stat_var_pool) for _ in range(rows)],
        "entities": [
            [rng.choice(_ENTITY_POOL) for _ in range(rng.choice([0, 1, 2, 2, 2, 3]))]
            for _ in range(rows)
        ],
        "facet": [rng.choice(_FACET_POOL) for _ in range(rows)],
    }
    table = pa.Table.from_pydict(batch, schema=_INDEX_SCHEMA)
    # Several chunks and a sliced start, as a concatenated or filtered read leaves them.
    third = rows // 3
    return pa.concat_tables([table.slice(0, third), table.slice(third)]).slice(1)


@pytest.mark.parametrize("continuing", [None, "estimated", "reported", "unnamed", "3"])
@pytest.mark.parametrize("seed", range(12))
def test_series_index_matches_the_row_by_row_oracle(seed: int, continuing: str | None) -> None:
    table = _random_index_table(seed, rows=200 + 37 * seed)
    expected = _oracle_series_index(table, continuing=continuing)

    assert series_index(table, continuing=continuing).to_pylist() == expected
    if continuing is not None:
        assert _series_count(table, continuing=continuing) == len(set(expected))


def test_series_index_matches_the_oracle_at_the_mint_row_cap() -> None:
    """250,000 rows, the mint's row cap. The oracle's row loop takes about 3 s."""
    table = _random_index_table(7, rows=250_000, stat_vars=40)
    expected = _oracle_series_index(table, continuing="estimated")

    assert series_index(table, continuing="estimated").to_pylist() == expected
    assert _series_count(table, continuing="estimated") == len(set(expected))


def test_series_index_of_an_empty_table_is_empty() -> None:
    table = _INDEX_SCHEMA.empty_table()

    assert series_index(table, continuing="estimated").to_pylist() == []
    assert _series_count(table, continuing="estimated") == 0


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        ("facet", None, TypeError),
        ("entities", None, TypeError),
        ("facet", "not json", ValueError),
        ("facet", '["a JSON array"]', AttributeError),
    ],
)
@pytest.mark.parametrize("continuing", [None, "estimated"])
def test_series_index_refuses_a_row_the_oracle_refuses(
    column: str, value: str | None, error: type[Exception], continuing: str | None
) -> None:
    rows = _random_index_table(3, rows=20).to_pylist()
    rows[11][column] = value
    table = pa.Table.from_pylist(rows, schema=_INDEX_SCHEMA)

    with pytest.raises(error):
        _oracle_series_index(table, continuing=continuing)
    with pytest.raises(error):
        series_index(table, continuing=continuing)
