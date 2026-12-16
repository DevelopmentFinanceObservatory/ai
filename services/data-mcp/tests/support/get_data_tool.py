"""Helpers the get_data/test_tool tests share with other test modules."""

from __future__ import annotations

import inspect
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx2
import pytest
from common.apis.auth import AuthProvider
from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import MINT_ADMISSION_META_KEY
from data_mcp.definitions.holder import set_store
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.frames.register import MaterialisationOutcome
from data_mcp.get_data import admission as mint_admission
from data_mcp.get_data import mint
from data_mcp.get_data.manifest import Manifest
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.client import CallToolResult

from .upstream_client import Handler, _client


def mint_pair(manifest: Manifest) -> FrameRef:
    """The manifest's own pair, which a frame minted with the default columns is
    held under. Built unvalidated, since most manifests here carry a short
    `content_version` like `"cv_1"`."""
    return FrameRef.model_construct(
        spec_id=manifest.definition.spec_id, content_version=manifest.content_version
    )


@pytest.fixture(autouse=True)
def stub_materialise_and_register(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub `materialise_and_register` to a registered outcome under the manifest's own
    pair. A module imports this for its autouse effect when its manifests carry a
    `content_version` like `"cv_1"`, which the real function refuses; a test drives the
    real fetch-parse-register path by calling `monkeypatch.undo()` first."""

    async def _stub(*, manifest: Manifest, **_: Any) -> MaterialisationOutcome:
        return MaterialisationOutcome(
            status="registered", attempts=0, frame_ref=mint_pair(manifest)
        )

    monkeypatch.setattr(mint, "materialise_and_register", _stub)


class _StubStore:
    """A store that always answers `stored` for `.get()`, whatever the id."""

    def __init__(self, stored: StoredDefinition | None) -> None:
        self._stored = stored
        self.get_calls: list[tuple[str, int]] = []

    async def put_many(self, definitions: Any) -> None:
        raise AssertionError("no re-mint is expected in this test")

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        self.get_calls.append((spec_id, schema_version))
        return self._stored

    async def aclose(self) -> None:
        pass


def _identity_doc(
    *,
    entities: dict[str, list[str]] | None = None,
    shape_id: str = "MalariaGrantDisbursements",
    open_roles: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "identity_version": "spec1",
        "shape": {"id": shape_id, "kind": "stat_var"},
        "entities": entities if entities is not None else {"recipient": ["country/KEN"]},
        "facets": {"provenance": {"ref": "OECD_DAC2A", "state": "value"}},
        "requested_window": {"kind": "all"},
        "slots": [],
        **({"open_roles": open_roles} if open_roles is not None else {}),
    }


def _stored_definition(**identity_kwargs: Any) -> StoredDefinition:
    identity = _identity_doc(**identity_kwargs)
    canonical_bytes = canonicalize(identity)
    return StoredDefinition(
        spec_id=spec_id_for(canonical_bytes), schema_version=1, canonical_bytes=canonical_bytes
    )


def _manifest_response(
    *,
    spec_id: str,
    content_version: str = "cv_1",
    entities: dict[str, list[str]] | None = None,
    shape_id: str = "MalariaGrantDisbursements",
    artifact_digest: str = "sha256:" + "1" * 64,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "definition": {
            "schema_version": 1,
            "spec_id": spec_id,
            "identity": _identity_doc(entities=entities, shape_id=shape_id),
        },
        "content_version": content_version,
        "coverage": {
            "rows": 1,
            "dimensions": [{"count": 1, "label": "recipient"}],
            "window": {"start_year": 2015, "end_year": 2015},
        },
        "citation": {
            "text": "OECD DAC2a",
            "sources": [{"ref": "OECD_DAC2A", "label": "OECD DAC2a"}],
        },
        "trace": {},
        "warnings": [],
        "artifacts": [
            {
                "artifact_digest": artifact_digest,
                "rendering": {"bundle": False, "format": "parquet", "layout": "frame"},
                "bytes": 100,
                "media_type": "application/octet-stream",
                "created_at": "2026-08-11T00:00:00+00:00",
                "tier": "working",
                "url": "/links/should-not-leak",
            }
        ],
    }


# The graph's node route, which `get_data` reads the labels of the refs its digest names
# through (`data_mcp.get_data.mint._fetch_labels`).
NODES_PATH = "/api/graph/nodes"


def not_held_nodes(request: httpx2.Request) -> httpx2.Response:
    """The node route's answer to `request`: every dcid it asks for, not held."""
    dcids = json.loads(request.content)["dcids"]
    return httpx2.Response(
        200, json={"nodes": [{"ref": dcid, "status": "not_held"} for dcid in dcids]}
    )


def answering_nodes(handler: Handler) -> Handler:
    """`handler`, with the node route answering every dcid not held, so a test that is
    not about labels need not route it, records no node request, and its digest names
    refs bare."""

    async def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == NODES_PATH:
            return not_held_nodes(request)
        response = handler(request)
        return await response if inspect.isawaitable(response) else response

    return answer


async def _call_get_data(
    handler: Handler,
    store: Any,
    arguments: dict[str, object],
    *,
    auth: AuthProvider | None = None,
    meta: dict[str, Any] | None = None,
    routes_nodes: bool = False,
) -> CallToolResult:
    """One `get_data` call against `handler`, whose node route `answering_nodes` answers
    unless `routes_nodes` says `handler` routes it."""
    routed = handler if routes_nodes else answering_nodes(handler)
    async with _client(routed, auth=auth) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            # server.py's lifespan already built its own store on entering
            # `Client(mcp)`; this override lands before the tool call itself
            # runs, since `get_data` only reads the store via `get_store()`
            # once the request is dispatched below.
            set_store(store)
            return await client.call_tool("get_data", arguments, raise_on_error=False, meta=meta)


_BACKGROUND_META = {MINT_ADMISSION_META_KEY: "background"}

# A window override. A call that narrows its dataset mints through `/api/datasets`; a
# call for the dataset as it stands reads the stored version through the `/v2` version
# routes (`data_mcp.get_data.version_path`). A test of the mint passes this scope.
_WINDOWED = {"window": {"kind": "range", "start_year": 2020, "end_year": 2024}}


@contextmanager
def _as_the_harness(*, harness: bool = True) -> Iterator[None]:
    """Make the in-memory client's calls read as the harness's in-process calls
    (`common.service.supplied_call.in_process_call`) when `harness`, their `_meta` the
    request's, or as an outside client's otherwise."""

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mint_admission, "in_process_call", lambda: harness)
        yield


_SUM_GROUPBY = {"by": ["time_period"], "op": "sum"}


def _summed_manifest_response(
    *,
    spec_id: str,
    content_version: str,
    artifact_digest: str = "sha256:" + "1" * 64,
    contributing_member_count: int | None = None,
    stat_var_label: str | None = None,
) -> dict[str, Any]:
    """A summed mint's manifest: the groupby rendering, a trace listing two StatVars with
    rows and one without, and, for a version stored before descriptions
    (`contributing_member_count` set), apis' `stat_vars_summed` warning."""
    response = _manifest_response(
        spec_id=spec_id, content_version=content_version, artifact_digest=artifact_digest
    )
    response["trace"] = {
        "resolved_stat_vars": [
            {"ref": "dcid:Grants_Primary", "observation_count": 4},
            {"ref": "dcid:Grants_Secondary", "observation_count": 3},
            {"ref": "dcid:Grants_Tertiary", "observation_count": 0},
        ]
    }
    response["artifacts"][0]["rendering"] = {
        "bundle": False,
        "format": "parquet",
        "layout": "frame",
        "groupby": _SUM_GROUPBY,
    }
    if contributing_member_count is not None:
        response["warnings"] = [
            {
                "code": "stat_vars_summed",
                "severity": "info",
                "message": (
                    "The series sums observations from more than one StatVar in the requested "
                    f"family. {contributing_member_count} StatVars were summed into "
                    f"dcid:{spec_id}."
                ),
                "contributing_member_count": contributing_member_count,
                "stat_var_label": stat_var_label,
            }
        ]
    return response


_SECTOR_BREAKDOWN = {"code_system": "crsPurpose", "level": 0}


# The `options.groupby` `_SECTOR_BREAKDOWN` mints with.
_SECTOR_BREAKDOWN_GROUPBY = {
    "by": ["crsPurpose", "time_period"],
    "op": "sum",
    "levels": {"crsPurpose": 0},
}
