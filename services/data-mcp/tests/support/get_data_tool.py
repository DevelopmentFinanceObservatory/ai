"""Helpers the get_data/test_tool tests share with other test modules."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx2
import pytest
from common.apis import versions
from common.apis.auth import AuthProvider
from common.mcp.meta_keys import MINT_ADMISSION_META_KEY
from data_mcp.get_data import admission as mint_admission
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.client import CallToolResult

from .node_fixtures import typed_nodes_handler
from .upstream_client import Handler, _client, _settings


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


# The graph's node route, which a handler answers every dcid not held on
# (`answering_nodes`).
NODES_PATH = "/internal/graph/nodes"
not_held_nodes = typed_nodes_handler(lambda dcid: {"ref": dcid, "status": "not_held"})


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
    arguments: dict[str, object],
    *,
    auth: AuthProvider | None = None,
    meta: dict[str, Any] | None = None,
    routes_nodes: bool = False,
) -> CallToolResult:
    """One `get_data` call against `handler`, whose node route `answering_nodes` answers
    unless `routes_nodes` says `handler` routes it."""
    routed = handler if routes_nodes else answering_nodes(handler)
    async with _client(
        routed,
        auth=auth,
        settings=_settings(live_refresh_principal="offline-refresh"),
    ) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            return await client.call_tool("get_data", arguments, raise_on_error=False, meta=meta)


_BACKGROUND_META = {MINT_ADMISSION_META_KEY: "background"}


@contextmanager
def _as_the_harness(*, harness: bool = True, account: bool = True) -> Iterator[None]:
    """Make the in-memory client's calls read as the harness's in-process calls
    (`common.service.supplied_call.in_process_call`) when `harness`, their `_meta` the
    request's, or as an outside client's otherwise. They serve an `account`, or a guest."""

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mint_admission, "in_process_call", lambda: harness)
        patch.setattr(versions, "signed_in", lambda _path: account)
        yield
