"""Tests for the refusals of the `download_data` tool, which only reads `/v2` versions."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.upstream_client import _client, _settings, text_of

SITE = "https://developmentfinance.org"
FETCHED = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "2" * 32}
DERIVED = {"spec_id": "ops_" + "3" * 32, "content_version": "ocv_" + "4" * 32}


@pytest.fixture
async def store() -> AsyncIterator[InMemoryMaterialisationStore]:
    held = InMemoryMaterialisationStore()
    set_store(held)
    yield held
    set_store(None)


async def _call(arguments: dict[str, Any]) -> tuple[CallToolResult, list[httpx2.Request]]:
    """`download_data` against a dfo-apis that answers every request with the `/v2`
    problem `not_found`, and the requests it received."""
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(404, json={"code": "not_found", "action": "fix", "status": 404})

    async with _client(handler, settings=_settings(dfo_site_origin=SITE)) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            result = await client.call_tool("download_data", arguments, raise_on_error=False)
    return result, requests


@pytest.mark.parametrize("spec_id", [FETCHED["spec_id"], DERIVED["spec_id"]])
async def test_a_bare_spec_id_refuses_frame_ref_incomplete_without_a_call(
    store: InMemoryMaterialisationStore, spec_id: str
) -> None:
    """A bare id refuses before any call: the newest version of a dataset can need a
    build, and the tool only reads."""
    result, requests = await _call({"frame_ref": {"spec_id": spec_id}})

    assert result.is_error
    assert result.structured_content is not None
    assert result.structured_content["code"] == "frame_ref_incomplete"
    assert requests == []


async def test_a_computed_frame_refuses_frame_not_held_without_a_call(
    store: InMemoryMaterialisationStore,
) -> None:
    result, requests = await _call({"frame_ref": DERIVED})

    assert result.is_error
    structured = result.structured_content
    assert structured is not None
    assert (structured["code"], structured["fix"]) == ("frame_not_held", {"kind": "computed"})
    assert requests == []


async def test_a_pair_no_version_holds_refuses_frame_not_held_after_reads_alone(
    store: InMemoryMaterialisationStore,
) -> None:
    """A `spec_` pair dfo-apis holds no `/v2` version under refuses with `get_data` as
    the next step, and the tool asked dfo-apis nothing but the version read: no version
    request (route 8), no version 1 exports door."""
    result, requests = await _call({"frame_ref": FETCHED, "format": "xlsx", "bundle": True})

    assert result.is_error, text_of(result)
    structured = result.structured_content
    assert structured is not None
    assert (structured["code"], structured["fix"]) == (
        "frame_not_held",
        {"kind": "no_version", "next_step": "get_data"},
    )
    assert [(r.method, r.url.path) for r in requests] == [
        ("GET", f"/v2/datasets/{FETCHED['spec_id']}/versions/{FETCHED['content_version']}")
    ]


async def test_the_public_schema_requires_both_ids_of_the_frame() -> None:
    async with Client(mcp) as client:
        (tool,) = [t for t in await client.list_tools() if t.name == "download_data"]

    frame_ref = tool.input_schema["properties"]["frame_ref"]
    assert frame_ref["required"] == ["spec_id", "content_version"]
