"""The cross-service boundary this test proves: a frame `data_mcp.get_data`
registers is resolvable by an `analysis_mcp` verb, inside the real composed app
the harness runs Studio's calls in -- not two services' own unit tests asserting
compatible shapes in isolation.
"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest
from analysis_mcp.derive.sources import DerivedApis, derived_apis_holder
from common.apis.client import LiveApisClient
from common.materialisation.frame_codec import frame_to_parquet_bytes
from common.mcp.meta_keys import FRAME_REF_META_KEY
from data_mcp.get_data import version_path
from data_mcp.upstream import holder as client_holder
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from harness.agents.host.surface import build_studio_surface
from harness.server import create_app
from harness.settings import Settings
from testkit.asgi import run_lifespan
from testkit.env import clean_env
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response, version_facts

from .support.replay_support import data_mcp_client

_SPEC_ID = "spec_" + "5" * 32
_VERSIONS = f"/v2/datasets/{_SPEC_ID}/versions"
_SIGNED_URL = "https://storage.test/working/canonical.parquet?ttl=300"


def _frame() -> Frame:
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:Test",
                "reporter": "country/KEN",
                "time_period": "2020",
                "value": 1.5,
            }
        ],
    )


_clean_env = clean_env(("DATABASE_URL", "PORT"))


@pytest.fixture(autouse=True)
async def _reset_data_mcp_client() -> AsyncIterator[None]:
    """Nothing in `data_mcp.server`'s own lifespan touches `data_mcp.upstream.holder` (only the
    definition store and the frame store are lifespan-managed), so a client set here
    would otherwise leak into a later test -- including one in another package
    entirely, since this workspace's whole suite runs in one process.
    """
    yield
    client_holder.set_client(None)


# The version's token. The analysis runner's recorded replies hold the filter of this
# pair, so the frame's grammar token keeps the request the replay answers.
_CONTENT_VERSION = mint_content_version(frame_sha256=frame_sha256(_frame()))
_ROWS = f"{_VERSIONS}/{_CONTENT_VERSION}/data"


def _parquet_bytes() -> bytes:
    """One row in the canonical layout: the stored version's Parquet file."""
    return frame_to_parquet_bytes(_frame())


def _version_facts() -> dict[str, Any]:
    """The facts dfo-apis serves for the stored version of `_SPEC_ID`."""
    return version_facts(
        _SPEC_ID,
        _CONTENT_VERSION,
        sentence="A test value for Kenya in 2020.",
        rows_sha256=frame_sha256(_frame()),
        coverage={"places": 1, "from": 2020, "to": 2020, "series": 1, "rows": 1},
        citation=[{"source": "across-services test fixture"}],
        files={
            "parquet": {
                "href": f"{_ROWS}?format=parquet",
                "bytes": len(_parquet_bytes()),
                "sha256": hashlib.sha256(_parquet_bytes()).hexdigest(),
                "state": "stored",
            }
        },
    )


async def test_a_frame_data_mcp_registers_resolves_through_an_analysis_mcp_verb(
    monkeypatch: pytest.MonkeyPatch, pg_database_url: str
) -> None:
    """`get_data`, called on the Studio surface the composed app builds, reads the
    dataset's stored version and registers its frame in the shared
    `common.materialisation` store; a `filter` call on the same surface then resolves
    that exact `{spec_id, content_version}` pair in the same store, and asks dfo-apis for the
    `/v2` dataset it was read from -- the actual boundary this test proves, across the servers' own lifespans in the real composition, not two
    services' own unit tests asserting compatible shapes in isolation.

    The signed storage URL the rows route redirects to is read through
    `version_path.storage_transport`, patched here so no socket opens.
    """
    monkeypatch.setattr(
        version_path,
        "storage_transport",
        StubTransport(
            lambda request: (
                httpx2.Response(200, content=_parquet_bytes())
                if str(request.url) == _SIGNED_URL
                else httpx2.Response(404)
            ),
            apis=None,
        ),
    )

    def apis(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and request.url.path == _VERSIONS:
            return httpx2.Response(200, json=_version_facts())
        if request.method == "GET" and request.url.path == _ROWS:
            return httpx2.Response(302, headers={"Location": _SIGNED_URL})
        raise AssertionError(f"unexpected call to {request.method} {request.url.path}")

    client_holder.set_client(data_mcp_client(apis))

    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with run_lifespan(app):
        surface = build_studio_surface(settings=app.state.settings)
        get_data_result = await surface.call_tool(op="get_data", arguments={"spec_id": _SPEC_ID})

        assert get_data_result.is_error is False, get_data_result.text
        assert (get_data_result.meta or {})[FRAME_REF_META_KEY] == {
            "spec_id": _SPEC_ID,
            "content_version": _CONTENT_VERSION,
        }

        asked: list[str] = []

        def no_dataset(request: httpx2.Request) -> httpx2.Response:
            asked.append(f"{request.method} {request.url.path}")
            of_version = "/versions/" in request.url.path
            return problem_response("version_unknown" if of_version else "dataset_unknown")

        derived_apis_holder.set(
            DerivedApis(
                client=LiveApisClient(
                    base_url="http://apis.test",
                    transport=StubTransport(no_dataset, apis="http://apis.test"),
                ),
                max_rows=10,
                timeout_s=5.0,
            )
        )
        await surface.call_tool(
            op="filter",
            arguments={"frame_ref": {"spec_id": _SPEC_ID, "content_version": _CONTENT_VERSION}},
        )

    # The one assertion that proves the boundary: `filter` reads the dataset route only for a
    # frame the store's trace names as a `/v2` version's, which `data_mcp.get_data` stored,
    # so both servers resolve one store.
    assert f"GET /v2/datasets/{_SPEC_ID}" in asked
