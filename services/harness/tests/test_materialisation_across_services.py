"""The cross-service boundary this test proves: a frame `data_mcp.get_data`
registers is resolvable by an `analysis_mcp` verb, inside the real composed app
the harness runs Studio's calls in -- not two services' own unit tests asserting
compatible shapes in isolation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx2
import pytest
from common.materialisation.frame_codec import frame_to_parquet_bytes
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.mcp.meta_keys import FRAME_REF_META_KEY
from common.service.call_limit import CallDeadline
from data_mcp.frames import register
from data_mcp.get_data import mint as get_data_mint
from data_mcp.get_data.mint import RootMint, mint_recorded_root
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.deadline import EXTERNAL_CALL_BUDGET, use_call_budget
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from harness.agents.host.surface import build_studio_surface
from harness.server import create_app
from harness.settings import Settings
from testkit.asgi import run_lifespan
from testkit.env import clean_env

from .support.replay_support import data_mcp_client

_SPEC_ID = "spec_" + "5" * 32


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


# The version's token, minted from its canonical frame as apis mints it.
_CONTENT_VERSION = mint_content_version(frame_sha256=frame_sha256(_frame()))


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


def _mint_response() -> dict[str, Any]:
    """A mint response shaped like `data-mcp`'s own `get_data/test_tool.py` fixtures,
    with one difference: `content_version` here actually matches `FrameRef`'s pair
    pattern (`^cv_[0-9a-f]{32}$`) -- most of that module's own fixtures deliberately
    don't, since they stub `materialise_and_register` rather than exercising it, the
    same way this test needs to.
    """
    return {
        "schema_version": 1,
        "definition": {
            "schema_version": 1,
            "spec_id": _SPEC_ID,
            "identity": {
                "identity_version": "spec1",
                "shape": {"id": "AcrossServicesShape", "kind": "stat_var"},
                "entities": {"reporter": ["country/KEN"]},
                "facets": {},
                "requested_window": {"kind": "all"},
                "slots": [],
            },
        },
        "content_version": _CONTENT_VERSION,
        "coverage": {"rows": 1, "dimensions": []},
        "citation": {"text": "across-services test fixture", "sources": []},
        "trace": {"graph_revision": "g1", "facets": []},
        "warnings": [],
        "artifacts": [
            {
                "artifact_digest": _artifact_digest(),
                "rendering": {"bundle": False, "format": "parquet", "layout": "frame"},
                "bytes": 100,
                "media_type": "application/vnd.apache.parquet",
                "created_at": "2026-08-11T00:00:00+00:00",
                "tier": "working",
                "url": "/links/should-not-be-fetched",
            }
        ],
    }


def _parquet_bytes() -> bytes:
    """One row in the canonical layout: the version's canonical frame, which the
    default mint registers, and its frame file."""
    return frame_to_parquet_bytes(_frame())


def _artifact_digest() -> str:
    """`_mint_response`'s own advertised `artifact_digest`, computed truthfully from
    `_parquet_bytes()` so the fetch-parse-register path's own digest gate passes."""
    return f"sha256:{hashlib.sha256(_parquet_bytes()).hexdigest()}"


async def test_a_frame_data_mcp_registers_resolves_through_an_analysis_mcp_verb(
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
) -> None:
    """`get_data`, called on the Studio surface the composed app builds, fetches and
    registers a frame in the shared `common.materialisation` store; a `filter` call on
    the same surface then resolves that exact `{spec_id, content_version}` pair -- the
    actual boundary this test proves, across the servers' own lifespans in the real
    composition, not two services' own unit tests asserting compatible shapes in
    isolation.

    The bare signed-URL GET is the one hop nothing in `data_mcp.get_data.tool`
    threads a test transport into (see `data_mcp.frames.register.materialise_and_register`'s
    own `transport` parameter, which only `data_mcp`'s own suite exercises directly);
    patched here at `fetch_artifact_bytes`, the same function `data-mcp`'s own
    `get_data/test_tool.py::test_successful_get_data_call_registers_a_frame_end_to_end`
    uses to prove the tool-to-store wiring without opening a real socket.
    """

    async def fake_fetch(**_kwargs: Any) -> bytes:
        return _parquet_bytes()

    monkeypatch.setattr(register, "fetch_artifact_bytes", fake_fetch)

    def mint_handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=_mint_response())
        if request.url.path == f"/api/datasets/{_SPEC_ID}/{_CONTENT_VERSION}":
            # The snapshot lists the version's canonical frame beside the frame file.
            snapshot = _mint_response()
            snapshot["artifacts"].append(
                snapshot["artifacts"][0]
                | {"rendering": {"format": "frame"}, "url": "/links/canonical"}
            )
            return httpx2.Response(200, json=snapshot)
        raise AssertionError(f"unexpected call to {request.url.path}")

    client_holder.set_client(data_mcp_client(mint_handler))

    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with run_lifespan(app):
        surface = build_studio_surface(settings=app.state.settings)
        get_data_result = await surface.call_tool(op="get_data", arguments={"spec_id": _SPEC_ID})

        assert get_data_result.is_error is False
        assert (get_data_result.meta or {})[FRAME_REF_META_KEY] == {
            "spec_id": _SPEC_ID,
            "content_version": _CONTENT_VERSION,
        }

        filter_result = await surface.call_tool(
            op="filter",
            arguments={"frame_ref": {"spec_id": _SPEC_ID, "content_version": _CONTENT_VERSION}},
        )

    # The one assertion that proves the boundary: a genuine `frame_not_held` would mean the
    # store `data_mcp.get_data` wrote into and the store this `filter` call
    # resolved against were never actually the same store.
    assert filter_result.is_error is False


# The party kind columns out of sorted order. apis stores each file's `rendering` with
# `columns` as sent, so this order names a file of its own.
_KINDS_UNSORTED = ("party_kind", "party_class", "party_whole")


def _kinds_file(options: Mapping[str, Any], columns: Sequence[str]) -> tuple[dict[str, Any], bytes]:
    """The frame-layout file a version holds for the mint `options` with `columns` in
    that order, and its bytes. Both orders hold `_frame()`, and each file's bytes differ
    by the order its footer names, so a digest names one order."""
    rendering = {**options, "columns": list(columns)}
    data = frame_to_parquet_bytes(_frame(), metadata={"columns": ",".join(columns).encode()})
    entry = _mint_response()["artifacts"][0] | {
        "artifact_digest": f"sha256:{hashlib.sha256(data).hexdigest()}",
        "rendering": rendering,
        "bytes": len(data),
        "url": f"/links/{'-'.join(columns)}",
    }
    return entry, data


def _file_a_root_reads(
    root: Mapping[str, Any], artifacts: Sequence[Mapping[str, Any]]
) -> Mapping[str, Any]:
    """The file a dfo-apis analysis root reads, by the rule of dfo-apis
    `datasets_api/root_options.py` `mint_options`: the frame-layout Parquet whose rendering
    is the root's rendering with its `columns` sorted and listed once. dfo-apis then
    refuses `artifact_expired` unless the root's `artifact_digest` names this file."""
    rendering = root["rendering"]
    options: dict[str, Any] = {"format": "parquet", "bundle": False, "layout": "frame"}
    if rendering["columns"]:
        options["columns"] = sorted(set(rendering["columns"]))
    if rendering["without_party_totals"]:
        options["without_party_totals"] = True
    (read,) = [a for a in artifacts if a["rendering"] == options]
    return read


@pytest.mark.parametrize("mint", ["get_data", "recorded_root"])
async def test_a_kinds_frame_pins_the_bytes_its_analysis_root_reads(
    mint: str,
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
    runner: Any,
) -> None:
    """A frame minted with the party kind columns in an unsorted order pins the file a
    dfo-apis analysis root of it reads, and the user received that file's bytes.

    `get_data` sends the kinds in this order to a version that holds a file for each
    order. `recorded_root`
    replays a mint record written in that order through `mint_recorded_root`, whose mint
    lists only the file in the order it sends. analysis-mcp's `filter`, called on the
    Studio surface the composed app builds, then sends the frame's root to the replayed runner, which keeps the request it cannot
    answer, and the file that root reads is picked by dfo-apis' rule (`_file_a_root_reads`).
    """
    monkeypatch.setattr(get_data_mint, "KIND_COLUMNS", _KINDS_UNSORTED)
    # The version's file for each order of the kinds, which a root of either order reads.
    version_files: list[dict[str, Any]] = []
    file_bytes: dict[str, bytes] = {}
    fetched: list[bytes] = []

    async def fake_fetch(*, artifact_digest: str, **_kwargs: Any) -> bytes:
        fetched.append(file_bytes[artifact_digest])
        return file_bytes[artifact_digest]

    monkeypatch.setattr(register, "fetch_artifact_bytes", fake_fetch)

    def mint_handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path != "/api/datasets":
            raise AssertionError(f"unexpected call to {request.url.path}")
        options = json.loads(request.content)["options"]
        version_files.clear()
        for columns in (_KINDS_UNSORTED, sorted(_KINDS_UNSORTED)):
            entry, data = _kinds_file(options, columns)
            version_files.append(entry)
            file_bytes[entry["artifact_digest"]] = data
        # The `get_data` mint lists both files, the order sent first. The replayed mint
        # lists only the file in the order sent.
        listed = [
            entry for entry in version_files if mint == "get_data" or entry["rendering"] == options
        ]
        return httpx2.Response(200, json=_mint_response() | {"artifacts": listed})

    client_holder.set_client(data_mcp_client(mint_handler))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with run_lifespan(app):
        surface = build_studio_surface(settings=app.state.settings)
        if mint == "get_data":
            minted = await surface.call_tool(
                op="get_data",
                arguments={"spec_id": _SPEC_ID, "without_party_totals": True},
            )
            assert minted.is_error is False, minted.text
            assert minted.structured_content is not None
            frame = minted.structured_content["frame_ref"]
        else:
            dataset = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
            record = MintRecord(
                frame=dataset,
                dataset=dataset,
                options={
                    "format": "parquet",
                    "bundle": False,
                    "layout": "frame",
                    "columns": list(_KINDS_UNSORTED),
                    "without_party_totals": True,
                },
            )
            # The budget the recipe replayer mints its roots under.
            with use_call_budget(EXTERNAL_CALL_BUDGET):
                root_mint = await mint_recorded_root(record, deadline=CallDeadline.after(40.0))
            assert isinstance(root_mint, RootMint), root_mint
            frame = root_mint.frame.model_dump()

        await surface.call_tool(op="filter", arguments={"frame_ref": frame})

    (received,) = fetched
    root = runner.requests[-1]["tree"]["inputs"]["data"]
    read = _file_a_root_reads(root, version_files)
    assert f"sha256:{hashlib.sha256(received).hexdigest()}" == read["artifact_digest"]
    assert root["artifact_digest"] == read["artifact_digest"]
