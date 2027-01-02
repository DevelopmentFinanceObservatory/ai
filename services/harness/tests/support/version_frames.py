"""Frames of `/v2` datasets that analysis-mcp calculates over, answered by dfo-apis' recorded
derived datasets (`testkit.derives`)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

import httpx2
from analysis_mcp.derive.sources import DerivedApis, derived_apis_holder
from analysis_mcp.runner.derived import TYPED_NODES_PATH, RunnerClient, runner_holder
from common.apis.client import LiveApisClient
from common.materialisation.frame_codec import frame_from_verified_parquet_bytes
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.service.settings import Readers
from testkit.derives import APIS, RecordedDerives, recording
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

_READ = recording("sources").read
_AID, _TOTALS = _READ
# Aid from 32 donors to Ghana and Kenya, 2018 to 2022, and to each of the two in total.
AID_FRAME = {"spec_id": _AID, "content_version": _READ[_AID]}
TOTALS_FRAME = {"spec_id": _TOTALS, "content_version": _READ[_TOTALS]}


async def _no_token() -> Mapping[str, str]:
    return {}


def _runner(request: httpx2.Request) -> httpx2.Response:
    """What the version 1 runner's client reads for a `/v2` call: datasets, and labels."""
    if request.url.path == "/api/graph/nodes":
        return httpx2.Response(200, json={"nodes": []})
    if request.url.path == TYPED_NODES_PATH:
        return httpx2.Response(200, json={"mode": "batch", "items": []})
    for exchange in recording("sources").exchanges:
        if exchange["path"] == request.url.path and exchange["path"].count("/") == 3:
            return httpx2.Response(exchange["reply"]["status"], json=exchange["reply"]["body"])
    return problem_response("dataset_unknown")


@asynccontextmanager
async def recorded_version_frames(
    *, v2_graph_enabled: bool = False, live_refresh_principal: str | None = None
) -> AsyncIterator[RecordedDerives]:
    """dfo-apis for the verbs, over a frame store that holds `AID_FRAME` and `TOTALS_FRAME`."""
    recorded = RecordedDerives()
    store = InMemoryMaterialisationStore()
    set_store(store)
    # No call reads a stored frame's rows, so both pairs hold the same ones.
    [data] = recording("sources").files.values()
    for ref in (AID_FRAME, TOTALS_FRAME):
        trace = MaterialisationTrace(
            upstream_trace={},
            options={},
            dataset_content_version=ref["content_version"],
            v2_version=True,
            **ref,
        )
        await store.put(
            FrameRef(**ref), frame=frame_from_verified_parquet_bytes(data), trace=trace, writer=""
        )
    runner_holder.set(
        RunnerClient(
            base_url=APIS,
            timeout_s=5.0,
            read_timeout_s=5.0,
            caller_principal=None,
            auth=_no_token,
            live_refresh_principal="live-refresh" if v2_graph_enabled else None,
            api_readers=Readers(native=v2_graph_enabled),
            transport=StubTransport(_runner, apis=APIS),
        )
    )
    derived_apis_holder.set(
        DerivedApis(
            client=LiveApisClient(
                base_url=APIS,
                transport=recorded.transport,
                max_attempts=1,
                live_refresh_principal=live_refresh_principal,
            ),
            max_rows=10_000,
            timeout_s=30.0,
            storage=recorded.storage,
        )
    )
    try:
        yield recorded
    finally:
        derived_apis_holder.set(None)
        runner_holder.set(None)
        set_store(None)
