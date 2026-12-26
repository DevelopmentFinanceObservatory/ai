"""Versioned frame fixtures for analysis tests that exercise the v2 client."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from functools import partial

import httpx2
from analysis_mcp.derive.sources import DerivedApis, derived_apis_holder
from analysis_mcp.runner.derived import TYPED_NODES_PATH, RunnerClient, runner_holder
from common.apis.client import LiveApisClient
from common.materialisation.frame_codec import frame_from_verified_parquet_bytes
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from testkit.derives import APIS, RecordedDerives, recording
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

_AID, _TOTALS = recording("sources").read.items()
AID = FrameRef(spec_id=_AID[0], content_version=_AID[1])
TOTALS = FrameRef(spec_id=_TOTALS[0], content_version=_TOTALS[1])


def _get(request: httpx2.Request, *, aid_alias: str | None) -> httpx2.Response:
    if aid_alias and request.url.path == f"/v2/datasets/{aid_alias}":
        return httpx2.Response(
            308, headers={"Location": f"/v2/datasets/{AID.spec_id}", "Cache-Control": "no-store"}
        )
    if request.url.path == TYPED_NODES_PATH:
        return httpx2.Response(200, json={"mode": "batch", "items": []})
    for exchange in recording("sources").exchanges:
        if request.url.path == exchange["path"] and request.url.path.count("/") == 3:
            reply = exchange["reply"]
            return httpx2.Response(reply["status"], headers=reply["headers"], json=reply["body"])
    return problem_response("dataset_unknown")


async def _no_token() -> Mapping[str, str]:
    return {}


@asynccontextmanager
async def recorded_analysis(
    *, caller_principal: str | None = None, aid_alias: str | None = None
) -> AsyncIterator[RecordedDerives]:
    """Install the recorded canonical versions and their dfo-apis replies."""
    store = InMemoryMaterialisationStore()
    recorded = RecordedDerives()
    for ref, name in ((AID, "sources"), (TOTALS, "call_aggregate")):
        [data] = recording(name).files.values()
        await store.put(
            ref,
            frame=frame_from_verified_parquet_bytes(data),
            trace=MaterialisationTrace(
                upstream_trace={},
                spec_id=ref.spec_id,
                content_version=ref.content_version,
                dataset_content_version=ref.content_version,
                v2_version=True,
            ),
            writer="tests",
        )
    set_store(store)
    runner_holder.set(
        RunnerClient(
            base_url=APIS,
            timeout_s=5,
            read_timeout_s=5,
            caller_principal=None,
            auth=_no_token,
            live_refresh_principal="test-live",
            v2_graph_enabled=True,
            transport=StubTransport(partial(_get, aid_alias=aid_alias), apis=APIS),
        )
    )
    derived_apis_holder.set(
        DerivedApis(
            client=LiveApisClient(
                base_url=APIS,
                caller_principal=caller_principal,
                transport=recorded.transport,
                max_attempts=1,
            ),
            max_rows=10_000,
            timeout_s=30,
            storage=recorded.storage,
        )
    )
    try:
        yield recorded
    finally:
        await derived_apis_holder.aclose()
        await runner_holder.aclose()
        set_store(None)
