"""A frame fetched with a `breakdown` or a `stat_vars` sum is a verb input: its root
names the dataset version apis summed and the `groupby` it was summed with
(`analysis_mcp.runner.legacy.tree.root_node`), through each verb's shape.

The frames are the summed versions `get_data` holds, each under a mint record naming
the dataset version and the groupby, and the runner's answers are replayed from
`fixtures/runner_replies.json`, recorded by dfo-apis' own runner.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from analysis_mcp.runner import verbs
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.stores.holder import get_store, set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from dfo_frame_grammar import Frame
from fastmcp.tools import ToolResult

from ..support.recorded_analysis import AID, recorded_analysis
from ..support.runner_replay import ReplayedRunner, frame_digest

_AXIS = "reporter"
_SUM = {"by": ["time_period"], "op": "sum"}
_BREAKDOWN = {"by": [_AXIS, "time_period"], "op": "sum", "levels": {_AXIS: 1}}
_OPTIONS = {"format": "parquet", "bundle": False, "layout": "frame"}

type Roots = dict[str, dict[str, str]]
type Call = Callable[[Roots], Awaitable[ToolResult]]


@pytest.fixture
async def store():
    held = InMemoryMaterialisationStore()
    set_store(held)
    yield held
    set_store(None)


async def _fetch(
    store: InMemoryMaterialisationStore, frame: Frame, groupby: dict[str, Any]
) -> dict[str, str]:
    """`frame` as `get_data` holds a summed fetch: the dataset version apis summed, named
    by the frame's bytes, and the frame held beside it under the pair the caller gets."""
    digest = frame_digest(frame)
    dataset = FrameRef(spec_id=f"spec_{digest}", content_version=f"cv_{digest}")
    held = FrameRef(spec_id=dataset.spec_id, content_version=f"cv_{digest[::-1]}")
    trace = MaterialisationTrace(
        upstream_trace={
            "graph_revision": "rev_test",
            "source_revisions": [{"source": "test", "revision": digest}],
            "facets": [],
            "conversion": None,
        },
        spec_id=held.spec_id,
        content_version=held.content_version,
    )
    for ref in (dataset, held):
        await store.put(ref, frame=frame, trace=trace, writer="test")
    await store.put_mint_record(
        MintRecord(frame=held, dataset=dataset, options={**_OPTIONS, "groupby": groupby})
    )
    return held.model_dump()


# A breakdown summed over a purpose axis keeps `stat_var_crsPurpose`, and each recipient
# receives under one purpose of three, so the recipient, purpose and year grid is a
# third full.
_PURPOSE = "stat_var_crsPurpose"
_BY_PURPOSE = {"by": ["crsPurpose", "time_period"], "op": "sum", "levels": {"crsPurpose": 1}}
_RECEIVED = {"country/KEN": "Education", "country/NGA": "Health", "country/ETH": "Water"}


def _aid_by_purpose() -> Frame:
    return Frame.build(
        role_keys=["recipient", _PURPOSE],
        rows=[
            {
                "stat_var": "dcid:Aid",
                "recipient": recipient,
                _PURPOSE: purpose,
                "time_period": year,
                "value": float(10 * (index + 1) + int(year) - 2020),
                "unit": "dcid:USDollar",
            }
            for index, (recipient, purpose) in enumerate(_RECEIVED.items())
            for year in ("2021", "2022")
        ],
    )


async def test_a_sparse_breakdown_refuses_naming_the_flag_and_answers_with_it(
    store: InMemoryMaterialisationStore, runner: ReplayedRunner
) -> None:
    frame = await _fetch(store, _aid_by_purpose(), _BY_PURPOSE)

    refused = await verbs.aggregate(
        frame_ref=frame, aggregation="sum", group_by=("recipient", _PURPOSE)
    )
    answered = await verbs.aggregate(
        frame_ref=frame,
        aggregation="sum",
        group_by=("recipient", _PURPOSE),
        allow_sparse_breakdowns=True,
    )

    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "coverage_insufficient"
    assert refused.structured_content["fix"]["allow_sparse_breakdowns"] is True
    assert "allow_sparse_breakdowns" not in runner.requests[0]["tree"]["arguments"]
    assert answered.is_error is False, answered.content
    assert runner.requests[1]["tree"]["arguments"]["allow_sparse_breakdowns"] is True


async def test_a_v2_partitioned_rank_keeps_its_limit_within_each_partition() -> None:
    async with recorded_analysis() as apis:
        result = await verbs.rank(
            frame_ref=AID.model_dump(),
            rank_by=("financingProvider",),
            partition_by=("financingRecipient",),
            aggregation="sum",
            limit=3,
            window_start="2022",
            window_end="2022",
        )
        assert result.is_error is False, result.content
        assert result.structured_content is not None
        result_ref = FrameRef(
            spec_id=result.structured_content["spec_id"],
            content_version=result.structured_content["content_version"],
        )
        held = await get_store().get(result_ref)

    [posted] = [
        request
        for request in apis.calls
        if request.method == "POST" and request.url.path == "/v2/datasets"
    ]
    body = json.loads(posted.content)
    rank = body["derive"]["steps"][-1]
    assert (rank["partition_by"], rank["limit"]) == (["recipient"], 3)
    assert result.structured_content["rows"] == 6
    assert held is not None
    assert Counter(held[0].table["financingRecipient"].to_pylist()) == {
        "country/GHA": 3,
        "country/KEN": 3,
    }
