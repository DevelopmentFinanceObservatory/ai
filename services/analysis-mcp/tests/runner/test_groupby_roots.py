"""A frame fetched with a `breakdown` or a `stat_vars` sum is a verb input: its root
names the dataset version apis summed and the `groupby` it was summed with
(`analysis_mcp.runner.legacy.tree.root_node`), through each verb's shape.

The frames are the summed versions `get_data` holds, each under a mint record naming
the dataset version and the groupby, and the runner's answers are replayed from
`fixtures/runner_replies.json`, recorded by dfo-apis' own runner.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from analysis_mcp.runner import verbs
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from dfo_frame_grammar import Frame
from fastmcp.tools import ToolResult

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


def _grants(stat_var: str, *, members: tuple[str, ...] = ()) -> Frame:
    """A summed frame of grants over 2021 and 2022: one row per period, or one per period
    and member of the breakdown axis."""
    return Frame.build(
        role_keys=[_AXIS] if members else [],
        rows=[
            {
                "stat_var": stat_var,
                "time_period": year,
                "value": float(10 * (index + 1) + int(year) - 2020),
                "unit": "dcid:USDollar",
                **({_AXIS: member} if members else {}),
            }
            for index, member in enumerate(members or (None,))
            for year in ("2021", "2022")
        ],
    )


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


@pytest.fixture
async def roots(store: InMemoryMaterialisationStore) -> Roots:
    members = ("dcid:KEN", "dcid:NGA")
    return {
        "breakdown": await _fetch(store, _grants("dcid:Grants", members=members), _BREAKDOWN),
        "loans": await _fetch(store, _grants("dcid:Loans", members=members), _BREAKDOWN),
        "total": await _fetch(store, _grants("dcid:GrantsAndLoans"), _SUM),
    }


# Each verb shape, with the groupby each input of its tree carries.
_CASES: dict[str, tuple[Call, dict[str, dict[str, Any]]]] = {
    "aggregate": (
        lambda r: verbs.aggregate(frame_ref=r["breakdown"], aggregation="sum"),
        {"data": _BREAKDOWN},
    ),
    "rank": (
        lambda r: verbs.rank(frame_ref=r["breakdown"], rank_by=(_AXIS,), aggregation="sum"),
        {"data": _BREAKDOWN},
    ),
    "growth": (
        lambda r: verbs.growth(frame_ref=r["total"], window_start="2021", window_end="2022"),
        {"data": _SUM},
    ),
    "filter": (
        lambda r: verbs.filter_verb(
            frame_ref=r["breakdown"],
            predicates=(
                {"kind": "ordered_threshold", "column": "value", "op": "gte", "value": 20},
            ),
        ),
        {"data": _BREAKDOWN},
    ),
    "compare": (
        lambda r: verbs.compare(
            frame_ref=r["breakdown"], right_frame_ref=r["total"], left_entity={_AXIS: "dcid:KEN"}
        ),
        {"data": _SUM, "other": _BREAKDOWN},
    ),
    "sum_of": (
        lambda r: verbs.sum_of(
            frame_ref=r["breakdown"], right_frame_ref=r["total"], left_entity={_AXIS: "dcid:KEN"}
        ),
        {"data": _BREAKDOWN, "other": _SUM},
    ),
    "share_of": (
        lambda r: verbs.share_of(
            frame_ref=r["breakdown"],
            denominator_frame_ref=r["total"],
            numerator_entity={_AXIS: "dcid:KEN"},
        ),
        {"data": _BREAKDOWN, "other": _SUM},
    ),
    "quotient_of": (
        lambda r: verbs.quotient_of(
            frame_ref=r["breakdown"],
            denominator_frame_ref=r["total"],
            numerator_entity={_AXIS: "dcid:KEN"},
        ),
        {"data": _BREAKDOWN, "other": _SUM},
    ),
    "join": (
        lambda r: verbs.join(
            frame_ref=r["breakdown"], right_frame_ref=r["loans"], join_keys=(_AXIS,)
        ),
        {"data": _BREAKDOWN, "other": _BREAKDOWN},
    ),
}


@pytest.mark.parametrize("verb", _CASES)
async def test_a_breakdown_and_a_sum_are_roots_of_each_verb_shape(
    roots: Roots, runner: ReplayedRunner, verb: str
) -> None:
    call, groupbys = _CASES[verb]

    result = await call(roots)

    assert result.is_error is False, result.content
    inputs = runner.requests[-1]["tree"]["inputs"]
    assert {name: node["rendering"]["groupby"] for name, node in inputs.items()} == groupbys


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


async def test_a_partitioned_rank_keeps_its_limit_within_each_partition(
    store: InMemoryMaterialisationStore, runner: ReplayedRunner
) -> None:
    frame = await _fetch(store, _aid_by_purpose(), _BY_PURPOSE)

    result = await verbs.rank(
        frame_ref=frame,
        rank_by=(_PURPOSE,),
        partition_by=("recipient",),
        aggregation="sum",
        limit=1,
        allow_sparse_breakdowns=True,
    )

    assert result.is_error is False, result.content
    arguments = runner.requests[-1]["tree"]["arguments"]
    assert arguments["partition_by"] == ["recipient"]
    assert arguments["allow_sparse_breakdowns"] is True
    # One purpose kept for each of the three recipients.
    assert result.structured_content is not None
    assert result.structured_content["rows"] == len(_RECEIVED)
    assert "within each recipient" in result.content[0].text
