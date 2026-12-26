"""`harness.cards.frames.ranking`: the ranking a frame's plan orders its members by."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.frame_ref import FrameRef
from common.materialisation.trace import MaterialisationTrace
from harness.cards.frames import ranking
from harness.cards.frames.ranking import PlanRanking, plan_ranking
from testkit.stub_transport import StubTransport
from testkit.v2_contract import as_input, dataset, version_facts

_APIS = "http://apis.test"

_BASE, _PLACES, _CHANGES, _RANKED, _FRAME = ("spec_" + digit * 32 for digit in "abcde")
_AMOUNTS = {"identity_version": 2, "shape": {"measure": "aid"}}
_LOWEST = {
    "as": "s1",
    "op": "rank",
    "input": "in0",
    "by": "value",
    "order": "asc",
    "limit": 10,
}


def _version(dataset: str) -> str:
    return "cv_" + dataset[-1] * 32


def _input(dataset: str) -> dict[str, str]:
    return {"dataset": dataset, "version": _version(dataset)}


def _serve(
    monkeypatch: pytest.MonkeyPatch, definitions: dict[str, dict[str, Any]], *, trace: Any = None
) -> list[str]:
    """Serve one dataset for each of `definitions` from dfo-apis, over base datasets, and
    `trace` from the store. `_PLACES` tells its lines apart by place, and any other dataset
    by provider. The paths dfo-apis is asked for are listed as they are read."""
    asked: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        dataset_id, _, version = request.url.path.removeprefix("/v2/datasets/").partition(
            "/versions/"
        )
        definition = definitions.get(dataset_id)
        if version:
            assert definition is not None
            built = {name: source["version"] for name, source in definition["inputs"].items()}
            return httpx2.Response(200, json=version_facts(dataset_id, version, inputs=built))
        key = "place" if dataset_id == _PLACES else "provider"
        if definition is None:
            return httpx2.Response(
                200, json=dataset(dataset_id, definition=_AMOUNTS, as_input=as_input(key))
            )
        nested = any(one["dataset"] in definitions for one in definition["inputs"].values())
        stated = as_input(key, depth=2 if nested else 1)
        return httpx2.Response(
            200, json=dataset(dataset_id, kind="derived", definition=definition, as_input=stated)
        )

    async def get_trace(_: FrameRef) -> Any:
        return trace

    client = LiveApisClient(base_url=_APIS, transport=StubTransport(reply, apis=_APIS))
    monkeypatch.setattr(ranking, "record_lookup_client", lambda: client)
    monkeypatch.setattr(ranking, "get_store", lambda: SimpleNamespace(get_trace=get_trace))
    return asked


def _of(dataset: str) -> FrameRef:
    return FrameRef(spec_id=dataset, content_version=_version(dataset))


def _definition(*steps: dict[str, Any], **inputs: str) -> dict[str, Any]:
    sources = inputs or {"in0": _BASE, "in1": _PLACES}
    return {
        "identity_version": 2,
        "inputs": {name: _input(of) for name, of in sources.items()},
        "steps": list(steps),
    }


_HIGHEST = {**_LOWEST, "as": "s2", "order": "desc"}
_JOIN = {"as": "s3", "op": "join", "input": "s1", "of": "in0", "by": ["provider"]}


@pytest.mark.parametrize(
    ("steps", "column"),
    [
        pytest.param([_LOWEST], "provider", id="itself"),
        pytest.param(
            [
                _LOWEST,
                {
                    "as": "s2",
                    "op": "filter",
                    "input": "s1",
                    "where": {"column": "provider", "in": ["country/FRA", "country/DEU"]},
                },
            ],
            "provider",
            id="filtered",
        ),
        pytest.param([_LOWEST, _JOIN], "provider", id="joined"),
        pytest.param(
            [_LOWEST, {**_JOIN, "input": "in1", "of": "s1", "by": {"place": "provider"}}],
            "place",
            id="joined-under-the-input-name",
        ),
        pytest.param([_LOWEST, {**_JOIN, "of": "s1"}], "provider", id="one-read-twice"),
        pytest.param([_LOWEST, _HIGHEST, {**_JOIN, "of": "s2"}], None, id="two"),
        pytest.param(
            [
                _LOWEST,
                {"as": "s2", "op": "aggregate", "input": "s1", "by": "period", "operation": "sum"},
            ],
            None,
            id="dropped",
        ),
        pytest.param(
            [
                _LOWEST,
                {
                    "as": "s2",
                    "op": "share",
                    "input": "in0",
                    "of": "s1",
                    "by": ["provider"],
                    "match": "pooled",
                },
            ],
            None,
            id="pooled-total",
        ),
        pytest.param([{**_LOWEST, "partition_by": ["sector"]}], None, id="partitioned"),
        pytest.param([{**_LOWEST, "per_period": True}], None, id="per-period"),
        pytest.param([{"as": "s1", "op": "growth", "input": "in0"}], None, id="none"),
    ],
)
async def test_a_frame_follows_the_one_ranking_whose_members_it_still_names(
    monkeypatch: pytest.MonkeyPatch,
    steps: list[dict[str, Any]],
    column: str | None,
) -> None:
    """The rank step runs inside the frame's own dataset, so no version holds the values it
    ranked where a later step changed them, and the ranking gives its direction alone."""
    _serve(monkeypatch, {_FRAME: _definition(*steps)})

    found = await plan_ranking(_of(_FRAME))

    expected = column and PlanRanking(
        column=column, direction="ascending", ranked_column="provider"
    )
    assert found == expected


async def test_a_ranking_of_changed_values_names_the_version_that_holds_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame joined twice onto a ranked dataset leads to the version whose values were
    ranked."""
    joined = _definition({**_JOIN, "input": "in0", "of": "in1"}, in0=_RANKED, in1=_BASE)
    _serve(
        monkeypatch,
        {
            _RANKED: _definition(_LOWEST),
            _CHANGES: joined,
            _FRAME: _definition({**_JOIN, "input": "in0", "of": "in1"}, in0=_CHANGES, in1=_BASE),
        },
    )

    found = await plan_ranking(_of(_FRAME))

    assert found == PlanRanking(
        column="provider",
        direction="ascending",
        ranked_column="provider",
        ranked_frame=_of(_RANKED),
    )


async def test_a_frame_the_store_holds_with_no_derivation_costs_no_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = MaterialisationTrace(
        upstream_trace={}, spec_id=_BASE, content_version=_version(_BASE), v2_version=True
    )
    asked = _serve(monkeypatch, {_BASE: _definition(_LOWEST)}, trace=trace)

    assert await plan_ranking(_of(_BASE)) is None
    assert asked == []
