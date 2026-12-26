"""`harness.cards.frames.ranking`: the ranking a frame's plan orders its members by."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from common.materialisation.frame_ref import FrameRef
from common.materialisation.trace import MaterialisationTrace
from harness.cards.frames import ranking
from harness.cards.frames.ranking import PlanRanking, plan_ranking
from testkit.v2_contract import as_input

_BASE, _PLACES, _CHANGES, _RANKED, _FRAME = ("spec_" + digit * 32 for digit in "abcde")
_LOWEST = {
    "as": "s1",
    "op": "rank",
    "input": "in0",
    "by": "value",
    "order": "asc",
    "limit": None,
}


def _version(dataset: str) -> str:
    return "cv_" + dataset[-1] * 32


def _input(dataset: str) -> dict[str, str]:
    return {"dataset": dataset, "version": _version(dataset)}


class _Apis:
    """dfo-apis, serving one dataset for each of `definitions`. `_PLACES` tells its lines apart
    by place, and any other dataset by provider."""

    def __init__(self, definitions: dict[str, dict[str, Any]]) -> None:
        self._definitions = definitions
        self.reads: list[str] = []

    async def read_dataset(self, *, dataset_id: str) -> dict[str, Any]:
        self.reads.append(dataset_id)
        key = "place" if dataset_id == _PLACES else "provider"
        if (definition := self._definitions.get(dataset_id)) is None:
            return {"definition": {}, "as_input": as_input(key)}
        nested = any(one["dataset"] in self._definitions for one in definition["inputs"].values())
        return {
            "definition": definition,
            "as_input": as_input(key, depth=2 if nested else 1),
        }

    async def read_dataset_version(
        self, *, dataset_id: str, content_version: str
    ) -> dict[str, Any]:
        return {"inputs": {}}


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    definitions: dict[str, dict[str, Any]],
    *,
    trace: Any = None,
) -> _Apis:
    async def get_trace(_: FrameRef) -> Any:
        return trace

    apis = _Apis(definitions)
    monkeypatch.setattr(ranking, "record_lookup_client", lambda: apis)
    monkeypatch.setattr(ranking, "get_store", lambda: SimpleNamespace(get_trace=get_trace))
    return apis


def _of(dataset: str) -> FrameRef:
    return FrameRef(spec_id=dataset, content_version=_version(dataset))


def _definition(*steps: dict[str, Any], **inputs: str) -> dict[str, Any]:
    sources = inputs or {"in0": _BASE, "in1": _PLACES}
    return {"inputs": {name: _input(of) for name, of in sources.items()}, "steps": list(steps)}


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
                {"as": "s2", "op": "aggregate", "input": "s1", "by": "period", "combine": "sum"},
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
        pytest.param([{**_LOWEST, "op": "growth"}], None, id="none"),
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
    apis = _serve(monkeypatch, {_BASE: _definition(_LOWEST)}, trace=trace)

    assert await plan_ranking(_of(_BASE)) is None
    assert apis.reads == []
