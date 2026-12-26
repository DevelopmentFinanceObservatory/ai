"""The rank positions a change of position goes between."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import pytest
from analysis_mcp.derive import run as derive_run
from analysis_mcp.derive import sources as derive_sources
from analysis_mcp.derive.answer import DerivedAnswer
from analysis_mcp.derive.compile import SourceFrame
from analysis_mcp.derive.sources import DerivedApis, Source
from analysis_mcp.opspec.models import GrowthOpSpec
from common.apis.client import LiveApisClient
from common.apis.derive import DerivedRows, DerivedVersion, InputVersion
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.service.call_limit import CallDeadline
from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.definition.values import Values
from dfo_frame_grammar import Frame

_RANKING = "spec_" + "a" * 32
_READ, _BUILT = "cv_" + "1" * 32, "cv_" + "2" * 32
_KENYA = "country/KEN"


def _frame(values: Mapping[str, float]) -> Frame:
    return Frame.build(
        role_keys=["financingRecipient"],
        rows=[
            {
                "stat_var": "dcid:S",
                "financingRecipient": _KENYA,
                "time_period": period,
                "value": value,
            }
            for period, value in values.items()
        ],
    )


@pytest.mark.parametrize(
    ("built", "held", "places"),
    [
        (_READ, (_READ, _BUILT), "3 places better, from 5th to 2nd"),
        (_BUILT, (_READ, _BUILT), "3 places better, from 6th to 3rd"),
        (_BUILT, (_READ,), "3 places better"),
    ],
    ids=["as-read", "moved", "moved-and-not-held"],
)
async def test_positions_are_those_of_the_ranking_the_change_was_computed_from(
    monkeypatch: pytest.MonkeyPatch, built: str, held: tuple[str, ...], places: str
) -> None:
    """Both versions of the ranking give the same change, so the change alone does not tell
    which one it was computed from."""
    rankings = {_READ: {"2020": 5.0, "2023": 2.0}, _BUILT: {"2020": 6.0, "2023": 3.0}}
    store = InMemoryMaterialisationStore()
    set_store(store)
    for version in held:
        pair = {"spec_id": _RANKING, "content_version": version}
        trace = MaterialisationTrace(
            upstream_trace={}, options={}, dataset_content_version=version, v2_version=True, **pair
        )
        await store.put(
            FrameRef(**pair), frame=_frame(rankings[version]), trace=trace, writer="test"
        )
    apis = DerivedApis(
        client=LiveApisClient(base_url="https://apis.test"), max_rows=100, timeout_s=5.0
    )
    lines = Lines(keys=frozenset({"recipient"}), values=Values.POSITIONS)
    apis.keep(
        Source(
            frame=SourceFrame(dataset_id=_RANKING, version_id=_READ, lines=lines),
            columns={"recipient": "financingRecipient"},
        )
    )
    change = _frame({"2020/2023": -3.0})

    async def build(*_: Any, **__: Any) -> DerivedVersion:
        return DerivedVersion(
            dataset_id="spec_" + "b" * 32,
            version_id="cv_" + "b" * 32,
            inputs=(InputVersion(name="in0", dataset_id=_RANKING, built=built, read=_READ),),
            warnings=(),
            members_left_out=(),
            resolved_periods=None,
            facts={"rows_sha256": "c" * 64},
        )

    @asynccontextmanager
    async def rows(*_: Any, **__: Any) -> AsyncIterator[DerivedRows]:
        yield DerivedRows(
            frame=change,
            columns=tuple(change.columns),
            keys=("financingRecipient",),
            units=(None,),
        )

    monkeypatch.setattr(derive_run, "_built", build)
    monkeypatch.setattr(derive_sources, "derived_rows", rows)
    read = FrameRef(spec_id=_RANKING, content_version=_READ)

    answer = await derive_run.run_derived(
        GrowthOpSpec(
            frame_ref=read.model_dump(),
            window_start="2020",
            window_end="2023",
            entity_by=("recipient",),
            change="absolute",
        ),
        versions={(_RANKING, _READ): read},
        place_level=None,
        apis=apis,
        deadline=CallDeadline.after(5.0),
    )

    assert isinstance(answer, DerivedAnswer), answer
    [line] = [line for line in answer.digest().splitlines() if _KENYA in line]
    assert line.endswith(places)
