"""The figure that covers both sides of a sum, said before the warning that they overlap."""

from __future__ import annotations

from typing import Any

import pytest
from analysis_mcp.derive import run as derive_run
from analysis_mcp.derive.answer import DerivedAnswer
from analysis_mcp.derive.compile import SourceFrame
from analysis_mcp.derive.lines import Lines
from analysis_mcp.derive.sources import DerivedApis, Source
from analysis_mcp.opspec.models import SumOfOpSpec
from common.apis.client import LiveApisClient
from common.apis.derive import DerivedRows, DerivedVersion, DerivedWarning
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.service.call_limit import CallDeadline
from dfo_frame_grammar import Frame

_PROVIDER, _RECIPIENT = "financingProvider", "financingRecipient"
_ASIA = {"id": "DACAsia", "label": "Asia"}
_INDIA = {"id": "country/IND", "label": "India"}
_OVERLAP = "The two overlap: Asia includes India, so the same amounts are counted twice."
_WARNING = {"period": "2022", "shared": _INDIA, "members": [_ASIA, _INDIA]}
_NET, _GRANTS = "dcid:NetODA", "dcid:Grants"


def _frame(stat_var: str, recipient: str | None, values: dict[str, float]) -> Frame:
    party = {} if recipient is None else {_RECIPIENT: recipient}
    return Frame.build(
        role_keys=[_PROVIDER, *party],
        rows=[
            {
                "stat_var": stat_var,
                _PROVIDER: "country/USA",
                **party,
                "time_period": year,
                "value": value,
                "unit": "USDollar",
            }
            for year, value in values.items()
        ],
    )


async def _warned(
    monkeypatch: pytest.MonkeyPatch,
    *,
    params: dict[str, Any],
    inputs: tuple[str, ...] = (),
    india: str = _NET,
    summed: float = 50.07e9,
    held: bool = True,
) -> str:
    """The warning of Asia and India added up for 2021 and 2022, which the digest prints."""
    store = InMemoryMaterialisationStore()
    set_store(store)
    apis = DerivedApis(
        client=LiveApisClient(base_url="https://apis.test"), max_rows=100, timeout_s=5.0
    )
    lines = Lines(
        keys=frozenset({"provider", "recipient"}), single=frozenset({"provider", "recipient"})
    )
    refs = []
    for digit, frame in (
        ("a", _frame(_NET, "DACAsia", {"2021": 40e9, "2022": 47.07e9})),
        ("b", _frame(india, "country/IND", {"2021": 2e9, "2022": 3e9})),
    ):
        ref = FrameRef(spec_id="spec_" + digit * 32, content_version="cv_" + digit * 32)
        refs.append(ref)
        trace = MaterialisationTrace(
            upstream_trace={},
            options={},
            dataset_content_version=ref.content_version,
            v2_version=True,
            **ref.model_dump(),
        )
        if held:
            await store.put(ref, frame=frame, trace=trace, writer="test")
        apis.keep(
            Source(
                frame=SourceFrame(
                    dataset_id=ref.spec_id, version_id=ref.content_version, lines=lines
                ),
                columns={"provider": _PROVIDER, "recipient": _RECIPIENT},
            )
        )
    result = _frame("dcid:Sum", None, {"2021": 42e9, "2022": summed})

    async def build(*_: Any, **__: Any) -> DerivedVersion:
        return DerivedVersion(
            dataset_id="spec_" + "c" * 32,
            version_id="cv_" + "c" * 32,
            inputs=(),
            warnings=(
                DerivedWarning(
                    code="places_or_donors_overlap",
                    severity="warn",
                    detail=_OVERLAP,
                    params=params,
                    inputs=inputs,
                ),
            ),
            members_left_out=(),
            resolved_periods=None,
            facts={"rows_sha256": "c" * 64},
        )

    def rows(*_: Any, **__: Any) -> Any:
        return _Rows(result)

    monkeypatch.setattr(derive_run, "_built", build)
    monkeypatch.setattr(derive_run, "derived_rows", rows)
    asia, one = refs

    answer = await derive_run.run_derived(
        SumOfOpSpec(frame_ref=asia, right_frame_ref=one),
        versions={(ref.spec_id, ref.content_version): ref for ref in refs},
        place_level=None,
        apis=apis,
        deadline=CallDeadline.after(5.0),
    )

    assert isinstance(answer, DerivedAnswer), answer
    [warning] = answer.result.warnings
    assert warning.message in answer.digest()
    return warning.message


class _Rows:
    def __init__(self, frame: Frame) -> None:
        self._rows = DerivedRows(
            frame=frame, columns=tuple(frame.columns), keys=(_PROVIDER,), units=("USDollar",)
        )

    async def __aenter__(self) -> DerivedRows:
        return self._rows

    async def __aexit__(self, *_: object) -> None:
        return None


async def test_an_overlap_leads_with_the_figure_of_the_side_that_holds_the_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = await _warned(monkeypatch, params=_WARNING)

    lead, _, rest = message.partition(" covers both. ")
    assert lead.startswith("Asia's own figure for 2022, ")
    assert "47.1 billion" in lead
    assert rest == _OVERLAP


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"india": _GRANTS}, id="two-series"),
        pytest.param({"summed": 60e9}, id="figures-that-do-not-give-the-sum"),
        pytest.param({"held": False}, id="frames-not-held"),
        pytest.param({"inputs": ("in0",)}, id="passed-on-by-an-input"),
        pytest.param({"params": {}}, id="could-not-be-checked"),
        pytest.param(
            {"params": _WARNING | {"in_some_years_of": "DACAsia"}}, id="in-some-years-alone"
        ),
        pytest.param(
            {"params": _WARNING | {"shared": {"id": "country/NPL", "label": "Nepal"}}},
            id="neither-holds-the-other",
        ),
    ],
)
async def test_an_overlap_no_one_figure_covers_is_said_alone(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any]
) -> None:
    assert await _warned(monkeypatch, **{"params": _WARNING, **changes}) == _OVERLAP
