"""The digest of a derived version."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from analysis_mcp.derive.answer import answer_of
from analysis_mcp.derive.compile import Derive, SourceFrame, VerbStep, compile_derive
from analysis_mcp.derive.lines import Lines
from analysis_mcp.derive.refusals import CallWords
from analysis_mcp.derive.sources import Source
from analysis_mcp.opspec.models import FilterOpSpec
from common.apis.derive import DerivedRows, DerivedVersion
from common.materialisation.frame_ref import FrameRef
from dfo_frame_grammar import Frame

_FRAME = {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "a" * 32}
_RECIPIENT = "financingRecipient"
_SENTENCE = "Kept the figures above 1."


def _version(**facts: Any) -> DerivedVersion:
    return DerivedVersion(
        dataset_id="spec_" + "b" * 32,
        version_id="cv_" + "b" * 32,
        inputs=(),
        warnings=(),
        members_left_out=(),
        resolved_periods=None,
        facts={"rows_sha256": "c" * 64, **facts},
    )


@pytest.mark.parametrize("listed", [True, False], ids=["rows", "series"])
def test_a_digest_opens_with_the_versions_sentence_and_prints_each_unit(listed: bool) -> None:
    ref = FrameRef(**_FRAME)
    op_spec = FilterOpSpec(
        frame_ref=_FRAME,
        predicates=[{"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 1}],
    )
    years = ["2020"] if listed else [str(year) for year in range(1960, 2020)]
    units = {"country/KEN": "CurrencyKES", "country/GHA": "SomeLocalUnit"}
    frame = Frame.build(
        role_keys=[_RECIPIENT],
        rows=[
            {
                "stat_var": "dcid:S",
                _RECIPIENT: code,
                "time_period": year,
                "value": 200.0,
                "unit": unit,
            }
            for code, unit in units.items()
            for year in years
        ],
    )
    lines = Lines(keys=frozenset({"recipient"}))
    source = Source(
        frame=SourceFrame(dataset_id=ref.spec_id, version_id=ref.content_version, lines=lines),
        columns={"recipient": _RECIPIENT},
    )
    result = FrameRef(spec_id="spec_" + "0" * 32, content_version="cv_" + "0" * 32)
    derive = compile_derive(
        [VerbStep(ref=result, op_spec=op_spec)],
        frames={(ref.spec_id, ref.content_version): source.frame},
        result=result,
    )
    assert isinstance(derive, Derive)

    def series(code: str, unit: str) -> Mapping[str, Any]:
        first, last = ({"period": years[index], "value": 200.0} for index in (0, -1))
        point = {"first": first, "latest": last, "lowest": first, "highest": last}
        return {"label": code, "unit": unit, **point}

    answer = answer_of(
        _version(
            sentence=_SENTENCE, series=[series(*pair) for pair in units.items()], series_total=2
        ),
        DerivedRows(
            frame=frame,
            columns=tuple(frame.columns),
            keys=(_RECIPIENT,),
            units=tuple(units.values()),
        ),
        words=CallWords(op_spec=op_spec, derive=derive, sources={"frame_ref": source}),
    )

    lines_of = {
        code: line for line in answer.digest().splitlines() for code in units if code in line
    }
    assert answer.digest().startswith(_SENTENCE)
    assert "SomeLocalUnit" in lines_of["country/GHA"]
    assert "SomeLocalUnit" not in lines_of["country/KEN"]
