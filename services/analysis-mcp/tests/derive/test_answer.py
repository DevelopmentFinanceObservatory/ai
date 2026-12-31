"""The digest of a derived version."""

from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_mcp.derive.answer import answer_of
from analysis_mcp.derive.compile import Derive, SourceFrame, VerbStep, compile_derive
from analysis_mcp.derive.lines import RowFacts
from analysis_mcp.derive.refusals import CallWords
from analysis_mcp.derive.sources import Source
from analysis_mcp.digest.shared import DigestLists, listing
from analysis_mcp.opspec.models import FilterOpSpec
from common.apis.client import LiveApisClient
from common.apis.derive import DerivedRows, DerivedVersion, share_amounts
from common.materialisation.frame_ref import FrameRef
from common.service.call_limit import CallDeadline
from dfo_analysis_engine.definition.lines import Lines
from dfo_frame_grammar import Frame
from testkit.derives import APIS
from testkit.stub_transport import StubTransport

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


def _filtering(*, lines: Lines, columns: Mapping[str, str], unit: str | None = None) -> CallWords:
    """The words of a call that keeps the figures above 1 of a frame with `lines`."""
    ref = FrameRef(**_FRAME)
    op_spec = FilterOpSpec(
        frame_ref=_FRAME,
        predicates=[{"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 1}],
    )
    source = Source(
        frame=SourceFrame(
            dataset_id=ref.spec_id,
            version_id=ref.content_version,
            lines=lines,
            rows=RowFacts(unit=unit),
        ),
        columns=columns,
    )
    result = FrameRef(spec_id="spec_" + "0" * 32, content_version="cv_" + "0" * 32)
    derive = compile_derive(
        [VerbStep(ref=result, op_spec=op_spec)],
        frames={(ref.spec_id, ref.content_version): source.frame},
        result=result,
    )
    assert isinstance(derive, Derive)
    return CallWords(op_spec=op_spec, derive=derive, sources={"frame_ref": source})


@pytest.mark.parametrize("listed", [True, False], ids=["rows", "series"])
def test_a_digest_opens_with_the_versions_sentence_and_title_and_prints_each_unit(
    listed: bool,
) -> None:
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
    words = _filtering(
        lines=Lines(keys=frozenset({"recipient"})), columns={"recipient": _RECIPIENT}
    )

    def series(code: str, unit: str) -> Mapping[str, Any]:
        first, last = ({"period": years[index], "value": 200.0} for index in (0, -1))
        point = {"first": first, "latest": last, "lowest": first, "highest": last}
        return {"label": code, "unit": unit, **point}

    answer = answer_of(
        _version(
            title="Recipients above 1",
            sentence=_SENTENCE,
            series=[series(*pair) for pair in units.items()],
            series_total=2,
        ),
        DerivedRows(
            frame=frame,
            columns=tuple(frame.columns),
            keys=(_RECIPIENT,),
            units=tuple(units.values()),
        ),
        words=words,
    )

    lines_of = {
        code: line for line in answer.digest().splitlines() for code in units if code in line
    }
    assert answer.digest().startswith(f"{_SENTENCE}\n\nTitle: Recipients above 1\n\n")
    assert "SomeLocalUnit" in lines_of["country/GHA"]
    assert "SomeLocalUnit" not in lines_of["country/KEN"]


@pytest.mark.parametrize("years", [1, 66], ids=["one-year", "past-the-preview"])
async def test_a_digest_of_counts_states_a_share_with_the_amounts_it_was_divided_from(
    years: int,
) -> None:
    periods = [str(year) for year in range(2026 - years, 2026)]
    parts = [438.4e6 + 1e6 * (int(period) - 2025) for period in periods]
    whole = 135.9e9
    shares = [100 * part / whole for part in parts]
    frame = Frame.build(
        role_keys=[],
        rows=[
            {"stat_var": "dcid:S", "time_period": period, "value": value, "unit": "Percent"}
            for period, value in zip(periods, shares, strict=True)
        ],
    )
    points = [
        {"period": period, "value": value} for period, value in zip(periods, shares, strict=True)
    ]
    ends = {"first": points[0], "latest": points[-1], "lowest": points[0], "highest": points[-1]}
    preview = [
        {**point, "part_value": part, "whole_value": whole}
        for point, part in zip(points, parts, strict=True)
    ]
    version = _version(
        sentence=_SENTENCE,
        coverage={"rows": years, "series": 1},
        series=[{"label": "Kenya", "unit": "Percent", **ends}],
        series_total=1,
        amounts_unit={"currency": "USD", "prices": "constant", "base_year": 2020},
        preview=preview[:50],
    )
    rows = DerivedRows(frame=frame, columns=tuple(frame.columns), keys=(), units=("Percent",))
    file = io.BytesIO()
    pq.write_table(pa.table({"part_value": parts, "whole_value": [whole] * years}), file)
    asked: list[str] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.params["format"])
        return httpx2.Response(302, headers={"Location": "https://files.example/rows"})

    async with LiveApisClient(
        base_url=APIS, transport=StubTransport(answer, apis=APIS), max_attempts=1
    ) as client:
        amounts = await share_amounts(
            client,
            version,
            rows,
            past_preview=True,
            timeout_s=5.0,
            deadline=CallDeadline.after(5.0),
            storage=httpx2.MockTransport(lambda _: httpx2.Response(200, content=file.getvalue())),
        )
    words = _filtering(lines=Lines(keys=frozenset()), columns={}, unit="Percent")
    with listing(DigestLists(lines="counts")):
        text = answer_of(version, rows, words=words, amounts=amounts).digest()

    [line] = [line for line in text.splitlines() if line.startswith("  - ")]
    assert "0.323%" in line or "latest 0.3226%" in line
    assert "US$438.4 million of US$135.9 billion" in line
    assert ("US$373.4 million of US$135.9 billion (1960)" in line) == (years > 1)
    assert "constant 2020 prices" in text
    assert asked == (["parquet"] if years > 1 else [])
