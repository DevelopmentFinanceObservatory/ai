"""Run inside the pinned API checkout before recording, and in CI."""

from __future__ import annotations

import json

import pytest
from answer import _BOUNDS, Frame, SpecRoot, Stores, _rendered_key, _RenderedRoots
from tests.apis.datasets._analysis_doubles import aid_frame


def main() -> None:
    assert not _BOUNDS.sum_selected_codes
    spec = "spec_" + "1" * 32
    version = "cv_" + "2" * 32
    column = "observationAbout_type"
    plain = aid_frame()
    typed = Frame.build(
        role_keys=["observationAbout", column],
        rows=[
            {
                "stat_var": "dcid:Count_Person",
                "observationAbout": "country/KEN",
                column: "Country",
                "time_period": "2022",
                "value": 20.0,
                "unit": "Person",
            }
        ],
    )

    def root(**rendering: object) -> SpecRoot:
        return SpecRoot.model_validate({"spec_id": spec, "rendering": rendering})

    def key(frame: Frame, **rendering: object) -> tuple[str, str, str]:
        return _rendered_key(f"{spec} {version} {json.dumps(rendering)}", frame)

    source = _RenderedRoots(rendered={key(plain, columns=[]): plain}, stores=Stores())
    groupby = {"by": ["time_period"], "op": "sum"}
    for requested in (
        root(columns=[column]),
        root(columns=[], groupby=groupby),
        root(columns=[], without_party_totals=True),
    ):
        with pytest.raises(ValueError, match="Missing recorded rendering"):
            source.resolve(requested, latest=False, trace_id=None)
    with pytest.raises(ValueError, match="selected-code sum"):
        source.resolve(
            root(columns=[]), latest=False, trace_id=None, codes={"sector": ["education"]}
        )

    with pytest.raises(ValueError, match=r"Missing recorded columns.*financingRecipient_type"):
        key(plain)
    with pytest.raises(ValueError, match="origin_party_kind"):
        key(plain, columns=["party_kind"])
    with pytest.raises(ValueError, match=column):
        key(plain, columns=[column])
    assert key(typed, columns=[column, column]) == key(typed, columns=[column])
    assert key(typed) == key(typed, columns=[column])
    source = _RenderedRoots(rendered={key(typed): typed}, stores=Stores())
    bare = source.resolve(SpecRoot.model_validate({"spec_id": spec}), latest=False, trace_id=None)
    assert source.read(source.locate(bare)) is typed

    cut = aid_frame(scale=2.0)
    summed = aid_frame(scale=3.0)
    source = _RenderedRoots(
        rendered={
            key(plain, columns=[]): plain,
            key(cut, columns=[], without_party_totals=True): cut,
            key(summed, columns=[], groupby=groupby): summed,
        },
        stores=Stores(),
    )
    for requested, expected in (
        (root(columns=[]), plain),
        (root(columns=[], without_party_totals=True), cut),
        (root(columns=[], groupby=groupby), summed),
    ):
        resolved = source.resolve(requested, latest=False, trace_id=None)
        assert source.read(source.locate(resolved)) is expected


if __name__ == "__main__":
    main()
