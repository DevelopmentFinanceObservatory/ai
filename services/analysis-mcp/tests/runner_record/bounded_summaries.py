"""Compute the verb summaries `test_bounded_summaries.py` renders, with dfo-apis' engine.

Runs in a dfo-apis checkout, from its root. Each case builds its frames, admits
them, and runs one op-spec through `dfo_analysis_engine.run.checked_calls.call_verb`, the call
dfo-apis' analysis runner makes; the case's summary is that call's summary stated whole
(`full_summary`), the form a dfo-apis from before bounded summaries served. Every case holds
more than `LIST_CAP` entries in each list its verb's digest caps, so a summary
holds what a full body states and the digest shows a head of it. The fixture
records the checkout's revision under `recorded_with`. `test_bounded_summaries.py`
runs each case through the engine analysis-mcp pins as well (`CASES`, `call`), for
the bounded summary it states today.

    uv run python bounded_summaries.py <fixtures/bounded_summaries.json> <revision>
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from dfo_analysis_engine.run.calls import (
    VerbCall,
    admit,
    build_op_spec,
    derive_frame_content_version,
)
from dfo_analysis_engine.run.checked_calls import call_verb
from dfo_analysis_engine.run.summary import facts_json
from dfo_client_contract.analysis_summary import BOUNDED_MEMBER, CAP_STAMPS, FULL_MEMBER
from dfo_frame_grammar import Frame

RECORDED_WITH = "recorded_with"

USD = "USD"
ODA = "dcid:Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
GNI = "dcid:Amount_EconomicActivity_GrossNationalIncome"
PROVIDER = "financingProvider"
RECIPIENT = "destination"

type Row = dict[str, object]


def _reporter(index: int) -> str:
    return f"dcid:R{index:02d}"


def _year(index: int, *, start: int = 1990) -> str:
    return str(start + index)


def _row(*, key: Mapping[str, str], year: str, value: float, stat_var: str = ODA) -> Row:
    return {"stat_var": stat_var, **key, "time_period": year, "value": value, "unit": USD}


def _frame(rows: list[Row], *, role_keys: list[str] | None = None) -> Frame:
    return Frame.build(role_keys=role_keys or ["reporter"], rows=rows)


# A magnitude with ties at the cut: indices 15 to 26 share |value| 50, so the
# twentieth largest entry is one of several equal entries.
def _tied(index: int) -> float:
    if 15 <= index <= 26:
        return 50.0 if index % 2 else -50.0
    return float(100 + index) if index < 15 else float(index - 20)


def _aggregate_by_reporter() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [
        _row(key={"reporter": _reporter(i)}, year=year, value=_tied(i) / 2)
        for i in range(32)
        for year in ("2020", "2021")
    ]
    return {"frame_ref": _frame(rows)}, {"group_by": ["reporter"], "aggregation": "sum"}


def _aggregate_by_year() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [
        _row(key={"reporter": _reporter(r)}, year=_year(i), value=_tied(i) + r)
        for i in range(30)
        for r in range(2)
    ]
    return {"frame_ref": _frame(rows)}, {"group_by": ["time_period"], "aggregation": "mean"}


def _growth() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = []
    for i in range(30):
        start = 100.0
        rows.append(_row(key={"reporter": _reporter(i)}, year="2010", value=start))
        rows.append(_row(key={"reporter": _reporter(i)}, year="2020", value=start + _tied(i)))
    return {"frame_ref": _frame(rows)}, {
        "window_start": "2010",
        "window_end": "2020",
        "entity_by": ["reporter"],
    }


def _series(values: Mapping[str, float], *, stat_var: str = ODA, key: str = "dcid:R00") -> Frame:
    return _frame(
        [
            _row(key={"reporter": key}, year=year, value=value, stat_var=stat_var)
            for year, value in values.items()
        ]
    )


def _compare() -> tuple[dict[str, Frame], dict[str, Any]]:
    left = _series({_year(i): 1000.0 for i in range(30)})
    right = _series({_year(i): 1000.0 + _tied(i) for i in range(30)}, key="dcid:R01")
    return {"frame_ref": left, "right_frame_ref": right}, {}


def _sum_of() -> tuple[dict[str, Frame], dict[str, Any]]:
    # The right side reports 30 of the left side's 56 years, so 26 are left out.
    left = _series({_year(i, start=1960): 10.0 + i for i in range(56)})
    right = _series({_year(i, start=1986): _tied(i) for i in range(30)}, stat_var=GNI)
    return {"frame_ref": left, "right_frame_ref": right}, {}


def _share_of_keyed() -> tuple[dict[str, Frame], dict[str, Any]]:
    numerator: list[Row] = []
    denominator: list[Row] = []
    for i in range(40):
        key = {"reporter": _reporter(i)}
        if i < 22:
            # 22 keys matched in 2018 to 2020; keys 0 to 7 also hold 2021 on the
            # numerator side alone, and keys 8 to 14 hold 2017 on the denominator side.
            for year in ("2018", "2019", "2020"):
                numerator.append(_row(key=key, year=year, value=abs(_tied(i)) + 1))
                denominator.append(_row(key=key, year=year, value=1000.0, stat_var=GNI))
            if i < 8:
                numerator.append(_row(key=key, year="2021", value=5.0))
            if 8 <= i < 15:
                denominator.append(_row(key=key, year="2017", value=900.0, stat_var=GNI))
        elif i < 30:
            # Eight keys whose periods never meet their denominator group's.
            numerator.append(_row(key=key, year="2015", value=1.0))
            numerator.append(_row(key=key, year="2017", value=1.0))
            denominator.append(_row(key=key, year="2021", value=500.0, stat_var=GNI))
        else:
            # Ten keys with no denominator group.
            numerator.append(_row(key=key, year="2019", value=1.0))
    return {"frame_ref": _frame(numerator), "denominator_frame_ref": _frame(denominator)}, {
        "numerator_by": ["reporter"],
        "denominator_by": {"reporter": "reporter"},
    }


def _share_of_unkeyed() -> tuple[dict[str, Frame], dict[str, Any]]:
    # The first and the latest period hold the smallest shares, so neither is among
    # the 20 largest.
    numerator = {_year(i): 1.0 if i in (0, 39) else 10.0 + abs(_tied(i % 30)) for i in range(40)}
    numerator_frame = _series(numerator)
    denominator = _series({_year(i): 1000.0 for i in range(40)}, stat_var=GNI)
    return {"frame_ref": numerator_frame, "denominator_frame_ref": denominator}, {}


def _quotient_of_keyed() -> tuple[dict[str, Frame], dict[str, Any]]:
    numerator: list[Row] = []
    denominator: list[Row] = []
    for i in range(46):
        key = {"reporter": _reporter(i)}
        if i < 24:
            for year in ("2019", "2020"):
                numerator.append(_row(key=key, year=year, value=_tied(i)))
                denominator.append(_row(key=key, year=year, value=4.0, stat_var=GNI))
            # Zero denominators in eight distinct years, one per key.
            if i < 8:
                zero_year = _year(i, start=2001)
                numerator.append(_row(key=key, year=zero_year, value=3.0))
                denominator.append(_row(key=key, year=zero_year, value=0.0, stat_var=GNI))
        elif i < 31:
            # Seven keys whose every matched period has a zero denominator.
            numerator.append(_row(key=key, year="2020", value=2.0))
            denominator.append(_row(key=key, year="2020", value=0.0, stat_var=GNI))
        elif i < 38:
            # Seven keys sharing no period with their denominator group.
            numerator.append(_row(key=key, year="2018", value=2.0))
            denominator.append(_row(key=key, year="2017", value=3.0, stat_var=GNI))
        else:
            # Eight keys with no denominator group.
            numerator.append(_row(key=key, year="2020", value=2.0))
    return {"frame_ref": _frame(numerator), "denominator_frame_ref": _frame(denominator)}, {
        "numerator_by": ["reporter"],
        "denominator_by": {"reporter": "reporter"},
    }


def _quotient_of_unkeyed() -> tuple[dict[str, Frame], dict[str, Any]]:
    numerator = _series({_year(i): _tied(i) for i in range(30)})
    denominator = _series({_year(i): 2.0 for i in range(30)}, stat_var=GNI)
    return {"frame_ref": numerator, "denominator_frame_ref": denominator}, {}


def _rank_rows(count: int, *, years: tuple[str, ...] = ("2021",)) -> list[Row]:
    return [
        _row(key={"reporter": _reporter(i)}, year=year, value=_tied(i) + 200)
        for i in range(count)
        for year in years
    ]


def _rank() -> tuple[dict[str, Frame], dict[str, Any]]:
    return {"frame_ref": _frame(_rank_rows(30))}, {"rank_by": ["reporter"]}


def _rank_limit() -> tuple[dict[str, Frame], dict[str, Any]]:
    return {"frame_ref": _frame(_rank_rows(32, years=("2020", "2021")))}, {
        "rank_by": ["reporter"],
        "aggregation": "sum",
        "limit": 25,
    }


def _rank_per_period() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [
        _row(key={"reporter": _reporter(i)}, year=year, value=_tied((i + offset) % 30) + 200)
        for i in range(26)
        for offset, year in enumerate(("2019", "2020", "2021"))
    ]
    return {"frame_ref": _frame(rows)}, {"rank_by": ["reporter"], "per_period": True}


def _partition_rows(partitions: int, members: int, *, years: tuple[str, ...]) -> list[Row]:
    return [
        _row(
            key={"destination": f"dcid:D{p:02d}", "reporter": _reporter(m)},
            year=year,
            value=float((p * 7 + m * 3) % 11) + 1,
        )
        for p in range(partitions)
        for m in range(members)
        for year in years
    ]


def _rank_partitioned_many() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = _partition_rows(46, 3, years=("2021",))
    return {"frame_ref": _frame(rows, role_keys=["destination", "reporter"])}, {
        "rank_by": ["reporter"],
        "partition_by": ["destination"],
    }


def _rank_partitioned_deep() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = _partition_rows(3, 24, years=("2021",))
    return {"frame_ref": _frame(rows, role_keys=["destination", "reporter"])}, {
        "rank_by": ["reporter"],
        "partition_by": ["destination"],
        "limit": 22,
    }


def _rank_partitioned_per_period() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = _partition_rows(24, 2, years=("2020", "2021"))
    return {"frame_ref": _frame(rows, role_keys=["destination", "reporter"])}, {
        "rank_by": ["reporter"],
        "partition_by": ["destination"],
        "per_period": True,
    }


_KINDS = f"{PROVIDER}_party_kind"
_CLASSES = f"{PROVIDER}_party_class"
_WHOLE = f"{PROVIDER}_party_whole"


def _provider_rows(providers: int, recipients: int) -> list[Row]:
    """ODA from `providers` donors, every third one private, to `recipients` recipients."""
    return [
        {
            "stat_var": ODA,
            PROVIDER: f"dcid:P{p:02d}",
            RECIPIENT: f"country/C{r:02d}",
            _KINDS: "party",
            _CLASSES: "private" if p % 3 == 0 else "official",
            _WHOLE: "false",
            "time_period": "2021",
            "value": float(100 + (p * 5 + r) % 17),
            "unit": USD,
        }
        for p in range(providers)
        for r in range(recipients)
    ]


_PROVIDER_ROLES = [PROVIDER, RECIPIENT, _KINDS, _CLASSES, _WHOLE]


def _rank_private() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = _provider_rows(33, 1)
    return {"frame_ref": _frame(rows, role_keys=_PROVIDER_ROLES)}, {
        "rank_by": [PROVIDER],
        "aggregation": "sum",
    }


def _rank_private_partitioned() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = _provider_rows(46, 2)
    return {"frame_ref": _frame(rows, role_keys=_PROVIDER_ROLES)}, {
        "rank_by": [RECIPIENT],
        "partition_by": [PROVIDER],
        "aggregation": "sum",
    }


def _filter() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [_row(key={"reporter": _reporter(i)}, year="2021", value=_tied(i)) for i in range(32)]
    return {"frame_ref": _frame(rows)}, {
        "predicates": [{"kind": "ordered_threshold", "column": "value", "op": "ne", "value": 0.5}]
    }


def _join() -> tuple[dict[str, Frame], dict[str, Any]]:
    left = _frame(
        [_row(key={"reporter": _reporter(i)}, year="2021", value=_tied(i)) for i in range(34)]
    )
    right = _frame(
        [
            _row(key={"reporter": _reporter(i)}, year="2021", value=float(i % 4), stat_var=GNI)
            for i in range(2, 36)
        ]
    )
    return {"frame_ref": left, "right_frame_ref": right}, {"join_keys": ["reporter"]}


CASES: Mapping[str, tuple[str, Callable[[], tuple[dict[str, Frame], dict[str, Any]]]]] = {
    "aggregate_by_reporter": ("aggregate", _aggregate_by_reporter),
    "aggregate_by_year": ("aggregate", _aggregate_by_year),
    "growth": ("growth", _growth),
    "compare": ("compare", _compare),
    "sum_of": ("sum_of", _sum_of),
    "share_of_keyed": ("share_of", _share_of_keyed),
    "share_of_unkeyed": ("share_of", _share_of_unkeyed),
    "quotient_of_keyed": ("quotient_of", _quotient_of_keyed),
    "quotient_of_unkeyed": ("quotient_of", _quotient_of_unkeyed),
    "rank": ("rank", _rank),
    "rank_limit": ("rank", _rank_limit),
    "rank_per_period": ("rank", _rank_per_period),
    "rank_partitioned_many": ("rank", _rank_partitioned_many),
    "rank_partitioned_deep": ("rank", _rank_partitioned_deep),
    "rank_partitioned_per_period": ("rank", _rank_partitioned_per_period),
    "rank_private": ("rank", _rank_private),
    "rank_private_partitioned": ("rank", _rank_private_partitioned),
    "filter": ("filter", _filter),
    "join": ("join", _join),
}


def _root_ref(index: int, frame: Frame) -> dict[str, str]:
    return {"spec_id": f"spec_{index:032x}", "content_version": derive_frame_content_version(frame)}


def call(verb: str, frames: Mapping[str, Frame], parameters: Mapping[str, Any]) -> VerbCall:
    """The `call_verb` call of `verb` over `frames`, by slot, each frame admitted as a
    root of its own."""
    refs = {slot: _root_ref(index + 1, frame) for index, (slot, frame) in enumerate(frames.items())}
    inputs = {
        slot: admit(frame, content_version=refs[slot]["content_version"])
        for slot, frame in frames.items()
    }
    op_spec = build_op_spec({**parameters, **refs, "verb": verb})
    return call_verb(op_spec, inputs)


def full_summary(verb_call: VerbCall) -> dict[str, Any]:
    """`verb_call`'s summary stated whole: the header of its normal envelope
    (`VerbCall.summary`) with the engine result's full JSON under `result` in place of
    `bounded` and the stamps."""
    header = {
        member: value
        for member, value in verb_call.summary().items()
        if member != BOUNDED_MEMBER and member not in CAP_STAMPS
    }
    return {**header, FULL_MEMBER: facts_json(verb_call.result, top=True)}


def main(fixture_path: str, revision: str) -> None:
    summaries: dict[str, object] = {RECORDED_WITH: {"dfo_apis": revision}}
    for name, (verb, case) in CASES.items():
        frames, parameters = case()
        summaries[name] = full_summary(call(verb, frames, parameters))
    Path(fixture_path).write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
