"""Which steps take the parties of a read, where a filter to its latest years lies between."""

from __future__ import annotations

from typing import Any

import pytest
from harness.pipeline.translation.discovery.groups import _sums_side_away
from harness.pipeline.translation.discovery.log import (
    _dividers,
    ranked_sides,
    summed_by_every_reader,
)
from harness.plan.model.plan import Plan
from harness.plan.terms.parties import flow_side

_LATEST_FIVE = [
    {
        "kind": "period_threshold",
        "op": op,
        "year": 2025 + offset,
        "rolling": {"anchor": "latest", "offset": offset},
    }
    for op, offset in (("gte", -4), ("lte", 0))
]
_LARGE = [{"kind": "value_threshold", "op": "gt", "value": 100}]


def _plan(reader: dict[str, Any], *, predicates: list[dict[str, Any]] | None) -> Plan:
    """A plan of `reader` over a read of aid by every donor, a filter by `predicates`
    between the two where given."""
    read = {
        "id": "aid",
        "kind": "dataset",
        "measure": "aid",
        "entities": [{"name": "Kenya", "role": "recipient"}],
        "across": ["donor"],
        "period": {"start": 2021, "end": 2025},
        "period_end_open": True,
    }
    kept = {"id": "kept", "kind": "filter", "input_id": "aid", "predicates": predicates}
    named = "aid" if predicates is None else "kept"
    steps = [read] if predicates is None else [read, kept]
    if reader["kind"] == "quotient_of":
        steps += [{**_SUM, "id": side, "input_id": named} for side in ("total", "whole")]
        reader = {
            **reader,
            "numerator": {"input_id": "total"},
            "denominator": {"input_id": "whole"},
        }
    else:
        reader = {**reader, "input_id": named}
    return Plan.model_validate(
        {
            "question": "q",
            "status": "pending_approval",
            "evidence_requirements": [*steps, reader],
            "first_years": [{"requirement_id": "aid", "year": 1960}],
        }
    )


_SUM = {"id": "answer", "kind": "aggregate", "reduction": "sum", "group_by": ["period"]}
_RANK = {
    "id": "answer",
    "kind": "rank",
    "axis": "donor",
    "reduction": "sum",
    "direction": "highest_first",
    "among": "population",
}


@pytest.mark.parametrize(
    ("predicates", "seen"),
    [(None, True), (_LATEST_FIVE, True), (_LARGE, False)],
    ids=["direct", "latest-years", "by-value"],
)
def test_a_filter_to_years_alone_leaves_a_reads_readers_as_they_are(
    predicates: list[dict[str, Any]] | None, seen: bool
) -> None:
    """A sum, a ranking and a quotient past a filter keeping years alone take the read's
    parties as they do with no filter; a filter by value keeps some parties and drops others."""
    summed = _plan(_SUM, predicates=predicates)
    assert summed_by_every_reader(summed, "aid") is seen
    assert _sums_side_away(summed, "aid", "donor") is seen

    ranked = ranked_sides(_plan(_RANK, predicates=predicates), "aid")
    assert ranked == (frozenset({flow_side("donor")}) if seen else frozenset())

    divided = _plan({"id": "answer", "kind": "quotient_of"}, predicates=predicates)
    assert [step.id for step in _dividers(divided, "aid")] == (["answer"] if seen else [])


def test_a_filter_no_step_reads_shows_each_party_itself() -> None:
    plan = _plan(_SUM, predicates=_LATEST_FIVE)
    shown = plan.model_copy(update={"evidence_requirements": plan.evidence_requirements[:-1]})

    assert not summed_by_every_reader(shown, "aid")
