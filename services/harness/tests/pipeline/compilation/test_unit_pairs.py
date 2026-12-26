"""`unit_groups` names exactly the retrievals the compiler holds to one unit.

Each operation graph is compiled with every requirement of a group in one
unit and every other requirement in a unit of its own: the compile reports
no unit issue, so every pairing the compiler makes is a group. Moving one
member of a group to another unit makes it report one, so every group is a
pairing the compiler makes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import count
from typing import Any

import pytest
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.issues import CompileIssueCode, CompileResult
from harness.pipeline.compilation.unit_pairs import money_read, unit_groups
from harness.pipeline.surface.capabilities import ToolCapability
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.plan.model.requirements import (
    ComparisonRequirement,
    EvidenceRequirement,
    QuotientRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
)
from harness.plan.terms.operations import (
    CompareOperation,
    Operation,
    QuotientOfOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
)
from testkit import identity_v2

from ...support.pipeline.compile_plans import _draft, _pinned, _translation

_UNIT_CODES = {
    CompileIssueCode.SUM_UNITS_DIFFER,
    CompileIssueCode.SHARE_UNITS_DIFFER,
    CompileIssueCode.FRAME_UNITS_DIFFER,
    CompileIssueCode.FRAME_UNITS_IRRECONCILABLE,
}
# Units the compiler reads as different currencies, one per requirement or group.
_UNITS = ("usd", "Euro", "CurrencyGBP", "CurrencyJPY", "CurrencyCHF", "CurrencyCAD")

# An operation graph: (kind, id, left input, right input) for each operation
# over the retrievals of the dataset requirements named in `_DATASETS`.
type Graph = Sequence[tuple[str, str, str, str]]
_DATASETS = ("a", "b", "c", "d")
# The StatVar shape of a series at current prices.
_NOMINAL = {"measurement_qualifier": "Nominal"}

_GRAPHS: dict[str, Graph] = {
    "compare-two-quotients": [
        ("quotient_of", "ab", "a", "b"),
        ("quotient_of", "cd", "c", "d"),
        ("compare", "both", "ab", "cd"),
    ],
    "share-over-a-sum": [
        ("sum_of", "ab", "a", "b"),
        ("share_of", "share", "c", "ab"),
    ],
    "quotient-over-a-sum": [
        ("sum_of", "ab", "a", "b"),
        ("quotient_of", "per_d", "ab", "d"),
        ("quotient_of", "c_per_d", "c", "d"),
        ("compare", "both", "per_d", "c_per_d"),
    ],
    "compare-two-shares": [
        ("share_of", "ab", "a", "b"),
        ("share_of", "cd", "c", "d"),
        ("compare", "both", "ab", "cd"),
    ],
}


@pytest.fixture
def build(
    schemas: dict[str, ToolSchema], capabilities: tuple[ToolCapability, ...]
) -> Callable[..., CompileResult]:
    """Compile against the fixture surface."""

    def _compile(plan: Any, translation: Any, *, discovered: Any) -> CompileResult:
        return compile_plan(
            plan=plan,
            translation=translation,
            schemas=schemas,
            discovered=discovered,
            capabilities=capabilities,
        )

    return _compile


def _operation(kind: str, op_id: str, left: str, right: str) -> Operation:
    if kind == "compare":
        return CompareOperation(
            id=op_id, requirement_id=op_id, left=Side(input=left), right=Side(input=right)
        )
    if kind == "sum_of":
        return SumOfOperation(
            id=op_id, requirement_id=op_id, left=Side(input=left), right=Side(input=right)
        )
    sides = {"numerator": Side(input=left), "denominator": Side(input=right)}
    if kind == "share_of":
        return ShareOfOperation(id=op_id, requirement_id=op_id, **sides)
    return QuotientOfOperation(id=op_id, requirement_id=op_id, **sides)


def _requirement(kind: str, op_id: str, left: str, right: str) -> EvidenceRequirement:
    if kind == "compare":
        return ComparisonRequirement(
            id=op_id,
            decision_ids=["measure"],
            minuend=RequirementSide(input_id=left),
            subtrahend=RequirementSide(input_id=right),
        )
    if kind == "sum_of":
        return SumOfRequirement(
            id=op_id,
            decision_ids=["measure"],
            left=RequirementSide(input_id=left),
            right=RequirementSide(input_id=right),
        )
    sides = {
        "numerator": RequirementSide(input_id=left),
        "denominator": RequirementSide(input_id=right),
    }
    if kind == "share_of":
        return ShareOfRequirement(id=op_id, decision_ids=["measure"], **sides)
    return QuotientRequirement(id=op_id, decision_ids=["measure"], **sides)


def _datasets(graph: Graph) -> list[str]:
    """The datasets `graph` reads."""
    read = {side for _, _, left, right in graph for side in (left, right)}
    return [dataset for dataset in _DATASETS if dataset in read]


def _spec_id(dataset: str) -> str:
    return "spec_" + dataset * 32


def _operations(graph: Graph) -> tuple[Operation, ...]:
    retrievals = tuple(
        RetrieveOperation(id=dataset, requirement_id=dataset, spec_id=_spec_id(dataset))
        for dataset in _datasets(graph)
    )
    return retrievals + tuple(_operation(*row) for row in graph)


def _units(groups: Sequence[frozenset[str]]) -> dict[str, str]:
    """A unit for each dataset: one per group, joined where groups share a
    member, and one of its own for every other."""
    merged: list[set[str]] = []
    for group in groups:
        touching = [held for held in merged if held & group]
        joined = set(group).union(*touching)
        merged = [held for held in merged if not held & group] + [joined]
    units = iter(_UNITS)
    unit_of: dict[str, str] = {}
    for held in merged:
        unit = next(units)
        unit_of |= dict.fromkeys(held, unit)
    for dataset in _DATASETS:
        if dataset not in unit_of:
            unit_of[dataset] = next(units)
    return unit_of


def _unit_issues(
    build: Callable[..., CompileResult],
    decision: Callable[..., Any],
    requirement: Callable[..., Any],
    source: Callable[..., Any],
    graph: Graph,
    unit_of: Mapping[str, str | Mapping[str, Any]],
) -> list[CompileIssueCode]:
    stat_vars = count()
    datasets = [
        requirement(id=dataset, measure=f"measure {dataset}", unit=None)
        for dataset in _datasets(graph)
    ]
    derived = [_requirement(*row) for row in graph]
    discovered = {
        dataset: source(
            spec_id=_spec_id(dataset),
            **_pinned(
                f"StatVar{next(stat_vars)}",
                {"unit_ref": unit} if isinstance(unit := unit_of[dataset], str) else unit,
            ),
        )
        for dataset in _datasets(graph)
    }
    result = build(
        _draft([decision()], [*datasets, *derived]),
        _translation(*_operations(graph), terminal=[graph[-1][1]]),
        discovered=discovered,
    )
    return [issue.code for issue in result.issues if issue.code in _UNIT_CODES]


@pytest.mark.parametrize("graph", list(_GRAPHS.values()), ids=list(_GRAPHS))
def test_the_groups_are_the_compilers_unit_pairings(
    build: Callable[..., CompileResult],
    decision: Callable[..., Any],
    requirement: Callable[..., Any],
    source: Callable[..., Any],
    graph: Graph,
) -> None:
    groups = unit_groups({operation.id: operation for operation in _operations(graph)})
    assert groups
    unit_of = _units(groups)

    assert _unit_issues(build, decision, requirement, source, graph, unit_of) == []

    spare = next(unit for unit in _UNITS if unit not in unit_of.values())
    for group in groups:
        moved = {**unit_of, min(group): spare}
        assert _unit_issues(build, decision, requirement, source, graph, moved), sorted(group)


@pytest.mark.parametrize("graph", list(_GRAPHS.values()), ids=list(_GRAPHS))
def test_two_forms_of_one_unit_are_one_unit_wherever_they_pair(
    build: Callable[..., CompileResult],
    decision: Callable[..., Any],
    requirement: Callable[..., Any],
    source: Callable[..., Any],
    graph: Graph,
) -> None:
    by_ref = {"unit_ref": "USDollar", "identity": identity_v2.made(shape=_NOMINAL)}
    by_request = {
        "unit_ref": "CurrencyUSD",
        "identity": identity_v2.made(unit={"currency": "USD", "prices": "current"}),
    }
    unit_of = {"a": by_ref, "b": by_request, "c": by_request, "d": by_ref}

    assert _unit_issues(build, decision, requirement, source, graph, unit_of) == []


@pytest.mark.parametrize(
    ("graph", "money", "shown"),
    [
        ([("compare", "end", "a", "b")], "ab", "ab"),
        ([("sum_of", "end", "a", "b")], "ab", "ab"),
        ([("share_of", "end", "a", "b")], "ab", ""),
        ([("quotient_of", "end", "a", "b")], "ab", ""),
        # Aid per person.
        ([("quotient_of", "end", "a", "b")], "a", "a"),
        ([("share_of", "ab", "a", "b"), ("compare", "end", "ab", "c")], "abc", "c"),
    ],
    ids=["compare", "sum", "share", "ratio", "per-person", "share-beside-an-amount"],
)
def test_the_figures_of_an_answer_are_in_the_money_it_carries(
    graph: Graph, money: str, shown: str
) -> None:
    operations = {operation.id: operation for operation in _operations(graph)}

    assert money_read(operations, "end", money=set(money)) == set(shown)


def test_two_quotients_pair_numerators_and_denominators() -> None:
    operations = _operations(_GRAPHS["compare-two-quotients"])

    groups = unit_groups({operation.id: operation for operation in operations})

    assert sorted(map(sorted, groups)) == [["a", "c"], ["b", "d"]]
