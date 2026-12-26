"""The words of a refused calculation, by the cause dfo-apis states."""

from __future__ import annotations

from dataclasses import replace

import pytest
from common.apis.v2_problem import V2Problem
from common.reading import v2_refusals
from common.reading.v2_refusals import _CAUSES, Words, calculation_words, total_words
from testkit.v2_contract import contract

_STEP = "derive_step_invalid"
_CALCULATION = {
    "by": "on",
    "denominator": "denominator_frame_ref",
    "start": "window_start",
    "end": "window_end",
}


def _refused(cause: str, detail: str = "The step both fails.") -> V2Problem:
    return V2Problem(
        code=_STEP, action="fix", title="Derive step invalid", detail=detail, cause=cause
    )


def test_every_cause_worded_is_one_the_contract_lists() -> None:
    assert set(_CAUSES) <= set(contract()["x-problem-registry"][_STEP]["causes"])


def test_a_cause_with_words_of_its_own_names_the_arguments_of_the_call() -> None:
    words = calculation_words(
        _refused("period_ends_before_it_starts"), names=_CALCULATION, known_as={}
    )

    assert words.edit is not None
    assert "window_start or window_end" in words.edit
    assert "both" not in f"{words.reason}"


@pytest.mark.parametrize("cause", ["several_members", "a_cause_added_later"])
def test_a_cause_without_words_quotes_dfo_apis_and_explains_its_names(cause: str) -> None:
    detail = 'both reads "in10" and in1. Send operation "mean".'

    words = calculation_words(
        _refused(cause, detail), names={}, known_as={"in1": "frame_ref", "in2": "unread"}
    )

    assert words.reason == f"«{detail}» In that text, in1 is frame_ref."
    assert words.edit is None


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({"present": 12, "expected": 40}, "Only 12 of 40 have figures."),
        ({"present": 12}, "«The step both fails.»"),
    ],
    ids=["stated", "one-missing"],
)
def test_a_reason_takes_the_params_it_names_or_gives_way_to_the_quotation(
    monkeypatch: pytest.MonkeyPatch, params: dict[str, int], reason: str
) -> None:
    worded = v2_refusals._Cause(
        calculation=Words(reason="Only {present} of {expected} have figures.")
    )
    monkeypatch.setattr(v2_refusals, "_CAUSES", {"coverage_insufficient": worded})

    problem = replace(_refused("coverage_insufficient"), params=params)

    assert calculation_words(problem, names={}, known_as={}).reason == reason


def test_a_total_is_refused_at_the_part_the_cause_names() -> None:
    names = {"unit": "unit in scope.facets", "places": "scope.entities"}

    words = total_words("unit_heterogeneous", names=names)

    assert words is not None
    assert words.at == "unit"
    assert all(name in f"{words.edit}" for name in names.values())
    assert total_words("non_finite_result", names=names) is None
