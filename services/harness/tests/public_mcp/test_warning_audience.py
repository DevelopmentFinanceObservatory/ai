"""Every warning code dfo-apis or dfo-ai can state has a row in
`common.mcp.warning_audience.WARNING_AUDIENCE`.

The sources are the spec-kit registry dfo-ai pins (each entry classified
`warning`, and each entry with an `observations_omission_reason` mapping, of
every lifecycle) and the warning codes of the `/v2` contract. dfo-apis proves
that both equal what it serves, so a move of the pin fails here until each new
code is classified.
"""

from __future__ import annotations

from typing import Any

import pytest
from common.apis.derive import DATASET_MOVED
from common.mcp.warning_audience import (
    ONE_YEAR_MEMBERS,
    WARNING_AUDIENCE,
    WITHHELD_CODES,
    shows_to_model,
    split_withheld,
)
from dfo_spec_kit.registry import REGISTRY
from harness.pipeline.contracts import NO_DATA_WARNING, UNSUPPORTED_WARNING
from testkit.v2_contract import contract

_REGISTERED = sorted(
    {
        entry.code
        for entry in REGISTRY
        if entry.classification == "warning"
        or any(mapping.channel == "observations_omission_reason" for mapping in entry.mappings)
    }
    | (contract()["x-warning-codes"].keys() - {"description"})
)


def test_the_sources_hold_search_datasets_and_v2_warnings() -> None:
    assert {"retrieval_score_weak", "coverage_below_scope", "amounts_overlap"} <= set(_REGISTERED)


def test_a_stale_saved_edit_is_visible_even_when_the_part_refuses() -> None:
    assert shows_to_model("saved_edit_stale")
    assert shows_to_model("saved_edit_stale", refused=True)


@pytest.mark.parametrize("code", ["unit_not_as_stated", "unit_conversion_unavailable"])
def test_both_codes_of_a_wrong_unit_show_to_the_model(code: str) -> None:
    """A stored version keeps the code its build gave it."""
    assert shows_to_model(code)


@pytest.mark.parametrize("code", sorted(WITHHELD_CODES))
def test_why_a_dataset_has_no_figures_shows_on_every_part(code: str) -> None:
    assert code in WARNING_AUDIENCE
    assert shows_to_model(code)
    assert shows_to_model(code, refused=True)


_GONE: dict[str, Any] = {"code": "observations_withdrawn"}
_ABOUT_A: dict[str, Any] = {**_GONE, "dataset": {"id": "a"}}
_A: dict[str, Any] = {"dataset": {"id": "a"}}
_B: dict[str, Any] = {"dataset": {"id": "b"}}


@pytest.mark.parametrize(
    ("warnings", "offered", "own", "withheld"),
    [
        ([_ABOUT_A], [_B, _A], [], [None, _ABOUT_A]),
        ([], [{**_A, "warnings": [_GONE]}, _B], [], [_GONE, None]),
        ([], [{**_B, "warnings": [_ABOUT_A]}], [], [None]),
        ([], [{"warnings": [_GONE]}, {}], [], [_GONE, None]),
        ([_GONE], [{}, _A], [_GONE], [None, None]),
        ([_ABOUT_A], [_B], [_ABOUT_A], [None]),
    ],
    ids=[
        "part-names-an-entry",
        "entry-alone",
        "entry-names-another",
        "entry-without-an-id",
        "part-names-none",
        "part-names-no-entry",
    ],
)
def test_a_withdrawal_goes_to_the_entry_it_concerns(
    warnings: list[dict[str, Any]],
    offered: list[dict[str, Any]],
    own: list[dict[str, Any]],
    withheld: list[dict[str, Any] | None],
) -> None:
    assert split_withheld(warnings, offered) == (own, withheld)


@pytest.mark.parametrize("code", _REGISTERED)
def test_every_registered_warning_has_an_audience(code: str) -> None:
    assert code in WARNING_AUDIENCE


@pytest.mark.parametrize(
    "code",
    sorted({NO_DATA_WARNING, UNSUPPORTED_WARNING, DATASET_MOVED, ONE_YEAR_MEMBERS}),
)
def test_every_dfo_ai_warning_has_an_audience(code: str) -> None:
    assert code in WARNING_AUDIENCE
