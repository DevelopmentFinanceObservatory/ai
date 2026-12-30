"""Tests for `harness.studio.translate.details`: what a search says of a part with no series."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from common.mcp.search_gap import GAPS
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import SENTENCE_KEY
from harness.studio.translate.details import (
    STEP_DETAIL_CAP,
    search_detail,
    search_limits,
    with_counts,
)

_CONTRACT = Path(__file__).parents[4] / "data-mcp" / "tests" / "contract-v2" / "openapi.json"

_NO_DATA = "no data for aid"
_TERM = "part of the request for aid could not be applied"
_SOURCES = "the source named for aid could be more than one"
_UNSUPPORTED = "no supported dataset for aid"
_WITHHELD = "the figures for aid are withheld"
_UNKNOWN = "the search could not answer for aid"

# What a reader is told for each refusal code route 4 lists.
_SAID = {
    "no_observations": _NO_DATA,
    "no_member_has_data_at_place": _NO_DATA,
    "no_matching_slice": _NO_DATA,
    "population_empty": _NO_DATA,
    "only_alternate_has_data": "only a different measure has data for aid",
    "denominator_not_available": "figures needed to work out aid are missing",
    "rate_coverage_gap": "figures needed to work out aid are missing",
    "qualifier_not_bound": _TERM,
    "binding_mismatch": _TERM,
    "no_member_asserts_bound_properties": _TERM,
    "entity_role_not_admitted": _TERM,
    "role_not_resolved": _TERM,
    "role_incompatible": _TERM,
    "role_signature_incompatible": _TERM,
    "open_role_unavailable": _TERM,
    "facet_not_available": _TERM,
    "default_facet_undefined": _TERM,
    "facet_binding_unsupported": _TERM,
    "requested_option_unavailable": _TERM,
    "conflicting_requested_options": _TERM,
    "variable_not_resolved": "no measure matched aid",
    "entity_not_resolved": "a place or organisation named for aid was not recognised",
    "entity_ambiguous": "a place or organisation named for aid could be more than one",
    "source_not_resolved": "the source named for aid was not recognised",
    "source_code_not_held": "the source named for aid was not recognised",
    "source_ambiguous": _SOURCES,
    "source_code_ambiguous": _SOURCES,
    "source_code_shares_variable": _SOURCES,
    "unit_not_resolved": "the unit asked for aid is not available",
    "unit_request_unsupported": "the unit asked for aid is not available",
    "entity_set_too_large": "the request for aid is too broad for one search",
    "scope_too_broad": "the request for aid is too broad for one search",
    "timed_out": "the search for aid ran out of time",
    "excluded_by_registry": _WITHHELD,
    "identity_quarantined": _WITHHELD,
    "out_of_scope": _UNSUPPORTED,
    "recipe_not_declared": _UNSUPPORTED,
    "description_unavailable": _UNSUPPORTED,
    "requires_analysis": "aid needs a calculation",
    "catalogue_question": "aid is a question about the sources",
}


def _summary(status: str, code: str, warned: tuple[str, ...] = ()) -> dict[str, Any]:
    """The digest's summary of a part refused with `code`."""
    part = {
        "index": 0,
        "status": status,
        "question": "aid",
        "refusal": {"code": code, "action": "stop", "detail": "None has data."},
        "warnings": [{"code": w, "severity": "warn"} for w in warned],
    }
    (summary,) = answer_digest({"status": status, "parts": [part]}, skill_descriptions={})[
        "part_digests"
    ]
    return summary


def test_every_refusal_code_of_the_contract_has_a_row() -> None:
    """A code dfo-apis adds fails here until it is given a gap and words."""
    route = json.loads(_CONTRACT.read_text())["paths"]["/v2/search/resolve"]["post"]

    assert set(route["x-refusal-codes"]) == set(GAPS) == set(_SAID)


@pytest.mark.parametrize("status", ["no_data", "unsupported"])
@pytest.mark.parametrize(
    ("code", "warned", "said"),
    [
        *((code, (), said) for code, said in _SAID.items()),
        ("a_code_not_in_the_contract", (), _UNKNOWN),
        ("no_observations", ("un_system_unavailable",), "a source for aid could not be read"),
        ("no_observations", ("availability_probe_failed",), "a source for aid could not be read"),
        ("no_observations", ("withheld_by_registry",), _WITHHELD),
        ("no_observations", ("observations_withdrawn",), _WITHHELD),
        ("no_observations", ("withdrawal_check_failed",), _WITHHELD),
        ("only_alternate_has_data", ("withheld_by_registry",), _WITHHELD),
        ("a_code_not_in_the_contract", ("withheld_by_registry",), _WITHHELD),
        ("variable_not_resolved", ("un_system_unavailable",), "no measure matched aid"),
    ],
)
def test_a_part_with_no_series_says_why(
    status: str, code: str, warned: tuple[str, ...], said: str
) -> None:
    answer = {"parts": [_summary(status, code, warned)]}

    assert (search_detail(None, answer), search_limits(answer)) == (said, said)


@pytest.mark.parametrize(
    ("code", "warned", "category"),
    [
        ("no_observations", (), "absent"),
        ("qualifier_not_bound", (), "absent"),
        ("variable_not_resolved", (), "unresolved"),
        ("timed_out", (), "unread"),
        ("a_code_not_in_the_contract", (), "unread"),
        ("no_observations", ("un_system_unavailable",), "unread"),
        ("no_observations", ("withheld_by_registry",), "withheld"),
    ],
)
def test_only_a_part_search_read_in_full_is_absent_to_the_model(
    code: str, warned: tuple[str, ...], category: str
) -> None:
    """The reply rules let the model say there is no data for `absent` alone, and the
    `no_data` warning is stated beside no other category."""
    summary = _summary("no_data", code, warned)

    assert summary["category"] == category
    stated = {w["code"] for w in summary["warnings"]}
    assert ("no_data" in stated) is (category == "absent")
    shown = category in ("absent", "unresolved") or code not in GAPS
    assert ("message" in summary) is shown


def test_a_search_s_line_ends_with_the_counts_of_the_years_around_each_part() -> None:
    """A reply can cite them without a plan. They are kept whole where the line is cut."""
    beside = "1,055 providers have data for 2025 (served), 1,064 for 2024"
    part = {"variable": "aid", "status": "definite", "years_beside": f"years: {beside}"}
    said = [
        search_detail(None, {"parts": [{**part, SENTENCE_KEY: sentence}]})
        for sentence in ("Aid to Malawi", "aid " * 200)
    ]

    assert said[0] == f"Found Aid to Malawi \u00b7 {beside}"
    assert said[1] is not None and said[1].endswith(f"\u2026 \u00b7 {beside}")
    assert len(said[1]) <= STEP_DETAIL_CAP


def test_counts_that_would_fill_half_the_line_are_left_out() -> None:
    lines = [f"years: {n} providers have data for 2025 (served), 64 for 2024" for n in range(9)]
    said = with_counts("Found aid", lines)

    assert said is not None and len(said) <= STEP_DETAIL_CAP
    assert said.startswith("Found aid \u00b7 0 providers") and said.endswith("64 for 2024")
    assert with_counts(None, []) is None
