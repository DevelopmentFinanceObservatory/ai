"""Tests for digest rendering: parts, their own statuses, and warnings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_args

import pytest
from common.mcp.skills import ordered_skill_ids
from data_mcp.search.answer import render_answer
from data_mcp.search.digest import render_digest
from data_mcp.search.scope import ScopeAxis
from data_mcp.sources.render import MAX_NAMED_SOURCES, NOT_READABLE

from ..support.search_digest import _envelope, _part, _skill, _spec, _with_skills

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

# Envelope factories. `spec_id`/`sentence`/`confidence`/`coverage`/`stat_vars`/
# `entities`/`facets` mirror one resolved spec; `_part` wraps one status
# payload into a `parts` entry; `_envelope` wraps one or more parts.


def _facet_option(dcid: str, label: str) -> dict[str, Any]:
    """One `SlotOption`-shaped facet option value, keyed by dcid and label."""
    return {"value": {"ref": {"ref": dcid, "label": label}, "value_kind": "enum_value"}}


# Digest rendering, definite status


_RANGE_2015_2024 = {"kind": "range", "start_year": 2015, "end_year": 2024}


def _exact(start: int, end: int, *, has_data: bool = True) -> dict[str, Any]:
    return {
        "kind": "exact",
        "has_data": has_data,
        "observation_count": 10,
        "window": {"start_year": start, "end_year": end},
    }


@pytest.mark.parametrize(
    ("requested_window", "coverage", "line"),
    [
        (_RANGE_2015_2024, _exact(2015, 2024), "Confidence high"),
        (
            {"kind": "range", "start_year": 2000, "end_year": 2024},
            _exact(2015, 2024),
            "Confidence high · data for 2015 to 2024",
        ),
        ({"kind": "latest"}, _exact(1990, 2023), "Confidence high · data for 1990 to 2023"),
        (None, _exact(1990, 2023), "Confidence high · data for 1990 to 2023"),
        (
            {"kind": "range", "start_year": 2020, "end_year": 2024},
            _exact(2024, 2024),
            "Confidence high · data for 2024",
        ),
        (_RANGE_2015_2024, {"kind": "bare", "has_data": False}, "Confidence high · no data"),
    ],
    ids=["asked-range", "narrower-data", "latest", "open", "single-year", "no-data"],
)
def test_the_confidence_line_states_the_years_only_where_they_differ_from_the_ask(
    requested_window: dict[str, Any] | None, coverage: dict[str, Any], line: str
) -> None:
    envelope = _envelope(
        "definite", spec=_spec(coverage=coverage, requested_window=requested_window)
    )

    assert render_digest(envelope).splitlines()[1] == line


def test_a_definite_block_names_no_entity_facet_or_scope_token() -> None:
    """The headline names the places, sides, unit and source in the user's terms, so the
    block repeats none of them by dcid, basis or option id."""
    spec = _scope_spec()
    spec["resolved"]["entities"] = [
        {"role": "destination", "label": "Togo", "ref": "country/TGO"},
        {"role": "observationAbout", "label": "Kenya", "ref": "country/KEN"},
    ]
    spec["resolved"]["facets"] = {
        "provenance": {"basis": "bound", "ref": "oecd_dac_2a", "label": "OECD DAC table 2a"},
        "unit": {"basis": "fallback", "ref": "usd", "label": "US dollars"},
        "measurementMethod": {"basis": "declared_default", "ref": "m", "label": "m"},
    }
    spec["resolved"]["facet_options"] = [
        {"axis": "provenance", "options": [_facet_option("oecd_dac_2a", "OECD DAC table 2a")]}
    ]

    lines = render_digest(_envelope("definite", spec=spec)).splitlines()

    leads = ("observationAbout", "destination", "origin", "source", "provenance options")
    assert not [line for line in lines if line.startswith(leads)]
    for token in ("(bound)", "(fallback)", "(default)", "(explicit)", "(carried)"):
        assert not [line for line in lines if token in line]
    for axis in get_args(ScopeAxis):
        assert not [line for line in lines if f"[{axis}:" in line]


def test_a_definite_part_states_the_years_search_held_back_and_names_no_include() -> None:
    held_back = {
        "kind": "projected",
        "source": "dfo/ids",
        "source_name": "World Bank IDS",
        "start_year": 2026,
        "end_year": 2030,
        "reported_share": None,
    }
    envelope = _envelope(
        "definite",
        spec=_spec(coverage={"kind": "bare", "has_data": True, "held_back": [held_back]}),
    )

    lines = render_digest(envelope).splitlines()

    assert lines[-1] == "held: 2026-2030 projected (World Bank IDS), left out"
    assert not any("include" in line for line in lines)


@pytest.mark.parametrize(
    ("requested_window", "held"),
    [
        ({"kind": "range", "start_year": 2024, "end_year": 2024}, False),
        ({"kind": "range", "start_year": 2015, "end_year": 2025}, True),
        ({"kind": "latest"}, True),
    ],
    ids=["closed-before-the-run", "closed-over-the-run", "latest"],
)
def test_a_run_left_out_prints_only_beside_an_ask_it_bears_on(
    requested_window: dict[str, Any], held: bool
) -> None:
    """DAC2a's partly reported 2025 is left out of a 2024 ask, which never asked for it."""
    run = {
        "kind": "partial",
        "served": False,
        "source": "provenance/OECDDAC2A",
        "source_name": "OECD DAC2A",
        "start_year": 2025,
        "end_year": 2025,
        "reported_share": None,
    }
    coverage = {**_exact(2024, 2024), "held_back": [run]}
    spec = _spec(coverage=coverage, requested_window=requested_window)

    lines = render_digest(_envelope("definite", spec=spec)).splitlines()

    assert ("held: 2025 partial, left out" in lines) is held
    assert not any('"include"' in line for line in lines)


def test_a_definite_part_states_a_served_run_as_drawn_with_no_include_line() -> None:
    held_back = {
        "kind": "projected",
        "served": True,
        "source": "dfo/ids",
        "source_name": "World Bank IDS",
        "start_year": 2026,
        "end_year": 2030,
        "reported_share": None,
    }
    envelope = _envelope(
        "definite",
        spec=_spec(coverage={"kind": "bare", "has_data": True, "held_back": [held_back]}),
    )

    lines = render_digest(envelope).splitlines()

    assert lines[-1] == "held: 2026-2030 projected (World Bank IDS), served"
    assert not any("include" in line for line in lines)


def test_a_definite_part_whose_window_stops_short_of_a_run_left_out_says_nothing_of_it() -> None:
    """Search states every run its source holds whatever the part's window, so
    an IDS part of 2000 to 2010 states projections from 2026 it never reaches."""
    held_back = {
        "kind": "projected",
        "source": "dfo/ids",
        "source_name": "World Bank IDS",
        "start_year": 2026,
        "end_year": 2030,
        "reported_share": None,
    }
    coverage = {
        "kind": "bare",
        "has_data": True,
        "window": {"start_year": 2000, "end_year": 2010},
        "held_back": [held_back],
    }

    digest = render_digest(_envelope("definite", spec=_spec(coverage=coverage)))

    assert "projections" not in digest
    assert "include" not in digest


@pytest.mark.parametrize(
    ("served", "window"),
    [(False, "data for 2024"), (True, "data for 2024 to 2025")],
)
def test_a_definite_parts_coverage_ends_before_a_partial_year_left_out(
    served: bool, window: str
) -> None:
    """CRS education aid over 2024 to 2025 whose partly reported 2025 is left
    out ends its coverage line at 2024, the newest year the figures hold. A
    read serving 2025 keeps it."""
    held_back = {
        "kind": "partial",
        "served": served,
        "source": "dfo/crs",
        "source_name": "OECD CRS",
        "start_year": 2025,
        "end_year": 2025,
        "reported_share": {"basis": "value", "share": 0.005, "against": 2024},
    }
    coverage = {
        "kind": "exact",
        "has_data": True,
        "observation_count": 4,
        "window": {"start_year": 2024, "end_year": 2025},
        "held_back": [held_back],
    }

    lines = render_digest(_envelope("definite", spec=_spec(coverage=coverage))).splitlines()

    assert lines[1] == f"Confidence high · {window}"
    state = "served" if served else "left out"
    assert f"held: 2025 partial, 0.5% of 2024 value reported, {state}" in lines


@pytest.mark.parametrize(
    ("facets", "line"),
    [
        ({"unit": {"basis": "bound", "selection": "per_series"}}, "Unit varies by series."),
        (
            {"provenance": {"basis": "bound", "selection": "per_series"}},
            "Source varies by series.",
        ),
    ],
    ids=["unit", "source"],
)
def test_definite_digest_per_series_facet_renders_as_varies(
    facets: dict[str, Any], line: str
) -> None:
    envelope = _envelope("definite", spec=_spec(facets=facets))

    assert line in render_digest(envelope).splitlines()


_WDI = "dc/base/WorldDevelopmentIndicators"
_CENSUS_REF = "dc/base/Kenya_Census"


def _provenance_options(*refs: tuple[str, str], truncated: bool = False) -> dict[str, Any]:
    return {
        "axis": "provenance",
        "options": [{"value": {"ref": {"ref": ref, "label": label}}} for ref, label in refs],
        "truncated": truncated,
        "source": "observed",
    }


def _elected_wdi(*options: dict[str, Any]) -> dict[str, Any]:
    return _spec(
        facets={"provenance": {"basis": "fallback", "ref": _WDI, "label": "WDI"}},
        facet_options=list(options),
    )


@pytest.mark.parametrize(
    "options",
    [
        _provenance_options((_WDI, "World Development Indicators")),
        # A composite's one observed value is its component table, not an alternative.
        _provenance_options(("provenance/OECDDAC2A", "OECD DAC2A")),
    ],
    ids=["elected", "component"],
)
def test_a_facet_axis_of_one_value_prints_nothing(options: dict[str, Any]) -> None:
    digest = render_digest(_envelope("definite", spec=_elected_wdi(options)))

    assert digest.splitlines()[2:] == []


def test_a_facet_axis_of_two_values_names_the_other_with_its_dcid_and_the_facets_shape() -> None:
    options = _provenance_options(
        (_WDI, "World Development Indicators"), (_CENSUS_REF, "Kenya Census")
    )

    lines = render_digest(_envelope("definite", spec=_elected_wdi(options))).splitlines()

    assert lines[2:] == [
        f"Other source: Kenya Census ({_CENSUS_REF}).",
        'get_data fetches one with scope.facets {"provenance": {"ref": "<dcid>"}}.',
    ]


def test_more_than_three_other_sources_read_as_a_count_pointing_at_searchs_sources() -> None:
    refs = [(_WDI, "WDI"), *((f"dc/base/S{i}", f"S{i}") for i in range(4))]

    lines = render_digest(
        _envelope("definite", spec=_elected_wdi(_provenance_options(*refs)))
    ).splitlines()

    assert lines[2:] == [
        "4 other sources hold this measure. Name one in search's `sources` to get it."
    ]


def test_every_facet_axis_with_alternatives_gets_its_line_and_the_shape_once() -> None:
    spec = _elected_wdi(
        _provenance_options((_WDI, "WDI"), (_CENSUS_REF, "Kenya Census")),
        {
            "axis": "unit",
            "options": [
                _facet_option("CurrencyUSD", "US Dollar"),
                _facet_option("CurrencyEUR", ""),
            ],
        },
        {
            "axis": "measurementMethod",
            "options": [
                {"value": {"ref": {"ref": "dcid:CensusACS1yr"}}},
                {"value": {"ref": {"ref": "dcid:CensusACS5yr"}}},
            ],
        },
    )

    lines = render_digest(_envelope("definite", spec=spec)).splitlines()

    assert lines[2:] == [
        f"Other source: Kenya Census ({_CENSUS_REF}).",
        # No unit or method is elected, so the read draws on every value it names.
        "Units: US dollars (CurrencyUSD); euros (CurrencyEUR).",
        "Methods: dcid:CensusACS1yr; dcid:CensusACS5yr.",
        'get_data fetches one with scope.facets {"provenance": {"ref": "<dcid>"}}.',
    ]


def test_a_plain_definite_spec_renders_no_options_part_label_or_scope_choices() -> None:
    envelope = _envelope("definite", spec=_spec())

    digest = render_digest(envelope)

    assert "Other" not in digest
    assert "Part 1" not in digest
    assert "Also published" not in digest
    assert "scope_choices" not in render_answer(envelope)["parts"][0]["specs"][0]


def test_candidates_digest_never_renders_facet_options() -> None:
    envelope = _envelope(
        "candidates",
        candidates={
            "ordering": "intent_rank",
            "max_candidates": 24,
            "specs": [
                _spec(
                    spec_id="spec_cand",
                    facet_options=[
                        _provenance_options((_WDI, "WDI"), (_CENSUS_REF, "Kenya Census"))
                    ],
                )
            ],
            "truncated": False,
        },
    )

    digest = render_digest(envelope)

    assert _CENSUS_REF not in digest


def test_multi_part_envelope_labels_each_block_by_its_variable_text() -> None:
    envelope = _envelope(
        "definite",
        parts=[
            _part("definite", variable_text="health spending", spec=_spec(spec_id="spec_1")),
            _part(
                "definite",
                variable_text="malaria grants",
                spec=_spec(spec_id="spec_2", sentence="second ask"),
            ),
        ],
    )

    digest = render_digest(envelope)

    assert digest.index('"health spending"') < digest.index("spec_1")
    assert digest.index('"malaria grants"') < digest.index("spec_2")


_COVERAGE = [
    {"kind": "text", "segment": "coverage", "text": "Answered 1 of 2 parts."},
    {"kind": "text", "segment": "coverage", "text": " "},
    {"kind": "text", "segment": "heading", "text": "Health spending", "part_index": 0},
]

# An unowned heading token first, as a refusal frame two parts share puts it.
_SHARED_HEADING = [
    {"kind": "text", "segment": "heading", "text": "No match for "},
    {"kind": "text", "segment": "heading", "text": "health spending", "part_index": 0},
]


@pytest.mark.parametrize(
    ("sentence_plan", "leading_line"),
    [(_COVERAGE, "Answered 1 of 2 parts."), (None, None), (_SHARED_HEADING, None)],
    ids=["coverage", "no_plan", "unowned_heading"],
)
def test_leading_line_is_the_answered_line(
    sentence_plan: list[dict[str, Any]] | None, leading_line: str | None
) -> None:
    """A mixed envelope leads with Search's coverage tokens. Without them, whatever its
    plan opens with, the digest opens with the first part's block."""
    envelope = _envelope(
        "mixed",
        sentence_plan=sentence_plan,
        parts=[
            _part("definite", variable_text="health spending", spec=_spec(spec_id="spec_1")),
            _part(
                "no_data",
                variable_text="malaria grants",
                no_data={"reason": "no_observations", "category": "absent"},
            ),
        ],
    )

    first_block = render_digest(envelope).split("\n\n")[0]

    if leading_line is None:
        assert first_block.startswith('Part 1: "health spending"')
    else:
        assert first_block == leading_line


def test_part_own_warning_renders_inside_its_block() -> None:
    envelope = _envelope(
        "definite",
        variable_text="malaria grants",
        warnings=[
            {
                "code": "role_text_not_recognised",
                "severity": "warning",
                "message": "Role could not be resolved",
            }
        ],
        spec=_spec(),
    )

    digest = render_digest(envelope)

    assert "Role could not be resolved" in digest


def test_diagnostics_warning_renders_as_a_trailer_with_spec_id() -> None:
    envelope = _envelope(
        "no_data",
        warnings=[{"code": "x", "severity": "warning", "message": "A note", "spec_id": "spec_1"}],
        no_data={"reason": "no_observations", "category": "absent"},
    )

    digest = render_digest(envelope)

    assert "A note" in digest
    assert "spec_1" in digest


_TOTAL = {
    "code": "whole_total_available",
    "severity": "info",
    "message": "A sum of the listed donors differs from it.",
    "spec_id": "spec_1",
}


def test_a_part_warning_naming_its_own_spec_prints_bare_and_a_request_warning_keeps_it() -> None:
    envelope = _envelope(
        "definite",
        warnings=[_TOTAL],
        parts=[
            _part("definite", spec=_spec(spec_id="spec_1"), warnings=[_TOTAL]),
            _part("definite", variable_text="debt", spec=_spec(spec_id="spec_2")),
        ],
    )

    blocks = render_digest(envelope).split("\n\n")

    assert _TOTAL["message"] in blocks
    assert blocks[-1] == f"[spec_1] {_TOTAL['message']}"


# Messages as dev served them on recorded searches.
_WEAK = {
    "code": "retrieval_score_weak",
    "severity": "info",
    "message": "the chosen reading's match to the query is weak; treat it with less "
    "confidence than a strong match.",
}
_SKILLS = {
    "code": "skills_index_incomplete",
    "severity": "info",
    "message": "the skills index may be incomplete; matches were returned.",
}
_DEFAULTED = {
    "code": "place_scope_defaulted",
    "severity": "warn",
    "message": "no place was named; the answer was resolved as a worldwide total.",
}


@pytest.mark.parametrize("where", ["diagnostics", "part"])
def test_a_harness_only_warning_leaves_the_digest_and_stays_in_the_answer(where: str) -> None:
    warnings = [_WEAK, _SKILLS, _DEFAULTED]
    if where == "diagnostics":
        envelope = _envelope("definite", spec=_spec(), warnings=warnings)
    else:
        envelope = _envelope("definite", parts=[_part("definite", spec=_spec(), warnings=warnings)])

    digest = render_digest(envelope)
    answer = render_answer(envelope)

    assert "No place was named; the answer was resolved as a worldwide total." in digest
    assert _WEAK["message"] not in digest
    assert _SKILLS["message"] not in digest
    stated = answer["warnings"] if where == "diagnostics" else answer["parts"][0]["warnings"]
    assert [warning["code"] for warning in stated] == [w["code"] for w in warnings]


def test_no_parts_renders_a_minimal_digest() -> None:
    envelope = _envelope("definite", parts=[])

    digest = render_digest(envelope)

    assert "No parts were returned" in digest


def test_unknown_part_status_renders_a_minimal_block() -> None:
    envelope = _envelope("mixed", parts=[_part("something_new")])

    digest = render_digest(envelope)

    assert "something_new" in digest


@pytest.mark.parametrize(
    "stat_vars",
    [
        {"member_count": 1_454, "member_count_exact": True, "served_count": 1_454},
        {"member_count": 5, "member_count_exact": False, "served_count": None},
        {"member_count": 1, "member_count_exact": True, "served_count": 1},
    ],
    ids=["settled-family", "recall-sample", "one"],
)
def test_a_spec_states_its_measure_and_axes_and_neither_counts_nor_names_a_member(
    stat_vars: dict[str, Any],
) -> None:
    spec = _spec()
    spec["resolved"]["stat_vars"] = stat_vars
    spec["resolved"]["shape"] = {"label": "population"}
    spec["resolved"]["slots"] = [
        {
            "key": {"property": {"ref": "gender", "label": "gender"}, "label": "sex"},
            "binding": {"kind": "unbound"},
        },
        {
            "key": {"property": {"ref": "age", "label": "age"}, "label": "age"},
            "binding": {"kind": "value", "value": {"ref": {"ref": "Years15Onwards"}}},
        },
        {
            "key": {"property": {"ref": "religion", "label": "religion"}},
            "binding": {"kind": "unbound"},
        },
        {"key": {"axis": "where", "label": "place"}, "binding": {"kind": "unbound"}},
    ]
    spec["resolved"]["inapplicable_slots"] = ["religion"]
    envelope = _envelope("definite", spec=spec)

    digest = render_digest(envelope)

    assert digest.splitlines()[2:] == ["Measure: population · varies by sex."]
    assert "StatVar" not in digest
    assert "Count_Person" not in digest
    assert "group" not in digest


@pytest.mark.parametrize(
    ("measure_label", "alternatives", "line"),
    [
        # Counts first, then prices, whatever the wire order.
        (
            "gross disbursements",
            [
                {"definition": {"spec_id": "spec_c"}, "label": "constant prices", "axis": "unit"},
                {"definition": {"spec_id": "spec_n"}, "label": "net disbursements", "axis": "what"},
                {"definition": {"spec_id": "spec_k"}, "label": "commitments", "axis": "what"},
            ],
            "Counted as gross disbursements; other counts: net disbursements [spec_n], "
            "commitments [spec_k]; other prices: constant prices [spec_c].",
        ),
        # A served partition whose siblings are all unlabelled publishes [].
        ("gross disbursements", [], None),
        # An entry with no spec_id names nothing get_data could take.
        ("gross disbursements", [{"definition": {}, "label": "net", "axis": "what"}], None),
        # No measure family: both fields are null.
        (None, None, None),
    ],
    ids=["counts-and-prices", "no-sibling", "no-spec-id", "no-family"],
)
def test_a_definite_spec_names_its_elected_measure_and_each_sibling(
    measure_label: str | None, alternatives: list[dict[str, Any]] | None, line: str | None
) -> None:
    spec = _spec()
    spec["resolved"]["measure_label"] = measure_label
    spec["resolved"]["alternative_measures"] = alternatives

    digest = render_digest(_envelope("definite", spec=spec))

    if line is None:
        assert "Counted as" not in digest
    else:
        assert line in digest.splitlines()


# Words for the recorded scope's options, whose labels the fixture leaves as their ids.
_SCOPE_LABELS = {
    "sector:120+130": "health incl. population (CRS 120 + 130)",
    "sector:120": "health, CRS 120 alone",
    "region:members_only": "African countries only",
    "region:members_and_residuals": "African countries and regional flows",
    "measure_basis:gross": "gross disbursements",
    "measure_basis:net": "net disbursements",
    "measure_basis:grant_equivalent": "grant equivalents",
}


def _scope_spec() -> dict[str, Any]:
    """A spec carrying the recorded US health aid to Africa `PartScope` as served, its
    options labelled in words."""
    part_scope = json.loads(
        (_FIXTURES / "definitions" / "scope_choices_us_health_africa.json").read_text()
    )
    for choice in part_scope["choices"]:
        for option in choice["options"]:
            option["label"] = _SCOPE_LABELS[option["option_id"]]
    spec = _spec()
    spec["resolved"]["scope_choices"] = part_scope
    return spec


def test_each_scope_choice_offers_its_other_options_by_label_then_says_how_to_read_one() -> None:
    lines = render_digest(_envelope("definite", spec=_scope_spec())).splitlines()

    assert lines[2:] == [
        "Also published, in place of health, CRS 120 alone: "
        "health incl. population (CRS 120 + 130).",
        "Also published, in place of African countries only: African countries and regional flows.",
        # measure_basis:net is unavailable, so only grant equivalents are offered.
        "Also published, in place of gross disbursements: grant equivalents.",
        "Search again naming an option above in `variable` to read it.",
    ]


def test_a_scope_choice_with_no_other_option_prints_nothing_and_a_partial_option_names_its_years() -> (
    None
):
    spec = _scope_spec()
    choices = spec["resolved"]["scope_choices"]["choices"]
    for option in choices[0]["options"]:
        option["availability"] = {"status": "unavailable", "code": "conflicts_with", "detail": {}}
    choices[1]["options"][0]["availability"] = {"status": "partial", "years": [[2011, 2024]]}

    lines = render_digest(_envelope("definite", spec=spec)).splitlines()

    assert lines[2:4] == [
        "Also published, in place of African countries only: "
        "African countries and regional flows (2011 to 2024 only).",
        "Also published, in place of gross disbursements: grant equivalents.",
    ]
    assert not any("health" in line for line in lines)


def test_a_partial_option_covering_the_years_the_digest_states_does_not_repeat_them() -> None:
    spec = _scope_spec()
    spec["resolved"]["coverage"] = _exact(2011, 2024)
    choices = spec["resolved"]["scope_choices"]["choices"]
    choices[1]["options"][0]["availability"] = {"status": "partial", "years": [[2011, 2024]]}

    lines = render_digest(_envelope("definite", spec=spec)).splitlines()

    assert "data for 2011 to 2024" in lines[1]
    assert (
        "Also published, in place of African countries only: African countries and regional flows."
        in lines
    )
    assert not any("only)" in line for line in lines)


@pytest.mark.parametrize(
    ("label", "years", "printed"),
    [
        (
            "African countries and regional flows, 2011 to 2024",
            [2011, 2024],
            "African countries and regional flows, 2011 to 2024.",
        ),
        # A price base year is not the years the option covers.
        ("constant 2023 prices", [2023, 2023], "constant 2023 prices (2023 only)."),
    ],
    ids=["label-states-its-years", "price-base-year"],
)
def test_a_partial_option_names_its_years_unless_its_label_states_them(
    label: str, years: list[int], printed: str
) -> None:
    """dfo-apis labels some options with their years already, as "bilateral plus imputed
    multilateral, 2011 to 2024"; a year the label holds for another reason counts as
    none."""
    spec = _scope_spec()
    choices = spec["resolved"]["scope_choices"]["choices"]
    option = choices[1]["options"][0]
    option["label"] = label
    option["availability"] = {"status": "partial", "years": [years]}

    lines = render_digest(_envelope("definite", spec=spec)).splitlines()

    assert f"Also published, in place of African countries only: {printed}" in lines


def test_a_search_warning_sent_in_lower_case_starts_a_sentence() -> None:
    digest = render_digest(_envelope("definite", warnings=[_DEFAULTED]))

    assert "\nNo place was named; the answer was resolved as a worldwide total." in digest


def test_the_structured_answer_carries_the_scope_choices_of_a_definite_spec() -> None:
    spec = _scope_spec()
    choices = spec["resolved"]["scope_choices"]["choices"]
    choices[1]["options"][0]["availability"] = {"status": "partial", "years": [[2011, 2024]]}

    answer = render_answer(_envelope("definite", spec=spec))

    assert answer["parts"][0]["specs"][0]["scope_choices"][1] == {
        "axis": "region",
        "provenance": "carried",
        "active": {"option_id": "region:members_only", "label": "African countries only"},
        "other_options": [
            {
                "option_id": "region:members_and_residuals",
                "label": "African countries and regional flows",
                "years": [[2011, 2024]],
            }
        ],
    }


def _inclusive_request_served_bilateral() -> dict[str, Any]:
    """The scope spec with a provider choice served bilateral, where the user's words asked
    for bilateral plus imputed multilateral and the imputed table covers only 2011 to 2024."""
    spec = _scope_spec()
    scope = spec["resolved"]["scope_choices"]
    scope["choices"].append(
        {
            "id": f"{scope['id']}:provider",
            "axis": "provider",
            "rule": "test_provider_convention",
            "provenance": "default",
            "active": "provider:bilateral",
            "options": [
                {
                    "option_id": "provider:bilateral",
                    "label": "bilateral",
                    "binding": {"kind": "provider", "scope": "bilateral"},
                    "availability": {"status": "available", "detail": {}},
                },
                {
                    "option_id": "provider:inclusive",
                    "label": "bilateral plus imputed multilateral",
                    "binding": {"kind": "provider", "scope": "inclusive"},
                    "availability": {
                        "status": "partial",
                        "years": [[2011, 2024]],
                        "code": "imputed_coverage",
                        "detail": {},
                    },
                },
            ],
        }
    )
    scope["dropped_entries"] = [
        {
            "entry": {
                "axis": "provider",
                "option_id": "provider:inclusive",
                "provenance": "explicit",
                "origin": {
                    "kind": "text",
                    "text": "bilateral plus imputed multilateral",
                    "start": 0,
                    "end": 35,
                },
            },
            "code": "stated_choice_not_applied",
            "cause": "imputed_coverage",
        }
    ]
    return spec


def test_a_dropped_entry_states_the_option_asked_for_and_why_in_text_and_structured_content() -> (
    None
):
    envelope = _envelope("definite", spec=_inclusive_request_served_bilateral())

    lines = render_digest(envelope).splitlines()
    answer = render_answer(envelope)["parts"][0]["specs"][0]

    assert (
        "Not applied: asked for bilateral plus imputed multilateral. The answer covers "
        "bilateral, because imputed multilateral aid covers only some years (2011 to 2024)."
    ) in lines
    assert answer["dropped_scope_entries"] == [
        {
            "axis": "provider",
            "requested": {
                "option_id": "provider:inclusive",
                "label": "bilateral plus imputed multilateral",
            },
            "provenance": "explicit",
            "served": {"option_id": "provider:bilateral", "label": "bilateral"},
            "cause": "imputed_coverage",
            "reason": "imputed multilateral aid covers only some years (2011 to 2024)",
        }
    ]


@pytest.mark.parametrize(
    ("cause", "because"),
    [
        ("axis_absent", "this answer has no provider choice"),
        ("cause_from_a_later_release", "Search could not apply it"),
    ],
    ids=["axis-absent", "unknown-cause"],
)
def test_a_dropped_entry_on_an_axis_the_part_lacks_names_its_option_id_and_no_served_option(
    cause: str, because: str
) -> None:
    """A cause this release has no words for says only that Search could not
    apply the entry, never that it conflicts with another choice."""
    spec = _scope_spec()
    spec["resolved"]["scope_choices"]["dropped_entries"] = [
        {
            "entry": {
                "axis": "provider",
                "option_id": "provider:inclusive",
                "provenance": "carried",
                "origin": {"kind": "choice", "choice_id": "earlier:provider"},
            },
            "cause": cause,
        }
    ]

    envelope = _envelope("definite", spec=spec)

    assert (f"Not applied: asked for provider:inclusive, because {because}.") in render_digest(
        envelope
    ).splitlines()
    dropped = render_answer(envelope)["parts"][0]["specs"][0]["dropped_scope_entries"]
    assert dropped[0]["served"] is None


_IMPUTED_BASIS_WORDS = "imputed multilateral aid is not published on that measure basis"


def _declared_conflict(cause: str) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "code": "conflicts_with",
        "detail": {"entry": "measure_basis:net", "cause": cause},
    }


@pytest.mark.parametrize(
    ("cause", "availability", "because"),
    [
        (
            "imputed_gross_disbursements_only",
            _declared_conflict("imputed_gross_disbursements_only"),
            _IMPUTED_BASIS_WORDS,
        ),
        (
            "imputed_gross_disbursements_only",
            {"status": "available", "detail": {}},
            _IMPUTED_BASIS_WORDS,
        ),
        (
            "both_composite_sources",
            _declared_conflict("both_composite_sources"),
            "imputed multilateral aid cannot be added to the OECD headline series",
        ),
        (
            "unworded_conflict",
            _declared_conflict("unworded_conflict"),
            "it conflicts with another choice",
        ),
        (
            "unworded_conflict",
            {"status": "available", "detail": {}},
            "Search could not apply it",
        ),
        (
            "unworded_conflict",
            {"status": "unavailable", "code": "conflicts_with", "detail": "measure_basis:net"},
            "Search could not apply it",
        ),
    ],
    ids=[
        "imputed-basis-declared",
        "imputed-basis-no-conflict-stated",
        "both-composite-sources",
        "unworded-declared",
        "unworded-no-conflict-stated",
        "unworded-detail-not-a-mapping",
    ],
)
def test_a_dropped_entry_a_declared_conflict_kept_out_reads_as_a_conflict(
    cause: str, availability: dict[str, Any], because: str
) -> None:
    """An entry dropped under a conflict cause Search declares reads as that
    cause's words, whatever the option's availability states. A cause with no
    words, which the option it asked for names as the conflict blocking it,
    reads as a conflict; the same cause on an option naming no conflict, or
    naming one in a `detail` that is no mapping, says only that Search could
    not apply it."""
    spec = _inclusive_request_served_bilateral()
    scope = spec["resolved"]["scope_choices"]
    (provider,) = [c for c in scope["choices"] if c["axis"] == "provider"]
    provider["options"][1]["availability"] = availability
    scope["dropped_entries"][0]["cause"] = cause

    envelope = _envelope("definite", spec=spec)

    assert (
        "Not applied: asked for bilateral plus imputed multilateral. The answer covers "
        f"bilateral, because {because}."
    ) in render_digest(envelope).splitlines()
    dropped = render_answer(envelope)["parts"][0]["specs"][0]["dropped_scope_entries"]
    assert dropped[0]["reason"] == because


def test_no_dropped_entry_adds_no_line_and_no_answer_field() -> None:
    envelope = _envelope("definite", spec=_scope_spec())

    assert "not applied" not in render_digest(envelope)
    assert "dropped_scope_entries" not in render_answer(envelope)["parts"][0]["specs"][0]


def test_a_spec_with_no_elected_stat_vars_renders_no_measure_line() -> None:
    assert "StatVar" not in render_digest(_envelope("definite", spec=_spec()))


# Digest rendering, candidates status


def test_candidates_digest_lists_each_spec_and_notes_truncation() -> None:
    envelope = _envelope(
        "candidates",
        candidates={
            "ordering": "intent_rank",
            "max_candidates": 5,
            "specs": [_spec(spec_id="spec_a"), _spec(spec_id="spec_b")],
            "truncated": True,
        },
    )

    digest = render_digest(envelope)

    assert digest.split("\n\n")[0] == (
        "More than 2 definitions match; the 2 closest follow. Pass the chosen one's spec_id "
        "to get_data."
    )
    assert "spec_a" in digest
    assert "spec_b" in digest


def test_each_candidate_states_its_confidence_and_neither_counts_nor_names_its_stat_vars() -> None:
    envelope = _envelope(
        "candidates",
        candidates={
            "ordering": "intent_rank",
            "max_candidates": 5,
            "specs": [
                _spec(spec_id="spec_a", member_count=1),
                _spec(spec_id="spec_b"),
            ],
            "truncated": False,
        },
    )

    digest = render_digest(envelope)

    assert (
        '1. "malaria grants from France to Togo, 2015 to 2024"  [spec_a]\n   Confidence high\n\n2. '
    ) in digest
    assert "StatVar" not in digest
    assert "Count_Person" not in digest
    assert "People" not in digest


def test_candidates_digest_renders_bare_coverage() -> None:
    envelope = _envelope(
        "candidates",
        candidates={
            "ordering": "broadest_first",
            "max_candidates": 5,
            "specs": [_spec(coverage={"kind": "bare", "has_data": False})],
            "truncated": False,
        },
    )

    digest = render_digest(envelope)

    assert "no data" in digest


def test_candidates_digest_at_the_cap_is_unchanged() -> None:
    specs = [_spec(spec_id=f"spec_{i}") for i in range(6)]
    envelope = _envelope(
        "candidates",
        candidates={"ordering": "intent_rank", "max_candidates": 6, "specs": specs},
    )

    digest = render_digest(envelope)

    assert "6 definitions match." in digest
    for i in range(6):
        assert f"spec_{i}" in digest
    assert "more candidates" not in digest.lower()


def test_candidates_digest_beyond_the_cap_renders_only_the_first_six() -> None:
    specs = [_spec(spec_id=f"spec_{i}") for i in range(12)]
    envelope = _envelope(
        "candidates",
        candidates={"ordering": "intent_rank", "max_candidates": 12, "specs": specs},
    )

    digest = render_digest(envelope)

    for i in range(6):
        assert f"spec_{i}" in digest
    for i in range(6, 12):
        assert f"spec_{i}" not in digest


@pytest.mark.parametrize(
    ("offered", "truncated", "header"),
    [
        pytest.param(4, False, "4 definitions match. Pass the chosen", id="all-shown"),
        pytest.param(12, False, "12 definitions match; the 6 closest follow.", id="cut-here"),
        pytest.param(
            12, True, "More than 12 definitions match; the 6 closest follow.", id="cut-by-search"
        ),
        pytest.param(
            4, True, "More than 4 definitions match; the 4 closest follow.", id="search-cut-only"
        ),
    ],
)
def test_candidates_digest_header_counts_every_match_and_the_ones_shown(
    offered: int, truncated: bool, header: str
) -> None:
    """The header states how many definitions match, whole or as a lower bound when
    Search held back more, and how many of them the digest shows."""
    specs = [_spec(spec_id=f"spec_{i}") for i in range(offered)]
    envelope = _envelope(
        "candidates",
        candidates={
            "ordering": "intent_rank",
            "max_candidates": 12,
            "specs": specs,
            "truncated": truncated,
        },
    )

    digest = render_digest(envelope)

    assert digest.startswith(header)
    assert "More candidates exist" not in digest


# Digest rendering, no_data status


_POINTER = 'To see what DFO holds, call `describe` with ref "sources".'


@pytest.mark.parametrize(
    ("no_data", "header"),
    [
        (
            {"reason": "entity_not_resolved", "category": "unresolved"},
            "Search could not resolve this ask.",
        ),
        (
            {"reason": "no_observations", "category": "absent"},
            "Search resolved this ask but found no data.",
        ),
        (
            {
                "reason": "no_observations",
                "category": "absent",
                "message": "No observations exist for Kenya in 1850.",
            },
            "No observations exist for Kenya in 1850.",
        ),
    ],
    ids=["unresolved", "absent", "message"],
)
def test_a_no_data_part_that_offers_nothing_ends_with_the_exit_and_the_servers_pointer(
    no_data: dict[str, Any], header: str
) -> None:
    """Search's message stands in for the header, no reason code prints, and a part
    with nothing nearby says DFO may not hold the data and where to read what it holds."""
    digest = render_digest(_envelope("no_data", no_data=no_data), sources_pointer=_POINTER)

    assert digest.split("\n\n") == [
        header,
        f"If no wording fits, tell the user DFO does not hold this. {_POINTER}",
    ]
    assert no_data["reason"] not in digest


def test_no_data_with_nearest_real_renders_up_to_two() -> None:
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "no_observations",
            "category": "absent",
            "nearest_real": [
                {
                    **_spec(spec_id="spec_near_1"),
                    "relaxation": {"axis": "where", "dropped_value_dcids": []},
                },
                {
                    **_spec(spec_id="spec_near_2"),
                    "relaxation": {"axis": "when", "dropped_value_dcids": []},
                },
            ],
        },
    )

    digest = render_digest(envelope)

    assert "spec_near_1" in digest
    assert "spec_near_2" in digest
    assert 'Nearby, with where relaxed: "' in digest
    assert 'Nearby, with when relaxed: "' in digest
    assert "If no wording fits" not in digest


def test_a_nearest_real_spec_neither_counts_nor_names_its_stat_vars() -> None:
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "no_observations",
            "category": "absent",
            "nearest_real": [
                {
                    **_spec(spec_id="spec_near", member_count=1),
                    "relaxation": {"axis": "where", "dropped_value_dcids": []},
                }
            ],
        },
    )

    digest = render_digest(envelope)

    assert digest.split("\n\n")[1] == (
        'Nearby, with where relaxed: "malaria grants from France to Togo, 2015 to 2024"'
        "  [spec_near]"
    )
    assert "StatVar" not in digest


def test_no_data_without_nearest_real_or_elected_count_omits_both_lines() -> None:
    envelope = _envelope("no_data", no_data={"reason": "no_observations", "category": "absent"})

    digest = render_digest(envelope)

    assert "Nearby" not in digest
    assert "Checked" not in digest


@pytest.mark.parametrize(
    ("checked", "line"),
    [
        (1, "Checked 1 matching indicator. It has no data for this ask."),
        (1_500, "Checked 1,500 matching indicators. None has data for this ask."),
    ],
)
def test_no_data_counts_the_indicators_it_checked_naming_none(checked: int, line: str) -> None:
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "no_observations",
            "category": "absent",
            "elected_count": checked,
        },
    )

    assert line in render_digest(envelope).split("\n\n")


@pytest.mark.parametrize(
    ("gate", "sentence"),
    [
        (
            "no_member_has_data_at_place",
            "but it has no data for the places, providers or recipients this ask names. Check "
            "the role each name plays first, such as a provider named as a recipient, then "
            "search again without them or name others.",
        ),
        (
            "no_member_asserts_bound_properties",
            "but none of its series records the detail this ask names, such as a sector or "
            "a type of flow. Search again without that detail, or name another.",
        ),
        (
            "only_alternate_has_data",
            "but it has no data for this ask; only a different indicator does. Search again "
            "naming another indicator.",
        ),
        (
            "min_countries_5",
            "but its data did not pass a check for this ask. Search again with a different "
            "place, period or indicator.",
        ),
    ],
)
def test_no_data_flagged_match_with_gate_states_the_gate_in_words(gate: str, sentence: str) -> None:
    """The gate code reaches the model as what failed and what to change; dfo-apis'
    "failed quality gate no_member_has_data_at_place" left a model without either."""
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "no_observations",
            "category": "absent",
            "flagged_match": _spec(spec_id="spec_flagged"),
            "gate": gate,
        },
    )

    digest = render_digest(envelope)

    assert f"A same-variable match exists [spec_flagged] {sentence}" in digest.split("\n\n")
    assert gate not in digest
    assert "quality gate" not in digest
    assert "If no wording fits" not in digest


# France as dev Search's flagged match resolved it for "official development assistance
# for biodiversity" with France named as a recipient.
_FRANCE_AS_RECIPIENT = {
    "ref": "country/FRA",
    "label": "France",
    "entity_type": "Country",
    "role": "destination",
    "party_kind": "party",
    "party_class": "official",
}


@pytest.mark.parametrize(
    ("entities", "sentence"),
    [
        (
            [_FRANCE_AS_RECIPIENT],
            "but it has no data for France as a recipient. Check the role each name plays, "
            "such as France as a provider, or search without it.",
        ),
        (
            [
                _FRANCE_AS_RECIPIENT,
                {"ref": "country/DEU", "label": "Germany", "role": "origin"},
            ],
            "but it has no data for France as a recipient and Germany as a provider. Check "
            "the role each name plays, such as France as a provider, or search without them.",
        ),
        (
            [{"ref": "country/KEN", "label": "Kenya", "entity_type": "Country"}],
            "but it has no data for Kenya. Search again without it, or name another place.",
        ),
        # An entity with no label names nothing a model can read.
        (
            [{"ref": "country/FRA", "role": "destination"}],
            "but it has no data for the places, providers or recipients this ask names. Check "
            "the role each name plays first, such as a provider named as a recipient, then "
            "search again without them or name others.",
        ),
    ],
    ids=["recipient", "both-sides", "place", "unlabelled"],
)
def test_the_place_gate_names_each_entity_and_the_role_to_check(
    entities: list[dict[str, Any]], sentence: str
) -> None:
    """France named as a recipient has no biodiversity ODA, though as a provider it has:
    a sentence that only says to drop the names sends the model to an answer with no
    place named, so it names each entity on its side and the side to try."""
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "no_observations",
            "category": "absent",
            "message": (
                'No data for "official development assistance for biodiversity". Try a '
                "different place, time period, or indicator."
            ),
            "gate": "no_member_has_data_at_place",
            "flagged_match": _spec(spec_id="spec_flagged", entities=entities),
            "elected_count": 1,
            "entity_terms": [],
        },
    )

    digest = render_digest(envelope)

    assert f"A same-variable match exists [spec_flagged] {sentence}" in digest.split("\n\n")
    assert "country/" not in digest


def test_no_data_role_incompatible_names_the_role_mismatch_with_no_gate_wording() -> None:
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "role_incompatible",
            "category": "absent",
            "flagged_match": _spec(spec_id="spec_flagged"),
            "gate": None,
        },
    )

    digest = render_digest(envelope)

    assert "spec_flagged" in digest
    assert "declared roles cannot support this request" in digest
    assert "donor/recipient direction" not in digest
    assert "quality gate" not in digest


def test_no_data_qualifier_not_bound_preserves_each_disposition_in_query_order() -> None:
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "qualifier_not_bound",
            "category": "absent",
            "flagged_match": _spec(spec_id="spec_flagged"),
            "gate": None,
            "unbound_qualifiers": [
                {"text": "malaria", "disposition": "unbound"},
                {"text": "untied", "disposition": "no_vocabulary"},
                {"text": 'so-called "tied"', "disposition": "no_vocabulary"},
            ],
        },
    )

    digest = render_digest(envelope)

    # A quote inside the caller's phrase is escaped, so it cannot close the quotation.
    assert '"so-called \\"tied\\"" is not a distinction this data records.' in digest

    assert "spec_flagged" in digest
    assert "does not satisfy every requested qualifier" in digest
    assert 'It shows: "malaria grants from France to Togo, 2015 to 2024"' in digest
    assert "quality gate" not in digest
    assert '"malaria" names a category the search could not apply.' in digest
    assert '"untied" is not a distinction this data records.' in digest
    assert digest.index('"malaria"') < digest.index('"untied"')


@pytest.mark.parametrize(
    ("texts", "named"),
    [
        ([], "every phrase of this ask"),
        (["global"], '"global"'),
        (["HIV", "AIDS", "HIV"], '"HIV" and "AIDS"'),
        (["HIV", "AIDS", "malaria"], '"HIV", "AIDS", and "malaria"'),
    ],
)
def test_no_data_qualifier_not_bound_with_a_flagged_match_is_headed_as_a_refusal(
    texts: list[str], named: str
) -> None:
    """The data exists without the phrase, so the part says search would not
    apply it."""
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "qualifier_not_bound",
            "category": "absent",
            "flagged_match": _spec(spec_id="spec_flagged"),
            "gate": None,
            "unbound_qualifiers": [{"text": text, "disposition": "unbound"} for text in texts],
        },
    )

    digest = render_digest(envelope)

    assert digest.split("\n\n")[0] == (
        f"Search found matching data but could not apply {named} to it, so this part has no answer."
    )


def test_no_data_qualifier_not_bound_without_a_flagged_match_keeps_the_no_data_heading() -> None:
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "qualifier_not_bound",
            "category": "absent",
            "unbound_qualifiers": [{"text": "global", "disposition": "unbound"}],
        },
    )

    assert render_digest(envelope).startswith("Search resolved this ask but found no data.")


def test_no_data_qualifier_not_bound_without_unbound_qualifiers_omits_the_line() -> None:
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "qualifier_not_bound",
            "category": "absent",
            "flagged_match": _spec(spec_id="spec_flagged"),
            "gate": None,
        },
    )

    digest = render_digest(envelope)

    assert "names a category" not in digest
    assert "not a distinction" not in digest


# Digest rendering, unsupported status


def test_unsupported_facet_binding_names_the_field_and_gives_a_concrete_step() -> None:
    envelope = _envelope(
        "unsupported",
        unsupported={
            "code": "facet_binding_unsupported",
            "pointer": "/identity/facets/provenance",
            "detail": "no free-text binding exists for the provenance axis",
            "definition": {"identity": {"facets": {"provenance": {"state": "value", "ref": "x"}}}},
        },
    )

    digest = render_digest(envelope)

    assert "No free-text binding exists for the provenance axis." in digest
    assert "the source field" in digest
    assert "Drop `source` and retry." in digest
    assert "identity/facets/provenance" not in digest
    assert "{" not in digest


def test_unsupported_other_code_with_a_recognised_field_gets_a_generic_step() -> None:
    envelope = _envelope(
        "unsupported",
        unsupported={
            "code": "unit_request_unsupported",
            "pointer": "/identity/facets/unit",
            "detail": "PPP terms are not representable",
            "definition": {"identity": {}},
        },
    )

    digest = render_digest(envelope)

    assert "PPP terms are not representable" in digest
    assert "the unit field" in digest
    assert "Drop the field named `unit` and retry." in digest
    assert "identity/facets/unit" not in digest


def test_unsupported_pointer_resolution_never_raises_on_a_bad_pointer() -> None:
    envelope = _envelope(
        "unsupported",
        unsupported={
            "code": "unit_request_unsupported",
            "pointer": "/does/not/exist",
            "detail": "PPP terms are not representable",
            "definition": {"identity": {}},
        },
    )

    digest = render_digest(envelope)

    assert "PPP terms are not representable" in digest


def test_unsupported_pointer_with_a_trailing_slash_names_no_field() -> None:
    envelope = _envelope(
        "unsupported",
        unsupported={
            "code": "unit_request_unsupported",
            "pointer": "/identity/facets/",
            "detail": "no axis was given",
        },
    )

    digest = render_digest(envelope)

    assert digest == "Not supported: No axis was given."


@pytest.mark.parametrize(
    ("detail", "expected"),
    [
        ("no pointer was given", "Not supported: No pointer was given."),
        # Normalising the detail does not double a trailing stop.
        ("already a full sentence.", "Not supported: Already a full sentence."),
    ],
)
def test_unsupported_with_no_pointer_omits_the_field_sentence(detail: str, expected: str) -> None:
    envelope = _envelope(
        "unsupported", unsupported={"code": "unit_request_unsupported", "detail": detail}
    )

    assert render_digest(envelope) == expected


def test_unsupported_detail_is_normalised_into_a_sentence_with_a_field() -> None:
    envelope = _envelope(
        "unsupported",
        unsupported={
            "code": "unit_request_unsupported",
            "pointer": "/identity/facets/unit",
            "detail": "the requested unit's currency is not carried",
        },
    )

    digest = render_digest(envelope)

    assert "The requested unit's currency is not carried." in digest


def test_unsupported_part_renders_only_caller_input_warnings() -> None:
    part = _part(
        "unsupported",
        warnings=[
            {
                "code": "time_window_defaulted",
                "severity": "info",
                "message": "an unrelated disambiguation note from an earlier step",
            },
            {
                "code": "default_not_declared",
                "severity": "info",
                "message": "The unit fell back to a deployment default",
            },
        ],
        unsupported={
            "code": "facet_binding_unsupported",
            "pointer": "/identity/facets/provenance",
            "detail": "no free-text binding exists for the provenance axis",
        },
    )
    envelope = _envelope("unsupported", parts=[part])

    digest = render_digest(envelope)

    assert "The unit fell back to a deployment default" in digest
    assert "an unrelated disambiguation note from an earlier step" not in digest


def test_no_data_part_keeps_every_warning_regardless_of_code() -> None:
    part = _part(
        "no_data",
        warnings=[
            {
                "code": "time_window_defaulted",
                "severity": "info",
                "message": "A disambiguation note that is not a caller-input code",
            }
        ],
        no_data={"reason": "no_observations", "category": "absent"},
    )
    envelope = _envelope("no_data", parts=[part])

    digest = render_digest(envelope)

    assert "A disambiguation note that is not a caller-input code" in digest


# No observation values ever leak


def test_no_observation_values_leak_from_a_malicious_envelope() -> None:
    malicious_observations = {
        "series": [
            {
                "stat_var": {"ref": "MalariaGrantDisbursements"},
                "entities": [],
                "points": [{"date": "2024", "value": 999999999.0}],
                "total_obs": 1,
            }
        ],
        "total_obs": 1,
        "truncated": False,
    }
    envelope = _envelope(
        "definite",
        spec=_spec(observations=malicious_observations),
    )

    digest = render_digest(envelope)

    assert "999999999" not in digest
    assert "MalariaGrantDisbursements" not in digest


# Skills


def test_skills_render_by_id_and_description_between_the_blocks_and_the_warnings() -> None:
    envelope = _envelope(
        "definite",
        warnings=[{"code": "x", "severity": "warning", "message": "A trailing note"}],
        spec=_with_skills(_spec(), "health-financing"),
    )
    envelope["skills"] = {
        "health-financing": _skill("health-financing", "Health aid purpose codes.")
    }

    digest = render_digest(envelope)

    skills_section = (
        "Skills for these results; load the relevant ones with `get_skill` (argument"
        " `skill_id`) alongside `get_data`, so you have more context before formulating your reply:\n"
        "- health-financing: Health aid purpose codes."
    )
    assert skills_section in digest
    assert digest.index("[spec_1]") < digest.index(skills_section)
    assert digest.index(skills_section) < digest.index("A trailing note")


def test_skills_follow_first_appearance_across_candidates_most_specific_first() -> None:
    envelope = _envelope(
        "candidates",
        candidates={
            "specs": [
                _with_skills(_spec("spec_a"), "malaria", "oda-basics"),
                _with_skills(_spec("spec_b"), "oda-basics", "deflators"),
            ]
        },
    )
    envelope["skills"] = {
        "deflators": _skill("deflators", "d"),
        "oda-basics": _skill("oda-basics", "o"),
        "malaria": _skill("malaria", "m"),
    }

    digest = render_digest(envelope)

    assert "- malaria: m\n- oda-basics: o\n- deflators: d" in digest


def test_skills_named_by_nearest_real_specs_render_on_a_no_data_part() -> None:
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "no_observations",
            "category": "absent",
            "nearest_real": [_with_skills(_spec("spec_near"), "oda-basics")],
        },
    )
    envelope["skills"] = {"oda-basics": _skill("oda-basics", "What counts as ODA.")}

    assert "- oda-basics: What counts as ODA." in render_digest(envelope)


def test_a_skill_no_rendered_spec_names_is_left_out() -> None:
    envelope = _envelope("definite", spec=_with_skills(_spec(), "zeta"))
    envelope["skills"] = {
        "zeta": _skill("zeta", "z"),
        "beta": _skill("beta", "b"),
        "alpha": _skill("alpha", "a"),
    }

    assert render_digest(envelope).endswith("before formulating your reply:\n- zeta: z")
    assert render_answer(envelope)["skills"] == ["zeta"]


def test_a_skill_only_an_unshown_spec_names_is_left_out() -> None:
    """The digest shows two nearby specs and the flagged match, never a third nearby
    spec or an equivalent reading, so their skills are left out of the digest and the
    answer; `common.mcp.skills.ordered_skill_ids`, which Studio reads, keeps them."""
    no_data = {
        "reason": "no_data_in_scope",
        "category": "resolved",
        "nearest_real": [
            _with_skills(_spec(spec_id=f"spec_near{n}"), f"near-{n}") for n in range(3)
        ],
        "flagged_match": _with_skills(_spec(spec_id="spec_flagged"), "flagged"),
        "alternate_match": _with_skills(_spec(spec_id="spec_alt"), "alternate"),
    }
    envelope = _envelope("no_data", no_data=no_data)
    ids = ["near-0", "near-1", "near-2", "flagged", "alternate"]
    envelope["skills"] = {skill_id: _skill(skill_id, "x") for skill_id in ids}

    assert render_answer(envelope)["skills"] == ["near-0", "near-1", "flagged"]
    digest = render_digest(envelope)
    assert "- near-1: x" in digest and "- flagged: x" in digest
    assert "near-2" not in digest and "alternate" not in digest
    assert ordered_skill_ids(envelope) == ids


@pytest.mark.parametrize("count", [6, 7])
def test_every_skill_the_shown_specs_name_is_listed(count: int) -> None:
    """The skills a shown spec names are the whole relevant list, so none is cut."""
    skill_ids = [f"skill-{index}" for index in range(count)]
    envelope = _envelope("definite", spec=_with_skills(_spec(), *skill_ids))
    envelope["skills"] = {skill_id: _skill(skill_id, "x") for skill_id in skill_ids}

    digest = render_digest(envelope)

    assert digest.endswith(f"- skill-{count - 1}: x")
    assert all(f"- {skill_id}: x" in digest for skill_id in skill_ids)
    assert "more skill" not in digest


def test_a_skill_description_renders_on_one_line_cut_at_160_characters() -> None:
    description = "Line one of the description.\n\n  " + "word " * 60
    envelope = _envelope("definite", spec=_with_skills(_spec(), "long"))
    envelope["skills"] = {"long": _skill("long", description)}

    line = next(line for line in render_digest(envelope).splitlines() if line.startswith("- long"))

    rendered = line.removeprefix("- long: ")
    assert len(rendered) <= 160
    assert rendered.startswith("Line one of the description. word word")
    assert rendered.endswith("…")


def test_an_empty_or_absent_skills_map_renders_no_skills_section() -> None:
    absent = _envelope("definite", spec=_spec())
    empty = {**absent, "skills": {}}

    assert render_digest(absent) == render_digest(empty)
    assert "Skills for these results" not in render_digest(empty)


# The resolve answer's kinds: a catalogue or declined answer carries no parts


def _kind_envelope(kind: str, **fields: Any) -> dict[str, Any]:
    """A `catalogue` or `declined` answer as `POST /api/search/resolve` serves it after
    the resolve door: `kind`, `scope`, and for `declined` a `reason`; no parts."""
    return {
        "schema_version": 1,
        "kind": kind,
        "query_echo": {"entry_path": "raw_text", "extract_skipped": False},
        "diagnostics": {"engine_build": "test", "trace_id": "trace-1", "warnings": []},
        "scope": {},
        **fields,
    }


def test_a_catalogue_answer_states_searchs_reading_and_points_at_sources() -> None:
    text = render_digest(_kind_envelope("catalogue"))

    assert text == (
        "Search read this question as asking what data DFO holds, so it resolved no parts. "
        "The `sources` tool lists what DFO holds and documents each dataset."
    )


_KENYA_CENSUS = {
    "ref": "dc/d/OpenDataForAfrica_KenyaCensus",
    "label": "Kenya Census",
    "kind": "dataset",
}
_KNBS = {"ref": "dc/s/KenyaNationalBureauOfStatistics", "label": "KNBS", "kind": "source"}
_CENSUS_DOC = "# Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus]\n\nCoverage: 2009-2019."
_KNBS_DATASETS = "# Datasets DFO holds from KNBS [dc/s/KenyaNationalBureauOfStatistics]"
_POINTER = "The `sources` tool lists what DFO holds and documents each dataset."


@pytest.mark.parametrize(
    ("sources", "documents", "expected"),
    [
        pytest.param(
            [_KENYA_CENSUS, _KNBS, _KENYA_CENSUS],
            {_KENYA_CENSUS["ref"]: _CENSUS_DOC, _KNBS["ref"]: _KNBS_DATASETS},
            [
                "DFO holds Kenya Census, data from KNBS. Search read the question as asking "
                "what it holds from them, so it resolved no parts.",
                _CENSUS_DOC,
                _KNBS_DATASETS,
                _POINTER,
            ],
            id="each-read-once",
        ),
        pytest.param(
            [_KENYA_CENSUS, _KNBS],
            {},
            [
                "Search read the question as asking what DFO holds from them, so it "
                "resolved no parts.",
                "Could not be read just now, so whether DFO holds them is unknown: the "
                "documentation of Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus]; the "
                f"datasets listed under KNBS [dc/s/KenyaNationalBureauOfStatistics]. {_POINTER}",
            ],
            id="reads-failed-hold-nothing",
        ),
        pytest.param(
            [_KENYA_CENSUS, _KNBS],
            {_KENYA_CENSUS["ref"]: _CENSUS_DOC},
            [
                "DFO holds Kenya Census. Search read the question as asking what it holds "
                "from them, so it resolved no parts.",
                _CENSUS_DOC,
                "Could not be read just now, so whether DFO holds it is unknown: the "
                f"datasets listed under KNBS [dc/s/KenyaNationalBureauOfStatistics]. {_POINTER}",
            ],
            id="failed-catalogue-read-does-not-hold-the-publisher",
        ),
        pytest.param(
            [{"ref": _KENYA_CENSUS["ref"], "label": "Kenya Census"}],
            {_KENYA_CENSUS["ref"]: _CENSUS_DOC},
            [
                "Search read the question as asking what DFO holds from it, so it resolved "
                "no parts.",
                "Could not be read just now, so whether DFO holds it is unknown: Kenya Census "
                f"[dc/d/OpenDataForAfrica_KenyaCensus]. {_POINTER}",
            ],
            id="no-kind-is-unread",
        ),
        pytest.param(
            [_KENYA_CENSUS, _KNBS],
            {_KENYA_CENSUS["ref"]: _CENSUS_DOC, _KNBS["ref"]: ""},
            [
                "DFO holds Kenya Census. Search read the question as asking "
                "what it holds from them, so it resolved no parts.",
                _CENSUS_DOC,
                "The catalogue groups no datasets under KNBS "
                "[dc/s/KenyaNationalBureauOfStatistics]; DFO may hold its data through "
                f"another publisher. {_POINTER}",
            ],
            id="unlisted-publisher-is-not-held-and-not-unread",
        ),
        pytest.param(
            [_KNBS],
            {_KNBS["ref"]: ""},
            [
                "Search read the question as asking what DFO holds from it, so it resolved "
                "no parts.",
                "The catalogue groups no datasets under KNBS "
                "[dc/s/KenyaNationalBureauOfStatistics]; DFO may hold its data through "
                f"another publisher. {_POINTER}",
            ],
            id="only-an-unlisted-publisher",
        ),
    ],
)
def test_a_catalogue_answer_says_dfo_holds_each_named_source_and_what_was_read(
    sources: list[dict[str, str]], documents: dict[str, str], expected: list[str]
) -> None:
    """A dataset carries its documentation and a publisher its datasets; a source
    nothing was read for is named as unread, apart from a publisher that was read."""
    envelope = _kind_envelope("catalogue", scope={"sources": sources})

    assert render_digest(envelope, documents=documents) == "\n\n".join(expected)


@pytest.mark.parametrize(
    ("code", "sentence"),
    [
        (
            "node_not_held",
            "Could not be read (node_not_held), so whether DFO holds it "
            "is unknown: the documentation of Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus].",
        ),
        (
            "request_invalid",
            "The documentation read refused as an invalid request, so whether DFO holds "
            "it is unknown: the documentation of Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus].",
        ),
        (
            NOT_READABLE,
            "Not read, not a source the documentation read accepts, so whether DFO holds "
            "it is unknown: the documentation of Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus].",
        ),
    ],
)
def test_a_source_the_graph_refused_is_not_called_held_or_retryable(
    code: str, sentence: str
) -> None:
    envelope = _kind_envelope("catalogue", scope={"sources": [_KENYA_CENSUS, _KNBS]})

    text = render_digest(
        envelope,
        documents={_KNBS["ref"]: _KNBS_DATASETS},
        refused={_KENYA_CENSUS["ref"]: code},
    )

    assert text == "\n\n".join(
        [
            "DFO holds data from KNBS. Search read the question as asking "
            "what it holds from them, so it resolved no parts.",
            _KNBS_DATASETS,
            f"{sentence} {_POINTER}",
        ]
    )
    assert "holds no" not in text
    assert "no such source" not in text


@pytest.mark.parametrize(
    ("code", "sentence"),
    [
        (
            "capability_unavailable",
            "Unavailable on this deployment, so whether DFO holds it is unknown: the "
            "documentation of Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus].",
        ),
        (
            "upstream_error",
            "Could not be read (upstream_error), so whether DFO holds it is unknown: the "
            "documentation of Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus].",
        ),
    ],
)
def test_a_source_whose_read_failed_for_good_is_unknown_and_not_retryable(
    code: str, sentence: str
) -> None:
    envelope = _kind_envelope("catalogue", scope={"sources": [_KENYA_CENSUS]})

    text = render_digest(envelope, refused={_KENYA_CENSUS["ref"]: code})

    assert text == "\n\n".join(
        [
            "Search read the question as asking what DFO holds from it, so it resolved no parts.",
            f"{sentence} {_POINTER}",
        ]
    )


def test_a_catalogue_answer_reads_and_renders_at_most_the_named_source_cap() -> None:
    sources = [
        {"ref": f"dc/d/Set{n}", "label": f"Set {n}", "kind": "dataset"}
        for n in range(MAX_NAMED_SOURCES + 2)
    ]
    documents = {source["ref"]: f"# {source['label']}" for source in sources}
    envelope = _kind_envelope("catalogue", scope={"sources": sources})

    blocks = render_digest(envelope, documents=documents).split("\n\n")

    held = ", ".join(f"Set {n}" for n in range(MAX_NAMED_SOURCES))
    assert blocks[0].startswith(f"DFO holds {held}. ")
    assert blocks[1:-1] == [f"# Set {n}" for n in range(MAX_NAMED_SOURCES)]
    # Every shown read succeeded; the unread rest is named before the pointer.
    assert blocks[-1] == (
        "The question also named Set 8 [dc/d/Set8] and Set 9 [dc/d/Set9], not read here, "
        f"so whether DFO holds them is unknown. {_POINTER}"
    )


def test_a_declined_answer_names_every_source_the_question_named() -> None:
    sources = [
        {"ref": f"dc/d/Set{n}", "label": f"Set {n}", "kind": "dataset"}
        for n in range(MAX_NAMED_SOURCES + 3)
    ]
    envelope = _kind_envelope("declined", reason="out_of_scope", scope={"sources": sources})

    named = ", ".join(f"Set {n}" for n in range(MAX_NAMED_SOURCES + 3))
    assert render_digest(envelope).endswith(f" It named {named}.")


def test_a_catalogue_answers_structured_scope_names_each_source_with_its_kind() -> None:
    envelope = _kind_envelope("catalogue", scope={"sources": [_KENYA_CENSUS, _KNBS]})

    assert render_answer(envelope)["scope"] == {"sources": [_KENYA_CENSUS, _KNBS]}


def test_a_catalogue_answer_names_the_confirmed_country() -> None:
    envelope = _kind_envelope(
        "catalogue", scope={"place": {"ref": "country/KEN", "label": "Kenya"}}
    )

    text = render_digest(envelope)

    assert "so it resolved no parts. It named Kenya. The `sources` tool" in text
    assert render_answer(envelope) == {
        "kind": "catalogue",
        "status": None,
        "parts": [],
        "scope": {"place": {"ref": "country/KEN", "label": "Kenya"}},
    }


def test_a_declined_answer_states_its_reason_in_plain_words() -> None:
    out_of_scope = _kind_envelope("declined", reason="out_of_scope")
    judgement = _kind_envelope("declined", reason="requires_analysis")

    assert render_digest(out_of_scope) == (
        "Search declined this question: it is not about data DFO holds; it resolved no parts."
    )
    assert render_digest(judgement) == (
        "Search declined this question: it asks for a judgement and names no data to show; "
        "it resolved no parts."
    )
    assert render_answer(out_of_scope) == {
        "kind": "declined",
        "status": None,
        "parts": [],
        "reason": "out_of_scope",
    }


def test_a_declined_answer_names_the_sources_its_scope_names() -> None:
    envelope = _kind_envelope(
        "declined",
        reason="requires_analysis",
        scope={"place": {"ref": "country/KEN", "label": "Kenya"}, "sources": [_KNBS]},
    )

    assert render_digest(envelope, documents={_KNBS["ref"]: _KNBS_DATASETS}) == (
        "Search declined this question: it asks for a judgement and names no data to show; "
        "it resolved no parts. It named Kenya, KNBS."
    )
    assert render_answer(envelope)["scope"]["sources"] == [_KNBS]


def test_a_declined_answer_keeps_the_diagnostics_warnings_as_its_trailer() -> None:
    envelope = _kind_envelope("declined", reason="out_of_scope")
    envelope["diagnostics"]["warnings"] = [{"code": "slow", "message": "Extract ran slowly."}]

    text = render_digest(envelope)

    assert text.endswith("it resolved no parts.\n\nExtract ran slowly.")
    assert render_answer(envelope)["warnings"] == [
        {"code": "slow", "message": "Extract ran slowly."}
    ]


def test_a_kind_this_service_does_not_know_names_itself() -> None:
    assert render_digest(_kind_envelope("forecast")) == (
        "Search answered with kind 'forecast', which this service does not know; it carries no parts."
    )


def test_a_resolution_answer_renders_its_parts_as_before_and_states_its_kind() -> None:
    envelope = _envelope("definite", spec=_spec())
    without_kind = render_answer(envelope)
    envelope["kind"] = "resolution"

    with_kind = render_answer(envelope)

    assert "kind" not in without_kind
    assert with_kind == {**without_kind, "kind": "resolution"}
    assert render_digest(envelope) == render_digest(
        {k: v for k, v in envelope.items() if k != "kind"}
    )


# Digest rendering, sources the ask named

_IDS = "provenance/WorldBankInternationalDebtStatistics"
_CRS = "provenance/OECDCreditorReportingSystem"
_TIME_HINT = {
    "code": "time_window_defaulted",
    "severity": "warn",
    "message": "No time_text was given; the answer was resolved across every period with data.",
}


def _restatement(*sources: dict[str, Any]) -> dict[str, Any]:
    return {"variable_text": "debt service", "entities": [], "sources": list(sources)}


def test_a_named_source_reads_as_asked_for_with_the_label_the_spec_gives() -> None:
    spec = _spec(
        facets={"provenance": {"ref": _IDS, "label": "World Bank IDS", "basis": "fallback"}}
    )
    source = {"text": "IDS", "ref": _IDS, "polarity": "include"}

    digest = render_digest(_envelope("definite", spec=spec, restatement=_restatement(source)))

    assert f'Sources: asked for "IDS", read as World Bank IDS ({_IDS}).' in digest


def test_an_excluded_source_reads_as_excluded_with_its_ref_when_the_spec_has_no_label() -> None:
    spec = _spec(facets={"provenance": {"ref": "provenance/OECDDAC2A", "label": "OECD DAC2A"}})
    source = {"text": "CRS", "ref": _CRS, "polarity": "exclude"}

    digest = render_digest(_envelope("definite", spec=spec, restatement=_restatement(source)))

    assert f'Sources: excluded "CRS", read as {_CRS}.' in digest
    assert "asked for" not in digest


def test_a_source_label_comes_from_the_facet_options_too() -> None:
    options = [
        {"axis": "provenance", "options": [_facet_option(_CRS, "OECD Creditor Reporting System")]}
    ]
    source = {"text": "CRS", "ref": _CRS, "polarity": "exclude"}

    digest = render_digest(
        _envelope("definite", spec=_spec(facet_options=options), restatement=_restatement(source))
    )

    assert f'excluded "CRS", read as OECD Creditor Reporting System ({_CRS})' in digest


def test_several_sources_share_one_line() -> None:
    sources = [
        {"text": "IDS", "ref": _IDS, "polarity": "include"},
        {"text": "CRS", "ref": _CRS, "polarity": "exclude"},
    ]

    digest = render_digest(_envelope("definite", spec=_spec(), restatement=_restatement(*sources)))

    (line,) = [line for line in digest.splitlines() if line.startswith("Sources:")]
    assert line == f'Sources: asked for "IDS", read as {_IDS} · excluded "CRS", read as {_CRS}.'


def test_a_part_that_named_no_source_gets_no_sources_line() -> None:
    digest = render_digest(_envelope("definite", spec=_spec(), restatement=_restatement()))

    assert "Sources:" not in digest


# Digest rendering, source refusals

_UNRESOLVED_SOURCE = {
    "reason": "source_not_resolved",
    "category": "unresolved",
    "message": 'Could not match "XYZ statistics" to a data source. Try a publisher or '
    "dataset name, or leave the source out.",
    "source_terms": ["XYZ statistics"],
    "ambiguous_sources": [],
}


def _refused(no_data: dict[str, Any], **part_fields: Any) -> dict[str, Any]:
    """An envelope whose one `no_data` part carries `part_fields` (its own warnings, restatement)."""
    return _envelope("no_data", parts=[_part("no_data", no_data=no_data, **part_fields)])


def test_a_source_not_resolved_refusal_drops_the_defaulted_time_window_hint() -> None:
    digest = render_digest(
        _refused(
            _UNRESOLVED_SOURCE,
            warnings=[_TIME_HINT],
            restatement=_restatement({"text": "XYZ statistics", "polarity": "include"}),
        )
    )

    assert "time_text" not in digest
    assert 'Could not match "XYZ statistics" to a data source.' in digest
    assert 'Sources: asked for "XYZ statistics".' in digest


def test_an_entity_not_resolved_refusal_drops_the_defaulted_time_window_hint_too() -> None:
    digest = render_digest(
        _refused({"reason": "entity_not_resolved", "category": "unresolved"}, warnings=[_TIME_HINT])
    )

    assert "time_text" not in digest


def test_a_refusal_keeps_the_warnings_about_the_callers_input() -> None:
    warning = {
        "code": "time_text_not_parsed",
        "message": "The time_text 'sometime' was not parsed.",
    }

    digest = render_digest(_refused(_UNRESOLVED_SOURCE, warnings=[_TIME_HINT, warning]))

    assert warning["message"] in digest


def test_data_that_resolved_keeps_the_defaulted_time_window_hint() -> None:
    digest = render_digest(
        _envelope("definite", parts=[_part("definite", spec=_spec(), warnings=[_TIME_HINT])])
    )

    assert _TIME_HINT["message"] in digest


def test_a_source_ambiguous_refusal_lists_each_candidate_with_its_ref_and_kind() -> None:
    candidates = [
        {"ref": "dc/s/A", "label": "Source A", "kind": "source"},
        {"ref": "dc/d/B", "label": "Dataset B", "kind": "dataset"},
        {"ref": "provenance/C", "label": "Table C", "kind": "provenance"},
    ]
    no_data = {
        "reason": "source_ambiguous",
        "category": "unresolved",
        "message": '"ambiguous" matches more than one source. Name one of them.',
        "source_terms": ["ambiguous"],
        "ambiguous_sources": [{"text": "ambiguous", "candidates": candidates}],
    }

    digest = render_digest(_refused(no_data, warnings=[_TIME_HINT]))

    assert (
        '"ambiguous" could mean: Source A (dc/s/A, source); Dataset B (dc/d/B, dataset); '
        "Table C (provenance/C, provenance)."
    ) in digest
    assert "time_text" not in digest


def test_ambiguous_source_candidates_past_the_cap_are_counted() -> None:
    candidates = [{"ref": f"dc/s/{n}", "label": f"Source {n}", "kind": "source"} for n in range(8)]
    no_data = {
        "reason": "source_ambiguous",
        "category": "unresolved",
        "ambiguous_sources": [{"text": "s", "candidates": candidates}],
    }

    digest = render_digest(_envelope("no_data", no_data=no_data))

    assert '"s" could mean any of 8 sources. Ask the user to name it more precisely' in digest
    assert "Source 0" not in digest


_IDS_REF = "provenance/WorldBankInternationalDebtStatistics"


@pytest.mark.parametrize(
    ("facets", "line"),
    [
        (
            {"provenance": {"ref": _IDS_REF, "label": "World Bank IDS"}},
            "Source codes: World Bank IDS DT.TDS.DEGG.CD, DT.TDS.DEGG.KD.",
        ),
        (
            {"provenance": {"ref": "provenance/OECDDAC1", "label": "OECD DAC1"}},
            "Source codes: DT.TDS.DEGG.CD, DT.TDS.DEGG.KD.",
        ),
        ({}, "Source codes: DT.TDS.DEGG.CD, DT.TDS.DEGG.KD."),
    ],
    ids=["named", "other-source-bound", "no-source-bound"],
)
def test_the_measure_line_names_the_family_source_codes(facets: dict[str, Any], line: str) -> None:
    spec = _spec(member_count=2, facets=facets)
    spec["resolved"]["stat_vars"]["source_codes"] = [
        {"provenance": _IDS_REF, "code": "DT.TDS.DEGG.CD"},
        {"provenance": _IDS_REF, "code": "DT.TDS.DEGG.KD"},
    ]

    assert line in render_digest(_envelope("definite", spec=spec)).splitlines()


def test_a_spec_with_no_source_codes_states_none() -> None:
    assert "Source codes" not in render_digest(_envelope("definite", spec=_spec(member_count=2)))


def _discarded(place: str) -> dict[str, Any]:
    return {
        "code": "direction_discarded",
        "severity": "warn",
        "message": f"{place} was named as the recipient; this shape reports the place as its "
        "own subject, so the direction was dropped.",
    }


@pytest.mark.parametrize(
    ("count", "departed", "said"),
    [
        pytest.param(
            2,
            True,
            "P0 and P1 were each named with a direction; this reading reports each place as "
            "its own subject, so the directions were dropped.",
            id="two-named",
        ),
        pytest.param(9, True, "9 places were each named with a direction;", id="nine-counted"),
        pytest.param(2, False, None, id="no-departures-as-sent"),
        pytest.param(1, True, None, id="one-as-sent"),
    ],
)
def test_direction_discarded_warnings_read_as_one_line_naming_the_places(
    count: int, departed: bool, said: str | None
) -> None:
    """Search raises `direction_discarded` once per place; the digest states it once,
    naming the places from the part's departures whole up to 8, else counting them."""
    places = [f"P{n}" for n in range(count)]
    departures = (
        [
            {"code": "direction_discarded", "asked": place, "text": f"You named {place}."}
            for place in places
        ]
        if departed
        else []
    )
    part = _part(
        "definite",
        spec=_spec(),
        warnings=[_discarded(place) for place in places],
        departures=departures,
    )

    digest = render_digest(_envelope("definite", parts=[part]))

    if said is None:
        assert all(_discarded(place)["message"] in digest for place in places)
    else:
        assert said in digest
        assert digest.count("direction") == 2
        assert "P0 was named" not in digest


@pytest.mark.parametrize(
    "scoped",
    [
        pytest.param({"spec_id": "spec_1"}, id="the-blocks-own-spec"),
        pytest.param({}, id="no-spec"),
    ],
)
@pytest.mark.parametrize("sent", ["Same.", "same."])
def test_a_warning_that_concerns_the_block_itself_prints_bare(
    scoped: dict[str, str], sent: str
) -> None:
    """A warning one copy of which names the block's own spec, or no spec, concerns the
    block itself, so it prints bare and never as another spec's alone, however Search
    cased it."""
    warning = {"code": "role_scope_defaulted", "severity": "warn", "message": sent}
    part = _part(
        "definite",
        spec=_spec(),
        warnings=[{**warning, **scoped}, {**warning, "spec_id": "spec_b"}],
    )

    digest = render_digest(_envelope("definite", parts=[part]))

    assert digest.count("Same.") == 1
    assert "] Same." not in digest


def test_a_warning_repeated_across_specs_reads_once_naming_each_spec() -> None:
    """A warning Search repeats per spec prints once, led by every spec it concerns."""
    warning = {"code": "role_scope_defaulted", "severity": "warn", "message": "Same."}
    part = _part(
        "candidates",
        candidates={
            "ordering": "intent_rank",
            "max_candidates": 6,
            "specs": [_spec(spec_id="spec_a"), _spec(spec_id="spec_b")],
        },
        warnings=[{**warning, "spec_id": "spec_a"}, {**warning, "spec_id": "spec_b"}],
    )

    digest = render_digest(_envelope("candidates", parts=[part]))

    assert digest.count("Same.") == 1
    assert "[spec_a, spec_b] Same." in digest
