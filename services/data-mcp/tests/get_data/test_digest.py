"""Tests for `data_mcp.get_data.digest`: the split line, source line and note budgets a
stored version's digest is composed from."""

from __future__ import annotations

from typing import Any

import pytest
from data_mcp.get_data.digest import (
    NOTE_CHAR_BUDGET,
    NOTE_ITEM_BUDGET,
    budgeted_notes,
    citation_line,
    split_coverage_warnings,
    split_line,
)
from data_mcp.get_data.manifest import CitationModel, CoverageModel, WarningModel


def _coverage(*dimensions: dict[str, Any]) -> CoverageModel:
    return CoverageModel.model_validate({"rows": 100, "dimensions": list(dimensions)})


def _warnings(count: int, *, codes: tuple[str, ...], length: int = 0) -> list[WarningModel]:
    """`count` distinct warnings taking `codes` in turn, each message padded to `length`."""
    return [
        WarningModel(
            code=codes[i % len(codes)], severity="warn", message=f"Warning {i}.".ljust(length, "x")
        )
        for i in range(count)
    ]


@pytest.mark.parametrize(
    ("dimensions", "measures", "split"),
    [
        pytest.param(
            [
                {"count": 29, "label": "financingProvider", "axis": "origin"},
                {"count": 1, "label": "financingRecipient", "axis": "destination"},
                {"count": 1, "label": "years"},
            ],
            1,
            "The data is split by 29 providers, and 161 combinations have data.",
            id="a-varying-role",
        ),
        pytest.param(
            [
                {"count": 29, "label": "financingProvider", "axis": "origin"},
                {"count": 1, "label": "years"},
            ],
            4,
            "The data is split by 29 providers and 4 measures, and 161 combinations have data.",
            id="a-varying-role-and-several-measures",
        ),
        pytest.param(
            [{"count": 1, "label": "financingRecipient"}, {"count": 1, "label": "years"}],
            1,
            "161 combinations have data.",
            id="no-split-known",
        ),
        pytest.param(
            [{"count": 161, "label": "financingProvider", "axis": "origin"}],
            1,
            None,
            id="one-role-accounts-for-every-series",
        ),
        pytest.param(
            [{"count": 1, "label": "financingProvider"}],
            161,
            "The data is split by 161 measures.",
            id="measures-account-for-every-series",
        ),
    ],
)
def test_a_frame_too_wide_to_list_states_what_it_is_split_by(
    dimensions: list[dict[str, Any]], measures: int, split: str | None
) -> None:
    assert split_line(_coverage(*dimensions), series_count=161, measures=measures) == split


@pytest.mark.parametrize(
    ("text", "sources", "line"),
    [
        ("OECD DAC2a", [], "Source: OECD DAC2a."),
        ("", [{"ref": "OECD_DAC2A", "label": "OECD DAC table 2a"}], "Source: OECD DAC table 2a."),
        (
            "OECD DAC2a",
            [{"ref": "OECD_DAC2A", "label": "OECD DAC table 2a"}],
            "Source: OECD DAC2a (OECD DAC table 2a).",
        ),
        (
            "OECD DAC2a",
            [{"ref": f"SRC{i}", "label": f"Source {i}"} for i in range(8)],
            "Source: OECD DAC2a (8 sources).",
        ),
    ],
    ids=["no-sources", "no-text", "text-and-source", "sources-past-the-cap"],
)
def test_the_source_line_names_the_text_and_the_sources_within_the_cap(
    text: str, sources: list[dict[str, Any]], line: str
) -> None:
    citation = CitationModel.model_validate({"text": text, "sources": sources})

    assert citation_line(citation) == line


def test_coverage_warnings_are_split_from_the_rest() -> None:
    warnings = [
        WarningModel(code="coverage_below_scope", severity="warn", message="Short."),
        WarningModel(code="slot_defaulted", severity="info", message="Defaulted."),
    ]

    coverage, other = split_coverage_warnings(warnings)

    assert [w.code for w in coverage] == ["coverage_below_scope"]
    assert [w.code for w in other] == ["slot_defaulted"]


def test_hundreds_of_warnings_print_up_to_the_item_budget_and_count_the_rest() -> None:
    warnings = _warnings(
        300, codes=("date_coverage_partial", "date_coverage_partial", "slot_defaulted")
    )

    notes = budgeted_notes(coverage=[], caveats=[], summed=[], other=warnings)

    assert notes.other == [f"Warning {i}." for i in range(NOTE_ITEM_BUDGET)]
    assert notes.rest == f"And {300 - NOTE_ITEM_BUDGET} more warnings."


def test_the_gravest_warnings_print_where_not_all_fit() -> None:
    warnings = _warnings(NOTE_ITEM_BUDGET + 1, codes=("slot_defaulted",))
    warnings[0] = warnings[0].model_copy(update={"severity": "info"})
    warnings[-1] = warnings[-1].model_copy(update={"severity": "degraded"})

    notes = budgeted_notes(coverage=warnings[:1], caveats=[], summed=[], other=warnings[1:])

    assert notes.coverage == []
    assert notes.other == [warning.message for warning in warnings[1:]]
    assert notes.rest == "And 1 more warning."


def test_a_warning_too_long_to_print_hides_no_other() -> None:
    long = WarningModel(
        code="unit_not_as_stated", severity="degraded", message="x" * (NOTE_CHAR_BUDGET + 1)
    )

    notes = budgeted_notes(
        coverage=[], caveats=["Short."], summed=[], other=[long, *_warnings(1, codes=("a",))]
    )

    assert (notes.caveats, notes.other) == (["Short."], ["Warning 0."])
    assert notes.rest == "And 1 more warning."


def test_long_warnings_print_up_to_the_character_budget_and_count_the_rest() -> None:
    length = NOTE_CHAR_BUDGET // 3 + 1

    notes = budgeted_notes(
        coverage=[],
        caveats=[],
        summed=[],
        other=_warnings(5, codes=("slot_defaulted",), length=length),
    )

    assert [len(note) for note in notes.other] == [length, length]
    assert notes.rest == "And 3 more warnings."


def test_caveats_share_the_budget_and_are_counted_as_caveats_past_it() -> None:
    caveats = [f"Caveat {i}." for i in range(NOTE_ITEM_BUDGET + 2)]

    notes = budgeted_notes(
        coverage=[],
        caveats=caveats,
        summed=[],
        other=_warnings(3, codes=("slot_defaulted",)),
    )

    assert notes.caveats == caveats[:NOTE_ITEM_BUDGET]
    assert notes.other == []
    assert notes.rest == "And 3 more warnings and 2 more caveats."


def test_a_warning_repeated_word_for_word_prints_once() -> None:
    warning = WarningModel(code="time_window_defaulted", severity="info", message="Defaulted.")

    notes = budgeted_notes(
        coverage=[], caveats=[], summed=[], other=[warning.model_copy() for _ in range(12)]
    )

    assert notes.other == ["Defaulted."]
    assert notes.rest is None
