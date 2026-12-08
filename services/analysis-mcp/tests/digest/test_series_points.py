"""A per-period list cut to its largest entries prints its series from the points the
summary states (`series_points`): the first, the latest, the lowest and the highest
entry of each series, read from the whole list. Each case is a vector of spec-kit's
`analysis-summary` rule, whose full result holds the whole list the digest is checked
against."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from analysis_mcp.digest.header import render_summary_digest
from analysis_mcp.summary.checks import VerbSummary
from dfo_client_contract import rule

_VECTORS: Mapping[str, Mapping[str, Any]] = {
    vector["name"]: vector for vector in rule("analysis-summary")["vectors"]
}

# Each kind's per-period list, its measure and the count of the whole list.
_LISTS = {
    "aggregate": ("group_summaries", "value", "group_summary_count"),
    "compare": ("period_comparisons", "delta", "period_comparison_count"),
    "sum_of": ("period_sums", "value", "period_sum_count"),
    "quotient_of": ("period_quotients", "quotient", "period_quotient_count"),
    "share_of": ("period_shares", "percent", "period_share_count"),
    "paired": ("cells", "value", "cell_count"),
}

# "first US$1,000 (1900)", or "first US$100 in 1990 (dcid:R01 ...)" in a compare's lines.
_POINT = re.compile(r"\b(first|latest|lowest|highest) [^()]*?(?: in ([\d-]+)|\(([\d-]+)\))")

type _Series = dict[str, str]


def _kind(vector: Mapping[str, Any]) -> str:
    return "paired" if "cells" in vector["full"]["result"] else vector["full"]["verb"]


def _whole_series(vector: Mapping[str, Any]) -> list[_Series]:
    """The periods of each series' first, latest, lowest and highest entry, read from
    the vector's whole list, keys in the order they first appear, an extreme that ties
    going to the earliest period."""
    listed, measure, _ = _LISTS[_kind(vector)]
    by_key: dict[str, list[tuple[str, float]]] = {}
    for entry in vector["full"]["result"][listed]:
        if "group_key" in entry:
            pairs = entry["group_key"]
            period = next(cell for column, cell in pairs if column == "time_period")
            key = repr([pair for pair in pairs if pair[0] != "time_period"])
        else:
            period, key = entry["time_period"], repr(entry.get("key", []))
        by_key.setdefault(key, []).append((period, entry[measure]))
    return [
        {
            "first": min(cells)[0],
            "latest": max(cells)[0],
            "lowest": min(cells, key=lambda cell: (cell[1], cell[0]))[0],
            "highest": min(cells, key=lambda cell: (-cell[1], cell[0]))[0],
        }
        for cells in by_key.values()
    ]


def _printed_series(lines: Sequence[str]) -> list[_Series]:
    """The periods each digest line names beside its first, latest, lowest and highest
    figure, for each line naming all four; a compare's summary spans three lines."""
    text = "\n".join(lines)
    series = []
    for chunk in re.split(r"\n(?=  \S[^\n]*: first )", text):
        named = {
            word: in_period or bracketed for word, in_period, bracketed in _POINT.findall(chunk)
        }
        if set(named) == {"first", "latest", "lowest", "highest"}:
            series.append(named)
    return series


def _digest(summary: Mapping[str, Any]) -> list[str]:
    return render_summary_digest(VerbSummary.parse(summary)).splitlines()


def _without_points(name: str) -> dict[str, Any]:
    summary = copy.deepcopy(_VECTORS[name]["bounded"])
    del summary["bounded"]["series_points"]
    return summary


_UNKEYED = (
    "aggregate-by-year",
    "aggregate-by-year-long",
    "aggregate-by-year-ties",
    "compare",
    "compare-daily",
    "sum-of",
    "sum-of-long",
    "quotient-of-unkeyed",
    "quotient-of-unkeyed-long",
)

# An un-keyed share_of prints its first and latest share as lines of their own, beside
# the part and the whole.
_UNKEYED_SHARES = ("share-of-unkeyed", "share-of-unkeyed-long")

_KEYED = (
    "aggregate-by-reporter-and-year",
    "quotient-of-keyed-series",
    "share-of-keyed-monthly",
    "paired-compare-series",
)


@pytest.mark.parametrize("name", _UNKEYED)
def test_a_cut_series_prints_its_whole_lists_first_latest_lowest_and_highest(name: str) -> None:
    vector = _VECTORS[name]
    listed, _, count = _LISTS[_kind(vector)]
    bounded = vector["bounded"]["bounded"]
    assert len(bounded[listed]) < bounded[count]

    assert _printed_series(_digest(vector["bounded"])) == _whole_series(vector)


@pytest.mark.parametrize("name", _KEYED)
def test_a_cut_keyed_series_prints_one_line_per_key(name: str) -> None:
    vector = _VECTORS[name]
    whole = _whole_series(vector)
    assert len(whole) > 1

    assert _printed_series(_digest(vector["bounded"])) == whole


@pytest.mark.parametrize("name", [*_UNKEYED, *_UNKEYED_SHARES, *_KEYED])
def test_a_cut_list_without_series_points_prints_no_series(name: str) -> None:
    """A dfo-apis that predates series points states none, and the digest of a cut list
    picks no extreme from the part of it the summary shows."""
    assert _printed_series(_digest(_without_points(name))) == []


def test_a_keyed_list_past_the_key_cap_prints_no_series() -> None:
    assert (
        _printed_series(_digest(_VECTORS["aggregate-by-reporter-and-year-wide"]["bounded"])) == []
    )


def test_a_whole_list_prints_as_it_does_without_series_points() -> None:
    name = "compare-one-period"

    assert _digest(_VECTORS[name]["bounded"]) == _digest(_without_points(name))


def test_a_cut_period_aggregate_states_its_series_before_its_count() -> None:
    assert _digest(_VECTORS["aggregate-by-year-long"]["bounded"]) == [
        "Mean by period, 1900 to 2019: first US$1,000 (1900), latest US$1,473 (2019), "
        "lowest US$739 (2017), highest US$2,101 (1903); change +US$473 (+47.3%).",
        "120 means, by period. top_n ranks them and chart draws them.",
    ]


@pytest.mark.parametrize(
    ("name", "lines"),
    [
        (
            "share-of-unkeyed",
            [
                "  1990: 0.100%, US$1.00 of US$1,000",
                "  2029: 0.100%, US$1.00 of US$1,000",
                "  40 shares in all, 1990 to 2029; these are the first and the latest. chart "
                "draws them.",
                "  Lowest 0.100% (1990), highest 12.4% (2004).",
            ],
        ),
        (
            "share-of-unkeyed-long",
            [
                "  1900: 10.0%, US$100 of US$1,000",
                "  2019: 14.7%, US$147 of US$1,000",
                "  120 shares in all, 1900 to 2019; these are the first and the latest. chart "
                "draws them.",
                "  Lowest 7.39% (2017), highest 21.0% (1903).",
            ],
        ),
    ],
)
def test_a_cut_share_series_prints_its_lowest_and_highest_under_its_count(
    name: str, lines: list[str]
) -> None:
    vector = _VECTORS[name]
    [whole] = _whole_series(vector)
    assert [whole["lowest"], whole["highest"]] == re.findall(r"\((\S+)\)", lines[-1])

    assert _digest(vector["bounded"])[1:5] == lines
