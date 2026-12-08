"""Every vector of spec-kit's `analysis-summary` rule, read and rendered by analysis-mcp.

Each vector gives a full summary, as dfo-apis' engine states it, and its bounded form.
The pinned rule (`bound_summary`) reproduces the bounded form, and analysis-mcp reads
both into one `VerbSummary` and renders one digest, `digest_cells` and `verb_result()`,
so a full summary from an older dfo-apis and a bounded one from a newer read alike.

A vector's `full` summary may hold `$expand` objects in place of long values, built
as spec-kit's own test of the rule builds them (`expand`): `share-of-keyed-review`
states its 219,140 shares as their formula.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable, Mapping
from typing import Any

import pytest
from analysis_mcp.digest import header as digest_header
from analysis_mcp.digest.header import (
    DETAIL_OMITTED_LINE,
    digest_cells,
    render_header_digest,
    render_summary_digest,
)
from analysis_mcp.summary.checks import VerbSummary
from dfo_client_contract import rule
from dfo_client_contract.analysis_summary import DETAIL_OMITTED_MEMBER, LIST_CAP, bound_summary

from ..support.digest_corpus import render_full_summary_digest


def _days(start: str, count: int) -> list[str]:
    first = dt.date.fromisoformat(start)
    return [(first + dt.timedelta(days=at)).isoformat() for at in range(count)]


def _share_grid(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every share of `keys` keys over `days` days, key by key: the numerator
    `(key * k + day * d) % modulus + offset`, over a constant denominator."""
    numerator = spec["numerator"]
    shares = []
    for key in range(spec["keys"]):
        pairs = [[spec["column"], spec["key_format"].format(key)]]
        for day, period in enumerate(_days(spec["start"], spec["days"])):
            value = float(
                (numerator["key"] * key + numerator["day"] * day) % numerator["modulus"]
                + numerator["offset"]
            )
            shares.append(
                {
                    "time_period": period,
                    "numerator_value": value,
                    "denominator_value": spec["denominator"],
                    "percent": (value / spec["denominator"] + 0.0) * 100.0,
                    "key": pairs,
                }
            )
    return shares


_EXPANSIONS: Mapping[str, Callable[[Mapping[str, Any]], Any]] = {
    "days": lambda spec: _days(spec["start"], spec["count"]),
    "day_counts": lambda spec: [
        [day, spec["value"]] for day in _days(spec["start"], spec["count"])
    ],
    "share_grid": _share_grid,
    "text": lambda spec: spec["prefix"] + spec["repeat"] * spec["count"],
}


def expand(value: Any) -> Any:
    """`value` with each `$expand` object built by its `_EXPANSIONS` entry."""
    if isinstance(value, list):
        return [expand(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "$expand" in value:
        return _EXPANSIONS[value["$expand"]](value)
    return {name: expand(item) for name, item in value.items()}


_VECTORS: list[dict[str, Any]] = rule("analysis-summary")["vectors"]
_IDS = [vector["name"] for vector in _VECTORS]


@pytest.fixture(scope="module")
def fulls() -> dict[str, dict[str, Any]]:
    return {vector["name"]: expand(vector["full"]) for vector in _VECTORS}


def _rendered(summary: VerbSummary) -> dict[str, Any]:
    text, cells = digest_cells(summary)
    assert render_summary_digest(summary) == text
    return {
        "digest": text,
        "cells": [list(cell) for cell in cells],
        "verb_result": summary.verb_result().model_dump(mode="json"),
    }


def test_each_vector_has_its_own_name() -> None:
    assert len(set(_IDS)) == len(_IDS)


@pytest.mark.parametrize("vector", _VECTORS, ids=_IDS)
def test_the_pinned_rule_bounds_the_full_summary_to_the_vector(
    vector: dict[str, Any], fulls: dict[str, dict[str, Any]]
) -> None:
    assert bound_summary(fulls[vector["name"]]) == vector["bounded"]


@pytest.mark.parametrize("vector", _VECTORS, ids=_IDS)
def test_a_vector_reads_and_renders_alike_full_and_bounded(
    vector: dict[str, Any], fulls: dict[str, dict[str, Any]]
) -> None:
    bounded = VerbSummary.parse(vector["bounded"])
    full = VerbSummary.parse(fulls[vector["name"]])

    assert full == bounded
    assert _rendered(full) == _rendered(bounded)


@pytest.mark.parametrize("vector", _VECTORS, ids=_IDS)
def test_a_summary_past_the_ceiling_states_its_header_and_points_to_the_frame(
    vector: dict[str, Any],
) -> None:
    summary = VerbSummary.parse(vector["bounded"])
    omitted = DETAIL_OMITTED_MEMBER in vector["bounded"]

    assert (summary.result is None) == omitted
    assert (DETAIL_OMITTED_LINE in render_summary_digest(summary)) == omitted


_BY_NAME = {vector["name"]: vector for vector in _VECTORS}


@pytest.mark.parametrize(
    ("name", "stated"),
    [("rank-party-totals-long-keys", False), ("aggregate-over-budget", True)],
    ids=["minimal-header", "header"],
)
def test_a_summary_states_its_role_keys_exclusions_and_time_only_where_it_holds_them(
    name: str, stated: bool
) -> None:
    """A minimal header states the frame's role keys by count, its exclusions by rows
    and its time and derived marker not at all, so its `verb_result` states the first
    three as unknown, and its digest says nothing of what it does not state; a header
    keeps them as given."""
    bounded = _BY_NAME[name]["bounded"]
    summary = VerbSummary.parse(bounded)
    result = summary.verb_result()

    assert "not stated" not in render_summary_digest(summary)

    assert all(
        (getattr(result, member) is not None) == stated
        for member in ("role_keys", "exclusions", "time")
    )
    if stated:
        assert list(result.role_keys or ()) == bounded["role_keys"]


@pytest.mark.parametrize("name", ["aggregate-over-budget", "rank-party-totals-long-keys"])
def test_a_header_lists_its_first_warnings_and_counts_them_all(name: str) -> None:
    """A header states every warning and a minimal header the first `LIST_CAP` with
    `warning_count`; the digest lists the first `LIST_CAP` and the count of all."""
    warnings = [f"warning {at}" for at in range(LIST_CAP + 5)]
    bounded = dict(_BY_NAME[name]["bounded"])
    if "warning_count" in bounded:
        bounded |= {"warnings": warnings[:LIST_CAP], "warning_count": len(warnings)}
    else:
        bounded |= {"warnings": warnings}
    digest = render_summary_digest(VerbSummary.parse(bounded))

    assert [line for line in digest.splitlines() if line.startswith("  - warning")] == [
        f"  - {warning}" for warning in warnings[:LIST_CAP]
    ]
    assert f"  ... {len(warnings)} warnings in all" in digest


def test_a_header_past_the_total_budget_states_the_results_warnings_and_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal summary's warnings sit in its result; the header digest it falls back
    to states them with their count and the result's row count, under the verb's name."""
    warnings = [f"warning {at}" for at in range(LIST_CAP + 5)]
    bounded = dict(_BY_NAME["sum-of"]["bounded"])
    bounded["bounded"] = {**bounded["bounded"], "warnings": warnings}
    summary = VerbSummary.parse(bounded)
    monkeypatch.setattr(digest_header, "DIGEST_MAX_CHARS", 1)

    digest = render_summary_digest(summary)

    assert [line for line in digest.splitlines() if line.startswith("  - warning")] == [
        f"  - {warning}" for warning in warnings[:LIST_CAP]
    ]
    assert f"  ... {len(warnings)} warnings in all" in digest
    assert digest.startswith(f"Sum result of {summary.rows} rows.")


_ODA = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
_GNI = "Amount_EconomicActivity_GrossNationalIncome"


@pytest.mark.parametrize(
    ("name", "label", "pairing"),
    [
        (
            "paired-compare-same-stat-vars",
            "country/FRA minus country/GBR (right minus left), recipient by recipient",
            None,
        ),
        (
            "paired-compare-crossed-stat-vars",
            "SvA and SvB (country/FRA) minus SvA and SvB (country/GBR) (right minus left), "
            "recipient by recipient",
            "The two sides measure different things in every cell.",
        ),
        (
            "paired-sum-of-some-stat-vars",
            "SvA (country/GBR) plus SvA and SvB (country/FRA), recipient by recipient",
            "The two sides measure the same thing in 4 of 6 cells.",
        ),
        (
            "compare-stat-var-changes",
            f"{_GNI} and {_ODA} (dcid:R01) minus {_ODA} (dcid:R00) (right minus left)",
            "The two sides measure the same thing in 5 of 10 cells.",
        ),
        ("sum-of-two-donors", "country/GBR plus country/FRA, 2019 to 2022", None),
    ],
    ids=["all", "crossed", "some", "un-keyed some", "un-keyed sum of two donors"],
)
def test_a_two_sided_label_reads_the_engines_same_stat_var_cell_count(
    name: str, label: str, pairing: str | None
) -> None:
    """A `compare` or `sum_of` label names no StatVar when every cell pairs one StatVar
    with itself, else each side's with its entities, joined by the verb's operation; a
    sentence says how often each cell pairs the same StatVar, as the engine's
    `same_stat_var_cell_count` states."""
    digest = render_summary_digest(VerbSummary.parse(_BY_NAME[name]["bounded"]))
    assert digest.startswith(label)
    assert ("The two sides measure" in digest) == (pairing is not None)
    if pairing is not None:
        assert pairing in digest.splitlines()


def test_a_digest_past_the_total_budget_renders_its_header_and_logs_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A verb digest longer than `DIGEST_MAX_CHARS` falls back to the header digest:
    whole lines, only the header's own cells named, a warning logged."""
    summary = VerbSummary.parse(_BY_NAME["share-of-keyed"]["bounded"])
    full = render_full_summary_digest(summary)
    monkeypatch.setattr(digest_header, "DIGEST_MAX_CHARS", len(full) - 1)

    with caplog.at_level(logging.WARNING, logger="analysis_mcp.digest.header"):
        text, cells = digest_cells(summary)
    logged = [(record.levelno, getattr(record, "digest_chars", None)) for record in caplog.records]

    assert logged == [(logging.WARNING, len(full))]
    assert text == render_header_digest(summary) == render_summary_digest(summary)
    # The header names no cell: its exclusions are counted, and it shows no share.
    assert cells == []


def test_a_digest_that_fits_unlabelled_but_not_labelled_renders_its_header_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The fallback is decided once, on the unlabelled digest widened to every named
    cell at `MAX_LABEL_CHARS`: the digest and its cells agree, with one warning logged."""
    summary = VerbSummary.parse(_BY_NAME["rank-pooled-recipients"]["bounded"])
    full = render_full_summary_digest(summary)
    assert digest_cells(summary)[1], "the digest names cells, so labels can widen it"
    monkeypatch.setattr(digest_header, "DIGEST_MAX_CHARS", len(full) + 1)

    with caplog.at_level(logging.WARNING, logger="analysis_mcp.digest.header"):
        text, cells = digest_cells(summary)

    assert len(full) <= digest_header.DIGEST_MAX_CHARS
    assert text == render_header_digest(summary)
    assert all(value in text for _, value in cells)
    assert [record.levelno for record in caplog.records] == [logging.WARNING]


def test_a_rank_digest_header_states_the_pooled_parties_as_a_maximum() -> None:
    vector = _BY_NAME["rank-pooled-recipients"]
    summary = VerbSummary.parse(vector["bounded"])

    text = render_summary_digest(summary)

    assert "Each provider's figure adds up its flows to as many as 3 recipients." in (
        text.splitlines()
    )
    assert summary.result is not None
    pooled = summary.result.pooled_parties.shown[0]
    assert (pooled.role, pooled.count) == ("financingRecipient", 3)


def test_a_rank_without_pooled_parties_renders_no_pooling_clause() -> None:
    raw = dict(_BY_NAME["rank-pooled-recipients"]["bounded"])
    result = {k: v for k, v in raw["bounded"].items() if not k.startswith("pooled_parties")}
    summary = VerbSummary.parse({**raw, "bounded": result})

    assert "pooling" not in render_summary_digest(summary)
