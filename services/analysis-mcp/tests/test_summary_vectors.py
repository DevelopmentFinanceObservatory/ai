"""Every vector of spec-kit's `analysis-summary` rule, read and rendered by analysis-mcp.

Each vector gives a full summary, as dfo-apis' engine states it, and its bounded form.
The pinned rule (`bound_summary`) reproduces the bounded form, and analysis-mcp reads
both into one `VerbSummary` and renders one digest, `digest_cells` and `verb_result()`,
so a full summary from an older dfo-apis and a bounded one from a newer read alike.
`fixtures/summary_vector_digests.json` holds what each renders to; run with
`VECTOR_DIGESTS_UPDATE=1` to write it again.

A vector's `full` summary may hold `$expand` objects in place of long values, built
as spec-kit's own test of the rule builds them (`expand`): `share-of-keyed-review`
states its 219,140 shares as their formula.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.digest import DETAIL_OMITTED_LINE, digest_cells, render_summary_digest
from analysis_mcp.summary import LIST_CAP, VerbSummary
from dfo_client_contract import rule
from dfo_client_contract.analysis_summary import DETAIL_OMITTED_MEMBER, bound_summary

DIGESTS_PATH = Path(__file__).resolve().parent / "fixtures" / "summary_vector_digests.json"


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


def test_the_digests_cover_every_vector(fulls: dict[str, dict[str, Any]]) -> None:
    if os.environ.get("VECTOR_DIGESTS_UPDATE") == "1":
        digests = {
            vector["name"]: _rendered(VerbSummary.parse(vector["bounded"])) for vector in _VECTORS
        }
        DIGESTS_PATH.write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")
    assert set(json.loads(DIGESTS_PATH.read_text())) == set(_IDS)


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
    rendered = _rendered(bounded)
    assert _rendered(full) == rendered
    assert rendered == json.loads(DIGESTS_PATH.read_text())[vector["name"]]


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
    three as unknown and its digest names the derived marker as not stated; a header
    keeps them as given."""
    bounded = _BY_NAME[name]["bounded"]
    summary = VerbSummary.parse(bounded)
    result = summary.verb_result()

    assert ("derived marker" in render_summary_digest(summary)) == (not stated)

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
