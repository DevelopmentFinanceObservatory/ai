"""Every verb's digest, `digest_cells` and `verb_result()` over summaries whose lists
pass `LIST_CAP`.

`fixtures/bounded_summaries.json` holds full summaries, each a `VerbCall.summary`
dfo-apis' engine computed (`runner_record/bounded_summaries.py` names the cases and
records them). `fixtures/bounded_summary_goldens.json` holds what each renders to.
Run with `BOUNDED_GOLDENS_UPDATE=1` to write the goldens again.

A summary reduced to the entries its digest shows (`summary.reduce_summary`), the
bounded summary dfo-apis states, renders as the full one, and reduces to itself.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.digest import digest_cells, render_summary_digest
from analysis_mcp.summary import (
    LIST_CAP,
    LIST_CAP_STAMP,
    NAMED_CAP,
    VerbSummary,
    reduce_summary,
)
from runner_replay import REPLIES_PATH

_FIXTURES = Path(__file__).resolve().parent / "fixtures"
SUMMARIES_PATH = _FIXTURES / "bounded_summaries.json"
GOLDENS_PATH = _FIXTURES / "bounded_summary_goldens.json"

_SUMMARIES: dict[str, Any] = {
    name: summary
    for name, summary in json.loads(SUMMARIES_PATH.read_text()).items()
    if name != "recorded_with"
}


# Every summary dfo-apis' runner answered the recorded tool calls with.
_RECORDED: dict[str, Any] = {
    key: reply["body"]["summary"]
    for key, reply in json.loads(REPLIES_PATH.read_text()).items()
    if isinstance(reply.get("body"), dict) and isinstance(reply["body"].get("summary"), dict)
}


def _rendered(summary: dict[str, Any]) -> dict[str, Any]:
    parsed = VerbSummary.parse(summary)
    text, cells = digest_cells(parsed)
    assert render_summary_digest(parsed) == text
    return {
        "digest": text,
        "cells": [list(cell) for cell in cells],
        "verb_result": parsed.verb_result().model_dump(mode="json"),
    }


def test_goldens_cover_every_case() -> None:
    if os.environ.get("BOUNDED_GOLDENS_UPDATE") == "1":
        goldens = {name: _rendered(summary) for name, summary in _SUMMARIES.items()}
        GOLDENS_PATH.write_text(json.dumps(goldens, indent=2, sort_keys=True) + "\n")
    assert set(json.loads(GOLDENS_PATH.read_text())) == set(_SUMMARIES)


@pytest.mark.parametrize("name", sorted(_SUMMARIES))
def test_full_summary_renders_its_golden(name: str) -> None:
    assert _rendered(_SUMMARIES[name]) == json.loads(GOLDENS_PATH.read_text())[name]


@pytest.mark.parametrize("name", sorted(_SUMMARIES))
def test_a_reduced_summary_renders_its_full_summarys_golden(name: str) -> None:
    reduced = reduce_summary(_SUMMARIES[name])
    assert reduced[LIST_CAP_STAMP] == LIST_CAP
    assert _rendered(reduced) == json.loads(GOLDENS_PATH.read_text())[name]


@pytest.mark.parametrize("name", sorted(_SUMMARIES))
def test_a_reduced_summary_reduces_to_itself_through_json(name: str) -> None:
    reduced = reduce_summary(_SUMMARIES[name])
    sent = json.loads(json.dumps(reduced))
    assert sent == reduced
    assert reduce_summary(sent) == reduced


# The lists a reduction cuts, by the most entries each keeps.
_CUT = {
    **dict.fromkeys(
        (
            "group_summaries",
            "entity_growths",
            "period_comparisons",
            "period_sums",
            "left_out",
            "period_quotients",
            "matched_keys",
            "kept_row_summaries",
        ),
        LIST_CAP,
    ),
    **dict.fromkeys(
        (
            "unmatched_keys",
            "keys_without_shared_period",
            "keys_with_zero_denominator",
            "numerator_only_periods",
            "denominator_only_periods",
            "zero_denominator_periods",
        ),
        NAMED_CAP,
    ),
}


@pytest.mark.parametrize("name", sorted(_SUMMARIES))
def test_a_reduced_summary_holds_at_most_the_entries_a_digest_shows(name: str) -> None:
    full = _SUMMARIES[name]["result"]
    result = reduce_summary(_SUMMARIES[name])["result"]
    assert "zero_denominator_cells" not in result
    for field, cap in _CUT.items():
        if field in full:
            assert len(result[field]) <= cap, field
    if "period_shares" in result:
        assert len({json.dumps(share["key"]) for share in result["period_shares"]}) <= LIST_CAP
    if "rank_blocks" in result:
        assert len(result["entity_ranks"]) <= LIST_CAP * len(result["rank_blocks"])
        assert result["entity_rank_count"] == len(full["entity_ranks"])


def test_every_recorded_summary_renders_alike_reduced() -> None:
    assert len(_RECORDED) > 50
    for summary in _RECORDED.values():
        reduced = reduce_summary(summary)
        assert reduce_summary(reduced) == reduced
        assert _rendered(reduced) == _rendered(summary)
