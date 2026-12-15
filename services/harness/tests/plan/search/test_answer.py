"""Tests for `harness.plan.search.answer`: reading a `/v2` answer of `search` into
selectable sources, over the generated `/v2` answers data-mcp's tests hold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.plan.search.answer import ANSWER_ENTRY_KEY, outcome_from_answer, spec_block_view
from harness.plan.search.envelope import DiscoveryStatus
from harness.plan.terms.records import ResolvedSourceMention
from harness.plan.terms.workflow import ResolvedEntity

_FIXTURES = Path(__file__).parents[4] / "data-mcp/tests/fixtures-v2"

# The names route 4 states for the United Kingdom's ODA part, in the contract's shape, with
# a source the part was asked to leave out.
_UK_ODA_NAMES = [
    {
        "about": "origin:",
        "kind": "provider",
        "label": "United Kingdom",
        "node": "country/GBR",
        "role": "asked",
    },
    {"kind": "measure", "label": "OECD headline ODA", "node": "amount", "role": "asked"},
    {"kind": "source", "label": "IATI", "node": "dataset/IATI", "role": "excluded"},
    {"about": "when:", "kind": "period", "label": "1960 to 2025", "role": "asked"},
    {
        "about": "unit:",
        "kind": "unit",
        "label": "Current US dollars",
        "node": "CurrencyUSD",
        "role": "asked",
    },
    {
        "kind": "source",
        "label": "OECD DAC1",
        "node": "provenance/ONEOECDHeadlineODA",
        "role": "provider_reported",
    },
]


def _answers() -> list[dict[str, Any]]:
    return [json.loads(path.read_text()) for path in sorted(_FIXTURES.glob("*envelope.json"))]


def _one_part(status: str, *, refusal: str | None = None) -> dict[str, Any]:
    """The first generated single-part answer whose part has `status`, and the
    `refusal` code when given, with a coverage window when it is definite."""
    for answer in _answers():
        if answer.get("status") == "declined" or len(answer["parts"]) != 1:
            continue
        (part,) = answer["parts"]
        if part["status"] != status:
            continue
        if refusal is not None and part["refusal"]["code"] != refusal:
            continue
        if status == "definite" and "from" not in part.get("coverage", {}):
            continue
        return answer
    raise AssertionError(f"no generated single-part answer has status {status!r}")


def test_a_definite_part_is_its_dataset_with_its_sentence_and_served_years() -> None:
    answer = _one_part("definite")
    (part,) = answer["parts"]

    outcome = outcome_from_answer(answer)

    assert outcome.status is DiscoveryStatus.DEFINITE
    (source,) = outcome.sources
    assert source.spec_id == part["dataset"]["id"]
    assert source.sentence == part["sentence"]
    assert source.coverage_kind == part["coverage"]["kind"]
    if part["coverage"]["kind"] == "exact":
        assert source.coverage_window is not None
        assert (source.coverage_window.start, source.coverage_window.end) == (
            part["coverage"]["from"],
            part["coverage"]["to"],
        )
    assert source.identity is None
    (block,) = outcome.blocks
    assert block[ANSWER_ENTRY_KEY] == part


def test_a_part_s_names_are_its_parties_unit_source_and_asked_sources() -> None:
    answer = _one_part("definite")
    part = {**answer["parts"][0], "names": _UK_ODA_NAMES}

    (source,) = outcome_from_answer({**answer, "parts": [part]}).sources

    assert source.entities == (
        ResolvedEntity(role="origin", ref="country/GBR", label="United Kingdom"),
    )
    assert (source.unit_ref, source.unit_label) == ("CurrencyUSD", "Current US dollars")
    assert (source.provenance_ref, source.provenance_label) == (
        "provenance/ONEOECDHeadlineODA",
        "OECD DAC1",
    )
    assert source.resolved_sources == (
        ResolvedSourceMention(text="IATI", ref="dataset/IATI", polarity="exclude"),
    )


def test_a_candidates_part_is_one_source_per_candidate() -> None:
    answer = {
        "status": "candidates",
        "parts": [
            {
                "index": 0,
                "status": "candidates",
                "question": "aid to Congo",
                "candidates": [
                    {
                        "dataset": {"id": "spec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
                        "sentence": "Aid to the Republic of the Congo.",
                    },
                    {
                        "dataset": {"id": "spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
                        "sentence": "Aid to the DR Congo.",
                    },
                ],
            }
        ],
    }

    outcome = outcome_from_answer(answer)

    assert outcome.status is DiscoveryStatus.CANDIDATES
    assert [(s.spec_id, s.sentence) for s in outcome.sources] == [
        ("spec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "Aid to the Republic of the Congo."),
        ("spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "Aid to the DR Congo."),
    ]
    assert outcome.blocks[1][ANSWER_ENTRY_KEY] == answer["parts"][0]["candidates"][1]


@pytest.mark.parametrize("refusal", ["variable_not_resolved", "qualifier_not_bound"])
def test_a_no_data_part_states_its_refusal_as_the_reason(refusal: str) -> None:
    answer = _one_part("no_data", refusal=refusal)
    (part,) = answer["parts"]

    outcome = outcome_from_answer(answer)

    assert outcome.status is DiscoveryStatus.NO_DATA
    assert outcome.reason == refusal
    assert outcome.detail == part["refusal"].get("detail", refusal)
    assert outcome.sources == ()


def test_a_definite_part_naming_no_dataset_is_unreadable() -> None:
    answer = _one_part("definite")
    part = {k: v for k, v in answer["parts"][0].items() if k != "dataset"}

    with pytest.raises(ValueError, match="names no dataset"):
        outcome_from_answer({**answer, "parts": [part]})


def test_a_candidate_s_block_states_only_its_dataset_and_sentence() -> None:
    part = _one_part("definite")["parts"][0]
    candidate = {
        "dataset": {"id": "spec_cccccccccccccccccccccccccccccccc"},
        "sentence": "Another reading.",
    }

    block = spec_block_view(candidate, part=part)

    assert block == {
        "spec_id": "spec_cccccccccccccccccccccccccccccccc",
        "resolved": {"rendered_sentence": "Another reading."},
        ANSWER_ENTRY_KEY: candidate,
    }
