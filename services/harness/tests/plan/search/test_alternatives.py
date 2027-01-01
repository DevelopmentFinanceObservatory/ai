"""The reader of a `/v2` part's scope alternatives, the stated options it left out and
whether its words named its measure, over route 4 answers dfo-apis' client scenarios
record (`tests/fixtures/answers_v2`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from harness.plan.search.alternatives import (
    answered_part,
    measure_named_by_words,
    part_alternatives,
    stated_drops,
)
from harness.plan.search.answer import entry_block
from testkit.v2_contract import check_reply

_ANSWERS = Path(__file__).parents[2] / "fixtures" / "answers_v2"


def _part(name: str, index: int = 0) -> dict[str, Any]:
    answer = json.loads((_ANSWERS / f"{name}_response_json.json").read_text())
    return answer["parts"][index]


@pytest.mark.parametrize("path", sorted(_ANSWERS.rglob("*.json")), ids=lambda path: path.stem)
def test_a_recorded_answer_is_one_the_contract_admits(path: Path) -> None:
    answer = json.loads(path.read_text())
    check_reply("POST", "/v2/search/resolve", httpx2.Response(200, json=answer))


def test_each_rule_axis_lists_its_options_with_the_active_one_and_its_edits() -> None:
    part = _part("choose-part-by-mention.exchanges_1")

    alternatives = part_alternatives(part)

    assert [axis.axis for axis in alternatives.axes] == ["measure_basis", "flow_scope"]
    provider = alternatives.axis("flow_scope")
    assert provider is not None and provider.active is not None
    assert (provider.active.id, provider.active.settled_by) == ("flow_scope:bilateral", "assumed")
    inclusive = alternatives.option("flow_scope:inclusive")
    assert inclusive is not None
    assert inclusive.edit == {"base": part["dataset"]["id"], "options": ["flow_scope:inclusive"]}
    assert inclusive.provider_scope == "inclusive"
    contributions = alternatives.option("flow_scope:contributions")
    assert contributions is not None
    assert (contributions.status, contributions.reason, contributions.params) == (
        "unavailable",
        "provider_not_offered",
        {"why": "destination_bilateral"},
    )
    assert contributions.edit is None


def test_a_partial_option_reads_its_years() -> None:
    part = _part("answer-definite-fetch.exchanges_0")
    (raw,) = [a for a in part["alternatives"] if a.get("id") == "flow_scope:inclusive"]

    inclusive = part_alternatives(part).option("flow_scope:inclusive")

    assert inclusive is not None
    assert inclusive.status == "partial"
    assert inclusive.years == tuple((first, last) for first, last in raw["years"])
    assert inclusive.reason == raw["reason"]


def test_an_option_folded_readings_list_twice_is_read_once() -> None:
    sector = part_alternatives(_part("answer-several-readings-folded.exchanges_0")).axis("sector")

    assert sector is not None
    assert [option.id for option in sector.options] == ["sector:110+120+130"]


def test_a_block_of_a_v2_part_keeps_the_part_and_a_resolve_block_none() -> None:
    part = _part("choose-part-by-mention.exchanges_1")

    assert answered_part(entry_block(part)) == part
    assert answered_part({"spec_id": part["dataset"]["id"], "resolved": {}}) is None


def test_a_stated_option_left_out_is_read_by_its_id_against_the_option_served() -> None:
    (drop,) = stated_drops(_part("answer-several-readings-folded.exchanges_0"))

    assert (drop.axis, drop.requested, drop.served, drop.available) == (
        "sector",
        "sector:110",
        "sector:110+120+130",
        False,
    )


@pytest.mark.parametrize(
    ("name", "named"),
    [
        ("fetch-spec-narrowed.exchanges_1", True),
        ("search-sources-offered.exchanges_1", False),
        ("answer-definite-fetch.exchanges_0", False),
    ],
    ids=["asked-among-others", "assumed-among-others", "asked-alone"],
)
def test_the_words_name_the_measure_where_it_is_asked_among_other_measures(
    name: str, named: bool
) -> None:
    assert measure_named_by_words(_part(name)) is named
