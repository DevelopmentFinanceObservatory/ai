"""What a stored search reading keeps of a `/v2` part, and the `search` tool's digest."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from data_mcp.search.scope import ScopeEntry
from data_mcp.search.tool import SearchContext
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import reading_facts
from harness.plan.search.answer import entry_block
from harness.plan.search.groups import block_groups, wire_groups
from harness.plan.terms.workflow import ResolvedGroup
from pydantic import ValidationError
from testkit import identity_v2

_DATA_MCP_FIXTURES = Path(__file__).parents[3] / "data-mcp" / "tests" / "fixtures"


def _definite(spec_id: str, **fields: Any) -> dict[str, Any]:
    return {
        "index": 0,
        "status": "definite",
        "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        "sentence": "Life expectancy in Kenya.",
        "names": [],
        "alternatives": [],
        **fields,
    }


def test_a_part_summary_carries_the_departures_search_states() -> None:
    departure = {
        "code": "closest_match",
        "detail": "You asked for climate finance. This shows ODA, the closest measure.",
    }
    plain = answer_digest({"parts": [_definite("spec_a")]}, skill_descriptions={})
    departed = answer_digest(
        {"parts": [_definite("spec_a", departures=[departure])]}, skill_descriptions={}
    )

    assert "departures" not in plain["part_digests"][0]
    assert departed["part_digests"][0]["departures"] == [
        {"code": departure["code"], "text": departure["detail"]}
    ]


def test_a_stored_reading_keeps_a_set_without_its_members() -> None:
    """A resubmit posts a set by label and ref, so the stored set must post the same block."""
    names = [
        {
            "kind": "provider",
            "about": "origin:",
            "node": "DACCountries",
            "label": "DAC countries",
            "origin": "asked",
            "total_of": "DACCountries",
        },
        {
            "kind": "provider",
            "node": "country/FRA",
            "label": "France",
            "origin": "asked",
            "member_of": "DACCountries",
        },
    ]
    part = _definite("spec_a", names=names)
    block = entry_block(part)
    block_read = block_groups(block)

    stored = reading_facts(block)["entity_groups"]

    assert block_read[0].total == "DACCountries"
    assert [ResolvedGroup.model_validate(group) for group in stored] == [
        ResolvedGroup(role="origin", label="DAC countries", ref="DACCountries")
    ]
    assert wire_groups([ResolvedGroup.model_validate(group) for group in stored]) == wire_groups(
        block_read
    )


def _held_back_block(coverage: dict[str, Any]) -> dict[str, Any]:
    part = _definite("spec_a", coverage={"kind": "exact", **coverage})
    return entry_block(part)


_CRS_PARTIAL = {"partial": True, "source": "dfo/crs", "start_year": 2025, "end_year": 2025}
_IDS_PROJECTED = {"source": "dfo/ids", "start_year": 2026, "end_year": 2030}


@pytest.mark.parametrize(
    ("served", "window", "kept"),
    [
        pytest.param((2005, 2010), None, [], id="served-years-short-of-both"),
        pytest.param((2015, 2024), None, [2025], id="served-years-reaching-crs"),
        pytest.param((2015, 2025), None, [2025, 2026], id="served-years-reaching-both"),
        pytest.param((2015, 2024), (2015, 2024), [], id="window-ending-before-crs"),
    ],
)
def test_reading_facts_keep_only_the_held_back_runs_the_reads_window_reaches(
    served: tuple[int, int], window: tuple[int, int] | None, kept: list[int]
) -> None:
    """dfo-apis states every run a source has, whatever years it serves."""
    block = _held_back_block(
        {"from": served[0], "to": served[1], "held_back_runs": [_CRS_PARTIAL, _IDS_PROJECTED]}
    )
    definition = (
        {
            **identity_v2.vector("no-family"),
            "window": {"kind": "range", "from": window[0], "to": window[1]},
        }
        if window is not None
        else None
    )

    facts = reading_facts(block, definition=definition)

    assert [run["start_year"] for run in facts.get("held_back", [])] == kept


def test_reading_facts_end_a_served_run_where_the_reads_window_ends() -> None:
    """A 2020 to 2027 read of IDS's 2026 to 2030 projections has 2026 to 2027."""
    block = _held_back_block(
        {"from": 2020, "to": 2027, "held_back_runs": [{**_IDS_PROJECTED, "served": True}]}
    )
    definition = {
        **identity_v2.vector("no-family"),
        "window": {"kind": "range", "from": 2020, "to": 2027},
    }

    facts = reading_facts(block, definition=definition)

    assert [(r["start_year"], r["end_year"], r["kind"]) for r in facts["held_back"]] == [
        (2026, 2027, "projected")
    ]


def test_answer_warnings_come_before_the_first_parts_own() -> None:
    answer = {
        "warnings": [{"code": "slow", "severity": "info", "detail": "took a while"}],
        "parts": [
            _definite(
                "spec_1",
                warnings=[{"code": "time_text_not_parsed", "severity": "warning", "detail": "?"}],
            )
        ],
    }

    codes = [w["code"] for w in answer_digest(answer, skill_descriptions={})["warnings"]]

    assert codes == ["slow", "time_text_not_parsed"]


def test_an_answer_with_no_parts_is_unsupported() -> None:
    digest = answer_digest({"parts": []}, skill_descriptions={})

    assert digest["status"] == "unsupported"
    assert digest["spec_id"] is None
    assert digest["parts"] == 1


def test_tool_contracts_import_stays_a_leaf() -> None:
    """Run in a fresh interpreter, because collection may already have imported those names here."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, harness.pipeline.contracts\n"
            "leaked = sorted(\n"
            "    m for m in ('httpx2', 'fastmcp', 'mcp.types', 'data_mcp.upstream.client') if m in sys.modules\n"
            ")\n"
            "print(leaked)\n",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "[]", result.stdout + result.stderr


def test_skills_keep_every_guide_in_answer_order_with_its_description() -> None:
    guides = ["oda-measures", "oda-data-sources", *(f"skill-{index}" for index in range(5))]
    answer = {"guides": guides, "parts": [_definite("spec_a"), _definite("spec_b")]}

    digest = answer_digest(
        answer,
        skill_descriptions={guide: f"When  {guide}\n applies." for guide in guides},
    )

    assert digest["spec_id"] == "spec_a"
    assert digest["skills"] == [
        {"id": guide, "description": f"When {guide} applies."} for guide in guides
    ]


def test_an_answer_naming_no_guides_gives_an_empty_list_on_every_branch() -> None:
    for part in (
        _definite("spec_a"),
        {"index": 0, "status": "candidates", "candidates": []},
        {"index": 0, "status": "no_data", "refusal": {"code": "no_observations"}},
        {"index": 0, "status": "unsupported"},
    ):
        assert answer_digest({"parts": [part]}, skill_descriptions={})["skills"] == []


_ENTRY = {
    "axis": "sector",
    "option_id": "sector:120",
    "provenance": "carried",
    "concept": "health",
    "origin": {"kind": "choice", "choice_id": "spec_1:sector"},
}


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param({**_ENTRY, "concept": ""}, id="empty-concept"),
        pytest.param(
            {**_ENTRY, "origin": {"kind": "choice", "choice_id": "c" * 201}}, id="long-id"
        ),
        pytest.param(
            {**_ENTRY, "origin": {"kind": "text", "text": "net", "start": -1, "end": 3}},
            id="negative-offset",
        ),
        pytest.param({**_ENTRY, "option_id": f"sector:{'1' * 200}"}, id="long-option"),
    ],
)
def test_an_entry_search_context_refuses_is_one_a_scope_record_refuses(
    entry: dict[str, Any],
) -> None:
    """A scope entry the harness reads is one it can send with a later search."""
    with pytest.raises(ValidationError):
        SearchContext(carried_entries=[entry])
    with pytest.raises(ValidationError):
        ScopeEntry.model_validate(entry)
