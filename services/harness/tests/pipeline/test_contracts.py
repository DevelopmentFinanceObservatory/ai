"""What a stored search reading keeps of a `/v2` part (`harness.pipeline.contracts`), the
scope records Search writes (`harness.plan.search.scope_choices.PartScope`), and the
`search` tool's digest of a `/v2` answer (`harness.pipeline.answer_digest`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from data_mcp.search.scope import REASON_COPY, ScopeEntry
from data_mcp.search.tool import SearchContext
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import reading_facts
from harness.plan.search.answer import spec_block_view
from harness.plan.search.groups import block_groups, wire_groups
from harness.plan.search.scope_choices import PartScope
from harness.plan.terms.workflow import ResolvedGroup
from pydantic import ValidationError

from ..support.agents.basis_alignment import dac1_with_contributions

_DATA_MCP_FIXTURES = Path(__file__).parents[3] / "data-mcp" / "tests" / "fixtures"


def _definite(spec_id: str, **fields: Any) -> dict[str, Any]:
    """A `definite` `/v2` part naming the dataset `spec_id`, with `fields`."""
    return {
        "index": 0,
        "status": "definite",
        "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        "sentence": "Life expectancy in Kenya.",
        "names": [],
        "alternatives": [],
        **fields,
    }


def _scope_choices() -> dict[str, Any]:
    """A part's `resolved.scope_choices` as dfo-apis writes it."""
    return json.loads(
        (_DATA_MCP_FIXTURES / "definitions" / "scope_choices_us_health_africa.json").read_text()
    )


def test_a_field_search_adds_to_scope_choices_is_ignored() -> None:
    """A field a later dfo-apis release adds, on the record or inside an option, leaves
    the part's scope choices readable, which a strict read refuses."""
    added = _scope_choices()
    added["rule_digest"] = "r1"
    added["choices"][0]["options"][0]["availability"]["note"] = "new"

    scope = PartScope.from_search(added)

    assert scope == PartScope.model_validate(_scope_choices())
    with pytest.raises(ValidationError):
        PartScope.model_validate(added)


def _provider_choice(scope_id: str, *, active: str) -> dict[str, Any]:
    """A provider choice holding a bilateral option and one of a provider scope this
    release does not read, "pooled" (`provider:pooled`, bound either way a later
    dfo-apis release could write it), `active` the one it holds."""
    available = {"status": "available", "detail": {}}
    return {
        "id": f"{scope_id}:provider",
        "axis": "provider",
        "rule": "test_provider",
        "provenance": "default",
        "active": active,
        "options": [
            {
                "option_id": "provider:bilateral",
                "label": "bilateral flows only",
                "binding": {"kind": "provider", "scope": "bilateral"},
                "availability": available,
            },
            {
                "option_id": "provider:pooled",
                "label": "pooled funds",
                "binding": {"kind": "provider", "scope": "pooled"},
                "availability": available,
            },
            {
                "option_id": "provider:pooled_total",
                "label": "pooled funds total",
                "binding": {
                    "kind": "slot",
                    "slot": "dac1AidType",
                    "state": "value",
                    "refs": ["DAC1AidType/9999"],
                },
                "availability": available,
            },
        ],
    }


def test_a_value_search_adds_to_an_open_vocabulary_degrades_only_what_holds_it() -> None:
    """A later dfo-apis release adds an axis, a provider scope, a reason code, a
    component role and a dropped entry's code. The record stays readable: the choice
    and entry on the unknown axis and the option of the unknown provider scope are
    left out, the provider choice keeping its other options, the unknown reason code
    reads as none, the role is kept as written, and the dropped entry's code follows
    its provenance."""
    added = _scope_choices()
    added["choices"].append(_provider_choice(added["id"], active="provider:bilateral"))
    unknown_option = {
        "option_id": "channel:ngo",
        "label": "through NGOs",
        "binding": {"kind": "provider", "scope": "bilateral"},
        "availability": {"status": "available", "detail": {}},
    }
    added["choices"].append(
        {
            "id": f"{added['id']}:channel",
            "axis": "channel",
            "rule": "test_channel",
            "provenance": "explicit",
            "active": "channel:ngo",
            "options": [unknown_option],
        }
    )
    unknown_entry = {
        "axis": "channel",
        "option_id": "channel:ngo",
        "provenance": "explicit",
        "origin": {"kind": "text", "text": "NGOs", "start": 0, "end": 4},
    }
    added["entries"].append(unknown_entry)
    added["choices"][2]["options"][1]["availability"]["code"] = "netting_withdrawn"
    added["compiled"]["components"] = [{"role": "pooled", "identity": {}}]
    added["dropped_entries"] = [
        {"entry": added["entries"][0], "code": "entry_superseded", "cause": "superseded"},
        {"entry": unknown_entry, "cause": "axis_absent"},
    ]

    scope = PartScope.from_search(added)

    assert [choice.axis for choice in scope.choices] == [
        "sector",
        "region",
        "measure_basis",
        "provider",
    ]
    assert [option.option_id for option in scope.choices[3].options] == ["provider:bilateral"]
    assert [entry.axis for entry in scope.entries] == ["sector", "region"]
    assert scope.choices[2].options[1].availability.code is None
    assert [component.role for component in scope.compiled.components] == ["pooled"]
    assert [(d.entry.axis, d.code) for d in scope.dropped_entries] == [
        ("sector", "stated_choice_not_applied")
    ]


def test_a_dac1_total_reads_with_its_contributions_provider_scope() -> None:
    """The US DAC1 total with the provider choice dfo-apis gives a DAC1 total: the
    contributions option is read as the one active, beside the basis choice. Its
    bilateral option binds DAC1 bilateral ODA's aid-type code in place of a provider
    scope and still counts bilateral flows; the inclusive option is unavailable for
    the reason worded for it. The stored reading keeps every option."""
    raw = dac1_with_contributions()["resolved"]["scope_choices"]
    scope = PartScope.from_search(raw)

    assert [(c.axis, c.active) for c in scope.choices] == [
        ("measure_basis", "measure_basis:gross"),
        ("provider", "provider:contributions"),
    ]
    provider = scope.choices[1]
    assert [
        (
            o.option_id,
            o.binding.kind,
            o.provider_scope,
            o.availability.status,
            o.availability.code,
        )
        for o in provider.options
    ] == [
        ("provider:bilateral", "slot", "bilateral", "available", None),
        ("provider:inclusive", "provider", "inclusive", "unavailable", "contributions_counted"),
        ("provider:contributions", "provider", "contributions", "available", None),
    ]
    assert "contributions_counted" in REASON_COPY
    assert PartScope.model_validate(scope.model_dump(mode="json")) == scope


@pytest.mark.parametrize("active", ["provider:pooled", "provider:pooled_total"])
def test_a_provider_choice_holding_an_unknown_scope_is_left_out_alone(active: str) -> None:
    """A provider choice whose active option counts a provider scope this release
    does not read: the choice is left out, since without that option it would hold
    nothing, and every other choice stays, so measure-basis alignment still reads
    the part."""
    added = _scope_choices()
    added["choices"].append(_provider_choice(added["id"], active=active))

    scope = PartScope.from_search(added)

    assert [choice.axis for choice in scope.choices] == ["sector", "region", "measure_basis"]
    assert PartScope.model_validate(scope.model_dump(mode="json")) == scope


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
    """A resubmit posts a set by label and ref, so the stored set holds those alone, no
    member list or total, and posts the same sets as the block it was read from."""
    names = [
        {
            "kind": "provider",
            "about": "origin:",
            "node": "DACCountries",
            "label": "DAC countries",
            "role": "asked",
            "total_of": "DACCountries",
        },
        {
            "kind": "provider",
            "node": "country/FRA",
            "label": "France",
            "role": "asked",
            "member_of": "DACCountries",
        },
    ]
    part = _definite("spec_a", names=names)
    block = spec_block_view(part, part=part)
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
    """The spec block of a `definite` part whose coverage is `coverage`."""
    part = _definite("spec_a", coverage={"kind": "exact", **coverage})
    return spec_block_view(part, part=part)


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
    """dfo-apis states every run a source holds whatever the years it serves. A part
    serving 2005 to 2010 reaches neither CRS's partly reported 2025 nor IDS's 2026 to
    2030 projections, so the planner is shown neither; nor is it shown CRS's 2025 where
    the dataset's definition asks for 2015 to 2024."""
    block = _held_back_block(
        {"from": served[0], "to": served[1], "held_back_runs": [_CRS_PARTIAL, _IDS_PROJECTED]}
    )
    definition = (
        {"window": {"kind": "range", "from": window[0], "to": window[1]}}
        if window is not None
        else None
    )

    facts = reading_facts(block, definition=definition)

    assert [run["start_year"] for run in facts.get("held_back", [])] == kept


def test_reading_facts_end_a_served_run_where_the_reads_window_ends() -> None:
    """A 2020 to 2027 read serving IDS's 2026 to 2030 projections holds 2026 to
    2027, so the reading the planner and recall read records that span."""
    block = _held_back_block(
        {"from": 2020, "to": 2027, "held_back_runs": [{**_IDS_PROJECTED, "served": True}]}
    )
    definition = {"window": {"kind": "range", "from": 2020, "to": 2027}}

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
    """`data_mcp.get_data.tool` drags `httpx2`, `fastmcp`, `mcp.types` and
    `data_mcp.upstream.client` into whatever imports it -- the upstream client, fastmcp's own
    tool machinery, and the mint call's request/response types. `harness.pipeline.contracts`
    must import neither `data_mcp.get_data.tool` nor `data_mcp.search.tool`.

    Run in a fresh interpreter, not in this test process: by the time any test here
    runs, pytest's own collection and other harness modules may already have imported
    some of these names for reasons that have nothing to do with this import line, which
    would make an in-process check pass or fail on accident.
    """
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
    """A scope entry the harness reads is one it can carry to a later search."""
    with pytest.raises(ValidationError):
        SearchContext(carried_entries=[entry])
    with pytest.raises(ValidationError):
        ScopeEntry.model_validate(entry)
