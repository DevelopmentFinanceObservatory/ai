"""Tests for `harness.plan.search.answer`: reading a `/v2` answer of `search` into
selectable sources, over the generated `/v2` answers data-mcp's tests hold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.pipeline.prices import source_unit
from harness.plan.search.alternatives import answered_part
from harness.plan.search.answer import (
    ANSWER_ENTRY_KEY,
    UNRESOLVED_REFUSALS,
    block_source,
    bound_rows,
    concept_label,
    entry_block,
    joined_sources,
    measure_label,
    outcome_from_answer,
    served_years,
    source_of_answer,
    words_unread,
    years_beside,
)
from harness.plan.search.envelope import DiscoveryStatus
from harness.plan.search.scope_choices import block_dataset
from harness.plan.terms.records import ResolvedSourceMention
from harness.plan.terms.workflow import OpenAxis, OpenEntityAxis, ResolvedEntity
from harness.turn.slots.searches import store_search
from testkit import identity_v2

from ...support.cards.v2_units import CURRENT_USD, constant_usd, v2_block

_FIXTURES = Path(__file__).parents[4] / "data-mcp/tests/fixtures-v2"

# The names route 4 states for the United Kingdom's ODA part, in the contract's shape, with
# a source the part was asked to leave out.
_UK_ODA_NAMES = [
    {
        "about": "origin:",
        "kind": "provider",
        "label": "United Kingdom",
        "node": "country/GBR",
        "origin": "asked",
    },
    {"kind": "measure", "label": "OECD headline ODA", "node": "amount", "origin": "asked"},
    {"kind": "source", "label": "IATI", "node": "dataset/IATI", "origin": "excluded"},
    {"about": "when:", "kind": "period", "label": "1960 to 2025", "origin": "asked"},
    {
        "about": "unit:",
        "kind": "unit",
        "label": "Current US dollars",
        "node": "CurrencyUSD",
        "origin": "asked",
    },
    {
        "kind": "source",
        "label": "OECD DAC1",
        "node": "provenance/ONEOECDHeadlineODA",
        "origin": "provider_reported",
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


# The question's own source, listed before the one the part serves.
_ASKED_DAC1 = {
    "kind": "source",
    "label": "DAC1",
    "node": "dataset/DAC1",
    "origin": "asked",
}


@pytest.mark.parametrize(
    ("names", "asked"),
    [
        (_UK_ODA_NAMES, ()),
        (
            [_ASKED_DAC1, *_UK_ODA_NAMES],
            (ResolvedSourceMention(text="DAC1", ref="dataset/DAC1", polarity="include"),),
        ),
    ],
    ids=["served-source", "asked-source-listed-first"],
)
def test_a_part_s_names_are_its_parties_unit_source_and_asked_sources(
    names: list[dict[str, Any]], asked: tuple[ResolvedSourceMention, ...]
) -> None:
    answer = _one_part("definite")
    part = {**answer["parts"][0], "names": names}

    (source,) = outcome_from_answer({**answer, "parts": [part]}).sources

    assert source.entities == (
        ResolvedEntity(role="origin", ref="country/GBR", label="United Kingdom"),
    )
    assert (source.unit_ref, source.unit_label) == ("CurrencyUSD", "Current US dollars")
    assert (source.provenance_ref, source.provenance_label) == (
        "provenance/ONEOECDHeadlineODA",
        "OECD DAC1",
    )
    assert source.published_tables is None
    assert set(source.resolved_sources) == {
        ResolvedSourceMention(text="IATI", ref="dataset/IATI", polarity="exclude"),
        *asked,
    }


_SERVED_DAC2A = {
    "kind": "source",
    "label": "OECD DAC2a",
    "node": "provenance/DAC2a",
    "origin": "served",
}


@pytest.mark.parametrize("asked", [[], [_ASKED_DAC1]], ids=["unasked", "one-source-asked"])
@pytest.mark.parametrize("backwards", [False, True], ids=["wire-order", "other-order"])
def test_a_part_that_serves_several_sources_names_no_single_one(
    asked: list[dict[str, Any]], backwards: bool
) -> None:
    """The answer's names come in no order, so the list follows the sources' nodes."""
    names = [*asked, *_UK_ODA_NAMES, _SERVED_DAC2A]
    answer = _one_part("definite")
    part = {**answer["parts"][0], "names": names[::-1] if backwards else names}

    outcome = outcome_from_answer({**answer, "parts": [part]})

    (source,), (block,) = outcome.sources, outcome.blocks
    assert (source.provenance_ref, source.provenance_label) == (None, None)
    assert source.published_tables == "OECD DAC2a and OECD DAC1"
    assert block_dataset(block) == (None, "OECD DAC2a and OECD DAC1")


def test_sources_a_part_was_only_asked_for_are_not_listed_as_served() -> None:
    names = [_ASKED_DAC1, {**_ASKED_DAC1, "label": "CRS", "node": "dataset/CRS"}]

    assert joined_sources({"names": names}) is None


@pytest.mark.parametrize("backwards", [False, True], ids=["wire-order", "other-order"])
@pytest.mark.parametrize(
    ("names", "label"),
    [
        ([("net flows", "Net", "served"), ("grants", None, "asked")], "net flows"),
        ([("net flows", "Net", "served"), ("grants", "Grant", "served")], None),
        ([("net flows", None, "asked"), ("net flows", None, "served")], "net flows"),
        ([("net flows", None, "asked"), ("grants", None, "asked")], None),
    ],
    ids=["held-beside-asked", "two-held", "one-label", "two-labels"],
)
def test_a_part_s_measure_is_the_one_it_holds_in_any_order(
    names: list[tuple[str, str | None, str]], label: str | None, backwards: bool
) -> None:
    stated = [
        {"kind": "measure", "label": said, "origin": origin, **({"node": node} if node else {})}
        for said, node, origin in names
    ]

    assert measure_label({"names": stated[::-1] if backwards else stated}) == label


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
                        "warnings": [{"code": "observations_withdrawn"}],
                    },
                    {
                        "dataset": {"id": "spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
                        "sentence": "Aid to the DR Congo.",
                    },
                ],
                "warnings": [
                    {
                        "code": "withdrawal_check_failed",
                        "dataset": {"id": "spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
                    },
                    {"code": "whole_total_available", "dataset": {"id": "spec_c"}},
                    {"code": "role_scope_defaulted"},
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
    assert [(w.code, w.spec_id) for w in outcome.warnings] == [
        ("whole_total_available", "spec_c"),
        ("role_scope_defaulted", None),
        ("observations_withdrawn", "spec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        ("withdrawal_check_failed", "spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
    ]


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


def test_a_candidate_s_block_is_the_candidate_beside_its_dataset() -> None:
    candidate = {
        "dataset": {"id": "spec_cccccccccccccccccccccccccccccccc"},
        "sentence": "Another reading.",
    }

    block = entry_block(candidate)

    assert block == {
        "spec_id": "spec_cccccccccccccccccccccccccccccccc",
        ANSWER_ENTRY_KEY: candidate,
    }


_CONTRACT = json.loads(
    (Path(__file__).parents[4] / "data-mcp/tests/contract-v2/openapi.json").read_text()
)


def test_every_unresolved_refusal_is_a_route_4_refusal_that_asks_for_a_fix_or_retry() -> None:
    route = _CONTRACT["paths"]["/v2/search/resolve"]["post"]
    registry = _CONTRACT["x-problem-registry"]

    assert set(route["x-refusal-codes"]) >= UNRESOLVED_REFUSALS
    assert {registry[code]["action"] for code in UNRESOLVED_REFUSALS} <= {"fix", "retry"}


@pytest.mark.parametrize(
    ("status", "code", "unread"),
    [
        ("no_data", "variable_not_resolved", True),
        ("no_data", "timed_out", True),
        ("no_data", "qualifier_not_bound", False),
        ("no_data", "no_observations", False),
        ("unsupported", "out_of_scope", True),
    ],
)
def test_a_refused_part_is_unread_by_its_refusal_code(status: str, code: str, unread: bool) -> None:
    part = {"status": status, "refusal": {"code": code, "action": "fix"}}

    assert words_unread(part) is unread


def test_served_years_are_the_coverage_years_when_both_are_whole() -> None:
    assert served_years({"coverage": {"from": 1990, "to": 2023}}) == (1990, 2023)
    assert served_years({"coverage": {"from": 1990, "to": None}}) is None
    assert served_years({"coverage": {"from": True, "to": 2023}}) is None


def test_a_part_s_measure_is_its_measure_name_with_the_measures_it_offers() -> None:
    answer = _one_part("definite")
    other = "spec_" + "d" * 32
    part = {
        **answer["parts"][0],
        "names": _UK_ODA_NAMES,
        "alternatives": [
            {"relation": "measure", "label": "net ODA", "axis": "what", "dataset": {"id": other}},
            {"relation": "measure", "label": "no axis", "dataset": {"id": other}},
            {"relation": "scope", "axis": "source", "label": "OECD DAC1", "active": True},
        ],
    }

    source = source_of_answer(part)

    assert source.elected_measure is not None
    assert source.elected_measure.label == "OECD headline ODA"
    assert [(a.spec_id, a.label, a.axis) for a in source.elected_measure.alternatives] == [
        (other, "net ODA", "what")
    ]


def test_a_part_read_back_from_storage_keeps_what_it_states_of_its_dataset() -> None:
    """A part reloaded from a stored block is an equal but distinct mapping; it reads as
    the same source, with its measure and places, as the part the answer carried."""
    part = {**_one_part("definite")["parts"][0], "names": _UK_ODA_NAMES}

    stored = json.loads(json.dumps(part))

    assert source_of_answer(stored) == source_of_answer(part)
    assert source_of_answer(stored).measure_label == "OECD headline ODA"
    assert entry_block(stored) == entry_block(part)


def test_what_a_dataset_covers_leaves_out_how_its_flow_is_counted() -> None:
    slots = {
        "how:financialFlowType": "disbursement",
        "how:nettingBasis": "net",
        "how:crsPurpose": "health",
    }
    names = [
        {"kind": "slot", "origin": "asked", "about": about, "label": label}
        for about, label in slots.items()
    ]

    assert concept_label({"names": names}) == "health"
    assert concept_label({"names": names[:2]}) is None


def test_a_part_read_with_its_definition_states_the_codes_each_slot_admits() -> None:
    """A part read with its dataset's definition states the codes each slot it binds
    admits, the health purpose widened to the children the part's assumption lists; read
    with no definition it states none."""
    widened = {
        "code": "expanded_to_children",
        "about": "how:crsPurpose",
        "value": [{"id": "CRSPurposeCode121"}],
    }
    part = {**_one_part("definite")["parts"][0], "assumptions": [widened]}
    definition = identity_v2.made(
        shape={"measure": "amount", "slots": {"crsPurpose": "CRSPurposeCode120"}}
    )

    assert source_of_answer(part, definition=definition).slot_codes == {
        "crsPurpose": ("CRSPurposeCode120", "CRSPurposeCode121")
    }
    assert source_of_answer(part).slot_codes is None


@pytest.mark.parametrize("warned", [(), ("sums_components",), ("splices_components",)])
def test_a_held_v2_block_reads_its_identity_open_roles_and_components_off_the_wire(
    warned: tuple[str, ...],
) -> None:
    """A held block keeping a `/v2` part reads with the definition dfo-apis stores for
    its dataset: the definition is its identity, each role the definition leaves open
    and the part's names do not bind is an open entity axis, and the part's
    `sums_components` or `splices_components` warning says the mint adds or splices
    its members. A block with no definition holds none of the three."""
    answer = _one_part("definite")
    part = {
        **answer["parts"][0],
        "names": _UK_ODA_NAMES,
        "warnings": [{"code": code, "severity": "info"} for code in warned],
    }
    (block,) = outcome_from_answer({**answer, "parts": [part]}).blocks
    definition = identity_v2.made(
        shape={"measure": "amount"},
        roles={"provider": ["country/GBR"]},
        open_roles=["provider", "recipient"],
        window={"kind": "all"},
    )

    source = block_source(block, definition=definition)
    bare = block_source(block)

    assert source.identity == definition
    assert source.open_entity_axes == (OpenEntityAxis(column="destination"),)
    assert source.sums_components is (True if "sums_components" in warned else None)
    assert source.splices_components is (True if "splices_components" in warned else None)
    assert (bare.identity, bare.open_entity_axes) == (None, None)


@pytest.mark.parametrize(
    ("axis", "roles", "named", "open_axes"),
    [
        ("place", {}, [], (OpenEntityAxis(column="observationAbout", member_count=210),)),
        ("place", {"place": ["country/KEN"]}, [], ()),
        (
            "place",
            {},
            [{"about": "where:", "kind": "place", "label": "Kenya", "node": "country/KEN"}],
            (),
        ),
        (
            "provider",
            {"recipient": ["country/KEN"]},
            [],
            (OpenEntityAxis(column="origin", member_count=210),),
        ),
    ],
    ids=["every_place", "definition_binds_a_place", "names_bind_a_place", "every_provider"],
)
def test_a_role_the_part_counts_and_its_definition_binds_none_of_is_open(
    axis: str,
    roles: dict[str, Any],
    named: list[dict[str, Any]],
    open_axes: tuple[OpenEntityAxis, ...],
) -> None:
    """A part counting entities on a role, as GDP across 210 places or CRS ODA to
    Kenya from 74 providers does, holds that role open where neither its definition
    nor its names bind it, though the definition's `open_roles` do not list it: the
    place axis is never listed, and the CRS publishes no total over providers."""
    answer = _one_part("definite")
    part = {
        **answer["parts"][0],
        "names": [
            {"kind": "measure", "label": "GDP", "node": "amount", "origin": "asked"},
            *({**name, "origin": "asked"} for name in named),
        ],
        "entity_axes": [{"role": axis, "members": 210}],
    }
    (block,) = outcome_from_answer({**answer, "parts": [part]}).blocks
    definition = identity_v2.made(shape={"measure": "amount"}, roles=roles)

    assert block_source(block, definition=definition).open_entity_axes == open_axes


def test_a_part_states_its_served_series_open_axes_open_roles_members_and_provider() -> None:
    """A definite part's members state how many series the mint serves, its open axes
    whether its members sum over each and whether its definition binds it, its entity axes how many members each open role
    counts, and its active provider alternative the provider option it counts. A role
    the part's names bind is not open, and one its entity axes do not count states no
    count."""
    answer = _one_part("definite")
    part = {
        **answer["parts"][0],
        "names": _UK_ODA_NAMES,
        "members": {"count": 3, "exact": True, "served": 2},
        "open_axes": [
            {"axis": "crsCooperationModality", "summable": True},
            {"axis": "aidType", "summable": False},
            {"axis": "crsPurpose", "summable": True, "bound": True},
        ],
        "entity_axes": [{"role": "recipient", "members": 140}],
        "alternatives": [
            {
                "relation": "scope",
                "axis": "flow_scope",
                "id": "flow_scope:bilateral",
                "label": "Bilateral aid only",
                "active": True,
            },
            {
                "relation": "scope",
                "axis": "flow_scope",
                "id": "flow_scope:inclusive",
                "label": "With imputed multilateral aid",
            },
        ],
    }
    (block,) = outcome_from_answer({**answer, "parts": [part]}).blocks
    definition = identity_v2.made(
        roles={"provider": ["country/GBR"]}, open_roles=["place", "provider", "recipient"]
    )

    source = block_source(block, definition=definition)

    assert source.served_count == 2
    assert source.open_axes == (
        OpenAxis(property="crsCooperationModality", summable=True),
        OpenAxis(property="aidType", summable=False),
        OpenAxis(property="crsPurpose", summable=True, bound=True),
    )
    assert source.open_entity_axes == (
        OpenEntityAxis(column="destination", member_count=140),
        OpenEntityAxis(column="observationAbout"),
    )
    assert source.provider_counted == "Bilateral aid only"


_NOMINAL = identity_v2.made(shape={"measurement_qualifier": "Nominal"})
_CONSTANT_2015 = {"currency": "USD", "prices": "constant", "base_year": 2015}


@pytest.mark.parametrize(
    ("served", "definition", "unit"),
    [
        (constant_usd(2024), _NOMINAL, ("USD", "constant", 2024)),
        (None, {**_NOMINAL, "unit": _CONSTANT_2015}, ("USD", "constant", 2015)),
    ],
    ids=["part_states_it", "definition_where_part_lists_none"],
)
def test_a_source_reads_its_part_s_unit_in_force_before_its_definition(
    served: dict[str, Any] | None,
    definition: dict[str, Any],
    unit: tuple[str, str, int],
) -> None:
    """A source's unit is the unit in force its `/v2` part's active unit option states,
    whatever its definition says of its prices. A part listing no unit option leaves it to
    the unit the definition states."""
    block = v2_block(served=served or CURRENT_USD, spec_id="spec_" + "a" * 32)
    part = dict(answered_part(block) or {})
    if served is None:
        part["alternatives"] = []

    source = source_of_answer(part, definition=definition)

    assert tuple(source_unit(source)) == unit


@pytest.mark.parametrize(
    ("fixture", "words"),
    [
        (
            "dataset--series-debt-stock-kenya-ghana--recording.searches_0_envelope.json",
            {"country/GHA": "Ghana", "country/KEN": "Kenya"},
        ),
        (
            "share_of--share-g7-africa-of-g7-developing-inclusive--recording.searches_1_envelope.json",
            {
                "DACAfrica": "Africa (DAC)",
                "GroupOfSeven": "Group of Seven",
                "DACDevelopingCountries": "developing countries (DAC)",
            },
        ),
    ],
    ids=["countries", "group-first"],
)
def test_each_member_of_a_named_set_binds_in_its_own_name(
    fixture: str, words: dict[str, str]
) -> None:
    """A set the question named one by one, "Kenya and Ghana", holds the sentence's words
    at its first member's node; a row no sent row pairs with takes that member's own name,
    a group's included."""
    (part, *_) = json.loads((_FIXTURES / fixture).read_text())["parts"]
    sent = [{"text": "the first place"}, {"text": "the second place"}]

    rows = bound_rows(part, sent=sent)

    assert {row.identity: row.text for row in rows} == words


@pytest.mark.parametrize(
    ("fixture", "ref", "count"),
    [
        (
            "rank--rank-bottom-five-african-oda-2021--recording.searches_0_envelope.json",
            "africa",
            54,
        ),
        (
            "rank--rank-dac-humanitarian-2023--recording.searches_0_envelope.json",
            "groups/OECD.DAC",
            32,
        ),
    ],
)
def test_a_set_read_as_its_members_holds_each_party_of_its_column(
    fixture: str, ref: str, count: int
) -> None:
    """dfo-apis states a set where a side binds exactly the set's members."""
    (part, *_) = json.loads((_FIXTURES / fixture).read_text())["parts"]

    source = source_of_answer(part)

    (group,) = source.groups
    held = {one.ref for one in source.entities if one.role == group.role}
    assert (group.ref, len(group.members), set(group.members)) == (ref, count, held)


_LATEST = identity_v2.made(window={"kind": "latest"})
_NAMED = identity_v2.made(window={"kind": "range", "from": 2025, "to": 2025})


def _counted(*years: dict[str, int], served: int = 2025) -> dict[str, Any]:
    """The coverage of a part serving `served`, whose `recent_years` are `years`."""
    return {"coverage": {"from": served, "to": served, "recent_years": list(years)}}


@pytest.mark.parametrize(
    ("part", "definition", "line"),
    [
        (
            _counted(
                {"year": 2025, "providers": 55},
                {"year": 2024, "providers": 1064},
                {"year": 2023, "providers": 61},
            ),
            _LATEST,
            "years: 55 providers have data for 2025 (served), 1,064 for 2024, 61 for 2023",
        ),
        (
            _counted(
                {"year": 2025, "recipients": 9}, {"year": 2024, "recipients": 141}, served=2024
            ),
            _LATEST,
            "years: 9 recipients have data for 2025, 141 for 2024 (served)",
        ),
        (
            _counted({"year": 2025, "providers": 55}, {"year": 2024, "providers": 64}),
            _NAMED,
            None,
        ),
        (
            _counted({"year": 2025, "providers": 39}, {"year": 2024, "providers": 39}),
            _LATEST,
            None,
        ),
        (
            _counted(
                {"year": 2025, "providers": 9, "recipients": 141},
                {"year": 2024, "providers": 8, "recipients": 150},
            ),
            _LATEST,
            None,
        ),
        (
            _counted({"year": 2024, "providers": 55}, {"year": 2023, "providers": 64}),
            _LATEST,
            None,
        ),
        ({"coverage": {"from": 2025, "to": 2025}}, _LATEST, None),
    ],
    ids=[
        "newest_served",
        "earlier_served",
        "year_named",
        "same_counts",
        "both_sides_open",
        "served_year_not_counted",
        "older_api",
    ],
)
def test_a_latest_read_counts_the_members_of_the_years_around_it(
    part: dict[str, Any], definition: dict[str, Any], line: str | None
) -> None:
    assert years_beside(part, definition) == line


def test_the_counts_of_the_years_around_a_latest_read_reach_its_reading_and_its_source() -> None:
    """The model reads them in its search answer, and the plan keeps them with the source."""
    spec_id = "spec_" + "a" * 32
    block = v2_block(spec_id=spec_id)
    part = answered_part(block)
    assert part is not None
    counted = {
        **part,
        **_counted({"year": 2025, "providers": 55}, {"year": 2024, "providers": 64}),
    }
    line = "years: 55 providers have data for 2025 (served), 64 for 2024"
    digest = {
        "part_digests": [
            {
                "variable": "aid",
                "status": "definite",
                "spec_id": spec_id,
                "spec_block": entry_block(counted),
            }
        ]
    }

    (read,) = store_search({}, {**digest, "definitions": {spec_id: _LATEST}})
    (unread,) = store_search({}, digest)

    assert read["years_beside"] == line
    assert "years_beside" not in unread
    assert source_of_answer(counted, definition=_LATEST).years_beside == line
