"""A `search` answer and a stored spec block read into selectable sources and named sets."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from harness.agents.planner.submit.alignment.bases import _Flows
from harness.agents.planner.submit.alignment.pins import NARROWING_SLOTS
from harness.pipeline.evidence.entities import named_members, own_parties, resolve_group
from harness.plan.model.requirements import Entity
from harness.plan.search.answer import (
    _entities,
    entry_block,
    outcome_from_answer,
    source_of_answer,
)
from harness.plan.search.breakdowns import breakdown_level
from harness.plan.search.envelope import (
    DiscoveryStatus,
    paired_sets,
    readable_source,
    source_from_spec_block,
    with_origin_showing_keys,
    with_switched_names,
)
from harness.plan.search.families import (
    FamilyOverlap,
    UnreadSlotBindingError,
    definition_slot_codes,
    entity_scopes_disjoint,
    family_overlap,
    is_family,
    pinned_stat_var,
    stat_var_count,
)
from harness.plan.search.groups import (
    Containment,
    MembersAnswer,
    WholeSide,
    answer_groups,
    members_reading,
    parties_outside,
    source_whole_side,
    wire_groups,
)
from harness.plan.terms.records import Breakdown, BreakdownDimension
from harness.plan.terms.workflow import (
    BoundEntity,
    OpenEntityAxis,
    ResolvedEntity,
    ResolvedGroup,
    SelectedSource,
)
from testkit import identity_v2

from ...support.agents.v2_flow_parts import FlowDataset
from ...support.pipeline.converted_blocks import converted_block

SPEC_KENYA = "spec_" + "a" * 32
SPEC_OTHER = "spec_" + "b" * 32


def _v1_spec(spec_id: str = SPEC_KENYA, **resolved: Any) -> dict[str, Any]:
    """A stored conversation has such blocks, which are read only once converted."""
    fields: dict[str, Any] = {
        "rendered_sentence": "external debt service paid by Kenya, 2015 to 2024",
        "coverage": {
            "kind": "exact",
            "has_data": True,
            "observation_count": 10,
            "window": {"start_year": 2010, "end_year": 2024},
        },
        "stat_vars": {"member_count": 1, "member_count_exact": True, "served_count": 1},
        "entities": [{"role": "destination", "label": "Kenya", "ref": "country/KEN"}],
    }
    return {
        "spec_id": spec_id,
        "resolved": fields | resolved,
        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": {"stat_var": "x"}},
    }


def _part(status: str, **fields: Any) -> dict[str, Any]:
    return {"index": 0, "status": status, "names": [], "alternatives": [], **fields}


def _definite(spec_id: str = SPEC_KENYA, **fields: Any) -> dict[str, Any]:
    return _part(
        "definite",
        dataset={"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        sentence="external debt service paid by Kenya, 2015 to 2024",
        **fields,
    )


def _answer(*parts: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {"parts": list(parts), **fields}


def test_a_no_data_part_carries_a_reason_this_service_does_not_yet_recognise() -> None:
    outcome = outcome_from_answer(
        _answer(_part("no_data", refusal={"code": "brand_new_reason", "detail": "none held"}))
    )

    assert outcome.status is DiscoveryStatus.NO_DATA
    assert outcome.reason == "brand_new_reason"
    assert outcome.detail == "none held"
    assert outcome.sources == ()


def test_unsupported_carries_the_detail_and_names_no_source() -> None:
    outcome = outcome_from_answer(
        _answer(_part("unsupported", refusal={"code": "unit_unsupported", "detail": "no unit"}))
    )

    assert outcome.status is DiscoveryStatus.UNSUPPORTED
    assert outcome.detail == "no unit"
    assert outcome.reason is None
    assert outcome.sources == ()


def test_an_unrecognised_status_is_refused() -> None:
    with pytest.raises(ValueError, match="unrecognised status 'partial'"):
        outcome_from_answer(_answer(_part("partial")))


def test_an_answer_with_other_than_one_part_is_refused() -> None:
    # A compound answer has no single status.
    with pytest.raises(ValueError, match="2 parts"):
        outcome_from_answer(_answer(_definite(), _part("no_data")))
    with pytest.raises(ValueError, match="0 parts"):
        outcome_from_answer(_answer())


def test_answer_level_warnings_come_before_the_parts_own() -> None:
    answer = _answer(
        _definite(warnings=[{"code": "time_dropped", "severity": "info", "detail": "dropped"}]),
        warnings=[{"code": "role_dropped", "severity": "warning", "detail": "role dropped"}],
    )

    outcome = outcome_from_answer(answer)

    assert [(w.code, w.severity, w.message) for w in outcome.warnings] == [
        ("role_dropped", "warning", "role dropped"),
        ("time_dropped", "info", "dropped"),
    ]


def test_a_warning_with_an_unknown_code_or_severity_is_carried_not_refused() -> None:
    answer = _answer(
        _part("no_data", refusal={"code": "none"}, warnings=[{"code": "new", "severity": "fatal"}])
    )

    (warning,) = outcome_from_answer(answer).warnings

    assert (warning.code, warning.severity, warning.message) == ("new", "fatal", "")


def test_a_readable_source_is_none_with_a_warning_for_an_unusable_block(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unusable block has no `/v2` part, and is logged once."""
    part = _definite()
    block = entry_block(part)
    assert readable_source(block) == source_from_spec_block(block)
    with caplog.at_level("WARNING", logger="harness.plan.search.envelope"):
        assert readable_source({"spec_id": SPEC_KENYA, "resolved": {}}) is None
    assert [record.levelname for record in caplog.records] == ["WARNING"]


def test_a_block_stored_with_a_second_copy_of_its_part_reads_as_one_without() -> None:
    """An earlier build stored what the part resolved to a second time, under `resolved`."""
    block = entry_block(_definite())
    stored = {**block, "resolved": {"rendered_sentence": "Another sentence", "provider": "x"}}

    assert source_from_spec_block(stored) == source_from_spec_block(block)


def test_a_block_carries_its_rows_back_into_the_source() -> None:
    rows = [
        BoundEntity(identity="country/COD", text="Congo", role="from", refs=("country/COD",)),
        BoundEntity(identity="country/COG", text="Congo", role="to", refs=("country/COG",)),
    ]
    part = _definite()
    block = {
        **entry_block(part),
        "_bound_refs": [row.model_dump(mode="json") for row in rows],
    }

    assert source_from_spec_block(block).bound_refs == tuple(rows)


def test_a_block_holding_bound_refs_by_text_is_not_usable() -> None:
    part = _definite()
    block = {
        **entry_block(part),
        "_bound_refs": {"congo": ["country/COD", "country/COG"]},
    }

    with pytest.raises(ValueError, match="not usable as a source"):
        source_from_spec_block(block)


@pytest.mark.parametrize(
    ("members", "family", "counted"),
    [
        ({"count": 1, "served": 1}, False, 1),
        ({"count": 3, "served": 3}, True, 3),
        ({"count": 1}, True, 1),
        ({}, True, 0),
    ],
    ids=["one-served", "several-served", "unsettled-one-confirmed", "nothing-stated"],
)
def test_a_source_is_one_statvar_exactly_when_search_states_it_serves_one(
    members: dict[str, int], family: bool, counted: int
) -> None:
    """Search states a count only once the membership settled. An unsettled one reads as a family."""
    source = outcome_from_answer(_answer(_definite(members=members))).sources[0]

    assert is_family(source) is family
    assert stat_var_count(source) == counted


@pytest.mark.parametrize(
    ("identity", "pinned"),
    [
        (identity_v2.made(shape={"variable": "Count_Person"}), "Count_Person"),
        (identity_v2.made(shape={"population_type": "Person"}), None),
        ({"shape": {"kind": "stat_var", "id": "Count_Person"}}, None),
        (identity_v2.made(), None),
        (None, None),
    ],
    ids=["pinned", "described", "version-1-pin", "no-shape", "no-identity"],
)
def test_only_a_pinned_identity_names_its_statvar(
    identity: dict[str, Any] | None, pinned: str | None
) -> None:
    assert pinned_stat_var(identity) == pinned


# The codes the code index widened a slot's named codes to, as route 4 states them.
_HEALTH_WIDENED = {
    "code": "expanded_to_children",
    "about": "how:crsPurpose",
    "value": [
        {"id": "CRSPurposeCode121", "label": "general health"},
        {"id": "CRSPurposeCode12220", "label": "basic health care"},
    ],
}


@pytest.mark.parametrize(
    ("slots", "assumptions", "codes"),
    [
        pytest.param(
            {"crsPurpose": "CRSPurposeCode120"},
            [_HEALTH_WIDENED],
            {"crsPurpose": ("CRSPurposeCode120", "CRSPurposeCode121", "CRSPurposeCode12220")},
            id="a-node-and-its-widening",
        ),
        pytest.param(
            {"crsTypeOfFlow": "CRSTypeOfFlow10"},
            [_HEALTH_WIDENED],
            {"crsTypeOfFlow": ("CRSTypeOfFlow10",)},
            id="a-node-nothing-widens",
        ),
        pytest.param(
            {"crsPurpose": {"exact": "CRSPurposeCode120"}},
            [_HEALTH_WIDENED],
            {"crsPurpose": ("CRSPurposeCode120",)},
            id="an-exact-code",
        ),
        pytest.param(
            {"crsPurpose": {"set": ["CRSPurposeCode120", "CRSPurposeCode110"]}},
            [_HEALTH_WIDENED],
            {
                "crsPurpose": (
                    "CRSPurposeCode110",
                    "CRSPurposeCode120",
                    "CRSPurposeCode121",
                    "CRSPurposeCode12220",
                )
            },
            id="a-set-and-its-widening",
        ),
        pytest.param(
            {"crsPurpose": {"set": ["CRSPurposeCode120", "CRSPurposeCode110"]}},
            [],
            {"crsPurpose": None},
            id="a-set-no-assumption-widens",
        ),
        pytest.param(
            {"crsPurpose": {"absent": True}, "crsChannel": None},
            [_HEALTH_WIDENED],
            {},
            id="absent-and-unbound",
        ),
    ],
)
def test_a_definition_slot_admits_its_named_codes_and_their_widening(
    slots: dict[str, Any], assumptions: list[dict[str, Any]], codes: dict[str, Any]
) -> None:
    definition = identity_v2.made(shape={"measure": "amount", "slots": slots})

    assert definition_slot_codes(definition, {"assumptions": assumptions}) == codes


@pytest.mark.parametrize(
    "definition",
    [
        identity_v2.made(shape={"variable": "Count_Person"}),
        {"shape": {"kind": "statvar_schema", "slots": []}},
        None,
    ],
    ids=["pinned", "version-1", "none"],
)
def test_only_a_described_definition_states_slot_codes(definition: dict[str, Any] | None) -> None:
    assert definition_slot_codes(definition, {"assumptions": [_HEALTH_WIDENED]}) is None


def test_a_slot_bound_in_a_form_no_reader_reads_is_refused() -> None:
    """Its codes are unknown, and a slot left out would admit every code."""
    health = identity_v2.edited(
        "absent",
        shape={**identity_v2.vector("absent")["shape"], "slots": {"sector": "Health"}},
    )
    unread = copy.deepcopy(health)
    unread["shape"]["slots"]["sector"] = {"absent": False}
    sources = [
        SelectedSource(
            spec_id="spec_" + digit * 32, sentence="aid", has_data=True, identity=identity
        )
        for digit, identity in (("1", unread), ("2", health))
    ]

    assert family_overlap(*sources) is FamilyOverlap.UNDECIDED
    with pytest.raises(UnreadSlotBindingError):
        definition_slot_codes(unread, {})


def test_every_reader_of_an_unread_slot_binding_answers_it_as_unknown() -> None:
    """The unknown keeps two parts' flows together, and gives no breakdown level and no source."""
    health = identity_v2.edited(
        "absent",
        shape={
            **identity_v2.vector("absent")["shape"],
            "slots": {"crsPurpose": "CRSPurposeCode120"},
        },
    )
    unread = copy.deepcopy(health)
    unread["shape"]["slots"]["crsPurpose"] = {"absent": False}
    source = SelectedSource(
        spec_id="spec_" + "1" * 32, sentence="aid", has_data=True, identity=unread
    )

    assert breakdown_level(Breakdown(dimension=BreakdownDimension.SECTOR, level=0), source) is None
    flows = _Flows.of_definition(unread, {})
    assert flows.slots == dict.fromkeys(NARROWING_SLOTS)
    assert flows.meet(_Flows.of_definition(health, {}))
    with pytest.raises(ValueError, match="unreadably"):
        source_of_answer({"dataset": {"id": source.spec_id}}, definition=unread)


def test_a_resubmit_posts_each_set_without_its_total() -> None:
    """A set read as its published total and one read as its members post alike."""
    names = [
        {
            "kind": "recipient",
            "about": "where:",
            "node": "DACAfrica",
            "label": "Africa",
            "origin": "asked",
            "total_of": "africa",
        },
        {"kind": "recipient", "node": "africa", "label": "Africa", "origin": "asked"},
        {
            "kind": "provider",
            "about": "origin:",
            "node": "GroupOfSeven",
            "label": "G7",
            "origin": "asked",
        },
        {
            "kind": "provider",
            "node": "country/FRA",
            "label": "France",
            "origin": "asked",
            "member_of": "GroupOfSeven",
        },
    ]
    source = outcome_from_answer(_answer(_definite(names=names))).sources[0]

    assert [(group.role, group.ref, group.total) for group in source.groups] == [
        ("destination", "africa", "DACAfrica"),
        ("origin", "GroupOfSeven", None),
    ]
    assert wire_groups(source.groups) == {
        "destination": {"label": "Africa", "ref": "africa"},
        "origin": {"label": "G7", "ref": "GroupOfSeven"},
    }


# "the DAC" bound to its registry id alone, "DAC countries" to its published total and members, and
# "Kenya".
_DAC_ROWS = [
    BoundEntity(identity="the DAC", text="the DAC", refs=("groups/OECD.DAC",)),
    BoundEntity(
        identity="DAC countries",
        text="DAC countries",
        refs=("DACCountriesTotal", "country/DEU", "country/FRA"),
    ),
    BoundEntity(identity="country/KEN", text="Kenya", refs=("country/KEN",)),
]
_DAC_MENTIONS = [{"text": "the CRS", "ref": "oecd/dac/crs", "polarity": "include"}]


def _dac_block(
    spec_id: str,
    *,
    members: tuple[str, ...],
    provenance: str | None,
    member_role: str = "origin",
) -> dict[str, Any]:
    """Aid from DAC `members` to Kenya. With no `provenance`, the block states no dataset."""
    facets = {"provenance": {"basis": "bound", "ref": provenance, "label": provenance}}
    return converted_block(
        _v1_spec(
            spec_id,
            entities=[
                *({"role": member_role, "label": ref, "ref": ref} for ref in members),
                {"role": "destination", "label": "Kenya", "ref": "country/KEN"},
            ],
            entity_groups={
                "origin": {
                    "label": "OECD Development Assistance Committee",
                    "group_id": "groups/OECD.DAC",
                }
            },
            facets=facets if provenance is not None else {},
        )
    )


_BOTH = ("country/DEU", "country/FRA")


@pytest.mark.parametrize(
    ("before", "members", "provenance", "kept", "mentions", "member_role"),
    [
        pytest.param(
            "oecd/dac/crs",
            _BOTH,
            "oecd/dac/crs",
            ("the DAC", "DAC countries", "Kenya"),
            True,
            "origin",
            id="same-parties",
        ),
        # The same members on the recipient column are other parties.
        pytest.param(
            "oecd/dac/crs",
            _BOTH,
            "oecd/dac/crs",
            ("Kenya",),
            True,
            "destination",
            id="same-members-on-another-role",
        ),
        # Germany is gone from the donor side, so neither set row names what the block binds, though
        # it states the registry id the switch posted.
        pytest.param(
            "oecd/dac/crs",
            ("country/FRA",),
            "oecd/dac/crs",
            ("Kenya",),
            True,
            "origin",
            id="a-member-dropped",
        ),
        pytest.param(
            "oecd/dac/crs",
            _BOTH,
            "oecd/dac2a",
            ("the DAC", "DAC countries", "Kenya"),
            False,
            "origin",
            id="other-source",
        ),
        pytest.param(
            None,
            _BOTH,
            None,
            ("the DAC", "DAC countries", "Kenya"),
            False,
            "origin",
            id="no-source",
        ),
    ],
)
def test_a_compiled_block_carries_the_origins_rows_that_still_name_its_parties(
    before: str | None,
    members: tuple[str, ...],
    provenance: str | None,
    kept: tuple[str, ...],
    mentions: bool,
    member_role: str,
) -> None:
    origin = {
        **_dac_block(SPEC_KENYA, members=_BOTH, provenance=before),
        "_bound_refs": [row.model_dump(mode="json") for row in _DAC_ROWS],
        "_resolved_sources": _DAC_MENTIONS,
    }

    carried = source_from_spec_block(
        with_origin_showing_keys(
            _dac_block(SPEC_OTHER, members=members, provenance=provenance, member_role=member_role),
            origin=origin,
        )
    )

    assert tuple(row.text for row in carried.bound_refs) == kept
    assert [m.model_dump(mode="json") for m in carried.resolved_sources] == (
        _DAC_MENTIONS if mentions else []
    )


_G7 = tuple(f"country/{code}" for code in ("CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "USA"))


def _g7_block(spec_id: str, members: tuple[str, ...]) -> dict[str, Any]:
    """Aid from G7 `members` to Kenya, as a converted conversation has it."""
    return converted_block(
        _v1_spec(
            spec_id,
            entities=[
                *({"role": "origin", "label": ref, "ref": ref} for ref in members),
                {"role": "destination", "label": "Kenya", "ref": "country/KEN"},
            ],
            entity_groups={"origin": {"label": "Group of Seven", "ref": "GroupOfSeven"}},
        )
    )


@pytest.mark.parametrize(
    ("members", "named"),
    [
        pytest.param(_G7, _G7, id="same-members"),
        # Search restores the posted set over the one member left, so the block states the set's
        # ref, but "G7" is not that member.
        pytest.param(("country/DEU",), (), id="narrowed"),
    ],
)
def test_a_set_named_by_its_ref_alone_names_the_compiled_block_only_over_the_same_members(
    members: tuple[str, ...], named: tuple[str, ...]
) -> None:
    origin = {
        **_g7_block(SPEC_KENYA, _G7),
        "_bound_refs": [{"identity": "g7", "text": "g7", "refs": ["GroupOfSeven"]}],
    }

    carried = source_from_spec_block(
        with_origin_showing_keys(_g7_block(SPEC_OTHER, members), origin=origin)
    )

    g7 = Entity(name="G7", role="donor", members=True)
    assert tuple(one.ref for one in named_members(g7, carried)) == named


_DEU, _FRA, _KOR = (
    {"role": "origin", "label": label, "ref": ref}
    for label, ref in (
        ("Germany", "country/DEU"),
        ("France", "country/FRA"),
        ("South Korea", "country/KOR"),
    )
)
_ALL_DONORS = {"role": "origin", "label": "All donors", "ref": "DACAllDonors"}
_DAC_TOTAL = {"role": "origin", "label": "DAC countries, total", "ref": "DACCountriesTotal"}
_KENYA = {"role": "destination", "label": "Kenya", "ref": "country/KEN", "asked": True}
_UGANDA = {"role": "destination", "label": "Uganda", "ref": "country/UGA"}
_LOW_INCOME = {"label": "the 2 low-income countries", "ref": "LowIncome"}


@pytest.mark.parametrize(
    ("origin", "bound", "name", "members", "named"),
    [
        pytest.param(
            {
                "entities": (_DEU, _FRA),
                "groups": {"origin": {"label": "DAC countries", "ref": "DAC"}},
            },
            (_DEU, _FRA, _KOR),
            "DAC countries",
            True,
            ("country/DEU", "country/FRA", "country/KOR"),
            id="members-and-another",
        ),
        pytest.param(
            {
                "entities": (_DEU, _FRA),
                "groups": {"origin": {"label": "DAC countries", "ref": "DAC"}},
            },
            (_DAC_TOTAL,),
            "DAC countries",
            False,
            ("DACCountriesTotal",),
            id="members-to-their-total",
        ),
        pytest.param(
            {
                "entities": (_ALL_DONORS,),
                "totals": {"origin": {"label": "All donors", "ref": "AllDonors"}},
            },
            (_ALL_DONORS,),
            "All donors",
            False,
            ("DACAllDonors",),
            id="the-same-total",
        ),
        pytest.param(
            {"entities": (_KENYA, _UGANDA), "groups": {"destination": _LOW_INCOME}},
            (_UGANDA,),
            "the 2 low-income countries",
            False,
            ("country/UGA",),
            id="an-income-group-less-a-member",
        ),
        pytest.param(
            {"entities": (_KENYA,)}, (_KENYA,), "Kenya", False, ("country/KEN",), id="a-country"
        ),
        pytest.param({"entities": (_KENYA,)}, (_UGANDA,), "Kenya", False, (), id="another-country"),
    ],
)
def test_a_switched_dataset_keeps_the_names_its_origins_parties_had(
    origin: dict[str, Any],
    bound: tuple[dict[str, Any], ...],
    name: str,
    members: bool,
    named: tuple[str, ...],
) -> None:
    """The set asked for names what the definition binds in its place. A lone party names only
    itself.
    """
    asked = FlowDataset(SPEC_KENYA, "Aid", **origin).pin().block
    # A described part names its parties as asked, whatever words the search had.
    stored = entry_block(FlowDataset(SPEC_OTHER, "Aid", entities=bound).part)
    assert asked is not None
    role = "donor" if bound[0]["role"] == "origin" else "recipient"
    entity = Entity(name=name, role=role, members=members)

    once = with_switched_names(stored, origin=asked)
    twice = with_switched_names(stored, origin=once)

    for block in (once, twice):
        source = source_from_spec_block(block)
        assert tuple(one.ref for one in named_members(entity, source)) == named
        if source.groups and not source.groups[0].reads_total:
            assert tuple(one.ref for one in own_parties(entity, source)) == named


# Recorded: a flow to Africa and to developing countries, each read as its published total.
_TWO_SETS = json.loads(
    (
        Path(__file__).parents[4]
        / "data-mcp/tests/fixtures-v2"
        / "share_of--share-g7-africa-of-g7-developing-inclusive--recording.searches_1_envelope.json"
    ).read_text()
)["parts"][0]


def _to_africa_and(africa: list[dict[str, Any]]) -> dict[str, Any]:
    names = [name for name in _TWO_SETS["names"] if name.get("node") != "DACAfrica"]
    recipients = [{"kind": "recipient", "origin": "asked"} | name for name in africa]
    return entry_block({**_TWO_SETS, "names": [*recipients, *names]})


def test_a_switch_tells_two_sets_on_one_side_apart() -> None:
    """A switch of Africa's reading leaves the developing countries' total as it is."""
    stated = entry_block(_TWO_SETS)
    measured = with_switched_names(copy.deepcopy(stated), origin=stated)
    assert paired_labels(stated, measured) == {
        "Africa (DAC)": "Africa (DAC)",
        "Group of Seven": "Group of Seven",
        "developing countries (DAC)": "developing countries (DAC)",
    }

    countries = [
        {"label": "Kenya", "node": "country/KEN"},
        {"label": "Uganda", "node": "country/UGA"},
    ]
    asked = _to_africa_and(
        [
            {"label": "the 2 countries in Africa", "node": "africa"},
            *({**country, "member_of": "africa"} for country in countries),
        ]
    )
    asked["_bound_refs"] = [
        {"identity": "Africa", "text": "Africa", "refs": ["africa", "country/KEN", "country/UGA"]},
        {
            "identity": "developing countries",
            "text": "developing countries",
            "refs": ["DACDevelopingCountries"],
        },
    ]
    residual = {"label": "Africa, unallocated", "node": "DACAfricaUnallocated"}
    switched = with_switched_names(_to_africa_and([*countries, residual]), origin=asked)

    assert paired_labels(asked, switched) == {
        "the 2 countries in Africa": "Africa",
        "Group of Seven": "Group of Seven",
        "developing countries (DAC)": "developing countries (DAC)",
    }
    source = source_from_spec_block(switched)
    africa = Entity(name="Africa", role="recipient", members=True)
    assert [one.ref for one in named_members(africa, source)] == [
        "country/KEN",
        "country/UGA",
        "DACAfricaUnallocated",
    ]
    developing = resolve_group(Entity(name="developing countries", role="recipient"), source)
    assert developing is not None
    assert developing.total == "DACDevelopingCountries"


def paired_labels(before: dict[str, Any], after: dict[str, Any]) -> dict[str, str | None]:
    pairs = paired_sets(source_from_spec_block(before).groups, source_from_spec_block(after).groups)
    return {old.label: new.label if new is not None else None for old, new in pairs}


_ASIA = WholeSide(
    bound=("DACAsia",),
    group=ResolvedGroup(
        role="destination", label="Asia", total="DACAsia", members=("country/IND",)
    ),
)


_AFRICA = WholeSide(
    bound=("DACAfrica",),
    group=ResolvedGroup(
        role="destination", label="Africa", total="DACAfrica", members=("country/KEN",)
    ),
)


@pytest.mark.parametrize(
    ("whole", "exact", "held"),
    [
        pytest.param([_ASIA], False, Containment(outside=("country/KEN",)), id="one-total"),
        pytest.param([_ASIA, _AFRICA], False, Containment(), id="union-holds"),
        pytest.param(
            [_ASIA, WholeSide(bound=())], False, Containment(), id="union-with-an-open-side"
        ),
        pytest.param(
            [WholeSide(bound=("africa",))],
            False,
            Containment(unshown=("country/KEN",)),
            id="ungrouped-unshown",
        ),
        pytest.param(
            [WholeSide(bound=("africa",))],
            True,
            Containment(outside=("country/KEN",)),
            id="ungrouped-exact",
        ),
        pytest.param(
            [WholeSide(bound=("africa",)), _ASIA],
            False,
            Containment(unshown=("country/KEN",)),
            id="union-unshown-beats-outside",
        ),
    ],
)
def test_a_whole_holds_a_party_one_of_its_datasets_holds(
    whole: list[WholeSide], exact: bool, held: Containment
) -> None:
    """The whole shows Kenya outside only where every one of its datasets does.

    A dataset binding a party with no named set shows nothing unless what it binds is all it has.
    """
    assert parties_outside(["country/KEN"], whole, part_group=None, bound_is_exact=exact) == held


@pytest.mark.parametrize("key", ["destination", "recipient", "debtor"])
def test_a_sources_whole_side_reads_its_identity_by_the_side_each_key_names(
    source: Callable[..., SelectedSource], key: str
) -> None:
    found = source(identity={"stat_var": "ODA", "entities": {key: ["country/KEN"]}})

    sides = (source_whole_side(found, "destination"), source_whole_side(found, "origin"))

    assert sides == (WholeSide(bound=("country/KEN",)), WholeSide(bound=()))


def _provider(node: str, label: str, **stated: str) -> dict[str, str]:
    return {"kind": "provider", "node": node, "label": label, "origin": "asked", **stated}


@pytest.mark.parametrize(
    ("names", "groups", "served"),
    [
        pytest.param(
            [_provider("DACAfrica", "Africa, total", total_of="africa", about="origin:")],
            [("africa", "africa", "DACAfrica")],
            ["DACAfrica"],
            id="total-under-the-groups-node",
        ),
        pytest.param(
            [
                _provider("DACAfrica", "Africa, total", total_of="africa", about="origin:"),
                _provider("africa", "Africa"),
                _provider("country/IND", "India", about="origin:"),
            ],
            [("africa", "Africa", "DACAfrica")],
            ["DACAfrica", "country/IND"],
            id="total-beside-the-groups-node-and-another-party",
        ),
        pytest.param(
            [
                _provider("G7", "G7", total_of="G7", about="origin:"),
                _provider("G7", "G7"),
            ],
            [("G7", "G7", "G7")],
            ["G7"],
            id="total-named-twice",
        ),
        pytest.param(
            [
                _provider("G7", "G7, total", total_of="G7", about="origin:"),
                _provider("country/DEU", "Germany", member_of="G7"),
            ],
            [("G7", "G7, total", "G7")],
            ["country/DEU"],
            id="total-under-its-own-node",
        ),
        pytest.param(
            [
                _provider("DACAfrica", "Africa, total", total_of="africa", about="origin:"),
                _provider("country/KEN", "Kenya", member_of="africa"),
            ],
            [("africa", "africa", "DACAfrica")],
            ["country/KEN"],
            id="total-and-members-make-one-group",
        ),
        pytest.param(
            [_provider("country/KEN", "Kenya", member_of="africa", about="origin:")],
            [("africa", "africa", None)],
            ["country/KEN"],
            id="no-total_of",
        ),
    ],
)
def test_a_name_stating_total_of_is_its_groups_total_and_the_party_served(
    names: list[dict[str, str]],
    groups: list[tuple[str, str, str | None]],
    served: list[str],
) -> None:
    """The group is made even with no member names."""
    part = {"names": names}

    assert [(g.ref, g.label, g.total) for g in answer_groups(part)] == groups
    assert [entity["ref"] for entity in _entities(part)] == served


@pytest.mark.parametrize(
    ("other", "apart"),
    [("DACAfrica", False), ("africa", False), ("DACAsia", True), ("country/KEN", True)],
    ids=["its-total", "its-own-node", "another-region", "a-country-it-holds"],
)
def test_a_regions_total_is_one_party_by_either_of_its_nodes(other: str, apart: bool) -> None:
    africa, beside = (
        SelectedSource(
            spec_id="spec_" + digit * 32,
            sentence="ODA",
            has_data=True,
            entities=(ResolvedEntity(role="destination", ref=ref, label=ref),),
            groups=groups,
        )
        for digit, ref, groups in (
            (
                "a",
                "DACAfrica",
                (
                    ResolvedGroup(
                        role="destination", label="Africa", ref="africa", total="DACAfrica"
                    ),
                ),
            ),
            ("b", other, ()),
        )
    )

    assert entity_scopes_disjoint(africa, beside) is apart


@pytest.mark.parametrize(
    ("ref", "groups", "apart"),
    [
        (
            "DACAfrica",
            (ResolvedGroup(role="destination", label="Africa", ref="africa", total="DACAfrica"),),
            True,
        ),
        ("country/KEN", (), False),
    ],
    ids=["a-regions-total", "one-of-its-countries"],
)
def test_every_recipient_is_added_to_a_regions_total_and_to_no_country(
    ref: str, groups: tuple[ResolvedGroup, ...], apart: bool
) -> None:
    every = SelectedSource(
        spec_id="spec_" + "a" * 32,
        sentence="ODA",
        has_data=True,
        open_entity_axes=(OpenEntityAxis(column="destination", member_count=140),),
    )
    one = SelectedSource(
        spec_id="spec_" + "b" * 32,
        sentence="ODA",
        has_data=True,
        entities=(ResolvedEntity(role="destination", ref=ref, label=ref),),
        groups=groups,
    )

    assert entity_scopes_disjoint(every, one) is apart
    assert entity_scopes_disjoint(one, every) is apart


def test_a_sum_of_a_sets_members_names_who_it_leaves_out() -> None:
    read = ResolvedGroup(role="origin", label="DAC members", sum_differs=True)

    said = members_reading(read, answer=MembersAnswer.SUMMED, without=("France",))
    listed = members_reading(read, answer=MembersAnswer.EACH, without=("France",))

    assert said == "The figure for DAC members without France adds up its other members' figures."
    assert listed is not None
    assert "without France" in listed and listed.endswith("each on its own.")
