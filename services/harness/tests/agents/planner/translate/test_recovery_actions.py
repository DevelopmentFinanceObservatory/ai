"""Every advertised recovery `Action` is a complete call: replayed with its `arguments` and a value
for each name in `needs`, it is accepted.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from data_mcp.search.answer_route import answer_result
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_wire import CodeNode
from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from harness.agents.host.surface import child_executor
from harness.agents.planner.submit.pins import _choice_not_offered
from harness.agents.planner.translate.core import build_translator_core
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import FixtureSurface, ToolSchema
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.discovery.discover_source import (
    DISCOVERY_CALL_BUDGET_PER_REQUIREMENT,
)
from harness.pipeline.translation.discovery.log import (
    DiscoveryRecord,
    _sums_its_sides_away,
    load_log,
    save_log,
)
from harness.pipeline.translation.mechanical import TranslatorCore
from harness.pipeline.translation.referral import load_referral
from harness.plan.model.decisions import Decision, DecisionFixes
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    Unit,
)
from harness.plan.search.answer import source_of_answer
from harness.plan.search.envelope import DiscoveryStatus
from harness.plan.state.plan_slots import (
    PIN_SOURCES_SLOT,
    PLAN_STATE_KEY,
    current_discovery_time_left,
)
from harness.plan.terms.operations import Translation
from harness.plan.terms.parties import party_role
from harness.plan.terms.records import (
    Breakdown,
    BreakdownDimension,
    GroupBy,
    Period,
    RankAmong,
    RankDirection,
    Reduction,
    StatVarReading,
)
from harness.plan.terms.workflow import OpenAxis, SelectedSource
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import SearchStub

from ....pipeline.translation import conftest as translation_fixtures
from ....support.agents.planner_translation import (
    GOOD_TRANSLATION,
    SPEC_KENYA,
    SPEC_OTHER,
    SPEC_THIRD,
)
from ....support.agents.v2_flow_parts import FlowDataset
from ....support.plan.requirement_builders import aggregate_of, share_of
from ....support.plan.split_plan import stored_split_plan

context_holding = translation_fixtures.context_holding
data_server = translation_fixtures.data_server
draft = translation_fixtures.draft
real_schemas = translation_fixtures.real_schemas
search_calls = translation_fixtures.search_calls
stored_definitions = translation_fixtures.stored_definitions
surface = translation_fixtures.surface

pytestmark = pytest.mark.usefixtures("stored_definitions")

DraftFactory = Callable[..., Plan]
DecisionFactory = Callable[..., Decision]
RequirementFactory = Callable[..., DatasetRequirement]
DerivedRequirementFactory = Callable[..., AggregateRequirement]
SourceFactory = Callable[..., SelectedSource]
ContextHolding = Callable[[Plan], Any]


def _core(surface: Any) -> TranslatorCore:
    return build_translator_core(surface=surface)


def _discovered(
    context: Any,
    *sources: SelectedSource,
    status: DiscoveryStatus,
    requirement_id: str = "annual_debt_service",
) -> None:
    plan = Plan.model_validate_json(context.state[PLAN_STATE_KEY])
    requirement = plan.requirement(requirement_id)
    assert isinstance(requirement, DatasetRequirement)
    record = DiscoveryRecord(
        revision=plan_revision(plan),
        tool="search",
        requirement_id=requirement_id,
        requirement_key=requirement_revision(requirement),
        status=status,
        spec_ids=tuple(s.spec_id for s in sources),
    )
    save_log(context.state, load_log(context.state).with_record(record, sources))


async def _replay_action(
    core: TranslatorCore, action: dict[str, Any], context: Any, **needs_values: Any
) -> dict[str, Any]:
    kwargs = dict(action.get("arguments") or {})
    for name in action.get("needs", ()):
        kwargs[name] = needs_values[name]
    return core.return_to_planner(state=context.state, **kwargs)


async def test_budget_exhausted_action_refers(
    surface: ParentSurface, draft: DraftFactory, context_holding: ContextHolding
) -> None:
    # The per-requirement ceiling is well below the revision's total, so it is what stops this.
    context = context_holding(draft())
    core = _core(surface)
    for _ in range(DISCOVERY_CALL_BUDGET_PER_REQUIREMENT):
        result = await core.discover_source(
            requirement_id="annual_debt_service", state=context.state
        )
        assert result["outcome"] == "ok"
    blocked = await core.discover_source(requirement_id="annual_debt_service", state=context.state)
    assert blocked["code"] == "budget_exhausted"

    referred = await _replay_action(core, blocked["action"], context)

    assert referred["outcome"] == "referred"


async def test_ask_not_understood_action_refers(
    surface: ParentSurface,
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(
        draft(
            evidence_requirements=[
                requirement(measure="dropped role debt service"),
                derived_requirement(),
            ]
        )
    )
    core = _core(surface)
    result = await core.discover_source(requirement_id="annual_debt_service", state=context.state)
    assert result["code"] == "ask_not_understood"

    referred = await _replay_action(core, result["action"], context)

    assert referred["outcome"] == "referred"


async def test_source_ambiguous_action_refers(
    surface: ParentSurface,
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(
        draft(
            evidence_requirements=[requirement(measure="aid disbursements"), derived_requirement()]
        )
    )
    core = _core(surface)
    result = await core.discover_source(requirement_id="annual_debt_service", state=context.state)
    assert result["action"]["arguments"]["kind"] == "source_ambiguous"

    referred = await _replay_action(core, result["action"], context)

    assert referred["outcome"] == "referred"
    assert len(referred["referral"]["candidates"]) == 2


@pytest.mark.parametrize(
    ("measure", "kind"),
    [("unicorn horns", "no_data"), ("unsupported ask", "unsupported_ask")],
)
async def test_a_discovery_refusal_action_refers(
    surface: ParentSurface,
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    measure: str,
    kind: str,
) -> None:
    context = context_holding(
        draft(evidence_requirements=[requirement(measure=measure), derived_requirement()])
    )
    core = _core(surface)
    result = await core.discover_source(requirement_id="annual_debt_service", state=context.state)
    assert result["action"]["arguments"]["kind"] == kind

    referred = await _replay_action(core, result["action"], context)

    assert referred["outcome"] == "referred"


async def test_pinned_source_not_found_action_refers(
    surface: ParentSurface,
    draft: DraftFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    pinned = requirement(source_spec_id=SPEC_OTHER)
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_OTHER)],
            evidence_requirements=[pinned, derived_requirement()],
        )
    )
    core = _core(surface)
    result = await core.discover_source(requirement_id="annual_debt_service", state=context.state)
    assert result["action"]["arguments"]["kind"] == "pinned_source_not_found"

    referred = await _replay_action(core, result["action"], context)

    assert referred["outcome"] == "referred"
    # The pending choice accepts a re-pin only to a source the referral offers.
    assert [c["spec_id"] for c in referred["referral"]["candidates"]] == [SPEC_KENYA]


async def test_pinned_source_not_found_carries_every_stale_pin_of_the_revision(
    surface: ParentSurface,
    draft: DraftFactory,
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    # One referral offers both, so one planner round repairs both.
    first = requirement(decision_ids=["measure", "first"], source_spec_id=SPEC_OTHER)
    second = requirement(
        id="second_debt_service", decision_ids=["measure", "second"], source_spec_id=SPEC_THIRD
    )
    context = context_holding(
        draft(
            decisions=[
                decision(),
                pinning_decision(SPEC_OTHER, slot="first"),
                pinning_decision(SPEC_THIRD, slot="second"),
            ],
            evidence_requirements=[
                first,
                second,
                derived_requirement(),
                derived_requirement(id="second_totals", input_id="second_debt_service"),
            ],
        )
    )
    core = _core(surface)
    await core.discover_source(requirement_id="second_debt_service", state=context.state)
    result = await core.discover_source(requirement_id="annual_debt_service", state=context.state)

    referred = await _replay_action(core, result["action"], context)

    referral = referred["referral"]
    assert referral["requirement_id"] == "annual_debt_service"
    assert [c["spec_id"] for c in referral["candidates"]] == [SPEC_KENYA]
    assert [
        (pin["requirement_id"], [c["spec_id"] for c in pin["candidates"]])
        for pin in referral["stale_pins"]
    ] == [("second_debt_service", [SPEC_KENYA])]


async def test_pinned_source_not_found_action_carries_the_logs_candidates(
    surface: ParentSurface,
    draft: DraftFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    # The pinned id is neither candidate, and a bare "not found" would leave the planner nothing to
    # choose.
    pinned = requirement(measure="aid disbursements", source_spec_id=SPEC_KENYA)
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_KENYA)],
            evidence_requirements=[pinned, derived_requirement()],
        )
    )
    core = _core(surface)
    result = await core.discover_source(requirement_id="annual_debt_service", state=context.state)
    assert result["action"]["arguments"]["kind"] == "pinned_source_not_found"

    referred = await _replay_action(core, result["action"], context)

    assert referred["outcome"] == "referred"
    assert referred["referral"]["kind"] == "pinned_source_not_found"
    assert {c["spec_id"] for c in referred["referral"]["candidates"]} == {SPEC_OTHER, SPEC_THIRD}


# The pin is France's aid to Africa. The fresh search is sent with `across: recipient` and no
# Africa, and answers all 266 recipients.
SPEC_AFRICA = "spec_fb3cc27e" + "0" * 24
SPEC_EVERY_RECIPIENT = "spec_4c330b1c" + "0" * 24
_FRANCE = {"role": "origin", "label": "France", "ref": "country/FRA"}
_EVERY_RECIPIENT = FlowDataset(
    SPEC_EVERY_RECIPIENT,
    "France's gross disbursements to 266 recipients",
    entities=[_FRANCE],
    open_counts={"destination": 266},
)
_AFRICA = FlowDataset(
    SPEC_AFRICA,
    "France's gross disbursements to the 59 countries and territories in Africa",
    entities=[
        _FRANCE,
        {"role": "destination", "label": "Ghana", "ref": "country/GHA"},
        {"role": "destination", "label": "Kenya", "ref": "country/KEN"},
    ],
    groups={"destination": {"label": "Africa", "ref": "africa"}},
)


def _answering_server(
    dataset: FlowDataset, searched: list[Any] | None = None, *, stub: SearchStub
) -> FastMCP:
    stub.hold(dataset.stored())
    server = FastMCP(name="data-mcp")

    @server.tool(name="search")
    async def search(parts: list[dict[str, Any]]) -> ToolResult:
        if searched is not None:
            searched.append(parts)
        answer = {"status": "definite", "release": "b" * 64, "parts": [dataset.part]}
        return answer_result(answer, descriptions={})

    return server


@pytest.mark.parametrize("held_by", ["shown", "found"])
@pytest.mark.parametrize("named_source", [None, "IDS"])
async def test_a_source_dropping_the_pinned_group_is_withheld_and_cannot_be_pinned(
    held_by: str,
    named_source: str | None,
    stored_definitions: SearchStub,
    draft: DraftFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    france = [Entity(name="France", role="donor"), Entity(name="Germany", role="donor")]
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_AFRICA)],
            evidence_requirements=[
                requirement(
                    measure="official development assistance",
                    entities=france,
                    across=("recipient",),
                    source_spec_id=SPEC_AFRICA,
                    source=named_source,
                ),
                derived_requirement(),
            ],
        )
    )
    if held_by == "shown":
        PIN_SOURCES_SLOT.write(context.state, {SPEC_AFRICA: _AFRICA.pin()})
    else:
        # An earlier proposal, naming Africa and stating no `across`, had the translator find the
        # pin's source.
        found = DiscoveryRecord(
            revision="earlier",
            tool="search",
            requirement_id="annual_debt_service",
            requirement_key="earlier",
            status=DiscoveryStatus.DEFINITE,
            spec_ids=(SPEC_AFRICA,),
        )
        part = _AFRICA.part
        log = load_log(context.state).with_record(
            found, (source_of_answer(part, definition=_AFRICA.definition),)
        )
        save_log(context.state, log)
        stored_definitions.hold(_AFRICA.stored())
    core = _core(
        ParentSurface(
            servers=(_answering_server(_EVERY_RECIPIENT, stub=stored_definitions),),
            executor=child_executor,
        )
    )

    result = await core.discover_source(requirement_id="annual_debt_service", state=context.state)
    referred = await _replay_action(core, result["action"], context)

    referral = referred["referral"]
    assert (referral["kind"], referral["candidates"]) == ("pinned_source_not_found", [])
    (withheld,) = referral["withheld"]
    assert "spec_id" not in withheld
    assert withheld["sentence"] == "France's gross disbursements to 266 recipients"
    (dropped,) = withheld["dropped"]
    assert "Africa" in dropped and "266" in dropped
    repair = "name 'Africa' as recipient in `entities` with `dcid: africa` and drop 'recipient' from `across`"
    assert referral["repair"] == repair
    assert f"none keeps it, so {repair}" in referral["reason"]
    stored = load_referral(context.state)
    assert stored is not None
    assert stored.offered() == {"annual_debt_service": ()}

    repinned = draft(
        decisions=[pinning_decision(SPEC_EVERY_RECIPIENT)],
        evidence_requirements=[
            requirement(
                measure="official development assistance",
                entities=france,
                across=("recipient",),
                source_spec_id=SPEC_EVERY_RECIPIENT,
            ),
            derived_requirement(),
        ],
    )
    refused = _choice_not_offered(repinned, load_referral(context.state), context)

    assert refused is not None
    assert refused["code"] == ProblemCode.SOURCE_NOT_OFFERED.value

    # Unpinned and asking what it asked before, the requirement would have the fresh search settle
    # on the withheld source.
    def unpinned(
        entities: list[Entity], across: str | None, source: str | None = named_source
    ) -> Plan:
        return draft(
            evidence_requirements=[
                requirement(
                    measure="official development assistance",
                    entities=entities,
                    across=() if across is None else (across,),
                    source=source,
                ),
                derived_requirement(),
            ]
        )

    for entities, across in [
        (france, "recipient"),
        (france[::-1], "recipient"),
        (france, "recipients"),
    ]:
        dropped_by_unpinning = _choice_not_offered(
            unpinned(entities, across), load_referral(context.state), context
        )
        assert dropped_by_unpinning is not None, (entities, across)
        assert dropped_by_unpinning["code"] == ProblemCode.SOURCE_NOT_OFFERED.value
        assert dropped_by_unpinning["detail"]["repair"] == repair
    if named_source is not None:
        for variant in ["  ids  ", "the IDS", "THE (IDS)."]:
            assert (
                _choice_not_offered(
                    unpinned(france, "recipient", variant), load_referral(context.state), context
                )
                is not None
            )
    # A different named table changes the search too, so discovery may try it.
    assert (
        _choice_not_offered(
            unpinned(france, "recipient", "DAC2a"), load_referral(context.state), context
        )
        is None
    )
    africa_named = [*france, Entity(name="Africa", role="recipient")]
    assert (
        _choice_not_offered(unpinned(africa_named, None), load_referral(context.state), context)
        is None
    )


SPEC_DONORS_TO_KENYA = "spec_d8a6cf4c" + "0" * 24
SPEC_THREE_DONORS = "spec_3d0e5a77" + "0" * 24
SPEC_JAPAN_EVERYWHERE = "spec_5e7a2b10" + "0" * 24
SPEC_JAPAN_TO_KENYA = "spec_7f1c9d42" + "0" * 24
_JAPAN = {"role": "origin", "label": "Japan", "ref": "country/JPN"}
_KENYA = {"role": "destination", "label": "Kenya", "ref": "country/KEN"}
_THREE_DONORS = [
    {"role": "origin", "label": "United States", "ref": "country/USA"},
    {"role": "origin", "label": "Germany", "ref": "country/DEU"},
    _JAPAN,
]
_DONORS_TO_KENYA = FlowDataset(
    SPEC_DONORS_TO_KENYA,
    "Gross disbursements to Kenya from 143 providers",
    entities=[_KENYA],
    open_counts={"origin": 143},
)
_THREE_DONORS_EVERYWHERE = FlowDataset(
    SPEC_THREE_DONORS,
    "Gross disbursements of the United States, Germany and Japan to 266 recipients",
    entities=_THREE_DONORS,
    open_counts={"destination": 266},
)
_DAC_COUNTRIES_EVERYWHERE = FlowDataset(
    SPEC_THREE_DONORS,
    _THREE_DONORS_EVERYWHERE.sentence,
    entities=_THREE_DONORS,
    groups={"origin": {"label": "DAC countries", "ref": "DACCountries"}},
    open_counts={"destination": 266},
)
_JAPAN_EVERYWHERE = FlowDataset(
    SPEC_JAPAN_EVERYWHERE,
    "Japan's gross disbursements to 266 recipients",
    entities=[_JAPAN],
    open_counts={"destination": 266},
)
_JAPAN_TO_KENYA = FlowDataset(
    SPEC_JAPAN_TO_KENYA, "Japan's gross disbursements to Kenya", entities=[_JAPAN, _KENYA]
)


_JAPAN_NAMED = [Entity(name="Japan", role="donor")]
_JAPAN_AND_KENYA_NAMED = [*_JAPAN_NAMED, Entity(name="Kenya", role="recipient")]
_KENYA_SENT = {"text": "Kenya", "dcid": "country/KEN", "role": "recipient"}


@pytest.mark.parametrize(
    ("pin", "entities", "answer", "kept"),
    [
        (_DONORS_TO_KENYA, _JAPAN_NAMED, _JAPAN_EVERYWHERE, True),
        (_THREE_DONORS_EVERYWHERE, _JAPAN_AND_KENYA_NAMED, _JAPAN_TO_KENYA, False),
        (_DAC_COUNTRIES_EVERYWHERE, _JAPAN_AND_KENYA_NAMED, _JAPAN_TO_KENYA, False),
    ],
    ids=["recipient-kept", "donor-named-of-members", "donor-named-of-a-group"],
)
async def test_a_pin_leaving_open_a_named_side_keeps_its_closed_sides_on_the_search_again(
    pin: FlowDataset,
    entities: list[Entity],
    answer: FlowDataset,
    kept: bool,
    stored_definitions: SearchStub,
    draft: DraftFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    # A side the pin closes and the requirement does not name goes on the fresh search. A source
    # that drops it is withheld, and the repair names it.
    #
    # On a side the requirement names a party on, the requirement's party stands.
    def japan(spec_id: str) -> Plan:
        return draft(
            decisions=[pinning_decision(spec_id)],
            evidence_requirements=[
                requirement(
                    measure="official development assistance",
                    entities=entities,
                    source_spec_id=spec_id,
                    unit=None,
                ),
                derived_requirement(),
            ],
        )

    context = context_holding(japan(pin.spec_id))
    PIN_SOURCES_SLOT.write(context.state, {pin.spec_id: pin.pin()})
    stored_definitions.hold(pin.stored())
    searched: list[Any] = []
    core = _core(
        ParentSurface(
            servers=(_answering_server(answer, searched, stub=stored_definitions),),
            executor=child_executor,
        )
    )

    result = await core.discover_source(requirement_id="annual_debt_service", state=context.state)
    referred = await _replay_action(core, result["action"], context)

    ((part,),) = searched
    named = [{"text": entity.name, "role": party_role(entity.role)} for entity in entities]
    assert part["entities"] == ([*named, _KENYA_SENT] if kept else named)
    referral = referred["referral"]
    assert referral["kind"] == "pinned_source_not_found"
    offered = [] if kept else [answer.spec_id]
    assert [candidate["spec_id"] for candidate in referral["candidates"]] == offered
    assert referral.get("repair") == (
        "name 'Kenya' as recipient in `entities` with `dcid: country/KEN`" if kept else None
    )
    assert [withheld["sentence"] for withheld in referral.get("withheld", [])] == (
        [answer.sentence] if kept else []
    )
    refused = _choice_not_offered(japan(answer.spec_id), load_referral(context.state), context)
    assert (refused is not None) == kept


async def test_a_share_whole_pinned_to_its_numerators_donor_keeps_no_donor_on_the_search_again(
    stored_definitions: SearchStub,
    draft: DraftFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    context_holding: ContextHolding,
) -> None:
    # Keeping the pin's donor would divide the US by itself, so the search sends Kenya alone.
    us_everywhere = FlowDataset(
        "spec_0b2e6c18" + "0" * 24,
        "The United States' gross disbursements to 266 recipients",
        entities=[_US_ASKED],
        open_counts={"destination": 266},
        years=(2015, 2022),
    )
    spec_id = us_everywhere.spec_id
    donor_open = _DONOR_OPEN
    kenya = Entity(name="Kenya", role="recipient")

    def plan(source_spec_id: str) -> Plan:
        return draft(
            decisions=[pinning_decision(spec_id)],
            evidence_requirements=[
                requirement(
                    id="oda",
                    measure="official development assistance",
                    entities=[kenya],
                    period=Period(start=2015, end=2022),
                    source_spec_id=source_spec_id,
                ),
                requirement(
                    id="part",
                    measure="official development assistance",
                    entities=[kenya, Entity(name="United States", role="donor")],
                    period=Period(start=2015, end=2022),
                ),
                share_of("ratio", "part", "oda"),
            ],
        )

    context = context_holding(plan(spec_id))
    PIN_SOURCES_SLOT.write(context.state, {spec_id: us_everywhere.pin()})
    stored_definitions.hold(us_everywhere.stored())
    searched: list[Any] = []
    core = _core(
        ParentSurface(
            servers=(_answering_server(donor_open, searched, stub=stored_definitions),),
            executor=child_executor,
        )
    )

    result = await core.discover_source(requirement_id="oda", state=context.state)
    referred = await _replay_action(core, result["action"], context)

    ((part,),) = searched
    assert part["entities"] == [{"text": "Kenya", "role": "recipient"}]
    referral = referred["referral"]
    assert referral["kind"] == "pinned_source_not_found"
    assert "repair" not in referral
    assert [c["spec_id"] for c in referral["candidates"]] == [donor_open.spec_id]
    assert referral.get("withheld", []) == []
    assert (
        _choice_not_offered(plan(donor_open.spec_id), load_referral(context.state), context) is None
    )


_KENYA = {"role": "destination", "label": "Kenya", "ref": "country/KEN"}
_DAC_TOTAL = FlowDataset(
    "spec_e511b06cd1033739fdaf8f1d028368d3",
    "Gross disbursements to Kenya from official donors (DAC) for official development "
    "assistance, 2015 to 2022.",
    entities=[_KENYA],
    totals={"origin": {"label": "official donors (DAC)", "ref": "DACOfficialDonors"}},
    years=(2015, 2022),
)
_DONOR_OPEN = FlowDataset(
    "spec_d8a6cf4c39b6cea03ba31d6dfdc82f81",
    "Gross disbursements to Kenya from 143 providers for official development "
    "assistance, 2018 to 2022.",
    entities=[_KENYA],
    open_counts={"origin": 143},
    years=(2018, 2022),
)
# The source's names label `country/USA` "United States of America", unlike the words asked.
_US_ASKED = {"role": "origin", "label": "United States", "ref": "country/USA", "asked": True}


_TOP_DONORS = RankRequirement(
    id="top_donors",
    decision_ids=["every_donor"],
    input_id="oda",
    direction=RankDirection.HIGHEST_FIRST,
    among=RankAmong.POPULATION,
    axis="donor",
    reduction=Reduction.SUM,
    limit=10,
    window_start=2022,
    window_end=2022,
)
_TOTAL = aggregate_of("total", "oda", GroupBy.PERIOD)
_NAME_THE_TOTAL = (
    "name 'official donors (DAC)' as donor in `entities` with `dcid: DACOfficialDonors` and "
    "drop 'donor' from `across`"
)


# The donor side is bound to a group read as members.
_DAC_MEMBERS_PIN = FlowDataset(
    _DAC_TOTAL.spec_id,
    _DAC_TOTAL.sentence,
    entities=[
        _KENYA,
        {"role": "origin", "label": "United States", "ref": "country/USA"},
        {"role": "origin", "label": "Germany", "ref": "country/DEU"},
    ],
    groups={"origin": {"label": "DAC members", "ref": "DACMembers"}},
    years=(2015, 2022),
)
_NAME_THE_MEMBERS = "name 'DAC members' as donor in `entities` with `dcid: DACMembers`, `members: true` and drop 'donor' from `across`"


@pytest.mark.parametrize(
    ("reader", "pin", "repair"),
    [
        (_TOP_DONORS, _DAC_TOTAL, None),
        (_TOTAL, _DAC_TOTAL, _NAME_THE_TOTAL),
        (_TOP_DONORS, _DAC_MEMBERS_PIN, _NAME_THE_MEMBERS),
    ],
    ids=["rank", "total", "rank-of-a-group-of-members"],
)
async def test_a_pin_closing_the_side_a_reader_reads_per_member_gives_way_to_the_open_source(
    reader: EvidenceRequirement,
    pin: FlowDataset,
    repair: str | None,
    stored_definitions: SearchStub,
    draft: DraftFactory,
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    context_holding: ContextHolding,
) -> None:
    # A ranking needs each donor, so the total gives way to the open source.
    #
    # A total over donors is the pin's scope, and a ranking over a pin of one group's members ranks
    # those members, so there the open source is withheld.
    dac_total = pin.spec_id
    donor_open = _DONOR_OPEN.spec_id

    def oda(**overrides: Any) -> DatasetRequirement:
        return requirement(
            id="oda",
            measure="official development assistance",
            entities=[Entity(name="Kenya", role="recipient")],
            across=("donor",),
            period=Period(start=2015, end=2022),
            **overrides,
        )

    every_donor = (
        [decision(slot="every_donor", fixes=DecisionFixes(among=RankAmong.POPULATION))]
        if isinstance(reader, RankRequirement)
        else []
    )
    context = context_holding(
        draft(
            decisions=[pinning_decision(dac_total), *every_donor],
            evidence_requirements=[oda(source_spec_id=dac_total), reader],
        )
    )
    PIN_SOURCES_SLOT.write(context.state, {dac_total: pin.pin()})
    stored_definitions.hold(pin.stored())
    core = _core(
        ParentSurface(
            servers=(_answering_server(_DONOR_OPEN, stub=stored_definitions),),
            executor=child_executor,
        )
    )

    result = await core.discover_source(requirement_id="oda", state=context.state)
    referred = await _replay_action(core, result["action"], context)

    referral = referred["referral"]
    assert referral["kind"] == "pinned_source_not_found"
    assert referral.get("repair") == repair
    offered = [] if repair else [donor_open]
    assert [candidate["spec_id"] for candidate in referral["candidates"]] == offered
    assert len(referral.get("withheld", [])) == (1 if repair else 0)
    repinned = draft(
        decisions=[pinning_decision(donor_open), *every_donor],
        evidence_requirements=[oda(source_spec_id=donor_open), reader],
    )
    refused = _choice_not_offered(repinned, load_referral(context.state), context)
    assert (refused is None) == (repair is None)


# Search bound "United States" to `country/USA`, labelled "United States of America", so the
# numerator's donor matches the pin by ref alone. Each pin covers exactly the years asked for.
_US_TO_KENYA = FlowDataset(
    "spec_cab592cba40ca753825cc796a8b8a39b",
    "United States' gross disbursements to Kenya",
    entities=[
        _US_ASKED,
        _KENYA,
    ],
    years=(2015, 2022),
)
_G7_TO_KENYA = FlowDataset(
    "spec_9c7a11e2" + "0" * 24,
    "G7 countries' gross disbursements to Kenya",
    entities=[
        {"role": "origin", "label": "Germany", "ref": "country/DEU"},
        {"role": "origin", "label": "France", "ref": "country/FRA"},
        {"role": "origin", "label": "United States of America", "ref": "country/USA"},
        _KENYA,
    ],
    groups={"origin": {"label": "G7", "ref": "GroupOfSeven"}},
    years=(2015, 2022),
)
_US_AND_UK_TO_KENYA = FlowDataset(
    "spec_5a1b7e04" + "0" * 24,
    "The United States' and the United Kingdom's gross disbursements to Kenya",
    entities=[
        _US_ASKED,
        {"role": "origin", "label": "United Kingdom", "ref": "country/GBR", "asked": True},
        _KENYA,
    ],
    years=(2015, 2022),
)
_KEEP_G7 = (
    "name 'G7' as donor in `entities` with `dcid: GroupOfSeven` and drop 'donor' from `across`"
)


@pytest.mark.parametrize(
    ("pin", "donors", "narrowed_to", "divider", "withheld", "repair"),
    [
        (_US_TO_KENYA, ("United States",), None, ShareOfRequirement, False, None),
        (_US_TO_KENYA, ("United States",), None, QuotientRequirement, False, None),
        (_G7_TO_KENYA, ("Germany",), None, ShareOfRequirement, True, _KEEP_G7),
        (
            _US_AND_UK_TO_KENYA,
            ("United States", "United Kingdom"),
            "United States",
            ShareOfRequirement,
            True,
            None,
        ),
        (
            _G7_TO_KENYA,
            ("Germany", "France", "United States of America"),
            "Germany",
            ShareOfRequirement,
            True,
            _KEEP_G7,
        ),
    ],
    ids=["member-share", "member-quotient", "group-share", "narrowed-member", "narrowed-group"],
)
async def test_a_pin_on_the_whole_gives_way_only_where_it_holds_the_numerators_member(
    pin: FlowDataset,
    donors: tuple[str, ...],
    narrowed_to: str | None,
    divider: type[ShareOfRequirement | QuotientRequirement],
    withheld: bool,
    repair: str | None,
    stored_definitions: SearchStub,
    draft: DraftFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    context_holding: ContextHolding,
) -> None:
    # Pinned to the numerator's donor, the share would divide the donor by itself, so the pin gives
    # way. Pinned to G7, the whole the user named, it stays.
    #
    # A numerator narrowed to one entity names that entity alone, so a pin over the US and the UK,
    # or the G7 members, stays too.
    spec_id = pin.spec_id
    donor_open = _DONOR_OPEN.spec_id
    kenya = Entity(name="Kenya", role="recipient")

    def plan(source_spec_id: str) -> Plan:
        return draft(
            decisions=[pinning_decision(spec_id)],
            evidence_requirements=[
                requirement(
                    id="oda",
                    measure="official development assistance",
                    entities=[kenya],
                    across=("donor",),
                    period=Period(start=2015, end=2022),
                    source_spec_id=source_spec_id,
                ),
                requirement(
                    id="part",
                    measure="official development assistance",
                    entities=[kenya, *(Entity(name=donor, role="donor") for donor in donors)],
                    period=Period(start=2015, end=2022),
                ),
                _TOTAL,
                divider(
                    id="ratio",
                    decision_ids=["measure"],
                    numerator=RequirementSide(input_id="part", entity=narrowed_to),
                    denominator=RequirementSide(input_id="total"),
                ),
            ],
        )

    context = context_holding(plan(spec_id))
    PIN_SOURCES_SLOT.write(context.state, {spec_id: pin.pin()})
    stored_definitions.hold(pin.stored())
    core = _core(
        ParentSurface(
            servers=(_answering_server(_DONOR_OPEN, stub=stored_definitions),),
            executor=child_executor,
        )
    )

    result = await core.discover_source(requirement_id="oda", state=context.state)
    referred = await _replay_action(core, result["action"], context)

    referral = referred["referral"]
    assert referral["kind"] == "pinned_source_not_found"
    assert referral.get("repair") == repair
    offered = [] if withheld else [donor_open]
    assert [candidate["spec_id"] for candidate in referral["candidates"]] == offered
    assert len(referral.get("withheld", [])) == (1 if withheld else 0)
    refused = _choice_not_offered(plan(donor_open), load_referral(context.state), context)
    assert (refused is None) == (not withheld)


@pytest.mark.parametrize("requirement_id", ["debt", "debt_history"])
def test_a_copy_of_a_whole_history_is_judged_by_its_origins_readers(
    decision: DecisionFactory, requirement_id: str
) -> None:
    assert _sums_its_sides_away(stored_split_plan(decision), requirement_id) is False


async def test_requirement_unmeetable_action_refers(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    constant = requirement(unit=Unit(currency="USD", prices="constant", base_year=2015))
    context = context_holding(draft(evidence_requirements=[constant, derived_requirement()]))
    _discovered(context, source(unit_ref="SDG_CU_USD"), status=DiscoveryStatus.DEFINITE)
    core = _core(FixtureSurface(schemas=real_schemas))

    result = await core.propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )
    assert result["action"]["arguments"]["kind"] == "requirement_unmeetable"

    referred = await _replay_action(core, result["action"], context)

    assert referred["outcome"] == "referred"


def _by_sector(
    draft: DraftFactory,
    source: SourceFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> Any:
    by_sector = requirement(
        stat_vars=StatVarReading.SEPARATE,
        breakdown=Breakdown(dimension=BreakdownDimension.SECTOR, level=0),
    )
    context = context_holding(draft(evidence_requirements=[by_sector, derived_requirement()]))
    refs = ["CRSPurposeCode120", "CRSPurposeCode130"]
    family = source(
        identity=identity_v2.made(
            shape={"measure": "amount", "slots": {"crsPurpose": {"set": refs}}}
        ),
        open_axes=(OpenAxis(property="crsPurpose", summable=True),),
        served_count=None,
        stat_var_member_count=30,
    )
    _discovered(context, family, status=DiscoveryStatus.DEFINITE)
    return context


async def test_a_node_door_that_does_not_answer_is_transient(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    """A failed read ends the proposal as a surface failure, before compile can call the source
    unusable.
    """
    context = _by_sector(draft, source, requirement, derived_requirement, context_holding)

    async def down(dcids: Any) -> Any:
        raise UpstreamError(status=None, code=None, detail="the node door timed out")

    core = build_translator_core(surface=FixtureSurface(schemas=real_schemas), describe_nodes=down)

    result = await core.propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert (result["outcome"], result["code"]) == ("refused", ProblemCode.SURFACE_UNAVAILABLE)


async def test_a_code_climb_the_entrys_time_cuts_short_is_transient(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    """The climb stops at the time the planner entry had left, not at the upstream client's timeout."""
    context = _by_sector(draft, source, requirement, derived_requirement, context_holding)
    batches: list[list[str]] = []

    async def stalls_above_the_first_level(dcids: Any) -> Any:
        batches.append(list(dcids))
        if len(batches) > 1:
            await asyncio.Event().wait()
        return {dcid: _code_node(dcid, "CRSPurposeCode100") for dcid in dcids}

    core = build_translator_core(
        surface=FixtureSurface(schemas=real_schemas), describe_nodes=stalls_above_the_first_level
    )
    token = current_discovery_time_left.set(lambda: 0.05)
    try:
        async with asyncio.timeout(5):
            result = await core.propose_operations(
                translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
            )
    finally:
        current_discovery_time_left.reset(token)

    assert len(batches) == 2
    assert (result["outcome"], result["code"]) == ("refused", ProblemCode.SURFACE_UNAVAILABLE)
    (record,) = [r for r in load_log(context.state).records if r.tool == "code_paths"]
    assert record.transport_failed is True


def _code_node(dcid: str, parent: str) -> CodeNode:
    return CodeNode.model_validate(
        {
            "built_from": {},
            "code": {
                "code": dcid.removeprefix("CRSPurposeCode"),
                "code_system": {"ref": "CRSPurposeCodeEnum", "label": "CRS Purpose"},
                "parent": {"ref": parent, "label": None},
                "property": "crsPurpose",
                "synonyms": [],
            },
            "description": None,
            "gaps": [],
            "kind": "code",
            "label": None,
            "links": {"children": f"/api/graph/node/{dcid}/children"},
            "ref": dcid,
            "types": ["CRSPurposeCodeEnum"],
        }
    )


async def test_a_code_the_graph_holds_no_path_to_leaves_the_source_unusable(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    context = _by_sector(draft, source, requirement, derived_requirement, context_holding)
    core = _core(FixtureSurface(schemas=real_schemas))

    result = await core.propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert result["code"] == ProblemCode.COMPILE_FAILED
    assert [issue["code"] for issue in result["detail"]["issues"]] == ["source_unusable"]
    assert result["action"]["arguments"]["kind"] == "requirement_unmeetable"


async def test_no_operation_covers_action_refers(
    monkeypatch: pytest.MonkeyPatch,
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    # No row in the capability table covers any operation kind.
    context = context_holding(draft())
    source_selected = source()
    _discovered(context, source_selected, status=DiscoveryStatus.DEFINITE)
    core = _core(FixtureSurface(schemas=real_schemas))

    original_compile_plan = compile_plan

    def _compile_with_no_capabilities(**kwargs: Any) -> Any:
        return original_compile_plan(capabilities=(), **kwargs)

    monkeypatch.setattr(
        "harness.agents.planner.translate.core.compile_plan", _compile_with_no_capabilities
    )

    result = await core.propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )
    assert result["action"]["arguments"]["kind"] == "no_operation_covers"
    assert "needs" not in result["action"]

    referred = await _replay_action(core, result["action"], context)

    assert referred["outcome"] == "referred"
    assert referred["referral"]["outcome"] == "unsupported"
