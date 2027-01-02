from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx2
from data_mcp.definitions.identity import canonicalize, spec_id_for
from harness.agents.planner.submit.alignment.pins import save_aligned_pin
from harness.agents.planner.submit.pins import (
    COMBINATION_OPTIONS,
)
from harness.db import version_1
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.translation.discovery.log import (
    DiscoveryRecord,
    load_log,
    save_log,
)
from harness.pipeline.translation.referral import (
    OUTCOME_OF,
    ReferralKind,
)
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import (
    Decision,
    ResolvedBy,
)
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    QuotientRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    WholeOf,
)
from harness.plan.search.answer import block_source, entry_block
from harness.plan.search.dataset_definition import import_definition
from harness.plan.search.envelope import (
    PROVIDER_ACCOUNT,
    DiscoveryStatus,
)
from harness.plan.search.part_reads import asked_rows
from harness.plan.search.scope_choices import PLANNER_AXES_BLOCK_KEY
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    PIN_SOURCES_SLOT,
    AlignedPin,
    PinSource,
    dataset_window,
    period_window,
    requested_window,
)
from harness.plan.terms.records import (
    GroupBy,
    Period,
    Reduction,
)
from harness.plan.terms.workflow import (
    SelectedSource,
)
from harness.plan.texts import PLANNER_ASK
from harness.turn.slots.units import (
    record_unit_read,
    record_unit_served,
)
from harness.turn.store import AgentRecord
from harness.wire.units import UnitChoice
from testkit.harness.data_mcp_definitions import (
    IMPORT_PATH,
    IMPORT_PRINCIPAL,
    StubDataset,
    serving_apis,
)

from ..pipeline.converted_blocks import open_axis
from .basis_alignment import (
    dac1_multilateral,
    dac1_with_contributions,
    total_without_bilateral,
    us_2023_block,
)
from .decision_drafts import drafts
from .route5_wholes import (
    CompilesAmong,
    Route5Edits,
    definition_of,
    described,
    edited_id,
    keyed,
    minted_id,
    window_copy_id,
    with_measure,
)
from .session_events import (
    model_response,
    one_answer,
    response_event,
    tool_answers,
    tool_call,
    turn_pause,
    user_answer,
)

# The fixtures from conftest.py, typed structurally: a test module importing its conftest by name is
# ambiguous when the workspace root has one too.
DecisionFactory = Callable[..., Decision]


RequirementFactory = Callable[..., EvidenceRequirement]


class _FakeToolContext:
    """The context a planner tool call runs on. `records` is empty by default, so a test that needs
    an election, an answer or a referral on record adds its events.
    """

    def __init__(self) -> None:
        self.state: dict[str, str] = {}
        self.records: list[AgentRecord] = []
        self.run_ended = False
        self.function_call_id = "call-1"


def _referred_event(kind: ReferralKind, requirement_id: str | None) -> AgentRecord:
    return response_event(
        "propose_plan",
        {
            "outcome": Outcome.OK.value,
            "status": "draft",
            "version": 1,
            "translation": {
                "kind": kind.value,
                "outcome": OUTCOME_OF[kind].value,
                "reason": "r",
                "requirement_id": requirement_id,
                "candidates": [],
            },
        },
    )


def _ask_response(call_id: str, body: dict[str, Any]) -> AgentRecord:
    if "result" in body:
        return user_answer(call_id, one_answer(body["result"]))
    return tool_answers((call_id, PLANNER_ASK, body))


# The turn loop mints a fresh wire id for every pause. One id serves every round here, since each
# answer is paired with the nearest preceding call.
_ASK_PAUSE_ID = "int_ask"


def _clarify_ask_event(*questions: list[dict[str, str]]) -> AgentRecord:
    return turn_pause(
        "ask",
        _ASK_PAUSE_ID,
        {
            "questions": [
                {"id": f"q{number}", "question": f"Question {number}", "candidates": candidates}
                for number, candidates in enumerate(questions, start=1)
            ]
        },
    )


def _option(spec_id: str) -> dict[str, str]:
    return {"kind": "option", "spec_id": spec_id}


def _clarify_answer_event(*answers: dict[str, str]) -> AgentRecord:
    result = {"answers": {f"q{number}": answer for number, answer in enumerate(answers, start=1)}}
    return user_answer(_ASK_PAUSE_ID, result)


_GHANA_AID_IDENTITY: dict[str, Any] = {
    "identity_version": "spec1",
    "dataset": "net ODA to Ghana",
    "requested_window": {"kind": "all"},
}


_GHANA_DEBT_IDENTITY: dict[str, Any] = {**_GHANA_AID_IDENTITY, "dataset": "Ghana's net debt flows"}


SPEC_GHANA_AID = spec_id_for(canonicalize(_GHANA_AID_IDENTITY))


SPEC_GHANA_DEBT = spec_id_for(canonicalize(_GHANA_DEBT_IDENTITY))


CRS = "provenance/OECDCreditorReportingSystem"


IMPUTED = "provenance/ONEImputedMultilateralSectors"


DAC2A = "provenance/OECDDAC2A"


IDS = "provenance/WorldBankInternationalDebtStatistics"


NEW_FLOWS = "provenance/NewProviderFlows"


_ACCOUNTS = dict.fromkeys((CRS, IMPUTED, DAC2A, NEW_FLOWS), PROVIDER_ACCOUNT)


def _hold_ghana_sources(ctx: _FakeToolContext, *, datasets: tuple[str, str], held_as: str) -> None:
    held = [
        SelectedSource(
            spec_id=spec_id,
            sentence=spec_id,
            has_data=True,
            identity=identity,
            provenance_ref=dataset,
            provenance_account=_ACCOUNTS.get(dataset),
        )
        for spec_id, identity, dataset in zip(
            (SPEC_GHANA_AID, SPEC_GHANA_DEBT),
            (_GHANA_AID_IDENTITY, _GHANA_DEBT_IDENTITY),
            datasets,
            strict=True,
        )
    ]
    if held_as == "shown":
        PIN_SOURCES_SLOT.write(
            ctx.state,
            {
                source.spec_id: PinSource(
                    block={
                        "spec_id": source.spec_id,
                        "resolved": {
                            "rendered_sentence": source.sentence,
                            "facets": {
                                "provenance": {
                                    "ref": source.provenance_ref,
                                    "account": source.provenance_account,
                                }
                            },
                        },
                    },
                    settled=True,
                )
                for source in held
            },
        )
    else:
        log = load_log(ctx.state)
        for requirement_id, source in zip(("aid", "debt"), held, strict=True):
            found = DiscoveryRecord(
                revision="earlier",
                tool="search",
                requirement_id=requirement_id,
                requirement_key="earlier",
                status=DiscoveryStatus.DEFINITE,
                spec_ids=(source.spec_id,),
            )
            log = log.with_record(found, (source,))
        save_log(ctx.state, log)


def _sum_of_two_sources(
    ctx: _FakeToolContext,
    *,
    datasets: tuple[str, str],
    resolved_by: ResolvedBy,
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    held_as: str = "shown",
) -> Plan:
    _hold_ghana_sources(ctx, datasets=datasets, held_as=held_as)
    ghana = [Entity(name="Ghana", role="recipient")]
    return Plan(
        question="Net flows to Ghana combining aid and debt",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[
            pinning_decision(
                SPEC_GHANA_AID, slot="aid_source", resolved_by=ResolvedBy.PLANNER_DEFAULT
            ),
            pinning_decision(
                SPEC_GHANA_DEBT, slot="debt_source", resolved_by=ResolvedBy.PLANNER_DEFAULT
            ),
            decision(
                slot="combine_aid_debt",
                description="How to combine aid and debt flows.",
                options=["add them", "show them separately"],
                chosen="add them",
                resolved_by=resolved_by,
            ),
        ],
        evidence_requirements=[
            requirement(
                id="aid",
                decision_ids=["aid_source"],
                measure="net ODA",
                entities=ghana,
                across=("donor",),
                source_spec_id=SPEC_GHANA_AID,
            ),
            AggregateRequirement(
                id="aid_total",
                input_id="aid",
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
            requirement(
                id="debt",
                decision_ids=["debt_source"],
                measure="net flows on external debt",
                entities=ghana,
                source_spec_id=SPEC_GHANA_DEBT,
            ),
            SumOfRequirement(
                id="net_flows",
                decision_ids=["combine_aid_debt"],
                left=RequirementSide(input_id="aid_total"),
                right=RequirementSide(input_id="debt"),
            ),
        ],
    )


_AID_AND_DEBT = [DAC2A, IDS]


def _combination_asked(
    *answers: Any,
    options: list[dict[str, str]] | None = None,
    call_id: str = "ask-1",
    about: tuple[str, list[str]] | None = ("net_flows", _AID_AND_DEBT),
) -> list[Any]:
    """A `combination_unasked` refusal naming the sum `about` (`None` for no refusal), then an
    `ask_user_question` call offering `options`, and one response to it per answer in `answers`.
    """
    offered = [dict(option) for option in COMBINATION_OPTIONS] if options is None else options
    refusals = (
        []
        if about is None
        else [
            response_event(
                "propose_plan",
                {
                    "outcome": Outcome.REFUSED.value,
                    "code": ProblemCode.COMBINATION_UNASKED.value,
                    "message": "m",
                    "detail": {"requirement_id": about[0], "datasets": about[1]},
                },
            )
        ]
    )
    asked = model_response(
        tool_call(
            call_id,
            PLANNER_ASK,
            {"message": "Add them, or show them separately?", "options": offered},
        )
    )
    return [
        *refusals,
        asked,
        *(_ask_response(call_id, {"result": answer}) for answer in answers),
    ]


_FRANCE_KENYA = json.loads(
    (
        Path(__file__).parents[4]
        / "data-mcp"
        / "tests"
        / "fixtures"
        / "definitions"
        / "resolve_aid_france_kenya.json"
    ).read_text()
)["parts"][0]["spec"]


_GROSS = _FRANCE_KENYA["spec_id"]


def _over_period(block: dict[str, Any], period: Period) -> str:
    """The spec_id a requirement over `period` pins in place of `block`'s: route 5's copy over
    `period`, or the same id when the definition is over `period` already.

    Computed from the block's identity without the code under test, so a block production fails to
    put on record fails the test that expects it windowed.
    """
    identity = block["definition"]["identity"]
    assert spec_id_for(canonicalize(identity)) == block["spec_id"], "the block is not on record"
    window = period_window(period)
    if identity.get("requested_window") == window:
        return block["spec_id"]
    return window_copy_id(block, dataset_window(window))


def held_window(identity: Mapping[str, Any]) -> dict[str, Any] | None:
    if "requested_window" in identity:
        return dict(identity["requested_window"])
    return requested_window(identity.get("window"))


_PART, _WHOLE, _SHARE, _COMPARE, _TOTAL, _SUM = (
    "health_crs",
    "total_oda",
    "share_health",
    "compare_totals",
    "sum_total",
    "health_plus_total",
)


def _us_block(name: str) -> dict[str, Any]:
    if name.startswith("untitled_"):
        block = json.loads(json.dumps(_us_block(name.removeprefix("untitled_"))))
        del block["resolved"]["facets"]["provenance"]
        return block
    if name == "dac1_contributions":
        return dac1_with_contributions()
    if name == "dac1_multilateral":
        return dac1_multilateral()
    if name == "no_bilateral":
        return total_without_bilateral()
    if name == "malaria":
        return _malaria_block()
    return us_2023_block(name)


def _malaria_block() -> dict[str, Any]:
    health = us_2023_block("health")
    block = json.loads(json.dumps(health).replace(health["spec_id"], f"spec_{'7' * 32}"))
    scope = block["resolved"]["scope_choices"]
    identities = (
        block["definition"]["identity"],
        scope["base"]["identity"],
        scope["compiled"]["identity"],
    )
    for identity in identities:
        for slot in identity["slots"]:
            if slot["property"] == "crsPurpose":
                slot["binding"] = {"state": "value", "ref": "CRSPurposeCode12262"}
    sector = next(choice for choice in scope["choices"] if choice["axis"] == "sector")
    counted = next(o for o in sector["options"] if o["option_id"] == sector["active"])
    counted["binding"] = {**counted["binding"], "state": "value", "refs": ["CRSPurposeCode12262"]}
    return block


def _us_2023(
    propose: Callable[..., Any],
    ctx: _FakeToolContext,
    decision: Decision,
    *,
    part: str,
    whole: str | None,
    declared: bool = False,
    share: bool = True,
    source: str | None = None,
    quotient: bool = False,
    summed_whole: bool = False,
    accept: bool = False,
    denominator: Decision | None = None,
    extra: Sequence[EvidenceRequirement] = (),
    own: Sequence[Decision] = (),
    whole_axis: str = "flow_scope",
) -> Any:
    """Propose the US 2023 part `part` as a share of `whole`, or compared with it, each pinned to
    its block.

    - `declared`: the whole declares itself the part over every `whole_axis`.
    - `quotient`: the part summed by year is divided by the whole, as in a recorded Studio run.
    - `summed_whole`: the whole is summed by year too.
    - `accept`: each side declares the provider option its pin is counted on, so each keeps it.
    - `denominator`: a planner's decision that the whole alone cites.
    - `extra` is proposed after the rest, and `own` are further decisions the part cites.
    """

    def dataset(
        requirement_id: str,
        measure: str,
        name: str | None,
        named: str | None = None,
        cited: tuple[str, ...] = (),
        whole_of: WholeOf | None = None,
    ) -> DatasetRequirement:
        block = None if name is None else _us_block(name)
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure", *cited],
            measure=measure,
            entities=[] if whole_of else [Entity(name="United States", role="donor")],
            period=Period(start=2023, end=2023),
            source=named,
            source_spec_id=None if block is None else block["spec_id"],
            whole_of=whole_of,
            scope_options=_keeping_its_own(block) if accept and whole_of is None else (),
        )

    summed: list[EvidenceRequirement] = []
    if quotient or summed_whole:
        denominator_id = "whole_by_year" if summed_whole else _WHOLE
        summed = [
            AggregateRequirement(
                id="health_by_year",
                input_id=_PART,
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
            *(
                [
                    AggregateRequirement(
                        id="whole_by_year",
                        input_id=_WHOLE,
                        reduction=Reduction.SUM,
                        group_by=(GroupBy.PERIOD,),
                    )
                ]
                if summed_whole
                else []
            ),
            (QuotientRequirement if quotient else ShareOfRequirement)(
                id=_SHARE,
                numerator=RequirementSide(input_id="health_by_year"),
                denominator=RequirementSide(input_id=denominator_id),
            ),
        ]
    step: EvidenceRequirement = (
        ShareOfRequirement(
            id=_SHARE,
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=_PART),
            denominator=RequirementSide(input_id=_WHOLE),
        )
        if share
        else ComparisonRequirement(
            id=_COMPARE,
            decision_ids=["measure"],
            minuend=RequirementSide(input_id=_WHOLE),
            subtrahend=RequirementSide(input_id=_PART),
        )
    )
    return propose(
        question="What share of US aid went to health in 2023?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision, *([denominator] if denominator else []), *own]),
        evidence_requirements=[
            dataset(_PART, "US aid to health", part, cited=tuple(d.slot for d in own)),
            dataset(
                _WHOLE,
                "US total ODA",
                whole,
                source,
                (denominator.slot,) if denominator else (),
                WholeOf(part=_PART, axis=whole_axis) if declared else None,
            ),
            *(summed or [step]),
            *extra,
        ],
        tool_context=ctx,
    )


def _keeping_its_own(block: Mapping[str, Any] | None) -> tuple[Any, ...]:
    """The provider option `block` is counted on, as a dataset requirement declares it to keep it
    beside inputs counted otherwise.
    """
    scope = ((block or {}).get("resolved") or {}).get("scope_choices") or {}
    return tuple(c["active"] for c in scope.get("choices", ()) if c["axis"] == "flow_scope")


def _pins(ctx: _FakeToolContext) -> list[tuple[str, str | None]]:
    plan = load_plan(ctx.state)
    assert plan is not None
    return [
        (r.id, r.source_spec_id)
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    ]


class _SearchRefused:
    """A surface that answers no call, recording the name of each it was asked."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, *, op: str, arguments: Any, on_progress: Any = None) -> Any:
        del arguments, on_progress
        self.calls.append(op)
        raise AssertionError(f"{op} called")


_SUM_BLOCKS: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "agents" / "sum_multilateral_outflows.json"
    ).read_text()
)


def _named(block: dict[str, Any]) -> list[Entity]:
    resolved = block["resolved"]
    groups = resolved.get("entity_groups") or {}
    roles = {"origin": "donor", "destination": "recipient"}
    return [
        Entity(
            name=groups[e["role"]]["label"]
            if (groups.get(e["role"]) or {}).get("total") == e["ref"]
            else e["label"],
            role=roles[e["role"]],
        )
        for e in resolved["entities"]
    ]


def _beside_ida(block: dict[str, Any]) -> dict[str, Any]:
    copied = json.loads(json.dumps(block))
    copied["spec_id"] = f"spec_{'8' * 32}"
    resolved = copied["resolved"]
    ida = next(
        e
        for e in _SUM_BLOCKS["ida_health_to_kenya"]["resolved"]["entities"]
        if e["role"] == "origin"
    )
    resolved["entities"] = [*resolved["entities"], ida]
    scope = resolved["scope_choices"]
    for identity in (scope["base"]["identity"], scope["compiled"]["identity"]):
        identity["entities"]["origin"] = [*identity["entities"]["origin"], ida["ref"]]
    return copied


_SUM_BLOCKS["dac_countries_and_ida_bilateral"] = _beside_ida(_SUM_BLOCKS["dac_countries_bilateral"])


def _group_unnamed(block: dict[str, Any]) -> dict[str, Any]:
    copied = json.loads(json.dumps(block))
    group = copied["resolved"]["entity_groups"]["origin"]
    group.pop("total")
    group.pop("members")
    return copied


_SUM_BLOCKS["dac_countries_unnamed_and_ida_bilateral"] = _group_unnamed(
    _SUM_BLOCKS["dac_countries_and_ida_bilateral"]
)


_SUM_BLOCKS["dac_countries_multilateral_again"] = {
    **_SUM_BLOCKS["dac_countries_multilateral"],
    "spec_id": f"spec_{'9' * 32}",
}


def _searched_in_words(block: dict[str, Any], *, stated: bool = True) -> dict[str, Any]:
    """A copy of `block` with every axis Search settled other than by default marked as the
    planner's. With `stated`, Search read its provider row in the searched words.
    """
    copied = json.loads(json.dumps(block))
    scope = copied["resolved"]["scope_choices"]
    if stated:
        scope["entries"] = [
            {
                **entry,
                "origin": {"kind": "text", "text": copied["resolved"]["concept_label"]}
                | {"start": 0, "end": len(copied["resolved"]["concept_label"])},
            }
            if entry["axis"] == "flow_scope"
            else entry
            for entry in scope["entries"]
        ]
    copied[PLANNER_AXES_BLOCK_KEY] = sorted(
        c["axis"] for c in scope["choices"] if c["provenance"] != "default"
    )
    return copied


def _dac_countries(requirement_id: str, block: dict[str, Any]) -> DatasetRequirement:
    return DatasetRequirement(
        id=requirement_id,
        decision_ids=["measure"],
        measure=f"figure {requirement_id}",
        entities=_named(block),
        period=Period(start=2019, end=2019),
        source_spec_id=block["spec_id"],
    )


def _another_part(block: dict[str, Any]) -> dict[str, Any]:
    part = block["resolved"]["scope_choices"]["base"]["spec_id"]
    text = json.dumps(block)
    for held, other in ((part, f"spec_{'6' * 32}"), (block["spec_id"], f"spec_{'5' * 32}")):
        text = text.replace(held, other)
    return json.loads(text)


def _french_dac1(block: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(block)
    for held, french in (("DACCountriesTotal", "country/FRA"), ("DAC countries, total", "France")):
        text = text.replace(held, french)
    copied = json.loads(text)
    resolved = copied["resolved"]
    del resolved["entity_groups"]["origin"]
    for entity in resolved["entities"]:
        if entity["role"] == "origin":
            entity["entity_type"] = "Country"
    scope = resolved["scope_choices"]
    renamed = {
        scope["base"]["spec_id"]: spec_id_for(canonicalize(scope["base"]["identity"])),
        copied["spec_id"]: spec_id_for(canonicalize(scope["compiled"]["identity"])),
    }
    text = json.dumps(copied)
    for held, french in renamed.items():
        text = text.replace(held, french)
    return json.loads(text)


def _share(numerator: str, denominator: str) -> ShareOfRequirement:
    return ShareOfRequirement(
        id=_SHARE,
        decision_ids=["measure"],
        numerator=RequirementSide(input_id=numerator),
        denominator=RequirementSide(input_id=denominator),
    )


def _difference(minuend: str, subtrahend: str) -> ComparisonRequirement:
    return ComparisonRequirement(
        id=_COMPARE,
        decision_ids=["measure"],
        minuend=RequirementSide(input_id=minuend),
        subtrahend=RequirementSide(input_id=subtrahend),
    )


def _reduced(
    requirement_id: str,
    input_id: str,
    reduction: Reduction,
    group_by: tuple[GroupBy, ...] = (),
) -> AggregateRequirement:
    return AggregateRequirement(
        id=requirement_id,
        decision_ids=["measure"],
        input_id=input_id,
        reduction=reduction,
        group_by=group_by,
    )


_US_MULTILATERAL = _searched_in_words(_SUM_BLOCKS["dac_countries_multilateral"])


_US_TOTAL = _searched_in_words(_SUM_BLOCKS["dac_countries_contributions"])


_CONSTANT_GROSS = "spec_" + "e" * 32


def _constant_block() -> dict[str, Any]:
    block = copy.deepcopy(_FRANCE_KENYA)
    block["spec_id"] = _CONSTANT_GROSS
    block["definition"]["spec_id"] = _CONSTANT_GROSS
    block["definition"]["identity"]["shape"]["measurement_qualifier"] = "RealValue"
    block["resolved"]["facets"]["unit"] = {
        "basis": "fallback",
        "ref": "ConstantUSD_2023",
        "label": "Constant 2023 US Dollar",
        "currency": "USD",
    }
    return block


def _offering_constant() -> dict[str, Any]:
    block = copy.deepcopy(_FRANCE_KENYA)
    constant = _constant_block()
    block["resolved"]["alternative_measures"].append(
        {
            "definition": constant["definition"],
            "label": "constant prices",
            "axis": "unit",
            "measure_axis_values": [],
        }
    )
    return block


_UNIT_OTHER = "spec_" + "f" * 32


_UNIT_QUESTION = {
    "id": "q1",
    "question": "In which prices?",
    "candidates": [],
    "unit": {
        "parts": [_GROSS, _UNIT_OTHER],
        "offer": {
            "currencies": [
                {
                    "code": "USD",
                    "name": "US dollars",
                    "prices": ["current", "constant"],
                    "base_years": [{"from": 2000, "to": 2023}],
                },
                {"code": "EUR", "name": "euros", "prices": ["current"]},
            ],
            "presets": ["USD"],
            "start": {"currency": "USD", "prices": "constant", "base_year": 2023},
        },
    },
}


def _prices_ask_events(
    part: str = _GROSS, *, prices: Literal["current", "constant"] = "constant"
) -> list[Any]:
    question = {**_UNIT_QUESTION, "unit": {**_UNIT_QUESTION["unit"], "parts": [part]}}
    unit = (
        {"currency": "USD", "prices": "constant", "base_year": 2023}
        if prices == "constant"
        else {"currency": "USD", "prices": "current"}
    )
    return [
        turn_pause("ask", _ASK_PAUSE_ID, {"questions": [question]}),
        user_answer(_ASK_PAUSE_ID, {"answers": {"q1": {"kind": "unit", **unit}}}),
    ]


_EUR_READ = "spec_" + "8" * 32


_EUR = {"currency": "EUR", "prices": "current"}


def _read_in(spec_id: str, unit: dict[str, Any]) -> dict[str, Any]:
    block = copy.deepcopy(_FRANCE_KENYA)
    block["spec_id"] = block["definition"]["spec_id"] = spec_id
    block["definition"]["identity"]["facets"] = {"unit": {"request": unit}}
    block["resolved"]["alternative_measures"] = []
    return block


def _unit_answered(
    ctx: _FakeToolContext,
    chose: dict[str, Any],
    fetched: str,
    served: dict[str, Any],
    *,
    part: str = _GROSS,
) -> None:
    """The user's answer `chose` to the unit question on `part`, with the `ask` node's record that
    the agent fetches `fetched`, served in `served`.
    """
    question = {**_UNIT_QUESTION, "unit": {**_UNIT_QUESTION["unit"], "parts": [part]}}
    if fetched != part:
        record_unit_read(ctx.state, part, fetched)
    record_unit_served(
        ctx.state,
        part,
        fetched,
        UnitChoice.model_validate(served),
        group=part,
        chosen=UnitChoice.model_validate(chose),
    )
    ctx.records = [
        turn_pause("ask", _ASK_PAUSE_ID, {"questions": [question]}),
        user_answer(_ASK_PAUSE_ID, {"answers": {"q1": {"kind": "unit", **chose}}}),
    ]


_GROSS_2020 = "spec_" + "6" * 32


def _show_block(ctx: _FakeToolContext, block: dict[str, Any]) -> None:
    PIN_SOURCES_SLOT.write(ctx.state, {block["spec_id"]: PinSource(block=block, settled=True)})


def import_shown(ctx: _FakeToolContext, edits: Route5Edits) -> dict[str, str]:
    """Route 5's recorded import of each version 1 dataset shown in `ctx`: the imported dataset's id
    by version 1 spec_id. Each is stored in `edits`.
    """
    shown = PIN_SOURCES_SLOT.read(ctx.state)
    identities = {
        spec_id: identity
        for spec_id, source in shown.items()
        if source.block is not None
        and isinstance(identity := (source.block.get("definition") or {}).get("identity"), Mapping)
        and identity.get("identity_version") != 2
    }

    async def imported() -> list[dict[str, Any] | None]:
        async with serving_apis(edits.search):
            return await asyncio.gather(
                *(import_definition(one, identity) for one, identity in identities.items())
            )

    links = dict(zip(identities, asyncio.run(imported()), strict=True))
    datasets: dict[str, str] = {}
    for spec_id, link in links.items():
        if link is None:
            continue
        dataset = link.get("dataset_id")
        block = shown[spec_id].block if spec_id in shown else None
        if isinstance(dataset, str) and block is not None:
            held = edits.search.datasets[dataset]
            edits.search.hold(
                StubDataset(
                    part={**described(block), "dataset": dict(held.part["dataset"])},
                    definition=held.definition,
                )
            )
            datasets[spec_id] = dataset
    return datasets


def import_dataset(edits: Route5Edits, block: Mapping[str, Any]) -> str:
    request = httpx2.Request(
        "POST",
        IMPORT_PATH,
        headers={"x-dfo-principal": IMPORT_PRINCIPAL},
        json={"import": block["definition"]["identity"]},
    )
    response = asyncio.run(edits.search(request))
    assert response.status_code in (200, 201), response.json()
    return str(response.json()["id"])


def import_described(edits: Route5Edits, block: Mapping[str, Any]) -> str:
    dataset = import_dataset(edits, block)
    held = edits.search.datasets[dataset]
    edits.search.hold(
        StubDataset(
            part={**described(block), "dataset": dict(held.part["dataset"])},
            definition=held.definition,
        )
    )
    return dataset


def hold_described(edits: Route5Edits, block: Mapping[str, Any]) -> str:
    definition = definition_of(block)
    dataset = minted_id(definition)
    edits.search.hold(
        StubDataset(part=described({**block, "spec_id": dataset}), definition=definition)
    )
    return dataset


def show_described(ctx: _FakeToolContext, edits: Route5Edits, block: Mapping[str, Any]) -> str:
    dataset = hold_described(edits, block)
    show_dataset(ctx, edits, dataset)
    return dataset


CONSTANT_2023 = {"currency": "USD", "prices": "constant", "base_year": 2023}


def show_part(
    ctx: _FakeToolContext, edits: Route5Edits, block: Mapping[str, Any] = _FRANCE_KENYA
) -> str:
    """Show the dataset of `block`, French aid to Kenya by default, in `ctx` as a settled `/v2`
    part, and return its id.
    """
    part = import_described(edits, copy.deepcopy(dict(block)))
    show_dataset(ctx, edits, part)
    return part


def show_constant_part(
    ctx: _FakeToolContext, edits: Route5Edits, block: Mapping[str, Any] = _FRANCE_KENYA
) -> tuple[str, str]:
    """`show_part` of `block` beside route 5's copy of it in constant 2023 US dollars: both dataset
    ids.
    """
    part = show_part(ctx, edits, block)
    return part, show_edit(ctx, edits, part, {"unit": CONSTANT_2023})


def show_edit(
    ctx: _FakeToolContext,
    edits: Route5Edits,
    base: str,
    edit_set: Mapping[str, Any] | None = None,
    *,
    options: Sequence[str] = (),
) -> str:
    """Post route 5's edit of the `/v2` dataset `base` to `edits`, show the answer in `ctx` as a
    settled `/v2` part, and return its id.
    """
    body: dict[str, Any] = {"base": base}
    if edit_set is not None:
        body["set"] = dict(edit_set)
    if options:
        body["options"] = list(options)
    request = httpx2.Request("POST", "/v2/datasets", json=body)
    response = asyncio.run(edits.search(request))
    assert response.status_code == 201, response.json()
    dataset = str(response.json()["id"])
    show_dataset(ctx, edits, dataset)
    return dataset


def compile_edit(
    ctx: _FakeToolContext, edits: Route5Edits, base: str, options: Sequence[str]
) -> str:
    """Post route 5's edit counting `base` on the scope `options`, put the answer in `ctx` as the
    pin compiled from `base` on them (`AlignedPin`), and return its id.
    """
    request = httpx2.Request("POST", "/v2/datasets", json={"base": base, "options": list(options)})
    response = asyncio.run(edits.search(request))
    assert response.status_code in (200, 201), response.json()
    dataset = str(response.json()["id"])
    stored = edits.search.datasets[dataset]
    part = dict(stored.part)
    save_aligned_pin(
        ctx.state,
        AlignedPin(
            origin=base,
            option_ids=tuple(sorted(options)),
            spec_id=dataset,
            digest={"spec_block": entry_block(part)},
            definition=dict(stored.definition),
        ),
        warnings=(),
    )
    return dataset


def show_dataset(ctx: _FakeToolContext, edits: Route5Edits, dataset: str) -> None:
    stored = edits.search.datasets[dataset]
    part = dict(stored.part)
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            **PIN_SOURCES_SLOT.read(ctx.state),
            dataset: PinSource(
                block=entry_block(part),
                answer=part,
                definition=dict(stored.definition),
                settled=True,
            ),
        },
    )


_PUBLIC_ROLES = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}


def block_part(block: Mapping[str, Any]) -> dict[str, Any]:
    """The `/v2` part route 4 describes the dataset of `block`, a version 1 spec block, with.

    A set total is named as the set's published total. An unavailable scope option gives its
    availability code as its `reason`. Years and rows come from the download where route 4 states
    none. The part names its measure only where the block offers others, each of which becomes a
    `measure` alternative; otherwise the planner's words name its retrieval.
    """
    part = described(block)
    resolved = block.get("resolved") or {}
    read = version_1.readable_source(block)
    if not part["open_axes"] and read is not None:
        part["open_axes"] = [
            open_axis(axis.property, summable=axis.summable) for axis in read.open_axes
        ]
    if not part["entity_axes"] and read is not None:
        part["entity_axes"] = [
            {"role": _PUBLIC_ROLES[axis.column], "members": axis.member_count}
            for axis in read.open_entity_axes or ()
            if axis.column in _PUBLIC_ROLES and axis.member_count is not None
        ]
    download = resolved.get("download") or {}
    window = download.get("window") or {}
    coverage = part.get("coverage")
    if isinstance(coverage, dict) and coverage.get("from") is None and window.get("start_year"):
        coverage.update(
            {"from": window["start_year"], "to": window.get("end_year"), "rows": download["rows"]}
        )
    totals = {
        (role, group["total"]): group.get("label")
        for role, group in (resolved.get("entity_groups") or {}).items()
        if isinstance(group, Mapping) and isinstance(group.get("total"), str)
    }
    provenance = (resolved.get("facets") or {}).get("provenance") or {}
    reasons = {
        option["option_id"]: availability["code"]
        for choice in (resolved.get("scope_choices") or {}).get("choices") or ()
        for option in choice.get("options") or ()
        if (availability := option.get("availability") or {}).get("status") == "unavailable"
        and isinstance(availability.get("code"), str)
    }
    for alternative in part["alternatives"]:
        if alternative.get("relation") == "scope" and alternative.get("id") in reasons:
            alternative["reason"] = reasons[alternative["id"]]
    for name in part["names"]:
        role, _, node = str(name.get("about") or "").partition(":")
        label = totals.get((role, node))
        if label is not None:
            name.update(total_of=node, label=label)
        if name["kind"] == "source" and provenance.get("account") == PROVIDER_ACCOUNT:
            name["origin"] = "provider_reported"
    _name_rows(part, block)
    others = [
        {
            "relation": "measure",
            "label": other["label"],
            "axis": other["axis"],
            "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        }
        for other in resolved.get("alternative_measures") or ()
        if isinstance(spec_id := (other.get("definition") or {}).get("spec_id"), str)
    ]
    part["alternatives"] = [*part["alternatives"], *others]
    return with_measure(part, block)


def _name_rows(part: dict[str, Any], block: Mapping[str, Any]) -> None:
    """Name in `part` each party the question's words bound in `block`, as route 4 does: the row's
    first ref is `asked`, and each further ref is a member of it. A set read as its members,
    stating no total, is the group each member's name is `member_of`.
    """
    resolved = block.get("resolved") or {}
    groups = {
        column: group
        for column, group in (resolved.get("entity_groups") or {}).items()
        if isinstance(group, Mapping) and isinstance(group.get("ref"), str)
    }
    columns = {entity["ref"]: entity["role"] for entity in resolved.get("entities") or ()}
    for column, group in groups.items():
        for node in (group["ref"], *(group.get("members") or ())):
            columns.setdefault(node, column)
    names: list[dict[str, Any]] = part["names"]

    def name_of(node: str, label: str, origin: str) -> dict[str, Any]:
        found = next((n for n in names if n.get("node") == node and n["kind"] != "source"), None)
        if found is None:
            column = columns.get(node)
            found = {
                "kind": _ENTITY_KINDS.get(column or "", "place"),
                **({"about": f"{column}:{node}"} if column else {}),
                "node": node,
                "label": label,
                "origin": origin,
            }
            names.append(found)
        return found

    for row in block.get("_bound_refs") or ():
        node, *members = row["refs"]
        name_of(node, row["text"], "asked").update(origin="asked", label=row["text"])
        for member in members:
            name_of(member, member, "served")["member_of"] = node
    for group in groups.values():
        if group.get("total") is not None or not group.get("members"):
            continue
        for member in group["members"]:
            if any(n.get("node") == member for n in names):
                name_of(member, member, "served")["member_of"] = group["ref"]
        name_of(group["ref"], group.get("label") or group["ref"], "served")


_ENTITY_KINDS = {"origin": "provider", "destination": "recipient"}


def held_part(block: Mapping[str, Any], *, settled: bool = True) -> PinSource:
    """`block`, a version 1 spec block, as the `/v2` part describing its dataset, with the
    definition route 6 stores for it and the entity rows the search sent. The axes `block` marks
    as the planner's stay marked.
    """
    part = block_part(block)
    view = entry_block(part)
    if rows := asked_rows(view, sent=sent_rows(block, part)):
        view["_bound_refs"] = [row.model_dump(mode="json") for row in rows]
    if PLANNER_AXES_BLOCK_KEY in block:
        view[PLANNER_AXES_BLOCK_KEY] = block[PLANNER_AXES_BLOCK_KEY]
    return PinSource(block=view, answer=part, definition=held_definition(block), settled=settled)


def sent_rows(block: Mapping[str, Any], part: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The entity rows the search behind `block` was asked with, one per row it bound. A recorded
    block with no `_bound_refs` gets one row per party or place `part` names as asked, with no
    role.
    """
    if "_bound_refs" not in block:
        return [
            {"text": name.get("label") or name["node"], "dcid": name["node"]}
            for name in part["names"]
            if name.get("origin") == "asked" and name.get("node") and name["kind"] != "source"
        ]
    return [
        {
            "text": row["text"],
            "role": row.get("role"),
            "dcid": row["refs"][0],
            **({"name": row["identity"]} if row.get("identity") not in row["refs"] else {}),
        }
        for row in block["_bound_refs"] or ()
    ]


def held_definition(block: Mapping[str, Any]) -> dict[str, Any]:
    """The definition route 6 stores for the dataset of `block`. A block stating no identity is a
    separate dataset, keyed by its spec_id.
    """
    compiled = (
        ((block.get("resolved") or {}).get("scope_choices") or {}).get("compiled") or {}
    ).get("identity")
    if isinstance(compiled, Mapping):
        return definition_of({**block, "definition": {"identity": compiled}})
    definition = definition_of(block)
    if not (block.get("definition") or {}).get("identity"):
        keyed(block["spec_id"], definition, block["spec_id"])
    return definition


def held_copy_id(block: Mapping[str, Any], period: Period) -> str:
    """The pin a requirement over `period` has in place of `block` shown as a `/v2` part: route 5's
    copy over `period`, or the block's spec_id where its definition is over `period` already.
    """
    definition = held_definition(block)
    window = dataset_window(period_window(period))
    if definition.get("window") == window:
        return str(block["spec_id"])
    return edited_id(str(block["spec_id"]), definition, window=window)


def show_parts(ctx: _FakeToolContext, *blocks: Mapping[str, Any]) -> None:
    PIN_SOURCES_SLOT.write(ctx.state, {block["spec_id"]: held_part(block) for block in blocks})


def shown_as_parts(ctx: _FakeToolContext) -> None:
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            spec_id: held_part(source.block, settled=source.settled)
            if source.block is not None and source.answer is None
            else source
            for spec_id, source in PIN_SOURCES_SLOT.read(ctx.state).items()
        },
    )


def held_source(block: Mapping[str, Any]) -> SelectedSource:
    held = held_part(block)
    assert held.block is not None
    return block_source(held.block, definition=held.definition)


def compiles_among(*blocks: Mapping[str, Any]) -> CompilesAmong:
    return CompilesAmong(
        *blocks,
        _US_TOTAL,
        _US_MULTILATERAL,
        *(b for b in _SUM_BLOCKS.values() if isinstance(b, dict) and "resolved" in b),
    )
