"""Helpers the planner agent tests share: the fake tool context, recorded search
blocks and their spec ids, decision and requirement builders, and scripted ask
events."""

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
from harness.plan.search.answer import block_source, spec_block_view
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

# The `decision`, `requirement`, `derived_requirement` and `requirements`
# fixtures, from conftest.py. Annotated structurally rather than imported: a
# test module importing its own conftest by name is ambiguous when the
# workspace root has one too.
DecisionFactory = Callable[..., Decision]


RequirementFactory = Callable[..., EvidenceRequirement]


class _FakeToolContext:
    """A minimal stand-in for the context a planner tool call runs on
    (`..planner_tools`).

    `.state` (a plain, mutable mapping), `.records` (the turn's transcript,
    read through `harness.agents.planner.session.session_steps` by
    `harness.agents.planner.call.elected_spec_ids` to find what the user chose answering
    `ask_user_question`, and by `harness.agents.planner.call.answered_since_referral` to
    find whether they answered at all), `.run_ended` (where
    `declare_ready` ends the run) and the call's `.function_call_id` are all the
    planner's tool functions use. The records are empty by default: a test
    that needs an election on record adds `_ask_event` and `_answer_event`,
    below, and one that needs an answer or a referral
    `_ask_answered_events` and `_hand_back`.
    """

    def __init__(self) -> None:
        self.state: dict[str, str] = {}
        self.records: list[AgentRecord] = []
        self.run_ended = False
        self.function_call_id = "call-1"


def _referred_event(kind: ReferralKind, requirement_id: str | None) -> AgentRecord:
    """The `propose_plan` answer whose translation hands the plan back."""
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
    """The answer to the `ask_user_question` call `call_id`: the user's, what
    the `result` of `body` says (`one_answer`), when `body` holds one, or
    else the tool's own."""
    if "result" in body:
        return user_answer(call_id, one_answer(body["result"]))
    return tool_answers((call_id, PLANNER_ASK, body))


# The wire id the turn's `ask` pause goes by in these records. The turn loop
# mints a fresh one for every pause; one id serves every round here, which
# the pairing by nearest preceding call (`harness.agents.planner.session.session_steps`)
# reads as the loop's would.
_ASK_PAUSE_ID = "int_ask"


def _clarify_ask_event(*questions: list[dict[str, str]]) -> AgentRecord:
    """The `ask` pause the graph's own `ask` node puts to the user, its
    payload `harness.agents.planner.call._offered_candidates` reads, distinct from
    `ask_user`'s flat `args["candidates"]`: the pause's payload nests under
    `args["payload"]`. Each argument is one question's candidates, under the
    ids `q1`, `q2`, ... by position (`harness.turn.slots.asks.ask_questions`)."""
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
    """One question's answer: the candidate `spec_id` picked."""
    return {"kind": "option", "spec_id": spec_id}


def _clarify_answer_event(*answers: dict[str, str]) -> AgentRecord:
    """The user's answer to `_clarify_ask_event`, the shape `harness.studio`'s
    `/interrupt` route sends: one answer per question, by position under
    `q1`, `q2`, ..."""
    result = {"answers": {f"q{number}": answer for number, answer in enumerate(answers, start=1)}}
    return user_answer(_ASK_PAUSE_ID, result)


# The Ghana turn: net ODA to Ghana summed over its providers, added to Ghana's
# net flows on external debt, each side pinned to a source of its own dataset.
# Each source's identity is over every year.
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


# A provider's flows table Search may serve beyond today's declared ones.
NEW_FLOWS = "provenance/NewProviderFlows"


# The account Search serves for each table's provenance; IDS states none.
_ACCOUNTS = dict.fromkeys((CRS, IMPUTED, DAC2A, NEW_FLOWS), PROVIDER_ACCOUNT)


def _hold_ghana_sources(ctx: _FakeToolContext, *, datasets: tuple[str, str], held_as: str) -> None:
    """Put the two Ghana sources, of `datasets` in turn, where `held_as` says the turn holds them.

    `shown`: blocks the planner was shown (`PIN_SOURCES_SLOT`). `found`: sources the
    translator's search recorded, as a referral's candidates are.
    """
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
    """A plan summing two pinned sources, of `datasets` in turn, held in `ctx` as `held_as` says."""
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


# The datasets `_sum_of_two_sources` adds by default, as a `combination_unasked`
# refusal's `detail` lists them.
_AID_AND_DEBT = [DAC2A, IDS]


def _combination_asked(
    *answers: Any,
    options: list[dict[str, str]] | None = None,
    call_id: str = "ask-1",
    about: tuple[str, list[str]] | None = ("net_flows", _AID_AND_DEBT),
) -> list[Any]:
    """A `combination_unasked` refusal naming the sum `about` (its requirement id and
    datasets; `None` for no refusal), then an `ask_user_question` call offering
    `options`, `COMBINATION_OPTIONS` by default, and one response to it per answer in
    `answers`."""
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


# Search's answer to "Bilateral plus imputed multilateral aid from France to
# Kenya": gross disbursements elected, net disbursements offered beside it.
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
    """The spec_id a requirement over `period` pins in place of `block`'s.

    A shown block whose identity hashes to its spec_id is on record, so a pin of
    it moves to route 5's copy of its dataset over `period`
    (`harness.agents.planner.submit.chain._window_pins`, served by `route5_wholes`).
    That is the spec_id itself when the definition is over `period` already.
    Computed from the block's own identity, with no call to the code under test,
    so a block production fails to put on record fails the test that expects it
    windowed.
    """
    identity = block["definition"]["identity"]
    assert spec_id_for(canonicalize(identity)) == block["spec_id"], "the block is not on record"
    window = period_window(period)
    if identity.get("requested_window") == window:
        return block["spec_id"]
    return window_copy_id(block, dataset_window(window))


def held_window(identity: Mapping[str, Any]) -> dict[str, Any] | None:
    """The years a copy's `identity` is over, as an identity's `requested_window`: a
    route 5 copy's `window` read back (`requested_window`), or the `requested_window` a
    copy built in the harness states."""
    if "requested_window" in identity:
        return dict(identity["requested_window"])
    return requested_window(identity.get("window"))


# The requirement ids of the US 2023 plans (`_us_2023`), which no reader text names.
_PART, _WHOLE, _SHARE, _COMPARE, _TOTAL, _SUM = (
    "health_crs",
    "total_oda",
    "share_health",
    "compare_totals",
    "sum_total",
    "health_plus_total",
)


def _us_block(name: str) -> dict[str, Any]:
    """`US_2023`'s block `name`, or, as "dac1_contributions", the DAC1 total with the
    provider choice dfo-apis gives it (`dac1_with_contributions`), as
    "dac1_multilateral", that total read as DAC1 multilateral ODA
    (`dac1_multilateral`), as "no_bilateral", that total with no bilateral option served
    (`total_without_bilateral`), as "malaria", the health part narrowed to CRS
    12262, malaria control (`_malaria_block`), or, as "untitled_<name>", block
    `<name>` with no dataset named (`facets.provenance` unset)."""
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
    """`US_2023`'s health part bound to CRS 12262, malaria control, in every identity it
    states and in its definition, a part of its own under a spec_id of its own."""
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
    """Propose the US 2023 part `part` as a share of `whole`, or compared with it,
    each pinned to its block (`_us_block`), the whole to none when `None`; with
    `declared`, the whole declares itself the part over every `whole_axis` (`whole_of`);
    the whole's source written as `source`; with `quotient`, the part summed by year
    is divided by the whole as a `quotient_of`, as the planner wrote the share in a
    recorded Studio run; with `summed_whole`, the whole too is summed by year and
    the part summed by year is a `share_of` it, or a `quotient_of` it with `quotient`; with `accept`, the part and the whole each declare the provider option their
    pin is counted on, so each keeps its own (`_keeping_its_own`);
    with `denominator`, a decision of the planner's the whole alone cites; `extra`
    is proposed after the rest; `own` are further decisions the part cites."""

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
    """The provider option `block` is counted on, as a dataset requirement declares it
    to keep it beside inputs counted otherwise (`DatasetRequirement.scope_options`);
    none where `block` has no provider choice."""
    scope = ((block or {}).get("resolved") or {}).get("scope_choices") or {}
    return tuple(c["active"] for c in scope.get("choices", ()) if c["axis"] == "flow_scope")


def _pins(ctx: _FakeToolContext) -> list[tuple[str, str | None]]:
    """Each dataset requirement of the plan `ctx` holds, with its pin."""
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


# dfo-apis's offline engine answering DAC countries' DAC1 totals on each provider scope,
# and CRS health aid to Kenya from IDA and from the United States
# (`sum_multilateral_outflows.json`).
_SUM_BLOCKS: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "agents" / "sum_multilateral_outflows.json"
    ).read_text()
)


def _named(block: dict[str, Any]) -> list[Entity]:
    """The parties `block` binds, as a plan names them: a set's total by Search's label
    for the set, each other entity by its label."""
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
    """A copy of `block`, a DAC countries' total, binding IDA beside that total on its
    donor side, under a spec_id of its own, with IDA's entity as Search marks it
    (`ida_health_to_kenya`): a multilateral organisation."""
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
    """A copy of `block` whose donor set names neither its total nor its members, only
    what it holds (`holds_multilaterals`)."""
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
    """A copy of `block` as the planner holds a search for it (`pin_by_search`):
    every axis Search settled other than by default marked as the planner's. With
    `stated`, Search read its provider row in the searched words ("multilateral ODA"),
    an explicit entry from text in place of the entry from a choice it was recorded
    with."""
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
    """`requirement_id` pinning `block` over 2019, naming the parties it binds (`_named`)."""
    return DatasetRequirement(
        id=requirement_id,
        decision_ids=["measure"],
        measure=f"figure {requirement_id}",
        entities=_named(block),
        period=Period(start=2019, end=2019),
        source_spec_id=block["spec_id"],
    )


def _another_part(block: dict[str, Any]) -> dict[str, Any]:
    """A copy of `block` as a part of its own (`PartScope.base`), under a spec_id of its
    own, binding the same donor and compiling to the same identity."""
    part = block["resolved"]["scope_choices"]["base"]["spec_id"]
    text = json.dumps(block)
    for held, other in ((part, f"spec_{'6' * 32}"), (block["spec_id"], f"spec_{'5' * 32}")):
        text = text.replace(held, other)
    return json.loads(text)


def _french_dac1(block: dict[str, Any]) -> dict[str, Any]:
    """A copy of `block`, one of `_SUM_BLOCKS`' DAC countries' DAC1 rows, as France's
    row reads: France bound as its donor, as `us_health_to_kenya` binds the United
    States, so no donor set, under the spec_ids its identities hash to."""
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
    """`numerator` as a share of `denominator`."""
    return ShareOfRequirement(
        id=_SHARE,
        decision_ids=["measure"],
        numerator=RequirementSide(input_id=numerator),
        denominator=RequirementSide(input_id=denominator),
    )


def _difference(minuend: str, subtrahend: str) -> ComparisonRequirement:
    """`minuend` less `subtrahend`."""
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
    """`input_id` reduced by `reduction` over `group_by`."""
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
    """The France to Kenya block in constant 2023 US dollars, under its own spec_id."""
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
    """The France to Kenya block offering its count in constant prices (axis `unit`)
    under `_CONSTANT_GROSS`, as dfo-apis lists it."""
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
    """The `ask` node's unit question about `part` through the clarify interrupt, and
    the user's answer in `prices`: constant 2023 US dollars, or current US dollars.
    The turn records no unit served for `part`, so the part takes the answer's prices
    alone (`harness.agents.planner.call.prices_chosen`)."""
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
    """The France to Kenya block as Search re-reads it in `unit` under `spec_id`,
    its identity requesting the unit (`data_mcp.definitions.writes.unit_identity`)."""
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
    """The user answered the unit question on `part`, the gross part by default, with
    `chose`, and the `ask` node recorded that the agent fetches `fetched`, served in
    `served`."""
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
    """Record `block` as a settled answer the planner was shown this entry."""
    PIN_SOURCES_SLOT.write(ctx.state, {block["spec_id"]: PinSource(block=block, settled=True)})


def import_shown(ctx: _FakeToolContext, edits: Route5Edits) -> dict[str, str]:
    """Route 5's recorded import of each version 1 dataset shown in `ctx`
    (`import_definition`), with `edits` serving dfo-apis: the id of the dataset each is
    imported to, by its version 1 spec_id. Each imported dataset is held in `edits`
    described as route 4 describes it, from its block."""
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
    """Post the import of `block`'s version 1 definition to `edits`, answered from
    dfo-apis' recorded imports: the id of the dataset it imports to, which `edits` holds."""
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
    """`import_dataset` of `block`, with the dataset it imports to held in `edits`
    described as route 4 describes it, from `block`: the dataset's id."""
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
    """Hold the dataset of `block`, a spec block no import is recorded for, in `edits`:
    the definition route 6 stores for it (`definition_of`) under the id route 5 stores it
    by (`minted_id`), described as route 4 describes it, from `block`. Returns the
    dataset's id."""
    definition = definition_of(block)
    dataset = minted_id(definition)
    edits.search.hold(
        StubDataset(part=described({**block, "spec_id": dataset}), definition=definition)
    )
    return dataset


def show_described(ctx: _FakeToolContext, edits: Route5Edits, block: Mapping[str, Any]) -> str:
    """`hold_described` of `block`, shown in `ctx` as a settled `/v2` part: the dataset's id."""
    dataset = hold_described(edits, block)
    show_dataset(ctx, edits, dataset)
    return dataset


# Route 5's `set.unit` of constant 2023 US dollars.
CONSTANT_2023 = {"currency": "USD", "prices": "constant", "base_year": 2023}


def show_part(
    ctx: _FakeToolContext, edits: Route5Edits, block: Mapping[str, Any] = _FRANCE_KENYA
) -> str:
    """Show the dataset of `block`, French aid to Kenya by default, in `ctx` as a settled
    `/v2` part held in `edits` (`import_described`): the dataset's id."""
    part = import_described(edits, copy.deepcopy(dict(block)))
    show_dataset(ctx, edits, part)
    return part


def show_constant_part(
    ctx: _FakeToolContext, edits: Route5Edits, block: Mapping[str, Any] = _FRANCE_KENYA
) -> tuple[str, str]:
    """`show_part` of `block`, beside route 5's copy of it in constant 2023 US dollars,
    also shown: the part's dataset id, and the constant copy's."""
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
    """Post route 5's edit setting `edit_set`, or counting on the scope `options`, on the
    `/v2` dataset `base` to `edits`, and show the dataset it answers in `ctx` as a
    settled `/v2` part, held with the definition route 6 stores for it. Returns the
    dataset's id."""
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
    """Post route 5's edit counting the `/v2` dataset `base` on the scope `options` to
    `edits`, as the planner posts the ready edit a part's alternative carries, and hold
    the dataset it answers in `ctx` as the pin compiled from `base` on those options
    (`AlignedPin`), with the route 4 part describing it and the definition route 6
    stores for it. Returns the dataset's id."""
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
            digest={"spec_block": spec_block_view(part)},
            definition=dict(stored.definition),
        ),
        warnings=(),
    )
    return dataset


def show_dataset(ctx: _FakeToolContext, edits: Route5Edits, dataset: str) -> None:
    """Show the `/v2` dataset `dataset` that `edits` holds in `ctx` as a settled `/v2` part,
    described as route 4 describes it and held with the definition route 6 stores for it."""
    stored = edits.search.datasets[dataset]
    part = dict(stored.part)
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            **PIN_SOURCES_SLOT.read(ctx.state),
            dataset: PinSource(
                block=spec_block_view(part),
                answer=part,
                definition=dict(stored.definition),
                settled=True,
            ),
        },
    )


# The `/v2` public role of each role column a version 1 block names.
_PUBLIC_ROLES = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}


def block_part(block: Mapping[str, Any]) -> dict[str, Any]:
    """The `/v2` part route 4 describes the dataset of `block`, a version 1 spec block,
    with, under its spec_id (`described`), naming each set total it binds as that set's
    published total (`total_of`) labelled by the set, as route 4 names a group total, and
    a source table of the provider's own flows `provider_reported`. A scope option the
    block states unavailable carries its availability code as its `reason`, and the axes
    its slots leave open are its `open_axes`, the years and rows its download states its
    coverage where route 4 states none, and each flow side or place it leaves open
    with a count of its members an `entity_axes` entry, as the version 1 reader reads
    them (`harness.db.version_1.readable_source`). A block offering other measures
    names its measure by its label, as route 4 names a measure it elected among them,
    and each other measure is a `measure` alternative naming that measure's dataset
    (`with_measure`, as a compiled part names it); a block offering none names no
    measure, so its retrieval is named by the planner's words."""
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
    """Name, in `part`, the `/v2` part describing `block`, a version 1 spec block, each
    party the question's words bound (`_bound_refs`) as route 4 names it: the name of
    the row's first ref is `asked`, labelled by the words, and each further ref is a
    member of it (`member_of`). A named set `block` reads as its members, stating no
    total, is the group each member's name is `member_of`, named by its label where
    no name states its node."""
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


# The `/v2` name kind of a party on each role column a version 1 block names.
_ENTITY_KINDS = {"origin": "provider", "destination": "recipient"}


def held_part(block: Mapping[str, Any], *, settled: bool = True) -> PinSource:
    """`block`, a version 1 spec block, held as the `/v2` part describing its dataset
    under its spec_id (`block_part`), with the definition route 6 stores for it
    (`held_definition`), its view keeping the rows the question's words bound
    (`asked_rows`) for the entity rows the search sent (`sent_rows`) under
    `_bound_refs`, as `harness.pipeline.answer_digest` writes them. The axes `block`
    marks as the planner's stay marked."""
    part = block_part(block)
    view = spec_block_view(part)
    if rows := asked_rows(view, sent=sent_rows(block, part)):
        view["_bound_refs"] = [row.model_dump(mode="json") for row in rows]
    if PLANNER_AXES_BLOCK_KEY in block:
        view[PLANNER_AXES_BLOCK_KEY] = block[PLANNER_AXES_BLOCK_KEY]
    return PinSource(block=view, answer=part, definition=held_definition(block), settled=settled)


def sent_rows(block: Mapping[str, Any], part: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The entity rows the search that answered `block`, a version 1 spec block shown
    as `part` (`block_part`), was asked with: one per row it bound (`_bound_refs`),
    stating the row's words and role, pinning its first ref, and naming its identity
    where that is no ref. A recorded block keeping no `_bound_refs` was asked with one
    row per party or place `part` names as asked, in the words of its label, pinning
    its node and stating no role."""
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
    """The definition route 6 stores for the dataset of `block`, a version 1 spec block
    (`definition_of`): of the identity its scope record compiles to where it states one,
    else of its own. A block stating no identity is a dataset of its own, keyed by its
    spec_id (`keyed`)."""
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
    """The pin a requirement over `period` holds in place of `block`, a version 1 spec
    block shown as a `/v2` part (`held_part`): route 5's copy of its dataset over that
    period, or its own spec_id where its definition is over that period already."""
    definition = held_definition(block)
    window = dataset_window(period_window(period))
    if definition.get("window") == window:
        return str(block["spec_id"])
    return edited_id(str(block["spec_id"]), definition, window=window)


def show_parts(ctx: _FakeToolContext, *blocks: Mapping[str, Any]) -> None:
    """Record each of `blocks`, a version 1 spec block, as a settled `/v2` part the
    planner was shown this entry (`held_part`), in place of any shown before."""
    PIN_SOURCES_SLOT.write(ctx.state, {block["spec_id"]: held_part(block) for block in blocks})


def shown_as_parts(ctx: _FakeToolContext) -> None:
    """Hold each version 1 spec block `ctx` shows the planner as the `/v2` part describing
    its dataset (`held_part`), as settled as it was shown."""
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
    """The source a plan selects in `block`, a version 1 spec block, read as the `/v2`
    part describing its dataset with its definition (`held_part`)."""
    held = held_part(block)
    assert held.block is not None
    return block_source(held.block, definition=held.definition)


def compiles_among(*blocks: Mapping[str, Any]) -> CompilesAmong:
    """A `CompilesAmong` over `blocks`, then the DAC1 rows the planner tests read
    (`_US_TOTAL`, `_US_MULTILATERAL` and `_SUM_BLOCKS`'s spec blocks): route 5's compile
    of one of them on another's options answers that one's dataset."""
    return CompilesAmong(
        *blocks,
        _US_TOTAL,
        _US_MULTILATERAL,
        *(b for b in _SUM_BLOCKS.values() if isinstance(b, dict) and "resolved" in b),
    )
