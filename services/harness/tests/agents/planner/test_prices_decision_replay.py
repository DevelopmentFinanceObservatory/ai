"""A recorded planner turn on the prices the user chose, replayed on dev Search's answers.

The user asked for UK ODA trends, in-donor refugee costs and the share going
to Africa, and answered the orchestrator's prices question on the UK ODA part
(`PART`) with constant prices. The planner pinned the constant-price series a
later search found, and its first draft was recorded. Translation then handed
`uk_total_oda` back: the pin it was aligned to was not found, and discovery
offered `FOUND`, the same series over 1960 to 2025. Each of the planner's six
re-pins to that series is replayed here, in the order and with the arguments
the planner sent.

The recording holds dev Search's version 1 spec blocks. Each is read as the `/v2`
part describing the dataset dfo-apis' recorded import maps it to
(`testkit.harness.data_mcp_definitions.recorded_import`), held with the definition
route 6 stores for that dataset, and every spec_id the recording names is that
dataset's id. Admission's compiles are route 5's `{base, options}` edits, answered
with the dataset the recorded compile imports to.
"""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

import httpx2
import pytest
from harness.agents.host import answers
from harness.agents.planner.reads import source_reads as planner_source_reads
from harness.agents.planner.submit.alignment.pins import ScopeRead
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.discovery.discover_source import found_blocks
from harness.pipeline.translation.discovery.log import DiscoveryLog, DiscoveryRecord, save_log
from harness.pipeline.translation.referral import Referral, ReferralKind, save_referral
from harness.plan.model.decisions import DecisionFixes, ResolvedBy
from harness.plan.model.plan import plan_revision
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search import dataset_edit
from harness.plan.search.alternatives import answered_part
from harness.plan.search.answer import block_source, outcome_from_answer, spec_block_view
from harness.plan.search.dataset_definition import DefinitionNotReadError
from harness.plan.search.envelope import DiscoveryOutcome, DiscoveryStatus
from harness.plan.search.scope_choices import PLANNER_AXES_BLOCK_KEY
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    ALIGNED_PINS_STATE_KEY,
    ALIGNMENTS_SLOT,
    ASKS_STATE_KEY,
    FOUND_SOURCES_SLOT,
    PIN_SOURCES_SLOT,
    SCOPE_UNREAD_BLOCK_KEY,
    UNSUPPORTED_SLOT,
    AlignedPin,
    PinSource,
    scope_unread,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import held_sources, save_found_sources
from harness.turn.slots.keys import (
    ORCHESTRATOR_SPEC_WARNINGS_KEY,
    ORCHESTRATOR_SPECS_SLOT,
)
from harness.turn.slots.searches import store_search
from testkit.harness.data_mcp_definitions import (
    ANSWER_PATH,
    RELEASE,
    SearchStub,
    StubDataset,
    dataset_unknown,
    problem,
    recorded_import,
    serving_apis,
)
from testkit.v2_contract import search_answer

from ...support.agents.planner_agent import (
    _FakeToolContext,
    _prices_ask_events,
    held_part,
)
from ...support.agents.planner_tools import call_planner_tool, planner_tools
from ...support.agents.session_events import response_event
from ...support.cards.v2_units import unit_option

_FIXTURE = Path(__file__).parents[2] / "fixtures" / "agents" / "prices_decision_uk_oda.json"


def _recorded_blocks(recording: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Every spec block `recording` holds: the orchestrator's searches', translation's
    search's, and admission's compiles'."""
    for search in recording["searches"].values():
        yield from (part["spec"] for part in search)
    yield from (part["spec"] for part in recording["translator"]["parts"])
    for resolve in recording["resolves"]:
        yield from (part["spec"] for part in resolve["envelope"]["parts"])


def _imports(recording: Mapping[str, Any]) -> dict[str, StubDataset]:
    """dfo-apis' recorded import of each spec block `recording` holds, by its version 1
    spec_id: the dataset its version 1 definition imports to (`recorded_import`)."""
    imported: dict[str, StubDataset] = {}
    for block in _recorded_blocks(recording):
        dataset = recorded_import(block["definition"]["identity"])
        assert isinstance(dataset, StubDataset), (block["spec_id"], dataset)
        imported[block["spec_id"]] = dataset
    return imported


_IMPORTED = _imports(json.loads(_FIXTURE.read_text()))


def _on_v2(text: str) -> str:
    """`text` with each version 1 spec_id the recording names replaced by the id of the
    dataset dfo-apis imports it to."""
    for old, dataset in _IMPORTED.items():
        text = text.replace(old, dataset.id)
    return text


AS_SENT: dict[str, Any] = json.loads(_on_v2(_FIXTURE.read_text()))
# The definition route 6 stores for each dataset the recording names, by its id.
_DEFINITIONS = {dataset.id: dict(dataset.definition) for dataset in _IMPORTED.values()}

# The recorded `share_denominator` decision names `denominator_scope` in its
# `fixes`, with options about the share's provider scope. The share is keyed
# on no axis, so the field settled to nothing; a draft fixing one enum field
# now lists that field's values as its options, and every call stating the
# decision is refused as sent. The replay states it as a rationale, which
# records the same plan.
_MISNAMED = "share_denominator"


def _as_a_rationale(call: Mapping[str, Any]) -> dict[str, Any]:
    arguments = call["arguments"]
    decisions = [
        {**decision, "fixes": None} if decision["slot"] == _MISNAMED else decision
        for decision in arguments.get("decisions", ())
    ]
    return {**call, "arguments": {**arguments, "decisions": decisions}}


RECORDED: dict[str, Any] = {**AS_SENT, "calls": [_as_a_rationale(c) for c in AS_SENT["calls"]]}

PART = _IMPORTED["spec_20bdd20a52e5f19f51a96c54bb40c2de"].id
FOUND = _IMPORTED["spec_bf915cf71ebfc1b5772ca64b393e50ec"].id
_TOTAL = _IMPORTED["spec_8877bd41b91e6a87835be50f04331cf6"].id
_AFRICA = _IMPORTED["spec_8e4d7752bce78dd20af5e103a074db50"].id
_IDRC = _IMPORTED["spec_7bd087a1236928118ebac9ded4141694"].id
# The pin of the first draft that translation did not find: the recorded compile of
# `_TOTAL` on net disbursements.
_TOTAL_NET = _IMPORTED["spec_09663f8f6ae191d0c9929803aea4938d"].id
# Route 5's edit counting `FOUND` on net disbursements, as `FOUND`'s part offers it, and
# the dataset it stores: the recorded compile of `FOUND` on net disbursements.
_FOUND_NET = {"base": FOUND, "options": ["measure_basis:net"]}
_FOUND_NET_DATASET = _IMPORTED["spec_b9d0dc4018ed510444718bb5f1cd91ed"].id


def _block(spec_id: str) -> dict[str, Any]:
    """The recorded spec block of the dataset `spec_id`."""
    return next(dict(block) for block in _recorded_blocks(RECORDED) if block["spec_id"] == spec_id)


def _unit_axis(spec_id: str) -> list[dict[str, Any]]:
    """The unit axis dfo-apis lists on the part describing the dataset `spec_id`: the unit
    in force, active, then the other price basis in US dollars with route 5's edit storing
    the dataset in it. Every dataset the recording names is a US dollar series counted
    natively at current prices, its definition stating constant 2024 US dollars or no unit."""
    constant = unit_option("USD", "US dollars", base_year=2024)
    current = unit_option("USD", "US dollars")
    served, other = (
        (constant, current) if _DEFINITIONS[spec_id].get("unit") else (current, constant)
    )
    unit = {k: v for k, v in other["params"]["unit"].items() if k != "noun"}
    return [
        {k: v for k, v in served.items() if k != "edit"}
        | {"active": True, "settled_by": "assumed"},
        other | {"edit": {"base": spec_id, "set": {"unit": unit}}},
    ]


def _without_rule_axes(alternatives: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`alternatives` less every scope alternative on a rule axis: the unit axis, which
    lists the unit the part is served in, stays."""
    return [a for a in alternatives if a.get("relation") != "scope" or a.get("axis") == "unit"]


def _held(spec_id: str, *, warnings: tuple[str, ...] = ()) -> PinSource:
    """The dataset `spec_id` held as the settled `/v2` part describing it (`held_part`),
    listing its unit axis (`_unit_axis`), with the definition dfo-apis imports its recorded
    block to and `warnings`."""
    held = held_part(_block(spec_id))
    part = {**(held.answer or {})}
    part["alternatives"] = [*part["alternatives"], *_unit_axis(spec_id)]
    block = spec_block_view(part)
    if PLANNER_AXES_BLOCK_KEY in (held.block or {}):
        block[PLANNER_AXES_BLOCK_KEY] = (held.block or {})[PLANNER_AXES_BLOCK_KEY]
    return held.model_copy(
        update={
            "answer": part,
            "block": block,
            "definition": _DEFINITIONS[spec_id],
            "warnings": warnings,
        }
    )


def _part(spec_id: str) -> dict[str, Any]:
    """The `/v2` part route 4 describes the dataset `spec_id` with (`_held`)."""
    part = _held(spec_id).answer
    assert part is not None
    return {"index": 0, **copy.deepcopy(part)}


def _translated() -> dict[str, Any]:
    """Translation's search for `uk_total_oda`, answered as recorded: one `definite`
    part, `FOUND`, which bound the United Kingdom the search named as donor."""
    part = _part(FOUND)
    for name in part["names"]:
        if name.get("node") == "country/GBR":
            name["origin"] = "asked"
    return search_answer(part, release=RELEASE)


def _candidate(spec_id: str) -> dict[str, Any]:
    """The dataset `spec_id` as a `candidates` part offers it: its dataset and sentence."""
    part = _part(spec_id)
    return {"dataset": part["dataset"], "sentence": part["sentence"]}


def _candidates(*spec_ids: str) -> dict[str, Any]:
    """A route 4 answer whose one part offers each of `spec_ids` as a candidate."""
    part = {
        "index": 0,
        "status": "candidates",
        "question": "the United Kingdom's total ODA",
        "candidates": [_candidate(spec_id) for spec_id in spec_ids],
        "candidates_total": len(spec_ids),
        "names": [],
        "alternatives": [],
    }
    return search_answer(part, release=RELEASE)


def as_candidates() -> dict[str, Any]:
    """Translation's search answered as a `candidates` part offering `FOUND` and
    `_TOTAL`, each by its dataset and sentence alone, as route 4 offers a candidate."""
    return _candidates(FOUND, _TOTAL)


def recorded_apis(
    *,
    answer: Literal["refused", "unavailable", "candidates"] | None = None,
    described: Mapping[str, Mapping[str, Any]] | None = None,
) -> SearchStub:
    """dfo-apis serving the recording: each dataset it names described by its `/v2`
    part (`_part`), or by the part `described` gives for it, with its stored definition,
    and each recorded compile as route 5's edit counting its base on the recorded
    scope options, answered with the dataset the compile's block imports to.

    `answer` answers every route asked about `FOUND`: `refused`, as dfo-apis refuses an
    id it holds no dataset under, `unavailable`, as it answers when it cannot serve
    now, or `candidates`, a describe answering no one dataset."""
    made_by = {
        resolve["envelope"]["parts"][0]["spec"]["spec_id"]: {
            "base": resolve["arguments"]["spec_id"],
            "options": [entry["option_id"] for entry in resolve["arguments"]["scope_entries"]],
        }
        for resolve in RECORDED["resolves"]
        if resolve["arguments"].get("scope_entries")
    }
    parts = {spec_id: _part(spec_id) for spec_id in _DEFINITIONS} | dict(described or {})
    refuse = {
        "refused": {FOUND: dataset_unknown(FOUND)},
        "unavailable": {
            FOUND: problem(503, "service_unavailable", "retry", "dfo-apis cannot serve now.")
        },
    }
    return SearchStub(
        (
            StubDataset(
                part=parts[spec_id],
                definition=definition,
                made_by=(made_by[spec_id],) if spec_id in made_by else (),
            )
            for spec_id, definition in _DEFINITIONS.items()
        ),
        refuse=refuse.get(answer or ""),
        answer={FOUND: as_candidates()} if answer == "candidates" else None,
    )


class _NoDataMcp:
    """A data-mcp surface the planner makes no call to: every read of a `/v2` part goes
    to dfo-apis. `calls` holds each call it was asked, which it fails."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Mapping[str, Any]]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        self.calls.append((op, arguments))
        return ToolCallResult(is_error=True, structured_content={"code": "upstream_error"})


def _turn_so_far(ctx: _FakeToolContext) -> None:
    """The planner's entry as it opened: the asks the `plan` call recorded, both
    searches' parts shown, and the user's answer of constant prices to the unit
    question on `PART`, with no unit served recorded for it."""
    ctx.state[ASKS_STATE_KEY] = RECORDED["asks"]
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            part["spec"]["spec_id"]: _held(
                part["spec"]["spec_id"],
                warnings=tuple(w["code"] for w in part.get("warnings", ())),
            )
            for search in ("current", "constant")
            for part in RECORDED["searches"][search]
        },
    )
    ctx.records = _prices_ask_events(PART)


def _discovered(answer: Mapping[str, Any]) -> DiscoveryOutcome:
    """What discovery reads of `answer`, its search's route 4 answer (`outcome_from_answer`),
    with each `definite` source read with the definition dfo-apis stores for its dataset,
    as discovery reads it (`block_source`)."""
    outcome = outcome_from_answer(answer)
    if outcome.status is not DiscoveryStatus.DEFINITE:
        return outcome
    sources = tuple(
        block_source(block, definition=_DEFINITIONS[source.spec_id])
        for source, block in zip(outcome.sources, outcome.blocks, strict=True)
    )
    return outcome.model_copy(update={"sources": sources})


def _handed_back(ctx: _FakeToolContext, *, held: bool, answer: Mapping[str, Any]) -> None:
    """Translation's verdict on the first draft: `uk_total_oda`'s pin not found,
    `FOUND` offered in its place, as discovery records what its search
    answered (`answer`), and the blocks it found when `held`
    (`harness.pipeline.translation.discovery.discover_source.found_blocks`)."""
    outcome = _discovered(answer)
    (candidate,) = (source for source in outcome.sources if source.spec_id == FOUND)
    referral = Referral(
        kind=ReferralKind.PINNED_SOURCE_NOT_FOUND,
        reason=(
            f"'uk_total_oda' pins '{_TOTAL_NET}', which this revision's discovery did not "
            "find. This search found 1 source(s) instead."
        ),
        requirement_id="uk_total_oda",
        candidates=(candidate,),
    )
    save_referral(ctx.state, referral)
    plan = load_plan(ctx.state)
    assert plan is not None
    requirement = plan.requirement("uk_total_oda")
    assert isinstance(requirement, DatasetRequirement)
    record = DiscoveryRecord(
        revision=plan_revision(plan),
        requirement_id="uk_total_oda",
        requirement_key=requirement_revision(requirement),
        tool="search",
        variable_sent="ODA",
        status=outcome.status,
        spec_ids=tuple(source.spec_id for source in outcome.sources),
    )
    save_log(ctx.state, DiscoveryLog().with_record(record, outcome.sources))
    if held:
        save_found_sources(ctx.state, found_blocks(outcome))


def after_hand_back(
    *,
    held: bool = True,
    answer: Mapping[str, Any] | None = None,
    apis: SearchStub | None = None,
) -> tuple[dict[str, Any], _FakeToolContext]:
    """The planner's tools and its context once the first draft was recorded
    and handed back, its two proposals answered as the recording has them:
    the first refused for an unread requirement, the second recorded with its
    total aligned to net disbursements by route 5's edit. `held` says
    the offered series' block is on record, and `answer` is what
    translation's search answered, the recorded one by default (`_handed_back`).
    `apis` serves dfo-apis to the re-pins, the recording by default
    (`recorded_apis`)."""
    tools = planner_tools(surface=_NoDataMcp())
    ctx = _FakeToolContext()
    _turn_so_far(ctx)
    ctx.apis = recorded_apis()  # type: ignore[attr-defined] -- the dfo-apis `_propose` serves
    for call in RECORDED["calls"][:2]:
        proposed = _propose(tools, ctx, call["arguments"])
        assert (proposed["outcome"], proposed.get("code")) == (
            call["prod"]["outcome"],
            call["prod"]["code"],
        ), proposed
        if proposed["outcome"] == "ok":
            proposed = {**proposed, "translation": {"kind": "pinned_source_not_found"}}
        ctx.records = [*ctx.records, response_event("propose_plan", proposed)]
    _handed_back(ctx, held=held, answer=answer or _translated())
    ctx.apis = apis or recorded_apis()  # type: ignore[attr-defined]
    return tools, ctx


def _propose(
    tools: dict[str, Any], ctx: _FakeToolContext, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """The answer of one `propose_plan` call stating `arguments`, with the dfo-apis
    `ctx` names (`after_hand_back`) serving it, where it names one."""

    async def call() -> dict[str, Any]:
        apis = getattr(ctx, "apis", None)
        if apis is None:
            return await call_planner_tool(tools["propose_plan"], **arguments, tool_context=ctx)
        async with serving_apis(apis):
            return await call_planner_tool(tools["propose_plan"], **arguments, tool_context=ctx)

    return asyncio.run(call())


# Admission's read of `FOUND`'s scope, as the share aligning `uk_total_oda` asks it.
_READ = ScopeRead(spec_id=FOUND, requirement_id="uk_total_oda", step_id="share_africa")


def _read_scope(
    apis: SearchStub, state: SessionState, *, into: SessionState | None = None
) -> dict[str, object] | None:
    """`_READ` made with `apis` serving dfo-apis and the blocks on record in `state`
    (`harness.agents.planner.reads.source_reads.read_scope`), applied to `into`,
    `state` by default: what it answers."""
    held = held_sources(state)

    async def run() -> Any:
        async with serving_apis(apis):
            return await planner_source_reads.read_scope(
                _NoDataMcp(), _READ, held=held, state=state
            )

    return asyncio.run(run())(state if into is None else into)


_PRICES_SLOT = f"user_prices_{PART}"
_UNIT = {"currency": "USD", "prices": "constant", "base_year": 2024}
_PRICES = {
    "slot": _PRICES_SLOT,
    "chosen": "constant prices",
    "part": PART,
    "requirement_id": "uk_total_oda",
    "unit": _UNIT,
}


@pytest.mark.parametrize(
    ("at", "outcome", "code"),
    [
        ("11:22:56.327", "ok", None),
        ("11:23:03.161", "ok", None),
        ("11:23:07.318", "ok", None),
        ("11:23:11.466", "refused", "user_decision_dropped"),
        ("11:23:15.603", "invalid_input", "invalid_plan"),
        ("11:23:18.828", "ok", None),
    ],
)
def test_a_re_pin_to_the_series_discovery_found_keeps_the_users_prices_and_the_net_basis(
    at: str, outcome: str, code: str | None
) -> None:
    """Each re-pin of `uk_total_oda` to `FOUND`, made on the handed-back
    draft. With discovery's block of `FOUND` held, `FOUND` reads as the part's series
    in constant 2024 US dollars, and as a series counted on the OECD headline
    basis that admission puts on the net basis of the share's numerator. A
    re-pin stating that unit is recorded with the user's decision cited,
    whether it restates the decision or not, and with `uk_total_oda` pinned
    to route 5's edit counting `FOUND` on net disbursements under its
    measure-basis decision, as the first draft was. One stating no unit, or no
    base year, is refused naming the unit to state."""
    tools, ctx = after_hand_back()
    (call,) = [call for call in RECORDED["calls"] if call["at"] == at]

    answer = _propose(tools, ctx, call["arguments"])

    assert (answer["outcome"], answer.get("code")) == (outcome, code), answer
    if outcome != "ok":
        assert answer["detail"] == _PRICES
        return
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.version == 2
    aligned = ALIGNMENTS_SLOT.read(ctx.state)["uk_total_oda"]
    assert (aligned.origin, aligned.option_ids) == (FOUND, ("measure_basis:net",))
    assert _FOUND_NET in ctx.apis.edited()  # type: ignore[attr-defined]
    requirement = plan.requirement("uk_total_oda")
    assert isinstance(requirement, DatasetRequirement)
    assert requirement.source_spec_id == aligned.spec_id
    chosen = {d.slot: d for d in plan.decisions}
    basis = chosen["scope_measure_basis_of_uk_total_oda"]
    assert basis.chosen == "net disbursements, constant 2024 USD"
    assert {basis.slot, _PRICES_SLOT} <= set(requirement.decision_ids)
    prices = chosen[_PRICES_SLOT]
    assert (prices.chosen, prices.resolved_by) == ("constant prices", ResolvedBy.USER)
    assert prices.fixes == DecisionFixes(prices="constant")


@pytest.mark.parametrize(
    ("at", "outcome", "code"),
    [
        ("11:22:56.327", "refused", "user_decision_dropped"),
        ("11:23:03.161", "ok", None),
        ("11:23:07.318", "ok", None),
        ("11:23:11.466", "refused", "user_decision_contradicted"),
        ("11:23:15.603", "invalid_input", "invalid_plan"),
        ("11:23:18.828", "ok", None),
    ],
)
def test_a_restated_prices_decision_leaves_the_users_decision_standing(
    at: str, outcome: str, code: str | None
) -> None:
    """With no block of `FOUND` on record, no requirement reads the part
    after the re-pin, so code writes no prices decision. A re-pin that cites
    the user's decision and states a unit in constant prices still lands,
    whatever decision it drafts under the user's slot, since code alone
    writes that slot: the decision the plan carries stands as the user made
    it. A re-pin that leaves it uncited, or states no unit, is refused."""
    tools, ctx = after_hand_back(held=False)
    first = load_plan(ctx.state)
    assert first is not None
    (call,) = [call for call in RECORDED["calls"] if call["at"] == at]

    answer = _propose(tools, ctx, call["arguments"])

    assert (answer["outcome"], answer.get("code")) == (outcome, code), answer
    if outcome != "ok":
        return
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.version == 2
    (decided,) = [d for d in first.decisions if d.slot == _PRICES_SLOT]
    assert [d for d in plan.decisions if d.slot == _PRICES_SLOT] == [decided]
    assert _PRICES_SLOT in plan.requirement("uk_total_oda").decision_ids


def test_each_recorded_call_stating_the_misnamed_decision_is_refused_as_sent() -> None:
    """The recorded decision fixes `denominator_scope` with options naming no
    value of it, so the call is an invalid plan naming the values."""
    tools = planner_tools(surface=_NoDataMcp())
    stating = [
        call
        for call in AS_SENT["calls"]
        if any(d["slot"] == _MISNAMED for d in call["arguments"].get("decisions", ()))
    ]
    assert len(stating) == 7
    for call in stating:
        ctx = _FakeToolContext()
        _turn_so_far(ctx)
        ctx.apis = recorded_apis()  # type: ignore[attr-defined]

        answer = _propose(tools, ctx, call["arguments"])

        assert (answer["outcome"], answer.get("code")) == ("invalid_input", "invalid_plan")
        assert "values ['per_axis', 'pooled']" in answer["message"], answer


def test_a_candidate_found_is_held_as_unread() -> None:
    """Route 4 offers a candidate by its dataset and sentence, stating no scope
    choices, so discovery holds a candidate's block marked unread, and a definite
    answer's block unmarked."""
    candidates = found_blocks(outcome_from_answer(as_candidates()))
    definite = found_blocks(outcome_from_answer(_translated()))

    assert [block.get(SCOPE_UNREAD_BLOCK_KEY) for block in candidates.values()] == [True, True]
    assert SCOPE_UNREAD_BLOCK_KEY not in definite[FOUND]


def test_a_candidate_leaves_a_definite_block_of_its_series_standing() -> None:
    """A later search answering `FOUND` as a candidate keeps the scope choices
    an earlier definite answer stated for it, under the later answer's own
    record, and holds the candidate it found nothing for marked unread."""
    state = _FakeToolContext().state
    save_found_sources(state, found_blocks(outcome_from_answer(_translated())))
    later = found_blocks(outcome_from_answer(as_candidates()))
    later[FOUND] = {**later[FOUND], "_bound_refs": []}

    save_found_sources(state, later)

    held = FOUND_SOURCES_SLOT.read(state)
    assert held[FOUND] == {**_definite_found(), "_bound_refs": []}
    assert held[_TOTAL][SCOPE_UNREAD_BLOCK_KEY] is True


def test_recording_a_re_pin_drops_the_blocks_it_can_no_longer_pin() -> None:
    """The recorded re-pin pins `FOUND`'s compile, so `FOUND`'s block stays on
    record and a block offered earlier that no requirement pins is dropped."""
    tools, ctx = after_hand_back()
    save_found_sources(
        ctx.state, {_TOTAL: found_blocks(outcome_from_answer(as_candidates()))[_TOTAL]}
    )
    (call,) = [call for call in RECORDED["calls"] if call["at"] == "11:22:56.327"]

    answer = _propose(tools, ctx, call["arguments"])

    assert answer["outcome"] == "ok", answer
    assert list(FOUND_SOURCES_SLOT.read(ctx.state)) == [FOUND]


def test_reading_a_candidates_scope_describes_its_dataset_once() -> None:
    """A candidate's scope choices are read by describing its dataset on route 4,
    `{"base": id}`, which answers the part with its scope alternatives: `FOUND` is
    counted on the OECD headline basis, with route 5's ready edit counting it on net
    disbursements, the share's numerator's basis."""
    apis = recorded_apis()
    state = _FakeToolContext().state
    save_found_sources(state, found_blocks(outcome_from_answer(as_candidates())))

    assert _read_scope(apis, state) is None

    assert apis.posted == [(ANSWER_PATH, {"base": FOUND})]
    block = FOUND_SOURCES_SLOT.read(state)[FOUND]
    assert SCOPE_UNREAD_BLOCK_KEY not in block
    basis = [
        a
        for a in (answered_part(block) or {})["alternatives"]
        if a["relation"] == "scope" and a["axis"] == "measure_basis"
    ]
    assert [a["id"] for a in basis if a["active"]] == ["measure_basis:oecd_headline"]
    assert _FOUND_NET in [a.get("edit") for a in basis]


def test_a_re_pin_to_a_candidate_lands_on_net_once_its_scope_is_read() -> None:
    """Search offered `FOUND` as a candidate, whose block states no scope
    choices. Admission has its scope read before it aligns the share, by one
    describe of `FOUND`, then posts route 5's edit counting it on net
    disbursements, as the share's numerator is counted, and the plan pins that
    dataset under the measure-basis decision, with the user's prices cited."""
    apis = recorded_apis()
    tools, ctx = after_hand_back(answer=as_candidates(), apis=apis)
    (call,) = [call for call in RECORDED["calls"] if call["at"] == "11:22:56.327"]

    answer = _propose(tools, ctx, call["arguments"])

    assert answer["outcome"] == "ok", answer
    assert apis.described().count(FOUND) == 1
    assert apis.edited() == [_FOUND_NET]
    plan = load_plan(ctx.state)
    assert plan is not None
    aligned = ALIGNMENTS_SLOT.read(ctx.state)["uk_total_oda"]
    assert (aligned.origin, aligned.option_ids) == (FOUND, ("measure_basis:net",))
    requirement = plan.requirement("uk_total_oda")
    assert requirement.source_spec_id == aligned.spec_id
    assert {"scope_measure_basis_of_uk_total_oda", _PRICES_SLOT} <= set(requirement.decision_ids)


@pytest.mark.parametrize(
    ("answer", "outcome", "code"),
    [
        ("refused", "unsupported", "operation_unsupported"),
        ("candidates", "unsupported", "operation_unsupported"),
        ("unavailable", "refused", "surface_unavailable"),
    ],
)
def test_a_re_pin_to_a_candidate_whose_basis_cannot_be_read_is_refused(
    answer: Literal["refused", "unavailable", "candidates"], outcome: str, code: str
) -> None:
    """Search offered `FOUND` as a candidate, whose block states no scope
    choices, and dfo-apis will not describe it as one stored dataset, or cannot
    serve now. Admitted as it stands, the share would divide net DAC2a
    disbursements by `FOUND`'s OECD headline total. The re-pin is refused for
    good when dfo-apis answered, and as retryable when it could not serve, and no
    plan is recorded in its place."""
    apis = recorded_apis(answer=answer)
    tools, ctx = after_hand_back(answer=as_candidates(), apis=apis)
    (call,) = [call for call in RECORDED["calls"] if call["at"] == "11:22:56.327"]

    answer_ = _propose(tools, ctx, call["arguments"])

    assert (answer_["outcome"], answer_["code"]) == (outcome, code), answer_
    read = answer_["detail"]["basis" if code == "operation_unsupported" else "read"]
    assert read["requirement_id"] == "uk_total_oda"
    assert UNSUPPORTED_SLOT.read(ctx.state) == frozenset()
    assert apis.described().count(FOUND) == 1
    assert apis.edited() == []
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.version == 1


def test_a_read_that_leaves_a_candidate_unread_is_made_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read whose answer still leaves the candidate unread is not made again in
    the call: dfo-apis answered it, so the re-pin is refused for good, naming
    the input it cannot count as the share's other input is."""

    reads: list[str] = []

    async def unread(surface: Any, read: ScopeRead, *, held: Any, state: Any) -> Any:
        del surface, held, state
        reads.append(read.spec_id)
        assert len(reads) == 1, reads
        return lambda _: None

    monkeypatch.setattr(planner_source_reads, "read_scope", unread)
    tools, ctx = after_hand_back(answer=as_candidates())
    (call,) = [call for call in RECORDED["calls"] if call["at"] == "11:22:56.327"]

    answer = _propose(tools, ctx, call["arguments"])

    assert (answer["outcome"], answer["code"]) == ("unsupported", "operation_unsupported"), answer
    assert answer["detail"]["basis"]["spec_id"] == FOUND
    assert answer["action"]["needs"] == ["evidence_requirements"]
    assert UNSUPPORTED_SLOT.read(ctx.state) == frozenset()
    assert reads == [FOUND]


def test_a_share_whose_every_input_is_an_unread_candidate_has_each_read_first() -> None:
    """Both of the share's inputs are pinned to candidates Search offered with
    no scope choices: `FOUND`, the re-pin of `uk_total_oda`, and the net
    DAC2a series of `uk_oda_africa`, which a referral offered in place of the
    one the planner was shown. Neither carries a choice until it is read, and
    admitted unread the share would divide net disbursements by `FOUND`'s
    OECD headline total. Each is read before the share aligns, and
    `uk_total_oda` lands on route 5's edit counting `FOUND` on net disbursements."""
    apis = recorded_apis()
    tools, ctx = after_hand_back(answer=as_candidates(), apis=apis)
    PIN_SOURCES_SLOT.write(
        ctx.state, {k: v for k, v in PIN_SOURCES_SLOT.read(ctx.state).items() if k != _AFRICA}
    )
    save_found_sources(ctx.state, found_blocks(outcome_from_answer(_candidates(_AFRICA))))
    (call,) = [call for call in RECORDED["calls"] if call["at"] == "11:22:56.327"]

    answer = _propose(tools, ctx, call["arguments"])

    assert answer["outcome"] == "ok", answer
    assert apis.described().count(FOUND) == apis.described().count(_AFRICA) == 1
    assert apis.described().index(_AFRICA) < apis.described().index(_FOUND_NET_DATASET)
    aligned = ALIGNMENTS_SLOT.read(ctx.state)["uk_total_oda"]
    assert (aligned.origin, aligned.option_ids) == (FOUND, ("measure_basis:net",))
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.requirement("uk_total_oda").source_spec_id == aligned.spec_id


def _re_pin(**extra: Any) -> dict[str, Any]:
    """The re-pin of `uk_total_oda` to `FOUND` made at 11:22:56, with `extra`
    requirements appended."""
    (call,) = [call for call in RECORDED["calls"] if call["at"] == "11:22:56.327"]
    arguments = copy.deepcopy(call["arguments"])
    arguments["evidence_requirements"].extend(extra.values())
    return arguments


@pytest.mark.parametrize(
    ("refused", "retryable"),
    [(None, False), ("dataset_unknown", False), (None, True)],
    ids=["route-6-served", "route-6-refused", "route-6-unavailable"],
)
def test_a_comparison_whose_other_input_carries_no_choice_reads_no_candidate(
    refused: str | None, retryable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The share becomes `FOUND`, a candidate stating no scope choices, minus
    the UK's in-donor refugee costs, here a part offering no choice on a rule axis.
    Alignment needs two inputs carrying a choice, so nothing moves. Whether `FOUND`
    measures what the part the user priced measures is unknown until its definition
    is read, so it is described once, and the plan is recorded pinning `FOUND` with no
    edit posted. Where route 6 refuses the definition of it, `FOUND` stays unread: the
    re-pin is refused naming it, and the user's prices do not read as dropped. Where
    route 6 is unavailable just now, the re-pin is refused as one to propose again."""
    if refused is not None or retryable:

        async def unserved(dataset_id: str) -> dict[str, Any]:
            raise DefinitionNotReadError(dataset_id, code=refused, retryable=retryable)

        monkeypatch.setattr(dataset_edit, "stored_definition", unserved)
    apis = recorded_apis()
    tools, ctx = after_hand_back(answer=as_candidates(), apis=apis)
    shown = PIN_SOURCES_SLOT.read(ctx.state)
    part = copy.deepcopy(dict(shown[_IDRC].answer or {}))
    part["alternatives"] = _without_rule_axes(part["alternatives"])
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            **shown,
            _IDRC: shown[_IDRC].model_copy(update={"answer": part, "block": spec_block_view(part)}),
        },
    )
    comparison = {
        "kind": "comparison",
        "id": "share_africa",
        "decision_ids": ["share_denominator"],
        "minuend": {"input_id": "uk_total_oda", "entity": "United Kingdom"},
        "subtrahend": {"input_id": "uk_idrc", "entity": "United Kingdom"},
    }

    answer = _propose(tools, ctx, _re_pin(comparison=comparison))

    assert apis.described() == [FOUND]
    assert apis.edited() == []
    if retryable:
        assert (answer["outcome"], answer["code"]) == ("refused", "surface_unavailable")
        assert answer["detail"]["read"]["spec_id"] == FOUND
        return
    if refused is not None:
        assert (answer["outcome"], answer["code"]) == ("unsupported", "operation_unsupported")
        assert answer["detail"]["basis"]["spec_id"] == FOUND
        return
    assert answer["outcome"] == "ok", answer
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.requirement("uk_total_oda").source_spec_id == FOUND


def test_two_inputs_pinning_one_candidate_have_it_read_once() -> None:
    """`FOUND` is pinned by the share's denominator and by a second total over
    later years, compared with the UK's in-donor refugee costs. Both inputs
    want `FOUND`'s scope read, and dfo-apis describes its dataset once."""
    apis = recorded_apis()
    tools, ctx = after_hand_back(answer=as_candidates(), apis=apis)
    (total,) = _re_pin()["evidence_requirements"]
    recent = {**total, "id": "uk_recent_oda", "period": {"start": 2009, "end": 2024}}
    gap = {
        "kind": "comparison",
        "id": "uk_gap",
        "decision_ids": [],
        "minuend": {"input_id": "uk_recent_oda", "entity": "United Kingdom"},
        "subtrahend": {"input_id": "uk_idrc", "entity": "United Kingdom"},
    }

    _propose(tools, ctx, _re_pin(recent=recent, gap=gap))

    assert apis.described().count(FOUND) == 1


def test_a_candidate_with_no_dfo_apis_to_read_it_asks_for_another_pin() -> None:
    """With no dfo-apis client to describe it, `FOUND`'s scope cannot be read,
    so proposing the same plan again would be refused again. The refusal
    asks for the share's input pinned otherwise."""
    _, ctx = after_hand_back(answer=as_candidates())
    propose = planner_tools(apis=False)["propose_plan"]

    answer = call_planner_tool(propose, **_re_pin(), tool_context=ctx)

    assert (answer["outcome"], answer["code"]) == ("refused", "scope_unread"), answer
    assert answer["action"]["needs"] == ["evidence_requirements"]
    assert [item["spec_id"] for item in answer["detail"]["read"]] == [FOUND]


@pytest.mark.parametrize("restated", [True, False], ids=["restated", "cited"])
def test_a_citation_of_the_users_prices_on_a_requirement_not_reading_the_part_is_dropped(
    restated: bool,
) -> None:
    """A first draft whose only requirement, the UK's in-donor refugee costs,
    cites the decision of the prices the user chose for the ODA part, which
    it does not read, so code writes no such decision. The citation names
    nothing, and code owns it as it owns the decision, so the draft is
    recorded without it, whether the draft restates the decision or not."""
    tools = planner_tools(surface=_NoDataMcp())
    ctx = _FakeToolContext()
    _turn_so_far(ctx)
    ctx.apis = recorded_apis()  # type: ignore[attr-defined]
    ctx.state[ASKS_STATE_KEY] = [RECORDED["asks"][1]]
    (_, *later) = RECORDED["calls"]
    arguments = copy.deepcopy(later[0]["arguments"])
    (idrc,) = [r for r in arguments["evidence_requirements"] if r["id"] == "uk_idrc"]
    idrc["decision_ids"] = [_PRICES_SLOT]
    (restatement,) = [d for d in later[-1]["arguments"]["decisions"] if d["slot"] == _PRICES_SLOT]
    arguments |= {
        "evidence_requirements": [idrc],
        "answered": [{"ask": 0, "outputs": ["uk_idrc"]}],
        "decisions": [restatement] if restated else [],
    }

    answer = _propose(tools, ctx, arguments)

    assert answer["outcome"] == "ok", answer
    plan = load_plan(ctx.state)
    assert plan is not None
    assert _PRICES_SLOT not in plan.requirement("uk_idrc").decision_ids
    assert _PRICES_SLOT not in {decision.slot for decision in plan.decisions}


# The entity row translation's search for `uk_total_oda` asked with: the United
# Kingdom as donor.
_UK_DONOR = {"text": "UK", "role": "provider", "dcid": "country/GBR"}


def _stored_search(state: SessionState, answer: Mapping[str, Any]) -> None:
    """Store `answer`, a route 4 answer, as the orchestrator's search stores it,
    each of its parts asked with the United Kingdom as donor (`_UK_DONOR`)."""
    requests = [{"entities": [_UK_DONOR]} for _ in answer.get("parts") or ()]
    store_search(state, answer_digest(answer, skill_descriptions={}, request_parts=requests))


def _shown_as_candidate(ctx: _FakeToolContext) -> None:
    """Show the planner `FOUND` with the block the orchestrator stores for it
    when its search answers it as a candidate (`store_search`)."""
    store = _FakeToolContext().state
    _stored_search(store, as_candidates())
    block = ORCHESTRATOR_SPECS_SLOT.read(store)[FOUND]
    PIN_SOURCES_SLOT.write(
        ctx.state, {**PIN_SOURCES_SLOT.read(ctx.state), FOUND: PinSource(block=dict(block))}
    )


@pytest.mark.parametrize(
    "found",
    [
        "definite",
        "candidate",
        None,
    ],
)
def test_a_candidate_the_planner_was_shown_leaves_the_share_aligned(
    found: Literal["definite", "candidate"] | None,
) -> None:
    """The planner was shown `FOUND` as a candidate, whose block states no
    scope choices, and translation's discovery holds a block of it too:
    `definite`, the recorded answer stating `FOUND`'s choices, `candidate`,
    one marked unread, or none. The block that says how `FOUND` is counted
    is the one read, or `FOUND` is read first, so `uk_total_oda` lands on
    route 5's edit counting `FOUND` on net disbursements, as the share's
    numerator is counted."""
    tools, ctx = after_hand_back(
        held=found is not None,
        answer=_translated() if found == "definite" else as_candidates(),
    )
    _shown_as_candidate(ctx)
    (call,) = [call for call in RECORDED["calls"] if call["at"] == "11:22:56.327"]

    answer = _propose(tools, ctx, call["arguments"])

    assert answer["outcome"] == "ok", answer
    aligned = ALIGNMENTS_SLOT.read(ctx.state)["uk_total_oda"]
    assert (aligned.origin, aligned.option_ids) == (FOUND, ("measure_basis:net",))
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.requirement("uk_total_oda").source_spec_id == aligned.spec_id


def test_a_candidate_read_as_stating_no_choices_is_admitted_on_that_answer() -> None:
    """The planner was shown `FOUND` as a candidate, and route 4's describe of it
    offers no choice on a rule axis. That answer is the block on record from then on, so
    `FOUND` is read once and the re-pin lands on `FOUND` as dfo-apis counts it,
    with nothing to align it on."""
    part = _part(FOUND)
    part["alternatives"] = _without_rule_axes(part["alternatives"])
    apis = recorded_apis(described={FOUND: part})
    tools, ctx = after_hand_back(held=False, answer=as_candidates(), apis=apis)
    _shown_as_candidate(ctx)
    (call,) = [call for call in RECORDED["calls"] if call["at"] == "11:22:56.327"]

    answer = _propose(tools, ctx, call["arguments"])

    assert answer["outcome"] == "ok", answer
    assert apis.described().count(FOUND) == 1
    assert apis.edited() == []
    assert "uk_total_oda" not in ALIGNMENTS_SLOT.read(ctx.state)
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.requirement("uk_total_oda").source_spec_id == FOUND


def _definite_found(**extra: Any) -> dict[str, Any]:
    """Discovery's block of `FOUND` from translation's recorded `definite`
    answer, which states `FOUND`'s scope choices, with `extra` keys."""
    return {**found_blocks(outcome_from_answer(_translated()))[FOUND], **extra}


def _candidate_found() -> dict[str, Any]:
    """Discovery's block of `FOUND` offered as a candidate, with no mark of it unread."""
    block = found_blocks(outcome_from_answer(as_candidates()))[FOUND]
    return {key: value for key, value in block.items() if key != SCOPE_UNREAD_BLOCK_KEY}


@pytest.mark.parametrize(("rival", "marks"), [("found", ["measure_basis"]), ("compiled", None)])
def test_a_shown_candidate_reads_the_scope_of_a_block_that_says_more_and_keeps_its_showing(
    rival: Literal["found", "compiled"], marks: list[str] | None
) -> None:
    """The planner was shown `FOUND` as a candidate, whose block states no
    scope choices, and a found or compiled block of `FOUND` states them. The
    shown entry reads those choices, and keeps what its own search recorded:
    its warnings and the entity rows it bound. A found block's planner marks
    move with its choices; a compile's name the axes alignment moved for
    another pin, and stay off the shown entry."""
    shown = scope_unread({**_candidate_found(), "_bound_refs": []})
    better = _definite_found(**{PLANNER_AXES_BLOCK_KEY: ["measure_basis"]})
    state = _FakeToolContext().state
    PIN_SOURCES_SLOT.write(
        state, {FOUND: PinSource(block=shown, warnings=("default_not_declared",))}
    )
    if rival == "found":
        save_found_sources(state, {FOUND: better})
    else:
        compile_ = AlignedPin(
            origin=_TOTAL,
            option_ids=("measure_basis:net",),
            spec_id=FOUND,
            digest={"spec_block": better},
        )
        state[ALIGNED_PINS_STATE_KEY] = [compile_.model_dump(mode="json")]

    held = held_sources(state)[FOUND]

    assert held.block is not None
    assert held.block["resolved"] == better["resolved"]
    assert answered_part(held.block) == answered_part(better)
    assert SCOPE_UNREAD_BLOCK_KEY not in held.block
    assert (held.warnings, held.block["_bound_refs"]) == (("default_not_declared",), [])
    assert held.block.get(PLANNER_AXES_BLOCK_KEY) == marks


def test_a_plan_sentence_reads_the_block_admission_reads() -> None:
    """This turn's search stored `FOUND` as a candidate, marked unread, and
    the planner was shown it; discovery holds a definite block of `FOUND`.
    The block a sentence about the plan names `FOUND`'s pin from is the one
    admission reads, stating `FOUND`'s scope choices."""
    ctx = _FakeToolContext()
    _stored_search(ctx.state, as_candidates())
    block = ORCHESTRATOR_SPECS_SLOT.read(ctx.state)[FOUND]
    PIN_SOURCES_SLOT.write(ctx.state, {FOUND: PinSource(block=dict(block))})
    save_found_sources(ctx.state, {FOUND: _definite_found()})

    blocks = answers._spec_blocks(ctx.state)

    assert answered_part(blocks[FOUND]) == answered_part(_definite_found())
    assert SCOPE_UNREAD_BLOCK_KEY not in blocks[FOUND]


def test_a_plan_sentence_reads_this_turns_definite_block_over_a_found_unread_one() -> None:
    """This turn's search answered `FOUND` definite, and the planner was not shown it
    (no pin source). Discovery holds a block of `FOUND` marked unread, which says
    less about its scope choices. The block a sentence about the plan names
    `FOUND`'s pin from is the definite one: `standing_block` ranks the two."""
    ctx = _FakeToolContext()
    _stored_search(ctx.state, _translated())
    definite = ORCHESTRATOR_SPECS_SLOT.read(ctx.state)[FOUND]
    save_found_sources(ctx.state, {FOUND: {**definite, SCOPE_UNREAD_BLOCK_KEY: True}})

    blocks = answers._spec_blocks(ctx.state)

    assert blocks[FOUND] == definite


def test_a_later_search_offering_a_settled_series_as_a_candidate_leaves_it_as_settled() -> None:
    """One search answered `FOUND` definite, stating its scope choices and
    binding the United Kingdom as donor, and a later one offered it as a
    candidate, with no choices, no rows bound and a warning. A pin of
    `FOUND` is one of the search that settled on it, so `FOUND` keeps that
    search's block and warnings together."""
    state = _FakeToolContext().state
    _stored_search(state, _translated())
    settled = dict(ORCHESTRATOR_SPECS_SLOT.read(state)[FOUND])
    candidates = as_candidates()
    warning = {"code": "default_not_declared", "severity": "warn", "detail": "fell back"}
    candidates["parts"][0]["warnings"] = [warning]
    _stored_search(state, candidates)

    assert ORCHESTRATOR_SPECS_SLOT.read(state)[FOUND] == settled
    assert [row["identity"] for row in settled["_bound_refs"]] == ["country/GBR"]
    assert state[ORCHESTRATOR_SPEC_WARNINGS_KEY][FOUND] == []


def test_a_scope_read_marks_no_axis_as_the_planners() -> None:
    """A scope read describes the source's own dataset, which no words of the
    planner's chose. A choice route 4's describe states as asked is not read as
    the planner's, and the block on record keeps its own record."""
    part = _part(FOUND)
    for alternative in part["alternatives"]:
        if alternative.get("active"):
            alternative["settled_by"] = "asked"
    apis = recorded_apis(described={FOUND: part})
    state = _FakeToolContext().state
    save_found_sources(state, {FOUND: {**_candidate_found(), "_bound_refs": []}})

    assert _read_scope(apis, state) is None

    read = FOUND_SOURCES_SLOT.read(state)[FOUND]
    assert answered_part(read) == part
    assert PLANNER_AXES_BLOCK_KEY not in read
    assert read["_bound_refs"] == []


def test_a_scope_read_reads_the_block_on_record_before_it_waits() -> None:
    """While dfo-apis answers the read of `FOUND`'s scope, another read writes a
    block of `FOUND` with a record of its own. The read keeps the record of
    the block on record when it started, so reads made at once write what
    reading them one after another would."""
    state = _FakeToolContext().state
    candidate = scope_unread(_candidate_found())
    save_found_sources(state, {FOUND: {**candidate, "_bound_refs": []}})

    class Writing(SearchStub):
        async def __call__(self, request: httpx2.Request) -> httpx2.Response:
            save_found_sources(state, {FOUND: {**candidate, "_bound_refs": ["late"]}})
            return await super().__call__(request)

    apis = recorded_apis()
    writing = Writing(apis.datasets.values())
    fresh = _FakeToolContext().state

    assert _read_scope(writing, state, into=fresh) is None

    assert FOUND_SOURCES_SLOT.read(fresh)[FOUND]["_bound_refs"] == []
