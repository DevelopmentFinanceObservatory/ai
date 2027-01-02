"""The draft program lowers to the plans the planner entry eval's tasks state.

For every reference and alternative payload in `evals/src/evals/planner_entry/cases`, the
payload goes through the eval's own entry (`validate.accepted_run`): admission,
production's translation over the task's recording, and the compiler. Its
projection, `lower(project(payload))`, goes through the same entry and has to
compile to the same workflow, step ids aside, since a step the server inserts (a
place-level filter, a share's whole) takes a name of its own. Two more fields are
set aside: a source's `searched_as`, which repeats the measure words a pinned read
takes from its reading, and the unit warnings, which follow whether a read states
a unit. An aggregate's `group_by` compares as a set. No model, no network; each task
takes well under a second.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast, get_args

import pytest
import rfc8785
from evals.planner_entry import entry, recordings, validate
from harness.agents.host.switch_outcome import program_of, user_picks
from harness.agents.planner import run as minimal_agent
from harness.agents.planner.call import CallSession
from harness.agents.planner.call import Step as SessionStep
from harness.agents.planner.carried import lower_settling
from harness.agents.planner.draft import model as draft_module
from harness.agents.planner.draft.lower import (
    Lowered,
    _named_parties,
    lower,
    lowered,
    lowered_for,
)
from harness.agents.planner.draft.lower_ops import Lowering, Site, requirement_inputs
from harness.agents.planner.draft.model import (
    DEFAULT_TOP_N,
    Ask,
    Declined,
    Draft,
    DraftError,
    InexpressibleError,
    Op,
    Party,
    ProviderChoice,
    ProviderOption,
    Reading,
    Readings,
    Step,
    Without,
    _SessionCall,
    left_out_nodes,
    note_step,
    session_steps,
    wire_form,
)
from harness.agents.planner.draft.program import edited, load_program, store_program
from harness.agents.planner.draft.project import project
from harness.agents.planner.prompt.refusals import SAY_CHARS, admission_problems
from harness.agents.planner.run import proposal_arguments
from harness.agents.planner.submit import pins
from harness.agents.planner.submit.chain import Proposal, _ask_role_dropped, refused_in_force
from harness.agents.planner.submit.pins import (
    COMBINE_OPTION,
    _left_out_dcid_unpicked,
    left_out_unasked,
)
from harness.cards.plan_card.populations import left_out_clauses
from harness.cards.plan_card.steps import (
    _TITLE_SIDES,
    left_out_clause,
    sentence,
    step_rows,
    without_words,
)
from harness.cards.plan_card.titles import card_summary
from harness.cards.records.chips import named_spec_ids
from harness.cards.records.search import SETTLED_STATUSES, newest_per_spec_id
from harness.cards.records.text import SearchReading
from harness.pipeline.contracts import resolver_digest
from harness.pipeline.evidence.entities import open_axes_for
from harness.pipeline.stated_scope import StatedOption
from harness.pipeline.translation.referral import ENTITY_CHOICE_REPAIR, Referral, ReferralKind
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import DecisionDraft, settle_decisions
from harness.plan.model.plan import Plan, roles_not_kept, unstated_result_scopes
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    ShareOfRequirement,
)
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    ASK_BREAKDOWNS_STATE_KEY,
    ASKS_STATE_KEY,
    PLAN_STATE_KEY,
    PinSource,
    current_earlier_blocks,
    warning_codes,
)
from harness.plan.terms.parties import BreakdownWord
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    EntityCandidate,
    EntityKey,
    GroupBy,
    LeftOut,
    MemberIn,
    Period,
    Reduction,
    entity_pick,
)
from harness.plan.terms.workflow import LeftOutNode, Workflow
from harness.tools.asks import AskedOutput
from harness.turn.conversation.state import ConversationState
from harness.turn.slots.keys import (
    ORCHESTRATOR_BRIEF_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPEC_WARNINGS_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from harness.turn.slots.searches import conversation_readings, store_search
from pydantic import TypeAdapter, ValidationError

from ....support.agents.planner_entry import _LEGACY_VIEWS, LEGACY_PLANS, TASKS

# The payloads that do not round-trip, each pinned with its cause: every other
# payload projects to a draft that lowers to the workflow it compiles to itself.
# A payload newly failing fails `test_each_payload_lowers_to_its_own_workflow`; one
# newly round-tripping passes it with a `RoundTripWarning` naming the pin to drop.
#
# The payloads the draft cannot state, and why.
INEXPRESSIBLE = {
    "aggregate-health-population-oda-germany-by-sector/reference": "series: .* stat_vars",
    "aggregate-health-population-oda-kenya-by-sector/reference": "series: .* stat_vars",
    "rank-dac-humanitarian-2019-and-2023/reference": "series: .* stat_vars",
    "share-togo-education-health-of-total-aid/reference": "series: .* stat_vars",
    "rank-france-bilateral-oda-recipients-2024/reference": "provider scope",
    "share-each-donor-of-uganda-oda/reference": "side_read_whole: oda reads every donor",
    "share-each-donor-of-uganda-oda/alternative 0": "another plan: oda_by_donor ",
    "share-us-bilateral-of-us-oda-kenya-yearly-and-cumulative/reference": (
        "one provider option per figure"
    ),
    # The full draft lowers to another plan (`harness.agents.planner.draft.project._same_plan`).
    # A pinned read's open side becomes the reading's block.
    "rank-dac-humanitarian-2023/reference": "another plan: humanitarian_aid ",
    "rank-top-donors-afghanistan-somalia-haiti-2020/reference": "another plan: aid_afghanistan ",
    "share-saudi-arabia-of-all-donors-oda-2022/reference": "another plan: ",
    "rank-france-oda-by-sector-2024/reference": "another plan: french_oda_by_sector ",
    # A side narrowed to one of several entities becomes a filter before the step.
    "comparison-oda-kenya-uganda/reference": "another plan: ",
    "comparison-us-uk-oda-kenya/reference": "another plan: gap ",
    # A ranking by a side sums each entity's years where the reference leaves a
    # one-year window unreduced.
    "rank-germany-aid-targeting-2024/reference": "another plan: ",
    "rank-us-top-recipients-2023/reference": "another plan: ",
    # The reference holds a decision the draft has no field for: a price basis the
    # user chose.
    "growth-dac-countries-cut-oda-2020-2024/reference": "another plan: decisions ",
    "growth-dac-countries-cut-oda-2024-2025/reference": "another plan: decisions ",
}

# The payloads whose draft is admitted and compiles to another workflow than the
# reference's, by why: none, since a draft lowering to another plan is inexpressible.
OTHER_WORKFLOW: dict[str, str] = {}

# The workflow fields naming a step, which a canonical revision renames by position.
_STEP_ID_KEYS = frozenset({"id", "operation_id", "from_step", "requirement_id", "step_id"})


def workflow_revision(workflow: Workflow) -> str:
    """`workflow`'s content hash with each step named by its position, its sources'
    `searched_as` and its unit warnings left out, and each aggregate's `group_by`
    sorted."""
    dumped = workflow.model_dump(mode="json")
    dumped["warnings"] = [
        warning for warning in dumped["warnings"] if not warning["code"].startswith("unit_")
    ]
    for source in dumped["sources"]:
        source.pop("searched_as", None)
    # An aggregate groups by a set of columns; the order only orders its rows.
    for step in dumped["steps"]:
        if step["tool"]["name"] == "aggregate" and "group_by" in step["args"]:
            step["args"]["group_by"] = sorted(step["args"]["group_by"])
    names = {step["id"]: f"step_{index}" for index, step in enumerate(dumped["steps"])}

    def renamed(value: Any, key: str | None = None) -> Any:
        if isinstance(value, dict):
            return {k: renamed(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [renamed(v, key) for v in value]
        if key in _STEP_ID_KEYS | {"terminal_steps"} and value in names:
            return names[value]
        return value

    return hashlib.sha256(rfc8785.dumps(renamed(dumped))).hexdigest()


def arguments(proposal: Proposal) -> dict[str, Any]:
    """`proposal` as `propose_plan` arguments, fields at their default left out."""
    return {
        field.name: list(value) if isinstance(value, tuple) else value
        for field in dataclasses.fields(proposal)
        if (value := getattr(proposal, field.name)) != field.default
    }


async def admitted(task: Any, payload: Any) -> dict[str, Any]:
    """The entry's state once `propose_plan` admits `payload`, translation not run."""
    run = await validate.accepted_run(task, recordings.load_recording(task.id), payload)
    assert run.plan is not None, run.calls[-1]["response"]
    return run.state


async def compiled(task: Any, payload: Any, translation: Any) -> tuple[str, dict[str, Any]]:
    """The canonical revision of the workflow `payload` compiles to, and the entry's state."""
    translation.misses.clear()
    run = await validate.accepted_run(
        task, recordings.load_recording(task.id), payload, translation
    )
    assert run.error is None, run.error
    assert run.plan is not None, run.calls[-1]["response"]
    assert validate.translation_faults(run, translation) == []
    plan = load_plan(run.state)
    assert plan is not None and plan.workflow is not None
    return workflow_revision(plan.workflow), run.state


async def _lowered_and_compiled(
    task_id: str, spec: str, steps: list[dict[str, Any]], *asks: AskedOutput
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """The requirements by id, and each compiled step's arguments by id, of a draft of
    `steps` for `asks` over task `task_id`'s recording, its read `oda` pinned to the
    reading whose spec_id starts `spec`. Fails where admission or the compiler refuses."""
    _, _, proposal, plan = await _compiled_draft(task_id, spec, steps, *asks)
    assert plan.workflow is not None
    return (
        {r["id"]: r for r in proposal.evidence_requirements},
        {step.id: step.args for step in plan.workflow.steps},
    )


async def _compiled_draft(
    task_id: str,
    spec: str,
    steps: list[dict[str, Any]],
    *asks: AskedOutput,
    resolved: dict[str, dict[str, str] | None] | None = None,
    nodes: Mapping[EntityKey, tuple[str, ...]] | None = None,
) -> tuple[Draft, Readings, Proposal, Plan]:
    """The draft `_lowered_and_compiled` describes, the readings and proposal it lowers
    with, and its compiled plan. `resolved` adds names to the recording's resolve door,
    each with the graph entity it answers or `None`. `nodes` are the graph nodes the user
    picked for a name."""
    entry.quiet_logs()
    [task] = [task for task in TASKS if task.id == task_id]
    recording = recordings.load_recording(task_id)
    asked = task.model_copy(update={"asks": list(asks)})
    readings = Readings.from_state((await validate.served_state(asked, recording)).state)
    readings = dataclasses.replace(readings, nodes=nodes or {})
    [pin] = [spec_id for spec_id in readings.readings if spec_id.startswith(spec)]
    draft = Draft.model_validate({"steps": [{"id": "oda", "op": "read", "spec": pin}, *steps]})
    proposal = lower(draft, readings)
    payload = validate.Payload("draft", arguments(proposal), None, "none", asks=list(asks))
    held = dict(recording.get("translation") or {})
    held["resolved"] = {**(held.get("resolved") or {}), **(resolved or {})}
    translation = entry.TranslationCalls(held, schemas=await validate.tool_schemas())
    _, state = await compiled(task, payload, translation)
    plan = load_plan(state)
    assert plan is not None
    return draft, readings, proposal, plan


class RoundTripWarning(UserWarning):
    """A pinned payload that now round-trips."""


def test_the_pins_name_eighteen_payloads_of_the_corpus() -> None:
    labels = {
        f"{task.id}/{payload.label}" for task in TASKS for payload in validate.task_payloads(task)
    }
    pinned = set(INEXPRESSIBLE) | set(OTHER_WORKFLOW)
    assert not set(INEXPRESSIBLE) & set(OTHER_WORKFLOW)
    assert pinned <= labels
    assert len(pinned) == 18


@pytest.mark.parametrize("task", TASKS, ids=[task.id for task in TASKS])
async def test_each_payload_lowers_to_its_own_workflow(task: Any) -> None:
    entry.quiet_logs()
    held = recordings.load_recording(task.id).get("translation") or {}
    translation = entry.TranslationCalls(held, schemas=await validate.tool_schemas())
    for payload in validate.task_payloads(task):
        label = f"{task.id}/{payload.label}"
        expected, state = await compiled(task, payload, translation)
        # A sum the user was asked about carries their pick into the turn.
        picks = {"combine": COMBINE_OPTION} if payload.refusal else {}
        readings = Readings.from_state(state, picks=picks)
        pinned = (
            "inexpressible"
            if label in INEXPRESSIBLE
            else "other workflow"
            if label in OTHER_WORKFLOW
            else "round trip"
        )
        try:
            draft = project(Proposal(**payload.body), readings)
        except InexpressibleError as exc:
            assert pinned == "inexpressible", f"{label}: newly inexpressible: {exc}"
            assert re.search(INEXPRESSIBLE[label], str(exc)), f"{label}: {exc}"
            continue
        lowered = dataclasses.replace(payload, body=arguments(lower(draft, readings)))
        revision, _ = await compiled(task, lowered, translation)
        found = "round trip" if revision == expected else "other workflow"
        if found == pinned:
            continue
        assert found == "round trip", (
            f"{label}: pinned {pinned}, found {found}: {draft.model_dump(exclude_defaults=True)}"
        )
        warnings.warn(
            RoundTripWarning(f"{label} now round-trips; drop its {pinned} pin"), stacklevel=1
        )


@pytest.mark.parametrize("task", TASKS, ids=[task.id for task in TASKS])
async def test_a_pinned_read_stating_only_its_spec_is_admitted(task: Any) -> None:
    """Each pinned read of each payload's draft, its years dropped too, keeps the
    payload admissible: the reading's spec block supplies every other read field."""
    entry.quiet_logs()
    for payload in validate.task_payloads(task):
        if f"{task.id}/{payload.label}" in INEXPRESSIBLE:
            continue
        picks = {"combine": COMBINE_OPTION} if payload.refusal else {}
        readings = Readings.from_state(await admitted(task, payload), picks=picks)
        draft = project(Proposal(**payload.body), readings)
        for index, step in enumerate(draft.steps):
            if step.op is not Op.READ or step.spec is None:
                continue
            steps = list(draft.steps)
            steps[index] = Step(id=step.id, op=Op.READ, ask=step.ask, spec=step.spec)
            bare = draft.model_copy(update={"steps": tuple(steps)})
            await admitted(
                task, dataclasses.replace(payload, body=arguments(lower(bare, readings)))
            )


def test_lower_is_pure() -> None:
    readings = Readings(question="Kenya's GDP growth, 2015 to 2022")
    draft = Draft(
        steps=(
            Step(
                id="gdp",
                op="read",
                measure="GDP",
                who=({"name": "Kenya"},),
                **{"from": "2015", "to": "2022"},
            ),
            Step(id="growth", op="change_over", of="gdp", ask=(0,)),
        )
    )
    first, second = lower(draft, readings), lower(draft, readings)
    assert first == second
    assert first.evidence_requirements[1]["window_start"] == 2015


def test_lower_reports_every_problem_at_once() -> None:
    draft = Draft(
        steps=(
            Step(id="oda", op="read", measure="ODA"),
            Step(id="top", op="top_n", of="missing", how="biggest"),
            Step(id="avg", op="aggregate", of="oda", n=3),
        )
    )
    with pytest.raises(DraftError) as raised:
        lower(draft, Readings(question="q"))
    assert {(p.step, p.code) for p in raised.value.problems} == {
        ("top", "unknown_step"),
        ("top", "bad_value"),
        ("avg", "field_not_taken"),
    }


@pytest.mark.parametrize("keep", [">1.2.3", "<1e", "year>=2020.5", ">1e999"])
def test_a_threshold_stating_no_number_is_a_bad_value(keep: str) -> None:
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step(id="big", op="filter", of="oda", keep=(keep,), ask=(0,)),
        )
    )
    with pytest.raises(DraftError) as raised:
        lower(draft, _oda_readings())
    assert [(p.step, p.field, p.code) for p in raised.value.problems] == [
        ("big", "keep", "bad_value")
    ]


@pytest.mark.parametrize(
    ("over", "lowered_over"),
    [("none", []), ("donor", ["donor"]), (None, None)],
    ids=["by-measure", "party", "unstated"],
)
def test_a_share_of_states_the_side_its_per_totals_across(
    over: str | None, lowered_over: list[str] | None
) -> None:
    """A share_of's `over` lowers to the share's own `over`, `none` to an empty one, and
    projects back to the same step."""
    readings = _named_oda_readings()
    spec = next(iter(readings.readings))
    draft = Draft.model_validate(
        {
            "steps": [
                {"id": "a", "op": "read", "spec": spec},
                {"id": "b", "op": "read", "spec": spec},
                {"id": "share", "op": "share_of", "of": "a", "per": "b", "how": "ratio"}
                | ({"over": over} if over is not None else {})
                | {"ask": [0]},
            ]
        }
    )

    proposal = lower(draft, readings)
    (share,) = [r for r in proposal.evidence_requirements if r["id"] == "share"]

    assert share.get("over") == lowered_over
    assert next(s for s in project(proposal, readings).steps if s.id == "share").over == over


def test_a_share_of_over_no_side_is_a_bad_value() -> None:
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step(id="share", op="share_of", of="oda", per="oda", how="share", over="years"),
        )
    )
    with pytest.raises(DraftError) as raised:
        lower(draft, _oda_readings())
    assert [(p.step, p.field, p.code) for p in raised.value.problems] == [
        ("share", "over", "bad_value")
    ]


@pytest.mark.parametrize(
    ("marked", "top_n", "window", "reduction"),
    [
        (False, {}, (2022, 2022), None),
        (True, {}, None, "sum"),
        (False, {"per_period": True}, None, None),
        (False, {"from": "2018"}, (2018, 2022), None),
        (False, {"to": "2020"}, (2020, 2020), None),
    ],
    ids=["latest", "across_years", "per_period", "from_alone", "to_alone"],
)
def test_a_ranking_reads_one_rule_of_years(
    marked: bool, top_n: dict[str, Any], window: tuple[int, int] | None, reduction: str | None
) -> None:
    reading = Reading(
        spec_id="spec_00000000000000000000000000000000",
        text="ODA to Kenya",
        window=(2015, 2022),
        across=("donor",),
    )
    readings = Readings(
        question="q",
        asks=(Ask(text="top donors", across_years=marked),),
        readings={"spec_00000000000000000000000000000000": reading},
    )
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step.model_validate(
                {"id": "top", "op": "top_n", "of": "oda", "n": 3, "ask": 0, **top_n}
            ),
        )
    )
    rank = lower(draft, readings).evidence_requirements[1]
    got = None if "window_start" not in rank else (rank["window_start"], rank["window_end"])
    assert (got, rank.get("reduction")) == (window, reduction)


def test_a_pinned_read_takes_its_parties_from_the_reading() -> None:
    reading = Reading(
        spec_id="spec_00000000000000000000000000000000",
        text="ODA to Kenya",
        window=(2015, 2022),
        parties=(Party(name="Kenya", role="recipient"),),
        across=("donor",),
    )
    readings = Readings(question="q", readings={"spec_00000000000000000000000000000000": reading})
    lowered = lower(
        Draft(
            steps=(
                Step(id="oda", op="read", spec="spec_00000000000000000000000000000000", ask=(0,)),
            )
        ),
        readings,
    )
    assert lowered.evidence_requirements[0] | {"entities": None} == {
        "kind": "dataset",
        "id": "oda",
        "measure": "ODA to Kenya",
        "entities": None,
        "period": {"start": 2015, "end": 2022},
        "across": ["donor"],
        "source_spec_id": "spec_00000000000000000000000000000000",
    }
    assert lowered.evidence_requirements[0]["entities"] == [{"name": "Kenya", "role": "recipient"}]


@pytest.mark.parametrize("text", ["ODA to Kenya", None], ids=["measure-named", "no-measure"])
@pytest.mark.parametrize(
    ("who", "settled"),
    [
        ((Party(name="Kenya", role="recipient"),), [("oda", "who", "field_not_taken")]),
        ((Party(name="France", role="donor"), Party(name="Ghana", role="donor")), []),
    ],
    ids=["a-party-it-names", "parties-it-does-not-name"],
)
def test_a_pinned_read_stating_who_stays_pinned_and_a_party_it_lacks_goes_to_the_model(
    text: str | None, who: tuple[Party, ...], settled: list[tuple[str, str, str]]
) -> None:
    """A read of a reading takes its parties from the reading. Naming one the reading
    names, the server drops `who` and reads the reading as it stands. Naming one it
    does not, the server changes nothing: the model is told which party the reading
    lacks, and the fix it is offered still reads the pinned spec."""
    spec = "spec_00000000000000000000000000000000"
    reading = dataclasses.replace(_oda_readings().readings[spec], text=text)
    readings = Readings(question="q", asks=(Ask(text="a"),), readings={spec: reading})
    draft = Draft.model_validate(
        {"reads": [{"id": "oda", "spec": spec, "who": [p.model_dump() for p in who], "ask": [0]}]}
    )
    pinned = {"id": "oda", "op": "read", "spec": spec, "ask": [0]}

    found, server_set, _ = lower_settling(draft, readings)

    assert [(s["step"], s["field"], s["code"]) for s in server_set] == settled
    if settled:
        assert not isinstance(found, list)
        (requirement,) = found.proposal.evidence_requirements
        assert requirement["source_spec_id"] == spec
    else:
        assert isinstance(found, list)
        (problem,) = found
        assert (problem["step"], problem["field"], problem["code"]) == (
            "oda",
            "who",
            "party_not_in_reading",
        )
        # The parties named in words, as a reader lists them.
        assert "names Kenya, not France and Ghana;" in problem["say"]
        assert problem["fix"] == [pinned]
        # The fix's read keeps the pinned spec, and a filter of it keeps the donor the
        # reading does not name but holds, as the problem says to.
        assert "in a filter of oda" in problem["say"]
        fixed = Step.model_validate(pinned)
        assert lower(Draft(steps=(fixed,)), readings)
        kept = Step(id="kept", op="filter", of="oda", keep=("France",), ask=(0,))
        narrowed = lower(Draft(steps=(fixed.model_copy(update={"ask": ()}), kept)), readings)
        [predicate] = narrowed.evidence_requirements[-1]["predicates"]
        assert predicate["members"] == [{"name": "France", "role": "donor"}]


def _oda_readings(*, open_end: bool = False, **fields: Any) -> Readings:
    reading = Reading(
        spec_id="spec_00000000000000000000000000000000",
        text="ODA to Kenya",
        window=(2015, 2024),
        open_end=open_end,
        parties=(Party(name="Kenya", role="recipient"),),
        across=("donor",),
    )
    asks = (Ask(text="top donors"), Ask(text="change"))
    return Readings(
        question="q",
        asks=asks,
        readings={"spec_00000000000000000000000000000000": reading},
        **fields,
    )


def _named_oda_readings() -> Readings:
    """`_oda_readings` with its reading naming its donor too, so it holds no side open:
    a step over two results takes it as either side."""
    readings = _oda_readings()
    spec, reading = next(iter(readings.readings.items()))
    named = dataclasses.replace(
        reading, parties=(*reading.parties, Party(name="United States", role="donor")), across=()
    )
    return dataclasses.replace(readings, readings={spec: named})


@pytest.mark.parametrize(
    ("open_end", "top_n", "rolling"),
    [
        (True, {}, {"window_start": 0, "window_end": 0}),
        (False, {}, None),
        (True, {"from": "latest-4"}, {"window_start": -4, "window_end": 0}),
        (False, {"from": "latest-4"}, None),
        (True, {"to": "2020"}, None),
    ],
    ids=[
        "default_over_open_read",
        "default_over_fixed_read",
        "latest_n_over_open_read",
        "latest_n_over_fixed_read",
        "fixed_year",
    ],
)
def test_a_latest_bound_follows_the_newest_data(
    open_end: bool, top_n: dict[str, Any], rolling: dict[str, int] | None
) -> None:
    readings = _oda_readings(open_end=open_end)
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step.model_validate(
                {"id": "top", "op": "top_n", "of": "oda", "by": "donor", "n": 3, "ask": 0, **top_n}
            ),
        )
    )
    lowered = lower(draft, readings)
    rank = lowered.evidence_requirements[1]
    offsets = rank.get("rolling") and {k: v["offset"] for k, v in rank["rolling"].items()}
    assert offsets == rolling
    assert lower(project(lowered, readings), readings).evidence_requirements[1] == rank


@pytest.mark.parametrize(
    ("to", "rolling"),
    [
        (
            "latest",
            {
                "window_start": {"anchor": "latest", "offset": -5},
                "window_end": {"anchor": "latest", "offset": 0},
            },
        ),
        ("2024", None),
    ],
    ids=["open_read", "fixed_read"],
)
def test_a_growth_between_latest_bounds_rolls(to: str, rolling: dict[str, Any] | None) -> None:
    """Over a read running to the newest data the bound follows it; over a fixed read
    it stays the year it resolves to."""
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000", to=to),
            Step.model_validate(
                {"id": "change", "op": "change_over", "of": "oda", "ask": 0, "from": "latest-5"}
            ),
        )
    )
    readings = _oda_readings()
    lowered = lower(draft, readings)
    growth = lowered.evidence_requirements[1]
    assert (growth["window_start"], growth["window_end"]) == (2019, 2024)
    assert growth.get("rolling") == rolling
    assert lower(project(lowered, readings), readings).evidence_requirements == (
        lowered.evidence_requirements
    )


_CHOICE = ProviderChoice(
    active="provider:inclusive",
    options=(
        ProviderOption("provider:bilateral", "bilateral"),
        ProviderOption("provider:inclusive", "inclusive"),
        ProviderOption("provider:contributions", "contributions", available=False),
    ),
)


@pytest.mark.parametrize(
    ("stated", "declared", "problem"),
    [
        (None, None, None),
        (
            StatedOption(option_id="provider:bilateral", words="bilateral"),
            "provider:bilateral",
            None,
        ),
        (
            StatedOption(option_id="provider:contributions", words="core"),
            None,
            "stated_provider_dropped",
        ),
    ],
    ids=["no_words", "stated_and_offered", "stated_and_unavailable"],
)
def test_a_pinned_read_declares_the_provider_the_words_state(
    stated: StatedOption | None, declared: str | None, problem: str | None
) -> None:
    base = _oda_readings(stated=stated)
    reading = dataclasses.replace(
        base.readings["spec_00000000000000000000000000000000"], providers=_CHOICE
    )
    readings = dataclasses.replace(
        base, readings={"spec_00000000000000000000000000000000": reading}
    )
    draft = Draft(
        steps=(Step(id="oda", op="read", spec="spec_00000000000000000000000000000000", ask=(0,)),)
    )
    if problem is not None:
        with pytest.raises(DraftError) as raised:
            lower(draft, readings)
        [found] = raised.value.problems
        assert found.code == problem
        assert found.fix == ({"offered": ["provider:bilateral", "provider:inclusive"]},)
        return
    requirement = lower(draft, readings).evidence_requirements[0]
    assert requirement.get("scope_options") == (None if declared is None else [declared])


@pytest.mark.parametrize("n", [None, DEFAULT_TOP_N, 3])
def test_a_ranking_projects_the_number_it_was_drafted_with(n: int | None) -> None:
    """A number left out is the planner's default, a decision of its own on the plan;
    one stated, even the default's number, is the user's and keeps its place."""
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step(id="top", op="top_n", of="oda", by="donor", n=n, ask=(0,)),
        )
    )

    projected = project(lower(draft, _oda_readings()), _oda_readings())

    assert projected.steps[1].n == n


def _across_years() -> Readings:
    reading = _one_reading(window=(2015, 2022), parties=(Party(name="Zambia", role="debtor"),))
    return Readings(
        question="q",
        asks=(Ask(text="total debt service", across_years=True),),
        readings={reading.spec_id: reading},
    )


_ODA = {"id": "oda", "op": "read", "spec": "spec_00000000000000000000000000000000"}
_TOP = {"id": "top", "op": "top_n", "of": "oda", "by": "donor", "ask": [0]}
_DEBT = {"id": "debt", "op": "read", "ask": [0]}


@pytest.mark.parametrize(
    ("readings", "steps", "slot", "requirement", "fixed", "decided"),
    [
        (
            _oda_readings,
            [_ODA, {**_TOP, "picked": {"n": 5}}],
            "top_n",
            "top",
            ("limit", 5),
            ("5", "user"),
        ),
        (_oda_readings, [_ODA, {**_TOP, "n": 20}], "top_n", "top", ("limit", 20), None),
        (_oda_readings, [_ODA, _TOP], "top_n", "top", ("limit", 10), ("10", "planner_default")),
        (
            _across_years,
            [{**_DEBT, "picked": {"years": "mean"}}],
            "debt_total_years",
            "debt_total",
            ("reduction", "mean"),
            ("mean", "user"),
        ),
        (
            _across_years,
            [_DEBT],
            "debt_total_years",
            "debt_total",
            ("reduction", "sum"),
            ("sum", "planner_default"),
        ),
    ],
    ids=["count-picked", "count-stated", "count-default", "years-picked", "years-default"],
)
def test_a_step_lowers_the_users_pick_it_carries_as_their_decision(
    readings: Callable[[], Readings],
    steps: list[dict[str, Any]],
    slot: str,
    requirement: str,
    fixed: tuple[str, Any],
    decided: tuple[str, str] | None,
) -> None:
    """A pick on a step (`Step.picked`) lowers to the user's decision on the
    requirement the step lowers to; a count the step states is a plan fact with no
    decision; neither is the planner's default."""
    base = readings()
    spec = next(iter(base.readings))
    draft = Draft.model_validate(
        {"steps": [{**s, "spec": spec} if s["op"] == "read" else s for s in steps]}
    )

    lowered = lower(draft, base)

    found = [(d["chosen"], d["resolved_by"]) for d in lowered.decisions if d["slot"] == slot]
    assert found == ([decided] if decided is not None else [])
    (cited,) = [r for r in lowered.evidence_requirements if r["id"] == requirement]
    assert cited[fixed[0]] == fixed[1]


@pytest.mark.parametrize(
    ("step", "field"),
    [
        ({**_ODA, "picked": {"n": 5}}, "picked"),
        ({**_TOP, "picked": {"years": "mean"}}, "picked"),
    ],
    ids=["count-on-a-read", "years-on-a-ranking"],
)
def test_a_pick_on_a_step_that_cannot_hold_it_is_a_problem(
    step: dict[str, Any], field: str
) -> None:
    draft = Draft.model_validate({"steps": [_ODA, step] if step["op"] != "read" else [step]})

    with pytest.raises(DraftError) as raised:
        lower(draft, _oda_readings())

    assert [(p.field, p.code) for p in raised.value.problems] == [(field, "field_not_taken")]


def _unmarked() -> Readings:
    """Zambia's debt service, its ask not marked across years."""
    base = _across_years()
    return dataclasses.replace(base, asks=(Ask(text="debt service"),))


def _members() -> Readings:
    """Zambia's debt service read across every creditor, its ask marked across years."""
    base = _across_years()
    (reading,) = base.readings.values()
    return dataclasses.replace(
        base, readings={reading.spec_id: dataclasses.replace(reading, across=("creditor",))}
    )


@pytest.mark.parametrize(
    ("readings", "years"),
    [(_unmarked, {}), (_across_years, {"from": "2020", "to": "2020"}), (_members, {})],
    ids=["ask-unmarked", "one-year", "read-across-members"],
)
@pytest.mark.parametrize("kind", ["amendment", "repair", "pick"])
def test_a_pick_lowering_does_not_use_is_said_never_dropped(
    readings: Callable[[], Readings], years: dict[str, str], kind: str
) -> None:
    """A sum or mean of the years picked on a step whose total lowering does not write
    (an ask no longer marked across years, one year, or a read held open on a side)
    is a `picked_not_used` problem: an amendment drops it as the server's own fix,
    recorded among the fields the server set, and a repair or a pick's replan sees it
    named."""
    base = readings()
    spec = next(iter(base.readings))
    draft = Draft.model_validate(
        {"steps": [{**_DEBT, **years, "spec": spec, "picked": {"years": "mean"}}]}
    )

    with pytest.raises(DraftError) as raised:
        lower(draft, base)
    found, settled, lowered_from = lower_settling(draft, base, kind=kind)

    assert [(p.step, p.field, p.code) for p in raised.value.problems] == [
        ("debt", "picked", "picked_not_used")
    ]
    if kind == "amendment":
        assert isinstance(found, Lowered)
        assert settled == [{"step": "debt", "field": "picked", "code": "picked_not_used"}]
        assert [step.picked for step in lowered_from.steps] == [None]
    else:
        assert [(p["step"], p["code"]) for p in found] == [("debt", "picked_not_used")]


@pytest.mark.parametrize(
    ("readings", "steps", "slot", "chosen", "requirement", "field", "value"),
    [
        (_oda_readings, [_ODA, _TOP], "top_n", "5", "top", "limit", 5),
        (_across_years, [_DEBT], "debt_total_years", "mean", "debt_total", "reduction", "mean"),
    ],
    ids=["count", "years"],
)
def test_a_switch_edits_the_step_its_site_names(
    readings: Callable[[], Readings],
    steps: list[dict[str, Any]],
    slot: str,
    chosen: str,
    requirement: str,
    field: str,
    value: Any,
) -> None:
    """Lowering names the step each decision slot it writes belongs to (`Site`); a
    switch sets the pick on that step (`edited`), whose lowering writes the option
    on the requirement as the user's decision. An option the pick cannot hold
    edits nothing."""
    base = readings()
    spec = next(iter(base.readings))
    draft = Draft.model_validate(
        {"steps": [{**s, "spec": spec} if s["op"] == "read" else s for s in steps]}
    )
    site = lowered(draft, base).sites[slot]

    program = edited(draft, site, chosen)

    assert program is not None
    after = lower(program, base)
    (cited,) = [r for r in after.evidence_requirements if r["id"] == requirement]
    assert cited[field] == value
    assert [(d["chosen"], d["resolved_by"]) for d in after.decisions if d["slot"] == slot] == [
        (chosen, "user")
    ]
    assert edited(draft, site, "many") is None


@pytest.mark.parametrize("read", [False, True], ids=["sum-answers", "sum-read-by-a-share"])
def test_a_sum_is_offered_apart_only_where_no_step_reads_it(read: bool) -> None:
    """Lowering names a sum's choice of adding its two series as a site the server
    edits only where no step reads the sum: taking out a sum another step reads
    would break that step, so the card offers no such switch."""
    base = _named_oda_readings()
    spec = next(iter(base.readings))
    steps: list[dict[str, Any]] = [
        {"id": "a", "op": "read", "spec": spec},
        {"id": "b", "op": "read", "spec": spec, "from": "2016"},
        {
            "id": "both",
            "op": "compare",
            "of": "a",
            "with": "b",
            "how": "sum",
            "ask": [] if read else [0],
        },
    ]
    if read:
        steps.append(
            {"id": "share", "op": "share_of", "of": "a", "per": "both", "how": "share", "ask": [0]}
        )

    sites = lowered(Draft.model_validate({"steps": steps}), base).sites

    assert ("both_combine" in sites) is not read


def test_showing_a_sum_apart_keeps_an_inputs_own_years_or_edits_nothing() -> None:
    """An input of a sum holding a sum or mean of years other than the one the user
    picked for the sum keeps it: the edit of showing them apart applies to nothing."""
    base = _across_years()
    spec = next(iter(base.readings))
    draft = Draft.model_validate(
        {
            "steps": [
                {"id": "a", "op": "read", "spec": spec, "picked": {"years": "sum"}},
                {"id": "b", "op": "read", "spec": spec},
                {
                    "id": "both",
                    "op": "compare",
                    "of": "a",
                    "with": "b",
                    "how": "sum",
                    "ask": [0],
                    "picked": {"years": "mean"},
                },
            ]
        }
    )

    assert edited(draft, Site("separate", ("both",)), "show them separately") is None


def test_a_stored_program_is_read_back_for_its_plan_alone() -> None:
    """A program is kept against the plan it compiled to, and no other plan reads it."""
    base = _oda_readings()
    draft = Draft.model_validate({"steps": [_ODA, _TOP]})
    found = lowered(draft, base)
    requirements = [
        {k: v for k, v in r.items() if k != "decision_ids"}
        for r in found.proposal.evidence_requirements
    ]

    def plan_of(limit: int) -> Plan:
        return Plan.model_validate(
            {
                "question": "q",
                "status": "pending_approval",
                "evidence_requirements": [
                    {**r, "limit": limit} if r["kind"] == "rank" else r for r in requirements
                ],
            }
        )

    plan = plan_of(10)
    state: dict[str, Any] = {}

    store_program(state, plan, draft)

    assert load_program(state, plan) == draft
    assert load_program(state, plan.model_copy(update={"version": 2})) is not None
    assert load_program(state, plan_of(5)) is None
    # Each field the program lowers to moves the key.
    for changed in (
        {"question": "another question"},
        {
            "answer_mode": AnswerMode.SERIES
            if plan.answer_mode is AnswerMode.COMPUTED
            else AnswerMode.COMPUTED
        },
        {"dropped_asks": (0,)},
    ):
        assert load_program(state, plan.model_copy(update=changed)) is None, changed


def test_a_default_count_fixing_more_than_the_limit_is_no_count_the_draft_leaves_out() -> None:
    """A draft leaves a count out only where the planner's default decision fixes the
    limit alone, as lowering writes it; one fixing the direction too is no default of
    lowering's, so the draft states the count and leaves the planner's decision out."""
    draft = Draft.model_validate({"steps": [_ODA, _TOP]})
    lowered = lower(draft, _oda_readings())
    decisions = tuple(
        {**d, "fixes": ["direction", "limit"]} if d["slot"] == "top_n" else d
        for d in lowered.decisions
    )

    projected = project(dataclasses.replace(lowered, decisions=decisions), _oda_readings())

    top = next(step for step in projected.steps if step.id == "top")
    assert (top.n, top.picked) == (DEFAULT_TOP_N, None)
    assert lower(projected, _oda_readings()).decisions == ()


def test_a_decline_the_draft_cannot_state_is_inexpressible() -> None:
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step(id="top", op="top_n", of="oda", by="donor", n=3, ask=(0,)),
        ),
        declined=(Declined(ask=1, why="no_operation_covers"),),
    )
    lowered = lower(draft, _oda_readings())
    unreferred = tuple({k: v for k, v in d.items() if k != "ask_ref"} for d in lowered.declined)

    assert project(lowered, _oda_readings()).declined == draft.declined
    with pytest.raises(InexpressibleError, match="names its ask only in words"):
        project(dataclasses.replace(lowered, declined=unreferred), _oda_readings())
    # A code the draft cannot hold lowers to another decline.
    recoded = tuple({**d, "code": "operation_unsupported"} for d in lowered.declined)
    with pytest.raises(InexpressibleError, match="another plan: declined "):
        project(dataclasses.replace(lowered, declined=recoded), _oda_readings())


def test_a_plan_adding_a_sum_the_user_agreed_to_projects_with_their_pick() -> None:
    """The prior plan's own decision records the pick; the turn that amends it holds
    no answer of the user's."""
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step(
                id="gdp",
                op="read",
                measure="GDP",
                who=(Party(name="Kenya"),),
                **{"from": "2015", "to": "2024"},
            ),
            Step(id="both", op="compare", of="oda", with_="gdp", how="sum", ask=(0,)),
        )
    )
    picked = dataclasses.replace(_named_oda_readings(), picks={"both_combine": COMBINE_OPTION})
    lowered = lower(draft, picked)
    assert [d["resolved_by"] for d in lowered.decisions] == ["user"]

    assert project(lowered, _named_oda_readings()).steps == draft.steps


def test_a_removed_ask_drops_the_steps_that_answered_only_it() -> None:
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step(id="top", op="top_n", of="oda", by="donor", n=3, ask=(0,)),
            Step(
                id="gdp",
                op="read",
                measure="GDP",
                who=(Party(name="Kenya"),),
                **{"from": "2015", "to": "2024"},
            ),
            Step(id="change", op="change_over", of="gdp", ask=(1,)),
        ),
        removed_asks=(1,),
    )
    lowered = lower(draft, _oda_readings())
    assert [r["id"] for r in lowered.evidence_requirements] == ["oda", "top"]
    assert lowered.removed_asks == (1,)
    assert [answer["ask"] for answer in lowered.answered] == [0]
    assert project(lowered, _oda_readings()).removed_asks == (1,)


def test_an_answer_mode_stated_as_text_is_read_as_its_mode() -> None:
    """A proposal read from JSON states its answer mode as text."""
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step(id="top", op="top_n", of="oda", by="donor", n=3, ask=(0,)),
            # Read by nothing and answering no ask: a result under `computed` alone.
            Step(id="change", op="change_over", of="oda"),
        )
    )
    lowered = lower(draft, _oda_readings())
    assert lowered.answer_mode is AnswerMode.COMPUTED

    stated = dataclasses.replace(lowered, answer_mode=AnswerMode.COMPUTED.value)

    assert project(stated, _oda_readings()) == project(lowered, _oda_readings())


def test_a_removed_ask_keeps_a_step_that_answered_it_when_a_kept_step_reads_it() -> None:
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000", ask=(1,)),
            Step(id="top", op="top_n", of="oda", by="donor", n=3, ask=(0,)),
        ),
        removed_asks=(1,),
    )

    lowered = lower(draft, _oda_readings())

    assert [r["id"] for r in lowered.evidence_requirements] == ["oda", "top"]
    assert [answer["ask"] for answer in lowered.answered] == [0]


@pytest.mark.parametrize(
    ("who", "steps"),
    [
        (({"name": "Kenya", "role": "recipient"},), ["oda", "total", "share"]),
        (
            ({"name": "Kenya", "role": "recipient"}, {"name": "Uganda", "role": "recipient"}),
            None,
        ),
    ],
    ids=["read_holds_the_entity_alone", "read_holds_several"],
)
def test_a_narrowed_side_drops_or_is_inexpressible(
    who: tuple[Any, ...], steps: list[str] | None
) -> None:
    """A side narrowed to the one entity its read holds drops the narrowing; one
    narrowed among several lowers to a filter before the step, another plan."""
    years = {"period": {"start": 2015, "end": 2022}}
    proposal = Proposal(
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        evidence_requirements=(
            {
                "kind": "dataset",
                "id": "oda",
                "measure": "health ODA",
                "entities": list(who),
                **years,
            },
            {"kind": "dataset", "id": "total", "measure": "ODA", "entities": list(who), **years},
            {
                "kind": "share_of",
                "id": "share",
                "numerator": {"input_id": "oda", "entity": "Kenya"},
                "denominator": {"input_id": "total"},
            },
        ),
        answered=({"ask": 0, "outputs": ["share"]},),
    )
    readings = Readings(question="q", asks=(Ask(text="share"),))
    if steps is None:
        with pytest.raises(InexpressibleError, match="another plan: share "):
            project(proposal, readings)
        return
    assert [step.id for step in project(proposal, readings).steps] == steps


def _one_reading(*, window: tuple[int, int], parties: tuple[Party, ...], **fields: Any) -> Reading:
    return Reading(
        spec_id="spec_11111111111111111111111111111111",
        text="the reading",
        window=window,
        parties=parties,
        **fields,
    )


@pytest.mark.parametrize(
    ("marked", "requirements", "outputs"),
    [
        (True, ["debt", "debt_total"], ["debt_total"]),
        (False, ["debt"], ["debt"]),
    ],
    ids=["marked_across_years", "unmarked"],
)
def test_a_read_answering_an_ask_across_years_is_totalled(
    marked: bool, requirements: list[str], outputs: list[str]
) -> None:
    """The S6 Zambia draft: one read answering an ask marked across years."""
    reading = _one_reading(window=(2015, 2022), parties=(Party(name="Zambia", role="debtor"),))
    readings = Readings(
        question="q",
        asks=(Ask(text="total debt service", across_years=marked),),
        readings={"spec_11111111111111111111111111111111": reading},
    )
    draft = Draft(
        steps=(Step(id="debt", op="read", spec="spec_11111111111111111111111111111111", ask=(0,)),)
    )
    lowered = lower(draft, readings)
    assert [r["id"] for r in lowered.evidence_requirements] == requirements
    assert lowered.answered == ({"ask": 0, "outputs": outputs},)
    if not marked:
        assert lowered.answer_mode is AnswerMode.SERIES
        return
    total = lowered.evidence_requirements[1]
    assert (total["kind"], total["input_id"], total["reduction"], total["group_by"]) == (
        "aggregate",
        "debt",
        "sum",
        ["entity"],
    )
    [decision] = lowered.decisions
    assert (decision["chosen"], decision["fixes"], decision["resolved_by"]) == (
        "sum",
        ["reduction"],
        "planner_default",
    )
    assert total["decision_ids"] == [decision["slot"]]
    assert lowered.answer_mode is AnswerMode.COMPUTED


def test_a_sum_answering_an_ask_across_years_is_totalled() -> None:
    """The S6 France-Guatemala draft: two reads added, answering an ask across years."""
    parties = (Party(name="France", role="donor"), Party(name="Guatemala", role="recipient"))
    readings = Readings(
        question="q",
        asks=(Ask(text="total aid", across_years=True),),
        readings={
            spec: Reading(spec_id=spec, text=spec, window=(2010, 2024), parties=parties)
            for spec in (
                "spec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            )
        },
    )
    draft = Draft(
        steps=(
            Step(id="a", op="read", spec="spec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            Step(id="b", op="read", spec="spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
            Step.model_validate(
                {"id": "total", "op": "compare", "of": "a", "with": "b", "how": "sum", "ask": 0}
            ),
        )
    )
    lowered = lower(draft, readings)
    summed = lowered.evidence_requirements[-1]
    assert (summed["id"], summed["input_id"], summed["group_by"]) == (
        "total_total",
        "total",
        ["entity"],
    )
    assert lowered.answered == ({"ask": 0, "outputs": ["total_total"]},)


@pytest.mark.parametrize(
    ("task_id", "spec", "over", "years", "between"),
    [
        ("rank-donor-each-year-kenya", "spec_d8a6cf4", ["donor"], ("2018", "2022"), []),
        ("growth-uk-oda-kenya", "spec_059c40d", [], ("2015", "2022"), []),
        (
            "growth-uk-oda-kenya",
            "spec_059c40d",
            [],
            ("2015", "2022"),
            [{"id": "kept", "op": "filter", "of": "yearly", "keep": [">0"]}],
        ),
    ],
    ids=["across-a-side", "one-party-a-side", "through-a-filter"],
)
async def test_a_total_a_change_reads_keeps_its_years(
    task_id: str,
    spec: str,
    over: list[Any],
    years: tuple[str, str],
    between: list[dict[str, Any]],
) -> None:
    """A total that answers an ask across years and that a change reads, directly or
    through a filter, stays a total per year, with no total of its years beside it. One
    stated with `over='years'` is one figure."""
    start, end = years
    read = between[-1]["id"] if between else "yearly"
    requirements, steps = await _lowered_and_compiled(
        task_id,
        spec,
        [
            {"id": "yearly", "op": "aggregate", "of": "oda", "ask": [0]},
            {"id": "all_years", "op": "aggregate", "of": "oda", "over": "years", "ask": [0]},
            *between,
            {"id": "change", "op": "change_over", "of": read, "ask": [0]}
            | {"from": start, "to": end},
        ],
        AskedOutput(text="total ODA and its change", over=over, across_years=True),
    )

    assert "yearly_total" not in requirements
    assert steps["yearly"]["group_by"] == ["time_period"]
    assert "time_period" not in steps["all_years"].get("group_by", [])
    assert (steps["change"]["window_start"], steps["change"]["window_end"]) == years


@pytest.mark.parametrize(
    ("name", "ref", "group"),
    [("United States", "country/USA", False), ("DAC countries", "groups/OECD.DAC", True)],
    ids=["a-donor", "a-group"],
)
async def test_a_total_leaving_a_donor_out_is_planned_with_its_changes_over_it(
    name: str, ref: str, group: bool
) -> None:
    """A total without one of its donors, and its change in dollars and percent, read
    that total alone: the sum names who it leaves out, and every step's words say so."""
    draft, readings, proposal, plan = await _compiled_draft(
        "rank-donor-each-year-kenya",
        "spec_d8a6cf4",
        [
            {"id": "rest", "op": "aggregate", "of": "oda"}
            | {"without": [{"name": name, "role": "donor"}]},
            {"id": "dollars", "op": "change_over", "of": "rest", "change": "absolute"}
            | {"from": "2018", "to": "2022", "ask": [0]},
            {"id": "percent", "op": "change_over", "of": "rest", "change": "relative"}
            | {"from": "2018", "to": "2022", "ask": [1]},
        ],
        AskedOutput(text="change in dollars", over=["donor"]),
        AskedOutput(text="change in percent", over=["donor"]),
        resolved={name: {"dcid": ref, "name": name, "entity_type": "country"}},
    )
    assert plan.workflow is not None
    args = {step.id: step.args for step in plan.workflow.steps}

    assert args["rest"]["leave_out"] == [{"column": "origin", "values": [ref]}]
    assert "origin" not in args["rest"]["group_by"]
    assert not any("leave_out" in args[step] for step in ("dollars", "percent"))
    assert Plan.model_validate_json(plan.model_dump_json()) == plan
    again = project(proposal, readings)
    assert again.steps[1].without == (Without(name=name, role="donor"),)
    assert lower(again, readings) == lower(draft, readings)
    assert left_out_clauses(plan) == dict.fromkeys(
        ("rest", "dollars", "percent"), f"without {name}"
    )
    # A title names the first members that fit and counts the rest.
    names = ("France", "Germany", "United Kingdom", "Netherlands", "Sweden", "Norway")
    several = tuple(LeftOut(name=one, role="donor") for one in names)
    longer = plan.model_copy(
        update={
            "evidence_requirements": tuple(
                step.model_copy(update={"without": several}) if step.id == "rest" else step
                for step in plan.evidence_requirements
            )
        }
    )
    assert left_out_clauses(longer)["percent"] == "without France, Germany and 4 others"
    # The recording's resolve door answers entities only, so the group is marked here.
    node = LeftOutNode(name=name, role="donor", ref=ref, group=group)
    sources = [
        source.model_copy(update={"left_out_nodes": (node,)}) for source in plan.workflow.sources
    ]
    workflow = plan.workflow.model_copy(update={"sources": sources})
    rows = {row["id"]: row for row in step_rows(plan.model_copy(update={"workflow": workflow}))}
    assert all(f"without {name}" in rows[step]["label"] for step in args.keys() - {"oda"})
    assert "multilaterals" not in rows["rest"]["description"]
    assert ("Today's members" in rows["rest"]["description"]) is group
    assert f"without {name}" in card_summary(plan)


@pytest.mark.parametrize(
    ("roles", "counted"),
    [
        (("donor", "donor"), "without 2 providers"),
        (("creditor",), "without 1 creditor"),
        (("country", "country"), "without 2 places"),
        (("sector", "sector"), "without 2 sectors"),
        (("donor", "recipient"), "without 2 members"),
    ],
)
def test_who_a_sum_leaves_out_is_counted_by_the_noun_of_its_side(
    roles: tuple[str, ...], counted: str
) -> None:
    rest = AggregateRequirement(
        id="rest",
        input_id="aid",
        reduction=Reduction.SUM,
        group_by=[GroupBy.PERIOD],
        without=tuple(LeftOut(name=f"n{at}", role=role) for at, role in enumerate(roles)),
    )
    assert without_words(rest, stated=0).strip() == counted


_FRANCE = {"name": "France", "role": "donor"}


async def test_each_side_of_a_share_says_who_it_alone_leaves_out() -> None:
    name = "United States"
    _, _, _, plan = await _compiled_draft(
        "rank-donor-each-year-kenya",
        "spec_d8a6cf4",
        [
            {"id": "rest", "op": "aggregate", "of": "oda"}
            | {"without": [{"name": name, "role": "donor"}]},
            {"id": "all", "op": "aggregate", "of": "oda"},
            {"id": "share", "op": "share_of", "of": "rest", "per": "all", "how": "share"}
            | {"over": "none", "ask": [0]},
        ],
        AskedOutput(text="share", over=["donor"]),
        resolved={name: {"dcid": "country/USA", "name": name, "entity_type": "country"}},
    )
    summary = card_summary(plan)
    share = plan.requirement("share")
    assert isinstance(share, ShareOfRequirement)
    turned = share.model_copy(
        update={"numerator": share.denominator, "denominator": share.numerator}
    )

    assert left_out_clauses(plan)["share"] == f"the part without {name}"
    assert not str(left_out_clause(share, plan)).startswith(("without", "the part"))
    # Both sides leave some out, under names too long for a title.
    several = {"rest": (name, "Germany"), "all": ("United Kingdom", "France", "Japan")}
    both = plan.model_copy(
        update={
            "evidence_requirements": tuple(
                step.model_copy(
                    update={
                        "without": tuple(
                            LeftOut(name=one, role="donor") for one in several[step.id]
                        )
                    }
                )
                if step.id in several
                else step
                for step in plan.evidence_requirements
            )
        }
    )
    assert left_out_clauses(both)["share"] == "some members left out"
    # A step that reads no single input reads two, and a title has words for its sides.
    kinds = get_args(get_args(EvidenceRequirement)[0])
    assert _TITLE_SIDES.keys() == {
        kind
        for kind in kinds
        if kind is not DatasetRequirement and "input_id" not in kind.model_fields
    }
    assert summary is not None
    assert f"without {name}, as a share of" in summary
    assert summary.count(name) == 1
    assert left_out_clause(turned, plan) == f"of a total without {name}"
    assert sentence(turned, plan).endswith(f") without {name}.")


_BOTH_CONGOS = ("country/COD", "country/COG")


def _asked_which_congo(*answers: str) -> tuple[Plan, Referral, dict[str, Any]]:
    """A plan whose sum leaves out "Congo", the referral of that name, and the state of a
    session that asked the user about it and was answered with each of `answers`."""
    plan = Plan(
        question="Aid to Uganda without Congo",
        decisions=[],
        evidence_requirements=[
            DatasetRequirement(
                id="aid",
                measure="aid",
                across=["donor"],
                period=Period(start=2020, end=2022),
            ),
            AggregateRequirement(
                id="rest",
                input_id="aid",
                reduction=Reduction.SUM,
                group_by=[GroupBy.PERIOD],
                without=(LeftOut(name="Congo", role="donor"),),
            ),
        ],
    )
    key = EntityKey(name="Congo", role="donor")
    candidates = tuple(EntityCandidate(ref=ref, label=ref) for ref in _BOTH_CONGOS)
    reading = AmbiguousEntityReading(text="Congo", entity=key, candidates=candidates).with_all()
    referral = Referral(
        kind=ReferralKind.ENTITY_NAME_AMBIGUOUS,
        reason="r",
        requirement_id="rest",
        ambiguous_entities=(reading,),
        repair=ENTITY_CHOICE_REPAIR,
    )
    state: dict[str, Any] = {PLAN_STATE_KEY: plan.model_dump_json()}
    body = {
        "version": plan.version,
        "translation": {"kind": referral.kind.value, "requirement_id": "rest"},
    }
    note_step(state, SessionStep(kind="response", call_id="p", body=body, name="propose_plan"))
    [reading] = referral.ambiguous_entities
    offered = [{"spec_id": one.pick, "label": one.label} for one in reading.candidates]
    for number, answer in enumerate(answers):
        call_id = f"a{number}"
        note_step(
            state, SessionStep(kind="call", call_id=call_id, args={"candidates": offered}, body={})
        )
        said = {"spec_id": entity_pick("rest", key, answer), "label": answer}
        result = {"answers": {"q1": {"kind": "option", **said}}}
        note_step(state, SessionStep(kind="answer", call_id=call_id, body={"result": result}))
    return plan, referral, state


@pytest.mark.parametrize(
    "answers", [(), _BOTH_CONGOS[:1], _BOTH_CONGOS, (_BOTH_CONGOS[0], "|".join(_BOTH_CONGOS))]
)
def test_only_the_users_own_pick_settles_an_ambiguous_name_left_out(
    answers: tuple[str, ...],
) -> None:
    plan, referral, state = _asked_which_congo(*answers)
    view = CallSession(cast(Any, _SessionCall(session_steps(state), state)))
    picked = tuple(answers[-1].split("|")) if answers else ()
    total = plan.requirement("rest")

    def stating(*dcids: str, kept: tuple[str, ...] | None = None) -> Plan:
        """The plan leaving out the nodes `dcids`, beside a filter keeping `kept`, else them."""
        without, members = (
            tuple(LeftOut(name="Congo", role="donor", dcid=one) for one in stated or (None,))
            for stated in (dcids, dcids if kept is None else kept)
        )
        rest = total.model_copy(update={"without": without})
        alone = FilterRequirement(
            id="alone", input_id="aid", predicates=(MemberIn(members=members),)
        )
        steps = (plan.requirement("aid"), rest, alone)
        return plan.model_copy(update={"evidence_requirements": steps})

    assert left_out_unasked(plan, referral, view) is (not answers)
    assert list(left_out_nodes(state).values()) == ([picked] if picked else [])
    allowed = [
        dcids
        for dcids in ((), *((one,) for one in _BOTH_CONGOS), _BOTH_CONGOS)
        if _left_out_dcid_unpicked(stating(*dcids), view, plan) is None
    ]
    assert allowed == [picked]
    # The plan that states the pick keeps it once its answer is behind.
    later = {PLAN_STATE_KEY: stating("country/COD").model_dump_json()}
    after = CallSession(cast(Any, _SessionCall((), later)))
    assert list(left_out_nodes(later).values()) == [("country/COD",)]
    held = stating("country/COD")
    assert _left_out_dcid_unpicked(held, after, held) is None
    # One name means the same bodies in the sum and in the filter.
    assert _left_out_dcid_unpicked(stating("country/COD", kept=()), after, held) is not None


@pytest.mark.parametrize("stated", ["health", {"name": "health"}], ids=["a-name", "no-role"])
def test_who_a_sum_leaves_out_states_its_side(stated: Any) -> None:
    rest = {"id": "rest", "op": "aggregate", "of": "oda", "without": [stated]}

    with pytest.raises(ValidationError) as raised:
        Draft.model_validate({"steps": [_ODA, rest]})

    assert [error["loc"][-1] for error in raised.value.errors()] == ["role"]


def _by_id(draft: list[dict[str, Any]], readings: Readings | None = None) -> dict[str, Any]:
    proposal = lower(Draft.model_validate({"steps": [_ODA, *draft]}), readings or _oda_readings())
    return {each["id"]: each for each in proposal.evidence_requirements}


def test_a_left_out_name_states_the_node_the_user_picked_for_it() -> None:
    key = EntityKey(name="Congo", role="recipient")
    names = [_FRANCE, {"name": "Congo", "role": "donor"}]
    readings = _oda_readings(
        nodes={key: ("country/COD",), EntityKey(name="Congo", role="donor"): ("x", "y")}
    )

    lowered = _by_id(
        [
            {"id": "rest", "op": "aggregate", "of": "oda", "ask": [0], "without": names},
            {"id": "alone", "op": "filter", "of": "oda", "ask": [0], "keep": ["Congo"]},
        ],
        readings,
    )

    assert lowered["rest"]["without"] == [
        _FRANCE,
        names[1] | {"dcid": "x"},
        names[1] | {"dcid": "y"},
    ]
    # A filter keeps the bodies the sum leaves out.
    assert lowered["alone"]["predicates"] == [
        {"kind": "member_in", "members": lowered["rest"]["without"][1:]}
    ]


def _sector_readings() -> Readings:
    """`_oda_readings` with its reading open on sectors."""
    readings = _oda_readings()
    [(spec, reading)] = readings.readings.items()
    return dataclasses.replace(readings, readings={spec: dataclasses.replace(reading, sector=True)})


_WITHOUT_HEALTH = {"without": [{"name": "health", "role": "sector"}], "ask": [0]}


@pytest.mark.parametrize(
    ("steps", "apart"),
    [
        ([{"id": "list", "op": "aggregate", "of": "oda", "by": "sector", "ask": [1]}], True),
        ([{"id": "list", "op": "aggregate", "of": "oda", "ask": [1]}], False),
        ([], False),
    ],
    ids=["beside-a-list-by-sector", "beside-a-total", "alone"],
)
def test_a_sum_without_a_sector_reads_its_own_rows_beside_a_list_by_sector(
    steps: list[dict[str, Any]], apart: bool
) -> None:
    """The sum reads its sectors at the level the sector it leaves out is on, and the list
    keeps the level the question asks for."""
    rest = {"id": "rest", "op": "aggregate", "of": "oda", **_WITHOUT_HEALTH}

    lowered = _by_id([*steps, rest], _sector_readings())

    read = lowered[lowered["rest"]["input_id"]]
    assert (read["id"] != "oda") is apart
    assert read == lowered["oda"] | {"id": read["id"]}
    assert "breakdown" in read


def test_a_sum_without_a_sector_reads_sectors_through_a_change_and_a_filter() -> None:
    grown = {"id": "grown", "op": "change_over", "of": "oda", "from": "2015", "to": "2020"}
    kept = {"id": "kept", "op": "filter", "of": "grown", "keep": ["> 0"]}
    rest = {"id": "rest", "op": "aggregate", "of": "kept", **_WITHOUT_HEALTH}

    assert "breakdown" in _by_id([grown, kept, rest], _sector_readings())["oda"]


def test_a_ranking_of_donors_holds_no_sector_to_leave_out() -> None:
    top = {"id": "top", "op": "top_n", "of": "oda", "by": "donor", "n": 5}
    rest = {"id": "rest", "op": "aggregate", "of": "top", **_WITHOUT_HEALTH}

    with pytest.raises(DraftError) as raised:
        _by_id([top, rest], _sector_readings())

    assert [(p.step, p.code) for p in raised.value.problems] == [("rest", "side_not_by_member")]


def test_a_sum_that_leaves_a_donor_out_names_no_donor_a_share_can_pair() -> None:
    held = [Party(name="Kenya", role="recipient"), *map(_donor, ("France", "Norway"))]
    without = {"without": [{"name": "France", "role": "donor"}]}
    named: dict[str, Any] = {
        "kind": "aggregate",
        "id": "rest",
        "input_id": "oda",
        "reduction": "sum",
        "group_by": ["entity", "period"],
    }
    dataset = {"kind": "dataset", "id": "oda"}
    state = Lowering(
        draft=Draft.model_validate({"steps": [_ODA]}),
        readings=_oda_readings(),
        steps={},
        consumers={},
        parties={"oda": tuple(held)},
    )

    state.requirements = [dataset, named]
    assert set(_named_parties(state, "rest")) == {"recipient", "donor"}
    state.requirements = [dataset, named | without]
    assert set(_named_parties(state, "rest")) == {"recipient"}


def _donor(name: str) -> Party:
    return Party(name=name, role="donor")


def test_a_total_over_years_repeats_no_problem_of_its_sum() -> None:
    readings = _oda_readings()
    readings = dataclasses.replace(
        readings, asks=(Ask(text="total", across_years=True), Ask(text="change"))
    )
    steps = [
        {"id": "rest", "op": "aggregate", "of": "oda", "how": "sum", "ask": [0]}
        | {"without": [{"name": "Kenya", "role": "recipient"}]},
        {"id": "change", "op": "change_over", "of": "rest", "from": "2015", "to": "2020"}
        | {"ask": [1]},
    ]

    with pytest.raises(DraftError) as raised:
        _by_id(steps, readings)

    assert [p.code for p in raised.value.problems].count("side_not_by_member") == 1


_US_RESOLVED = {"dcid": "country/USA", "name": "United States", "entity_type": "country"}


async def test_a_total_by_a_side_lists_every_member_but_those_it_leaves_out() -> None:
    """The donors that cut the most besides the United States, each one's share of all aid,
    and the total of those listed."""
    draft, readings, proposal, plan = await _compiled_draft(
        "rank-donor-each-year-kenya",
        "spec_d8a6cf4",
        [
            {"id": "others", "op": "aggregate", "of": "oda", "by": "donor"}
            | {"without": [{"name": "United States", "role": "donor"}]},
            {"id": "cut", "op": "change_over", "of": "others", "from": "2018", "to": "2022"},
            {"id": "most", "op": "top_n", "of": "cut", "by": "donor", "n": 10, "how": "lowest"}
            | {"ask": [0]},
            {"id": "all", "op": "aggregate", "of": "oda"},
            {"id": "part", "op": "share_of", "of": "others", "per": "all", "how": "share"}
            | {"ask": [1]},
            {"id": "rest", "op": "aggregate", "of": "others", "ask": [2]},
        ],
        AskedOutput(text="other donors that cut the most", by=["donor"]),
        AskedOutput(text="each one's share", by=["donor"]),
        AskedOutput(text="aid of those listed", over=["donor"]),
        resolved={"United States": _US_RESOLVED},
    )
    assert plan.workflow is not None
    args = {step.id: step.args for step in plan.workflow.steps}

    assert args["others"]["group_by"] == ["origin", "time_period"]
    assert args["others"]["leave_out"] == [{"column": "origin", "values": ["country/USA"]}]
    assert not any("leave_out" in args[step] for step in args.keys() - {"others"})
    assert args["part"]["numerator_by"] == ["origin"]
    assert lower(project(proposal, readings), readings) == lower(draft, readings)
    rows = {row["id"]: row for row in step_rows(plan)}
    assert all("without United States" in rows[id_]["label"] for id_ in ("others", "cut", "most"))


@pytest.mark.parametrize("asked", [(0, 1, 2, 3), (0,), (1,), (2,)], ids=str)
def test_a_read_is_no_output_of_an_ask_its_total_answers(asked: tuple[int, ...]) -> None:
    """A read marked with every ask is on no card where a total of it answers the ask, in the
    whole draft and in the part for one ask alone."""
    asks = tuple(Ask(text=str(n), by=("donor",) if n == 3 else ()) for n in range(4))
    readings = dataclasses.replace(_with((_EACH_AFRICAN,), ("donor",)), asks=asks)
    change = {"op": "change_over", "from": "2015", "to": "2024", "change": "absolute"}
    usa = {"name": "United States", "role": "donor"}
    draft = Draft.model_validate(
        {
            "steps": [
                _ODA | {"ask": [0, 1, 2, 3]},
                {"id": "all", "op": "aggregate", "of": "oda", "ask": [0]},
                {"id": "all_drop", "of": "all", "ask": [0], **change},
                {"id": "rest", "op": "aggregate", "of": "oda", "ask": [1], "without": [usa]},
                {"id": "rest_drop", "of": "rest", "ask": [1], **change},
                {"id": "each", "op": "aggregate", "of": "oda", "by": "donor"},
                {"id": "each_drop", "of": "each", **change},
                {"id": "us_drop", "op": "filter", "of": "each_drop", "keep": ["United States"]},
                {"id": "us_part", "op": "share_of", "of": "us_drop", "per": "all_drop"}
                | {"how": "ratio", "ask": [2]},
                {"id": "others", "op": "aggregate", "of": "oda", "by": "donor", "without": [usa]},
                {"id": "others_drop", "of": "others", **change},
                {"id": "most", "op": "top_n", "of": "others_drop", "by": "donor", "n": 10}
                | {"how": "lowest", "ask": [3]},
            ]
        }
    )

    found = lowered_for(draft, readings, asked).proposal

    outputs = {each["ask"]: each["outputs"] for each in found.answered}
    whole = {0: ["all", "all_drop"], 1: ["rest", "rest_drop"], 2: ["us_part"], 3: ["most"]}
    assert outputs == {ask: whole[ask] for ask in asked}


async def test_the_total_by_an_open_side_keeps_that_side_alone() -> None:
    """Each donor's total, its change and the largest cuts, over a read that leaves the
    donor open: every step from the total on holds a row per donor."""
    draft, readings, proposal, plan = await _compiled_draft(
        "rank-donor-each-year-kenya",
        "spec_d8a6cf4",
        [
            {"id": "each", "op": "aggregate", "of": "oda", "by": "donor"},
            {"id": "cut", "op": "change_over", "of": "each", "from": "2018", "to": "2022"},
            {"id": "most", "op": "top_n", "of": "cut", "by": "donor", "n": 5, "how": "lowest"}
            | {"ask": [0]},
        ],
        AskedOutput(text="donors that cut the most", over=["donor"]),
    )
    assert plan.workflow is not None
    args = {step.id: step.args for step in plan.workflow.steps}

    assert args["each"]["group_by"] == ["origin", "time_period"]
    again = project(proposal, readings)
    assert again.steps[1].by == "donor"
    assert lower(again, readings) == lower(draft, readings)
    assert Plan.model_validate_json(plan.model_dump_json()) == plan


async def _proposed(
    task_id: str, steps: list[dict[str, Any]], ask: AskedOutput
) -> tuple[dict[str, Any], dict[str, Any], tuple[Step, ...]]:
    """Admission's answer to a draft of `steps` for `ask` over task `task_id`'s recording, with
    the lowered arguments and the draft's steps. A read's `spec` is the start of its reading's
    spec_id."""
    entry.quiet_logs()
    [task] = [task for task in TASKS if task.id == task_id]
    recording = recordings.load_recording(task_id)
    asked = task.model_copy(update={"asks": [ask]})
    readings = Readings.from_state((await validate.served_state(asked, recording)).state)

    def pinned(step: dict[str, Any]) -> dict[str, Any]:
        if "spec" not in step:
            return step
        [spec_id] = [one for one in readings.readings if one.startswith(step["spec"])]
        return step | {"spec": spec_id}

    program = {"steps": [pinned(step) for step in steps]}
    *_, draft = lower_settling(Draft.model_validate(program), readings)
    body = arguments(lower(draft, readings))
    payload = validate.Payload("draft", body, None, "none", asks=[ask])
    run = await validate.accepted_run(task, recording, payload)
    return run.calls[-1]["response"], body, draft.steps


_KENYA_DONORS = "rank-donor-each-year-kenya"
_KENYA_AID = {"id": "aid", "op": "read", "spec": "spec_d8a6cf4"}
_EACH_DONOR = {"id": "each", "op": "aggregate", "of": "aid", "by": "donor"}


@pytest.mark.parametrize(
    ("steps", "ask", "answered", "by"),
    [
        ([_EACH_DONOR | {"ask": [0]}], {"over": ["donor"]}, ["each"], None),
        ([_EACH_DONOR | {"ask": [0]}], {"by": ["donor"]}, ["each"], "donor"),
        (
            [_EACH_DONOR | {"ask": [0]}, {"id": "all", "op": "aggregate", "of": "aid", "ask": [0]}],
            {"over": ["donor"]},
            ["each", "all"],
            "donor",
        ),
        (
            [
                _EACH_DONOR,
                {"id": "top", "op": "top_n", "of": "each", "by": "donor", "n": 3, "ask": [0]},
            ],
            {"over": ["donor"]},
            ["top"],
            "donor",
        ),
    ],
    ids=["total-asked", "list-asked", "list-beside-its-total", "ranked"],
)
async def test_a_sum_by_a_side_its_ask_totals_across_is_one_total(
    steps: list[dict[str, Any]], ask: dict[str, Any], answered: list[str], by: str | None
) -> None:
    """The server leaves out the `by` of a lone answer the ask wants totalled, and keeps the
    list where the ask wants it, holds its total too, or has it ranked."""
    taken, sent, drafted = await _proposed(
        _KENYA_DONORS, [_KENYA_AID, *steps], AskedOutput(text="aid to Kenya", **ask)
    )

    assert taken["outcome"] == "ok", taken
    assert {step.id: step.by for step in drafted}["each"] == by
    assert sent["answered"] == [{"ask": 0, "outputs": answered}]


async def test_a_change_of_a_list_its_ask_totals_across_is_refused_with_the_total() -> None:
    """A step reads the list, so the server leaves it as drafted; the refusal gives the total
    to compute from, and the change of that total is admitted."""
    change = {"id": "change", "op": "change_over", "of": "each", "ask": [0]}
    ask = AskedOutput(text="the change in aid", over=["donor"])
    refused, arguments_, drafted = await _proposed(
        _KENYA_DONORS, [_KENYA_AID, _EACH_DONOR, change], ask
    )
    assert refused["code"] == "result_scope_unstated"

    ids = tuple(step.id for step in drafted)
    [problem] = admission_problems(refused, arguments_, ids, drafted)
    [total] = problem["fix"]
    taken, *_ = await _proposed(
        _KENYA_DONORS, [_KENYA_AID, total, change | {"of": total["id"]}], ask
    )

    assert problem["step"] == "change"
    assert taken["outcome"] == "ok", taken


@pytest.mark.parametrize("of", ["oda", "each"], ids=["the-read", "a-total-by-donor"])
async def test_a_filter_keeps_a_member_of_an_open_side(of: str) -> None:
    """The United States' part of a drop: its row of a read naming no donor, or of the
    total by donor, against the total of all."""
    draft, readings, proposal, plan = await _compiled_draft(
        "rank-donor-each-year-kenya",
        "spec_d8a6cf4",
        [
            {"id": "each", "op": "aggregate", "of": "oda", "by": "donor"},
            {"id": "usa", "op": "filter", "of": of, "keep": ["United States"]},
            {"id": "all", "op": "aggregate", "of": "oda"},
            {"id": "of_usa", "op": "change_over", "of": "usa", "change": "absolute"}
            | {"from": "2018", "to": "2022", "ask": [0]},
            {"id": "of_all", "op": "change_over", "of": "all", "change": "absolute"}
            | {"from": "2018", "to": "2022", "ask": [1]},
            {"id": "part", "op": "share_of", "of": "usa", "per": "all", "how": "share"}
            | {"over": "none", "ask": [2]},
            {"id": "list", "op": "top_n", "of": "each", "by": "donor", "n": 5, "ask": [3]},
        ],
        AskedOutput(text="change of the US", over=["donor"]),
        AskedOutput(text="change of all"),
        AskedOutput(text="share of the US", over=["donor"]),
        AskedOutput(text="donors", over=["donor"]),
        resolved={"United States": _US_RESOLVED},
    )
    assert plan.workflow is not None
    args = {step.id: step.args for step in plan.workflow.steps}

    assert args["usa"]["predicates"] == [
        {"kind": "category_match", "column": "origin", "values": ["country/USA"]}
    ]
    assert lower(project(proposal, readings), readings) == lower(draft, readings)
    rows = {row["id"]: row for row in step_rows(plan)}
    assert "United States" in rows["usa"]["label"]


@pytest.mark.parametrize("totalled", [False, True], ids=["by-the-server", "by-the-draft"])
async def test_the_part_of_a_change_down_to_a_name_adds_up_every_body_it_fits(
    monkeypatch: pytest.MonkeyPatch, totalled: bool
) -> None:
    """Aid with and without the World Bank, and how much of the change is down to it, where
    the user picked two bodies for the name: the share takes the change in their total."""
    key = EntityKey(name="World Bank", role="donor")
    bodies = ("country/USA", "country/FRA")
    monkeypatch.setattr(pins, "left_out_picks", lambda *_: {key: bodies})
    change = {"op": "change_over", "from": "2018", "to": "2022", "change": "absolute"}
    bank = [{"id": "bank_total", "op": "aggregate", "of": "bank"}] if totalled else []
    draft, readings, proposal, plan = await _compiled_draft(
        "rank-donor-each-year-kenya",
        "spec_d8a6cf4",
        [
            {"id": "all", "op": "aggregate", "of": "oda", "ask": [0]},
            {"id": "rest", "op": "aggregate", "of": "oda", "ask": [1]}
            | {"without": [{"name": "World Bank", "role": "donor"}]},
            {"id": "bank", "op": "filter", "of": "oda", "keep": ["World Bank"]},
            *bank,
            {"id": "all_change", "of": "all", **change},
            {"id": "bank_change", "of": "bank_total" if totalled else "bank", **change},
            {"id": "part", "op": "share_of", "of": "bank_change", "per": "all_change"}
            | {"how": "share", "over": "none", "ask": [2]},
        ],
        AskedOutput(text="with"),
        AskedOutput(text="without", over=["donor"]),
        AskedOutput(text="down to the World Bank", over=["donor"]),
        resolved={"World Bank": _US_RESOLVED},
        nodes={key: bodies},
    )
    assert plan.workflow is not None
    args = {step.id: step.args for step in plan.workflow.steps}

    [kept] = args["bank"]["predicates"]
    [gone] = args["rest"]["leave_out"]
    assert kept["values"] == gone["values"] == list(bodies)
    change_read = plan.requirement("bank_change")
    assert isinstance(change_read, GrowthRequirement)
    assert change_read.input_id == "bank_total"
    assert args["bank_total"] == {"aggregation": "sum", "group_by": ["time_period"]}
    assert lower(project(proposal, readings), readings) == lower(draft, readings)
    # The card names the share by the user's word, and says who the word stands for.
    labelled = [
        LeftOutNode(name="World Bank", role="donor", ref=ref, label=label)
        for ref, label in zip(bodies, ("IBRD", "IDA"), strict=True)
    ]
    sources = [
        source.model_copy(update={"left_out_nodes": tuple(labelled)})
        for source in plan.workflow.sources
    ]
    workflow = plan.workflow.model_copy(update={"sources": sources})
    rows = {row["id"]: row for row in step_rows(plan.model_copy(update={"workflow": workflow}))}
    assert "World Bank" in rows["part"]["label"]
    assert rows["bank"]["description"].endswith("World Bank here is IBRD and IDA.")


@pytest.mark.parametrize(
    ("change", "totals"), [("absolute", ["kept_total"]), ("relative", [])], ids=["amounts", "rates"]
)
def test_only_amounts_kept_under_one_name_are_added_up(change: str, totals: list[str]) -> None:
    span = {"op": "change_over", "from": "2015", "to": "2020"}
    lowered = _by_id(
        [
            {"id": "all", "op": "aggregate", "of": "oda"},
            {"id": "all_change", "of": "all", "change": "absolute", **span},
            {"id": "each", "op": "aggregate", "of": "oda", "by": "donor"},
            {"id": "each_change", "of": "each", "change": change, **span},
            {"id": "kept", "op": "filter", "of": "each_change", "keep": ["Congo"]},
            {"id": "part", "op": "share_of", "of": "kept", "per": "all_change"}
            | {"how": "share", "over": "none", "ask": [0]},
        ],
        _oda_readings(nodes={EntityKey(name="Congo", role="donor"): _BOTH_CONGOS}),
    )

    assert [each for each in lowered if each.endswith("_total")] == totals
    assert lowered["part"]["numerator"]["input_id"] == (totals or ["kept"])[0]


def _with(parties: tuple[Party, ...], across: tuple[str, ...]) -> Readings:
    readings = _oda_readings()
    [(spec, reading)] = readings.readings.items()
    changed = dataclasses.replace(reading, parties=parties, across=across)
    return dataclasses.replace(readings, readings={spec: changed})


_EACH_AFRICAN = Party(name="Africa", role="recipient", members=True)


@pytest.mark.parametrize(
    ("parties", "across", "by", "stated"),
    [
        ((_EACH_AFRICAN,), ("donor",), "donor", "donor"),
        ((_EACH_AFRICAN,), ("donor",), "recipient", None),
        ((_EACH_AFRICAN, Party(name="G7", role="donor", members=True)), (), "donor", "donor"),
        ((_EACH_AFRICAN, Party(name="France", role="donor")), (), "recipient", None),
    ],
    ids=["open", "the-only-named", "two-named", "beside-one-party"],
)
def test_a_total_states_its_side_where_the_parties_named_would_not_give_it(
    parties: tuple[Party, ...], across: tuple[str, ...], by: str, stated: str | None
) -> None:
    lowered = _by_id(
        [{"id": "each", "op": "aggregate", "of": "oda", "by": by, "ask": [0]}],
        _with(parties, across),
    )

    assert lowered["each"].get("by") == stated
    assert lowered["each"]["group_by"] == ["entity", "period"]


def test_with_and_without_a_donor_is_one_plan_over_a_read_naming_no_donor() -> None:
    """Aid to many countries with and without the United States, its part of the change,
    each donor's share, and the donors that cut the most, all of the one read."""
    asks = [
        Ask(text="all"),
        Ask(text="without the US"),
        Ask(text="of the US", by=("donor",)),
        Ask(text="donors", by=("donor",)),
        Ask(text="shares", by=("donor",)),
    ]
    change = {"op": "change_over", "from": "2015", "to": "2024", "change": "absolute"}
    each = {"id": "each", "op": "aggregate", "of": "oda", "by": "donor"}
    steps = [
        {"id": "all", "op": "aggregate", "of": "oda"},
        {"id": "rest", "op": "aggregate", "of": "oda"}
        | {"without": [{"name": "United States", "role": "donor"}]},
        each,
        {"id": "usa", "op": "filter", "of": "each", "keep": ["United States"]},
        {"id": "all_change", "of": "all", "ask": [0], **change},
        {"id": "rest_change", "of": "rest", "ask": [1], **change},
        {"id": "usa_change", "of": "usa", "ask": [2], **change},
        {"id": "each_change", "of": "each", **change},
        {"id": "most", "op": "top_n", "of": "each_change", "by": "donor", "n": 5}
        | {"how": "lowest", "ask": [3]},
        {"id": "share", "op": "share_of", "of": "each", "per": "all", "how": "share"}
        | {"ask": [4]},
    ]
    readings = dataclasses.replace(_with((_EACH_AFRICAN,), ("donor",)), asks=tuple(asks))
    proposal = lower(Draft.model_validate({"steps": [_ODA, *steps]}), readings)

    plan = _admitted(proposal, "q", asks=[ask.text for ask in asks])

    share = plan.requirement("share")
    assert isinstance(share, ShareOfRequirement)
    assert share.axis == "donor"


def test_a_name_kept_of_an_open_side_states_the_node_the_user_picked() -> None:
    key = EntityKey(name="Congo", role="donor")
    steps = [{"id": "kept", "op": "filter", "of": "oda", "keep": ["Congo"], "ask": [0]}]

    [predicate] = _by_id(steps, _oda_readings(nodes={key: ("country/COD",)}))["kept"]["predicates"]

    assert predicate["members"] == [{"name": "Congo", "role": "donor", "dcid": "country/COD"}]


@pytest.mark.parametrize(
    ("across", "stated", "code"),
    [
        ((), {"without": [_FRANCE]}, "side_not_by_member"),
        (("donor",), {"without": [{"name": "Kenya", "role": "recipient"}]}, "side_not_by_member"),
        (("donor",), {"without": [_FRANCE], "how": "mean"}, "bad_value"),
    ],
    ids=["one-total", "another-side", "mean"],
)
def test_a_total_that_cannot_leave_a_member_out_is_a_problem(
    across: tuple[str, ...], stated: dict[str, Any], code: str
) -> None:
    readings = _oda_readings()
    [(spec, reading)] = readings.readings.items()
    readings = dataclasses.replace(
        readings, readings={spec: dataclasses.replace(reading, across=across)}
    )
    rest = {"id": "rest", "op": "aggregate", "of": "oda", "ask": [0], **stated}

    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": [_ODA, rest]}), readings)

    assert [(p.step, p.field, p.code) for p in raised.value.problems] == [("rest", "without", code)]


@pytest.mark.parametrize(
    ("task_id", "stated", "change_asks", "source", "reduction"),
    [
        ("growth-uk-oda-kenya", {}, [1], "yearly", "sum"),
        ("growth-uk-oda-kenya", {"picked": {"years": "mean"}}, [1], "yearly", "mean"),
        # The user's pick holds where a later draft states the sum it replaced.
        (
            "growth-uk-oda-kenya",
            {"how": "sum", "picked": {"years": "mean"}},
            [1],
            "yearly",
            "mean",
        ),
        ("growth-uk-oda-kenya", {"how": "mean"}, [1], "oda", "mean"),
        ("growth-uk-oda-kenya", {"how": "max"}, [1], "oda", "max"),
        # The change answers the same ask, and does not give the peak the total states.
        ("growth-uk-oda-kenya", {"how": "max"}, [0], "oda", "max"),
        ("rank-donor-each-year-kenya", {}, [1], "yearly", "sum"),
        ("rank-donor-each-year-kenya", {"how": "mean"}, [1], "oda", "mean"),
        # An ask about single years keeps the years, and the ask across them its total.
        ("growth-uk-oda-kenya", {}, [0, 2], "yearly", "sum"),
        ("growth-uk-oda-kenya", {"how": "mean"}, [0, 2], "oda", "mean"),
    ],
    ids=[
        "unstated",
        "picked",
        "picked-over-a-stated-sum",
        "mean",
        "max",
        "max-one-ask",
        "across-a-side",
        "mean-across-a-side",
        "beside-an-unmarked-ask",
        "mean-beside-an-unmarked-ask",
    ],
)
async def test_a_total_beside_its_change_puts_its_years_to_one_figure(
    task_id: str, stated: dict[str, Any], change_asks: list[int], source: str, reduction: str
) -> None:
    """A total a change reads answers its ask by one figure for its years: by the
    reduction it states, over the rows it reads itself, or by a sum of its years shown on
    the card as a choice, or the user's pick."""
    spec, window, over = {
        "growth-uk-oda-kenya": ("spec_059c40d", ("2015", "2022"), []),
        "rank-donor-each-year-kenya": ("spec_d8a6cf4", ("2018", "2022"), ["donor"]),
    }[task_id]
    asks = [("total ODA", True), ("its change", True), ("its change since 2015", False)]
    numbers = sorted({0, *change_asks})
    requirements, steps = await _lowered_and_compiled(
        task_id,
        spec,
        [
            {"id": "yearly", "op": "aggregate", "of": "oda", "ask": [0], **stated},
            {"id": "change", "op": "change_over", "of": "yearly"}
            | {"ask": [numbers.index(ask) for ask in change_asks]}
            | {"from": window[0], "to": window[1]},
        ],
        *(
            AskedOutput(text=asks[number][0], over=over, across_years=asks[number][1])
            for number in numbers
        ),
    )

    assert requirements["change"]["input_id"] == "yearly"
    assert steps["yearly"]["group_by"] == ["time_period"]
    figure = requirements["yearly_total"]
    assert (figure["input_id"], figure["reduction"]) == (source, reduction)
    assert ("decision_ids" in figure) is (source == "yearly")
    assert "time_period" not in steps["yearly_total"].get("group_by", [])


# What three recipients received from every donor.
_FROM_ALL = {"id": "all", "op": "read", "measure": "ODA", "across": ["donor"]} | {
    "who": [{"name": name, "role": "recipient"} for name in ("Kenya", "Uganda", "Tanzania")],
    "from": "2021",
    "to": "2021",
}


@pytest.mark.parametrize("over", ["donor", None])
async def test_a_share_naming_the_same_parties_on_both_sides_answers_each(
    over: str | None,
) -> None:
    """Official donors' ODA to three recipients over the ODA each of the three received
    from every donor is one share per recipient, which answers an ask by recipient."""
    requirements, steps = await _lowered_and_compiled(
        "quotient-keyed-oda-per-person-three",
        "spec_f1f8e7b",
        [
            _FROM_ALL,
            {"id": "total", "op": "aggregate", "of": "all", "by": "recipient"},
            {"id": "share", "op": "share_of", "of": "oda", "per": "total", "how": "share"}
            | {"ask": [0]}
            | ({"over": over} if over else {}),
        ],
        AskedOutput(text="official donors' share of ODA by recipient", by=["recipient"]),
    )

    share = requirements["share"]
    assert (share["axis"], share["denominator_scope"]) == ("recipient", "per_axis")
    assert steps["share"]["numerator_by"] == ["destination"]
    assert steps["share"]["denominator_by"] == {"destination": "destination"}


async def test_the_total_offered_for_a_side_read_whole_keeps_the_parties_both_sides_name() -> None:
    """A share of a read holding every donor's ODA to three recipients is answered with a
    fix that totals the donors for each recipient, which compiles as sent."""
    ask = AskedOutput(text="share of ODA by recipient", by=["recipient"], over=["donor"])
    share = {"id": "share", "op": "share_of", "of": "oda", "per": "all", "how": "share"}
    share |= {"over": "donor", "ask": [0]}
    task = ("quotient-keyed-oda-per-person-three", "spec_f1f8e7b")
    with pytest.raises(DraftError) as raised:
        await _lowered_and_compiled(*task, [_FROM_ALL, share], ask)
    [found] = raised.value.problems
    assert found.code == "side_read_whole"

    requirements, steps = await _lowered_and_compiled(*task, [_FROM_ALL, *found.fix], ask)

    assert requirements["share"]["axis"] == "recipient"
    assert "destination" in steps["all_total"]["group_by"]


_PART = {"id": "part", "op": "read", "spec": "spec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
_ALL = {"id": "all", "op": "read", "spec": "spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}
_US, _UK = Party(name="United States", role="donor"), Party(name="United Kingdom", role="donor")
_KENYA, _ETHIOPIA, _GHANA = (
    Party(name=name, role="recipient") for name in ("Kenya", "Ethiopia", "Ghana")
)
# A group read by member, the same group read as one total, and another group.
_AFRICANS, _ASIANS = (
    Party(name=name, role="recipient", members=True) for name in ("Africa", "Asia")
)
_AFRICA = Party(name="Africa", role="recipient")


@pytest.mark.parametrize(
    ("part", "whole", "steps", "sides", "over", "axis"),
    [
        ((_US, _KENYA, _ETHIOPIA), (_KENYA, _ETHIOPIA), [], ("part", "all"), "donor", "recipient"),
        # A total of every recipient is one figure: one combined share.
        (
            (_US, _KENYA, _ETHIOPIA),
            (_KENYA, _ETHIOPIA),
            [{"id": "total", "op": "aggregate", "of": "all"}],
            ("part", "total"),
            "donor",
            None,
        ),
        (
            (_US, _KENYA, _ETHIOPIA),
            (_KENYA, _ETHIOPIA),
            [{"id": "total", "op": "aggregate", "of": "part"}],
            ("total", "all"),
            "donor",
            None,
        ),
        # The two sides hold other parties, as read or as filtered.
        (
            (_US, _KENYA, _ETHIOPIA),
            (_KENYA, _ETHIOPIA, _GHANA),
            [],
            ("part", "all"),
            "donor",
            None,
        ),
        (
            (_US, _KENYA, _ETHIOPIA),
            (_KENYA, _ETHIOPIA),
            [{"id": "kept", "op": "filter", "of": "all", "keep": ["Kenya"]}],
            ("part", "kept"),
            "donor",
            None,
        ),
        ((_US, _KENYA), (_KENYA,), [], ("part", "all"), "donor", None),
        # An average is no whole a share can be of.
        (
            (_US, _KENYA, _ETHIOPIA),
            (_KENYA, _ETHIOPIA),
            [{"id": "mean", "op": "aggregate", "of": "all", "by": "recipient", "how": "mean"}],
            ("part", "mean"),
            "donor",
            None,
        ),
        # The share totals its denominator across the side both name.
        ((_US, _KENYA, _ETHIOPIA), (_KENYA, _ETHIOPIA), [], ("part", "all"), "recipient", None),
        # Two sides both name, with nothing saying which the share is of.
        (
            (_US, _UK, _KENYA, _ETHIOPIA),
            (_US, _UK, _KENYA, _ETHIOPIA),
            [],
            ("part", "all"),
            None,
            None,
        ),
        # The ask lists each recipient, so a group read by member is split.
        ((_US, _AFRICANS), (_AFRICANS,), [], ("part", "all"), "donor", "recipient"),
        ((_US, _AFRICA), (_AFRICA,), [], ("part", "all"), "donor", None),
        ((_US, _AFRICANS), (_AFRICA,), [], ("part", "all"), "donor", None),
        ((_US, _AFRICANS), (_ASIANS,), [], ("part", "all"), "donor", None),
    ],
    ids=[
        "same-parties",
        "denominator-totalled",
        "numerator-totalled",
        "other-parties",
        "filtered-to-one",
        "one-party",
        "of-an-average",
        "totalled-across-it",
        "two-sides",
        "same-group-by-member",
        "group-as-one-total",
        "group-by-member-on-one-side",
        "other-groups",
    ],
)
def test_a_share_is_keyed_by_the_one_side_both_reads_name_alike(
    part: tuple[Party, ...],
    whole: tuple[Party, ...],
    steps: list[dict[str, Any]],
    sides: tuple[str, str],
    over: str | None,
    axis: str | None,
) -> None:
    """A share answers each party on the one side where its two inputs still hold the same
    several parties, or the same group read by member, and is one share anywhere else."""
    readings = Readings(
        question="q",
        asks=(Ask(text="share", by=("recipient",)),),
        readings={
            read["spec"]: Reading(
                spec_id=read["spec"], text=read["id"], window=(2015, 2022), parties=parties
            )
            for read, parties in ((_PART, part), (_ALL, whole))
        },
    )
    share = {"id": "share", "op": "share_of", "of": sides[0], "per": sides[1], "how": "share"}
    share |= {"ask": [0]} | ({"over": over} if over else {})

    proposal = lower(Draft.model_validate({"steps": [_PART, _ALL, *steps, share]}), readings)

    lowered_share = _requirement(proposal, "share_of")
    assert lowered_share.get("axis") == axis
    assert lowered_share.get("denominator_scope") == (axis and "per_axis")


@pytest.mark.parametrize("over", [None, "donor"], ids=["over-unsaid", "over-donor"])
@pytest.mark.parametrize(
    ("group", "totals", "by", "axis"),
    [
        (True, None, (), None),
        (True, None, ("recipient",), "recipient"),
        (True, "recipient", (), "recipient"),
        (True, "recipient", ("recipient",), "recipient"),
        # Neither another side's total nor another side's breakdown splits the group.
        (True, "donor", (), None),
        (True, None, ("donor",), None),
        # Countries named one by one are split whatever the ask lists.
        (False, None, (), "recipient"),
    ],
    ids=[
        "raw",
        "raw-listed",
        "totalled",
        "totalled-listed",
        "totalled-by-donor",
        "donors-listed",
        "two-countries",
    ],
)
def test_a_share_of_a_group_is_split_only_where_the_program_or_an_ask_says(
    group: bool,
    totals: str | None,
    by: tuple[BreakdownWord, ...],
    axis: str | None,
    over: str | None,
) -> None:
    """The health share of US aid to Africa is one figure, though both reads hold Africa's
    members, unless both sides are totalled by recipient or the ask lists each."""
    parties = (_US, _AFRICANS) if group else (_US, _KENYA, _ETHIOPIA)
    readings = Readings(
        question="q",
        asks=(Ask(text="health share of US aid", by=by),),
        readings={
            read["spec"]: Reading(
                spec_id=read["spec"], text=read["id"], window=(2025, 2025), parties=parties
            )
            for read in (_PART, _ALL)
        },
    )
    each = [
        {"id": f"{read['id']}_each", "op": "aggregate", "of": read["id"], "by": totals}
        for read in (_PART, _ALL)
        if totals
    ]
    of, per = ("part_each", "all_each") if totals else ("part", "all")
    share = {"id": "share", "op": "share_of", "of": of, "per": per, "how": "share", "ask": [0]}
    share |= {"over": over} if over else {}

    proposal = lower(Draft.model_validate({"steps": [_PART, _ALL, *each, share]}), readings)

    assert _requirement(proposal, "share_of").get("axis") == axis
    if "donor" not in by:
        assert roles_not_kept(_admitted(proposal, "q", by=by)) == {}
    again = lower(project(proposal, readings), readings)
    assert again.evidence_requirements == proposal.evidence_requirements


def test_the_asks_lowering_reads_hold_the_breakdowns_the_brief_states() -> None:
    state = {
        ASKS_STATE_KEY: ["aid by recipient", "all aid"],
        ASK_BREAKDOWNS_STATE_KEY: [{"ask": 0, "by": ["recipient"]}, {"ask": 1, "over": ["donor"]}],
    }

    assert [ask.by for ask in Readings.from_state(state).asks] == [("recipient",), ()]


@pytest.mark.parametrize("across_years", [False, True], ids=["yearly", "across-years"])
@pytest.mark.parametrize("ranked", [False, True], ids=["listed", "ranked"])
def test_the_change_of_a_group_s_shares_answers_each_member(
    across_years: bool, ranked: bool
) -> None:
    """The change in the share one series takes of another, both read for each member of
    one group from every donor, answers an ask by recipient, one marked across years too."""
    question = "How did the health share of aid change for each African country?"
    readings = Readings(
        question=question,
        asks=(Ask(text=question, across_years=across_years),),
        readings={
            read["spec"]: Reading(
                spec_id=read["spec"],
                text=text,
                window=(2024, 2025),
                parties=(_AFRICANS,),
                across=("donor",),
            )
            for read, text in ((_PART, "health aid"), (_ALL, "aid"))
        },
    )
    steps: list[dict[str, Any]] = [
        _PART,
        _ALL,
        {"id": "part_each", "op": "aggregate", "of": "part", "by": "recipient"},
        {"id": "all_each", "op": "aggregate", "of": "all", "by": "recipient"},
        {"id": "share", "op": "share_of", "of": "part_each", "per": "all_each", "how": "share"},
        {"id": "change", "op": "change_over", "of": "share", "change": "absolute"}
        | {"from": "2024", "to": "2025"},
    ]
    if ranked:
        steps.append({"id": "top", "op": "top_n", "of": "change", "by": "recipient", "n": 5})
    steps[-1] = {**steps[-1], "ask": [0]}

    proposal = lower(Draft.model_validate({"steps": steps}), readings)

    assert _requirement(proposal, "share_of")["axis"] == "recipient"
    plan = _admitted(proposal, question, by=("recipient",), across_years=across_years)
    assert roles_not_kept(plan) == {}


def _two_sides(window: tuple[int, int], *asks: Ask, whole_across: tuple[str, ...] = ()) -> Readings:
    """Readings of one donor's flows to two recipients, and of what the two received."""
    return Readings(
        question="q",
        asks=asks,
        readings={
            read["spec"]: Reading(
                spec_id=read["spec"], text=read["id"], window=window, parties=parties, across=across
            )
            for read, parties, across in (
                (_PART, (_US, _KENYA, _ETHIOPIA), ()),
                (_ALL, (_KENYA, _ETHIOPIA), whole_across),
            )
        },
    )


_BY_RECIPIENT = [
    {"id": "part_each", "op": "aggregate", "of": "part", "by": "recipient"},
    {"id": "all_each", "op": "aggregate", "of": "all", "by": "recipient"},
]
_EACH_SHARE = {"id": "share", "op": "share_of", "of": "part_each", "per": "all_each"}
_EACH_SHARE |= {"how": "share"}
_SHARE_CHANGE = {"id": "change", "op": "change_over", "of": "share", "change": "absolute"}
_SHARE_CHANGE |= {"ask": [0]}


@pytest.mark.parametrize(
    ("steps", "whole", "by", "step", "said", "mended"),
    [
        (
            [
                *_BY_RECIPIENT,
                _EACH_SHARE,
                {"id": "mean", "op": "aggregate", "of": "share", "how": "mean", "ask": [0]},
            ],
            _AFRICANS,
            ("recipient",),
            "share",
            "mean puts its shares together",
            None,
        ),
        (
            [*_BY_RECIPIENT, _EACH_SHARE, _SHARE_CHANGE],
            _ASIANS,
            ("recipient",),
            "share",
            "do not hold the same recipient parties",
            None,
        ),
        (
            [
                {"id": "total", "op": "aggregate", "of": "part"},
                {"id": "change", "op": "change_over", "of": "total", "ask": [0]},
            ],
            _AFRICANS,
            ("recipient",),
            "total",
            "set its by to recipient",
            {"total": {"by": "recipient"}},
        ),
        (
            [
                {"id": "total", "op": "aggregate", "of": "part"},
                {"id": "change", "op": "change_over", "of": "total", "ask": [0]},
            ],
            _AFRICANS,
            ("donor",),
            "total",
            "set its by to donor",
            {"total": {"by": "donor"}},
        ),
        # `by` takes one side, so a total by another sums an open side away.
        (
            [
                {"id": "total", "op": "aggregate", "of": "part", "by": "recipient"},
                {"id": "change", "op": "change_over", "of": "total", "ask": [0]},
            ],
            _AFRICANS,
            ("recipient", "donor"),
            "total",
            "part keeps each donor",
            None,
        ),
        (
            [
                {"id": "total", "op": "aggregate", "of": "part"},
                {"id": "change", "op": "change_over", "of": "total", "ask": [0]},
            ],
            _AFRICANS,
            ("recipient", "donor"),
            "total",
            "loses recipient and donor at total.",
            None,
        ),
        # Of two outputs, the one that keeps the more sides is the one to change.
        (
            [
                {"id": "total", "op": "aggregate", "of": "part", "ask": [0]},
                {"id": "each", "op": "aggregate", "of": "part", "by": "recipient"},
                {"id": "kept", "op": "change_over", "of": "each", "ask": [0]},
            ],
            _AFRICANS,
            ("recipient", "donor"),
            "each",
            "loses donor at each",
            None,
        ),
    ],
    ids=[
        "averaged",
        "other-parties",
        "total-by-none",
        "total-by-none-of-an-open-side",
        "open-side",
        "two-sides",
        "two-outputs",
    ],
)
def test_a_dropped_side_is_said_with_the_step_that_lost_it_and_why(
    steps: list[dict[str, Any]],
    whole: Party,
    by: tuple[BreakdownWord, ...],
    step: str,
    said: str,
    mended: dict[str, dict[str, Any]] | None,
) -> None:
    """The refusal names the ask, the side and the step, gives a share the reason lowering
    left it unkeyed, and offers an edit only where the draft holding it is admitted."""
    readings = Readings(
        question="q",
        asks=(Ask(text="q"),),
        readings={
            read["spec"]: Reading(
                spec_id=read["spec"],
                text=read["id"],
                window=(2024, 2025),
                parties=(party,),
                across=("donor",),
            )
            for read, party in ((_PART, _AFRICANS), (_ALL, whole))
        },
    )
    reads = [_PART, _ALL] if any(s["id"] == "share" for s in steps) else [_PART]

    def drafted(steps: list[dict[str, Any]]) -> tuple[Draft, Lowered]:
        draft = Draft.model_validate({"steps": [*reads, *steps]})
        return draft, lowered(draft, readings)

    draft, found = drafted(steps)
    with pytest.raises(ValidationError) as refused:
        _admitted(found.proposal, "q", by=by)
    [cause] = [error["ctx"]["error"] for error in refused.value.errors()]

    [problem] = admission_problems(
        _ask_role_dropped(cause),
        proposal_arguments(found.proposal),
        tuple(each.id for each in draft.steps),
        unkeyed=found.unkeyed,
    )

    assert (problem["step"], problem["code"]) == (step, "ask_role_dropped")
    assert problem["say"].startswith("Ask 0 loses ") and said in problem["say"]
    assert ("set its by" in problem["say"]) is (mended is not None)
    assert len(problem["say"]) < SAY_CHARS
    if mended is not None:
        _, again = drafted([each | mended.get(each["id"], {}) for each in steps])
        assert roles_not_kept(_admitted(again.proposal, "q", by=by)) == {}


@pytest.mark.parametrize("parties", [(_AFRICANS,), (_KENYA, _ETHIOPIA)], ids=["group", "two"])
def test_a_share_of_each_party_s_totals_over_years_answers_each(parties: tuple[Party, ...]) -> None:
    """Each side is one figure a party over the years, so an ask across years adds no shares."""
    readings = Readings(
        question="q",
        asks=(Ask(text="q", across_years=True),),
        readings={
            read["spec"]: Reading(
                spec_id=read["spec"], text=read["id"], window=(2024, 2025), parties=parties
            )
            for read in (_PART, _ALL)
        },
    )
    steps = [_PART, _ALL, *_BY_RECIPIENT, _EACH_SHARE | {"ask": [0]}]

    proposal = lower(Draft.model_validate({"steps": steps}), readings)

    assert _requirement(proposal, "share_of")["axis"] == "recipient"
    plan = _admitted(proposal, "q", by=("recipient",), across_years=True)
    assert roles_not_kept(plan) == {}


def test_a_share_answering_a_marked_ask_beside_its_change_is_told_to_leave_it() -> None:
    """The change of a share answers an ask across years, so the share takes the ask off."""
    readings = _two_sides((2024, 2025), Ask(text="q", across_years=True))
    share = {"id": "share", "op": "share_of", "of": "part", "per": "all", "how": "share"}
    draft = Draft.model_validate({"steps": [_PART, _ALL, share | {"ask": [0]}, _SHARE_CHANGE]})

    found = lowered(draft, readings)

    assert "take ask 0 off share" in found.unkeyed["share"]["recipient"]
    mended = Draft.model_validate({"steps": [_PART, _ALL, share, _SHARE_CHANGE]})
    assert _requirement(lower(mended, readings), "share_of")["axis"] == "recipient"


@pytest.mark.parametrize(
    ("window", "across_years", "after", "axis"),
    [
        ((2015, 2022), True, None, None),
        ((2015, 2022), True, {"op": "top_n", "by": "recipient", "n": 1}, None),
        ((2015, 2022), False, {"op": "top_n", "by": "recipient", "n": 1}, None),
        ((2022, 2022), False, {"op": "top_n", "by": "recipient", "n": 1}, "recipient"),
        ((2022, 2022), False, {"op": "aggregate"}, None),
        ((2022, 2022), False, {"op": "aggregate", "how": "mean"}, None),
        ((2022, 2022), True, None, "recipient"),
        ((2015, 2022), True, {"op": "change_over"}, "recipient"),
    ],
    ids=[
        "years-added",
        "ranked-over-marked-years",
        "ranked-over-years",
        "ranked-in-one-year",
        "added-across-parties",
        "averaged-across-parties",
        "one-year",
        "compared-over-marked-years",
    ],
)
def test_a_share_that_would_be_added_up_takes_no_key(
    window: tuple[int, int], across_years: bool, after: dict[str, Any] | None, axis: str | None
) -> None:
    """A share of the parties both sides name is keyed by them unless its years, or its
    parties, are put together after it. The unkeyed share of several is refused."""
    share = {"id": "share", "op": "share_of", "of": "part", "per": "all", "how": "share"}
    share |= {"over": "donor"}
    last = [share, {"id": "last", "of": "share", **after}] if after else [share]
    last[-1] = {**last[-1], "ask": [0]}
    draft = Draft.model_validate({"steps": [_PART, _ALL, *last]})

    proposal = lower(draft, _two_sides(window, Ask(text="share", across_years=across_years)))

    assert _requirement(proposal, "share_of").get("axis") == axis


@pytest.mark.parametrize(
    "steps",
    [
        [
            {"id": "total", "op": "aggregate", "of": "part"},
            {"id": "whole", "op": "aggregate", "of": "all"},
            {"id": "share", "op": "share_of", "of": "total", "per": "whole", "how": "share"}
            | {"ask": [0]},
            {"id": "later", "op": "change_over", "of": "share", "ask": [1]},
        ],
        [
            {"id": "total", "op": "aggregate", "of": "part", "how": "mean"},
            {"id": "whole", "op": "aggregate", "of": "all"},
            {"id": "share", "op": "share_of", "of": "total", "per": "whole", "how": "share"},
            {"id": "later", "op": "change_over", "of": "share", "ask": [0]},
        ],
        [
            {"id": "share", "op": "share_of", "of": "part", "per": "all", "how": "share"},
            {"id": "total", "op": "aggregate", "of": "share", "ask": [0]},
        ],
    ],
    ids=["share-that-a-change-reads", "share-of-an-average", "total-of-a-share"],
)
def test_a_change_keeps_no_years_of_a_total_that_would_mislead_beside_it(
    steps: list[dict[str, Any]],
) -> None:
    """A total a change reads stays one figure where one step needs its years for a change and
    one figure for its ask, or where keeping them would leave yearly shares to add up or a
    share of an average, and the change of one figure is a problem."""
    change = {"id": "change", "op": "change_over", "of": "total", "ask": [1]}
    draft = Draft.model_validate({"steps": [_PART, _ALL, *steps, change]})
    asks = (Ask(text="share", across_years=True), Ask(text="change", across_years=True))

    with pytest.raises(DraftError) as raised:
        lower(draft, _two_sides((2015, 2022), *asks))

    assert {p.code for p in raised.value.problems} == {"years_unknown"}


@pytest.mark.parametrize(
    ("reader", "marked"),
    [
        ({"op": "compare", "with": "whole"}, True),
        ({"op": "share_of", "per": "whole", "how": "share"}, True),
        ({"op": "filter", "keep": [">0"]}, True),
        ({"op": "compare", "with": "whole"}, False),
    ],
    ids=["difference", "share", "filter", "unmarked"],
)
def test_a_total_over_years_stands_beside_the_yearly_total_a_change_reads(
    reader: dict[str, Any], marked: bool
) -> None:
    """Where one step compares a total's years and another gives one figure over them, the
    change keeps the yearly total and the other step reads a sum over the years. The part
    answering either ask alone is the one the whole draft lowers to."""
    steps = [
        {"id": "total", "op": "aggregate", "of": "part"},
        {"id": "whole", "op": "aggregate", "of": "all"},
        {"id": "figure", "of": "total", "ask": [0], **reader},
        {"id": "change", "op": "change_over", "of": "total", "ask": [1]},
    ]
    draft = Draft.model_validate({"steps": [_PART, _ALL, *steps]})
    asks = [Ask(text=text, across_years=marked) for text in ("figure", "change")]
    readings = _two_sides((2015, 2022), *asks)

    held = {r["id"]: r for r in lower(draft, readings).evidence_requirements}

    assert held["change"]["input_id"] == "total"
    assert "period" in held["total"]["group_by"]
    assert ("total_total" in held) is marked
    if marked:
        assert "total_total" in requirement_inputs(held["figure"])
        assert "period" not in held["total_total"]["group_by"]
    for ask in (0, 1):
        part = lowered_for(draft, readings, {ask}).proposal
        assert all(held[r["id"]] == r for r in part.evidence_requirements)
        assert [answer["ask"] for answer in part.answered] == [ask]
        assert ("change" in {r["id"] for r in part.evidence_requirements}) is (ask == 1)


@pytest.mark.parametrize(
    ("step", "by"),
    [
        ({"op": "share_of", "per": "all", "how": "share"}, "recipient"),
        ({"op": "compare", "with": "all"}, None),
        ({"op": "compare", "with": "all", "how": "sum"}, None),
    ],
    ids=["share", "difference", "sum"],
)
def test_only_a_share_s_total_of_a_side_keeps_the_parties_apart(
    step: dict[str, Any], by: str | None
) -> None:
    """The total offered for a side read whole is one figure per year, save for a share,
    which answers each of the parties both its sides name."""
    draft = Draft.model_validate(
        {"steps": [_PART, _ALL, {"id": "last", "of": "part", "ask": [0], **step}]}
    )

    with pytest.raises(DraftError) as raised:
        lower(draft, _two_sides((2022, 2022), Ask(text="q"), whole_across=("donor",)))

    [found] = raised.value.problems
    assert found.code == "side_read_whole"
    expected = {"id": "all_total", "op": "aggregate", "of": "all"} | ({"by": by} if by else {})
    assert found.fix[0] == expected


def test_an_average_across_years_keeps_its_entity() -> None:
    """The S6 Ghana draft: an aggregate with no `by` over a read of one party."""
    reading = _one_reading(window=(2015, 2022), parties=(Party(name="Ghana"),))
    readings = Readings(
        question="q",
        asks=(Ask(text="average GDP", across_years=True),),
        readings={"spec_11111111111111111111111111111111": reading},
    )
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec="spec_11111111111111111111111111111111"),
            Step(id="avg", op="aggregate", of="gdp", how="mean", ask=(0,)),
        )
    )
    average = lower(draft, readings).evidence_requirements[1]
    assert (average["reduction"], average["group_by"]) == ("mean", ["entity"])


@pytest.mark.parametrize(("how", "reduction"), [("average", "mean"), ("total", "sum")])
def test_an_aggregate_takes_average_and_total(how: str, reduction: str) -> None:
    reading = _one_reading(window=(2015, 2022), parties=(Party(name="Ghana"),))
    readings = Readings(question="q", readings={"spec_11111111111111111111111111111111": reading})
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec="spec_11111111111111111111111111111111"),
            Step(id="avg", op="aggregate", of="gdp", how=how, ask=(0,)),
        )
    )
    assert lower(draft, readings).evidence_requirements[1]["reduction"] == reduction


def test_reads_sent_apart_are_the_draft_s_first_steps() -> None:
    """The `plan` tool sends reads under `reads`, which a draft holds before the steps
    computed from them, a read whether or not it states its op; `wire_form` writes a
    draft back in that shape."""
    flat = Draft.model_validate({"steps": [_ODA, _TOP]})
    reads = {key: value for key, value in _ODA.items() if key != "op"}

    apart = Draft.model_validate({"reads": [reads], "steps": [_TOP]})

    assert apart == flat
    assert wire_form(apart) == {"reads": [reads], "steps": [_TOP]}
    assert Draft.model_validate(wire_form(apart)) == flat
    assert lower(apart, _oda_readings()) == lower(flat, _oda_readings())
    # `reads` sent as null is no reads.
    assert Draft.model_validate({"reads": None, "steps": [_ODA, _TOP]}) == flat


@pytest.mark.parametrize(
    ("declined", "problems"),
    [([0], [("", "declined", "field_missing")]), ([0, 1], [])],
    ids=["one-of-two-asks", "every-ask"],
)
def test_a_draft_of_declines_alone_declines_every_ask(
    declined: list[int], problems: list[tuple[str, str, str]]
) -> None:
    """A draft with no steps is a plan declining every ask; one leaving an ask
    undeclined is a problem, since no step answers that ask."""
    draft = Draft.model_validate(
        {"steps": [], "declined": [{"ask": ask, "why": "no data"} for ask in declined]}
    )

    if problems:
        with pytest.raises(DraftError) as raised:
            lower(draft, _oda_readings())
        assert [(p.step, p.field, p.code) for p in raised.value.problems] == problems
    else:
        proposal = lower(draft, _oda_readings())
        assert proposal.evidence_requirements == ()
        assert [d["ask_ref"] for d in proposal.declined] == declined


# The first drafts of two recorded runs whose two-sided step takes a read of every
# donor as one side: a difference of two sector reads, and a share of the whole.
_OPEN_TWICE = {"id": "oda_2", "op": "read", "spec": "spec_00000000000000000000000000000000"}


_GDP_TOTAL = [
    {
        "id": "gdp",
        "op": "read",
        "measure": "GDP",
        "who": [{"name": "Kenya", "role": "country"}],
        "from": "2015",
        "to": "2024",
    },
    {"id": "gdp_sum", "op": "aggregate", "of": "gdp", "over": "years", "ask": [1]},
]


@pytest.mark.parametrize(
    ("before", "step", "totals", "fields"),
    [
        (
            [_OPEN_TWICE],
            {"id": "gap", "op": "compare", "of": "oda", "with": "oda_2", "how": "difference"},
            ["oda", "oda_2"],
            {"of": "oda_total", "with": "oda_2_total"},
        ),
        (
            [_OPEN_TWICE],
            {"id": "part", "op": "share_of", "of": "oda", "per": "oda_2", "how": "share"},
            ["oda", "oda_2"],
            {"of": "oda_total", "per": "oda_2_total"},
        ),
        # Both sides one read: one total, which both take.
        (
            [],
            {"id": "part", "op": "share_of", "of": "oda", "per": "oda", "how": "share"},
            ["oda"],
            {"of": "oda_total", "per": "oda_total"},
        ),
        # A side the server totals over its years for each party (`same_years`), as
        # the other side is one figure per party, still reads every donor.
        (
            _GDP_TOTAL,
            {"id": "gap", "op": "compare", "of": "oda", "with": "gdp_sum", "how": "difference"},
            ["oda"],
            {"of": "oda_total"},
        ),
    ],
    ids=["compare", "share_of", "one-read-both-sides", "totalled-over-years"],
)
def test_a_side_reading_every_member_whole_is_a_problem_its_fix_totals(
    before: list[dict[str, Any]], step: dict[str, Any], totals: list[str], fields: dict[str, str]
) -> None:
    draft = Draft.model_validate({"steps": [_ODA, *before, {**step, "ask": [0]}]})

    with pytest.raises(DraftError) as raised:
        lower(draft, _oda_readings())

    (found,) = raised.value.problems
    assert (found.step, found.code) == (step["id"], "side_read_whole")
    *added, fixed = found.fix
    assert added == [{"id": f"{ref}_total", "op": "aggregate", "of": ref} for ref in totals]
    assert fixed == {**step, "ask": [0], **fields}
    lower(Draft.model_validate({"steps": [_ODA, *before, *added, fixed]}), _oda_readings())


_GDP_SPEC = "spec_11111111111111111111111111111111"
_GDP_2_SPEC = "spec_22222222222222222222222222222222"
_WORLD_SPEC = "spec_33333333333333333333333333333333"
_GDP = {"id": "gdp", "op": "read", "spec": _GDP_SPEC}
_GDP_2 = {"id": "gdp_2", "op": "read", "spec": _GDP_2_SPEC}
_WORLD_GDP = {"id": "world", "op": "read", "spec": _WORLD_SPEC}


def _place_readings(*, oda_across: tuple[str, ...] = ("donor",)) -> Readings:
    """`_oda_readings`, its ODA read across `oda_across`, beside two readings of
    every country and one of the World alone, over the same years."""
    readings = _oda_readings()
    oda = dataclasses.replace(readings.readings[_ODA["spec"]], across=oda_across)
    countries = {
        spec: Reading(spec_id=spec, text="GDP", window=(2015, 2024), across=("country",))
        for spec in (_GDP_SPEC, _GDP_2_SPEC)
    }
    world = Reading(
        spec_id=_WORLD_SPEC, text="World GDP", window=(2015, 2024), parties=(Party(name="World"),)
    )
    return dataclasses.replace(
        readings, readings={_ODA["spec"]: oda, **countries, _WORLD_SPEC: world}
    )


def _requirement(proposal: Proposal, kind: str) -> dict[str, Any]:
    (found,) = (r for r in proposal.evidence_requirements if r["kind"] == kind)
    return found


@pytest.mark.parametrize(
    ("before", "step", "kind", "keys"),
    [
        # The three drafts of `test_a_side_reading_every_member_whole_is_a_problem_its_fix_totals`
        # over the place axis: a share of two reads matches country to country, and a
        # share of one read is each country's share of its total.
        (
            [_GDP, _GDP_2],
            {"id": "part", "op": "share_of", "of": "gdp", "per": "gdp_2", "how": "share"},
            "share_of",
            {"axis": "country", "denominator_scope": "per_axis"},
        ),
        (
            [_GDP],
            {"id": "part", "op": "share_of", "of": "gdp", "per": "gdp", "how": "share"},
            "share_of",
            {"axis": "country", "denominator_scope": "pooled"},
        ),
        # A share of the ten largest over their own read, as rank-france's top_10_shares:
        # each one's share of the total of every country.
        (
            [_GDP, {"id": "top", "op": "top_n", "of": "gdp", "by": "country", "n": 10}],
            {"id": "part", "op": "share_of", "of": "top", "per": "gdp", "how": "share"},
            "share_of",
            {"axis": "country", "denominator_scope": "pooled"},
        ),
        # Each donor's ODA over each country's GDP.
        (
            [_GDP],
            {"id": "part", "op": "share_of", "of": "oda", "per": "gdp", "how": "ratio"},
            "quotient_of",
            {"axis": "donor", "denominator_axis": "country"},
        ),
        (
            [_GDP, _GDP_2],
            {"id": "part", "op": "share_of", "of": "gdp", "per": "gdp_2", "how": "ratio"},
            "quotient_of",
            {"axis": "country", "denominator_axis": "country"},
        ),
        # Every country over the one World figure.
        (
            [_GDP, _WORLD_GDP],
            {"id": "part", "op": "share_of", "of": "gdp", "per": "world", "how": "ratio"},
            "quotient_of",
            {"axis": "country"},
        ),
        (
            [_GDP, _WORLD_GDP],
            {"id": "part", "op": "share_of", "of": "gdp", "per": "world", "how": "share"},
            "share_of",
            {"axis": "country", "denominator_scope": "pooled"},
        ),
    ],
    ids=[
        "share-two-reads",
        "share-one-read",
        "share-of-its-top-n",
        "donor-over-country",
        "country-over-country",
        "quotient-over-one-figure",
        "share-of-one-figure",
    ],
)
def test_a_step_over_every_country_answers_per_member(
    before: list[dict[str, Any]], step: dict[str, Any], kind: str, keys: dict[str, str]
) -> None:
    """A share or quotient whose numerator reads every country, or whose denominator
    does, answers member by member: on the numerator's side, matched to the
    denominator's or over its one figure. A share over every member's total states
    that total as the card's choice. Admission takes each plan."""
    draft = Draft.model_validate({"steps": [_ODA, *before, {**step, "ask": [0]}]})

    proposal = lower(draft, _place_readings())

    found = _requirement(proposal, kind)
    keyed = ("axis", "denominator_axis", "denominator_scope")
    assert {field: found[field] for field in keyed if field in found} == keys
    if keys.get("denominator_scope") == "pooled":
        (decision,) = proposal.decisions
        assert found["decision_ids"] == [decision["slot"]]
        assert decision["chosen"] == "pooled"
    _admitted(proposal, "q")


@pytest.mark.parametrize(
    ("before", "step", "oda_across", "ratio"),
    [
        # Two reads of every country cannot be paired member by member, and their
        # totals answer another question.
        (
            [_GDP, _GDP_2],
            {"id": "gap", "op": "compare", "of": "gdp", "with": "gdp_2", "how": "difference"},
            ("donor",),
            False,
        ),
        # A part is a share of a whole on its own side; a ratio divides member by member.
        (
            [_GDP],
            {"id": "part", "op": "share_of", "of": "oda", "per": "gdp", "how": "share"},
            ("donor",),
            True,
        ),
        # A numerator open on two sides names no one side to answer on.
        (
            [_GDP],
            {"id": "part", "op": "share_of", "of": "oda", "per": "gdp", "how": "ratio"},
            ("donor", "recipient"),
            False,
        ),
        # A quotient divides by each member of the place side, never of a flow side.
        (
            [_GDP],
            {"id": "part", "op": "share_of", "of": "gdp", "per": "oda", "how": "ratio"},
            ("donor",),
            False,
        ),
    ],
    ids=["compare-two-reads", "share-of-another-side", "two-open-sides", "country-over-donor"],
)
def test_a_step_over_every_country_it_cannot_key_is_a_problem_with_no_fix(
    before: list[dict[str, Any]], step: dict[str, Any], oda_across: tuple[str, ...], ratio: bool
) -> None:
    """A two-sided step over every country that cannot answer per member is refused
    with no fix: totalling its sides would answer another question. A share a ratio
    answers member by member names that ratio."""
    draft = Draft.model_validate({"steps": [_ODA, *before, {**step, "ask": [0]}]})

    with pytest.raises(DraftError) as raised:
        lower(draft, _place_readings(oda_across=oda_across))

    (found,) = raised.value.problems
    assert (found.step, found.code, found.fix) == (step["id"], "side_read_whole", ())
    assert ("how=ratio" in found.say) is ratio


def test_a_total_of_every_country_over_one_figure_stays_one_figure() -> None:
    """An aggregate of a read of every country sums the countries away, so a ratio of
    it over the World figure is one figure, keyed on no side."""
    draft = Draft.model_validate(
        {
            "steps": [
                _ODA,
                _GDP,
                _WORLD_GDP,
                {"id": "gdp_total", "op": "aggregate", "of": "gdp"},
                {
                    "id": "part",
                    "op": "share_of",
                    "of": "gdp_total",
                    "per": "world",
                    "how": "ratio",
                    "ask": [0],
                },
            ]
        }
    )

    proposal = lower(draft, _place_readings())

    found = _requirement(proposal, "quotient_of")
    assert "axis" not in found
    assert "denominator_axis" not in found
    _admitted(proposal, "q")


# Steps between a keyed quotient and a ranking of it that keep its per-unit figures.
# Admission refuses a rank over the last two for other reasons: an aggregate grouping
# by entity sums the open countries away, and a rank over a limited rank ranks
# neither the named members nor every member.
@pytest.mark.parametrize(
    ("between", "admits"),
    [
        pytest.param([], True, id="the-quotient"),
        pytest.param(
            [{"id": "grown", "op": "change_over", "of": "per", "change": "absolute"}],
            True,
            id="its-absolute-change",
        ),
        pytest.param(
            [{"id": "ordered", "op": "top_n", "of": "per", "by": "country", "n": 0}],
            True,
            id="its-unlimited-rank",
        ),
        pytest.param(
            [{"id": "mean", "op": "aggregate", "of": "per", "by": "country", "how": "mean"}],
            False,
            id="its-aggregate",
        ),
        pytest.param(
            [
                {
                    "id": "first",
                    "op": "top_n",
                    "of": "per",
                    "by": "country",
                    "n": 20,
                    "per_period": True,
                }
            ],
            False,
            id="its-limited-per-period-rank",
        ),
    ],
)
def test_a_rank_over_a_keyed_quotient_ranks_its_countries(
    between: list[dict[str, Any]], admits: bool
) -> None:
    """A top-n over a quotient matched country to country, or over a step keeping its
    unit, ranks the quotient's countries by their mean, since per-person figures add up
    to no per-person figure."""
    ranked = between[-1]["id"] if between else "per"
    draft = Draft.model_validate(
        {
            "steps": [
                _ODA,
                _GDP,
                _GDP_2,
                {"id": "per", "op": "share_of", "of": "gdp", "per": "gdp_2", "how": "ratio"},
                *between,
                {"id": "top", "op": "top_n", "of": ranked, "by": "country", "n": 10, "ask": [0]},
            ]
        }
    )

    proposal = lower(draft, _place_readings())

    quotient = _requirement(proposal, "quotient_of")
    rank = next(r for r in proposal.evidence_requirements if r["id"] == "top")
    assert (quotient["axis"], quotient["denominator_axis"]) == ("country", "country")
    assert (rank["axis"], rank["reduction"]) == ("country", "mean")
    if admits:
        _admitted(proposal, "q")


def test_a_filter_keeping_a_party_no_read_names_is_a_problem() -> None:
    """A filter keeps a party by the name a read under it states, or as a member of a side
    its input holds open: over a total of that side it keeps neither."""
    kept = {"id": "kept", "op": "filter", "of": "oda", "ask": [0]}
    total = {"id": "total", "op": "aggregate", "of": "oda"}
    donor = {**kept, "of": "total", "keep": ["Saudi Arabia"]}

    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": [_ODA, total, donor]}), _oda_readings())
    named = lower(
        Draft.model_validate({"steps": [_ODA, {**kept, "keep": ["Kenya"]}]}), _oda_readings()
    )
    assert named.evidence_requirements[-1]["predicates"][0]["kind"] == "entity_in"

    (found,) = raised.value.problems
    assert (found.step, found.field, found.code, found.fix) == (
        "kept",
        "keep",
        "unnamed_member",
        (),
    )
    assert "keep them in a filter of oda" in found.say


_BY_SECTOR = {"id": "oda_by_sector", "op": "aggregate", "of": "oda", "by": "sector"}
_KEPT = {"id": "kept", "op": "filter", "keep": ["Health"], "ask": [0]}
_READER = {"id": "change", "op": "change_over", "of": "kept", "change": "absolute"}


def _sector_readings() -> Readings:
    """`_oda_readings` with its reading open by sector, listing health among its sectors
    as a spec block labels them."""
    readings = _oda_readings()
    reading = dataclasses.replace(
        readings.readings[_ODA["spec"]], sector=True, sectors=("education", "health")
    )
    return dataclasses.replace(readings, readings={_ODA["spec"]: reading})


@pytest.mark.parametrize(
    ("steps", "fix"),
    [
        # A total by sector the draft lacks: added in the filter's place, answering
        # its ask, and the step reading the filter pointed at it.
        (
            [{**_KEPT, "of": "oda"}, _READER],
            [{**_BY_SECTOR, "ask": [0]}, {**_READER, "of": "oda_by_sector"}],
        ),
        # One the draft holds before the filter: the filter's ask moves to it.
        ([_BY_SECTOR, {**_KEPT, "of": "oda"}], [{**_BY_SECTOR, "ask": [0]}]),
        # One the draft holds after a step reading the filter: a new total, which
        # that step can read.
        (
            [
                {**_KEPT, "of": "oda"},
                {**_READER, "ask": [0]},
                {**_BY_SECTOR, "ask": [1]},
            ],
            [
                {**_BY_SECTOR, "id": "oda_by_sector_", "ask": [0]},
                {**_READER, "of": "oda_by_sector_", "ask": [0]},
            ],
        ),
        # An id the draft already uses for another step: the total takes a free one.
        (
            [{"id": "oda_by_sector", "op": "aggregate", "of": "oda"}, {**_KEPT, "of": "oda"}],
            [{**_BY_SECTOR, "id": "oda_by_sector_", "ask": [0]}],
        ),
    ],
    ids=["added", "held-before", "held-after-a-reader", "id-taken"],
)
def test_a_filter_keeping_a_sector_of_its_read_is_replaced_by_a_total_by_sector(
    steps: list[dict[str, Any]], fix: list[dict[str, Any]]
) -> None:
    """A sector's code is no party a filter keeps. A filter reading a read open by
    sector, keeping sectors its reading lists, is replaced by that read totalled by
    sector, and the draft sent back with the fix in the filter's place lowers."""
    readings = _sector_readings()

    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": [_ODA, *steps]}), readings)

    (found,) = raised.value.problems
    assert (found.step, found.field, found.code) == ("kept", "keep", "unnamed_member")
    assert list(found.fix) == fix
    fixes = {step["id"]: step for step in fix}
    sent: list[dict[str, Any]] = []
    for step in [_ODA, *steps]:
        if step["id"] == "kept":
            sent += [f for f in fix if f["id"] not in {s["id"] for s in steps}]
        else:
            sent.append(fixes.get(step["id"], step))
    lower(Draft.model_validate({"steps": sent}), readings)


@pytest.mark.parametrize(
    ("steps", "said"),
    [
        (
            [
                {"id": "shares", "op": "share_of_total", "of": "oda", "over": "sector"},
                {**_KEPT, "of": "shares"},
            ],
            "total oda by sector before the steps that read it",
        ),
        (
            [
                {"id": "chg", "op": "change_over", "of": "oda", "change": "absolute"},
                {**_KEPT, "of": "chg"},
            ],
            "total oda by sector before the steps that read it",
        ),
        (
            [{**_BY_SECTOR, "id": "tot", "over": "years"}, {**_KEPT, "of": "tot"}],
            "total oda by sector before the steps that read it",
        ),
        (
            [
                {"id": "all", "op": "aggregate", "of": "oda"},
                {**_KEPT, "of": "all", "keep": ["Saudi Arabia"]},
            ],
            "keep them in a filter of oda",
        ),
        # A sector the reading's list does not hold: what to do, and no fix.
        ([{**_KEPT, "of": "oda", "keep": ["Health", "Mining"]}], "total by sector instead"),
    ],
    ids=[
        "share-of-total-between",
        "change-between",
        "total-over-years-between",
        "donor",
        "unlisted",
    ],
)
def test_a_filter_keeping_an_unnamed_member_otherwise_is_told_what_to_do(
    steps: list[dict[str, Any]], said: str
) -> None:
    """Over a computed step, or keeping a name that is not a sector the reading lists,
    the problem says what to do and offers no fix, which would replace the steps the
    filter reads or answer a party's ask with every sector."""
    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": [_ODA, *steps]}), _sector_readings())

    (found,) = [p for p in raised.value.problems if p.code == "unnamed_member"]
    assert (found.step, found.fix) == ("kept", ())
    assert said in found.say


def test_a_read_of_a_measure_naming_no_party_is_a_problem() -> None:
    """A read of a measure names who it is about, or the sides it reads member by
    member; sector is no party."""
    read = {"id": "health", "op": "read", "measure": "ODA for health", "from": "2015", "to": "2024"}

    for stated in ({}, {"across": ["sector"]}):
        with pytest.raises(DraftError) as raised:
            lower(
                Draft.model_validate({"steps": [{**read, **stated, "ask": [0]}]}), _oda_readings()
            )
        assert [(p.step, p.code) for p in raised.value.problems] == [("health", "field_missing")]
    lower(
        Draft.model_validate({"steps": [{**read, "across": ["donor"], "ask": [0]}]}),
        _oda_readings(),
    )


@pytest.mark.parametrize("word", ["country", "Country", "COUNTRY"])
def test_a_filter_keeps_a_place_level_in_any_case(word: str) -> None:
    """The S6 rank-us draft: `keep: ["country"]` over a read holding recipients open."""
    reading = _one_reading(
        window=(2023, 2023),
        parties=(Party(name="United States", role="donor"),),
        across=("recipient",),
    )
    readings = Readings(question="q", readings={"spec_11111111111111111111111111111111": reading})
    draft = Draft.model_validate(
        {
            "steps": [
                {"id": "oda", "op": "read", "spec": "spec_11111111111111111111111111111111"},
                {"id": "countries", "op": "filter", "of": "oda", "keep": [word]},
                {"op": "top_n", "of": "countries", "by": "recipient", "n": 10, "ask": [0]},
            ]
        }
    )
    lowered = lower(draft, readings)
    assert lowered.evidence_requirements[1]["predicates"] == [
        {"kind": "place_level", "level": "Country", "role": "recipient", "strict": True}
    ]
    assert lowered.evidence_requirements[2]["id"] == "step_3"


def test_a_step_with_no_id_is_numbered_apart_from_named_steps() -> None:
    draft = Draft.model_validate(
        {
            "steps": [
                {"id": "step_2", "op": "read", "spec": "spec_11111111111111111111111111111111"},
                {"op": "aggregate", "of": "step_2"},
            ]
        }
    )
    assert [step.id for step in draft.steps] == ["step_2", "step_2_"]


_FRANCE_SECTORS = (
    {"id": "oda", "op": "read", "spec": "spec_11111111111111111111111111111111"},
    {"id": "sectors", "op": "aggregate", "of": "oda", "by": "sector", "how": "sum"},
    {"id": "ranked", "op": "top_n", "of": "sectors", "by": "sector", "n": 0, "ask": [0]},
)


@pytest.mark.parametrize(
    ("shares", "whole"),
    [
        (
            [
                {
                    "id": "share",
                    "op": "share_of_total",
                    "of": "sectors",
                    "over": "sector",
                    "ask": [1],
                }
            ],
            "share_whole",
        ),
        (
            [
                {"id": "total", "op": "aggregate", "of": "sectors", "how": "sum"},
                {
                    "id": "share",
                    "op": "share_of",
                    "of": "sectors",
                    "per": "total",
                    "how": "share",
                    "ask": [1],
                },
            ],
            "total",
        ),
    ],
    ids=["share_of_total_over_sector", "share_of_a_total"],
)
def test_each_sector_is_a_share_of_the_total_of_every_sector(
    shares: list[dict[str, Any]], whole: str
) -> None:
    """The S6 rank-france drafts: each sector's share of France's total."""
    reading = _one_reading(
        window=(2024, 2024),
        parties=(Party(name="France", role="donor"),),
        across=("recipient",),
    )
    readings = Readings(
        question="q",
        asks=(Ask(text="rank"), Ask(text="share")),
        readings={"spec_11111111111111111111111111111111": reading},
    )
    draft = Draft.model_validate({"steps": [*_FRANCE_SECTORS, *shares]})
    lowered = lower(draft, readings)
    by_id = {r["id"]: r for r in lowered.evidence_requirements}
    share = by_id["share"]
    assert (share["kind"], share["axis"], share["denominator_scope"]) == (
        "share_of",
        "sector",
        "pooled",
    )
    assert (share["numerator"], share["denominator"]) == (
        {"input_id": "sectors"},
        {"input_id": whole},
    )
    assert "breakdown" not in by_id[whole]["group_by"]
    assert by_id["oda"]["breakdown"] == {"dimension": "sector", "level": 0}


# The lowering faults the replay of the S6 drafts found (`evals/src/evals/planner_entry/replay_drafts.py`),
# each a program admission refused as `invalid_plan`.


@pytest.mark.parametrize(
    "ranked", [True, False], ids=["ranked_by_sector", "answering_the_ask_itself"]
)
def test_sector_read_member_by_member_is_the_reads_breakdown(ranked: bool) -> None:
    """rank-sectors-kenya and series-oda-by-sector-kenya: an unpinned read with
    `across: ["sector"]`, ranked by sector or answering the ask itself."""
    read_step = {
        "id": "oda",
        "op": "read",
        "measure": "ODA",
        "who": [{"name": "Kenya", "role": "recipient"}],
        "across": ["sector"],
        "from": "2015",
        "to": "2022",
    }
    ranking = [{"op": "top_n", "of": "oda", "by": "sector", "n": 3, "ask": [0]}]
    steps = [read_step, *ranking] if ranked else [{**read_step, "ask": [0]}]
    read = lower(Draft.model_validate({"steps": steps}), Readings(question="q"))
    assert "across" not in read.evidence_requirements[0]
    assert read.evidence_requirements[0]["breakdown"] == {"dimension": "sector", "level": 0}


@pytest.mark.parametrize(
    ("why", "code"),
    [
        ("unsupported_ask", "unsupported_ask"),
        ("the reading has no sector breakdown", "no_operation_covers"),
    ],
)
def test_a_decline_in_words_declines_as_no_operation_covers(why: str, code: str) -> None:
    reading = _one_reading(window=(2020, 2024), parties=(Party(name="Kenya", role="recipient"),))
    readings = Readings(
        question="q",
        asks=(Ask(text="total"), Ask(text="split")),
        readings={"spec_11111111111111111111111111111111": reading},
    )
    draft = Draft(
        steps=(Step(id="oda", op="read", spec="spec_11111111111111111111111111111111", ask=(0,)),),
        declined=({"ask": 1, "why": why},),
    )
    assert lower(draft, readings).declined[0]["code"] == code


def test_a_total_over_a_result_without_parties_keeps_no_entity() -> None:
    """aggregate-health-population-oda-germany-by-sector: years totalled over yearly
    totals, which no longer carry the parties."""
    reading = _one_reading(window=(2018, 2023), parties=(Party(name="Germany", role="donor"),))
    readings = Readings(
        question="q",
        asks=(Ask(text="total", across_years=True),),
        readings={"spec_11111111111111111111111111111111": reading},
    )
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_11111111111111111111111111111111"),
            Step(id="yearly", op="aggregate", of="oda"),
            Step(id="total", op="aggregate", of="yearly", ask=(0,)),
        )
    )
    yearly, total = lower(draft, readings).evidence_requirements[1:]
    assert (yearly["group_by"], total["group_by"]) == (["period"], [])


@pytest.mark.parametrize(
    ("party", "by", "axis"),
    [
        (Party(name="countries", members=True), "who", "country"),
        (Party(name="Africa", role="debtor", members=True), "country", "debtor"),
        (Party(name="Africa", role="debtor", members=True), "debtor", "debtor"),
    ],
    ids=[
        "place_set_by_who",
        "debtors_by_country",
        "stated_side",
    ],
)
def test_a_ranking_runs_on_the_one_side_its_reads_carry(party: Party, by: str, axis: str) -> None:
    """rank-top-gdp-2022 and rank-external-debt-african-countries."""
    readings = Readings(
        question="q",
        readings={
            "spec_11111111111111111111111111111111": _one_reading(
                window=(2022, 2022), parties=(party,)
            )
        },
    )
    draft = Draft(
        steps=(
            Step(id="read", op="read", spec="spec_11111111111111111111111111111111"),
            Step(id="top", op="top_n", of="read", by=by, n=10, ask=(0,)),
        )
    )
    assert lower(draft, readings).evidence_requirements[1]["axis"] == axis


def test_a_share_over_sector_of_a_read_totals_its_sectors() -> None:
    """rank-france-oda-by-sector-2024: `share_of_total(of=read, over=sector)`."""
    reading = _one_reading(
        window=(2024, 2024),
        parties=(Party(name="France", role="donor"),),
        across=("recipient",),
    )
    readings = Readings(question="q", readings={"spec_11111111111111111111111111111111": reading})
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_11111111111111111111111111111111"),
            Step(id="share", op="share_of_total", of="oda", over="sector", ask=(0,)),
        )
    )
    by_id = {r["id"]: r for r in lower(draft, readings).evidence_requirements}
    assert by_id["oda"]["breakdown"] == {"dimension": "sector", "level": 0}
    assert (by_id["share_sectors"]["group_by"], by_id["share_whole"]["group_by"]) == (
        ["period", "breakdown"],
        ["period"],
    )
    assert (by_id["share"]["numerator"], by_id["share"]["axis"]) == (
        {"input_id": "share_sectors"},
        "sector",
    )


def test_a_share_of_a_total_across_years_totals_its_denominator_too() -> None:
    """share-two-donors-of-kenya-oda: the numerator totalled over the years, the
    denominator a read of every year."""
    parties = (Party(name="Kenya", role="recipient"), Party(name="DAC", role="donor"))
    readings = Readings(
        question="q",
        asks=(Ask(text="share", across_years=True),),
        readings={
            spec: Reading(spec_id=spec, text=spec, window=(2015, 2022), parties=parties)
            for spec in (
                "spec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            )
        },
    )
    draft = Draft(
        steps=(
            Step(id="two", op="read", spec="spec_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            Step(id="all", op="read", spec="spec_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
            Step(id="two_sum", op="aggregate", of="two"),
            Step(id="share", op="share_of", of="two_sum", per="all", how="share", ask=(0,)),
        )
    )
    lowered = lower(draft, readings)
    by_id = {r["id"]: r for r in lowered.evidence_requirements}
    assert by_id["share"]["denominator"] == {"input_id": "all_years"}
    assert (by_id["all_years"]["input_id"], by_id["all_years"]["group_by"]) == (
        "all",
        by_id["two_sum"]["group_by"],
    )
    # The share is one figure already; no total of its years is added.
    assert lowered.answered == ({"ask": 0, "outputs": ["share"]},)


def test_a_ranking_takes_smallest_for_lowest() -> None:
    readings = Readings(
        question="q",
        readings={
            "spec_11111111111111111111111111111111": _one_reading(
                window=(2021, 2021), parties=(Party(name="Africa", role="recipient", members=True),)
            )
        },
    )
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_11111111111111111111111111111111"),
            Step(id="bottom", op="top_n", of="oda", by="recipient", n=5, how="smallest"),
        )
    )
    assert lower(draft, readings).evidence_requirements[1]["direction"] == "lowest_first"


def _country_readings() -> Readings:
    reading = Reading(
        spec_id="spec_00000000000000000000000000000000",
        text="GDP",
        window=(2015, 2024),
        across=("country",),
    )
    return Readings(
        question="q",
        asks=(Ask(text="top"), Ask(text="share")),
        readings={reading.spec_id: reading},
    )


@pytest.mark.parametrize(
    ("named", "readings", "by", "share"),
    [
        ("oda_whole", _oda_readings, "donor", True),
        ("oda_countries", _country_readings, "country", False),
    ],
    ids=["whole", "countries"],
)
def test_a_requirement_the_server_adds_takes_an_id_no_step_holds(
    named: str, readings: Callable[[], Readings], by: str, share: bool
) -> None:
    steps = [
        Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
        Step(id=named, op="top_n", of="oda", by=by, n=3, ask=(0,)),
    ]
    if share:
        steps.append(Step(id="share", op="share_of_total", of="oda", over="recipient", ask=(1,)))

    lowered = lower(Draft(steps=tuple(steps)), readings())

    ids = [r["id"] for r in lowered.evidence_requirements]
    assert len(ids) == len(set(ids)), ids
    assert project(lowered, readings()).steps == tuple(steps)


def test_a_country_filter_as_a_stored_plan_states_it_folds_into_its_read() -> None:
    """A stored plan states the place-level filter lowering writes with its defaults
    filled in, which still folds into the read it follows."""
    steps = (
        Step(id="gdp", op="read", spec="spec_00000000000000000000000000000000"),
        Step(id="top", op="top_n", of="gdp", by="country", n=3, ask=(0,)),
    )
    lowered = lower(Draft(steps=steps), _country_readings())
    stored = tuple(
        {**r, "predicates": [{**p, "role": None, "strict": False} for p in r["predicates"]]}
        if r["kind"] == "filter"
        else r
        for r in lowered.evidence_requirements
    )

    projected = project(
        dataclasses.replace(lowered, evidence_requirements=stored), _country_readings()
    )

    assert projected.steps == steps


def test_a_share_of_the_whole_of_a_read_over_every_country_round_trips() -> None:
    """The share reads the place-level filter after the read; the whole is the read's."""
    reading = Reading(
        spec_id="spec_00000000000000000000000000000000",
        text="ODA",
        window=(2015, 2024),
        parties=(Party(name="Kenya", role="recipient"),),
        across=("country",),
    )
    readings = Readings(
        question="q", asks=(Ask(text="share"),), readings={reading.spec_id: reading}
    )
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec=reading.spec_id),
            Step(id="share", op="share_of_total", of="oda", over="recipient", ask=(0,)),
        )
    )

    lowered = lower(draft, readings)

    by_id = {r["id"]: r for r in lowered.evidence_requirements}
    assert by_id["oda_whole"]["whole_of"] == {"part": "oda", "axis": "recipient"}
    assert by_id["share"]["numerator"] == {"input_id": "oda_countries"}
    assert project(lowered, readings).steps == draft.steps


def test_a_read_over_every_country_answers_through_its_country_filter() -> None:
    draft = Draft(
        steps=(Step(id="gdp", op="read", spec="spec_00000000000000000000000000000000", ask=(0,)),)
    )

    lowered = lower(draft, _country_readings())

    assert [r["id"] for r in lowered.evidence_requirements] == ["gdp", "gdp_countries"]
    assert lowered.answered == ({"ask": 0, "outputs": ["gdp_countries"]},)
    assert project(lowered, _country_readings()).steps == draft.steps


def test_a_join_of_reads_over_every_country_reads_their_country_filters() -> None:
    spec = "spec_00000000000000000000000000000000"
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec=spec),
            Step(id="gdp_again", op="read", spec=spec),
            Step(id="both", op="join", of="gdp", with_="gdp_again", ask=(0,)),
        )
    )

    lowered = lower(draft, _country_readings())

    (join,) = [r for r in lowered.evidence_requirements if r["kind"] == "join"]
    assert (join["left_id"], join["right_id"]) == ("gdp_countries", "gdp_again_countries")
    assert project(lowered, _country_readings()).steps == draft.steps


@pytest.mark.parametrize("across", [("country",), ("country", "donor")], ids=["place", "side"])
def test_a_filter_keeping_countries_over_every_country_keeps_the_level_once(
    across: tuple[str, ...],
) -> None:
    reading = dataclasses.replace(
        _country_readings().readings["spec_00000000000000000000000000000000"], across=across
    )
    readings = Readings(question="q", asks=(Ask(text="top"),), readings={reading.spec_id: reading})
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec="spec_00000000000000000000000000000000"),
            Step(id="kept", op="filter", of="gdp", keep=("Country", ">100"), ask=(0,)),
        )
    )

    (_, kept) = lower(draft, readings).evidence_requirements

    assert kept["predicates"] == [
        {"kind": "place_level", "level": "Country"},
        {"kind": "value_threshold", "op": "gt", "value": 100},
    ]


def test_a_filter_over_every_country_keeping_another_level_is_a_problem() -> None:
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec="spec_00000000000000000000000000000000"),
            Step(id="kept", op="filter", of="gdp", keep=("Continent",), ask=(0,)),
        )
    )

    with pytest.raises(DraftError) as raised:
        lower(draft, _country_readings())

    assert [(p.step, p.field, p.code) for p in raised.value.problems] == [
        ("kept", "keep", "level_not_held")
    ]


def test_a_whole_read_as_anything_but_its_parts_denominator_is_inexpressible() -> None:
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_00000000000000000000000000000000"),
            Step(id="share", op="share_of_total", of="oda", over="recipient", ask=(0,)),
        )
    )
    lowered = lower(draft, _oda_readings())
    *reads, share = lowered.evidence_requirements
    flipped = {**share, "numerator": share["denominator"], "denominator": share["numerator"]}

    with pytest.raises(InexpressibleError, match="a whole read by anything but"):
        project(
            dataclasses.replace(lowered, evidence_requirements=(*reads, flipped)), _oda_readings()
        )


def test_a_share_of_a_read_that_did_not_lower_adds_no_problem_of_its_own() -> None:
    draft = Draft(
        steps=(
            Step(id="oda", op="read", spec="spec_ffffffffffffffffffffffffffffffff"),
            Step(id="share", op="share_of_total", of="oda", over="donor", ask=(0,)),
        )
    )
    with pytest.raises(DraftError) as raised:
        lower(draft, Readings(question="q"))
    assert [p.code for p in raised.value.problems] == ["unknown_spec"]


def _searched(
    fixture: str,
    question: str,
    *,
    places: list[dict[str, str]] | None = None,
    uncounted: bool = False,
) -> Readings:
    """The readings a turn holds once the orchestrator stored a recorded dev Search answer,
    the place scope Search defaulted listing `places` where given, or stating no list
    with `uncounted`."""
    envelope = json.loads((_FIXTURES / fixture).read_text())
    if places is not None or uncounted:
        for part in envelope["parts"]:
            part["spec"]["resolved"]["scope"]["members"] = None if uncounted else places
    digest = resolver_digest(envelope)
    state: dict[str, Any] = {ORCHESTRATOR_BRIEF_KEY: question}
    unasked = [[] for _ in digest["part_digests"]]
    store_search(state, digest, asked=unasked, held_open=unasked)
    return Readings.from_state(state)


def _admitted(
    proposal: Any,
    question: str,
    *,
    by: tuple[BreakdownWord, ...] = (),
    across_years: bool = False,
    asks: Sequence[str] = (),
) -> Plan:
    """The plan `proposal` states for `asks`, or the one ask `question` makes, broken down by `by`,
    and marked across years with `across_years`,
    its decisions settled off the requirements citing them, as `propose_plan` settles them."""
    requirements = [
        TypeAdapter(EvidenceRequirement).validate_python(r) for r in proposal.evidence_requirements
    ]
    drafts = [DecisionDraft.model_validate(d) for d in proposal.decisions]
    return Plan.model_validate(
        {
            "question": question,
            "status": "pending_approval",
            "asks": list(asks) or [question],
            "ask_breakdowns": [{"ask": 0, "by": by}] if by else [],
            "asks_across_years": [0] if across_years else [],
            "evidence_requirements": list(proposal.evidence_requirements),
            "decisions": [
                d.model_dump(mode="json", exclude_none=True)
                for d in settle_decisions(drafts, requirements)
            ],
            "answered": list(proposal.answered),
        }
    )


def test_a_reading_of_every_place_ranks_its_countries() -> None:
    """Search's "GDP across 210 places in 2022", asked with no place, names no party
    and holds its place axis open: the read covers every country, through the
    place-level filter, which the rank reads, so no region or World total ranks."""
    question = "Which countries had the largest GDP in 2022?"
    readings = _searched("agents/search_gdp_every_place_2022.json", question)
    [(spec, reading)] = readings.readings.items()
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec=spec),
            Step(id="top", op="top_n", of="gdp", by="country", n=10, ask=(0,)),
        )
    )

    proposal = lower(draft, readings)
    plan = _admitted(proposal, question)

    read, countries, top = proposal.evidence_requirements
    assert (read["entities"], read["across"]) == ([], ["country"])
    assert countries["predicates"] == [{"kind": "place_level", "level": "Country"}]
    assert top["input_id"] == countries["id"]
    assert len(plan.evidence_requirements) == 3
    assert reading.source is not None
    covered = open_axes_for(read["across"], reading.source.open_entity_axes)
    assert [axis.column for axis in covered] == ["observationAbout"]


@pytest.mark.parametrize("ranked", [False, True], ids=["listed", "ranked"])
@pytest.mark.parametrize("side", ["debtor", "recipient", "country"])
def test_an_ask_by_country_is_answered_by_the_side_its_reading_holds_open(
    side: str, ranked: bool
) -> None:
    """A reading holding every debtor or recipient open lowers across that party, and one
    over every place across `country`, through the place-level filter: each lists countries."""
    readings = Readings(
        question="q",
        readings={_GDP_SPEC: _one_reading(window=(2022, 2022), parties=(), across=(side,))},
    )
    top = {"id": "top", "op": "top_n", "of": "gdp", "by": "country", "n": 10, "ask": [0]}
    steps = [_GDP, top] if ranked else [{**_GDP, "ask": [0]}]

    proposal = lower(Draft.model_validate({"steps": steps}), readings)
    plan = _admitted(proposal, "q", by=("country",))

    assert proposal.evidence_requirements[0]["across"] == [side]
    assert roles_not_kept(plan) == {}
    assert unstated_result_scopes(plan) == []


def test_aid_per_person_answers_an_ask_by_country() -> None:
    """A quotient's result is keyed by its numerator's side alone, here the recipients."""
    readings = _place_readings(oda_across=("recipient",))
    aid = dataclasses.replace(readings.readings[_ODA["spec"]], parties=())
    readings = dataclasses.replace(readings, readings={**readings.readings, _ODA["spec"]: aid})
    per = {"id": "per", "op": "share_of", "of": "oda", "per": "gdp", "how": "ratio", "ask": [0]}

    proposal = lower(Draft.model_validate({"steps": [_ODA, _GDP, per]}), readings)

    assert _requirement(proposal, "quotient_of")["axis"] == "recipient"
    assert roles_not_kept(_admitted(proposal, "q", by=("country",))) == {}


@pytest.mark.parametrize(
    ("across", "filtered", "refused"),
    [
        pytest.param(["country"], True, None, id="as-lowered"),
        pytest.param(["country"], False, "another plan: top ", id="no-place-filter"),
        pytest.param(["donor"], False, "another plan: gdp ", id="no-open-place"),
    ],
)
def test_a_plan_over_every_place_converts_only_as_lowering_writes_it(
    across: list[str], filtered: bool, refused: str | None
) -> None:
    """A plan reading every country of a reading over every place converts to the
    draft that lowers to it. One that ranks the read past its place-level filter
    ranks every place, regions and World among them, so it lowers to another plan,
    and so does a read whose `across` holds no place word. A read stating neither
    entities nor `across` is no requirement (`DatasetRequirement`), so no plan was
    stored with one."""
    question = "Which countries had the largest GDP in 2022?"
    readings = _searched("agents/search_gdp_every_place_2022.json", question)
    [spec] = readings.readings
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec=spec),
            Step(id="top", op="top_n", of="gdp", by="country", n=10, ask=(0,)),
        )
    )
    read, countries, top = lower(draft, readings).evidence_requirements
    read = {**read, "across": across}
    stated = (read, countries, top) if filtered else (read, {**top, "input_id": read["id"]})
    stored = Proposal(evidence_requirements=stated, answered=({"ask": 0, "outputs": [top["id"]]},))

    if refused is not None:
        with pytest.raises(InexpressibleError, match=refused):
            project(stored, readings)
        return
    assert project(stored, readings) == draft


_WORLD = {"entity_type": "Place", "label": "World", "ref": "Earth", "role": "observationAbout"}


def test_a_reading_whose_open_place_axis_holds_one_place_reads_no_countries() -> None:
    """A place scope Search defaulted to one place, the worldwide total `Earth`,
    is that place alone: the read covers no countries and keeps no place level.
    The dev answer is "GDP across 210 places in 2022" with its defaulted scope
    cut to `Earth`; no recorded dev answer defaults to one place."""
    readings = _searched(
        "agents/search_gdp_every_place_2022.json", "What was GDP in 2022?", places=[_WORLD]
    )
    [spec] = readings.readings
    draft = Draft(steps=(Step(id="gdp", op="read", spec=spec, ask=(0,)),))

    proposal = lower(draft, readings)

    (read,) = proposal.evidence_requirements
    assert read.get("across", []) == []


def test_a_reading_whose_open_place_axis_is_uncounted_is_refused_by_name() -> None:
    """A place scope Search states no member list for reads every country, and the
    compiler refuses it by name: the source cannot show it holds every country."""
    question = "What was GDP in 2022?"
    readings = _searched("agents/search_gdp_every_place_2022.json", question, uncounted=True)
    [(spec, reading)] = readings.readings.items()
    draft = Draft(steps=(Step(id="gdp", op="read", spec=spec, ask=(0,)),))

    proposal = lower(draft, readings)
    _admitted(proposal, question)

    read = proposal.evidence_requirements[0]
    assert read["across"] == ["country"]
    assert reading.source is not None
    refused = open_axes_for(read["across"], reading.source.open_entity_axes)
    assert isinstance(refused, str)
    assert "does not count the members of its open axis 'observationAbout'" in refused


def test_a_latest_reading_with_no_headline_lowers_on_its_one_year() -> None:
    """Search's Guatemala GDP and population, each the "latest year with data", state
    no headline: the year each mint writes is their window, so GDP per person
    lowers on it."""
    question = "What is Guatemala's latest GDP per person?"
    readings = _searched("agents/search_gdp_population_guatemala_latest.json", question)
    gdp, population = readings.readings
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec=gdp),
            Step(id="population", op="read", spec=population),
            Step(id="per_person", op="share_of", of="gdp", per="population", how="ratio", ask=0),
        )
    )

    proposal = lower(draft, readings)
    _admitted(proposal, question)

    assert [r.window for r in readings.readings.values()] == [(2025, 2025), (2025, 2025)]
    assert [r["kind"] for r in proposal.evidence_requirements] == [
        "dataset",
        "dataset",
        "quotient_of",
    ]


@pytest.mark.parametrize(
    ("years", "outcome"),
    [
        pytest.param({}, "window_unknown", id="no-years"),
        pytest.param({"from_": "latest", "to": "latest"}, "window_unknown", id="latest-unknown"),
        pytest.param({"from_": "2020", "to": "2023"}, (2020, 2023), id="stated-years"),
    ],
)
def test_a_reading_with_no_settled_years_is_read_on_stated_years(
    years: dict[str, str], outcome: str | tuple[int, int]
) -> None:
    """A reading Search settled no years for is listed, so it is no `unknown_spec`: the
    read states its years, which `latest` cannot be with no year known."""
    spec = "spec_11111111111111111111111111111111"
    readings = Readings(
        question="q",
        readings={spec: Reading(spec_id=spec, text="GDP", parties=(Party(name="Ghana"),))},
    )
    draft = Draft(steps=(Step(id="gdp", op="read", spec=spec, ask=(0,), **years),))
    if isinstance(outcome, str):
        with pytest.raises(DraftError) as raised:
            lower(draft, readings)
        assert [(p.step, p.code) for p in raised.value.problems] == [("gdp", outcome)]
        return
    period = lower(draft, readings).evidence_requirements[0]["period"]
    assert (period["start"], period["end"]) == outcome


# The legacy plans no draft states, and why. Each but the last three compiles to the
# workflow of a draft that computes the same figures, which `_same_plan` refuses as
# another plan.
LEGACY_INEXPRESSIBLE = {
    # A read states stat_vars 'sum', the reading's own default: the workflow differs
    # only in who set the reading (`stat_var_reading_set_by`).
    "aggregate-health-population-oda-germany-by-sector/reference": "series: .* stat_vars",
    "aggregate-health-population-oda-kenya-by-sector/reference": "series: .* stat_vars",
    "rank-dac-humanitarian-2019-and-2023/reference": "series: .* stat_vars",
    "share-togo-education-health-of-total-aid/reference": "series: .* stat_vars",
    "amend-plan-share-togo-education-health-of-total-aid/reference": "series: .* stat_vars",
    # The plan pins spec_cab592, which the task's search stated when the plan was
    # compiled; the search now states spec_de8a in its place, so no reading lists it.
    "share-us-of-kenya-oda-scoped-pin/reference": "united_states.spec: unknown_spec",
    # A pinned read names fewer parties or opens fewer sides than its reading: the
    # retrieval is the spec's, and the workflow differs in its predicted role keys and
    # the `scope_entities_wider` warning.
    "rank-dac-humanitarian-2023/reference": "another plan: humanitarian_aid ",
    "rank-france-oda-by-sector-2024/reference": "another plan: french_oda_by_sector ",
    "amend-plan-rank-france-oda-by-sector-2024/reference": "another plan: french_oda_by_sector ",
    "rank-top-donors-afghanistan-somalia-haiti-2020/reference": "another plan: aid_afghanistan ",
    "share-saudi-arabia-of-all-donors-oda-2022/reference": "another plan: oda_saudi ",
    # A comparison keys each side by an entity, which the draft states as a filter.
    "comparison-oda-kenya-uganda/reference": "another plan: gap ",
    "comparison-us-uk-oda-kenya/reference": "another plan: gap ",
    # A one-year ranking by a side states no reduction, where the draft sums.
    "rank-germany-aid-targeting-2024/reference": "another plan: top_10_recipients ",
    "rank-us-top-recipients-2023/reference": "another plan: top_10_recipients ",
    # No draft word: a share of a ranking, and a provider option per read.
    "rank-france-bilateral-oda-recipients-2024/reference": "provider scope",
    "share-us-bilateral-of-us-oda-kenya-yearly-and-cumulative/reference": (
        "one provider option per figure"
    ),
    "amend-plan-share-us-bilateral-of-us-oda-kenya-yearly-and-cumulative/reference": (
        "one provider option per figure"
    ),
}
# The inexpressible legacy plans holding a decision the user resolved, which an entry
# refuses (`USER_PICK_NOT_HELD`) where the rest are redrafted from the card's words:
# the prices the old planner recorded as the user's words, fixing the unit.
LEGACY_PICKS_HELD = {
    "amend-plan-share-us-bilateral-of-us-oda-kenya-yearly-and-cumulative/reference": [
        "price_basis"
    ],
}


@pytest.mark.parametrize("legacy", LEGACY_PLANS, ids=[plan["id"] for plan in LEGACY_PLANS])
async def test_every_legacy_plan_projects_to_a_program(legacy: dict[str, Any]) -> None:
    """A plan the old planner left on an open conversation's card projects to the
    program the minimal planner redrafts from, the user's picks on its steps
    (`harness.agents.host.switch_outcome.program_of`), in the state its entry compiled it in,
    or is pinned in `LEGACY_INEXPRESSIBLE` with why."""
    entry.quiet_logs()
    task_id, label = legacy["id"].split("/")
    task = _LEGACY_VIEWS[task_id]
    payload = next(p for p in validate.task_payloads(task) if p.label.replace(" ", "-") == label)
    recording = recordings.load_recording(task.recording_id)
    translation = entry.TranslationCalls(
        recording.get("translation") or {}, schemas=await validate.tool_schemas()
    )
    run = await validate.accepted_run(task, recording, payload, translation)
    assert run.error is None, run.error
    state = run.state

    plan = Plan.model_validate(legacy["plan"])
    try:
        program_of(plan, state)
    except InexpressibleError as exc:
        assert legacy["id"] in LEGACY_INEXPRESSIBLE, f"{legacy['id']}: {exc}"
        assert re.search(LEGACY_INEXPRESSIBLE[legacy["id"]], str(exc)), f"{legacy['id']}: {exc}"
        # Only a plan holding no pick of the user's is redrafted from the card's words.
        assert user_picks(plan) == LEGACY_PICKS_HELD.get(legacy["id"], [])
        return
    assert legacy["id"] not in LEGACY_INEXPRESSIBLE, f"{legacy['id']} now projects"


# The readings and pin sources of an entry over many earlier turns, resolved
# through one index of the earlier turns' ledger.

_FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"
_BLOCK = json.loads((_FIXTURES / "agents" / "dac2a_inclusive_spec_block.json").read_text())
_OTHER_BLOCK = json.loads(
    (_FIXTURES / "agents" / "crs_inclusive_bound_purpose_spec_block.json").read_text()
)
# The stored planner states holding a search reading.
_STORED_STATES = [
    path
    for path in sorted((_FIXTURES / "old_planner_state").glob("*.json"))
    if json.loads(path.read_text())["state"].get(ORCHESTRATOR_SEARCHES_KEY)
]


def _spec(number: int) -> str:
    return f"spec_{number:032x}"


def _history(turns: int) -> tuple[ConversationState, dict[str, Any]]:
    """A conversation of `turns` earlier turns, one reading each, and the session
    state of the turn after them, whose own search reads two more. Every tenth
    turn from the fourth asks for the latest year, so contributes no block; every
    tenth from the sixth reads again, with another block and asking for other
    parties, the spec_id the fifth turn before it read; every tenth from the
    eighth offers two candidates; every tenth from the tenth reads a source only
    as a nearest match, which settles nothing. Three turns after them read nothing
    and link a series to a part (`unit_defaults`): two with different blocks, the
    newer of which an earlier turn's block of the series is, and the newest with no
    block; the middle one also links the first turn's series with a block of its
    own."""
    conversation = ConversationState(conversation_id="conversation")
    for turn in range(turns):
        spec_id = _spec(turn - 5 if turn % 10 == 5 else turn)
        part: dict[str, Any] = {
            "text": f"aid {turn}",
            "status": "nearest" if turn % 10 == 9 else "definite",
            "spec_id": spec_id,
            "provenance_ref": f"provenance/{turn}",
            "asked_roles": ("origin",) if turn % 10 == 5 else ("destination",),
            "requested_window_kind": "latest" if turn % 10 == 3 else "range",
        }
        block = _OTHER_BLOCK if turn % 10 == 5 else _BLOCK
        specs = {spec_id: {**block, "spec_id": spec_id}}
        if turn % 10 == 7:
            offered = [_spec(10_000 + turn), _spec(20_000 + turn)]
            part = {
                "text": f"aid {turn}",
                "status": "candidates",
                "candidates": [{"spec_id": spec_id, "label": spec_id} for spec_id in offered],
            }
            specs = {spec_id: {**_BLOCK, "spec_id": spec_id} for spec_id in offered}
        reading = SearchReading.model_validate(part).model_dump(mode="json")
        conversation.turns.append(
            {"user": f"q{turn}", "readings": [reading], "specs": specs, "price_decisions": {}}
        )
    linked = _spec(_LINKED)
    link = [{"part": _spec(0), "unit": None, "sibling": None, "facets": None}]
    for specs in (
        {linked: {**_OTHER_BLOCK, "spec_id": linked}},
        {linked: {**_BLOCK, "spec_id": linked}, _spec(0): {**_OTHER_BLOCK, "spec_id": _spec(0)}},
        {linked: "no block"},
    ):
        conversation.turns.append(
            {
                "user": "linked",
                "specs": specs,
                "unit_defaults": dict.fromkeys(specs, link),
                "price_decisions": {},
            }
        )
    # This turn searches one spec_id an earlier turn read and one of its own.
    searched = [_spec(1), _spec(50_000)]
    state = {
        ORCHESTRATOR_BRIEF_KEY: "question",
        ORCHESTRATOR_PRIOR_LEDGER_KEY: conversation.prior_ledger_state(),
        ORCHESTRATOR_SEARCHES_KEY: [
            SearchReading(text="aid now", status="definite", spec_id=spec_id).model_dump(
                mode="json"
            )
            for spec_id in searched
        ],
        ORCHESTRATOR_SPECS_KEY: {
            spec_id: {**_OTHER_BLOCK, "spec_id": spec_id} for spec_id in searched
        },
    }
    return conversation, state


def _earlier_turn(stored: Path) -> tuple[ConversationState, dict[str, Any]]:
    """The session state `stored` holds, its turn's searches moved to an earlier
    turn of the conversation, which stored their blocks."""
    state = json.loads(stored.read_text())["state"]
    conversation = ConversationState(conversation_id="conversation")
    conversation.turns.append(
        {
            "user": "earlier",
            "readings": list(state.get(ORCHESTRATOR_SEARCHES_KEY) or []),
            "specs": dict(state.get(ORCHESTRATOR_SPECS_KEY) or {}),
            "price_decisions": {},
        }
    )
    later = {
        **state,
        ORCHESTRATOR_PRIOR_LEDGER_KEY: conversation.prior_ledger_state(),
        ORCHESTRATOR_SEARCHES_KEY: [],
        ORCHESTRATOR_SPECS_KEY: {},
    }
    return conversation, later


def _stored_as_is(stored: Path) -> tuple[ConversationState, dict[str, Any]]:
    return ConversationState(conversation_id="conversation"), json.loads(stored.read_text())[
        "state"
    ]


# The series the last turns of `_history` link to a part and no reading names.
_LINKED = 60_000


def _earlier_block_alone(conversation: ConversationState, spec_id: str) -> Any:
    """The block an earlier turn stored for `spec_id`, found by a scan of the turns
    alone: the block the turn of the newest reading naming it stored, none when that
    reading asks for the latest year; for a spec_id no reading holds as its own and
    no reading kept a block of, the newest dict block of a turn linking it as a
    series (`unit_defaults`)."""
    readings = [
        (record, SearchReading.model_validate(reading))
        for record in conversation.turns
        for reading in record.get("readings") or ()
    ]
    naming = [(record, r) for record, r in readings if spec_id in named_spec_ids(r)]
    if naming:
        record, newest = naming[-1]
        block = (
            None
            if newest.requested_window_kind == "latest"
            else (record.get("specs") or {}).get(spec_id)
        )
        if block is not None or any(r.spec_id == spec_id for _, r in readings):
            return block
    for record in reversed(conversation.turns):
        block = (record.get("specs") or {}).get(spec_id)
        if spec_id in (record.get("unit_defaults") or {}) and isinstance(block, dict):
            return block
    return None


def _per_lookup(
    conversation: ConversationState, state: dict[str, Any]
) -> tuple[dict[str, Reading], dict[str, PinSource]]:
    """The readings and pin sources of `state` as each was resolved one spec_id at a
    time: the newest settling reading of a spec_id found by a scan from the newest,
    an earlier turn's block by a scan of the turns from the newest, the block the
    turn of the newest reading naming the spec_id stored unless that reading asks
    for the latest year."""
    raws = conversation_readings(state)
    parsed = [SearchReading.model_validate(raw) for raw in raws]
    prior = parsed[: len(ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("readings", ()))]
    turn = parsed[len(prior) :]
    blocks = state.get(ORCHESTRATOR_SPECS_KEY) or {}
    searched = {i for r in turn for i in named_spec_ids(r)} | set(blocks)
    earlier = {i for r in prior for i in named_spec_ids(r)} - searched
    warnings = {
        **ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("warnings", {}),
        **(state.get(ORCHESTRATOR_SPEC_WARNINGS_KEY) or {}),
    }
    settled = [r for r in parsed if r.status in SETTLED_STATUSES]
    elected = {r.spec_id for r in settled if r.other_count_of is None}
    counts_of = {r.spec_id: r.other_count_of for r in settled if r.other_count_of is not None}

    def source(spec_id: str) -> PinSource:
        newest = next((r for r in reversed(settled) if r.spec_id == spec_id), None)
        return PinSource(
            provenance_ref=newest.provenance_ref if newest else None,
            provenance_account=newest.provenance_account if newest else None,
            block=None if spec_id in earlier else blocks.get(spec_id),
            warnings=warning_codes(warnings.get(spec_id)),
            settled=spec_id in elected or spec_id in counts_of,
            earlier_turn=spec_id in earlier,
            other_count_of=None if spec_id in elected else counts_of.get(spec_id),
            asked_roles=tuple(newest.asked_roles) if newest else (),
        )

    readings = {
        r.spec_id: draft_module._reading(
            r,
            _earlier_block_alone(conversation, r.spec_id)
            if r.spec_id in earlier
            else blocks.get(r.spec_id),
        )
        for r in parsed
        if r.spec_id is not None
    }
    named = dict.fromkeys(i for r in newest_per_spec_id(parsed) for i in named_spec_ids(r))
    refused = refused_in_force(state, raws)
    return readings, {i: source(i) for i in named if i not in refused}


_STATES = [
    pytest.param(lambda: _history(300), id="300-earlier-readings"),
    *(pytest.param(lambda s=s: _stored_as_is(s), id=f"{s.stem}") for s in _STORED_STATES),
    *(pytest.param(lambda s=s: _earlier_turn(s), id=f"{s.stem}-earlier") for s in _STORED_STATES),
]


@pytest.mark.parametrize("build", _STATES)
def test_readings_and_pin_sources_resolve_as_each_spec_id_did_alone(
    build: Callable[[], tuple[ConversationState, dict[str, Any]]],
) -> None:
    """Resolved through one index of the earlier turns, the readings and pin
    sources are those a resolution of each spec_id on its own gives, over the
    stored states and over 300 earlier readings."""
    conversation, state = build()
    expected_readings, expected_sources = _per_lookup(conversation, state)
    assert expected_readings
    token = current_earlier_blocks.set(conversation.earlier_blocks)
    try:
        readings = Readings.from_state(state)
        sources = minimal_agent._pin_sources(state)
    finally:
        current_earlier_blocks.reset(token)

    assert readings.readings == expected_readings
    assert sources == expected_sources
    # Every block an earlier turn holds, a series only linked included, and one
    # no turn holds.
    asked = {_spec(70_000)} | {
        spec_id
        for record in conversation.turns
        for spec_id in [
            *(record.get("specs") or {}),
            *(record.get("unit_defaults") or {}),
            *(
                i
                for reading in record.get("readings") or ()
                for i in named_spec_ids(SearchReading.model_validate(reading))
            ),
        ]
    }
    lookup = conversation.earlier_blocks()
    assert {i: lookup(i) for i in asked} == {
        i: _earlier_block_alone(conversation, i) for i in asked
    }


async def _prepared(state: dict[str, Any]) -> object:
    """The served planner's run over `state` up to its first model call: its pin
    sources, its brief and the run it drives, which here drives nothing."""
    return await minimal_agent.run_minimal_planner(
        state,
        client=cast(Any, None),
        model="model",
        thinking_level="LOW",
        tools=cast(Any, None),
        translate=cast(Any, None),
        skill_descriptions={},
    )


async def _lowering(state: dict[str, Any]) -> object:
    return Readings.from_state(state)


async def _pinning(state: dict[str, Any]) -> object:
    return minimal_agent._pin_sources(state)


@pytest.mark.parametrize(
    ("read", "indexed"),
    [
        pytest.param(_prepared, 1, id="planner-preparation"),
        pytest.param(_lowering, 1, id="readings-from-state"),
        pytest.param(_pinning, 0, id="pin-sources"),
    ],
)
async def test_an_entry_over_many_turns_reads_their_ledger_once(
    monkeypatch: pytest.MonkeyPatch,
    read: Callable[[dict[str, Any]], Awaitable[object]],
    indexed: int,
) -> None:
    """The served planner's preparation, its brief, pin sources and lowering's
    readings together, validates each stored reading once and indexes the earlier
    turns once, whatever the number of earlier readings it resolves; so do
    `Readings.from_state` alone and the pin sources alone, which index nothing."""
    conversation, state = _history(60)
    stored = len(conversation_readings(state))
    validate = SearchReading.model_validate.__func__  # type: ignore[attr-defined]
    ledger = ConversationState._earlier_ledger
    counts = {"validated": 0, "indexed": 0}

    def validating(cls: type[SearchReading], *args: Any, **kwargs: Any) -> SearchReading:
        counts["validated"] += 1
        return validate(cls, *args, **kwargs)

    def indexing(self: ConversationState) -> Any:
        counts["indexed"] += 1
        return ledger(self)

    async def drives_nothing(self: Any) -> None:
        return None

    monkeypatch.setattr(minimal_agent._Run, "drive", drives_nothing)
    monkeypatch.setattr(SearchReading, "model_validate", classmethod(validating))
    monkeypatch.setattr(ConversationState, "_earlier_ledger", indexing)
    token = current_earlier_blocks.set(conversation.earlier_blocks)
    try:
        await read(state)
    finally:
        current_earlier_blocks.reset(token)

    # The session's readings, and, where the index is built, the earlier turns'
    # as it reads them.
    assert counts == {
        "validated": stored
        + indexed * sum(len(record.get("readings") or ()) for record in conversation.turns),
        "indexed": indexed,
    }
