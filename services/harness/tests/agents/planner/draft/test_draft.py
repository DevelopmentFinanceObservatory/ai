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
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, get_args

import httpx2
import pytest
import rfc8785
from analysis_mcp.derive.compile import Derive, SourceFrame, VerbStep, compile_derive
from analysis_mcp.derive.lines import dataset_rows
from analysis_mcp.runner.verbs import op_spec_of
from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from dfo_analysis_engine.definition.as_input import read_as_input
from evals.planner_entry import entry, recordings, validate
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
    shares_of_one_total,
    unexplained_declines,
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
    Unit,
    Without,
    _SessionCall,
    left_out_nodes,
    note_step,
    session_steps,
    wire_form,
)
from harness.agents.planner.draft.paired_years import with_unnamed_years_moving
from harness.agents.planner.draft.program import edited, load_program, store_program
from harness.agents.planner.draft.project import project
from harness.agents.planner.prompt.brief import render_brief
from harness.agents.planner.prompt.refusals import (
    REMEDY_CHARS,
    SAY_CHARS,
    admission_problems,
    translation_problems,
)
from harness.agents.planner.run import proposal_arguments
from harness.agents.planner.submit import pins
from harness.agents.planner.submit.alignment.bases import SourceReadings
from harness.agents.planner.submit.chain import Proposal, _ask_role_dropped, refused_in_force
from harness.agents.planner.submit.pins import (
    COMBINE_OPTION,
    _left_out_dcid_unpicked,
    left_out_unasked,
    sets_read_whole,
)
from harness.cards.plan_card.populations import left_out_clauses
from harness.cards.plan_card.steps import (
    _TITLE_SIDES,
    left_out_clause,
    requirement_rows,
    sentence,
    step_label,
    step_rows,
    without_words,
)
from harness.cards.plan_card.titles import card_summary
from harness.cards.records.chips import named_spec_ids
from harness.cards.records.search import SETTLED_STATUSES, newest_per_spec_id
from harness.cards.records.text import SearchReading
from harness.db.conversion import ConversionOutcome, StoredValues
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.compilation.rolling import relative_arguments
from harness.pipeline.evidence.entities import open_axes_for
from harness.pipeline.stated_scope import (
    StatedOption,
    StatedScopeNotServedError,
    TextReading,
    read_stated_scope,
)
from harness.pipeline.surface.context import current_user_message
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.pipeline.translation.referral import ENTITY_CHOICE_REPAIR, Referral, ReferralKind
from harness.plan.checks.references import AnswerMode, AskRoleDroppedError
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.decisions import DecisionDraft, settle_decisions
from harness.plan.model.plan import Plan, frame_shapes, roles_not_kept, unstated_result_scopes
from harness.plan.model.requirements import (
    AggregateRequirement,
    AskAnswer,
    DatasetRequirement,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    ShareOfRequirement,
    UnsupportedOperation,
)
from harness.plan.state.held_plan import load_plan
from harness.plan.state.latest_years import result_latest_years
from harness.plan.state.plan_slots import (
    ASK_BREAKDOWNS_STATE_KEY,
    ASKS_STATE_KEY,
    PLAN_STATE_KEY,
    PinSource,
    current_earlier_blocks,
    warning_codes,
)
from harness.plan.state.standing import held_sources
from harness.plan.terms.parties import BreakdownWord, PartyRole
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
    key_phrases,
)
from harness.plan.terms.workflow import (
    LeftOutNode,
    ResolvedEntity,
    ResolvedGroup,
    SelectedSource,
    Workflow,
)
from harness.tools.asks import AskedOutput
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.convert import converted, version_1_identities
from harness.turn.slots.keys import (
    ORCHESTRATOR_BRIEF_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPEC_WARNINGS_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from harness.turn.slots.searches import conversation_readings, store_search
from harness.turn.slots.units import definitions_on_record, held_currency_offers
from harness.wire.units import UnitChoice
from pydantic import TypeAdapter, ValidationError
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import SearchStub, recorded_imports, serving_apis
from testkit.v2_contract import base_as_input

from ....support.agents.planner_entry import LEGACY_PLANS, TASKS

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
    sorted. The names a requirement words its parties with are words too: a
    warning's `required` names count only by number, and a source's `entity_refs`
    keep only the refs the source binds nowhere else."""
    dumped = workflow.model_dump(mode="json")
    dumped["warnings"] = [
        warning for warning in dumped["warnings"] if not warning["code"].startswith("unit_")
    ]
    for warning in dumped["warnings"]:
        required = warning.get("required")
        if isinstance(required, list) and all(isinstance(name, str) for name in required):
            warning["required"] = len(required)
    for source in dumped["sources"]:
        source.pop("searched_as", None)
        bound = {
            *(entity["ref"] for entity in source.get("entities") or ()),
            *(group["ref"] for group in source.get("groups") or ()),
            *(ref for row in source.get("bound_refs") or () for ref in row["refs"]),
            *(
                ref
                for refs in ((source.get("identity") or {}).get("roles") or {}).values()
                for ref in refs
            ),
        }
        # The dump leaves out `entity_refs` that are empty.
        if unbound := sorted(set(source.pop("entity_refs", {}).values()) - bound):
            source["entity_refs"] = unbound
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


class _WindowCopies(entry.RecordedSurface):
    """A recorded surface that also stores route 5 copies over windows the recording
    never asked for, and copies that open a role.

    A read stating only its spec reads the years of its spec block, where the recorded
    payload stated its own, so admission posts a window edit the recording lacks. The
    edit is answered as dfo-apis answers it, with the recording's copy of the same base
    over another window, under an id of its own and with the window asked, and likewise
    the route 6 definition and route 4 description of that copy. Where the recording holds
    no copy of the base, the copy is made from the base as `searches`, the recorded
    searches, define and describe it. A copy over the latest year covers the year its base
    does, so it is described as they describe the base.
    """

    def __init__(
        self, results: dict[str, dict[str, Any]], searches: Sequence[Mapping[str, Any]] = ()
    ) -> None:
        super().__init__(results)
        self._found: dict[str, Any] = {
            part["dataset"]["id"]: part
            for search in searches
            for part in (search.get("answer") or {}).get("parts") or ()
            if part.get("dataset")
        }
        # The recorded search answer describing each dataset, by its id.
        self._answered: dict[str, Any] = {
            part["dataset"]["id"]: search["answer"]
            for search in searches
            for part in (search.get("answer") or {}).get("parts") or ()
            if part.get("dataset")
        }
        self._defined: dict[str, Any] = {
            key: answer for search in searches for key, answer in (search.get("apis") or {}).items()
        }
        self._recorded = results
        self._copies: dict[str, dict[str, Any]] = {}
        # The recorded copy each stored copy was made from, by the copy's id.
        self.made_from: dict[str, str] = {}

    def define(self, copy_id: str, priced: str, defined: Mapping[str, Any], held: str) -> None:
        """Answer route 6 for `priced`, the stored copy `copy_id` in other prices, with
        `defined`, the recorded definition of `held`, over the copy's window and with the
        roles it opens."""
        body = json.loads(json.dumps(defined["body"]).replace(held, priced))
        copied = self._copies[entry.apis_key("GET", f"/v2/datasets/{copy_id}", None)]["body"]
        for kept in {"window", "open_roles"} & copied["definition"].keys():
            body["definition"][kept] = copied["definition"][kept]
        key = entry.apis_key("GET", f"/v2/datasets/{priced}", None)
        self._copies[key] = {"status": 200, "body": body}

    async def apis_exchange(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path + (f"?{request.url.query.decode()}" if request.url.query else "")
        body = json.loads(request.content) if request.content else None
        key = entry.apis_key(request.method, path, body)
        if key not in self._recorded and (copy := self._copy(request.method, path, body)):
            self._copies.update(copy)
        if (answer := self._copies.get(key)) is not None:
            return httpx2.Response(
                answer["status"],
                json=answer["body"],
                headers={"location": answer["location"]} if answer.get("location") else None,
            )
        return await super().apis_exchange(request)

    def _copy(self, method: str, path: str, body: Any) -> dict[str, dict[str, Any]]:
        """The exchanges of a copy over the window `body` sets, with the roles it opens, made
        from a recorded copy of the same base over another window, else from the base
        itself. Empty where the recording holds neither or `body` is not a window edit."""
        if method != "POST" or path != "/v2/datasets" or not isinstance(body, dict):
            return {}
        base, edits = body.get("base"), body.get("set") or {}
        window = edits.get("window")
        if window is None or set(body) != {"base", "set"}:
            return {}
        if not set(edits) <= {"window", "open_roles"}:
            return {}
        for answer in self._recorded_as(base):
            recorded_id = answer["body"]["id"]
            copy_id = "spec_" + hashlib.sha256(rfc8785.dumps(body)).hexdigest()[:32]
            self.made_from[copy_id] = recorded_id
            stored = {**answer["body"]["definition"], **edits}

            def moved(value: Any, recorded_id: str = recorded_id, copy_id: str = copy_id) -> Any:
                return json.loads(json.dumps(value).replace(recorded_id, copy_id))

            definition = moved({**answer["body"], "definition": stored})
            described = self._recorded.get(
                entry.apis_key("POST", "/v2/search/resolve", {"base": recorded_id})
            )
            if recorded_id == base and base in self._found:
                described = {
                    "status": 200,
                    "body": {**self._answered[base], "parts": [self._found[base]]},
                }
            if (
                described is not None
                and window == {"kind": "latest"}
                and (found := self._found.get(base)) is not None
            ):
                part = json.loads(json.dumps(found).replace(base, recorded_id))
                described = {**described, "body": {**described["body"], "parts": [part]}}
            copies = {
                entry.apis_key(method, path, body): {**moved(answer), "body": definition},
                entry.apis_key("GET", f"/v2/datasets/{copy_id}", None): {
                    "status": 200,
                    "body": definition,
                },
            }
            if described is not None:
                copies[entry.apis_key("POST", "/v2/search/resolve", {"base": copy_id})] = moved(
                    described
                )
            return copies
        return {}

    def _recorded_as(self, base: str) -> Iterator[dict[str, Any]]:
        """Route 5's recorded answers to a window edit of `base`, then `base` itself as
        route 5 answers for it."""
        for key, answer in self._recorded.items():
            if not key.startswith(f"{entry.APIS_EXCHANGE} POST /v2/datasets {{"):
                continue
            sent = json.loads(key.split(" ", 3)[3])["body"]
            if sent.get("base") == base and set(sent.get("set") or {}) == {"window"}:
                yield answer
        path = f"/v2/datasets/{base}"
        if (defined := self._defined.get(entry.apis_key("GET", path, None))) is not None:
            yield {"status": 201, "location": path, "body": defined["body"]}


class _CopyPrices(entry.TranslationCalls):
    """The recorded translation, answering the edit that reads a copy `surface` stored in
    other prices with the recorded answer to the same edit of the recorded copy it was
    made from, under a dataset id of its own that `surface` then defines."""

    def __init__(
        self,
        held: dict[str, Any],
        *,
        schemas: Any,
        surface: _WindowCopies,
        recorded: Mapping[str, Any],
    ) -> None:
        super().__init__(held, schemas=schemas)
        self._held_calls = held.get("calls") or {}
        self._surface = surface
        self._recorded = recorded

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        copy_id = str(arguments.get("spec_id"))
        made_from = self._surface.made_from.get(copy_id)
        key = entry.surface_key(op, {**arguments, "spec_id": made_from})
        if made_from is None or key not in self._held_calls:
            return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        answer = json.dumps(self._held_calls[key])
        [part] = json.loads(answer)["meta"][SEARCH_ANSWER_META_KEY]["parts"]
        priced_from = part["dataset"]["id"]
        priced = "spec_" + hashlib.sha256((copy_id + priced_from).encode()).hexdigest()[:32]
        defined = self._recorded[entry.apis_key("GET", f"/v2/datasets/{priced_from}", None)]
        self._surface.define(copy_id, priced, defined, priced_from)
        moved = answer.replace(priced_from, priced).replace(made_from, copy_id)
        return ToolCallResult.model_validate_json(moved)


async def admitted(task: Any, payload: Any, *, copies: bool = False) -> dict[str, Any]:
    """The entry's state once `propose_plan` admits `payload`, translation not run.
    With `copies`, route 5 stores a copy over any window the recording lacks one for
    (`_WindowCopies`)."""
    recording = recordings.load_recording(task.id)
    surface = _WindowCopies(recording.get("tools") or {}) if copies else None
    run = await validate.accepted_run(task, recording, payload, surface=surface)
    assert run.plan is not None, run.calls[-1]["response"]
    return run.state


async def compiled(
    task: Any, payload: Any, translation: Any, *, surface: entry.RecordedSurface | None = None
) -> tuple[str, dict[str, Any]]:
    """The canonical revision of the workflow `payload` compiles to, and the entry's
    state. The planner's own calls go to `surface`, by default the task's recording."""
    translation.misses.clear()
    run = await validate.accepted_run(
        task, recordings.load_recording(task.id), payload, translation, surface=surface
    )
    assert run.error is None, run.error
    assert run.plan is not None, run.calls[-1]["response"]
    assert validate.translation_faults(run, translation) == []
    plan = load_plan(run.state)
    assert plan is not None and plan.workflow is not None
    return workflow_revision(plan.workflow), run.state


class _EveryDonor(entry.RecordedSurface):
    """A recorded surface that also answers a search across every donor, which the
    recording never asked for: with the part of its search that names a donor, that donor
    left open, as the dataset whose recorded definition (route 6) leaves it open."""

    def __init__(self, recording: dict[str, Any]) -> None:
        super().__init__(recording["tools"])
        [answer] = [search["answer"] for search in recording["searches"]]
        [part] = [
            part
            for part in answer["parts"]
            if any(name["kind"] == "provider" for name in part["names"])
        ]
        [dataset] = [
            exchange["body"]["id"]
            for key, exchange in recording["tools"].items()
            if key.startswith(f"{entry.APIS_EXCHANGE} GET /v2/datasets/")
            and exchange["body"]["definition"].get("open_roles") == ["provider"]
        ]
        every = {"about": "origin:", "kind": "provider", "label": "72 providers"}
        names = [name for name in part["names"] if name["kind"] != "provider"]
        opened = {
            **part,
            "index": 0,
            "dataset": {"id": dataset, "href": f"/v2/datasets/{dataset}"},
            "names": [*names, {**every, "origin": "asked"}],
            "entity_axes": [{"members": 72, "role": "provider"}],
            "alternatives": [],
            "departures": [],
        }
        self._every_donor = {**answer, "status": "definite", "parts": [opened]}

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        if op != "search":
            return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        [asked] = cast("list[dict[str, Any]]", arguments["parts"])
        assert asked["open_roles"] == ["donor"]
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: self._every_donor})


# What the graph resolves the label of every official donor's total to, which a
# recording holds only where its own payloads name it.
_OFFICIAL_DONORS = {
    "official donors (DAC)": {
        "dcid": "DACOfficialDonors",
        "entity_type": "aggregate",
        "name": "official donors (DAC)",
    }
}


async def _planned_draft(
    task_id: str,
    steps: list[dict[str, Any]],
    *asks: AskedOutput,
    surface: Callable[[dict[str, Any]], entry.RecordedSurface] | None = None,
    ends: Mapping[str, int] | None = None,
    opened: Collection[str] = (),
    latest: Collection[str] = (),
    declined: Sequence[Mapping[str, Any]] = (),
    resolved: Mapping[str, dict[str, str] | None] | None = None,
    nodes: Mapping[EntityKey, tuple[str, ...]] | None = None,
) -> tuple[Draft, Readings, Proposal, Plan]:
    """A draft of `steps` for `asks` over task `task_id`'s recording, the readings and
    proposal it lowers with, and its compiled plan. A read's `spec` is the start of its
    reading's spec_id, `ends` gives a reading, by the same, another last year, `opened` names
    those that run to the newest data, and `latest` those over their latest year alone. The
    draft is lowered as a `plan` call lowers it. The planner's calls are answered by `surface`
    of the recording where given, and `resolved` adds names to the recording's resolve door,
    each with the graph entity it answers or `None`. `nodes` are the graph nodes the user
    picked for a name. Fails where admission or the compiler refuses."""
    entry.quiet_logs()
    [task] = [task for task in TASKS if task.id == task_id]
    recording = recordings.load_recording(task_id)
    asked = task.model_copy(update={"asks": list(asks)})
    readings = Readings.from_state((await validate.served_state(asked, recording)).state)
    readings = dataclasses.replace(readings, nodes=nodes or {})

    def pin(start: str) -> str:
        [spec_id] = [spec_id for spec_id in readings.readings if spec_id.startswith(start)]
        return spec_id

    for start, end in (ends or {}).items():
        reading = readings.readings[pin(start)]
        assert reading.window is not None
        moved = dataclasses.replace(reading, window=(reading.window[0], end))
        readings = dataclasses.replace(
            readings, readings={**readings.readings, reading.spec_id: moved}
        )
    for start in opened:
        reading = dataclasses.replace(readings.readings[pin(start)], open_end=True)
        readings = dataclasses.replace(
            readings, readings={**readings.readings, reading.spec_id: reading}
        )
    for start in latest:
        reading = readings.readings[pin(start)]
        assert reading.window is not None
        newest = (reading.window[1], reading.window[1])
        reading = dataclasses.replace(reading, window=newest, latest_year=True)
        readings = dataclasses.replace(
            readings, readings={**readings.readings, reading.spec_id: reading}
        )
    pinned = [step | {"spec": pin(step["spec"])} if "spec" in step else step for step in steps]
    program = {"steps": pinned, "declined": list(declined)}
    *_, draft = lower_settling(Draft.model_validate(program), readings)
    proposal = lower(draft, readings)
    payload = validate.Payload("draft", arguments(proposal), None, "none", asks=list(asks))
    held = dict(recording.get("translation") or {})
    held["resolved"] = _OFFICIAL_DONORS | (held.get("resolved") or {}) | dict(resolved or {})
    schemas = await validate.tool_schemas()
    reads = surface(recording) if surface else None
    translation = (
        _CopyPrices(held, schemas=schemas, surface=reads, recorded=recording["tools"])
        if isinstance(reads, _WindowCopies)
        else entry.TranslationCalls(held, schemas=schemas)
    )
    _, state = await compiled(task, payload, translation, surface=reads)
    plan = load_plan(state)
    assert plan is not None and plan.workflow is not None
    return draft, readings, proposal, plan


async def _lowered_plan(
    task_id: str, steps: list[dict[str, Any]], *asks: AskedOutput, **options: Any
) -> tuple[Proposal, Plan]:
    """The proposal and the plan of `_planned_draft`, with its `options`."""
    _, _, proposal, plan = await _planned_draft(task_id, steps, *asks, **options)
    return proposal, plan


async def _compiled_draft(
    task_id: str, spec: str, steps: list[dict[str, Any]], *asks: AskedOutput, **options: Any
) -> tuple[Draft, Readings, Proposal, Plan]:
    """`_planned_draft` of `steps` after a read `oda` of the reading whose spec_id starts
    `spec`."""
    oda = {"id": "oda", "op": "read", "spec": spec}
    return await _planned_draft(task_id, [oda, *steps], *asks, **options)


async def _lowered_and_compiled(
    task_id: str,
    spec: str,
    steps: list[dict[str, Any]],
    *asks: AskedOutput,
    surface: Callable[[dict[str, Any]], entry.RecordedSurface] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """The requirements by id, and each compiled step's arguments by id, of a draft of
    `steps` after a read `oda` of the reading whose spec_id starts `spec` (`_lowered_plan`)."""
    oda = {"id": "oda", "op": "read", "spec": spec}
    proposal, plan = await _lowered_plan(task_id, [oda, *steps], *asks, surface=surface)
    assert plan.workflow is not None
    return (
        {r["id"]: r for r in proposal.evidence_requirements},
        {step.id: step.args for step in plan.workflow.steps},
    )


_SPEC = "spec_00000000000000000000000000000000"
_OTHER_SPEC = "spec_" + "1" * 32
_KENYA_AID = ("aggregate-total-aid-kenya-all-years", "spec_4208b1033")
_FRANCE_AID = ("quotient-oda-per-person-france", "spec_4d3b0d74f")
_G7_AID = ("share-g7-africa-of-g7-total-aid", "spec_1aead9e30")
_MALAWI_AID = ("rank-top-donors-malawi", "spec_b16c3fbe1")
_GDP = ("quotient-external-debt-gdp-kenya-nigeria", "spec_84036e610")


@pytest.mark.parametrize(
    ("dataset", "steps", "ask", "ends", "kept", "drawn"),
    [
        (_FRANCE_AID, [{}], {}, {}, ["oda_years"], 5),
        (
            _KENYA_AID,
            [{"op": "aggregate", "of": "oda"}],
            {"over": ("donor",), "across_years": True},
            {},
            ["oda_years"],
            None,
        ),
        (
            _MALAWI_AID,
            [{"op": "top_n", "of": "oda", "by": "donor", "n": 3}],
            {"by": ("donor",), "across_years": True},
            {},
            ["oda_years"],
            None,
        ),
        (
            _MALAWI_AID,
            [{"op": "share_of_total", "of": "oda", "over": "donor"}],
            {"by": ("donor",)},
            {},
            ["oda_years"],
            5,
        ),
        (
            _G7_AID,
            [{"op": "share_of_total", "of": "oda", "over": "recipient"}],
            {},
            {},
            ["oda_years", "oda_whole_years"],
            5,
        ),
        (
            _FRANCE_AID,
            [
                {"id": "people", "op": "read", "spec": "spec_53ff69d7e", "last": 5},
                {"op": "share_of", "of": "oda", "per": "people", "how": "ratio", "over": "none"},
            ],
            {},
            {"spec_53ff69d7e": 2023},
            ["oda_years", "people_years"],
            5,
        ),
        (_FRANCE_AID, [{"op": "change_over", "of": "oda"}], {}, {}, ["oda_years"], None),
        (
            _FRANCE_AID,
            [
                {"id": "people", "op": "read", "spec": "spec_53ff69d7e", "last": 5},
                {
                    "id": "each",
                    "op": "share_of",
                    "of": "oda",
                    "per": "people",
                    "how": "ratio",
                    "over": "none",
                },
                {"op": "change_over", "of": "each"},
            ],
            {},
            {"spec_53ff69d7e": 2023},
            ["oda_years", "people_years"],
            None,
        ),
        (
            _GDP,
            [
                {"id": "kenya", "op": "filter", "of": "oda", "keep": ["Kenya"]},
                {"id": "nigeria", "op": "filter", "of": "oda", "keep": ["Nigeria"]},
                {"op": "compare", "of": "kenya", "with": "nigeria"},
            ],
            {},
            {},
            ["oda_years"],
            5,
        ),
    ],
    ids=[
        "read",
        "sum",
        "ranking",
        "share-of-an-open-side",
        "share-of-a-total",
        "ratio-of-two-ends",
        "change",
        "change-in-a-ratio-of-two-ends",
        "comparison",
    ],
)
@pytest.mark.parametrize("opened", [False, True], ids=["fixed", "open"])
async def test_the_latest_five_years_are_one_window_that_moves_in_every_shape(
    dataset: tuple[str, str],
    steps: list[dict[str, Any]],
    ask: dict[str, Any],
    ends: dict[str, int],
    kept: list[str],
    drawn: int | None,
    opened: bool,
) -> None:
    """Reads that state `last` 5 are admitted and compile under each common step, over
    readings that end in a year or run to the newest: every read is kept to the same five years, the last of them the earliest of the datasets' own,
    and a change with no years of its own runs over them. The card's label and the count its
    chart is titled by (`result_latest_years`) say five."""
    task_id, spec = dataset
    read = {"id": "oda", "op": "read", "spec": spec, "last": 5}
    # The last step is the answer; a row with no step of its own answers with the read.
    if steps == [{}]:
        draft = [read | {"ask": 0}]
    else:
        *between, last = steps
        draft = [read, *between, last | {"id": "answer", "ask": 0}]

    proposal, plan = await _lowered_plan(
        task_id,
        draft,
        AskedOutput(text="over the latest five years", **ask),
        surface=lambda recording: _WindowCopies(recording["tools"]),
        ends=ends,
        opened=[spec, *ends] if opened else (),
    )

    assert plan.workflow is not None
    compiled_steps = {step.id: step.args for step in plan.workflow.steps}
    windows = {
        step_id: [(p["op"], p["value"], p["rolling"]["offset"]) for p in args["predicates"]]
        for step_id, args in compiled_steps.items()
        if step_id.endswith("_years")
    }
    assert sorted(windows) == sorted(kept)
    [window] = {tuple(bounds) for bounds in windows.values()}
    (_, first, back), (_, newest, latest) = window
    assert (back, latest, int(newest) - int(first)) == (-4, 0, 4)
    for end in ends.values():
        assert newest == str(end)
    assert {step_label(step_id, plan).split(" (")[0] for step_id in kept} == {
        "Keep the latest 5 years"
    }
    [output] = proposal.answered[0]["outputs"]
    assert result_latest_years(plan, output) == drawn
    answer = compiled_steps.get("answer", {})
    if steps[-1].get("op") == "change_over":
        assert (answer["window_start"], answer["window_end"]) == (first, newest)
        assert answer["rolling"]["window_start"]["offset"] == -4


@pytest.mark.parametrize("opened", [False, True], ids=["fixed", "open"])
@pytest.mark.parametrize(
    ("read", "keep", "refused"),
    [({"last": 5}, "year>=2023", True), ({}, "year>=2010", False)],
    ids=["latest-years", "every-year"],
)
async def test_a_change_from_a_fixed_year_is_refused_over_latest_years_alone(
    read: dict[str, Any], keep: str, refused: bool, opened: bool
) -> None:
    """The latest five years leave a fixed first year behind as the data grows, so a change
    from it is refused; over a read of every year it holds."""
    task_id, spec = _FRANCE_AID
    steps = [
        {"id": "oda", "op": "read", "spec": spec, **read},
        {"id": "kept", "op": "filter", "of": "oda", "keep": [keep]},
        {"id": "answer", "op": "change_over", "of": "kept", "ask": 0},
    ]
    planned = _lowered_plan(
        task_id,
        steps,
        AskedOutput(text="change since a year"),
        surface=lambda recording: _WindowCopies(recording["tools"]),
        opened=[spec] if opened else (),
    )

    if refused:
        with pytest.raises(AssertionError, match="rolling_years_run_out"):
            await planned
        return
    _, plan = await planned
    assert plan.workflow is not None
    [answer] = [step.args for step in plan.workflow.steps if step.id == "answer"]
    assert answer["window_start"] == "2010"
    assert "window_start" not in (answer.get("rolling") or {})


_UGANDA_AID = ("comparison-uganda-health-education-aid", "spec_69e5f0e1")
_GHANA_GDP = ("series-gdp-ghana", "spec_09e0ec54")
_WORLD_GROWTH = ("rank-fastest-gdp-growth", "spec_f7821e61")
_FRANCE_TO_AFRICA = ("series-france-oda-africa", "spec_0caa662b5")
_DAC_AID = ("share-uk-of-dac-total-oda-over-time", "spec_479e3baf9")
_G7_AID = ("aggregate-cumulative-oda-g7-africa", "spec_7a4235e8")
_IDA_AID = ("rank-top-ida-recipients-2022", "spec_f6ec7f3d")


# The last year of the window each task's recording holds a copy over, where that is
# before the newest year of its data.
_COPIED_TO = {_FRANCE_TO_AFRICA[0]: "2024", _MALAWI_AID[0]: "2024"}


def _read(id_: str, task_id: str, spec: str) -> dict[str, Any]:
    """A read of `spec` over the years task `task_id`'s recording holds."""
    read = {"id": id_, "op": "read", "spec": spec}
    return read | ({"to": _COPIED_TO[task_id]} if task_id in _COPIED_TO else {})


def _totalled_across(task_id: str) -> list[PartyRole]:
    """The side an ask over the task's read totals: IDA's search held every recipient open."""
    return ["recipient"] if task_id == _IDA_AID[0] else []


@pytest.mark.parametrize(
    ("aid", "by", "total", "kept"),
    [
        (_UGANDA_AID, "recipient", True, True),
        (_UGANDA_AID, "country", True, True),
        (_UGANDA_AID, "donor", True, False),
        (_UGANDA_AID, "donor", False, True),
        (_GHANA_GDP, "country", False, True),
        (_GHANA_GDP, "recipient", False, True),
        (_WORLD_GROWTH, "recipient", False, False),
        (_WORLD_GROWTH, "country", False, False),
        (_FRANCE_TO_AFRICA, "donor", False, True),
        (_FRANCE_TO_AFRICA, "donor", True, True),
        (_FRANCE_TO_AFRICA, "recipient", False, False),
        (_FRANCE_TO_AFRICA, "recipient", True, False),
        (_FRANCE_TO_AFRICA, "country", False, False),
        (_DAC_AID, "donor", False, False),
        (_DAC_AID, "donor", True, False),
        (_G7_AID, "donor", False, False),
        (_IDA_AID, "donor", True, True),
    ],
    ids=[
        "one-recipient",
        "one-country",
        "donors-summed",
        "donors-read",
        "one-place",
        "one-place-as-recipient",
        "world",
        "world-as-recipient",
        "one-donor",
        "one-donor-totalled",
        "region",
        "region-totalled",
        "region-as-country",
        "dac-countries",
        "dac-countries-totalled",
        "g7",
        "agency-totalled",
    ],
)
async def test_an_answer_read_for_one_country_lists_every_country_it_has(
    aid: tuple[str, str], by: BreakdownWord, total: bool, kept: bool
) -> None:
    """An ask by a side that reads one country there, named as the recipient, the donor or a
    place with no role, has that country's figure as its whole list, and an agency's figure is
    the whole list of one agency. A total of every donor
    drops the donors an ask lists, and the figure of the World, a region or a group of donors
    drops its countries."""
    task_id, spec = aid
    steps: list[dict[str, Any]] = [_read("read", task_id, spec)]
    if total:
        steps.append({"id": "total", "op": "aggregate", "of": "read"})
    steps[-1]["ask"] = [0]
    asked = AskedOutput(text="figures by year", by=[by], over=_totalled_across(aid[0]))
    planned = _lowered_plan(
        task_id,
        steps,
        asked,
        surface=lambda recording: _WindowCopies(recording["tools"], recording["searches"]),
    )

    if not kept:
        with pytest.raises(AssertionError, match="ask_role_dropped"):
            await planned
        return
    _, plan = await planned
    assert plan.answered[0].outputs


_UGANDA_PAIR = (_UGANDA_AID[0], ("spec_69e5f0e1", "spec_5739172b"))
_AFRICA_PAIR = (_FRANCE_TO_AFRICA[0], (_FRANCE_TO_AFRICA[1],) * 2)
_DAC_PAIR = (_DAC_AID[0], (_DAC_AID[1],) * 2)


@pytest.mark.parametrize(
    ("aid", "read", "total", "by", "kept"),
    [
        (_UGANDA_PAIR, {}, {}, "recipient", True),
        (_UGANDA_PAIR, {"across": ["donor"]}, {}, "recipient", True),
        (_UGANDA_PAIR, {"across": ["recipient"]}, {"by": "recipient"}, "recipient", True),
        (_AFRICA_PAIR, {}, {}, "recipient", False),
        (_DAC_PAIR, {}, {}, "donor", False),
    ],
    ids=["one-recipient", "over-donors", "by-recipient", "region", "dac-countries"],
)
async def test_a_difference_of_two_totals_answers_an_ask_by_a_side_with_one_country(
    aid: tuple[str, tuple[str, str]],
    read: dict[str, Any],
    total: dict[str, Any],
    by: BreakdownWord,
    kept: bool,
) -> None:
    """Health aid compared with education aid to one recipient, one ask by recipient: the
    difference alone answers it, as each draft the planner sent states it. The difference
    of a region's or a group's totals lists none of its countries."""
    task_id, (one, other) = aid
    steps: list[dict[str, Any]] = [
        {"id": "one", "op": "read", "spec": one, **read},
        {"id": "other", "op": "read", "spec": other, **read},
        {"id": "one_total", "op": "aggregate", "of": "one", **total},
        {"id": "other_total", "op": "aggregate", "of": "other", **total},
        {**_GAP, "of": "one_total", "with": "other_total"},
    ]
    ask = AskedOutput(text="difference by year", by=[by])
    if not kept:
        with pytest.raises(AssertionError, match="ask_role_dropped"):
            await _lowered_plan(task_id, steps, ask)
        return

    _, plan = await _lowered_plan(task_id, steps, ask)

    assert plan.answered[0].outputs == ("gap",)


_GAP = {
    "id": "gap",
    "op": "compare",
    "of": "health_total",
    "with": "education_total",
    "how": "difference",
    "ask": [0],
}
_UGANDA_READS = [
    {"id": "one", "op": "read", "spec": _UGANDA_PAIR[1][0]},
    {"id": "other", "op": "read", "spec": _UGANDA_PAIR[1][1]},
]
_PAIR_GAP = [
    {"id": "one_total", "op": "aggregate", "of": "one"},
    {"id": "other_total", "op": "aggregate", "of": "other"},
    {**_GAP, "of": "one_total", "with": "other_total"},
]


@pytest.mark.parametrize(
    ("task_id", "steps", "by", "answering"),
    [
        (
            _FRANCE_TO_AFRICA[0],
            [_read("read", *_FRANCE_TO_AFRICA) | {"ask": [0]}],
            "recipient",
            None,
        ),
        (
            _FRANCE_TO_AFRICA[0],
            [
                _read("one", *_FRANCE_TO_AFRICA),
                _read("other", *_FRANCE_TO_AFRICA),
                *_PAIR_GAP,
            ],
            "recipient",
            None,
        ),
        (
            _DAC_AID[0],
            [
                {"id": "one", "op": "read", "spec": "spec_884ee84c"},
                {"id": "other", "op": "read", "spec": _DAC_AID[1]},
                *_PAIR_GAP,
            ],
            "donor",
            {"gap", "one_total", "other_total"},
        ),
        (
            _UGANDA_PAIR[0],
            [*_UGANDA_READS, *_PAIR_GAP],
            "recipient",
            {"gap", "one_total", "other_total"},
        ),
    ],
    ids=["region", "difference-of-a-region", "uk-less-dac-countries", "uganda-less-ghana"],
)
async def test_the_draft_a_dropped_side_advises_is_admitted(
    monkeypatch: pytest.MonkeyPatch,
    task_id: str,
    steps: list[dict[str, Any]],
    by: BreakdownWord,
    answering: set[str] | None,
) -> None:
    """The advice of an `ask_role_dropped` refusal and the check of a declined breakdown read
    one test of the side, so the draft the refusal advises is admitted: a set's own figure with
    its breakdown declined, and a comparison of two parties beside a figure for each."""
    if task_id == _UGANDA_PAIR[0]:
        _uganda_served_as(monkeypatch, _UGANDA_PAIR[1][1], "Ghana", "country/GHA")
    ask = AskedOutput(text="figures by year", by=[by])
    refused, arguments_, drafted = await _proposed(task_id, steps, ask)
    assert refused["code"] == "ask_role_dropped"

    [problem] = admission_problems(refused, arguments_, tuple(step.id for step in drafted), drafted)
    fixed = {step["id"]: step for step in problem.get("fix") or ()}
    declined = [] if fixed else [json.loads(re.findall(r"\{.*\}", problem["say"])[0])]
    mended = [step | fixed.get(step["id"], {}) for step in steps]
    taken, sent, _ = await _proposed(task_id, mended, ask, declined=declined)

    assert taken["outcome"] == "ok", taken
    assert bool(declined) == (answering is None)
    [answer] = sent["answered"]
    assert set(answer["outputs"]) == (answering or {steps[-1]["id"]})


@pytest.mark.parametrize("fix", [0, 1], ids=["one-total", "each-donor"])
async def test_the_draft_a_result_scope_refusal_advises_is_admitted(fix: int) -> None:
    """A read of every donor answers an ask that names no donor, and its refusal's advice
    is followed to the word: the ask goes to the step added."""
    task_id, spec = _MALAWI_AID
    read = _read("aid", task_id, spec)
    ask = AskedOutput(text="the aid given to Malawi", over=["donor"])
    refused, arguments_, drafted = await _proposed(task_id, [read | {"ask": [0]}], ask)
    assert refused["code"] == "result_scope_unstated"

    [problem] = admission_problems(refused, arguments_, tuple(step.id for step in drafted), drafted)
    taken, sent, _ = await _proposed(task_id, [read, problem["fix"][fix]], ask)

    assert taken["outcome"] == "ok", taken
    [answer] = sent["answered"]
    assert answer["outputs"] == [problem["fix"][fix]["id"]]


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
    task_id, spec = _MALAWI_AID
    taken, sent, drafted = await _proposed(
        task_id, [_read("aid", task_id, spec), *steps], AskedOutput(text="aid to Malawi", **ask)
    )

    assert taken["outcome"] == "ok", taken
    assert {step.id: step.by for step in drafted}["each"] == by
    assert sent["answered"] == [{"ask": 0, "outputs": answered}]


async def test_a_change_of_a_list_its_ask_totals_across_is_refused_with_the_total() -> None:
    """A step reads the list, so the server leaves it as drafted; the refusal gives the total
    to compute from, and the change of that total is admitted."""
    task_id, spec = ("rank-donor-each-year-kenya", "spec_af1bf0f")
    read = _read("aid", task_id, spec)
    change = {"id": "change", "op": "change_over", "of": "each", "ask": [0]}
    ask = AskedOutput(text="the change in aid", over=["donor"])
    refused, arguments_, drafted = await _proposed(task_id, [read, _EACH_DONOR, change], ask)
    assert refused["code"] == "result_scope_unstated"

    ids = tuple(step.id for step in drafted)
    [problem] = admission_problems(refused, arguments_, ids, drafted)
    [total] = problem["fix"]
    taken, *_ = await _proposed(task_id, [read, total, change | {"of": total["id"]}], ask)

    assert problem["step"] == "change"
    assert taken["outcome"] == "ok", taken


async def test_a_difference_of_one_agencys_totals_answers_an_ask_by_donor() -> None:
    """An agency is no set: its own figure is the whole list, so the comparison needs no word."""
    task_id, spec = _IDA_AID
    reads = [{"id": id_, "op": "read", "spec": spec} for id_ in ("one", "other")]
    ask = AskedOutput(text="the two compared", by=["donor"], over=["recipient"])

    taken, sent, _ = await _proposed(task_id, [*reads, *_PAIR_GAP], ask)

    assert taken["outcome"] == "ok", taken
    assert sent["answered"] == [{"ask": 0, "outputs": ["gap"]}]


@pytest.mark.parametrize("plain", ["one", "other"])
async def test_a_group_one_of_two_sources_states_is_read_as_a_group(plain: str) -> None:
    """One source states DAC countries as a group and the other names them as a plain party: the
    pair reads the group's own figure whichever comes first."""
    task_id, spec = _DAC_AID
    steps = [{"id": id_, "op": "read", "spec": spec} for id_ in ("one", "other")] + _PAIR_GAP
    ask = AskedOutput(text="the two compared", by=["donor"])
    _, body, _ = await _proposed(task_id, steps, ask)
    [task] = [task for task in TASKS if task.id == task_id]
    state = (await validate.served_state(task, recordings.load_recording(task_id))).state
    requirements = [
        TypeAdapter(EvidenceRequirement).validate_python(
            r | ({"source_spec_id": _THIRD_SPEC} if r["id"] == plain else {})
        )
        for r in body["evidence_requirements"]
    ]
    [stated] = {r["source_spec_id"] for r in body["evidence_requirements"] if "source_spec_id" in r}
    source = SourceReadings.of_shown(held_sources(state)).get(stated)
    assert source is not None and source.groups
    read = {stated: source, _THIRD_SPEC: source.model_copy(update={"groups": ()})}

    whole = sets_read_whole(
        [AskBreakdown(ask=0, by=("donor",))],
        [AskAnswer(ask=0, outputs=("gap",))],
        requirements,
        cast(SourceReadings, read),
    )

    assert whole == {0: ("donor",)}


@pytest.mark.parametrize(("held", "declines"), [(["donor"], True), (["donor", "recipient"], False)])
def test_a_side_a_read_can_keep_is_not_offered_a_decline(held: list[str], declines: bool) -> None:
    """Admission refuses the decline of a side a read can keep, so the words offer one only for
    the side none can."""
    steps = Draft.model_validate({"steps": _ONE_TOTAL}).steps
    dropped = {"ask": 0, "by": ["donor", "recipient"], "together": ["donor", "recipient"]}

    [problem] = admission_problems(
        {"code": "ask_role_dropped", "detail": {"dropped": [dropped | {"held": held}]}},
        {"evidence_requirements": [{"id": "health", "across": ["donor"]}]},
        tuple(step.id for step in steps),
        steps,
    )

    assert problem["step"] == "health_total"
    assert ("breakdown_not_kept" in problem["say"]) is declines


async def test_one_refusal_names_every_side_an_answer_drops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A region's own figure totalled by recipient drops the donors, and lists no recipient. One refusal says to keep the
    donors and decline the rest, and the draft doing both is admitted."""
    task_id, spec = _UGANDA_AID
    _uganda_served_as(monkeypatch, spec, "Africa (DAC)", "africa")
    ask = AskedOutput(text="aid from each donor to each recipient", by=["donor", "recipient"])
    read = {"id": "read", "op": "read", "spec": spec}
    total = {"id": "total", "op": "aggregate", "of": "read", "by": "recipient", "ask": [0]}

    refused, body, drafted = await _proposed(task_id, [read, total], ask)

    [dropped] = refused["detail"]["dropped"]
    assert (dropped["by"], dropped["held"]) == (["donor", "recipient"], ["donor"])
    [problem] = admission_problems(refused, body, ("read", "total"), drafted)
    declined = [json.loads(re.findall(r"\{.*\}", problem["say"])[0])]
    taken, *_ = await _proposed(task_id, [read | {"ask": [0]}], ask, declined=declined)
    assert taken["outcome"] == "ok", taken


@pytest.mark.parametrize(
    ("alone", "declined", "whole"),
    [(True, [0], {0: ("recipient",)}), (True, [], {}), (False, [0], {})],
    ids=["declined", "not-declined", "side-open"],
)
def test_a_declined_side_no_source_names_stays_a_set_where_it_is_read_alone(
    alone: bool, declined: list[int], whole: dict[int, tuple[str, ...]]
) -> None:
    draft = Draft.model_validate({"steps": [{**_HEALTH, "ask": [0]}]})
    [read] = lower(draft, _two_flows("Africa", "Africa", "recipient")).evidence_requirements
    donor = {"name": "France", "role": "donor"}
    sides = (
        {"entities": [donor, {"name": "Africa", "role": "recipient"}], "across": []}
        if alone
        else {"entities": [donor], "across": ["recipient"]}
    )

    found = sets_read_whole(
        [AskBreakdown(ask=0, by=("recipient",))],
        [AskAnswer(ask=0, outputs=("health",))],
        [TypeAdapter(EvidenceRequirement).validate_python(read | sides)],
        cast(SourceReadings, {}),
        declined=declined,
    )

    assert found == whole


async def test_a_decline_of_a_side_the_answer_can_list_is_refused() -> None:
    task_id, spec = _UGANDA_AID
    steps = [
        {"id": "read", "op": "read", "spec": spec},
        {"id": "total", "op": "aggregate", "of": "read", "ask": [0]},
    ]
    decline = {"ask": 0, "why": "breakdown_not_kept"}

    refused, *_ = await _proposed(
        task_id, steps, AskedOutput(text="figures by year", by=["donor"]), declined=[decline]
    )

    assert refused["code"] == "decline_unearned"


async def _proposed(
    task_id: str,
    steps: list[dict[str, Any]],
    ask: AskedOutput,
    *,
    declined: Sequence[Mapping[str, Any]] = (),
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

    program = {"steps": [pinned(step) for step in steps], "declined": list(declined)}
    *_, draft = lower_settling(Draft.model_validate(program), readings)
    body = arguments(lower(draft, readings))
    payload = validate.Payload("draft", body, None, "none", asks=[ask])
    run = await validate.accepted_run(
        task, recording, payload, surface=_WindowCopies(recording["tools"], recording["searches"])
    )
    return run.calls[-1]["response"], body, draft.steps


def _uganda_served_as(monkeypatch: pytest.MonkeyPatch, spec: str, name: str, node: str) -> None:
    """Serve the flow to Uganda whose spec_id starts `spec` as one to `name`, the node `node`."""
    served = validate.served_state

    def renamed(value: Any, *, inside: bool = False) -> Any:
        if isinstance(value, Mapping):
            inside = inside or any(
                str(value.get(key) or "").startswith(spec) for key in ("spec_id", "dataset")
            )
            return {
                key: renamed(one, inside=inside or str(key).startswith(spec))
                for key, one in value.items()
            }
        if isinstance(value, list):
            return [renamed(one, inside=inside) for one in value]
        if inside and isinstance(value, str):
            return value.replace("Uganda", name).replace("country/UGA", node)
        return value

    async def serve(*args: Any, **kwargs: Any) -> Any:
        found = await served(*args, **kwargs)
        found.state.update(renamed(found.state))
        return found

    monkeypatch.setattr(validate, "served_state", serve)


def _two_flows(
    health: str, education: str, side: str, *, by: tuple[BreakdownWord, ...] = ()
) -> Readings:
    """Two readings of aid by every donor, one to each named recipient of a comma list, for an
    ask that lists its answer `by` those sides."""

    def aid(spec: str, names: str) -> Reading:
        parties = tuple(Party(name=name, role=side) for name in names.split(", "))
        return Reading(spec_id=spec, window=(2015, 2023), parties=parties, across=("donor",))

    read = {_SPEC: aid(_SPEC, health), _OTHER_SPEC: aid(_OTHER_SPEC, education)}
    return Readings(question="q", asks=(Ask(text="q", by=by),), readings=read)


_HEALTH = {"id": "health", "op": "read", "spec": _SPEC}
_EDUCATION = {"id": "education", "op": "read", "spec": _OTHER_SPEC}
_THIRD_SPEC = "spec_" + "9" * 32
_TWO_TOTALS = [
    _HEALTH,
    _EDUCATION,
    {"id": "health_total", "op": "aggregate", "of": "health"},
    {"id": "education_total", "op": "aggregate", "of": "education"},
]
_ONE_TOTAL = [_HEALTH, {"id": "health_total", "op": "aggregate", "of": "health", "ask": [0]}]


def _dropped(
    proposal: Proposal, by: BreakdownWord, *, over: tuple[BreakdownWord, ...] = ()
) -> dict[int, tuple[BreakdownWord, ...]]:
    """What admission's `ask_role_dropped` refusal of `proposal` names, empty where it is taken."""
    try:
        _admitted(proposal, "q", by=(by,), over=over)
    except ValidationError as refused:
        causes = [error.get("ctx", {}).get("error") for error in refused.errors()]
        [cause] = [cause for cause in causes if isinstance(cause, AskRoleDroppedError)]
        return cause.dropped
    return {}


def test_a_difference_of_totals_for_two_recipients_drops_the_recipient() -> None:
    draft = Draft.model_validate({"steps": [*_TWO_TOTALS, _GAP]})
    proposal = lower(draft, _two_flows("Kenya", "Ghana", "recipient"))

    assert _dropped(proposal, "recipient", over=("donor",)) == {0: ("recipient",)}


_TOP_YEARS = {"id": "top", "op": "top_n", "by": "period", "n": 3, "ask": [1]}
_GDP_READ = {"id": "gdp", "op": "read", "spec": _THIRD_SPEC}
_BURDEN = {"id": "burden", "op": "share_of", "of": "gap", "per": "gdp", "how": "ratio"}


@pytest.mark.parametrize(
    ("readers", "joined", "declined", "kept"),
    [
        ([{**_TOP_YEARS, "of": "gap"}], [0, 1], [], []),
        (
            [
                {"id": "high", "op": "filter", "of": "gap", "keep": ["Kenya"], "by": "recipient"},
                {**_TOP_YEARS, "of": "high"},
            ],
            [0, 1],
            [],
            [],
        ),
        ([_GDP_READ, {**_BURDEN, "ask": [1]}], [0], [1], []),
        ([_GDP_READ, _BURDEN, {**_TOP_YEARS, "of": "burden"}], [0], [1], []),
        ([{**_GDP_READ, "ask": [1]}, {**_BURDEN, "ask": [1]}], [0], [], ["gdp"]),
    ],
    ids=["ranked", "filtered-then-ranked", "third-read", "third-read-ranked", "read-answers-too"],
)
def test_the_join_in_place_of_a_comparison_leaves_out_the_steps_reading_it(
    readers: list[dict[str, Any]], joined: list[int], declined: list[int], kept: list[str]
) -> None:
    """No step reads a join, so the draft holding the fix is admitted only without the ones
    that read the comparison. The join answers the asks its two sides answer in full, and the
    words decline one that rests on another read, unless a step left in the draft answers it."""
    draft = Draft.model_validate({"steps": [*_TWO_TOTALS, _GAP, *readers]})
    readings = _two_flows("Kenya", "Kenya", "recipient")
    gdp = Reading(spec_id=_THIRD_SPEC, window=(2015, 2023), parties=(Party(name="Kenya"),))
    readings = dataclasses.replace(readings, readings={**readings.readings, _THIRD_SPEC: gdp})

    [problem] = translation_problems(
        {
            "outcome": "invalid_input",
            "kind": "requirement_unmeetable",
            "requirement_id": "health",
            "reason": "operation 'gap' pairs requirement 'health' with another.",
            "unreconciled": "gap",
        },
        tuple(step.id for step in draft.steps),
        draft.steps,
    )

    [fix] = problem["fix"]
    assert (fix["id"], fix["op"], fix["ask"]) == ("gap", "join", joined)
    words, _, names = problem["say"].partition("leave out")
    assert set(re.findall(r"\w+", names)) == {step["id"] for step in readers} - set(kept)
    declines = [json.loads(found) for found in re.findall(r"\{.*?\}", words)]
    assert [entry_["ask"] for entry_ in declines] == declined
    left = [step for step in readers if step["id"] in kept]
    mended = Draft.model_validate({"steps": [*_TWO_TOTALS, *left, fix], "declined": declines})
    plan = _admitted(lower(mended, readings), "q", asks=("q", "top years"))
    outputs = dict.fromkeys(joined, ("gap",))
    if kept:
        outputs[1] = (kept[0],)
    assert {answer.ask: answer.outputs for answer in plan.answered} == outputs
    assert [decline.ask_ref for decline in plan.declined] == declined


@pytest.mark.parametrize("count", [8, 40], ids=["said-whole", "past-the-cap"])
def test_a_cut_of_the_words_for_a_join_loses_only_steps_to_leave_out(count: int) -> None:
    """What to change is said whole past `SAY_CHARS`, up to `REMEDY_CHARS`: beyond it the
    names in the middle go, and the decline to add stays."""
    long = [f"a_long_step_name_that_takes_much_room_{number}" for number in range(count)]
    chain = [
        {"id": id_, "op": "filter", "of": of, "keep": ["Kenya"], "by": "recipient"}
        for id_, of in zip(long, ["gap", *long], strict=False)
    ]
    ranked = {**_BURDEN, "of": long[-1], "ask": [1]}
    draft = Draft.model_validate({"steps": [*_TWO_TOTALS, _GAP, *chain, _GDP_READ, ranked]})

    [problem] = translation_problems(
        {"kind": "requirement_unmeetable", "requirement_id": "health", "unreconciled": "gap"},
        tuple(step.id for step in draft.steps),
        draft.steps,
    )

    assert SAY_CHARS < len(problem["say"]) <= REMEDY_CHARS
    words, _, names = problem["say"].partition("leave out")
    assert json.loads(re.findall(r"\{.*?\}", words)[0])["ask"] == 1
    said = set(re.findall(r"\w+", names))
    left_out = {*long, "gdp", "burden"}
    assert said == left_out if count == 8 else {long[0], "gdp", "burden"} <= said


@pytest.mark.parametrize(
    ("steps", "names", "by"),
    [
        (_ONE_TOTAL, "Kenya", "donor"),
        (_ONE_TOTAL, "Kenya, Ghana", "recipient"),
        ([*_TWO_TOTALS, _GAP], "Kenya", "donor"),
        ([*_TWO_TOTALS, _GAP], "Kenya, Ghana", "recipient"),
    ],
    ids=["total-of-donors", "total-of-two", "difference-over-donors", "difference-for-two"],
)
def test_the_fix_of_a_dropped_side_is_a_draft_admission_takes(
    steps: list[dict[str, Any]], names: str, by: BreakdownWord
) -> None:
    """The refusal's fix, put in place of the steps it names, is lowered and admitted."""
    draft = Draft.model_validate({"steps": steps})
    readings = _two_flows(names, names, "recipient", by=(by,))
    proposal = lower(draft, readings)
    dropped = _dropped(proposal, by)
    assert dropped == {0: (by,)}

    [problem] = admission_problems(
        {
            "code": "ask_role_dropped",
            "detail": {"dropped": [{"ask": 0, "by": list(dropped[0])}]},
        },
        {"evidence_requirements": list(proposal.evidence_requirements)},
        tuple(step.id for step in draft.steps),
        draft.steps,
    )

    fixed = {step["id"]: step for step in problem["fix"]}
    assert problem["step"] == steps[-1]["id"] and fixed
    # The words say to keep a comparison, and to leave out a total whose ask its read answers.
    left_out = steps is _ONE_TOTAL and "health_total" not in fixed
    kept = steps[:-1] if left_out else steps
    mended = Draft.model_validate({"steps": [fixed.get(step["id"], step) for step in kept]})
    assert _dropped(lower(mended, readings), by) == {}


async def test_an_ask_by_a_side_no_read_holds_is_taken_with_its_breakdown_declined() -> None:
    """GDP has no donors: the refusal names the decline to add, and the draft holding it is
    admitted and compiled."""
    task_id, spec = _GHANA_GDP
    steps = [{"id": "gdp", "op": "read", "spec": spec, "ask": [0]}]
    ask = AskedOutput(text="figures by year", by=["donor"])
    with pytest.raises(AssertionError, match="ask_role_dropped"):
        await _lowered_plan(task_id, steps, ask)

    [problem] = admission_problems(
        {"code": "ask_role_dropped", "detail": {"dropped": [{"ask": 0, "by": ["donor"]}]}},
        {
            "evidence_requirements": [
                {"id": "gdp", "entities": [{"name": "Ghana"}]},
                {"id": "oda", "across": ["donor"]},
            ]
        },
        ("gdp", "oda"),
        # Another ask's read holds donors, which gives this one none.
        Draft.model_validate({"steps": [*steps, {**_ODA, "ask": [1]}]}).steps,
    )
    decline = json.loads(re.findall(r"\{.*\}", problem["say"])[0])

    _, plan = await _lowered_plan(task_id, steps, ask, declined=[decline])
    assert (problem["step"], plan.answered[0].outputs) == ("gdp", ("gdp",))


def _left_to_the_model(draft: Draft, readings: Readings) -> None:
    """Fails where the server applies a fix of `draft` itself, on any entry."""
    for kind in ("amendment", "repair", "pick"):
        found, settled, left = lower_settling(draft, readings, kind=kind)
        assert isinstance(found, list)
        assert (settled, left) == ([], draft)


_PAIR = [
    {"id": "oda", "op": "read", "spec": _SPEC, "last": 5},
    {"id": "all", "op": "read", "spec": _OTHER_SPEC},
    {"id": "answer", "op": "share_of", "of": "oda", "per": "all", "how": "share", "ask": [0]},
]
_ALONE = {"id": "alone", "op": "aggregate", "of": "all", "ask": [1]}


@pytest.mark.parametrize("opened", [False, True], ids=["fixed", "open"])
@pytest.mark.parametrize(
    ("years", "extra", "held"),
    [
        ({}, [], "2015 to 2023"),
        ({"from": "2015", "to": "2022"}, [], "2015 to 2022"),
        ({"from": "2016", "to": "latest"}, [], "2016 to 2023"),
        ({"from": "2022", "to": "2022"}, [], "(2022)"),
        ({"ask": [1]}, [], "2015 to 2023"),
        ({}, [_ALONE], "2015 to 2023"),
    ],
    ids=["no-years", "own-years", "own-first-year", "one-year", "answers-an-ask", "read-alone-too"],
)
def test_a_read_beside_one_of_the_latest_years_is_offered_their_count(
    years: dict[str, Any], extra: list[dict[str, Any]], held: str, opened: bool
) -> None:
    """A step over two results has one window. The read without a count is the model's to
    settle, told the years it holds, with the read as it would count them as the fix."""
    readings = _named_oda_readings()
    [reading] = readings.readings.values()
    reading = dataclasses.replace(reading, open_end=opened)
    other = dataclasses.replace(reading, spec_id=_OTHER_SPEC, window=(2015, 2023))
    readings = dataclasses.replace(readings, readings={_SPEC: reading, _OTHER_SPEC: other})
    oda, whole, answer = _PAIR
    draft = Draft.model_validate({"steps": [oda, whole | years, *extra, answer]})
    counted = {"id": "all", "op": "read", "spec": _OTHER_SPEC, "last": 5}
    # A read an ask is answered from besides keeps its years, and the step takes a second one.
    alone = bool(extra) or "ask" in years
    fix = [counted | {"id": "all_latest"}, answer | {"per": "all_latest"}] if alone else [counted]

    with pytest.raises(DraftError) as raised:
        lower(draft, readings)
    [problem] = [p for p in raised.value.problems if p.field == "last"]
    assert (problem.step, problem.code, [dict(fix) for fix in problem.fix]) == (
        "all",
        "last_not_shared",
        fix,
    )
    assert held in problem.say
    _left_to_the_model(draft, readings)


_SUM = {"id": "part", "op": "aggregate", "of": "oda", "over": "years"}
_SUM_OF_ALL = {"id": "each", "op": "aggregate", "of": "all", "over": "years"}


@pytest.mark.parametrize("opened", [False, True], ids=["fixed", "open"])
@pytest.mark.parametrize(
    ("window", "between", "added"),
    [
        ((2000, 2024), [], None),
        ((2000, 2024), [_SUM, _SUM_OF_ALL], None),
        ((2000, 2024), [_SUM, _SUM_OF_ALL | {"over": None}], None),
        ((2000, 2024), [_SUM], None),
        (
            (2000, 2024),
            [
                {"id": "part", "op": "change_over", "of": "oda"},
                {"id": "each", "op": "change_over", "of": "all"},
            ],
            None,
        ),
        ((2020, 2024), [_SUM, _SUM_OF_ALL], None),
        ((2020, 2025), [_SUM, _SUM_OF_ALL], None),
        ((2022, 2024), [], 2022),
        ((2022, 2024), [_SUM, _SUM_OF_ALL], 2022),
    ],
    ids=[
        "year-by-year",
        "summed",
        "summed-for-an-ask-across-years",
        "only-the-counted-side-summed",
        "changes",
        "summed-over-the-counted-years-alone",
        "summed-past-the-counted-years",
        "from-a-later-year",
        "summed-from-a-later-year",
    ],
)
def test_the_server_sets_no_years_on_a_read_beside_a_counted_one(
    window: tuple[int, int], between: list[dict[str, Any]], added: int | None, opened: bool
) -> None:
    """The latest five years as a share of all since 2000 is another figure once both sides
    hold five years, so the model settles it in every shape. Where the count takes in years
    before the reading's first, the problem says so."""
    readings = _named_oda_readings()
    [reading] = readings.readings.values()
    reading = dataclasses.replace(reading, open_end=opened)
    other = dataclasses.replace(reading, spec_id=_OTHER_SPEC, window=window)
    readings = dataclasses.replace(
        readings,
        readings={_SPEC: reading, _OTHER_SPEC: other},
        asks=(Ask(text="share", across_years=bool(between)),),
    )
    oda, whole, answer = _PAIR
    sides = {step["of"]: step["id"] for step in between}
    answer = answer | {"of": sides.get("oda", "oda"), "per": sides.get("all", "all")}
    draft = Draft.model_validate({"steps": [oda, whole, *between, answer]})

    with pytest.raises(DraftError) as raised:
        lower(draft, readings)
    [problem] = [p for p in raised.value.problems if p.field == "last"]
    assert (problem.step, problem.code) == ("all", "last_not_shared")
    assert [dict(step) for step in problem.fix] == [whole | {"last": 5}]
    assert f"{window[0]} to {window[1]}" in problem.say
    assert (f"adds years before {added}" in problem.say) is (added is not None)
    _left_to_the_model(draft, readings)


@pytest.mark.parametrize("extra", [[], [_ALONE]], ids=["one-read", "second-read"])
def test_the_text_on_unshared_years_is_whole_with_long_step_ids(
    extra: list[dict[str, Any]],
) -> None:
    """Both meanings reach the model where the ids of the steps are 35 characters long."""
    readings = _named_oda_readings()
    [reading] = readings.readings.values()
    other = dataclasses.replace(reading, spec_id=_OTHER_SPEC, window=(2022, 2024))
    readings = dataclasses.replace(readings, readings={_SPEC: reading, _OTHER_SPEC: other})
    oda, whole, answer = _PAIR
    counted = "o" * 35
    steps = [oda | {"id": counted}, whole, *extra, answer | {"id": "a" * 35, "of": counted}]

    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": steps}), readings)

    [problem] = [p for p in raised.value.problems if p.field == "last"]
    assert "adds years before 2022" in problem.say
    assert len(problem.say) <= SAY_CHARS


def _corrected(steps: list[dict[str, Any]], fix: Sequence[Mapping[str, Any]]) -> Draft:
    """The draft of `steps` as a model that takes `fix` writes it: the reads it adds first,
    then every other step of the fix in its step's place, or before the step that reads it."""
    fixes = {str(step["id"]): dict(step) for step in fix}
    held = {step["id"] for step in steps}
    added = [step for name, step in fixes.items() if name not in held]
    reads = [step for step in added if step["op"] == "read"]
    copies = [step for step in added if step["op"] != "read"]
    kept = [fixes.get(step["id"], step) for step in steps]
    return Draft.model_validate({"steps": [*reads, *kept[:-1], *copies, kept[-1]]})


@pytest.mark.parametrize(
    ("extra", "between", "added"),
    [
        ([_ALONE], [], ["all_latest", "answer"]),
        ([_ALONE], [_SUM, _SUM_OF_ALL], ["all_latest", "each"]),
        ([], [_SUM, _SUM_OF_ALL | {"ask": [1]}], ["all_latest", "each_latest", "answer"]),
    ],
    ids=["the-read", "a-total-only-the-step-reads", "a-total-that-answers"],
)
def test_a_read_that_answers_besides_keeps_its_years_beside_a_second(
    extra: list[dict[str, Any]], between: list[dict[str, Any]], added: list[str]
) -> None:
    """The fix adds a read of the latest years for the step pairing them, by way of any step
    between, and the read that answers the other ask holds all its years."""
    readings = _named_oda_readings()
    [reading] = readings.readings.values()
    other = dataclasses.replace(reading, spec_id=_OTHER_SPEC, window=(2000, 2024))
    asks = tuple(Ask(text=text, across_years=bool(between)) for text in ("share", "all"))
    readings = dataclasses.replace(
        readings, readings={_SPEC: reading, _OTHER_SPEC: other}, asks=asks
    )
    oda, whole, answer = _PAIR
    if between:
        answer = answer | {"of": "part", "per": "each"}
    steps = [oda, whole, *extra, *between, answer]

    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": steps}), readings)
    [problem] = raised.value.problems
    assert (problem.code, [step["id"] for step in problem.fix]) == ("last_not_shared", added)

    draft = _corrected(steps, problem.fix)
    lower(draft, readings)
    lasts = {step.id: step.last for step in draft.steps if step.op == "read"}
    assert lasts == {"oda": 5, "all": None, "all_latest": 5}


@pytest.mark.parametrize("order", [(5, 3), (3, 5)], ids=["more-first", "fewer-first"])
@pytest.mark.parametrize("summed", [0, 1, 2], ids=["year-by-year", "one-side-summed", "summed"])
def test_a_read_paired_twice_takes_the_largest_count(order: tuple[int, int], summed: int) -> None:
    """Matching years leaves each step its own number. Where the years are summed first, each
    step needs a read of its own count."""
    readings = _named_oda_readings()
    [reading] = readings.readings.values()
    other = dataclasses.replace(reading, spec_id=_OTHER_SPEC, window=(2000, 2024))
    readings = dataclasses.replace(readings, readings={_SPEC: reading, _OTHER_SPEC: other})
    steps: list[dict[str, Any]] = [{"id": "all", "op": "read", "spec": _OTHER_SPEC}]
    for ask, last in enumerate(order):
        part = {"id": f"oda{last}", "op": "read", "spec": _SPEC, "last": last}
        share = {"id": f"share{last}", "op": "share_of", "how": "share", "ask": [ask]}
        if summed:
            sums = [
                {"id": f"{ref}_sum{last}", "op": "aggregate", "of": ref, "over": "years"}
                for ref in (part["id"], "all")[:summed]
            ]
            per = sums[1]["id"] if summed == 2 else "all"
            steps += [part, *sums, share | {"of": sums[0]["id"], "per": per}]
        else:
            steps += [part, share | {"of": part["id"], "per": "all"}]

    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": steps}), readings)

    problems = [p for p in raised.value.problems if p.field == "last"]
    counts = [step["last"] for p in problems for step in p.fix if step["op"] == "read"]
    assert {p.code for p in problems} == {"last_not_shared"}
    assert counts == (list(order) if summed else [5])


def test_a_read_of_the_latest_years_beside_fixed_ones_is_told_to_fix_its_own() -> None:
    """A read with no reading has fixed years, so the counted read beside it states as many
    fixed years, to the last year both hold."""
    oda, _, answer = _PAIR
    people = {"id": "all", "op": "read", "measure": "population", "who": [{"name": "Kenya"}]}
    draft = Draft.model_validate({"steps": [oda, people | {"from": "2000", "to": "2023"}, answer]})

    with pytest.raises(DraftError) as raised:
        lower(draft, _oda_readings(open_end=True))

    [problem] = [p for p in raised.value.problems if p.field == "last"]
    assert (problem.step, problem.code) == ("oda", "last_not_shared")
    [fix] = problem.fix
    assert dict(fix) == {"id": "oda", "op": "read", "spec": _SPEC, "from": "2019", "to": "2023"}
    _left_to_the_model(draft, _oda_readings(open_end=True))


@pytest.mark.parametrize("opened", [False, True], ids=["fixed", "open"])
async def test_an_answer_beside_an_earlier_source_leaves_the_other_its_newest_year(
    opened: bool,
) -> None:
    """Aid over its latest five years ends in its own newest year, though aid per person ends
    where population does. The plan reads aid for each, and is admitted."""
    task_id, spec = _FRANCE_AID
    ratio = {"op": "share_of", "of": "oda", "per": "people", "how": "ratio", "over": "none"}
    proposal, plan = await _lowered_plan(
        task_id,
        [
            {"id": "oda", "op": "read", "spec": spec, "last": 5, "ask": [0]},
            {"id": "people", "op": "read", "spec": "spec_53ff69d7e", "last": 5},
            ratio | {"id": "answer", "ask": [1]},
        ],
        AskedOutput(text="aid over the latest five years"),
        AskedOutput(text="aid per person over the latest five years"),
        surface=lambda recording: _WindowCopies(recording["tools"]),
        ends={spec: 2024, "spec_53ff69d7e": 2023},
        opened=[spec, "spec_53ff69d7e"] if opened else (),
    )

    assert plan.workflow is not None
    newest = {
        r["id"]: r["predicates"][1]["year"]
        for r in proposal.evidence_requirements
        if r["kind"] == "filter"
    }
    assert newest == {"oda_years": 2024, "oda_latest_years": 2023, "people_years": 2023}
    assert [answer["outputs"] for answer in proposal.answered] == [["oda_years"], ["answer"]]


def test_a_choice_on_a_copied_step_is_made_on_the_step_it_stands_for() -> None:
    """A ranking that answers an ask and is compared with a source ending earlier is lowered
    twice. A card switch of either count edits the one ranking the program holds, and both
    take the user's pick."""
    readings = _oda_readings(open_end=True)
    [reading] = readings.readings.values()
    earlier = dataclasses.replace(reading, spec_id=_OTHER_SPEC, window=(2015, 2023))
    readings = dataclasses.replace(readings, readings={_SPEC: reading, _OTHER_SPEC: earlier})
    top = {"op": "top_n", "by": "donor", "per_period": True}
    draft = Draft.model_validate(
        {
            "steps": [
                {"id": "oda", "op": "read", "spec": _SPEC, "last": 5},
                {"id": "other", "op": "read", "spec": _OTHER_SPEC, "last": 5},
                top | {"id": "top", "of": "oda", "ask": [0]},
                {"id": "both", "op": "join", "of": "top", "with": "other", "ask": [1]},
            ]
        }
    )
    sites = [site for site in lowered(draft, readings).sites.values() if site.edit == "n"]
    assert [site.steps for site in sites] == [("top",), ("top",)]

    program = edited(draft, sites[1], "3")

    assert program is not None
    ranks = [r for r in lower(program, readings).evidence_requirements if r["kind"] == "rank"]
    assert [(r["id"], r["limit"]) for r in ranks] == [("top", 3), ("top_latest", 3)]


def _derive_sent(
    workflow: Workflow, result: str, *, opened: Sequence[str] = ()
) -> tuple[Derive, list[Mapping[str, Any]]]:
    """The one derived definition a run of `workflow` sends for its step `result`, and the
    definitions of the datasets it reads, each with the roles `opened`."""
    refs = {
        step.id: FrameRef(spec_id=f"spec_{index:032x}", content_version="cv_" + "0" * 32)
        for index, step in enumerate(workflow.steps)
    }
    frames: dict[tuple[str, str], SourceFrame] = {}
    definitions: list[Mapping[str, Any]] = []
    verbs: list[VerbStep] = []
    for step in workflow.steps:
        ref = refs[step.id]
        if (source := workflow.source_of(step.id)) is not None:
            assert source.identity is not None
            definitions.append(source.identity)
            stated = base_as_input(source.identity | {"open_roles": opened})
            lines = read_as_input(stated)
            frames[ref.spec_id, ref.content_version] = SourceFrame(
                dataset_id=source.spec_id,
                version_id=ref.content_version,
                lines=lines,
                rows=dataset_rows(lines, columns=step.expected_role_keys, unit=source.unit_ref),
            )
            continue
        read = {slot: refs[bound.from_step].model_dump() for slot, bound in step.bindings.items()}
        verb = op_spec_of(step.tool.name, relative_arguments(step.args) | read)
        verbs.append(VerbStep(ref=ref, op_spec=verb))
    derive = compile_derive(verbs, frames=frames, result=refs[result])
    assert isinstance(derive, Derive), derive
    return derive, definitions


_KENYA_HEALTH = "spec_17281b51ed6e48cf7a393689c4f0b24e"


async def test_a_ratio_in_the_latest_year_is_sent_with_no_year_by_name() -> None:
    """Aid per person in the latest year, over two readings each of its own latest year and a
    draft that names none. The definition sent counts one latest year for both sides, and the
    datasets it reads have no last year."""
    task_id, spec = _FRANCE_AID
    ratio = {"op": "share_of", "of": "oda", "per": "people", "how": "ratio", "over": "none"}

    proposal, plan = await _lowered_plan(
        task_id,
        [
            {"id": "oda", "op": "read", "spec": spec},
            {"id": "people", "op": "read", "spec": "spec_53ff69d7e"},
            ratio | {"id": "answer", "ask": [0]},
        ],
        AskedOutput(text="aid per person in the latest year"),
        surface=lambda recording: _WindowCopies(recording["tools"]),
        ends={"spec_53ff69d7e": 2023},
        latest=[spec, "spec_53ff69d7e"],
    )

    assert plan.workflow is not None
    derive, definitions = _derive_sent(plan.workflow, "answer")
    bounds = [step["where"] for step in derive.steps if step["op"] == "filter"]
    assert [(bound["comparison"], bound["value"]) for bound in bounds] == [
        (">=", "latest"),
        ("<=", "latest"),
    ] * 2
    assert re.search(r"\b(19|20)\d\d\b", json.dumps(derive.steps)) is None
    assert [definition["window"].get("to") for definition in definitions] == [None, None]
    # Today both sides count from the last year of the one that ends earlier.
    counted = [r for r in proposal.evidence_requirements if r["kind"] == "filter"]
    assert {p["year"] for r in counted for p in r["predicates"]} == {2023}


_TOTAL = {"op": "aggregate", "of": "aid"}
_TOP_DONORS = {"op": "top_n", "of": "aid", "by": "donor", "n": 10}


@pytest.mark.parametrize(
    ("steps", "sides"),
    [
        ([], "by"),
        ([_TOP_DONORS | {"id": "answer"}], "by"),
        ([_TOTAL | {"id": "answer"}], "over"),
    ],
    ids=["read", "ranking", "sum"],
)
async def test_one_latest_read_is_searchs_own_dataset(
    steps: list[dict[str, Any]], sides: str
) -> None:
    """Health aid to Kenya in the latest year. The total reads the dataset Search found, whose
    definition says latest, with no copy over other years. That definition opens no provider,
    so a sum of its variables holds no donor: a list by donor, ranked or not, reads its copy
    with the providers open, over the same latest year. No step names a year."""
    read = {"id": "aid", "op": "read", "spec": _KENYA_HEALTH}
    drafted = [read, *steps]
    drafted[-1] = drafted[-1] | {"ask": [0]}

    proposal, plan = await _lowered_plan(
        "share-kenya-health-of-oda-2024",
        drafted,
        AskedOutput(text="Kenya's health aid in the latest year", **{sides: ("donor",)}),
        surface=lambda recording: _WindowCopies(recording["tools"], recording["searches"]),
    )

    assert plan.workflow is not None
    assert [r["kind"] for r in proposal.evidence_requirements].count("dataset") == 1
    [source] = plan.workflow.sources
    assert source.identity is not None
    assert source.identity["window"] == {"kind": "latest"}
    if sides == "over":
        assert source.spec_id == _KENYA_HEALTH
    else:
        assert source.spec_id != _KENYA_HEALTH
        assert source.identity["open_roles"] == ["provider"]
    if steps:
        derive, _ = _derive_sent(plan.workflow, "answer", opened=["provider"])
        assert re.search(r"latest|\b(19|20)\d\d\b", json.dumps(derive.steps)) is None


@pytest.mark.parametrize("opened", [False, True], ids=["fixed", "open"])
async def test_a_draft_with_a_second_read_of_the_latest_years_is_admitted(opened: bool) -> None:
    """The fix of a read that answers besides compiles: two reads of one reading, one of every
    year and one of the latest five."""
    task_id, spec = _FRANCE_AID
    people = {"op": "read", "spec": "spec_53ff69d7e"}
    ratio = {"op": "share_of", "of": "oda", "per": "people_latest", "how": "ratio", "over": "none"}
    _, plan = await _lowered_plan(
        task_id,
        [
            {"id": "oda", "op": "read", "spec": spec, "last": 5},
            people | {"id": "people", "ask": [1]},
            people | {"id": "people_latest", "last": 5},
            ratio | {"id": "answer", "ask": [0]},
        ],
        AskedOutput(text="aid per person over the latest five years"),
        AskedOutput(text="population"),
        surface=lambda recording: _WindowCopies(recording["tools"]),
        ends={"spec_53ff69d7e": 2023},
        opened=[spec, "spec_53ff69d7e"] if opened else (),
    )

    assert plan.workflow is not None
    kept = [step.id for step in plan.workflow.steps if step.id.endswith("_years")]
    assert sorted(kept) == ["oda_years", "people_latest_years"]


@pytest.mark.parametrize("opened", [False, True], ids=["fixed", "open"])
@pytest.mark.parametrize(
    ("last", "between", "window", "moves"),
    [
        (5, {"op": "top_n", "by": "donor", "last": 3, "per_period": True}, (2022, 2024), True),
        (None, {"op": "top_n", "by": "donor", "last": 5, "per_period": True}, (2020, 2024), True),
        (None, {"op": "filter", "keep": ["year>=2018"]}, (2018, 2024), None),
        (None, {"op": "filter", "keep": ["year>2018", "year<2022"]}, (2019, 2021), False),
    ],
    ids=["ranking-of-fewer", "ranking-of-every-year", "first-year", "both-years"],
)
def test_a_change_runs_over_the_years_the_step_before_it_keeps(
    last: int | None,
    between: dict[str, Any],
    window: tuple[int, int],
    moves: bool | None,
    opened: bool,
) -> None:
    """A change with no years of its own takes those a ranking's `last` or a filter's years
    leave, and each end follows the newest year only where that step's does."""
    read = {"id": "oda", "op": "read", "spec": _SPEC} | ({"last": last} if last else {})
    kept = between | {"id": "kept", "of": "oda"}
    change = {"id": "change", "op": "change_over", "of": "kept", "ask": [0]}

    lowered = lower(
        Draft.model_validate({"steps": [read, kept, change]}), _oda_readings(open_end=opened)
    )

    growth = lowered.evidence_requirements[-1]
    assert (growth["window_start"], growth["window_end"]) == window
    ends = {"window_start", "window_end"} if moves else {"window_end"} if moves is None else set()
    assert set(growth.get("rolling", {})) == (ends if opened or last else set())


@pytest.mark.parametrize(
    ("years", "code", "fixed"),
    [
        ({"from": "5 years before latest"}, "field_not_taken", True),
        ({"from": "7 years before latest"}, "years_not_held", False),
        ({"from": "2022"}, "years_not_held", False),
        ({"to": "2022"}, "years_not_held", False),
        ({"from": "2 years before latest", "to": "latest"}, None, False),
    ],
    ids=["the-count", "earlier", "fixed-first", "fixed-last", "within"],
)
def test_a_change_over_counted_years_takes_them(
    years: dict[str, str], code: str | None, fixed: bool
) -> None:
    """A change over a read of its latest five years may start `5 years before latest`, the
    count said the other way, which the server drops. Any other year outside them is the
    model's to settle."""
    read = {"id": "oda", "op": "read", "spec": _SPEC, "last": 5}
    change = {"id": "change", "op": "change_over", "of": "oda", "ask": [0]}
    draft = Draft.model_validate({"steps": [read, change | years]})

    if code is None:
        lower(draft, _oda_readings(open_end=True))
        return
    with pytest.raises(DraftError) as raised:
        lower(draft, _oda_readings(open_end=True))
    [problem] = raised.value.problems
    assert problem.code == code
    assert [dict(fix) for fix in problem.fix] == ([change] if fixed else [])


class RoundTripWarning(UserWarning):
    """A pinned payload that now round-trips."""


def test_the_pins_name_seventeen_payloads_of_the_corpus() -> None:
    labels = {
        f"{task.id}/{payload.label}" for task in TASKS for payload in validate.task_payloads(task)
    }
    pinned = set(INEXPRESSIBLE) | set(OTHER_WORKFLOW)
    assert not set(INEXPRESSIBLE) & set(OTHER_WORKFLOW)
    assert pinned <= labels
    assert len(pinned) == 17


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
    payload admissible: the reading's spec block supplies every other read field.
    Dropped years can ask route 5 for a copy over a window the recording lacks, which
    `_WindowCopies` stores. A reading over its latest year alone that is newer than the
    year the payload states is another year than the read beside it names, so the draft is
    refused naming that read."""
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
            reading = readings.readings[step.spec]
            fixed = {
                other.id
                for other in draft.steps
                if other.op is Op.READ and other.id != step.id and other.spec is not None
                if not readings.readings[other.spec].latest_year
            }
            newer = reading.latest_year and step.to not in (None, str(reading.window[1]))
            if newer and fixed:
                with pytest.raises(DraftError) as refused:
                    lower(bare, readings)
                assert {(p.step, p.code) for p in refused.value.problems} == {
                    (other, "last_not_shared") for other in fixed
                }
                continue
            await admitted(
                task,
                dataclasses.replace(payload, body=arguments(lower(bare, readings))),
                copies=True,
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


_FRANCE_GIVES = ResolvedEntity(role="origin", ref="country/FRA", label="France")
_DAC_GIVES = ResolvedEntity(role="origin", ref="DAC", label="DAC countries, total")
_SAUDI_ARABIA_GIVES = ResolvedEntity(role="origin", ref="country/SAU", label="Saudi Arabia")


@pytest.mark.parametrize(
    ("entities", "total", "parties"),
    [
        ((_DAC_GIVES,), "DAC", [Party(name="DAC countries", role="donor")]),
        (
            (ResolvedEntity(role="destination", ref="country/KEN", label="Kenya"), _DAC_GIVES),
            "DAC",
            [Party(name="Kenya", role="recipient"), Party(name="DAC countries", role="donor")],
        ),
        (
            (_DAC_GIVES, _FRANCE_GIVES, _SAUDI_ARABIA_GIVES),
            "DAC",
            [
                Party(name="DAC countries", role="donor"),
                Party(name="Saudi Arabia", role="donor"),
            ],
        ),
        (
            (_FRANCE_GIVES, _SAUDI_ARABIA_GIVES),
            None,
            [
                Party(name="DAC countries", role="donor", members=True),
                Party(name="Saudi Arabia", role="donor"),
            ],
        ),
    ],
    ids=[
        "total-alone",
        "total-beside-an-entity",
        "total-beside-another-donor",
        "members-beside-another-donor",
    ],
)
def test_a_named_set_is_a_party_of_its_reading_and_so_is_each_party_beside_it(
    source: Callable[..., SelectedSource],
    entities: tuple[ResolvedEntity, ...],
    total: str | None,
    parties: list[Party],
) -> None:
    """The reading names the set once, by its total or for its members, and every party that is none of its
    members, so a read of the whole dataset names all it holds."""
    dac = ResolvedGroup(
        role="origin", label="DAC countries", ref="DAC", total=total, members=("country/FRA",)
    )
    held = source(entities=entities, groups=(dac,))
    assert (
        list(draft_module._source_parties(held, {"origin": "donor", "destination": "recipient"}))
        == parties
    )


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
        (True, {"last": 5}, {"window_start": -4, "window_end": 0}),
        (False, {"last": 5}, None),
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


def _year_kept(op: str, year: int, offset: int) -> dict[str, Any]:
    rolling = {"anchor": "latest", "offset": offset}
    return {"kind": "period_threshold", "op": op, "year": year, "rolling": rolling}


@pytest.mark.parametrize(
    ("stated", "start", "back"),
    [
        ({"last": 5}, 2020, -4),
        ({"last": 1}, 2024, 0),
        ({"from": "latest", "to": "latest"}, 2024, 0),
    ],
    ids=["five", "one", "from-the-latest"],
)
@pytest.mark.parametrize("across", [("donor",), ("country",)], ids=["donors", "countries"])
def test_a_read_of_its_latest_years_counts_them_from_the_newest_year(
    stated: dict[str, Any], start: int, back: int, across: tuple[str, ...]
) -> None:
    """The server keeps the years by a filter whose two ends move with the newest year,
    and every step reads through it."""
    readings = _oda_readings()
    (spec, reading), *_ = readings.readings.items()
    held = dataclasses.replace(reading, across=across)
    readings = dataclasses.replace(readings, readings={spec: held})
    draft = Draft.model_validate(
        {
            "reads": [{"id": "oda", "spec": spec, **stated}],
            "steps": [
                {"id": "total", "op": "aggregate", "of": "oda", "ask": 0},
                {"id": "large", "op": "filter", "of": "oda", "keep": [">1e9"], "ask": 1},
            ],
        }
    )

    lowered = lower(draft, readings)

    by_id = {r["id"]: r for r in lowered.evidence_requirements}
    assert by_id["oda"]["period"] == {"start": start, "end": 2024}
    assert by_id["oda"]["period_end_open"] is True
    assert by_id["oda_years"]["input_id"] == "oda"
    assert by_id["oda_years"]["predicates"] == [
        _year_kept("gte", start, back),
        _year_kept("lte", 2024, 0),
    ]
    reached = by_id["total"]["input_id"]
    assert reached == ("oda_countries" if across == ("country",) else "oda_years")
    assert by_id[reached]["input_id"] == ("oda_years" if across == ("country",) else "oda")
    assert by_id["large"]["input_id"] == "oda_years"
    projected = project(lowered, readings)
    read = next(step for step in projected.steps if step.id == "oda")
    assert (read.last, read.from_, read.to) == (1 - back, None, None)
    assert lower(projected, readings).evidence_requirements == lowered.evidence_requirements


def test_the_years_of_a_read_that_answers_alone_are_summed_through_its_filter() -> None:
    readings = _oda_readings()
    (spec, reading), *_ = readings.readings.items()
    readings = dataclasses.replace(
        readings,
        asks=(Ask(text="total", across_years=True),),
        readings={spec: dataclasses.replace(reading, across=())},
    )

    lowered = lower(
        Draft.model_validate({"reads": [{"id": "oda", "spec": spec, "last": 5, "ask": 0}]}),
        readings,
    )

    total = lowered.evidence_requirements[-1]
    assert (total["kind"], total["input_id"]) == ("aggregate", "oda_years")


@pytest.mark.parametrize(
    ("years", "code"),
    [
        ({"from": "latest-5"}, ("from", "bad_year")),
        ({"from": "4 years before latest", "to": "latest"}, ("from", "bad_year")),
        ({"last": 5, "from": "2020"}, ("last", "bad_value")),
        ({"last": 5, "to": "latest"}, ("last", "bad_value")),
    ],
)
@pytest.mark.parametrize("counts", ["read", "ranking"])
def test_a_first_year_counted_back_to_the_newest_is_refused(
    years: dict[str, Any], code: tuple[str, str], counts: str
) -> None:
    """A read or a ranking states how many latest years it takes, by `last` alone."""
    spec = "spec_00000000000000000000000000000000"
    read = {"id": "oda", "spec": spec} | (years if counts == "read" else {})
    top = {"id": "top", "op": "top_n", "of": "oda", "by": "donor", "ask": 0}
    draft = Draft.model_validate(
        {"reads": [read], "steps": [top | (years if counts == "ranking" else {})]}
    )

    with pytest.raises(DraftError) as raised:
        lower(draft, _oda_readings())

    assert [(p.field, p.code) for p in raised.value.problems] == [code]


def test_a_read_ending_before_its_reading_starts_is_asked_for_its_first_year() -> None:
    """A read that states its last year alone starts where its reading does."""
    spec = "spec_00000000000000000000000000000000"
    draft = Draft.model_validate({"reads": [{"id": "oda", "spec": spec, "to": "2014", "ask": 0}]})

    with pytest.raises(DraftError) as raised:
        lower(draft, _oda_readings())

    assert [(p.step, p.field, p.code) for p in raised.value.problems] == [
        ("oda", "from", "bad_year")
    ]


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
                {
                    "id": "change",
                    "op": "change_over",
                    "of": "oda",
                    "ask": 0,
                    "from": "5 years before latest",
                }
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
    active="flow_scope:inclusive",
    options=(
        ProviderOption("flow_scope:bilateral", "bilateral"),
        ProviderOption("flow_scope:inclusive", "inclusive"),
        ProviderOption("flow_scope:contributions", "contributions", available=False),
    ),
)


@pytest.mark.parametrize(
    ("stated", "declared", "problem"),
    [
        (None, None, None),
        (
            StatedOption(option_id="flow_scope:bilateral", words="bilateral"),
            "flow_scope:bilateral",
            None,
        ),
        (
            StatedOption(option_id="flow_scope:contributions", words="core"),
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
        assert found.fix == ({"offered": ["flow_scope:bilateral", "flow_scope:inclusive"]},)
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


@pytest.mark.parametrize(
    ("stated", "over", "code"),
    [
        ({"unit": {"currency": "EUR", "prices": "current"}}, {}, "unit_not_in_reading"),
        ({"across": ["sector"]}, {}, "split_not_in_reading"),
        ({"across": ["sector"]}, {"by": "sector"}, None),
    ],
    ids=["a-unit", "a-split-no-step-makes", "a-split-a-step-makes"],
)
def test_a_read_that_loses_its_prices_or_its_split_goes_back_to_the_planner(
    stated: dict[str, Any], over: dict[str, Any], code: str | None
) -> None:
    readings = _oda_readings()
    reading = dataclasses.replace(
        readings.readings[_ODA["spec"]], sector=True, sectors=("education",)
    )
    readings = dataclasses.replace(readings, readings={**readings.readings, _ODA["spec"]: reading})
    total = {"id": "total", "op": "aggregate", "of": _ODA["id"], "how": "sum", "ask": 0, **over}
    draft = Draft.model_validate({"steps": [{**_ODA, **stated}, total]})

    lowered_, settled, _ = lower_settling(draft, readings, kind="repair")

    if code is None:
        assert not isinstance(lowered_, list)
        assert [s["code"] for s in settled] == ["field_not_taken"]
    else:
        assert isinstance(lowered_, list) and settled == []
        assert [p["code"] for p in lowered_] == [code]


_CONSTANT = Unit(currency="USD", prices="constant", base_year=2024)
_CONSTANT_CHOICE = UnitChoice.model_validate(_CONSTANT.model_dump(mode="json"))
_CURRENT = Unit(currency="USD", prices="current")


@pytest.mark.parametrize(
    ("stated", "code"),
    [
        ({"measure": "oda to  Kenya"}, None),
        ({"measure": "Bilateral aid"}, None),
        ({"measure": "Remittances to Kenya"}, "measure_not_in_reading"),
        # What nothing in the conversation is known by contradicts nothing.
        ({"measure": "Official development assistance for Kenya"}, None),
        ({"code": "dt.oda.alld.cd"}, None),
        ({"code": "SP.POP.TOTL"}, "code_not_in_reading"),
        ({"source": "World Bank"}, None),
        ({"source": "World Development Indicators"}, None),
        ({"source": "UNICEF"}, "source_not_in_reading"),
        ({"across": ["donor"]}, None),
        ({"across": ["recipient"]}, "split_not_in_reading"),
        ({"who": [{"name": "Kenya", "role": "debtor"}]}, None),
        ({"who": [{"name": "Kenya", "role": "donor"}]}, "party_not_in_reading"),
        ({"unit": _CONSTANT.model_dump()}, None),
        ({"unit": {"currency": "USD", "prices": "constant"}}, None),
        ({"unit": {**_CONSTANT.model_dump(), "base_year": 2015}}, "unit_not_in_reading"),
        ({"unit": _CURRENT.model_dump()}, "unit_not_in_reading"),
    ],
)
def test_a_read_goes_back_only_where_it_names_what_its_reading_is_not(
    source: Callable[..., SelectedSource], stated: dict[str, Any], code: str | None
) -> None:
    held = source(
        measure_label="Bilateral aid",
        exact_codes=("DT.ODA.ALLD.CD",),
        provenance_ref="dc/s/WorldBank",
        provenance_label="World Bank",
    )
    readings = _oda_readings()
    reading = dataclasses.replace(readings.readings[_ODA["spec"]], source=held)
    remittances = Reading(
        spec_id=f"spec_{'2' * 32}",
        text="Remittances to Kenya",
        across=("recipient",),
        source=held.model_copy(
            update={"provenance_ref": "dc/s/UNICEF", "provenance_label": "UNICEF"}
        ),
    )
    readings = dataclasses.replace(
        readings,
        readings={_ODA["spec"]: reading, remittances.spec_id: remittances},
        plan_units=lambda *_: {_ODA["id"]: (_CONSTANT_CHOICE, "donor prices")},
    )
    draft = Draft.model_validate({"steps": [{**_ODA, **stated, "ask": 0}]})

    found, settled, _ = lower_settling(draft, readings)

    if code is None:
        assert not isinstance(found, list), found
        assert [s["code"] for s in settled] == ["field_not_taken"]
    else:
        assert isinstance(found, list) and settled == []
        assert [p["code"] for p in found] == [code]


def test_a_read_that_differs_in_several_fields_hears_of_each_at_once(
    source: Callable[..., SelectedSource],
) -> None:
    stated = {"measure": "Remittances", "code": "SP.POP.TOTL", "source": "UNICEF"}
    draft = Draft.model_validate({"steps": [{**_ODA, **stated, "ask": 0}]})
    held = source(exact_codes=("SP.POP.TOTL",), provenance_label="UNICEF")
    other = Reading(spec_id=f"spec_{'2' * 32}", text="Remittances", source=held)
    readings = _oda_readings()

    found, _, _ = lower_settling(
        draft,
        dataclasses.replace(readings, readings={**readings.readings, other.spec_id: other}),
    )

    assert isinstance(found, list)
    assert [p["code"] for p in found] == [f"{name}_not_in_reading" for name in stated]


@pytest.mark.parametrize("how", ["share", "ratio"])
@pytest.mark.parametrize(
    ("shown", "changed"),
    [(False, False), (True, False), (False, True)],
    ids=["for-the-share", "shown-beside-it", "for-a-share-of-a-change"],
)
def test_a_constant_unit_stated_on_a_read_only_a_share_uses_asks_for_no_other_series(
    shown: bool, changed: bool, how: str
) -> None:
    """A share of a change reads its amounts in the prices of the change, so a read under it
    follows the plan's prices."""
    readings = _named_oda_readings()
    oda = readings.readings[_ODA["spec"]]
    whole = dataclasses.replace(oda, spec_id=f"spec_{'1' * 32}")
    current = (UnitChoice.model_validate(_CURRENT.model_dump(mode="json")), None)
    readings = dataclasses.replace(
        readings,
        readings={r.spec_id: r for r in (oda, whole)},
        plan_units=lambda *_: {_ODA["id"]: current, "whole": current},
    )
    steps = [
        {**_ODA, "unit": _CONSTANT.model_dump(), **({"ask": [1]} if shown else {})},
        {**_ODA, "id": "whole", "spec": whole.spec_id},
        *(
            {"id": f"{read}_change", "op": "change_over", "of": read, "change": "absolute"}
            for read in (_ODA["id"], "whole")
            if changed
        ),
        {
            "id": "share",
            "op": "share_of",
            "of": f"{_ODA['id']}_change" if changed else _ODA["id"],
            "per": "whole_change" if changed else "whole",
            "how": how,
            "ask": [0],
        },
    ]

    found, settled, _ = lower_settling(Draft.model_validate({"steps": steps}), readings)

    codes = [p["code"] for p in (found if isinstance(found, list) else settled)]
    assert ("unit_not_in_reading" in codes) is (shown or changed), codes


@pytest.mark.parametrize(
    ("other", "words", "taken"),
    [
        (_CONSTANT, "donor prices", True),
        # Amounts deflated apart, or in two units, are priced again.
        (_CONSTANT, "recipient prices", False),
        (_CURRENT, None, False),
    ],
    ids=["one-unit", "other-deflator", "other-prices"],
)
def test_a_stated_unit_is_taken_beside_another_read_only_where_both_are_read_in_it(
    other: Unit, words: str | None, taken: bool
) -> None:
    readings = _named_oda_readings()
    oda = readings.readings[_ODA["spec"]]
    debt = dataclasses.replace(oda, spec_id=f"spec_{'1' * 32}")
    reads = {
        _ODA["id"]: (_CONSTANT_CHOICE, "donor prices"),
        "debt": (UnitChoice.model_validate(other.model_dump(mode="json")), words),
    }
    readings = dataclasses.replace(
        readings, readings={r.spec_id: r for r in (oda, debt)}, plan_units=lambda *_: reads
    )
    steps = [
        {**_ODA, "unit": _CONSTANT.model_dump()},
        {**_ODA, "id": "debt", "spec": debt.spec_id},
        {
            "id": "gap",
            "op": "compare",
            "of": _ODA["id"],
            "with": "debt",
            "ask": 0,
        },
    ]

    found, settled, _ = lower_settling(Draft.model_validate({"steps": steps}), readings)

    codes = [p["code"] for p in (found if isinstance(found, list) else settled)]
    assert codes == ["field_not_taken" if taken else "unit_not_in_reading"]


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
        with pytest.raises(InexpressibleError, match="shares_not_summed"):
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
        ("rank-donor-each-year-kenya", "spec_af1bf0f", ["donor"], ("2018", "2022"), []),
        ("growth-uk-oda-kenya", "spec_1ca8549", [], ("2015", "2022"), []),
        (
            "growth-uk-oda-kenya",
            "spec_1ca8549",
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
        "spec_af1bf0f",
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
        "spec_af1bf0f",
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
        args = {"candidates": offered}
        note_step(state, SessionStep(kind="call", call_id=call_id, args=args, body={}))
        said = {"spec_id": entity_pick("rest", key, answer), "label": answer}
        result = {"answers": {"q1": {"kind": "option", **said}}}
        note_step(
            state, SessionStep(kind="answer", call_id=call_id, args=args, body={"result": result})
        )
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
        "spec_af1bf0f",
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
    # The share reads a copy of the list, which leaves out the same donor.
    assert {step for step in args if "leave_out" in args[step]} == {"others", "others_share"}
    assert args["others_share"]["leave_out"] == args["others"]["leave_out"]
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
        "spec_af1bf0f",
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


@pytest.mark.parametrize("of", ["oda", "each"], ids=["the-read", "a-total-by-donor"])
async def test_a_filter_keeps_a_member_of_an_open_side(of: str) -> None:
    """The United States' part of a drop: its row of a read naming no donor, or of the
    total by donor, against the total of all."""
    draft, readings, proposal, plan = await _compiled_draft(
        "rank-donor-each-year-kenya",
        "spec_af1bf0f",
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
        "spec_af1bf0f",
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
        "growth-uk-oda-kenya": ("spec_1ca8549", ("2015", "2022"), []),
        "rank-donor-each-year-kenya": ("spec_af1bf0f", ("2018", "2022"), ["donor"]),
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
        "spec_1a1653a",
        [
            _FROM_ALL,
            {"id": "total", "op": "aggregate", "of": "all", "by": "recipient"},
            {"id": "share", "op": "share_of", "of": "oda", "per": "total", "how": "share"}
            | {"ask": [0]}
            | ({"over": over} if over else {}),
        ],
        AskedOutput(text="official donors' share of ODA by recipient", by=["recipient"]),
        surface=_EveryDonor,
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
    task = ("quotient-keyed-oda-per-person-three", "spec_1a1653a")
    with pytest.raises(DraftError) as raised:
        await _lowered_and_compiled(*task, [_FROM_ALL, share], ask, surface=_EveryDonor)
    [found] = raised.value.problems
    assert found.code == "side_read_whole"

    requirements, steps = await _lowered_and_compiled(
        *task, [_FROM_ALL, *found.fix], ask, surface=_EveryDonor
    )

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
_TWO_OF_US = (_US, _KENYA, _ETHIOPIA)
_TWO_PLACES = (Party(name="Kenya"), Party(name="Ethiopia"))


@pytest.mark.parametrize(
    ("part", "whole", "steps", "sides", "over", "key"),
    [
        (
            (_US, _KENYA, _ETHIOPIA),
            (_KENYA, _ETHIOPIA),
            [],
            ("part", "all"),
            "donor",
            ("recipient", "per_axis"),
        ),
        # A total of every recipient is one figure, which each recipient's part divides by.
        (
            (_US, _KENYA, _ETHIOPIA),
            (_KENYA, _ETHIOPIA),
            [{"id": "total", "op": "aggregate", "of": "all"}],
            ("part", "total"),
            "donor",
            ("recipient", "pooled"),
        ),
        (
            (_US, _KENYA, _ETHIOPIA),
            (_KENYA, _ETHIOPIA),
            [{"id": "total", "op": "aggregate", "of": "part"}],
            ("total", "all"),
            "donor",
            None,
        ),
        # The ask lists each recipient, one among them.
        ((_US, _KENYA), (_KENYA,), [], ("part", "all"), "donor", ("recipient", "pooled")),
        # The share totals its denominator across the side both name.
        ((_US, _KENYA, _ETHIOPIA), (_KENYA, _ETHIOPIA), [], ("part", "all"), "recipient", None),
        # Two sides both name: one share for each pair.
        (
            (_US, _UK, _KENYA, _ETHIOPIA),
            (_US, _UK, _KENYA, _ETHIOPIA),
            [],
            ("part", "all"),
            None,
            (["donor", "recipient"], "per_axis"),
        ),
        # The ask lists each recipient, so a group read by member is split.
        ((_US, _AFRICANS), (_AFRICANS,), [], ("part", "all"), "donor", ("recipient", "per_axis")),
        # One total of the group is one figure.
        ((_US, _AFRICA), (_AFRICA,), [], ("part", "all"), "donor", ("recipient", "pooled")),
        ((_US, _AFRICANS), (_AFRICA,), [], ("part", "all"), "donor", ("recipient", "pooled")),
    ],
    ids=[
        "same-parties",
        "denominator-totalled",
        "numerator-totalled",
        "one-party",
        "totalled-across-it",
        "two-sides",
        "same-group-by-member",
        "group-as-one-total",
        "group-by-member-on-one-side",
    ],
)
def test_a_share_is_keyed_by_every_side_its_part_holds_apart(
    part: tuple[Party, ...],
    whole: tuple[Party, ...],
    steps: list[dict[str, Any]],
    sides: tuple[str, str],
    over: str | None,
    key: tuple[str | list[str], str] | None,
) -> None:
    """A share answers each party on every side its part holds several of or the ask lists:
    over its own whole where the two inputs hold the same ones, and over the one figure of a
    whole that is one."""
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
    assert (lowered_share.get("axis"), lowered_share.get("denominator_scope")) == (
        key or (None, None)
    )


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
        (True, None, ("donor",), "donor"),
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


@pytest.mark.parametrize("by", [None, "recipient"], ids=["as-read", "totalled-by-recipient"])
def test_a_group_s_share_over_years_answers_each_member(by: str | None) -> None:
    """A share of two reads of one group's members, put to one figure over the years, divides
    each member's total by its own."""
    readings = _named_sides((_US, _AFRICANS), (_AFRICANS,))
    asks = (Ask(text="share", across_years=True, by=() if by else ("recipient",)),)
    readings = dataclasses.replace(readings, asks=asks)
    draft = _share_draft(
        {"op": "share_of", "how": "share"},
        per=True,
        totalled=("of", "per") if by else (),
        over={"by": by} if by else {},
    )

    lowered = lower(draft, readings)

    share = _requirement(lowered, "share_of")
    assert (share["axis"], share["denominator_scope"]) == ("recipient", "per_axis")
    totals = [r for r in lowered.evidence_requirements if r["kind"] == "aggregate"]
    assert [total["group_by"] for total in totals] == [["entity"], ["entity"]]
    again = lower(project(lowered, readings), readings)
    assert again.evidence_requirements == lowered.evidence_requirements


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
        draft.steps,
        unkeyed=found.unkeyed,
    )

    assert (problem["step"], problem["code"]) == (step, "ask_role_dropped")
    assert problem["say"].startswith("Ask 0 loses ") and said in problem["say"]
    assert ("set its by" in problem["say"]) is (mended is not None)
    assert len(problem["say"]) < SAY_CHARS
    if mended is not None:
        _, again = drafted([each | mended.get(each["id"], {}) for each in steps])
        assert roles_not_kept(_admitted(again.proposal, "q", by=by)) == {}


def test_a_share_answering_a_marked_ask_beside_its_change_is_told_to_leave_it() -> None:
    """The change of a share answers an ask across years, so the share takes the ask off."""
    readings = _two_sides((2024, 2025), Ask(text="q", across_years=True))
    share = {"id": "share", "op": "share_of", "of": "part", "per": "all", "how": "share"}
    draft = Draft.model_validate({"steps": [_PART, _ALL, share | {"ask": [0]}, _SHARE_CHANGE]})

    with pytest.raises(DraftError) as raised:
        lower(draft, readings)

    [said] = raised.value.problems
    assert (said.step, said.code) == ("share", "shares_not_summed")
    assert "take ask 0 off share" in said.say
    mended = Draft.model_validate({"steps": [_PART, _ALL, share, _SHARE_CHANGE]})
    assert _requirement(lower(mended, readings), "share_of")["axis"] == "recipient"


@pytest.mark.parametrize(
    ("window", "across_years", "after", "axis"),
    [
        ((2015, 2022), True, None, "recipient"),
        ((2015, 2022), True, {"op": "top_n", "by": "recipient", "n": 1}, None),
        ((2015, 2022), False, {"op": "top_n", "by": "recipient", "n": 1}, None),
        ((2022, 2022), False, {"op": "top_n", "by": "recipient", "n": 1}, "recipient"),
        ((2022, 2022), False, {"op": "aggregate"}, None),
        ((2022, 2022), False, {"op": "aggregate", "how": "mean"}, None),
        ((2022, 2022), True, None, "recipient"),
        ((2015, 2022), True, {"op": "change_over"}, "recipient"),
    ],
    ids=[
        "totals-over-years",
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
    ("steps", "codes"),
    [
        (
            [
                {"id": "total", "op": "aggregate", "of": "part"},
                {"id": "whole", "op": "aggregate", "of": "all"},
                {"id": "share", "op": "share_of", "of": "total", "per": "whole", "how": "share"}
                | {"ask": [0]},
                {"id": "later", "op": "change_over", "of": "share", "ask": [1]},
            ],
            {"years_unknown"},
        ),
        (
            [
                {"id": "total", "op": "aggregate", "of": "part", "how": "mean"},
                {"id": "whole", "op": "aggregate", "of": "all"},
                {"id": "share", "op": "share_of", "of": "total", "per": "whole", "how": "share"},
                {"id": "later", "op": "change_over", "of": "share", "ask": [0]},
            ],
            {"years_unknown"},
        ),
        (
            [
                {"id": "share", "op": "share_of", "of": "part", "per": "all", "how": "share"},
                {"id": "total", "op": "aggregate", "of": "share", "ask": [0]},
            ],
            {"years_unknown", "shares_not_summed"},
        ),
    ],
    ids=["share-that-a-change-reads", "share-of-an-average", "total-of-a-share"],
)
def test_a_change_keeps_no_years_of_a_total_that_would_mislead_beside_it(
    steps: list[dict[str, Any]], codes: set[str]
) -> None:
    """A total a change reads stays one figure where one step needs its years for a change and
    one figure for its ask, or where keeping them would leave yearly shares to add up or a
    share of an average, and the change of one figure is a problem."""
    change = {"id": "change", "op": "change_over", "of": "total", "ask": [1]}
    draft = Draft.model_validate({"steps": [_PART, _ALL, *steps, change]})
    asks = (Ask(text="share", across_years=True), Ask(text="change", across_years=True))

    with pytest.raises(DraftError) as raised:
        lower(draft, _two_sides((2015, 2022), *asks))

    assert {p.code for p in raised.value.problems} == codes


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


@pytest.mark.parametrize(
    ("how", "reduction"),
    [("average", "mean"), ("total", "sum"), ("highest", "max"), ("lowest", "min"), ("min", "min")],
)
def test_an_aggregate_takes_each_reduction_in_plain_words(how: str, reduction: str) -> None:
    reading = _one_reading(window=(2015, 2022), parties=(Party(name="Ghana"),))
    readings = Readings(question="q", readings={"spec_11111111111111111111111111111111": reading})
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec="spec_11111111111111111111111111111111"),
            Step(id="avg", op="aggregate", of="gdp", how=how, ask=(0,)),
        )
    )
    assert lower(draft, readings).evidence_requirements[1]["reduction"] == reduction


def test_a_sum_of_two_results_takes_total_for_sum() -> None:
    assert Step(id="s", op="compare", of="a", with_="b", how="total").how == "sum"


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


_ODA_BY_DONOR = {"id": "each", "op": "aggregate", "of": "oda", "by": "donor"}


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
        # Each donor's ODA over its own GDP, the total by donor saying whose figure divides it.
        (
            [_GDP, _ODA_BY_DONOR],
            {"id": "part", "op": "share_of", "of": "each", "per": "gdp", "how": "ratio"},
            "quotient_of",
            {"axis": "donor", "denominator_axis": "country"},
        ),
        (
            [_GDP, _ODA_BY_DONOR],
            {"id": "part", "op": "share_of", "of": "each", "per": "gdp", "how": "share"},
            "share_of",
            {"axis": "donor", "denominator_scope": "per_axis", "denominator_axis": "country"},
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
        "donor-as-percentage-of-country",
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
    denominator's or over its one figure. A share over one total states no choice where its
    denominator holds no figure of each member's own. Admission takes each plan."""
    draft = Draft.model_validate({"steps": [_ODA, *before, {**step, "ask": [0]}]})

    proposal = lower(draft, _place_readings())

    found = _requirement(proposal, kind)
    keyed = ("axis", "denominator_axis", "denominator_scope")
    assert {field: found[field] for field in keyed if field in found} == keys
    assert not proposal.decisions
    _admitted(proposal, "q")


@pytest.mark.parametrize(
    ("before", "step", "oda_across"),
    [
        # Two reads of every country cannot be paired member by member, and their
        # totals answer another question.
        (
            [_GDP, _GDP_2],
            {"id": "gap", "op": "compare", "of": "gdp", "with": "gdp_2", "how": "difference"},
            ("donor",),
        ),
        # A quotient divides by each member of the place side, never of a flow side.
        (
            [_GDP],
            {"id": "part", "op": "share_of", "of": "gdp", "per": "oda", "how": "ratio"},
            ("donor",),
        ),
    ],
    ids=["compare-two-reads", "country-over-donor"],
)
def test_a_step_over_every_country_it_cannot_key_is_a_problem_with_no_fix(
    before: list[dict[str, Any]], step: dict[str, Any], oda_across: tuple[str, ...]
) -> None:
    """A two-sided step over every country that cannot answer per member is refused
    with no fix: totalling its sides would answer another question."""
    draft = Draft.model_validate({"steps": [_ODA, *before, {**step, "ask": [0]}]})

    with pytest.raises(DraftError) as raised:
        lower(draft, _place_readings(oda_across=oda_across))

    (found,) = raised.value.problems
    assert (found.step, found.code, found.fix) == (step["id"], "side_read_whole", ())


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
        ([{**_KEPT, "of": "oda", "keep": ["Health", "Mining"]}], "for each, total by sector"),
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


@pytest.mark.parametrize(
    ("purpose", "between", "dropped"),
    [
        ({"set": ["CRSPurposeCode110", "CRSPurposeCode120"]}, [], True),
        ("CRSPurposeCode120", [], False),
        (None, [], False),
        ({"set": ["CRSPurposeCode110", "CRSPurposeCode120"]}, [_BY_SECTOR], False),
    ],
    ids=["several-sectors", "one-sector", "every-sector", "already-by-sector"],
)
def test_a_filter_on_sectors_is_left_out_only_where_its_read_adds_them_up(
    purpose: Any, between: list[dict[str, Any]], dropped: bool
) -> None:
    """A read of the sectors its definition names is their total with no filter. One of a
    single sector, or of every sector, totals more than the filter keeps. The reading lists no
    sectors: over the one side it holds open, the names go forward as members of it, and over
    several the filter is refused."""
    source = SelectedSource(
        spec_id=_ODA["spec"],
        sentence="aid",
        has_data=True,
        identity=identity_v2.made(
            shape={"measure": "amount", "slots": {"crsPurpose": purpose} if purpose else {}}
        ),
    )
    readings = _oda_readings()
    one_side = dataclasses.replace(readings.readings[_ODA["spec"]], sector=True, source=source)
    two_sides = dataclasses.replace(one_side, parties=(), across=("donor", "recipient"))
    readings, several = (
        dataclasses.replace(readings, readings={_ODA["spec"]: reading})
        for reading in (one_side, two_sides)
    )
    kept = {**_KEPT, "of": between[-1]["id"] if between else "oda", "keep": ["Health", "Education"]}

    with pytest.raises(DraftError) as raised:
        lower(
            Draft.model_validate({"steps": [_ODA, *between, kept]}),
            readings if between else several,
        )

    (found,) = [p for p in raised.value.problems if p.code == "unnamed_member"]
    assert found.fix == ()
    assert ("leave kept out" in found.say) is dropped
    assert ("set by to donor or recipient" in found.say) is (not between)
    for by in ({}, {"by": "donor"}) if not between else ():
        named = lower(
            Draft.model_validate({"steps": [_ODA, {**kept, **by}]}), readings
        ).evidence_requirements[-1]
        assert named["predicates"] == [
            {
                "kind": "member_in",
                "members": [{"name": name, "role": "donor"} for name in kept["keep"]],
            }
        ]
    assert "total by sector" in found.say
    assert len(found.say) <= SAY_CHARS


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


_COMBINED = UnsupportedOperation.CALCULATION_OVER_COMBINED
_NOT_KEPT = UnsupportedOperation.BREAKDOWN_NOT_KEPT


@pytest.mark.parametrize(
    ("why", "known", "code", "reason"),
    [
        ("no_operation_covers", {}, "no_operation_covers", None),
        ("in words", {}, "unsupported_ask", "unstated"),
        ("in words", {"gaps": {1: "timed_out"}}, "unsupported_ask", "timed_out"),
        ("no_operation_covers", {"gaps": {1: "unread"}}, "no_operation_covers", None),
        ("unsupported_ask", {"gaps": {1: "unread"}}, "unsupported_ask", "unread"),
        ("in words", {"gaps": {0: "timed_out"}}, "unsupported_ask", "unstated"),
        (
            "calculation_over_combined",
            {"earned": frozenset({_COMBINED}), "gaps": {1: "unread"}},
            "calculation_over_combined",
            None,
        ),
        ("in words", {"earned": frozenset({_COMBINED})}, "unsupported_ask", "unstated"),
        ("in words", {"declines": {1: _NOT_KEPT}}, "breakdown_not_kept", None),
        (
            "in words",
            {
                "declines": {1: UnsupportedOperation.UNSUPPORTED_ASK},
                "decline_reasons": {1: "withheld"},
            },
            "unsupported_ask",
            "withheld",
        ),
        (
            "in words",
            {
                "declines": {1: UnsupportedOperation.UNSUPPORTED_ASK},
                "decline_reasons": {1: "unstated"},
            },
            "unsupported_ask",
            "unstated",
        ),
        ("no_operation_covers", {"declines": {1: _NOT_KEPT}}, "breakdown_not_kept", None),
        (
            "unsupported_ask",
            {
                "gaps": {1: "unread"},
                "declines": {1: UnsupportedOperation.UNSUPPORTED_ASK},
                "decline_reasons": {1: "timed_out"},
            },
            "unsupported_ask",
            "unread",
        ),
    ],
    ids=[
        "a-code",
        "nothing-known",
        "gap",
        "another-code-over-gap",
        "gap-over-unsupported-ask",
        "gap-of-another-ask",
        "earned-over-gap",
        "a-code-another-ask-earned",
        "held-by-the-plan",
        "held-with-its-reason",
        "held-with-none",
        "held-over-a-code-nothing-earned",
        "gap-over-held",
    ],
)
def test_a_decline_takes_its_reason_from_what_the_entry_was_told(
    why: str,
    known: dict[str, Any],
    code: str,
    reason: str | None,
) -> None:
    reading = _one_reading(window=(2020, 2024), parties=(Party(name="Kenya", role="recipient"),))
    readings = Readings(
        question="q",
        asks=(Ask(text="total"), Ask(text="split")),
        readings={"spec_11111111111111111111111111111111": reading},
        **known,
    )
    draft = Draft(
        steps=(Step(id="oda", op="read", spec="spec_11111111111111111111111111111111", ask=(0,)),),
        declined=({"ask": 1, "why": why},),
    )
    held = 1 in readings.declines
    assert unexplained_declines(draft, readings) == (
        (1,) if reason == "unstated" and not held else ()
    )

    found = lowered(draft, readings)

    assert found.proposal.declined[0]["code"] == code
    assert found.reasons.get(1) == reason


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


@pytest.mark.parametrize(
    "step",
    [
        {"op": "aggregate", "of": "oda", "by": "sector"},
        {"op": "top_n", "of": "oda", "by": "sector", "n": 3},
        {"op": "share_of_total", "of": "oda", "over": "sector"},
    ],
    ids=["total", "ranking", "shares"],
)
def test_a_reading_of_one_sector_is_broken_down_by_sector(step: dict[str, Any]) -> None:
    """Education aid by sector: the reading holds education alone, and the plan reads it by
    sector at the level compile sets."""
    source = SelectedSource(
        spec_id=_ODA["spec"],
        sentence="aid",
        has_data=True,
        identity=identity_v2.made(
            shape={"measure": "amount", "slots": {"crsPurpose": "CRSPurposeCode110"}}
        ),
    )
    readings = _oda_readings()
    reading = dataclasses.replace(readings.readings[_ODA["spec"]], source=source)
    readings = dataclasses.replace(readings, readings={_ODA["spec"]: reading})
    draft = Draft.model_validate({"steps": [_ODA, {"id": "answer", **step, "ask": [0]}]})

    by_id = {r["id"]: r for r in lower(draft, readings).evidence_requirements}

    assert by_id["oda"]["breakdown"] == {"dimension": "sector", "level": 0}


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


@pytest.mark.parametrize(
    "answer",
    [
        {"op": "share_of_total", "of": "oda", "over": "recipient"},
        {"op": "change_over", "of": "oda"},
    ],
    ids=["share-of-a-total", "change"],
)
def test_a_step_over_counted_years_round_trips(answer: dict[str, Any]) -> None:
    """The whole kept to its part's years folds into the share, and a change's first year
    that the read's count gives is left out."""
    read = {"id": "oda", "op": "read", "spec": _SPEC, "last": 5}
    draft = Draft.model_validate({"steps": [read, answer | {"id": "answer", "ask": [0]}]})
    readings = _oda_readings(open_end=True)

    assert project(lower(draft, readings), readings).steps == draft.steps


@pytest.mark.parametrize("last", [None, 5], ids=["every-year", "latest-years"])
def test_the_note_on_summed_years_survives_a_plan_read_back(last: int | None) -> None:
    """The total of the years lowering writes for an ask that names no way folds into the
    step it totals, so lowering the draft again writes it and its choice of a mean."""
    readings = _across_years()
    [spec] = readings.readings
    draft = Draft.model_validate({"steps": [_DEBT | {"spec": spec, "last": last}]})
    lowered = lower(draft, readings)
    assert [d["slot"] for d in lowered.decisions] == ["debt_total_years"]

    projected = project(lowered, readings)

    assert projected.steps == draft.steps
    assert lower(projected, readings) == lowered


def _kenya_and_total() -> Readings:
    """US aid to Kenya and US aid in total, for an ask put to one figure over the years."""
    donor = Party(name="United States", role="donor")
    kenya = Party(name="Kenya", role="recipient")
    return Readings(
        question="q",
        asks=(Ask(text="Kenya's share of US aid", across_years=True),),
        readings={
            _SPEC: Reading(
                spec_id=_SPEC, text="Aid to Kenya", window=(2018, 2022), parties=(donor, kenya)
            ),
            _WORLD_SPEC: Reading(
                spec_id=_WORLD_SPEC, text="Aid", window=(2018, 2022), parties=(donor,)
            ),
        },
    )


_AID_TO_KENYA = {"id": "kenya", "op": "read", "spec": _SPEC}
_ALL_AID = {"id": "all", "op": "read", "spec": _WORLD_SPEC}
_OVER_YEARS = {"id": "summed", "op": "aggregate", "of": "kenya", "over": "years"}


@pytest.mark.parametrize(
    ("steps", "whole_of"),
    [
        ([_AID_TO_KENYA, {"op": "share_of_total", "of": "kenya", "over": "recipient"}], True),
        (
            [
                _AID_TO_KENYA | {"last": 3},
                {"op": "share_of_total", "of": "kenya", "over": "recipient"},
            ],
            True,
        ),
        (
            [
                _AID_TO_KENYA,
                _OVER_YEARS,
                {"op": "share_of_total", "of": "summed", "over": "recipient"},
            ],
            True,
        ),
        (
            [
                _AID_TO_KENYA,
                _ALL_AID,
                {"op": "share_of", "of": "kenya", "per": "all", "how": "share"},
            ],
            False,
        ),
    ],
    ids=["of-the-total", "latest-years", "of-a-summed-read", "of-another-read"],
)
def test_a_share_over_years_divides_the_totals_of_its_sides(
    steps: list[dict[str, Any]], whole_of: bool
) -> None:
    """The whole of a part is Search's own total of it, over the same years. The plan reads back
    as a draft that lowers to it again."""
    readings = _kenya_and_total()
    draft = Draft.model_validate({"steps": [*steps[:-1], steps[-1] | {"id": "share", "ask": [0]}]})

    lowered = lower(draft, readings)

    by_id = {r["id"]: r for r in lowered.evidence_requirements}
    share = by_id["share"]
    part, whole = (by_id[share[side]["input_id"]] for side in ("numerator", "denominator"))
    assert [(r["kind"], r["reduction"], r["group_by"]) for r in (part, whole)] == [
        ("aggregate", "sum", [])
    ] * 2
    read = by_id[whole["input_id"]]
    while read["kind"] == "filter":
        read = by_id[read["input_id"]]
    assert read.get("whole_of") == ({"part": "kenya", "axis": "recipient"} if whole_of else None)
    assert lowered.answered == ({"ask": 0, "outputs": ["share"]},)
    again = lower(project(lowered, readings), readings)
    assert again.evidence_requirements == lowered.evidence_requirements


@pytest.mark.parametrize("over", ["provider", "flow_scope"])
def test_a_share_of_the_whole_scope_names_its_axis_as_v2_does(over: str) -> None:
    share = {"id": "share", "op": "share_of_total", "of": "kenya", "over": over, "ask": [0]}

    lowered = lower(Draft.model_validate({"steps": [_AID_TO_KENYA, share]}), _kenya_and_total())

    wholes = [r["whole_of"] for r in lowered.evidence_requirements if r.get("whole_of")]
    assert wholes == [{"part": "kenya", "axis": "flow_scope"}]


def _named_sides(part: tuple[Party, ...], whole: tuple[Party, ...]) -> Readings:
    """An ask across years, with `_PART` and `_ALL` naming the parties of each side."""
    return Readings(
        question="q",
        asks=(Ask(text="share", across_years=True),),
        readings={
            read["spec"]: Reading(
                spec_id=read["spec"], text=read["id"], window=(2018, 2022), parties=parties
            )
            for read, parties in ((_PART, part), (_ALL, whole))
        },
    )


def _share_draft(
    share: dict[str, Any], *, per: bool, totalled: tuple[str, ...], over: dict[str, str]
) -> Draft:
    """`share` of `_PART`, and of `_ALL` where `per`, each side `totalled` by the draft first."""
    sides = {"of": _PART, **({"per": _ALL} if per else {})}
    totals = {
        side: {"id": f"{read['id']}_sum", "op": "aggregate", "of": read["id"], **over}
        for side, read in sides.items()
        if side in totalled
    }
    reads = {side: step["id"] for side, step in (sides | totals).items()}
    steps = [*sides.values(), *totals.values(), {"id": "share", **share, **reads, "ask": [0]}]
    return Draft.model_validate({"steps": steps})


@pytest.mark.parametrize(
    ("totalled", "over"),
    [
        ((), {}),
        (("of", "per"), {"over": "years"}),
        (("of", "per"), {}),
        (("per",), {"over": "years"}),
    ],
    ids=["by-the-server", "by-the-draft", "by-the-draft-unsaid", "whole-by-the-draft"],
)
@pytest.mark.parametrize(
    ("share", "part", "whole", "scope"),
    [
        ({"op": "share_of_total", "over": "recipient"}, _TWO_OF_US, (), "pooled"),
        ({"op": "share_of_total", "over": "donor"}, _TWO_OF_US, (), "per_axis"),
        ({"op": "share_of", "how": "share"}, _TWO_OF_US, (_US,), "pooled"),
        ({"op": "share_of", "how": "share", "over": "recipient"}, _TWO_OF_US, (_US,), "pooled"),
        ({"op": "share_of", "how": "share"}, _TWO_OF_US, _TWO_OF_US[1:], "per_axis"),
        ({"op": "share_of", "how": "share"}, _TWO_PLACES, _TWO_PLACES, "per_axis"),
        ({"op": "share_of", "how": "share", "over": "recipient"}, *[_TWO_OF_US[1:]] * 2, None),
    ],
    ids=[
        "of-one-whole",
        "of-its-whole",
        "of-one-read",
        "of-one-read-over-them",
        "of-its-read",
        "of-its-read-in-no-role",
        "together",
    ],
)
def test_each_party_named_has_its_own_share_over_years(
    share: dict[str, Any],
    part: tuple[Party, ...],
    whole: tuple[Party, ...],
    scope: str | None,
    totalled: tuple[str, ...],
    over: dict[str, str],
) -> None:
    readings = _named_sides(part, whole)

    lowered = lower(_share_draft(share, per=bool(whole), totalled=totalled, over=over), readings)

    by_id = {r["id"]: r for r in lowered.evidence_requirements}
    made = by_id["share"]
    groups = [by_id[made[side]["input_id"]]["group_by"] for side in ("numerator", "denominator")]
    axis = scope and (part[-1].role or "country")
    assert (made.get("axis"), made.get("denominator_scope")) == (axis, scope)
    assert groups == [["entity"] if scope else [], ["entity"] if scope == "per_axis" else []]
    again = lower(project(lowered, readings), readings)
    assert again.evidence_requirements == lowered.evidence_requirements


@pytest.mark.parametrize(
    ("share", "whole"),
    [({"op": "share_of_total", "over": "recipient"}, ()), ({"op": "share_of"}, (_US,))],
    ids=["of-the-whole", "of-a-read"],
)
@pytest.mark.parametrize("over", [{"over": "years"}, {}], ids=["over-years", "years-unsaid"])
def test_parties_added_by_no_side_have_one_share_together(
    share: dict[str, Any], whole: tuple[Party, ...], over: dict[str, str]
) -> None:
    readings = _named_sides(_TWO_OF_US, whole)
    how = {"how": "share"} if whole else {}
    draft = _share_draft(share | how, per=bool(whole), totalled=("of",), over={"by": "none"} | over)

    lowered = lower(draft, readings)

    by_id = {r["id"]: r for r in lowered.evidence_requirements}
    made = by_id["share"]
    assert made.get("axis") is None
    assert [by_id[made[side]["input_id"]]["group_by"] for side in ("numerator", "denominator")] == [
        [],
        [],
    ]
    again = lower(project(lowered, readings), readings)
    assert again.evidence_requirements == lowered.evidence_requirements


@pytest.mark.parametrize("window", [(2018, 2022), (2022, 2022)], ids=["years", "one-year"])
@pytest.mark.parametrize("totalled", [(), ("of", "per")], ids=["by-the-server", "by-the-draft"])
@pytest.mark.parametrize("how", ["share", "ratio"])
@pytest.mark.parametrize(
    ("part", "whole", "by", "axis", "divisions"),
    [
        ((_US, _UK, _KENYA), _TWO_PLACES[:1], ("donor",), "donor", 1),
        ((_US, _UK, _KENYA, _ETHIOPIA), _TWO_PLACES, ("donor",), "donor", 2),
        (
            (_US, _UK, _KENYA, _ETHIOPIA),
            _TWO_PLACES,
            ("donor", "recipient"),
            ["donor", "recipient"],
            2,
        ),
        (
            (_US, _UK, _KENYA, _ETHIOPIA),
            _TWO_OF_US[1:],
            ("donor", "recipient"),
            ["donor", "recipient"],
            2,
        ),
    ],
    ids=["two-donors", "by-two-recipients", "by-pair", "by-pair-in-one-role"],
)
def test_a_division_keeps_the_sides_asked_for_whatever_its_years(
    part: tuple[Party, ...],
    whole: tuple[Party, ...],
    by: tuple[BreakdownWord, ...],
    axis: str | list[str],
    divisions: int,
    how: str,
    totalled: tuple[str, ...],
    window: tuple[int, int],
) -> None:
    """US and UK aid to Kenya, or to Kenya and Ethiopia, over each recipient's own figure. One
    division cannot match recipients and leave donors over one figure, so each recipient has
    its own."""
    named = _named_sides(part, whole)
    readings = dataclasses.replace(
        named,
        asks=(Ask(text="share", across_years=True, by=by),),
        readings={
            spec: dataclasses.replace(reading, window=window)
            for spec, reading in named.readings.items()
        },
    )
    draft = _share_draft(
        {"op": "share_of", "how": how}, per=True, totalled=totalled, over={"over": "years"}
    )

    lowered = lower(draft, readings)

    kinds = ("share_of", "quotient_of")
    made = [r for r in lowered.evidence_requirements if r["kind"] in kinds]
    assert [r["axis"] for r in made] == [axis] * divisions
    plan = _admitted(lowered, "q", by=by, across_years=True)
    assert roles_not_kept(plan) == {}
    said = {r["sentence"] for r in requirement_rows(plan) if r["id"] in {m["id"] for m in made}}
    assert len(said) == divisions
    again = lower(project(lowered, readings), readings)
    assert again.evidence_requirements == lowered.evidence_requirements


@pytest.mark.parametrize("window", [(2015, 2022), (2022, 2022)], ids=["years", "one-year"])
@pytest.mark.parametrize("how", ["share", "ratio"])
@pytest.mark.parametrize(
    ("part", "whole", "key"),
    [
        ((_US, _KENYA), _TWO_PLACES[:1], ()),
        ((_US, _UK, _KENYA), _TWO_PLACES[:1], (("donor", None),)),
        ((_US, _KENYA, _ETHIOPIA), _TWO_PLACES, (("recipient", "country"),)),
        (
            (_US, _KENYA, _ETHIOPIA),
            (*_TWO_PLACES, Party(name="Ghana")),
            (("recipient", "country"),),
        ),
        (_TWO_PLACES, _TWO_PLACES, (("country", "country"),)),
    ],
    ids=["one-donor", "two-donors", "two-recipients", "of-three-countries", "of-the-same-places"],
)
def test_a_percentage_of_another_measure_pairs_its_parties_as_a_ratio_does(
    part: tuple[Party, ...],
    whole: tuple[Party, ...],
    key: tuple[tuple[str, str | None], ...],
    how: str,
    window: tuple[int, int],
) -> None:
    """Aid as a percentage of GDP and aid per dollar of it differ in unit alone: each party
    over its own GDP, whoever else the GDP is read for."""
    named = _named_sides(part, whole)
    readings = dataclasses.replace(
        named,
        asks=(Ask(text="share"),),
        readings={
            spec: dataclasses.replace(reading, window=window)
            for spec, reading in named.readings.items()
        },
    )
    draft = _share_draft({"op": "share_of", "how": how}, per=True, totalled=(), over={})

    proposal = lower(draft, readings)

    made = proposal.evidence_requirements[-1]
    axes = [key_phrases(made.get(name)) for name in ("axis", "denominator_axis")]
    if how == "share" and key and key[0][1] is not None:
        assert made["denominator_scope"] == "per_axis"
        axes[1] = axes[1] or axes[0]
    assert made["kind"] == ("share_of" if how == "share" else "quotient_of")
    assert axes == [tuple(s for s, _ in key), tuple(o for _, o in key if o is not None)]
    _admitted(proposal, "q")
    again = lower(project(proposal, readings), readings)
    assert again.evidence_requirements == proposal.evidence_requirements


_ONLY_US = {"id": "us", "op": "filter", "of": "part", "keep": ["United States"], "by": "donor"}
_DIVIDED = {"id": "share", "op": "share_of", "of": "part", "per": "all", "how": "ratio"}
_OF_ALL_DONORS = {"id": "share", "op": "share_of_total", "of": "part", "over": "donor"}
_TOP_SHARE = {"id": "top", "op": "top_n", "of": "share", "by": "recipient", "n": 1}


@pytest.mark.parametrize(
    ("steps", "part", "whole", "by", "key"),
    [
        (
            [_ONLY_US, _DIVIDED | {"of": "us", "per": "part", "how": "share"}],
            (_US, _UK, _KENYA, _ETHIOPIA),
            _TWO_PLACES,
            ("recipient",),
            ("recipient", "per_axis", None),
        ),
        (
            [_OF_ALL_DONORS],
            (_US, _KENYA, _ETHIOPIA),
            _TWO_PLACES,
            ("donor", "recipient"),
            ("recipient", "per_axis", None),
        ),
        ([_DIVIDED], (_US, _KENYA), _TWO_PLACES, ("recipient",), ("recipient", None, "country")),
        (
            [_DIVIDED | {"how": "share"}],
            (_US, _KENYA),
            _TWO_PLACES,
            ("recipient",),
            ("recipient", "per_axis", "country"),
        ),
        (
            [_DIVIDED | {"how": "share", "over": "donor"}],
            (_US, _KENYA),
            (_US, _UK, _KENYA),
            ("donor",),
            ("donor", "pooled", None),
        ),
        (
            [_DIVIDED, _TOP_SHARE],
            (_US, _KENYA, _ETHIOPIA),
            _TWO_PLACES,
            ("donor", "recipient"),
            ("recipient", None, "country"),
        ),
        ([_DIVIDED, _TOP_SHARE], (_US, _UK, _KENYA, _ETHIOPIA), _TWO_PLACES, ("recipient",), None),
    ],
    ids=[
        "of-its-own-read",
        "one-donor-of-every-donor",
        "one-of-the-whole-s-parties",
        "one-of-the-whole-s-parties-as-percentage",
        "one-of-the-donors-added-up",
        "one-donor-ranked",
        "two-donors-ranked",
    ],
)
def test_a_division_matches_the_parties_its_whole_holds(
    steps: list[dict[str, Any]],
    part: tuple[Party, ...],
    whole: tuple[Party, ...],
    by: tuple[BreakdownWord, ...],
    key: tuple[str, str | None, str | None] | None,
) -> None:
    """A side is divided by its own figure wherever the whole names its parties, and a side of
    one party takes no key from the others. A ranked division cannot be split by recipient."""
    readings = dataclasses.replace(_named_sides(part, whole), asks=(Ask(text="share", by=by),))
    draft = Draft.model_validate({"steps": [_PART, _ALL, *steps[:-1], steps[-1] | {"ask": [0]}]})

    if key is None:
        with pytest.raises(DraftError) as raised:
            lower(draft, readings)
        assert [(p.step, p.code) for p in raised.value.problems] == [("share", "shares_not_summed")]
        return
    made = next(r for r in lower(draft, readings).evidence_requirements if r["id"] == "share")
    assert (made["axis"], made.get("denominator_scope"), made.get("denominator_axis")) == key


def test_a_ratio_by_two_open_sides_takes_no_country_twice() -> None:
    sides = {_PART["spec"]: ("donor", "recipient"), _ALL["spec"]: ("country",)}
    named = _named_sides((), ())
    readings = dataclasses.replace(
        named,
        asks=(Ask(text="share", by=("donor", "recipient")),),
        readings={k: dataclasses.replace(r, across=sides[k]) for k, r in named.readings.items()},
    )
    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": [_PART, _ALL, _DIVIDED | {"ask": [0]}]}), readings)
    assert [(p.step, p.code) for p in raised.value.problems] == [("share", "side_read_whole")]


def test_a_total_by_donor_adds_up_the_members_of_the_one_group_a_filter_keeps() -> None:
    groups = tuple(Party(name=n, role="recipient", members=True) for n in ("Africa", "Asia"))
    kept = {"id": "f", "op": "filter", "of": "part", "keep": ["Africa"], "by": "recipient"}
    total = {"id": "t", "op": "aggregate", "of": "f", "by": "donor", "ask": [0]}
    readings = _named_sides((_US, _UK, *groups), ())

    lowered = lower(Draft.model_validate({"steps": [_PART, kept, total]}), readings)

    assert _requirement(lowered, "aggregate")["by"] == "donor"


_PAIRS = (_US, _UK, _KENYA, _ETHIOPIA)
_GHANA = Party(name="Ghana", role="recipient")
_EIGHT = tuple(Party(name=f"Place {n}", role="recipient") for n in range(8))


@pytest.mark.parametrize(
    ("steps", "part", "whole"),
    [
        ([_DIVIDED], (_US, _UK, *_EIGHT), _EIGHT),
        ([_DIVIDED | {"how": "share"}], _PAIRS, (_KENYA, _GHANA)),
        ([_DIVIDED], _PAIRS, (_KENYA, _GHANA)),
        ([_OF_ALL_DONORS], _PAIRS, _TWO_PLACES),
        ([_DIVIDED | {"how": "share"}, _TOP_SHARE | {"by": "donor"}], _PAIRS, _PAIRS),
    ],
    ids=["too-many", "other-recipients", "ratio-of-others", "of-every-donor", "ranked-pairs"],
)
def test_a_division_that_would_mix_totals_is_refused_on_its_own_step(
    steps: list[dict[str, Any]], part: tuple[Party, ...], whole: tuple[Party, ...]
) -> None:
    draft = Draft.model_validate({"steps": [_PART, _ALL, *steps[:-1], steps[-1] | {"ask": [0]}]})
    readings = dataclasses.replace(_named_sides(part, whole), asks=(Ask(text="share"),))

    with pytest.raises(DraftError) as raised:
        lower(draft, readings)

    assert ("share", "shares_not_summed") in [(p.step, p.code) for p in raised.value.problems]


_HEALTH_LABEL, _AID_LABEL, _GDP_LABEL, _DEBT_LABEL = (
    "gross disbursements (health, official development assistance)",
    "gross disbursements (official development assistance)",
    "Nominal gross domestic product",
    "External debt stocks, total",
)
_FLOW = {"measure": "amount", "population_type": "FinancialFlow", "stat_type": "measuredValue"}
_PER_PERSON_LABEL = "Nominal gross domestic product per capita"
# The shape of the definition each label's reads are served by, as `/v2` states it.
_SHAPES: dict[str, dict[str, Any]] = {
    _HEALTH_LABEL: _FLOW
    | {"slots": {"crsPurpose": "CRSPurposeCode120", "financialFlowType": "Disbursement"}},
    _AID_LABEL: _FLOW
    | {"slots": {"dac2aAidType": "DAC2aAidType206", "financialFlowType": "Disbursement"}},
    _GDP_LABEL: _FLOW
    | {"measurement_qualifier": "Nominal", "population_type": "EconomicActivity"}
    | {"slots": {"activitySource": "GrossDomesticProduction"}},
    _DEBT_LABEL: _FLOW | {"population_type": "Debt"},
}
_SHAPES[_PER_PERSON_LABEL] = _SHAPES[_GDP_LABEL] | {"measurement_denominator": {"unresolved": True}}
# The nodes each party is read at, a group read by member at its members'.
_NODES = {
    "United States": ("country/USA",),
    "United Kingdom": ("country/GBR",),
    "France": ("country/FRA",),
    "Kenya": ("country/KEN",),
    "Ethiopia": ("country/ETH",),
    "Uganda": ("country/UGA",),
    "Ghana": ("country/GHA",),
    "World": ("Earth",),
    "Africa": ("country/ETH", "country/KEN", "country/UGA"),
    "DAC": ("country/FRA", "country/GBR", "country/USA"),
}
# A side as a definition names it, and as a source's entities do, by a draft's word for it.
_ROLES = {"donor": "provider", "recipient": "recipient", "country": "place"}
_COLUMNS = {"donor": "origin", "recipient": "destination", "country": "observationAbout"}
_FRENCH = Party(name="France", role="donor")
_PLACES = tuple(Party(name=name) for name in ("Kenya", "Ethiopia", "Uganda"))
_PER_RECIPIENT = (("recipient", "country"),)


def _source(label: str, parties: tuple[Party, ...], opened: tuple[str, ...]) -> SelectedSource:
    """The source of a read of `label` for `parties`, with the sides `opened` left open."""
    nodes = [(party.role or "country", node) for party in parties for node in _NODES[party.name]]
    roles: dict[str, list[str]] = {}
    for side, node in nodes:
        roles.setdefault(_ROLES[side], []).append(node)
    labels = {nodes[0]: name for name, nodes in _NODES.items() if len(nodes) == 1}
    open_roles = {"open_roles": [_ROLES[side] for side in opened], "party_totals": "left_out"}
    return SelectedSource.model_construct(
        measure_label=label,
        entities=tuple(
            ResolvedEntity(role=_COLUMNS[side], ref=node, label=labels[node])
            for side, node in nodes
        ),
        identity=identity_v2.made(
            shape=_SHAPES[label],
            window={"kind": "range", "from": 2018, "to": 2022},
            **({"roles": roles} if roles else {}),
            **(open_roles if opened else {}),
        ),
    )


def _measured(
    part: tuple[str, tuple[Party, ...], tuple[str, ...]],
    whole: tuple[str, tuple[Party, ...], tuple[str, ...]],
    by: tuple[BreakdownWord, ...] = (),
) -> Readings:
    """`_named_sides` with the source and the open sides of each side's measure."""
    named = _named_sides(part[1], whole[1])
    return dataclasses.replace(
        named,
        asks=(Ask(text="share", by=by),),
        readings={
            read["spec"]: dataclasses.replace(
                named.readings[read["spec"]], across=side[2], source=_source(*side)
            )
            for read, side in ((_PART, part), (_ALL, whole))
        },
    )


@pytest.mark.parametrize("how", ["share", "ratio"])
@pytest.mark.parametrize(
    ("part", "whole", "by", "said"),
    [
        ((_AID_LABEL, _TWO_OF_US, ()), (_GDP_LABEL, (), ("country",)), (), "filter"),
        ((_AID_LABEL, _TWO_OF_US, ()), (_GDP_LABEL, (), ("country",)), ("recipient",), "filter"),
        ((_AID_LABEL, (_US, _AFRICANS), ()), (_GDP_LABEL, (), ("country",)), (), "group"),
        ((_AID_LABEL, _TWO_OF_US, ()), (_GDP_LABEL, _PLACES[:1], ()), (), "same places"),
        (
            (_AID_LABEL, _TWO_OF_US, ()),
            (_GDP_LABEL, (_PLACES[0], Party(name="Ghana")), ()),
            (),
            "same places",
        ),
        (
            (_AID_LABEL, (_US,), ("recipient",)),
            (_GDP_LABEL, _PLACES[:2], ()),
            ("recipient",),
            "same places",
        ),
        ((_AID_LABEL, (_KENYA,), ("donor",)), (_GDP_LABEL, (), ("country",)), (), "whose figure"),
        (
            (_AID_LABEL, (_KENYA,), ("donor",)),
            (_GDP_LABEL, (), ("country",)),
            ("donor",),
            "whose figure",
        ),
        (
            (_AID_LABEL, (_US, _UK, _KENYA), ()),
            (_GDP_LABEL, tuple(Party(name=p.name) for p in (_US, _UK, _KENYA)), ()),
            (),
            "donor and recipient sides",
        ),
    ],
    ids=[
        "recipients-over-every-country",
        "listed-recipients-over-every-country",
        "group-over-every-country",
        "recipients-over-one-of-them",
        "recipients-over-one-of-them-and-another",
        "every-recipient-over-two-places",
        "every-donor-over-every-country",
        "listed-donors-over-every-country",
        "places-on-both-sides",
    ],
)
def test_a_division_not_sure_whose_figure_divides_is_refused_with_no_total(
    part: tuple[str, tuple[Party, ...], tuple[str, ...]],
    whole: tuple[str, tuple[Party, ...], tuple[str, ...]],
    by: tuple[BreakdownWord, ...],
    said: str,
    how: str,
) -> None:
    """Two sides pair where one holds the parties of the other. Any other pair is refused, never
    guessed or pooled, whatever the measures are called, for a share as for a ratio."""
    draft = Draft.model_validate({"steps": [_PART, _ALL, _DIVIDED | {"how": how, "ask": [0]}]})

    with pytest.raises(DraftError) as raised:
        lower(draft, _measured(part, whole, by))

    (found,) = raised.value.problems
    assert (found.step, found.code, found.fix) == ("share", "shares_not_summed", ())
    assert said in found.say


_EVERY = ("country",)
_KENYAN, _THREE = _PLACES[:1], _PLACES
_MEMBERS = (Party(name="Africa", members=True),)
_DAC = (Party(name="DAC", role="donor", members=True),)
_DONORS = (_US, _UK, _FRENCH)

# What divides each party of the part: `own`, its own figure of the whole; `one`, the whole's one
# party; `total`, the whole added up; or `None`, which is refused. The first is for a whole that
# counts what the part does, as GDP over GDP, and the second for another measure, as debt over GDP
# or a donor's health aid over its aid.
_DIVIDES: dict[str, tuple[tuple[Party, ...], tuple[Party, ...], str | None, str | None]] = {
    "one/itself": (_KENYAN, _KENYAN, "own", "own"),
    "several/one-of-them": (_THREE, _KENYAN, "one", None),
    "group/one": (_MEMBERS, _KENYAN, "one", None),
    "every/one": ((), _KENYAN, "one", None),
    "every/world": ((), (Party(name="World"),), "one", "one"),
    "one/list": (_KENYAN, _THREE, "total", None),
    "several/list": (_THREE[:2], _THREE, "total", None),
    "several/list-of-others": (_THREE[:2], _THREE[1:], None, None),
    "group/list": (_MEMBERS, _THREE, None, None),
    "every/list": ((), _THREE, None, None),
    "one/group": (_KENYAN, _MEMBERS, "total", None),
    "several/group": (_THREE[:2], _MEMBERS, "total", None),
    "group/itself": (_MEMBERS, _MEMBERS, "own", "own"),
    "every/group": ((), _MEMBERS, "total", None),
    "one/every": (_KENYAN, (), "total", None),
    "several/every": (_THREE[:2], (), "total", None),
    "group/every": (_MEMBERS, (), "total", None),
    "every/every": ((), (), "own", "own"),
    "donors/one-of-them": (_DONORS, (_US,), "one", None),
    "donors-group/one": (_DAC, (_US,), "one", None),
    "several/another": (_THREE[:2], _THREE[2:], "one", "one"),
    "donor/list": ((_US,), _DONORS, "total", None),
    "donors/list": (_DONORS[:2], _DONORS, "total", None),
    "donor/group": ((_US,), _DAC, "total", None),
    "donors/group": (_DONORS[:2], _DAC, "total", None),
}


@pytest.mark.parametrize("how", ["share", "ratio"])
@pytest.mark.parametrize("by", [(), ("donor", "country")], ids=["unlisted", "listed"])
@pytest.mark.parametrize("same", [True, False], ids=["same-measure", "other-measure"])
@pytest.mark.parametrize("shape", _DIVIDES)
def test_what_divides_each_party_of_a_part(
    shape: str, same: bool, by: tuple[BreakdownWord, ...], how: str
) -> None:
    """Every shape of two results on one side, for a share as for a ratio. A refusal says what the
    draft can do, the total first, and a total of every country is its ready fix."""
    part, whole, *divides = _DIVIDES[shape]
    expected = divides[0 if same else 1]
    side = (*part, *whole, Party(name="any"))[0].role or "country"
    # An ask lists no one country by itself.
    by = tuple(word for word in by if word == side and part != _KENYAN)
    counted, other = (_AID_LABEL, _HEALTH_LABEL) if side == "donor" else (_GDP_LABEL, _DEBT_LABEL)
    readings = _measured(
        (counted if same else other, part, () if part else _EVERY),
        (counted, whole, () if whole else _EVERY),
        by,
    )
    steps = [_PART, _ALL, _DIVIDED | {"how": how, "ask": [0]}]
    if expected is None or (expected == "total" and not whole):
        with pytest.raises(DraftError) as raised:
            lower(Draft.model_validate({"steps": steps}), readings)
        (found,) = raised.value.problems
        if expected is None:
            assert (found.code, found.fix) == ("shares_not_summed", ())
            first = "read both" if len(whole) == 1 and not whole[0].members else "total all first"
            assert found.say.partition(": ")[2].startswith(first)
            return
        fixed = {step["id"] for step in found.fix}
        steps = [*(step for step in steps if step["id"] not in fixed), *found.fix]

    proposal = lower(Draft.model_validate({"steps": steps}), readings)

    made = proposal.evidence_requirements[-1]
    apart = len(part) != 1 or bool(by)
    matched = made.get("denominator_scope") == "per_axis" or "denominator_axis" in made
    assert key_phrases(made.get("axis")) == ((side,) if apart else ())
    assert matched is (expected == "own" and apart)
    _admitted(proposal, "q", by=by)


def test_gdp_per_person_and_gdp_are_two_measures() -> None:
    """dfo-apis serves GDP per capita under GDP's own shape but for a denominator it states as
    unresolved, so that member alone tells the two apart."""
    readings = _measured((_PER_PERSON_LABEL, _THREE, ()), (_GDP_LABEL, _KENYAN, ()))

    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": [_PART, _ALL, _DIVIDED | {"ask": [0]}]}), readings)

    assert [found.code for found in raised.value.problems] == ["shares_not_summed"]


_US_ALONE, _UK_ALONE = ({"id": f"{who}_gdp", "op": "share_of", "of": who} for who in ("us", "uk"))


@pytest.mark.parametrize(
    ("across_years", "reads", "steps", "by", "outcome"),
    [
        (False, ("us", "uk", "gdp"), [_US_ALONE, _UK_ALONE], ("donor",), {"us_gdp", "uk_gdp"}),
        (
            False,
            ("us", "uk", "gdp"),
            [_US_ALONE, _UK_ALONE, {"id": "both", "op": "join", "of": "us_gdp", "with": "uk_gdp"}],
            ("donor",),
            {"both"},
        ),
        (
            False,
            ("aid", "people"),
            [{"id": "each", "op": "share_of", "of": "aid", "per": "people", "over": "none"}],
            ("donor", "recipient"),
            {"each_1", "each_2"},
        ),
        (
            False,
            ("aid", "people"),
            [{"id": "each", "op": "share_of", "of": "aid", "per": "people", "over": "donor"}],
            ("donor", "recipient"),
            {"each_1", "each_2"},
        ),
        (
            False,
            ("french",),
            [{"id": "low", "op": "top_n", "of": "french", "by": "year"}],
            (),
            None,
        ),
        (
            True,
            ("french",),
            [{"id": "low", "op": "top_n", "of": "french", "by": "period"}],
            (),
            None,
        ),
        (False, ("gdp",), [{"id": "low", "op": "top_n", "of": "gdp", "by": "year"}], (), None),
        (
            False,
            ("people",),
            [{"id": "low", "op": "top_n", "of": "people", "by": "year"}],
            (),
            None,
        ),
        (
            False,
            ("africa",),
            [{"id": "low", "op": "top_n", "of": "africa", "by": "years"}],
            (),
            None,
        ),
        (
            False,
            ("people",),
            [
                {"id": "part", "op": "share_of_total", "of": "people", "over": "country"},
                {"id": "low", "op": "top_n", "of": "part", "by": "Period"},
            ],
            (),
            None,
        ),
        (False, ("french",), [], (), {"french"}),
    ],
    ids=[
        "share-per-donor",
        "shares-joined",
        "per-person",
        "per-person-over-donor",
        "lowest-by-year",
        "lowest-by-period",
        "one-country-by-year",
        "countries-by-year",
        "group-by-year",
        "share-by-year",
        "each-year",
    ],
)
def test_the_drafts_of_recorded_questions(
    across_years: bool,
    reads: tuple[str, ...],
    steps: list[dict[str, Any]],
    by: tuple[BreakdownWord, ...],
    outcome: set[str] | None,
) -> None:
    """Drafts the planner sent for "US aid and UK aid as a share of Kenya's GDP, by donor", "aid per
    person from the US and the UK to Kenya and Ethiopia" and "in which year was French aid to Kenya
    lowest": each is admitted as sent, or is told to answer with each year's figure."""
    held = {
        "us": (_US, _KENYA),
        "uk": (_UK, _KENYA),
        "gdp": (Party(name="Kenya"),),
        "aid": (_US, _UK, _KENYA, _ETHIOPIA),
        "people": (Party(name="Kenya"), Party(name="Ethiopia")),
        "africa": (Party(name="Africa", members=True),),
        "french": (Party(name="France", role="donor"), _KENYA),
    }
    specs = {name: f"spec_{number:032x}" for number, name in enumerate(held)}
    window = (2010, 2022) if len(reads) == 1 else (2022, 2022)
    readings = Readings(
        question="q",
        asks=(Ask(text="q", across_years=across_years, by=by),),
        readings={
            specs[name]: Reading(spec_id=specs[name], text=name, window=window, parties=held[name])
            for name in reads
        },
    )
    sent: list[dict[str, Any]] = [
        {"id": name, "op": "read", "spec": specs[name]} for name in reads
    ] + [
        step | ({"how": "ratio", "per": "gdp"} | step if step["op"] == "share_of" else {})
        for step in steps
    ]
    answering = [
        step for step in sent if not any(step["id"] in s.values() for s in sent if s != step)
    ]
    for step in answering:
        step["ask"] = [0]
    draft = Draft.model_validate({"steps": sent})

    if outcome is None:
        with pytest.raises(DraftError) as raised:
            lower(draft, readings)
        (found,) = raised.value.problems
        assert (found.step, found.field, found.code) == ("low", "by", "bad_value")
        assert f"give {steps[-1]['of']} its ask" in found.say
        return
    proposal = lower(draft, readings)
    [answered] = proposal.answered
    assert set(answered["outputs"]) == outcome
    _admitted(proposal, "q", by=by)


@pytest.mark.parametrize("how", ["share", "ratio"])
@pytest.mark.parametrize(
    ("part", "across", "said", "steps", "key"),
    [
        (
            (_US,),
            ("recipient",),
            "total part by=recipient for each recipient's own, or filter all to the donor parties",
            [{"id": "of", "op": "aggregate", "of": "part", "by": "recipient"}],
            ("recipient", "country"),
        ),
        (
            (_KENYA,),
            ("donor",),
            "filter all to the recipient parties of part, or total part by=donor",
            [
                {"id": "of", "op": "aggregate", "of": "part"},
                {"id": "per", "op": "filter", "of": "all", "keep": ["Kenya"], "by": "country"},
            ],
            None,
        ),
        (
            _TWO_OF_US,
            (),
            "filter all to the recipient parties of part, or filter all to the donor parties",
            [
                {"id": "per", "op": "filter", "of": "all", "by": "country"}
                | {"keep": ["Kenya", "Ethiopia"]}
            ],
            ("recipient", "country"),
        ),
    ],
    ids=["every-recipient", "every-donor", "named-on-both-sides"],
)
def test_each_way_a_refusal_names_to_say_whose_figure_divides_is_planned(
    part: tuple[Party, ...],
    across: tuple[str, ...],
    said: str,
    steps: list[dict[str, Any]],
    key: tuple[str, str] | None,
    how: str,
) -> None:
    """The receiving side comes first, and a draft that follows it is planned at once."""
    readings = _measured((_AID_LABEL, part, across), (_GDP_LABEL, (), ("country",)))
    share = _DIVIDED | {"how": how, "ask": [0]}
    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": [_PART, _ALL, share]}), readings)
    (found,) = raised.value.problems
    assert said in found.say

    share |= {step["id"]: f"new_{step['id']}" for step in steps}
    steps = [step | {"id": f"new_{step['id']}"} for step in steps]
    proposal = lower(Draft.model_validate({"steps": [_PART, _ALL, *steps, share]}), readings)

    made = proposal.evidence_requirements[-1]
    assert (made.get("axis"), made.get("denominator_axis")) == (key or (None, None))
    _admitted(proposal, "q")


@pytest.mark.parametrize("how", ["share", "ratio"])
@pytest.mark.parametrize(
    ("steps", "share", "part", "whole", "key"),
    [
        (
            [],
            {},
            (_HEALTH_LABEL, (_US, _UK), ()),
            (_AID_LABEL, (_US, _UK), ()),
            (("donor", "donor"),),
        ),
        (
            [
                {"id": "gdps", "op": "filter", "of": "all", "by": "country"}
                | {"keep": ["Kenya", "Ethiopia"]}
            ],
            {"per": "gdps"},
            (_AID_LABEL, _TWO_OF_US, ()),
            (_GDP_LABEL, (), ("country",)),
            _PER_RECIPIENT,
        ),
        (
            [{"id": "each", "op": "aggregate", "of": "part", "by": "donor"}],
            {"of": "each"},
            (_AID_LABEL, (_KENYA,), ("donor",)),
            (_GDP_LABEL, (), ("country",)),
            (("donor", "country"),),
        ),
        (
            [{"id": "ten", "op": "top_n", "of": "all", "by": "country", "n": 10}],
            {"per": "ten"},
            (_AID_LABEL, (), ("recipient",)),
            (_GDP_LABEL, (), ("country",)),
            _PER_RECIPIENT,
        ),
    ],
    ids=["of-their-own", "filtered", "totalled-by-donor", "of-the-largest"],
)
def test_a_division_the_draft_says_the_pairs_of_is_planned(
    steps: list[dict[str, Any]],
    share: dict[str, Any],
    part: tuple[str, tuple[Party, ...], tuple[str, ...]],
    whole: tuple[str, tuple[Party, ...], tuple[str, ...]],
    key: tuple[tuple[str, str], ...],
    how: str,
) -> None:
    divided = _DIVIDED | {"how": how, "ask": [0]} | share
    readings = _measured(part, whole)
    if "ten" in [step["id"] for step in steps]:
        years = dataclasses.replace(readings.readings[_ALL["spec"]], window=(2022, 2022))
        first = dataclasses.replace(readings.readings[_PART["spec"]], window=(2022, 2022))
        readings = dataclasses.replace(
            readings, readings={_ALL["spec"]: years, _PART["spec"]: first}
        )

    proposal = lower(Draft.model_validate({"steps": [_PART, _ALL, *steps, divided]}), readings)

    made = next(r for r in proposal.evidence_requirements if r["id"] == "share")
    axes = [key_phrases(made.get(name)) for name in ("axis", "denominator_axis")]
    assert (axes[0], axes[1] or axes[0]) == (tuple(s for s, _ in key), tuple(o for _, o in key))
    assert not proposal.decisions
    shapes = frame_shapes(_admitted(proposal, "q"))
    assert shapes["share"].limited is (share.get("per") == "ten")


@pytest.mark.parametrize("how", ["share", "ratio"])
def test_the_fix_of_an_open_donor_side_keeps_each_recipient(how: str) -> None:
    """Aid to two countries, from every donor, over the GDP of those two: the total the refusal
    offers keeps each recipient apart, whose own GDP divides it."""
    readings = _measured(
        (_AID_LABEL, (_KENYA, _ETHIOPIA), ("donor",)), (_GDP_LABEL, _PLACES[:2], ())
    )
    steps = [_PART, _ALL, _DIVIDED | {"how": how, "ask": [0]}]
    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": steps}), readings)
    (found,) = raised.value.problems
    assert found.code == "side_read_whole"
    fixed = {step["id"]: step for step in found.fix}

    proposal = lower(Draft.model_validate({"steps": [_PART, _ALL, *fixed.values()]}), readings)

    made = proposal.evidence_requirements[-1]
    assert (made["axis"], made["denominator_axis"]) == ("recipient", "country")
    _admitted(proposal, "q")


@pytest.mark.parametrize(
    ("part", "whole", "options"),
    [
        ((_US, _UK, _KENYA), _PLACES[:1], []),
        (_TWO_OF_US, (Party(name="United States"),), []),
        ((_US, _UK), (_US, _UK, _FRENCH), [["pooled", "per_axis"]]),
    ],
    ids=["donors-over-one-gdp", "recipients-over-one-gdp", "donors-over-their-total"],
)
def test_a_share_of_one_total_offers_its_members_own_figure_only_where_it_holds_one(
    part: tuple[Party, ...], whole: tuple[Party, ...], options: list[list[str]]
) -> None:
    """Each choice the card offers can be planned: a donor has no GDP among one recipient's."""
    readings = _measured((_HEALTH_LABEL, part, ()), (_AID_LABEL, whole, ()))
    share = _DIVIDED | {"how": "share", "ask": [0]} | ({"over": "donor"} if options else {})

    for picked in (None, *(options[0] if options else ())):
        step = share | ({"picked": {"scope": picked}} if picked else {})
        proposal = lower(Draft.model_validate({"steps": [_PART, _ALL, step]}), readings)

        assert [d["options"] for d in proposal.decisions] == options
        assert proposal.evidence_requirements[-1]["denominator_scope"] == (picked or "pooled")
        _admitted(proposal, "q")


def test_a_share_totalled_over_an_open_side_is_not_divided_by_each_of_its_members() -> None:
    named = _named_sides((_KENYA,), _TWO_OF_US[1:])
    readings = dataclasses.replace(
        named,
        asks=(Ask(text="share", by=("donor",)),),
        readings={
            k: dataclasses.replace(r, across=("donor",), parties=r.parties[:2])
            for k, r in named.readings.items()
        },
    )
    total = {"id": "total", "op": "aggregate", "of": "all", "by": "donor"}
    share = _DIVIDED | {"per": "total", "how": "share", "over": "donor", "ask": [0]}
    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": [_PART, _ALL, total, share]}), readings)
    assert [(p.step, p.code) for p in raised.value.problems] == [("share", "side_read_whole")]


def test_a_split_division_takes_its_members_from_a_filter_and_their_side_from_each_result() -> None:
    kept = {
        "id": "f",
        "op": "filter",
        "of": "part",
        "keep": ["Kenya", "Ethiopia"],
        "by": "recipient",
    }
    named = _named_sides((_US, _UK), (Party(name="Kenya", role="donor"), _KENYA, _ETHIOPIA))
    part = dataclasses.replace(named.readings[_PART["spec"]], across=("recipient",))
    readings = dataclasses.replace(
        named,
        asks=(Ask(text="share", by=("donor", "recipient")),),
        readings=named.readings | {_PART["spec"]: part},
    )
    draft = Draft.model_validate({"steps": [_PART, _ALL, kept, _DIVIDED | {"of": "f", "ask": [0]}]})

    made = lower(draft, readings).evidence_requirements

    assert [r["axis"] for r in made if r["kind"] == "quotient_of"] == [["donor", "recipient"]] * 2
    under = {r["denominator"]["input_id"] for r in made if r["kind"] == "quotient_of"}
    filters = [r for r in made if r["id"] in under]
    assert {p["role"] for r in filters for p in r["predicates"]} == {"recipient"}


def test_a_ratio_split_by_the_server_is_told_by_the_draft_s_own_step() -> None:
    ratio = _share_draft({"op": "share_of", "how": "ratio"}, per=True, totalled=(), over={})
    assert shares_of_one_total(ratio, _named_sides(_PAIRS, _TWO_PLACES)) == {"share"}


def test_a_refused_split_names_the_draft_s_own_step() -> None:
    named = _named_sides((_US, _UK, _KENYA, _ETHIOPIA), _TWO_PLACES)
    one_year = dataclasses.replace(named.readings[_ALL["spec"]], window=(2022, 2022))
    readings = dataclasses.replace(named, readings=named.readings | {_ALL["spec"]: one_year})
    draft = _share_draft({"op": "share_of", "how": "share"}, per=True, totalled=(), over={})

    with pytest.raises(DraftError) as raised:
        lower(draft, readings)

    assert [(p.step, p.code) for p in raised.value.problems] == [("share", "shares_not_summed")]


def test_a_share_of_the_whole_takes_no_total_by_sector() -> None:
    total = {"id": "sectors", "op": "aggregate", "of": "kenya", "by": "sector", "over": "years"}
    share = {"id": "share", "op": "share_of_total", "of": "sectors", "over": "recipient"}
    draft = Draft.model_validate({"steps": [_AID_TO_KENYA, total, share | {"ask": [0]}]})

    with pytest.raises(DraftError) as raised:
        lower(draft, _kenya_and_total())

    assert [(p.step, p.code) for p in raised.value.problems] == [("share", "whole_needs_read")]


@pytest.mark.parametrize(
    "after",
    [
        {"op": "aggregate", "of": "share", "over": "years"},
        {"op": "filter", "of": "share", "keep": [">1"]},
    ],
    ids=["added", "summed-by-the-server"],
)
def test_yearly_shares_are_not_added_over_years(after: dict[str, Any]) -> None:
    share = {"id": "share", "op": "share_of_total", "of": "kenya", "over": "recipient"}
    draft = Draft.model_validate(
        {"steps": [_AID_TO_KENYA, share, after | {"id": "sum", "ask": [0]}]}
    )

    with pytest.raises(DraftError) as raised:
        lower(draft, _kenya_and_total())

    assert [(p.step, p.code) for p in raised.value.problems] == [("sum", "shares_not_summed")]


@pytest.mark.parametrize("unit", ["Percent", "RelativeChange", "CurrencyUSD"])
def test_yearly_rates_are_averaged_and_yearly_amounts_added(
    source: Callable[..., SelectedSource], unit: str
) -> None:
    """A series published as a per cent, ranked, totalled, and put to one figure by the server."""
    base = _across_years()
    [spec] = base.readings
    held = source(unit_ref=unit, unit_label=unit)
    readings = dataclasses.replace(
        base,
        asks=base.asks * 3,
        readings={spec: dataclasses.replace(base.readings[spec], source=held)},
    )
    draft = Draft.model_validate(
        {
            "steps": [
                {**_DEBT, "spec": spec},
                {"id": "total", "op": "aggregate", "of": "debt", "over": "years", "ask": [1]},
                {"id": "top", "op": "top_n", "of": "debt", "by": "debtor", "ask": [2]},
            ]
        }
    )

    lowered = lower(draft, readings)

    reductions = {r["id"]: r.get("reduction") for r in lowered.evidence_requirements}
    how = "sum" if unit == "CurrencyUSD" else "mean"
    assert reductions == {"debt": None, "total": how, "top": how, "debt_total": how}
    again = lower(project(lowered, readings), readings)
    assert again.evidence_requirements == lowered.evidence_requirements


_YEARS_RANKED = {"from": "2018", "to": "2022"}
_DONOR_SHARE = {"id": "shares", "op": "share_of_total", "of": "oda", "over": "donor"}
_SECTOR_SHARE = {"id": "shares", "op": "share_of_total", "of": "oda", "over": "sector"}


@pytest.mark.parametrize(
    ("steps", "years"),
    [
        ([_DONOR_SHARE, {**_TOP, "of": "shares", **_YEARS_RANKED}], (2018, 2022)),
        ([_DONOR_SHARE, {**_TOP, "of": "shares", "last": 3}], (2022, 2024)),
        ([_DONOR_SHARE, {**_TOP, "of": "shares", "from": "2015", "to": "2024"}], (2015, 2024)),
        ([_SECTOR_SHARE, {**_TOP, "of": "shares", "by": "sector", **_YEARS_RANKED}], (2018, 2022)),
        (
            [
                {**_BY_SECTOR, "of": "oda"},
                {**_SECTOR_SHARE, "of": "oda_by_sector"},
                {**_TOP, "of": "shares", "by": "sector", **_YEARS_RANKED},
            ],
            (2018, 2022),
        ),
    ],
    ids=["donors", "latest-donors", "every-year", "sectors", "sectors-totalled"],
)
def test_a_ranking_of_shares_over_years_divides_each_members_total(
    steps: list[dict[str, Any]], years: tuple[int, int]
) -> None:
    readings = _sector_readings() if steps[-1]["by"] == "sector" else _oda_readings()
    draft = Draft.model_validate({"steps": [_ODA, *steps]})

    lowered = lower(draft, readings)

    by_id = {r["id"]: r for r in lowered.evidence_requirements}
    share, top = by_id["shares"], by_id["top"]
    each, whole = (by_id[share[side]["input_id"]] for side in ("numerator", "denominator"))
    assert (each["kind"], each["reduction"], each.get("limit")) == ("rank", "sum", None)
    assert (whole["kind"], whole["reduction"], whole["group_by"]) == ("aggregate", "sum", [])
    for side in (each, whole):
        held = by_id[side["input_id"]].get("predicates") or ()
        assert [p["year"] for p in held] == list(years)
    assert top["limit"] == 10
    assert not {"reduction", "window_start", "window_end"} & top.keys()
    again = lower(project(lowered, readings), readings)
    assert again.evidence_requirements == lowered.evidence_requirements
    plan = _admitted(lowered, "q")
    said = {row["id"]: str(row["sentence"]) for row in requirement_rows(plan)}
    assert "added up over the years first" in said["shares"]
    assert not any("total of the total" in sentence for sentence in said.values())


@pytest.mark.parametrize(
    ("share", "top"),
    [
        ({"picked": {"scope": "per_axis"}}, _YEARS_RANKED),
        ({"ask": [1]}, _YEARS_RANKED),
        ({}, {"from": "4 years before latest", "to": "2023"}),
    ],
    ids=["own-whole", "shown-by-year", "counted-back"],
)
def test_a_ranking_of_shares_kept_by_year_takes_their_mean(
    share: dict[str, Any], top: dict[str, str]
) -> None:
    steps = [_ODA, _DONOR_SHARE | share, {**_TOP, "of": "shares", **top}]

    lowered = lower(Draft.model_validate({"steps": steps}), _oda_readings())

    assert _requirement(lowered, "rank")["reduction"] == "mean"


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


@pytest.mark.parametrize(
    ("answer", "group_by"),
    [
        ({"op": "join", "of": "spending", "with": "total"}, ["entity", "period"]),
        ({"op": "join", "of": "total", "with": "spending"}, ["entity", "period"]),
        ({"op": "compare", "of": "spending", "with": "total"}, ["period"]),
    ],
    ids=["join-right", "join-left", "compare"],
)
def test_a_total_a_join_reads_keeps_the_party_the_join_matches_on(
    answer: dict[str, Any], group_by: list[str]
) -> None:
    """Kenya's own spending beside the total of every donor's ODA to Kenya: the join
    matches Kenya on each side, so the total keeps it. A comparison matches the years."""
    readings = _oda_readings()
    [oda] = readings.readings.values()
    spending = Reading(
        spec_id=_WORLD_SPEC, text="Spending", window=(2015, 2024), parties=(Party(name="Kenya"),)
    )
    readings = dataclasses.replace(
        readings, readings={oda.spec_id: oda, spending.spec_id: spending}
    )
    draft = Draft.model_validate(
        {
            "steps": [
                {"id": "spending", "op": "read", "spec": spending.spec_id},
                {"id": "oda", "op": "read", "spec": oda.spec_id},
                {"id": "total", "op": "aggregate", "of": "oda", "ask": [1]},
                {"id": "both", "ask": [0], **answer},
            ]
        }
    )

    lowered = lower(draft, readings)

    assert _requirement(lowered, "aggregate")["group_by"] == group_by
    assert project(lowered, readings).steps == draft.steps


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


# The source and unit dev Search names for World Development Indicators GDP, as a `/v2`
# part names them.
_WDI = {
    "about": "source:",
    "kind": "source",
    "label": "World Development Indicators",
    "node": "dc/base/WorldDevelopmentIndicators",
    "origin": "provider_reported",
}
_CURRENT_USD = {
    "about": "unit:",
    "kind": "unit",
    "label": "Current US dollars",
    "node": "USDollar",
    "origin": "assumed",
}
_GDP_EVERY_PLACE = "spec_ac6bd09630143829a98233b29828bb76"
_GUATEMALA_GDP = "spec_b56fab9f3fca626986577032d132d2a6"
_GUATEMALA_POPULATION = "spec_b8920eb7ee283cdcfea0744515e4b194"

type Searched = tuple[dict[str, Any], dict[str, dict[str, Any]]]


def _gdp_every_place(*, places: int | None = 210) -> Searched:
    """Dev Search's "GDP across 210 places in 2022", asked with no place, as a `/v2`
    answer and the definition dfo-apis stores for its dataset: the place role left open,
    the part counting `places` members on it, or none with `None`."""
    part: dict[str, Any] = {
        "index": 0,
        "status": "definite",
        "dataset": {"id": _GDP_EVERY_PLACE, "href": f"/v2/datasets/{_GDP_EVERY_PLACE}"},
        "sentence": "GDP across 210 places in 2022.",
        "coverage": {"kind": "exact", "from": 2022, "to": 2022, "rows": 210},
        "members": {"count": 1, "exact": False, "served": 1},
        "names": [_CURRENT_USD, _WDI],
        "alternatives": [],
    }
    if places is not None:
        part["entity_axes"] = [{"role": "place", "members": places}]
    definition = identity_v2.made(
        open_roles=["place"], window={"kind": "range", "from": 2022, "to": 2022}
    )
    answer = {"status": "definite", "release": "b" * 64, "parts": [part]}
    return answer, {_GDP_EVERY_PLACE: definition}


def _guatemala_latest() -> Searched:
    """Dev Search's Guatemala GDP and total population, each in the latest year with
    data, 2025, as a `/v2` answer and the definitions dfo-apis stores for its datasets,
    each asking for the latest year."""
    guatemala = {
        "about": "where:",
        "kind": "place",
        "label": "Guatemala",
        "node": "country/GTM",
        "origin": "asked",
    }
    parts = [
        {
            "index": index,
            "status": "definite",
            "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
            "sentence": sentence,
            "coverage": {"kind": "exact", "from": 2025, "to": 2025, "rows": 1},
            "members": {"count": 1, "exact": False, "served": 1},
            "names": [guatemala, *names],
            "alternatives": [],
        }
        for index, (spec_id, sentence, names) in enumerate(
            [
                (_GUATEMALA_GDP, "Guatemala's GDP in 2025.", [_CURRENT_USD, _WDI]),
                (_GUATEMALA_POPULATION, "Guatemala's total population in 2025.", [_WDI]),
            ]
        )
    ]
    latest = identity_v2.made(window={"kind": "latest"})
    answer = {"status": "definite", "release": "b" * 64, "parts": parts}
    return answer, {_GUATEMALA_GDP: latest, _GUATEMALA_POPULATION: latest}


def _searched(searched: Searched, question: str) -> Readings:
    """The readings of `_searched_state`."""
    return Readings.from_state(_searched_state(searched, question))


def _searched_state(searched: Searched, question: str) -> dict[str, Any]:
    """The state a turn holds once the orchestrator stored `searched`, a `/v2` answer
    with the definitions dfo-apis stores for its datasets."""
    answer, definitions = searched
    digest = answer_digest(answer, skill_descriptions={}, definitions=definitions)
    state: dict[str, Any] = {ORCHESTRATOR_BRIEF_KEY: question}
    unasked = [[] for _ in digest["part_digests"]]
    store_search(state, digest, asked=unasked, held_open=unasked)
    return state


def _admitted(
    proposal: Any,
    question: str,
    *,
    by: tuple[BreakdownWord, ...] = (),
    over: tuple[BreakdownWord, ...] = (),
    asks: tuple[str, ...] = (),
    across_years: bool = False,
    first_years: Mapping[str, int] | None = None,
) -> Plan:
    """The plan `proposal` states for `asks`, or the one ask `question` makes, broken down by `by`,
    its decisions settled off the requirements citing them, as `propose_plan` settles them.
    `across_years` marks the first ask across years, and `first_years` gives reads the first
    year their dataset holds."""
    requirements = [
        TypeAdapter(EvidenceRequirement).validate_python(r) for r in proposal.evidence_requirements
    ]
    drafts = [DecisionDraft.model_validate(d) for d in proposal.decisions]
    return Plan.model_validate(
        {
            "question": question,
            "status": "pending_approval",
            "asks": list(asks or (question,)),
            "ask_breakdowns": [{"ask": 0, "by": by, "over": over}] if by else [],
            "asks_across_years": [0] if across_years else [],
            "evidence_requirements": list(proposal.evidence_requirements),
            "decisions": [
                d.model_dump(mode="json", exclude_none=True)
                for d in settle_decisions(drafts, requirements)
            ],
            "answered": list(proposal.answered),
            "declined": list(proposal.declined),
            "first_years": [
                {"requirement_id": read, "year": year} for read, year in (first_years or {}).items()
            ],
        }
    )


@pytest.mark.parametrize(
    ("axis", "open_by_sector"),
    [({}, True), ({"bound": True}, True), ({"summable": False}, False)],
    ids=["left-open", "bound", "not-summable"],
)
def test_a_reading_is_open_by_sector_where_its_members_sum_over_the_purpose(
    axis: dict[str, Any], open_by_sector: bool
) -> None:
    answer, definitions = _gdp_every_place()
    purpose = {"axis": "crsPurpose", "values": [], "distinct": 9, "unstated": 0, "summable": True}
    answer["parts"][0]["open_axes"] = [purpose | axis]

    [reading] = _searched((answer, definitions), "aid by country in 2022").readings.values()

    assert reading.sector is open_by_sector


def test_a_reading_of_every_place_ranks_its_countries() -> None:
    """Search's "GDP across 210 places in 2022", asked with no place, names no party
    and holds its place axis open: the read covers every country, through the
    place-level filter, which the rank reads, so no region or World total ranks."""
    question = "Which countries had the largest GDP in 2022?"
    readings = _searched(_gdp_every_place(), question)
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
    readings = _searched(_gdp_every_place(), question)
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


def test_a_reading_whose_open_place_axis_holds_one_place_reads_no_countries() -> None:
    """A place axis Search left open holding one place, such as the worldwide total
    `Earth`, is that place alone: the read covers no countries and keeps no place level.
    The dev answer is "GDP across 210 places in 2022" with its open place axis cut to
    one member; no recorded dev answer leaves one place open."""
    readings = _searched(_gdp_every_place(places=1), "What was GDP in 2022?")
    [spec] = readings.readings
    draft = Draft(steps=(Step(id="gdp", op="read", spec=spec, ask=(0,)),))

    proposal = lower(draft, readings)

    (read,) = proposal.evidence_requirements
    assert read.get("across", []) == []


def test_a_reading_whose_open_place_axis_is_uncounted_is_refused_by_name() -> None:
    """A place axis Search left open and counts no members on reads every country, and
    the compiler refuses it by name: the source cannot show it holds every country."""
    question = "What was GDP in 2022?"
    readings = _searched(_gdp_every_place(places=None), question)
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


def test_the_brief_names_a_latest_reading_by_its_latest_year() -> None:
    """The model states the years it reads in the brief as years by name."""
    state = _searched_state(_guatemala_latest(), "What is Guatemala's latest GDP per person?")

    brief = render_brief(state, skill_descriptions={}).text

    assert brief.count("latest year, now 2025") == 2
    assert "years 2025" not in brief


@pytest.mark.parametrize(
    ("years", "moves"),
    [
        ({}, True),
        ({"from_": "latest"}, True),
        ({"to": "latest"}, True),
        ({"from_": "2025", "to": "2025"}, False),
        ({"from_": "2025"}, False),
    ],
    ids=["no-years", "from-latest", "to-latest", "the-year-by-name", "from-the-year-by-name"],
)
def test_a_latest_reading_is_read_in_its_latest_year_unless_the_draft_names_one(
    years: dict[str, str], moves: bool
) -> None:
    """Search's Guatemala GDP and population, each the "latest year with data", state
    no headline: the year each mint writes is their window, so GDP per person lowers on it. It
    follows the newest year where the draft names no year."""
    question = "What is Guatemala's latest GDP per person?"
    readings = _searched(_guatemala_latest(), question)
    gdp, population = readings.readings
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec=gdp, **years),
            Step(id="population", op="read", spec=population, **years),
            Step(id="per_person", op="share_of", of="gdp", per="population", how="ratio", ask=0),
        )
    )

    proposal = lower(draft, readings)
    first_years = {"gdp": 1960, "population": 1960} if moves else None
    _admitted(proposal, question, first_years=first_years)

    assert [r.window for r in readings.readings.values()] == [(2025, 2025), (2025, 2025)]
    read = ["dataset", "filter"] if moves else ["dataset"]
    assert [r["kind"] for r in proposal.evidence_requirements] == [*read, *read, "quotient_of"]
    datasets = [r for r in proposal.evidence_requirements if r["kind"] == "dataset"]
    assert [r["period"] for r in datasets] == [{"start": 2025, "end": 2025}] * 2
    assert [bool(r.get("period_end_open")) for r in datasets] == [moves] * 2


_UNREAD = None


@pytest.mark.parametrize(
    ("turns", "latest"),
    [
        ([(), ()], True),
        ([(2025,), ()], False),
        ([(2020,), ()], True),
        ([(), (2025,)], False),
        ([_UNREAD], False),
    ],
    ids=["no-year", "an-earlier-turn", "another-year", "this-turn", "words-unread"],
)
async def test_a_follow_up_keeps_the_latest_year_unless_the_user_named_it(
    turns: list[tuple[int, ...] | None], latest: bool
) -> None:
    """A draft that writes the latest year as 2025, on its read and its ranking, reads the
    dataset that follows the latest year, unless the words of a turn of the conversation name
    2025. The figure shown is of 2025 either way."""
    state = _searched_state(_guatemala_latest(), "Top three by GDP in 2025")
    years = {"from_": "2025", "to": "2025"}
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec=_GUATEMALA_GDP, **years),
            Step(id="top", op="top_n", of="gdp", by="country", n=3, ask=0, **years),
        )
    )

    for number, named in enumerate(turns):

        async def read(
            texts: Sequence[str], named: tuple[int, ...] | None = named
        ) -> list[TextReading]:
            if named is None:
                raise StatedScopeNotServedError
            return [TextReading(named_years=named) for _ in texts]

        token = current_user_message.set(f"turn {number}")
        try:
            await read_stated_scope(state, read)
            entry_run = cast(Any, SimpleNamespace(state=state, prior_plan=None))
            moved = await minimal_agent._Run._years_moving(entry_run, draft)
        finally:
            current_user_message.reset(token)

    lowered = lower(moved, Readings.from_state(state)).evidence_requirements
    assert lowered[0]["period"] == {"start": 2025, "end": 2025}
    assert bool(lowered[0].get("period_latest")) is latest


_TO_LATEST = {"to": "latest"}
_THREE_YEARS = {"from_": "2023", "to": "2025"}


@pytest.mark.parametrize(
    ("years", "named", "before", "step", "expected"),
    [
        (_THREE_YEARS, (), {"last": 3}, {"op": "aggregate"}, {"last": 3}),
        (_THREE_YEARS, (), {"last": 5}, {"op": "aggregate"}, _TO_LATEST),
        (_THREE_YEARS, (), None, {"op": "aggregate"}, _TO_LATEST),
        (_THREE_YEARS, (2023,), {"last": 3}, {"op": "aggregate"}, _TO_LATEST),
        (_THREE_YEARS, (2023, 2025), {"last": 3}, {"op": "aggregate"}, None),
        ({"from_": "2020", "to": "2022"}, (), None, {"op": "aggregate"}, None),
        (
            _THREE_YEARS,
            (),
            {"from_": "2 years before latest", "to": "latest"},
            {"op": "change_over", **_THREE_YEARS},
            {"last": 3},
        ),
        (_THREE_YEARS, (), None, {"op": "filter", "keep": ("year>=2024",)}, None),
        (
            _THREE_YEARS,
            (),
            None,
            {"op": "compare", "with_": "other", "how": "difference"},
            None,
        ),
        (
            _THREE_YEARS,
            (),
            None,
            {"op": "compare", "with_": "no_such_step", "how": "difference"},
            None,
        ),
    ],
    ids=[
        "counted-before",
        "another-count-before",
        "since-an-event",
        "first-year-named",
        "named",
        "earlier-years",
        "change",
        "year-filter",
        "beside-fixed-years",
        "unknown-step",
    ],
)
def test_years_that_end_at_the_newest_follow_it_unless_the_user_named_them(
    years: dict[str, str],
    named: tuple[int, ...],
    before: dict[str, Any] | None,
    step: dict[str, Any],
    expected: dict[str, Any] | None,
) -> None:
    """Over data that runs on, 2015 to 2025 today, beside a reading fixed at 2023 to 2025. A
    first year stays unless the draft of `before`, which this one changes, counted it.
    `expected` is what the read states of its years besides a first year kept, `None` where
    the draft stays as it is."""
    spec, fixed = "spec_" + "1" * 32, "spec_" + "2" * 32
    readings = Readings(
        question="q",
        asks=(Ask(text="q"),),
        readings={
            spec: Reading(spec_id=spec, text="aid", window=(2015, 2025), open_end=True),
            fixed: Reading(spec_id=fixed, text="GDP", window=(2023, 2025)),
        },
    )
    draft = Draft(
        steps=(
            Step(id="aid", op="read", spec=spec, **years),
            Step(id="other", op="read", spec=fixed, ask=0),
            Step(id="answer", of="aid", ask=0, **step),
        )
    )

    read = Step(id="aid", op="read", spec=spec)
    prior = None if before is None else Draft(steps=(read.model_copy(update=before),))

    moved = with_unnamed_years_moving(draft, readings, named, prior)

    if expected is None:
        assert moved == draft
        return
    kept = {} if "last" in expected else {"from_": years["from_"]}
    assert moved.steps[0] == Step(id="aid", op="read", spec=spec, **kept, **expected)
    assert moved.steps[1] == draft.steps[1]
    dataset = lower(moved, readings).evidence_requirements[0]
    assert (dataset["period"]["end"], dataset["period_end_open"]) == (2025, True)


def test_a_share_of_one_latest_read_counts_no_years() -> None:
    """Both sides are of one dataset, so of one year, whichever is its newest."""
    readings = _searched(_guatemala_latest(), "What share of Guatemala's GDP is its GDP?")
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec=_GUATEMALA_GDP),
            Step(id="total", op="aggregate", of="gdp"),
            Step(id="share", op="share_of", of="gdp", per="total", how="share", ask=0),
        )
    )

    read, *steps = lower(draft, readings).evidence_requirements

    assert (read["period_latest"], "period_end_open" in read) == (True, False)
    assert [step["kind"] for step in steps] == ["aggregate", "share_of"]


@pytest.mark.parametrize("named_on", ["a-paired-read", "a-step-over-it", "held-back-years"])
def test_a_latest_reading_stays_in_the_year_the_question_fixes(named_on: str) -> None:
    """GDP in the latest year, 2025, keeps that year by name beside population asked for in
    2025, under a step that names 2025, and where it was asked for with held-back years, which
    data that moves leaves out."""
    answer, definitions = _guatemala_latest()
    if named_on == "a-paired-read":
        year = {"kind": "range", "from": 2025, "to": 2025}
        definitions[_GUATEMALA_POPULATION] = identity_v2.made(window=year)
    elif named_on == "held-back-years":
        partial = {"kind": "latest", "include": ["partial"]}
        definitions = dict.fromkeys(definitions, identity_v2.made(window=partial))
    readings = _searched((answer, definitions), "What was Guatemala's GDP per person in 2025?")
    keep = ("year>=2025",) if named_on == "a-step-over-it" else (">0",)
    draft = Draft(
        steps=(
            Step(id="gdp", op="read", spec=_GUATEMALA_GDP),
            Step(id="population", op="read", spec=_GUATEMALA_POPULATION),
            Step(id="per_person", op="share_of", of="gdp", per="population", how="ratio"),
            Step(id="kept", op="filter", of="per_person", keep=keep, ask=0),
        )
    )

    lowered = lower(draft, readings).evidence_requirements

    datasets = [r for r in lowered if r["kind"] == "dataset"]
    assert [r["period"] for r in datasets] == [{"start": 2025, "end": 2025}] * 2
    assert "period_end_open" not in datasets[0] | datasets[1]
    assert "rolling" not in json.dumps(lowered)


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


def _structured(value: Any) -> list[str]:
    """Every string `value` holds as a value or a map key."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [*value, *(s for member in value.values() for s in _structured(member))]
    if isinstance(value, list):
        return [s for member in value for s in _structured(member)]
    return []


@pytest.mark.parametrize("legacy", LEGACY_PLANS, ids=[plan["id"] for plan in LEGACY_PLANS])
async def test_every_legacy_plan_on_a_card_converts_through_its_recorded_imports(
    legacy: dict[str, Any],
) -> None:
    """A plan the old planner left on a card converts as its conversation loads
    (`harness.turn.conversation.store.convert.converted`), dfo-apis answering each import
    as its recorded answer does: every pin stating a version 1 identity names the `/v2`
    dataset the import names, its identity the imported definition, and an id the plan
    names only in free text stays as written."""
    plan = legacy["plan"]
    identities = version_1_identities([plan])
    recorded = recorded_imports()
    expected = {old: recorded["imports"][old]["dataset"] for old in identities}
    assert all(recorded["imports"][old]["status"] == 201 for old in identities)
    values = StoredValues(
        turn_state={"turn_index": 1, "turn_recorded": True},
        components={"card": {"type": "plan", "plan": plan}},
    )

    async with serving_apis(SearchStub()):
        conversion = await converted(values)

    assert conversion.outcome is ConversionOutcome.CONVERTED
    assert conversion.aliases == expected
    assert conversion.refused == {}
    moved = conversion.values.components["card"]["plan"]
    Plan.model_validate(moved)
    assert version_1_identities([moved]) == {}
    sources = moved["workflow"]["sources"]
    assert sources
    for source in sources:
        assert source["spec_id"] in expected.values()
        assert source["identity"] == recorded["datasets"][source["spec_id"]]
    structured = _structured(moved)
    assert not set(expected) & set(structured)
    named = {
        spec_id
        for text in _structured(plan)
        for spec_id in re.findall(r"spec_[0-9a-f]{32}", text)
        if text != spec_id
    }
    for spec_id in named - set(expected):
        assert any(spec_id in text and text != spec_id for text in structured), spec_id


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
    time, each reading with the definition on record for its dataset
    (`definitions_on_record`): the newest settling reading of a spec_id found by a scan
    from the newest,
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

    definitions = definitions_on_record(state)
    readings = {
        r.spec_id: draft_module._reading(
            r,
            _earlier_block_alone(conversation, r.spec_id)
            if r.spec_id in earlier
            else blocks.get(r.spec_id),
            definitions(r.spec_id),
            held_currency_offers(state),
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
