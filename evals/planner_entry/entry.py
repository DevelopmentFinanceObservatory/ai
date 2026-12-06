"""What a planner entry reads, from a task and its recording, and the record of a run.

A task (`tasks/<id>.json`) states a user's question, the searches the orchestrator ran
for it, and the brief and asks its `plan` tool handed over. Its recording
(`recordings/<id>.json`) holds what data-mcp answered: each search's envelope, and the
answers to each skill a planner may load, which `recordings/answers/` stores once
however many tasks read them, and under `translation` every call the translation of
each of the task's payloads makes. An entry replays them through production code:

- the orchestrator's own `search` tool (`harness.orchestrator_tools`) reads each
  recorded envelope through `resolver_digest` and stores the readings, spec blocks and
  warnings as a served turn does (`harness.graph.state.store_search`), and its `plan`
  tool checks the asks and records the hand-off (`orchestrator_state`);
- the planner's tool calls read the recording through `RecordedSurface`, and
  production's translation (`translator.tool.build_translate`) reads it through
  `TranslationCalls`, its calls to data-mcp and the graph's resolve door answered from
  the recording;
- the planner's model calls go through a google-genai client the eval wraps
  (`Probe.client`), where it notes each request and answer and applies an arm's
  edits (`RequestEdit`).

An arm runs its planner through an `Entry`, which takes the task, its recording and an
`EntrySurface` and returns an `EntryRun`: the planner's output, whether translation
compiled it, the workflow, and its cost. The served planner's entry is
`minimal_entry.minimal_entry`, which every arm runs unless it names another, and
`entry_record` writes any arm's run.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import logging
import sys
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from contextlib import aclosing
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, Self, cast

from compiler.surface import (
    ToolCallResult,
    ToolSchema,
    ToolSurface,
    ToolSurfaceUnavailableError,
)
from data_mcp import resolution
from data_mcp.errors import UpstreamError
from data_mcp.graph_wire import NodesResponse
from data_mcp.node_lookup import NodeOutcome
from data_mcp.search_tool import SearchContext
from data_mcp.skills_client import name_get_skill_in_call_lines
from google.genai import Client, types
from google.genai.client import AsyncClient
from harness.conversation import current_user_message
from harness.gemini_agent import RecordingState
from harness.gemini_wire import model_retry_options
from harness.graph.state import ORCHESTRATOR_SPECS_KEY
from harness.orchestrator_tools import (
    AskedOutput,
    Resolver,
    build_orchestrator_tools,
)
from harness.prefix_cache import PrefixCache
from harness.scripted import instruction_text
from harness.settings import Settings
from harness.studio_state import ConversationState
from harness.tool_contracts import resolver_digest
from harness.turn_budget import TurnBudget, current_turn_budget
from house_policy import Pick, plan_sources, workflow_spec_ids
from orchestrator.call import HANDED_OFF, OrchestratorCall
from planner.call import PlannerCall
from planner.plan import (
    Plan,
    SessionState,
    current_recorded_identity,
    load_plan,
    unstated_period_reductions,
)
from planner.source_reads import read_full_history
from planner.stated_scope import StatedScopeReader
from planner.tool_results import ProblemCode
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from score_result import TRANSLATE_STAGE, ResultMatch, Verdict
from submission.service import first_year_reads
from translator.discovery import DefinitionNotResolvedError, graph_describe, graph_resolve
from translator.tool import build_translate

EVAL_DIR = Path(__file__).resolve().parent
TASKS_DIR = EVAL_DIR / "tasks"
AMENDMENTS_DIR = EVAL_DIR / "amendments"
RECORDINGS_DIR = EVAL_DIR / "recordings"
RECORDING_SCHEMA = 2


def eval_module(name: str) -> ModuleType:
    """The eval's module `name`, as registered, else loaded from this directory and
    registered under `name`. A module that imports another only when it runs, such as
    an arm's entry, reads it here, so a loader that registers each eval module by its
    path need not have registered that one."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Every requirement kind a plan states, in the order reports list them.
KINDS = (
    "dataset",
    "aggregate",
    "growth",
    "comparison",
    "sum_of",
    "rank",
    "share_of",
    "quotient_of",
    "join",
    "filter",
)

# The refusal `propose_plan` answers a plan reducing across years for an ask not marked
# `across_years`.
PERIOD_REFUSAL = ProblemCode.PERIOD_REDUCTION_UNSTATED.value

# The principal an entry's turn runs as.
_PRINCIPAL = "eval"


# --- Tasks ---------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Search(_Strict):
    """One `search` call the orchestrator made, with the arguments it sent."""

    parts: list[dict[str, Any]] = []
    text: str | None = None

    @model_validator(mode="after")
    def _says_what_it_searched(self) -> Self:
        if not self.parts and not self.text:
            raise ValueError("a search sends `parts`, `text`, or both")
        return self


class Neighbour(_Strict):
    """The kind a task is most easily mistaken for, and what tells them apart."""

    kind: str
    distinction: str


class PeriodReduction(StrEnum):
    """What a plan does with the years of its data (`plan_period_reduction`).

    `NONE`: no step turns several years into one figure, so the plan keeps the years
    or reads one. `ACROSS_YEARS`: a step does, and every ask its results answer is
    marked `across_years`. `UNSTATED`: a step does and `propose_plan` refuses it, as
    it does where a result answers an unmarked ask or no ask.
    """

    NONE = "none"
    ACROSS_YEARS = "across_years"
    UNSTATED = "unstated"


class Alternative(_Strict):
    """Another plan a model could correctly write for a task. `period_reduction` is set
    when the plan does something else with its years than the task's reference.
    `asks` states the asks this plan answers where the task's own asks read only the
    reference's reading, as "in each year" refuses a sum over the years. They hold
    only when this payload is admitted (`validate.accepted_run`); the brief and every
    live run keep the task's asks."""

    description: str
    payload: dict[str, Any]
    first_proposal_refusal: str | None = None
    period_reduction: PeriodReduction | None = None
    asks: list[str | AskedOutput] | None = None


class Amendment(_Strict):
    """What makes a task an amendment of a plan card: the user's `text` typed on the
    card of `prior_plan`, the plan the planner drafted for task `base` (a `Plan` dump,
    as a run's record keeps it), and `answer`, the user's own words in reply to a
    question the planner asks about it, when the task scripts one.

    An amendment is one of two kinds. A task asking a new question states in
    `new_question_in` the value, or the list of values, a hand-back (a `plan` call
    with `new_question` and no steps) may carry: `amendment` or `answer`, whose text the turn hands back (`handed_back`), or
    `none`, which hands back nothing and asks the user for their question; a run passes
    on a hand-back. A task changing the plan states instead `reference_payload`, the
    whole re-draft with the change applied, as admission takes a first draft of
    the base task; a run passes when its executed plan matches the re-draft's stored
    result, and a hand-back fails. `removes_asks` numbers the base task's asks the
    change removes; the re-draft numbers the asks left in order (`plan_change_task`)."""

    base: str
    prior_plan: dict[str, Any]
    text: str
    answer: str | None = None
    new_question_in: str | list[str] | None = None
    reference_payload: dict[str, Any] | None = None
    removes_asks: list[int] = []

    @property
    def asks_new(self) -> bool:
        """Whether the task asks a new question, which a run hands back."""
        return self.new_question_in is not None

    @property
    def accepted(self) -> frozenset[str]:
        """The values of `new_question_in` a run may name, empty on a task that
        amends the plan."""
        stated = self.new_question_in
        return frozenset([stated] if isinstance(stated, str) else stated or ())

    def handed_back(self, source: str) -> str | None:
        """The words a turn hands back when the planner names `source`: the text of
        the message it names, `None` for `none`."""
        return {"amendment": self.text, "answer": self.answer}.get(source)

    @model_validator(mode="after")
    def _each_named_message_exists(self) -> Self:
        Plan.model_validate(self.prior_plan)
        if (self.new_question_in is None) == (self.reference_payload is None):
            raise ValueError("an amendment states `new_question_in` or `reference_payload`, one")
        if self.removes_asks and self.reference_payload is None:
            raise ValueError("`removes_asks` belongs to a plan change")
        if isinstance(self.new_question_in, list) and (
            not self.new_question_in or len(self.accepted) < len(self.new_question_in)
        ):
            raise ValueError("a `new_question_in` list names each value once, and one at least")
        if unknown := self.accepted - {"amendment", "answer", "none"}:
            raise ValueError(f"`new_question_in` names {sorted(unknown)}, not a message")
        if "answer" in self.accepted and self.answer is None:
            raise ValueError("`new_question_in` names `answer` and the task scripts none")
        return self


class Task(_Strict):
    """One question, as the orchestrator hands it to the planner.

    `kind` is the requirement kind the task is filed under, one a correct plan for it
    uses. `origin` says where the question came from: the planner's first hand-built
    task set (`pilot`), a traced conversation on the dev deployment, or written for
    this set. A plan passes kind selection under `selects_kinds`. `unit_asked` says
    whether the question or the brief names a unit; a dataset requirement stating one
    when neither does is an unasked unit. A task with `first_proposal_refusal` ends
    correctly in that refusal followed by an ask of the user. An ask is its text
    alone, or the `plan` tool's object naming the parties it lists one by one (`by`)
    or totals across (`over`), and whether the user asked for it as one figure over
    several years taken together (`across_years`). A task whose search holds a party
    open names it in one. `period_reduction` is what the reference plan does with the
    years of its data, `none` or `across_years`, and what a run's accepted plan is
    held to. A task with `user_message_searched` sends its `question` as the user's
    message on each search, as a served turn does, so Search applies the provider scope
    the words state. A task with an `amendment` opens the planner on the user's amendment of
    a plan card instead of a first draft (`load_amendment_tasks`). `picks` are the
    options the task's words choose that Search's stated-scope reader leaves
    unstated (`house_policy.Pick`), which license a plan reading them.
    """

    id: str
    kind: str
    origin: str
    question: str
    searches: list[Search] = Field(min_length=1)
    brief: str
    asks: list[str | AskedOutput]
    required_kinds: list[str]
    required_one_of: list[str] = []
    acceptable_kinds: list[str]
    neighbour: Neighbour | None = None
    unit_asked: bool = False
    user_message_searched: bool = False
    first_proposal_refusal: str | None = None
    period_reduction: PeriodReduction
    reference_payload: dict[str, Any]
    alternative_payloads: list[Alternative] = []
    amendment: Amendment | None = None
    recorded_as: str | None = None
    picks: list[Pick] = []

    @property
    def recording_id(self) -> str:
        """The task whose recording a run replays: the base task of an amendment
        task, which shares its searches and skills, or the one `recorded_as` names,
        else this one."""
        if self.amendment is not None:
            return self.amendment.base
        return self.recorded_as or self.id

    @property
    def across_years_numbers(self) -> tuple[int, ...]:
        """The numbers of the asks marked `across_years`, as `Plan.asks_across_years`
        holds them."""
        return tuple(
            number
            for number, ask in enumerate(self.asks)
            if isinstance(ask, AskedOutput) and ask.across_years
        )

    @property
    def asks_across_years(self) -> bool:
        """Whether any ask is marked `across_years`."""
        return bool(self.across_years_numbers)

    def selects_kinds(self, kinds: Collection[str]) -> bool:
        """Whether a plan using `kinds` selects this task's kinds: every `required_kinds`
        kind, at least one `required_one_of` kind when the task lists any, and nothing
        outside `acceptable_kinds`."""
        used = set(kinds)
        return (
            bool(used)
            and set(self.required_kinds) <= used <= set(self.acceptable_kinds)
            and (not self.required_one_of or bool(used & set(self.required_one_of)))
        )


def load_tasks(directory: Path = TASKS_DIR) -> list[Task]:
    """Every task in `directory`, by kind in `KINDS` order and then by id."""
    tasks = [
        Task.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ]
    order = {kind: index for index, kind in enumerate(KINDS)}
    return sorted(tasks, key=lambda task: (order.get(task.kind, len(KINDS)), task.id))


def load_amendment_tasks(
    directory: Path = AMENDMENTS_DIR, tasks: Sequence[Task] | None = None
) -> list[Task]:
    """Every amendment task in `directory`, by id. A file holds `id` and the
    `amendment`; the rest of the task is its base task's (`Amendment.base`), whose
    searches, brief and asks the turn ran before the user amended the card."""
    by_id = {task.id: task for task in (tasks if tasks is not None else load_tasks())}
    loaded = []
    for path in sorted(directory.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        amendment = Amendment.model_validate(raw["amendment"])
        base = by_id[amendment.base]
        loaded.append(
            base.model_copy(update={"id": raw["id"], "kind": "amendment", "amendment": amendment})
        )
    return loaded


def plan_change_task(task: Task) -> Task:
    """The first-turn task a plan-change amendment's re-draft is proposed in: the base
    task's searches and brief under the amendment's id, without the asks the change
    removes, its reference payload the re-draft and no alternatives, replaying the
    base task's recording (`recorded_as`)."""
    amendment = task.amendment
    assert amendment is not None and amendment.reference_payload is not None
    return task.model_copy(
        update={
            "amendment": None,
            "asks": [a for n, a in enumerate(task.asks) if n not in amendment.removes_asks],
            "reference_payload": amendment.reference_payload,
            "alternative_payloads": [],
            "recorded_as": amendment.base,
        }
    )


def plan_changes_on(task: Task) -> list[Task]:
    """The re-draft tasks (`plan_change_task`) of each plan-change amendment of `task`,
    whose recording holds the calls their proposals and translations make."""
    return [
        plan_change_task(amendment)
        for amendment in load_amendment_tasks()
        if amendment.amendment is not None
        and amendment.amendment.base == task.id
        and not amendment.amendment.asks_new
    ]


def load_every_task() -> list[Task]:
    """Every first-turn task (`load_tasks`), then every amendment task."""
    first_turns = load_tasks()
    return [*first_turns, *load_amendment_tasks(tasks=first_turns)]


# --- Recordings ----------------------------------------------------------------------


def recording_path(task_id: str, directory: Path = RECORDINGS_DIR) -> Path:
    return directory / f"{task_id}.json"


def _answers_dir(directory: Path) -> Path:
    return directory / "answers"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _write_json(path: Path, value: Any) -> None:
    # The layout the repository's pretty-format-json hook writes, so a commit keeps it.
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def answer_id(call: str, answer: Mapping[str, Any]) -> str:
    """The content address of one recorded tool answer, so the same call answered the
    same way is stored once whichever tasks recorded it."""
    return hashlib.sha256(_canonical({"call": call, "answer": answer}).encode()).hexdigest()[:16]


def _read_answers(task_id: str, names: Sequence[str], directory: Path) -> dict[str, Any]:
    """The stored answers `names` address, by the call each answers."""
    answers: dict[str, Any] = {}
    for name in names:
        path = _answers_dir(directory) / f"{name}.json"
        if not path.exists():
            raise RecordingMismatchError(f"{task_id}: answer {name} is not in answers/")
        stored = json.loads(path.read_text(encoding="utf-8"))
        if answer_id(stored["call"], stored["answer"]) != name:
            raise RecordingMismatchError(f"{task_id}: answer {name} does not match its content")
        answers[stored["call"]] = stored["answer"]
    return answers


def _store_answers(answers: Mapping[str, Any], directory: Path) -> list[str]:
    """Write each of `answers`, by the call it answers, to the shared store under its
    `answer_id`; the names, sorted."""
    store = _answers_dir(directory)
    store.mkdir(parents=True, exist_ok=True)
    names = []
    for call, answer in answers.items():
        name = answer_id(call, answer)
        names.append(name)
        _write_json(store / f"{name}.json", {"call": call, "answer": answer})
    return sorted(names)


def _named_answers(body: Mapping[str, Any]) -> list[str]:
    """Every stored answer a recording file names: its tool answers, then its
    translation's."""
    return [*body["answers"], *(body.get("translation") or {}).get("answers", [])]


def load_recording(task_id: str, directory: Path = RECORDINGS_DIR) -> dict[str, Any]:
    """The recording of `task_id`, its tool answers read back in under `tools`, and its
    translation's under `translation["calls"]`. A translation recorded before the node
    door was recorded holds no `nodes`, so a replay asking for one misses it.

    Refuses a recording written under another schema, one naming an answer the store
    lacks, and an answer whose content no longer matches its address.
    """
    recording = json.loads(recording_path(task_id, directory).read_text(encoding="utf-8"))
    if recording.get("schema") != RECORDING_SCHEMA:
        raise RecordingMismatchError(f"{task_id}: recording schema {recording.get('schema')}")
    tools = _read_answers(task_id, recording.pop("answers"), directory)
    if (translation := recording.get("translation")) is not None:
        recording["translation"] = {
            "calls": _read_answers(task_id, translation["answers"], directory),
            "resolved": translation["resolved"],
            "nodes": translation.get("nodes") or {},
        }
    return {**recording, "tools": tools}


def save_recording(
    task_id: str, recording: Mapping[str, Any], directory: Path = RECORDINGS_DIR
) -> None:
    """Write `recording`: each tool answer, and each answer its translation read, to the
    shared store under its `answer_id`, and the task's file naming the answers it
    holds. A rerun that records the same answers writes the same files."""
    body = {key: value for key, value in recording.items() if key != "tools"}
    if (translation := recording.get("translation")) is not None:
        # A translation that read no node keeps the form it had before nodes were
        # recorded.
        nodes = translation.get("nodes") or {}
        body["translation"] = {
            "answers": _store_answers(translation["calls"], directory),
            "resolved": translation["resolved"],
            **({"nodes": nodes} if nodes else {}),
        }
    names = _store_answers(recording["tools"], directory)
    _write_json(recording_path(task_id, directory), {**body, "answers": names})


def stray_recordings(task_ids: Collection[str], directory: Path = RECORDINGS_DIR) -> list[Path]:
    """Recording files of no task in `task_ids`, then stored answers none of those tasks'
    recordings name, which a removed task or a re-record leaves behind."""
    recordings = sorted(directory.glob("*.json"))
    named = {
        name
        for path in recordings
        if path.stem in task_ids
        for name in _named_answers(json.loads(path.read_text(encoding="utf-8")))
    }
    return [path for path in recordings if path.stem not in task_ids] + sorted(
        path for path in _answers_dir(directory).glob("*.json") if path.stem not in named
    )


# --- Translation replay --------------------------------------------------------------

type LiveCall = Callable[[str, Mapping[str, object]], Awaitable[dict[str, Any]]]


async def _live_answer(
    live: LiveCall,
    op: str,
    arguments: Mapping[str, object],
    *,
    key: str,
    failures: list[str],
) -> dict[str, Any]:
    """`live`'s answer to one call filed under `key`. A call that raised (the raise
    propagates) and an answer `_keepable` rejects are listed in `failures`."""
    try:
        answer = await live(op, arguments)
    except BaseException as exc:
        failures.append(f"{key}: {type(exc).__name__}: {exc}")
        raise
    if not _keepable(answer):
        failures.append(f"{key}: refused for now: {answer['structured_content']}")
    return answer


def _keepable(answer: Mapping[str, Any]) -> bool:
    """Whether a recording keeps `answer`: anything but a refusal to retry later."""
    return not (
        answer["is_error"]
        and (answer["structured_content"] or {}).get("retry_mode") == "retry_after_delay"
    )


class TranslationCalls:
    """The `ToolSurface`, resolve door and node door production's translation reads,
    answered from `held`, a recording's `translation`: tool answers under `calls`, by
    `surface_key`, each name the resolve door was asked under `resolved`, the graph
    entity it resolved to or `None`, and each dcid the node door was asked under
    `nodes`, the envelope it answered.

    A call `held` lacks is answered as an unreachable server is and listed in `misses`,
    so a payload whose translation now asks anything its recording does not hold
    fails. With `live` (`record.py`), it is made instead: a tool call through `live`, a
    name through the graph's own door (`translator.discovery.graph_resolve`), a dcid
    through its node door (`translator.discovery.graph_describe`), and kept.
    A live call that raised, or answered a refusal to retry later
    (`retry_mode: retry_after_delay`), is kept out and listed in `failures`. `kept` is
    what a recording of the calls made so far holds. The tools listed are `schemas`,
    the real servers' own.
    """

    def __init__(
        self,
        held: Mapping[str, Any],
        *,
        schemas: Sequence[ToolSchema],
        live: LiveCall | None = None,
    ) -> None:
        self._calls: dict[str, Any] = dict(held.get("calls") or {})
        self._resolved: dict[str, Any] = dict(held.get("resolved") or {})
        self._nodes: dict[str, Any] = dict(held.get("nodes") or {})
        self._dcids: set[str] = set()
        self._schemas = list(schemas)
        self._live = live
        self._used: set[str] = set()
        self._names: set[str] = set()
        self.misses: list[str] = []
        self.failures: list[str] = []

    async def list_tools(self) -> list[ToolSchema]:
        return self._schemas

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        key = surface_key(op, arguments)
        if key in self._calls:
            self._used.add(key)
            return ToolCallResult.model_validate(self._calls[key])
        if self._live is None:
            self.misses.append(key)
            raise ToolSurfaceUnavailableError(
                f"the recording holds no answer for {key}", retryable=False
            )
        answer = await _live_answer(self._live, op, arguments, key=key, failures=self.failures)
        if _keepable(answer):
            self._calls[key] = answer
            self._used.add(key)
        return ToolCallResult.model_validate(answer)

    async def resolve_entities(
        self, scope: Mapping[str, Sequence[str]]
    ) -> dict[str, dict[str, resolution.ResolutionOutcome]]:
        """The graph's resolve door over the recorded names. The translation reads only
        whether a name resolved to one entity, and to which."""
        names = list(dict.fromkeys(name.strip() for names in scope.values() for name in names))
        missing = [name for name in names if name not in self._resolved]
        if missing and self._live is None:
            self.misses += [f"resolve {name}" for name in missing]
            raise UpstreamError(status=None, code=None, detail="the recording holds no resolve")
        if missing:
            try:
                found = (await graph_resolve({"names": missing}))["names"]
            except BaseException as exc:
                self.failures.append(f"resolve {missing}: {type(exc).__name__}: {exc}")
                raise
            self._resolved |= {
                name: dataclasses.asdict(outcome)
                if isinstance(outcome, resolution.ResolvedEntity)
                else None
                for name, outcome in found.items()
            }
        self._names |= set(names)
        return {
            role: {name: _outcome(self._resolved[name.strip()]) for name in role_names}
            for role, role_names in scope.items()
        }

    async def describe_nodes(self, dcids: Sequence[str]) -> dict[str, NodeOutcome]:
        """The graph's node door over the recorded envelopes, as
        `data_mcp.node_lookup.describe_nodes` answers them."""
        asked = list(dict.fromkeys(dcids))
        missing = [dcid for dcid in asked if dcid not in self._nodes]
        if missing and self._live is None:
            self.misses += [f"node {dcid}" for dcid in missing]
            raise UpstreamError(status=None, code=None, detail="the recording holds no node")
        if missing:
            try:
                found = await graph_describe(missing)
            except BaseException as exc:
                self.failures.append(f"node {missing}: {type(exc).__name__}: {exc}")
                raise
            self._nodes |= {
                dcid: found[dcid].model_dump(mode="json", by_alias=True) for dcid in missing
            }
        self._dcids |= set(asked)
        entries = NodesResponse.model_validate({"nodes": [self._nodes[dcid] for dcid in asked]})
        return dict(zip(asked, entries.nodes, strict=True))

    def kept(self) -> dict[str, Any]:
        """The calls, names and dcids asked so far, as a recording's `translation` holds
        them."""
        return {
            "calls": {key: self._calls[key] for key in sorted(self._used)},
            "resolved": {name: self._resolved[name] for name in sorted(self._names)},
            "nodes": {dcid: self._nodes[dcid] for dcid in sorted(self._dcids)},
        }

    def unasked(self) -> list[str]:
        """What `held` records that no call asked for so far."""
        return (
            sorted(set(self._calls) - self._used)
            + [f"resolve {name}" for name in sorted(set(self._resolved) - self._names)]
            + [f"node {dcid}" for dcid in sorted(set(self._nodes) - self._dcids)]
        )


def _outcome(recorded: Mapping[str, Any] | None) -> resolution.ResolutionOutcome:
    return (
        resolution.NotFound(near_matches=[])
        if recorded is None
        else resolution.ResolvedEntity(**recorded)
    )


async def no_anchor_read(workflow: Any, plan: Plan, *, surface: Any, held: Any) -> None:
    """The newest-year read a replayed translation makes: none. That read reads the
    data, which no recording holds, so it is skipped, as production skips it when the
    entry has no time left for it."""
    del workflow, plan, surface, held


class RecordingMismatchError(RuntimeError):
    """A replay asked for something its recording does not hold: re-record the task."""


class TaskStateError(RuntimeError):
    """The orchestrator's own tools refused a task's search or hand-off."""


def search_context_meta(context: SearchContext | None) -> dict[str, Any] | None:
    """The `_meta` a search carries for `context`, as `harness.mcp_client.McpResolver`
    sends it, or `None` when `context` states nothing Search reads
    (`data_mcp.search_tool.to_wire_request`): no user message and no carried
    entries send the same request as no context."""
    if context is None or (context.user_message is None and not context.carried_entries):
        return None
    return context.model_dump(mode="json", exclude_none=True)


class RecordedResolver:
    """The orchestrator's `Resolver`, answering each search from a recording, in order.

    A call whose arguments differ from the recorded call's is refused
    (`RecordingMismatchError`), so a task edited after recording cannot replay stale
    answers. The question is compared only for a raw-text search, as a parsed
    search is read from its parts and context alone.
    """

    def __init__(self, calls: Sequence[Mapping[str, Any]]) -> None:
        self._calls = list(calls)

    async def __call__(
        self,
        *,
        question: str | None,
        parts: list[dict[str, Any]],
        raw_text: bool = False,
        context: SearchContext | None = None,
    ) -> dict[str, Any]:
        if not self._calls:
            raise RecordingMismatchError(f"no recorded search left for {question or parts!r}")
        call = self._calls.pop(0)
        asked = {
            "parts": parts,
            "raw_text": raw_text,
            "context": search_context_meta(context),
        }
        if raw_text:
            asked["question"] = question
        recorded = {key: call.get(key) for key in asked}
        if asked != recorded:
            raise RecordingMismatchError(f"search {asked} was recorded as {recorded}")
        return resolver_digest(call["envelope"])

    def left(self) -> int:
        return len(self._calls)


def surface_key(tool: str, arguments: Mapping[str, object]) -> str:
    """The key a recording files one tool call's answer under."""
    return f"{tool} {json.dumps(arguments, sort_keys=True, separators=(',', ':'))}"


class RecordedSurface:
    """The planner's `ToolSurface`, answering calls from a recording.

    The planner reaches data-mcp for `get_skill` and for a pinned dataset's first year.
    A recording files a skill's first page under the key `get_skill` and each file's
    pages under the key `get_skill_file`, with the call's arguments after it
    (`surface_key`). A `get_skill` call is looked up under whichever of the two its
    `path` selects, a first page's under its key with no `offset`, and the call lines
    a recorded page prints, which name `get_skill_file`, are rewritten to name
    `get_skill`. A call the recording lacks is answered as an unreachable server is
    (`ToolSurfaceUnavailableError`), which the planner's tool turns into a sentence
    saying the call did not complete, and is listed in `misses`.

    With `live` (`record.py`), a call the recording lacks is made through `live` instead,
    as the op it names with the arguments its key holds, such as the `resolve_definition`
    call `propose_plan` makes to admit a `whole_of`, and kept in `added` under its key. A
    live call that raised, or answered a refusal to retry later, is kept out and listed in
    `failures`.
    """

    def __init__(
        self, results: Mapping[str, Mapping[str, Any]], *, live: LiveCall | None = None
    ) -> None:
        self._results = dict(results)
        self._live = live
        self.misses: list[str] = []
        self.added: dict[str, dict[str, Any]] = {}
        self.failures: list[str] = []

    async def list_tools(self) -> list[ToolSchema]:
        return []

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: Any = None,
    ) -> ToolCallResult:
        del on_progress
        name, arguments = op, dict(arguments)
        if name == "get_skill" and "path" in arguments:
            name = "get_skill_file"
            arguments.setdefault("offset", 0)
        elif name == "get_skill" and arguments.get("offset") == 0:
            # A skill's first page, which the recording files without the offset.
            del arguments["offset"]
        key = surface_key(name, arguments)
        if key not in self._results and self._live is not None:
            # Made as data-mcp serves it, `get_skill` for a file's page too, and
            # filed under the key `get_skill_file` (`record._skill_results`).
            answer = await _live_answer(self._live, op, arguments, key=key, failures=self.failures)
            if not _keepable(answer):
                return ToolCallResult.model_validate(answer)
            self._results[key] = self.added[key] = answer
        if key not in self._results:
            self.misses.append(key)
            raise ToolSurfaceUnavailableError(
                f"the recording holds no answer for {key}", retryable=False
            )
        result = ToolCallResult.model_validate(self._results[key])
        if op == "get_skill":
            result = result.model_copy(update={"text": name_get_skill_in_call_lines(result.text)})
        return result


# --- The orchestrator's hand-off -----------------------------------------------------


class _NoExecutor:
    """The executor `build_orchestrator_tools` requires; `search` and `plan` never call it."""

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError(f"the eval runs no plan step: {kwargs.get('tool')}")


async def orchestrator_state(task: Task, resolver: Resolver) -> dict[str, Any]:
    """The session state the orchestrator's `search` and `plan` calls leave for `task`.

    Raises:
        TaskStateError: If a search answers an error or `plan` hands nothing off.
    """
    tools = {
        tool.__name__: tool
        for tool in build_orchestrator_tools(resolver=resolver, executor=_NoExecutor())
    }
    state: dict[str, Any] = {}
    call = OrchestratorCall(state=RecordingState(state), turn_id=task.id)
    token = current_user_message.set(task.question if task.user_message_searched else None)
    try:
        for search in task.searches:
            found = await tools["search"](call=call, parts=search.parts or None, text=search.text)
            if "error" in found:
                raise TaskStateError(
                    f"{task.id}: search {search.parts or search.text!r}: {found['error']}"
                )
    finally:
        current_user_message.reset(token)
    handed = tools["plan"](brief=task.brief, asks=list(task.asks), call=call)
    if handed.get(HANDED_OFF) != "plan":
        raise TaskStateError(f"{task.id}: plan answered {handed}")
    return state


# --- The planner entry ---------------------------------------------------------------


class EntryEnded(Exception):  # noqa: N818 -- an event, not a fault
    """Raised by an entry's own step inside a planner tool to end the run, its record
    holding why (`minimal_entry.TranslationRaised`). The planner logs a tool that
    raised; `quiet_logs` drops that line for this event."""


class _DropEntryEnded(logging.Filter):
    """Drops the planner's log of a tool that raised `EntryEnded`."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.exc_info and isinstance(record.exc_info[1], EntryEnded))


_ENTRY_ENDED = _DropEntryEnded()


def quiet_logs() -> None:
    """Silence what a run's record already holds: the served planner's line for a tool
    that raised `EntryEnded`."""
    logging.getLogger("planner.minimal.agent").addFilter(_ENTRY_ENDED)


@dataclass
class ModelRequest:
    """One request the planner's model client is sent, in google-genai's types.

    The planner sends the system instruction as a string and every declaration in
    one `Tool` (`harness.gemini_wire.in_canonical_form`). `system_text` reads that
    string, and `declarations` reads the declarations whichever `Tool` holds them.
    """

    model: str
    contents: list[types.Content]
    config: types.GenerateContentConfig

    @property
    def system_text(self) -> str:
        """The system instruction's text (`harness.scripted.instruction_text`)."""
        return instruction_text(self.config.system_instruction)

    @property
    def declarations(self) -> dict[str, types.FunctionDeclaration]:
        """Every function declaration the request sends, by name, whichever `Tool`
        holds it. Each is the request's own object, so an edit may change it in place."""
        return {
            declaration.name: declaration
            for tool in self.config.tools or []
            if isinstance(tool, types.Tool)
            for declaration in tool.function_declarations or []
            if declaration.name is not None
        }


# An arm's change to each request the planner's model client is sent, made in place.
# The system instruction, tools and tool config travel where the request sends them:
# on the request itself, or, on a request sent against the prefix cache
# (`harness.prefix_cache`), on that cache's create, which the edit is handed as a
# request with no contents. The planner sends its requests in one form
# (`ModelRequest`). An edit reads the instruction through `ModelRequest.system_text`
# and finds a declaration through `ModelRequest.declarations`.
RequestEdit = Callable[[ModelRequest], None]


# A model call's usage before its whole answer arrives: unknown, and left so when the
# entry ends first, as a timeout does.
_UNFINISHED_CALL: dict[str, Any] = {
    "prompt_tokens": None,
    "cached_tokens": None,
    "output_tokens": None,
    "thinking_tokens": None,
    "latency_s": None,
}


# The `translation_error` of a translation the entry's time limit cancelled.
TRANSLATION_CANCELLED = "cancelled by the entry's time limit"


@dataclass
class Probe:
    """What one entry's model calls were: each request the planner's model client
    was sent, and each model call, with its tokens and latency once the whole answer
    arrived.

    The planner reaches the model only through the client `client` returns, so a
    turn the adapter or the turn budget answers in the model's place is no call. A
    call stays open from its first send until a whole answer arrives or the
    entry's next request starts (`next_request`). A send while one is open is that call
    sent again (a first-chunk resend, or a resend after the prefix cache was found
    gone, at open or while its stream was read), so it is one call, timed from its
    first send. A call whose answer never arrived keeps its usage unknown."""

    requests: list[ModelRequest] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    _started: float = 0.0
    _answering: bool = False

    def client(self, client: Client, *, edits: Sequence[RequestEdit] = ()) -> Client:
        """`client`, each streamed request it is sent edited by `edits` and noted, and
        each answer's usage and latency noted. `client` itself is left unchanged."""
        return _ProbedClient(client, _ProbedModels(client.aio.models, self, edits), edits)

    def next_request(self) -> None:
        """Start a request of the entry. No call stays open across two requests."""
        self._answering = False

    def _sent(self, request: ModelRequest) -> None:
        self.requests.append(request)
        if self._answering:
            return
        self._answering = True
        self._started = time.perf_counter()
        self.calls.append(dict(_UNFINISHED_CALL))

    def _answered(self, usage: types.GenerateContentResponseUsageMetadata | None) -> None:
        self._answering = False
        if usage is None:
            return
        self.calls[-1] = {
            "prompt_tokens": usage.prompt_token_count or 0,
            "cached_tokens": usage.cached_content_token_count or 0,
            "output_tokens": usage.candidates_token_count or 0,
            "thinking_tokens": usage.thoughts_token_count or 0,
            "latency_s": round(time.perf_counter() - self._started, 3),
        }

    async def _watched(
        self, stream: AsyncIterator[types.GenerateContentResponse]
    ) -> AsyncIterator[types.GenerateContentResponse]:
        """`stream`'s chunks, the last usage any carried noted once it ends. A stream
        that raised or that its reader cut leaves the call open for a resend."""
        usage = None
        async with aclosing(cast(AsyncGenerator[types.GenerateContentResponse], stream)) as chunks:
            async for chunk in chunks:
                usage = chunk.usage_metadata or usage
                yield chunk
        self._answered(usage)


def _edited(
    model: str,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
    edits: Sequence[RequestEdit],
) -> ModelRequest:
    """A copy of the request, with `edits` made to it."""
    request = ModelRequest(
        model=model,
        contents=[content.model_copy(deep=True) for content in contents],
        config=config.model_copy(deep=True),
    )
    for edit in edits:
        edit(request)
    return request


class _ProbedModels:
    """`client.aio.models` with its streamed call edited and noted by a `Probe`."""

    def __init__(self, models: Any, probe: Probe, edits: Sequence[RequestEdit]) -> None:
        self._models = models
        self._probe = probe
        self._edits = tuple(edits)

    async def generate_content_stream(
        self, *, model: str, contents: Any, config: Any = None
    ) -> AsyncIterator[types.GenerateContentResponse]:
        request = _edited(
            model,
            [types.Content.model_validate(content) for content in contents],
            types.GenerateContentConfig.model_validate(config or {}),
            self._edits,
        )
        self._probe._sent(request)
        if self._edits:
            model, contents, config = request.model, request.contents, request.config
        stream = await self._models.generate_content_stream(
            model=model, contents=contents, config=config
        )
        return self._probe._watched(stream)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._models, name)


class _ProbedCaches:
    """`client.aio.caches` with each create's system instruction, tools and tool config
    edited by `edits`."""

    def __init__(self, caches: Any, edits: Sequence[RequestEdit]) -> None:
        self._caches = caches
        self._edits = tuple(edits)

    async def create(self, *, model: str, config: Any = None) -> types.CachedContent:
        if self._edits:
            created = types.CreateCachedContentConfig.model_validate(config or {})
            prefix = types.GenerateContentConfig(
                system_instruction=created.system_instruction,
                tools=created.tools,
                tool_config=created.tool_config,
            )
            request = _edited(model, [], prefix, self._edits)
            model = request.model
            config = created.model_copy(
                update={
                    "system_instruction": request.config.system_instruction,
                    "tools": request.config.tools,
                    "tool_config": request.config.tool_config,
                }
            )
        return await self._caches.create(model=model, config=config)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._caches, name)


class _ProbedAsyncClient:
    """`client.aio` with `_ProbedModels` and `_ProbedCaches` in place of its own."""

    def __init__(
        self, aio: AsyncClient, models: _ProbedModels, edits: Sequence[RequestEdit]
    ) -> None:
        self._aio = aio
        self.models = models
        self.caches = _ProbedCaches(aio.caches, edits)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._aio, name)


class _ProbedClient(Client):
    """`client` with `_ProbedAsyncClient` as its `aio`.

    A `Client`, as the planner's adapter types its `client`, built without
    `Client.__init__`. Every other attribute is `client`'s own, and the wrapped client
    stays open when this one is collected.
    """

    def __init__(self, client: Client, models: _ProbedModels, edits: Sequence[RequestEdit]) -> None:
        self._client = client
        self._probed_aio = _ProbedAsyncClient(client.aio, models, edits)

    @property
    def aio(self) -> AsyncClient:
        return cast(AsyncClient, self._probed_aio)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def __del__(self) -> None:
        pass


def live_client() -> Client:
    """The google-genai client a live entry's planner calls go through, built from the
    environment with the HTTP retries the served planner's model makes
    (`harness.gemini_wire.model_retry_options`)."""
    return Client(http_options=types.HttpOptions(retry_options=model_retry_options()))


class PlannerTools(ToolSurface, Protocol):
    """The tools a planner calls (`RecordedSurface`, or a live surface), listing in
    `misses` each call it could not answer."""

    misses: list[str]


class TranslationSurface(PlannerTools, Protocol):
    """What production's translation reads (`TranslationCalls`, or a live surface):
    tools, the graph's resolve door and its node door. `misses` lists each call it
    could not answer."""

    async def resolve_entities(
        self, scope: Mapping[str, Sequence[str]]
    ) -> dict[str, dict[str, resolution.ResolutionOutcome]]: ...

    async def describe_nodes(self, dcids: Sequence[str]) -> Mapping[str, NodeOutcome]: ...


def _stored(value: Any) -> Any:
    """`value` as the turn store hands it back: through JSON that holds no NaN or
    infinity (`harness.turn.store`), raising `ValueError` or `TypeError` where the
    store's write would."""
    return json.loads(json.dumps(value, allow_nan=False))


@dataclass(frozen=True)
class Translated:
    """One translation of a recorded plan: what `translator` answered, the plan as it
    left translation (`None` when translation raised), the fault it raised, the
    seconds it took and the session state it ended in."""

    answer: dict[str, object] | None
    plan: Plan | None
    error: str | None
    seconds: float
    state: dict[str, Any]

    @property
    def compiled(self) -> bool | None:
        """Whether the plan compiled into a workflow; `None` when translation raised."""
        if self.error is not None:
            return None
        outcome = (self.answer or {}).get("outcome")
        return outcome == "ok" and self.plan is not None and self.plan.workflow is not None


class _SnapshotCall:
    """The planner call a translation reads: the session state and nothing else."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.call_id = None

    def steps(self) -> Sequence[Any]:
        return ()


async def translate_snapshot(
    snapshot: Mapping[str, Any], *, task: Task, surface: TranslationSurface
) -> Translated:
    """The plan in `snapshot`, the session state an entry recorded it in
    (`EntryRun.snapshot`), translated over `surface` as the entry translates it: the
    same translation on the same plan, with no model call. The turn's spec blocks,
    recorded identity and user words are those the entry held."""
    state = _stored(dict(snapshot))
    recorded = load_plan(_stored(dict(snapshot)))
    translate = build_translate(
        surface=surface,
        resolve_entities=surface.resolve_entities,
        anchor_read=no_anchor_read,
        describe_nodes=surface.describe_nodes,
    )
    conversation = ConversationState(conversation_id=f"eval-{task.id}")
    conversation.turn_specs = dict(state.get(ORCHESTRATOR_SPECS_KEY) or {})
    budget = current_turn_budget.set(TurnBudget.from_settings(Settings()))
    identities = current_recorded_identity.set(conversation.recorded_identity)
    words = current_user_message.set(task.question if task.user_message_searched else None)
    started = time.perf_counter()
    answer: dict[str, object] | None = None
    plan: Plan | None = None
    error: str | None = None
    try:
        answer = await translate(cast(PlannerCall, _SnapshotCall(state)))
        plan = load_plan(state)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:600]
        plan = recorded
    finally:
        current_user_message.reset(words)
        current_recorded_identity.reset(identities)
        current_turn_budget.reset(budget)
    return Translated(answer, plan, error, round(time.perf_counter() - started, 3), state)


def with_translation(run: EntryRun, translated: Translated, *, misses: Sequence[str]) -> EntryRun:
    """`run` with `translated` in place of the translation it holds, `misses` the calls
    the translation asked that its surface could not answer."""
    plan = None if translated.plan is None else translated.plan.model_dump(mode="json")
    return dataclasses.replace(
        run,
        plan=plan,
        translation=translated.answer,
        translation_s=translated.seconds,
        translation_error=translated.error,
        translation_misses=list(misses),
        compiled=None if misses else translated.compiled,
        sources=plan_sources(translated.state, workflow_spec_ids(plan)) if plan else {},
    )


def run_from_record(record: Mapping[str, Any]) -> EntryRun:
    """The `EntryRun` a record (`entry_record`) states, with no result match: the run a
    later pass scores again. Its `sources` are empty, which no record holds."""
    return EntryRun(
        inputs=record["inputs"],
        stop_reason=record["stop_reason"],
        error=record["error"],
        accepted=record["accepted"],
        output=record["output"],
        calls=record["calls"],
        wall_s=record["wall_s"],
        plan_calls=record["plan_calls"],
        first_refusal=record["first_refusal"],
        first_outcome=record["first_outcome"],
        compiled=record["compiled"],
        plan=record["plan"],
        budget_closed=record["budget_closed"],
        surface_misses=record["surface_misses"],
        translation=record["translation"],
        translation_s=record["translation_s"],
        translation_misses=record["translation_misses"],
        translation_error=record["translation_error"],
        fields={k: v for k, v in record.items() if k not in _SHARED_FIELDS},
        departures=record["departures"],
        faults=record["faults"],
        draft_s=record["draft_s"],
        snapshot=record["translation_snapshot"],
        definitions=record["definitions"],
    )


def inputs_digest(task: Task, recording: Mapping[str, Any]) -> str:
    """A digest of what a run of `task` shows the planner: the question, the searches,
    the brief and asks, and the recorded search envelopes and tool answers. Runs pair
    only where their digests agree. An ask not marked `across_years` digests without
    that field, so a baseline stored before asks carried the mark still pairs on it. The
    searches are digested as `Search` models, so a baseline stored before they took `parts`
    and `text` pairs with no task."""
    asks = [
        ask
        if isinstance(ask, str)
        else ask.model_dump(mode="json", exclude=None if ask.across_years else {"across_years"})
        for ask in task.asks
    ]
    shown = {
        "question": task.question,
        "searches": [search.model_dump(mode="json") for search in task.searches],
        "brief": task.brief,
        "asks": asks,
        **(
            {"amendment": task.amendment.model_dump(mode="json")}
            if task.amendment is not None
            else {}
        ),
        "recorded_searches": recording["searches"],
        "recorded_answers": recording["tools"],
    }
    canonical = json.dumps(shown, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


async def first_year_gaps(state: Mapping[str, Any], recording: Mapping[str, Any]) -> list[str]:
    """The first-year reads an entry that left `state` can make
    (`submission.service.first_year_reads`) that `recording` holds no answer for, by the key
    `RecordedSurface` looks each up under."""
    surface = RecordedSurface(recording["tools"])
    for identity in first_year_reads(cast(SessionState, state)):
        with contextlib.suppress(DefinitionNotResolvedError):
            await read_full_history(surface, identity)
    return surface.misses


# --- An arm's entry -----------------------------------------------------------------


@dataclass(frozen=True)
class EntrySurface:
    """What an entry reads data through: `tools`, the planner's tool calls, and
    `translation`, the calls production's translation makes on the planner's output.
    `recorded_surface` answers both from a task's recording."""

    tools: PlannerTools
    translation: TranslationSurface


def recorded_surface(
    recording: Mapping[str, Any], *, schemas: Sequence[ToolSchema]
) -> EntrySurface:
    """The surface a replayed entry reads: the recording's tool answers, and its
    translation's calls over the real servers' tool `schemas` (`TranslationCalls`).
    Build one per entry, since each lists its own misses."""
    return EntrySurface(
        tools=RecordedSurface(recording.get("tools") or {}),
        translation=TranslationCalls(recording.get("translation") or {}, schemas=schemas),
    )


@dataclass(frozen=True)
class EntrySettings:
    """What a run hands each entry besides its task: the prefix cache, the model
    client (a live one when `None`), the arm's request edits (`RequestEdit`), the
    eval's time limit per entry, and the reader of the provider scope the user's
    words state."""

    prefix_cache: PrefixCache | None
    client: Client | None = None
    edits: tuple[RequestEdit, ...] = ()
    timeout_s: float = 300.0
    stated_scope: StatedScopeReader | None = None


@dataclass(frozen=True)
class EntryRun:
    """One finished entry of any arm, in the terms every arm shares.

    `output` is what the arm's planner produced, as JSON, read by no code here.
    `plan` is the production plan the output became, as JSON, whole: after
    translation when it ran, its workflow and dataset requirements included, which
    is what a `ResultScorer` runs. `compiled` says whether translation compiled it
    into a workflow; it is `None` when nothing was translated, or when the
    translation missed an answer (`translation_misses`) or raised
    (`translation_error`), so a refusal cannot be told from a gap in the surface.
    `plan_calls` is how many times the arm's planner called its plan tool, however
    that tool is named: the figure `decide.py` holds against its limit. `first_outcome`
    and `first_refusal` are the outcome of the first plan the planner offered
    (`ok`, or what refused it) and, when it was refused, the refusal's code; both are
    `None` when it offered none. `stop_reason` is the ending the refusal tasks are
    scored on (`score_result.expected_ending`). `faults` are what dev did to the entry's
    calls, by stage (`draft`, `translate`, `execute`), filled by a run against dev
    (`live_surface.FaultWatch`) for the record. `draft_s` is the seconds from the
    entry's start to its plan's recording, `wall_s` to its end; `snapshot` is the
    session state its plan was translated from, which translates it again
    (`translate_snapshot`), for an arm whose plan is translated. `definitions` are the
    arguments of each definition the entry registered on dev (`live_surface.FaultWatch`),
    which a later process registers again before it runs the plan.
    `calls` holds one dict per generation, with its prompt, cached, output and
    thinking tokens and latency (`Probe.calls`). `result_match` is filled by a
    `ResultScorer` once the run ends. `fields` are the record fields of the arm's own
    planner (`minimal_entry.minimal_fields` for the served one); they may not reuse a field every
    record holds. `sources` are the spec blocks on record for the sources the plan's
    workflow reads (`house_policy.plan_sources`), which no record holds;
    `departures` are the choices among them that depart from Search's default with
    no licence in the task's words (`house_policy.departures`), filled once the run
    ends where Search's reader can be reached, else `None`.
    """

    inputs: str
    stop_reason: str
    error: str | None
    accepted: bool
    output: object
    calls: list[dict[str, Any]]
    wall_s: float
    plan_calls: int
    first_refusal: str | None
    first_outcome: str | None
    compiled: bool | None = None
    plan: dict[str, Any] | None = None
    budget_closed: str | None = None
    surface_misses: list[str] = field(default_factory=list)
    translation: Mapping[str, object] | None = None
    translation_s: float | None = None
    translation_misses: list[str] = field(default_factory=list)
    translation_error: str | None = None
    result_match: ResultMatch | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)
    sources: Mapping[str, Mapping[str, Any] | None] = field(default_factory=dict)
    departures: list[dict[str, str | None]] | None = None
    faults: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    draft_s: float | None = None
    snapshot: dict[str, Any] | None = None
    exception: BaseException | None = field(default=None, compare=False)
    definitions: list[dict[str, Any]] = field(default_factory=list)


class Entry(Protocol):
    """An arm's planner entry: one run of `task` over `recording`, reading data through
    `surface`, under the run's `settings`."""

    async def __call__(
        self,
        task: Task,
        recording: Mapping[str, Any],
        surface: EntrySurface,
        *,
        settings: EntrySettings,
    ) -> EntryRun: ...


# Scores a finished run's result against its task's reference results
# (`score_result.result_scorer`).
type ResultScorer = Callable[[Task, EntryRun], Awaitable[ResultMatch]]


@dataclass(frozen=True)
class Attempt:
    """One entry of any arm, in the terms its record is read from (`attempt_run`), so
    every arm's record fields come of one reading.

    `recorded` is the plan on record as the entry's final translation read it, `None`
    when the entry ended with no plan standing, and `translated` the plan as that
    translation left it, `None` when it raised or did not run. `translates` says
    whether the arm translates its plan at all. `translation`, `translation_s`,
    `translation_error`, `translation_misses` and `snapshot` are the final
    translation's answer, seconds, fault, unanswered calls and the session state it
    read. `draft_s` is the seconds to the plan's recording, `None` where none was
    recorded. `proposals` holds one entry per call of the arm's plan tool: what
    admission was sent and answered (`proposals`); for a call refused before
    admission, the outcome and code admission gives arguments it refuses; `None` for
    a call cut off before it answered. `ending` is how an entry that recorded no plan, raised nothing
    and did not time out ended. `fields` are the arm's own record fields
    (`EntryRun.fields`), beside those `attempt_run` reads.
    """

    inputs: str
    state: Mapping[str, Any]
    calls: list[dict[str, Any]]
    wall_s: float
    error: str | None
    exception: BaseException | None
    timed_out: bool
    ending: str
    budget_closed: str | None
    surface_misses: list[str]
    output: object
    proposals: Sequence[Mapping[str, Any] | None]
    recorded: Plan | None
    translates: bool
    translated: Plan | None = None
    translation: Mapping[str, object] | None = None
    translation_s: float | None = None
    translation_error: str | None = None
    translation_misses: list[str] = field(default_factory=list)
    snapshot: dict[str, Any] | None = None
    draft_s: float | None = None
    faults: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    fields: Mapping[str, Any] = field(default_factory=dict)


def attempt_run(attempt: Attempt) -> EntryRun:
    """`attempt` in the terms every arm shares (`EntryRun`). `plan` is the plan as
    the final translation left it, else as it was recorded; `accepted` says a plan
    was recorded. `compiled` is `None` where no plan was recorded, the arm translates
    none, or the translation missed an answer or raised. `plan_calls` counts the plan
    tool's calls, and `first_outcome` and `first_refusal` read the first one's
    proposal, `None` where it was cut off before it answered. `plan_kinds` and the period
    reductions read the recorded plan.

    Raises:
        ValueError: If `attempt.fields` holds a field this reads.
    """
    recorded, translated = attempt.recorded, attempt.translated
    plan = translated or recorded
    first = attempt.proposals[0] if attempt.proposals else None
    first_proposal = None if first is None else {key: first[key] for key in ("outcome", "code")}
    reductions = period_reductions(recorded) if recorded else None
    read: dict[str, Any] = {
        "plan_kinds": sorted({r.kind for r in recorded.evidence_requirements})
        if recorded
        else None,
        "period_reductions": reductions,
        "period_reduction": (
            None if reductions is None else plan_period_reduction(reductions).value
        ),
        "proposals": list(attempt.proposals),
        "first_proposal": first_proposal,
    }
    if clash := sorted(set(read) & set(attempt.fields)):
        raise ValueError(f"the arm's own fields reuse {clash}")
    fields = {**read, **attempt.fields}
    compiled: bool | None = None
    if (
        recorded is not None
        and attempt.translates
        and not attempt.translation_misses
        and attempt.translation_error is None
    ):
        compiled = (
            (attempt.translation or {}).get("outcome") == "ok"
            and translated is not None
            and translated.workflow is not None
        )
    dumped = None if plan is None else plan.model_dump(mode="json")
    return EntryRun(
        inputs=attempt.inputs,
        stop_reason=_stop_reason(
            error=attempt.error,
            recorded=recorded is not None,
            timed_out=attempt.timed_out,
            ending=attempt.ending,
        ),
        error=attempt.error,
        exception=attempt.exception,
        accepted=recorded is not None,
        output=attempt.output,
        calls=attempt.calls,
        wall_s=attempt.wall_s,
        plan_calls=len(attempt.proposals),
        first_outcome=None if first_proposal is None else first_proposal["outcome"],
        first_refusal=(
            first_proposal["code"] if first_proposal and first_proposal["outcome"] != "ok" else None
        ),
        draft_s=attempt.draft_s if attempt.draft_s is not None else attempt.wall_s,
        snapshot=attempt.snapshot,
        compiled=compiled,
        plan=dumped,
        budget_closed=attempt.budget_closed,
        surface_misses=attempt.surface_misses,
        translation=attempt.translation,
        translation_s=attempt.translation_s,
        translation_misses=attempt.translation_misses,
        translation_error=attempt.translation_error,
        faults=attempt.faults,
        fields=fields,
        sources=plan_sources(dict(attempt.state), workflow_spec_ids(dumped))
        if dumped is not None
        else {},
    )


# --- The record of one run -----------------------------------------------------------

# The value of the record field and fingerprint key `planner_runner`, which stored
# baselines carry.
PLANNER_RUNNER = "pydantic_ai"
# A summary reads records of this schema alone, so a stored baseline of another
# does not pair. Schema 8 names the planner's own fields plainly, where schema 7 put
# `minimal_` before each (`replay_drafts._field`).
RECORD_SCHEMA = 8


def period_reductions(plan: Plan) -> list[dict[str, Any]]:
    """Each step of `plan` that turns several years into one figure, with those years
    and whether `propose_plan` refuses it.

    Both readings are `planner.plan.unstated_period_reductions`, the rule `propose_plan`
    enforces at a first entry: once on the plan with no ask marked across years and no
    licence, which reports every reduction, and once on the plan as it stands, which
    reports those it refuses.
    """
    refused = {gap.step_id for gap in unstated_period_reductions(plan)}
    unmarked = plan.model_copy(update={"asks_across_years": (), "period_licences": ()})
    return [
        {
            "step": gap.step_id,
            "start": gap.held.years.start,
            "end": gap.held.years.end,
            "refused": gap.step_id in refused,
        }
        for gap in unstated_period_reductions(unmarked)
    ]


def plan_period_reduction(reductions: Sequence[Mapping[str, Any]]) -> PeriodReduction:
    """What a plan holding `reductions` (`period_reductions`) does with its years:
    unstated when the rule refuses any, else across years when it holds one."""
    if any(reduction["refused"] for reduction in reductions):
        return PeriodReduction.UNSTATED
    return PeriodReduction.ACROSS_YEARS if reductions else PeriodReduction.NONE


def record_period_reduction(record: Mapping[str, Any], task: Task) -> PeriodReduction | None:
    """What the accepted plan of `record`, a run of `task`, does with its years, or
    `None` when it accepted none or its plan fails to validate.

    A record without `period_reduction` holds a plan with no ask
    marked across years, since the revision that wrote it had no mark. Its plan is read with the
    asks `task` marks, the marks the orchestrator hands a run of the current revision,
    so a baseline stored from that revision is scored on the same asks as the arm.
    A stored plan that `Plan` refuses to validate is not read; `summarise` counts it
    as an accepted plan that misses its task's years.
    """
    if (kept := record.get("period_reduction")) is not None:
        return PeriodReduction(kept)
    if record.get("plan") is None:
        return None
    try:
        plan = Plan.model_validate(
            {**record["plan"], "asks_across_years": task.across_years_numbers}
        )
    except ValidationError:
        return None
    return plan_period_reduction(period_reductions(plan))


def _stop_reason(*, error: str | None, recorded: bool, timed_out: bool, ending: str) -> str:
    """How the entry ended: `error`, `accepted`, `timeout` (the eval's own limit), or
    `ending`, how an entry that recorded no plan ended (`Attempt.ending`), in that
    order. An error wins over a recorded plan: a step that raised, or a state the turn
    store refused, fails the served turn, so the plan never reaches the user."""
    if error is not None:
        return "error"
    if recorded:
        return "accepted"
    if timed_out:
        return "timeout"
    return ending


# The fields every record holds, whatever its arm.
_SHARED_FIELDS = frozenset(
    {
        "schema",
        "arm",
        "task",
        "rep",
        "model",
        "planner_runner",
        "revision",
        "experiment",
        "inputs",
        "status",
        "error",
        "stop_reason",
        "accepted",
        "plan_calls",
        "first_refusal",
        "first_outcome",
        "faults",
        "draft_s",
        "translation_snapshot",
        "definitions",
        "treatment",
        "calls",
        "budget_closed",
        "surface_misses",
        "wall_s",
        "output",
        "compiled",
        "plan",
        "translation",
        "translation_s",
        "translation_misses",
        "translation_error",
        "result_match",
        "departures",
    }
)


def entry_record(
    *,
    task: Task,
    run: EntryRun,
    arm: str,
    rep: int,
    model: str,
    revision: str,
    experiment: str,
    treatment: Mapping[str, Any],
) -> dict[str, Any]:
    """One run's JSON record: what the planner did, what it cost, and how it ended.

    `treatment` is what every arm of a comparison has to share besides the arm
    itself (`run.treatment`): the surface it read, the recording set, whether stale
    recordings were let through, and the UTC day it ran. `decide.py` refuses arms
    whose records differ on it.

    `experiment` identifies the treatment the run had (`run.experiment`), so a resumed
    run directory never mixes two, and `planner_runner` holds `PLANNER_RUNNER`. The
    fields of the arm's own planner (`EntryRun.fields`, `minimal_entry.minimal_fields` for the served
    one) sit beside those every arm writes. `result_match` is `None` until a scorer
    (`ResultScorer`) has read the run.

    Raises:
        ValueError: If `run.fields` reuses a field every record holds.
    """
    if clash := sorted(set(run.fields) & _SHARED_FIELDS):
        raise ValueError(f"the arm's own fields reuse {clash}")
    return {
        "schema": RECORD_SCHEMA,
        "arm": arm,
        "task": task.id,
        "rep": rep,
        "model": model,
        "planner_runner": PLANNER_RUNNER,
        "revision": revision,
        "experiment": experiment,
        "inputs": run.inputs,
        "status": "error" if run.error else "ok",
        "error": run.error,
        "stop_reason": run.stop_reason,
        "accepted": run.accepted,
        "plan_calls": run.plan_calls,
        "first_refusal": run.first_refusal,
        "first_outcome": run.first_outcome,
        "faults": run.faults,
        "definitions": run.definitions,
        "draft_s": round(run.draft_s if run.draft_s is not None else run.wall_s, 3),
        # Kept only for a cell left unscored on its translation, which a later pass
        # runs again from it.
        "translation_snapshot": (
            run.snapshot
            if run.result_match is not None
            and run.result_match.verdict is Verdict.UNSCORED
            and run.result_match.faulted_stage == TRANSLATE_STAGE
            else None
        ),
        "treatment": dict(treatment),
        **run.fields,
        "calls": run.calls,
        "budget_closed": run.budget_closed,
        "surface_misses": run.surface_misses,
        "wall_s": round(run.wall_s, 3),
        "output": run.output,
        "compiled": run.compiled,
        "plan": run.plan,
        "translation": run.translation,
        "translation_s": run.translation_s,
        "translation_misses": run.translation_misses,
        "translation_error": run.translation_error,
        "result_match": None if run.result_match is None else run.result_match.record(),
        "departures": run.departures,
    }


__all__ = [
    "AMENDMENTS_DIR",
    "KINDS",
    "PERIOD_REFUSAL",
    "TRANSLATION_CANCELLED",
    "Attempt",
    "Entry",
    "EntryEnded",
    "EntryRun",
    "EntrySettings",
    "EntrySurface",
    "ModelRequest",
    "PeriodReduction",
    "Probe",
    "RecordedResolver",
    "RecordedSurface",
    "RecordingMismatchError",
    "RequestEdit",
    "ResultMatch",
    "ResultScorer",
    "Task",
    "TaskStateError",
    "Translated",
    "answer_id",
    "attempt_run",
    "entry_record",
    "eval_module",
    "first_year_gaps",
    "inputs_digest",
    "live_client",
    "load_amendment_tasks",
    "load_every_task",
    "load_recording",
    "load_tasks",
    "no_anchor_read",
    "orchestrator_state",
    "period_reductions",
    "plan_period_reduction",
    "quiet_logs",
    "record_period_reduction",
    "recorded_surface",
    "run_from_record",
    "save_recording",
    "search_context_meta",
    "stray_recordings",
    "surface_key",
    "translate_snapshot",
    "with_translation",
]
