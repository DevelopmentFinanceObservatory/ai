"""The eval's tasks, amendment tasks and recordings, and how they are read and written."""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from harness.plan.model.plan import Plan
from harness.tools.asks import AskedOutput
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.planner_entry.house_policy import Pick

EVAL_DIR = Path(__file__).resolve().parent
RECORDING_SCHEMA = 2


def cases_of(root: Path) -> Path:
    """The case folders of a set rooted at `root`: the committed set's (`EVAL_DIR`) or
    a dated one `refresh.py` writes."""
    return root / "cases"


# One folder per first-turn task, `<kind>/<task id>/`, holding `task.json`,
# `recording.json`, the `answers/` the recording names and, where it has references,
# `reference.json`; under it `amendments/<amendment id>/` holds each amendment of the
# task, its `amendment.json` and any `reference.json`.
CASES_DIR = cases_of(EVAL_DIR)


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


def load_tasks(cases: Path = CASES_DIR) -> list[Task]:
    """Every task in `cases`, by kind in `KINDS` order and then by id."""
    tasks = [
        Task.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(cases.glob("*/*/task.json"))
    ]
    order = {kind: index for index, kind in enumerate(KINDS)}
    return sorted(tasks, key=lambda task: (order.get(task.kind, len(KINDS)), task.id))


def load_amendment_tasks(
    cases: Path = CASES_DIR, tasks: Sequence[Task] | None = None
) -> list[Task]:
    """Every amendment task in `cases`, by id. A file holds `id` and the
    `amendment`; the rest of the task is its base task's (`Amendment.base`), whose
    searches, brief and asks the turn ran before the user amended the card."""
    by_id = {task.id: task for task in (tasks if tasks is not None else load_tasks())}
    loaded = []
    paths = cases.glob("*/*/amendments/*/amendment.json")
    for path in sorted(paths, key=lambda path: path.parent.name):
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


@functools.cache
def _case_paths() -> Mapping[str, Path]:
    """Each task's and amendment's folder under `CASES_DIR`, by id, read from the
    folder names alone.

    Raises:
        ValueError: Two folders carry one id.
    """
    found: dict[str, Path] = {}
    for marker in (
        *sorted(CASES_DIR.glob("*/*/task.json")),
        *sorted(CASES_DIR.glob("*/*/amendments/*/amendment.json")),
    ):
        folder = marker.parent.relative_to(CASES_DIR)
        if (held := found.setdefault(folder.name, folder)) != folder:
            raise ValueError(f"{held} and {folder} both name case {folder.name}")
    return found


def case_dir(task_id: str, cases: Path = CASES_DIR) -> Path:
    """The folder of task or amendment `task_id` under `cases`, at the path its
    committed folder holds under `CASES_DIR`.

    Raises:
        KeyError: No committed folder is named `task_id`.
    """
    return cases / _case_paths()[task_id]


def recording_path(task_id: str, cases: Path = CASES_DIR) -> Path:
    return case_dir(task_id, cases) / "recording.json"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _write_json(path: Path, value: Any) -> None:
    # The layout the repository's pretty-format-json hook writes, so a commit keeps it.
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def answer_id(call: str, answer: Mapping[str, Any]) -> str:
    """The content address of one recorded tool answer, its file name in a case's
    `answers/`, so the same call answered the same way is stored under one name
    whichever tasks recorded it."""
    return hashlib.sha256(_canonical({"call": call, "answer": answer}).encode()).hexdigest()[:16]


def _read_answers(task_id: str, names: Sequence[str], case: Path) -> dict[str, Any]:
    """The answers `names` address in the `answers/` of the case folder `case`, by the
    call each answers."""
    answers: dict[str, Any] = {}
    for name in names:
        path = case / "answers" / f"{name}.json"
        if not path.exists():
            raise RecordingMismatchError(f"{task_id}: answer {name} is not in answers/")
        stored = json.loads(path.read_text(encoding="utf-8"))
        if answer_id(stored["call"], stored["answer"]) != name:
            raise RecordingMismatchError(f"{task_id}: answer {name} does not match its content")
        answers[stored["call"]] = stored["answer"]
    return answers


def _store_answers(answers: Mapping[str, Any], case: Path) -> list[str]:
    """Write each of `answers`, by the call it answers, to the `answers/` of the case
    folder `case` under its `answer_id`; the names, sorted."""
    store = case / "answers"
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


def load_recording(task_id: str, cases: Path = CASES_DIR) -> dict[str, Any]:
    """The recording of `task_id`, its tool answers read back in under `tools`, and its
    translation's under `translation["calls"]`. A translation recorded before the node
    door was recorded holds no `nodes`, so a replay asking for one misses it.

    Refuses a recording written under another schema, one naming an answer its case's
    `answers/` lacks, and an answer whose content no longer matches its address.
    """
    case = case_dir(task_id, cases)
    recording = json.loads((case / "recording.json").read_text(encoding="utf-8"))
    if recording.get("schema") != RECORDING_SCHEMA:
        raise RecordingMismatchError(f"{task_id}: recording schema {recording.get('schema')}")
    tools = _read_answers(task_id, recording.pop("answers"), case)
    if (translation := recording.get("translation")) is not None:
        recording["translation"] = {
            "calls": _read_answers(task_id, translation["answers"], case),
            "resolved": translation["resolved"],
            "nodes": translation.get("nodes") or {},
        }
    return {**recording, "tools": tools}


def save_recording(task_id: str, recording: Mapping[str, Any], cases: Path = CASES_DIR) -> None:
    """Write `recording` into the task's case folder under `cases`: each tool answer,
    and each answer its translation read, to its `answers/` under its `answer_id`, and
    `recording.json` naming the answers it holds. A rerun that records the same
    answers writes the same files."""
    case = case_dir(task_id, cases)
    body = {key: value for key, value in recording.items() if key != "tools"}
    if (translation := recording.get("translation")) is not None:
        # A translation that read no node keeps the form it had before nodes were
        # recorded.
        nodes = translation.get("nodes") or {}
        body["translation"] = {
            "answers": _store_answers(translation["calls"], case),
            "resolved": translation["resolved"],
            **({"nodes": nodes} if nodes else {}),
        }
    names = _store_answers(recording["tools"], case)
    _write_json(case / "recording.json", {**body, "answers": names})


def stray_recordings(task_ids: Collection[str], cases: Path = CASES_DIR) -> list[Path]:
    """Recording files under `cases` of no task in `task_ids`, then the answers in each
    case's `answers/` its own recording does not name, or all of them where the
    recording is of no task in `task_ids`: what a removed task or a re-record leaves
    behind."""
    recordings = sorted(cases.glob("*/*/recording.json"))
    named = {
        path.parent: set(_named_answers(json.loads(path.read_text(encoding="utf-8"))))
        for path in recordings
        if path.parent.name in task_ids
    }
    return [path for path in recordings if path.parent.name not in task_ids] + sorted(
        path
        for path in cases.glob("*/*/answers/*.json")
        if path.stem not in named.get(path.parent.parent, set())
    )


class RecordingMismatchError(RuntimeError):
    """A replay asked for something its recording does not hold: re-record the task."""
