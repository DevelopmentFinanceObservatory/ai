"""The replay of recorded minimal-planner drafts (`evals/src/evals/planner_entry/replay_drafts.py`).

Each record replays through the eval's `minimal` entry with a scripted model, every
tool call and stated-scope read served from the record (`replay_drafts.ReplayedTools`).
No network.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from common.apis.errors import LiveApisError
from data_mcp.search.result import SEARCH_ENVELOPE_META_KEY
from evals.planner_entry import entry, minimal_entry, recordings, replay_drafts, run_types, validate
from harness.agents.host import switch_outcome
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.models.settings import AgentSettings
from harness.agents.planner import carried
from harness.agents.planner import run as agent
from harness.agents.planner.draft.model import InexpressibleError, Readings
from harness.agents.planner.draft.model import Step as DraftStep
from harness.agents.planner.draft.project import project
from harness.agents.planner.submit.chain import Proposal
from harness.pipeline.stated_scope import TextReading
from harness.pipeline.surface.tool_surface import FixtureSurface, ToolCallResult
from harness.plan.state.held_plan import load_plan
from harness.settings import Settings
from harness.wiring import build_planner

from ...support.agents.planner_entry import MALAWI, MALAWI_PROGRAM, base_program, run_minimal

pytestmark = pytest.mark.usefixtures("hydrogen_studio")

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


async def test_a_replay_skips_a_second_plan_call_the_planner_refused_unread(
    tmp_path: Path,
) -> None:
    task_id = "rank-top-five-donors-ethiopia"
    record = {
        "task": task_id,
        "schema": run_types.RECORD_SCHEMA,
        "arm": "baseline",
        "rep": 0,
        "output": {"drafts": [{"steps": []}, {"steps": []}]},
        "generations": [{"called": ["plan", "plan"]}],
    }
    (tmp_path / "records.jsonl").write_text(json.dumps(record) + "\n")

    rows = await replay_drafts.replay([tmp_path], recordings.CASES_DIR)

    assert [(row.call, row.stage) for row in rows] == [(0, "lower")]


# A record of the current schema keeps the planner's fields under their plain names;
# one of schema 7 as `minimal_*` under any arm; one of an earlier schema, under the arm
# it was written under.
@pytest.mark.parametrize(
    ("schema", "arm", "prefix"),
    [(run_types.RECORD_SCHEMA, "baseline", ""), (7, "baseline", "minimal_"), (5, "m0", "m0_")],
    ids=["current-schema", "schema-7-minimal-prefix", "schema-5-arm-prefix"],
)
async def test_a_replay_of_a_record_keeping_no_skill_call_stops_at_the_skill_read(
    tmp_path: Path, schema: int, arm: str, prefix: str
) -> None:
    """A record written before tool calls were kept holds no `get_skill` call's
    arguments or answer, so a draft sent once the skill was read is unreplayable, and
    the report asks for a corpus recorded anew."""
    record = {
        "task": MALAWI,
        "schema": schema,
        "arm": arm,
        "rep": 0,
        "output": {"drafts": [MALAWI_PROGRAM]},
        f"{prefix}generations": [{"called": ["get_skill"]}, {"called": ["plan"]}],
        f"{prefix}skill_reads": [{"skill_id": "oda-dac2a", "path": None, "offset": 0}],
    }
    (tmp_path / "records.jsonl").write_text(json.dumps(record) + "\n")

    rows = await replay_drafts.replay([tmp_path], recordings.CASES_DIR, arms=frozenset({arm}))

    assert [(row.call, row.stage) for row in rows] == [(0, "unreplayable")]
    assert replay_drafts.UNKEPT.format(drafts=1) in replay_drafts.report(rows)


# Drafts the minimal planner sent in live runs (`minimal_planner_drafts.json`). Each
# lowers to a plan admission admits only through the lowering rule its `covers`
# names; without that rule the lowering or admission refuses it.
RECORDED_DRAFTS = json.loads((FIXTURES / "agents" / "minimal_planner_drafts.json").read_text())


@pytest.mark.parametrize(
    "recorded",
    RECORDED_DRAFTS,
    ids=[f"{index}-{d['task']}" for index, d in enumerate(RECORDED_DRAFTS)],
)
async def test_a_recorded_draft_lowers_to_a_plan_admission_admits(recorded: dict[str, Any]) -> None:
    entry.quiet_logs()
    task = next(task for task in recordings.load_every_task() if task.id == recorded["task"])
    recording = recordings.load_recording(task.recording_id)
    record = {
        "task": task.id,
        "schema": run_types.RECORD_SCHEMA,
        "arm": "baseline",
        "output": {"drafts": [recorded["draft"]]},
    }
    projected: list[bool] = []

    async def translating(call: Any) -> dict[str, object]:
        # Every plan admitted states a program a redraft starts from, the user's
        # picks on its steps (`harness.agents.host.switch_outcome.program_of`).
        admitted = load_plan(call.state)
        assert admitted is not None
        projected.append(switch_outcome.program(admitted, call.state) is not None)
        return await replay_drafts.untranslated(call)

    rows = await replay_drafts.replay_record(task, record, recording, translate=translating)

    assert rows == [(0, "admission", ("ok",))]
    assert projected == [True]


async def test_a_replayed_change_removing_an_ask_goes_as_a_patch_of_the_prior_plan() -> None:
    """As the minimal planner sends it (`harness.agents.planner.run.on_record`)."""
    entry.quiet_logs()
    task_id = "amend-plan-comparison-uganda-health-education-aid"
    program = await base_program(task_id)
    program["removed_asks"] = [1]
    task = next(task for task in recordings.load_every_task() if task.id == task_id)
    recording = recordings.load_recording(task.recording_id)
    record = {
        "task": task_id,
        "schema": run_types.RECORD_SCHEMA,
        "arm": "baseline",
        "output": {"drafts": [program]},
    }

    rows = await replay_drafts.replay_record(task, record, recording)

    assert rows == [(0, "admission", ("ok",))]


# A read whose years Search settles (`harness.agents.planner.run.takes_searched_years`),
# and Search's answer stating the window, as a live run reads it.
_OPEN_READ = {
    "id": "oda",
    "op": "read",
    "measure": "official development assistance",
    "who": [{"name": "Malawi", "role": "recipient"}],
    "across": ["donor"],
    "from": "2015",
    "to": "latest",
}
_OPEN_READ_WINDOW = {
    "is_error": False,
    "meta": {
        SEARCH_ENVELOPE_META_KEY: {
            "kind": "resolution",
            "parts": [
                {
                    "status": "definite",
                    "spec": {
                        "definition": {
                            "identity": {
                                "requested_window": {
                                    "kind": "range",
                                    "start_year": 2015,
                                    "end_year": 2024,
                                }
                            }
                        },
                        "resolved": {},
                    },
                }
            ],
        }
    },
}


def _replayed_runs(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every run `replay_drafts.replay_record` makes from here on, as the entry
    ended it."""
    runs: list[Any] = []
    served = replay_drafts.minimal_entry

    async def kept(*args: Any, **kwargs: Any) -> Any:
        runs.append(await served(*args, **kwargs))
        return runs[-1]

    monkeypatch.setattr(replay_drafts, "minimal_entry", kept)
    return runs


def _answered_through_its_door(run: Any) -> None:
    """`run`, stopped by the replay in its first generation, answered the stop as a
    failure of the door it read through: its draft holds an answer, the run did not
    end on the planner's own fault (`agent.TOOL_FAILED`), and it ended in the
    generation it stopped in (`replay_drafts._Recorded.halted`)."""
    assert run.output["code"] != agent.TOOL_FAILED
    assert run.fields["proposals"][0] is not None
    assert len(run.fields["generations"]) == 1


@pytest.mark.parametrize(
    ("kept", "stage"),
    [
        ("as-recorded", "admission"),
        ("other-arguments", "diverged"),
        ("none", "unreplayable"),
        ("one-more", "diverged"),
    ],
)
async def test_a_replay_serves_each_tool_call_the_run_recorded_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kept: str, stage: str
) -> None:
    """A run keeps each tool call with its arguments and answer
    (`minimal_entry.ToolLog`), and the replay of its record answers the call with
    that answer: the read lowers with the years Search answered, as it did live. A
    call recorded with other arguments stops the draft as `diverged`, a record
    keeping no call stops it as `unreplayable`, which the pin does not count, and a
    record holding a call of the draft's generation the run did not make stops it as
    `diverged`; nothing is answered in the call's place. A stop reaches the planner as
    a final surface failure, so it never reads as a fault of the planner's own."""
    entry.quiet_logs()
    draft = {
        "steps": [_OPEN_READ, {"id": "top", "op": "top_n", "of": "oda", "by": "donor", "ask": [0]}]
    }
    part = carried.search_part(DraftStep.model_validate(_OPEN_READ))
    key = entry.surface_key("search", {"parts": [part]})

    def tools(surface: Any, recording: Mapping[str, Any]) -> Any:
        return entry.RecordedSurface({**recording["tools"], key: _OPEN_READ_WINDOW})

    run, _ = await run_minimal([[("plan", draft)]], tools=tools)
    (searched,) = [c for c in run.fields["tool_calls"] if c["tool"] == "search"]
    assert (searched["generation"], searched["arguments"]) == (1, {"parts": [part]})
    assert searched["answer"] == ToolCallResult.model_validate(_OPEN_READ_WINDOW).model_dump(
        mode="json"
    )
    assert run.fields["responses"][0] == [{"name": "plan", "args": draft}]
    calls = run.fields["tool_calls"]
    if kept == "other-arguments":
        calls = [{**searched, "arguments": {"parts": [{**part, "time": "2010 to 2024"}]}}]
    elif kept == "none":
        calls = []
    elif kept == "one-more":
        calls = [*calls, searched]
    record = {
        "task": MALAWI,
        "schema": run_types.RECORD_SCHEMA,
        "arm": "baseline",
        "rep": 0,
        "output": run.output,
        "responses": run.fields["responses"],
        "tool_calls": calls,
    }
    (tmp_path / "records.jsonl").write_text(json.dumps(record) + "\n")
    replayed = _replayed_runs(monkeypatch)

    rows = await replay_drafts.replay([tmp_path], recordings.CASES_DIR)

    assert [(row.call, row.stage) for row in rows] == [(0, stage)]
    if stage == "admission":
        assert rows[0].codes == (run.fields["proposals"][0].get("code") or "ok",)
    if kept in {"other-arguments", "none"}:
        _answered_through_its_door(replayed[0])
    assert replay_drafts.measured(rows).drafts == (0 if stage == "unreplayable" else 1)
    assert replay_drafts.UNKEPT.format(drafts=1) not in replay_drafts.report(rows)


# A task whose question is the user's words (`Task.user_message_searched`), so a `plan`
# call reads its stated scope.
_STATED = "share-g7-africa-of-g7-developing-inclusive"


async def _reference_program(task_id: str) -> dict[str, Any]:
    """The program the reference payload of `task_id` projects to."""
    task = next(task for task in recordings.load_tasks() if task.id == task_id)
    payload = validate.task_payloads(task)[0]
    admitted = await validate.accepted_run(task, recordings.load_recording(task.id), payload)
    draft = project(Proposal(**payload.body), Readings.from_state(admitted.state))
    return draft.model_dump(mode="json", by_alias=True, exclude_defaults=True)


async def _stated_scope_record(read: Any) -> tuple[Any, dict[str, Any]]:
    """`_STATED`'s entry on its reference program with `read` as the stated-scope
    reader, and the record a run writes of it."""
    entry.quiet_logs()
    task = next(task for task in recordings.load_every_task() if task.id == _STATED)
    recording = recordings.load_recording(task.recording_id)
    surface = entry.recorded_surface(recording, schemas=await validate.tool_schemas())
    model = validate.ScriptedModel([[("plan", await _reference_program(_STATED))]])
    settings = run_types.EntrySettings(client=model.client, stated_scope=read)
    run = await minimal_entry.minimal_entry(task, recording, surface, settings=settings)
    assert run.error is None, run.error
    record = {
        "task": _STATED,
        "schema": run_types.RECORD_SCHEMA,
        "arm": "baseline",
        "rep": 0,
        "output": run.output,
        "responses": run.fields["responses"],
        "tool_calls": run.fields["tool_calls"],
        "stated_scope": run.fields["stated_scope"],
    }
    return run, record


async def _unreadable(texts: Sequence[str]) -> Sequence[TextReading]:
    raise LiveApisError(status=400, code="query_invalid", retryable=False)


@pytest.mark.parametrize(
    ("kept", "stage"), [("as-recorded", "admission"), ("none", "unreplayable")]
)
async def test_a_replay_serves_each_stated_scope_read_the_run_recorded(
    monkeypatch: pytest.MonkeyPatch, kept: str, stage: str
) -> None:
    """A run keeps each read of its stated-scope reader as a call
    (`minimal_entry.ToolLog.reader`), and the replay answers the read as the record
    holds it, so admission answers the draft as it did live: here, refused on a read
    Search could not answer. A record holding no read stops the draft as
    `unreplayable`, the stop reaching the planner as a reader serving no read."""
    run, record = await _stated_scope_record(_unreadable)
    (read,) = [c for c in record["tool_calls"] if c["tool"] == "stated_scope"]
    assert read["raised"]["live_apis"] == {"status": 400, "code": "query_invalid"}
    live = run.fields["proposals"][0]["code"]
    assert live == "stated_scope_unreadable"
    if kept == "none":
        record["tool_calls"] = [c for c in record["tool_calls"] if c is not read]
    task = next(task for task in recordings.load_every_task() if task.id == _STATED)
    replayed = _replayed_runs(monkeypatch)

    rows = await replay_drafts.replay_record(
        task, record, recordings.load_recording(task.recording_id)
    )

    assert [stage_ for _, stage_, _ in rows] == [stage]
    if stage == "admission":
        assert rows[0][2] == (live,)
    else:
        _answered_through_its_door(replayed[0])


def test_every_reading_parameter_of_the_adapter_is_a_door_the_replay_replaces() -> None:
    """Each parameter of the adapter the server builds (`harness.wiring.build_planner`),
    and of the classes it passes the rest to, is a door (`minimal_entry.DOORS`) or reads
    nothing outside the run (`minimal_entry.NOT_DOORS`), so a parameter added is named
    in one of them."""
    served = type(
        build_planner(
            settings=Settings(), agent_settings=AgentSettings(), surface=FixtureSurface(schemas=[])
        )
    )
    named = {
        name
        for init in (
            cls.__init__
            for cls in served.__mro__
            if cls.__module__.startswith("harness.") and "__init__" in vars(cls)
        )
        for name, parameter in inspect.signature(init).parameters.items()
        if name != "self" and parameter.kind is not inspect.Parameter.VAR_KEYWORD
    }

    assert not minimal_entry.DOORS & minimal_entry.NOT_DOORS
    assert named == minimal_entry.DOORS | minimal_entry.NOT_DOORS


async def test_the_replay_passes_the_adapter_every_door(monkeypatch: pytest.MonkeyPatch) -> None:
    """The replay of a record whose run read its stated scope builds the adapter with
    each door (`minimal_entry.DOORS`) given."""
    _, record = await _stated_scope_record(_unreadable)
    built: list[dict[str, Any]] = []

    class Watched(PlannerAdapter):
        def __init__(self, **kwargs: Any) -> None:
            built.append(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(minimal_entry, "PlannerAdapter", Watched)
    task = next(task for task in recordings.load_every_task() if task.id == _STATED)

    await replay_drafts.replay_record(task, record, recordings.load_recording(task.recording_id))

    (kwargs,) = built
    assert {door for door in minimal_entry.DOORS if kwargs.get(door) is not None} == (
        minimal_entry.DOORS
    )


async def test_an_amendment_records_its_prior_plan_projected_as_the_served_run_projected_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`prior_projected` is read off the served run (`MinimalRun.replanned`):
    where the adapter cannot state the prior plan as a program, the record says so."""

    def inexpressible(prior: Any, state: Any) -> Any:
        raise InexpressibleError("held back for the test")

    monkeypatch.setattr(switch_outcome, "program_of", inexpressible)
    task_id = "amend-plan-comparison-uganda-health-education-aid"

    run, _ = await run_minimal([[("plan", await base_program(task_id))]], task_id=task_id)

    assert (run.fields["prior_projected"], run.fields["replanned"]) == (False, True)


def _replayed(*codes: str) -> list[Any]:
    return [
        replay_drafts.Replayed("t", "r", 0, call, "admission", (code,))
        for call, code in enumerate(codes)
    ]


@pytest.mark.parametrize(
    ("codes", "status"),
    [
        (("ok", "ok", "invalid_plan", "bad_year"), 0),
        (("ok", "ok", "ok", "bad_year"), 0),
        (("ok", "bad_year", "invalid_plan", "bad_year"), 1),
        (("ok", "ok", "invalid_plan", "invalid_plan"), 1),
        (("ok", "ok", "invalid_plan"), 2),
    ],
    ids=["as-pinned", "gain", "fewer-admitted", "more-invalid", "another-corpus"],
)
def test_a_replay_fails_only_on_a_regression_from_its_pin(
    codes: tuple[str, ...], status: int
) -> None:
    pin = replay_drafts.Pin(drafts=4, admitted=2, invalid_plan=1)

    assert replay_drafts.gate(_replayed(*codes), pin)[0] == status


async def test_an_ask_the_record_holds_no_arguments_for_stops_the_replay(
    tmp_path: Path,
) -> None:
    """A record written before asks were kept holds no `ask_user` call's arguments, so
    a draft sent from that generation on is `unreplayable`: the replay asks nothing
    in the call's place."""
    record = {
        "task": MALAWI,
        "schema": run_types.RECORD_SCHEMA,
        "arm": "baseline",
        "rep": 0,
        "output": {"drafts": [MALAWI_PROGRAM]},
        "generations": [{"called": ["ask_user"]}, {"called": ["plan"]}],
    }
    (tmp_path / "records.jsonl").write_text(json.dumps(record) + "\n")

    rows = await replay_drafts.replay([tmp_path], recordings.CASES_DIR)

    assert [(row.call, row.stage) for row in rows] == [(0, "unreplayable")]


async def test_the_replayed_model_answers_nothing_past_the_record() -> None:
    """A request past the record's last response stops the run, naming the
    generation: the replay answers nothing in the model's place."""
    model = replay_drafts._Recorded([])

    with pytest.raises(replay_drafts.ReplayStoppedError):
        async for _ in model._answer(0):
            pass
    assert model.past_end == 1


@pytest.mark.parametrize(
    ("recorded", "stage"),
    [
        ("LiveApisError: status=503\nan older traceback", "raised"),
        ("LiveApisError: status=500", "diverged"),
        (None, "diverged"),
    ],
    ids=["same-raise", "other-raise", "no-raise"],
)
async def test_a_run_a_raise_ended_keeps_its_rows(
    monkeypatch: pytest.MonkeyPatch, recorded: str | None, stage: str
) -> None:
    """A run that ended on a raise keeps the rows it reached, and the corpus goes on.
    The draft the raise cut off stops at `raised` where the record ended on the same
    raise, its type and first line, and at `diverged` where the record holds another
    raise or none."""
    task = next(task for task in recordings.load_every_task() if task.id == MALAWI)
    record = {
        "task": MALAWI,
        "schema": run_types.RECORD_SCHEMA,
        "arm": "baseline",
        "rep": 0,
        "output": {"drafts": [MALAWI_PROGRAM, MALAWI_PROGRAM]},
        "generations": [{"called": ["plan"]}, {"called": ["plan"]}],
        "error": recorded,
    }

    ended_run = SimpleNamespace(
        error="LiveApisError: status=503\ntraceback",
        output=record["output"],
        fields={"proposals": [{"outcome": "invalid_input", "code": "unknown_spec", "args": {}}]},
    )

    async def ended(*_: Any, **__: Any) -> Any:
        return ended_run

    monkeypatch.setattr(replay_drafts, "minimal_entry", ended)

    rows = await replay_drafts.replay_record(task, record, {})

    assert rows[0] == (0, "lower", ("unknown_spec",))
    assert [row[:2] for row in rows[1:]] == [(1, stage)]
    if stage == "raised":
        assert rows[1][2] == ("LiveApisError: status=503",)


def test_a_record_naming_more_plan_calls_than_drafts_ends_its_script() -> None:
    """A generation calling `plan` past the record's last draft ends the script there,
    so the drafts after it are `unreplayable`."""
    record = {
        "schema": run_types.RECORD_SCHEMA,
        "arm": "baseline",
        "output": {"drafts": [MALAWI_PROGRAM]},
        "generations": [{"called": ["plan"]}, {"called": ["plan"]}],
    }

    responses, unscripted = replay_drafts.script(record)

    assert (len(responses), unscripted) == (1, 1)
