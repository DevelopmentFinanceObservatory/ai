"""CI's share of the planner entry eval (`evals/src/evals/planner_entry`): its task set holds,
and its summary scores runs as its README says.

`validate.py` admits and translates each task's plans as the served planner does, over
the state its entry (`minimal_entry`) opens on the task's recording, with no model
call. So a change to the planner's rules, the planner brief or the orchestrator's
search storage that leaves a reference plan refused, a plan whose translation no
longer compiles, or a recording that no longer replays or lacks a first-year read or a
call the translation makes, fails here rather than in a paid run. No model, no
network.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import dataclasses
import datetime
import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import pytest
from common.materialisation.records.record_lookup import record_lookup_client
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from common.service.settings import Readers, readers
from evals.planner_entry import (
    decide,
    entry,
    graph_v2_fixture,
    house_policy,
    langfuse_store,
    minimal_entry,
    plan_calculations,
    refresh,
    request_edits,
    run,
    run_types,
    score_result,
    summarise,
    validate,
)
from evals.planner_entry import record as recorder
from evals.planner_entry import recordings as recordings_
from evals.planner_entry.recordings import CASES_DIR, EVAL_DIR
from evals.planner_entry.replay_drafts import UNTRANSLATED
from google.genai import Client, types
from harness.agents.planner import carried
from harness.agents.planner import run as minimal_agent
from harness.agents.planner.draft.model import Readings
from harness.agents.planner.draft.project import project
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import COMBINATION_OPTIONS
from harness.pipeline.surface.skills import GET_SKILL
from harness.pipeline.surface.tool_surface import ToolSurfaceUnavailableError
from harness.plan.model.requirements import EvidenceRequirement
from harness.plan.search.alternatives import SWITCHED
from harness.plan.search.answer import spec_block_view
from harness.plan.state.held_plan import load_plan
from harness.settings import ThinkingLevelName
from langfuse.api import DatasetItem, NotFoundError
from pydantic import ValidationError
from testkit.v2_contract import dataset_created, problem

_CALCULATIONS = {
    plan["plan"]: plan for plan in json.loads(plan_calculations.CALCULATIONS.read_text())
}


@pytest.mark.parametrize(
    "task",
    [pytest.param(task, id=task.id) for task in recordings_.load_tasks()],
)
async def test_every_task_validates(
    task: recordings_.Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each recorded plan has to compile, so a task dividing by `share_of` fails
    # where the share's denominator shows it does not hold a party its numerator
    # names (`share_part_outside_whole`). The calculations data-mcp's tests compile are
    # the reference plan's own: `just eval-planner-entry-calculations` writes them.
    entry.quiet_logs()
    accepted_run, runs = validate.accepted_run, []

    async def kept(*args: Any, **kwargs: Any) -> validate.Admitted:
        runs.append(await accepted_run(*args, **kwargs))
        return runs[-1]

    monkeypatch.setattr(validate, "accepted_run", kept)

    assert await validate.check_task(task) == []

    plan = load_plan(runs[0].state)
    assert plan is not None
    # As the file holds it, tuples as lists.
    compiled = json.loads(json.dumps(plan_calculations.calculations(task.id, plan)))
    assert compiled == _CALCULATIONS.get(task.id)


@pytest.fixture
def two_plans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], Path]:
    """`plan_calculations.main` over two tasks that calculate, writing to a file that holds
    text: the tasks' ids and the file. The second's translation searches, so its plan
    compiles over its recorded answers alone."""
    ids = ["aggregate-average-oda-kenya", "aggregate-two-donors-yearly"]
    tasks = [task for task in recordings_.load_tasks() if task.id in ids]
    written = tmp_path / "calculations.json"
    written.write_text("as committed")
    monkeypatch.setattr(plan_calculations, "load_tasks", lambda: tasks)
    monkeypatch.setattr(plan_calculations, "CALCULATIONS", written)
    return ids, written


@pytest.mark.usefixtures("native_readers")
async def test_the_calculations_are_written_when_every_plan_compiles(
    two_plans: tuple[list[str], Path],
) -> None:
    ids, written = two_plans

    await plan_calculations.main()

    assert json.loads(written.read_text()) == [_CALCULATIONS[each] for each in ids]


@pytest.mark.usefixtures("native_readers")
async def test_an_unset_setting_leaves_the_calculations_as_committed_and_is_named(
    two_plans: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    ids, written = two_plans
    monkeypatch.delenv("LIVE_REFRESH_PRINCIPAL")

    with pytest.raises(SystemExit) as refused:
        await plan_calculations.main()

    said = str(refused.value)
    assert "LIVE_REFRESH_PRINCIPAL must be set" in said
    assert ", ".join(ids) in said
    assert written.read_text() == "as committed"


@pytest.mark.usefixtures("native_readers")
async def test_one_plan_that_does_not_compile_leaves_the_calculations_as_committed(
    two_plans: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    (compiled, failing), written = two_plans
    load_recording = plan_calculations.load_recording

    def untranslated(task_id: str) -> dict[str, Any]:
        recording = load_recording(task_id)
        return {**recording, "translation": None} if task_id == failing else recording

    monkeypatch.setattr(plan_calculations, "load_recording", untranslated)

    with pytest.raises(SystemExit) as refused:
        await plan_calculations.main()

    said = str(refused.value)
    assert f"{failing}: no recording for" in said
    assert compiled not in said
    assert written.read_text() == "as committed"


def test_the_task_set_covers_every_kind() -> None:
    assert validate.coverage_faults(recordings_.load_tasks()) == []


@pytest.mark.parametrize(
    "reworded",
    [pytest.param(False, id="as-served"), pytest.param(True, id="other-words")],
)
async def test_each_amendment_task_hands_back_the_message_it_names(
    reworded: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The served planner, scripted to read each amendment task asking a new question
    as one, hands back the words of the message the task names in `new_question_in`.
    A planner handing back other words is reported on every such task."""
    entry.quiet_logs()
    tasks = [task for task in recordings_.load_amendment_tasks() if task.amendment.asks_new]
    assert any(len(task.amendment.accepted) > 1 for task in tasks)
    if reworded:
        handed_back = carried.handed_back

        def other_words(*args: Any) -> Any:
            words = handed_back(*args)
            return None if words is None else ("another question", words[1])

        monkeypatch.setattr(minimal_agent, "handed_back", other_words)

    faults = {}
    for task in tasks:
        if found := await validate.check_amendment(task):
            faults[task.id] = found

    assert sorted(faults) == (sorted(task.id for task in tasks) if reworded else []), faults


def test_validate_counts_the_amendment_tasks_it_checks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`validate.py --only` over amendment tasks alone counts them, the one that
    failed included."""
    failing = "amend-new-question-unstated-kenya"
    only = [failing, "amend-new-question-by-answer-malawi"]

    async def check(task: Any) -> list[str]:
        return ["boom"] if task.id == failing else []

    monkeypatch.setattr(validate, "check_amendment", check)

    assert validate.main(["--only", ",".join(only)]) == 1
    last = capsys.readouterr().out.splitlines()[-1]
    assert last == "2 tasks (2 amendments): 1 pass, 1 fail"


@pytest.mark.parametrize(
    "stated",
    [
        pytest.param([], id="an-empty-list"),
        pytest.param(["amendment", "amendment"], id="a-value-twice"),
        pytest.param("the brief", id="no-message"),
        pytest.param(["answer", "none"], id="an-answer-the-task-scripts-not"),
    ],
)
def test_an_amendment_names_only_messages_the_task_holds(stated: Any) -> None:
    task = next(
        task
        for task in recordings_.load_amendment_tasks()
        if task.amendment.asks_new and task.amendment.answer is None
    )
    stored = task.amendment.model_dump()

    with pytest.raises(ValidationError):
        recordings_.Amendment.model_validate({**stored, "new_question_in": stated})


@pytest.mark.parametrize(
    "broken",
    [
        pytest.param(False, id="as-stored"),
        pytest.param(True, id="answering-nothing"),
    ],
)
async def test_each_plan_change_task_holds_a_redraft_propose_plan_admits(broken: bool) -> None:
    """Each plan-change amendment carries a whole re-draft that `propose_plan` admits as
    a first draft of its base task, less the asks the change removes; a re-draft that
    accounts for no ask is reported on every task."""
    entry.quiet_logs()
    tasks = [task for task in recordings_.load_amendment_tasks() if not task.amendment.asks_new]
    assert len(tasks) >= 5
    if broken:
        tasks = [
            task.model_copy(
                update={
                    "amendment": task.amendment.model_copy(
                        update={
                            "reference_payload": {
                                **task.amendment.reference_payload,
                                "answered": [],
                            }
                        }
                    )
                }
            )
            for task in tasks
        ]

    faults = {task.id: found for task in tasks if (found := await validate.check_amendment(task))}

    assert sorted(faults) == (sorted(task.id for task in tasks) if broken else []), faults


def _search_reworded(task: Any) -> dict[str, Any]:
    searches = [search.model_dump() for search in task.searches]
    searches[0]["parts"][0]["variable"] += " (reworded)"
    return {"searches": searches}


def _ask_unanswered(task: Any) -> dict[str, Any]:
    return {"reference_payload": {**task.reference_payload, "answered": []}}


def _required_kind_unused(task: Any) -> dict[str, Any]:
    return {
        "required_kinds": [*task.required_kinds, "join"],
        "acceptable_kinds": [*task.acceptable_kinds, "join"],
    }


def _years_misdeclared(task: Any) -> dict[str, Any]:
    del task
    return {"period_reduction": "none"}


def _ask_unmarked(task: Any) -> dict[str, Any]:
    return {"asks": [ask.text for ask in task.asks]}


@pytest.mark.parametrize(
    ("change", "fault"),
    [
        (_search_reworded, "RecordingMismatchError"),
        pytest.param(_ask_unanswered, "not accepted"),
        (_required_kind_unused, "lacks required kinds ['join']"),
        pytest.param(
            _years_misdeclared, "period_reduction is none, but the plan's is across_years"
        ),
        pytest.param(_ask_unmarked, "not accepted: invalid_input/period_reduction_unstated"),
    ],
)
async def test_a_broken_task_is_reported(change: Any, fault: str) -> None:
    entry.quiet_logs()
    task = next(task for task in recordings_.load_tasks() if task.id == "aggregate-total-oda-kenya")

    broken = recordings_.Task.model_validate({**task.model_dump(), **change(task)})

    faults = await validate.check_task(broken)

    assert any(fault in line for line in faults), faults


def _task(task_id: str) -> Any:
    return next(task for task in recordings_.load_tasks() if task.id == task_id)


@pytest.mark.parametrize("own_asks", [True, False])
async def test_only_an_alternative_under_the_task_s_asks_counts_toward_its_kinds(
    own_asks: bool,
) -> None:
    # Uganda's combined reading sums each donor over the years with a rank, the task's
    # neighbour kind, and is admitted under an ask of its own. Under the task's asks
    # it would be a plan of the task, and its rank a kind the task does not accept.
    entry.quiet_logs()
    dump = _task("share-each-donor-of-uganda-oda").model_dump()
    if not own_asks:
        for alternative in dump["alternative_payloads"]:
            alternative["asks"] = None

    faults = await validate.check_task(recordings_.Task.model_validate(dump))

    kinds = [line for line in faults if "differ from those its plans use" in line]
    assert bool(kinds) is not own_asks, faults


async def test_a_plan_propose_plan_accepts_but_the_translation_refuses_is_reported() -> None:
    # GDP as a share of population: `propose_plan` admits it, and the compile refuses
    # dividing US dollars by a count with `share_of`. Both pins' blocks are exact, so
    # the translation needs no recorded call.
    entry.quiet_logs()
    task = _task("join-population-gdp-kenya")
    payload = copy.deepcopy(task.reference_payload)
    payload["evidence_requirements"][2] = {
        "kind": "share_of",
        "id": "table",
        "numerator": {"input_id": "gdp"},
        "denominator": {"input_id": "population"},
        "over": [],
    }
    broken = recordings_.Task.model_validate({**task.model_dump(), "reference_payload": payload})

    faults = await validate.check_task(broken)

    assert any(
        line.startswith("reference: translation requirement_needs_repair: share_units_differ@table")
        for line in faults
    ), faults


async def test_a_translation_reads_only_the_search_recorded_under_the_arguments_it_sends_now() -> (
    None
):
    # `growth-gdp-kenya` pins nothing, so `discover_source` searches. Its answer is the
    # orchestrator's recorded search, filed under whatever arguments discovery sent.
    entry.quiet_logs()
    task = _task("growth-gdp-kenya")
    recording = recordings_.load_recording(task.id)
    reference = validate.task_payloads(task)[0]
    schemas = await validate.tool_schemas()

    async def translate(held: dict[str, Any], payload: Any) -> tuple[list[str], Any]:
        calls = entry.TranslationCalls(held, schemas=schemas)
        run = await validate.accepted_run(task, recording, payload, calls)
        return validate.translation_faults(run, calls), calls

    unrecorded, calls = await translate({}, reference)
    (asked,) = calls.misses
    answer = {
        "is_error": False,
        "structured_content": {},
        "text": "",
        "meta": {SEARCH_ANSWER_META_KEY: recording["searches"][0]["answer"]},
    }
    held = {"calls": {asked: answer}}
    recorded, _ = await translate(held, reference)
    body = copy.deepcopy(dict(reference.body))
    body["evidence_requirements"][0]["measure"] = "gross domestic product"
    edited, calls = await translate(held, dataclasses.replace(reference, body=body))

    assert unrecorded == [f"no recording for {asked}"]
    assert asked.startswith("search ") and '"variable":"GDP"' in asked
    assert recorded == []
    assert len(edited) == 1 and '"variable":"gross domestic product"' in edited[0], edited
    assert calls.unasked() == [asked]


async def test_a_pin_over_other_years_is_moved_to_its_copy_over_the_requirements_period() -> None:
    # `rank-top-donors-malawi` pins a search answered over every year, for a
    # requirement over 1960 to 2025. `propose_plan` moves the pin to its copy over
    # those years only when it reads the identity the search recorded, as a studio
    # turn's conversation holds it; the translation then confirms the copy.
    entry.quiet_logs()
    task = _task("rank-top-donors-malawi")
    recording = recordings_.load_recording(task.id)
    reference = validate.task_payloads(task)[0]
    pinned = reference.body["evidence_requirements"][0]["source_spec_id"]
    calls = entry.TranslationCalls(
        recording.get("translation") or {}, schemas=await validate.tool_schemas()
    )

    run = await validate.accepted_run(task, recording, reference, calls)

    assert run.plan is not None
    (oda,) = (item for item in run.plan.evidence_requirements if item.id == "oda")
    assert oda.source_spec_id not in {None, pinned}
    assert validate.translation_faults(run, calls) == []


async def test_an_alternative_s_own_asks_never_reach_the_brief() -> None:
    # Uganda's combined reading is admitted under an ask of its own, since the task's
    # ask reads "in each year". The alternative is admitted first, so an ask merged
    # into the task in place would show in the reference's entry after it.
    entry.quiet_logs()
    task = _task("share-each-donor-of-uganda-oda")
    recording = recordings_.load_recording(task.recording_id)
    reference, alternative = validate.task_payloads(task)
    assert alternative.asks
    own = [ask.text for ask in alternative.asks]
    main = [ask.text for ask in task.asks]

    combined = await validate.accepted_run(task, recording, alternative)
    yearly = await validate.accepted_run(task, recording, reference)
    live = await validate.served_state(task, recording)

    assert combined.plan is not None and yearly.plan is not None
    assert all(text in json.dumps(combined.state) for text in own)
    for state in (yearly.state, live.state):
        shown = json.dumps(state)
        assert all(text in shown for text in main)
        assert not any(text in shown for text in own)
    assert [ask.text for ask in task.asks] == main


async def test_the_g7_share_s_whole_search_binds_compiles_with_no_added_sum() -> None:
    # Search answers G7 aid over every recipient with the recipients bound to the
    # developing countries' total, as DAC2a holds it, so `propose_plan` adds no sum
    # over the whole and the share reads its retrieval.
    entry.quiet_logs()
    task = _task("share-g7-africa-of-g7-total-aid")
    recording = recordings_.load_recording(task.id)
    reference = validate.task_payloads(task)[0]
    calls = entry.TranslationCalls(
        recording.get("translation") or {}, schemas=await validate.tool_schemas()
    )

    run = await validate.accepted_run(task, recording, reference, calls)

    assert validate.translation_faults(run, calls) == []
    plan = run.plan
    assert plan is not None
    assert plan.whole_sums == ()
    assert [r.id for r in plan.evidence_requirements] == [
        "g7_africa_aid",
        "g7_total_aid",
        "g7_africa_share",
    ]


class _LiveClient:
    """A data-mcp client whose every call `answer` answers, keeping what it was asked."""

    def __init__(self, answer: Callable[[], Any]) -> None:
        self.answer = answer
        self.asked: list[str] = []

    async def call_tool(self, name: str, arguments: dict[str, Any], **_: Any) -> Any:
        self.asked.append(entry.surface_key(name, arguments))
        return await self.answer()


def _searched(searched: dict[str, Any]) -> Callable[[], Any]:
    """A data-mcp `search` result carrying `searched`, a route 4 answer."""

    async def answer() -> Any:
        return SimpleNamespace(
            is_error=False,
            structured_content={},
            content=[],
            meta={SEARCH_ANSWER_META_KEY: searched},
        )

    return answer


async def _refused_for_now() -> Any:
    return SimpleNamespace(
        is_error=True,
        structured_content={"retry_mode": "retry_after_delay", "message": "busy"},
        content=[],
        meta=None,
    )


async def _cut() -> Any:
    raise ToolSurfaceUnavailableError("search timed out", retryable=True)


async def _broken() -> Any:
    raise RuntimeError("connection reset")


async def _stalled() -> Any:
    await asyncio.sleep(30)


async def test_a_search_that_ran_out_of_time_is_not_recorded() -> None:
    """Search answers such a part `no_data` with a refusal to retry, not as an error."""
    refusal = {"code": "timed_out", "action": "retry", "detail": "Try again."}
    client = _LiveClient(_searched({"parts": [{"status": "no_data", "refusal": refusal}]}))

    async def unasked(*_: Any) -> dict[str, Any]:
        raise AssertionError("dfo-apis was read for a refused part")

    resolver = recorder.RecordingResolver(client, live_apis=unasked)
    with pytest.raises(RuntimeError, match="refused for now"):
        await resolver(parts=[{"text": "aid to Kenya"}])
    assert resolver.calls == []


@pytest.fixture
def native_recorder(monkeypatch: pytest.MonkeyPatch) -> None:
    readers.set(Readers(native=True))
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "fixture")


# The wall bounds the whole entry, so only the stalled answer meets a short one.
# The others refuse at once, and a wall they could reach on a loaded machine
# would report the wall instead of their refusal.
@pytest.mark.parametrize(
    ("answer", "wall_s", "refusal"),
    [
        (_refused_for_now, 60.0, "refused for now"),
        (_cut, 60.0, "ToolSurfaceUnavailableError: search timed out"),
        (_broken, 60.0, "RuntimeError: connection reset"),
        (_stalled, 0.5, "ran past 0.5 s"),
    ],
)
@pytest.mark.usefixtures("native_recorder")
async def test_a_live_translation_that_cannot_be_replayed_is_not_recorded(
    answer: Callable[[], Any], wall_s: float, refusal: str
) -> None:
    entry.quiet_logs()
    task = _task("growth-gdp-kenya")
    # The translation's own answers left out, so its search goes to the live client.
    recording = {**recordings_.load_recording(task.id), "translation": {}}
    client = _LiveClient(answer)

    with pytest.raises(recorder.TranslationRecordError) as raised:
        await recorder._translation_calls(client, task, recording, wall_s=wall_s)

    assert raised.value.args[0].startswith("reference: ")
    assert refusal in raised.value.args[0]
    if answer is not _stalled:
        assert client.asked[0] in raised.value.args[0]


@pytest.mark.usefixtures("native_recorder")
async def test_a_live_translation_records_each_call_a_replay_reads() -> None:
    entry.quiet_logs()
    task = _task("growth-gdp-kenya")
    recording = {**recordings_.load_recording(task.id), "translation": {}}
    client = _LiveClient(_searched(recording["searches"][0]["answer"]))

    kept, read = await recorder._translation_calls(client, task, recording, wall_s=60.0)

    assert list(kept["calls"]) == client.asked
    assert kept["calls"][client.asked[0]]["meta"][SEARCH_ANSWER_META_KEY]["parts"]
    # The recording already holds every dfo-apis exchange the translation makes.
    assert read == {}


@pytest.mark.parametrize("refused", [False, True], ids=["answered", "refused-for-now"])
async def test_a_live_proposal_records_each_call_propose_plan_makes(refused: bool) -> None:
    # `propose_plan` admits the reference plan's `whole_of` through the route 5 edit
    # `compile_whole` posts. With that exchange left out of the recording, dfo-apis is
    # asked for it.
    entry.quiet_logs()
    task = _task("share-g7-africa-of-g7-total-aid")
    recording = recordings_.load_recording(task.id)
    wholes = {
        key: answer
        for key, answer in recording["tools"].items()
        if key.startswith(f"{entry.APIS_EXCHANGE} POST /v2/datasets ") and '"whole":{' in key
    }
    assert len(wholes) == 1
    ((whole, recorded),) = wholes.items()
    held = {
        **recording,
        "tools": {key: answer for key, answer in recording["tools"].items() if key != whole},
    }
    asked: list[str] = []

    async def apis(method: str, path: str, body: Any) -> dict[str, Any]:
        asked.append(key := entry.apis_key(method, path, body))
        if refused:
            # Route 5 refusing the whole for now, as an apis that did not answer does.
            return {"status": 503, "body": problem("upstream_unavailable")}
        return recording["tools"][key]

    client = _LiveClient(_refused_for_now)

    if refused:
        with pytest.raises(recorder.ProposalRecordError, match="refused for now"):
            await recorder._proposal_calls(client, task, held, wall_s=60.0, live_apis=apis)
        assert set(asked) == {whole}
        return
    added = await recorder._proposal_calls(client, task, held, wall_s=60.0, live_apis=apis)

    assert added[whole] == recorded
    assert asked.count(whole) == 1
    assert client.asked == []


def test_a_task_states_its_period_reduction_in_the_closed_vocabulary() -> None:
    task = next(task for task in recordings_.load_tasks() if task.id == "aggregate-total-oda-kenya")

    with pytest.raises(ValidationError) as refused:
        recordings_.Task.model_validate({**task.model_dump(), "period_reduction": "one_year"})
    with pytest.raises(ValidationError) as missing:
        recordings_.Task.model_validate(task.model_dump(exclude={"period_reduction"}))

    assert [error["type"] for error in refused.value.errors()] == ["enum"]
    assert [error["type"] for error in missing.value.errors()] == ["missing"]


def _tamper_answer(case: Path, name: str) -> None:
    path = case / "answers" / f"{name}.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**stored, "answer": {"edited": True}}), encoding="utf-8")


def _drop_answer(case: Path, name: str) -> None:
    (case / "answers" / f"{name}.json").unlink()


@pytest.mark.parametrize(
    ("change", "fault"),
    [(_tamper_answer, "does not match its content"), (_drop_answer, "is not in answers/")],
)
def test_a_recording_refuses_an_answer_it_cannot_vouch_for(
    tmp_path: Path, change: Any, fault: str
) -> None:
    task_id = "series-gdp-ghana"
    recordings_.save_recording(task_id, recordings_.load_recording(task_id), tmp_path)
    name = json.loads(recordings_.recording_path(task_id, tmp_path).read_text())["answers"][0]

    change(recordings_.case_dir(task_id, tmp_path), name)

    with pytest.raises(recordings_.RecordingMismatchError, match=fault):
        recordings_.load_recording(task_id, tmp_path)


def test_stray_recordings_name_files_no_task_uses(tmp_path: Path) -> None:
    task_id = "series-gdp-ghana"
    recordings_.save_recording(task_id, recordings_.load_recording(task_id), tmp_path)
    kept = recordings_.case_dir(task_id, tmp_path)
    # A removed task's case: its recording and answers, with no task to read them.
    source = recordings_.case_dir("aggregate-total-oda-kenya")
    removed = tmp_path / source.parent.name / "removed-task"
    removed.mkdir(parents=True)
    shutil.copy(source / "recording.json", removed)
    shutil.copytree(source / "answers", removed / "answers")
    # What a re-record leaves: an answer the kept recording no longer names.
    leftover = kept / "answers" / "0000000000000000.json"
    leftover.write_text("{}", encoding="utf-8")
    named = set(json.loads((kept / "recording.json").read_text())["answers"])
    removed_answers = sorted((removed / "answers").glob("*.json"))
    assert named & {path.stem for path in removed_answers}

    stray = recordings_.stray_recordings({task_id}, tmp_path)

    assert stray == [removed / "recording.json", *sorted([*removed_answers, leftover])]
    assert not {kept / "answers" / f"{name}.json" for name in named} & set(stray)


def test_a_translation_answer_is_stored_in_each_case_and_read_back(tmp_path: Path) -> None:
    call = 'search {"parts":[{"variable":"GDP"}]}'
    answer = {"is_error": False, "structured_content": {}, "text": "", "meta": {"envelope": 1}}
    node = {"ref": "CRSPurposeCode999", "status": "not_held"}
    translation = {
        "calls": {call: answer},
        "resolved": {"Kenya": None},
        "nodes": {"CRSPurposeCode999": node},
    }
    task_ids = ("series-gdp-ghana", "aggregate-total-oda-kenya")
    for task_id in task_ids:
        recorded = {**recordings_.load_recording(task_id), "translation": translation}
        recordings_.save_recording(task_id, recorded, tmp_path)

    body = json.loads(recordings_.recording_path(task_ids[0], tmp_path).read_text())

    name = recordings_.answer_id(call, answer)
    assert body["translation"] == {
        "answers": [name],
        "resolved": {"Kenya": None},
        "nodes": {"CRSPurposeCode999": node},
    }
    for task_id in task_ids:
        assert (recordings_.case_dir(task_id, tmp_path) / "answers" / f"{name}.json").exists()
        assert recordings_.load_recording(task_id, tmp_path)["translation"] == translation
    assert recordings_.stray_recordings(set(task_ids), tmp_path) == []


def _rewrite(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    body = json.loads(path.read_text(encoding="utf-8"))
    change(body)
    path.write_text(json.dumps(body), encoding="utf-8")


_HEALTH = "share_of/share-health-oda-kenya"
_HEALTH_AMENDMENT = f"{_HEALTH}/amendments/amend-new-question-share-health-kenya"


@pytest.mark.parametrize(
    ("plant", "faulted"),
    [
        (
            lambda cases: _rewrite(
                cases / _HEALTH / "task.json", lambda body: body.update(id="other")
            ),
            f"{_HEALTH}/task.json",
        ),
        (
            lambda cases: (cases / _HEALTH).rename(cases / "rank" / "share-health-oda-kenya"),
            "rank/share-health-oda-kenya/task.json",
        ),
        (
            lambda cases: _rewrite(
                cases / _HEALTH / "recording.json", lambda body: body.update(task="other")
            ),
            f"{_HEALTH}/recording.json",
        ),
        (
            lambda cases: _rewrite(
                cases / _HEALTH / "reference.json", lambda body: body.update(task_id="other")
            ),
            f"{_HEALTH}/reference.json",
        ),
        (
            lambda cases: _rewrite(
                cases / _HEALTH_AMENDMENT / "amendment.json",
                lambda body: body["amendment"].update(base="other"),
            ),
            f"{_HEALTH_AMENDMENT}/amendment.json",
        ),
        (
            lambda cases: _rewrite(
                cases / _HEALTH_AMENDMENT / "amendment.json", lambda body: body.update(id="other")
            ),
            f"{_HEALTH_AMENDMENT}/amendment.json",
        ),
        (
            lambda cases: (cases / _HEALTH / "answers" / "extra.json").rename(
                cases / _HEALTH / "extra.json"
            ),
            f"{_HEALTH}/extra.json",
        ),
    ],
    ids=[
        "task-id",
        "task-kind",
        "recording-task",
        "reference-task",
        "amendment-base",
        "amendment-id",
        "file-outside-the-layout",
    ],
)
def test_the_case_layout_refuses_a_misfiled_case(
    tmp_path: Path, plant: Callable[[Path], None], faulted: str
) -> None:
    shutil.copytree(CASES_DIR / _HEALTH, tmp_path / _HEALTH)
    (tmp_path / "rank").mkdir()
    (tmp_path / _HEALTH / "answers" / "extra.json").write_text("{}", encoding="utf-8")
    # A file browser's litter, which the layout leaves alone.
    (tmp_path / _HEALTH / ".DS_Store").write_bytes(b"")
    assert validate.layout_faults(tmp_path) == []

    plant(tmp_path)

    (fault,) = validate.layout_faults(tmp_path)
    assert fault.startswith(f"{faulted} ")


class _StalledModel(validate.ScriptedModel):
    """A model whose every generation is sent and never answers."""

    async def open(self, *, model: str, contents: Any, config: Any = None) -> Any:
        await super().open(model=model, contents=contents, config=config)
        await asyncio.Event().wait()


_SCRIPTED = (
    validate.SCRIPTED_USAGE.prompt_token_count,
    validate.SCRIPTED_USAGE.cached_content_token_count,
    validate.SCRIPTED_USAGE.candidates_token_count,
    validate.SCRIPTED_USAGE.thoughts_token_count,
)
_UNKNOWN = (None, None, None, None)


async def _program(task: Any, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """`payload`, the task's reference payload by default, as a program of the served
    planner (`harness.agents.planner.draft.project.project`), over the readings the task's entry
    opens on."""
    served = await validate.served_state(task, recordings_.load_recording(task.recording_id))
    proposal = Proposal(**(payload if payload is not None else task.reference_payload))
    return project(proposal, Readings.from_state(served.state)).model_dump(
        mode="json", by_alias=True, exclude_defaults=True
    )


def _entry_record(task: Any, found: Any) -> dict[str, Any]:
    """The record of the served entry's run `found` of `task`."""
    return run_types.entry_record(
        task=task,
        run=found,
        arm="a",
        rep=1,
        model="m",
        revision="r",
        experiment="e",
        treatment=_TREATMENT,
    )


async def _served(
    task: Any,
    script: list[list[tuple[str, dict[str, Any]]]],
    *,
    model_type: type[Any] = validate.ScriptedModel,
    timeout_s: float = 60.0,
    translated: bool = True,
) -> tuple[dict[str, Any], Any]:
    """The record of the served planner's entry of `task` on `script`, and the scripted
    model. Unless `translated`, the surface holds none of the recording's translation
    calls."""
    recording = recordings_.load_recording(task.recording_id)
    held = recording if translated else {**recording, "translation": None}
    model = model_type(script)
    found = await minimal_entry.minimal_entry(
        task,
        recording,
        entry.recorded_surface(held, schemas=await validate.tool_schemas()),
        settings=run_types.EntrySettings(client=model.client, timeout_s=timeout_s),
    )
    return _entry_record(task, found), model


async def test_an_entry_over_a_recorded_surface_serves_its_dfo_apis_exchanges() -> None:
    """The dfo-apis client installed during the entry answers from the recording's
    dfo-apis exchanges, and the client installed before the entry stands after it. The
    refusal names no step, so the entry translates its draft a second time, to offer it."""
    entry.quiet_logs()
    task = _task("series-gdp-ghana")
    recording = recordings_.load_recording(task.recording_id)
    whole = {"base": "spec_" + "a" * 32, "whole": {"axis": "donor"}}
    created = dataset_created(
        "spec_" + "b" * 32,
        whole={
            "axis": "donor",
            "kind": "sum_of_members",
            "option": {"id": "donor:every", "label": "every donor"},
        },
    )
    minted = created.json()
    exchange = {"status": 201, "location": created.headers["location"], "body": minted}
    held = {
        **recording,
        "tools": {
            **recording["tools"],
            entry.apis_key("POST", "/v2/datasets", whole): exchange,
        },
    }
    surface = entry.recorded_surface(held, schemas=await validate.tool_schemas())
    served: list[Any] = []

    async def translate(call: Any) -> dict[str, object]:
        del call
        client = record_lookup_client()
        assert client is not None
        served.append(await client.post_dataset_whole(base=whole["base"], whole=whole["whole"]))
        return dict(UNTRANSLATED)

    model = validate.ScriptedModel([[("plan", await _program(task))]])
    await minimal_entry.minimal_entry(
        task,
        held,
        surface,
        settings=run_types.EntrySettings(client=model.client, timeout_s=60.0),
        translate=translate,
    )

    assert served == [minted, minted]
    assert surface.tools.misses == []
    assert record_lookup_client() is None


# The stalled case waits out a one-second run limit. The scripted cases finish in a tenth
# of a second, and their limit is one a loaded runner cannot reach. Allowed one model call,
# the entry sends a program with no steps, and the turn budget answers the next call itself.
_SCRIPTED_LIMIT_S = 60.0
_STALLED_LIMIT_S = 1.0


@pytest.mark.parametrize(
    ("calls_max", "model_type", "script", "stop", "closed", "usage", "timeout_s"),
    [
        ("30", validate.ScriptedModel, ["plan"], "accepted", None, [_SCRIPTED], _SCRIPTED_LIMIT_S),
        (
            "1",
            validate.ScriptedModel,
            ["empty plan", "plan"],
            "turn_model_calls_spent",
            "turn_model_calls_spent",
            [_SCRIPTED],
            _SCRIPTED_LIMIT_S,
        ),
        ("30", _StalledModel, ["plan"], "timeout", None, [_UNKNOWN], _STALLED_LIMIT_S),
    ],
)
async def test_a_record_counts_each_model_call_and_keeps_the_entrys_stop_code(
    monkeypatch: pytest.MonkeyPatch,
    calls_max: str,
    model_type: type[Any],
    script: list[str],
    stop: str,
    closed: str | None,
    usage: list[tuple[int | None, ...]],
    timeout_s: float,
) -> None:
    monkeypatch.setenv("TURN_MODEL_CALLS_MAX", calls_max)
    entry.quiet_logs()
    task = _task("series-gdp-ghana")
    programs = {"plan": await _program(task), "empty plan": {"steps": []}}

    record, model = await _served(
        task,
        [[("plan", programs[name])] for name in script],
        model_type=model_type,
        timeout_s=timeout_s,
    )

    assert (record["stop_reason"], record["budget_closed"]) == (stop, closed)
    assert len(model.requests) == len(usage)
    assert [
        (
            call["prompt_tokens"],
            call["cached_tokens"],
            call["output_tokens"],
            call["thinking_tokens"],
        )
        for call in record["calls"]
    ] == usage


_PLAIN = "aggregate-total-oda-kenya"
# Its first proposal is refused with `combination_unasked`.
_REFUSAL = "sum-net-flows-aid-debt-ghana"
_COMBINATION_ASK = (
    "ask_user",
    {
        "questions": [
            {
                "question": "Add these?",
                "options": [{"label": option["label"]} for option in COMBINATION_OPTIONS],
            }
        ]
    },
)


# A script step names the task's reference program ("plan"), or holds a call.
@pytest.mark.parametrize(
    ("task_id", "script", "stop", "first"),
    [
        # Two programs in one response: the first records the plan, the second is
        # refused unread.
        (_PLAIN, [["plan", "plan"]], "accepted", "ok"),
        (_REFUSAL, [["plan"], [_COMBINATION_ASK]], "asked_user", "refused"),
    ],
)
async def test_a_record_credits_the_program_that_recorded_the_plan_and_an_ask_left_awaiting(
    task_id: str, script: list[list[Any]], stop: str, first: str
) -> None:
    entry.quiet_logs()
    task = _task(task_id)
    program = await _program(task)

    record, _ = await _served(
        task, [[("plan", program) if call == "plan" else call for call in step] for step in script]
    )

    assert (record["stop_reason"], record["first_proposal"]["outcome"]) == (stop, first)


def _summing_years(payload: dict[str, Any]) -> dict[str, Any]:
    """`payload` with every `aggregate` leaving `period` out of its `group_by`."""
    requirements = [
        {**requirement, "group_by": ["entity"]}
        if requirement["kind"] == "aggregate"
        else requirement
        for requirement in payload["evidence_requirements"]
    ]
    return {**payload, "evidence_requirements": requirements}


_COVERAGE_BRIEF = "aggregate-total-education-oda-kenya-coverage-brief"


# Each task's reference program, sent after the same program summing its years when
# `summed_first`. The cases give the asks the plan holds as marked, what the record
# says of the first program, and what it says of the accepted plan's years. A record
# stripped of the period-reduction fields and the plan's marks reads the same, from the
# task's marks.
@pytest.mark.parametrize(
    ("task_id", "summed_first", "marked", "first_code", "reductions", "reduction"),
    [
        (
            "aggregate-total-oda-kenya",
            False,
            [0],
            None,
            [{"step": "total", "start": 2015, "end": 2022, "refused": False}],
            "across_years",
        ),
        ("rank-top-donors-malawi", False, [], None, [], "none"),
        (_COVERAGE_BRIEF, True, [], "period_reduction_unstated", [], "none"),
    ],
)
async def test_a_record_says_what_the_accepted_plan_does_with_its_years(
    task_id: str,
    summed_first: bool,
    marked: list[int],
    first_code: str | None,
    reductions: list[dict[str, Any]],
    reduction: str,
) -> None:
    entry.quiet_logs()
    task = _task(task_id)
    payloads = [_summing_years(task.reference_payload)] if summed_first else []
    payloads.append(dict(task.reference_payload))
    programs = [await _program(task, payload) for payload in payloads]

    record, _ = await _served(task, [[("plan", program)] for program in programs])

    assert record["stop_reason"] == "accepted"
    assert record["plan"]["asks_across_years"] == marked
    assert record["first_proposal"]["code"] == first_code
    assert record["period_reductions"] == reductions
    assert record["period_reduction"] == reduction
    assert run_types.record_period_reduction(_before_the_mark(record), task) == reduction


async def test_a_raise_in_the_planner_ends_the_entry_with_its_own_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry.quiet_logs()
    task = _task(_PLAIN)
    program = await _program(task)

    async def raising(self: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the planner's own fault")

    monkeypatch.setattr(minimal_entry.PlannerAdapter, "__call__", raising)

    record, _ = await _served(task, [[("plan", program)]])

    assert record["error"].startswith("RuntimeError: the planner's own fault"), record["error"]
    assert record["stop_reason"] == "error"


# A plain task, accepted on its first program.
async def test_a_scripted_entry_records_an_accepted_plan_and_each_model_call() -> None:
    entry.quiet_logs()
    task = _task(_PLAIN)

    record, _ = await _served(task, [[("plan", await _program(task))]])

    assert record["stop_reason"] == "accepted"
    assert len(record["calls"]) == 1
    # Every arm states how its first program landed, so a refusal task is scored on it.
    assert (record["first_refusal"], record["first_outcome"]) == (None, "ok")
    assert record["faults"] == {}


def _share_of_differing_units(task: Any) -> dict[str, Any]:
    """`task`'s reference payload dividing GDP by population with `share_of`, which
    admission admits and the compile refuses (`share_units_differ`)."""
    payload = copy.deepcopy(task.reference_payload)
    payload["evidence_requirements"][2] = {
        "kind": "share_of",
        "id": "table",
        "numerator": {"input_id": "gdp"},
        "denominator": {"input_id": "population"},
        "over": [],
    }
    return payload


# The served planner's entry, its plan translated over the recording: the reference
# plan compiles. Admission admits a plan the compile refuses, and one whose
# translation the recording holds no call for, and each is answered to the model as a
# problem, so a script that sends nothing more ends with no plan, and says nothing of
# whether it compiled.
@pytest.mark.parametrize(
    ("task_id", "payload_of", "translated", "stop", "compiled"),
    [
        pytest.param(_PLAIN, None, True, "accepted", True),
        ("join-population-gdp-kenya", _share_of_differing_units, True, "no_call", None),
        pytest.param(
            "aggregate-peak-year-oda-kenya",
            None,
            False,
            "no_call",
            None,
            # Its /v2 pin needs no translation search, so the plan compiles.
            marks=pytest.mark.xfail(
                strict=True, reason="the task's translation makes no call the recording lacks"
            ),
        ),
    ],
    ids=["compiles", "compile-refuses", "unrecorded"],
)
async def test_the_served_entry_translates_its_plan_over_the_recording(
    task_id: str,
    payload_of: Callable[[Any], dict[str, Any]] | None,
    translated: bool,
    stop: str,
    compiled: bool | None,
) -> None:
    entry.quiet_logs()
    task = _task(task_id)
    payload = payload_of(task) if payload_of is not None else dict(task.reference_payload)

    found, _ = await _served(
        task, [[("plan", await _program(task, payload))]], translated=translated
    )

    assert (found["stop_reason"], found["compiled"]) == (stop, compiled)
    assert found["first_outcome"] == "ok"
    if stop == "accepted":
        assert found["plan"]["workflow"] is not None
        assert found["translation_s"] is not None


def test_an_arms_own_fields_may_not_reuse_a_field_every_record_holds() -> None:
    run = run_types.EntryRun(
        inputs="",
        stop_reason="accepted",
        error=None,
        accepted=True,
        output={},
        calls=[],
        wall_s=1.0,
        plan_calls=1,
        first_refusal=None,
        first_outcome=None,
        fields={"compiled": True},
    )

    with pytest.raises(ValueError, match="compiled"):
        run_types.entry_record(
            task=_task(_PLAIN),
            run=run,
            arm="a",
            rep=1,
            model="m",
            revision="r",
            experiment="e",
            treatment=_TREATMENT,
        )


class _ProposingEachTasksPlan(validate.ScriptedModel):
    """Answers each request with the reference program of the task whose brief it
    carries."""

    def __init__(self, programs: dict[str, dict[str, Any]]) -> None:
        super().__init__()
        self.programs = programs

    async def _answer(self, index: int) -> Any:
        shown = json.dumps(
            [content.model_dump(mode="json") for content in self.requests[index].contents]
        )
        (program,) = [p for brief, p in self.programs.items() if json.dumps(brief)[1:-1] in shown]
        self.script = [[("plan", program)]] * (index + 1)
        async for chunk in super()._answer(index):
            yield chunk


async def _matches_when_a_workflow_compiled(task: Any, run: Any) -> Any:
    """A stand-in result scorer: the run matches when it compiled a workflow."""
    del task
    compiled = run.plan is not None and run.plan.get("workflow") is not None
    return score_result.ResultMatch(
        score_result.Verdict.MATCH if compiled else score_result.Verdict.MISMATCH
    )


# Six tasks, each arm sending every task's reference program. Broken, the arm loses
# every task on both shape-free outcomes, more than the triggers' net margin, which fires
# them; intact, it loses none.
@pytest.mark.parametrize("broken", [False, True], ids=["intact", "broken"])
async def test_a_broken_arm_fails_the_shape_free_triggers(
    broken: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry.quiet_logs()
    tasks = [
        _task(t)
        for t in (
            _PLAIN,
            "series-gdp-ghana",
            "rank-top-donors-malawi",
            "aggregate-average-gdp-ghana",
            "aggregate-average-oda-kenya",
            "aggregate-combined-oda-kenya-uganda",
        )
    ]
    model = _ProposingEachTasksPlan({task.brief: await _program(task) for task in tasks})
    monkeypatch.setattr(minimal_entry, "live_client", lambda: model.client)
    args = argparse.Namespace(out=tmp_path, run_timeout=60.0, concurrency=1, reps=1, passes=1)

    errors = await run.run_all(
        args,
        tasks,
        ["baseline-replica", "baseline"],
        broken_arm="baseline-replica" if broken else None,
        scorer=_matches_when_a_workflow_compiled,
    )
    records = summarise.read_records([tmp_path / "records.jsonl"])
    _report, machine = summarise.build_report(
        records, tasks, arm="baseline-replica", baseline="baseline"
    )

    assert errors == 0
    assert len({json.dumps(r["treatment"], sort_keys=True) for r in records}) == 1
    treatment = records[0]["treatment"]
    assert {
        key: treatment[key] for key in ("surface", "recordings", "stale_recordings", "day")
    } == {
        "surface": "recorded",
        "recordings": None,
        "stale_recordings": False,
        "day": datetime.datetime.now(datetime.UTC).date().isoformat(),
    }
    assert (treatment["model"], treatment["run_timeout_s"]) == (records[0]["model"], 60.0)
    assert treatment["revision"] == records[0]["revision"]
    assert treatment["planner_thinking_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert all(r["plan_calls"] == len(r["proposals"]) for r in records)
    assert {r["arm"]: r["compiled"] for r in records if r["arm"] == "baseline"} == {
        "baseline": True
    }
    fired = {row["trigger"].split(":")[0]: row["fired"] for row in machine["triggers"]}
    assert (fired["Compiled"], fired["Result match"]) == (broken, broken)
    assert machine["arms"]["baseline-replica"]["compiled"] == (0 if broken else 6)
    assert machine["paired"]["Result match"]["worse"] == (6 if broken else 0)


# The first and third rows of each pair are the spread of a baseline run against itself
# (4 tasks lost and 1 gained; 2 runs closed against 1), which no trigger may fire on.
@pytest.mark.parametrize(
    ("lost", "gained", "arm_closed", "baseline_closed", "cases_fire", "budget_fires"),
    [
        (4, 1, 0, 0, False, False),
        (7, 1, 0, 0, True, False),
        (0, 0, 2, 1, False, False),
        (0, 0, 4, 1, False, True),
    ],
    ids=["a-a-cases", "cases-lost", "a-a-closed", "closed"],
)
def test_the_triggers_sit_above_the_spread_of_a_baseline_against_itself(
    lost: int,
    gained: int,
    arm_closed: int,
    baseline_closed: int,
    cases_fire: bool,
    budget_fires: bool,
) -> None:
    task = _task(_PLAIN)
    # One run per task: the arm loses the first `lost` tasks and gains the next `gained`,
    # and passes the last, with the baseline. The closed runs are further repetitions
    # of that last task.
    outcomes = [(False, True)] * lost + [(True, False)] * gained + [(True, True)]
    records = [
        {**_record(name, f"t{index}", 1, kinds=["dataset"]), "compiled": compiled}
        for index, pair in enumerate(outcomes)
        for name, compiled in zip(("arm", "baseline"), pair, strict=True)
    ]
    for name, closed in (("arm", arm_closed), ("baseline", baseline_closed)):
        records += [
            _record(
                name,
                f"t{len(outcomes) - 1}",
                rep,
                kinds=["dataset"],
                stop="turn_model_time_spent",
                finished=False,
                closed="turn_model_time_spent",
            )
            for rep in range(2, 2 + closed)
        ]
    runs: dict[str, list[summarise.Run]] = {"arm": [], "baseline": []}
    for record in records:
        runs[record["arm"]].append(summarise.reduce_run(record, task))

    fired = {
        row[0].split(" ")[0].rstrip(":"): row[1]
        for row in summarise.triggers(runs["arm"], runs["baseline"], None)
    }

    assert fired["Compiled"] == cases_fire
    assert fired["More"] == budget_fires


def test_an_arm_making_no_proposals_pairs_only_on_shape_free_outcomes() -> None:
    task = _task(_PLAIN)
    records = []
    for rep in (1, 2):
        records.append(
            {**_record("baseline", task.id, rep, kinds=["aggregate", "dataset"]), "compiled": True}
        )
        drafted = _record("drafted", task.id, rep, kinds=[], stop="accepted")
        for name in ("proposals", "first_proposal", "plan_kinds", "plan"):
            del drafted[name]
        records.append({**drafted, "compiled": True})

    _report, machine = summarise.build_report(records, [task], arm="drafted", baseline="baseline")

    assert sorted(machine["paired"]) == [
        "Compiled",
        "Generations per entry",
        "Input tokens",
        "Output tokens",
        "Thinking tokens",
        "Wall s",
    ]
    assert machine["arms"]["drafted"]["years_accepted"] == 0
    assert machine["arms"]["drafted"]["scored_runs"] == 0


def _describe_plan(request: Any) -> None:
    """An edit that describes `plan`'s declaration as `edited`."""
    request.declarations["plan"].description = "edited"


def _plan_description(request: Any) -> str | None:
    return request.declarations["plan"].description


async def _probed(task: Any, script: list[Any], *, edits: tuple[Any, ...] = ()) -> Any:
    """The served entry's run of `task` on `script`, its requests probed, the scripted
    model beside it."""
    model = validate.ScriptedModel(script)
    recording = recordings_.load_recording(task.recording_id)
    found = await minimal_entry.minimal_entry(
        task,
        recording,
        entry.recorded_surface(recording, schemas=await validate.tool_schemas()),
        settings=run_types.EntrySettings(client=model.client, edits=edits, timeout_s=60.0),
    )
    return found, model


async def test_a_request_sends_the_instruction_as_a_string_and_every_declaration_in_one_tool() -> (
    None
):
    """The planner's request reaches the eval's probe with the instruction as a
    string and every declaration in one `Tool`
    (`harness.agents.models.gemini_wire.in_canonical_form`), so `ModelRequest` reads the
    instruction and every declaration from it."""
    entry.quiet_logs()
    task = _task(_PLAIN)

    _found, model = await _probed(task, [[("plan", await _program(task))]])
    (request, *_) = model.requests

    assert isinstance(request.config.system_instruction, str)
    assert len(request.config.tools or []) == 1
    assert request.system_text
    assert "plan" in request.declarations


@pytest.mark.parametrize("edits", [(), (_describe_plan,)], ids=["baseline", "edited"])
async def test_an_arms_edit_reaches_the_model_and_the_probe_notes_each_request_sent(
    edits: tuple[Any, ...],
) -> None:
    entry.quiet_logs()
    task = _task(_REFUSAL)

    found, model = await _probed(task, [[("plan", await _program(task))]], edits=edits)

    assert len(model.requests) == len(found.calls) == 3
    described = [_plan_description(request) for request in model.requests]
    assert (described == ["edited"] * 3) == bool(edits)


_USAGE = types.GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=2)


async def _sent_stream(send: str) -> Any:
    """The chunks one send streams. `answer` streams two chunks, each with usage. `cut`
    streams one without usage, then one its reader never takes. `stall` streams
    none before its reader gives up."""
    if send == "stall":
        await asyncio.Event().wait()
    yield types.GenerateContentResponse(usage_metadata=_USAGE if send == "answer" else None)
    yield types.GenerateContentResponse(usage_metadata=_USAGE)


async def _probed_calls(sends: list[str]) -> tuple[list[bool], int]:
    """What a `Probe` makes of `sends`, read as the planner's model reads its client: a
    stall cut by the first-chunk bound, a call cut by a bound after one chunk, and
    `next_request` for the entry's next request. It returns whether each call's usage is known, and the
    number of requests sent."""
    probe = request_edits.Probe()
    client = Client(api_key="scripted")
    sent = iter(send for send in sends if send != "next_request")

    async def open_stream(*, model: str, contents: Any, config: Any = None) -> Any:
        del model, contents, config
        return _sent_stream(next(sent))

    client.aio.models.generate_content_stream = open_stream  # ty: ignore[invalid-assignment]
    models = probe.client(client).aio.models
    for send in sends:
        if send == "next_request":
            probe.next_request()
            continue
        stream = await models.generate_content_stream(model="m", contents=[])
        async with contextlib.aclosing(stream) as chunks:
            if send == "stall":
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(0.01):
                        await anext(chunks)
                continue
            async for _chunk in chunks:
                if send == "cut":
                    break
    known = [call["prompt_tokens"] is not None for call in probe.calls]
    return known, len(probe.requests)


@pytest.mark.parametrize(
    ("sends", "known"),
    [
        (["answer"], [True]),
        (["stall", "answer"], [True]),
        (["cut"], [False]),
        (["cut", "next_request", "answer"], [False, True]),
    ],
    ids=[
        "plain",
        "first-chunk-resend",
        "budget-closed",
        "next-request",
    ],
)
async def test_a_model_call_is_one_call_however_many_sends_it_took(
    sends: list[str], known: list[bool]
) -> None:
    calls, requests = await _probed_calls(sends)

    assert calls == known
    assert requests == len([send for send in sends if send != "next_request"])


def _before_the_mark(record: dict[str, Any]) -> dict[str, Any]:
    """`record` stripped of its reading of the plan's years and of the plan's ask marks."""
    kept = {k: v for k, v in record.items() if not k.startswith("period_reduction")}
    return {**kept, "plan": {k: v for k, v in record["plan"].items() if k != "asks_across_years"}}


def test_an_unmarked_ask_digests_as_it_did_before_asks_carried_the_mark() -> None:
    task = next(
        task for task in recordings_.load_tasks() if task.id == "rank-donor-each-year-kenya"
    )
    marked = recordings_.Task.model_validate(
        {**task.model_dump(), "asks": [{**task.asks[0].model_dump(), "across_years": True}]}
    )
    recording = {"searches": [], "tools": {}}

    # The pinned digest is the one `inputs_digest` gives this task over this recording
    # when no ask is marked.
    assert entry.inputs_digest(task, recording) == (
        "d4f01784ce5112739243b6d950e192d726db4c0abddf55318745337e08e59d7e"
    )
    assert entry.inputs_digest(marked, recording) != entry.inputs_digest(task, recording)


def _record(
    arm: str,
    task: str,
    rep: int,
    *,
    first: tuple[str, str | None] = ("ok", None),
    kinds: list[str],
    stop: str = "accepted",
    status: str = "ok",
    wall_s: float = 5.0,
    inputs: str = "shown",
    experiment: str = "e",
    misses: tuple[str, ...] = (),
    finished: bool = True,
    closed: str | None = None,
    years: str | None = None,
    plan: dict[str, Any] | None = None,
    proposals: int = 1,
) -> dict[str, Any]:
    """One run's record. `years` is the accepted plan's period reduction. A record given
    none holds no reading and is read from `plan`, the accepted plan it holds. The last
    of several `proposals` is accepted."""
    outcome, code = first
    tokens = (100, 50, 10, 0) if finished else (None, None, None, None)
    accepted = {"outcome": "ok", "code": None, "message": "", "kinds": kinds, "args": {}}
    kept = {} if years is None else {"period_reduction": years}
    return {
        **kept,
        "plan": plan,
        "arm": arm,
        "task": task,
        "rep": rep,
        "model": "m",
        "revision": "r",
        "experiment": experiment,
        "inputs": inputs,
        "status": status,
        "stop_reason": stop,
        "plan_kinds": kinds if stop == "accepted" else None,
        "proposals": [
            {"outcome": outcome, "code": code, "message": "", "kinds": kinds, "args": {}},
            *([accepted] * (proposals - 1)),
        ],
        "first_proposal": {"outcome": outcome, "code": code},
        "calls": [
            dict(
                zip(
                    ("prompt_tokens", "cached_tokens", "output_tokens", "thinking_tokens"),
                    tokens,
                    strict=True,
                ),
                latency_s=wall_s if finished else None,
            )
        ],
        "budget_closed": closed,
        "surface_misses": list(misses),
        "wall_s": wall_s,
    }


@pytest.mark.parametrize(
    ("kinds", "passes"),
    [
        (["dataset"], False),
        (["dataset", "share_of"], True),
        (["dataset", "quotient_of"], True),
        (["dataset", "comparison"], False),
    ],
)
def test_kind_selection_needs_one_of_a_tasks_calculations(kinds: list[str], passes: bool) -> None:
    task = next(
        t for t in recordings_.load_tasks() if t.id == "quotient-debt-service-per-gdp-ghana"
    )

    run = summarise.reduce_run(_record("a", task.id, 1, kinds=kinds), task)

    assert run.kind_pass is passes


@pytest.mark.parametrize(
    ("task_id", "fields", "ending", "named_right"),
    [
        pytest.param(
            "amend-new-question-unstated-kenya",
            {"stop": "new_question"},
            True,
            None,
            id="hand-back-naming-no-message",
        ),
        pytest.param(
            "amend-new-question-by-answer-malawi",
            {"stop": "new_question", "new_question_in": "amendment"},
            True,
            False,
            id="hand-back-naming-the-wrong-message",
        ),
        pytest.param(
            "amend-plan-comparison-uganda-health-education-aid",
            {"stop": "new_question"},
            False,
            None,
            id="plan-change-handed-back",
        ),
        pytest.param(
            "amend-plan-comparison-uganda-health-education-aid",
            {"result_match": {"verdict": "mismatch"}},
            False,
            None,
            id="plan-change-mismatched",
        ),
        pytest.param(
            "amend-plan-comparison-uganda-health-education-aid",
            {"result_match": {"verdict": "match"}},
            True,
            None,
            id="plan-change-matched",
        ),
    ],
)
def test_an_amendment_run_ends_right_by_its_tasks_kind(
    task_id: str, fields: dict[str, Any], ending: bool, named_right: bool | None
) -> None:
    task = next(t for t in recordings_.load_amendment_tasks() if t.id == task_id)
    stop = fields.pop("stop", "accepted")
    record = {**_record("a", task.id, 1, kinds=["dataset"], stop=stop), **fields}

    run = summarise.reduce_run(record, task)

    assert (run.expected_ending, run.named_right) == (ending, named_right)


def test_the_summary_pairs_by_task_and_leaves_out_what_it_cannot_vouch_for() -> None:
    tasks = {task.id: task for task in recordings_.load_tasks()}
    total, growth, series = "aggregate-total-oda-kenya", "growth-gdp-kenya", "series-gdp-ghana"
    refusal, changed = "sum-net-flows-aid-debt-ghana", "rank-top-gdp-2022"
    refused = ("refused", "combination_unasked")
    records = []
    for rep in (1, 2, 3):
        records += [
            _record("baseline", total, rep, kinds=["aggregate", "dataset"]),
            _record("baseline", growth, rep, kinds=["dataset", "growth"]),
            _record("baseline", series, rep, kinds=["dataset"]),
            _record(
                "baseline",
                refusal,
                rep,
                kinds=["dataset", "sum_of"],
                first=refused,
                stop="asked_user",
            ),
            _record(
                "arm",
                total,
                rep,
                first=("invalid_input", "invalid_plan"),
                kinds=["aggregate", "dataset"],
            ),
            _record("arm", growth, rep, kinds=["dataset"]),
            _record("arm", series, rep, kinds=["dataset"], status="error"),
            _record(
                "arm", refusal, rep, kinds=["dataset", "sum_of"], first=refused, stop="asked_user"
            ),
            _record("baseline", changed, rep, kinds=["dataset", "rank"]),
            _record("arm", changed, rep, kinds=["dataset"], first=refused, inputs="re-recorded"),
        ]
    records += [
        # Three runs the turn budget closed, more than the budget trigger's margin over
        # the baseline's none.
        *(
            _record(
                "arm",
                total,
                rep,
                kinds=["aggregate", "dataset"],
                stop="turn_model_time_spent",
                wall_s=200.0,
                finished=False,
                closed="turn_model_time_spent",
            )
            for rep in (4, 5, 6)
        ),
        # A baseline run that missed its recording, and worse on every count, is left out.
        _record(
            "baseline",
            growth,
            4,
            kinds=["dataset"],
            first=refused,
            wall_s=300.0,
            misses=("resolve_definition {}",),
        ),
    ]

    _report, machine = summarise.build_report(
        records,
        [tasks[t] for t in (total, growth, series, refusal, changed)],
        arm="arm",
        baseline="baseline",
    )

    first = machine["paired"]["First proposal accepted"]
    fired = {row["trigger"].split(" ")[0]: row["fired"] for row in machine["triggers"]}
    assert (first["tasks"], first["better"], first["worse"], first["same"]) == (2, 0, 1, 1)
    assert machine["left_out"] == {
        "baseline": {
            "errored": {},
            "missed the recording": {growth: 1},
            "unscored": {},
        },
        "arm": {
            "errored": {series: 3},
            "missed the recording": {},
            "unscored": {},
        },
    }
    assert machine["attempts"] == {"baseline": 16, "arm": 18}
    assert machine["changed_inputs"] == [changed]
    assert machine["arms"]["arm"]["expected_ending"] == 3
    assert machine["arms"]["arm"]["usage_unknown"] == 3
    assert machine["budget_alarm"] == {"baseline": 0, "arm": 3}
    # Two shared tasks leave the first-proposal interval touching zero; the series task,
    # whose arm runs all errored, is no kind-pass task lost, and the task whose inputs
    # changed between the arms, worse in every arm run, pairs nothing.
    assert fired == {"First-proposal": False, "Kind": False, "p90": True, "More": True}


async def _unmarked_plan(task: recordings_.Task, payload: dict[str, Any]) -> dict[str, Any]:
    """`payload` as a plan stored without ask marks, accepted with the task's one ask
    marked so that admission takes its years summed."""
    asked = recordings_.Task.model_validate(
        {**task.model_dump(), "asks": [{**task.asks[0].model_dump(), "across_years": True}]}
    )
    record, _ = await _served(asked, [[("plan", await _program(task, payload))]])
    assert record["plan"] is not None
    return {k: v for k, v in record["plan"].items() if k != "asks_across_years"}


async def test_the_summary_holds_each_accepted_plan_to_its_tasks_years() -> None:
    entry.quiet_logs()
    tasks = {task.id: task for task in recordings_.load_tasks()}
    top, total, series = "rank-top-donors-malawi", "aggregate-total-oda-kenya", "series-gdp-ghana"
    summed, ranked = ["aggregate", "dataset"], ["dataset", "rank"]
    # The plans a baseline record keeps: the coverage brief's years summed, where its
    # task marks no ask, and the marked total's reference.
    brief = tasks[_COVERAGE_BRIEF]
    before = await _unmarked_plan(brief, _summing_years(brief.reference_payload))
    marked_total = await _unmarked_plan(tasks[total], dict(tasks[total].reference_payload))
    refused = ("invalid_input", "period_reduction_unstated")
    records = [
        # Refused for its years, then accepted keeping them.
        _record("arm", brief.id, 1, kinds=summed, first=refused, years="none", proposals=2),
        _record("arm", brief.id, 2, kinds=summed, years="none"),
        # A ranking of every year summed, which only a revision without the rule accepts.
        _record("arm", top, 1, kinds=ranked, years="unstated"),
        _record("arm", top, 2, kinds=ranked, years="none"),
        # A marked ask with one total, and a plan that kept the years the task sums.
        _record("arm", total, 1, kinds=summed, years="across_years"),
        _record("arm", total, 2, kinds=summed, years="none"),
        _record("arm", series, 1, kinds=["dataset"], years="none"),
        _record("arm", series, 2, kinds=["dataset"], first=("refused", None), stop="no_plan"),
        # Records that keep no reading, read from their plans with the asks their task
        # marks: one summing years its task keeps, one whose plan `Plan` refuses to
        # validate, which counts as a miss, and one summing the years its task sums.
        _record("baseline", brief.id, 1, kinds=summed, plan=before),
        _record("baseline", brief.id, 2, kinds=summed, plan={**before, "answered": 1}),
        _record("baseline", total, 1, kinds=summed, plan=marked_total),
    ]

    report, machine = summarise.build_report(
        records, [tasks[t] for t in (brief.id, top, total, series)], arm="arm", baseline="baseline"
    )

    arm, baseline = machine["arms"]["arm"], machine["arms"]["baseline"]
    assert (arm["years_expected"], arm["years_accepted"], arm["years_unloaded"]) == (5, 7, 0)
    assert (arm["unmarked_reducing"], arm["unmarked_accepted"]) == (1, 5)
    assert arm["period_first_refusals"] == 1
    assert (arm["rule_tasks"], arm["rule_accepted"], arm["rule_runs"]) == (2, 4, 4)
    assert arm["rule_mean_rounds"] == pytest.approx(5 / 4)
    assert (baseline["years_expected"], baseline["years_accepted"]) == (1, 3)
    assert baseline["years_unloaded"] == 1
    assert (baseline["unmarked_reducing"], baseline["unmarked_accepted"]) == (1, 1)
    assert (baseline["rule_accepted"], baseline["rule_runs"]) == (3, 3)
    rows = {line.split(" | ")[0].strip("| "): line.split(" | ")[-1] for line in report.splitlines()}
    assert rows[top] == "2/2, 2/2, 1/2 |"
    assert rows[series] == "1/2, 2/2, 1/1 |"


def test_the_summary_leaves_out_an_unscored_run_and_counts_a_stop_with_no_fault() -> None:
    task = next(t for t in recordings_.load_tasks() if t.id == "series-gdp-ghana")
    unscored = {
        **_record("arm", task.id, 2, kinds=["dataset"]),
        "result_match": {"verdict": "unscored", "failure_code": "run_abandoned"},
    }
    stopped = {
        **_record("arm", task.id, 3, kinds=["dataset"]),
        "result_match": {"verdict": "not_executed", "failure_code": "run_abandoned"},
    }
    records = [_record("arm", task.id, 1, kinds=["dataset"]), unscored, stopped]

    _report, machine = summarise.build_report(records, [task], arm="arm", baseline="arm")

    assert machine["left_out"]["arm"]["unscored"] == {task.id: 1}
    assert machine["arms"]["arm"]["runs"] == 2
    assert machine["arms"]["arm"]["result_runs"] == 1


def test_the_summary_refuses_an_arm_run_under_two_experiments() -> None:
    task = next(t for t in recordings_.load_tasks() if t.id == "series-gdp-ghana")
    records = [
        _record("arm", task.id, 1, kinds=["dataset"]),
        _record("arm", task.id, 2, kinds=["dataset"], experiment="changed code"),
    ]

    with pytest.raises(ValueError, match="2 experiments"):
        summarise.build_report(records, [task], arm="arm", baseline="arm")


async def test_an_exception_in_scoring_aborts_the_run_naming_the_task_and_the_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry.quiet_logs()
    tasks = [_task(t) for t in (_PLAIN, "series-gdp-ghana")]
    model = _ProposingEachTasksPlan({task.brief: await _program(task) for task in tasks})
    monkeypatch.setattr(minimal_entry, "live_client", lambda: model.client)
    args = argparse.Namespace(out=tmp_path, run_timeout=60.0, concurrency=2, reps=1, passes=1)

    async def scorer(task: Any, run: Any) -> Any:
        if task.id == _PLAIN:
            raise RuntimeError("the scorer broke")
        return await _matches_when_a_workflow_compiled(task, run)

    with pytest.raises(run.ScoringError, match=f"baseline on {_PLAIN}"):
        await run.run_all(args, tasks, ["baseline"], scorer=scorer)
    records = summarise.read_records([tmp_path / "records.jsonl"])

    # The entry that scored is written and stands; the one that raised is not.
    assert {r["task"] for r in records} == {"series-gdp-ghana"}


@pytest.mark.parametrize(
    ("ending", "exit_code"),
    [
        ({"verdict": "unscored", "match": {}}, 1),
        ({"verdict": "not_executed", "match": {"failure_code": "run_abandoned"}}, 0),
    ],
    ids=["unscored", "stopped-with-no-fault"],
)
def test_the_run_exits_non_zero_while_a_cell_is_unscored(
    ending: dict[str, Any],
    exit_code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cell = _decided("baseline-replica", _PLAIN, 1, **ending)

    async def ran(*_: Any, **__: Any) -> int:
        return 0

    monkeypatch.setattr(run, "run_all", ran)
    monkeypatch.setattr(run, "read_records", lambda paths: [cell])
    monkeypatch.setattr(run, "write_summary", lambda *_, **__: "summary")

    code = run.main(["baseline-replica", "--only", _PLAIN, "--out", str(tmp_path)])

    assert code == exit_code
    assert ("rerun with --out" in capsys.readouterr().err) is bool(exit_code)


async def test_a_resume_under_another_experiment_is_refused(tmp_path: Path) -> None:
    task = next(t for t in recordings_.load_tasks() if t.id == "series-gdp-ghana")
    earlier = {
        **_record("baseline", task.id, 1, kinds=["dataset"], experiment="earlier"),
        "schema": run_types.RECORD_SCHEMA,
    }
    (tmp_path / "records.jsonl").write_text(json.dumps(earlier) + "\n", encoding="utf-8")
    args = argparse.Namespace(out=tmp_path, run_timeout=300.0, concurrency=1, reps=1, passes=1)

    with pytest.raises(SystemExit, match="under another model, code, setting or arm"):
        await run.run_all(args, [task], ["baseline"])


def test_a_run_at_another_planner_thinking_level_is_another_experiment(
    monkeypatch: pytest.MonkeyPatch, helium_studio: None
) -> None:
    def digest(level: ThinkingLevelName) -> str:
        monkeypatch.setenv("PLANNER_THINKING_LEVEL", level)
        return run.experiment("baseline", model="m", revision="r", run_timeout=300.0)

    assert digest("LOW") != digest("HIGH")


def test_a_run_on_another_recording_set_or_on_stale_recordings_is_another_experiment(
    helium_studio: None,
) -> None:
    def digest(**treated: Any) -> str:
        return run.experiment(
            "baseline", model="m", revision="r", run_timeout=300.0, live=True, **treated
        )

    digests = {
        digest(),
        digest(recordings="2026-12-02"),
        digest(recordings="2026-12-02", stale_recordings=True),
    }
    assert len(digests) == 3


def _recording_set(directory: Path, task: Any, *, day: str) -> Path:
    """`task`'s committed recording and references, stamped as made on `day`, in a set
    laid out as `refresh.py` writes one."""
    stamp = f"{day}T09:00:00+00:00"
    recordings_.save_recording(
        task.id,
        {**recordings_.load_recording(task.id), "recorded_at": stamp},
        recordings_.cases_of(directory),
    )
    stored = score_result.ReferenceFile.load(task.id)
    assert stored is not None
    stored.model_copy(update={"recorded_at": stamp}).save(recordings_.cases_of(directory))
    return directory


def test_a_live_run_refuses_a_recording_set_older_than_its_day(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    task = next(t for t in recordings_.load_tasks() if t.id == "share-health-oda-kenya")
    on = datetime.date(2026, 12, 2)
    old = run.RecordingSet.of(_recording_set(tmp_path / "old", task, day="2026-10-24"))
    fresh = run.RecordingSet.of(_recording_set(tmp_path / "fresh", task, day="2026-12-02"))

    with pytest.raises(SystemExit, match="--stale-recordings"):
        run.check_fresh([task], old, on=on)
    run.check_fresh([task], fresh, on=on)
    assert capsys.readouterr().err == ""
    run.check_fresh([task], dataclasses.replace(old, stale=True), on=on)
    assert "WARNING: --stale-recordings" in capsys.readouterr().err


async def test_a_refreshed_recording_replays_the_tasks_searches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DFO_APIS_URL", "http://localhost:8083")
    task = next(t for t in recordings_.load_tasks() if t.id == "share-health-oda-kenya")
    held = recordings_.load_recording(task.id)
    answers = [call["answer"] for call in held["searches"]]

    async def next_answer() -> Any:
        return await _searched(answers.pop(0))()

    client = _LiveClient(next_answer)
    reads = {key: answer for call in held["searches"] for key, answer in call["apis"].items()}

    async def read(method: str, path: str, body: Any) -> dict[str, Any]:
        return reads[entry.apis_key(method, path, body)]

    fresh = await refresh.fresh_recording(client, task, live_apis=read)
    recordings_.save_recording(task.id, fresh, tmp_path)
    loaded = recordings_.load_recording(task.id, tmp_path)
    resolver = entry.RecordedResolver(loaded["searches"])
    await entry.orchestrator_state(task, resolver)

    assert (resolver.left(), answers) == (0, [])
    assert [key.split(" ")[0] for key in client.asked] == ["search"] * len(held["searches"])
    assert refresh.asked(loaded) == refresh.asked(held)
    # Each search keeps the route 6 and route 7 reads its digest made.
    assert [call["apis"] for call in loaded["searches"]] == [
        call["apis"] for call in held["searches"]
    ]
    assert not refresh.held_differs(task.id, loaded, CASES_DIR)
    assert loaded["tools"] == {}
    assert loaded["releases"] == refresh.releases(held["searches"]) != []


def _moved(recording: dict[str, Any], *, to: str) -> dict[str, Any]:
    """`recording` as a fresh search would answer it once Search elects the dataset `to`
    for its first part."""
    fresh = copy.deepcopy(recording)
    fresh["searches"][0]["answer"]["parts"][0]["dataset"] = {"id": to, "href": f"/v2/datasets/{to}"}
    return fresh


def test_a_pin_is_repinned_to_the_part_search_elects_today(tmp_path: Path) -> None:
    task = next(t for t in recordings_.load_tasks() if t.id == "growth-uk-oda-kenya")
    held = recordings_.load_recording(task.id)
    fresh = _moved(held, to="spec_elected_today")
    stale = refresh.pinned_specs(task.reference_payload)
    offered = {reading.spec_id for reading in refresh.readings(fresh)}
    # The task pins a dataset the fresh answer no longer offers.
    assert stale
    assert not set(stale) & offered

    # The task's words state no basis, so the pin is the elected part, read `default`.
    unstated = house_policy.Texts(words=(task.question.casefold(), task.brief.casefold()))
    repinned, entries = refresh.repin(task, held, fresh, texts=unstated)
    [found] = entries
    payloads = [repinned.reference_payload, *(a.payload for a in repinned.alternative_payloads)]

    assert (found["status"], found["how"], found["search"], found["part"], found["spec_id"]) == (
        "moved",
        "default",
        0,
        0,
        "spec_elected_today",
    )
    for payload in payloads:
        assert refresh.pinned_specs(payload) == [found["spec_id"]]
        assert not any(pin.removeprefix("spec_") in json.dumps(payload) for pin in stale)
    # `moved.json` keeps other tasks' entries and drops a task's that holds none.
    refresh.write_moved({task.id: entries, "other": [{"pin": "x"}]}, tmp_path)
    refresh.write_moved({"other": []}, tmp_path)
    assert list(json.loads((tmp_path / refresh.MOVED_FILE).read_text())) == [task.id]


def _us_kenya(active: str, *, settled_by: str = "assumed", **extra: Any) -> dict[str, Any]:
    """A route 4 part for US ODA to Kenya in 2022, counted on `active` on its measure
    basis, settled by `settled_by`, and bilateral on its provider by default, with every
    other option's ready edit, and `extra` members."""

    def option(axis: str, option_id: str, label: str, on: bool, how: str) -> dict[str, Any]:
        return {
            "relation": "scope",
            "axis": axis,
            "id": option_id,
            "label": label,
            "active": on,
            **(
                {"settled_by": how}
                if on
                else {"edit": {"base": "spec_us_kenya", "options": [option_id]}}
            ),
        }

    return {
        "status": "definite",
        "dataset": {"id": "spec_us_kenya", "href": "/v2/datasets/spec_us_kenya"},
        "alternatives": [
            option(
                "measure_basis",
                "measure_basis:net",
                "net disbursements",
                active == "measure_basis:net",
                settled_by,
            ),
            option(
                "measure_basis",
                "measure_basis:gross",
                "gross disbursements",
                active == "measure_basis:gross",
                settled_by,
            ),
            option("flow_scope", "flow_scope:bilateral", "bilateral", True, "assumed"),
            option("unit", "unit:usd", "Current US dollars", True, "assumed"),
        ],
        **extra,
    }


_GROSS = ("measure_basis", "measure_basis:gross")


def _block(part: dict[str, Any], **marks: Any) -> dict[str, Any]:
    """`part` as the spec block a conversation keeps it under, with `marks` added."""
    return {**spec_block_view(part), **marks}


@pytest.mark.parametrize(
    ("block", "stated", "picks", "codes"),
    [
        pytest.param("default", (), (), [], id="default-unstated"),
        pytest.param("gross", (), (), [("unstated", "measure_basis:gross")], id="gross-unstated"),
        pytest.param("gross", (_GROSS,), (), [], id="gross-stated"),
        pytest.param(
            "gross",
            (),
            (house_policy.Pick(axis=_GROSS[0], option_id=_GROSS[1], words="gross"),),
            [],
            id="gross-picked",
        ),
        pytest.param("gross-in-the-words", (), (), [], id="gross-asked-in-the-words"),
        pytest.param(
            "planner-default", (), (), [("unstated", "measure_basis:net")], id="planner-axis"
        ),
        pytest.param("unknown-axis", (), (), [("unread_choice", None)], id="unread-choice"),
        pytest.param("no-block", (), (), [("unreadable", None)], id="no-block"),
        pytest.param("no-part", (), (), [("unreadable", None)], id="no-part"),
    ],
)
def test_departures_admit_search_defaults_and_stated_options_only(
    block: str,
    stated: tuple[tuple[str, str], ...],
    picks: tuple[Any, ...],
    codes: list[tuple[str, str | None]],
) -> None:
    unknown = _us_kenya("measure_basis:net")
    unknown["alternatives"].append(
        {"relation": "scope", "axis": "channel", "id": "channel:x", "label": "x", "active": True}
    )
    blocks = {
        "default": _block(_us_kenya("measure_basis:net")),
        "gross": _block(_us_kenya("measure_basis:gross", settled_by="asked")),
        "gross-in-the-words": _block(_us_kenya("measure_basis:gross", settled_by="asked")),
        "planner-default": _block(_us_kenya("measure_basis:net"), _planner_axes=["measure_basis"]),
        "unknown-axis": _block(unknown),
        "no-block": None,
        "no-part": {"spec_id": "spec_x", "resolved": {}},
    }
    words = (
        "what share of gross disbursements to kenya"
        if block == "gross-in-the-words"
        else ("what share of oda to kenya")
    )
    # What Search's reader read of the task's brief.
    texts = house_policy.Texts(words=(words,), stated=frozenset(stated))

    found = house_policy.departures({"spec_x": blocks[block]}, texts, picks)

    assert [(d.code, d.active) for d in found] == codes


def test_a_stated_option_pins_the_part_route_4_shows() -> None:
    # The words state gross; the part counts net by Search's default. Admission compiles
    # gross from the shown part, so the pin is the shown part, read on gross.
    part = _us_kenya("measure_basis:net")
    texts = house_policy.Texts(words=("gross oda to kenya",), stated=frozenset({_GROSS}))

    pin = house_policy.resolve_pin(part, texts, held=part)

    assert (pin.spec_id, pin.how, pin.failure) == ("spec_us_kenya", "stated", None)
    assert [
        (r["axis"], r["old_active"], r["new_active"], r["provenance"], r["stated"])
        for r in pin.axes
    ] == [
        ("measure_basis", "measure_basis:net", "measure_basis:gross", SWITCHED, True),
        ("flow_scope", "flow_scope:bilateral", "flow_scope:bilateral", "assumed", False),
    ]


@pytest.mark.parametrize(
    ("part", "claimed", "read"),
    [
        pytest.param(
            _us_kenya("measure_basis:net", settled_by="asked"),
            (),
            ("spec_us_kenya", "default", None),
            id="the-part-s-own-words",
        ),
        pytest.param(
            _us_kenya("measure_basis:net"),
            (_GROSS,),
            ("spec_us_kenya", "default", None),
            id="another-part-s-words",
        ),
        pytest.param(
            {
                **_us_kenya("measure_basis:net"),
                "alternatives": [
                    *_us_kenya("measure_basis:net")["alternatives"][:1],
                    {
                        "relation": "scope",
                        "axis": "measure_basis",
                        "id": "measure_basis:gross",
                        "label": "gross",
                        "available": False,
                        "reason": "basis_not_published",
                    },
                ],
            },
            (),
            (None, "failed", "measure_basis:gross: basis_not_published"),
            id="unavailable",
        ),
    ],
)
def test_a_stated_option_the_part_cannot_take_or_need_not_takes_no_switch(
    part: dict[str, Any],
    claimed: tuple[tuple[str, str], ...],
    read: tuple[str | None, str, str | None],
) -> None:
    texts = house_policy.Texts(words=("gross oda to kenya",), stated=frozenset({_GROSS}))

    pin = house_policy.resolve_pin(part, texts, claimed=claimed)

    assert (pin.spec_id, pin.how, pin.failure) == read


def _us_bilateral() -> list[dict[str, Any]]:
    """The two parts of the US bilateral-of-total recording: US bilateral aid to
    Kenya, then total US ODA to Kenya."""
    recording = recordings_.load_recording(
        "share-us-bilateral-of-us-oda-kenya-yearly-and-cumulative"
    )
    return copy.deepcopy(recording["searches"][0]["answer"]["parts"])


def _counted_on(part: dict[str, Any], option: str, settled_by: str) -> dict[str, Any]:
    """`part` counted on `option` on its axis, settled by `settled_by`."""
    axis = option.partition(":")[0]
    for alternative in part["alternatives"]:
        if alternative.get("relation") == "scope" and alternative.get("axis") == axis:
            alternative["active"] = alternative.get("id") == option
            if alternative["active"]:
                alternative["settled_by"] = settled_by
    return part


def _realigned_total(option: str = "measure_basis:net", how: str = "switched") -> dict[str, Any]:
    """The total-ODA part as admission compiles it to count like the bilateral part:
    its measure basis moved to `option`, recorded as `how` settled it."""
    total = _counted_on(_us_bilateral()[1], option, "held")
    return _block(total, _settled_axes={"measure_basis": how})


@pytest.mark.parametrize(
    ("numerator", "total", "codes"),
    [
        pytest.param("net", "switched", [], id="realigned-onto-the-numerator"),
        pytest.param(
            "gross",
            "switched",
            [("unstated", "measure_basis:net"), ("unstated", "measure_basis:gross")],
            id="no-source-holds-the-option",
        ),
        pytest.param(
            "net", "asked", [("unstated", "measure_basis:net")], id="words-not-a-realignment"
        ),
    ],
)
def test_a_realigned_input_follows_the_source_it_was_aligned_to(
    numerator: str, total: str, codes: list[tuple[str, str]]
) -> None:
    bilateral = _us_bilateral()[0]
    if numerator == "gross":
        _counted_on(bilateral, "measure_basis:gross", "asked")
    else:
        _counted_on(bilateral, "measure_basis:net", "assumed")
    # Search's reader reads "bilateral" as the provider option the numerator was asked
    # on, whose /v2 label the words do not hold whole.
    texts = house_policy.Texts(
        words=("us bilateral aid to kenya",),
        stated=frozenset({("flow_scope", "flow_scope:bilateral")}),
    )

    found = house_policy.departures(
        {"spec_bilateral": _block(bilateral), "spec_total": _realigned_total(how=total)}, texts
    )

    assert sorted((d.code, d.active) for d in found) == sorted(codes)


def test_a_read_resubmitted_on_other_years_reads_the_block_it_came_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = {"shape": {"measure": "amount"}, "roles": {"recipient": ["country/KEN"]}}
    searched = {**_block(_us_kenya("measure_basis:net")), "definition": {"identity": identity}}
    windowed = {
        **copy.deepcopy(identity),
        "requested_window": {"kind": "range", "start_year": 1960, "end_year": 2025},
    }
    other = {**copy.deepcopy(windowed), "shape": {"other": True}}
    sources = [
        SimpleNamespace(spec_id="spec_years", identity=windowed),
        SimpleNamespace(spec_id="spec_other", identity=other),
    ]
    plan = SimpleNamespace(workflow=SimpleNamespace(sources=sources))
    monkeypatch.setattr(house_policy, "load_plan", lambda state: plan)
    monkeypatch.setattr(house_policy, "held_sources", lambda state: {})

    found = house_policy.plan_sources({}, ["spec_years", "spec_other"], {"spec_searched": searched})

    assert found == {"spec_years": searched, "spec_other": None}


def _requirement_kinds(annotation: Any) -> set[str]:
    fields = getattr(annotation, "model_fields", None)
    if fields is not None:
        return {fields["kind"].default}
    return {kind for member in get_args(annotation) for kind in _requirement_kinds(member)}


def test_the_eval_knows_every_requirement_kind_the_planner_declares() -> None:
    assert set(recordings_.KINDS) == _requirement_kinds(EvidenceRequirement)


# --- Langfuse ------------------------------------------------------------------------

_NOW = datetime.datetime(2026, 10, 12, tzinfo=datetime.UTC)


class _FakeLangfuse:
    """Langfuse as `langfuse_store` drives it, in memory, never on the network.

    `run_experiment` runs the task and evaluators on each item as the SDK does and keeps one
    item run per item: its output serialised, its metadata the item's and the experiment's
    in the v5 typed shape (a JSON round trip, so ints stay ints), and its scores.
    `api.experiments.list_items` reads item runs back newest first, two to a page, every
    one of them, failed runs at level ERROR included. The next push loses its first
    `lose_runs` item runs and the scores of the `lose_scores` after them, as a failed send
    would. It also leaves the first `fail_items` items out of the result and shows an item
    run with the output `Error: ...` at level ERROR for each, as the SDK does for an item
    whose task raised. `api.trace.delete_multiple` removes the item runs of the traces it
    names, but they stay listed for `delete_lag` more `list_items` calls, as Langfuse's
    deletion lags.
    """

    def __init__(self, *, project: str = langfuse_store.PROJECT_ID) -> None:
        self.datasets: dict[str, Any] = {}
        self.items: dict[str, DatasetItem] = {}
        self.runs: list[dict[str, Any]] = []
        self.lose_runs = 0
        self.lose_scores = 0
        self.fail_items = 0
        self.serial = 0
        self.delete_lag = 0
        self.deleting: dict[str, int] = {}
        self.api = SimpleNamespace(
            projects=SimpleNamespace(
                get=lambda: SimpleNamespace(data=[SimpleNamespace(id=project)])
            ),
            datasets=SimpleNamespace(get=self._dataset),
            experiments=SimpleNamespace(list_items=self._list_items),
            trace=SimpleNamespace(delete_multiple=self._delete_traces),
        )

    def _delete_traces(self, *, trace_ids: list[str]) -> None:
        self.deleting |= dict.fromkeys(trace_ids, self.delete_lag)

    def _dataset(self, *, dataset_name: str) -> Any:
        if dataset_name not in self.datasets:
            raise NotFoundError(body=dataset_name)
        return self.datasets[dataset_name]

    def get_dataset(self, name: str) -> Any:
        dataset = self._dataset(dataset_name=name)
        return SimpleNamespace(
            items=[item for item in self.items.values() if item.dataset_id == dataset.id]
        )

    def create_dataset(self, *, name: str, description: str) -> None:
        del description
        self.datasets[name] = SimpleNamespace(id=f"dataset-{name}", created_at=_NOW)

    def create_dataset_item(
        self, *, dataset_name: str, id: str, input: Any, metadata: Any
    ) -> DatasetItem:
        self.items[id] = DatasetItem(
            id=id,
            status="ACTIVE",
            input=input,
            expected_output=None,
            metadata=metadata,
            dataset_id=self._dataset(dataset_name=dataset_name).id,
            dataset_name=dataset_name,
            created_at=_NOW,
            updated_at=_NOW,
            media_references=[],
        )
        return self.items[id]

    def run_experiment(
        self, *, run_name: str, data: list[Any], task: Any, evaluators: list[Any], **kwargs: Any
    ) -> Any:
        results = []
        for item in data:
            if self.fail_items:
                self.fail_items -= 1
                self._record(run_name, item, "Error: boom", kwargs, {}, level="ERROR")
                continue
            output = task(item=item)
            evaluations = [
                evaluation
                for evaluator in evaluators
                for evaluation in evaluator(
                    input=item.input,
                    output=output,
                    expected_output=item.expected_output,
                    metadata=item.metadata,
                )
            ]
            results.append(SimpleNamespace(output=output))
            if self.lose_runs:
                self.lose_runs -= 1
                continue
            if self.lose_scores:
                self.lose_scores -= 1
                evaluations = []
            self._record(run_name, item, json.dumps(output), kwargs, evaluations)
        return SimpleNamespace(item_results=results)

    def _record(
        self,
        run_name: str,
        item: Any,
        output: str,
        kwargs: Mapping[str, Any],
        evaluations: Any,
        *,
        level: str = "DEFAULT",
    ) -> None:
        metadata = {**item.metadata, **kwargs["metadata"]}
        self.serial += 1
        self.runs.append(
            {
                "experiment": run_name,
                "dataset": item.dataset_id,
                "item": item.id,
                "trace_id": f"trace-{self.serial}",
                "level": level,
                "output": output,
                "metadata": json.loads(json.dumps(metadata)),
                "scores": {e.name: e.value for e in evaluations},
            }
        )

    def create_score(self, *, trace_id: str, name: str, value: Any, **_: Any) -> None:
        next(r for r in self.runs if r["trace_id"] == trace_id)["scores"][name] = value

    def flush(self) -> None:
        pass

    def _list_items(
        self, *, experiment_name: str, dataset_id: str, cursor: str | None, **_: Any
    ) -> Any:
        for trace_id in list(self.deleting):
            if not self.deleting[trace_id]:
                self.runs = [r for r in self.runs if r["trace_id"] != trace_id]
                del self.deleting[trace_id]
            else:
                self.deleting[trace_id] -= 1
        shown = [
            r
            for r in reversed(self.runs)
            if (r["experiment"], r["dataset"]) == (experiment_name, dataset_id)
        ]
        start = int(cursor or 0)
        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    id=r["trace_id"],
                    trace_id=r["trace_id"],
                    level=r["level"],
                    output=r["output"],
                    metadata=r["metadata"],
                    scores=[SimpleNamespace(name=name) for name in r["scores"]],
                )
                for r in shown[start : start + 2]
            ],
            meta=SimpleNamespace(cursor=str(start + 2) if start + 2 < len(shown) else None),
        )


_TOTAL, _GROWTH, _REFUSAL = (
    "aggregate-total-oda-kenya",
    "growth-gdp-kenya",
    "sum-net-flows-aid-debt-ghana",
)


def _stored(arm: str, task: str, rep: int, **fields: Any) -> dict[str, Any]:
    return {**_record(arm, task, rep, **fields), "schema": run_types.RECORD_SCHEMA}


def _run_directory(tmp_path: Path) -> Path:
    """A baseline run over a task, a refusal task and a third, two repetitions each: one
    run retried after an error, one whose usage is unknown, one that missed its recording."""
    refused = ("refused", "combination_unasked")
    records = [
        _stored("baseline", _TOTAL, 1, kinds=[], status="error", stop="error"),
        _stored("baseline", _TOTAL, 1, kinds=["aggregate", "dataset"]),
        _stored("baseline", _TOTAL, 2, kinds=["aggregate", "dataset"], finished=False),
        _stored("baseline", _GROWTH, 1, kinds=["dataset", "growth"]),
        _stored("baseline", _GROWTH, 2, kinds=["dataset"], wall_s=12.0),
        _stored("baseline", _REFUSAL, 1, kinds=["dataset"], first=refused, stop="asked_user"),
        _stored("baseline", _REFUSAL, 2, kinds=["dataset"], misses=("get_skill dfo-faq",)),
    ]
    directory = tmp_path / "20261012T000000Z-baseline"
    directory.mkdir()
    summarise.write_records(directory / "records.jsonl", records)
    return directory


def _name(directory: Path) -> str:
    records = summarise.read_records([directory / "records.jsonl"])
    return langfuse_store.experiment_name(directory.name, records)


def test_a_baseline_pushed_to_langfuse_pairs_as_its_records_file_does(tmp_path: Path) -> None:
    tasks = recordings_.load_tasks()
    directory = _run_directory(tmp_path)
    fake = _FakeLangfuse()

    names = langfuse_store.push(fake, directory, tasks=tasks, wait_s=0)
    langfuse_store.push(fake, directory, tasks=tasks, wait_s=0)

    by_id = {task.id: task for task in tasks}
    digest = langfuse_store.digest(summarise.read_records([directory / "records.jsonl"]))
    assert names == [f"{directory.name}/baseline r e {digest[:12]}"]
    assert {item.id: item.metadata["inputs_digest"] for item in fake.items.values()} == {
        langfuse_store.item_id(t): entry.inputs_digest(by_id[t], recordings_.load_recording(t))
        for t in (_TOTAL, _GROWTH, _REFUSAL)
    }
    # One item run per task, the second push sending none again, scored over each
    # repetition's last run that is not an error. Outcomes leave out the run that missed
    # its recording, tokens the run whose usage is unknown, and a refusal task is scored
    # on its ending alone.
    tokens = {"input_tokens": 100, "cached_tokens": 50, "output_tokens": 10, "thinking_tokens": 0}
    assert {json.loads(run["output"])["task"]: run["scores"] for run in fake.runs} == {
        _TOTAL: {
            "runs_scored": 2,
            "runs_left_out": 0,
            "first_proposal_accepted": 1,
            "kind_pass": 1,
            "model_calls": 1,
            "wall_s": 5,
            **tokens,
        },
        _GROWTH: {
            "runs_scored": 2,
            "runs_left_out": 0,
            "first_proposal_accepted": 1,
            "kind_pass": 0.5,
            "model_calls": 1,
            "wall_s": 8.5,
            **tokens,
        },
        _REFUSAL: {
            "runs_scored": 1,
            "runs_left_out": 1,
            "expected_ending": 1,
            "model_calls": 1,
            "wall_s": 5,
            **tokens,
        },
    }

    replica = [
        _stored("baseline-replica", task, rep, kinds=kinds)
        for task, kinds in ((_TOTAL, ["aggregate", "dataset"]), (_GROWTH, ["dataset"]))
        for rep in (1, 2)
    ]

    def paired(**source: Any) -> tuple[str, dict[str, Any]]:
        args = argparse.Namespace(
            **{"baseline_records": None, "baseline_langfuse": None, **source},
            baseline="baseline",
            out=tmp_path,
        )
        baseline = run.stored_baseline(args, fake)
        return summarise.build_report(
            replica + baseline, tasks, arm="baseline-replica", baseline="baseline"
        )

    from_file = paired(baseline_records=directory / "records.jsonl")
    assert paired(baseline_langfuse=names[0]) == from_file
    assert from_file[1]["attempts"] == {"baseline": 7, "baseline-replica": 4}
    assert summarise.read_records([tmp_path / "baseline-records.jsonl"]) == summarise.read_records(
        [directory / "records.jsonl"]
    )


def test_a_push_langfuse_shows_only_in_part_fails_and_pushing_again_completes_it(
    tmp_path: Path,
) -> None:
    tasks = recordings_.load_tasks()
    directory = _run_directory(tmp_path)
    records = summarise.read_records([directory / "records.jsonl"])
    fake = _FakeLangfuse()
    fake.lose_runs, fake.lose_scores = 1, 1

    with pytest.raises(SystemExit, match="shows 1 of the 3 tasks"):
        langfuse_store.push(fake, directory, tasks=tasks, wait_s=0)
    (name,) = langfuse_store.push(fake, directory, tasks=tasks, wait_s=0)

    assert len(fake.runs) == 3
    assert all(run["scores"] for run in fake.runs)
    assert langfuse_store.pull(fake, name) == records

    # A directory changed after its push, as by a resume, goes up as a new experiment.
    summarise.write_records(directory / "records.jsonl", records[1:])
    (resumed,) = langfuse_store.push(fake, directory, tasks=tasks, wait_s=0)

    assert resumed != name
    assert langfuse_store.pull(fake, name) == records
    assert langfuse_store.pull(fake, resumed) == records[1:]


def test_a_failed_task_leaves_a_run_the_next_push_clears_before_it_sends_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(langfuse_store, "LOOK_EVERY_S", 0.001)
    directory = _run_directory(tmp_path)
    records = summarise.read_records([directory / "records.jsonl"])
    fake = _FakeLangfuse()
    fake.fail_items = 1
    fake.delete_lag = 50

    with pytest.raises(SystemExit, match="push the run directory again"):
        langfuse_store.push(fake, directory, tasks=recordings_.load_tasks(), wait_s=0)

    name = langfuse_store.experiment_name(directory.name, records)
    assert [run["level"] for run in fake.runs].count("ERROR") == 1
    assert len(langfuse_store.pushed(fake, name)) == 2

    assert langfuse_store.push(fake, directory, tasks=recordings_.load_tasks(), wait_s=5) == [name]

    assert not [run for run in fake.runs if run["level"] == "ERROR"]
    assert len(fake.runs) == 3
    assert langfuse_store.pull(fake, name) == records


def test_a_failed_run_beside_a_good_run_of_its_task_is_skipped_and_then_deleted(
    tmp_path: Path,
) -> None:
    directory = _run_directory(tmp_path)
    fake = _FakeLangfuse()
    name = _pushed(fake, directory)
    fake.runs.append(
        {**fake.runs[0], "trace_id": "trace-failed", "output": "Error: boom", "level": "ERROR"}
    )

    assert len(langfuse_store.pushed(fake, name)) == 3

    _pushed(fake, directory)

    assert [run["trace_id"] for run in fake.runs] == ["trace-1", "trace-2", "trace-3"]


def _without_a_secret(fake: _FakeLangfuse, directory: Path, monkeypatch: Any) -> None:
    del fake, directory
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")
    langfuse_store.connect()


def _in_another_project(fake: _FakeLangfuse, directory: Path, monkeypatch: Any) -> None:
    del fake, directory, monkeypatch
    langfuse_store.check_project(_FakeLangfuse(project="cm-another"))


def _pushed(fake: _FakeLangfuse, directory: Path) -> str:
    (name,) = langfuse_store.push(fake, directory, tasks=recordings_.load_tasks(), wait_s=0)
    return name


def _edited_in_langfuse(fake: _FakeLangfuse, directory: Path, monkeypatch: Any) -> None:
    del monkeypatch
    name = _pushed(fake, directory)
    fake.runs[1]["output"] = fake.runs[1]["output"].replace('"wall_s": 5.0', '"wall_s": 4.0')
    langfuse_store.pull(fake, name)


def _shown_in_part(fake: _FakeLangfuse, directory: Path, monkeypatch: Any) -> None:
    del monkeypatch
    fake.lose_runs = 1
    with contextlib.suppress(SystemExit):
        _pushed(fake, directory)
    langfuse_store.pull(fake, _name(directory))


def _replace_a_task(fake: _FakeLangfuse, directory: Path) -> str:
    """Push `directory`, then replace a task's item run with records it never held, under
    their own digest."""
    name = _pushed(fake, directory)
    output = json.loads(fake.runs[1]["output"])
    output["records"][0]["wall_s"] = 4.0
    fake.runs[1]["output"] = json.dumps(output)
    fake.runs[1]["metadata"]["task_digest"] = langfuse_store.digest(output)
    return name


def _replaced_in_langfuse(fake: _FakeLangfuse, directory: Path, monkeypatch: Any) -> None:
    del monkeypatch
    langfuse_store.pull(fake, _replace_a_task(fake, directory))


def _replaced_then_pushed_again(fake: _FakeLangfuse, directory: Path, monkeypatch: Any) -> None:
    del monkeypatch
    _replace_a_task(fake, directory)
    _pushed(fake, directory)


def _holding_a_run_that_is_not_the_tasks(
    fake: _FakeLangfuse, directory: Path, monkeypatch: Any
) -> None:
    del monkeypatch
    name = _pushed(fake, directory)
    fake.runs[1]["output"] = "Error: boom"
    langfuse_store.pushed(fake, name)


def _shown_with_a_failed_run(fake: _FakeLangfuse, directory: Path, monkeypatch: Any) -> None:
    del monkeypatch
    name = _pushed(fake, directory)
    fake.runs[1].update(output="Error: boom", level="ERROR")
    langfuse_store.pull(fake, name)


def _never_pushed(fake: _FakeLangfuse, directory: Path, monkeypatch: Any) -> None:
    del monkeypatch
    _pushed(fake, directory)
    langfuse_store.pull(fake, _name(directory).replace("/baseline ", "/baseline-replica "))


@pytest.mark.parametrize(
    ("act", "refusal"),
    [
        (_without_a_secret, "needs LANGFUSE_SECRET_KEY"),
        (_in_another_project, "name project cm-another"),
        (_edited_in_langfuse, "does not hold the records pushed with it"),
        (_holding_a_run_that_is_not_the_tasks, r"item run trace-2 \(trace trace-2\)"),
        (_shown_in_part, "shows 2 of the 3 tasks"),
        (_shown_with_a_failed_run, "shows 2 of the 3 tasks"),
        (_replaced_in_langfuse, "do not match the runs pushed"),
        (_replaced_then_pushed_again, "that the run directory lacks"),
        (_never_pushed, "holds no runs"),
    ],
)
def test_langfuse_refuses_what_it_cannot_vouch_for(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    act: Callable[[_FakeLangfuse, Path, Any], None],
    refusal: str,
) -> None:
    with pytest.raises(SystemExit, match=refusal):
        act(_FakeLangfuse(), _run_directory(tmp_path), monkeypatch)


_CALL_LINE = (
    'Read the rest with get_skill_file(skill_id="oda", path="SKILL.md", offset=9, digest="d").'
)


def _recorded_surface() -> Any:
    def answer(text: str) -> dict[str, Any]:
        return {"is_error": False, "text": text, "structured_content": None}

    return entry.RecordedSurface(
        {
            entry.surface_key("get_skill", {"skill_id": "oda"}): answer(f"Page.\n{_CALL_LINE}"),
            entry.surface_key("get_skill_file", {"skill_id": "oda", "path": "a.md", "offset": 0}): (
                answer("File a. Mentions get_skill_file in prose.")
            ),
            entry.surface_key(
                "get_skill_file",
                {"skill_id": "oda", "path": "a.md", "offset": 9, "digest": "d"},
            ): answer("File a, page two."),
            entry.surface_key("describe", {"x": 1}): answer("get_skill_file stays."),
        }
    )


@pytest.mark.parametrize(
    ("arguments", "text"),
    [
        ({"skill_id": "oda"}, _CALL_LINE.replace("get_skill_file", "get_skill")),
        (
            {"skill_id": "oda", "path": "a.md"},
            "File a. Mentions get_skill_file in prose.",
        ),
        ({"skill_id": "oda", "path": "a.md", "offset": 9, "digest": "d"}, "File a, page two."),
    ],
    ids=["first-page", "file", "file-continuation"],
)
async def test_the_recorded_surface_answers_the_planners_one_skill_tool(
    arguments: dict[str, Any], text: str
) -> None:
    """`path` picks the file entry, and only a page's printed call line is renamed."""
    surface = _recorded_surface()

    result = await surface.call_tool(op=GET_SKILL, arguments=arguments)

    assert result.text.endswith(text)
    assert surface.misses == []


async def test_the_recorded_surface_records_a_skill_file_page_under_the_file_key() -> None:
    """A skill file's page the recording lacks is called live as `get_skill`, the op
    data-mcp serves, with the arguments its key names, and kept under the key
    `get_skill_file`; data-mcp serves no tool named `get_skill_file`."""
    called: list[tuple[str, dict[str, Any]]] = []

    async def live(op: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        called.append((op, dict(arguments)))
        return {"is_error": False, "text": "File b.", "structured_content": None}

    surface = entry.RecordedSurface({}, live=live)

    result = await surface.call_tool(op=GET_SKILL, arguments={"skill_id": "oda", "path": "b.md"})

    arguments = {"skill_id": "oda", "path": "b.md", "offset": 0}
    assert called == [("get_skill", arguments)]
    assert list(surface.added) == [entry.surface_key("get_skill_file", arguments)]
    assert result.text == "File b."


async def test_the_recorded_surface_passes_other_calls_through_and_misses_what_it_lacks() -> None:
    surface = _recorded_surface()

    passed = await surface.call_tool(op="describe", arguments={"x": 1})
    with pytest.raises(ToolSurfaceUnavailableError):
        await surface.call_tool(op=GET_SKILL, arguments={"skill_id": "nope"})

    assert passed.text == "get_skill_file stays."
    assert surface.misses == [entry.surface_key("get_skill", {"skill_id": "nope"})]


def test_the_decision_rule_is_the_readmes_and_frozen() -> None:
    """The rule `decide.py` applies is the text the README states, and that text
    moves only with its pinned hash."""
    import hashlib  # noqa: PLC0415

    readme = (EVAL_DIR / "README.md").read_text(encoding="utf-8")

    assert f"```text\n{decide.RULE}```" in readme
    assert hashlib.sha256(decide.RULE.encode()).hexdigest() == decide.RULE_SHA256


def _decided(
    arm: str,
    task: str,
    rep: int,
    *,
    verdict: str = "match",
    wall_s: float = 10.0,
    thinking: int = 0,
    plans: int = 1,
    translation: dict[str, Any] | None = None,
    status: str = "ok",
    match: dict[str, Any] | None = None,
    stop_reason: str = "accepted",
    first_outcome: str | None = "ok",
) -> dict[str, Any]:
    return {
        "stop_reason": stop_reason,
        "first_outcome": first_outcome,
        "arm": arm,
        "task": task,
        "rep": rep,
        "status": status,
        "surface_misses": [],
        "draft_s": wall_s,
        "translation_s": 0.0,
        "calls": [{"thinking_tokens": thinking}],
        "plan_calls": plans,
        "treatment": dict(_TREATMENT),
        "translation": translation or {},
        "result_match": {"verdict": verdict, **(match or {})},
    }


_TREATMENT = {
    "surface": "live",
    "recordings": "2026-12-02",
    "stale_recordings": False,
    "day": "2026-12-02",
    "model": "gemini-3.8-flash",
    "revision": "abc1234",
    "planner_thinking_level": "LOW",
    "run_timeout_s": 300.0,
}


def _three_arms(**ours: Any) -> list[dict[str, Any]]:
    """Thirty-two tasks of two kinds, three repetitions each, every arm matching, `ours`
    applied to the arm's records."""
    return [
        _decided(name, f"t{task}", rep, **(ours if name == "candidate" else {}))
        for name in ("candidate", decide.BASELINE, decide.REPLICA)
        for task in range(32)
        for rep in (1, 2, 3)
    ]


_KINDS = {f"t{task}": "rank" if task < 16 else "share" for task in range(32)}


def _held(records: list[dict[str, Any]]) -> dict[int, bool]:
    decision = decide.decide(records, arm="candidate", kinds=_KINDS)
    return {item.number: item.holds for item in decision.items}


def test_an_arm_level_with_the_baseline_is_adopted() -> None:
    decision = decide.decide(_three_arms(), arm="candidate", kinds=_KINDS)

    assert decision.adopted


def test_a_kind_fails_on_a_net_loss_of_two_and_holds_on_a_gross_one() -> None:
    records = _three_arms()
    flips = {("candidate", "t0"): "mismatch", ("candidate", "t1"): "mismatch"}
    lost = [
        {**r, "result_match": {"verdict": flips.get((r["arm"], r["task"]), "match")}}
        for r in records
    ]
    # A rank task the baseline fails and the arm passes offsets one loss.
    offset = [
        {**r, "result_match": {"verdict": "mismatch"}}
        if r["arm"] in (decide.BASELINE, decide.REPLICA) and r["task"] == "t2"
        else r
        for r in lost
    ]

    assert _held(lost)[3] is False
    assert _held(offset)[3] is True


def test_p90_wall_time_may_rise_by_the_same_day_a_a_gap() -> None:
    records = _three_arms()
    slower = [{**r, "draft_s": 12.0} if r["arm"] == "candidate" else r for r in records]
    noisy = [{**r, "draft_s": 13.0} if r["arm"] == decide.REPLICA else r for r in slower]

    assert _held(slower)[5] is False
    assert _held(noisy)[5] is True


def test_long_reasoning_may_rise_by_two_points_plus_the_a_a_gap() -> None:
    records = _three_arms()
    # Three of ninety-six entries thinking long is 3.1 points: over 2, under 2 plus 3.1.
    one_long = [
        {**r, "calls": [{"thinking_tokens": 2_000}]}
        if r["arm"] == "candidate" and r["task"] == "t0"
        else r
        for r in records
    ]
    replica_long = [
        {**r, "calls": [{"thinking_tokens": 2_000}]}
        if r["arm"] == decide.REPLICA and r["task"] == "t31"
        else r
        for r in one_long
    ]

    assert _held(one_long)[6] is False
    assert _held(replica_long)[6] is True


def _stopped(code: str | None = None, **match: Any) -> dict[str, Any]:
    """A run that did not execute, ending on `code`: the arm's own loss."""
    return {"verdict": "not_executed", "match": {"failure_code": code, **match}}


def _unscored(**match: Any) -> dict[str, Any]:
    """A cell that dev failed on at every attempt: it counts for no arm."""
    return {"verdict": "unscored", "match": match}


def _decided_with(records: list[dict[str, Any]], arm: str, change: Any) -> list[dict[str, Any]]:
    return [change(r) if r["arm"] == arm else r for r in records]


def test_records_with_too_few_scored_tasks_are_refused_with_their_counts() -> None:
    few = [r for r in _three_arms() if int(r["task"][1:]) < decide.MIN_SCORED_TASKS - 1]

    with pytest.raises(decide.UndecidableError, match=r"29 tasks.*candidate 29, baseline 29"):
        decide.decide(few, arm="candidate", kinds=_KINDS)


def test_a_task_the_arm_has_no_reference_for_is_not_a_scored_task() -> None:
    unscored = _decided_with(
        _three_arms(),
        "candidate",
        lambda r: (
            {**r, "result_match": {"verdict": "no_reference"}}
            if r["task"] in ("t0", "t1", "t2")
            else r
        ),
    )

    with pytest.raises(decide.UndecidableError, match="29 tasks"):
        decide.decide(unscored, arm="candidate", kinds=_KINDS)


def test_an_entry_with_only_error_records_is_refused_until_a_run_of_it_succeeds() -> None:
    erred = _decided_with(
        _three_arms(),
        "candidate",
        lambda r: {**r, "status": "error"} if (r["task"], r["rep"]) == ("t0", 1) else r,
    )
    # Every arm voided the attempt once, so the voids are alike and the run decides.
    alike = [{**r, "status": "error"} for r in _three_arms() if (r["task"], r["rep"]) == ("t0", 1)]
    retried = [*alike, *_three_arms()]

    with pytest.raises(decide.UndecidableError, match="only error records"):
        decide.decide(erred, arm="candidate", kinds=_KINDS)
    assert decide.decide(retried, arm="candidate", kinds=_KINDS).adopted


def test_a_record_without_plan_calls_is_refused() -> None:
    bare = _decided_with(
        _three_arms(), "candidate", lambda r: {k: v for k, v in r.items() if k != "plan_calls"}
    )

    with pytest.raises(decide.UndecidableError, match="plan_calls"):
        decide.decide(bare, arm="candidate", kinds=_KINDS)


@pytest.mark.parametrize(
    "change",
    [
        {"surface": "recorded"},
        {"recordings": "2026-11-20"},
        {"stale_recordings": True},
        {"day": "2026-12-03"},
        {"model": "another-model"},
        {"revision": "abc1234+dirty.0f0f0f"},
        {"planner_thinking_level": "HIGH"},
        {"run_timeout_s": 600.0},
        None,
    ],
    ids=[
        "surface",
        "recording-set",
        "stale",
        "day",
        "model",
        "revision",
        "thinking-level",
        "run-timeout",
        "missing",
    ],
)
def test_arms_run_under_different_treatments_are_refused(change: dict[str, Any] | None) -> None:
    def other(r: dict[str, Any]) -> dict[str, Any]:
        if change is None:
            return {k: v for k, v in r.items() if k != "treatment"}
        return {**r, "treatment": {**r["treatment"], **change}}

    records = _decided_with(_three_arms(), decide.REPLICA, other)

    with pytest.raises(decide.UndecidableError, match="treatment"):
        decide.decide(records, arm="candidate", kinds=_KINDS)


def test_the_decision_names_the_tasks_scored_in_each_arm() -> None:
    decision = decide.decide(_three_arms(), arm="candidate", kinds=_KINDS)

    assert decision.scored == {"candidate": 32, decide.BASELINE: 32, decide.REPLICA: 32}
    assert "candidate 32" in decide.render(decision, "candidate")


async def test_a_record_states_its_plan_calls_and_treatment(tmp_path: Path) -> None:
    task = _task(_PLAIN)
    run = run_types.EntryRun(
        inputs="",
        stop_reason="accepted",
        error=None,
        accepted=True,
        output={},
        calls=[],
        wall_s=1.0,
        plan_calls=2,
        first_refusal=None,
        first_outcome=None,
    )
    record = run_types.entry_record(
        task=task,
        run=run,
        arm="a",
        rep=1,
        model="m",
        revision="r",
        experiment="e",
        treatment=_TREATMENT,
    )

    assert (record["plan_calls"], record["treatment"]) == (2, _TREATMENT)


@pytest.mark.parametrize("control", [decide.BASELINE, decide.REPLICA])
def test_a_control_arm_is_not_decided_against_itself(control: str) -> None:
    with pytest.raises(decide.UndecidableError, match="control arm"):
        decide.decide(_three_arms(), arm=control, kinds=_KINDS)


@pytest.mark.parametrize("dropped", [decide.REPLICA, "candidate"])
def test_arms_holding_different_tasks_and_repetitions_are_refused(dropped: str) -> None:
    records = [
        r for r in _three_arms() if not (r["arm"] == dropped and (r["task"], r["rep"]) == ("t4", 2))
    ]

    with pytest.raises(decide.UndecidableError, match="same tasks and repetitions"):
        decide.decide(records, arm="candidate", kinds=_KINDS)


def test_a_repetition_past_the_entry_repetitions_is_not_read() -> None:
    """Extra repetitions are left out of every figure: read, these would lose three
    tasks net, past the limit."""
    extra = [
        _decided("candidate", task, rep, verdict="mismatch")
        for task in ("t0", "t1", "t2")
        for rep in range(4, 9)
    ]

    assert decide.decide([*_three_arms(), *extra], arm="candidate", kinds=_KINDS).adopted


def _with_cells(
    records: list[dict[str, Any]], arm: str, cells: list[tuple[str, int]], **ending: Any
) -> list[dict[str, Any]]:
    """`records` with `arm`'s `cells` ending on `ending`."""
    drop = {(arm, task, rep) for task, rep in cells}
    kept = [r for r in records if (r["arm"], r["task"], r["rep"]) not in drop]
    return kept + [_decided(arm, task, rep, **ending) for task, rep in cells]


def test_a_stop_no_run_gets_past_is_the_arms_loss_and_a_faulted_cell_is_not() -> None:
    cells = [(task, rep) for task in ("t0", "t1") for rep in (1, 2, 3)]
    stopped = _with_cells(_three_arms(), "candidate", cells, **_stopped("step_refused"))
    unscored = _with_cells(_three_arms(), "candidate", cells, **_unscored())

    # Two rank tasks lost net is the kind's limit.
    assert not decide.decide(stopped, arm="candidate", kinds=_KINDS).adopted
    with pytest.raises(decide.UndecidableError, match="unscored"):
        decide.decide(unscored, arm="candidate", kinds=_KINDS)


def test_a_task_left_out_by_name_leaves_all_three_arms_and_is_named_in_the_decision() -> None:
    records = _with_cells(_three_arms(), "candidate", [("t0", 1)], **_unscored())

    decision = decide.decide(records, arm="candidate", kinds=_KINDS, leave_out=["t0"])

    assert decision.adopted
    assert decision.left_out == ("t0",)
    assert decision.scored == {"candidate": 31, decide.BASELINE: 31, decide.REPLICA: 31}
    assert "t0" in decide.render(decision, "candidate")


def test_a_task_with_no_faulted_cell_cannot_be_left_out_and_the_cap_holds() -> None:
    clean = _three_arms()
    with pytest.raises(decide.UndecidableError, match="hold no unscored cell"):
        decide.decide(clean, arm="candidate", kinds=_KINDS, leave_out=["t0"])

    names = [f"t{task}" for task in range(4)]
    cells = [(name, 1) for name in names]
    many = _with_cells(clean, "candidate", cells, **_unscored())
    with pytest.raises(decide.UndecidableError, match="more than 10%"):
        decide.decide(many, arm="candidate", kinds=_KINDS, leave_out=names)


def test_an_entry_that_never_finished_a_call_counts_as_long_in_every_arm() -> None:
    records = _three_arms()
    unfinished = [
        {**r, "calls": [{"thinking_tokens": None}]}
        if r["arm"] == "candidate" and r["task"] in {"t0", "t1", "t2", "t3"}
        else r
        for r in records
    ]

    assert _held(records)[6] is True
    assert _held(unfinished)[6] is False


def test_the_rule_names_each_stage_and_the_readme_carries_it() -> None:
    readme = (EVAL_DIR / "README.md").read_text(encoding="utf-8")

    for stage in ("Draft:", "Translation:", "Run:"):
        assert stage in decide.RULE
    assert "--leave-out-task" in decide.RULE
    assert "--leave-out-task" in readme


def test_graph_recordings_gate_flags_v1_links_in_recordings_and_answers(tmp_path: Path) -> None:
    old_case = tmp_path / "aggregate" / "old"
    (old_case / "answers").mkdir(parents=True)
    (old_case / "recording.json").write_text(
        json.dumps(
            {
                "items": [{"links": {"documentation": "/api/graph/node/a"}}],
            }
        )
    )
    (old_case / "answers" / "legacy.json").write_text(
        json.dumps(
            {
                "links": {"children": "https://developmentfinance.org/api/v1/graph/node/a/members"},
            }
        )
    )
    new_case = tmp_path / "aggregate" / "new"
    new_case.mkdir()
    (new_case / "recording.json").write_text(
        json.dumps(
            {
                "links": {"documentation": "/v2/graph/node/detail?id=n"},
            }
        )
    )

    faults = validate.graph_recording_faults(tmp_path)

    assert len(faults) == 2
    assert faults[0].startswith("aggregate/old/answers/legacy.json")
    assert faults[1].startswith("aggregate/old/recording.json")
    assert not validate.graph_recording_faults(tmp_path, tasks={"new"})


async def test_sector_planner_cases_replay_the_local_v2_graph_projection() -> None:
    projection = await graph_v2_fixture.replay()
    tasks = [task for task in recordings_.load_tasks() if task.id in projection]

    assert set(projection) == {task.id for task in tasks}
    assert len(tasks) == 2
    for task in tasks:
        archived = recordings_.load_recording(task.id)["translation"]["nodes"]
        assert set(projection[task.id]) == set(archived)
        assert all(
            node["links"]["children"].startswith("/api/graph/") for node in archived.values()
        )
    assert await validate.check_all(tasks, coverage=False, graph_projections=projection) == {}
