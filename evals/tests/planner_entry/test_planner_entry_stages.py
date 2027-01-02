"""The planner-entry gate's three stages (`evals/src/evals/planner_entry`): a fault of dev in the
draft voids the attempt, a fault in translation or in the run of the plan runs that
stage again on the same plan, and a cell still faulted is unscored and refused by
`decide.py` unless a task is left out by name. No network."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from common.apis.errors import LiveApisError
from common.materialisation.records.record_lookup import record_lookup_client
from data_mcp.get_data.digest import DEGRADED_FRAME_NOTE
from evals.planner_entry import (
    attribution,
    cells,
    decide,
    entry,
    minimal_entry,
    recordings,
    run,
    run_types,
    validate,
)
from evals.planner_entry import live_surface as live
from evals.planner_entry import score_result as score
from evals.planner_entry.entry import apis_key
from google.genai import errors as genai_errors
from harness.agents.models.gemini_agent import EmptyResponseError
from harness.agents.planner.draft.model import Readings
from harness.agents.planner.draft.project import project
from harness.agents.planner.submit.chain import Proposal
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSurfaceUnavailableError
from testkit.v2_contract import dataset_created, search_answer

TASK = "share-health-oda-kenya"
# Its draft reads a skill and its translation makes calls, so each stage reads dev.
PLAIN = "series-oda-germany-kenya"
# The calls one translation of it makes: the search for its one dataset, and, since the plan
# covers several years, the edit reading that dataset in constant prices.
TRANSLATION_CALLS = 2
# The spec id the fake dev registers, which no recording holds.
DEFINED = "spec_" + "1" * 8


class _Dev:
    """The live surface over a task's recording: the planner's tool calls and the
    translation's calls answer from it. The first `degrade[stage]` answers of a stage
    (`draft`, `translate`) carry the note that a frame was not fetched."""

    def __init__(
        self,
        recording: dict[str, Any],
        schemas: list[Any],
        degrade: dict[str, int],
        hang: int = 0,
    ):
        self.recording = recording
        self.hang = hang
        self.translate_calls = 0
        self.planner = entry.RecordedSurface(recording.get("tools") or {})
        self.translation = entry.TranslationCalls(
            recording.get("translation") or {}, schemas=schemas
        )
        self.degrade = dict(degrade)
        self.misses: list[str] = []
        # The definitions registered in this "process", and whether dev has stopped
        # answering.
        self.registered: set[str] = set()
        self.down = False
        # Dev stops answering from this translation call on, when set.
        self.down_at = 0

        async def up() -> None:
            if self.down:
                raise live.DevApisUnavailableError("dev stopped answering")

        self.watchdog = SimpleNamespace(check_now=up)

    async def list_tools(self) -> list[Any]:
        return await self.translation.list_tools()

    async def resolve_entities(self, scope: Any) -> Any:
        return await self.translation.resolve_entities(scope)

    async def describe_nodes(self, dcids: Any) -> Any:
        return await self.translation.describe_nodes(dcids)

    async def call_tool(self, *, op: Any, arguments: Any, on_progress: Any = None) -> Any:
        if op == "resolve_definition" and str(arguments.get("spec_id")).startswith(DEFINED):
            self.registered.add(arguments["spec_id"])
            return ToolCallResult(is_error=False, text="registered")
        try:
            result = await self.planner.call_tool(op=op, arguments=arguments)
            stage = "draft"
        except ToolSurfaceUnavailableError:
            self.planner.misses.clear()
            result = await self.translation.call_tool(
                op=op, arguments=arguments, on_progress=on_progress
            )
            stage = "translate"
            self.translate_calls += 1
            if self.down_at and self.translate_calls >= self.down_at:
                self.down = True
            if self.hang > 0:
                self.hang -= 1
                await asyncio.sleep(30)
        if self.degrade.get(stage, 0) > 0:
            self.degrade[stage] -= 1
            result = result.model_copy(update={"text": f"{result.text}\n\n{DEGRADED_FRAME_NOTE}"})
        return result


async def _matches_when_compiled(task: Any, run_: Any) -> Any:
    compiled = run_.plan is not None and run_.plan.get("workflow") is not None
    return score.ResultMatch(score.Verdict.MATCH if compiled else score.Verdict.MISMATCH)


async def _program(task: Any) -> dict[str, Any]:
    """The task's reference payload as a program of the served planner
    (`harness.agents.planner.draft.project.project`), over the readings the task's entry opens
    on."""
    served = await validate.served_state(task, recordings.load_recording(task.recording_id))
    proposal = Proposal(**task.reference_payload)
    return project(proposal, Readings.from_state(served.state)).model_dump(
        mode="json", by_alias=True, exclude_defaults=True
    )


async def _cells(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    degrade: dict[str, int],
    passes: int,
    scorer: Any = None,
    timeout: float = 60.0,
    hang: int = 0,
    arms: dict[str, Any] | None = None,
    devs: list[Any] | None = None,
    model_error: Exception | None = None,
    down: bool = False,
    down_at: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """One cell of the plain task run for `passes` passes against a dev that degrades
    the answers `degrade` says: its records, and how many requests the model got."""
    entry.quiet_logs()
    tmp_path.mkdir(parents=True, exist_ok=True)
    task = next(t for t in recordings.load_tasks() if t.id == PLAIN)
    steps = [[("get_skill", {"skill_id": "oda-dac2a"})], [("plan", await _program(task))]]
    model = validate.ScriptedModel(steps * 3)
    if model_error is not None:

        async def failing(**_: Any) -> Any:
            raise model_error

        model.client.aio.models.generate_content_stream = failing

    async def no_texts(*_: Any, **__: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(minimal_entry, "live_client", lambda: model.client)
    monkeypatch.setattr(run, "read_texts", no_texts)
    monkeypatch.setattr(run, "departures", lambda *_: [])
    dev = _Dev(recordings.load_recording(task.id), await run.tool_schemas(), degrade, hang)
    dev.down = down
    dev.down_at = down_at
    if devs is not None:
        devs.append(dev)
    for name, arm in (arms or {}).items():
        monkeypatch.setitem(run.ARMS, name, arm)
    args = argparse.Namespace(
        out=tmp_path, run_timeout=timeout, concurrency=1, reps=1, passes=passes
    )
    # The process's dfo-apis client, which a run on dev reads route 5 and route 6 through,
    # answers from the recording.
    async with dev.planner.apis():
        await run._run_all(
            args,
            [task],
            list(arms or ["baseline"]),
            broken_arm=None,
            scorer=scorer or _matches_when_compiled,
            live=dev,
            recorded=run.RecordingSet(),
        )
    records = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    return records, len(model.requests)


async def test_a_translation_fault_runs_translation_again_and_the_model_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, once = await _cells(tmp_path / "clean", monkeypatch, degrade={}, passes=2)
    records, asked = await _cells(
        tmp_path / "faulted", monkeypatch, degrade={"translate": 1}, passes=2
    )

    (record,) = records
    assert (record["status"], record["result_match"]["verdict"]) == ("ok", "match")
    assert record["faults"]["translate"], "the fault stays in the record for diagnosis"
    assert asked == once


async def test_a_cell_whose_translation_always_faults_is_unscored_and_a_later_pass_settles_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, once = await _cells(tmp_path / "clean", monkeypatch, degrade={}, passes=2)
    # Every call of each attempt of the first pass is a fault, and the second pass finds dev
    # well.
    faults = run.STAGE_ATTEMPTS * TRANSLATION_CALLS
    records, asked = await _cells(
        tmp_path / "faulted", monkeypatch, degrade={"translate": faults}, passes=2
    )

    first, second = records
    assert first["result_match"]["verdict"] == "unscored"
    assert first["translation_snapshot"]
    assert second["result_match"]["verdict"] == "match"
    assert not second.get("translation_snapshot")
    assert asked == once


async def test_a_cell_whose_translation_faults_on_every_pass_stays_unscored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records, _ = await _cells(tmp_path, monkeypatch, degrade={"translate": 100}, passes=2)

    assert {r["result_match"]["verdict"] for r in records} == {"unscored"}


async def test_a_draft_fault_voids_the_attempt_and_it_is_drafted_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, once = await _cells(tmp_path / "clean", monkeypatch, degrade={}, passes=2)
    records, asked = await _cells(tmp_path / "faulted", monkeypatch, degrade={"draft": 1}, passes=2)

    assert [r["status"] for r in records] == ["error", "ok"]
    assert records[0]["result_match"] is None
    assert records[0]["faults"]["draft"]
    assert asked == 2 * once


_DEGRADED = {"kind": "degraded_fetch", "detail": "get_data"}


def _stop(
    cause: str | None, code: str | None = "step_refused", reason: str = "refused at s"
) -> Any:
    return score.RunFailure(reason, code=code, cause=cause)


@pytest.mark.parametrize(
    ("script", "verdict", "runs"),
    [
        # A result that saw a degraded fetch is no verdict: it runs again.
        pytest.param(
            [("result", [_DEGRADED]), ("result", [])], "match", 2, id="result-faulted-once"
        ),
        pytest.param([("result", [_DEGRADED])] * 6, "unscored", 6, id="result-faulted-always"),
        pytest.param(
            [(_stop("transient", "transport_failed"), [])] * 6,
            "unscored",
            6,
            id="transient-stop",
        ),
        # A stop the executor calls data, with no fault seen, is a verdict at once.
        pytest.param([(_stop("data", "requirement_unmet"), [])], "not_executed", 1, id="data-stop"),
        # A stop no run gets past, seen twice with no fault, is the arm's.
        pytest.param([(_stop(None), [])] * 3, "not_executed", 2, id="harness-stop-reproduced"),
        pytest.param(
            [(_stop(None, "run_abandoned"), [])] * 3,
            "not_executed",
            2,
            id="abandoned-without-fault",
        ),
        pytest.param(
            [(_stop(None, "run_abandoned"), [{"kind": "transport_failure", "detail": "x"}])] * 6,
            "unscored",
            6,
            id="abandoned-by-transport",
        ),
        # A fault between two fault-free stops buys a run and does not clear them.
        pytest.param(
            [(_stop(None), []), (_stop(None), [_DEGRADED]), (_stop(None), [])],
            "not_executed",
            3,
            id="fault-between-reproduced-stops",
        ),
        pytest.param(
            [(_stop(None), [_DEGRADED]), (_stop(None), [])],
            "not_executed",
            3,
            id="fault-then-reproduced-stop",
        ),
        # One fault-free stop and faults after it do not reproduce anything.
        pytest.param(
            [(_stop(None), []), *[(_stop(None), [_DEGRADED])] * 5],
            "unscored",
            6,
            id="one-stop-then-faults",
        ),
        # A refusal the harness wrote or the executor calls transient is dev's, however
        # often it repeats.
        pytest.param([(_stop("harness"), [])] * 6, "unscored", 6, id="harness-cause-is-dev"),
        pytest.param([(_stop(None, "internal"), [])] * 6, "unscored", 6, id="internal-is-dev"),
        # A stop reproduces as the same code and cause, whatever its message says; no code
        # never does.
        pytest.param(
            [(_stop(None, None), [])] * 3, "not_executed", 3, id="no-code-never-reproduces"
        ),
        pytest.param(
            [(_stop(None, "c", reason=f"prose {i} at s"), []) for i in range(3)],
            "not_executed",
            2,
            id="another-message-of-the-same-code-reproduces",
        ),
        # Three fault-free stops with three codes are the arm's after three runs.
        pytest.param(
            [(_stop(None, code), []) for code in ("a", "b", "c")],
            "not_executed",
            3,
            id="three-different-stops",
        ),
    ],
)
def test_a_run_that_is_no_verdict_runs_again_and_is_lost_or_unscored_by_what_was_seen(
    script: list[Any], verdict: str, runs: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = score.ReferenceFile.load(TASK)
    assert stored is not None
    made: list[Any] = []

    async def execute(plan: Any, *, live: Any) -> Any:
        made.append(plan)
        answer, faults = script[min(len(made), len(script)) - 1]
        return (stored.references[0].result if answer == "result" else answer), faults

    monkeypatch.setattr(score, "workflow_revision", lambda workflow: "not a reference's")
    monkeypatch.setattr(score, "_execute", execute)
    found = asyncio.run(
        score.score_plan(SimpleNamespace(workflow=object()), task_id=TASK, live=None)
    )

    assert (found.verdict.value, len(made)) == (verdict, runs)
    assert found.faulted_stage == ("execute" if verdict == "unscored" else None)


def test_two_arms_that_compile_one_workflow_run_it_once_and_share_its_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = score.ReferenceFile.load(TASK)
    assert stored is not None
    made: list[Any] = []

    async def execute(plan: Any, *, live: Any) -> Any:
        made.append(plan)
        await asyncio.sleep(0)
        return stored.references[0].result, []

    monkeypatch.setattr(score, "workflow_revision", lambda workflow: "not a reference's")
    monkeypatch.setattr(score, "_execute", execute)
    verdicts = score.VerdictStore()
    plan = SimpleNamespace(workflow=object())

    async def both() -> list[Any]:
        return await asyncio.gather(
            *(score.score_plan(plan, task_id=TASK, live=None, verdicts=verdicts) for _ in range(2))
        )

    first, second = asyncio.run(both())

    assert len(made) == 1
    assert first.record() == second.record()
    assert first.verdict is score.Verdict.MATCH


def _cell_record(arm: str, task: str, rep: int, verdict: str = "match") -> dict[str, Any]:
    return {
        "schema": run_types.RECORD_SCHEMA,
        "arm": arm,
        "task": task,
        "rep": rep,
        "status": "ok",
        "surface_misses": [],
        "wall_s": 10.0,
        "draft_s": 8.0,
        "translation_s": 2.0,
        "calls": [{"thinking_tokens": 0}],
        "plan_calls": 1,
        "treatment": {"surface": "live"},
        "result_match": {"verdict": verdict},
    }


def _three_arms(unscored: tuple[str, int] | None = None) -> list[dict[str, Any]]:
    return [
        _cell_record(
            arm,
            f"t{task}",
            rep,
            "unscored" if arm == "candidate" and (f"t{task}", rep) == unscored else "match",
        )
        for arm in ("candidate", "baseline", "baseline-replica")
        for task in range(32)
        for rep in (1, 2, 3)
    ]


def _decided(tmp_path: Path, records: list[dict[str, Any]], *extra: str) -> int:
    (tmp_path / "records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return decide.main(["--run", str(tmp_path), "--arm", "candidate", *extra])


def test_decide_refuses_an_unscored_cell_unless_its_task_is_left_out_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = _three_arms(unscored=("t0", 1))

    assert _decided(tmp_path, records) == 2
    assert "t0" in capsys.readouterr().err
    assert _decided(tmp_path, records, "--leave-out-task", "t0") == 0
    assert "t0" in capsys.readouterr().out
    # A task with no faulted cell cannot be dropped, and the drops are capped.
    assert _decided(tmp_path, records, "--leave-out-task", "t0", "--leave-out-task", "t5") == 2
    many = [
        r | {"result_match": {"verdict": "unscored"}}
        if r["arm"] == "candidate" and r["task"] in {"t0", "t1", "t2", "t3"} and r["rep"] == 1
        else r
        for r in records
    ]
    drops = [arg for task in ("t0", "t1", "t2", "t3") for arg in ("--leave-out-task", task)]
    assert _decided(tmp_path, many, *drops) == 2


def test_one_function_names_the_cells_that_count_and_why_each_other_does_not() -> None:
    records = [
        _cell_record("a", "t0", 1),
        _cell_record("a", "t1", 1, "unscored"),
        {**_cell_record("a", "t2", 1), "status": "error"},
        {**_cell_record("a", "t3", 1), "surface_misses": ["a call"]},
        # A later record that did not error replaces an earlier error.
        {**_cell_record("a", "t4", 1), "status": "error"},
        _cell_record("a", "t4", 1),
    ]

    found = cells.scored_cells(records, ["a"])

    assert [r["task"] for r in found.scored("a")] == ["t0", "t4"]
    assert found.with_reason(cells.UNSCORED) == [("a", "t1", 1)]
    assert found.with_reason(cells.ERRORED) == [("a", "t2", 1)]
    assert found.with_reason(cells.MISSED) == [("a", "t3", 1)]


async def test_a_translation_the_time_limit_cancels_runs_again_outside_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, once = await _cells(tmp_path / "clean", monkeypatch, degrade={}, passes=1)
    # The first translation call hangs past the entry's limit; the draft is done by
    # then, since the plan is recorded before translation starts.
    records, asked = await _cells(
        tmp_path / "cancelled", monkeypatch, degrade={}, passes=1, timeout=1.5, hang=1
    )

    (record,) = records
    assert (record["status"], record["stop_reason"]) == ("ok", "accepted")
    assert record["result_match"]["verdict"] == "match"
    assert record["translation_error"] is None
    assert record["treatment"]["references"] == score.references_digest([PLAIN])
    assert asked == once


def _raising(fault: bool) -> Any:
    """An arm whose entry raised, having seen a fault of dev in its draft when `fault`."""

    async def entry_(task: Any, recording: Any, surface: Any, *, settings: Any) -> Any:
        if fault:
            surface.tools.faults.append({"kind": "transport_failure", "detail": "call_tool"})
        return run_types.EntryRun(
            inputs="",
            stop_reason="error",
            error="ValueError: the model refused the request",
            accepted=False,
            output=None,
            calls=[],
            wall_s=0.1,
            plan_calls=0,
            first_refusal=None,
            first_outcome=None,
        )

    return SimpleNamespace(name="raising", edits=(), entry=entry_)


async def test_an_exception_no_watch_saw_dev_cause_is_the_arms_loss_and_one_it_did_is_void(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ours, _ = await _cells(
        tmp_path / "arm", monkeypatch, degrade={}, passes=2, arms={"raising": _raising(False)}
    )
    voided, _ = await _cells(
        tmp_path / "dev", monkeypatch, degrade={}, passes=2, arms={"raising": _raising(True)}
    )

    (lost,) = ours
    assert (lost["status"], lost["result_match"]["verdict"]) == ("ok", "not_executed")
    assert lost["result_match"]["failure_code"] == "entry_raised"
    assert [r["status"] for r in voided] == ["error", "error"]


def _reporting(draft_faults: int) -> Any:
    """An arm whose entry reports a fault of dev it counts as its draft's, such as a
    translation before its last (`minimal_entry`), on its first `draft_faults` runs.
    Its first plan call was cut off before it answered, so its proposal is `None`."""
    left = [draft_faults]

    async def entry_(task: Any, recording: Any, surface: Any, *, settings: Any) -> Any:
        faulted = left[0] > 0
        left[0] -= 1
        fault = {"kind": "transient_answer", "detail": "translation 1: transient"}
        return run_types.EntryRun(
            inputs="",
            stop_reason="no_plan",
            error=None,
            accepted=False,
            output=None,
            calls=[],
            wall_s=0.1,
            plan_calls=2,
            first_refusal=None,
            first_outcome=None,
            faults={"draft": [fault] if faulted else [], "translate": []},
            fields={"proposals": [None, {"outcome": "ok", "code": None}]},
        )

    return SimpleNamespace(name="reporting", edits=(), entry=entry_)


async def test_a_draft_fault_the_entry_reports_voids_the_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records, _ = await _cells(
        tmp_path, monkeypatch, degrade={}, passes=2, arms={"reporting": _reporting(1)}
    )

    assert [r["status"] for r in records] == ["error", "ok"]
    assert records[0]["error"].startswith("draft fault")
    assert records[0]["faults"]["draft"] and not records[1]["faults"]["draft"]


async def test_an_unscored_run_stage_is_run_again_with_no_translation_and_keeps_no_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = [
        score.ResultMatch(score.Verdict.UNSCORED, faulted_stage=score.EXECUTE_STAGE),
        score.ResultMatch(score.Verdict.MATCH),
    ]

    async def scorer(task: Any, run_: Any) -> Any:
        return answers.pop(0)

    devs: list[Any] = []
    records, _ = await _cells(tmp_path, monkeypatch, degrade={}, passes=2, scorer=scorer, devs=devs)

    first, second = records
    assert first["result_match"]["faulted_stage"] == "execute"
    assert first["translation_snapshot"] is None
    assert second["result_match"]["verdict"] == "match"
    # The one translation, whose price edit is the one definition the entry held, and the
    # second pass's registration of that definition, which a new process does not hold.
    [definition] = first["definitions"]
    assert definition["set"]["unit"]["prices"] == "constant"
    assert devs[0].translate_calls == TRANSLATION_CALLS + 1


def test_a_snapshot_is_kept_only_for_an_unscored_translation() -> None:
    def record(match: Any) -> Any:
        found = run_types.EntryRun(
            inputs="",
            stop_reason="accepted",
            error=None,
            accepted=True,
            output=None,
            calls=[],
            wall_s=1.0,
            plan_calls=1,
            first_refusal=None,
            first_outcome=None,
            snapshot={"state": 1},
            result_match=match,
        )
        return run_types.entry_record(
            task=SimpleNamespace(id="t"),
            run=found,
            arm="a",
            rep=1,
            model="m",
            revision="r",
            experiment="e",
            treatment={},
        )["translation_snapshot"]

    unscored = score.Verdict.UNSCORED
    assert record(score.ResultMatch(unscored, faulted_stage=score.TRANSLATE_STAGE)) == {"state": 1}
    assert record(score.ResultMatch(unscored, faulted_stage=score.EXECUTE_STAGE)) is None
    assert record(score.ResultMatch(score.Verdict.MATCH)) is None


def test_a_session_state_the_store_refuses_ends_the_entry_untranslated() -> None:
    sent: list[Any] = []

    async def translate(call: Any) -> dict[str, object]:
        sent.append(call)
        return {"outcome": "ok"}

    translation = minimal_entry._Translation(SimpleNamespace(misses=[]), translate=translate)
    call = SimpleNamespace(state={"eval:unstorable": float("nan")}, call_id="c1")

    with pytest.raises(minimal_entry.TranslationRaised):
        asyncio.run(translation(call))

    assert sent == []
    assert translation.last is not None
    assert "not storable" in (translation.last["error"] or "")


def test_a_directory_that_joins_two_invocations_is_refused(
    tmp_path: Path,
) -> None:
    def refused(records: list[dict[str, Any]], match: str) -> None:
        with pytest.raises(decide.UndecidableError, match=match):
            decide.decide(records, arm="candidate", kinds={f"t{i}": "rank" for i in range(32)})

    base = _three_arms()
    other_experiment = [
        {**r, "experiment": "second"} if (r["arm"], r["rep"]) == ("baseline", 3) else r
        for r in base
    ]
    twice = [*base, _cell_record("candidate", "t0", 1)]
    short = [r for r in base if not (r["task"] == "t5" and r["rep"] == 3)]
    inputs = [
        {**r, "inputs": "b"} if r["arm"] == "baseline-replica" and r["task"] == "t1" else r
        for r in base
    ]
    missed = [
        {**r, "surface_misses": ["a call"]}
        if (r["arm"], r["task"], r["rep"]) == ("candidate", "t2", 1)
        else r
        for r in base
    ]

    refused(other_experiment, "more than one experiment")
    refused(twice, "more than one scored record")
    refused(short, "lack repetitions")
    refused(inputs, "different inputs")
    refused(missed, "missed their recording")


def test_a_lost_task_with_no_kind_is_refused_and_the_kind_limit_is_in_the_item_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lost = [
        {**r, "result_match": {"verdict": "mismatch"}}
        if r["arm"] == "candidate" and r["task"] == "t0"
        else r
        for r in _three_arms()
    ]
    kinds = {f"t{i}": "rank" for i in range(1, 32)}

    with pytest.raises(decide.UndecidableError, match="no kind"):
        decide.decide(lost, arm="candidate", kinds=kinds)

    monkeypatch.setattr(decide, "KIND_NET_LOSS", 7)
    decision = decide.decide(
        _three_arms(), arm="candidate", kinds={f"t{i}": "rank" for i in range(32)}
    )
    assert "loses 7 net" in decision.items[2].figures


def test_one_invocation_runs_the_arm_the_baseline_and_the_replica(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    async def ran(args: Any, tasks: Any, arms: list[str], **_: Any) -> int:
        seen.append(arms)
        return 0

    monkeypatch.setitem(run.ARMS, "candidate", run.ARMS["baseline"])
    monkeypatch.setattr(run, "run_all", ran)
    monkeypatch.setattr(run, "read_records", lambda paths: [])
    monkeypatch.setattr(run, "write_summary", lambda *_, **__: "summary")

    run.main(["candidate", "--only", PLAIN, "--out", str(tmp_path)])

    assert seen == [["candidate", "baseline", "baseline-replica"]]


def test_a_verdict_is_read_only_against_the_references_it_was_reached_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = score.ReferenceFile.load(TASK)
    assert stored is not None
    made: list[Any] = []

    async def execute(plan: Any, *, live: Any) -> Any:
        made.append(plan)
        return stored.references[0].result, []

    changed = tmp_path / "changed"
    target = score.reference_path(TASK, changed)
    target.parent.mkdir(parents=True)
    target.write_text(score.reference_path(TASK).read_text("utf-8") + "\n", encoding="utf-8")
    monkeypatch.setattr(score, "workflow_revision", lambda workflow: "not a reference's")
    monkeypatch.setattr(score, "_execute", execute)
    verdicts = score.VerdictStore()
    plan = SimpleNamespace(workflow=object())

    async def scored(cases: Path) -> Any:
        return await score.score_plan(plan, task_id=TASK, live=None, cases=cases, verdicts=verdicts)

    asyncio.run(scored(recordings.CASES_DIR))
    asyncio.run(scored(recordings.CASES_DIR))
    asyncio.run(scored(changed))

    assert len(made) == 2


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        pytest.param(genai_errors.ClientError(429, {}), True, id="429"),
        pytest.param(genai_errors.ServerError(500, {}), True, id="500"),
        pytest.param(genai_errors.ServerError(503, {}), True, id="503"),
        pytest.param(httpx.ConnectError("refused"), True, id="connect"),
        pytest.param(httpx.ReadTimeout("slow"), True, id="read-timeout"),
        pytest.param(ConnectionResetError("reset"), True, id="connection-reset"),
        pytest.param(genai_errors.ClientError(400, {}), False, id="400"),
        pytest.param(genai_errors.ClientError(404, {}), False, id="404"),
        pytest.param(TimeoutError("first chunk"), False, id="first-chunk-timeout"),
        pytest.param(EmptyResponseError("no answer"), False, id="empty-response"),
        pytest.param(ValueError("the plan is odd"), False, id="other"),
        pytest.param(None, False, id="none"),
    ],
)
def test_a_provider_transient_of_the_model_is_a_fault_and_nothing_else_is(
    error: BaseException | None, transient: bool
) -> None:
    assert attribution.observed_fault(error=error) is transient
    if error is not None:
        wrapped = RuntimeError("the planner failed")
        wrapped.__cause__ = error
        assert attribution.observed_fault(error=wrapped) is transient


@pytest.mark.parametrize(
    ("error", "statuses"),
    [
        pytest.param(genai_errors.ServerError(503, {}), ["error", "error"], id="503-voids"),
        pytest.param(genai_errors.ClientError(400, {}), ["ok"], id="400-is-the-arms-loss"),
    ],
)
async def test_a_model_client_error_voids_the_attempt_only_when_it_is_the_providers(
    error: Exception,
    statuses: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records, _ = await _cells(tmp_path, monkeypatch, degrade={}, passes=2, model_error=error)

    assert [r["status"] for r in records] == statuses
    if statuses == ["ok"]:
        assert records[0]["result_match"]["failure_code"] == "entry_raised"


async def test_a_plan_that_fails_to_validate_is_the_arms_loss() -> None:
    task = SimpleNamespace(id=TASK, first_proposal_refusal=None)
    broken = SimpleNamespace(plan={"workflow": "not a workflow"}, compiled=True, translation=None)

    found = await score.result_scorer(live=object())(task, broken)

    assert (found.verdict, found.failure_code) == (score.Verdict.NOT_EXECUTED, "plan_invalid")


async def test_a_bug_in_scoring_aborts_the_run_and_leaves_the_records_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scorer(task: Any, run_: Any) -> Any:
        raise RuntimeError("the scorer broke")

    with pytest.raises(run.ScoringError) as raised:
        await _cells(tmp_path, monkeypatch, degrade={}, passes=1, scorer=scorer)

    assert PLAIN in str(raised.value)
    assert "baseline" in str(raised.value)
    assert "the scorer broke" in str(raised.value)
    assert not (tmp_path / "records.jsonl").exists() or not (tmp_path / "records.jsonl").read_text()


def test_the_run_exits_non_zero_and_names_the_arm_and_task_when_scoring_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def ran(*_: Any, **__: Any) -> int:
        raise run.ScoringError("scoring baseline on a-task raised RuntimeError: boom")

    monkeypatch.setattr(run, "run_all", ran)

    code = run.main(["baseline", "--only", PLAIN, "--out", str(tmp_path)])

    assert code == 1
    assert "scoring baseline on a-task" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("cause", "code", "dev"),
    [
        ("transient", None, True),
        ("harness", None, True),
        ("data", None, False),
        (None, "internal", True),
        (None, "step_refused", False),
        (None, None, False),
    ],
)
def test_a_refusal_is_dev_s_when_its_cause_or_code_says_so(
    cause: str | None, code: str | None, dev: bool
) -> None:
    assert attribution.refusal_is_dev_fault(cause=cause, code=code) is dev
    assert attribution.observed_fault(cause=cause, code=code) is dev


def test_a_model_error_is_followed_through_its_cause_and_not_its_context() -> None:
    caused = RuntimeError("the planner failed")
    caused.__cause__ = genai_errors.ServerError(503, {})
    context_only = RuntimeError("the planner failed")
    context_only.__context__ = genai_errors.ServerError(503, {})

    assert attribution.model_transient(caused)
    assert not attribution.model_transient(context_only)


async def _unscored_then(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    second: Any,
    down_from_start: bool = False,
) -> tuple[list[dict[str, Any]], Any]:
    """A first process whose run stage faulted, and a second one, a fresh dev with no
    registered definition, that runs the unscored cell again and scores it with `second`."""

    async def first(task: Any, run_: Any) -> Any:
        return score.ResultMatch(score.Verdict.UNSCORED, faulted_stage=score.EXECUTE_STAGE)

    await _cells(tmp_path, monkeypatch, degrade={}, passes=1, scorer=first)
    path = tmp_path / "records.jsonl"
    (written,) = [json.loads(line) for line in path.read_text().splitlines()]
    written["definitions"] = [{"spec_id": DEFINED + "aa", "identity": {}}]
    path.write_text(json.dumps(written) + "\n", encoding="utf-8")
    devs: list[Any] = []

    async def scorer(task: Any, run_: Any) -> Any:
        return await second(devs[0])

    await _cells(
        tmp_path, monkeypatch, degrade={}, passes=1, scorer=scorer, devs=devs, down=down_from_start
    )
    return [json.loads(line) for line in path.read_text().splitlines()], devs[0]


async def test_a_run_stage_scored_again_in_a_fresh_process_registers_the_definitions_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def second(dev: Any) -> Any:
        # The plan runs only against the definitions this process holds.
        held = bool(dev.registered)
        return score.ResultMatch(score.Verdict.MATCH if held else score.Verdict.UNSCORED)

    records, dev = await _unscored_then(tmp_path, monkeypatch, second=second)

    first, rescored = records
    assert first["result_match"]["verdict"] == "unscored"
    assert rescored["result_match"]["verdict"] == "match"
    assert dev.registered == {DEFINED + "aa"}
    # The plan is not translated again for a fault of the run.
    assert dev.translate_calls == 0


@pytest.mark.parametrize("down_from_start", [True, False], ids=["before-scoring", "while-scoring"])
async def test_a_dev_that_stopped_answering_is_read_before_a_rescore_is_written(
    down_from_start: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def second(dev: Any) -> Any:
        dev.down = True
        return score.ResultMatch(score.Verdict.MATCH)

    with pytest.raises(live.DevApisUnavailableError):
        await _unscored_then(
            tmp_path,
            monkeypatch,
            second=second,
            down_from_start=down_from_start,
        )

    written = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert len(written) == 1


def _translation_failed(snapshot: Any) -> Any:
    """An arm whose translation raised, with `snapshot` the state it could translate again."""

    async def entry_(task: Any, recording: Any, surface: Any, *, settings: Any) -> Any:
        return run_types.EntryRun(
            inputs="",
            stop_reason="accepted",
            error=None,
            accepted=True,
            output=None,
            calls=[],
            wall_s=0.1,
            plan_calls=1,
            first_refusal=None,
            first_outcome=None,
            translation_error="KeyError: boom",
            snapshot=snapshot,
        )

    return SimpleNamespace(name="failing", edits=(), entry=entry_)


async def test_a_translation_that_raised_on_dev_is_a_fault_and_one_no_dev_call_raised_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    again: list[Any] = []

    async def retranslate(snapshot: Any, *, task: Any, surface: Any) -> Any:
        again.append(snapshot)
        return entry.Translated(None, None, "KeyError: boom", 0.0, {})

    monkeypatch.setattr(run, "translate_snapshot", retranslate)

    with pytest.raises(run.ScoringError, match="no fault of dev"):
        await _cells(
            tmp_path,
            monkeypatch,
            degrade={},
            passes=1,
            arms={"failing": _translation_failed({"state": 1})},
        )

    assert len(again) == attribution.STAGE_ATTEMPTS - 1


async def test_a_translation_with_no_snapshot_is_the_arms_own_state_and_is_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records, _ = await _cells(
        tmp_path, monkeypatch, degrade={}, passes=1, arms={"failing": _translation_failed(None)}
    )

    (record,) = records
    assert (record["status"], record["translation_error"]) == ("ok", "KeyError: boom")


def test_a_reproduced_stop_is_kept_and_read_again_not_run_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[Any] = []

    async def execute(plan: Any, *, live: Any) -> Any:
        made.append(plan)
        return _stop(None), []

    monkeypatch.setattr(score, "workflow_revision", lambda workflow: "not a reference's")
    monkeypatch.setattr(score, "_execute", execute)
    verdicts = score.VerdictStore()
    plan = SimpleNamespace(workflow=object())

    async def twice() -> list[Any]:
        return [
            await score.score_plan(plan, task_id=TASK, live=None, verdicts=verdicts)
            for _ in range(2)
        ]

    first, second = asyncio.run(twice())

    assert len(made) == score.REPRODUCED_STOPS
    assert first.record() == second.record()
    assert first.verdict is score.Verdict.NOT_EXECUTED


@pytest.mark.parametrize("damage", ["not json", "{}"], ids=["unreadable", "schema"])
def test_a_run_directory_decide_cannot_read_is_undecidable_with_the_traceback(
    damage: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "records.jsonl").write_text(damage + "\n", encoding="utf-8")

    code = decide.main(["--run", str(tmp_path), "--arm", "candidate"])

    assert code == 2
    assert "Traceback" in capsys.readouterr().err


def test_decide_exits_one_when_the_arm_is_not_adopted(tmp_path: Path) -> None:
    # `main` reads each task's kind from the task files, so the cells name real tasks.
    names = {f"t{i}": t.id for i, t in enumerate(recordings.load_every_task()[:32])}
    real = [{**r, "task": names[r["task"]]} for r in _three_arms()]
    lost = [
        {**r, "result_match": {"verdict": "mismatch"}}
        if r["arm"] == "candidate" and r["task"] in {names["t0"], names["t1"], names["t2"]}
        else r
        for r in real
    ]

    assert _decided(tmp_path, lost) == 1
    assert _decided(tmp_path, real) == 0


def test_an_arm_that_voids_more_than_the_baseline_by_more_than_the_replica_does_is_undecidable(
    tmp_path: Path,
) -> None:
    def voided(arms: set[str]) -> list[dict[str, Any]]:
        extra = [
            {**r, "status": "error"}
            for r in _three_arms()
            if r["arm"] in arms and (r["task"], r["rep"]) == ("t0", 1)
        ]
        return [*extra, *_three_arms()]

    kinds = {f"t{i}": "rank" for i in range(32)}
    with pytest.raises(decide.UndecidableError, match="voided"):
        decide.decide(voided({"candidate"}), arm="candidate", kinds=kinds)
    # The replica voids as often as the arm does, so the gap covers it.
    decision = decide.decide(
        voided({"candidate", "baseline-replica"}), arm="candidate", kinds=kinds
    )
    assert decision.voids == {"candidate": 1, "baseline": 0, "baseline-replica": 1}
    assert "Voided attempts: candidate 1" in decide.render(decision, "candidate")


def test_a_decision_on_stale_recordings_is_refused() -> None:
    stale = [
        {**r, "treatment": {**r["treatment"], "stale_recordings": True}} for r in _three_arms()
    ]

    with pytest.raises(decide.UndecidableError, match="stale"):
        decide.decide(stale, arm="candidate", kinds={f"t{i}": "rank" for i in range(32)})


def test_a_task_named_twice_to_leave_out_counts_once() -> None:
    records = [
        {**r, "result_match": {"verdict": "unscored"}}
        if r["arm"] == "candidate" and (r["task"], r["rep"]) == ("t0", 1)
        else r
        for r in _three_arms()
    ]

    decision = decide.decide(
        records, arm="candidate", kinds={f"t{i}": "rank" for i in range(32)}, leave_out=["t0"] * 5
    )

    assert decision.left_out == ("t0",)


async def test_a_dev_that_stops_answering_during_a_translation_retry_is_read_before_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored: list[Any] = []

    async def scorer(task: Any, run_: Any) -> Any:
        scored.append(task)
        return score.ResultMatch(score.Verdict.MATCH)

    # The first translation faults and the retry is the second call, after which dev is down.
    with pytest.raises(live.DevApisUnavailableError):
        await _cells(
            tmp_path,
            monkeypatch,
            degrade={"translate": 1},
            passes=1,
            scorer=scorer,
            down_at=2,
        )

    assert scored == []


async def test_a_recording_answers_the_dfo_apis_exchanges_it_holds_and_makes_the_rest_live() -> (
    None
):
    """The planner's dfo-apis client answers route 5 and route 4 from the recording's
    `tools`, under `apis_key`. Recording, an exchange the recording lacks is made live and
    kept; replaying, it misses and answers as an apis that did not answer, so the planner
    retries no edit it cannot see. The client installed before the block stands after it."""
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
    described = search_answer(question="the dataset")
    exchange = {"status": 201, "location": created.headers["location"], "body": minted}
    tools = {apis_key("POST", "/v2/datasets", whole): exchange}
    asked: list[tuple[str, str, Any]] = []

    async def live(method: str, path: str, body: Any) -> dict[str, Any]:
        asked.append((method, path, body))
        return {"status": 200, "body": described}

    recording = entry.RecordedSurface(tools, live_apis=live)
    async with recording.apis() as client:
        assert record_lookup_client() is client
        assert await client.post_dataset_whole(base=whole["base"], whole=whole["whole"]) == minted
        assert await client.describe_dataset(dataset_id=minted["id"]) == described
    assert asked == [("POST", "/v2/search/resolve", {"base": minted["id"]})]
    describe = apis_key("POST", "/v2/search/resolve", {"base": minted["id"]})
    assert recording.added == {describe: {"status": 200, "body": described}}
    assert record_lookup_client() is None

    replay = entry.RecordedSurface(tools)
    async with replay.apis() as client:
        with pytest.raises(LiveApisError) as refused:
            await client.describe_dataset(dataset_id=minted["id"])
    assert refused.value.retryable
    assert replay.misses == [describe]
