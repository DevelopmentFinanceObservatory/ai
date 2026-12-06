"""The planner-entry result scorer (`evals/planner_entry/score_result.py`) on stored
references: a reference matches itself, and a copy whose year moved or whose share
was taken of the other measure does not.

No network: every result here is the one `reference.py` stored from dev for
`share-health-oda-kenya`, health ODA to Kenya as a share of all ODA to it.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from data_mcp.get_data.digest import DEGRADED_FRAME_NOTE
from dfo_frame_grammar import Frame
from harness.pipeline.execution.classify import ToolFailure
from harness.pipeline.execution.outcomes import RefusalKind, Refused

EVAL_DIR = Path(__file__).resolve().parents[3] / "evals" / "planner_entry"
TASK = "share-health-oda-kenya"


def _load(name: str) -> ModuleType:
    # Another test file may have loaded the module already; a second copy would hold
    # classes its own annotations do not name.
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


attribution = _load("attribution")
live = _load("live_surface")
score = _load("score_result")


@pytest.fixture
def stored() -> Any:
    found = score.ReferenceFile.load(TASK)
    assert found is not None
    assert all(reference.result is not None for reference in found.references)
    return found


def _with_rows(result: Any, change: Any, *, datasets: tuple[str, ...] | None = None) -> Any:
    """`result` with each row passed through `change(table, row)`."""
    tables = tuple(
        table.model_copy(update={"rows": tuple(change(table, row) for row in table.rows)})
        for table in result.tables
    )
    return result.model_copy(
        update={"tables": tables, "datasets": datasets if datasets is not None else result.datasets}
    )


def _shift_year(table: Any, row: Any) -> Any:
    at = table.columns.index("time_period")
    start, end = row.key[at].split("/")
    key = list(row.key)
    key[at] = f"{int(start) + 1}/{int(end) + 1}"
    return row.model_copy(update={"key": tuple(key)})


@pytest.mark.parametrize(
    "task_id", sorted(path.stem for path in score.REFERENCE_DIR.glob("*.json")), ids=str
)
def test_each_reference_matches_itself_and_the_tasks_other_correct_plan(task_id: str) -> None:
    stored = score.ReferenceFile.load(task_id)
    assert stored is not None and stored.references
    assert all(reference.result is not None for reference in stored.references)
    for reference in stored.references:
        found = score.match_result(reference.result, stored)
        assert found.verdict is score.Verdict.MATCH
        if len(stored.references) > 1:
            others = stored.model_copy(
                update={"references": tuple(r for r in stored.references if r is not reference)}
            )
            assert score.match_result(reference.result, others).verdict is score.Verdict.MATCH


@pytest.mark.parametrize(
    ("change", "datasets", "codes"),
    [
        pytest.param(_shift_year, None, {score.MismatchCode.PERIODS_DIFFER}, id="a year later"),
        pytest.param(
            # The share taken the other way round, all ODA over health ODA.
            lambda table, row: row.model_copy(update={"value": 100 * 100 / row.value}),
            None,
            {score.MismatchCode.VALUES_DIFFER},
            id="numerator and denominator swapped",
        ),
        pytest.param(
            # Health ODA over all ODA as DAC1 counts it.
            lambda table, row: row.model_copy(update={"value": row.value * 0.8}),
            ("OECD Creditor Reporting System (CRS)", "OECD DAC1"),
            {score.MismatchCode.DATASETS_DIFFER, score.MismatchCode.VALUES_DIFFER},
            id="denominator from another dataset",
        ),
    ],
)
def test_a_changed_copy_matches_no_reference(
    stored: Any, change: Any, datasets: Any, codes: set[Any]
) -> None:
    changed = _with_rows(stored.references[0].result, change, datasets=datasets)
    found = score.match_result(changed, stored)
    assert found.verdict is score.Verdict.MISMATCH
    assert {m.reference for m in found.mismatches} == {r.label for r in stored.references}
    assert {m.code for m in found.mismatches} == codes


def test_a_value_within_tolerance_matches(stored: Any) -> None:
    nudged = _with_rows(
        stored.references[0].result,
        lambda table, row: row.model_copy(update={"value": row.value * (1 + 1e-9)}),
    )
    assert score.match_result(nudged, stored).passed


def test_a_workflow_hashing_to_a_references_runs_like_any_other(
    stored: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drift of the data has to land on every arm, so a workflow that hashes to a
    reference's is run and compared, not matched by its hash."""
    revision = stored.references[1].workflow_revision
    drifted = _with_rows(
        stored.references[1].result,
        lambda table, row: row.model_copy(update={"value": row.value * 2}),
    )
    results = [stored.references[1].result, drifted]
    made: list[Any] = []

    async def execute(plan: Any, *, live: Any) -> Any:
        made.append(plan)
        return results[len(made) - 1], []

    monkeypatch.setattr(score, "workflow_revision", lambda workflow: revision)
    monkeypatch.setattr(score, "_execute", execute)
    plan = SimpleNamespace(workflow=object())

    same = asyncio.run(score.score_plan(plan, task_id=TASK, live=None))
    moved = asyncio.run(score.score_plan(plan, task_id=TASK, live=None))

    assert len(made) == 2
    assert (same.verdict, same.executed) == (score.Verdict.MATCH, True)
    assert moved.verdict is score.Verdict.MISMATCH


def test_a_computed_stat_var_keys_rows_by_what_they_hold() -> None:
    def frame(stat_var: str) -> Frame:
        return Frame.build(
            role_keys=["recipient"],
            rows=[
                {
                    "stat_var": stat_var,
                    "recipient": "country/KEN",
                    "time_period": "2020",
                    "unit": "Percent",
                    "value": 27.0,
                }
            ],
        )

    one = score.result_table("share", frame("dcid:ops_" + "a" * 32))
    other = score.result_table("ratio", frame("dcid:ops_" + "b" * 32))
    assert one.rows == other.rows
    held = score.result_table("read", frame("dcid:Count_Person"))
    assert held.rows[0].key[held.columns.index("stat_var")] == "dcid:Count_Person"


def test_a_table_matches_without_the_columns_describing_a_key(stored: Any) -> None:
    """A run whose place-level filter added a place-type column matches a reference
    without one, and the reverse."""
    result = stored.references[0].result

    def typed(table: Any) -> Any:
        rows = tuple(row.model_copy(update={"key": (*row.key, "Country")}) for row in table.rows)
        return table.model_copy(
            update={"columns": (*table.columns, "financingRecipient_type"), "rows": rows}
        )

    with_type = result.model_copy(update={"tables": tuple(typed(t) for t in result.tables)})
    assert score.match_result(with_type, stored).passed
    reversed_ = stored.model_copy(
        update={
            "references": tuple(
                r.model_copy(update={"result": with_type}) for r in stored.references
            )
        }
    )
    assert score.match_result(result, reversed_).passed


# A task with no stored references says nothing whatever the run holds; a run that
# holds no plan fails without reaching dev.
@pytest.mark.parametrize(
    ("task_id", "verdict"),
    [("no-such-task", score.Verdict.NO_REFERENCE), (TASK, score.Verdict.NOT_EXECUTED)],
    ids=["no-reference", "no-plan"],
)
def test_a_run_without_a_plan_or_a_reference_is_scored_without_running(
    task_id: str, verdict: Any
) -> None:
    scorer = score.result_scorer(live=object())
    found = asyncio.run(
        scorer(SimpleNamespace(id=task_id, first_proposal_refusal=None), SimpleNamespace(plan=None))
    )

    assert found.verdict is verdict
    assert not found.executed
    if verdict is score.Verdict.NOT_EXECUTED:
        assert found.failure_code == score.NO_PLAN


def test_a_stopped_run_names_the_tool_refusal_that_stopped_it() -> None:
    stopped = Refused(
        revision="r",
        refusal=RefusalKind.STEP_REFUSED,
        detail="'growth' refused",
        step_id="oda_growth",
        payload=ToolFailure(
            code="frame_not_held",
            message="No result held",
            retry_mode="correct_and_retry",
            fix={"spec_id": "spec_" + "0" * 32, "content_version": "cv_" + "7" * 32},
        ),
    )
    failure = score.run_failure(stopped)
    assert (failure.code, failure.spec_id, failure.dataset_frame_lost) == (
        "frame_not_held",
        "spec_" + "0" * 32,
        True,
    )
    unmet = stopped.model_copy(update={"refusal": RefusalKind.REQUIREMENT_UNMET, "payload": None})
    # A stop no tool refused is coded by its kind.
    assert score.run_failure(unmet).code == "requirement_unmet"


_NOTE = DEGRADED_FRAME_NOTE


# A stop on a dataset frame dev did not hold is a fault of dev, so no run of it is a
# verdict and the plan is left unscored; a stop on a frame the run derived, or on any
# other refusal, is reproduced by each run and is the arm's.
@pytest.mark.parametrize(
    ("code", "spec_id", "cause", "verdict", "runs"),
    [
        pytest.param("frame_not_held", "spec_" + "0" * 32, None, "unscored", 6, id="dataset frame"),
        pytest.param("frame_expired", "spec_" + "0" * 32, None, "unscored", 6, id="expired frame"),
        pytest.param("frame_not_held", "ops_" + "0" * 32, None, "not_executed", 2, id="derived"),
        pytest.param("step_refused", None, "harness", "unscored", 6, id="harness stop"),
        pytest.param("requirement_unmet", None, "data", "not_executed", 1, id="data stop"),
        pytest.param("transport_failed", None, "transient", "unscored", 6, id="transient stop"),
    ],
)
def test_a_stop_is_a_verdict_only_when_no_fault_of_dev_stands_behind_it(
    code: str,
    spec_id: str | None,
    cause: str | None,
    verdict: str,
    runs: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stop = score.RunFailure("refused at oda_growth", code=code, spec_id=spec_id, cause=cause)
    made: list[Any] = []

    async def execute(plan: Any, *, live: Any) -> Any:
        made.append(plan)
        return stop, []

    monkeypatch.setattr(score, "workflow_revision", lambda workflow: "not a reference's")
    monkeypatch.setattr(score, "_execute", execute)
    found = asyncio.run(
        score.score_plan(SimpleNamespace(workflow=object()), task_id=TASK, live=None)
    )

    assert (found.verdict.value, len(made), found.attempts) == (verdict, runs, runs)
    assert found.record()["failure_code"] == code


def test_a_run_that_saw_a_degraded_fetch_is_run_again_and_keeps_its_faults(
    stored: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    degraded = {"kind": "degraded_fetch", "detail": "get_data"}
    answers = [(stored.references[0].result, [degraded]), (stored.references[0].result, [])]
    made: list[Any] = []

    async def execute(plan: Any, *, live: Any) -> Any:
        made.append(plan)
        return answers[len(made) - 1]

    monkeypatch.setattr(score, "workflow_revision", lambda workflow: "not a reference's")
    monkeypatch.setattr(score, "_execute", execute)
    found = asyncio.run(
        score.score_plan(SimpleNamespace(workflow=object()), task_id=TASK, live=None)
    )
    record = found.record()

    assert (len(made), found.verdict, record["attempts"]) == (2, score.Verdict.MATCH, 2)
    assert record["faults"] == [degraded]


def test_a_bare_frames_refusal_names_its_spec_ids_and_is_a_lost_dataset_frame() -> None:
    stopped = Refused(
        revision="r",
        refusal=RefusalKind.STEP_REFUSED,
        detail="'growth' refused",
        step_id="oda_growth",
        payload=ToolFailure(
            code="frame_expired",
            message="The newest version cannot be read",
            retry_mode="correct_and_retry",
            fix={"spec_ids": ["ops_" + "0" * 32, "spec_" + "1" * 32]},
        ),
    )
    failure = score.run_failure(stopped)

    assert (failure.code, failure.spec_id, failure.spec_ids) == (
        "frame_expired",
        None,
        ("ops_" + "0" * 32, "spec_" + "1" * 32),
    )
    assert failure.dataset_frame_lost
    assert not score.frame_lost("frame_expired", ["ops_" + "0" * 32])


def test_a_non_finite_value_is_kept_as_no_value() -> None:
    # A frame read back from a store is not rebuilt through `Frame.build`, which
    # refuses a non-finite number, so a stored one can still hold it.
    def table(value: float | None) -> Any:
        frame = SimpleNamespace(columns=["recipient", "value"], rows=[["country/KEN", value]])
        return score.result_table("read", frame)

    assert table(float("nan")).rows == table(None).rows
    assert table(float("inf")).rows[0].value is None
    assert table(1.5).rows[0].value == 1.5


async def _dead_proxy(url: str, **_: Any) -> None:
    raise live.DevApisUnavailableError("dev dfo-apis did not answer")


@pytest.mark.parametrize("abandoned", [True, False], ids=["abandoned", "refused"])
def test_a_failed_run_reads_dev_before_it_blames_the_plan(
    abandoned: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watch reads dev every few seconds, so a proxy that died since its last read
    shows no failure yet: the failure path probes at once."""

    async def stopped(approved: Any, *, surface: Any) -> Any:
        if abandoned:
            raise score.RunAbandonedError("run_1")
        return None, Refused(
            revision="r",
            refusal=RefusalKind.STEP_REFUSED,
            detail="refused",
            step_id="s",
            payload=None,
        )

    monkeypatch.setattr(score, "execute_approved_plan", stopped)
    monkeypatch.setattr(live, "probe_apis", _dead_proxy)
    plan = SimpleNamespace(
        workflow=object(),
        status=score.PlanStatus.PENDING_APPROVAL,
        approve=lambda at: object(),
    )
    surface = SimpleNamespace(watchdog=live.ApisWatchdog("http://localhost:8083"))
    assert surface.watchdog.failure is None

    with pytest.raises(live.DevApisUnavailableError):
        asyncio.run(score.execute_plan(plan, live=surface))


@pytest.mark.parametrize(
    ("kind", "cause", "faulted"),
    [
        (RefusalKind.REQUIREMENT_UNMET, "data", False),
        (RefusalKind.EMPTY_ANSWER, "data", False),
        (RefusalKind.TRANSPORT_FAILED, "transient", True),
        (RefusalKind.STEP_REFUSED, "harness", True),
        (RefusalKind.AUTHORISATION_EXPIRED, "harness", True),
    ],
)
def test_a_stop_is_read_by_the_cause_the_executor_gives_it(
    kind: Any, cause: str, faulted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cause is the executor's own (`executor.outcomes.stop_cause`): a stop it calls
    transient or the harness's is a fault of dev, a data stop is not, and no list of
    codes sits in the eval."""

    async def stopped(approved: Any, *, surface: Any) -> Any:
        return None, Refused(revision="r", refusal=kind, detail="stopped", payload=None)

    async def up() -> None:
        return None

    monkeypatch.setattr(score, "execute_approved_plan", stopped)
    plan = SimpleNamespace(
        workflow=object(),
        status=score.PlanStatus.PENDING_APPROVAL,
        approve=lambda at: object(),
    )
    surface = SimpleNamespace(watchdog=SimpleNamespace(check_now=up))
    match, failure, _ = asyncio.run(score._run_and_match(plan, None, live=surface, revision="r"))
    assert failure is not None

    assert failure.cause == cause
    assert match.record()["failure_cause"] == cause
    assert score._faulted(failure, []) is faulted


def _run(**fields: Any) -> Any:
    return SimpleNamespace(
        plan={"workflow": None}, compiled=None, translation=None, fields={}, **fields
    )


@pytest.mark.parametrize(
    ("compiled", "translation", "code"),
    [
        (True, None, None),
        (None, None, score.TRANSLATION_UNFINISHED),
        (False, {"outcome": "invalid_input"}, score.PLAN_NOT_COMPILED),
        (False, {"outcome": "unsupported"}, score.PLAN_NOT_COMPILED),
        (False, {"outcome": "transient"}, score.TRANSLATION_FAILED),
        (False, {"outcome": "internal"}, score.TRANSLATION_FAILED),
        (False, {}, score.TRANSLATION_FAILED),
        (
            False,
            {"outcome": "choice_required", "kind": "pinned_source_not_found"},
            score.PINNED_SOURCE_NOT_FOUND,
        ),
    ],
    ids=[
        "compiled",
        "unfinished",
        "invalid",
        "unsupported",
        "transient",
        "internal",
        "no-answer",
        "pinned-source",
    ],
)
def test_a_plan_that_did_not_compile_is_the_plans_fault_only_when_translation_says_so(
    compiled: bool | None, translation: Any, code: str | None
) -> None:
    run = _run()
    run.compiled, run.translation = compiled, translation

    assert score.translation_failure_code(run) == code


def test_the_scorer_gives_a_run_with_no_compiled_plan_its_failure_code() -> None:
    run = _run()
    run.compiled = None
    found = asyncio.run(
        score.result_scorer(live=object())(
            SimpleNamespace(id=TASK, first_proposal_refusal=None), run
        )
    )

    assert (found.verdict, found.failure_code) == (
        score.Verdict.NOT_EXECUTED,
        score.TRANSLATION_UNFINISHED,
    )
    assert found.record()["failure_code"] == score.TRANSLATION_UNFINISHED


@pytest.mark.parametrize(
    ("stop", "first", "passes"),
    [
        ("asked_user", "combination_unasked", True),
        # An arm that skips the refusal and proposes the answer has no ending to match.
        ("accepted", None, False),
        ("asked_user", "period_unmarked", False),
        ("refused", "combination_unasked", False),
    ],
)
def test_a_refusal_task_is_scored_on_its_ending_and_not_on_a_result(
    stop: str, first: str | None, passes: bool
) -> None:
    task = SimpleNamespace(id="any-refusal-task", first_proposal_refusal="combination_unasked")
    run = SimpleNamespace(
        stop_reason=stop,
        first_refusal=first,
        plan={"workflow": None},
        fields={"proposals": []},
    )
    found = asyncio.run(score.result_scorer(live=object())(task, run))

    assert found.passed is passes
    assert not found.executed
    if not passes:
        assert [m.code for m in found.mismatches] == [score.MismatchCode.ENDING_DIFFERS]


def test_a_derived_frame_dev_did_not_serve_is_a_failure_with_a_code_not_a_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Accepted:
        pass

    async def ran(approved: Any, *, surface: Any) -> Any:
        return None, Accepted()

    async def up() -> None:
        return None

    async def unread(ref: Any) -> Any:
        raise score.DerivedUnread(code="upstream_error", retryable=True, detail="no answer")

    monkeypatch.setattr(score, "Accepted", Accepted)
    monkeypatch.setattr(score, "execute_approved_plan", ran)
    monkeypatch.setattr(score, "answer_frames", lambda outcome: {"s": SimpleNamespace(store="r")})
    plan = SimpleNamespace(
        workflow=SimpleNamespace(sources=[]),
        status=score.PlanStatus.PENDING_APPROVAL,
        approve=lambda at: object(),
    )
    surface = SimpleNamespace(watchdog=SimpleNamespace(check_now=up), read_frame=unread)
    failure = asyncio.run(score.execute_plan(plan, live=surface))

    assert failure.code == score.DERIVED_UNREAD
    assert score._faulted(failure, [])
