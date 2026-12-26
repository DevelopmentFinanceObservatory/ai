"""Each kind of stop a plan step can meet, run for real and shown on its Activity line.

Every row runs an approved plan through `harness.pipeline.execution.entry.execute_approved_plan`
against a scripted surface behind `harness.studio.translate.recording.RecordingSurface`,
as the `execute` node does, keeps the endings the run records
(`on_step_ended`), and has a `harness.studio.translate.translator.Translator` close the stopped
step's line from
them (`harness.pipeline.execution.outcomes.step_endings`, `harness.graph.answer.settled_steps`).
The line states the sentence the step's own stop calls for.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest
from analysis_mcp.errors.refusal import ToolRefusal
from harness.agents.host.events import StepProgress
from harness.cards.plan_card.sentences import failure_sentence
from harness.graph.answer import settled_steps
from harness.pipeline.execution.entry import execute_approved_plan
from harness.pipeline.execution.ledger import (
    Attempt,
    AuthorisationExpiredError,
    InMemoryRunLedger,
    LedgerUnavailableError,
    RunChange,
    RunRecord,
)
from harness.pipeline.execution.outcomes import (
    Accepted,
    RefusalKind,
    Refused,
    StepEnding,
    answer_checks,
    failed_step,
    step_endings,
)
from harness.pipeline.execution.statistics import StatisticsUnreachableError
from harness.pipeline.surface.capabilities import CAPABILITIES
from harness.pipeline.surface.context import current_conversation_id
from harness.pipeline.surface.tool_surface import (
    ProgressReport,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
)
from harness.plan.model.plan import Plan
from harness.plan.search.families import member_digest
from harness.plan.terms.workflow import OpenAxis, SelectedSource
from harness.studio.translate.recording import RecordingExecutor, RecordingSurface
from harness.studio.translate.translator import Translator
from harness.turn.conversation.state import ConversationState
from harness.wire.frames import ActivityStep, StepStatus
from testkit.harness.translating import translated
from testkit.harness.turn_driver import unconnected_store

from .conftest import (
    RESULT_FRAME,
    ScriptedSurface,
    analysis_answers,
    ok,
    refusal,
    rolling_anchor,
    served_refusal,
)

_TRANSPORT = failure_sentence("transport_failed", "do_not_retry")


@dataclass
class _Scenario:
    """A plan, the surface its run calls, and `execute_approved_plan`'s other arguments."""

    plan: Plan
    surface: ScriptedSurface
    run: dict[str, Any] = field(default_factory=dict)


class _HangsAfter(ScriptedSurface):
    """`ScriptedSurface`, whose `get_data` answers its scripted answers once
    each and then never returns, until cancelled."""

    def __init__(self, *, answered: int, **rest: Any) -> None:
        super().__init__(**rest)
        self._answered = answered

    async def call_tool(self, *, op: str, **rest: Any) -> ToolCallResult:
        if op == "get_data":
            if self._answered == 0:
                self.calls.append((op, dict(rest.get("arguments", {}))))
                await asyncio.Event().wait()
            self._answered -= 1
        return await super().call_tool(op=op, **rest)


class _FaultsOnAttempt(InMemoryRunLedger):
    """`InMemoryRunLedger`, whose record of the run's `at`th attempt raises
    `fault()`, as a ledger does when the authorisation expires or the store
    fails between two attempts."""

    def __init__(self, *, at: int, fault: Callable[[str], Exception]) -> None:
        super().__init__()
        self._left = at
        self._fault = fault

    async def record(self, run_id: str, change: RunChange) -> RunRecord:
        if isinstance(change, Attempt):
            self._left -= 1
            if self._left == 0:
                raise self._fault(run_id)
        return await super().record(run_id, change)


def _expired(run_id: str) -> Exception:
    del run_id
    return AuthorisationExpiredError(datetime(2026, 1, 1, tzinfo=UTC))


async def _never(seconds: float) -> None:
    """A retry delay that outlasts any budget."""
    del seconds
    await asyncio.Event().wait()


async def _no_wait(seconds: float) -> None:
    del seconds


async def _unreachable_statistics(manifest: Any) -> Any:
    del manifest
    raise StatisticsUnreachableError("the statistics read timed out")


def _short_budget(request: pytest.FixtureRequest) -> tuple[Any, ...]:
    """Capabilities whose `get_data` call times out at 50ms, with no retry delay
    counted: a 200ms step budget for the retrieval, as `test_run.short_budget`."""
    monkeypatch: pytest.MonkeyPatch = request.getfixturevalue("monkeypatch")
    monkeypatch.setattr("harness.pipeline.execution.records.MAX_RETRY_AFTER_SECONDS", 0.0)
    monkeypatch.setattr("harness.pipeline.execution.records.BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr("harness.pipeline.execution.records.EVIDENCE_ALLOWANCE_S", 0.05)
    monkeypatch.setattr("harness.pipeline.execution.statistics.EVIDENCE_ALLOWANCE_S", 0.05)
    return tuple(
        c.model_copy(update={"call_timeout_s": 0.05}) if c.tool.name == "get_data" else c
        for c in CAPABILITIES
    )


def _fixtures(request: pytest.FixtureRequest) -> tuple[Plan, dict[str, Any], list[ToolSchema]]:
    """The one-retrieval approved plan, its manifest and the real schemas."""
    plan = request.getfixturevalue("approved_plan")()
    manifest = request.getfixturevalue("manifest")()
    return plan, manifest, request.getfixturevalue("real_schemas")


def _one_step(
    request: pytest.FixtureRequest,
    *,
    get_data: list[Any] | None = None,
    aggregate: list[Any] | None = None,
    **run: Any,
) -> _Scenario:
    plan, manifest, schemas = _fixtures(request)
    surface = ScriptedSurface(
        schemas=schemas,
        responses={
            "get_data": get_data or [ok(manifest)],
            "aggregate": aggregate or [ok(RESULT_FRAME)],
        },
    )
    return _Scenario(plan, surface, {"sleep": _no_wait, **run})


def _cut_mid_call(request: pytest.FixtureRequest) -> _Scenario:
    plan, manifest, schemas = _fixtures(request)
    surface = ScriptedSurface(
        schemas=schemas,
        responses={"get_data": [ok(manifest)], "aggregate": [ok(RESULT_FRAME)]},
        delays={"get_data": 3600},
    )
    return _Scenario(plan, surface, {"capabilities": _short_budget(request)})


def _cut_after_a_refusal(request: pytest.FixtureRequest) -> _Scenario:
    plan, _, schemas = _fixtures(request)
    surface = _HangsAfter(
        answered=1,
        schemas=schemas,
        responses={"get_data": [refusal("upstream_timeout", "retry_after_delay")]},
    )
    return _Scenario(plan, surface, {"capabilities": _short_budget(request), "sleep": _no_wait})


def _out_in_a_retry_delay(request: pytest.FixtureRequest) -> _Scenario:
    plan, _, schemas = _fixtures(request)
    surface = ScriptedSurface(
        schemas=schemas,
        responses={"get_data": [refusal("upstream_timeout", "retry_after_delay")]},
    )
    return _Scenario(plan, surface, {"capabilities": _short_budget(request), "sleep": _never})


def _drifted(request: pytest.FixtureRequest) -> _Scenario:
    drifted = request.getfixturevalue("manifest")()
    drifted["definition"]["spec_id"] = "spec_" + "e" * 32
    drifted["definition"]["identity"] = {"stat_var": "SomethingElse"}
    return _one_step(request, get_data=[ok(drifted)])


def _family_not_summed(request: pytest.FixtureRequest) -> _Scenario:
    source: Callable[..., SelectedSource] = request.getfixturevalue("source")
    family = source(
        served_count=3,
        shape_member_count=3,
        shape_member_digest=member_digest(["Debt_0", "Debt_1", "Debt_2"]),
        open_axes=(OpenAxis(property="crsPurpose", summable=True),),
    )
    plan = request.getfixturevalue("approved_plan")(source=family)
    manifest = request.getfixturevalue("manifest_for")(family) | {"stat_var_count": 3}
    surface = ScriptedSurface(
        schemas=request.getfixturevalue("real_schemas"),
        responses={"get_data": [ok(manifest)], "aggregate": [ok(RESULT_FRAME)]},
    )
    return _Scenario(plan, surface, {"sleep": _no_wait})


def _surface_changed(request: pytest.FixtureRequest) -> _Scenario:
    plan, manifest, schemas = _fixtures(request)
    narrowed = [
        schema.model_copy(update={"parameters": {"type": "object"}})
        if schema.name == "aggregate"
        else schema
        for schema in schemas
    ]
    surface = ScriptedSurface(
        schemas=narrowed,
        responses={"get_data": [ok(manifest)], "aggregate": [ok(RESULT_FRAME)]},
    )
    return _Scenario(plan, surface, {"sleep": _no_wait})


def _rolling(request: pytest.FixtureRequest, **overrides: Any) -> _Scenario:
    plan = request.getfixturevalue("rolling_plan")()
    responses: dict[str, Any] = {
        "get_data": [ok(request.getfixturevalue("manifest")())],
        "resolve_anchor": [rolling_anchor()],
        **analysis_answers(plan),
    }
    surface = ScriptedSurface(
        schemas=request.getfixturevalue("real_schemas"), responses=responses | overrides
    )
    return _Scenario(plan, surface, {"sleep": _no_wait, "jitter": lambda low, high: low})


def _anchor_refused(request: pytest.FixtureRequest) -> _Scenario:
    """`resolve_anchor` refuses a pairing whose sides share no key, a fact
    of the data."""
    served = ToolRefusal.rolling_anchor_unresolved(
        detail="pairing_shares_no_key", reason="the two sides of the pairing share no key"
    )
    return _rolling(request, resolve_anchor=[served_refusal(served)])


def _expired_before_a_retry(request: pytest.FixtureRequest) -> _Scenario:
    """`get_data` is refused for a retry, and the authorisation expires as
    the second attempt is recorded."""
    return _one_step(
        request,
        get_data=[refusal("upstream_timeout", "retry_after_delay")],
        ledger=_FaultsOnAttempt(at=2, fault=_expired),
    )


def _anchor_fault(request: pytest.FixtureRequest) -> _Scenario:
    served = ToolRefusal.rolling_anchor_unresolved(
        detail="literal_differs", reason="the record differs"
    )
    return _rolling(request, growth=[served_refusal(served)])


def _two_terminal_steps(request: pytest.FixtureRequest, second: ToolCallResult) -> _Scenario:
    """`totals` matches no rows and `population_totals_op` answers `second`."""
    source = request.getfixturevalue("source")
    population_source = request.getfixturevalue("population_source")
    manifest_for = request.getfixturevalue("manifest_for")
    surface = ScriptedSurface(
        schemas=request.getfixturevalue("real_schemas"),
        responses={
            "get_data": [ok(manifest_for(source())), ok(manifest_for(population_source()))],
            "aggregate": [ok({**RESULT_FRAME, "rows": 0, "stat_var_count": 0}), second],
        },
    )
    return _Scenario(request.getfixturevalue("two_source_plan")(), surface, {"sleep": _no_wait})


_EMPTY = ok({**RESULT_FRAME, "rows": 0, "stat_var_count": 0})
_ANCHOR_BEHIND = {"anchor": "2023", "planned_anchor": "2024"}


# Each kind of stop a plan step's line closes on: how the run meets it, the
# step whose line it closes, and the sentence the line states. A transport
# no attempt gets past and an anchor fault state the run's own internal
# error, and a newest period behind the plan's names its year. A terminal
# step whose frame does not stand closes failed with its own code, also when
# another step stopped the run first.
_ROWS = [
    pytest.param(_cut_mid_call, "debt", _TRANSPORT, id="budget-cut-off-mid-call"),
    pytest.param(
        lambda request: _one_step(request, fetch_series_stats=_unreachable_statistics),
        "debt",
        _TRANSPORT,
        id="statistics-unreachable-after-the-call-answered",
    ),
    pytest.param(
        _out_in_a_retry_delay,
        "debt",
        failure_sentence("upstream_timeout", "retry_after_delay"),
        id="budget-out-in-a-retry-delay",
    ),
    pytest.param(
        lambda request: _one_step(
            request,
            get_data=[ToolCallResult(is_error=True, structured_content={}, text="it broke")],
        ),
        "debt",
        failure_sentence("unspecified", "do_not_retry"),
        id="a-tool-error-with-no-code",
    ),
    pytest.param(
        lambda request: _one_step(
            request,
            get_data=[refusal("over_ceiling", "correct_and_retry", fix={"max_rows": 10})],
        ),
        "debt",
        failure_sentence("over_ceiling", "correct_and_retry", {"max_rows": 10}),
        id="a-tool-refusal-with-a-fix",
    ),
    pytest.param(
        _drifted,
        "debt",
        failure_sentence("source_drift", "do_not_retry"),
        id="a-requirement-the-result-did-not-meet",
    ),
    pytest.param(
        lambda request: _one_step(request, aggregate=[_EMPTY]),
        "totals",
        failure_sentence("empty_answer", "do_not_retry"),
        id="an-empty-answer",
    ),
    pytest.param(
        _family_not_summed,
        "debt",
        failure_sentence("family_not_summed", "do_not_retry"),
        id="a-family-not-summed",
    ),
    pytest.param(
        _cut_after_a_refusal,
        "debt",
        _TRANSPORT,
        id="budget-cut-off-mid-call-after-a-refused-attempt",
    ),
    pytest.param(
        lambda request: _rolling(
            request,
            resolve_anchor=[ToolSurfaceUnavailableError("connection reset", retryable=True)],
        ),
        "change",
        failure_sentence("transport_failed", "retry_after_delay"),
        id="a-resolve-anchor-transport-failure",
    ),
    pytest.param(
        lambda request: _one_step(
            request,
            get_data=[ToolSurfaceUnavailableError("connection reset", retryable=True)],
            capabilities=_short_budget(request),
            sleep=_never,
        ),
        "debt",
        failure_sentence("transport_failed", "retry_after_delay"),
        id="a-retryable-transport-failure-out-in-its-retry-delay",
    ),
    pytest.param(
        _surface_changed,
        "totals",
        failure_sentence("surface_changed", "do_not_retry"),
        id="a-stop-raised-before-the-steps-call",
    ),
    pytest.param(
        lambda request: _rolling(
            request,
            resolve_anchor=[ToolSurfaceUnavailableError("connection reset", retryable=False)],
        ),
        "change",
        failure_sentence("internal_error", "do_not_retry"),
        id="a-resolve-anchor-transport-failure-no-attempt-gets-past",
    ),
    pytest.param(
        lambda request: _one_step(
            request,
            get_data=[ToolSurfaceUnavailableError("certificate rejected", retryable=False)],
        ),
        "debt",
        failure_sentence("internal_error", "do_not_retry"),
        id="a-transport-stop-no-attempt-gets-past",
    ),
    pytest.param(
        lambda request: _rolling(request, resolve_anchor=[rolling_anchor("2023")]),
        "change",
        failure_sentence("rolling_anchor_behind_plan", "do_not_retry", _ANCHOR_BEHIND),
        id="rolling-anchor-behind-plan",
    ),
    pytest.param(
        _anchor_fault,
        "change",
        failure_sentence("internal_error", "do_not_retry"),
        id="an-anchor-fault",
    ),
    pytest.param(
        lambda request: _two_terminal_steps(
            request, ok({k: v for k, v in RESULT_FRAME.items() if k != "rows"})
        ),
        "population_totals_op",
        failure_sentence("step_result_unusable", "do_not_retry"),
        id="a-second-terminal-step-the-answer-check-refused",
    ),
    pytest.param(
        lambda request: _two_terminal_steps(request, refusal("over_ceiling", "correct_and_retry")),
        "totals",
        failure_sentence("empty_answer", "do_not_retry"),
        id="a-terminal-step-left-standing-by-another-steps-stop",
    ),
    pytest.param(
        _anchor_refused,
        "change",
        failure_sentence("rolling_anchor_unresolved", "correct_and_retry"),
        id="a-resolve-anchor-refusal-of-the-data",
    ),
    pytest.param(
        _expired_before_a_retry,
        "debt",
        failure_sentence("authorisation_expired", "do_not_retry"),
        id="an-authorisation-expired-before-a-retry",
    ),
]

# Each row's outcome and `failed_step`, without run ids
# (`_outcome_and_replan`), pinned as the first 16 hex digits of their
# SHA-256. A change to either, to a code or to the prose, moves the digest.
_BEFORE_ENDINGS = {
    "budget-cut-off-mid-call": "48550e86648f6169",
    "statistics-unreachable-after-the-call-answered": "7045b953041a2cd1",
    "budget-out-in-a-retry-delay": "48550e86648f6169",
    "a-tool-error-with-no-code": "8495a495ebbd7390",
    "a-tool-refusal-with-a-fix": "5652da62623e31e4",
    "a-requirement-the-result-did-not-meet": "06ece39b8b73ad90",
    "an-empty-answer": "60b0a6c0017003e0",
    "a-family-not-summed": "2793ac092c735752",
    "budget-cut-off-mid-call-after-a-refused-attempt": "48550e86648f6169",
    "a-resolve-anchor-transport-failure": "6ae39c3822e02018",
    "a-retryable-transport-failure-out-in-its-retry-delay": "01fbea63e1a62276",
    "a-stop-raised-before-the-steps-call": "17b1fb106b875c21",
    "a-resolve-anchor-transport-failure-no-attempt-gets-past": "53a9506c66c9c34a",
    "a-transport-stop-no-attempt-gets-past": "bf9c680801eea676",
    "rolling-anchor-behind-plan": "d04cca56bcd9bfe0",
    "an-anchor-fault": "a38939f37daced48",
    "a-second-terminal-step-the-answer-check-refused": "a6b16e7664b46d87",
    "a-terminal-step-left-standing-by-another-steps-stop": "42cc70a9820602b6",
    "a-resolve-anchor-refusal-of-the-data": "b3c252a6ef9a628c",
    "an-authorisation-expired-before-a-retry": "187d824ffa56593a",
}


def _translator(surface: RecordingSurface, plan: Plan) -> Translator:
    """A translator for conversation `c1`, whose plan card shows plan version 1,
    `plan`, a row for each of its steps."""
    assert plan.workflow is not None
    surface.set_step_labels("c1", card_steps={step.id: step.id for step in plan.workflow.steps})
    conversation = ConversationState(conversation_id="c1")
    conversation.plan_version_ids = {1: "plan_a"}
    conversation.latest_plan_version = 1
    return Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_unused_executor, store=unconnected_store()),
        surface_recorder=surface,
    )


async def _unused_executor(*, tool: str, args: dict[str, object]) -> dict[str, object]:
    raise AssertionError(f"no plan step calls the executor ({tool}, {args})")


@pytest.mark.parametrize(("scenario", "stopped", "sentence"), _ROWS)
async def test_each_kind_of_stop_closes_its_steps_line_with_its_sentence(
    request: pytest.FixtureRequest,
    real_schemas: list[ToolSchema],
    scenario: Callable[[pytest.FixtureRequest], _Scenario],
    stopped: str,
    sentence: str,
) -> None:
    """The run ends `stopped` as it meets the stop, and its line closes failed
    with `sentence`, once, on the wire id its first report opened. Every step
    that reported its start has an ending, so no line is left for the
    execute node's fallback, and the recorder holds no record of a plan
    step's call for the translator to read. The outcome alone, read back
    with no recorded endings, ends each step as the run did, save a call
    the budget cut or one whose own refusal tells its step. `real_schemas`, read by each
    scenario, is asked for here, since an async fixture cannot be asked for
    by name from a running test."""
    del real_schemas
    current_conversation_id.set("c1")
    ran = scenario(request)
    surface = RecordingSurface(ran.surface)
    started: list[str] = []
    recorded: dict[str, StepEnding] = {}
    translator = _translator(surface, ran.plan)
    opening: list[Any] = []

    def on_progress(step_id: str, report: ProgressReport) -> None:
        if report.progress == 0 and report.message is None:
            started.append(step_id)

    _, outcome = await asyncio.wait_for(
        execute_approved_plan(
            ran.plan,
            surface=surface,
            on_progress=on_progress,
            on_step_ended=lambda ending: recorded.update({ending.step_id: ending}),
            **ran.run,
        ),
        timeout=10,
    )
    assert ran.plan.workflow is not None
    tools = {step.id: step.tool.name for step in ran.plan.workflow.steps}
    for step_id in started:
        opening.extend(await translated(translator, _started(step_id, tool=tools[step_id])))
    checks = answer_checks(ran.plan.workflow, ran.run.get("capabilities", CAPABILITIES))
    lines = [
        frame
        for settled in settled_steps(
            ran.plan.workflow, step_endings(recorded, outcome, checks=checks), run_id=outcome.run_id
        )
        for frame in await translated(translator, settled)
        if isinstance(frame, ActivityStep) and frame.tool is not None
    ]

    assert set(started) <= set(recorded)
    assert _digest(outcome) == _BEFORE_ENDINGS[request.node.callspec.id]
    # Read back from the outcome alone, as for a run another caller drove,
    # each step ends as the run recorded it, save what only the run saw: a
    # call the budget cut, and a call whose own refusal tells its step.
    told_by_the_outcome = {
        e.step_id: (e.status, e.terms and e.terms["code"])
        for e in recorded.values()
        if e.status == "finished" or (e.status == "refused" and e.result is None)
    }
    read_back = {
        e.step_id: (e.status, e.terms and e.terms["code"])
        for e in step_endings({}, outcome, checks=checks)
    }
    assert {k: read_back.get(k) for k in told_by_the_outcome} == told_by_the_outcome
    assert surface.drain("c1") == []
    (line,) = [frame for frame in lines if frame.plan_step_id == stopped]
    assert (line.status, line.detail) == (StepStatus.FAILED, sentence)
    assert line.duration_ms is not None
    # A call the budget cut is timed from its start, which the 200ms
    # budget puts well before the cut.
    assert all((e.duration_ms or 0) >= 100 for e in recorded.values() if e.status == "cut_off")
    assert [frame.step_id for frame in opening if frame.plan_step_id == stopped] in (
        [],
        [line.step_id],
    )


async def test_an_expired_approval_ends_the_run_once_its_wave_is_over(
    request: pytest.FixtureRequest, real_schemas: list[ToolSchema]
) -> None:
    """The approval expires as `pop`'s retrieval is recorded, beside `debt`'s.
    `totals` rests on `debt` alone and is not called."""
    del real_schemas
    ran = _two_terminal_steps(request, _EMPTY)

    _, outcome = await execute_approved_plan(
        ran.plan, surface=ran.surface, ledger=_FaultsOnAttempt(at=2, fault=_expired), **ran.run
    )

    assert isinstance(outcome, Refused), outcome
    assert (outcome.refusal, outcome.step_id) == (RefusalKind.AUTHORISATION_EXPIRED, "pop")
    assert [name for name, _ in ran.surface.calls] == ["get_data"]


def _started(step_id: str, *, tool: str) -> StepProgress:
    """`step_id`'s report of its start, as the `execute` node emits it."""
    return StepProgress(
        step_id=step_id,
        tool=tool,
        verb=tool,
        message=None,
        position=None,
        count=None,
        description=None,
        gives_answer=None,
    )


def _outcome_and_replan(outcome: Any) -> dict[str, Any]:
    """`outcome` and, for a stop, its `failed_step`, as JSON without run ids."""

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items() if k != "run_id"}
        if isinstance(value, list):
            return [scrub(v) for v in value]
        return value

    replan = None if isinstance(outcome, Accepted) else failed_step(outcome)
    return scrub({"outcome": outcome.model_dump(mode="json"), "replan": replan})


def _digest(outcome: Any) -> str:
    """`_BEFORE_ENDINGS`'s digest of `outcome`."""
    text = json.dumps(_outcome_and_replan(outcome), sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@pytest.mark.parametrize(
    ("scenario", "ended"),
    [
        pytest.param(_anchor_refused, None, id="its-refusal-states-the-stops-words"),
        pytest.param(
            lambda request: _rolling(request, resolve_anchor=[rolling_anchor("2023")]),
            None,
            id="its-answer-times-nothing",
        ),
        pytest.param(
            lambda request: _rolling(
                request,
                resolve_anchor=[ToolSurfaceUnavailableError("connection reset", retryable=True)],
            ),
            "resolve_anchor",
            id="its-transport-failure-states-the-call",
        ),
    ],
)
async def test_a_groups_first_step_owns_its_resolve_anchor_call_only_when_the_transport_failed(
    request: pytest.FixtureRequest,
    real_schemas: list[ToolSchema],
    scenario: Callable[[pytest.FixtureRequest], _Scenario],
    ended: str | None,
) -> None:
    """`change`, the rolling group's first step, stops before its own call.
    A refusal of the `resolve_anchor` call made under its id is told by the
    stop, whose message and remedy are worded for the user, and an answer
    of it lends the step no duration. Only a transport failure of it states
    the call and its time."""
    del real_schemas
    ran = scenario(request)
    recorded: dict[str, StepEnding] = {}

    _, outcome = await execute_approved_plan(
        ran.plan,
        surface=ran.surface,
        on_step_ended=lambda ending: recorded.update({ending.step_id: ending}),
        **ran.run,
    )

    change = recorded["change"]
    assert (change.status, change.called, change.result) == ("refused", ended, None)
    assert (change.duration_ms is None) is (ended is None)
    if ended is None:
        assert isinstance(outcome, Refused) and outcome.payload is not None
        assert change.terms is not None
        assert change.terms["code"] == outcome.payload.code
        assert change.terms["fix"] == dict(outcome.payload.fix)


async def test_a_ledger_fault_after_a_refused_attempt_ends_the_step_on_its_refusal(
    request: pytest.FixtureRequest, real_schemas: list[ToolSchema]
) -> None:
    """`get_data` is refused for a retry, and the ledger fails as the second
    attempt is recorded. The run raises with no outcome, and `debt` has
    still ended, refused by its tool's own refusal, for its line to state."""
    del real_schemas
    refused = refusal("upstream_timeout", "retry_after_delay")
    ran = _one_step(
        request,
        get_data=[refused],
        ledger=_FaultsOnAttempt(at=2, fault=LedgerUnavailableError),
    )
    recorded: dict[str, StepEnding] = {}

    with pytest.raises(LedgerUnavailableError):
        await execute_approved_plan(
            ran.plan,
            surface=ran.surface,
            on_step_ended=lambda ending: recorded.update({ending.step_id: ending}),
            **ran.run,
        )

    (debt,) = step_endings(recorded, None)
    assert (debt.step_id, debt.status, debt.called, debt.result) == (
        "debt",
        "refused",
        "get_data",
        refused,
    )
