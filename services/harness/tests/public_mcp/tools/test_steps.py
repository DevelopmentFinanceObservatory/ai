"""`run_steps` on `/mcp` (`harness.public_mcp.tools.steps`): whole-plan validation,
dependency-ordered execution under the call's deadline, admission, and the answer's
shape."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pyarrow as pa
import pytest
from analysis_mcp.digest.shared import LEAD_CHARS
from analysis_mcp.frames.seed import seed_fixture_store
from common.apis.derive import DerivedVersion, DerivedWarning, InputVersion
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.materialisation.stores.holder import get_store as get_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import REFUSAL_META_KEY, RESULT_CAVEATS_META_KEY, STEPS_META_KEY
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline, use_call_deadline
from data_mcp.get_data import version_path
from dfo_frame_grammar import Frame
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.tools.base import ToolResult
from harness.public_mcp.catalogue import Catalogue, read_catalogue
from harness.public_mcp.combined import CHILDREN, build_combined_mcp
from harness.public_mcp.ops.answers import refused_op
from harness.public_mcp.ops.executor import OpExecutor, OpHandler, OpResult, note_write, op_result
from harness.public_mcp.ops.refusals import narrowed
from harness.public_mcp.server.admission import AdmissionCost, PublicLimits
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.tools.chart import reply as chart_reply
from harness.public_mcp.tools.steps import native_rank
from harness.public_mcp.tools.steps import run as run_module
from harness.public_mcp.tools.steps.run import StepResult, plan_cost, render_plan, run_steps
from harness.public_mcp.tools.steps.validate import Plan, validate_plan
from harness.server import create_app
from harness.settings import Settings
from mcp.types import TextContent
from presentation_mcp.tools import ViewSupport
from testkit.clock import until
from testkit.v2_contract import check_body, problem_codes, route_codes

from ...support.public_mcp.public_mcp_server import (  # noqa: F401  # the autouse fixture
    COMBINED,
    serve_recorded_release,
)

TOKEN = "test-token"
SPEC = "spec_" + "1" * 32
PAIR = {"spec_id": SPEC, "content_version": "cv_" + "1" * 32}
OPS_PAIR = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}


@pytest.fixture
async def catalogue() -> Catalogue:
    return await read_catalogue(CHILDREN, shape=public_tool)


class _NoExecutor:
    """An executor no test expects a step to reach."""

    calls: list[str]

    def __init__(self) -> None:
        self.calls = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append(tool)
        raise AssertionError(f"a step reached {tool}")


def _frame_of(step: str) -> dict[str, str]:
    digit = format(ord(step[0]) % 16, "x")
    return {"spec_id": "ops_" + digit * 32, "content_version": "ocv_" + digit * 32}


class _Held:
    """Op handlers whose step `<id>` waits for `release[<id>]`, recording each start
    and the arguments it ran with. A step named in `refuse` refuses."""

    def __init__(self, ids: str, *, refuse: frozenset[str] = frozenset()) -> None:
        self.release = {step: asyncio.Event() for step in ids}
        self.started: list[str] = []
        self.sent: dict[str, Mapping[str, Any]] = {}
        self.running = 0
        self.most_running = 0
        self.refuse = refuse
        # The retry mode each refusing step answers with, `correct_and_retry` unnamed.
        self.modes: dict[str, RetryMode] = {}
        self.on_start: Callable[[str], None] = lambda _: None

    def handler(self) -> OpHandler:
        async def handle(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
            step = arguments["note"]
            self.started.append(step)
            self.sent[step] = arguments
            self.on_start(step)
            self.running += 1
            self.most_running = max(self.most_running, self.running)
            try:
                await self.release[step].wait()
            finally:
                self.running -= 1
            if step in self.refuse:
                return refused_op(
                    "filter",
                    code="frame_not_held",
                    retry_mode=self.modes.get(step, RetryMode.CORRECT_AND_RETRY),
                    message=f"{step} refused.",
                    fix={},
                )
            # Built as a verb's answer is (`op_result`), which reads its warnings.
            return op_result(
                "filter",
                ToolResult(
                    content=[TextContent(type="text", text=f"{step} digest")],
                    structured_content={
                        **_frame_of(step),
                        # A harness-only code never reaches a step line.
                        "warnings": [
                            {"code": "origin_catalogue_stale"},
                            {"code": "reporters_summed"},
                        ],
                    },
                ),
            )

        return handle


def _step(step: str, frame: Any) -> dict[str, Any]:
    """A `filter` step whose handler `_Held` keys by `note`."""
    return {"id": step, "op": "filter", "args": {"frame_ref": frame, "note": step}}


def _text(result: ToolResult) -> str:
    [block] = result.content
    assert isinstance(block, TextContent)
    return block.text


def _frame_line(step: str) -> str:
    frame = _frame_of(step)
    return f"Frame: spec_id={frame['spec_id']}, content_version={frame['content_version']}"


def _envelope(result: ToolResult) -> dict[str, Any]:
    assert result.structured_content is not None
    return result.structured_content


class _NoteSchema(Catalogue):
    """The catalogue, with `filter` and `chart` taking a `note` the held handlers key
    steps by."""

    @classmethod
    def of(cls, catalogue: Catalogue) -> _NoteSchema:
        noted = {}
        for op in ("filter", "chart"):
            schema = json.loads(json.dumps(catalogue.op_schema(op)))
            schema["properties"]["note"] = {"type": "string"}
            noted[op] = schema
        return cls(schemas={**catalogue.schemas, **noted}, tools=catalogue.tools)


# ----------------------------------------------------------------------------
# Validation


async def test_every_problem_comes_back_and_nothing_runs(catalogue: Catalogue) -> None:
    executor = _NoExecutor()
    handlers: dict[str, OpHandler] = {op: _Held("").handler() for op in catalogue.ops}
    plan = {
        "steps": [
            {"id": "d", "op": "get_data", "args": {"spec_id": SPEC}},
            {"id": "r", "op": "rank", "args": {"frame_ref": PAIR, "over": "year"}},
            {"id": "u", "op": "top_n", "args": {"frame_ref": SPEC, "by": "donor"}},
            {
                "id": "x",
                "op": "growth",
                "args": {"frame_ref": "later", "window_start": "2015", "window_end": "2022"},
            },
            {"id": "later", "op": "total_by", "args": {"frame_ref": PAIR}},
            {"id": "x", "op": "aggregate", "args": {"frame_ref": PAIR, "aggregation": "sum"}},
        ]
    }

    result = await run_steps(plan, catalogue=catalogue, handlers=handlers, executor=executor)

    assert result.is_error is True
    assert (result.meta or {})[REFUSAL_META_KEY]["code"] == "steps_invalid"
    envelope = _envelope(result)
    assert (envelope["code"], envelope["retry_mode"]) == ("steps_invalid", "correct_and_retry")
    problems = envelope["fix"]["problems"]
    found = {(p["step"], p["field"], p["code"], p["say"].split(" ")[0]) for p in problems}
    # A get_data step's remedy is a fetched frame, as a bare spec_id's is.
    assert ("d", "op", "frame_ref_incomplete", "get_data") in found
    assert ("r", "args.rank_by", "request_invalid", "'rank_by'") in found
    # An argument the op does not take is named on its own.
    assert ("r", "args.over", "request_invalid", "is") in found
    # A bare spec_id would fetch.
    assert ("u", "args.frame_ref", "frame_ref_incomplete", SPEC) in found
    # A repeated id names each step that carries it by its place.
    assert ("steps[3]", "args.frame_ref", "request_invalid", "names") in found
    assert ("steps[5]", "id", "request_invalid", "duplicate") in found
    # The listing holds each op's signature and `describe` its schema, so the
    # refusal repeats neither.
    assert "schemas" not in envelope["fix"]
    rank_problem = next(p for p in problems if (p["step"], p["field"]) == ("r", "args.rank_by"))
    assert f"r.args.rank_by: {rank_problem['say']}" in _text(result).splitlines()
    assert "signature" not in rank_problem
    assert executor.calls == []


@pytest.mark.parametrize(
    ("frame", "code", "opens"),
    [
        ({"spec_id": SPEC}, "frame_ref_incomplete", "a frame without its content_version"),
        (
            "ops_" + "2" * 32,
            "frame_ref_incomplete",
            "ops_" + "2" * 32 + " alone names no frame",
        ),
        (
            {"spec_id": "ops_" + "2" * 32},
            "frame_ref_incomplete",
            "ops_" + "2" * 32 + " alone names no frame",
        ),
        ({"spec_id": "a"}, "request_invalid", "a step id is passed as a plain string"),
        (
            {**PAIR, "content_version": "cv_x"},
            "request_invalid",
            "is not a {spec_id, content_version} frame",
        ),
        (
            {**PAIR, "spec_id": ["a"]},
            "request_invalid",
            "is not a {spec_id, content_version} frame",
        ),
    ],
)
async def test_a_frame_no_result_returned_whole_is_refused_in_a_plan(
    catalogue: Catalogue, frame: Any, code: str, opens: str
) -> None:
    plan = {
        "steps": [
            {"id": "a", "op": "aggregate", "args": {"frame_ref": PAIR, "aggregation": "sum"}},
            {"id": "b", "op": "aggregate", "args": {"frame_ref": frame, "aggregation": "sum"}},
        ]
    }

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"aggregate": _Held("").handler()},
        executor=_NoExecutor(),
    )

    [problem] = _envelope(result)["fix"]["problems"]
    assert (problem["step"], problem["field"], problem["code"]) == ("b", "args.frame_ref", code)
    assert problem["say"].startswith(opens)


async def test_a_plan_over_the_step_cap_is_refused_before_any_step_is_checked(
    catalogue: Catalogue,
) -> None:
    steps = [{"id": ["x"], "op": "nope", "args": "y"} for _ in range(40)]

    plan, problems = validate_plan({"steps": steps}, catalogue=catalogue, ops={"filter"})

    assert problems == [
        {"step": None, "field": "steps", "say": "40 steps; at most 12", "code": "request_invalid"}
    ]
    assert plan.steps == []


@pytest.mark.parametrize(
    ("ids", "named"),
    [
        pytest.param(["a", "b"], ["a", "b"], id="unique"),
        pytest.param(["a", "a"], ["steps[0]", "steps[1]"], id="repeated"),
        pytest.param(["steps", "b"], ["steps[0]", "b"], id="plan-key-steps"),
        pytest.param(["return", "b"], ["steps[0]", "b"], id="plan-key-return"),
    ],
)
async def test_a_step_whose_id_names_it_ambiguously_is_named_by_its_place(
    catalogue: Catalogue, ids: list[str], named: list[str]
) -> None:
    """Every step whose id repeats, or reads as a plan key, is named by its place in its
    problems, so no problem reads as another step's or as the plan's own."""
    steps = [{"id": step_id, "op": "pivot", "args": {}} for step_id in ids]

    _, problems = validate_plan({"steps": steps}, catalogue=catalogue, ops={"filter"})

    assert [p["step"] for p in problems if p["field"] == "op"] == named


async def test_every_problem_of_a_step_whose_op_is_known_names_its_op(
    catalogue: Catalogue,
) -> None:
    """A step's own problems, an unexpected key or a malformed id, name its op as its
    argument problems do."""
    plan = {"steps": [{"id": "Bad!", "op": "filter", "args": {"frame_ref": PAIR}, "x": 1}]}

    result = await run_steps(
        plan, catalogue=catalogue, handlers={"filter": _Held("").handler()}, executor=_NoExecutor()
    )

    problems = _envelope(result)["fix"]["problems"]
    assert {p["field"] for p in problems} == {"x", "id"}
    assert all(p["op"] == "filter" for p in problems), problems


@pytest.mark.parametrize("step_id", [["a"], {"a": 1}, 7])
async def test_a_step_id_that_is_no_string_is_refused_as_a_problem(
    catalogue: Catalogue, step_id: Any
) -> None:
    plan = {"steps": [{"id": step_id, "op": "aggregate", "args": {"frame_ref": PAIR}}]}

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"aggregate": _Held("").handler()},
        executor=_NoExecutor(),
    )

    envelope = _envelope(result)
    assert envelope["code"] == "steps_invalid"
    assert ("steps[0]", "id") in [(p["step"], p["field"]) for p in envelope["fix"]["problems"]]


async def test_a_chart_step_takes_a_null_show_as_the_chart_tool_does(catalogue: Catalogue) -> None:
    plan = {"steps": [{"id": "c", "op": "chart", "args": {"frame_ref": PAIR, "show": None}}]}

    _, problems = validate_plan(plan, catalogue=catalogue, ops={"chart"})

    assert problems == []


@pytest.mark.parametrize(
    ("argument", "value"),
    [("component_id", "cmp_1"), ("write_token", "cmw_Su0XPAJuAnbLHSi2OA4haA")],
)
async def test_a_chart_step_naming_a_component_to_change_is_refused_before_any_runs(
    argument: str, value: str, catalogue: Catalogue
) -> None:
    """A chart step draws a new chart, as `chart` does, and takes no handle to change one
    in place: a step naming either is refused with the plan, before any step writes."""
    plan = {"steps": [{"id": "c", "op": "chart", "args": {"frame_ref": PAIR, argument: value}}]}
    executor = _NoExecutor()

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"chart": _Held("").handler()},
        executor=executor,
    )

    envelope = _envelope(result)
    assert envelope["code"] == "steps_invalid"
    assert [(p["step"], p["field"], p["code"]) for p in envelope["fix"]["problems"]] == [
        ("c", f"args.{argument}", "request_invalid")
    ]
    assert executor.calls == []


@pytest.mark.parametrize("argument", ["frame_ref", "show"])
async def test_a_step_reading_a_chart_step_as_a_frame_is_refused_before_any_runs(
    argument: str, catalogue: Catalogue
) -> None:
    """A chart answers a component and no frame, so a step naming a chart step where a
    frame goes is refused with the plan, before any step runs or writes."""
    reader = (
        {"id": "f", "op": "filter", "args": {"frame_ref": "c", "predicates": []}}
        if argument == "frame_ref"
        else {"id": "f", "op": "chart", "args": {"frame_ref": PAIR, "show": "c"}}
    )
    plan = {"steps": [{"id": "c", "op": "chart", "args": {"frame_ref": PAIR}}, reader]}
    executor = _NoExecutor()

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"filter": _Held("").handler(), "chart": _Held("").handler()},
        executor=executor,
    )

    envelope = _envelope(result)
    assert envelope["code"] == "steps_invalid"
    assert [(p["step"], p["field"], p["code"]) for p in envelope["fix"]["problems"]] == [
        ("f", f"args.{argument}", "request_invalid")
    ]
    assert executor.calls == []


async def test_an_op_this_server_does_not_run_is_refused(catalogue: Catalogue) -> None:
    plan = {"steps": [{"id": "t", "op": "top_n", "frame_ref": PAIR, "args": {"by": "donor"}}]}

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"rank": _Held("").handler()},
        executor=_NoExecutor(),
    )

    [problem] = _envelope(result)["fix"]["problems"]
    assert (problem["step"], problem["field"], problem["say"], problem["code"]) == (
        "t",
        "op",
        "'top_n' is not an op this server runs",
        "op_unknown",
    )


_FRAME_FORMS = {
    "a {spec_id, content_version} pair a result returned": PAIR,
    "an earlier step's id": "a",
}


def _frame_forms(types_line: str) -> list[str]:
    """The forms the catalogue's types line says a frame takes."""
    found = re.search(r"frame = (.*?); period", types_line)
    assert found is not None
    # A comma inside braces belongs to a pair's fields.
    return re.split(r", (?:or )?(?![^{]*\})", found[1])


async def test_the_types_line_names_the_frames_validation_accepts_and_no_other(
    catalogue: Catalogue,
) -> None:
    """Each frame form the run_steps description names passes validation; a bare
    `spec_` or `ops_` id, which it does not name, is refused."""
    assert _frame_forms(catalogue.types_line()) == list(_FRAME_FORMS)
    handlers = {"aggregate": _Held("").handler()}

    def problems(frame: Any) -> list[dict[str, Any]]:
        steps = [
            {"id": "a", "op": "aggregate", "args": {"frame_ref": PAIR, "aggregation": "sum"}},
            {"id": "b", "op": "aggregate", "args": {"frame_ref": frame, "aggregation": "sum"}},
        ]
        return validate_plan({"steps": steps}, catalogue=catalogue, ops=handlers)[1]

    assert [problems(frame) for frame in _FRAME_FORMS.values()] == [[], []]
    assert all(problems(bare) for bare in (SPEC, OPS_PAIR["spec_id"]))


# ----------------------------------------------------------------------------
# Execution


async def test_steps_run_in_dependency_order_two_at_a_time(catalogue: Catalogue) -> None:
    held = _Held("abcd")
    plan = {
        "steps": [_step("a", PAIR), _step("b", PAIR), _step("c", OPS_PAIR), _step("d", "a")],
        "return": ["d"],
    }

    running = asyncio.create_task(
        run_steps(
            plan,
            catalogue=_NoteSchema.of(catalogue),
            handlers={"filter": held.handler()},
            executor=_NoExecutor(),
        )
    )
    await until(lambda: held.started == ["a", "b"], tick=0)
    held.release["a"].set()
    # `c` was waiting for a slot before `a` ended, so it takes the slot `a` frees.
    await until(lambda: held.started == ["a", "b", "c"], tick=0)
    held.release["b"].set()
    await until(lambda: held.started == ["a", "b", "c", "d"], tick=0)
    held.release["c"].set()
    held.release["d"].set()
    result = await running

    assert held.most_running == 2
    assert held.sent["d"]["frame_ref"] == _frame_of("a")
    assert held.sent["c"]["frame_ref"] == OPS_PAIR
    text = _text(result)
    # An all-ok plan opens with no count line, and each frame pair prints once.
    assert text.startswith(f"- a (filter): a digest. {_frame_line('a')}\n")
    assert "run_steps:" not in text
    assert "reporters_summed" not in text and "origin_catalogue_stale" not in text
    assert f"[d]\nd digest\n{_frame_line('d')}" in text and "[a]" not in text
    assert all(text.count(_frame_line(step)) == 1 for step in "abcd")
    assert result.is_error is False


async def test_a_refused_step_skips_its_readers_and_the_rest_run(catalogue: Catalogue) -> None:
    """The answer's `_meta["dfo/steps"]` lists every step as `{id, op, state, code,
    expansion}`, and its last line is the envelope of the steps that did not run ok."""
    held = _Held("abc", refuse=frozenset({"a"}))
    for event in held.release.values():
        event.set()
    plan = {"steps": [_step("a", PAIR), _step("b", "a"), _step("c", PAIR)]}

    result = await run_steps(
        plan,
        catalogue=_NoteSchema.of(catalogue),
        handlers={"filter": held.handler()},
        executor=_NoExecutor(),
    )

    assert held.started == ["a", "c"]
    assert result.is_error is True
    assert (result.meta or {})[STEPS_META_KEY] == [
        {
            "id": "a",
            "op": "filter",
            "state": "refused",
            "code": "frame_not_held",
            "expansion": ["filter"],
            "handle": None,
        },
        {
            "id": "b",
            "op": "filter",
            "state": "skipped",
            "code": None,
            "expansion": [],
            "handle": None,
        },
        {
            "id": "c",
            "op": "filter",
            "state": "ok",
            "code": None,
            "expansion": ["filter"],
            "handle": _frame_of("c"),
        },
    ]
    assert (result.meta or {})[REFUSAL_META_KEY]["code"] == "frame_not_held"
    envelope = _envelope(result)
    assert envelope["code"] == "frame_not_held"
    assert envelope["completed"] == {"c": _frame_of("c")}
    assert [(s["id"], s["state"]) for s in envelope["steps"]] == [
        ("a", "refused"),
        ("b", "skipped"),
    ]
    assert envelope["steps"][1]["reason"] == "reads a (refused)"
    text = _text(result)
    assert text.splitlines()[:3] == [
        "run_steps: 1 ok, 1 refused, 1 skipped.",
        "- a (filter) refused: a refused.",
        "- b (filter) skipped: Resend it with a, which it reads.",
    ]
    # No resent step reads a finished one, so the closing line asks for no frame.
    assert text.endswith("\n\nResend a and b, corrected as their lines say.")


async def test_steps_the_deadline_cuts_are_not_run_and_finished_ones_return(
    catalogue: Catalogue, caplog: pytest.LogCaptureFixture
) -> None:
    """`b` starts as the clock passes the deadline, and `a` ends after it. `b`, still
    running then, and `c`, never started, end `not_run`, and `a`'s digest returns. The
    call answers `steps_not_run`, whose span the parent records as an error, so the
    line naming the cut steps is a warning."""
    now = [0.0]
    deadline = CallDeadline.after(42.0, clock=lambda: now[0])
    held = _Held("abc")

    def past_the_deadline(step: str) -> None:
        if step == "b":
            now[0] = 43.0
            held.release["a"].set()

    held.on_start = past_the_deadline
    plan = {
        "steps": [_step("a", PAIR), _step("b", PAIR), _step("c", PAIR)],
        "return": ["a", "b"],
    }

    with use_call_deadline(deadline), caplog.at_level(logging.WARNING):
        result = await run_steps(
            plan,
            catalogue=_NoteSchema.of(catalogue),
            handlers={"filter": held.handler()},
            executor=_NoExecutor(),
        )

    assert [r.levelno for r in caplog.records if "deadline cut" in r.getMessage()] == [
        logging.WARNING
    ]
    assert held.started == ["a", "b"]
    states = {s["id"]: s["state"] for s in (result.meta or {})[STEPS_META_KEY]}
    assert states == {"a": "ok", "b": "not_run", "c": "not_run"}
    envelope = _envelope(result)
    assert envelope["code"] == "steps_not_run"
    assert {s["id"]: s["reason"] for s in envelope["steps"]} == {
        "b": "the call's deadline passed before it finished",
        "c": "the call's deadline passed before it started",
    }
    assert envelope["completed"] == {"a": _frame_of("a")}
    assert f"\n\n[a]\na digest\n{_frame_line('a')}\n\n" in _text(result)
    assert result.is_error is True


@pytest.mark.parametrize("cut", ["refused", "deadline"])
async def test_each_step_of_a_failed_plan_says_how_it_ended(cut: str, catalogue: Catalogue) -> None:
    """Each step's entry of a failed plan carries its own refusal's retry mode and
    message, or its cut state, and a step that sent no write carries no
    `may_have_written`. The top level names the steps to resend, here the retryable
    refusal alone or the cut step, and leaves each step's own guidance in its entry."""
    held = _Held("abf", refuse=frozenset({"a", "b"}) if cut == "refused" else frozenset())
    held.modes = {"a": RetryMode.DO_NOT_RETRY, "b": RetryMode.CORRECT_AND_RETRY}
    now = [0.0]
    deadline = CallDeadline.after(42.0, clock=lambda: now[0])
    if cut == "refused":
        for event in held.release.values():
            event.set()
    else:

        def cut_b(step: str) -> None:
            if step == "b":
                now[0] = 43.0
                held.release["f"].set()

        held.on_start = cut_b
    steps = (
        [_step("a", PAIR), _step("b", PAIR)]
        if cut == "refused"
        else [_step("f", PAIR), _step("b", PAIR)]
    )

    with use_call_deadline(deadline):
        result = await run_steps(
            {"steps": steps},
            catalogue=_NoteSchema.of(catalogue),
            handlers={"filter": held.handler()},
            executor=_NoExecutor(),
        )

    envelope = _envelope(result)
    entries = {entry["id"]: entry for entry in envelope["steps"]}
    assert result.is_error is True
    assert all("may_have_written" not in entry for entry in entries.values())
    if cut == "refused":
        assert (envelope["code"], envelope["retry_mode"], envelope["fix"]) == (
            "frame_not_held",
            "correct_and_retry",
            {"resend": ["b"]},
        )
        assert {i: (e["retry_mode"], e["message"]) for i, e in entries.items()} == {
            "a": ("do_not_retry", "a refused."),
            "b": ("correct_and_retry", "b refused."),
        }
    else:
        assert envelope["code"] == "steps_not_run"
        assert envelope["completed"] == {"f": _frame_of("f")}
        assert (entries["b"]["state"], envelope["fix"]) == ("not_run", {"resend": ["b"]})


def _writing(
    *,
    now: list[float],
    released: asyncio.Event,
    sent: bool,
    refuse: OpResult | None = None,
) -> OpHandler:
    """A chart handler that sends a write when `sent` is set, then answers `refuse` or, past the deadline it moves the
    clock to, never answers, releasing the plan's other step."""

    async def chart(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        if sent:
            note_write()
        if refuse is not None:
            return refuse
        now[0] = 43.0
        released.set()
        await asyncio.Event().wait()
        raise AssertionError("the deadline cuts the write")

    return chart


# Each row: the chart step's args, whether it sends its write before the deadline cuts
# it, its entry's `may_have_written`, and the top level's retry mode and `fix`.
_CUT_WRITES: dict[str, tuple[dict[str, Any], bool, Any, str, dict[str, Any]]] = {
    "a create cut before its write": (
        {"frame_ref": PAIR},
        False,
        None,
        "correct_and_retry",
        {"resend": ["c"]},
    ),
    "a create cut after its write": (
        {"frame_ref": PAIR},
        True,
        True,
        "do_not_retry",
        {"resend": []},
    ),
}


@pytest.mark.parametrize("row", list(_CUT_WRITES))
async def test_a_chart_the_deadline_cuts_may_have_written_only_once_it_sent_a_create(
    row: str, catalogue: Catalogue
) -> None:
    """A chart step may have written only when the deadline cut it after it sent a
    create. A plan with a finished step names the steps to resend, and none that may
    have written."""
    args, sent, may_have_written, mode, fix = _CUT_WRITES[row]
    now = [0.0]
    held = _Held("f")
    plan = {"steps": [_step("f", PAIR), {"id": "c", "op": "chart", "args": args}]}

    with use_call_deadline(CallDeadline.after(42.0, clock=lambda: now[0])):
        result = await run_steps(
            plan,
            catalogue=_NoteSchema.of(catalogue),
            handlers={
                "filter": held.handler(),
                "chart": _writing(now=now, released=held.release["f"], sent=sent),
            },
            executor=_NoExecutor(),
        )

    envelope = _envelope(result)
    [entry] = envelope["steps"]
    assert entry["state"] == "not_run"
    assert entry.get("may_have_written") is may_have_written
    assert (envelope["retry_mode"], envelope["fix"]) == (mode, fix)


async def test_a_plan_whose_cut_create_may_have_written_resends_only_the_other_cut_step(
    catalogue: Catalogue,
) -> None:
    """A create the deadline cut after it sent its write is left out of `fix.resend`,
    and the plan is told to resend only the cut step that wrote nothing, never to send
    fewer steps or the plan again."""
    now = [0.0]
    held = _Held("fn")
    plan = {
        "steps": [
            _step("f", PAIR),
            {"id": "c", "op": "chart", "args": {"frame_ref": PAIR}},
            _step("n", PAIR),
        ]
    }

    with use_call_deadline(CallDeadline.after(42.0, clock=lambda: now[0])):
        result = await run_steps(
            plan,
            catalogue=_NoteSchema.of(catalogue),
            handlers={
                "filter": held.handler(),
                "chart": _writing(now=now, released=held.release["f"], sent=True),
            },
            executor=_NoExecutor(),
        )

    envelope = _envelope(result)
    states = {e["id"]: (e["state"], e.get("may_have_written")) for e in envelope["steps"]}
    assert states == {"c": ("not_run", True), "n": ("not_run", None)}
    assert (envelope["retry_mode"], envelope["fix"]) == ("correct_and_retry", {"resend": ["n"]})
    assert "fewer" not in envelope["message"]


# `not_found` is a read's: a create answers `dataset_unknown` for a source it lacks.
_REFUSED_FOR_GOOD = sorted(
    code
    for code in route_codes("POST", "/v2/components") - {"not_found"}
    if problem_codes()[code][1] != "retry"
)
# Those that go out under another code or are not to retry: the code sent and `resend`.
_SENT: dict[str, tuple[str, list[str]]] = {
    "dataset_not_carried_over": ("definition_not_held", ["c"]),
    "dataset_unknown": ("definition_not_held", ["c"]),
    "idempotency_key_reused": ("chart_call_conflict", ["c"]),
    "invalid_api_key": ("internal_error", []),
    "method_not_allowed": ("internal_error", []),
    "payload_too_large": ("chart_too_large", ["c"]),
    "subject_inactive": ("forbidden", []),
    "unauthenticated": ("internal_error", []),
    "unsupported_media_type": ("internal_error", []),
    "version_replaced": ("snapshot_revoked", ["c"]),
}


def _write_refused(code: str) -> OpResult:
    """`write_component`'s refusal of `code`, not converted, to repeat after a delay."""
    child = narrowed(
        "write_component",
        {"code": code, "retry_mode": RetryMode.RETRY_AFTER_DELAY.value, "fix": {}},
        upstream_code=None,
    )
    return OpResult(op="write_component", content=[], child=child)


# The chart's own refusal after its write was stored, with no child's behind it.
_UNRESOLVED = refused_op(
    "chart",
    code="resolved_revision_unavailable",
    retry_mode=RetryMode.CORRECT_AND_RETRY,
    message="Refused.",
    fix={},
)


# Each row: the write's refusal, whether another step refuses beside it, the step's
# `may_have_written`, the code sent for it, and the top level's `resend`.
@pytest.mark.parametrize(
    ("refused", "beside", "may_have_written", "public", "resend"),
    [
        pytest.param(refused, beside, written, public, resend, id=f"{refused.code}-{beside}")
        for refused, beside, written, public, resend in (
            (_write_refused("transient_unavailable"), True, True, "transient_unavailable", ["a"]),
            (_write_refused("transient_unavailable"), False, True, "transient_unavailable", []),
            (_write_refused("service_unavailable"), False, True, "service_unavailable", []),
            (_write_refused("allowance_exhausted"), False, None, "allowance_exhausted", []),
            # A code no row answers says nothing of whether the chart was stored.
            (_write_refused("new_platform_code"), False, True, "service_unavailable", []),
            (_write_refused("write_refused"), False, None, "forbidden", []),
            (_UNRESOLVED, False, True, "resolved_revision_unavailable", []),
            # What the native components route refuses for good, each before its write.
            *(
                (_write_refused(code), False, None, *_SENT.get(code, (code, ["c"])))
                for code in _REFUSED_FOR_GOOD
            ),
        )
    ],
)
async def test_a_refused_create_may_have_written_unless_refused_before_its_write(
    refused: OpResult,
    beside: bool,
    may_have_written: Any,
    public: str,
    resend: list[str],
    catalogue: Catalogue,
) -> None:
    """A create whose write was sent and then refused may have landed, unless its code
    is one the write's checks answer before it is stored. A step that may have written
    is left out of `fix.resend`, so beside another refusal the top level answers with
    that step's code, and alone with its own code and `do_not_retry`. The child's code
    decides, whatever code the public refusal states in its place."""
    held = _Held("a", refuse=frozenset({"a"}))
    held.release["a"].set()
    plan = {
        "steps": [
            {"id": "c", "op": "chart", "args": {"frame_ref": PAIR}},
            *([_step("a", PAIR)] if beside else []),
        ]
    }

    result = await run_steps(
        plan,
        catalogue=_NoteSchema.of(catalogue),
        handlers={
            "filter": held.handler(),
            "chart": _writing(now=[0.0], released=asyncio.Event(), sent=True, refuse=refused),
        },
        executor=_NoExecutor(),
    )

    envelope = _envelope(result)
    entries = {entry["id"]: entry for entry in envelope["steps"]}
    assert entries["c"].get("may_have_written") is may_have_written
    assert envelope["code"] == ("frame_not_held" if beside else public)
    assert envelope["fix"] == {"resend": resend}
    if may_have_written and not beside:
        assert envelope["retry_mode"] == "do_not_retry"
    [account] = [a for a in (result.meta or {})[STEPS_META_KEY] if a["id"] == "c"]
    assert account["code"] == public


# The plan shapes the resend rule is checked over, each step with the step it reads, if
# any: a chain a -> b -> c, a fork a -> b, a -> c, and two roots a, b with c reading a.
_SHAPES = {
    "chain": {"a": None, "b": "a", "c": "b"},
    "fork": {"a": None, "b": "a", "c": "a"},
    "roots": {"a": None, "b": None, "c": "a"},
}
# Each step's possible outcomes; a refusal names its retry mode and `retry_after_s`.
_OUTCOMES: tuple[tuple[str, RetryMode | None, float | None], ...] = (
    ("ok", None, None),
    ("refused", RetryMode.CORRECT_AND_RETRY, None),
    ("refused", RetryMode.RETRY_AFTER_DELAY, 0.0),
    ("refused", RetryMode.RETRY_AFTER_DELAY, 5.0),
    ("refused", RetryMode.RETRY_AFTER_DELAY, 30.0),
    ("refused", RetryMode.REFRESH_THEN_RETRY, None),
    ("refused", RetryMode.DO_NOT_RETRY, None),
    ("skipped", None, None),
    ("not_run", None, None),
    ("may_have_written", None, None),
)
# The plan's `return`, which a retry keeps to the ids it resends.
_RETURN = ["a", "c"]


def _outcome(step: str, op: str, outcome: tuple[str, Any, Any]) -> StepResult:
    """`step`'s `StepResult` for `outcome`: a finished chart holds a component, any other
    finished step a frame, and a refusal the code `<step>harness.studio.edit.reads.refused`."""
    state, mode, delay = outcome
    if state == "ok":
        handle = (
            {"component": {"component_id": f"cmp_{step}", "write_token": f"cmw_{step}"}}
            if op == "chart"
            else {"frame_ref": _frame_of(step)}
        )
        content = [TextContent(type="text", text=f"{step} digest")]
        return StepResult(
            id=step, op=op, state="ok", result=OpResult(op=op, content=content, **handle)
        )
    if state == "refused":
        refusal = {
            "code": f"{step}_refused",
            "retry_mode": mode.value,
            "message": "No.",
            "fix": {},
        }
        if delay is not None:
            refusal["retry_after_s"] = delay
        return StepResult(
            id=step, op=op, state="refused", result=OpResult(op=op, content=[], refusal=refusal)
        )
    if state == "may_have_written":
        return StepResult(id=step, op=op, state="not_run", started=True, wrote=True)
    return StepResult(id=step, op=op, state=state, reason="r")


def _feasible(
    reads: Mapping[str, str | None], ops: Mapping[str, str], outcomes: Mapping[str, Any]
) -> bool:
    """Whether `outcomes` can happen. A step reading one that did not end `ok` is skipped,
    or, when what it reads was cut, may itself be cut while it waits; a step reading
    nothing unfinished is never skipped. Only a chart may have written."""
    for step, dep in reads.items():
        state = outcomes[step][0]
        dep_state = None if dep is None else outcomes[dep][0]
        if dep_state is not None and dep_state != "ok":
            cut = dep_state in ("not_run", "may_have_written")
            if state != "skipped" and not (cut and state == "not_run"):
                return False
        elif state == "skipped":
            return False
        if state.startswith("may_have_") and ops[step] != "chart":
            return False
    return True


async def _ok_filter(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
    """A filter that answers a frame."""
    return OpResult(
        op="filter",
        content=[TextContent(type="text", text="kept")],
        frame_ref=OPS_PAIR,
    )


async def _ok_chart(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
    """A chart that answers a component and no frame."""
    return OpResult(
        op="chart",
        content=[TextContent(type="text", text="drawn")],
        component={"component_id": "cmp_r"},
    )


def _closing_plan(
    catalogue: Catalogue, firsts: Sequence[str], *, failed: bool
) -> tuple[Plan, list[StepResult]]:
    """A plan of a chart step per line in `firsts`, each its step's first line and its
    component `cmp_<n>`, then a filter that ran or refused."""
    ids = [f"s{index}" for index in range(len(firsts))]
    steps = [{"id": step, "op": "chart", "args": {"frame_ref": PAIR}} for step in ids] + [
        {"id": "c", "op": "filter", "args": {"frame_ref": PAIR, "predicates": []}}
    ]
    plan, problems = validate_plan(
        {"steps": steps, "return": []}, catalogue=catalogue, ops={"filter", "chart"}
    )
    assert problems == []
    results = [
        StepResult(
            id=step,
            op="chart",
            state="ok",
            result=OpResult(
                op="chart",
                content=[TextContent(type="text", text=first)],
                component={"component_id": f"cmp_{index}"},
            ),
        )
        for index, (step, first) in enumerate(zip(ids, firsts, strict=True))
    ]
    outcome = ("refused", RetryMode.DO_NOT_RETRY, None) if failed else ("ok", None, None)
    return plan, [*results, _outcome("c", "filter", outcome)]


_MADE = "Line chart made (component_id=`cmp_{n}`). {state}"


@pytest.mark.parametrize("failed", [False, True], ids=["ran", "failed"])
@pytest.mark.parametrize(
    ("views", "show"),
    [
        (ViewSupport.DECLARED, chart_reply.SHOW_INSTRUCTION),
        (ViewSupport.UNDECLARED, chart_reply.SHOW_INSTRUCTION),
        (ViewSupport.UNKNOWN, chart_reply.SHOW_INSTRUCTION_UNKNOWN),
    ],
    ids=["views", "png", "unknown"],
)
@pytest.mark.parametrize(
    ("firsts", "shows"),
    [
        ([], False),
        ([_MADE.format(n=0, state=chart_reply.STEP_NOT_SHOWN)], True),
        (
            [
                _MADE.format(n=0, state=chart_reply.STEP_NOT_SHOWN),
                _MADE.format(n=1, state=chart_reply.STEP_NOT_SHOWN),
            ],
            True,
        ),
        ([_MADE.format(n=0, state=chart_reply.STEP_NO_VIEW)], False),
    ],
    ids=["no-chart", "one-made", "two-made", "no-view"],
)
def test_a_plan_closes_once_with_how_to_show_its_charts(
    monkeypatch: pytest.MonkeyPatch,
    catalogue: Catalogue,
    views: ViewSupport,
    show: str,
    failed: bool,
    firsts: list[str],
    shows: bool,
) -> None:
    """Chart step lines state a fact, not shown yet or no view; the plan's answer closes
    with how to show a chart on this client where a step's is not shown yet, once
    however many steps call for it, and names no write token."""
    monkeypatch.setattr(run_module, "current_view_support", lambda: views)
    plan, results = _closing_plan(catalogue, firsts, failed=failed)

    text = render_plan(plan, results, catalogue=catalogue).content[0].text

    if shows:
        assert text.endswith(f"\n\n{show}"), text
    assert text.count("To show a step's chart") == int(shows)
    assert "cmw_" not in text
    assert "write_token" not in text


async def test_fix_resend_is_a_valid_retry_for_every_outcome_of_small_plans(
    catalogue: Catalogue,
) -> None:
    """For every feasible outcome of every step of a chain, a fork and two roots of
    three steps, with a chart at each position or none, a failed plan's envelope holds
    these properties. A plan with a step reading a chart is refused before it runs. Every
    non-ok entry carries a retry mode: a resent step's its own, any other `do_not_retry`,
    with a refused step's own diagnosis kept as `upstream`.
    The top level's code is a refused step's whenever a step refused, else
    `steps_not_run`; its mode is `do_not_retry` exactly when `fix.resend` is empty, and
    every resent step's mode agrees with it unless it is `correct_and_retry`; its
    `retry_after_s` is the largest of the resent steps'. `fix.resend` holds no finished
    step, none that may have written, no `do_not_retry` step, and no
    `refresh_then_retry` step reading a finished step. The retry it describes, each read
    of a finished step replaced by that step's frame and `return` kept to resent ids,
    runs through the plan runner with every op answering, and every step finishes."""
    checked = resent = 0
    for (shape, reads), chart_at in itertools.product(_SHAPES.items(), [None, "a", "b", "c"]):
        ops = {step: "chart" if step == chart_at else "filter" for step in reads}
        steps = [
            {
                "id": step,
                "op": ops[step],
                "args": {
                    "frame_ref": dep or PAIR,
                    **({} if ops[step] == "chart" else {"predicates": []}),
                },
            }
            for step, dep in reads.items()
        ]
        plan, problems = validate_plan(
            {"steps": steps, "return": _RETURN}, catalogue=catalogue, ops={"filter", "chart"}
        )
        if chart_at is not None and chart_at in reads.values():
            assert problems, (shape, chart_at)
            continue
        assert problems == [], (shape, chart_at, problems)
        for combination in itertools.product(_OUTCOMES, repeat=len(reads)):
            outcomes = dict(zip(reads, combination, strict=True))
            if not _feasible(reads, ops, outcomes) or all(o[0] == "ok" for o in combination):
                continue
            results = [_outcome(step, ops[step], outcomes[step]) for step in reads]
            envelope = render_plan(plan, results, catalogue=catalogue).structured_content or {}
            case = (
                shape,
                chart_at,
                {k: v[0] if v[1] is None else (v[1].value, v[2]) for k, v in outcomes.items()},
            )
            checked += 1
            refused = [s for s in reads if outcomes[s][0] == "refused"]
            entries = {entry["id"]: entry for entry in envelope["steps"]}
            resend = envelope["fix"]["resend"]
            mode = envelope["retry_mode"]
            assert envelope["code"] in (
                {f"{s}_refused" for s in refused} if refused else {"steps_not_run"}
            ), case
            assert all("retry_mode" in entry for entry in entries.values()), case
            assert all(
                (entries[s] if s in resend else entries[s]["upstream"])["retry_mode"]
                == outcomes[s][1]
                for s in refused
            ), case
            assert all(
                entry["retry_mode"] == "do_not_retry"
                for step, entry in entries.items()
                if step not in resend
            ), case
            assert all(s in entries for s in resend), case
            assert all(mode in (entries[s]["retry_mode"], "correct_and_retry") for s in resend), (
                case
            )
            assert (mode == "do_not_retry") is (not resend), case
            # A zero wait (`Retry-After: 0`) is no wait, and states none.
            delays = [outcomes[s][2] for s in resend if (outcomes[s][2] or 0) > 0]
            assert envelope.get("retry_after_s") == (max(delays) if delays else None), case
            said = {5.0: "Wait 5 seconds first.", 30.0: "Wait 30 seconds first."}
            assert (said[max(delays)] in envelope["message"]) if delays else True, case
            assert ("seconds first." in envelope["message"]) is bool(delays), case
            assert "Wait 1 second " not in envelope["message"], case
            finished = {s for s in reads if outcomes[s][0] == "ok"}
            uncertain = {s for s in reads if outcomes[s][0].startswith("may_have_")}
            never = {s for s in reads if outcomes[s][1] == RetryMode.DO_NOT_RETRY}
            stale = {
                s
                for s in reads
                if outcomes[s][1] == RetryMode.REFRESH_THEN_RETRY and reads[s] in finished
            }
            assert not set(resend) & (finished | uncertain | never | stale), case
            if not resend:
                continue
            resent += 1
            completed = envelope.get("completed", {})
            retry_steps = [
                {
                    **step,
                    "args": {
                        **step["args"],
                        "frame_ref": completed[ref]
                        if isinstance(ref := step["args"]["frame_ref"], str) and ref in completed
                        else ref,
                    },
                }
                for step in steps
                if step["id"] in resend
            ]
            returns = [step for step in _RETURN if step in resend]
            retry = {"steps": retry_steps, **({"return": returns} if returns else {})}
            replayed = await run_steps(
                retry,
                catalogue=catalogue,
                handlers={"filter": _ok_filter, "chart": _ok_chart},
                executor=_NoExecutor(),
            )
            assert replayed.is_error is False, (case, replayed.content[0].text)
    assert checked > 400 and resent > 150, (checked, resent)


async def test_a_deadline_cut_beside_a_refusal_is_named_and_logged_as_an_error(
    catalogue: Catalogue, caplog: pytest.LogCaptureFixture
) -> None:
    """Beside a refusal, the deadline cut is logged as an error, since the plan answers
    the refusal's code."""
    now = [0.0]
    deadline = CallDeadline.after(42.0, clock=lambda: now[0])
    held = _Held("arn", refuse=frozenset({"r"}))
    for event in held.release.values():
        event.set()

    def past_the_deadline(step: str) -> None:
        if step == "r":
            now[0] = 43.0

    held.on_start = past_the_deadline
    plan = {"steps": [_step("a", PAIR), _step("r", PAIR), _step("n", "a")]}

    with use_call_deadline(deadline), caplog.at_level(logging.WARNING):
        result = await run_steps(
            plan,
            catalogue=_NoteSchema.of(catalogue),
            handlers={"filter": held.handler()},
            executor=_NoExecutor(),
        )

    states = {s["id"]: s["state"] for s in (result.meta or {})[STEPS_META_KEY]}
    assert states == {"a": "ok", "r": "refused", "n": "not_run"}
    envelope = _envelope(result)
    assert envelope["code"] == "frame_not_held"
    assert [r.levelno for r in caplog.records if "deadline cut" in r.getMessage()] == [
        logging.ERROR
    ]


async def test_a_step_the_plan_does_not_return_carries_its_caveats_on_its_line(
    catalogue: Catalogue,
) -> None:
    """An intermediate compare's facet caveat sits in its digest, which the answer does
    not carry, so its step line names it beside its warning codes, read from the
    caveats the result states in `_meta` whatever its text says. Every caveat prints,
    however many there are."""
    caveats = [f"facet 'provenance' auto-selected 'dcid:OECD{at}'" for at in range(4)]

    async def compare(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        step = arguments["note"]
        digest = "compare: 1 row"
        return op_result(
            "filter",
            ToolResult(
                content=[TextContent(type="text", text=digest)],
                structured_content={**_frame_of(step), "warnings": [{"code": "reporters_summed"}]},
                meta={RESULT_CAVEATS_META_KEY: caveats},
            ),
        )

    plan = {"steps": [_step("a", PAIR), _step("b", "a")], "return": ["b"]}
    result = await run_steps(
        plan,
        catalogue=_NoteSchema.of(catalogue),
        handlers={"filter": compare},
        executor=_NoExecutor(),
    )

    line_a, *rest = _text(result).splitlines()
    assert line_a == (
        f"- a (filter): compare: 1 row. Caveats: {' | '.join(caveats)}. {_frame_line('a')}"
    )
    assert "Caveats:" not in "\n".join(rest)


async def _ranking(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
    step = arguments["note"]
    digest = f"Top 2 of 141 recipients, 2022 ({step}):\n  1. India: US$3.0 billion\n  2. Kenya: US$2.0 billion"
    return op_result(
        "filter",
        ToolResult(
            content=[TextContent(type="text", text=digest)],
            structured_content=_frame_of(step),
        ),
    )


@pytest.mark.parametrize(
    ("plan", "whole", "lead"),
    [
        pytest.param({"steps": [_step("a", PAIR), _step("b", PAIR)]}, "ab", "", id="two-leaves"),
        pytest.param({"steps": [_step("a", PAIR), _step("b", "a")]}, "b", "a", id="a-feeds-b"),
        pytest.param(
            {"steps": [_step("a", PAIR), _step("b", PAIR)], "return": ["b"]},
            "b",
            "a",
            id="return-named",
        ),
    ],
)
async def test_a_step_no_step_reads_prints_its_whole_digest(
    plan: dict[str, Any], whole: str, lead: str, catalogue: Catalogue
) -> None:
    """With no `return`, every step no other step reads is an answer the caller asked
    for, so its ranking prints whole whatever its position; a step another step reads
    prints its lead, and a named `return` is followed as named."""
    result = await run_steps(
        plan,
        catalogue=_NoteSchema.of(catalogue),
        handlers={"filter": _ranking},
        executor=_NoExecutor(),
    )

    text = _text(result)
    for step in whole:
        assert f"[{step}]\nTop 2 of 141 recipients, 2022 ({step}):\n  1. India" in text
    for step in lead:
        assert text.startswith(
            f"- {step} (filter): Top 2 of 141 recipients, 2022 ({step}). {_frame_line(step)}"
        )
        assert f"[{step}]" not in text
    assert all(text.count(_frame_line(step)) == 1 for step in "ab")


@pytest.mark.parametrize("ended_by", ["client-disconnect", "outer-timeout"])
async def test_a_cancelled_plan_starts_no_step_after_it_ends(
    ended_by: str, catalogue: Catalogue
) -> None:
    """The request owns every step: once it is cancelled, by a client that went away or
    by a timeout around it, a chart waiting on a step that then finishes never starts,
    so no write outlives the request's admission."""
    held = _Held("a")
    charted: list[Mapping[str, Any]] = []

    async def chart(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        charted.append(arguments)
        return OpResult(op="chart", content=[TextContent(type="text", text="chart: drawn.")])

    plan = {
        "steps": [_step("a", PAIR), {"id": "c", "op": "chart", "args": {"frame_ref": "a"}}],
    }
    running = run_steps(
        plan,
        catalogue=_NoteSchema.of(catalogue),
        handlers={"filter": held.handler(), "chart": chart},
        executor=_NoExecutor(),
    )

    if ended_by == "client-disconnect":
        request = asyncio.create_task(running)
        await until(lambda: held.started == ["a"], tick=0)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    else:

        async def timed() -> None:
            async with asyncio.timeout(0):
                await running

        request = asyncio.create_task(timed())
        with pytest.raises(TimeoutError):
            await request
    held.release["a"].set()
    for _ in range(20):
        await asyncio.sleep(0)

    assert charted == []
    assert held.running == 0


@pytest.mark.parametrize(("ending", "steps"), [("refused", 2), ("deadline", 2), ("deadline", 1)])
async def test_a_plan_no_step_of_which_ends_ok_refuses_with_retry_guidance(
    ending: str, steps: int, catalogue: Catalogue, caplog: pytest.LogCaptureFixture
) -> None:
    """A plan none of whose steps ends `ok` answers a refusal like every other: a code,
    a retry mode, a message and a fix naming the steps to resend, beside the steps. A
    plan the deadline cut whole is told to send fewer steps, or, of one step, to narrow
    it or send it again later.
    Its `steps_not_run` is recorded as an error on the call's span, so the line naming
    the cut steps is a warning and the cut is an error once."""
    held = _Held("ab", refuse=frozenset({"a"}))
    for event in held.release.values():
        event.set()
    plan = {"steps": [_step("a", PAIR), _step("b", "a")][:steps]}
    now = [0.0]
    deadline = CallDeadline.after(42.0 if ending == "refused" else 0.0, clock=lambda: now[0])

    with use_call_deadline(deadline), caplog.at_level(logging.WARNING):
        result = await run_steps(
            plan,
            catalogue=_NoteSchema.of(catalogue),
            handlers={"filter": held.handler()},
            executor=_NoExecutor(),
        )

    envelope = result.structured_content or {}
    assert result.is_error is True
    assert envelope["code"] == ("frame_not_held" if ending == "refused" else "steps_not_run")
    assert envelope["retry_mode"] == RetryMode.CORRECT_AND_RETRY
    assert envelope["message"]
    assert isinstance(envelope["fix"], dict)
    assert [s["id"] for s in envelope["steps"]] == ["a", "b"][:steps]
    # Every failed plan names the steps to send again; the reader `b` of `a` follows it.
    assert envelope["fix"]["resend"] == ["a", "b"][:steps]
    if ending == "deadline":
        assert envelope["fix"] == (
            {"resend": ["a"]} if steps == 1 else {"resend": ["a", "b"], "steps": "fewer"}
        )
        assert ("fewer steps" in envelope["message"]) is (steps > 1)
    assert [r.levelno for r in caplog.records if r.levelno >= logging.WARNING] == (
        [logging.WARNING] if ending == "deadline" else []
    )


# ----------------------------------------------------------------------------
# Admission and the parent


@pytest.mark.parametrize(
    ("steps", "cost"),
    [
        (None, AdmissionCost(slots=1, tokens=1)),
        ([{}], AdmissionCost(slots=1, tokens=1)),
        ([{}] * 5, AdmissionCost(slots=2, tokens=5)),
        ([{}] * 13, AdmissionCost(slots=2, tokens=12)),
    ],
)
def test_a_plan_costs_two_slots_at_most_and_a_token_a_step(steps: Any, cost: AdmissionCost) -> None:
    assert plan_cost({"steps": steps}) == cost


def _plan_of(count: int) -> dict[str, Any]:
    return {"steps": [{"id": f"s{i}", "op": "get_data", "args": {}} for i in range(count)]}


async def test_a_plan_whose_tokens_do_not_fit_is_refused_whole_and_draws_none() -> None:
    """From a bucket holding two, a three-step plan is refused `rate_limited` and draws
    nothing, so a two-step plan is still admitted, and checked, after it."""
    limits = PublicLimits.from_settings(
        Settings(mcp_api_token=TOKEN, combined_mcp_requests_per_s=0.001, combined_mcp_burst=12)
    )
    assert await limits.bucket.consume(10)
    parent = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN), limits=limits)

    async with Client(parent) as client:
        answers = [
            await client.call_tool("run_steps", _plan_of(count), raise_on_error=False)
            for count in (3, 2, 1)
        ]

    codes = [(a.meta or {})[REFUSAL_META_KEY]["code"] for a in answers]
    assert codes == ["rate_limited", "steps_invalid", "rate_limited"]
    assert all(answer.is_error for answer in answers)


@pytest.mark.parametrize(
    "case",
    [
        "rank",
        "top_n_tie",
        "ascending",
        "partition",
        "window",
        "moved",
        "moved_unbounded",
        "too_many",
        "duplicate",
        "limit",
        "nonfinite",
    ],
)
async def test_public_steps_rank_the_dataset_the_caller_fetched(
    case: str,
    records: InMemoryMaterialisationStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ranking reads the source's latest version. In the case `moved_unbounded` that version
    has a later year and one more member than the frame, and the call names no year or limit."""
    source = FrameRef(spec_id=SPEC, content_version="cv_" + "3" * 32)
    rendered = FrameRef(spec_id=SPEC, content_version="cv_" + "4" * 32)
    derived = FrameRef(spec_id="spec_" + "5" * 32, content_version="cv_" + "6" * 32)
    kenya, ghana, nigeria = "country/KEN", "country/GHA", "country/NGA"

    def places(
        values: Sequence[tuple[str, float]], *, duplicate: bool = False, year: str = "2023"
    ) -> Frame:
        return Frame.build(
            role_keys=["observationAbout"],
            rows=[
                {
                    "stat_var": f"dcid:Test{index if duplicate else ''}",
                    "observationAbout": member,
                    "time_period": year,
                    "value": value,
                    "unit": {"currency": "USD", "prices": "current"},
                }
                for index, (member, value) in enumerate(values)
            ],
        )

    async def hold(ref: FrameRef, frame: Frame, version: str) -> None:
        await records.put(
            ref,
            frame=frame,
            trace=MaterialisationTrace(
                upstream_trace={},
                spec_id=ref.spec_id,
                content_version=ref.content_version,
                dataset_content_version=version,
                v2_version=True,
            ),
            writer="test",
        )

    middle = 7 if case == "top_n_tie" else 3
    source_rows = [(kenya, 9.0), (ghana, float(middle)), (nigeria, 7.0)]
    await hold(rendered, places(source_rows), source.content_version)
    kept = [(kenya, 9.0), (nigeria, 7.0)]
    if case in {"top_n_tie", "limit", "ascending"}:
        kept = source_rows
    if case == "duplicate":
        kept = [(kenya, 9.0), (kenya, 8.0)]
    unbounded = case in {"moved_unbounded", "too_many"}
    if case == "moved_unbounded":
        kept = [*source_rows, ("country/TGO", 1.0)]
    if case == "too_many":
        kept = [(f"country/T{index}", float(index)) for index in range(1000)]
    out = places(kept, duplicate=case == "duplicate", year="2024" if unbounded else "2023")
    if case == "nonfinite":
        value = out.columns.index("value")
        out = Frame(
            columns=out.columns,
            table=out.table.set_column(value, "value", pa.array([float("inf"), 7.0])),
        )
    derive_calls: list[Mapping[str, Any]] = []

    async def read_derived_dataset(
        *, derive: Mapping[str, Any], read: Mapping[str, str], deadline: CallDeadline
    ) -> version_path.DerivedDatasetRead:
        assert deadline.remaining() > 0
        assert read == {"data": source.content_version}
        # The step bounds (`by`, `limit`, `period`) are the contract's route 5 body's.
        check_body("DatasetCreateRequest", {"derive": derive})
        derive_calls.append(derive)
        await hold(derived, out, derived.content_version)
        # The source has a later version than the caller fetched in the case `moved`.
        moved = case == "moved" or unbounded
        built = "cv_" + "7" * 32 if moved else source.content_version
        version = DerivedVersion(
            dataset_id=derived.spec_id,
            version_id=derived.content_version,
            inputs=(
                InputVersion(
                    name="data", dataset_id=source.spec_id, built=built, read=read["data"]
                ),
            ),
            warnings=(
                DerivedWarning(
                    code="not_kept", severity="info", detail="This version is not kept."
                ),
            ),
            members_left_out=(),
            resolved_periods=None,
            facts={},
        )
        return version_path.DerivedDatasetRead(
            ref=derived, version=version, role_keys=("observationAbout",), stat_var_count=1
        )

    monkeypatch.setattr(version_path, "read_derived_dataset", read_derived_dataset)
    parent = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    op = "top_n" if case == "top_n_tie" else "rank"
    arguments: dict[str, Any] = (
        {"by": "place", "n": 2} if op == "top_n" else {"rank_by": ["observationAbout"], "limit": 2}
    )
    if case == "ascending":
        arguments = {"rank_by": ["observationAbout"], "ascending": True}
    elif unbounded:
        arguments = {"rank_by": ["observationAbout"]}
    else:
        arguments.update(window_start="2022" if case == "window" else "2023", window_end="2023")
    if case == "partition":
        arguments["partition_by"] = ["financingProvider"]
    async with Client(parent) as client:
        result = await client.call_tool(
            "run_steps",
            {
                "steps": [
                    {
                        "id": "top",
                        "op": op,
                        "args": {"frame_ref": rendered.model_dump(), **arguments},
                    }
                ]
            },
            raise_on_error=False,
        )

    assert result.meta is not None
    [step] = result.meta[STEPS_META_KEY]
    if case in {"partition", "window"}:
        assert derive_calls == []
        assert result.is_error is True
        assert step["code"] == "derived_input_unusable"
        return
    assert derive_calls == [
        {
            "inputs": {"data": source.spec_id},
            "steps": [
                {
                    "as": "ranked",
                    "op": "rank",
                    "input": "data",
                    "by": "value",
                    "order": "asc" if case == "ascending" else "desc",
                    "period": "latest" if case == "ascending" or unbounded else 2023,
                    "limit": 1000 if case == "ascending" or unbounded else 2,
                }
            ],
        }
    ]
    if case in {"duplicate", "limit", "nonfinite", "too_many"}:
        assert result.is_error is True
        assert step["code"] == (
            "derived_input_unusable" if case == "too_many" else "upstream_error"
        )
        assert step["handle"] is None
        return

    assert result.is_error is False
    assert step["handle"] == derived.model_dump()
    text = "\n".join(block.text for block in result.content if isinstance(block, TextContent))
    if case == "top_n_tie":
        assert f"1. {kenya} · 9.0\n2. {ghana} · 7.0\n2. {nigeria} · 7.0" in text
    elif case == "moved_unbounded":
        assert "Ranked 4 members by observationAbout in 2024." in text
        assert "4. country/TGO · 1.0" in text
    elif case == "ascending":
        assert f"1. {ghana} · 3.0\n2. {nigeria} · 7.0\n3. {kenya} · 9.0" in text
    else:
        assert f"1. {kenya} · 9.0\n2. {nigeria} · 7.0" in text
        assert ghana not in text
    assert "current prices, US dollars" in text
    assert "This version is not kept." in text
    assert ("latest version of the dataset" in text) is (case in {"moved", "moved_unbounded"})


@pytest.mark.parametrize("legacy", [False, True], ids=["unconfirmed", "recorded-v1"])
async def test_rank_forwards_only_a_confirmed_legacy_spec_frame(
    legacy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = FrameRef.model_validate(PAIR)
    record = (
        MintRecord(frame=ref, dataset=ref, options=dict(DEFAULT_MINT_OPTIONS)) if legacy else None
    )

    async def lookup(spec_id: str, content_version: str, **_kwargs: Any) -> RecordVerdict:
        assert (spec_id, content_version) == (ref.spec_id, ref.content_version)
        return RecordVerdict(
            verdict=Verdict.READ if legacy else Verdict.SEND_AS_GIVEN, record=record
        )

    monkeypatch.setattr(native_rank, "frame_verdict", lookup)
    forwarded: list[Mapping[str, Any]] = []

    async def old_handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        forwarded.append(arguments)
        return OpResult(op="rank", content=[])

    arguments = {"frame_ref": PAIR, "rank_by": ["observationAbout"], "limit": 1}
    result = await native_rank.rank_handler("rank", old_handler)(arguments, _NoExecutor())
    assert forwarded == ([arguments] if legacy else [])
    assert result.code == (None if legacy else "frame_not_held")


async def test_a_plan_runs_through_mcp_on_the_recorded_runner(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """Two `aggregate` steps, the second over the first's output, run in process on
    analysis-mcp against the recorded runner replies, and `run_steps` is listed with
    the catalogue's description and schema."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        handles = await seed_fixture_store(get_frame_store())
        plan = {
            "steps": [
                {
                    "id": "by_reporter",
                    "op": "aggregate",
                    "args": {
                        "frame_ref": handles.plain_single_unit,
                        "aggregation": "sum",
                        "group_by": ["reporter"],
                    },
                },
                {
                    "id": "total",
                    "op": "aggregate",
                    "frame_ref": "by_reporter",
                    "args": {"aggregation": "sum"},
                },
            ]
        }
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client:
            listed = {tool.name: tool for tool in await client.list_tools()}
            result = await client.call_tool("run_steps", plan, raise_on_error=False)

    run_steps_tool = listed["run_steps"]
    assert run_steps_tool.description is not None
    assert run_steps_tool.description.startswith("Run a short plan of operations")
    assert run_steps_tool.input_schema["required"] == ["steps"]
    assert result.is_error is False
    assert result.structured_content is None
    steps = (result.meta or {})[STEPS_META_KEY]
    assert [{k: v for k, v in step.items() if k != "handle"} for step in steps] == [
        {
            "id": "by_reporter",
            "op": "aggregate",
            "state": "ok",
            "code": None,
            "expansion": ["aggregate"],
        },
        {"id": "total", "op": "aggregate", "state": "ok", "code": None, "expansion": ["aggregate"]},
    ]
    # Each step names the frame it made, which the next step read.
    assert [sorted(step["handle"]) for step in steps] == [["content_version", "spec_id"]] * 2
    text = result.content[0].text
    assert text.startswith("- by_reporter (aggregate): Sum by reporter value, 2021 to 2023: ")
    assert "\n\n[total]\n" in text
    # The returned frame's block ends with its frame line; a one-row total admits no
    # move, so no `Next:` line follows it.
    assert text.splitlines()[-1].startswith("Frame: spec_id=ops_")


def test_a_held_back_steps_line_states_its_whole_refusal_before_why_it_waits() -> None:
    """The model reads no envelope, so a refused step's line carries its whole message,
    however long, and a step held back from the resend keeps its own reason before the
    one that holds it back."""
    own = "The frame mixes place levels. " + "Set place_level to Country. " * 15
    assert len(own) > 300
    result = StepResult(id="c", op="filter", state="refused")
    entry = run_module._held_back(
        {"code": "place_levels_mixed", "retry_mode": "correct_and_retry", "message": own},
        result=result,
        resend=set(),
        reads_finished=False,
    )

    assert run_module._failed_line(result, entry) == (
        f"- c (filter) refused: {own} A step it reads is not resent, so neither is this one."
    )


@pytest.mark.parametrize(
    ("first", "lead"),
    [
        ("Sum by provider, 2024: US$125.4 million.", "Sum by provider, 2024: US$125.4 million."),
        ("Kept " + "x" * 190 + " US$125.4 million.", "Kept " + "x" * 190 + " ..."),
    ],
    ids=["whole", "cut"],
)
def test_a_step_lead_cut_at_its_bound_reads_as_cut(first: str, lead: str) -> None:
    """A lead past `LEAD_CHARS` ends at a word with " ...", the mark a chart step's
    cut line ends in too, so a figure it cuts never reads as a whole one."""
    outcome = OpResult(op="filter", content=[TextContent(type="text", text=f"{first}\nmore")])

    assert run_module._lead(outcome) == lead


def test_a_chart_step_lead_keeps_its_handle_and_clause_whole() -> None:
    """A chart bounds its own line, cutting only what it shows, so an id as long as the
    grammar allows and the clause naming whether it is shown stay whole, and the step
    keeps the line as the chart wrote it."""
    component_id = "cmp_" + "a" * 64
    first = chart_reply._step_lead(
        kind="Line chart",
        component_id=component_id,
        tail="It shows disbursements for Ethiopia, 2015 to 2024, " + "x" * 120 + ".",
    )
    assert len(first) <= LEAD_CHARS
    outcome = OpResult(
        op="chart",
        content=[TextContent(type="text", text=f"{first}\nmore")],
        component={"component_id": component_id},
    )

    assert run_module._lead(outcome) == first
    assert f"component_id=`{component_id}`). {chart_reply.STEP_NOT_SHOWN}" in first
    assert first.endswith(" ...")
