"""`run_steps` on `/mcp` (`harness.public_mcp.steps`): whole-plan validation,
dependency-ordered execution under the call's deadline, admission, and the answer's
shape."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Mapping
from typing import Any

import pytest
from analysis_mcp.digest import result_warnings_block
from analysis_mcp.fixtures import seed_fixture_store
from common.call_limit import CallDeadline, use_call_deadline
from common.materialisation import get_store as get_frame_store
from common.refusal import REFUSAL_META_KEY, RetryMode
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.tools.base import ToolResult
from harness.combined_mcp import CHILDREN, build_combined_mcp
from harness.public_mcp.catalogue import Catalogue, read_catalogue
from harness.public_mcp.ops import OpExecutor, OpHandler, OpResult, op_result, refused_op
from harness.public_mcp.steps import STEPS_META_KEY, plan_cost, run_steps, validate_plan
from harness.public_parent import AdmissionCost, PublicLimits, public_tool
from harness.server import create_app
from harness.settings import Settings
from mcp.types import TextContent

from .test_public_mcp import COMBINED, _recorded_platform  # noqa: F401  # the autouse fixture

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
        self.refuse_mode = RetryMode.CORRECT_AND_RETRY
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
                    retry_mode=self.refuse_mode,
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
                        "warnings": [{"code": "reporters_summed"}],
                    },
                ),
            )

        return handle


async def _until(condition: Callable[[], bool]) -> None:
    """Yield to the loop until `condition` holds."""
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0)


def _step(step: str, frame: Any) -> dict[str, Any]:
    """A `filter` step whose handler `_Held` keys by `note`."""
    return {"id": step, "op": "filter", "args": {"frame_ref": frame, "note": step}}


def _text(result: ToolResult) -> str:
    [block] = result.content
    assert isinstance(block, TextContent)
    return block.text


def _envelope(result: ToolResult) -> dict[str, Any]:
    return json.loads(_text(result).splitlines()[-1])


class _NoteSchema(Catalogue):
    """The catalogue, with `filter` taking a `note` the held handlers key steps by."""

    @classmethod
    def of(cls, catalogue: Catalogue) -> _NoteSchema:
        schema = json.loads(json.dumps(catalogue.op_schema("filter")))
        schema["properties"]["note"] = {"type": "string"}
        return cls(schemas={**catalogue.schemas, "filter": schema}, tools=catalogue.tools)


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
    paths = {(p["path"], p["problem"].split(" ")[0]) for p in problems}
    assert ("steps[0].op", "get_data") in paths
    assert ("steps[1].args.rank_by", "'rank_by'") in paths
    assert ("steps[1].args", "Additional") in paths
    assert ("steps[2].args.frame_ref", SPEC) in paths  # a bare spec_id would fetch
    assert ("steps[3].args.frame_ref", "names") in paths
    assert ("steps[5].id", "duplicate") in paths
    assert list(envelope["fix"]["schemas"]) == ["rank", "top_n"]
    rank_problem = next(p for p in problems if p["path"] == "steps[1].args.rank_by")
    assert rank_problem["signature"].startswith("rank(frame_ref: frame, rank_by: [str]")
    assert executor.calls == []


@pytest.mark.parametrize(
    ("frame", "opens"),
    [
        ({"spec_id": SPEC}, "a frame without its content_version"),
        ("ops_" + "2" * 32, "ops_" + "2" * 32 + " alone names no frame"),
        ({"spec_id": "ops_" + "2" * 32}, "ops_" + "2" * 32 + " alone names no frame"),
        ({"spec_id": "a"}, "a step id is passed as a plain string"),
        ({**PAIR, "content_version": "cv_x"}, "is not a {spec_id, content_version} frame"),
        ({**PAIR, "spec_id": ["a"]}, "is not a {spec_id, content_version} frame"),
    ],
)
async def test_a_frame_no_result_returned_whole_is_refused_in_a_plan(
    catalogue: Catalogue, frame: Any, opens: str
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
    assert problem["path"] == "steps[1].args.frame_ref"
    assert problem["problem"].startswith(opens)


async def test_a_plan_over_the_step_cap_is_refused_before_any_step_is_checked(
    catalogue: Catalogue,
) -> None:
    steps = [{"id": ["x"], "op": "nope", "args": "y"} for _ in range(40)]

    plan, problems = validate_plan({"steps": steps}, catalogue=catalogue, ops={"filter"})

    assert problems == [{"path": "steps", "problem": "40 steps; at most 12"}]
    assert plan.steps == []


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
    assert "steps[0].id" in [p["path"] for p in envelope["fix"]["problems"]]


async def test_a_chart_step_takes_a_null_show_as_the_chart_tool_does(catalogue: Catalogue) -> None:
    plan = {"steps": [{"id": "c", "op": "chart", "args": {"frame_ref": PAIR, "show": None}}]}

    _, problems = validate_plan(plan, catalogue=catalogue, ops={"chart"})

    assert problems == []


async def test_an_op_this_server_does_not_run_is_refused(catalogue: Catalogue) -> None:
    plan = {"steps": [{"id": "t", "op": "top_n", "frame_ref": PAIR, "args": {"by": "donor"}}]}

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"rank": _Held("").handler()},
        executor=_NoExecutor(),
    )

    [problem] = _envelope(result)["fix"]["problems"]
    assert (problem["path"], problem["problem"]) == (
        "steps[0].op",
        "'top_n' is not an op this server runs",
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
    await _until(lambda: held.started == ["a", "b"])
    held.release["a"].set()
    # `c` was waiting for a slot before `a` ended, so it takes the slot `a` frees.
    await _until(lambda: held.started == ["a", "b", "c"])
    held.release["b"].set()
    await _until(lambda: held.started == ["a", "b", "c", "d"])
    held.release["c"].set()
    held.release["d"].set()
    result = await running

    assert held.most_running == 2
    assert held.sent["d"]["frame_ref"] == _frame_of("a")
    assert held.sent["c"]["frame_ref"] == OPS_PAIR
    text = _text(result)
    assert text.startswith("run_steps: 4 ok.\n- a filter ok: a digest · spec_id=ops_")
    assert "warnings: reporters_summed" in text.splitlines()[1]
    assert "[d] filter:\nd digest" in text and "[a] filter:" not in text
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
        },
        {"id": "b", "op": "filter", "state": "skipped", "code": None, "expansion": []},
        {"id": "c", "op": "filter", "state": "ok", "code": None, "expansion": ["filter"]},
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
    assert "- a filter refused (frame_not_held) at steps[0]: a refused." in _text(result)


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
    assert "[a] filter:\na digest" in _text(result)
    assert result.is_error is True


_COMPONENT = "cmp_01ABCDEFGHJKMNPQRSTVWXYZ00"
_REVISE = {"component_id": _COMPONENT, "write_token": "cmw_abcdefghijklmnopqrstuv", "title": "t"}


class _Scripted:
    """Op handlers whose `filter` step does what `filters[<note>]` names and whose
    `chart` step does what `chart` names, under a deadline at 42 on a clock they move:

    - `ok`: answers its frame; `ok_late`: moves the clock past the deadline, then
      answers; `ok_after_cut`: answers once a step has moved the clock;
    - `retry` and `never`: refuse, retryable or `do_not_retry`;
    - `cut`: moves the clock past the deadline and never answers;
    - `drawn`: a chart that answers with no frame."""

    def __init__(self, filters: Mapping[str, str], chart: str | None) -> None:
        self.filters = filters
        self.chart = chart
        self.now = [0.0]
        self.cut = asyncio.Event()
        self.deadline = CallDeadline.after(42.0, clock=lambda: self.now[0])

    async def _act(self, step: str, behaviour: str) -> OpResult:
        if behaviour == "ok_late":
            self.now[0] = 43.0
        if behaviour == "ok_after_cut":
            await self.cut.wait()
        if behaviour == "cut":
            self.now[0] = 43.0
            self.cut.set()
            await asyncio.Event().wait()
        if behaviour in ("retry", "never"):
            return refused_op(
                "filter",
                code="frame_not_held",
                retry_mode=(
                    RetryMode.CORRECT_AND_RETRY if behaviour == "retry" else RetryMode.DO_NOT_RETRY
                ),
                message=f"{step} refused.",
                fix={},
            )
        if behaviour == "drawn":
            return OpResult(op="chart", content=[TextContent(type="text", text="drawn")])
        return op_result(
            "filter",
            ToolResult(
                content=[TextContent(type="text", text=f"{step} digest")],
                structured_content=_frame_of(step),
            ),
        )

    def handlers(self) -> dict[str, OpHandler]:
        async def filter_step(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
            return await self._act(arguments["note"], self.filters[arguments["note"]])

        async def chart_step(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
            assert self.chart is not None
            return await self._act("c", self.chart)

        return {"filter": filter_step, "chart": chart_step}


def _chart(args: Mapping[str, Any]) -> dict[str, Any]:
    return {"id": "c", "op": "chart", "args": dict(args)}


# Each case: the plan, each filter step's behaviour, the chart's, and the resend's step
# ids and `return` (None when the envelope carries no resend or the resend no
# `return`), and the `unsure` ids.
_RESEND_CASES: dict[str, tuple[dict[str, Any], dict[str, str], str | None, Any, Any, Any]] = {
    "refused, skipped and ok": (
        {"steps": [_step("a", PAIR), _step("r", "a"), _step("s", "r")]},
        {"a": "ok", "r": "retry", "s": "ok"},
        None,
        ["r", "s"],
        ["s"],
        None,
    ),
    "a plan with a goal": (
        {"steps": [_step("a", PAIR), _step("r", "a")], "goal": "Which donors grew most?"},
        {"a": "ok", "r": "retry"},
        None,
        ["r"],
        ["r"],
        None,
    ),
    "not_run after ok": (
        {"steps": [_step("a", PAIR), _step("n", "a")]},
        {"a": "ok_late", "n": "ok"},
        None,
        ["n"],
        ["n"],
        None,
    ),
    "a retryable refusal before a do_not_retry one": (
        {"steps": [_step("a", PAIR), _step("b", PAIR)]},
        {"a": "retry", "b": "never"},
        None,
        ["a"],
        None,
        None,
    ),
    "return naming a finished step": (
        {"steps": [_step("a", PAIR), _step("r", "a")], "return": ["a", "r"]},
        {"a": "ok", "r": "retry"},
        None,
        ["r"],
        ["r"],
        None,
    ),
    "a chart create cut mid-write": (
        {"steps": [_step("f", PAIR), _chart({"frame_ref": PAIR})]},
        {"f": "ok_after_cut"},
        "cut",
        None,
        None,
        ["c"],
    ),
    "a chart revise cut mid-write": (
        {"steps": [_step("f", PAIR), _chart(_REVISE)]},
        {"f": "ok_after_cut"},
        "cut",
        ["c"],
        ["c"],
        None,
    ),
    "a reader of a step with no frame": (
        {"steps": [_chart({"frame_ref": PAIR}), _step("r", "c"), _step("x", PAIR)]},
        {"r": "ok", "x": "retry"},
        "drawn",
        ["x"],
        ["x"],
        None,
    ),
    "every refusal do_not_retry": (
        {"steps": [_step("a", PAIR), _step("b", PAIR)]},
        {"a": "never", "b": "never"},
        None,
        None,
        None,
        None,
    ),
}


@pytest.mark.parametrize("case", list(_RESEND_CASES))
async def test_a_failed_plan_carries_the_plan_to_send_again(
    case: str, catalogue: Catalogue
) -> None:
    """A failed plan's envelope carries `resend`, the plan of the steps that may be sent
    again, which passes validation: refused steps whose own refusal allows a retry,
    skipped and cut steps, each reading a finished step through the frame `completed`
    holds for it, `return` kept to the ids left, and the plan's `goal`. A step whose own refusal is
    `do_not_retry`, a reader of a finished step with no frame, and a chart create the
    deadline cut while it wrote, which may already exist (`unsure`), are left out; a
    cut revise patches, so it is sent again."""
    plan, filters, chart, ids, returns, unsure = _RESEND_CASES[case]
    scripted = _Scripted(filters, chart)
    schema = _NoteSchema.of(catalogue)

    with use_call_deadline(scripted.deadline):
        result = await run_steps(
            plan, catalogue=schema, handlers=scripted.handlers(), executor=_NoExecutor()
        )

    envelope = _envelope(result)
    assert result.is_error is True
    resend = envelope.get("resend")
    assert (None if resend is None else [s["id"] for s in resend["steps"]]) == ids
    assert (None if resend is None else resend.get("return")) == returns
    assert envelope.get("unsure") == unsure
    if resend is not None:
        assert resend.get("goal") == plan.get("goal")
    assert ("send resend as the plan" in envelope["message"]) is (resend is not None)
    assert ("second" in envelope["message"]) is (unsure is not None)
    if resend is not None:
        assert validate_plan(resend, catalogue=schema, ops={"filter", "chart"})[1] == []


async def test_a_deadline_cut_beside_a_refusal_is_named_and_logged_as_an_error(
    catalogue: Catalogue, caplog: pytest.LogCaptureFixture
) -> None:
    """Beside a refusal, the steps the deadline cut are named in the message, and the
    cut is logged as an error, since the plan answers the refusal's code."""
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
    assert re.search(r"\bn\b", envelope["message"])
    assert [r.levelno for r in caplog.records if "deadline cut" in r.getMessage()] == [
        logging.ERROR
    ]


async def test_a_step_the_plan_does_not_return_carries_its_caveats_on_its_line(
    catalogue: Catalogue,
) -> None:
    """An intermediate compare's facet caveat sits in its digest, which the answer does
    not carry, so its step line names it beside its warning codes."""
    caveat = "facet 'provenance' auto-selected 'dcid:OECD'"

    async def compare(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        step = arguments["note"]
        digest = f"compare: 1 row\n\n{result_warnings_block([caveat])}\n\nframe reference: x"
        return op_result(
            "filter",
            ToolResult(
                content=[TextContent(type="text", text=digest)],
                structured_content={**_frame_of(step), "warnings": [{"code": "reporters_summed"}]},
            ),
        )

    plan = {"steps": [_step("a", PAIR), _step("b", "a")], "return": ["b"]}
    result = await run_steps(
        plan,
        catalogue=_NoteSchema.of(catalogue),
        handlers={"filter": compare},
        executor=_NoExecutor(),
    )

    line_a, line_b = _text(result).splitlines()[1:3]
    assert line_a.endswith(f"warnings: reporters_summed · caveats: {caveat}")
    assert "caveats:" not in line_b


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
        await _until(lambda: held.started == ["a"])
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
    a retry mode, a message and a fix, beside the steps. A plan the deadline cut whole
    is told to send fewer steps, or, of one step, to narrow it or send it again later.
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
    if ending == "deadline":
        assert envelope["fix"] == ({"step": "a"} if steps == 1 else {"steps": "fewer"})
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

    codes = [json.loads(a.content[0].text.splitlines()[-1])["code"] for a in answers]
    assert codes == ["rate_limited", "steps_invalid", "rate_limited"]
    assert all(answer.is_error for answer in answers)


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
    assert (result.meta or {})[STEPS_META_KEY] == [
        {
            "id": "by_reporter",
            "op": "aggregate",
            "state": "ok",
            "code": None,
            "expansion": ["aggregate"],
        },
        {"id": "total", "op": "aggregate", "state": "ok", "code": None, "expansion": ["aggregate"]},
    ]
    text = result.content[0].text
    assert text.startswith("run_steps: 2 ok.\n- by_reporter aggregate ok: ")
    assert "\n\n[total] aggregate:\n" in text
    # The returned frame's digest ends with its line, offering `run_steps` operations.
    assert text.endswith("\n\nNext: filter, chart")
