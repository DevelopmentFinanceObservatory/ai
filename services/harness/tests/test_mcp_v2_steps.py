"""`run_steps` on `/mcp/v2/` (`harness.mcp_v2.steps`): whole-plan validation, the facts
preflight, dependency-ordered execution under the call's deadline, admission, and the
answer's shape."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from typing import Any

import pytest
from analysis_mcp.fixtures import seed_fixture_store
from common.call_limit import CallDeadline, use_call_deadline
from common.materialisation import get_store as get_frame_store
from common.move_facts import MoveFacts
from common.refusal import REFUSAL_META_KEY, RetryMode
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.tools.base import ToolResult
from harness.combined_mcp import build_combined_mcp
from harness.mcp_v2.catalogue import Catalogue, read_catalogue
from harness.mcp_v2.ops import OpExecutor, OpHandler, OpResult, refused_op
from harness.mcp_v2.server import build_mcp_v2
from harness.mcp_v2.steps import STEPS_META_KEY, plan_cost, run_steps
from harness.public_parent import AdmissionCost, PublicLimits, public_tool
from harness.server import create_app
from harness.settings import Settings
from mcp.types import TextContent

from .test_mcp_v2 import V2, _recorded_platform  # noqa: F401  # the autouse fixture

TOKEN = "test-token"
SPEC = "spec_" + "1" * 32
PAIR = {"spec_id": SPEC, "content_version": "cv_" + "1" * 32}
OPS_PAIR = {"spec_id": "ops_" + "2" * 32, "content_version": "ocv_" + "2" * 32}


@pytest.fixture
async def catalogue() -> Catalogue:
    return await read_catalogue(
        build_combined_mcp(settings=Settings(mcp_api_token=TOKEN)), shape=public_tool
    )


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
                    retry_mode=RetryMode.CORRECT_AND_RETRY,
                    message=f"{step} refused.",
                    fix={},
                )
            return OpResult(
                op="filter",
                content=[TextContent(type="text", text=f"{step} digest\nWarning: thin")],
                frame_ref=_frame_of(step),
                expansion=("filter",),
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

    result = await run_steps(
        plan, catalogue=catalogue, handlers=handlers, executor=executor, facts_of=None
    )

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
        ({"spec_id": "a"}, "a step id is passed as a plain string"),
        ({**PAIR, "content_version": "cv_x"}, "is not a {spec_id, content_version} frame"),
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
        facts_of=None,
    )

    [problem] = _envelope(result)["fix"]["problems"]
    assert problem["path"] == "steps[1].args.frame_ref"
    assert problem["problem"].startswith(opens)


async def test_an_op_this_server_does_not_run_is_refused(catalogue: Catalogue) -> None:
    plan = {"steps": [{"id": "t", "op": "top_n", "frame_ref": PAIR, "args": {"by": "donor"}}]}

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"rank": _Held("").handler()},
        executor=_NoExecutor(),
        facts_of=None,
    )

    [problem] = _envelope(result)["fix"]["problems"]
    assert (problem["path"], problem["problem"]) == (
        "steps[0].op",
        "'top_n' is not an op this server runs",
    )


# ----------------------------------------------------------------------------
# The facts preflight


def _facts(*calls: dict[str, Any]) -> MoveFacts:
    return MoveFacts.model_validate({"version": 2, "calls": list(calls)})


_RANK_BY_DONOR = {"rank_by": ["donor"], "window_start": "2023", "window_end": "2023"}


async def test_a_step_the_frames_stated_facts_refuse_is_refused_with_its_path(
    catalogue: Catalogue,
) -> None:
    """The stated `rank` refuses on the fetched frame, so the step taking it is refused;
    the same call on the step's own output is left to the op."""
    asked: list[Mapping[str, str]] = []

    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | None:
        asked.append(frame)
        return _facts(
            {"verb": "rank", "arguments": _RANK_BY_DONOR, "code": "rank_window_partial"},
            {
                "verb": "growth",
                "arguments": {"window_start": "2020", "window_end": "2023"},
                "code": None,
            },
        )

    plan = {
        "steps": [
            {
                "id": "g",
                "op": "growth",
                "frame_ref": PAIR,
                "args": {"window_start": "2020", "window_end": "2023"},
            },
            {
                "id": "r",
                "op": "rank",
                "frame_ref": PAIR,
                "args": {"window_end": "2023", **_RANK_BY_DONOR, "limit": 5},
            },
            {"id": "o", "op": "rank", "frame_ref": "g", "args": _RANK_BY_DONOR},
        ]
    }

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={op: _Held("").handler() for op in ("rank", "growth")},
        executor=_NoExecutor(),
        facts_of=facts_of,
    )

    assert result.is_error is True
    [problem] = _envelope(result)["fix"]["problems"]
    assert {k: problem[k] for k in ("path", "op", "code")} == {
        "path": "steps[1]",
        "op": "rank",
        "code": "rank_window_partial",
    }
    assert asked == [PAIR, PAIR]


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
            facts_of=None,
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
    assert "Warning: thin" in text.splitlines()[1]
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
        facts_of=None,
    )

    assert held.started == ["a", "c"]
    assert result.is_error is False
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
    assert REFUSAL_META_KEY not in (result.meta or {})
    envelope = _envelope(result)
    assert envelope["code"] == "frame_not_held"
    assert [(s["id"], s["state"]) for s in envelope["steps"]] == [
        ("a", "refused"),
        ("b", "skipped"),
    ]
    assert envelope["steps"][1]["reason"] == "reads a (refused)"
    assert "- a filter refused (frame_not_held) at steps[0]: a refused." in _text(result)


async def test_steps_the_deadline_cuts_are_not_run_and_finished_ones_return(
    catalogue: Catalogue,
) -> None:
    """`b` starts as the clock passes the deadline, and `a` ends after it. `b`, still
    running then, and `c`, never started, end `not_run`, and `a`'s digest returns."""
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

    with use_call_deadline(deadline):
        result = await run_steps(
            plan,
            catalogue=_NoteSchema.of(catalogue),
            handlers={"filter": held.handler()},
            executor=_NoExecutor(),
            facts_of=None,
        )

    assert held.started == ["a", "b"]
    states = {s["id"]: s["state"] for s in (result.meta or {})[STEPS_META_KEY]}
    assert states == {"a": "ok", "b": "not_run", "c": "not_run"}
    envelope = _envelope(result)
    assert envelope["code"] == "steps_not_run"
    assert {s["id"]: s["reason"] for s in envelope["steps"]} == {
        "b": "the call's deadline passed before it finished",
        "c": "the call's deadline passed before it started",
    }
    assert "[a] filter:\na digest" in _text(result)
    assert result.is_error is False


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
    parent = build_mcp_v2(limits=limits)

    async with Client(parent) as client:
        answers = [
            await client.call_tool("run_steps", _plan_of(count), raise_on_error=False)
            for count in (3, 2, 1)
        ]

    codes = [json.loads(a.content[0].text.splitlines()[-1])["code"] for a in answers]
    assert codes == ["rate_limited", "steps_invalid", "rate_limited"]
    assert all(answer.is_error for answer in answers)


async def test_a_plan_runs_through_v2_on_the_recorded_runner(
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
        async with Client(mounted_mcp_transport(app, V2, token=TOKEN)) as client:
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
