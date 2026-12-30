"""The `Next:` line on `/mcp` (`harness.public_mcp.server.next_line`): moves offered as
`run_steps` operations, complete calls as ready steps, one line per returned frame, and
the plan's `goal`."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

import pytest
from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import MOVES_META_KEY
from common.moves.rules import (
    NEXT_LINE_LOG,
    NEXT_LINE_PREFIX,
    FrameFacts,
    FrameMoves,
    frame_moves,
    moves_meta,
    tier_one_line,
)
from common.service.logging import JSON_FIELDS
from fastmcp import Client
from harness.public_mcp.catalogue import OPS, Catalogue, read_catalogue
from harness.public_mcp.combined import CHILDREN, build_combined_mcp
from harness.public_mcp.ops.executor import OpExecutor, OpResult
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.tools.steps.next_projection import catalogue_offer, offered_moves, step_line
from harness.public_mcp.tools.steps.run import run_steps
from harness.public_mcp.tools.steps.validate import validate_plan
from harness.settings import Settings
from mcp.types import TextContent

from ...support.public_mcp.public_mcp_server import serve_recorded_release  # noqa: F401  # the autouse fixture

TOKEN = "test-token"
PAIR = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}
PROVIDER = "financingProvider"
RECIPIENT = "financingRecipient"


@pytest.fixture
async def catalogue() -> Catalogue:
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    async with Client(combined):
        return await read_catalogue(CHILDREN, shape=public_tool)


def _carried(moves: list[tuple[str, dict[str, Any] | None]]) -> FrameMoves:
    return FrameMoves.model_validate(
        {
            "frame_ref": PAIR,
            "moves": [{"op": op, "arguments": arguments} for op, arguments in moves],
        }
    )


_GROWTH = {"window_start": "2015", "window_end": "2023", "change": "relative"}
_RANK = {"rank_by": [PROVIDER], "aggregation": "sum", "window_start": "2023", "window_end": "2023"}


@pytest.mark.parametrize(
    ("moves", "line"),
    [
        pytest.param(
            [
                ("write_component", None),
                ("filter", None),
                ("share_of", None),
                ("rank", None),
                ("growth", None),
                ("compare", None),
                ("aggregate", None),
            ],
            ["aggregate, compare, growth, rank, share_of, filter, chart"],
            id="named-in-one-order",
        ),
        pytest.param(
            [
                ("growth", {"frame_ref": PAIR, **_GROWTH, "entity_by": [PROVIDER, RECIPIENT]}),
                ("rank", None),
                ("write_component", None),
            ],
            [
                'growth(window_start="2015", window_end="2023", change="relative",'
                ' entity_by=["financingProvider","financingRecipient"])',
                "also: rank, chart",
            ],
            id="a-complete-call-is-a-ready-step",
        ),
        pytest.param(
            [
                (
                    "growth",
                    {"frame_ref": PAIR, **_GROWTH, "entity_by": [PROVIDER], "change": "ratio"},
                )
            ],
            ["growth"],
            id="call-failing-the-plan-named",
        ),
        pytest.param(
            [("join", None), ("filter", None)], ["filter"], id="a-verb-no-line-offers-left-out"
        ),
    ],
)
async def test_moves_are_offered_as_run_steps_operations(
    moves: list[tuple[str, dict[str, Any] | None]], line: list[str], catalogue: Catalogue
) -> None:
    offered = offered_moves(_carried(moves), catalogue=catalogue)

    assert _parts(tier_one_line(offered)) == line


def _parts(line: str | None) -> list[str]:
    """The line's parts: each ready step in call notation, then the named moves."""
    assert line is not None and line.startswith(NEXT_LINE_PREFIX)
    return line.removeprefix(NEXT_LINE_PREFIX).split(" · ")


def _plan_of(step: Mapping[str, Any]) -> dict[str, Any]:
    return {"steps": [{"id": "s1", **step}]}


@pytest.mark.parametrize(
    ("verb", "arguments"),
    [
        ("rank", {**_RANK, "limit": 10}),
        ("growth", {**_GROWTH, "entity_by": [PROVIDER, RECIPIENT]}),
        ("growth", {**_GROWTH, "entity_by": []}),
        ("growth", {**_GROWTH, "entity_by": [PROVIDER], "change": "absolute"}),
    ],
    ids=["rank", "growth", "growth-of-one-series", "absolute-growth"],
)
async def test_every_ready_step_passes_validate_plan(
    verb: str, arguments: dict[str, Any], catalogue: Catalogue
) -> None:
    """A complete call is offered as a step a plan runs as written once the frame is added,
    and the line prints it without the frame."""
    call = {"frame_ref": PAIR, **arguments}
    [move] = offered_moves(_carried([(verb, call)]), catalogue=catalogue)

    assert move.arguments == call
    assert _parts(tier_one_line([move])) == [move.render()]
    assert "frame_ref" not in move.render()
    step = {"op": move.label, "args": dict(move.arguments)}
    _, problems = validate_plan(_plan_of(step), catalogue=catalogue, ops=OPS)
    assert problems == []


async def test_a_frames_moves_are_offered_by_name(catalogue: Catalogue) -> None:
    carried = frame_moves(moves_meta(FrameFacts(frame_ref=FrameRef(**PAIR), rows=240)))
    assert carried is not None

    moves = await catalogue_offer(_source(catalogue))(carried)

    assert [(move.label, move.arguments) for move in moves] == [("filter", None), ("chart", None)]


def _source(catalogue: Catalogue) -> Any:
    async def source() -> Catalogue:
        return catalogue

    return source


async def test_the_plan_check_refuses_a_step_a_corrupt_call_would_render(
    catalogue: Catalogue,
) -> None:
    """The property above can fail: a step naming an argument its op lacks does not
    pass."""
    step = {"op": "top_n", "args": {"frame_ref": PAIR, "by": PROVIDER, "limit": 10}}

    _, problems = validate_plan(_plan_of(step), catalogue=catalogue, ops=OPS)

    assert [(problem["step"], problem["field"]) for problem in problems] == [("s1", "args.limit")]


# ----------------------------------------------------------------------------
# run_steps


def _frame_of(step: str) -> dict[str, str]:
    digit = format(ord(step[0]) % 16, "x")
    return {"spec_id": "ops_" + digit * 32, "content_version": "ocv_" + digit * 32}


class _Framed:
    """An executor whose `filter` answers each call with a frame carrying moves, named
    by the call's `note`."""

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        raise AssertionError(tool)


def _filter_handler() -> Any:
    async def handle(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        frame = _frame_of(arguments["note"])
        return OpResult(
            op="filter",
            content=[TextContent(type="text", text=f"{arguments['note']} digest")],
            frame_ref=frame,
            meta=moves_meta(FrameFacts(frame_ref=FrameRef.model_validate(frame), rows=4)),
            expansion=("filter",),
        )

    return handle


class _NoteSchema(Catalogue):
    @classmethod
    def of(cls, catalogue: Catalogue) -> _NoteSchema:
        schema = json.loads(json.dumps(catalogue.op_schema("filter")))
        schema["properties"]["note"] = {"type": "string"}
        return cls(schemas={**catalogue.schemas, "filter": schema}, tools=catalogue.tools)


async def test_each_returned_frame_ends_with_its_own_line_ordered_for_the_goal(
    catalogue: Catalogue, caplog: pytest.LogCaptureFixture
) -> None:
    """Two returned steps each get the line of their own frame, the step not returned
    gets none, and the goal reaches each line's log as its length alone."""
    noted = _NoteSchema.of(catalogue)

    async def source() -> Catalogue:
        return noted

    plan = {
        "steps": [
            {"id": "a", "op": "filter", "args": {"frame_ref": PAIR, "note": "a"}},
            {"id": "b", "op": "filter", "args": {"frame_ref": "a", "note": "b"}},
            {"id": "c", "op": "filter", "args": {"frame_ref": PAIR, "note": "c"}},
        ],
        "return": ["b", "c"],
        "goal": "Which donors gave most to Kenya?",
    }
    with caplog.at_level(logging.INFO):
        result = await run_steps(
            plan,
            catalogue=noted,
            handlers={"filter": _filter_handler()},
            executor=_Framed(),
            line=step_line(source),
        )

    assert result.is_error is False
    [block] = result.content
    assert isinstance(block, TextContent)
    blocks = block.text.split("\n\n")
    # Each returned block opens with its step id and ends with its own line.
    assert [(b.split("\n")[0], b.split("\n")[-1]) for b in blocks[1:]] == [
        ("[b]", "Next: filter, chart"),
        ("[c]", "Next: filter, chart"),
    ]
    logged = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = [getattr(r, JSON_FIELDS) for r in logged]
    assert [(f["tool"], f["goal_chars"]) for f in fields] == [("run_steps", len(plan["goal"]))] * 2
    assert not any("surface" in f for f in fields)
    assert all("Kenya" not in json.dumps(f) for f in fields)
    assert MOVES_META_KEY not in (result.meta or {})


# ----------------------------------------------------------------------------
# goal


@pytest.mark.parametrize(
    ("plan", "paths"),
    [
        pytest.param({"goal": "top donors"}, [], id="once-on-run-steps"),
        pytest.param({"goal": None}, [], id="null"),
        pytest.param({"goal": 3}, [], id="not-a-string-ignored"),
    ],
)
async def test_goal_is_taken_once_on_run_steps(
    plan: dict[str, Any], paths: list[str], catalogue: Catalogue
) -> None:
    steps = [{"id": "s1", "op": "filter", "args": {"frame_ref": PAIR}}]
    _, problems = validate_plan({"steps": steps, **plan}, catalogue=catalogue, ops=OPS)

    assert [problem["field"] for problem in problems] == paths


_STEP = {"id": "s1", "op": "filter", "args": {"frame_ref": PAIR}}


@pytest.mark.parametrize(
    "plan",
    [
        pytest.param(
            {"steps": [{**_STEP, "args": {"frame_ref": PAIR, "goal": "x"}}]},
            id="in-a-steps-args",
        ),
        pytest.param({"steps": [{**_STEP, "goal": "x"}]}, id="beside-a-steps-op"),
        pytest.param({"steps": [_STEP], "goal": 3}, id="not-a-string-on-run-steps"),
    ],
)
async def test_a_goal_no_line_can_read_is_ignored_and_the_plan_runs(
    plan: dict[str, Any], catalogue: Catalogue
) -> None:
    sent: list[Mapping[str, Any]] = []

    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        sent.append(arguments)
        return OpResult(
            op="filter",
            content=[TextContent(type="text", text="filter digest")],
            frame_ref=PAIR,
            expansion=("filter",),
        )

    result = await run_steps(
        plan, catalogue=catalogue, handlers={"filter": handler}, executor=_Framed()
    )

    assert result.is_error is False, result.content
    assert sent == [{"frame_ref": PAIR}]


async def test_run_steps_lists_goal_once_and_no_op_takes_it(catalogue: Catalogue) -> None:
    listed = catalogue.run_steps_schema()["properties"]

    assert listed["goal"]["type"] == "string"
    assert not any("goal" in catalogue.op_schema(op)["properties"] for op in OPS)
