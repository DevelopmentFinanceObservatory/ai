"""The `Next:` line on `/mcp/v2/` (`harness.mcp_v2.next_projection`): moves offered as
`/mcp/v2/` operations, complete calls as ready `run_steps` steps, one line per returned frame,
and the plan's `goal`."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Mapping
from typing import Any

import pytest
from analysis_mcp.output_shape import output_shape
from common.logging import JSON_FIELDS
from common.materialisation import FrameRef
from common.move_facts import MoveFacts, StatedCall
from common.move_verdicts import (
    TIME_PERIOD,
    WINDOW,
    columns_of,
    growth_call,
    rank_call,
    share_verdict,
    sum_verdict,
)
from common.next_moves import (
    MOVES_META_KEY,
    NEXT_LINE_LOG,
    NEXT_LINE_PREFIX,
    FrameFacts,
    FrameMoves,
    Move,
    frame_moves,
    moves_meta,
    start_next_line,
    tier_one_line,
    valid_moves,
)
from fastmcp import Client
from harness.combined_mcp import build_combined_mcp
from harness.mcp_v2.catalogue import MACROS, OPS, Catalogue, read_catalogue
from harness.mcp_v2.macros import macro_handlers
from harness.mcp_v2.next_projection import step_line, v2_moves
from harness.mcp_v2.ops import OpExecutor, OpResult
from harness.mcp_v2.stated import PickedCall, pick_stated
from harness.mcp_v2.steps import run_steps, validate_plan
from harness.public_parent import public_tool
from harness.settings import Settings
from mcp.types import TextContent

from .test_combined_mcp import _NEXT_FRAMES, _recorded_summaries
from .test_mcp_v2 import _recorded_platform  # noqa: F401  # the autouse fixture
from .test_mcp_v2_macros import _of, _Recorded

TOKEN = "test-token"
PAIR = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "1" * 32}
PROVIDER = "financingProvider"
RECIPIENT = "financingRecipient"


@pytest.fixture
async def catalogue() -> Catalogue:
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    async with Client(combined):
        return await read_catalogue(combined, shape=public_tool)


def _facts(
    roles: Mapping[str, int],
    calls: list[dict[str, Any]],
    overrides: Mapping[str, Any] | None = None,
) -> MoveFacts:
    return MoveFacts.model_validate(
        {
            "version": 2,
            "periods": {"count": 9, "first": "2015", "last": "2023", "complete_through": "2023"},
            "units": 1,
            "stat_vars": 1,
            "facets_uniform": True,
            "composed_unit": False,
            "ordinal": False,
            "dimensionless": False,
            "additive_across_entities": True,
            "sum_all": None,
            "roles": [{"column": c, "count": n, "sum_over": None} for c, n in roles.items()],
            "calls": calls,
            **(overrides or {}),
        }
    )


def _stated(moves: list[tuple[str, dict[str, Any] | None]]) -> list[dict[str, Any]]:
    """The stated calls `valid_moves` read each complete `rank` and `growth` move from:
    its arguments but the frame and the rank's `limit`, running."""
    return [
        {
            "verb": op,
            "arguments": {k: v for k, v in arguments.items() if k not in ("frame_ref", "limit")},
            "code": None,
        }
        for op, arguments in moves
        if op in ("rank", "growth") and arguments is not None
    ]


def _carried(moves: list[tuple[str, dict[str, Any] | None]], facts: MoveFacts) -> FrameMoves:
    return FrameMoves.model_validate(
        {
            "frame_ref": PAIR,
            "moves": [{"op": op, "arguments": arguments} for op, arguments in moves],
            "facts": facts.model_dump(mode="json"),
        }
    )


_GROWTH = {"window_start": "2015", "window_end": "2023", "change": "relative"}
_RANK = {"rank_by": [PROVIDER], "aggregation": "sum", "window_start": "2023", "window_end": "2023"}


@pytest.mark.parametrize(
    ("roles", "moves", "line"),
    [
        pytest.param(
            {PROVIDER: 30, RECIPIENT: 1},
            [
                ("rank", {"frame_ref": PAIR, **_RANK, "limit": 10}),
                ("growth", {"frame_ref": PAIR, **_GROWTH, "entity_by": [PROVIDER]}),
                ("aggregate", None),
                ("compare", None),
                ("share_of", None),
                ("filter", None),
                ("write_component", None),
            ],
            [
                {
                    "op": "top_n",
                    "args": {
                        "frame_ref": PAIR,
                        "by": PROVIDER,
                        "n": 10,
                        "window_start": "2023",
                        "window_end": "2023",
                    },
                },
                {
                    "op": "change_over",
                    "args": {
                        "frame_ref": PAIR,
                        "window_start": "2015",
                        "window_end": "2023",
                        "by": PROVIDER,
                        "change": "relative",
                    },
                },
                "also: total_by, compare, share_of, filter, chart",
            ],
            id="one-plural-role",
        ),
        pytest.param(
            {PROVIDER: 30, RECIPIENT: 12},
            [
                ("growth", {"frame_ref": PAIR, **_GROWTH, "entity_by": [PROVIDER, RECIPIENT]}),
                ("rank", None),
                ("write_component", None),
            ],
            [
                {
                    "op": "growth",
                    "args": {"frame_ref": PAIR, **_GROWTH, "entity_by": [PROVIDER, RECIPIENT]},
                },
                "also: rank, chart",
            ],
            id="two-plural-roles",
        ),
        pytest.param(
            {PROVIDER: 30, RECIPIENT: 12},
            [("rank", {"frame_ref": PAIR, **_RANK, "rank_by": [PROVIDER, RECIPIENT]})],
            ["rank"],
            id="rank-over-two-columns-named",
        ),
        pytest.param(
            {PROVIDER: 30, RECIPIENT: 1},
            [("growth", {"frame_ref": PAIR, "entity_by": [PROVIDER], "change": "relative"})],
            [
                {
                    "op": "change_over",
                    "args": {"frame_ref": PAIR, "by": PROVIDER, "change": "relative"},
                }
            ],
            id="windowless-growth",
        ),
        pytest.param(
            {PROVIDER: 30},
            [("rank", {"frame_ref": PAIR, **_RANK, "window_start": {"anchor": "soon"}})],
            ["top_n"],
            id="call-failing-the-plan-named",
        ),
    ],
)
async def test_moves_are_offered_as_v2_operations(
    roles: Mapping[str, int],
    moves: list[tuple[str, dict[str, Any] | None]],
    line: list[Any],
    catalogue: Catalogue,
) -> None:
    offered = v2_moves(_carried(moves, _facts(roles, _stated(moves))), catalogue=catalogue)

    assert _parts(tier_one_line(offered)) == line


@pytest.mark.parametrize(
    ("move", "stated", "overrides", "offered"),
    [
        pytest.param(
            ("rank", {"frame_ref": PAIR, **_RANK, "limit": 10}),
            {"verb": "rank", "arguments": {**_RANK, "aggregation": "mean"}, "code": None},
            {},
            ("top_n", None),
            id="rank-of-another-aggregation",
        ),
        pytest.param(
            ("rank", {"frame_ref": PAIR, **_RANK, "limit": 10}),
            {"verb": "rank", "arguments": _RANK, "code": "place_levels_mixed"},
            {},
            ("rank", None),
            id="rank-that-refuses",
        ),
        pytest.param(
            ("growth", {"frame_ref": PAIR, **_GROWTH, "entity_by": [PROVIDER]}),
            {
                "verb": "growth",
                "arguments": {**_GROWTH, "entity_by": [PROVIDER], "change": "absolute"},
                "code": None,
            },
            {},
            ("growth", {"frame_ref": PAIR, **_GROWTH, "entity_by": [PROVIDER]}),
            id="growth-of-another-change",
        ),
        pytest.param(("aggregate", None), None, {}, ("total_by", None), id="stated-sum-runs"),
        pytest.param(
            ("aggregate", None), None, {"checked": False}, ("aggregate", None), id="unchecked"
        ),
        pytest.param(
            ("aggregate", None),
            None,
            {
                "sum_all": "coverage_insufficient",
                "roles": [
                    {"column": PROVIDER, "count": 30, "sum_over": "coverage_insufficient"},
                    {"column": RECIPIENT, "count": 1, "sum_over": "coverage_insufficient"},
                ],
            },
            ("aggregate", None),
            id="only-a-sum-across-periods",
        ),
    ],
)
async def test_a_macro_is_offered_only_where_it_picks_the_call_it_would_send(
    move: tuple[str, dict[str, Any] | None],
    stated: dict[str, Any] | None,
    overrides: dict[str, Any],
    offered: tuple[str, dict[str, Any] | None],
    catalogue: Catalogue,
) -> None:
    """A complete call is a macro step only when its macro picks that call from the same
    facts, and a named move is its macro only when the macro picks a call that runs;
    otherwise the move is offered under its own verb, so no offered macro runs another
    call than the move states or refuses where its verb would run."""
    facts = _facts({PROVIDER: 30, RECIPIENT: 1}, [] if stated is None else [stated], overrides)

    offered_moves = v2_moves(_carried([move], facts), catalogue=catalogue)

    assert [(m.label, m.arguments) for m in offered_moves] == [offered]


def _parts(line: str | None) -> list[Any]:
    """The line's parts, each ready step parsed as JSON."""
    assert line is not None and line.startswith(NEXT_LINE_PREFIX)
    parts = line.removeprefix(NEXT_LINE_PREFIX).split(" · ")
    return [json.loads(part) if part.startswith("{") else part for part in parts]


def _plan_of(step: Mapping[str, Any]) -> dict[str, Any]:
    return {"steps": [{"id": "s1", **step}]}


def _recorded_facts() -> list[FrameFacts]:
    """The facts of every result analysis-mcp's recorded runner replies hold, and the
    frames `/mcp`'s line tests read."""
    return [output_shape(summary) for summary in _recorded_summaries()] + list(
        _NEXT_FRAMES.values()
    )


async def test_every_ready_step_over_recorded_move_facts_passes_validate_plan(
    catalogue: Catalogue,
) -> None:
    """Every complete call the recorded facts state renders as a step a plan runs as
    written, and none is named for failing the check."""
    steps: list[dict[str, Any]] = []
    stated = 0
    for facts in _recorded_facts():
        carried = frame_moves(json.loads(json.dumps(moves_meta(facts))))
        assert carried is not None
        stated += sum(move.arguments is not None for move in carried.moves)
        pending = await start_next_line(
            v2_moves(carried, catalogue=catalogue), goal=None, body="", tool="t", surface="v2"
        )
        steps += [part for part in _parts(await pending.line()) if isinstance(part, dict)]

    for step in steps:
        _, problems = validate_plan(_plan_of(step), catalogue=catalogue, ops=OPS)
        assert problems == [], step
    assert len(steps) == stated > 10
    assert {step["op"] for step in steps} >= {"top_n", "change_over"}


async def test_every_offered_macro_step_sends_a_stated_call_that_runs(
    catalogue: Catalogue,
) -> None:
    """Over every recorded frame, the call each offered macro step's macro sends, its
    frame and `limit` aside, is a call the engine stated over that frame and says runs."""
    sent: list[str] = []
    for facts in _recorded_facts():
        carried = frame_moves(json.loads(json.dumps(moves_meta(facts))))
        assert carried is not None
        runs = [
            (call.verb, call.arguments)
            for call in (carried.facts.stated_calls if carried.facts else ())
            if call.code is None
        ]
        for move in v2_moves(carried, catalogue=catalogue):
            if move.label not in MACROS or move.arguments is None:
                continue
            executor = _Recorded()
            handler = macro_handlers(facts_of=_of(carried.facts))[move.label]
            result = await handler(json.loads(json.dumps(dict(move.arguments))), executor)

            assert result.ok, result.refusal
            [(verb, arguments)] = executor.calls
            call = {k: v for k, v in arguments.items() if k not in ("frame_ref", "limit")}
            assert (verb, call) in runs, (move.label, call)
            sent.append(move.label)

    assert len(sent) > 10
    assert set(sent) == {"top_n", "change_over"}


def test_valid_moves_and_pick_stated_agree_on_every_recorded_frame() -> None:
    """Over every recorded frame, for each verb and grouping, `valid_moves` offers the
    move exactly when `common.move_verdicts` admits a call of it, and `pick_stated`
    picks a call exactly when the verdict says it runs, with the same arguments."""
    seen: Counter[str] = Counter()
    for frame in _recorded_facts():
        facts = frame.move_facts
        if facts is None:
            continue
        moves = valid_moves(frame)
        offered = {move.verb for move in moves}
        plural = [role.column for role in facts.roles or () if role.count > 1]
        multi_period = facts.periods.count is not None and facts.periods.count > 1

        # `aggregate`, summed per period over no side or one role, or across periods.
        admitted = multi_period and sum_verdict(facts, group_by=[]).admitted
        for sides in [[], *([role.column] for role in facts.roles or ())]:
            verdict = sum_verdict(facts, group_by=[*sides, TIME_PERIOD])
            picked = pick_stated(facts, verb="aggregate", sides=sides)
            assert isinstance(picked, PickedCall) == verdict.runs, (sides, picked)
            pools = any(column not in sides for column in plural)
            admitted = admitted or (verdict.admitted and pools)
            seen[f"aggregate {'runs' if verdict.runs else 'refuses'}"] += 1
        assert ("aggregate" in offered) == admitted
        seen[f"aggregate {'offered' if admitted else 'left out'}"] += 1

        # `share_of`, pooled.
        share = share_verdict(facts)
        assert ("share_of" in offered) == share.admitted
        picked = pick_stated(facts, verb="share_of")
        assert isinstance(picked, PickedCall) == share.runs
        seen[f"share_of {'runs' if share.runs else 'refuses'}"] += 1

        # `rank` by its stated side and window, `growth` by its stated entity and window.
        ranks: list[dict[str, Any]] = []
        growths: list[dict[str, Any]] = []
        for call in facts.stated_calls:
            columns = columns_of(call)
            assert columns is not None
            window = {key: call.arguments[key] for key in WINDOW if key in call.arguments}
            if call.verb == "rank":
                verdict = rank_call(facts, rank_by=columns, **window)
                if _ranks_a_plural_role(columns, plural, facts) and verdict.runs:
                    ranks.append(verdict.arguments or {})
                sides = columns if len(columns) == 1 else None
            else:
                verdict = growth_call(
                    facts, entity_by=columns, change=_text(call, "change"), **window
                )
                if verdict.runs:
                    growths.append(verdict.arguments or {})
                sides = columns if len(columns) <= 1 else None
            seen[f"{call.verb} {'runs' if verdict.runs else 'refuses'}"] += 1
            if sides is None:
                continue
            picked = pick_stated(
                facts, verb=call.verb, sides=sides, change=_text(call, "change"), **window
            )
            assert isinstance(picked, PickedCall) == verdict.runs, (call, picked)
            if isinstance(picked, PickedCall):
                assert picked.arguments == verdict.arguments
        assert ("rank" in offered) == bool(ranks)
        complete_ranks = [_stated_part(m) for m in moves if m.verb == "rank" and m.complete]
        assert complete_ranks in ([], ranks[:1])
        assert [_stated_part(m) for m in moves if m.verb == "growth"] == growths

    assert all(seen[key] > 0 for key in _VERDICTS), seen


# The verdicts the recorded frames hold, each at least once.
_VERDICTS = (
    "aggregate runs",
    "aggregate refuses",
    "aggregate offered",
    "aggregate left out",
    "share_of runs",
    "share_of refuses",
    "rank runs",
    "growth runs",
)


def _ranks_a_plural_role(columns: list[str], plural: list[str], facts: MoveFacts) -> bool:
    """Whether a rank over `columns` ranks a role holding more than one value, or any
    role when the roles are unknown, as `valid_moves` offers one."""
    return facts.roles is None or any(column in plural for column in columns)


def _stated_part(move: Move) -> dict[str, Any]:
    """A complete call's arguments as the engine stated them: frame and `limit` aside."""
    return {k: v for k, v in (move.arguments or {}).items() if k not in ("frame_ref", "limit")}


def _text(call: StatedCall, key: str) -> str | None:
    value = call.arguments.get(key)
    return value if isinstance(value, str) else None


async def test_the_plan_check_refuses_a_step_a_corrupt_call_would_render(
    catalogue: Catalogue,
) -> None:
    """The property above can fail: a step naming an argument its op lacks does not
    pass."""
    step = {"op": "top_n", "args": {"frame_ref": PAIR, "by": PROVIDER, "limit": 10}}

    _, problems = validate_plan(_plan_of(step), catalogue=catalogue, ops=OPS)

    assert [problem["path"] for problem in problems] == ["steps[0].args"]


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


def _filter_handler(facts: MoveFacts) -> Any:
    async def handle(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        frame = _frame_of(arguments["note"])
        return OpResult(
            op="filter",
            content=[TextContent(type="text", text=f"{arguments['note']} digest")],
            frame_ref=frame,
            meta=moves_meta(
                FrameFacts(frame_ref=FrameRef.model_validate(frame), rows=4, move_facts=facts)
            ),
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
    facts = _facts(
        {PROVIDER: 30, RECIPIENT: 1},
        [{"verb": "rank", "arguments": {**_RANK}, "code": None}],
    )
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
            handlers={"filter": _filter_handler(facts)},
            executor=_Framed(),
            line=step_line(source),
        )

    assert result.is_error is False
    [block] = result.content
    assert isinstance(block, TextContent)
    blocks = block.text.split("\n\n")
    assert [b.split("\n", 1)[0] for b in blocks[1:]] == [
        "[b] filter:",
        _line_head(_frame_of("b")),
        "[c] filter:",
        _line_head(_frame_of("c")),
    ]
    logged = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = [getattr(r, JSON_FIELDS) for r in logged]
    assert [(f["tool"], f["surface"], f["goal_chars"]) for f in fields] == [
        ("run_steps", "v2", len(plan["goal"]))
    ] * 2
    assert all("Kenya" not in json.dumps(f) for f in fields)
    assert MOVES_META_KEY not in (result.meta or {})


def _line_head(frame: Mapping[str, str]) -> str:
    step = {
        "op": "top_n",
        "args": {
            "frame_ref": dict(frame),
            "by": PROVIDER,
            "n": 10,
            "window_start": "2023",
            "window_end": "2023",
        },
    }
    rest = "also: total_by, compare, share_of, filter, chart"
    return f"{NEXT_LINE_PREFIX}{json.dumps(step, separators=(',', ':'))} · {rest}"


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

    assert [problem["path"] for problem in problems] == paths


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
