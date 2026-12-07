"""The `Next:` line on `/mcp` (`harness.public_mcp.server.next_line`): moves offered as
`run_steps` operations, complete calls as ready steps, one line per returned frame, and
the plan's `goal`."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.summary.checks import VerbSummary
from analysis_mcp.summary.output_shape import output_shape
from common.apis.move_facts import MoveFacts
from common.materialisation.frame_ref import FrameRef
from common.moves.jev import start_next_line
from common.moves.rules import (
    MOVES_META_KEY,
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
from harness.public_mcp.catalogue import MACROS, OPS, Catalogue, read_catalogue
from harness.public_mcp.combined import CHILDREN, build_combined_mcp
from harness.public_mcp.ops.executor import OpExecutor, OpResult
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.tools.steps import next_projection
from harness.public_mcp.tools.steps.macros import macro_handlers, stated_facts
from harness.public_mcp.tools.steps.next_projection import fetched_offer, offered_moves, step_line
from harness.public_mcp.tools.steps.run import run_steps
from harness.public_mcp.tools.steps.validate import validate_plan
from harness.settings import Settings
from mcp.types import TextContent

from ...support.public_mcp.move_facts_cases import AXES, move_facts_cases
from ...support.public_mcp.public_mcp_macros import (
    DIGEST,
    ETH,
    RENDERING,
    RecordingExecutor,
    apis_path,
    facts_source,
    oracle_runs,
    rendering_record,
    snapshot_body,
    snapshot_entry,
)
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
            ["rank"],
            id="window-top-n-cannot-place-named",
        ),
        pytest.param(
            {PROVIDER: 30},
            [
                (
                    "growth",
                    {"frame_ref": PAIR, **_GROWTH, "entity_by": [PROVIDER], "change": "ratio"},
                )
            ],
            ["change_over"],
            id="call-failing-the-plan-named",
        ),
    ],
)
async def test_moves_are_offered_as_run_steps_operations(
    roles: Mapping[str, int],
    moves: list[tuple[str, dict[str, Any] | None]],
    line: list[Any],
    catalogue: Catalogue,
) -> None:
    facts = _facts(roles, _stated(moves))
    offered = offered_moves(_carried(moves, facts), facts=facts, catalogue=catalogue)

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

    moves = offered_moves(_carried([move], facts), facts=facts, catalogue=catalogue)

    assert [(m.label, m.arguments) for m in moves] == [offered]


def _parts(line: str | None) -> list[Any]:
    """The line's parts, each ready step parsed as JSON."""
    assert line is not None and line.startswith(NEXT_LINE_PREFIX)
    parts = line.removeprefix(NEXT_LINE_PREFIX).split(" · ")
    return [json.loads(part) if part.startswith("{") else part for part in parts]


def _plan_of(step: Mapping[str, Any]) -> dict[str, Any]:
    return {"steps": [{"id": "s1", **step}]}


_NEXT_SPEC = FrameRef(
    spec_id="spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
    content_version="cv_f4a81c22d9075e3ba61c2ee98f83b405",
)
_NEXT_OPS = FrameRef(
    spec_id="ops_0a1b2c3d4e5f60718293a4b5c6d7e8f9",
    content_version="ocv_00112233445566778899aabbccddeeff",
)


def _next_facts(
    frame_ref: FrameRef,
    rows: int,
    *,
    roles: dict[str, int],
    first: str,
    through: str,
    calls: list[dict[str, Any]],
    ordinal: bool = False,
) -> FrameFacts:
    """A frame whose move facts state `calls`, each one that runs, as the engine states
    them (`common.apis.move_facts`)."""
    return FrameFacts(
        frame_ref=frame_ref,
        rows=rows,
        move_facts=MoveFacts.model_validate(
            {
                "version": 2,
                "periods": {
                    "count": int(through) - int(first) + 1,
                    "first": first,
                    "last": through,
                    "complete_through": through,
                },
                "units": 1,
                "stat_vars": 1,
                "facets_uniform": True,
                "additive_across_entities": not ordinal,
                "dimensionless": False,
                "ordinal": ordinal,
                "composed_unit": False,
                "sum_all": None,
                "roles": [
                    {"column": column, "count": count, "sum_over": None}
                    for column, count in roles.items()
                ],
                "calls": [{**call, "code": None} for call in calls],
            }
        ),
    )


def _next_rank(role: str, year: str) -> dict[str, Any]:
    return {
        "verb": "rank",
        "arguments": {
            "rank_by": [role],
            "aggregation": "sum",
            "window_start": year,
            "window_end": year,
        },
    }


def _next_growth(*roles: str, change: str = "relative") -> dict[str, Any]:
    return {
        "verb": "growth",
        "arguments": {
            "window_start": "2015",
            "window_end": "2022",
            "entity_by": list(roles),
            "change": change,
        },
    }


# One frame per complete-call shape: rank, growth with `entity_by` and without, and
# growth of a relative and an absolute change. No frame offers a complete aggregate.
_NEXT_FRAMES = {
    "many-roles-many-years": _next_facts(
        _NEXT_SPEC,
        240,
        roles={"financingProvider": 30, "financingRecipient": 12},
        first="2015",
        through="2022",
        calls=[
            _next_rank("financingProvider", "2022"),
            _next_rank("financingRecipient", "2022"),
            _next_growth("financingProvider", "financingRecipient"),
        ],
    ),
    "one-role-no-entity-growth": _next_facts(
        _NEXT_SPEC,
        8,
        roles={"financingProvider": 1},
        first="2015",
        through="2022",
        calls=[_next_rank("financingProvider", "2022"), _next_growth()],
    ),
    "derived-one-year-rank": _next_facts(
        _NEXT_OPS,
        30,
        roles={"financingProvider": 30, "financingRecipient": 1},
        first="2022",
        through="2022",
        calls=[_next_rank("financingProvider", "2022"), _next_rank("financingRecipient", "2022")],
    ),
    "ordinal-growth-with-change": _next_facts(
        _NEXT_OPS,
        60,
        roles={"financingProvider": 30, "financingRecipient": 12},
        first="2015",
        through="2022",
        ordinal=True,
        calls=[_next_growth("financingProvider", "financingRecipient", change="absolute")],
    ),
}


_ANALYSIS_REPLIES = (
    Path(__file__).resolve().parents[4]
    / "analysis-mcp"
    / "tests"
    / "fixtures"
    / "runner_replies.json"
)


def _recorded_summaries() -> list[VerbSummary]:
    """The summary of every runner reply analysis-mcp's tests replay, with the move
    facts dfo-apis' runner recorded for its result."""
    replies = json.loads(_ANALYSIS_REPLIES.read_text())
    # The revisions the replies were recorded at, which analysis-mcp's
    # `runner_replay.recorded_replies` leaves out the same way.
    replies.pop("recorded_with", None)
    return [
        VerbSummary.parse(reply["body"]["summary"])
        for reply in replies.values()
        if isinstance(reply["body"], dict) and "summary" in reply["body"]
    ]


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
            offered_moves(carried, facts=carried.facts, catalogue=catalogue),
            goal=None,
            body="",
            tool="t",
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
        for move in offered_moves(carried, facts=carried.facts, catalogue=catalogue):
            if move.label not in MACROS or move.arguments is None:
                continue
            executor = RecordingExecutor()
            handler = macro_handlers(facts_of=facts_source(carried.facts))[move.label]
            result = await handler(json.loads(json.dumps(dict(move.arguments))), executor)

            assert result.ok, result.refusal
            [(verb, arguments)] = executor.calls
            call = {k: v for k, v in arguments.items() if k not in ("frame_ref", "limit")}
            assert (verb, call) in runs, (move.label, call)
            sent.append(move.label)

    assert len(sent) > 10
    assert set(sent) == {"top_n", "change_over"}


# The analysis verb each macro the line offers sends.
_MACRO_VERB = {"top_n": "rank", "change_over": "growth", "total_by": "aggregate"}


def _restating(verb: str, call: Mapping[str, Any]) -> dict[str, Any] | None:
    """The macro arguments, frame aside, that name the raw stated `call` of `verb`: a
    rank's or growth's one column as `by`, with the rank's `limit` as `n`, the growth's
    `change` and the stated window; a sum's grouping less the period. `None` for a call
    over other than one column."""
    if verb == "aggregate":
        return {"by": [column for column in call["group_by"] if column != "time_period"]}
    column = call.get("rank_by" if verb == "rank" else "entity_by")
    if isinstance(column, list) and len(column) == 1:
        column = column[0]
    if not isinstance(column, str):
        return None
    restating: dict[str, Any] = {"by": column}
    if verb == "rank" and "limit" in call:
        restating["n"] = call["limit"]
    if verb == "growth" and "change" in call:
        restating["change"] = call["change"]
    return restating | {key: call[key] for key in ("window_start", "window_end") if key in call}


async def _sent(op: str, args: Mapping[str, Any], facts: MoveFacts | None) -> list[Any]:
    """The calls the macro `op`'s handler sends for `args`, read as JSON as a model pastes
    them."""
    executor = RecordingExecutor()
    handler = macro_handlers(facts_of=facts_source(facts))[op]
    await handler(json.loads(json.dumps(dict(args))), executor)
    return executor.calls


async def test_every_offered_macro_sends_the_stated_call(catalogue: Catalogue) -> None:
    """Over seeded facts payloads, malformed ones included, each macro step the line
    offers for a complete move, run through the macro's handler, sends exactly that
    move's call. Each macro the line names sends, from the arguments that name it, some
    call the raw facts state and say runs (`oracle_runs`), a rank's with `top_n`'s
    default `limit`. The cases draw every value on every axis (`AXES`)."""
    faults: list[tuple[str, Any, Any]] = []
    seen: Counter[str] = Counter()
    cases = move_facts_cases(seed=48, count=2000)
    for case in cases:
        facts = MoveFacts.model_validate(case.payload)
        frame = FrameFacts(frame_ref=FrameRef.model_validate(PAIR), rows=240, move_facts=facts)
        carried = frame_moves(json.loads(json.dumps(moves_meta(frame))))
        assert carried is not None

        for stated in carried.moves:
            if stated.arguments is None or stated.op not in ("rank", "growth"):
                continue
            alone = carried.model_copy(update={"moves": (stated,)})
            [step] = offered_moves(alone, facts=carried.facts, catalogue=catalogue)
            if step.label not in MACROS or step.arguments is None:
                seen[f"{stated.op} as {step.label}"] += 1
                continue
            sent = await _sent(step.label, step.arguments, carried.facts)
            if sent != [(stated.op, dict(stated.arguments))]:
                faults.append((step.label, step.arguments, sent))
            seen[step.label] += 1

        runs = oracle_runs(case.payload)
        offered = offered_moves(carried, facts=carried.facts, catalogue=catalogue)
        # Jev ranks the moves offered without facts while `get_data`'s facts are read
        # (`fetched_offer`), so the facts never change which verbs the line names.
        unread = offered_moves(carried, facts=None, catalogue=catalogue)
        if {move.verb for move in unread} != {move.verb for move in offered}:
            faults.append(("verbs", unread, offered))
        for move in offered:
            if move.label not in MACROS or move.arguments is not None:
                continue
            verb = _MACRO_VERB[move.label]
            sends = False
            for run_verb, call in runs:
                restating = _restating(run_verb, call) if run_verb == verb else None
                if restating is None:
                    continue
                expected = {"frame_ref": PAIR, **call}
                if verb == "rank":
                    expected.setdefault("limit", 10)
                sent = await _sent(move.label, {"frame_ref": PAIR, **restating}, carried.facts)
                sends = sends or sent == [(verb, expected)]
            if not sends:
                faults.append((move.label, None, runs))
            seen[f"{move.label} named"] += 1

    assert faults == [], f"{len(faults)} faults, the first {faults[:3]}"
    expected_kinds = ("top_n", "change_over", "growth as growth", "rank as rank")
    # `valid_moves` states every growth that runs, so `change_over` is never named.
    named_kinds = ("top_n named", "total_by named")
    assert all(seen[kind] > 0 for kind in (*expected_kinds, *named_kinds)), seen
    drawn = {(axis, value) for case in cases for axis, value in case.axes.items()}
    assert drawn == {(axis, value) for axis, values in AXES.items() for value in values}


# The facts get_data's mint response carried: a rank and a growth over donors, both run.
_CARRIED = _facts(
    {PROVIDER: 30, RECIPIENT: 1},
    [
        {"verb": "rank", "arguments": _RANK, "code": None},
        {"verb": "growth", "arguments": {**_GROWTH, "entity_by": [PROVIDER]}, "code": None},
    ],
)
# The facts the frame's own file states: the rank refuses, the growth runs.
_FILE = _facts(
    {PROVIDER: 30, RECIPIENT: 1},
    [
        {"verb": "rank", "arguments": _RANK, "code": "rank_ties"},
        {"verb": "growth", "arguments": {**_GROWTH, "entity_by": [PROVIDER]}, "code": None},
    ],
)
_RAW = [{"op": "growth"}, "aggregate", "compare", "rank", "share_of", "filter", "chart"]


@pytest.mark.parametrize(
    ("record", "file_facts", "offered"),
    [
        pytest.param(
            True,
            _FILE,
            ["change_over", "total_by", "compare", "rank", "share_of", "filter", "chart"],
            id="file-facts-differ-from-the-mint-response",
        ),
        pytest.param(False, _FILE, _RAW, id="no-mint-record"),
        pytest.param(True, None, _RAW, id="no-facts-for-the-file"),
    ],
)
async def test_get_datas_line_offers_only_macros_that_send_the_moves_call_through_stated_facts(
    # The catalogue's server sets the process's frame store, so it comes before `records`.
    catalogue: Catalogue,
    apis: Any,  # the fixture imported above
    records: Any,  # the fixture imported above
    record: bool,
    file_facts: MoveFacts | None,
    offered: list[Any],
) -> None:
    """`get_data`'s line reads the frame's facts as the macros do (`stated_facts`): each
    macro step it offers, run through the real handler, sends the move's own call. A
    frame whose facts cannot be read is offered every move under its own verb."""
    if record:
        await records.put_mint_record(rendering_record(RENDERING, DIGEST))
    apis({apis_path(ETH): snapshot_body([snapshot_entry(DIGEST, file_facts)])})
    frame = FrameFacts(frame_ref=FrameRef.model_validate(RENDERING), rows=240, move_facts=_CARRIED)
    carried = frame_moves(json.loads(json.dumps(moves_meta(frame))))
    assert carried is not None

    offer = await fetched_offer(_source(catalogue), facts_of=stated_facts)(carried)
    moves = await offer.projected

    labels = [
        m.label if m.arguments is None or m.label != "growth" else {"op": "growth"} for m in moves
    ]
    assert labels == offered
    stated = {move.op: dict(move.arguments) for move in carried.moves if move.arguments}
    for move in moves:
        if move.label not in MACROS or move.arguments is None:
            continue
        executor = RecordingExecutor()
        handler = macro_handlers(facts_of=stated_facts)[move.label]
        result = await handler(json.loads(json.dumps(dict(move.arguments))), executor)
        assert result.ok, result.refusal
        verb = _MACRO_VERB[move.label]
        assert executor.calls == [(verb, stated[verb])]


async def test_get_datas_line_asks_jev_before_the_facts_read_ends_and_waits_a_bounded_time(
    monkeypatch: pytest.MonkeyPatch, catalogue: Catalogue
) -> None:
    """The facts read starts with the line and Jev's moves are ready before it ends; a
    read past `FACTS_WAIT_S` offers every move under its own verb."""
    monkeypatch.setattr(next_projection, "FACTS_WAIT_S", 0.01)
    release = asyncio.Event()
    asked: list[Mapping[str, str]] = []

    async def slow(frame: Mapping[str, str]) -> MoveFacts | None:
        asked.append(frame)
        await release.wait()
        return _CARRIED

    frame = FrameFacts(frame_ref=FrameRef.model_validate(PAIR), rows=240, move_facts=_CARRIED)
    carried = frame_moves(json.loads(json.dumps(moves_meta(frame))))
    assert carried is not None

    offer = await fetched_offer(_source(catalogue), facts_of=slow)(carried)
    moves = await offer.projected

    assert asked == [PAIR]
    assert not release.is_set()
    assert [m.label for m in offer.asked] == [m.label for m in moves]
    assert not any(m.label in MACROS and m.arguments is not None for m in moves)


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

    async def stated(frame: Mapping[str, str]) -> MoveFacts | None:
        return facts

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
            line=step_line(source, facts_of=stated),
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
    assert [(f["tool"], f["goal_chars"]) for f in fields] == [("run_steps", len(plan["goal"]))] * 2
    assert not any("surface" in f for f in fields)
    assert all("Kenya" not in json.dumps(f) for f in fields)
    assert MOVES_META_KEY not in (result.meta or {})


async def test_a_returned_frames_line_reads_the_facts_a_later_call_reads(
    catalogue: Catalogue,
    apis: Any,  # the fixture imported above
) -> None:
    """Inside the plan, `top_n` over step `a`'s frame reads the facts `a`'s result
    carried, in which the rank runs, and asks dfo-apis for nothing. The line ending `a`'s
    returned digest reads `stated_facts` once the plan has ended: the frame's derived
    manifest, which a macro over the frame in a later call reads, and in which the rank
    refuses. So the line offers no `top_n` step, and names `rank`."""
    noted = _NoteSchema.of(catalogue)
    frame = _frame_of("a")
    requested = apis(
        {apis_path(frame, derived=True): {**frame, "move_facts": _FILE.model_dump(mode="json")}}
    )

    async def source() -> Catalogue:
        return noted

    executor = RecordingExecutor()
    plan = {
        "steps": [
            {"id": "a", "op": "filter", "args": {"frame_ref": PAIR, "note": "a"}},
            {"id": "b", "op": "top_n", "args": {"frame_ref": "a", "by": PROVIDER}},
        ],
        "return": ["a"],
    }
    result = await run_steps(
        plan,
        catalogue=noted,
        handlers={"filter": _filter_handler(_CARRIED), **macro_handlers(facts_of=stated_facts)},
        executor=executor,
        line=step_line(source, facts_of=stated_facts),
    )

    assert result.is_error is False, result.content
    assert executor.calls == [("rank", {"frame_ref": frame, **_RANK, "limit": 10})]
    assert requested == [apis_path(frame, derived=True)]
    [block] = result.content
    assert isinstance(block, TextContent)
    line = block.text.rpartition("\n\n")[2]
    labels = [
        name
        for part in _parts(line)
        for name in (
            [part["op"]] if isinstance(part, dict) else part.removeprefix("also: ").split(", ")
        )
    ]
    assert labels == ["change_over", "total_by", "compare", "rank", "share_of", "filter", "chart"]


async def test_a_plans_lines_read_each_frames_facts_once_two_at_a_time(
    catalogue: Catalogue,
) -> None:
    """Twelve returned steps over three frames read three frames' facts, at most two
    at once, the in-flight slots the plan was admitted with."""
    facts = _facts({PROVIDER: 30, RECIPIENT: 1}, [])
    noted = _NoteSchema.of(catalogue)
    read: list[str] = []
    running = [0, 0]

    async def source() -> Catalogue:
        return noted

    async def stated(frame: Mapping[str, str]) -> MoveFacts | None:
        read.append(frame["spec_id"])
        running[0] += 1
        running[1] = max(running)
        for _ in range(5):
            await asyncio.sleep(0)
        running[0] -= 1
        return facts

    steps = [
        {"id": f"s{index}", "op": "filter", "args": {"frame_ref": PAIR, "note": "abc"[index % 3]}}
        for index in range(12)
    ]
    result = await run_steps(
        {"steps": steps, "return": [step["id"] for step in steps]},
        catalogue=noted,
        handlers={"filter": _filter_handler(facts)},
        executor=_Framed(),
        line=step_line(source, facts_of=stated),
    )

    assert result.is_error is False
    assert sorted(read) == sorted(_frame_of(note)["spec_id"] for note in "abc")
    assert running[1] <= 2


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
