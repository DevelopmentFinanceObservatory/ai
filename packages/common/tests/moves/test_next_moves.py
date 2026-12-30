"""`common.moves.rules` and `common.moves.jev`: which moves a frame admits, how the `Next:` line renders them,
and how Jev's order replaces the tier-one order or falls back to it. Jev is reached
through `httpx2.MockTransport`, or a local server where a test needs real
connections."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import re
import threading
import weakref
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import MOVES_META_KEY
from common.moves import jev as jev_
from common.moves.jev import (
    JEV_EXCHANGE_LIMIT_S,
    JEV_KEEPALIVE_S,
    JEV_MAX_IN_FLIGHT,
    JEV_MIN_WAIT_S,
    JEV_MODEL,
    JEV_TIMEOUT_S,
    JEV_TITLES_IN_FLIGHT,
    JEV_URL,
    JevAnswers,
    JevQuestion,
    JevSettings,
    next_line,
    start_next_line,
    start_questions,
)
from common.moves.rules import (
    GOAL_MAX_CHARS,
    NEXT_LINE_LOG,
    NEXT_LINE_PREFIX,
    FrameFacts,
    Move,
    frame_moves,
    moves_meta,
    normalise_goal,
    tier_one_line,
    valid_moves,
)
from common.service.call_limit import CallDeadline
from common.service.logging import JSON_FIELDS
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES
from testkit.stub_transport import StubTransport

SPEC = FrameRef(
    spec_id="spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
    content_version="cv_f4a81c22d9075e3ba61c2ee98f83b405",
)
SPEC_JSON = (
    '{"spec_id":"spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",'
    '"content_version":"cv_f4a81c22d9075e3ba61c2ee98f83b405"}'
)
DONORS = "financingProvider"


def rank_call(role: str) -> Move:
    """A complete `rank` of the members of `role` in 2022."""
    arguments = {
        "frame_ref": SPEC.model_dump(mode="json"),
        "rank_by": [role],
        "aggregation": "sum",
        "window_start": "2022",
        "window_end": "2022",
        "limit": 10,
    }
    return Move("rank", arguments)


def growth_call(*roles: str, change: str = "relative") -> Move:
    """A complete `growth` from 2015 to 2022 for each member of `roles`."""
    arguments = {
        "frame_ref": SPEC.model_dump(mode="json"),
        "window_start": "2015",
        "window_end": "2022",
        "entity_by": list(roles),
        "change": change,
    }
    return Move("growth", arguments)


NAMED = tuple(
    Move(verb) for verb in ("aggregate", "compare", "share_of", "filter", "write_component")
)
# Two complete calls, then a move by name of every other verb.
MOVES = (rank_call(DONORS), growth_call(DONORS), *NAMED)
TIER_ONE = tier_one_line(MOVES)
KEY = JevSettings(dfo_jev_api_key="test-key")
NO_KEY = JevSettings(dfo_jev_api_key=None)


@pytest.mark.parametrize(
    ("rows", "expected"),
    [(0, []), (1, []), (2, ["filter", "write_component"]), (240, ["filter", "write_component"])],
)
def test_valid_moves_are_those_the_rows_allow_by_name(rows: int, expected: list[str]) -> None:
    moves = valid_moves(FrameFacts(frame_ref=SPEC, rows=rows))

    assert [move.verb for move in moves] == expected
    assert not any(move.complete for move in moves)


def test_each_complete_call_renders_its_arguments() -> None:
    rendered = {m.verb: m.render() for m in MOVES}

    assert rendered["rank"] == (
        f'rank(frame_ref={SPEC_JSON}, rank_by=["financingProvider"], aggregation="sum", '
        'window_start="2022", window_end="2022", limit=10)'
    )
    assert rendered["growth"] == (
        f'growth(frame_ref={SPEC_JSON}, window_start="2015", window_end="2022", '
        'entity_by=["financingProvider"], change="relative")'
    )
    assert rendered["write_component"] == "write_component"


def test_a_complete_call_prints_scalar_arguments_as_json() -> None:
    rank = Move("rank", {"per_period": True, "limit": 10, "note": "x"})

    assert rank.render() == 'rank(per_period=true, limit=10, note="x")'


def test_tier_one_line_names_write_component_after_the_calls() -> None:
    line = tier_one_line(MOVES)

    assert line is not None
    assert "\n" not in line
    assert line.startswith(NEXT_LINE_PREFIX)
    parts = line.removeprefix(NEXT_LINE_PREFIX).split(" · ")
    assert [p.split("(", 1)[0] for p in parts[:2]] == ["rank", "growth"]
    assert parts[2:] == ["also: aggregate, compare, share_of, filter, write_component"]


@pytest.mark.parametrize(
    ("order", "line"),
    [
        pytest.param(
            ["aggregate", "rank", "compare"],
            f"Next: aggregate · rank(frame_ref={SPEC_JSON}) · also: compare",
            id="a-named-verb-ahead-of-the-call",
        ),
        pytest.param(
            ["compare", "growth", "aggregate", "rank"],
            f"Next: compare · growth(frame_ref={SPEC_JSON}) · aggregate · "
            f"rank(frame_ref={SPEC_JSON})",
            id="calls-and-names-interleaved",
        ),
        pytest.param(
            ["e", "a", "b", "c", "d"],
            f"Next: e · a(frame_ref={SPEC_JSON}) · b(frame_ref={SPEC_JSON}) · "
            f"c(frame_ref={SPEC_JSON}) · also: d",
            id="calls-past-the-third-follow-also",
        ),
        pytest.param(
            ["a", "b", "c", "d", "e"],
            f"Next: a(frame_ref={SPEC_JSON}) · b(frame_ref={SPEC_JSON}) · "
            f"c(frame_ref={SPEC_JSON}) · also: d, e",
            id="at-most-three-calls",
        ),
    ],
)
def test_tier_one_line_keeps_the_order_it_is_given(order: list[str], line: str) -> None:
    complete = {"rank", "growth", "a", "b", "c", "d"}
    moves = [
        Move(verb, {"frame_ref": SPEC.model_dump()}) if verb in complete else Move(verb)
        for verb in order
    ]

    assert tier_one_line(moves) == line


def test_tier_one_line_without_complete_calls_names_every_move() -> None:
    moves = [Move(verb) for verb in ("compare", "filter", "write_component")]

    assert tier_one_line(moves) == "Next: compare, filter, write_component"


def test_tier_one_line_of_no_moves_is_none() -> None:
    assert tier_one_line(()) is None


@pytest.mark.parametrize("rows", [1, 3])
def test_moves_carried_in_meta_render_the_line_valid_moves_renders(rows: int) -> None:
    facts = FrameFacts(frame_ref=SPEC, rows=rows)
    carried = frame_moves(json.loads(json.dumps(moves_meta(facts))))

    assert carried is not None
    assert carried.offered() == valid_moves(facts)
    assert tier_one_line(carried.offered()) == tier_one_line(valid_moves(facts))


def test_the_meta_names_the_frame_and_each_operation() -> None:
    facts = FrameFacts(frame_ref=SPEC, rows=3)
    value = {
        "frame_ref": SPEC.model_dump(mode="json"),
        "moves": [
            {"op": "filter", "arguments": None},
            {"op": "write_component", "arguments": None},
        ],
    }

    assert moves_meta(facts) == {MOVES_META_KEY: value}
    assert moves_meta(facts, digest="d") == {MOVES_META_KEY: {**value, "digest": "d"}}


def test_a_complete_call_carried_in_meta_keeps_its_arguments() -> None:
    entry = {
        "frame_ref": SPEC.model_dump(mode="json"),
        "moves": [
            {"op": move.verb, "arguments": None if move.arguments is None else dict(move.arguments)}
            for move in MOVES
        ],
    }
    carried = frame_moves(json.loads(json.dumps({MOVES_META_KEY: entry})))

    assert carried is not None
    assert tier_one_line(carried.offered()) == TIER_ONE


def test_a_result_without_moves_carries_none() -> None:
    assert frame_moves({"other": 1}) is None


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        (None, None),
        ("", None),
        ("   \n\t ", None),
        ("  Which donors gave most to Kenya?  ", "Which donors gave most to Kenya?"),
        ("x" * 500, "x" * GOAL_MAX_CHARS),
        ("a" * (GOAL_MAX_CHARS - 1) + " b", "a" * (GOAL_MAX_CHARS - 1)),
        ("{}; DROP TABLE frames", "{}; DROP TABLE frames"),
    ],
)
def test_normalise_goal(goal: str | None, expected: str | None) -> None:
    assert normalise_goal(goal) == expected


class Jev:
    """A Jev stand-in answering through `MockTransport`, recording each request."""

    def __init__(self, answer: Callable[[dict[str, Any]], httpx2.Response]) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx2.Headers] = []
        self._answer = answer

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert str(request.url) == JEV_URL
        self.requests.append(body)
        self.headers.append(request.headers)
        return self._answer(body)

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=StubTransport(self, apis=None))


def scored(scores: dict[str, float]) -> Callable[[dict[str, Any]], httpx2.Response]:
    def answer(body: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={"answers": {verb: {"noul": scores.get(verb, 0.0)} for verb in body["questions"]}},
        )

    return answer


BODY = "Retrieved ODA from 30 donors to Kenya, 2015-2022."


async def test_jev_order_replaces_tier_one(caplog: pytest.LogCaptureFixture) -> None:
    jev = Jev(scored({"filter": 0.9, "growth": 0.8, "share_of": 0.7, "aggregate": 0.2}))
    goal = "  How did US aid to Kenya change since 2015?  "

    with caplog.at_level(logging.INFO, logger="common.moves.jev"):
        line = await next_line(
            MOVES,
            goal=goal,
            body=BODY,
            tool="get_data",
            client=jev.client(),
            settings=KEY,
        )

    assert line is not None
    # Jev's order whole: its top move first, though it is offered by name.
    parts = line.removeprefix(NEXT_LINE_PREFIX).split(" · ")
    assert [p.split("(", 1)[0] for p in parts] == [
        "filter",
        "growth",
        "share_of",
        "aggregate",
        "rank",
        "also: compare, write_component",
    ]
    [request] = jev.requests
    assert request["state"] == {
        "user_question": "How did US aid to Kenya change since 2015?",
        "frame_digest": BODY,
    }
    assert list(request["questions"]) == [m.verb for m in MOVES]
    assert jev.headers[0]["authorization"] == "Bearer test-key"
    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = getattr(record, JSON_FIELDS)
    assert fields["tier"] == 2
    assert fields["fallback"] is None
    assert fields["goal_present"] is True
    assert fields["goal_chars"] == len(goal.strip())
    assert fields["jev_ms"] is not None
    assert fields["top_score"] == 0.9
    assert not {"surface", "offered", "scores"} & fields.keys()
    assert fields["connect_ms"] is None
    assert request["model"] == JEV_MODEL
    assert "Kenya" not in json.dumps(fields) + record.getMessage()


async def _slow_answer(request: httpx2.Request) -> httpx2.Response:
    await asyncio.Event().wait()  # never answers
    return httpx2.Response(200, json={})


def _read_timeout(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("read timed out", request=request)


def _server_error(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(503, json={"error": "unavailable"})


def _refused(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("no route", request=request)


def _missing_score(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json={"answers": {"rank": {"noul": 0.9}}})


def _scoring(value: object) -> StubTransport:
    """A Jev that gives `value` as every noul's score."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        questions = json.loads(request.content)["questions"]
        return httpx2.Response(200, json={"answers": {v: {"noul": value} for v in questions}})

    return StubTransport(answer, apis=None)


def _not_json(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, content=b"<html>")


@pytest.mark.parametrize(
    ("transport", "fallback", "status"),
    [
        (StubTransport(_slow_answer, apis=None), "timeout", None),
        (StubTransport(_read_timeout, apis=None), "timeout", None),
        (StubTransport(_server_error, apis=None), "error", 503),
        (StubTransport(_refused, apis=None), "error", None),
        (StubTransport(_missing_score, apis=None), "malformed", None),
        (_scoring("NaN"), "malformed", None),
        (_scoring("0.9"), "malformed", None),
        (_scoring(True), "malformed", None),
        (_scoring(1.2), "malformed", None),
        (_scoring(-0.1), "malformed", None),
        (StubTransport(_not_json, apis=None), "malformed", None),
    ],
)
async def test_jev_failure_gives_tier_one(
    transport: httpx2.MockTransport,
    fallback: str,
    status: int | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = httpx2.AsyncClient(transport=transport)

    with caplog.at_level(logging.INFO, logger="common.moves.jev"):
        line = await next_line(
            MOVES,
            goal="top donors",
            body=BODY,
            tool="rank",
            client=client,
            settings=KEY,
            timeout_s=0.05,
        )

    assert line == TIER_ONE
    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = getattr(record, JSON_FIELDS)
    assert (fields["tier"], fields["fallback"]) == (1, fallback)
    assert fields.get("status") == status
    assert fields["jev_ms"] is not None
    assert not {"surface", "offered", "scores"} & fields.keys()


def _leaving(seconds: float) -> CallDeadline:
    """A deadline that leaves `seconds` whenever it is read."""
    return CallDeadline(expires_at=seconds, clock=lambda: 0.0)


@pytest.mark.parametrize(
    ("moves", "goal", "settings", "deadline", "fallback"),
    [
        (MOVES, None, KEY, None, "no_goal"),
        (MOVES, "  ", KEY, None, "no_goal"),
        (MOVES, "top donors", NO_KEY, None, "no_key"),
        (MOVES, "top donors", JevSettings(dfo_jev_api_key="  "), None, "no_key"),
        (MOVES[:1], "top donors", KEY, None, "one_move"),
        (MOVES, "top donors", KEY, _leaving(JEV_MIN_WAIT_S - 0.01), "deadline"),
        (MOVES, "top donors", KEY, _leaving(-1.0), "deadline"),
    ],
)
async def test_tier_one_without_calling_jev(
    moves: tuple[Move, ...],
    goal: str | None,
    settings: JevSettings,
    deadline: CallDeadline | None,
    fallback: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    jev = Jev(scored({}))

    with caplog.at_level(logging.INFO, logger="common.moves.jev"):
        line = await next_line(
            moves,
            goal=goal,
            body=BODY,
            tool="get_data",
            client=jev.client(),
            settings=settings,
            deadline=deadline,
        )

    assert line == tier_one_line(moves)
    assert jev.requests == []
    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = getattr(record, JSON_FIELDS)
    assert (fields["tier"], fields["fallback"], fields["jev_ms"]) == (1, fallback, None)
    assert fields["top_score"] is None


@pytest.mark.parametrize(
    ("deadline", "wait_s"),
    [
        (None, JEV_TIMEOUT_S),
        (_leaving(JEV_TIMEOUT_S + 5), JEV_TIMEOUT_S),
        (_leaving(JEV_MIN_WAIT_S + 0.05), JEV_MIN_WAIT_S + 0.05),
    ],
    ids=["no-deadline", "deadline-far", "deadline-near"],
)
async def test_jev_waits_at_most_what_the_deadline_leaves(
    monkeypatch: pytest.MonkeyPatch, deadline: CallDeadline | None, wait_s: float
) -> None:
    # The line waits for the answer as long as the deadline leaves. The exchange runs
    # on to `JEV_EXCHANGE_LIMIT_S`, so a connection it opens stays pooled.
    timeouts: list[dict[str, float]] = []
    waits: list[float] = []
    answer_within = jev_.wait_within

    async def waiting(exchange: Any, wait: float) -> dict[str, float]:
        waits.append(wait)
        return await answer_within(exchange, wait)

    def answer(request: httpx2.Request) -> httpx2.Response:
        timeouts.append(request.extensions["timeout"])
        return scored({})(json.loads(request.content))

    monkeypatch.setattr(jev_, "wait_within", waiting)
    client = httpx2.AsyncClient(transport=StubTransport(answer, apis=None))
    await next_line(
        MOVES,
        goal="top donors",
        body=BODY,
        tool="get_data",
        client=client,
        settings=KEY,
        deadline=deadline,
    )

    assert waits == [pytest.approx(wait_s, abs=0.01)]
    assert [set(timeout.values()) for timeout in timeouts] == [{JEV_EXCHANGE_LIMIT_S}]


def test_join_is_offered_nowhere() -> None:
    # Only the planner knows a conversation's other frames, so no service can fill
    # `join`'s second frame, and Jev is never asked about it.
    assert "join" not in jev_._DESCRIPTIONS
    offered = valid_moves(FrameFacts(frame_ref=SPEC, rows=240))
    assert "join" not in {move.verb for move in offered}


async def test_no_moves_render_no_line_and_log_none(caplog: pytest.LogCaptureFixture) -> None:
    jev = Jev(scored({}))

    with caplog.at_level(logging.INFO, logger="common.moves.jev"):
        line = await next_line(
            (),
            goal="top donors",
            body=BODY,
            tool="get_data",
            client=jev.client(),
            settings=KEY,
        )

    assert line is None
    assert jev.requests == []
    assert [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG] == []


async def test_over_long_goal_reaches_jev_cut() -> None:
    jev = Jev(scored({}))

    await next_line(
        MOVES,
        goal="y" * 1000,
        body=BODY,
        tool="get_data",
        client=jev.client(),
        settings=KEY,
    )

    [request] = jev.requests
    assert request["state"]["user_question"] == "y" * GOAL_MAX_CHARS


def test_key_reads_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DFO_JEV_API_KEY", "from-env")

    key = JevSettings().dfo_jev_api_key

    assert key is not None
    assert key.get_secret_value() == "from-env"


async def test_the_jev_line_logs_the_time_spent_connecting(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr(jev_, "_clock", lambda: now[0])

    async def connecting(request: httpx2.Request) -> httpx2.Response:
        trace = request.extensions["trace"]
        await trace("connection.connect_tcp.started", {})
        now[0] += 0.02
        await trace("connection.start_tls.complete", {})
        return scored({})(json.loads(request.content))

    client = httpx2.AsyncClient(transport=StubTransport(connecting, apis=None))
    with caplog.at_level(logging.INFO, logger="common.moves.jev"):
        await next_line(
            MOVES,
            goal="top donors",
            body=BODY,
            tool="rank",
            client=client,
            settings=KEY,
        )

    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    connect_ms = getattr(record, JSON_FIELDS)["connect_ms"]
    assert connect_ms == 20.0


async def test_the_shared_client_keeps_idle_connections_and_closes() -> None:
    client = await jev_._shared_client()
    assert client._transport._pool._keepalive_expiry == JEV_KEEPALIVE_S

    await jev_.aclose_jev_client()

    assert client.is_closed
    assert await jev_._shared_client() is not client
    await jev_.aclose_jev_client()


async def test_a_call_that_stops_waiting_leaves_its_connection_for_the_next(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A first answer slower than the wait gives tier one, its exchange runs on, and the
    next call reuses the connection it opened."""
    connections = 0
    answers = 0
    first_given_up = asyncio.Event()

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections, answers
        connections += 1
        while head := await reader.readuntil(b"\r\n\r\n"):
            length = int(re.search(rb"content-length: (\d+)", head.lower())[1])
            questions = json.loads(await reader.readexactly(length))["questions"]
            answers += 1
            if answers == 1:
                await first_given_up.wait()
            body = json.dumps({"answers": {verb: {"noul": 0.5} for verb in questions}})
            writer.write(f"HTTP/1.1 200 OK\r\ncontent-length: {len(body)}\r\n\r\n{body}".encode())
            await writer.drain()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(jev_, "JEV_URL", f"http://127.0.0.1:{port}/v1/systemone")
    async with httpx2.AsyncClient() as client:
        with caplog.at_level(logging.INFO, logger="common.moves.jev"):
            for _ in range(2):
                await next_line(
                    MOVES,
                    goal="top donors",
                    body=BODY,
                    tool="rank",
                    client=client,
                    settings=KEY,
                    timeout_s=0.05,
                )
                first_given_up.set()
                await asyncio.gather(*jev_._exchanges)
    server.close()

    tiers = [
        (getattr(r, JSON_FIELDS)["tier"], getattr(r, JSON_FIELDS)["fallback"])
        for r in caplog.records
        if r.getMessage() == NEXT_LINE_LOG
    ]
    assert tiers == [(1, "timeout"), (2, None)]
    assert (connections, answers) == (1, 2)


async def test_a_burst_keeps_at_most_the_cap_of_exchanges_outstanding(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert not jev_._exchanges
    released = asyncio.Event()
    at_cap = asyncio.Event()
    outstanding = 0
    most = 0

    async def held(request: httpx2.Request) -> httpx2.Response:
        nonlocal outstanding, most
        outstanding += 1
        most = max(most, outstanding)
        if outstanding == JEV_MAX_IN_FLIGHT:
            at_cap.set()
        await released.wait()
        outstanding -= 1
        return scored({})(json.loads(request.content))

    client = httpx2.AsyncClient(transport=StubTransport(held, apis=None))
    with caplog.at_level(logging.INFO, logger="common.moves.jev"):
        pending = [
            await start_next_line(
                MOVES,
                goal="top donors",
                body=BODY,
                tool="rank",
                client=client,
                settings=KEY,
            )
            for _ in range(100)
        ]
        in_flight = len(jev_._exchanges)
        await asyncio.wait_for(at_cap.wait(), 5)
        released.set()
        await asyncio.gather(*(line.line() for line in pending))
        await asyncio.gather(*jev_._exchanges)

    fallbacks = [
        getattr(r, JSON_FIELDS)["fallback"]
        for r in caplog.records
        if r.getMessage() == NEXT_LINE_LOG
    ]
    assert in_flight == most == JEV_MAX_IN_FLIGHT
    assert fallbacks.count("in_flight_cap") == 100 - JEV_MAX_IN_FLIGHT


async def test_titles_and_the_rest_each_have_an_allowance_the_other_cannot_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(_slow_answer))

    async def shared() -> httpx2.AsyncClient:
        return client

    monkeypatch.setattr(jev_, "_shared_client", shared)
    monkeypatch.setattr(jev_, "jev_settings", lambda: KEY)
    questions: dict[str, JevQuestion] = {"drawn": {"type": "noul", "instructions": "Drawn?"}}

    def started(count: int, *, for_title: bool) -> list[asyncio.Task[JevAnswers]]:
        asked = [start_questions(questions, state={}, for_title=for_title) for _ in range(count)]
        return [task for task in asked if task is not None]

    titles = started(JEV_TITLES_IN_FLIGHT + 1, for_title=True)
    others = started(JEV_MAX_IN_FLIGHT + 1, for_title=False)
    assert (len(titles), len(others)) == (JEV_TITLES_IN_FLIGHT, JEV_MAX_IN_FLIGHT)

    # An exchange that has settled gives its place back.
    titles[0].cancel()
    await asyncio.gather(titles[0], return_exceptions=True)
    titles += started(2, for_title=True)
    assert len(titles) == JEV_TITLES_IN_FLIGHT + 1

    for task in titles + others:
        task.cancel()
    await asyncio.gather(*titles, *others, return_exceptions=True)


async def test_start_questions_asks_the_callers_questions_up_to_the_shared_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: dict[str, Any] = {
        "drawn": {"noul": 0.9},
        "period": {"choice": "one", "probabilities": {"one": 0.8, "many": 0.2}},
    }
    jev = Jev(lambda _body: httpx2.Response(200, json={"answers": given}))
    client = jev.client()

    async def shared() -> httpx2.AsyncClient:
        return client

    monkeypatch.setattr(jev_, "_shared_client", shared)
    questions: dict[str, JevQuestion] = {
        "drawn": {"type": "noul", "instructions": "Drawn?"},
        "period": {
            "type": "choice",
            "instructions": "Which period?",
            "criteria": {"one": "One year.", "many": "Many years."},
        },
    }
    state = {"user_query": "Aid to Kenya?"}

    monkeypatch.setattr(jev_, "jev_settings", lambda: NO_KEY)
    assert start_questions(questions, state=state) is None
    monkeypatch.setattr(jev_, "jev_settings", lambda: KEY)
    asked = [start_questions(questions, state=state) for _ in range(JEV_MAX_IN_FLIGHT + 1)]

    *running, past_the_cap = asked
    assert past_the_cap is None
    assert all(task is not None for task in running)
    answers = await asyncio.gather(*(task for task in running if task is not None))
    answered = JevAnswers(nouls={"drawn": 0.9}, choices={"period": {"one": 0.8, "many": 0.2}})
    assert answers == [answered] * JEV_MAX_IN_FLIGHT
    assert jev.requests[0] == {"model": JEV_MODEL, "state": state, "questions": questions}
    assert jev.headers[0]["authorization"] == "Bearer test-key"

    for unusable in ({"one": 0.8}, {"one": 0.8, "many": None}, {"one": 0.8, "many": "NaN"}):
        given["period"]["probabilities"] = unusable
        task = start_questions(questions, state=state)
        assert task is not None
        with pytest.raises(jev_._MalformedAnswerError):
            await task


@pytest.mark.parametrize(
    ("goal", "settings"),
    [("top donors", KEY), (None, KEY), ("top donors", NO_KEY)],
    ids=["asked", "no-goal", "no-key"],
)
async def test_an_abandoned_line_logs_abandoned_whether_or_not_jev_was_asked(
    goal: str | None, settings: JevSettings, caplog: pytest.LogCaptureFixture
) -> None:
    client = httpx2.AsyncClient(transport=StubTransport(_slow_answer, apis=None))
    with caplog.at_level(logging.INFO, logger="common.moves.jev"):
        pending = await start_next_line(
            MOVES,
            goal=goal,
            body=BODY,
            tool="get_data",
            client=client,
            settings=settings,
        )
        await pending.abandon()
        await asyncio.sleep(0.01)

    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = getattr(record, JSON_FIELDS)
    assert (fields["tier"], fields["fallback"], fields["jev_ms"]) == (1, "abandoned", None)
    assert not jev_._exchanges


def test_a_closed_loop_lets_its_client_go() -> None:
    """A client whose pool holds a connection, which holds its loop, is closed when
    the loop shuts down, so neither outlives it."""
    held: list[weakref.ref[object]] = []

    def in_its_own_loop() -> None:
        async def request() -> None:
            async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                await reader.readuntil(b"\r\n\r\n")
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}")
                await writer.drain()
                await reader.read()  # holds the connection open until the client closes it
                writer.close()

            server = await asyncio.start_server(answer, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            loop = asyncio.get_running_loop()
            client = await jev_._shared_client()
            assert jev_._clients[loop] is client
            response = await client.get(f"http://127.0.0.1:{port}/")
            assert response.status_code == 200
            assert client._transport._pool.connections  # the pooled connection stays open
            held.extend((weakref.ref(loop), weakref.ref(client)))
            server.close()

        asyncio.run(request())

    thread = threading.Thread(target=in_its_own_loop)
    thread.start()
    thread.join()
    gc.collect()

    loop, client = held
    assert loop() is None and client() is None


def test_a_loop_closed_without_shutting_down_its_generators_lets_its_entry_go() -> None:
    """A loop closed with `loop.close()` runs no `shutdown_asyncgens`, so the entry for
    its client goes only because `_clients` holds the loop weakly."""
    loop = asyncio.new_event_loop()
    loop.run_until_complete(_started_client(loop))
    assert len(jev_._clients) == 1
    loop.close()
    del loop
    gc.collect()

    assert len(jev_._clients) == 0


async def _started_client(_loop: asyncio.AbstractEventLoop) -> None:
    await jev_._shared_client()


def test_the_longest_line_fits_the_budget() -> None:
    # The longest role names render longest, and the growth states its `change` in full.
    names = sorted(TYPED_ROLES, key=len, reverse=True)[:3]
    lines = {
        "measured": tier_one_line((rank_call(names[0]), growth_call(names[0]), *NAMED)) or "",
        "shares": tier_one_line(
            (rank_call(names[0]), growth_call(names[0], change="absolute"), *NAMED)
        )
        or "",
    }

    assert lines["measured"].endswith("also: aggregate, compare, share_of, filter, write_component")
    assert 'change="relative"' in lines["measured"]
    assert 'change="absolute"' in lines["shares"]
    longest = max(len(line) for line in lines.values())
    # The line is under 800 characters (two calls, every offered named verb). Each complete call
    # repeats the frame ref so a caller can send it as written.
    assert longest <= 800, f"the longest Next: line is {longest} characters: {lines}"
    print(f"longest Next: line: {longest} characters")


async def test_jev_ms_is_the_exchanges_own_length_not_when_the_caller_awaited(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr(jev_, "_clock", lambda: now[0])

    async def quick(request: httpx2.Request) -> httpx2.Response:
        now[0] += 0.02
        return scored({})(json.loads(request.content))

    client = httpx2.AsyncClient(transport=StubTransport(quick, apis=None))
    with caplog.at_level(logging.INFO, logger="common.moves.jev"):
        pending = await start_next_line(
            MOVES,
            goal="top donors",
            body=BODY,
            tool="rank",
            client=client,
            settings=KEY,
            timeout_s=5,
        )
        assert pending.exchange is not None
        await asyncio.wait({pending.exchange})
        now[0] += 0.3  # the caller renders late
        await pending.line()

    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    assert getattr(record, JSON_FIELDS)["jev_ms"] == 20.0


async def test_the_exchange_limit_bounds_a_trickling_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jev_, "JEV_EXCHANGE_LIMIT_S", 0.05)

    async def trickle(request: httpx2.Request) -> httpx2.Response:
        await asyncio.Event().wait()  # an answer that never finishes
        return scored({})(json.loads(request.content))

    client = httpx2.AsyncClient(transport=StubTransport(trickle, apis=None))
    pending = await start_next_line(
        MOVES, goal="top donors", body=BODY, tool="rank", client=client, settings=KEY
    )
    assert pending.exchange is not None

    done, _ = await asyncio.wait({pending.exchange}, timeout=1.0)

    assert done
    assert isinstance(pending.exchange.exception(), TimeoutError)


async def test_an_answer_that_finishes_after_the_wait_is_dropped_with_its_real_latency(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr(jev_, "_clock", lambda: now[0])

    async def answer(request: httpx2.Request) -> httpx2.Response:
        now[0] = 100.5  # after the 0.25 s wait
        return scored({MOVES[-1].verb: 1.0})(json.loads(request.content))

    client = httpx2.AsyncClient(transport=StubTransport(answer, apis=None))
    with caplog.at_level(logging.INFO, logger="common.moves.jev"):
        pending = await start_next_line(
            MOVES,
            goal="top donors",
            body=BODY,
            tool="rank",
            client=client,
            settings=KEY,
            timeout_s=0.25,
        )
        await asyncio.wait_for(pending.exchange, 5)  # ty: ignore[invalid-argument-type]
        line = await pending.line()

    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = getattr(record, JSON_FIELDS)
    assert line == TIER_ONE
    assert (fields["tier"], fields["fallback"], fields["top_score"]) == (1, "timeout", None)
    assert fields["jev_ms"] == 500.0
