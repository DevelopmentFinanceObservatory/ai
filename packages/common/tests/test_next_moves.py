"""`common.next_moves`: which moves a frame admits, how the `Next:` line renders them,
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
from dataclasses import replace
from typing import Any, TypedDict, cast

import httpx2
import pytest
from common import next_moves
from common.call_limit import CallDeadline
from common.logging import JSON_FIELDS
from common.materialisation import FrameRef
from common.next_moves import (
    GOAL_MAX_CHARS,
    JEV_EXCHANGE_LIMIT_S,
    JEV_KEEPALIVE_S,
    JEV_MAX_IN_FLIGHT,
    JEV_MIN_WAIT_S,
    JEV_MODEL,
    JEV_TIMEOUT_S,
    JEV_URL,
    NEXT_LINE_LOG,
    NEXT_LINE_PREFIX,
    FrameFacts,
    JevSettings,
    Move,
    RoleFacts,
    next_line,
    normalise_goal,
    start_next_line,
    tier_one_line,
    valid_moves,
)
from dfo_analysis_engine.place_type import TYPED_ROLES

SPEC = FrameRef(
    spec_id="spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
    content_version="cv_f4a81c22d9075e3ba61c2ee98f83b405",
)
OPS = FrameRef(
    spec_id="ops_0a1b2c3d4e5f60718293a4b5c6d7e8f9",
    content_version="ocv_00112233445566778899aabbccddeeff",
)
SPEC_JSON = (
    '{"spec_id":"spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",'
    '"content_version":"cv_f4a81c22d9075e3ba61c2ee98f83b405"}'
)
OPS_JSON = (
    '{"spec_id":"ops_0a1b2c3d4e5f60718293a4b5c6d7e8f9",'
    '"content_version":"ocv_00112233445566778899aabbccddeeff"}'
)

DONORS = RoleFacts(column="financingProvider", count=30, mixed_place_levels=False)
ONE_RECIPIENT = RoleFacts(column="financingRecipient", count=1, mixed_place_levels=False)
RECIPIENTS = RoleFacts(column="financingRecipient", count=12, mixed_place_levels=False)


class Guards(TypedDict):
    unit_count: int | None
    stat_var_count: int | None
    composed_unit: bool | None
    ordinal: bool | None
    dimensionless: bool | None
    additive: bool | None
    facets_uniform: bool | None


# The guarding facts of a frame of one measured StatVar in one unit and one facet.
MEASURED: Guards = {
    "unit_count": 1,
    "stat_var_count": 1,
    "composed_unit": False,
    "ordinal": False,
    "dimensionless": False,
    "additive": True,
    "facets_uniform": True,
}
# Every year of 2015 to 2022, each one in which some entity holds rows as in 2015.
EVERY_YEAR = frozenset(str(year) for year in range(2015, 2023))
# Thirty donors to one recipient over 2015 to 2022. Every family of move fits.
FLOW = FrameFacts(
    frame_ref=SPEC,
    rows=240,
    roles=(DONORS, ONE_RECIPIENT),
    first_year="2015",
    last_year="2022",
    growth_end_years=EVERY_YEAR,
    period_count=8,
    **MEASURED,
)
# Every cell of 30 donors by 12 recipients by the 8 years 2015 to 2022.
FULL_GRID = 30 * 12 * 8
KEY = JevSettings(dfo_jev_api_key="test-key")
NO_KEY = JevSettings(dfo_jev_api_key=None)


def verbs(facts: FrameFacts) -> list[str]:
    """Each move as its verb, with `()` after a complete call."""
    return [f"{m.verb}()" if m.complete else m.verb for m in valid_moves(facts)]


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        pytest.param(
            FLOW,
            [
                "rank()",
                "growth()",
                "aggregate",
                "compare",
                "share_of",
                "filter",
                "write_component",
            ],
            id="many-donors-many-years",
        ),
        pytest.param(
            replace(FLOW, first_year="2022", period_count=1),
            ["rank()", "aggregate", "compare", "share_of", "filter", "write_component"],
            id="one-year-no-growth",
        ),
        pytest.param(
            replace(FLOW, roles=(ONE_RECIPIENT,)),
            ["growth()", "aggregate", "compare", "share_of", "filter", "write_component"],
            id="one-series-no-rank",
        ),
        # 2023 and 2024 are partial, so only 2022 is a complete year: no growth, yet the
        # three periods still aggregate and compare.
        pytest.param(
            replace(FLOW, roles=(ONE_RECIPIENT,), first_year="2022", period_count=3),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="incomplete-periods-compare-but-do-not-grow",
        ),
        pytest.param(
            replace(FLOW, roles=(ONE_RECIPIENT,), first_year="2022", period_count=1),
            ["share_of", "filter", "write_component"],
            id="one-value-no-compare",
        ),
        pytest.param(
            replace(FLOW, rows=0),
            [],
            id="no-rows-no-moves",
        ),
        pytest.param(
            replace(FLOW, roles=(replace(DONORS, mixed_place_levels=True), ONE_RECIPIENT)),
            ["growth()", "aggregate", "compare", "filter", "write_component"],
            id="mixed-levels-block-rank-and-share",
        ),
        pytest.param(
            replace(FLOW, roles=(replace(DONORS, mixed_place_levels=None), ONE_RECIPIENT)),
            ["growth()", "aggregate", "compare", "filter", "write_component"],
            id="unknown-levels-block-like-mixed",
        ),
        # The engine refuses an aggregate pooling a mixed role (`pooled_roles`). One year
        # leaves nothing to aggregate across but that role.
        pytest.param(
            replace(
                FLOW,
                roles=(replace(DONORS, mixed_place_levels=True), ONE_RECIPIENT),
                first_year="2022",
                period_count=1,
            ),
            ["compare", "filter", "write_component"],
            id="mixed-levels-in-one-year-block-aggregate",
        ),
        pytest.param(
            replace(
                FLOW,
                roles=(replace(DONORS, mixed_place_levels=None), ONE_RECIPIENT),
                first_year="2022",
                period_count=1,
            ),
            ["compare", "filter", "write_component"],
            id="unknown-levels-in-one-year-block-aggregate",
        ),
        pytest.param(
            replace(
                FLOW,
                roles=(DONORS, replace(RECIPIENTS, mixed_place_levels=True)),
                rows=30 * 12,
                first_year="2022",
                period_count=1,
            ),
            ["aggregate", "compare", "filter", "write_component"],
            id="one-year-aggregates-across-the-role-that-passes",
        ),
        pytest.param(
            replace(FLOW, roles=(DONORS, replace(ONE_RECIPIENT, mixed_place_levels=None))),
            [
                "rank()",
                "growth()",
                "aggregate",
                "compare",
                "share_of",
                "filter",
                "write_component",
            ],
            id="one-place-passes-any-level",
        ),
        pytest.param(
            replace(
                FLOW,
                roles=(DONORS, replace(RECIPIENTS, mixed_place_levels=True)),
                rows=FULL_GRID,
            ),
            ["growth()", "aggregate", "compare", "filter", "write_component"],
            id="two-plural-roles-with-a-mixed-one-no-rank",
        ),
        pytest.param(
            replace(FLOW, frame_ref=OPS, composed_unit=True),
            ["growth()", "compare", "filter", "write_component"],
            id="quotient-blocks-sums-and-share",
        ),
        pytest.param(
            replace(FLOW, composed_unit=None),
            ["growth()", "compare", "filter", "write_component"],
            id="unknown-unit-kind-blocks-sums",
        ),
        pytest.param(
            replace(FLOW, frame_ref=OPS, ordinal=True),
            ["growth()", "compare", "filter", "write_component"],
            id="rank-positions-block-rank-aggregate-share",
        ),
        pytest.param(
            replace(FLOW, frame_ref=OPS, dimensionless=True),
            ["rank()", "growth()", "compare", "filter", "write_component"],
            id="shares-block-aggregate-and-share",
        ),
        pytest.param(
            replace(FLOW, frame_ref=OPS, dimensionless=True, roles=(DONORS, RECIPIENTS)),
            ["growth()", "compare", "rank", "filter", "write_component"],
            id="shares-by-donor-and-recipient-rank-named",
        ),
        pytest.param(
            replace(
                FLOW,
                dimensionless=True,
                roles=(DONORS, RoleFacts(column="sector", count=None, mixed_place_levels=False)),
            ),
            ["compare", "filter", "write_component"],
            id="shares-with-partial-count-no-rank-or-growth",
        ),
        pytest.param(
            replace(FLOW, dimensionless=None),
            ["rank()", "growth()", "compare", "filter", "write_component"],
            id="unknown-shares-block-like-shares",
        ),
        pytest.param(
            replace(FLOW, frame_ref=OPS, additive=False),
            ["rank()", "growth()", "compare", "filter", "write_component"],
            id="means-block-aggregate-and-share",
        ),
        pytest.param(
            replace(FLOW, additive=None),
            ["rank()", "growth()", "compare", "filter", "write_component"],
            id="unknown-additivity-blocks-like-means",
        ),
        pytest.param(
            replace(FLOW, facets_uniform=False),
            ["compare", "filter", "write_component"],
            id="two-facets-block-unit-verbs",
        ),
        pytest.param(
            replace(FLOW, facets_uniform=None),
            ["compare", "filter", "write_component"],
            id="unknown-facets-block-unit-verbs",
        ),
        pytest.param(
            replace(FLOW, ordinal=None),
            ["growth()", "compare", "filter", "write_component"],
            id="unknown-ordinal-blocks-like-rank-positions",
        ),
        pytest.param(
            replace(FLOW, roles=(DONORS, RECIPIENTS)),
            [
                "growth()",
                "aggregate",
                "compare",
                "rank",
                "share_of",
                "filter",
                "write_component",
            ],
            id="two-plural-roles-rank-named",
        ),
        pytest.param(
            replace(FLOW, unit_count=2),
            ["compare", "filter", "write_component"],
            id="two-units-block-unit-verbs",
        ),
        pytest.param(
            replace(FLOW, stat_var_count=3),
            ["compare", "filter", "write_component"],
            id="several-stat-vars-block-unit-verbs",
        ),
        pytest.param(
            replace(FLOW, stat_var_count=None),
            ["compare", "filter", "write_component"],
            id="unknown-stat-vars-block-unit-verbs",
        ),
        pytest.param(
            replace(FLOW, unit_count=None),
            ["compare", "filter", "write_component"],
            id="unknown-units-block-unit-verbs",
        ),
        pytest.param(
            replace(FLOW, frame_ref=OPS, first_year=None, last_year=None),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="span-rows-no-rank-or-growth",
        ),
        pytest.param(
            replace(FLOW, first_year="2015-01", last_year="2022-12"),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="month-grain-no-year-window",
        ),
        pytest.param(
            replace(FLOW, first_year="²⁰¹⁵", last_year="²⁰²²"),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="superscript-digits-no-year-window",
        ),
        pytest.param(
            replace(FLOW, first_year="٢٠١٥", last_year="٢٠٢٢"),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="arabic-indic-digits-no-year-window",
        ),
        pytest.param(
            replace(
                FLOW,
                roles=(DONORS, RoleFacts(column="sector", count=None, mixed_place_levels=False)),
            ),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="partial-count-blocks-rank-and-growth",
        ),
    ],
)
def test_valid_moves(facts: FrameFacts, expected: list[str]) -> None:
    assert verbs(facts) == expected


def test_each_complete_call_renders_sendable_arguments() -> None:
    rendered = {m.verb: m.render() for m in valid_moves(FLOW)}

    assert rendered["rank"] == (
        f'rank(frame_ref={SPEC_JSON}, rank_by=["financingProvider"], aggregation="sum", '
        'window_start="2022", window_end="2022", limit=10)'
    )
    assert rendered["growth"] == (
        f'growth(frame_ref={SPEC_JSON}, window_start="2015", window_end="2022", '
        'entity_by=["financingProvider"])'
    )
    assert rendered["write_component"] == "write_component"


@pytest.mark.parametrize(
    "facts",
    [
        pytest.param(FLOW, id="many-years"),
        pytest.param(replace(FLOW, first_year="2022", period_count=1), id="one-year"),
        pytest.param(replace(FLOW, roles=(DONORS, RECIPIENTS)), id="two-plural-roles"),
        pytest.param(replace(FLOW, roles=(ONE_RECIPIENT,)), id="one-series"),
        pytest.param(replace(FLOW, frame_ref=OPS), id="derived-frame"),
    ],
)
def test_aggregate_is_never_a_complete_call(facts: FrameFacts) -> None:
    aggregates = [m for m in valid_moves(facts) if m.verb == "aggregate"]

    assert aggregates
    assert not any(m.complete for m in aggregates)


@pytest.mark.parametrize(
    ("extra_roles", "rank_complete"),
    [
        pytest.param((), True, id="countries-alone"),
        pytest.param(
            (RoleFacts(column="sector", count=2, mixed_place_levels=False),),
            False,
            id="a-second-plural-role",
        ),
    ],
)
def test_per_capita_over_three_countries_and_four_years_sums_nothing(
    extra_roles: tuple[RoleFacts, ...], rank_complete: bool
) -> None:
    countries = RoleFacts(column="financingProvider", count=3, mixed_place_levels=False)
    facts = replace(
        FLOW,
        rows=12,
        roles=(countries, *extra_roles),
        first_year="2020",
        last_year="2023",
        period_count=4,
    )

    moves = valid_moves(facts)

    assert not [m for m in moves if m.verb == "aggregate" and m.complete]
    assert "aggregate" in [m.verb for m in moves]
    assert any(m.verb == "rank" and m.complete for m in moves) is rank_complete


@pytest.mark.parametrize(
    ("ends", "growth"),
    [
        (EVERY_YEAR, "complete"),
        (frozenset({"2015", "2016"}), "named"),
        (None, "named"),
    ],
    ids=["an-entity-spans-the-window", "no-entity-reaches-the-last-year", "unknown"],
)
def test_a_complete_growth_needs_an_entity_at_both_ends(
    ends: frozenset[str] | None, growth: str
) -> None:
    # Donor A in 2015 and donor B in 2022 make a frame of 2015 to 2022 in which no
    # donor grows from one end to the other.
    [move] = [m for m in valid_moves(replace(FLOW, growth_end_years=ends)) if m.verb == "growth"]
    assert ("complete" if move.complete else "named") == growth


@pytest.mark.parametrize(
    ("facts", "change"),
    [
        pytest.param(FLOW, None, id="measured-values-default-relative"),
        pytest.param(replace(FLOW, ordinal=True), "absolute", id="rank-positions"),
        pytest.param(replace(FLOW, dimensionless=True), "absolute", id="shares"),
        pytest.param(replace(FLOW, dimensionless=None), "absolute", id="unknown-shares"),
    ],
)
def test_growth_change_mode(facts: FrameFacts, change: str | None) -> None:
    growth = next(m for m in valid_moves(facts) if m.verb == "growth")

    assert growth.arguments is not None
    assert growth.arguments.get("change") == change


def test_tier_one_line_names_write_component_after_the_calls() -> None:
    line = tier_one_line(valid_moves(FLOW))

    assert line is not None
    assert "\n" not in line
    assert line.startswith(NEXT_LINE_PREFIX)
    parts = line.removeprefix(NEXT_LINE_PREFIX).split(" · ")
    assert [p.split("(", 1)[0] for p in parts[:2]] == ["rank", "growth"]
    assert parts[2:] == ["also: aggregate, compare, share_of, filter, write_component"]


def test_tier_one_line_renders_at_most_three_calls() -> None:
    moves = [Move(verb, {"frame_ref": SPEC.model_dump()}) for verb in ("a", "b", "c", "d")]

    assert tier_one_line([Move("e"), *moves]) == (
        f"Next: a(frame_ref={SPEC_JSON}) · b(frame_ref={SPEC_JSON}) · "
        f"c(frame_ref={SPEC_JSON}) · also: e, d"
    )


def test_tier_one_line_without_complete_calls_names_every_move() -> None:
    moves = valid_moves(replace(FLOW, unit_count=2))

    assert tier_one_line(moves) == "Next: compare, filter, write_component"


def test_tier_one_line_of_no_moves_is_none() -> None:
    assert tier_one_line(()) is None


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
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self))


def scored(scores: dict[str, float]) -> Callable[[dict[str, Any]], httpx2.Response]:
    def answer(body: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={"answers": {verb: {"noul": scores.get(verb, 0.0)} for verb in body["questions"]}},
        )

    return answer


MOVES = valid_moves(FLOW)
TIER_ONE = tier_one_line(MOVES)
BODY = "Retrieved ODA from 30 donors to Kenya, 2015-2022."


async def test_jev_order_replaces_tier_one(caplog: pytest.LogCaptureFixture) -> None:
    jev = Jev(scored({"filter": 0.9, "growth": 0.8, "share_of": 0.7, "aggregate": 0.2}))
    goal = "  How did US aid to Kenya change since 2015?  "

    with caplog.at_level(logging.INFO, logger="common.next_moves"):
        line = await next_line(
            MOVES, goal=goal, body=BODY, tool="get_data", client=jev.client(), settings=KEY
        )

    assert line is not None
    parts = line.removeprefix(NEXT_LINE_PREFIX).split(" · ")
    assert [p.split("(", 1)[0] for p in parts[:2]] == ["growth", "rank"]
    assert parts[2] == "also: filter, share_of, aggregate, compare, write_component"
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


def _not_a_number(request: httpx2.Request) -> httpx2.Response:
    questions = json.loads(request.content)["questions"]
    return httpx2.Response(200, json={"answers": {v: {"noul": "NaN"} for v in questions}})


def _not_json(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, content=b"<html>")


@pytest.mark.parametrize(
    ("transport", "fallback", "status"),
    [
        (httpx2.MockTransport(_slow_answer), "timeout", None),
        (httpx2.MockTransport(_read_timeout), "timeout", None),
        (httpx2.MockTransport(_server_error), "error", 503),
        (httpx2.MockTransport(_refused), "error", None),
        (httpx2.MockTransport(_missing_score), "malformed", None),
        (httpx2.MockTransport(_not_a_number), "malformed", None),
        (httpx2.MockTransport(_not_json), "malformed", None),
    ],
)
async def test_jev_failure_gives_tier_one(
    transport: httpx2.MockTransport,
    fallback: str,
    status: int | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = httpx2.AsyncClient(transport=transport)

    with caplog.at_level(logging.INFO, logger="common.next_moves"):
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

    with caplog.at_level(logging.INFO, logger="common.next_moves"):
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
    answer_within = next_moves._answer_within

    async def waiting(exchange: Any, wait: float) -> dict[str, float]:
        waits.append(wait)
        return await answer_within(exchange, wait)

    def answer(request: httpx2.Request) -> httpx2.Response:
        timeouts.append(request.extensions["timeout"])
        return scored({})(json.loads(request.content))

    monkeypatch.setattr(next_moves, "_answer_within", waiting)
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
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
    assert "join" not in next_moves._DESCRIPTIONS
    assert "join" not in next_moves._CATALOGUE
    assert not hasattr(FLOW, "second_frame")


async def test_no_moves_render_no_line_and_log_none(caplog: pytest.LogCaptureFixture) -> None:
    jev = Jev(scored({}))

    with caplog.at_level(logging.INFO, logger="common.next_moves"):
        line = await next_line(
            (), goal="top donors", body=BODY, tool="get_data", client=jev.client(), settings=KEY
        )

    assert line is None
    assert jev.requests == []
    assert [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG] == []


async def test_over_long_goal_reaches_jev_cut() -> None:
    jev = Jev(scored({}))

    await next_line(
        MOVES, goal="y" * 1000, body=BODY, tool="get_data", client=jev.client(), settings=KEY
    )

    [request] = jev.requests
    assert request["state"]["user_question"] == "y" * GOAL_MAX_CHARS


def test_key_reads_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DFO_JEV_API_KEY", "from-env")

    key = JevSettings().dfo_jev_api_key

    assert key is not None
    assert key.get_secret_value() == "from-env"


@pytest.mark.parametrize("fact", sorted(MEASURED))
def test_every_guarding_fact_must_be_stated(fact: str) -> None:
    stated = {name: value for name, value in MEASURED.items() if name != fact}

    with pytest.raises(TypeError, match=fact):
        cast(Any, FrameFacts)(frame_ref=SPEC, rows=1, **stated)


async def test_the_jev_line_logs_the_time_spent_connecting(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr(next_moves, "_clock", lambda: now[0])

    async def connecting(request: httpx2.Request) -> httpx2.Response:
        trace = request.extensions["trace"]
        await trace("connection.connect_tcp.started", {})
        now[0] += 0.02
        await trace("connection.start_tls.complete", {})
        return scored({})(json.loads(request.content))

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(connecting))
    with caplog.at_level(logging.INFO, logger="common.next_moves"):
        await next_line(
            MOVES, goal="top donors", body=BODY, tool="rank", client=client, settings=KEY
        )

    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    connect_ms = getattr(record, JSON_FIELDS)["connect_ms"]
    assert connect_ms == 20.0


async def test_the_shared_client_keeps_idle_connections_and_closes() -> None:
    client = await next_moves._shared_client()
    assert client._transport._pool._keepalive_expiry == JEV_KEEPALIVE_S

    await next_moves.aclose_jev_client()

    assert client.is_closed
    assert await next_moves._shared_client() is not client
    await next_moves.aclose_jev_client()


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
    monkeypatch.setattr(next_moves, "JEV_URL", f"http://127.0.0.1:{port}/v1/systemone")
    async with httpx2.AsyncClient() as client:
        with caplog.at_level(logging.INFO, logger="common.next_moves"):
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
                await asyncio.gather(*next_moves._exchanges)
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
    assert not next_moves._exchanges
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

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(held))
    with caplog.at_level(logging.INFO, logger="common.next_moves"):
        pending = [
            await start_next_line(
                MOVES, goal="top donors", body=BODY, tool="rank", client=client, settings=KEY
            )
            for _ in range(100)
        ]
        in_flight = len(next_moves._exchanges)
        await asyncio.wait_for(at_cap.wait(), 5)
        released.set()
        await asyncio.gather(*(line.line() for line in pending))
        await asyncio.gather(*next_moves._exchanges)

    fallbacks = [
        getattr(r, JSON_FIELDS)["fallback"]
        for r in caplog.records
        if r.getMessage() == NEXT_LINE_LOG
    ]
    assert in_flight == most == JEV_MAX_IN_FLIGHT
    assert fallbacks.count("in_flight_cap") == 100 - JEV_MAX_IN_FLIGHT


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
            client = await next_moves._shared_client()
            assert next_moves._clients[loop][0] is client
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


def test_the_longest_line_fits_the_budget() -> None:
    # The longest role names render longest. `growth` takes change="absolute" only on
    # shares or rank positions, so the shares frame is the one that renders it.
    names = sorted(TYPED_ROLES, key=len, reverse=True)
    roles = tuple(
        RoleFacts(column=name, count=count, mixed_place_levels=False)
        for name, count in zip(names, (30, 1, 1), strict=True)
    )
    measured = FrameFacts(
        frame_ref=SPEC,
        rows=30 * 8,
        roles=roles,
        first_year="2015",
        last_year="2022",
        growth_end_years=EVERY_YEAR,
        period_count=8,
        **MEASURED,
    )
    shares = replace(measured, frame_ref=OPS, dimensionless=True)
    lines = {
        name: tier_one_line(valid_moves(facts)) or ""
        for name, facts in (("measured", measured), ("shares", shares))
    }

    assert lines["measured"].endswith("also: aggregate, compare, share_of, filter, write_component")
    assert '"change":' not in lines["measured"]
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
    monkeypatch.setattr(next_moves, "_clock", lambda: now[0])

    async def quick(request: httpx2.Request) -> httpx2.Response:
        now[0] += 0.02
        return scored({})(json.loads(request.content))

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(quick))
    with caplog.at_level(logging.INFO, logger="common.next_moves"):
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
    monkeypatch.setattr(next_moves, "JEV_EXCHANGE_LIMIT_S", 0.05)

    async def trickle(request: httpx2.Request) -> httpx2.Response:
        await asyncio.Event().wait()  # an answer that never finishes
        return scored({})(json.loads(request.content))

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(trickle))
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
    monkeypatch.setattr(next_moves, "_clock", lambda: now[0])

    async def answer(request: httpx2.Request) -> httpx2.Response:
        now[0] = 100.5  # after the 0.25 s wait
        return scored({MOVES[-1].verb: 1.0})(json.loads(request.content))

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    with caplog.at_level(logging.INFO, logger="common.next_moves"):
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
