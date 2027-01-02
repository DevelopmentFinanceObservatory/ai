"""`common.moves.rules` and `common.moves.jev`: which moves a frame admits, how the `Next:` line renders them,
and how Jev's order replaces the tier-one order or falls back to it. Jev is reached
through `httpx2.MockTransport`, or a local server where a test needs real
connections."""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import json
import logging
import re
import threading
import weakref
from collections.abc import Callable
from dataclasses import asdict, replace
from typing import Any, cast

import httpx2
import pytest
from common.apis.move_facts import MoveFacts
from common.materialisation.frame_ref import FrameRef
from common.mcp.meta_keys import MOVES_META_KEY
from common.moves import jev as jev_
from common.moves import rules as next_moves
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
from dfo_analysis_engine.run import calls as engine_calls
from dfo_analysis_engine.run import checked_calls
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES
from dfo_frame_grammar import Frame
from testkit.stub_transport import StubTransport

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

DONORS = "financingProvider"
RECIPIENTS = "financingRecipient"
# The refusal codes the engine states for the checks these frames fail.
MIXED = "place_levels_mixed"
COMPOSED = "composed_unit_sum_unsupported"
ORDINAL = "derived_input_ordinal"
FACETS = "facet_heterogeneous"


def rank_call(role: str, *, through: str = "2022", code: str | None = None) -> dict[str, Any]:
    """The `rank` the engine states for `role`, over the year `through`."""
    return {
        "verb": "rank",
        "arguments": {
            "rank_by": [role],
            "aggregation": "sum",
            "window_start": through,
            "window_end": through,
        },
        "code": code,
    }


def growth_call(
    *roles: str,
    change: str = "relative",
    first: str = "2015",
    through: str = "2022",
    code: str | None = None,
) -> dict[str, Any]:
    """The `growth` the engine states from `first` to `through` over `roles`."""
    return {
        "verb": "growth",
        "arguments": {
            "window_start": first,
            "window_end": through,
            "entity_by": list(roles),
            "change": change,
        },
        "code": code,
    }


def role(column: str, count: int, sum_over: str | None = None) -> dict[str, Any]:
    return {"column": column, "count": count, "sum_over": sum_over}


# The move facts the engine states over thirty donors to one recipient, 2015 to 2022,
# every year complete: one measured StatVar in one unit and one facet. Every family of
# move fits.
FLOW_FACTS: dict[str, Any] = {
    "version": 2,
    "rows": 240,
    "periods": {"count": 8, "first": "2015", "last": "2022", "complete_through": "2022"},
    "units": 1,
    "stat_vars": 1,
    "facets_uniform": True,
    "additive_across_entities": True,
    "dimensionless": False,
    "ordinal": False,
    "composed_unit": False,
    "summed_read": None,
    "sum_all": None,
    "roles": [role(DONORS, 30), role(RECIPIENTS, 1)],
    "calls": [rank_call(DONORS), rank_call(RECIPIENTS), growth_call(DONORS)],
}


def flow(**changes: Any) -> FrameFacts:
    """`FLOW_FACTS` with `changes`, as the facts of a frame of 240 rows under `SPEC`."""
    return FrameFacts(
        frame_ref=SPEC, rows=240, move_facts=MoveFacts.model_validate(FLOW_FACTS | changes)
    )


FLOW = flow()
KEY = JevSettings(dfo_jev_api_key="test-key")
NO_KEY = JevSettings(dfo_jev_api_key=None)


def verbs(facts: FrameFacts) -> list[str]:
    """Each move as its verb, with `()` after a complete call."""
    return [f"{m.verb}()" if m.complete else m.verb for m in valid_moves(facts)]


# One year of 2022 alone, so no growth spans it and nothing aggregates across periods.
ONE_YEAR = {"count": 1, "first": "2022", "last": "2022", "complete_through": "2022"}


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
            FrameFacts(frame_ref=SPEC, rows=240, move_facts=None),
            ["filter", "write_component"],
            id="no-move-facts-rows-only",
        ),
        pytest.param(replace(FLOW, rows=0), [], id="no-rows-no-moves"),
        pytest.param(
            flow(periods=ONE_YEAR, calls=[rank_call(DONORS), rank_call(RECIPIENTS)]),
            ["rank()", "aggregate", "compare", "share_of", "filter", "write_component"],
            id="one-year-no-growth",
        ),
        pytest.param(
            flow(roles=[role(RECIPIENTS, 1)], calls=[rank_call(RECIPIENTS), growth_call()]),
            ["growth()", "aggregate", "compare", "share_of", "filter", "write_component"],
            id="one-series-no-rank",
        ),
        # 2023 and 2024 are partial and 2022 the first year, so the engine states no
        # growth, yet the three periods still aggregate and compare.
        pytest.param(
            flow(
                roles=[role(RECIPIENTS, 1)],
                periods={"count": 3, "first": "2022", "last": "2024", "complete_through": "2022"},
                calls=[rank_call(RECIPIENTS)],
            ),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="incomplete-periods-compare-but-do-not-grow",
        ),
        # No complete period: the engine states no calls.
        pytest.param(
            flow(periods=FLOW_FACTS["periods"] | {"complete_through": None}, calls=[]),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="no-complete-period-no-calls",
        ),
        # Facts of the earlier form state no version, so no call they hold is copied.
        pytest.param(
            flow(version=None),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="earlier-form-states-no-calls",
        ),
        pytest.param(
            flow(roles=[role(RECIPIENTS, 1)], periods=ONE_YEAR, calls=[rank_call(RECIPIENTS)]),
            ["share_of", "filter", "write_component"],
            id="one-value-no-compare",
        ),
        # Donors at several place levels: the engine refuses the rank and every sum that
        # pools them.
        pytest.param(
            flow(
                sum_all=MIXED,
                roles=[role(DONORS, 30), role(RECIPIENTS, 1, MIXED)],
                calls=[rank_call(DONORS, code=MIXED), rank_call(RECIPIENTS), growth_call(DONORS)],
            ),
            ["growth()", "aggregate", "compare", "filter", "write_component"],
            id="mixed-levels-block-rank-and-share",
        ),
        # One year leaves nothing to aggregate across but the mixed role.
        pytest.param(
            flow(
                periods=ONE_YEAR,
                sum_all=MIXED,
                roles=[role(DONORS, 30), role(RECIPIENTS, 1, MIXED)],
                calls=[rank_call(DONORS, code=MIXED), rank_call(RECIPIENTS)],
            ),
            ["compare", "filter", "write_component"],
            id="mixed-levels-in-one-year-block-aggregate",
        ),
        # Recipients at several levels: grouped by them, the sum pools the donors alone.
        pytest.param(
            flow(
                periods=ONE_YEAR,
                sum_all=MIXED,
                roles=[role(DONORS, 30, MIXED), role(RECIPIENTS, 12)],
                calls=[rank_call(DONORS, code=MIXED), rank_call(RECIPIENTS, code=MIXED)],
            ),
            ["aggregate", "compare", "filter", "write_component"],
            id="one-year-aggregates-across-the-role-that-passes",
        ),
        pytest.param(
            flow(
                roles=[role(DONORS, 30), role(RECIPIENTS, 12)],
                calls=[rank_call(DONORS), rank_call(RECIPIENTS), growth_call(DONORS, RECIPIENTS)],
            ),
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
            flow(
                composed_unit=True,
                sum_all=COMPOSED,
                roles=[role(DONORS, 30, COMPOSED), role(RECIPIENTS, 1, COMPOSED)],
                calls=[
                    rank_call(DONORS, code=COMPOSED),
                    rank_call(RECIPIENTS, code=COMPOSED),
                    growth_call(DONORS),
                ],
            ),
            ["growth()", "compare", "filter", "write_component"],
            id="quotient-blocks-sums-and-share",
        ),
        pytest.param(
            flow(
                ordinal=True,
                additive_across_entities=False,
                sum_all=ORDINAL,
                roles=[role(DONORS, 30, ORDINAL), role(RECIPIENTS, 1, ORDINAL)],
                calls=[
                    rank_call(DONORS, code=ORDINAL),
                    rank_call(RECIPIENTS, code=ORDINAL),
                    growth_call(DONORS, change="absolute"),
                ],
            ),
            ["growth()", "compare", "filter", "write_component"],
            id="rank-positions-block-rank-aggregate-share",
        ),
        pytest.param(
            flow(
                dimensionless=True,
                additive_across_entities=False,
                calls=[
                    rank_call(DONORS),
                    rank_call(RECIPIENTS),
                    growth_call(DONORS, change="absolute"),
                ],
            ),
            ["rank()", "growth()", "compare", "filter", "write_component"],
            id="shares-block-aggregate-and-share",
        ),
        pytest.param(
            flow(dimensionless=None),
            ["rank()", "growth()", "compare", "filter", "write_component"],
            id="unknown-shares-block-like-shares",
        ),
        pytest.param(
            flow(additive_across_entities=False),
            ["rank()", "growth()", "compare", "filter", "write_component"],
            id="means-block-aggregate-and-share",
        ),
        pytest.param(
            flow(additive_across_entities=None),
            ["rank()", "growth()", "compare", "filter", "write_component"],
            id="unknown-additivity-blocks-like-means",
        ),
        pytest.param(
            flow(
                facets_uniform=False,
                calls=[
                    rank_call(DONORS, code=FACETS),
                    rank_call(RECIPIENTS, code=FACETS),
                    growth_call(DONORS, code=FACETS),
                ],
            ),
            ["compare", "filter", "write_component"],
            id="two-facets-block-unit-verbs",
        ),
        # The engine runs the rank over several StatVars, yet it would sum them per donor.
        pytest.param(
            flow(stat_vars=3),
            ["growth()", "compare", "rank", "filter", "write_component"],
            id="several-stat-vars-rank-named",
        ),
        pytest.param(
            flow(units=None),
            ["growth()", "compare", "rank", "filter", "write_component"],
            id="unknown-units-block-the-sums",
        ),
        # Role entries outside the contract leave every role count unknown.
        pytest.param(
            flow(roles=[{"column": DONORS}]),
            ["growth()", "aggregate", "compare", "rank", "share_of", "filter", "write_component"],
            id="unknown-roles-rank-named",
        ),
        # Past the engine's cap the facts state no calls and leave every sum unchecked:
        # the sums and compare are named from the roles and the measure alone.
        pytest.param(
            flow(checked=False, periods=ONE_YEAR, calls=[]),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="unchecked-facts-name-the-sums",
        ),
        # Unchecked facts' null sum codes are no verdict, and any call they state is
        # copied nowhere.
        pytest.param(
            flow(checked=False, sum_all=None, roles=[role(DONORS, 30, None)]),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="unchecked-facts-copy-no-call",
        ),
        pytest.param(
            flow(checked="maybe"),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="checked-outside-the-contract-reads-as-unchecked",
        ),
        # `rank_by` states one column as a string, or several, and ranks a plural role
        # when any column is one.
        pytest.param(
            flow(
                calls=[
                    rank_call(DONORS)
                    | {"arguments": rank_call(DONORS)["arguments"] | {"rank_by": DONORS}}
                ]
            ),
            ["rank()", "aggregate", "compare", "share_of", "filter", "write_component"],
            id="a-bare-string-rank-by-ranks-its-plural-role",
        ),
        pytest.param(
            flow(
                roles=[role(DONORS, 30), role(RECIPIENTS, 5)],
                calls=[
                    rank_call(DONORS)
                    | {
                        "arguments": rank_call(DONORS)["arguments"]
                        | {"rank_by": [RECIPIENTS, DONORS]}
                    }
                ],
            ),
            ["aggregate", "compare", "rank", "share_of", "filter", "write_component"],
            id="a-two-column-rank-by-over-two-plural-roles-is-named",
        ),
        pytest.param(
            flow(
                roles=[role(DONORS, 30), role(RECIPIENTS, 1)],
                calls=[
                    rank_call(DONORS)
                    | {
                        "arguments": rank_call(DONORS)["arguments"]
                        | {"rank_by": [RECIPIENTS, DONORS]}
                    }
                ],
            ),
            ["rank()", "aggregate", "compare", "share_of", "filter", "write_component"],
            id="a-two-column-rank-by-with-one-plural-column-is-plural",
        ),
        pytest.param(
            flow(sum_all=7),
            ["rank()", "growth()", "aggregate", "compare", "filter", "write_component"],
            id="unread-sum-code-reads-as-refused",
        ),
        pytest.param(
            dataclasses.replace(FLOW, summarised=True),
            ["aggregate", "compare", "share_of", "filter", "write_component"],
            id="a-summarised-frame-leaves-out-the-last-year-rank-and-whole-window-growth",
        ),
        pytest.param(
            dataclasses.replace(
                flow(calls=[rank_call(DONORS, through="2020"), growth_call(DONORS, first="2018")]),
                summarised=True,
            ),
            ["rank()", "growth()", "aggregate", "compare", "share_of", "filter", "write_component"],
            id="a-summarised-frame-keeps-calls-over-other-periods",
        ),
        pytest.param(
            dataclasses.replace(FLOW, kept_by_limit=True),
            ["rank()", "growth()", "compare", "filter", "write_component"],
            id="a-frame-kept-by-a-limit-neither-sums-nor-shares",
        ),
        pytest.param(dataclasses.replace(FLOW, rows=1), [], id="a-one-row-frame-has-no-moves"),
    ],
)
def test_valid_moves(facts: FrameFacts, expected: list[str]) -> None:
    assert verbs(facts) == expected


def test_each_complete_call_renders_the_stated_arguments() -> None:
    rendered = {m.verb: m.render() for m in valid_moves(FLOW)}

    assert rendered["rank"] == (
        f'rank(frame_ref={SPEC_JSON}, rank_by=["financingProvider"], aggregation="sum", '
        'window_start="2022", window_end="2022", limit=10)'
    )
    assert rendered["growth"] == (
        f'growth(frame_ref={SPEC_JSON}, window_start="2015", window_end="2022", '
        'entity_by=["financingProvider"], change="relative")'
    )
    assert rendered["write_component"] == "write_component"


def test_a_complete_rank_keeps_no_more_than_its_role_holds() -> None:
    (rank,) = [
        m
        for m in valid_moves(flow(roles=[role(DONORS, 4), role(RECIPIENTS, 1)]))
        if m.verb == "rank"
    ]

    assert rank.arguments is not None
    assert rank.arguments["limit"] == 4


@pytest.mark.parametrize(
    ("changes", "copied"),
    [
        pytest.param(
            {"calls": [rank_call(DONORS), growth_call(DONORS)]}, ["rank", "growth"], id="both-run"
        ),
        pytest.param(
            {"calls": [rank_call(DONORS), growth_call(DONORS, code="insufficient_overlap")]},
            ["rank"],
            id="a-refused-growth-is-left-out",
        ),
        pytest.param(
            {
                "calls": [
                    {"verb": "rank", "arguments": {"rank_by": 3}, "code": None},
                    growth_call(DONORS),
                ]
            },
            ["growth"],
            id="an-entry-outside-the-contract-is-dropped",
        ),
        pytest.param(
            {
                "roles": "outside-the-contract",
                "calls": [
                    {"verb": "rank", "arguments": {"rank_by": 3}, "code": None},
                    growth_call(DONORS),
                ],
            },
            ["growth"],
            id="an-entry-outside-the-contract-is-dropped-whatever-the-roles-say",
        ),
        pytest.param(
            {"calls": [{"verb": "join", "arguments": {}, "code": None}, rank_call(DONORS)]},
            ["rank"],
            id="an-unknown-verb-is-dropped",
        ),
        pytest.param({"calls": "not-a-list"}, [], id="calls-outside-the-contract"),
    ],
)
def test_only_stated_calls_that_run_are_copied(
    changes: dict[str, object], copied: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="common.apis.move_facts"):
        moves = valid_moves(flow(**changes))

    assert [m.verb for m in moves if m.complete] == copied
    # A dropped rank is not named either, so `rank` appears only as a complete call.
    assert all(m.complete for m in moves if m.verb == "rank")


def test_a_stated_rank_reads_json_scalar_arguments_and_prints_them_as_json() -> None:
    stated = rank_call(DONORS)
    stated["arguments"] = stated["arguments"] | {"per_period": True, "limit": 5, "note": "x"}

    [rank] = [m for m in valid_moves(flow(calls=[stated])) if m.verb == "rank"]

    assert rank.render().endswith('per_period=true, limit=10, note="x")')


def test_a_call_of_a_verb_the_line_does_not_read_is_skipped_without_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    aggregate = {"verb": "aggregate", "arguments": {"group_by": ["time_period"]}, "code": None}
    with caplog.at_level(logging.WARNING, logger="common.apis.move_facts"):
        moves = valid_moves(flow(calls=[aggregate, rank_call(DONORS)]))

    assert not caplog.records
    assert [m.verb for m in moves if m.complete] == ["rank"]
    assert "aggregate(" not in "".join(m.render() for m in moves)


def test_a_series_from_zero_is_stated_an_absolute_growth_the_engine_runs() -> None:
    # Kenya receives 0 then 8 and Ethiopia 0 then 5, with 2024 partly reported: a
    # relative change has no base, so the engine states the absolute one it computes.
    rows = [
        {
            "stat_var": "dcid:X",
            "financingRecipient": recipient,
            "time_period": year,
            "value": float(value),
            "unit": "dcid:USDollar",
        }
        for recipient, values in (("dcid:KEN", (0, 2, 8, 9)), ("dcid:ETH", (0, 1, 5, 6)))
        for year, value in zip(("2021", "2022", "2023", "2024"), values, strict=True)
    ]
    frame = Frame.build(role_keys=["financingRecipient"], rows=rows)
    stated = checked_calls.move_facts(
        frame, partial_periods=["2024"], dimensionless=False, additive_across_entities=True
    )
    facts = FrameFacts(
        frame_ref=SPEC,
        rows=frame.num_rows,
        move_facts=MoveFacts.model_validate(json.loads(json.dumps(asdict(stated)))),
    )

    [growth] = [m for m in valid_moves(facts) if m.verb == "growth"]

    assert growth.complete
    rendered = growth.render()
    assert rendered == (
        f'growth(frame_ref={SPEC_JSON}, window_start="2021", window_end="2023", '
        'entity_by=["financingRecipient"], change="absolute")'
    )
    # The call as written runs: each argument parsed back from its compact JSON.
    arguments = {
        name: json.loads(value)
        for name, value in re.findall(r'(\w+)=("[^"]*"|\[[^\]]*\]|\{[^}]*\})', rendered)
    }
    op_spec = engine_calls.build_op_spec({"verb": "growth", **arguments})
    admitted = engine_calls.admit(frame, content_version=SPEC.content_version)
    result = checked_calls.call_verb(op_spec, {"frame_ref": admitted})
    kenya = [
        row for row in result.frame.table.to_pylist() if row["financingRecipient"] == "dcid:KEN"
    ]
    assert [row["value"] for row in kenya] == [8.0]


def test_tier_one_line_names_write_component_after_the_calls() -> None:
    line = tier_one_line(valid_moves(FLOW))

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
    moves = valid_moves(flow(facets_uniform=False, calls=[]))

    assert tier_one_line(moves) == "Next: compare, filter, write_component"


def test_tier_one_line_of_no_moves_is_none() -> None:
    assert tier_one_line(()) is None


def _carried(facts: FrameFacts) -> tuple[Move, ...]:
    """The moves `moves_meta` puts in a result's `_meta`, read back after a JSON trip."""
    meta = json.loads(json.dumps(moves_meta(facts)))
    carried = frame_moves(meta)
    assert carried is not None
    return carried.offered()


@pytest.mark.parametrize(
    "facts",
    [
        FLOW,
        flow(facets_uniform=False, calls=[]),
        FrameFacts(frame_ref=SPEC, rows=3, move_facts=None),
    ],
    ids=["calls", "named", "no-facts"],
)
def test_moves_carried_in_meta_render_the_line_valid_moves_renders(facts: FrameFacts) -> None:
    carried = _carried(facts)

    assert carried == valid_moves(facts)
    assert tier_one_line(carried) == tier_one_line(valid_moves(facts))


def test_the_meta_names_the_frame_and_each_operation_with_its_arguments() -> None:
    [rank, growth, *named] = valid_moves(FLOW)
    value = moves_meta(FLOW)[MOVES_META_KEY]

    assert value["frame_ref"] == SPEC.model_dump(mode="json")
    assert value["moves"][:2] == [
        {"op": "rank", "arguments": dict(rank.arguments or {})},
        {"op": "growth", "arguments": dict(growth.arguments or {})},
    ]
    assert value["moves"][2:] == [{"op": move.verb, "arguments": None} for move in named]
    carried = frame_moves(json.loads(json.dumps(moves_meta(FLOW))))
    assert carried is not None
    assert carried.facts == FLOW.move_facts
    unstated = FrameFacts(frame_ref=SPEC, rows=3, move_facts=None)
    assert "facts" not in moves_meta(unstated)[MOVES_META_KEY]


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


MOVES = valid_moves(FLOW)
TIER_ONE = tier_one_line(MOVES)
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
    assert "join" not in next_moves._CATALOGUE
    assert not hasattr(FLOW, "second_frame")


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


def test_move_facts_must_be_stated() -> None:
    # A caller that has none passes `None`, which leaves the rows-only moves.
    with pytest.raises(TypeError, match="move_facts"):
        cast(Any, FrameFacts)(frame_ref=SPEC, rows=1)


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
    measured = flow(
        roles=[role(name, count) for name, count in zip(names, (30, 1, 1), strict=True)],
        calls=[*(rank_call(name) for name in names), growth_call(names[0])],
    )
    shares = replace(
        measured,
        frame_ref=OPS,
        move_facts=MoveFacts.model_validate(
            FLOW_FACTS
            | {
                "dimensionless": True,
                "additive_across_entities": False,
                "roles": [role(name, count) for name, count in zip(names, (30, 1, 1), strict=True)],
                "calls": [
                    *(rank_call(name) for name in names),
                    growth_call(names[0], change="absolute"),
                ],
            }
        ),
    )
    lines = {
        name: tier_one_line(valid_moves(facts)) or ""
        for name, facts in (("measured", measured), ("shares", shares))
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
