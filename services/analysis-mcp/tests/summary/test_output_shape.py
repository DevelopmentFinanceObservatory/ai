"""`output_shape`: the moves a verb's result frame admits, from the move facts its summary
states."""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

import pytest
from analysis_mcp.summary.checks import VerbSummary
from analysis_mcp.summary.output_shape import output_shape
from common.apis.move_facts import MOVE_FACTS_VERSION, MoveFacts
from common.moves.rules import tier_one_line, valid_moves
from dfo_client_contract import rule

from ..support.runner_replay import recorded_replies

_IDENTITY = {
    "engine_version": "0.1.0",
    "frame_grammar_version": "1.0.0",
    "reduction_policy_version": "0.1.0",
}
_SPEC_ID = "ops_" + "a" * 32
_CONTENT_VERSION = "ocv_" + "b" * 32


def _kept(count: int, **fields: Any) -> dict[str, Any]:
    return {
        "total_row_count": count,
        "kept_row_count": count,
        "dropped_row_count": 0,
        "kept_row_summaries": [],
        **fields,
    }


def _wire(*, rows: int = 2, move_facts: object = None) -> dict[str, Any]:
    """A `filter` summary as dfo-apis states it, stating `move_facts` unless `None`."""
    return {
        **({} if move_facts is None else {"move_facts": move_facts}),
        "verb": "filter",
        "spec_id": _SPEC_ID,
        "content_version": _CONTENT_VERSION,
        "frame_content_version": "cv_" + "c" * 32,
        "rows": rows,
        "role_keys": ["donor"],
        "stat_var_count": 1,
        "time": {"kind": "observation"},
        "execution_identity": _IDENTITY,
        "parameters": {},
        "derived": None,
        "result": _kept(rows),
    }


# Two donors over 2020 and 2021, both complete, as the engine states them.
_STATED = {
    "version": 2,
    "rows": 4,
    "periods": {"count": 2, "first": "2020", "last": "2021", "complete_through": "2021"},
    "units": 1,
    "stat_vars": 1,
    "facets_uniform": True,
    "additive_across_entities": True,
    "dimensionless": False,
    "ordinal": False,
    "composed_unit": False,
    "summed_read": None,
    "sum_all": None,
    "roles": [{"column": "donor", "count": 2, "sum_over": None}],
    "calls": [
        {
            "verb": "rank",
            "arguments": {
                "rank_by": ["donor"],
                "aggregation": "sum",
                "window_start": "2021",
                "window_end": "2021",
            },
            "code": None,
        },
        {
            "verb": "growth",
            "arguments": {
                "window_start": "2020",
                "window_end": "2021",
                "entity_by": ["donor"],
                "change": "relative",
            },
            "code": None,
        },
    ],
}


def test_the_line_copies_the_calls_the_summary_states_under_its_frame() -> None:
    summary = VerbSummary.parse(_wire(rows=4, move_facts=_STATED))
    ref = json.dumps(
        {"spec_id": _SPEC_ID, "content_version": _CONTENT_VERSION}, separators=(",", ":")
    )

    # The donor role holds 2 donors, so the rank keeps 2.
    assert tier_one_line(valid_moves(output_shape(summary))) == (
        f'Next: rank(frame_ref={ref}, rank_by=["donor"], aggregation="sum", '
        'window_start="2021", window_end="2021", limit=2) · '
        f'growth(frame_ref={ref}, window_start="2020", window_end="2021", '
        'entity_by=["donor"], change="relative") · '
        "also: aggregate, compare, share_of, filter, write_component"
    )


# Two donors in 2021 alone, as the engine states them: a `rank` by donor over that year.
_ONE_YEAR = {
    **_STATED,
    "rows": 2,
    "periods": {"count": 1, "first": "2021", "last": "2021", "complete_through": "2021"},
    "calls": [_STATED["calls"][0]],
}


def _donor_rows(*values: float) -> list[dict[str, Any]]:
    """One 2021 row per donor, `donor/A` first, holding `values` in that order."""
    return [
        {
            "row_key": [
                ["stat_var", "dcid:Amount"],
                ["donor", f"donor/{chr(ord('A') + index)}"],
                ["time_period", "2021"],
            ],
            "value": value,
            "unit": "USDollar",
        }
        for index, value in enumerate(values)
    ]


def _recorded_rank_wire() -> dict[str, Any]:
    return next(wire for wire in _recorded_summaries() if wire["verb"] == "rank")


@pytest.mark.parametrize(
    ("wire", "ranks"),
    [
        pytest.param(
            lambda: _recorded_rank_wire() | {"move_facts": _ONE_YEAR}, False, id="a-rank-result"
        ),
        pytest.param(
            lambda: (
                _wire(move_facts=_ONE_YEAR)
                | {"result": _kept(2, kept_row_summaries=_donor_rows(30.0, 20.0))}
            ),
            False,
            id="one-year-rows-in-the-ranks-order",
        ),
        pytest.param(
            lambda: (
                _wire(move_facts=_ONE_YEAR)
                | {"result": _kept(2, kept_row_summaries=_donor_rows(20.0, 30.0))}
            ),
            True,
            id="one-year-rows-out-of-order",
        ),
        pytest.param(
            lambda: (
                _wire(rows=4, move_facts=_STATED)
                | {"result": _kept(4, kept_row_summaries=_donor_rows(40.0, 30.0, 20.0, 10.0))}
            ),
            True,
            id="two-years",
        ),
    ],
)
def test_a_result_that_already_is_the_stated_ranking_offers_no_rank(wire: Any, ranks: bool) -> None:
    moves = valid_moves(output_shape(VerbSummary.parse(wire())))

    assert ("rank" in [move.verb for move in moves]) is ranks


def test_a_summary_stating_no_move_facts_offers_only_the_moves_its_rows_allow() -> None:
    facts = output_shape(VerbSummary.parse(_wire()))

    assert facts.move_facts is None
    assert [m.verb for m in valid_moves(facts)] == ["filter", "write_component"]


# Each summary field that only feeds the `Next:` line: a value outside the contract, how
# the parsed summary reads it, and what that reads as.
_LINE_ONLY_FIELDS = {
    "move_facts": (3, lambda summary: summary.move_facts, None),
    "move_facts-periods": (
        {"periods": 3, "additive_across_entities": True},
        lambda summary: summary.move_facts,
        MoveFacts(additive_across_entities=True),
    ),
}


@pytest.mark.parametrize("field", list(_LINE_ONLY_FIELDS))
def test_a_line_only_field_outside_the_contract_reads_as_absent(
    field: str, caplog: pytest.LogCaptureFixture
) -> None:
    malformed, read, absent = _LINE_ONLY_FIELDS[field]
    wire = _wire()
    wire["move_facts"] = malformed

    with caplog.at_level(logging.WARNING):
        parsed = VerbSummary.parse(wire)

    assert read(parsed) == absent
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
    assert [m.verb for m in valid_moves(output_shape(parsed))] == ["filter", "write_component"]


def _recorded_summaries() -> list[dict[str, Any]]:
    return [
        reply["body"]["summary"]
        for reply in recorded_replies().values()
        if isinstance(reply["body"], dict) and "summary" in reply["body"]
    ]


def test_every_recorded_summarys_move_facts_read_whole(caplog: pytest.LogCaptureFixture) -> None:
    # The pinned engine states the facts' current shape, so none reads as malformed.
    stated = [wire for wire in _recorded_summaries() if wire.get("move_facts") is not None]
    assert stated

    with caplog.at_level(logging.WARNING, logger="common.apis.move_facts"):
        facts = [VerbSummary.parse(wire).move_facts for wire in stated]

    assert caplog.records == []
    assert {None if f is None else f.version for f in facts} == {MOVE_FACTS_VERSION}


def test_every_recorded_result_obeys_the_verb_refusals() -> None:
    summaries = [VerbSummary.parse(wire) for wire in _recorded_summaries()]
    assert {s.verb for s in summaries} >= {"growth", "quotient_of", "rank", "join", "filter"}
    for summary in summaries:
        verbs = [move.verb for move in valid_moves(output_shape(summary))]
        if summary.verb == "growth":
            assert "growth" not in verbs
        if summary.verb == "quotient_of":
            assert not {"aggregate", "rank", "share_of"} & set(verbs)
        if summary.verb == "join":
            assert not {"aggregate", "rank", "growth", "share_of"} & set(verbs)


def test_recorded_results_render_the_calls_their_facts_state() -> None:
    # Each complete call is a stated call that runs, sent under the result's frame, a rank
    # with its `limit` added.
    copied = 0
    for summary in (VerbSummary.parse(wire) for wire in _recorded_summaries()):
        stated = summary.move_facts.stated_calls if summary.move_facts is not None else ()
        running = [(call.verb, call.arguments) for call in stated if call.code is None]
        for move in valid_moves(output_shape(summary)):
            if move.arguments is None:
                continue
            arguments = dict(move.arguments)
            assert arguments.pop("frame_ref") == {
                "spec_id": summary.spec_id,
                "content_version": summary.content_version,
            }
            if move.verb == "rank":
                arguments.pop("limit")
            assert (move.verb, arguments) in running
            copied += 1
    assert copied


def _rank_vector(name: str, *, limit: int | None = None, header_only: bool = False) -> Any:
    """spec-kit's `analysis-summary` vector `name`, its limit set to `limit` when given,
    and stated as a header alone when `header_only`."""
    [vector] = [v for v in rule("analysis-summary")["vectors"] if v["name"] == name]
    wire = copy.deepcopy(vector["bounded"])
    if limit is not None:
        wire["parameters"]["limit"] = limit
        wire["bounded"]["limit"] = limit
    if header_only:
        del wire["bounded"]
        wire |= {"detail_omitted": {"code": "summary_over_budget"}, "warnings": []}
    return wire


@pytest.mark.parametrize(
    ("wire", "kept"),
    [
        pytest.param(lambda: _rank_vector("rank-limit"), True, id="limit-keeps-25-of-32"),
        pytest.param(lambda: _rank_vector("rank", limit=40), False, id="limit-past-every-rank"),
        pytest.param(lambda: _rank_vector("rank"), False, id="no-limit"),
        pytest.param(
            lambda: _rank_vector("rank-limit", header_only=True), True, id="header-only-limit"
        ),
    ],
)
def test_a_rank_frame_is_kept_by_limit_only_when_its_limit_left_ranks_out(
    wire: Any, kept: bool
) -> None:
    """A frame a limit cut holds only the top ranks, so a sum or share over it is no
    whole; a limit past every rank keeps the whole frame."""
    assert output_shape(VerbSummary.parse(wire())).kept_by_limit is kept


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({"change": "relative"}, id="stated-relative"),
        pytest.param({}, id="change-unstated"),
    ],
)
def test_a_compare_difference_offers_no_relative_growth(arguments: dict[str, str]) -> None:
    """A relative change of a difference reads a deeper fall as a rise, so the move
    facts of a difference drop a relative `growth`, `growth`'s default included."""
    [vector] = [v for v in rule("analysis-summary")["vectors"] if v["name"] == "compare"]
    wire = copy.deepcopy(vector["bounded"])
    growth = {
        "verb": "growth",
        "arguments": {"window_start": "1990", "window_end": "2019", **arguments},
        "code": None,
    }
    wire["move_facts"]["calls"] = [growth]

    facts = output_shape(VerbSummary.parse(wire)).move_facts

    assert facts is not None
    assert facts.calls == ()
