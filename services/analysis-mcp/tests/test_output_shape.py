"""`output_shape`: the moves each verb's result frame admits, from the facts its summary
states whole."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

import pytest
from analysis_mcp.output_shape import _SHAPES, output_shape
from analysis_mcp.summary import DetailOmitted, ResultFacts, VerbSummary
from common.move_facts import MoveFacts
from common.next_moves import valid_moves
from dfo_client_contract.analysis_summary import OVER_BUDGET_CODE
from paired_frames import recorded_summary

_IDENTITY = {
    "engine_version": "0.1.0",
    "frame_grammar_version": "1.0.0",
    "reduction_policy_version": "0.1.0",
}
_USD = "dcid:USDollar"
_PER_HEAD = {"numerator": "dcid:USDollar", "denominator": "dcid:Count_Person"}
# The parameters each verb's summary must state.
_PARAMETERS = {
    "growth": {"window_start": "2019", "window_end": "2021"},
    "aggregate": {"aggregation": "sum"},
}
_SPAN = {"kind": "interval", "start": "2019", "end": "2021", "contiguous": True}
# A `complete_through` after every period the cases hold, so each of their years counts.
_ALL_COMPLETE = "2030"


def _wire(
    verb: str,
    result: dict[str, Any],
    *,
    rows: int,
    role_keys: tuple[str, ...] = (),
    parameters: dict[str, Any] | None = None,
    derived: dict[str, Any] | None = None,
    time: dict[str, Any] | None = None,
    stat_vars: int = 1,
    complete_through: str | None = _ALL_COMPLETE,
    additive: bool | None = True,
) -> dict[str, Any]:
    """A full summary of `verb` as dfo-apis states it, with move facts stating
    `complete_through` and `additive`, or none when `complete_through` is `None`, as a
    dfo-apis without move facts answers."""
    move_facts = (
        {} if complete_through is None else {"move_facts": _move_facts(complete_through, additive)}
    )
    return {
        **move_facts,
        "verb": verb,
        "spec_id": "ops_" + "a" * 32,
        "content_version": "ocv_" + "b" * 32,
        "frame_content_version": "cv_" + "c" * 32,
        "rows": rows,
        "role_keys": list(role_keys),
        "stat_var_count": stat_vars,
        "time": time or {"kind": "observation"},
        "execution_identity": _IDENTITY,
        "parameters": {**_PARAMETERS.get(verb, {}), **(parameters or {})},
        "derived": derived,
        "result": result,
    }


def _summary(verb: str, result: dict[str, Any], **fields: Any) -> VerbSummary:
    """`_wire`'s summary, parsed."""
    return VerbSummary.parse(_wire(verb, result, **fields))


def _move_facts(complete_through: str | None, additive: bool | None = None) -> dict[str, Any]:
    """Move facts as dfo-apis states them, with the periods' other fields beside."""
    return {
        "rows": 4,
        "additive_across_entities": additive,
        "periods": {
            "count": 2,
            "first": "2020",
            "last": "2021",
            "complete_through": complete_through,
        },
    }


def _two_sided(**fields: Any) -> dict[str, Any]:
    return {
        "stat_var": "dcid:x",
        "numerator_stat_var": "n",
        "denominator_stat_var": "d",
        "numerator_periods": ["2020", "2021"],
        "denominator_periods": ["2020", "2021"],
        "matched_periods": ["2020", "2021"],
        "numerator_coverage_fraction": 1.0,
        "denominator_coverage_fraction": 1.0,
        "unmatched_keys": [],
        "keys_without_shared_period": [],
        "numerator_only_periods": [],
        "denominator_only_periods": [],
        **fields,
    }


def _entry_rank(donor: str, rank: int, period: str) -> dict[str, Any]:
    return {
        "entity_key": [["donor", donor]],
        "value": float(rank),
        "rank": rank,
        "row_count": 1,
        "coverage_fraction": 1.0,
        "time_period": period,
    }


def _rank(
    per_period: bool, ranks: list[dict[str, Any]], periods: list[str], **fields: Any
) -> dict[str, Any]:
    return {
        "resolved_unit": _USD,
        "aggregation": "sum",
        "periods_in_window": periods,
        "overall_coverage_fraction": 1.0,
        "entity_ranks": ranks,
        "per_period": per_period,
        **fields,
    }


def _group(donor: str, year: str | None = None) -> dict[str, Any]:
    key = [["donor", donor]] + ([["time_period", year]] if year else [])
    return {
        "group_key": key,
        "value": 1.0,
        "row_count": 1,
        "time_period_min": year or "2019",
        "time_period_max": year or "2021",
    }


def _aggregate(groups: list[dict[str, Any]], **fields: Any) -> dict[str, Any]:
    return {
        "resolved_unit": _USD,
        "realised_coverage_fraction": 1.0,
        "skipped_cell_count": 0,
        "expected_cell_count": len(groups),
        "present_cell_count": len(groups),
        "group_summaries": groups,
        **fields,
    }


def _kept(count: int, **fields: Any) -> dict[str, Any]:
    return {
        "total_row_count": count,
        "kept_row_count": count,
        "dropped_row_count": 0,
        "kept_row_summaries": [],
        **fields,
    }


def _donors(donors: list[str], years: list[str]) -> list[dict[str, Any]]:
    return [_group(donor, year) for donor in donors for year in years]


# Each case pairs a summary with the verbs `valid_moves` names for it, in order. Only `aggregate`,
# `growth` and `rank` results state uniform facets, so only they offer complete calls.
CASES = {
    "relative growth gives no growth, rank or sums": (
        _summary(
            "growth",
            {
                "resolved_unit": _USD,
                "entity_growths": [
                    {"entity_key": [["donor", donor]], "value_start": 1, "value_end": 2}
                    | {"growth_rate": 1.0}
                    for donor in ("a", "b", "c")
                ],
                "change": "relative",
            },
            rows=3,
            role_keys=("donor",),
            time=_SPAN,
        ),
        ["compare", "filter", "write_component"],
    ),
    "quotient gives no sums": (
        _summary(
            "quotient_of",
            _two_sided(
                unit=_PER_HEAD,
                numerator_resolved_unit=_USD,
                denominator_resolved_unit=_PER_HEAD,
                keys_with_zero_denominator=[],
                zero_denominator_cells=[],
                period_quotients=[
                    {"time_period": year, "numerator_value": 4, "denominator_value": 2}
                    | {"quotient": 2.0}
                    for year in ("2020", "2021")
                ],
            ),
            rows=2,
        ),
        ["compare", "filter", "write_component"],
    ),
    "per-period rank gives absolute growth only": (
        _summary(
            "rank",
            _rank(
                True,
                [
                    _entry_rank(d, i, y)
                    for i, d in enumerate(("a", "b"), start=1)
                    for y in ("2020", "2021")
                ],
                ["2020", "2021"],
            ),
            rows=4,
            role_keys=("donor",),
        ),
        ["growth", "compare", "filter", "write_component"],
    ),
    "collapsing rank over a span gives no growth and no rank": (
        _summary(
            "rank",
            _rank(
                False,
                [_entry_rank(d, i, "2019-2021") for i, d in enumerate(("a", "b"), start=1)],
                ["2019", "2020", "2021"],
            ),
            rows=2,
            role_keys=("donor",),
            time=_SPAN,
        ),
        ["aggregate", "compare", "share_of", "filter", "write_component"],
    ),
    # A rank on that year would rebuild this one.
    "rank over one year offers no rank": (
        _summary(
            "rank",
            _rank(
                False,
                [_entry_rank(d, i, "2021") for i, d in enumerate(("a", "b"), start=1)],
                ["2021"],
            ),
            rows=2,
            role_keys=("donor",),
        ),
        ["aggregate", "compare", "share_of", "filter", "write_component"],
    ),
    # The engine refuses `place_levels_mixed` on two parties without their kind column,
    # and so an aggregate across them; one year leaves nothing else to aggregate across.
    "donors without a kind column offer no aggregate or share_of": (
        _summary(
            "rank",
            _rank(
                False,
                [
                    {
                        **_entry_rank(d, i, "2021"),
                        "entity_key": [["financingProvider", d]],
                    }
                    for i, d in enumerate(("a", "b"), start=1)
                ],
                ["2021"],
            ),
            rows=2,
            role_keys=("financingProvider",),
        ),
        ["compare", "filter", "write_component"],
    ),
    "donors with a kind column of unread cells offer no aggregate or share_of": (
        _summary(
            "rank",
            _rank(
                False,
                [
                    {
                        **_entry_rank(d, i, "2021"),
                        "entity_key": [
                            ["financingProvider", d],
                            ["financingProvider_party_kind", "party"],
                        ],
                    }
                    for i, d in enumerate(("a", "b"), start=1)
                ],
                ["2021"],
            ),
            rows=2,
            role_keys=("financingProvider", "financingProvider_party_kind"),
        ),
        ["compare", "filter", "write_component"],
    ),
    "aggregate by time offers growth over its years": (
        _summary(
            "aggregate",
            _aggregate(_donors(["a", "b"], ["2020", "2021"])),
            rows=4,
            role_keys=("donor",),
            parameters={"aggregation": "sum", "group_by": ["donor", "time_period"]},
        ),
        ["rank", "growth", "aggregate", "compare", "share_of", "filter", "write_component"],
    ),
    # 2021 is partly reported, so the rank ends in 2020 and one complete year grows nothing.
    "aggregate by time complete through its first year ranks on that year": (
        _summary(
            "aggregate",
            _aggregate(_donors(["a", "b"], ["2020", "2021"])),
            rows=4,
            role_keys=("donor",),
            parameters={"aggregation": "sum", "group_by": ["donor", "time_period"]},
            complete_through="2020",
        ),
        ["rank", "aggregate", "compare", "share_of", "filter", "write_component"],
    ),
    "aggregate by time with no move facts names no year": (
        _summary(
            "aggregate",
            _aggregate(_donors(["a", "b"], ["2020", "2021"])),
            rows=4,
            role_keys=("donor",),
            parameters={"aggregation": "sum", "group_by": ["donor", "time_period"]},
            complete_through=None,
        ),
        ["compare", "filter", "write_component"],
    ),
    "aggregate under one label names no year": (
        _summary(
            "aggregate",
            _aggregate([_group("a"), _group("b")], period_label="2019-2021"),
            rows=2,
            role_keys=("donor",),
            parameters={"aggregation": "sum", "group_by": ["donor"]},
            time=_SPAN,
        ),
        ["aggregate", "compare", "share_of", "filter", "write_component"],
    ),
    "a cut list gives no rank or aggregate": (
        _summary(
            "aggregate",
            _aggregate([_group("a")], period_label="2021"),
            rows=40,
            role_keys=("donor",),
            parameters={"aggregation": "sum", "group_by": ["donor"]},
        ),
        ["share_of", "filter", "write_component"],
    ),
    "share_of over years offers growth and no sums": (
        _summary(
            "share_of",
            _two_sided(
                period_shares=[
                    {"time_period": year, "numerator_value": 1, "denominator_value": 4}
                    | {"percent": 25.0}
                    for year in ("2020", "2021")
                ]
            ),
            rows=2,
        ),
        ["compare", "filter", "write_component"],
    ),
    "join of two measures names no sum, rank or growth": (
        _summary(
            "join",
            {
                "left_resolved_unit": _USD,
                "right_resolved_unit": _USD,
                "join_keys": ["donor"],
                "right_key_columns": ["donor"],
                "matched_keys": [],
                "left_dropped_key_count": 0,
                "right_dropped_key_count": 0,
            },
            rows=80,
            role_keys=("donor",),
            stat_vars=2,
        ),
        ["filter", "write_component"],
    ),
    "filter over one unit": (
        _summary("filter", _kept(5, units=[_USD]), rows=5, role_keys=("donor",)),
        ["filter", "write_component"],
    ),
    "filter over two units": (
        _summary("filter", _kept(5, units=[_USD, "dcid:Euro"]), rows=5, role_keys=("donor",)),
        ["filter", "write_component"],
    ),
    "filter with no units stated": (
        _summary("filter", _kept(5), rows=5, role_keys=("donor",)),
        ["filter", "write_component"],
    ),
    "a place role with its type column leaves rank and sums out": (
        _summary(
            "filter",
            _kept(5, units=[_USD]),
            rows=5,
            role_keys=("observationAbout", "observationAbout_type"),
        ),
        ["filter", "write_component"],
    ),
    "sum_of over two years": (
        _summary(
            "sum_of",
            {
                "stat_var": "dcid:ops_80c99f59dd644c26e884efde38e57d91",
                "left_stat_vars": ["dcid:Grants"],
                "right_stat_vars": ["dcid:GrantsAndLoans"],
                "unit": _USD,
                "left_periods": ["2021", "2022"],
                "right_periods": ["2021", "2022"],
                "intersected_periods": ["2021", "2022"],
                "left_coverage_fraction": 1.0,
                "right_coverage_fraction": 1.0,
                "period_sums": [
                    {"time_period": "2021", "left_value": 11.0, "right_value": 11.0, "value": 22.0},
                    {"time_period": "2022", "left_value": 12.0, "right_value": 12.0, "value": 24.0},
                ],
                "left_out": [],
            },
            rows=2,
        ),
        ["compare", "filter", "write_component"],
    ),
    "compare over years offers growth": (
        _summary(
            "compare",
            {
                "stat_var": "dcid:x",
                "left_stat_vars": ["x"],
                "right_stat_vars": ["x"],
                "left_entities": {},
                "right_entities": {},
                "left_resolved_unit": _USD,
                "right_resolved_unit": _USD,
                "left_periods": ["2020", "2021"],
                "right_periods": ["2020", "2021"],
                "intersected_periods": ["2020", "2021"],
                "left_coverage_fraction": 1.0,
                "right_coverage_fraction": 1.0,
                "period_comparisons": [
                    {"time_period": year, "left_value": 1, "right_value": 2, "delta": 1}
                    for year in ("2020", "2021")
                ],
            },
            rows=2,
        ),
        ["compare", "filter", "write_component"],
    ),
    "no rows gives no move": (
        _summary("filter", _kept(0, units=[_USD]), rows=0),
        [],
    ),
    "a summary past the byte ceiling offers the row moves only": (
        _summary(
            "aggregate", _aggregate([_group("ZA"), _group("NG")]), rows=2, role_keys=("donor",)
        ).model_copy(
            update={"result": None, "detail_omitted": DetailOmitted(code=OVER_BUDGET_CODE)}
        ),
        ["filter", "write_component"],
    ),
    "a minimal header offers the row moves only": (
        _summary(
            "aggregate", _aggregate([_group("ZA"), _group("NG")]), rows=2, role_keys=("donor",)
        ).model_copy(
            update={
                "result": None,
                "detail_omitted": DetailOmitted(code=OVER_BUDGET_CODE),
                "role_keys": None,
            }
        ),
        ["filter", "write_component"],
    ),
    "a summary leaving its role keys unstated offers the row moves only": (
        _summary(
            "aggregate",
            _aggregate(_donors(["a", "b"], ["2020", "2021"])),
            rows=4,
            role_keys=("donor",),
            parameters={"aggregation": "sum", "group_by": ["donor", "time_period"]},
        ).model_copy(update={"role_keys": None}),
        ["filter", "write_component"],
    ),
}


@pytest.mark.parametrize(("summary", "verbs"), CASES.values(), ids=CASES.keys())
def test_each_verbs_result_frame_admits_the_moves_its_facts_settle(
    summary: VerbSummary, verbs: list[str]
) -> None:
    assert [move.verb for move in valid_moves(output_shape(summary))] == verbs


def test_a_per_period_rank_grows_by_absolute_change() -> None:
    summary, _ = CASES["per-period rank gives absolute growth only"]
    facts = replace(output_shape(summary), facets_uniform=True)
    assert facts.ordinal is True
    [growth] = [move for move in valid_moves(facts) if move.verb == "growth"]
    assert growth.arguments is not None
    assert growth.arguments["change"] == "absolute"
    assert (growth.arguments["window_start"], growth.arguments["window_end"]) == ("2020", "2021")


@pytest.mark.parametrize(
    ("complete_through", "years"),
    [
        (_ALL_COMPLETE, ("2020", "2021")),
        ("2021", ("2020", "2021")),
        ("2020", ("2020", "2020")),
        ("2019", (None, None)),
        ("2021-06", (None, None)),
        ("²⁰²¹", (None, None)),
        ("٢٠٢١", (None, None)),
        (None, (None, None)),
    ],
    ids=[
        "after",
        "on-the-last",
        "before-the-last",
        "before-the-first",
        "finer-grain",
        "superscript-digits",
        "arabic-indic-digits",
        "absent",
    ],
)
def test_the_last_year_ends_where_dfo_apis_states_the_periods_complete(
    complete_through: str | None, years: tuple[str | None, str | None]
) -> None:
    summary = _summary(
        "aggregate",
        _aggregate(_donors(["a", "b"], ["2020", "2021"])),
        rows=4,
        role_keys=("donor",),
        parameters={"aggregation": "sum", "group_by": ["donor", "time_period"]},
        complete_through=complete_through,
    )
    facts = output_shape(summary)
    assert (facts.first_year, facts.last_year) == years
    assert facts.period_count == 2


def test_stated_move_facts_with_no_complete_period_name_no_year() -> None:
    summary, _ = CASES["aggregate by time offers growth over its years"]
    stated = summary.model_copy(update={"move_facts": None})
    wire = _wire(
        "aggregate",
        _aggregate(_donors(["a", "b"], ["2020", "2021"])),
        rows=4,
        role_keys=("donor",),
        parameters={"aggregation": "sum", "group_by": ["donor", "time_period"]},
    )
    parsed = VerbSummary.parse({**wire, "move_facts": _move_facts(None)})
    assert output_shape(stated).last_year is None
    assert parsed.move_facts is not None
    assert output_shape(parsed).last_year is None


# Each summary field that only feeds the `Next:` line: where it sits in the wire summary,
# a value outside the contract, how the parsed summary reads it, and what that reads as.
_LINE_ONLY_FIELDS = {
    "move_facts": ((), 3, lambda summary: summary.move_facts, None),
    "move_facts-periods": (
        (),
        {"periods": 3, "additive_across_entities": True},
        lambda summary: summary.move_facts,
        MoveFacts(additive_across_entities=True),
    ),
    "filter-units": (("result",), [{"currency": 3}], lambda summary: summary.result.units, None),
}


@pytest.mark.parametrize("field", list(_LINE_ONLY_FIELDS))
def test_a_line_only_field_outside_the_contract_reads_as_absent(
    field: str, caplog: pytest.LogCaptureFixture
) -> None:
    path, malformed, read, absent = _LINE_ONLY_FIELDS[field]
    wire = _wire("filter", _kept(2, units=[_USD]), rows=2)
    target = wire["result"] if path else wire
    target["units" if path else "move_facts"] = malformed

    with caplog.at_level(logging.WARNING):
        parsed = VerbSummary.parse(wire)

    assert read(parsed) == absent
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
    assert [m.verb for m in valid_moves(output_shape(parsed))] == ["filter", "write_component"]


def test_a_limited_per_period_rank_keeps_measured_values_and_offers_no_growth() -> None:
    # Each period keeps its own top two, so an entity may lack a start or an end.
    ranks = [
        _entry_rank(d, i, y) for i, d in enumerate(("a", "b"), start=1) for y in ("2020", "2021")
    ]
    summary = _summary(
        "rank",
        _rank(True, ranks, ["2020", "2021"], limit=2),
        rows=4,
        role_keys=("donor",),
    )
    facts = output_shape(summary)
    assert facts.ordinal is False
    assert (facts.first_year, facts.last_year) == (None, None)
    assert not {"growth", "rank"} & {move.verb for move in valid_moves(facts)}


@pytest.mark.parametrize("facts", get_args(ResultFacts.__value__), ids=lambda cls: cls.__name__)
def test_every_result_facts_class_has_an_output_shape(facts: type) -> None:
    assert facts in _SHAPES


@pytest.mark.parametrize(
    ("label", "years"),
    [("2021", ("2021", "2021")), ("2019-2021", (None, None))],
    ids=["one-year", "span"],
)
def test_an_aggregate_under_one_label_holds_one_period(
    label: str, years: tuple[str | None, str | None]
) -> None:
    summary = _summary(
        "aggregate",
        _aggregate([_group("a"), _group("b")], period_label=label),
        rows=2,
        role_keys=("donor",),
        parameters={"aggregation": "sum", "group_by": ["donor"]},
    )
    facts = output_shape(summary)
    assert facts.period_count == 1
    assert (facts.first_year, facts.last_year) == years


@pytest.mark.parametrize(
    ("aggregation", "sums"),
    [("sum", True), ("mean", False), ("min", False), ("max", False)],
)
def test_only_summed_values_offer_an_aggregate_or_share_of_them(
    aggregation: str, sums: bool
) -> None:
    # A sum of means, minima or maxima means nothing, as a sum of shares means nothing.
    aggregate = _summary(
        "aggregate",
        _aggregate(_donors(["a", "b"], ["2020", "2021"])),
        rows=4,
        role_keys=("donor",),
        parameters={"aggregation": aggregation, "group_by": ["donor", "time_period"]},
    )
    rank = _summary(
        "rank",
        _rank(
            False,
            [_entry_rank(d, i, "2021") for i, d in enumerate(("a", "b"), start=1)],
            ["2021"],
            aggregation=aggregation,
        ),
        rows=2,
        role_keys=("donor",),
    )
    for summary in (aggregate, rank):
        verbs = {move.verb for move in valid_moves(output_shape(summary))}
        assert ("aggregate" in verbs, "share_of" in verbs) == (sums, sums)


@pytest.mark.parametrize("additive", [False, None], ids=["stated-not-additive", "unstated"])
def test_a_sum_of_values_that_do_not_add_up_offers_no_aggregate_or_share_of(
    additive: bool | None,
) -> None:
    # A sum over a mean frame is no total across entities, so the summary's own
    # statement gates it as it gates an unreduced rank.
    aggregate = _summary(
        "aggregate",
        _aggregate(_donors(["a", "b"], ["2020", "2021"])),
        rows=4,
        role_keys=("donor",),
        parameters={"aggregation": "sum", "group_by": ["donor", "time_period"]},
        additive=additive,
    )
    facts = output_shape(aggregate)
    verbs = {move.verb for move in valid_moves(facts)}
    assert facts.additive is False
    assert not verbs & {"aggregate", "share_of"}


@pytest.mark.parametrize(
    ("groups", "complete"),
    [
        ([_group("a", "2020"), _group("b", "2021")], False),
        ([_group("a", "2020"), _group("a", "2021"), _group("b", "2021")], True),
    ],
    ids=["no-donor-at-both-ends", "one-donor-at-both-ends"],
)
def test_a_complete_growth_needs_a_donor_with_rows_at_both_ends(
    groups: list[dict[str, Any]], complete: bool
) -> None:
    summary = _summary(
        "aggregate",
        _aggregate(groups),
        rows=len(groups),
        role_keys=("donor",),
        parameters={"aggregation": "sum", "group_by": ["donor", "time_period"]},
    )
    [growth] = [move for move in valid_moves(output_shape(summary)) if move.verb == "growth"]
    assert growth.complete is complete


def _absolute_growth(**fields: Any) -> VerbSummary:
    return _summary(
        "growth",
        {
            "resolved_unit": _USD,
            "entity_growths": [
                {"entity_key": [["donor", donor]], "value_start": 1, "value_end": 2}
                | {"growth_rate": 1.0}
                for donor in ("a", "b")
            ],
            "change": "absolute",
        },
        rows=2,
        role_keys=("donor",),
        time=_SPAN,
        **fields,
    )


def _unreduced_rank(**fields: Any) -> VerbSummary:
    return _summary(
        "rank",
        _rank(
            False,
            [_entry_rank(d, i, "2021") for i, d in enumerate(("a", "b"), start=1)],
            ["2021"],
            aggregation=None,
        ),
        rows=2,
        role_keys=("donor",),
        **fields,
    )


@pytest.mark.parametrize("result", [_unreduced_rank, _absolute_growth], ids=["rank", "growth"])
@pytest.mark.parametrize(
    ("stated", "sums"),
    [({"additive": True}, True), ({"additive": False}, False), ({"additive": None}, False)],
    ids=["stated-additive", "stated-not-additive", "unstated"],
)
def test_input_values_add_up_only_where_the_summary_says(
    result: Callable[..., VerbSummary], stated: dict[str, Any], sums: bool
) -> None:
    # A rank with no aggregation keeps its input's values, and an absolute growth
    # differences them, so a mean ranked or grown is no total.
    verbs = {move.verb for move in valid_moves(output_shape(result(**stated)))}
    assert ("aggregate" in verbs, "share_of" in verbs) == (sums, sums)


def test_share_and_ratio_results_are_dimensionless() -> None:
    share, _ = CASES["share_of over years offers growth and no sums"]
    growth, _ = CASES["relative growth gives no growth, rank or sums"]
    aggregate, _ = CASES["aggregate by time offers growth over its years"]
    assert output_shape(share).dimensionless is True
    assert output_shape(growth).dimensionless is True  # a relative rate
    assert output_shape(aggregate).dimensionless is False
    filtered, _ = CASES["filter with no units stated"]
    assert output_shape(filtered).dimensionless is None


def test_a_quotient_result_states_its_composed_unit() -> None:
    summary, _ = CASES["quotient gives no sums"]
    assert output_shape(summary).composed_unit is True


def test_an_ordinal_marker_on_any_result_blocks_sums() -> None:
    summary = _summary(
        "growth",
        {
            "resolved_unit": None,
            "entity_growths": [
                {"entity_key": [["donor", "a"]], "value_start": 1, "value_end": 2}
                | {"growth_rate": 1.0}
            ],
            "change": "absolute",
        },
        rows=1,
        role_keys=("donor",),
        derived={"ordinal": True},
    )
    assert output_shape(summary).ordinal is True
    assert "aggregate" not in [move.verb for move in valid_moves(output_shape(summary))]


def test_a_cut_list_gives_no_distinct_count() -> None:
    summary, _ = CASES["a cut list gives no rank or aggregate"]
    [role] = output_shape(summary).roles
    assert role.count is None


def _recorded_summaries() -> list[VerbSummary]:
    replies = json.loads((Path(__file__).parent / "fixtures" / "runner_replies.json").read_text())
    return [
        VerbSummary.parse(reply["body"]["summary"])
        for reply in replies.values()
        if isinstance(reply["body"], dict) and "summary" in reply["body"]
    ]


def test_every_recorded_result_obeys_the_verb_refusals() -> None:
    summaries = _recorded_summaries()
    assert {s.verb for s in summaries} >= {"growth", "quotient_of", "rank", "join", "filter"}
    for summary in summaries:
        verbs = [move.verb for move in valid_moves(output_shape(summary))]
        if summary.verb == "growth":
            assert "growth" not in verbs
        if summary.verb == "quotient_of":
            assert not {"aggregate", "rank", "share_of"} & set(verbs)
        if summary.verb == "join":
            assert not {"aggregate", "rank", "growth", "share_of"} & set(verbs)


@pytest.mark.parametrize("verb", ["compare", "sum_of"])
@pytest.mark.parametrize("additive", [True, False, None], ids=["additive", "not", "unstated"])
def test_a_paired_result_reads_its_cells_and_adds_up_as_stated(
    verb: str, additive: bool | None
) -> None:
    """Ethiopia and Kenya pair in 2021 and 2022: the 4 cells give 2 members and both
    endpoints. A difference or sum of members' values adds up as the move facts say."""
    summary = VerbSummary.parse(
        {
            **recorded_summary(verb, members=2),
            "move_facts": _move_facts(_ALL_COMPLETE, additive),
        }
    )
    facts = output_shape(summary)
    assert [(role.column, role.count) for role in facts.roles] == [("financingRecipient", 2)]
    assert (facts.first_year, facts.last_year, facts.period_count) == ("2021", "2022", 2)
    assert facts.growth_end_years == {"2021", "2022"}
    assert (facts.unit_count, facts.additive) == (1, additive)


def test_a_paired_result_past_the_cap_counts_no_member() -> None:
    facts = output_shape(VerbSummary.parse(recorded_summary("compare", members=40)))
    assert [role.count for role in facts.roles] == [None]
    assert (facts.period_count, facts.growth_end_years) == (None, None)
