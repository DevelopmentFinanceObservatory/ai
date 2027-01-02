"""`compile_derive`: the steps each verb becomes, the definitions it shares with dfo-apis'
mapper of version 1 recipes, and each refusal.

`fixtures/ops_recipe_definitions.json` holds recipe bodies as dfo-apis stores them, each
beside the definition `ops_decompile.decompile` maps it to. Every root there has the lines of
`_SECTORS`.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.derive.compile import (
    API_GAPS,
    MAX_DEPTH,
    MAX_INPUTS,
    MAX_KEYS,
    MAX_NODES,
    MAX_STEPS,
    Definition,
    Derive,
    DeriveRefusal,
    Reason,
    SourceFrame,
    VerbStep,
    compile_derive,
)
from analysis_mcp.derive.lines import RowFacts, dataset_rows, step_word
from analysis_mcp.derive.refusals import refusal_of_compile
from analysis_mcp.derive.sources import Source, definition_at
from analysis_mcp.opspec.models import OpSpec
from analysis_mcp.runner.verbs import op_spec_of
from common.materialisation.frame_ref import FrameRef
from dfo_analysis_engine.definition.as_input import read_as_input
from dfo_analysis_engine.definition.lines import Lines, step_lines
from dfo_analysis_engine.definition.values import Values
from dfo_analysis_engine.kernel.memberships import Memberships
from dfo_analysis_engine.paired_verbs.share_of import run_share_of
from dfo_analysis_engine.spec.op_spec import OrderedThresholdPredicate
from dfo_analysis_engine.verbs.aggregate import run_aggregate
from dfo_analysis_engine.verbs.filter import run_filter
from dfo_analysis_engine.verbs.rank import run_rank
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitRequest
from dfo_spec_kit.identity import canonicalize
from pydantic import TypeAdapter
from testkit.v2_contract import as_input, contract

_FIXTURES = Path(__file__).parent.parent / "fixtures"
_CALLS: list[dict[str, Any]] = json.loads((_FIXTURES / "verb_call_arguments.json").read_text())
# A version 1 recipe could sum a root at a breakdown level itself. `get_data` stores that sum
# as a dataset of its own, so no unit of verbs compiles to such a recipe's definition.
_RECIPES: list[dict[str, Any]] = [
    case
    for case in json.loads((_FIXTURES / "ops_recipe_definitions.json").read_text())
    if not any(
        ((root.get("options") or {}).get("groupby") or {}).get("levels")
        for root in case["recipe"]["roots"]
    )
]

type Call = tuple[str, dict[str, Any]]


def _lines(*keys: str, **fields: Any) -> Lines:
    named = {k: frozenset(v) if isinstance(v, set) else v for k, v in fields.items()}
    return Lines(keys=frozenset(keys), **named)


def _after(steps: Sequence[Mapping[str, Any]], inputs: Mapping[str, Lines]) -> Lines:
    """The lines of the last of `steps` over `inputs`."""
    lines = dict(inputs)
    for step in steps:
        lines[step["as"]] = step_lines(step, lines)
    return lines[steps[-1]["as"]]


def _dataset(digit: str) -> dict[str, str]:
    return {"spec_id": "spec_" + digit * 32, "content_version": "cv_" + digit * 32}


def _result(index: int) -> dict[str, str]:
    """The frame reference the call at `index` of a unit gives its result."""
    return {"spec_id": f"ops_{index:032x}", "content_version": "ocv_" + "0" * 32}


# Aid by donor and recipient, a debt of one recipient, population of three places, and aid by
# sector to one recipient.
_AID, _DEBT, _PEOPLE, _SECTOR = (_dataset(digit) for digit in "adef")
_FRAMES = {
    "a": _lines("provider", "recipient"),
    "d": _lines(columns={"recipient"}),
    "e": _lines("place"),
    "f": _lines("crsPurpose", columns={"recipient"}),
}
_ROWS = {
    "a": RowFacts(unit="CurrencyUSD"),
    "d": RowFacts(unit="CurrencyUSD"),
    "f": RowFacts(unbound=frozenset({"provider"})),
}


def _frames(**changes: SourceFrame) -> dict[tuple[str, str], SourceFrame]:
    frames = {
        digit: SourceFrame(
            dataset_id="spec_" + digit * 32,
            version_id="cv_0",
            lines=lines,
            rows=_ROWS.get(digit, RowFacts()),
        )
        for digit, lines in _FRAMES.items()
    }
    return {
        ("spec_" + digit * 32, "cv_" + digit * 32): frame
        for digit, frame in {**frames, **changes}.items()
    }


def _frame(digit: str, lines: Lines | None = None, **fields: Any) -> SourceFrame:
    fields = {
        "dataset_id": "spec_" + digit * 32,
        "version_id": "cv_0",
        "rows": _ROWS.get(digit, RowFacts()),
        **fields,
    }
    return SourceFrame(lines=lines or _FRAMES[digit], **fields)


def _compiled(
    *calls: Call, frames: Mapping[tuple[str, str], SourceFrame] | None = None
) -> Derive | DeriveRefusal:
    """The unit `calls`, compiled for its last call's result."""
    steps = [
        VerbStep(
            ref=FrameRef(**_result(index)),
            op_spec=op_spec_of(op, arguments),
            place_level=arguments.get("place_level"),
        )
        for index, (op, arguments) in enumerate(calls)
    ]
    return compile_derive(steps, frames=frames or _frames(), result=steps[-1].ref)


def _latest(offset: int) -> dict[str, Any]:
    return {"anchor": "latest", "offset": offset}


def _where_step(name: str, source: str, **where: Any) -> dict[str, Any]:
    return {"as": name, "op": "filter", "input": source, "where": where}


def _filter(name: str, source: str, column: str, *codes: str) -> dict[str, Any]:
    where = {"column": column, "in": list(codes)}
    return {"as": name, "op": "filter", "input": source, "where": where}


def _aggregate(name: str, source: str, *by: Any, operation: str = "sum") -> dict[str, Any]:
    by = by or ("period",)
    return {"as": name, "op": "aggregate", "input": source, "by": [*by], "operation": operation}


def _added(name: str, source: str, *by: Any, operation: str = "sum") -> dict[str, Any]:
    """An `aggregate` that no call asks for, which no coverage floor refuses."""
    return {**_aggregate(name, source, *by, operation=operation), "allow_sparse": True}


def _rank(
    name: str, source: str, period: object, limit: object = 3, **members: Any
) -> dict[str, Any]:
    step = {"as": name, "op": "rank", "input": source, "by": "value", "order": "desc"}
    return {**step, "limit": limit, "period": period, **members}


def _share(name: str, source: str, of: str, operation: str = "share", **members: Any) -> Any:
    return _pair(name, "share", source, of, operation=operation, **members)


def _pair(name: str, op: str, source: str, of: str, **members: Any) -> dict[str, Any]:
    return {"as": name, "op": op, "input": source, "of": of, **members}


_BY_RECIPIENT: Call = (
    "aggregate",
    {"frame_ref": _AID, "aggregation": "sum", "group_by": ["destination", "time_period"]},
)


@pytest.mark.parametrize(
    ("calls", "steps"),
    [
        pytest.param([_BY_RECIPIENT], [_aggregate("step0", "in0", "recipient")], id="sum"),
        pytest.param(
            [
                _BY_RECIPIENT,
                (
                    "sum_of",
                    {
                        "frame_ref": _result(0),
                        "left_entity": {"destination": "country/GHA"},
                        "right_frame_ref": _DEBT,
                        "left_unit": "CurrencyUSD",
                    },
                ),
            ],
            [
                _aggregate("step0", "in0", "recipient"),
                _filter("step1", "step0", "recipient", "country/GHA"),
                _aggregate("step2", "step1"),
                _pair("step3", "compare", "step2", "in1", operation="sum"),
            ],
            id="sum-of-two-datasets",
        ),
        pytest.param(
            [
                _BY_RECIPIENT,
                (
                    "growth",
                    {
                        "frame_ref": _result(0),
                        "entity_by": ["destination"],
                        "window_start": _latest(-3),
                        "window_end": _latest(0),
                    },
                ),
                ("rank", {"frame_ref": _result(1), "rank_by": ["destination"], "limit": 3}),
            ],
            [
                _aggregate("step0", "in0", "recipient"),
                {
                    "as": "step1",
                    "op": "growth",
                    "input": "step0",
                    "operation": "relative",
                    "period": {"from": {"latest": -3}, "to": "latest"},
                },
                _rank("step2", "step1", "latest"),
            ],
            id="fastest-growth",
        ),
        pytest.param(
            [
                (
                    "rank",
                    {
                        "frame_ref": _AID,
                        "rank_by": ["origin"],
                        "aggregation": "sum",
                        "limit": 3,
                        "window_start": _latest(-2),
                        "window_end": _latest(0),
                    },
                )
            ],
            [
                _where_step("step0", "in0", column="period", comparison=">=", value={"latest": -2}),
                _where_step("step1", "step0", column="period", comparison="<=", value="latest"),
                _added("step2", "step1", "provider"),
                _rank("step3", "step2", {"last": 3}),
            ],
            id="rank-over-fewer-columns",
        ),
        pytest.param(
            [
                (
                    "rank",
                    {
                        "frame_ref": _AID,
                        "rank_by": ["origin", "destination"],
                        "aggregation": "sum",
                        "limit": 3,
                        "window_start": "2022",
                        "window_end": "2022",
                    },
                )
            ],
            [_rank("step0", "in0", 2022)],
            id="rank-of-a-year",
        ),
        # The other side has the donors, and is still one total.
        pytest.param(
            [("share_of", {"frame_ref": _AID, "numerator_by": ["origin"]})],
            [_share("step0", "in0", "in0", by="provider", match="pooled")],
            id="share-of-the-total",
        ),
        pytest.param(
            [
                (
                    "share_of",
                    {
                        "frame_ref": _AID,
                        "numerator_entity": {"origin": "country/USA"},
                        "numerator_by": ["destination"],
                        "denominator_by": {"destination": "recipient"},
                    },
                )
            ],
            [
                _filter("step0", "in0", "provider", "country/USA"),
                _pair(
                    "step1",
                    "share",
                    "step0",
                    "in0",
                    operation="share",
                    by="recipient",
                    match="keyed",
                ),
            ],
            id="keyed-share",
        ),
        # The other side has the recipient for one member, which is no key.
        pytest.param(
            [
                (
                    "quotient_of",
                    {
                        "frame_ref": _AID,
                        "denominator_frame_ref": _DEBT,
                        "numerator_by": ["destination"],
                        "denominator_by": {"destination": "destination"},
                    },
                )
            ],
            [_share("step0", "in0", "in1", operation="quotient", by="recipient", match="keyed")],
            id="keyed-by-one-member",
        ),
        pytest.param(
            [
                (
                    "quotient_of",
                    {
                        "frame_ref": _AID,
                        "denominator_frame_ref": _PEOPLE,
                        "numerator_by": ["destination"],
                        "denominator_by": {"destination": "observationAbout"},
                    },
                )
            ],
            [
                _share(
                    "step0",
                    "in0",
                    "in1",
                    operation="quotient",
                    by={"recipient": "place"},
                    match="keyed",
                )
            ],
            id="share-by-a-renamed-key",
        ),
        pytest.param(
            [
                (
                    "share_of",
                    {
                        "frame_ref": _AID,
                        "numerator_by": ["origin", "destination"],
                        "denominator_by": {"origin": "origin", "destination": "destination"},
                    },
                )
            ],
            [_share("step0", "in0", "in0", by=["provider", "recipient"], match="keyed")],
            id="share-by-two-keys",
        ),
        # A total of every donor and recipient, whichever two columns key the parts.
        pytest.param(
            [("share_of", {"frame_ref": _AID, "numerator_by": ["origin", "destination"]})],
            [_share("step0", "in0", "in0", by=["provider", "recipient"], match="pooled")],
            id="pooled-share-by-two-keys",
        ),
        # `on` runs from the left side to the right, and `by` from the input to `of`.
        pytest.param(
            [
                _BY_RECIPIENT,
                (
                    "compare",
                    {
                        "frame_ref": _PEOPLE,
                        "right_frame_ref": _result(0),
                        "on": {"observationAbout": "destination"},
                    },
                ),
            ],
            [
                _aggregate("step0", "in0", "recipient"),
                _pair(
                    "step1",
                    "compare",
                    "step0",
                    "in1",
                    operation="difference",
                    by={"recipient": "place"},
                ),
            ],
            id="compare-by-a-renamed-key",
        ),
        # One recipient is no key of its side, so the pairing is stated.
        pytest.param(
            [
                _BY_RECIPIENT,
                (
                    "sum_of",
                    {"frame_ref": _result(0), "right_frame_ref": _DEBT, "on": ["destination"]},
                ),
            ],
            [
                _aggregate("step0", "in0", "recipient"),
                _pair("step1", "compare", "step0", "in1", operation="sum", by="recipient"),
            ],
            id="sum-by-one-member",
        ),
        # A difference is the right side less the left.
        pytest.param(
            [
                (
                    "compare",
                    {
                        "frame_ref": _AID,
                        "left_entity": {"destination": "country/GHA"},
                        "right_entity": {"destination": "country/KEN"},
                        "on": ["origin"],
                    },
                )
            ],
            [
                _filter("step0", "in0", "recipient", "country/KEN"),
                _aggregate("step1", "step0", "provider"),
                _filter("step2", "in0", "recipient", "country/GHA"),
                _aggregate("step3", "step2", "provider"),
                _pair("step4", "compare", "step1", "step3", operation="difference"),
            ],
            id="compare-two-recipients",
        ),
        # The engine sums no rate, so its one row is read by a mean.
        pytest.param(
            [
                (
                    "quotient_of",
                    {
                        "frame_ref": _AID,
                        "denominator_frame_ref": _DEBT,
                        "numerator_by": ["origin"],
                    },
                ),
                (
                    "compare",
                    {
                        "frame_ref": _result(0),
                        "left_entity": {"origin": "country/USA"},
                        "right_entity": {"origin": "country/JPN"},
                    },
                ),
            ],
            [
                _pair(
                    "step0",
                    "share",
                    "in0",
                    "in1",
                    operation="quotient",
                    by="provider",
                    match="pooled",
                ),
                _filter("step1", "step0", "provider", "country/JPN"),
                _aggregate("step2", "step1", operation="mean"),
                _filter("step3", "step0", "provider", "country/USA"),
                _aggregate("step4", "step3", operation="mean"),
                _pair("step5", "compare", "step2", "step4", operation="difference"),
            ],
            id="compare-two-rates",
        ),
        pytest.param(
            [
                (
                    "join",
                    {
                        "frame_ref": _AID,
                        "right_frame_ref": _PEOPLE,
                        "join_keys": ["destination"],
                        "right_keys": {"destination": "observationAbout"},
                    },
                )
            ],
            [_pair("step0", "join", "in0", "in1", by={"recipient": "place"})],
            id="join-by-a-renamed-key",
        ),
        pytest.param(
            [("join", {"frame_ref": _AID, "right_frame_ref": _DEBT})],
            [_pair("step0", "join", "in0", "in1", by="recipient")],
            id="join-on-the-shared-column",
        ),
        pytest.param(
            [
                (
                    "aggregate",
                    {
                        "frame_ref": _AID,
                        "aggregation": "sum",
                        "group_by": ["destination", "time_period"],
                        "leave_out": [
                            {"column": "origin", "values": ["country/USA", "country/JPN"]},
                        ],
                    },
                )
            ],
            [
                {
                    **_aggregate("step0", "in0", "recipient"),
                    "leave_out": [{"column": "provider", "values": ["country/JPN", "country/USA"]}],
                }
            ],
            id="sum-without-two-donors",
        ),
        pytest.param(
            [
                (
                    "filter",
                    {
                        "frame_ref": _AID,
                        "predicates": [
                            {
                                "column": "value",
                                "kind": "ordered_threshold",
                                "op": "gt",
                                "value": 5,
                            },
                            {
                                "column": "time_period",
                                "kind": "ordered_threshold",
                                "op": "gte",
                                "value": "2020",
                            },
                            {
                                "column": "time_period",
                                "kind": "category_match",
                                "values": ["2022", "2021"],
                            },
                        ],
                    },
                )
            ],
            [
                _filter("step0", "in0", "period", "2021", "2022"),
                {
                    "as": "step1",
                    "op": "filter",
                    "input": "step0",
                    "where": {"column": "period", "comparison": ">=", "value": 2020},
                },
                {
                    "as": "step2",
                    "op": "filter",
                    "input": "step1",
                    "where": {"column": "value", "comparison": ">", "value": 5},
                },
            ],
            id="filters",
        ),
    ],
)
def test_each_unit_becomes_these_steps(calls: list[Call], steps: list[dict[str, Any]]) -> None:
    derive = _compiled(*calls)

    assert isinstance(derive, Derive), derive
    assert derive.steps == steps
    assert derive.body == {"derive": {"inputs": derive.inputs, "steps": steps}}
    # dfo-apis refuses a step no later one reads.
    read = {step[side] for step in steps for side in ("input", "of") if side in step}
    assert {step["as"] for step in steps[:-1]} <= read


def _ranked(**arguments: Any) -> Call:
    return "rank", {"frame_ref": _AID, "rank_by": ["origin", "destination"], **arguments}


def _where(**predicate: Any) -> Call:
    return "filter", {"frame_ref": _AID, "predicates": [predicate]}


_WINDOW = {"window_start": "2020", "window_end": "2022"}
_YEAR = {"window_start": "2022", "window_end": "2022"}
_LAST_THREE = {"window_start": _latest(-2), "window_end": _latest(0)}
_SPAN = {"from": 2020, "to": 2022}
_LINES_2022 = _where_step("step0", "in0", column="period", comparison="=", value=2022)


@pytest.mark.parametrize(
    ("call", "steps"),
    [
        # A sum over a span is the default, which the definition leaves out.
        (_ranked(limit=3, aggregation="sum", **_WINDOW), [_rank("step0", "in0", _SPAN)]),
        (
            _ranked(limit=3, aggregation="max", **_LAST_THREE),
            [_rank("step0", "in0", {"last": 3}, operation="max")],
        ),
        (_ranked(limit=3, aggregation="sum"), [_rank("step0", "in0", "all")]),
        (_ranked(**_YEAR), [_rank("step0", "in0", 2022, "all")]),
        (
            _ranked(limit=1, per_period=True, **_WINDOW),
            [_rank("step0", "in0", _SPAN, 1, per_period=True)],
        ),
        # With no limit, the values of a rank of each year are positions.
        (
            _ranked(per_period=True),
            [_rank("step0", "in0", "all", "all", per_period=True, output="position")],
        ),
        (
            _ranked(per_period=True, **_YEAR),
            [
                _LINES_2022,
                _rank("step1", "step0", "all", "all", per_period=True, output="position"),
            ],
        ),
        (
            _ranked(rank_by=["origin"], partition_by=["destination"], limit=3, **_YEAR),
            [_rank("step0", "in0", 2022, partition_by=["recipient"])],
        ),
        # The mean over every row differs from the mean of each year's mean.
        (
            _ranked(rank_by=["origin"], aggregation="mean", limit=3, **_WINDOW),
            [
                _where_step("step0", "in0", column="period", comparison=">=", value=2020),
                _where_step("step1", "step0", column="period", comparison="<=", value=2022),
                {**_added("step2", "step1", "provider", operation="mean"), "period": "all"},
                _rank("step3", "step2", "latest"),
            ],
        ),
        (
            _ranked(rank_by=["origin"], aggregation="max", limit=3, **_WINDOW),
            [
                _where_step("step0", "in0", column="period", comparison=">=", value=2020),
                _where_step("step1", "step0", column="period", comparison="<=", value=2022),
                _added("step2", "step1", "provider", operation="max"),
                _rank("step3", "step2", _SPAN, operation="max"),
            ],
        ),
        (
            _ranked(
                rank_by=["origin"],
                aggregation="sum",
                allow_sparse_breakdowns=True,
                limit=3,
                **_YEAR,
            ),
            [
                _LINES_2022,
                _added("step1", "step0", "provider"),
                _rank("step2", "step1", 2022, allow_sparse=True),
            ],
        ),
        (
            _ranked(rank_by=["origin"], aggregation="sum", per_period=True, **_YEAR),
            [
                _LINES_2022,
                _added("step1", "step0", "provider"),
                _rank("step2", "step1", "all", "all", per_period=True, output="position"),
            ],
        ),
        (
            ("aggregate", {"frame_ref": _AID, "aggregation": "mean", "group_by": ["origin"]}),
            [{**_aggregate("step0", "in0", "provider", operation="mean"), "period": "all"}],
        ),
        (
            ("aggregate", {"frame_ref": _AID, "aggregation": "max"}),
            [{**_aggregate("step0", "in0", operation="max"), "by": [], "period": "all"}],
        ),
        (
            _where(column="time_period", kind="ordered_threshold", op="gte", value=_latest(-4)),
            [_where_step("step0", "in0", column="period", comparison=">=", value={"latest": -4})],
        ),
        (
            _where(column="time_period", kind="ordered_threshold", op="eq", value=_latest(0)),
            [_where_step("step0", "in0", column="period", comparison="=", value="latest")],
        ),
    ],
)
def test_each_form_over_years_and_groups_is_one_step(
    call: Call, steps: list[dict[str, Any]]
) -> None:
    derive = _compiled(call)

    assert isinstance(derive, Derive), derive
    assert derive.steps == steps


def test_a_rank_of_one_year_of_rates_reads_each_line_s_own_value() -> None:
    year = {digit: _frame(digit, replace(_FRAMES[digit], one_period=True)) for digit in "ad"}

    derive = _compiled(
        (
            "quotient_of",
            {"frame_ref": _AID, "denominator_frame_ref": _DEBT, "numerator_by": ["origin"]},
        ),
        ("rank", {"frame_ref": _result(0), "rank_by": ["origin"]}),
        frames=_frames(**year),
    )

    # The mean of the one value a line has. The engine refuses the default, a sum.
    assert isinstance(derive, Derive), derive
    assert derive.steps[1] == _rank("step1", "step0", "all", "all", operation="mean")


_PER_PERSON = ComposedUnit(
    numerator=UnitRequest("USD", "current"), denominator=StatVarPart("dcid:Count_Person")
)


@pytest.mark.parametrize(
    ("values", "unit"),
    [(Values.POSITIONS, None), (Values.RATES, None), (None, _PER_PERSON)],
    ids=["positions", "rates", "a-ratio-by-its-unit-alone"],
)
def test_values_with_no_sum_are_reduced_to_the_pairs_by_a_mean(
    values: Values | None, unit: ComposedUnit | None
) -> None:
    """No build adds them up, and each group has one."""
    frame = _frame("a", replace(_FRAMES["a"], values=values), rows=RowFacts(unit=unit))
    sides = {
        "left_entity": {"origin": "country/DEU"},
        "right_entity": {"origin": "country/FRA"},
    }

    derive = _compiled(
        ("compare", {"frame_ref": _AID, **sides, "on": ["destination"]}), frames=_frames(a=frame)
    )

    assert isinstance(derive, Derive), derive
    added = [step["operation"] for step in derive.steps if step["op"] == "aggregate"]
    assert added == ["mean", "mean"]


def test_a_side_with_more_keys_than_the_pairs_is_reduced_to_them() -> None:
    derive = _compiled(
        (
            "compare",
            {
                "frame_ref": _SECTOR,
                "left_entity": {"destination": "country/GHA"},
                "right_entity": {"destination": "country/KEN"},
                "on": ["stat_var_crsPurpose"],
            },
        ),
        frames=_frames(f=_frame("f", _lines("crsPurpose", "recipient"), rows=RowFacts())),
    )

    assert isinstance(derive, Derive), derive
    # A step that adds no rows has no coverage floor to waive.
    assert derive.steps == [
        _filter("step0", "in0", "recipient", "country/KEN"),
        _aggregate("step1", "step0", "crsPurpose"),
        _filter("step2", "in0", "recipient", "country/GHA"),
        _aggregate("step3", "step2", "crsPurpose"),
        _pair("step4", "compare", "step1", "step3", operation="difference"),
    ]


def _level(name: str, source: str, column: str, **members: Any) -> dict[str, Any]:
    return _where_step(name, source, column=column, place_level="Country", **members)


@pytest.mark.parametrize(
    ("call", "steps"),
    [
        pytest.param(
            _ranked(place_level="Country", rank_by=["destination"], aggregation="sum", **_YEAR),
            [
                _level("step0", "in0", "recipient"),
                _where_step("step1", "step0", column="period", comparison="=", value=2022),
                _added("step2", "step1", "recipient"),
                _rank("step3", "step2", 2022, "all"),
            ],
            id="rank",
        ),
        # The level is of a party the call names, whatever class or type stands before it, and then
        # of the party of a type.
        pytest.param(
            (
                "aggregate",
                {
                    "frame_ref": _AID,
                    "aggregation": "sum",
                    "group_by": ["financingProvider_party_class", "destination", "time_period"],
                    "place_level": "Country",
                },
            ),
            [
                _level("step0", "in0", "recipient"),
                _aggregate("step1", "step0", "provider_party_class", "recipient"),
            ],
            id="class-before-a-party",
        ),
        pytest.param(
            (
                "aggregate",
                {
                    "frame_ref": _AID,
                    "aggregation": "sum",
                    "group_by": ["financingProvider_type", "destination", "time_period"],
                    "place_level": "Country",
                },
            ),
            [
                _level("step0", "in0", "recipient"),
                _aggregate("step1", "step0", "provider_type", "recipient"),
            ],
            id="type-before-a-party",
        ),
        pytest.param(
            (
                "aggregate",
                {
                    "frame_ref": _AID,
                    "aggregation": "sum",
                    "group_by": [
                        "financingProvider_party_class",
                        "financingRecipient_type",
                        "time_period",
                    ],
                    "place_level": "Country",
                },
            ),
            [
                _level("step0", "in0", "recipient"),
                _aggregate("step1", "step0", "provider_party_class", "recipient_type"),
            ],
            id="class-before-a-type",
        ),
        pytest.param(
            _ranked(
                place_level="Country",
                rank_by=["financingProvider_party_class"],
                partition_by=["destination"],
                aggregation="sum",
                **_YEAR,
            ),
            [
                _level("step0", "in0", "recipient"),
                _where_step("step1", "step0", column="period", comparison="=", value=2022),
                _added("step2", "step1", "provider_party_class", "recipient"),
                _rank("step3", "step2", 2022, "all", partition_by=["recipient"]),
            ],
            id="rank-of-a-class-within-a-party",
        ),
        # A keyed total has the level of its own column, and a pooled one that of its places.
        pytest.param(
            (
                "share_of",
                {
                    "frame_ref": _AID,
                    "denominator_frame_ref": _PEOPLE,
                    "numerator_by": ["destination"],
                    "place_level": "Country",
                },
            ),
            [
                _level("step0", "in0", "recipient"),
                _level("step1", "in1", "place"),
                _share("step2", "step0", "step1", by="recipient", match="pooled"),
            ],
            id="share",
        ),
        pytest.param(
            _where(
                column="financingRecipient_type", kind="place_level", level="Country", strict=True
            ),
            [_level("step0", "in0", "recipient", strict=True)],
            id="filter",
        ),
    ],
)
def test_the_places_of_one_level_are_kept_by_a_filter(
    call: Call, steps: list[dict[str, Any]]
) -> None:
    derive = _compiled(call)

    assert isinstance(derive, Derive), derive
    assert derive.steps == steps


def test_a_step_two_others_read_is_written_once_under_one_input() -> None:
    share = {"frame_ref": _result(1), "denominator_frame_ref": _result(0)}

    derive = _compiled(
        _BY_RECIPIENT,
        # The same sum under another name, as a second verb of the unit would state it.
        _BY_RECIPIENT,
        ("share_of", {**share, "numerator_entity": {"destination": "country/KEN"}}),
    )

    assert isinstance(derive, Derive)
    assert derive.inputs == {"in0": _AID["spec_id"]}
    assert [step["op"] for step in derive.steps] == ["aggregate", "filter", "share"]
    assert derive.steps[2]["of"] == "step0"
    assert "match" not in derive.steps[2]


def test_a_verb_the_result_does_not_read_neither_shows_nor_refuses() -> None:
    steps = [
        VerbStep(ref=FrameRef(**_result(index)), op_spec=op_spec_of(op, arguments))
        for index, (op, arguments) in enumerate(
            [_BY_RECIPIENT, ("rank", {"frame_ref": _AID, "rank_by": ["origin"]})]
        )
    ]

    first = compile_derive(steps, frames=_frames(), result=steps[0].ref)
    second = compile_derive(steps, frames=_frames(), result=steps[1].ref)

    assert isinstance(first, Derive)
    assert first.steps == [_aggregate("step0", "in0", "recipient")]
    assert isinstance(second, DeriveRefusal)
    assert (second.reason, second.step) == (Reason.SEVERAL_PERIODS, steps[1].ref)


# --- The mapper of version 1 recipes ---------------------------------------------------

_SECTORS = _lines("recipient", "sector", columns={"provider"})
_OP_SPEC: TypeAdapter[Any] = TypeAdapter(OpSpec)


def _recipe_unit(
    recipe: Mapping[str, Any],
) -> tuple[list[VerbStep], dict[tuple[str, str], SourceFrame]]:
    """A stored recipe body as the verbs that computed it, over the frames its roots name."""
    steps: list[VerbStep] = []
    frames: dict[tuple[str, str], SourceFrame] = {}

    def ref_of(node: Mapping[str, Any]) -> dict[str, str]:
        if "root" in node:
            root = recipe["roots"][node["root"]]
            dataset = root["dataset"]
            # Two readings of one dataset version are two frames.
            ref = {"spec_id": dataset["spec_id"], "content_version": f"cv_{node['root']:032x}"}
            frames[ref["spec_id"], ref["content_version"]] = SourceFrame(
                dataset_id=dataset["spec_id"],
                version_id=dataset["content_version"],
                lines=_SECTORS,
            )
            return ref
        slots = {slot: ref_of(child) for slot, child in node["inputs"].items()}
        op_spec = node["op_spec"]
        built = _OP_SPEC.validate_python(
            {"verb": op_spec["verb"], **op_spec["parameters"], **slots}
        )
        ref = _result(len(steps))
        steps.append(VerbStep(ref=FrameRef(**ref), op_spec=built))
        return ref

    ref_of(recipe["tree"])
    return steps, frames


@pytest.mark.parametrize("case", _RECIPES, ids=[str(index) for index in range(len(_RECIPES))])
def test_a_calculation_and_its_mapped_recipe_have_one_definition(case: dict[str, Any]) -> None:
    steps, frames = _recipe_unit(case["recipe"])

    derive = compile_derive(steps, frames=frames, result=steps[-1].ref)

    assert isinstance(derive, Derive), derive
    mapped = {key: case["definition"][key] for key in ("inputs", "steps")}
    assert canonicalize(derive.body["derive"]) == canonicalize(mapped)


# --- The class and the type of a party ---------------------------------------------------------

_CLASS, _TYPE = "financingProvider_party_class", "financingProvider_type"
_OFFICIAL = {"kind": "category_match", "column": _CLASS, "values": ["official"]}
_BY_CLASS: Call = (
    "aggregate",
    {"frame_ref": _AID, "aggregation": "sum", "group_by": [_CLASS, "time_period"]},
)
_CLASS_2022 = _added("step1", "step0", "provider_party_class")


@pytest.mark.parametrize(
    ("calls", "steps"),
    [
        pytest.param([_BY_CLASS], [_aggregate("step0", "in0", "provider_party_class")], id="sum"),
        pytest.param(
            [
                (
                    "aggregate",
                    {
                        "frame_ref": _PEOPLE,
                        "aggregation": "sum",
                        "group_by": ["observationAbout_type", "time_period"],
                    },
                )
            ],
            [_aggregate("step0", "in0", "place_type")],
            id="sum-by-type-of-place",
        ),
        pytest.param(
            [_where(**_OFFICIAL)],
            [_filter("step0", "in0", "provider_party_class", "official")],
            id="filter",
        ),
        # A rank reads a class from the sum by it, so that no total counts in one.
        pytest.param(
            [_ranked(rank_by=[_CLASS], aggregation="sum", **_YEAR)],
            [_LINES_2022, _CLASS_2022, _rank("step2", "step1", 2022, "all")],
            id="rank",
        ),
        pytest.param(
            [_ranked(partition_by=[_CLASS], limit=1, **_YEAR)],
            [
                _aggregate("step0", "in0", "provider", "provider_party_class", "recipient"),
                _rank("step1", "step0", 2022, 1, partition_by=["provider_party_class"]),
            ],
            id="rank-within-a-class",
        ),
        pytest.param(
            [("share_of", {"frame_ref": _AID, "numerator_by": [_CLASS]})],
            [
                _added("step0", "in0", "provider_party_class"),
                _share("step1", "step0", "in0", by="provider_party_class", match="pooled"),
            ],
            id="share",
        ),
        pytest.param(
            [
                (
                    "share_of",
                    {"frame_ref": _AID, "numerator_entity": {_TYPE: "Country"}},
                )
            ],
            [
                _filter("step0", "in0", "provider_type", "Country"),
                _share("step1", "step0", "in0"),
            ],
            id="share-of-one-type",
        ),
        pytest.param(
            [
                _BY_CLASS,
                (
                    "compare",
                    {
                        "frame_ref": _result(0),
                        "left_entity": {_CLASS: "official"},
                        "right_entity": {_CLASS: "private"},
                        "on": {},
                    },
                ),
            ],
            [
                _aggregate("step0", "in0", "provider_party_class"),
                _filter("step1", "step0", "provider_party_class", "private"),
                _aggregate("step2", "step1"),
                _filter("step3", "step0", "provider_party_class", "official"),
                _aggregate("step4", "step3"),
                _pair("step5", "compare", "step2", "step4", operation="difference"),
            ],
            id="compare-two-classes",
        ),
        pytest.param(
            [
                _BY_CLASS,
                ("growth", {"frame_ref": _result(0), "entity_by": [_CLASS], **_WINDOW}),
            ],
            [
                _aggregate("step0", "in0", "provider_party_class"),
                {
                    "as": "step1",
                    "op": "growth",
                    "input": "step0",
                    "operation": "relative",
                    "period": _SPAN,
                },
            ],
            id="growth",
        ),
        pytest.param(
            [
                _BY_CLASS,
                ("share_of", {"frame_ref": _AID, "numerator_by": [_CLASS]}),
                (
                    "join",
                    {
                        "frame_ref": _result(0),
                        "right_frame_ref": _result(1),
                        "join_keys": [_CLASS],
                    },
                ),
            ],
            [
                _aggregate("step0", "in0", "provider_party_class"),
                _added("step1", "in0", "provider_party_class"),
                _share("step2", "step1", "in0", by="provider_party_class", match="pooled"),
                _pair("step3", "join", "step0", "step2", by="provider_party_class"),
            ],
            id="join",
        ),
    ],
)
def test_a_class_or_type_is_read_by_a_sum_or_a_filter_before_any_other_step(
    calls: list[Call], steps: list[dict[str, Any]]
) -> None:
    derive = _compiled(*calls)

    assert isinstance(derive, Derive), derive
    assert derive.body["derive"]["steps"] == steps


# Two official donors, a private one, and a total of official ones whose members are not known, so
# a sum that reads no class counts it beside them.
_DONOR, _WORD = "financingProvider", "provider_party_class"
_GIVEN = Frame.build(
    role_keys=[_DONOR, f"{_DONOR}_party_kind", _WORD],
    rows=[
        {
            "stat_var": "dcid:ODA",
            _DONOR: donor,
            f"{_DONOR}_party_kind": kind,
            _WORD: of_class,
            "time_period": year,
            "unit": "dcid:USDollar",
            "value": value * times,
        }
        for donor, kind, of_class, value in (
            ("country/DEU", "party", "official", 100.0),
            ("country/FRA", "party", "official", 200.0),
            ("Arcadia", "party", "private", 50.0),
            ("DACOfficialDonors", "total", "official", 300.0),
        )
        for year, times in (("2021", 1), ("2022", 3))
    ],
)
_MEMBERS_UNKNOWN = Memberships(
    parties=lambda total: None,
    places=lambda role, one, other, period: None,
    party=lambda party: None,
    series=None,
    single=lambda role, member: False,
    inside=lambda *parties: False,
)


def _summed(frame: Frame, *by: str) -> Frame:
    return run_aggregate(
        frame, group_by=[*by, "time_period"], aggregation="sum", memberships=_MEMBERS_UNKNOWN
    ).frame


def _ranks(frame: Frame, *by: str, **within: Any) -> Frame:
    return run_rank(
        frame,
        rank_by=by,
        aggregation=None,
        window_start="2022",
        window_end="2022",
        ascending=False,
        memberships=_MEMBERS_UNKNOWN,
        **within,
    ).frame


def _shares(frame: Frame, whole: Frame, *by: str) -> Frame:
    return run_share_of(
        frame,
        whole,
        stat_var="dcid:Share",
        numerator_entity={},
        denominator_entity={},
        numerator_by=by,
        memberships=_MEMBERS_UNKNOWN,
    ).frame


def _computed(steps: Sequence[Mapping[str, Any]]) -> Frame:
    """What the engine gives for `steps` over `_GIVEN`."""
    frames = {"in0": _GIVEN}
    for step in steps:
        source, by = frames[step["input"]], step.get("by", ())
        by = [_DONOR if word == "provider" else word for word in ([by] if by == _WORD else by)]
        match step["op"]:
            case "filter":
                year = str(step["where"]["value"])
                kept = OrderedThresholdPredicate(column="time_period", op="eq", value=year)
                made = run_filter(source, predicates=[kept]).frame
            case "aggregate":
                made = _summed(source, *by)
            case "rank":
                within = step.get("partition_by", [])
                made = _ranks(
                    source,
                    *({_DONOR, _WORD}.intersection(source.columns) - {*within}),
                    partition_by=within,
                    limit=None if step["limit"] == "all" else step["limit"],
                )
            case op:
                assert op == "share"
                made = _shares(source, frames[step["of"]], *by)
        frames[step["as"]] = made
    return frames[steps[-1]["as"]]


@pytest.mark.parametrize(
    ("call", "direct"),
    [
        (_BY_CLASS, lambda: _summed(_GIVEN, _WORD)),
        # The engine's own rank by a class adds the total to its members. The API refuses it.
        (
            _ranked(rank_by=[_CLASS], aggregation="sum", **_YEAR),
            lambda: _ranks(_summed(_GIVEN, _WORD), _WORD),
        ),
        (
            _ranked(rank_by=["origin"], partition_by=[_CLASS], limit=1, **_YEAR),
            lambda: _ranks(_GIVEN, _DONOR, partition_by=[_WORD], limit=1),
        ),
        (
            ("share_of", {"frame_ref": _AID, "numerator_by": [_CLASS]}),
            lambda: _shares(_GIVEN, _GIVEN, _WORD),
        ),
    ],
    ids=["sum", "rank", "rank-within-a-class", "share"],
)
def test_a_class_has_the_figures_the_engine_gives_for_the_same_call(
    call: Call, direct: Callable[[], Frame]
) -> None:
    derive = _compiled(call, frames=_frames(a=_frame("a", _lines("provider"))))
    assert isinstance(derive, Derive), derive

    def rows(frame: Frame) -> list[tuple[Any, ...]]:
        columns = (_WORD, "time_period", "value")
        return sorted(tuple(row[name] for name in columns) for row in frame.table.to_pylist())

    found = rows(_computed(derive.steps))

    assert found == rows(direct())
    assert {row[0] for row in found} == {"official", "private"}


# --- Refusals ----------------------------------------------------------------------------


_RATE: Call = (
    "quotient_of",
    {"frame_ref": _AID, "denominator_frame_ref": _DEBT, "numerator_by": ["origin"]},
)
_PART: Call = (
    "share_of",
    {"frame_ref": _AID, "denominator_frame_ref": _DEBT, "numerator_by": ["origin"]},
)
_POSITIONS = _ranked(per_period=True)
_MOVED: Call = (
    "growth",
    {
        "frame_ref": _result(0),
        "entity_by": ["origin", "destination"],
        "change": "absolute",
        **_WINDOW,
    },
)
_MANY = {f"key{index}": f"key{index}" for index in range(9)}


@pytest.mark.parametrize(
    ("calls", "reason"),
    [
        # Forms `/v2` has no step for.
        (
            [
                _ranked(
                    frame_ref=_SECTOR,
                    rank_by=["destination"],
                    partition_by=["stat_var_crsPurpose"],
                    **_YEAR,
                )
            ],
            Reason.PARTITION_EVERY_KEY,
        ),
        (
            [_where(**{**_OFFICIAL, "column": "financingProvider_party_kind"})],
            Reason.PARTY_ATTRIBUTE,
        ),
        (
            [
                (
                    "aggregate",
                    {"frame_ref": _AID, "aggregation": "sum", "group_by": ["stat_var"]},
                )
            ],
            Reason.STAT_VAR,
        ),
        # A level of a place, over a frame of donors and recipients.
        (
            [("aggregate", {"frame_ref": _AID, "aggregation": "sum", "place_level": "Country"})],
            Reason.COLUMN_UNKNOWN,
        ),
        ([_ranked(rank_by=["financingProvider_party_whole"], **_YEAR)], Reason.PARTY_ATTRIBUTE),
        # A class has a line for each of its donors until a sum adds them.
        ([_ranked(rank_by=[_CLASS], **_YEAR)], Reason.SEVERAL_SERIES),
        # The class of a party a sum dropped.
        (
            [_BY_RECIPIENT, ("filter", {"frame_ref": _result(0), "predicates": [_OFFICIAL]})],
            Reason.COLUMN_UNKNOWN,
        ),
        # The class of a party the dataset left out is read once the dataset opens it.
        (
            [("aggregate", {"frame_ref": _SECTOR, "aggregation": "sum", "group_by": [_CLASS]})],
            Reason.ROLE_NOT_OPEN,
        ),
        # A join by a class matches one line for each of them, and a side here has its donors too.
        (
            [
                _BY_CLASS,
                (
                    "join",
                    {"frame_ref": _result(0), "right_frame_ref": _AID, "join_keys": [_CLASS]},
                ),
            ],
            Reason.SEVERAL_SERIES,
        ),
        # A class says no party to keep at a level, and the frame has no place.
        ([_ranked(rank_by=[_CLASS], place_level="Country", **_YEAR)], Reason.COLUMN_UNKNOWN),
        # A sum leaves out parties, and no class of them.
        (
            [
                (
                    "aggregate",
                    {
                        "frame_ref": _AID,
                        "aggregation": "sum",
                        "leave_out": [{"column": _CLASS, "values": ["official"]}],
                    },
                )
            ],
            Reason.LEAVE_OUT_ATTRIBUTE,
        ),
        (
            [
                ("growth", {"frame_ref": _DEBT, **_WINDOW}),
                _ranked(frame_ref=_result(0), rank_by=["destination"], per_period=True),
            ],
            Reason.RANK_PER_SPAN,
        ),
        # A rank of several years for each line states how to reduce them.
        ([_ranked(limit=3)], Reason.SEVERAL_PERIODS),
        ([_ranked(limit=3, **_WINDOW)], Reason.SEVERAL_PERIODS),
        # Positions are no amounts, and rates have no sum.
        ([_POSITIONS, _ranked(frame_ref=_result(0), **_YEAR)], Reason.POSITIONS),
        ([_POSITIONS, ("share_of", {"frame_ref": _result(0)})], Reason.POSITIONS),
        (
            [
                _POSITIONS,
                (
                    "growth",
                    {
                        "frame_ref": _result(0),
                        "entity_by": ["origin", "destination"],
                        **_WINDOW,
                    },
                ),
            ],
            Reason.POSITIONS,
        ),
        # A change in positions is no amount either.
        (
            [_POSITIONS, _MOVED, _ranked(frame_ref=_result(1), limit=3)],
            Reason.POSITIONS,
        ),
        ([_POSITIONS, _MOVED, ("share_of", {"frame_ref": _result(1)})], Reason.POSITIONS),
        # A join has the columns it matches on and no other.
        (
            [
                ("join", {"frame_ref": _AID, "right_frame_ref": _DEBT}),
                (
                    "aggregate",
                    {
                        "frame_ref": _result(0),
                        "aggregation": "sum",
                        "group_by": ["origin", "time_period"],
                    },
                ),
            ],
            Reason.COLUMN_UNKNOWN,
        ),
        (
            [
                _RATE,
                (
                    "aggregate",
                    {"frame_ref": _result(0), "aggregation": "sum", "group_by": ["time_period"]},
                ),
            ],
            Reason.RATE_SUM,
        ),
        (
            [_RATE, _ranked(frame_ref=_result(0), rank_by=["origin"], aggregation="sum")],
            Reason.RATE_SUM,
        ),
        (
            [
                _RATE,
                (
                    "sum_of",
                    {
                        "frame_ref": _result(0),
                        "right_frame_ref": _result(0),
                        "on": ["origin"],
                    },
                ),
            ],
            Reason.RATE_SUM,
        ),
        # Shares of one year add up, and those of several years do not.
        (
            [
                _PART,
                (
                    "aggregate",
                    {"frame_ref": _result(0), "aggregation": "sum", "group_by": ["origin"]},
                ),
            ],
            Reason.RATE_SUM,
        ),
        ([_RATE, ("share_of", {"frame_ref": _result(0)})], Reason.RATE_DIVIDED),
        (
            [
                _POSITIONS,
                (
                    "aggregate",
                    {
                        "frame_ref": _result(0),
                        "aggregation": "sum",
                        "group_by": ["origin", "time_period"],
                    },
                ),
            ],
            Reason.POSITIONS,
        ),
        (
            [
                (
                    "aggregate",
                    {
                        "frame_ref": _AID,
                        "aggregation": "sum",
                        "group_by": ["origin", "financingExtender", "time_period"],
                    },
                )
            ],
            Reason.COLUMN_AMBIGUOUS,
        ),
        (
            [
                (
                    "share_of",
                    {"frame_ref": _AID, "numerator_by": [*_MANY], "denominator_by": _MANY},
                )
            ],
            Reason.TOO_MANY_KEYS,
        ),
        (
            [
                (
                    "aggregate",
                    {"frame_ref": _AID, "aggregation": "mode", "group_by": ["time_period"]},
                )
            ],
            Reason.AGGREGATION_UNKNOWN,
        ),
        ([_ranked(rank_by=["sector"], **_YEAR)], Reason.COLUMN_UNKNOWN),
        (
            [
                (
                    "share_of",
                    {
                        "frame_ref": _AID,
                        "numerator_by": ["origin", "destination"],
                        "denominator_by": {"origin": "origin"},
                    },
                )
            ],
            Reason.PAIRING_INCOMPLETE,
        ),
        ([_where(column="value", kind="category_match", values=["1"])], Reason.FILTER_TYPE),
        (
            [_where(column="time_period", kind="ordered_threshold", op="gte", value="2020-06")],
            Reason.PERIOD_NOT_YEAR,
        ),
        ([("filter", {"frame_ref": _result(9), "predicates": []})], Reason.FRAME_UNKNOWN),
        ([("filter", {"frame_ref": _AID, "predicates": []})], Reason.NO_STEP),
        ([("join", {"frame_ref": _AID, "right_frame_ref": _AID})], Reason.JOIN_WITH_ITSELF),
        # A donor column the definition leaves unbound is on the frame and in no step's reach.
        (
            [
                (
                    "aggregate",
                    {
                        "frame_ref": _SECTOR,
                        "aggregation": "sum",
                        "group_by": ["origin", "time_period"],
                    },
                )
            ],
            Reason.ROLE_NOT_OPEN,
        ),
        # Growth, a rank with no aggregation and a comparison add up no series.
        ([("growth", {"frame_ref": _AID, "entity_by": ["origin"], **_WINDOW})], "several_series"),
        ([_ranked(rank_by=["origin"], **_YEAR)], Reason.SEVERAL_SERIES),
        ([("sum_of", {"frame_ref": _AID, "right_frame_ref": _DEBT})], Reason.SEVERAL_SERIES),
        (
            [
                ("growth", {"frame_ref": _DEBT, **_WINDOW}),
                ("growth", {"frame_ref": _result(0), **_WINDOW}),
            ],
            Reason.SPAN_PERIODS,
        ),
        (
            [
                (
                    "aggregate",
                    {
                        "frame_ref": _AID,
                        "aggregation": "sum",
                        "group_by": ["time_period"],
                        "unit": "Euro",
                    },
                )
            ],
            Reason.UNIT_PIN,
        ),
    ],
)
def test_each_form_with_no_step_is_refused_by_name(calls: list[Call], reason: str) -> None:
    refusal = _compiled(*calls)

    assert isinstance(refusal, DeriveRefusal), refusal
    assert refusal.reason == reason
    if reason in API_GAPS:
        assert API_GAPS[Reason(reason)][1] in refusal.detail


@pytest.mark.parametrize(
    ("frames", "reason"),
    [
        ({"a": _frame("a", depth=MAX_DEPTH)}, Reason.TOO_DEEP),
        ({"a": _frame("a"), "d": _frame("d", dataset_id=_AID["spec_id"], version_id="cv_1")}, None),
    ],
)
def test_a_frame_too_deep_or_at_two_versions_is_refused(
    frames: dict[str, SourceFrame], reason: Reason | None
) -> None:
    refusal = _compiled(
        ("share_of", {"frame_ref": _AID, "denominator_frame_ref": _DEBT}),
        frames=_frames(**frames),
    )

    assert isinstance(refusal, DeriveRefusal)
    assert refusal.reason == (reason or Reason.SEVERAL_VERSIONS)
    assert ("Call get_data on" in refusal.detail) is (reason is None)


# --- Frames that nest too deep ---------------------------------------------------------------

_YEARLY = {"group_by": ["origin", "destination", "time_period"], "aggregation": "sum"}
_ALL_DONORS = {"group_by": ["destination", "time_period"], "aggregation": "sum"}
_HEALTH, _EDUCATION = _AID, _SECTOR
_SECTORS_BY_DONOR = {
    digit: _frame(digit, _lines("provider", "recipient", "crsPurpose"), rows=_ROWS["a"])
    for digit in "af"
}


type _Made = dict[str, tuple[SourceFrame, Derive]]


def _apart(*calls: Call, frames: Mapping[tuple[str, str], SourceFrame]) -> _Made:
    """The frame and the definition of each of `calls` made on its own, as the tools make them: every result is a
    dataset of its own, `spec_` and the call's index, that the later calls read."""
    held, made = dict(frames), {}
    for index, (op, arguments) in enumerate(calls):
        ref = FrameRef(**_result(index))
        step = VerbStep(
            ref=ref, op_spec=op_spec_of(op, arguments), place_level=arguments.get("place_level")
        )
        derive = compile_derive([step], frames=held, result=ref)
        assert isinstance(derive, Derive), derive
        assert derive.depth <= MAX_DEPTH
        assert len(derive.steps) <= MAX_STEPS
        frame = SourceFrame(
            dataset_id=f"spec_{index}",
            version_id=f"cv_{index}",
            lines=derive.lines,
            rows=derive.rows,
            depth=derive.depth,
            definition=definition_at(derive.depth, inputs=derive.sources, steps=derive.steps),
        )
        held[ref.spec_id, ref.content_version] = frame
        made[frame.dataset_id] = frame, derive
    return made


def _tree(derive: Derive, made: _Made, name: str | None = None) -> Any:
    """What `derive` computes, every dataset of `made` in it replaced by its
    own steps, down to the versions of base datasets."""
    name = name or derive.steps[-1]["as"]
    step = next((step for step in derive.steps if step["as"] == name), None)
    if step is None:
        frame = derive.sources[name]
        if frame.dataset_id in made:
            return _tree(made[frame.dataset_id][1], made)
        return frame.dataset_id, frame.version_id
    reads = {side: _tree(derive, made, step[side]) for side in ("input", "of") if side in step}
    return {key: value for key, value in step.items() if key != "as"} | reads


# Variables summed, donors summed, and health plus education, each a dataset of its own.
_BOTH_SECTORS: list[Call] = [
    ("aggregate", {"frame_ref": _HEALTH, **_YEARLY}),
    ("aggregate", {"frame_ref": _EDUCATION, **_YEARLY}),
    ("aggregate", {"frame_ref": _result(0), **_ALL_DONORS}),
    ("aggregate", {"frame_ref": _result(1), **_ALL_DONORS}),
    (
        "sum_of",
        {"frame_ref": _result(2), "right_frame_ref": _result(3), "on": ["destination"]},
    ),
    (
        "sum_of",
        {
            "frame_ref": _result(0),
            "right_frame_ref": _result(1),
            "on": ["origin", "destination"],
        },
    ),
]
_NARROWED = {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 0}


@pytest.mark.parametrize(
    "calls",
    [
        # A donor's share of health and education aid: one side at depth 2, the whole at 3.
        [("share_of", {"frame_ref": _result(5), "denominator_frame_ref": _result(4)})],
        # Both sides at depth 3, which share what they read.
        [
            ("filter", {"frame_ref": _result(5), "predicates": [_NARROWED]}),
            ("share_of", {"frame_ref": _result(6), "denominator_frame_ref": _result(4)}),
        ],
        # One frame on both sides, and as the input of a longer chain.
        [
            (
                "share_of",
                {
                    "frame_ref": _result(4),
                    "denominator_frame_ref": _result(4),
                    "numerator_entity": {"destination": "country/NPL"},
                },
            ),
            ("filter", {"frame_ref": _result(6), "predicates": [_NARROWED]}),
            ("aggregate", {"frame_ref": _result(7), "group_by": [], "aggregation": "mean"}),
        ],
    ],
    ids=["one-deep-side", "two-deep-sides", "five-steps-over-one-deep-frame"],
)
def test_steps_made_one_at_a_time_compute_what_one_unit_of_them_does(calls: list[Call]) -> None:
    calls = [*_BOTH_SECTORS, *calls]
    frames = _frames(**_SECTORS_BY_DONOR)

    made = _apart(*calls, frames=frames)

    unit = _compiled(*calls, frames=frames)
    assert isinstance(unit, Derive)
    last, apart = made[f"spec_{len(calls) - 1}"]
    assert _tree(apart, made) == _tree(unit, {})
    assert (last.lines, last.rows) == (unit.lines, unit.rows)
    contents = [canonicalize({k: v for k, v in s.items() if k != "as"}) for s in apart.steps]
    assert len(contents) == len(set(contents))


def test_only_a_frame_too_deep_to_be_an_input_is_written_out() -> None:
    """A shallower one keeps the definition that names it, and its build."""
    frames = _frames(**_SECTORS_BY_DONOR)

    made = _apart(*_BOTH_SECTORS, frames=frames)

    assert [frame.depth for frame, _ in made.values()] == [1, 1, 2, 2, 3, 2]
    assert made["spec_3"][0].definition is None
    assert made["spec_4"][1].inputs == {"in0": "spec_2", "in1": "spec_3"}


def _deep(digit: str, *steps: dict[str, Any], **versions: str) -> SourceFrame:
    """The frame `digit` at `MAX_DEPTH`: `steps` over the dataset `spec_read` at each of
    `versions`, by input name."""
    rows = RowFacts(unbound=frozenset({"recipient"}))
    inputs = {
        name: SourceFrame(
            dataset_id="spec_read",
            version_id=version,
            lines=_lines("provider"),
            rows=rows,
            depth=MAX_DEPTH - 1,
        )
        for name, version in versions.items()
    }
    lines = _after(steps, {name: read.lines for name, read in inputs.items()})
    definition = Definition(inputs=inputs, steps=steps)
    return _frame(digit, lines, rows=rows, depth=MAX_DEPTH, definition=definition)


_CUT = _filter("cut", "read", "provider", "country/DEU")


def test_a_written_out_frame_states_every_version_it_was_built_from() -> None:
    calls = "share_of", {"frame_ref": _AID, "denominator_frame_ref": _DEBT}
    older, newer = _deep("a", _CUT, read="cv_1"), _deep("d", _CUT, read="cv_2")

    alone = _compiled(calls, frames=_frames(a=older))
    both = _compiled(calls, frames=_frames(a=older, d=newer))

    assert isinstance(alone, Derive)
    assert isinstance(both, Derive)
    # Bare ids, which follow later data.
    assert set(alone.inputs.values()) == {"spec_read", _DEBT["spec_id"]}
    assert set(alone.versions["in0"]) == {"cv_1"}
    assert (both.inputs, {*both.versions["in0"]}) == ({"in0": "spec_read"}, {"cv_1", "cv_2"})


def test_a_role_a_written_out_frame_lacks_is_said_of_the_frame_the_call_names() -> None:
    call = "aggregate", {"frame_ref": _AID, **_ALL_DONORS}

    refusal = _compiled(call, frames=_frames(a=_deep("a", _CUT, read="cv_1")))

    assert isinstance(refusal, DeriveRefusal)
    assert (refusal.reason, refusal.dataset_id) == (Reason.ROLE_NOT_OPEN, _AID["spec_id"])


def test_a_calculation_too_long_to_write_out_says_how_to_shorten_it() -> None:
    floors = [
        {"as": f"s{i}", "op": "filter", "input": f"s{i - 1}" if i else "read", "where": where}
        for i in range(MAX_STEPS)
        for where in [{"column": "value", "comparison": ">", "value": i}]
    ]
    call = "filter", {"frame_ref": _AID, "predicates": [{**_NARROWED, "value": 99}]}

    within = _compiled(call, frames=_frames(a=_deep("a", *floors[1:], s0="cv_1")))
    refusal = _compiled(call, frames=_frames(a=_deep("a", *floors, read="cv_1")))

    assert isinstance(within, Derive)
    assert isinstance(refusal, DeriveRefusal)
    assert refusal.reason is Reason.TOO_MANY_STEPS
    # A second call would bring the same steps again.
    assert "two calls" not in refusal.detail
    assert "get_data" in refusal.detail


def _sums(count: int) -> tuple[list[Call], dict[tuple[str, str], SourceFrame]]:
    """A chain of sums over `count` datasets."""
    refs = [
        {"spec_id": f"spec_{index:032x}", "content_version": f"cv_{index:032x}"}
        for index in range(count)
    ]
    frames = {
        (ref["spec_id"], ref["content_version"]): SourceFrame(
            dataset_id=ref["spec_id"], version_id="cv_0", lines=_lines()
        )
        for ref in refs
    }
    calls: list[Call] = []
    for index, ref in enumerate(refs[1:]):
        left = refs[0] if index == 0 else _result(index - 1)
        calls.append(("sum_of", {"frame_ref": left, "right_frame_ref": ref}))
    return calls, frames


def _above(*floors: int) -> Call:
    predicates = [
        {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": floor}
        for floor in floors
    ]
    return "filter", {"frame_ref": _DEBT, "predicates": predicates}


def _doubled(times: int) -> list[Call]:
    """A series added to itself `times` times over, two nodes more at each step."""
    refs = [_DEBT, *map(_result, range(times))]
    return [("sum_of", {"frame_ref": ref, "right_frame_ref": ref}) for ref in refs[:-1]]


@pytest.mark.parametrize(
    ("within", "over", "reason"),
    [
        (_sums(MAX_INPUTS), _sums(MAX_INPUTS + 1), Reason.TOO_MANY_INPUTS),
        (
            ([_above(*range(20))], _frames()),
            ([_above(*range(21))], _frames()),
            Reason.TOO_MANY_STEPS,
        ),
        ((_doubled(5), _frames()), (_doubled(6), _frames()), Reason.TOO_MANY_NODES),
    ],
)
def test_a_derive_past_a_bound_is_refused(within: Any, over: Any, reason: Reason) -> None:
    assert isinstance(_compiled(*within[0], frames=within[1]), Derive)
    refusal = _compiled(*over[0], frames=over[1])

    assert isinstance(refusal, DeriveRefusal)
    assert (refusal.reason, refusal.step) == (reason, None)


# --- Recorded calls ------------------------------------------------------------------------


def _named_columns(op_spec: Any) -> tuple[set[str], set[str]]:
    """The role columns an op-spec names on its `frame_ref` side and on its other side."""
    stated = op_spec.model_dump(mode="json")
    left: set[str] = set()
    for name in ("group_by", "entity_by", "rank_by", "partition_by", "numerator_by", "join_keys"):
        left.update(stated.get(name) or ())
    for predicate in stated.get("predicates") or ():
        left.add(predicate["column"].removesuffix("_type"))
    left.update(one["column"] for one in stated.get("leave_out") or ())
    left |= {*(stated.get("left_entity") or {}), *(stated.get("numerator_entity") or {})}
    right = {*(stated.get("right_entity") or {}), *(stated.get("denominator_entity") or {})}
    right |= {*(stated.get("denominator_by") or {}).values()}
    right |= {*(stated.get("right_keys") or {}).values()} or set(stated.get("join_keys") or ())
    on = stated.get("on") or {}
    data, other = (right, left) if stated["verb"] == "compare" else (left, right)
    data |= {*on}
    other |= {*on.values()}
    return left - {"time_period", "value"}, right - {"time_period", "value"}


def _recorded(call: dict[str, Any]) -> str:
    """What a recorded call compiles to. The recording holds no fact of its frames, so each has
    the columns the call names as keys, the unit the call pins, whose build says whether it adds up,
    and one year when the call
    ranks it by neither a year nor an aggregation."""
    if "refused" in call["sent"]:
        return "no op-spec"
    op_spec: Any = op_spec_of(call["op"], call["arguments"])
    first = op_spec.frame_ref
    second = (
        getattr(op_spec, "right_frame_ref", None)
        or getattr(op_spec, "denominator_frame_ref", None)
        or first
    )
    left_unit, right_unit = (
        next((unit for name in names if (unit := getattr(op_spec, name, None))), None)
        for names in (
            ("unit", "left_unit", "numerator_unit"),
            ("right_unit", "denominator_unit"),
        )
    )
    one_period = call["op"] == "rank" and op_spec.aggregation is None and not op_spec.per_period
    keys: dict[tuple[str, str], set[str]] = {}
    units: dict[tuple[str, str], Any] = {}
    sides = zip((first, second), _named_columns(op_spec), (left_unit, right_unit), strict=True)
    for ref, columns, unit in sides:
        pair = (ref.spec_id, ref.content_version)
        keys.setdefault(pair, set()).update(columns)
        units[pair] = units.get(pair) or unit
    frames = {
        pair: SourceFrame(
            dataset_id=pair[0],
            version_id=pair[1],
            lines=_lines(
                *map(step_word, columns),
                values=None if isinstance(units[pair], ComposedUnit) else Values.AMOUNTS,
                one_period=one_period,
            ),
            rows=RowFacts(unit=units[pair]),
        )
        for pair, columns in keys.items()
    }
    step = VerbStep(
        ref=FrameRef(**_dataset("0")),
        op_spec=op_spec,
        place_level=call["arguments"].get("place_level"),
    )
    outcome = compile_derive([step], frames=frames, result=step.ref)
    return "compiled" if isinstance(outcome, Derive) else outcome.reason


def test_the_recorded_calls_compile_or_are_refused_by_name() -> None:
    outcomes = Counter(map(_recorded, _CALLS))

    assert outcomes == {
        "compiled": 155,
        "no op-spec": 43,
        # Joins that name no key, over frames whose columns the recording does not hold.
        Reason.COLUMN_UNKNOWN: 5,
        # A frame paired with itself by two of its own columns.
        Reason.SEVERAL_SERIES: 2,
        Reason.SEVERAL_VERSIONS: 1,
        # A filter with no predicate.
        Reason.NO_STEP: 1,
    }


def test_several_series_are_named_by_the_columns_of_the_side_that_has_them() -> None:
    call: Call = ("sum_of", {"frame_ref": _AID, "right_frame_ref": _DEBT})
    refused = _compiled(call)
    assert isinstance(refused, DeriveRefusal)
    named = {
        "a": {"provider": "financingProvider", "recipient": "financingRecipient"},
        "d": {"provider": "origin", "recipient": "destination"},
    }

    refusal = refusal_of_compile(
        refused,
        op_spec=op_spec_of(*call),
        sources={d: Source(frame=_frame(d), columns=columns) for d, columns in named.items()},
        behind={},
    )

    assert "financingProvider" in refusal.fix["differing_columns"]
    assert "origin" not in refusal.fix["differing_columns"]
    assert refusal.fix["several_in"] == _AID["spec_id"]


# --- Lines ---------------------------------------------------------------------------------


@pytest.mark.parametrize("unit", [UnitRequest("USD", "constant", 2020), None])
def test_a_pin_is_answered_by_the_unit_of_the_lines(unit: UnitRequest | None) -> None:
    pin = {"currency": "USD", "prices": "constant", "base_year": 2020}

    outcome = _compiled(
        ("growth", {"frame_ref": _DEBT, "unit": pin, **_WINDOW}),
        frames=_frames(d=_frame("d", rows=RowFacts(unit=unit))),
    )

    assert isinstance(outcome, DeriveRefusal) == (unit is None)


def test_a_derived_dataset_has_the_lines_its_compile_gave() -> None:
    derive = _compiled(
        _BY_RECIPIENT,
        (
            "quotient_of",
            {
                "frame_ref": _result(0),
                "denominator_frame_ref": _PEOPLE,
                "numerator_by": ["destination"],
                "denominator_by": {"destination": "observationAbout"},
            },
        ),
        ("growth", {"frame_ref": _result(1), "entity_by": ["destination"], **_WINDOW}),
    )
    assert isinstance(derive, Derive)
    inputs = {"in0": _FRAMES["a"], "in1": _FRAMES["e"]}

    assert _after(derive.steps, inputs) == derive.lines
    assert (derive.lines.keys, derive.lines.kind) == ({"recipient"}, "span")


@pytest.mark.parametrize(
    ("stated", "columns", "unbound"),
    [
        (
            as_input("recipient", single=["provider"], summed=["crsPurpose"]),
            ("origin", "destination"),
            set(),
        ),
        # A column of the frame that no step can name, and one the frame does not have.
        (
            as_input("recipient", unstated=["provider"]),
            ("destination", "origin", "observationAbout"),
            {"provider", "place"},
        ),
        # What a later contract may state.
        (
            as_input(columns=[{"name": "place", "state": "other"}]),
            ("observationAbout",),
            {"place"},
        ),
    ],
    ids=["all-named", "unbound", "unknown"],
)
def test_the_columns_a_definition_leaves_out_are_unbound(
    stated: dict[str, Any], columns: tuple[str, ...], unbound: set[str]
) -> None:
    lines = read_as_input(stated)

    assert dataset_rows(lines, columns=columns, unit=None).unbound == unbound


@pytest.mark.parametrize(
    ("one_member", "one_period", "refused"),
    [
        (["provider"], True, None),
        ([], True, Reason.SEVERAL_SERIES),
        (["provider"], False, Reason.SEVERAL_PERIODS),
    ],
    ids=["one-donor-one-year", "several-donors", "several-years"],
)
def test_a_rank_by_sector_reads_one_donor_and_one_year_from_the_dataset(
    one_member: list[str], one_period: bool, refused: Reason | None
) -> None:
    stated = as_input("provider", "crsPurpose", one_member=one_member, one_period=one_period)
    lines = read_as_input(stated)
    rank = ("rank", {"frame_ref": _dataset("a"), "rank_by": ["stat_var_crsPurpose"]})

    outcome = _compiled(rank, frames=_frames(a=_frame("a", lines)))

    assert (outcome.reason if isinstance(outcome, DeriveRefusal) else None) == refused


def test_the_bounds_of_a_derive_are_the_contracts() -> None:
    bounds = contract()["x-input-bounds"]
    by = contract()["components"]["schemas"]["StoredDerivedV2_Compare"]["properties"]["by"]
    keys = {form["maxItems"] for form in by["anyOf"] if "maxItems" in form}

    assert (
        bounds["derive_inputs"],
        bounds["derive_steps"],
        bounds["derive_depth"],
        bounds["derive_nodes"],
    ) == (MAX_INPUTS, MAX_STEPS, MAX_DEPTH, MAX_NODES)
    assert keys == {MAX_KEYS}


def test_every_gap_has_a_reason_no_other_table_names() -> None:
    assert all(gap and edit for gap, edit in API_GAPS.values())
    assert set(API_GAPS) < set(Reason)


@pytest.mark.parametrize(
    "other_version", ["cv_0", "cv_other"], ids=["same-version-latest", "different-version"]
)
def test_a_saved_source_cannot_share_a_dataset_with_latest_or_another_version(
    other_version: str,
) -> None:
    fixed = _frame("a", _lines("recipient"), version_id="cv_0", fixed=True)
    other = replace(fixed, version_id=other_version, fixed=False)
    frames = {
        (_AID["spec_id"], _AID["content_version"]): fixed,
        (_DEBT["spec_id"], _DEBT["content_version"]): other,
    }
    outcome = _compiled(
        ("compare", {"frame_ref": _AID, "right_frame_ref": _DEBT, "on": ["destination"]}),
        frames=frames,
    )
    assert isinstance(outcome, DeriveRefusal)
    assert outcome.reason == Reason.SEVERAL_VERSIONS


def test_a_saved_source_at_the_depth_limit_is_not_expanded() -> None:
    frame = _frame("a", depth=MAX_DEPTH, fixed=True)
    outcome = _compiled(_BY_RECIPIENT, frames=_frames(a=frame))
    assert isinstance(outcome, DeriveRefusal)
    assert outcome.reason == Reason.TOO_DEEP
