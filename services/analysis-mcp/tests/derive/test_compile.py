"""`compile_derive`: the steps each verb becomes, the definitions it shares with dfo-apis'
mapper of version 1 recipes, and each refusal.

`fixtures/ops_recipe_definitions.json` holds recipe bodies as dfo-apis stores them, each
beside the definition `ops_decompile.decompile` maps it to. Every root there has the lines of
`_SECTORS`.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.derive.compile import (
    API_GAPS,
    MAX_DEPTH,
    MAX_INPUTS,
    Derive,
    DeriveRefusal,
    Reason,
    SourceFrame,
    VerbStep,
    compile_derive,
)
from analysis_mcp.derive.lines import Lines, base_lines, column_word
from analysis_mcp.opspec.models import OpSpec
from analysis_mcp.runner.verbs import op_spec_of
from common.materialisation.frame_ref import FrameRef
from dfo_spec_kit.identity import canonicalize
from pydantic import TypeAdapter

_FIXTURES = Path(__file__).parent.parent / "fixtures"
_CALLS: list[dict[str, Any]] = json.loads((_FIXTURES / "verb_call_arguments.json").read_text())
_RECIPES: list[dict[str, Any]] = json.loads((_FIXTURES / "ops_recipe_definitions.json").read_text())

type Call = tuple[str, dict[str, Any]]


def _lines(*keys: str, **fields: Any) -> Lines:
    named = {k: frozenset(v) if isinstance(v, set) else v for k, v in fields.items()}
    return Lines(keys=frozenset(keys), base=True, **named)


def _dataset(digit: str) -> dict[str, str]:
    return {"spec_id": "spec_" + digit * 32, "content_version": "cv_" + digit * 32}


def _result(index: int) -> dict[str, str]:
    """The frame reference the call at `index` of a unit gives its result."""
    return {"spec_id": f"ops_{index:032x}", "content_version": "ocv_" + "0" * 32}


# Aid by donor and recipient, a debt of one recipient, population of three places, and aid by
# sector to one recipient.
_AID, _DEBT, _PEOPLE, _SECTOR = (_dataset(digit) for digit in "adef")
_FRAMES = {
    "a": _lines("provider", "recipient", unit="CurrencyUSD"),
    "d": _lines(columns={"recipient"}, unit="CurrencyUSD"),
    "e": _lines("place"),
    "f": _lines("crsPurpose", columns={"recipient"}, unbound={"provider"}),
}


def _frames(**changes: SourceFrame) -> dict[tuple[str, str], SourceFrame]:
    frames = {
        digit: SourceFrame(dataset_id="spec_" + digit * 32, version_id="cv_0", lines=lines)
        for digit, lines in _FRAMES.items()
    }
    return {
        ("spec_" + digit * 32, "cv_" + digit * 32): frame
        for digit, frame in {**frames, **changes}.items()
    }


def _frame(digit: str, lines: Lines | None = None, **fields: Any) -> SourceFrame:
    fields = {"dataset_id": "spec_" + digit * 32, "version_id": "cv_0", **fields}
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


def _filter(name: str, source: str, column: str, *codes: str) -> dict[str, Any]:
    where = {"column": column, "in": list(codes)}
    return {"as": name, "op": "filter", "input": source, "where": where}


def _aggregate(name: str, source: str, *by: Any, operation: str = "sum") -> dict[str, Any]:
    by = by or ("period",)
    return {"as": name, "op": "aggregate", "input": source, "by": [*by], "operation": operation}


def _rank(name: str, source: str, period: object, limit: int = 3) -> dict[str, Any]:
    step = {"as": name, "op": "rank", "input": source, "by": "value", "order": "desc"}
    return {**step, "limit": limit, "period": period}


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
            [_aggregate("step0", "in0", "provider"), _rank("step1", "step0", {"last": 3})],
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
        # The other side has the donors, so dfo-apis would match on them.
        pytest.param(
            [("share_of", {"frame_ref": _AID, "numerator_by": ["origin"]})],
            [
                _aggregate("step0", "in0"),
                _pair(
                    "step1",
                    "share",
                    "in0",
                    "step0",
                    operation="share",
                    by="provider",
                    match="pooled",
                ),
            ],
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
            [
                _aggregate("step0", "in1", "recipient"),
                _pair(
                    "step1",
                    "share",
                    "in0",
                    "step0",
                    operation="quotient",
                    by="recipient",
                    match="keyed",
                ),
            ],
            id="keyed-by-one-member",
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
            [("join", {"frame_ref": _AID, "right_frame_ref": _DEBT})],
            [_pair("step0", "join", "in0", "in1", by="recipient")],
            id="join-on-the-shared-column",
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


_LEVELS = {"crsPurpose": 1}
_BY_SECTOR = {"role": "crsPurpose", "level": 1}


@pytest.mark.parametrize(
    ("frame", "call", "steps"),
    [
        pytest.param(
            _frame("f", levels=_LEVELS),
            (
                "aggregate",
                {
                    "frame_ref": _SECTOR,
                    "aggregation": "sum",
                    "group_by": ["stat_var_crsPurpose", "time_period"],
                },
            ),
            [_aggregate("step0", "in0", _BY_SECTOR)],
            id="summed-with-its-breakdown",
        ),
        # The mean is over the level's totals, which are written first.
        pytest.param(
            _frame("f", _lines("crsPurpose", columns={"recipient"}), levels=_LEVELS),
            (
                "aggregate",
                {"frame_ref": _SECTOR, "aggregation": "mean", "group_by": ["time_period"]},
            ),
            [
                _aggregate("step0", "in0", _BY_SECTOR, "recipient"),
                _aggregate("step1", "step0", operation="mean"),
            ],
            id="mean-of-its-breakdown",
        ),
        # A frame of two sectors' total has one series for each recipient.
        pytest.param(
            _frame("f", _lines("crsPurpose", "recipient"), summed=frozenset({"crsPurpose"})),
            (
                "growth",
                {
                    "frame_ref": _SECTOR,
                    "entity_by": ["destination"],
                    "window_start": "2020",
                    "window_end": "2022",
                    "change": "absolute",
                },
            ),
            [
                _aggregate("step0", "in0", "recipient"),
                {
                    "as": "step1",
                    "op": "growth",
                    "input": "step0",
                    "operation": "difference",
                    "period": {"from": 2020, "to": 2022},
                },
            ],
            id="growth-of-a-summed-frame",
        ),
    ],
)
def test_a_frame_read_summed_is_summed_first(
    frame: SourceFrame, call: Call, steps: list[dict[str, Any]]
) -> None:
    derive = _compiled(call, frames=_frames(f=frame))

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
    assert (second.reason, second.step) == (Reason.RANK_NO_LIMIT, steps[1].ref)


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
            groupby = (root.get("options") or {}).get("groupby") or {}
            # Two readings of one dataset version are two frames.
            ref = {"spec_id": dataset["spec_id"], "content_version": f"cv_{node['root']:032x}"}
            frames[ref["spec_id"], ref["content_version"]] = SourceFrame(
                dataset_id=dataset["spec_id"],
                version_id=dataset["content_version"],
                lines=_SECTORS,
                levels=groupby.get("levels") or {},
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


def _pooled_over_its_own_column(definition: Mapping[str, Any]) -> bool:
    """Whether a share of a total in `definition` divides by an input that has its column,
    which `POST /v2/datasets` refuses: it reads that match as `keyed`."""
    return any(
        step.get("match") == "pooled" and step["of"] in definition["inputs"]
        for step in definition["steps"]
    )


@pytest.mark.parametrize("case", _RECIPES, ids=[str(index) for index in range(len(_RECIPES))])
def test_a_calculation_and_its_mapped_recipe_have_one_definition(case: dict[str, Any]) -> None:
    steps, frames = _recipe_unit(case["recipe"])

    derive = compile_derive(steps, frames=frames, result=steps[-1].ref)

    assert isinstance(derive, Derive), derive
    mapped = {key: case["definition"][key] for key in ("inputs", "steps")}
    if _pooled_over_its_own_column(mapped):
        total, share = derive.steps
        assert total == _aggregate("step0", "in1")
        assert {**share, "as": "step0", "of": "in1"} == mapped["steps"][0]
        return
    assert canonicalize(derive.body["derive"]) == canonicalize(mapped)


# --- Refusals ----------------------------------------------------------------------------


def _where(**predicate: Any) -> Call:
    return "filter", {"frame_ref": _AID, "predicates": [predicate]}


def _ranked(**arguments: Any) -> Call:
    return "rank", {"frame_ref": _AID, "rank_by": ["origin"], "limit": 3, **arguments}


_WINDOW = {"window_start": "2020", "window_end": "2022"}


@pytest.mark.parametrize(
    ("calls", "reason"),
    [
        (
            [("aggregate", {"frame_ref": _AID, "aggregation": "mean", "group_by": ["origin"]})],
            Reason.AGGREGATE_OVER_PERIODS,
        ),
        ([_ranked(allow_sparse_breakdowns=True)], Reason.ALLOW_SPARSE),
        ([_ranked(partition_by=["destination"])], Reason.PARTITION_BY),
        ([_ranked(place_level="Country")], Reason.PLACE_LEVEL),
        ([_ranked(limit=None)], Reason.RANK_NO_LIMIT),
        ([_ranked(aggregation="sum")], Reason.RANK_OVER_PERIODS),
        ([_ranked(aggregation="sum", **_WINDOW)], Reason.RANK_OVER_PERIODS),
        (
            [_ranked(aggregation="mean", window_start=_latest(-2), window_end=_latest(0))],
            Reason.RANK_OVER_PERIODS,
        ),
        ([_ranked(per_period=True)], Reason.RANK_PER_PERIOD),
        (
            [_where(column="time_period", kind="ordered_threshold", op="gte", value=_latest(-2))],
            Reason.FILTER_RELATIVE_PERIOD,
        ),
        (
            [_where(column="financingRecipient_type", kind="place_level", level="Country")],
            Reason.PLACE_LEVEL,
        ),
        # A share by a renamed key divides by its partner, so it is not read as pooled.
        (
            [
                (
                    "share_of",
                    {
                        "frame_ref": _AID,
                        "denominator_frame_ref": _PEOPLE,
                        "numerator_by": ["destination"],
                        "denominator_by": {"destination": "observationAbout"},
                    },
                )
            ],
            Reason.RENAMED_KEY,
        ),
        (
            [
                (
                    "compare",
                    {
                        "frame_ref": _AID,
                        "right_frame_ref": _PEOPLE,
                        "on": {"destination": "observationAbout"},
                    },
                )
            ],
            Reason.RENAMED_KEY,
        ),
        (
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
            Reason.RENAMED_KEY,
        ),
        (
            [("share_of", {"frame_ref": _AID, "numerator_by": ["origin", "destination"]})],
            Reason.SEVERAL_KEYS,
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
        ([_ranked(rank_by=["sector"], window_start="2022", window_end="2022")], "column_unknown"),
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
        ([_ranked(window_start="2022", window_end="2022")], Reason.SEVERAL_SERIES),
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
    """What a recorded call compiles to, over frames keyed by the columns the call names and
    in no known unit."""
    if "refused" in call["sent"]:
        return "no op-spec"
    op_spec: Any = op_spec_of(call["op"], call["arguments"])
    first = op_spec.frame_ref
    second = (
        getattr(op_spec, "right_frame_ref", None)
        or getattr(op_spec, "denominator_frame_ref", None)
        or first
    )
    keys: dict[tuple[str, str], set[str]] = {}
    for ref, columns in zip((first, second), _named_columns(op_spec), strict=True):
        keys.setdefault((ref.spec_id, ref.content_version), set()).update(columns)
    frames = {
        pair: SourceFrame(
            dataset_id=pair[0], version_id=pair[1], lines=_lines(*map(column_word, columns))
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
        "compiled": 79,
        "no op-spec": 42,
        # Forms `/v2` has no step for.
        Reason.RENAMED_KEY: 21,
        Reason.AGGREGATE_OVER_PERIODS: 19,
        Reason.RANK_NO_LIMIT: 18,
        Reason.PLACE_LEVEL: 4,
        Reason.PARTITION_BY: 2,
        Reason.ALLOW_SPARSE: 1,
        Reason.FILTER_RELATIVE_PERIOD: 1,
        Reason.RANK_PER_PERIOD: 1,
        # The unit is set on the dataset, by a request of its own.
        Reason.UNIT_PIN: 11,
        # Joins that name no key, over frames that share none here.
        Reason.COLUMN_UNKNOWN: 4,
        Reason.NO_STEP: 1,
        Reason.SEVERAL_VERSIONS: 1,
    }


# --- Lines ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("definition", "columns", "lines"),
    [
        (
            {
                "roles": {"provider": ["country/FRA"]},
                "open_roles": ["recipient"],
                "shape": {"slots": {"crsPurpose": {"set": ["A", "B"]}, "nettingBasis": "Gross"}},
                "window": {"kind": "range", "from": 2022, "to": 2022},
            },
            ("origin", "destination"),
            _lines("recipient", "crsPurpose", columns={"provider"}, one_period=True),
        ),
        (
            {
                "roles": {"place": ["country/KEN", "country/GHA"]},
                "window": {"kind": "range", "from": 2022},
            },
            ("observationAbout", "origin"),
            _lines("place", unbound={"provider"}),
        ),
        ({"window": {"kind": "latest"}}, (), _lines(one_period=True)),
    ],
)
def test_base_lines_reads_a_definition_as_dfo_apis_does(
    definition: dict[str, Any], columns: tuple[str, ...], lines: Lines
) -> None:
    assert base_lines(definition, columns=columns) == lines


def test_every_gap_has_a_reason_no_other_table_names() -> None:
    assert all(API_GAPS.values())
    assert set(API_GAPS) < set(Reason)
