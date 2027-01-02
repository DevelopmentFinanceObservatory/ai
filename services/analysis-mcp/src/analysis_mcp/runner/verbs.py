"""The tools `server` registers: the nine verbs and `calculate`, computed by dfo-apis.

Each tool has the arguments and docstring of its module in `analysis_mcp.tools`. `compare` also does
`sum_of`'s work and `share_of` `quotient_of`'s, picked by `operation`, since the public server lists
neither `sum_of` nor `quotient_of`. An `anchor_key` is checked and reaches no request.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any

from common.apis.frame_reference import OPS_ID
from common.materialisation.frame_ref import FrameRef
from dfo_analysis_engine.vocabulary.place_type import (
    PlaceLevel,
)
from fastmcp.tools import ToolResult
from pydantic import Field

from analysis_mcp.derive.compile import VerbStep
from analysis_mcp.errors.codes import ToolErrorCode
from analysis_mcp.errors.refusal import ToolRefusal, to_tool_result
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.models import (
    AggregateOpSpec,
    CompareOpSpec,
    FilterOpSpec,
    GrowthOpSpec,
    JoinOpSpec,
    QuotientOfOpSpec,
    RankOpSpec,
    ShareOfOpSpec,
    SumOfOpSpec,
    compare_op_spec,
    with_anchor_key,
)
from analysis_mcp.opspec.types import Verb
from analysis_mcp.runner.frames import newest_ref
from analysis_mcp.runner.pipeline import (
    build_op_spec_or_refusal,
    run_calculation,
    run_on_runner,
)
from analysis_mcp.tools import aggregate as tools_aggregate
from analysis_mcp.tools import calculate as tools_calculate
from analysis_mcp.tools import compare as tools_compare
from analysis_mcp.tools import filter as tools_filter
from analysis_mcp.tools import growth as tools_growth
from analysis_mcp.tools import join as tools_join
from analysis_mcp.tools import quotient_of as tools_quotient_of
from analysis_mcp.tools import rank as tools_rank
from analysis_mcp.tools import share_of as tools_share_of
from analysis_mcp.tools import sum_of as tools_sum_of

type Arguments = Mapping[str, Any]
type Tool = Callable[..., Awaitable[ToolResult]]

_FRAME_ARGUMENTS = ("frame_ref", "right_frame_ref", "denominator_frame_ref")

_PLACE_LEVEL_DESCRIPTION = "Keep only the places at this level before the call, such as Country."
# `share_of` filters its denominator too.
_SHARE_PLACE_LEVEL_DESCRIPTION = (
    f"{_PLACE_LEVEL_DESCRIPTION} The denominator is filtered too, so a denominator bound to a "
    "group entity such as the world is left out."
)


def _place_level(description: str) -> inspect.Parameter:
    return inspect.Parameter(
        "place_level",
        inspect.Parameter.KEYWORD_ONLY,
        default=None,
        annotation=Annotated[PlaceLevel | None, Field(default=None, description=description)],
    )


def _bare(ref: Any) -> str | None:
    if isinstance(ref, Mapping) and "spec_id" in ref and "content_version" not in ref:
        return str(ref["spec_id"])
    return None


def frame_ref_incomplete(arguments: Arguments) -> ToolRefusal | None:
    """Refuse a bare id that no dataset route can resolve."""
    for name in _FRAME_ARGUMENTS:
        spec_id = _bare(arguments.get(name))
        if spec_id is None or spec_id.startswith("spec_"):
            continue
        if OPS_ID.fullmatch(spec_id):
            continue
        return ToolRefusal.frame_ref_incomplete(argument=name, spec_id=spec_id)
    return None


# An argument no calculation reads: a derived dataset counts its relative years from its data. The
# public server forces it on.
FOLLOWS_TREE = "rolling_follows_tree"
_FOLLOWS_TREE_TYPE = Annotated[
    bool,
    Field(
        description=(
            "True computes each derived input's rolling years again under this call's one "
            "latest year."
        )
    ),
]


def _newest_specs(arguments: Arguments) -> tuple[str, ...]:
    named = (_bare(arguments.get(name)) for name in _FRAME_ARGUMENTS)
    return tuple(dict.fromkeys(spec_id for spec_id in named if spec_id is not None))


def _held_newest(arguments: Arguments) -> dict[str, Any]:
    """Each bare `spec_` frame argument becomes its `newest_ref`. Raises `pydantic.ValidationError`
    for a malformed one.
    """
    held = dict(arguments)
    for name in _FRAME_ARGUMENTS:
        spec_id = _bare(arguments.get(name))
        if spec_id is not None:
            held[name] = newest_ref(spec_id).model_dump()
    return held


# An argument no calculation reads: dfo-apis builds a dataset version again by itself. The public
# server forces it on.
REBUILD_LOST_FRAMES = "rebuild_lost_frames"
_REBUILD_LOST_FRAMES_TYPE = Annotated[
    bool,
    Field(
        description=(
            "True fetches a frame the analysis service no longer holds again and repeats "
            "the call: a spec_ frame at its newest version in the rendering its mint record "
            "states, an ops_ frame from its recipe on current data. A spec_ frame with no "
            "readable record refuses rendering_not_recorded."
        )
    ),
]


def _latest_year_told(arguments: Arguments, refusal: ToolRefusal) -> ToolRefusal:
    """A call with no `anchor_key` that refuses `rolling_anchor_unresolved` is told of its derived
    inputs, or else of the years it stated, which are what it can change.
    """
    if (
        refusal.code != ToolErrorCode.ROLLING_ANCHOR_UNRESOLVED
        or arguments.get("anchor_key") is not None
    ):
        return refusal
    inputs = (arguments.get(name) for name in _FRAME_ARGUMENTS)
    derived = [
        ref["spec_id"]
        for ref in inputs
        if isinstance(ref, Mapping) and str(ref.get("spec_id")).startswith("ops_")
    ]
    return ToolRefusal.latest_year_unresolved(fix=refusal.fix, derived=derived)


_FLAGS = (
    inspect.Parameter(
        FOLLOWS_TREE, inspect.Parameter.KEYWORD_ONLY, default=False, annotation=_FOLLOWS_TREE_TYPE
    ),
    inspect.Parameter(
        REBUILD_LOST_FRAMES,
        inspect.Parameter.KEYWORD_ONLY,
        default=False,
        annotation=_REBUILD_LOST_FRAMES_TYPE,
    ),
)


def _with_flags(signed: Tool) -> inspect.Signature:
    signature = inspect.signature(signed)
    return signature.replace(parameters=[*signature.parameters.values(), *_FLAGS])


def _on_runner(op: str) -> Tool:
    registered = _OPS[op]
    signed = registered.signed
    signature = registered.signature
    place_level_description = registered.place_level_description

    @functools.wraps(signed)
    async def tool(*args: Any, **kwargs: Any) -> ToolResult:
        place_level: PlaceLevel | None = (
            kwargs.pop("place_level", None) if place_level_description is not None else None
        )
        arguments = bind_arguments(op, *args, **kwargs)
        if (incomplete := frame_ref_incomplete(arguments)) is not None:
            return to_tool_result(incomplete)
        op_spec = build_op_spec_or_refusal(
            lambda: _anchored(build_op_spec(op, arguments), arguments)
        )
        if isinstance(op_spec, ToolResult):
            return op_spec
        return await run_on_runner(
            op_spec,
            place_level=place_level,
            newest=_newest_specs(arguments),
            refine=functools.partial(_latest_year_told, arguments),
        )

    listed = [*signature.parameters.values()]
    annotations = {
        **signed.__annotations__,
        **{flag.name: flag.annotation for flag in _FLAGS},
    }
    if place_level_description is not None:
        place_level = _place_level(place_level_description)
        listed.insert(-len(_FLAGS), place_level)
        annotations["place_level"] = place_level.annotation
    tool.__signature__ = signature.replace(parameters=listed)  # ty: ignore[missing-attribute]  # inspect reads it
    tool.__annotations__ = annotations
    return tool


def _anchored(op_spec: OpSpecVariant, arguments: Arguments) -> OpSpecVariant:
    """Raises `pydantic.ValidationError` when the key is malformed, is missing from a rolling call,
    or is given to a fixed one.
    """
    if isinstance(op_spec, GrowthOpSpec | RankOpSpec | FilterOpSpec):
        return with_anchor_key(op_spec, arguments["anchor_key"])
    return op_spec


def op_spec_of(op: str, arguments: Arguments) -> OpSpecVariant:
    """The op-spec a call of `op` sends, before its `anchor_key` is checked.

    Raises:
        KeyError: `op` is no verb tool.
        ArgumentsUnboundError: the signature cannot bind `arguments`.
        pydantic.ValidationError: `arguments` state no valid op-spec, or a bare
            frame id is malformed.
    """
    return build_op_spec(op, bind_arguments(op, **arguments))


class ArgumentsUnboundError(TypeError):
    """Arguments a verb tool's signature cannot bind. The message is `inspect`'s."""


def bind_arguments(op: str, /, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """`arguments` by name, with defaults. `place_level` is dropped, since it is no op-spec field.
    Raises `KeyError` when `op` is no verb tool, and `ArgumentsUnboundError`.
    """
    registered = _OPS[op]
    if registered.place_level_description is not None:
        kwargs.pop("place_level", None)
    try:
        bound = registered.signature.bind(*args, **kwargs)
    except TypeError as exc:
        raise ArgumentsUnboundError(str(exc)) from exc
    bound.apply_defaults()
    return bound.arguments


def build_op_spec(op: str, arguments: Arguments) -> OpSpecVariant:
    """Takes `arguments` as `bind_arguments` returns them. Raises `KeyError` when `op` is no verb
    tool, and `pydantic.ValidationError`.
    """
    return _OPS[op].build(_held_newest(arguments))


def _or_empty[T](value: T | None, empty: T) -> T:
    return empty if value is None else value


def _aggregate(a: Arguments) -> AggregateOpSpec:
    return AggregateOpSpec(
        frame_ref=a["frame_ref"],
        aggregation=a["aggregation"],
        group_by=a["group_by"],
        unit=a["unit"],
        allow_sparse_breakdowns=a["allow_sparse_breakdowns"],
        leave_out=a["leave_out"],
    )


def _slice_pair_fields(a: Arguments) -> dict[str, Any]:
    return {
        "frame_ref": a["frame_ref"],
        "right_frame_ref": a["right_frame_ref"],
        "left_entity": _or_empty(a["left_entity"], {}),
        "right_entity": _or_empty(a["right_entity"], {}),
        "left_unit": a["left_unit"],
        "right_unit": a["right_unit"],
        "on": a["on"],
    }


def _sum_of(a: Arguments) -> SumOfOpSpec:
    return SumOfOpSpec(**_slice_pair_fields(a))


def _compare(a: Arguments) -> CompareOpSpec | SumOfOpSpec:
    return compare_op_spec({**_slice_pair_fields(a), "operation": a["operation"]})


def _growth(a: Arguments) -> GrowthOpSpec:
    return GrowthOpSpec(
        frame_ref=a["frame_ref"],
        window_start=a["window_start"],
        window_end=a["window_end"],
        entity_by=a["entity_by"],
        unit=a["unit"],
        change=a["change"],
        rolling=a["rolling"],
    )


def _rank(a: Arguments) -> RankOpSpec:
    return RankOpSpec(
        frame_ref=a["frame_ref"],
        rank_by=a["rank_by"],
        aggregation=a["aggregation"],
        window_start=a["window_start"],
        window_end=a["window_end"],
        unit=a["unit"],
        ascending=a["ascending"],
        per_period=a["per_period"],
        limit=a["limit"],
        rolling=a["rolling"],
        partition_by=a["partition_by"],
        allow_sparse_breakdowns=a["allow_sparse_breakdowns"],
    )


def _filter(a: Arguments) -> FilterOpSpec:
    return FilterOpSpec(frame_ref=a["frame_ref"], predicates=a["predicates"], rolling=a["rolling"])


def _two_sided[T: ShareOfOpSpec | QuotientOfOpSpec](op_spec: type[T]) -> Callable[[Arguments], T]:
    def build(a: Arguments) -> T:
        return op_spec(
            frame_ref=a["frame_ref"],
            denominator_frame_ref=a["denominator_frame_ref"],
            numerator_entity=_or_empty(a["numerator_entity"], {}),
            denominator_entity=_or_empty(a["denominator_entity"], {}),
            numerator_unit=a["numerator_unit"],
            denominator_unit=a["denominator_unit"],
            numerator_by=_or_empty(a["numerator_by"], ()),
            denominator_by=_or_empty(a["denominator_by"], {}),
        )

    return build


def _share_of(a: Arguments) -> ShareOfOpSpec | QuotientOfOpSpec:
    return _two_sided(QuotientOfOpSpec if a["operation"] == "quotient" else ShareOfOpSpec)(a)


def _join(a: Arguments) -> JoinOpSpec:
    return JoinOpSpec(
        frame_ref=a["frame_ref"],
        right_frame_ref=a["right_frame_ref"],
        join_keys=a["join_keys"],
        right_keys=_or_empty(a["right_keys"], {}),
        left_unit=a["left_unit"],
        right_unit=a["right_unit"],
    )


@dataclass(frozen=True, slots=True)
class _Op:
    signed: Tool
    signature: inspect.Signature
    build: Callable[[Arguments], OpSpecVariant]
    place_level_description: str | None = None


def _op(
    signed: Tool,
    build: Callable[[Arguments], OpSpecVariant],
    *,
    place_level_description: str | None = None,
) -> _Op:
    return _Op(
        signed=signed,
        signature=_with_flags(signed),
        build=build,
        place_level_description=place_level_description,
    )


_OPS: dict[str, _Op] = {
    Verb.AGGREGATE: _op(
        tools_aggregate.aggregate, _aggregate, place_level_description=_PLACE_LEVEL_DESCRIPTION
    ),
    Verb.COMPARE: _op(tools_compare.compare, _compare),
    Verb.GROWTH: _op(tools_growth.growth, _growth),
    Verb.RANK: _op(tools_rank.rank, _rank, place_level_description=_PLACE_LEVEL_DESCRIPTION),
    Verb.SHARE_OF: _op(
        tools_share_of.share_of,
        _share_of,
        place_level_description=_SHARE_PLACE_LEVEL_DESCRIPTION,
    ),
    Verb.JOIN: _op(tools_join.join, _join),
    Verb.FILTER: _op(tools_filter.filter_verb, _filter),
    Verb.SUM_OF: _op(tools_sum_of.sum_of, _sum_of),
    Verb.QUOTIENT_OF: _op(tools_quotient_of.quotient_of, _two_sided(QuotientOfOpSpec)),
}

aggregate = _on_runner(Verb.AGGREGATE)
compare = _on_runner(Verb.COMPARE)
growth = _on_runner(Verb.GROWTH)
rank = _on_runner(Verb.RANK)
share_of = _on_runner(Verb.SHARE_OF)
join = _on_runner(Verb.JOIN)
filter_verb = _on_runner(Verb.FILTER)
sum_of = _on_runner(Verb.SUM_OF)
quotient_of = _on_runner(Verb.QUOTIENT_OF)


@functools.wraps(tools_calculate.calculate)
async def calculate(calls: list[tools_calculate.VerbCall]) -> ToolResult:
    refs = [_result_ref(index) for index in range(len(calls))]
    steps: list[VerbStep] = []
    for index, call in enumerate(calls):
        arguments = dict(call.arguments)
        for name in _FRAME_ARGUMENTS:
            match arguments.get(name):
                case {"call": int(earlier)} if 0 <= earlier < index:
                    arguments[name] = refs[earlier].model_dump()
        try:
            op_spec = build_op_spec_or_refusal(partial(op_spec_of, call.tool, arguments))
        except (KeyError, ArgumentsUnboundError) as exc:
            return to_tool_result(ToolRefusal.op_spec_invalid(detail=f"call {index}: {exc}"))
        if isinstance(op_spec, ToolResult):
            return op_spec
        steps.append(
            VerbStep(ref=refs[index], op_spec=op_spec, place_level=arguments.get("place_level"))
        )
    return await run_calculation(steps)


def _result_ref(index: int) -> FrameRef:
    """No frame has this pair."""
    return FrameRef(spec_id=f"spec_{index:032x}", content_version="cv_" + "0" * 32)
