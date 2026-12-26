"""The tools `server` registers: the nine verbs, `resolve_anchor` and `calculate`,
computed by dfo-apis.

Each verb tool takes the arguments, signature and docstring of its signature
module (`analysis_mcp.tools.aggregate.aggregate` and the rest), builds the op-spec from
them (`op_spec_of`, which the harness reads too), and runs it on
the runner (`analysis_mcp.runner.pipeline.run_on_runner`). An argument
that forms no op-spec refuses `op_spec_invalid` before any call. A frame
argument naming a `spec_` id alone is read at the Spec's newest version
(`analysis_mcp.runner.legacy.tree.newest_ref`), and one naming any other id alone refuses
`frame_ref_incomplete`. `rank`, `aggregate` and `share_of` also take
`place_level`, which no signature module has: it filters each input to one level
of place on the runner (`analysis_mcp.runner.legacy.tree.verb_tree`). `compare`
takes `sum_of`'s form under `operation="sum"`, and `share_of` takes
`quotient_of`'s under `operation="quotient"`. The form picks the op-spec, so each
keeps its own runner call, result and refusals, and on the public server, which
lists neither `sum_of` nor `quotient_of`, a digest headed by the public tool and
its `operation`. A share whose sides hold two
units refuses with `fix` naming the quotient form. A window bound or a
`time_period` threshold given as a relative year (`op_spec.RelativeYear`) goes
to the runner as it is, with no overlay and no anchor record, and the runner
fills it from the latest year of the call's tree. A `growth`, `rank` or
`filter` stating a `rolling` overlay needs an `anchor_key`, checked by
`op_spec.with_anchor_key`. The key reaches no request. The call sends the roots
of the anchor record it names as `anchor_roots`, and the runner checks each
rolling literal against the latest period it finds over them
(`analysis_mcp.runner.legacy.tree.verb_tree`). The call refuses when its `rolling.population` is not
the record's, or when the runner read a root the record was not resolved over
(`analysis_mcp.runner.legacy.client.run_tree`).

`resolve_anchor` asks the runner's anchor route for the latest period of the
root frames over the populations, then stores the anchor record and returns its
`anchor_key`. Its argument checks that read no frame run here first
(`analysis_mcp.runner.legacy.resolve_anchor.too_many`, `analysis_mcp.runner.legacy.resolve_anchor.unmatched`).

`calculate` computes several verbs over `/v2` frames as one derived dataset
(`analysis_mcp.runner.pipeline.run_calculation`) and answers as the last of them does.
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
from common.materialisation.records.legacy.anchor_record import AnchorRecord
from common.materialisation.stores.holder import get_store
from dfo_analysis_engine.spec.rolling import canonical_roots
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    TYPED_ROLES,
    PlaceLevel,
    enrichment_role,
    type_column,
)
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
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
from analysis_mcp.runner.derived import runner_holder
from analysis_mcp.runner.frames import newest_ref
from analysis_mcp.runner.legacy import resolve_anchor as tools_resolve_anchor
from analysis_mcp.runner.legacy.client import Pair, Pin, find_anchor, node_pin
from analysis_mcp.runner.legacy.tree import place_level_columns, root_node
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
type Refine = Callable[[Arguments, ToolRefusal], ToolRefusal]

_FRAME_ARGUMENTS = ("frame_ref", "right_frame_ref", "denominator_frame_ref")

_PLACE_LEVEL_DESCRIPTION = (
    "Keep only the places at this level before the call, such as Country. A frame "
    "get_data returns, or one made from it, refuses this: filter it with a category_match that "
    "names the places to keep."
)
# `share_of` filters its denominator too.
_SHARE_PLACE_LEVEL_DESCRIPTION = (
    f"{_PLACE_LEVEL_DESCRIPTION} The denominator is filtered too, so a denominator bound to a "
    "group entity such as the world is left out."
)


def _place_level(description: str) -> inspect.Parameter:
    """The `place_level` argument `rank`, `aggregate` and `share_of` take beside their
    signature modules' own."""
    return inspect.Parameter(
        "place_level",
        inspect.Parameter.KEYWORD_ONLY,
        default=None,
        annotation=Annotated[PlaceLevel | None, Field(default=None, description=description)],
    )


def _bare(ref: Any) -> str | None:
    """The `spec_id` of a frame argument that names one with no `content_version`."""
    if isinstance(ref, Mapping) and "spec_id" in ref and "content_version" not in ref:
        return str(ref["spec_id"])
    return None


def frame_ref_incomplete(arguments: Arguments) -> ToolRefusal | None:
    """Refuse a bare id that cannot resolve on the enabled dataset route.
    The op-spec validates the remaining frame arguments."""
    for name in _FRAME_ARGUMENTS:
        spec_id = _bare(arguments.get(name))
        if spec_id is None or spec_id.startswith("spec_"):
            continue
        if OPS_ID.fullmatch(spec_id) and runner_holder.get().v2_graph_enabled:
            continue
        return ToolRefusal.frame_ref_incomplete(argument=name, spec_id=spec_id)
    return None


# The argument that lets a derived input's rolling years follow the call's tree
# (`analysis_mcp.runner.legacy.client.run_tree`). The public server forces it on
# (`server.PUBLIC_SHAPES`). The harness leaves it unset, so its requests omit
# `rolling` and its anchor records keep their own latest years.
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
    """The Specs the bare frame arguments in `arguments` name, each once."""
    named = (_bare(arguments.get(name)) for name in _FRAME_ARGUMENTS)
    return tuple(dict.fromkeys(spec_id for spec_id in named if spec_id is not None))


def _held_newest(arguments: Arguments) -> dict[str, Any]:
    """`arguments` with each bare `spec_` frame argument held as `newest_ref`.

    Raises:
        pydantic.ValidationError: a bare id is malformed.
    """
    held = dict(arguments)
    for name in _FRAME_ARGUMENTS:
        spec_id = _bare(arguments.get(name))
        if spec_id is not None:
            held[name] = newest_ref(spec_id).model_dump()
    return held


# Whether a frame the runner does not hold is rebuilt and the call sent again
# (`analysis_mcp.runner.pipeline.run_on_runner`). The public server forces it on
# (`server.PUBLIC_SHAPES`). The harness leaves it unset, so a lost frame reaches it
# as the runner's refusal, which its own replay answers.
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


def _followable(
    arguments: Arguments,
    refusal: ToolRefusal,
    *,
    takes_place_level: bool,
    level_columns: frozenset[str],
) -> ToolRefusal:
    """A runner `refusal` with advice the call's tool can follow. The runner writes
    `rolling_anchor_unresolved` for a caller of `resolve_anchor`. A call with no
    `anchor_key` is told of its derived inputs, whose stored recipes the call computes
    again, or else of the years it stated. `place_levels_mixed` asks
    for `place_level` only where the tool takes it. A party column's message asks for
    no `place_level`. A `role_ambiguous` on `predicates` naming `level_columns`, the
    columns the call's `place_level` steps read, is about an argument the caller sent
    as `place_level`, so it says so."""
    if (
        refusal.code == ToolErrorCode.ROLLING_ANCHOR_UNRESOLVED
        and arguments.get("anchor_key") is None
    ):
        inputs = (arguments.get(name) for name in _FRAME_ARGUMENTS)
        derived = [
            ref["spec_id"]
            for ref in inputs
            if isinstance(ref, Mapping) and str(ref.get("spec_id")).startswith("ops_")
        ]
        return ToolRefusal.latest_year_unresolved(fix=refusal.fix, derived=derived)
    columns = refusal.fix.get("columns")
    if (
        refusal.code == ToolErrorCode.ROLE_AMBIGUOUS
        and refusal.fix.get("parameter") == "predicates"
        and columns
        and level_columns.issuperset(columns)
    ):
        available = refusal.fix.get("available", ())
        return ToolRefusal.place_level_side_unnamed(
            columns=columns,
            available=[
                column for role in TYPED_ROLES if (column := type_column(role)) in available
            ],
        )
    column = refusal.fix.get("column")
    if (
        refusal.code == ToolErrorCode.PLACE_LEVELS_MIXED
        and not takes_place_level
        and isinstance(column, str)
        and enrichment_role(column, roles=PARTY_ROLES) is None
    ):
        return ToolRefusal.place_levels_mixed(
            column=column, types=refusal.fix.get("types", ()), takes_place_level=False
        )
    return refusal


# The arguments every verb tool takes beside its signature module's own.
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
    """The signature a verb tool binds its call to: `signed`'s, with `_FLAGS` added."""
    signature = inspect.signature(signed)
    return signature.replace(parameters=[*signature.parameters.values(), *_FLAGS])


def _on_runner(op: str) -> Tool:
    """The registered tool for `op`, which keeps the docstring of the op's signature
    module and lists its signature (`_Op.signature`), with `place_level` before the
    flags where the op takes it. A call binds its arguments (`bind_arguments`),
    refuses a frame argument naming an id other than a `spec_` id alone
    (`frame_ref_incomplete`), builds its op-spec from the bound arguments
    (`build_op_spec`), checks a rolling call's `anchor_key` against it
    (`op_spec.with_anchor_key`), and computes it on the runner. The op's `refine`
    rewrites a runner refusal given the call's arguments."""
    registered = _OPS[op]
    signed = registered.signed
    signature = registered.signature
    place_level_description = registered.place_level_description
    refine = registered.refine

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
        level_columns = frozenset() if place_level is None else place_level_columns(op_spec)

        def refined(refusal: ToolRefusal) -> ToolRefusal:
            followable = _followable(
                arguments,
                refusal,
                takes_place_level=place_level_description is not None,
                level_columns=level_columns,
            )
            return followable if refine is None else refine(arguments, followable)

        return await run_on_runner(
            op_spec,
            anchor_key=arguments.get("anchor_key"),
            place_level=place_level,
            newest=_newest_specs(arguments),
            follows_tree=arguments[FOLLOWS_TREE],
            rebuild_lost_frames=arguments[REBUILD_LOST_FRAMES],
            refine=refined,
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
    """`op_spec`, once the call's `anchor_key` is checked against it where the op-spec
    can state a `rolling` overlay (`op_spec.with_anchor_key`).

    Raises:
        pydantic.ValidationError: the key is malformed, is missing from a rolling
            call, or is given to a fixed one.
    """
    if isinstance(op_spec, GrowthOpSpec | RankOpSpec | FilterOpSpec):
        return with_anchor_key(op_spec, arguments["anchor_key"])
    return op_spec


def op_spec_of(op: str, arguments: Arguments) -> OpSpecVariant:
    """The op-spec a call of the verb tool `op` with `arguments` sends, before its
    `anchor_key` is checked (`op_spec.with_anchor_key`): the arguments bound by name
    (`bind_arguments`), then built (`build_op_spec`).

    Every verb tool builds its op-spec with `build_op_spec`, so what a call computes
    is read from that one function: `compare` sends `sum_of`'s op-spec under
    `operation="sum"`, and `share_of` sends `quotient_of`'s under
    `operation="quotient"`.

    Raises:
        KeyError: `op` is no verb tool.
        ArgumentsUnboundError: `arguments` name a parameter the tool does not take,
            or leave out one it requires.
        pydantic.ValidationError: `arguments` state no valid op-spec, or a bare
            frame id is malformed.
    """
    return build_op_spec(op, bind_arguments(op, **arguments))


class ArgumentsUnboundError(TypeError):
    """Arguments a verb tool's signature cannot bind: they name a parameter the tool
    does not take, or leave out one it requires. The message is `inspect`'s."""


def bind_arguments(op: str, /, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """A call of the verb tool `op` bound to its signature, its defaults filled.

    `place_level` is dropped for the ops that take it, since it filters the inputs
    on the runner and is no op-spec field.

    Raises:
        KeyError: `op` is no verb tool.
        ArgumentsUnboundError: the signature cannot bind the arguments.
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
    """The op-spec of the verb tool `op` from `arguments` as `bind_arguments`
    returns them, with each bare `spec_` frame argument held at the Spec's newest
    version.

    Raises:
        KeyError: `op` is no verb tool.
        pydantic.ValidationError: `arguments` state no valid op-spec, or a bare
            frame id is malformed.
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
    )


def _slice_pair_fields(a: Arguments) -> dict[str, Any]:
    """The `_SlicePairOpSpec` fields a `compare` or `sum_of` call's arguments state."""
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
    """`compare`'s op-spec, or `sum_of`'s under `operation="sum"` (`compare_op_spec`)."""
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
    """`share_of`'s op-spec, or `quotient_of`'s under `operation="quotient"`."""
    return _two_sided(QuotientOfOpSpec if a["operation"] == "quotient" else ShareOfOpSpec)(a)


def _quotient_for_two_units(a: Arguments, refusal: ToolRefusal) -> ToolRefusal:
    """A public share's `cross_frame_unit_mismatch` between two unit refs, rewritten to
    name the quotient form. The harness writes its own quotient, and only the public
    server sets `FOLLOWS_TREE`. The runner's `fix` names each side's unit under its
    label, a ref as a string. A converted or composed unit, or a side already a ratio
    (in per cent, or a relative growth in `RELATIVE_CHANGE_UNIT`), keeps the runner's
    refusal, since a quotient of those would either read as a share or refuse itself."""
    if (
        not a[FOLLOWS_TREE]
        or a["operation"] != "share"
        or refusal.code != ToolErrorCode.CROSS_FRAME_UNIT_MISMATCH
    ):
        return refusal
    units = (refusal.fix.get("numerator"), refusal.fix.get("denominator"))
    if not all(
        isinstance(unit, str) and unit not in (PERCENT_UNIT, RELATIVE_CHANGE_UNIT) for unit in units
    ):
        return refusal
    return ToolRefusal.share_units_differ(numerator_unit=units[0], denominator_unit=units[1])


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
    """One verb tool: its signature module's function `signed`, the signature its
    calls bind to (`_with_flags`), its op-spec builder, the description of its
    `place_level` argument when it takes one, and the rewrite of its runner
    refusals."""

    signed: Tool
    signature: inspect.Signature
    build: Callable[[Arguments], OpSpecVariant]
    place_level_description: str | None = None
    refine: Refine | None = None


def _op(
    signed: Tool,
    build: Callable[[Arguments], OpSpecVariant],
    *,
    place_level_description: str | None = None,
    refine: Refine | None = None,
) -> _Op:
    return _Op(
        signed=signed,
        signature=_with_flags(signed),
        build=build,
        place_level_description=place_level_description,
        refine=refine,
    )


# Each verb tool by its registered name. Its registration (`_on_runner`),
# `bind_arguments` and `build_op_spec` read it.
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
        refine=_quotient_for_two_units,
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
    """The pair the calls after the one at `index` name its result by. No frame has it."""
    return FrameRef(spec_id=f"spec_{index:032x}", content_version="cv_" + "0" * 32)


@functools.wraps(tools_resolve_anchor.resolve_anchor)
async def resolve_anchor(populations: Any, roots: Any) -> ToolResult:
    request = build_op_spec_or_refusal(
        lambda: tools_resolve_anchor._AnchorRequest(populations=populations, roots=tuple(roots))
    )
    if isinstance(request, ToolResult):
        return request
    if (
        refusal := tools_resolve_anchor.too_many(request) or tools_resolve_anchor.unmatched(request)
    ) is not None:
        return refusal

    distinct = [
        FrameRef(**root) for root in canonical_roots(root.model_dump() for root in request.roots)
    ]
    nodes: list[dict[str, Any]] = []
    refs_by_root: dict[Pair, tuple[FrameRef, ...]] = {}
    refs_by_pin: dict[Pin, tuple[FrameRef, ...]] = {}
    for ref in distinct:
        root = await root_node(ref)
        if isinstance(root, ToolRefusal):
            return to_tool_result(root)
        node, pair = root
        nodes.append(node)
        refs_by_root[pair] = (*refs_by_root.get(pair, ()), ref)
        if (pin := node_pin(node)) is not None:
            refs_by_pin[pin] = (*refs_by_pin.get(pin, ()), ref)

    populations_json = [population.model_dump(mode="json") for population in request.populations]
    answer = await find_anchor(
        nodes, populations_json, refs_by_root=refs_by_root, refs_by_pin=refs_by_pin
    )
    if isinstance(answer, ToolRefusal):
        return to_tool_result(answer)

    record = AnchorRecord(
        populations=populations_json,
        roots=request.roots,
        rule=answer.rule,
        period=answer.period,
        left_out=answer.left_out,
    )
    store = get_store()
    await store.put_anchor_record(record)
    # The record the store keeps is the one the key names.
    kept = await store.get_anchor_record(record.anchor_key) or record
    result = tools_resolve_anchor.ResolvedAnchor(
        anchor_key=record.anchor_key, period=kept.period, left_out=kept.left_out
    )
    return ToolResult(
        content=(
            f"The latest period is {result.period} (anchor_key {result.anchor_key}). "
            f"{len(result.left_out)} of the series counted hold no value at it."
        ),
        structured_content=result.model_dump(mode="json"),
        is_error=False,
    )
