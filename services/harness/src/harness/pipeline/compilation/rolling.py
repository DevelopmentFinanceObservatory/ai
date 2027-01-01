"""Rolling periods in a compiled workflow: what a step states and what is filled at run time.

Two rolling steps stand on one newest period when some step reads both, directly or through others,
since a frame computed from both states one period. A retrieval no rolling step of the group reads
does not move that period.

dfo-apis counts one latest year for a calculation, so a rolling step, or one that pairs rows resting
on one, is computed with every rolling step under it in one call, and two sides that would alone
count from different years count from one together.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from analysis_mcp.opspec.models import PairingInvalidError
from analysis_mcp.runner.verbs import ArgumentsUnboundError, op_spec_of
from dfo_analysis_engine.spec.rolling import anchor_populations, canonical_populations
from dfo_frame_grammar import ANCHOR_RULE
from pydantic import JsonValue, ValidationError

from harness.pipeline.surface.arguments import (
    BOUND_FRAME,
    validation_messages,
    with_bound_population,
)
from harness.pipeline.surface.frame_columns import (
    FRAME_PARAMETER,
    ROLLING_PARAMETER,
    rolling_population,
)
from harness.plan.model.requirements import reached, rolling_groups
from harness.plan.model.text import anchored_over
from harness.plan.terms.records import RelativePeriod, RollingWindow
from harness.plan.terms.workflow import Binding, Workflow, WorkflowStep

_WINDOW_BOUNDS = ("window_start", "window_end")
_PREDICATES = "predicates"
_FILTER = "filter"
# The tools whose rows each pair a row of one side with a row of the other.
_PAIRED = frozenset({"compare", "sum_of", "share_of", "quotient_of", "join"})


class PopulationsDifferError(RuntimeError):
    """The rolling steps of one group have different populations. The compiler writes one value on
    every step of a group, so this is a fault in the workflow.
    """


class OpSpecUnbuiltError(ValueError):
    """A step's arguments form no op-spec, so the populations walk cannot read it. `step_id` is
    `None` when `_op_spec` is called alone.
    """

    def __init__(self, reason: str, *, step_id: str | None = None) -> None:
        super().__init__(reason)
        self.step_id = step_id


@dataclass(frozen=True, slots=True)
class AnchorGroup:
    """The rolling steps of a workflow that stand on one newest period, with the retrieval steps
    they rest on (`roots`).
    """

    steps: tuple[str, ...]
    roots: tuple[str, ...]
    population: tuple[JsonValue, ...]


@dataclass(frozen=True, slots=True)
class Root:
    """One retrieval as a population sees it. `columns` are in the approved source's spelling.
    `named` is the refs its requirement names per role column, which stand for a card's selection
    until a card states one.
    """

    spec_id: str
    columns: frozenset[str]
    named: Mapping[str, tuple[str, ...]]


def rolling_ref(period: RelativePeriod) -> dict[str, JsonValue]:
    return {"anchor": period.anchor, "offset": period.offset, "rule": ANCHOR_RULE}


def window_overlay(rolling: RollingWindow) -> dict[str, JsonValue]:
    """The `rolling` argument of a `growth` or `rank` step, before its population is known."""
    return {
        bound: rolling_ref(period)
        for bound in _WINDOW_BOUNDS
        if (period := getattr(rolling, bound)) is not None
    }


def with_population(
    arguments: Mapping[str, JsonValue], population: Sequence[JsonValue]
) -> dict[str, JsonValue]:
    rolling = arguments[ROLLING_PARAMETER]
    assert isinstance(rolling, dict)
    return {**arguments, ROLLING_PARAMETER: {**rolling, "population": list(population)}}


def is_rolling(step: WorkflowStep) -> bool:
    return step.args.get(ROLLING_PARAMETER) is not None


def anchor_groups(workflow: Workflow) -> tuple[AnchorGroup, ...]:
    """The groups `workflow`'s rolling steps form, in the order of each group's first step. Raises
    `PopulationsDifferError` when steps of one group have different populations, or one has none.
    """
    reads = _steps_read(workflow)
    retrievals = {binding.step_id for binding in workflow.evidence_bindings}
    args = {step.id: step.args for step in workflow.steps}
    rolling = [step.id for step in workflow.steps if is_rolling(step)]
    over = anchored_over(reads, rolling=rolling, retrievals=retrievals)
    groups: list[AnchorGroup] = []
    for members in rolling_groups(reads, rolling=rolling):
        populations = [rolling_population(args[step_id]) for step_id in members]
        first = populations[0]
        if first is None or any(population != first for population in populations):
            raise PopulationsDifferError(
                f"the rolling steps {members!r} stand on one newest period and do not carry "
                "one population"
            )
        groups.append(
            AnchorGroup(
                steps=tuple(members),
                roots=tuple(step_id for step_id in reads if step_id in over[members[0]]),
                population=tuple(first),
            )
        )
    return tuple(groups)


def is_paired(step: WorkflowStep) -> bool:
    return step.tool.name in _PAIRED


def calculations(workflow: Workflow) -> dict[str, tuple[str, ...]]:
    """The steps a run calls, in step order, each with the steps computed inside its call. A step
    computed inside others is called by itself only where it is terminal or a step reads its
    frame.
    """
    reads = _steps_read(workflow)
    under = {step_id: reached(step_id, reads) for step_id in reads}
    rolling = {step.id for step in workflow.steps if is_rolling(step)}
    resting = {step_id for step_id in reads if not under[step_id].isdisjoint(rolling)}
    # A step reaches more steps than any step it reads.
    ordered = sorted(reads, key=lambda step_id: len(under[step_id]))
    held = {
        step.id: tuple(
            step_id
            for step_id in ordered
            if step_id != step.id and step_id in under[step.id] & resting
        )
        if step.id in resting and (is_rolling(step) or is_paired(step))
        else ()
        for step in workflow.steps
    }
    called = set(workflow.terminal_steps) | (set(reads) - set().union(*reads.values()))
    for step_id in reversed(ordered):
        if step_id in called:
            called |= _read_outside(step_id, held[step_id], reads)
    return {step_id: held[step_id] for step_id in reads if step_id in called}


def called_for(workflow: Workflow, step_id: str) -> frozenset[str]:
    """`step_id` and the steps whose calls give the frames its call rests on."""
    reads = _steps_read(workflow)
    held = calculations(workflow)
    outside = {each: _read_outside(each, held[each], reads) for each in held}
    return frozenset(reached(step_id, outside))


def _read_outside(
    step_id: str, held: Collection[str], reads: Mapping[str, Sequence[str]]
) -> set[str]:
    """The steps whose frames the call of `step_id` reads, which computes `held` too."""
    return {read for each in (step_id, *held) for read in reads[each]} - set(held)


def _steps_read(workflow: Workflow) -> dict[str, list[str]]:
    return {
        step.id: [binding.from_step for binding in step.bindings.values()]
        for step in workflow.steps
    }


def _op_spec(
    tool: str, parameters: Mapping[str, Any], *, frame_slots: Collection[str] = ()
) -> dict[str, Any]:
    """The op-spec a `tool` call with `parameters` sends, as a stored recipe's tree states it.
    Unbound frame slots and populations take placeholders, since the populations are what the
    walk computes.

    Raises `PairingInvalidError` when `on` is all the op-spec refuses, and `OpSpecUnbuiltError` when
    `parameters` form no op-spec in any other way.
    """
    try:
        built = op_spec_of(tool, _buildable(parameters, frame_slots))
    except ValidationError as exc:
        if all(error["loc"][:1] == ("on",) for error in exc.errors()):
            raise PairingInvalidError("; ".join(validation_messages(exc))) from exc
        raise OpSpecUnbuiltError("; ".join(validation_messages(exc))) from exc
    except ArgumentsUnboundError as exc:
        raise OpSpecUnbuiltError(str(exc)) from exc
    fields = dict(parameters)
    fields.pop("operation", None)
    if fields.get("on") is not None and (paired := getattr(built, "on", None)) is not None:
        fields["on"] = dict(paired)
    return {"verb": built.verb.value, "parameters": fields}


def _buildable(parameters: Mapping[str, Any], frame_slots: Collection[str]) -> dict[str, Any]:
    return with_bound_population(
        {
            name: BOUND_FRAME if name in frame_slots and value is None else value
            for name, value in parameters.items()
        }
    )


type Written = Mapping[str, tuple[Mapping[str, JsonValue], Mapping[str, Binding]]]


@dataclass(frozen=True, slots=True)
class GroupPopulation:
    """The population a group's walk states. With `skipped`, the first refused step whose arguments
    form no op-spec, it is only a part of the group's.
    """

    population: list[dict[str, Any]]
    skipped: str | None


def step_groups(written: Written) -> list[list[str]]:
    rolling = [
        step_id for step_id, (arguments, _) in written.items() if ROLLING_PARAMETER in arguments
    ]
    return rolling_groups(_reads(written), rolling=rolling)


def group_populations(
    written: Written,
    *,
    members: Collection[str],
    terminal: Sequence[str],
    roots: Mapping[str, Root],
    verbs: Mapping[str, str],
    frame_slots: Mapping[str, Collection[str]],
    refused: Collection[str] = (),
) -> GroupPopulation:
    """The population the rolling steps `members` of one group take, walked over the trees of the
    terminals that read a member. `verbs` names each step's verb, since a two-sided one takes its
    output's columns from one side: `compare` from `right_frame_ref`.

    A step of `refused` whose arguments form no op-spec ends the walk of its terminal's tree alone,
    and the result names it as `skipped`.

    Raises `PopulationEmptyError` when a chain keeps no series of a retrieval,
    `PopulationLevelColumnMissingError` when a place-level filter reads one without place types, and
    `OpSpecUnbuiltError` for a step outside `refused`.
    """
    index = {step_id: position for position, step_id in enumerate(roots)}

    def node(step_id: str) -> dict[str, Any]:
        if step_id not in index:
            arguments, bindings = written[step_id]
            try:
                op_spec = _op_spec(
                    verbs[step_id],
                    {**dict.fromkeys(frame_slots[step_id]), **arguments},
                    frame_slots=frame_slots[step_id],
                )
            except (OpSpecUnbuiltError, PairingInvalidError) as exc:
                raise OpSpecUnbuiltError(str(exc), step_id=step_id) from exc
            return {
                "op_spec": op_spec,
                "inputs": {
                    parameter: node(binding.from_step) for parameter, binding in bindings.items()
                },
            }
        root: dict[str, Any] = {"root": index[step_id]}
        named = roots[step_id].named
        if not named:
            return root
        # `anchor_populations` takes one selection for every root, but each retrieval names its
        # entities, so they are stated as a filter over that root alone.
        predicates = [
            {"kind": "category_match", "column": column, "values": list(refs)}
            for column, refs in named.items()
        ]
        return {
            "op_spec": {"verb": _FILTER, "parameters": {_PREDICATES: predicates}},
            "inputs": {FRAME_PARAMETER: root},
        }

    datasets = [{"dataset": {"spec_id": root.spec_id}} for root in roots.values()]
    columns = [root.columns for root in roots.values()]
    reads = _reads(written)
    populations: list[dict[str, Any]] = []
    skipped: str | None = None
    for step_id in terminal:
        if reached(step_id, reads).isdisjoint(members):
            continue
        try:
            tree = node(step_id)
        except OpSpecUnbuiltError as exc:
            if exc.step_id not in refused:
                raise
            skipped = skipped or exc.step_id
            continue
        populations.extend(anchor_populations(tree, datasets, root_columns=columns))
    return GroupPopulation(population=canonical_populations(populations), skipped=skipped)


def _reads(written: Written) -> dict[str, list[str]]:
    return {
        step_id: [binding.from_step for binding in bindings.values()]
        for step_id, (_, bindings) in written.items()
    }


@dataclass(frozen=True, slots=True)
class RollingBound:
    """One literal of a rolling step's arguments that a reference governs. `bound` is
    `window_start`, `window_end` or `predicates/<index>`, and `op` the predicate's comparison,
    `None` for a window bound.
    """

    bound: str
    offset: int
    period: str
    op: str | None


def rolling_bounds(arguments: Mapping[str, JsonValue]) -> tuple[RollingBound, ...]:
    """Every literal of `arguments` a reference governs: the window's start, its end, then the
    predicates in order.
    """
    rolling = arguments.get(ROLLING_PARAMETER)
    if not isinstance(rolling, dict):
        return ()
    found = [
        _bound(bound, reference, arguments.get(bound), op=None)
        for bound in _WINDOW_BOUNDS
        if isinstance(reference := rolling.get(bound), dict)
    ]
    predicates = arguments.get(_PREDICATES)
    for index, predicate in enumerate(predicates if isinstance(predicates, list) else ()):
        if isinstance(predicate, dict) and isinstance(
            reference := predicate.get(ROLLING_PARAMETER), dict
        ):
            op = predicate.get("op")
            found.append(
                _bound(
                    f"{_PREDICATES}/{index}",
                    reference,
                    predicate.get("value"),
                    op=op if isinstance(op, str) else None,
                )
            )
    return tuple(found)


def relative_arguments(arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """A rolling step's arguments as its call states them, each governed literal a year relative to
    the latest one, which the call counts over the data it reads, and no `rolling`.
    """
    written = {name: value for name, value in arguments.items() if name != ROLLING_PARAMETER}
    predicates = arguments.get(_PREDICATES)
    rewritten = list(predicates) if isinstance(predicates, list) else []
    for governed in rolling_bounds(arguments):
        year = RelativePeriod(offset=governed.offset).model_dump()
        site, _, index = governed.bound.partition("/")
        if site != _PREDICATES:
            written[site] = year
            continue
        predicate = rewritten[int(index)]
        assert isinstance(predicate, dict)
        kept = {name: value for name, value in predicate.items() if name != ROLLING_PARAMETER}
        rewritten[int(index)] = {**kept, "value": year}
    if rewritten:
        written[_PREDICATES] = rewritten
    return written


def _bound(
    bound: str, reference: Mapping[str, JsonValue], literal: JsonValue, *, op: str | None
) -> RollingBound:
    offset = reference["offset"]
    assert isinstance(offset, int)
    assert isinstance(literal, str)
    return RollingBound(bound=bound, offset=offset, period=literal, op=op)
