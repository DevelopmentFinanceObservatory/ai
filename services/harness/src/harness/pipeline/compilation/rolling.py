"""Rolling periods in a compiled workflow: what a step carries and what is filled at run time.

A `growth`, `rank` or `filter` step whose plan states a period against the
newest data carries the tool's `rolling` argument beside its literal years.
`rolling.window_start` and `rolling.window_end` (a filter: `rolling` on each
period predicate) hold a reference `{anchor, offset, rule}`, and
`rolling.population` the series the newest period is taken over. The literal
years are the ones the plan read from Search.

`is_rolling` tells such a step from a fixed one: its arguments hold `rolling`.
A call states no such reference: it states each governed year relative to the
latest one (`relative_arguments`), and its answer names the year it counted from.

A newest period belongs to a group of rolling steps (`anchor_groups`). Two
rolling steps are in one group when some step reads both, directly or through
other steps, and the relation is transitive (`harness.plan.model.requirements.rolling_groups`
holds a plan's rolling years to one newest year per group). A frame computed
from two rolling steps states one period. A group's `roots` are the retrievals
its rolling steps rest on, and its `population` the series of those
retrievals that count. A retrieval no rolling step of the group reads is in
neither, so a dataset of fixed years joined above a rolling step, and a
dataset only another card reads, do not move the group's period
(`harness.plan.model.text.anchored_over` backs the plan's refusal to pair an open dataset
with a rolling step's period that is not resolved over it).

A rolling step, and a step that pairs rows resting on one, is computed with every
step under it that rests on a rolling step, as one calculation (`calculations`). dfo-apis
counts one latest year for a calculation, so two sides that would count from different
years alone count from one together, and its years stay relative. `rolling_bounds` lists
the literals a call states relative to that year.

`group_populations` builds each group's population from the arguments the
compiler wrote (`dfo_analysis_engine.spec.rolling.anchor_populations`): one entry for each chain
from a terminal step down to a retrieval that passes through a rolling step,
narrowed by the filters and entity bindings on the way and by the entities the
retrieval's requirement names. Every rolling step of one group carries the same
value. Its columns are spelled the way the approved source spells its roles,
like every other column the compiler writes.
`harness.pipeline.surface.frame_columns.bound_populations` spells them the way the retrieved
frames do.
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
    """The rolling steps of one group carry different populations.

    A group stands on one newest period, taken over one population, so
    steps that disagree cannot all be checked against it. The compiler writes
    one value on every step of a group, so a difference is a fault in the
    workflow.
    """


class OpSpecUnbuiltError(ValueError):
    """A step's arguments form no op-spec, so the populations walk cannot read it:
    a parameter the op-spec refuses, an `on` that pairs no columns member by member,
    or arguments the tool's signature cannot bind.

    `step_id` names the step once the walk meets it on a rolling chain
    (`group_populations`), and is `None` when `_op_spec` is called alone.
    """

    def __init__(self, reason: str, *, step_id: str | None = None) -> None:
        super().__init__(reason)
        self.step_id = step_id


@dataclass(frozen=True, slots=True)
class AnchorGroup:
    """The rolling steps of a workflow that stand on one newest period.

    `steps` are the group's rolling steps and `roots` the retrieval steps they
    rest on, both in the workflow's step order. `population` is the value every step
    of the group carries.
    """

    steps: tuple[str, ...]
    roots: tuple[str, ...]
    population: tuple[JsonValue, ...]


@dataclass(frozen=True, slots=True)
class Root:
    """One retrieval as a population sees it.

    `columns` are the columns a binding may name on its frame, in the approved
    source's spelling. `named` is each role column to the refs of the entities
    the retrieval's requirement names on it, which stand for a card's selection
    until a card states one.
    """

    spec_id: str
    columns: frozenset[str]
    named: Mapping[str, tuple[str, ...]]


def rolling_ref(period: RelativePeriod) -> dict[str, JsonValue]:
    """`period` as the tools take it, under the rule that chooses the newest period."""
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
    """`arguments` with `population` written on the `rolling` they hold."""
    rolling = arguments[ROLLING_PARAMETER]
    assert isinstance(rolling, dict)
    return {**arguments, ROLLING_PARAMETER: {**rolling, "population": list(population)}}


def is_rolling(step: WorkflowStep) -> bool:
    """Whether `step` states a period against the newest data, as its `rolling` says."""
    return step.args.get(ROLLING_PARAMETER) is not None


def anchor_groups(workflow: Workflow) -> tuple[AnchorGroup, ...]:
    """The groups `workflow`'s rolling steps form, in the order of each group's
    first step, or an empty tuple when no step rolls. See the module docstring.

    Raises:
        PopulationsDifferError: Two rolling steps of one group carry different
            populations, or one carries none.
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
    """Whether each row of `step` pairs a row of one side with a row of the other."""
    return step.tool.name in _PAIRED


def calculations(workflow: Workflow) -> dict[str, tuple[str, ...]]:
    """The steps a run calls, in step order, each with the steps computed inside its call.

    A rolling step, or a paired one resting on a rolling step, holds every step under it
    that rests on a rolling step, each after the steps it reads. Any other step holds none
    and reads the frames of the steps it names. A step held by others is called by itself
    only where it is terminal or a step reads its frame.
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
    """`step_id` and the steps whose calls give the frames its own call rests on."""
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
    """The op-spec a `tool` call with `parameters` sends, as a stored recipe's tree
    states it: the verb and `on` of the op-spec the tool itself builds
    (`analysis_mcp.runner.verbs.op_spec_of`), which picks the verb from the call's
    `operation` and turns a difference's `on`, and every other parameter as
    written. `operation` is no op-spec parameter, so it is left out.

    The op-spec is built with `harness.pipeline.surface.arguments.BOUND_FRAME` in each slot of
    `frame_slots` that `parameters` leaves `None`, and with
    `harness.pipeline.surface.arguments.BOUND_POPULATION` on a `rolling` that states none yet, since
    the populations are what the walk computes.

    Raises:
        analysis_mcp.opspec.models.PairingInvalidError: `on` is all the op-spec refuses:
            it lists a column twice or something other than a column name, maps
            something other than column names, or pairs two columns with one, as
            the tool refuses it.
        OpSpecUnbuiltError: `parameters` form no op-spec in any other way: a
            parameter the op-spec refuses, `on` beside it included, a required one
            left out, or one the tool does not take.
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
    """`parameters` with each `None` frame slot of `frame_slots` bound to
    `BOUND_FRAME`, and `BOUND_POPULATION` on a `rolling` that states no population."""
    return with_bound_population(
        {
            name: BOUND_FRAME if name in frame_slots and value is None else value
            for name, value in parameters.items()
        }
    )


type Written = Mapping[str, tuple[Mapping[str, JsonValue], Mapping[str, Binding]]]


@dataclass(frozen=True, slots=True)
class GroupPopulation:
    """The population a group's walk states (`group_populations`).

    `skipped` is the first refused step whose arguments form no op-spec, and `None`
    when every chain through the group was walked. When it is set, `population`
    holds the chains walked beside it alone, a part of the group's population.
    """

    population: list[dict[str, Any]]
    skipped: str | None


def step_groups(written: Written) -> list[list[str]]:
    """The rolling steps of `written` in the groups that stand on one newest period
    each (`harness.plan.model.requirements.rolling_groups`), in step order."""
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
    """The population the rolling steps `members` of one group carry, from the
    arguments written for the workflow's steps.

    It is walked over the trees of the terminals that read a member, so a step
    on no chain through the group is never read. A terminal's rolling steps are
    all of one group, since it reads each of them. A step of `refused` whose
    arguments form no op-spec ends the walk of its terminal's tree alone, so the
    other terminals' trees are still walked and their faults raised. The result
    then names that step as `skipped`, and holds the population of the trees
    walked.

    Args:
        written: Each step's literal arguments and bindings, by step id. A
            rolling step's arguments hold `rolling`, with no population yet.
        members: The group's rolling steps (`step_groups`).
        terminal: The workflow's terminal steps. Every step feeds one.
        roots: Each retrieval step, by step id.
        verbs: Each other step's tool. A two-sided verb's output takes its
            columns from one side (`right_frame_ref` for a `compare`), and the
            populations read that side by its verb, as they read a stored
            recipe's tree. Each step's arguments are read as the op-spec its
            tool sends (`_op_spec`).
        frame_slots: Each other step's frame parameters, bound or not. A
            two-sided verb reads `frame_ref` on both sides when its second
            frame parameter is left out.
        refused: The steps whose arguments an issue already refuses.

    Raises:
        dfo_analysis_engine.spec.rolling.PopulationEmptyError: The bindings on one chain keep no
            series of a retrieval.
        dfo_analysis_engine.spec.rolling.PopulationLevelColumnMissingError: A place-level filter
            reads a retrieval that carries no place types.
        OpSpecUnbuiltError: The arguments of a step outside `refused` on a chain form
            no op-spec, its `on` included, naming that step.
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
        # `anchor_populations` takes one selection for every root. Each
        # retrieval names its own entities, so they are stated as a filter
        # over that root alone.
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
    """The steps each step of `written` reads, by step id."""
    return {
        step_id: [binding.from_step for binding in bindings.values()]
        for step_id, (_, bindings) in written.items()
    }


@dataclass(frozen=True, slots=True)
class RollingBound:
    """One literal of a rolling step's arguments that a reference governs.

    `bound` is `window_start`, `window_end`, or `predicates/<index>` for the
    predicate at that index of `predicates`. `offset` is the reference's.
    `period` is the literal the arguments hold for it. `op` is the
    predicate's comparison, and `None` for a window bound.
    """

    bound: str
    offset: int
    period: str
    op: str | None


def rolling_bounds(arguments: Mapping[str, JsonValue]) -> tuple[RollingBound, ...]:
    """Every literal of `arguments` a reference governs.

    The window bounds come first, start then end, then the predicates in
    order. Empty for arguments that hold no `rolling`.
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
    """A rolling step's arguments as its call states them, each governed literal
    (`rolling_bounds`) as a year relative to the latest one, and no `rolling`.

    The call counts the latest year over the data it reads
    (`analysis_mcp.opspec.types.RelativeYear`).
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
