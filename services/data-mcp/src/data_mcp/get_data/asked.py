"""The dataset a `get_data` call asks for when it asks for more than `spec_id` as it stands.

A `scope` is an edit of the stored dataset and stays a base dataset
(`data_mcp.get_data.scope`). `stat_vars` "sum" and a `breakdown` are calculations: one
`aggregate` over the dataset, edited first where the call sets a `scope` too, which route 5
stores as a derived dataset (`common.apis.derive`). Either way the call then reads the latest
version of the dataset it arrived at as `data_mcp.get_data.version_path` reads any other, so
the frame, the digest and a background call work the same.

The steps of a calculation name a role by the word of its side, `provider`, `recipient` or
`place`, and `period` for a dataset with none. An `aggregate` keeps the period and the roles
it names, and adds up the statistical variables and every other role. A role whose members the
call did not name and the calculation cannot keep apart is refused, so no total adds up
places the caller has not been told of.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from common.apis import versions
from common.apis.derive import (
    DerivedVersion,
    InputVersion,
    PostedDerive,
    derived_version,
    post_derived,
)
from common.apis.v2_problem import V2Problem
from common.mcp.refusal import fenced_detail
from common.reading.lists import joined
from common.service.call_limit import CallDeadline
from dfo_analysis_engine.vocabulary.place_type import enrichment_role
from dfo_frame_grammar import unit_cell_to_json
from fastmcp.tools import ToolResult

from data_mcp.get_data.models import Breakdown, GetDataScope
from data_mcp.get_data.scope import (
    ROLE_WORDS,
    WINDOWS,
    BaseDataset,
    axis_of,
    base_dataset,
    invalid,
    sets_a_member,
    stated_roles,
    word_of,
)
from data_mcp.get_data.version_path import (
    Refused,
    RegisteredFrame,
    read_registered,
    read_version,
    refusing,
    request_in_background,
    version_result,
)
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.refusals.upstream_map import UPSTREAM_CODE_MAP
from data_mcp.refusals.v2_problem import (
    DERIVE_STEP_INVALID,
    problem_of,
    refusal_for_v2_error,
    relayed,
)
from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.deadline import DEADLINE_RETRY_AFTER_S, current_call_budget
from data_mcp.upstream.errors import UpstreamError

_TOOL = "get_data"

# The name of the one input of a calculation, and of its one step.
_INPUT = "data"
_STEP = "total"

# A sentence of a dfo-apis detail that tells an API caller which route to call.
_FOR_API_CALLERS = re.compile(r"/v2/|\b(?:GET|POST)\b")


def changes_dataset(
    *, scope: GetDataScope | None, stat_vars: str, breakdown: Breakdown | None
) -> bool:
    """Whether the call asks for more than the stored dataset as it stands."""
    return sets_a_member(scope) or stat_vars == "sum" or breakdown is not None


@dataclass(frozen=True, kw_only=True)
class _Calculation:
    """A stored calculation over a base dataset. `argument` is the `get_data` argument that
    asked for it, `by` the words of the roles it keeps apart, and `read` the version of the
    base dfo-apis named as its latest before the build."""

    posted: PostedDerive
    argument: str
    by: tuple[str, ...]
    read: Mapping[str, str]


async def read_asked(
    *,
    client: UpstreamClient,
    spec_id: str,
    scope: GetDataScope | None,
    stat_vars: str,
    breakdown: Breakdown | None,
    settings: Settings,
    writer: str,
    deadline: CallDeadline,
    place_types: bool,
    background: bool,
    starts_only: bool,
) -> ToolResult:
    """`get_data`'s result for `spec_id` under the `scope`, sum or `breakdown` a call sets, or
    its refusal. With `background` no request waits for a build, and with `starts_only` the
    call starts the build of the dataset it arrives at and reads nothing
    (`version_path.request_in_background`)."""
    argument = "breakdown" if breakdown is not None else "stat_vars"

    async def read(dataset_id: str) -> tuple[dict[str, Any], RegisteredFrame]:
        return await read_registered(
            client=client,
            dataset_id=dataset_id,
            settings=settings,
            writer=writer,
            deadline=deadline,
            place_types=place_types,
            background=background,
        )

    async def answered() -> ToolResult:
        base, calculation = await _found(
            client,
            spec_id,
            scope=scope,
            stat_vars=stat_vars,
            breakdown=breakdown,
            deadline=deadline,
        )
        dataset_id = base.dataset_id if calculation is None else calculation.posted.dataset_id
        if starts_only:
            return await request_in_background(
                client=client, dataset_id=dataset_id, deadline=deadline
            )
        facts, frame = await read(dataset_id)
        if stat_vars == "sum" and calculation is None and frame.stat_var_count > 1:
            # A definition need not say that its dataset covers several variables. Its frame does.
            calculation = await _calculate(client, base, None, deadline=deadline)
            facts, frame = await read(calculation.posted.dataset_id)
        _check_bound(base, frame)
        if calculation is None:
            return version_result(
                facts, frame, notes=_opened_notes(base), entity_labels=base.labels
            )
        return await _calculated(client, base, calculation, facts, frame, deadline=deadline)

    try:
        return await answered()
    except Refused as refused:
        cause = refused.__cause__
        refusal = refused.refusal
        if isinstance(cause, versions.BuildFailed):
            refusal = _refusal(cause.problem, argument=argument)
    except UpstreamError as exc:
        problem = problem_of(exc)
        refusal = (
            refusal_for_v2_error(exc, tool=_TOOL)
            if problem is None
            else _refusal(problem, exc=exc, argument=argument)
        )
    return to_tool_result(refusal)


async def _found(
    client: UpstreamClient,
    spec_id: str,
    *,
    scope: GetDataScope | None,
    stat_vars: str,
    breakdown: Breakdown | None,
    deadline: CallDeadline,
) -> tuple[BaseDataset, _Calculation | None]:
    """The base dataset the call names under its `scope`, and the calculation over it that a
    sum or a `breakdown` asks for, both stored and neither built. A sum of a dataset that
    does not say it covers several codes is left to the caller, who can count its variables."""
    try:
        async with asyncio.timeout(_left(deadline, current_call_budget().pre_mint_reserve_s)):
            base = await base_dataset(client, spec_id, scope=scope, deadline=deadline)
            if breakdown is None and not (stat_vars == "sum" and _several_codes(base)):
                return base, None
            return base, await _calculate(client, base, breakdown, deadline=deadline)
    except TimeoutError as exc:
        raise Refused(
            ToolRefusal.service_unavailable(
                service="dfo-apis",
                detail="finding the dataset did not finish within its share of this call's "
                "deadline",
                retry_after_s=DEADLINE_RETRY_AFTER_S,
            )
        ) from exc


def _left(deadline: CallDeadline, reserve_s: float) -> float:
    return max(deadline.reserving(reserve_s).remaining(), 0.0)


def _slots(definition: Mapping[str, Any]) -> Mapping[str, Any]:
    shape = definition.get("shape")
    slots = shape.get("slots") if isinstance(shape, dict) else None
    return slots if isinstance(slots, dict) else {}


def _codes(binding: object) -> int:
    """How many codes a slot's `binding` names."""
    members = binding.get("set") if isinstance(binding, dict) else None
    return len(members) if isinstance(members, list) else 1


def _several_codes(base: BaseDataset) -> bool:
    return any(_codes(binding) > 1 for binding in _slots(base.definition).values())


def _kept_apart(definition: Mapping[str, Any]) -> tuple[str, ...]:
    """The words of the roles whose lines a calculation keeps apart: each one the definition
    binds or opens, and every place of a dataset that names no role and is no flow."""
    if words := sorted({word_of(role) for role in stated_roles(definition)}):
        return tuple(words)
    shape = definition.get("shape")
    flow = isinstance(shape, dict) and shape.get("population_type") == "FinancialFlow"
    return () if flow else (ROLE_WORDS["place"],)


async def _calculate(
    client: UpstreamClient,
    base: BaseDataset,
    breakdown: Breakdown | None,
    *,
    deadline: CallDeadline,
) -> _Calculation:
    """Store the sum of `base`'s series, or its `breakdown`."""
    words = _kept_apart(base.definition)
    by: list[Any] = list(words)
    if breakdown is not None:
        _check_breakdown(base.definition, breakdown)
        by.append({"role": breakdown.code_system, "level": breakdown.level})
    steps = [{"as": _STEP, "op": "aggregate", "input": _INPUT, "by": by or ["period"]}]
    with refusing():
        posted = await post_derived(
            client, {"inputs": {_INPUT: base.dataset_id}, "steps": steps}, deadline=deadline
        )
    return _Calculation(
        posted=posted,
        argument="stat_vars" if breakdown is None else "breakdown",
        by=words,
        read={} if base.latest is None else {_INPUT: base.latest},
    )


def _check_breakdown(definition: Mapping[str, Any], breakdown: Breakdown) -> None:
    """Refuse a `breakdown` of a code system the dataset does not list codes of."""
    slots, system = _slots(definition), breakdown.code_system
    if system in slots and _codes(slots[system]) > 1:
        return
    listed = sorted(slot for slot, binding in slots.items() if _codes(binding) > 1)
    if system in slots:
        fault = f"this dataset holds one {system} code, so there is nothing to break down"
    else:
        fault = f"this dataset lists no {system} codes"
    if listed:
        remedy = f"Break it down by {joined(listed, conjunction='or')}"
    else:
        remedy = (
            "Search again naming the groups to compare, such as health and education, and "
            "break that dataset down, or read this one without breakdown"
        )
    raise invalid("/breakdown/code_system", f"{fault}. {remedy}")


def _check_bound(base: BaseDataset, frame: RegisteredFrame) -> None:
    """Refuse a frame without a column for a role the call named places under."""
    columns = {word_of(column) for column in frame.role_keys}
    for noun, role in base.bound.items():
        if axis_of(noun) is not None and word_of(noun) not in columns:
            raise invalid(
                f"/scope/entities/{role}",
                f"this dataset has no {role}, so naming one did not narrow it. Leave {role} out",
                role=role,
            )


async def _calculated(
    client: UpstreamClient,
    base: BaseDataset,
    calculation: _Calculation,
    facts: Mapping[str, Any],
    frame: RegisteredFrame,
    *,
    deadline: CallDeadline,
) -> ToolResult:
    """The result of a calculation. Its version states no sentence, citation or dimensions, so
    the digest takes them from the version of the base it was built from."""
    with refusing():
        version = derived_version(facts, inputs=calculation.posted.inputs, read=calculation.read)
    [source] = version.inputs
    made_from = await read_version(client, source.dataset_id, source.built, deadline=deadline)
    dimensions = [entry for entry in made_from.get("dimensions") or () if isinstance(entry, dict)]
    for entry in dimensions:
        role, count = str(entry.get("name")), entry.get("count")
        if (
            axis_of(role) is not None
            and word_of(role) not in calculation.by
            and type(count) is int
            and count > 1
        ):
            raise invalid(
                f"/{calculation.argument}",
                f"the total would add up all {count} {word_of(role)}s of this dataset. Name the "
                f"ones to keep under {word_of(role)} in scope.entities",
            )
    kept = [entry for entry in dimensions if word_of(str(entry.get("name"))) in calculation.by]
    base_coverage, coverage = made_from.get("coverage") or {}, facts.get("coverage") or {}
    told = {
        **facts,
        "sentence": _sentence(made_from, calculation, frame),
        "citation": made_from.get("citation"),
        "dimensions": kept,
        "party_totals_left_out": made_from.get("party_totals_left_out"),
        "coverage": {**coverage, "held_back": base_coverage.get("held_back")},
        "warnings": [*(made_from.get("warnings") or ()), *(facts.get("warnings") or ())],
    }
    return version_result(
        facts,
        frame,
        told=told,
        notes=[*_moved_notes(version.moved), *_opened_notes(base)],
        entity_labels=base.labels,
        derived={
            **_derived(version, frame),
            "sentence": told["sentence"],
            "citation": told["citation"],
            "dimensions": kept,
        },
    )


def _sentence(
    made_from: Mapping[str, Any], calculation: _Calculation, frame: RegisteredFrame
) -> str:
    measured = str(made_from.get("sentence") or "The dataset's series").rstrip(".")
    per = joined([*calculation.by, "period"])
    codes = [key.removeprefix("stat_var_") for key in _keys(frame) if key.startswith("stat_var_")]
    within = f" within each {joined(codes)} group" if codes else ""
    return f"{measured}: added up{within}, one total per {per}."


def _moved_notes(moved: Sequence[InputVersion]) -> list[str]:
    return [
        f"The source data was updated while this was prepared: the total uses the newer version "
        f"of {source.dataset_id}, so it can differ from figures read from that dataset before. "
        "Tell the user the data was updated, and read that dataset again before setting its "
        "figures beside this total."
        for source in moved
    ]


def _opened_notes(base: BaseDataset) -> list[str]:
    return [
        f"Note: scope.entities left out the {word_of(role)}s the dataset named, so this data "
        f"covers every {word_of(role)}. To keep them, name them under {word_of(role)} too."
        for role in base.opened
    ]


def _keys(frame: RegisteredFrame) -> list[str]:
    """The role columns of `frame` that name its lines, without the types of their places."""
    roles = frame.role_keys
    return [key for key in roles if enrichment_role(key, roles=roles) is None]


def _derived(version: DerivedVersion, frame: RegisteredFrame) -> dict[str, Any]:
    """What a calculation over the result's frame reads: the version, the version of each
    input it was built from, and its columns, line keys and unit, `None` where its rows have
    several."""
    unit = frame.units[0] if len(frame.units) == 1 else None
    periods = version.resolved_periods
    return {
        "dataset_id": version.dataset_id,
        "version_id": version.version_id,
        "inputs": [{**asdict(source), "moved": source.moved} for source in version.inputs],
        "columns": list(frame.columns),
        "keys": _keys(frame),
        "unit": None if unit is None else unit_cell_to_json(unit),
        "resolved_periods": None if periods is None else dict(version.facts["resolved_periods"]),
        "members_left_out": [dict(left.params) for left in version.members_left_out],
        "warnings": [dict(warning) for warning in version.facts.get("warnings") or ()],
    }


def _argument_pointer(pointer: str | None, *, argument: str) -> str | None:
    """A pointer into a route 5 body as one into `get_data`'s arguments."""
    if pointer is None:
        return None
    steps = pointer.strip("/").split("/")
    at = pointer
    match steps:
        case ["set", "roles" | "open_roles", *rest]:
            at = "/".join(["/scope/entities", *rest[:1]])
        case ["set", "window", *_]:
            at = "/scope/window"
        case ["set", "facets", *rest]:
            names = {"measurement_method": "measurementMethod"}
            at = "/".join(["/scope/facets", *(names.get(axis, axis) for axis in rest[:1])])
        case ["set" | "clear", *_]:
            at = "/scope"
        case ["derive", "steps", *_]:
            at = "/breakdown/level" if steps[-1] == "level" else f"/{argument}"
        case ["base", *_] | ["derive", "inputs", *_]:
            at = "/spec_id"
    return at


def _advice(pointer: str) -> str:
    """An edit of the argument at `pointer` that dfo-apis takes."""
    if pointer.startswith("/scope/entities/"):
        return f"Name other places, or leave {pointer.rsplit('/', 1)[-1]} out of scope.entities."
    if pointer.startswith("/scope/facets/"):
        return (
            f"Leave {pointer.rsplit('/', 1)[-1]} out of scope.facets to keep the platform's own "
            "choice."
        )
    if pointer.startswith("/scope/window"):
        return f"A window is {WINDOWS}."
    if pointer.startswith("/breakdown"):
        return "Use a lower level, or leave breakdown out to read each series."
    if pointer == "/stat_vars":
        return 'Use stat_vars "separate" to read each series.'
    return "Call get_data with the spec_id alone to read the dataset as it stands."


def _refusal(problem: V2Problem, *, argument: str, exc: UpstreamError | None = None) -> ToolRefusal:
    """`get_data`'s refusal of a `/v2` problem, with its reason in the tool's own arguments.

    A calculation dfo-apis refuses as unfit to add up refuses `rollup_not_summable`. A code
    with a refusal of its own keeps it. Any other problem the caller can mend refuses
    `request_invalid` at the argument at fault, with an edit that works."""
    pointer = _argument_pointer(problem.pointer, argument=argument)
    detail = " ".join(
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", problem.detail or "")
        if not _FOR_API_CALLERS.search(sentence)
    )
    if problem.code == DERIVE_STEP_INVALID and pointer != "/breakdown/level":
        if problem.cause == "role_ambiguous":
            return ToolRefusal.request_invalid(
                tool=_TOOL,
                pointer=f"/{argument}",
                detail="the platform cannot keep the places of this dataset apart while it adds "
                "up the series. Name the places in scope.entities, or leave "
                f"{argument} out to read each series",
                trace_id=problem.trace_id,
            )
        return ToolRefusal.rollup_not_summable(
            axes=[], detail=fenced_detail(detail), trace_id=problem.trace_id
        )
    if problem.action != "fix" or (
        problem.code in UPSTREAM_CODE_MAP and problem.code != "request_invalid"
    ):
        told = relayed(problem, exc=exc, pointer_of=lambda stated: pointer or stated)
        return from_upstream_error(told, tool=_TOOL)
    at = pointer or "/scope"
    reason = fenced_detail(detail.rstrip(".")) if detail else "the platform cannot serve this"
    return ToolRefusal.request_invalid(
        tool=_TOOL,
        pointer=at,
        detail=f"{reason}. {_advice(at)}",
        trace_id=problem.trace_id,
    )
