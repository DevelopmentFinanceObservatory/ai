"""The dataset a `get_data` call asks for when it asks for more than `spec_id` as it stands.

A `scope` is an edit of the stored dataset and stays a base dataset
(`data_mcp.get_data.scope`). `stat_vars` "sum" and a `breakdown` are calculations: one
`aggregate` over the dataset, edited first where the call sets a `scope` too, which route 5
stores as a derived dataset (`common.apis.derive`). Either way the call then reads the latest
version of the dataset it arrived at as `data_mcp.get_data.version_path` reads any other, so
the frame, the digest and a background call work the same.

The steps of a calculation name a role by the word of its side, `provider`, `recipient` or
`place`, and `period` for a dataset with none (`_calculate`). An `aggregate` keeps the period
and the roles it names, and adds up the statistical variables and every other role. A provider or a
recipient the definition leaves unstated is added up without the totals a source publishes for
groups of them, which dfo-apis leaves out, and the result says so (`_unstated_notes`). Places the
calculation cannot keep apart are refused, since groups of places overlap.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from typing import Any

from common.apis import versions
from common.apis.dcid import bare_dcid
from common.apis.definition_roles import ROLE_WORDS, axis_of, kept_apart, word_of
from common.apis.derive import (
    DerivedVersion,
    InputVersion,
    PostedDerive,
    derived_version,
    post_derived,
    reads_parties_alone,
    reporters_summed,
)
from common.apis.v2_problem import V2Problem
from common.mcp.refusal import SERIES_COUNTED_TWICE, fenced_detail
from common.reading.lists import joined
from common.service.call_limit import CallDeadline
from dfo_analysis_engine.vocabulary.place_type import enrichment_role
from dfo_frame_grammar import unit_cell_to_json
from fastmcp.tools import ToolResult

from data_mcp.get_data.code_levels import code_level
from data_mcp.get_data.models import Breakdown, GetDataScope
from data_mcp.get_data.scope import (
    WINDOWS,
    BaseDataset,
    base_dataset,
    invalid,
    sets_a_member,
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

# An example of the group totals a source publishes on each side of a flow.
_GROUP_TOTALS = {"provider": "all donors", "recipient": "all developing countries"}

# What to do for a breakdown the dataset cannot give.
_SEARCH_GROUPS = (
    "Search again naming the groups to compare, such as health and education, and break that "
    "dataset down"
)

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
    base dfo-apis named as its latest before the build. `sources` holds the facts of each
    version of the base read so far, by its id."""

    posted: PostedDerive
    argument: str
    by: tuple[str, ...]
    read: Mapping[str, str]
    sources: dict[str, Mapping[str, Any]]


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

    async def read(
        dataset_id: str, calculation: _Calculation | None = None
    ) -> tuple[dict[str, Any], RegisteredFrame]:
        async def source(facts: Mapping[str, Any]) -> None:
            if calculation is not None:
                await _read_source(client, calculation, facts, deadline=deadline)

        return await read_registered(
            client=client,
            dataset_id=dataset_id,
            settings=settings,
            writer=writer,
            deadline=deadline,
            place_types=place_types,
            background=background,
            beside=source,
        )

    async def answered() -> ToolResult:
        base, calculation, code_note = await _found(
            client,
            spec_id,
            scope=scope,
            stat_vars=stat_vars,
            breakdown=breakdown,
            deadline=deadline,
        )
        notes = _opened_notes(base)
        dataset_id = base.dataset_id if calculation is None else calculation.posted.dataset_id
        if starts_only:
            return await request_in_background(
                client=client, dataset_id=dataset_id, deadline=deadline
            )
        facts, frame = await read(dataset_id, calculation)
        if stat_vars == "sum" and calculation is None and frame.stat_var_count > 1:
            # A definition need not say that its dataset covers several variables. Its frame does.
            calculation = await _calculate(client, base, None, made_from=facts, deadline=deadline)
            facts, frame = await read(calculation.posted.dataset_id, calculation)
        _check_bound(base, frame)
        if calculation is None:
            return version_result(
                facts, frame, notes=notes, breakdown_note=code_note, entity_labels=base.labels
            )
        if breakdown is not None:
            code_note = _undivided(base, breakdown, frame)
        return _calculated(base, calculation, facts, frame, notes=notes, breakdown_note=code_note)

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
) -> tuple[BaseDataset, _Calculation | None, str | None]:
    """The base dataset the call names under its `scope`, and the calculation over it that a
    sum or a `breakdown` asks for, both stored and neither built. A sum of a dataset that
    does not say it covers several codes is left to the caller, who can count its variables.

    A dataset that holds one code of the system is broken down at a level below the code where
    the code has codes there. Any other breakdown of it has one group, the dataset itself, and
    comes back as the base dataset with the note that says so."""
    try:
        async with asyncio.timeout(_left(deadline, current_call_budget().pre_mint_reserve_s)):
            base = await base_dataset(client, spec_id, scope=scope, deadline=deadline)
            if breakdown is None and not (stat_vars == "sum" and _several_codes(base)):
                return base, None, None
            if (
                breakdown is not None
                and (code := _one_code(base.definition, breakdown)) is not None
                and (note := await _one_group(client, code, breakdown, deadline=deadline))
            ):
                return base, None, note
            return base, await _calculate(client, base, breakdown, deadline=deadline), None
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


def _codes(binding: object) -> list[str]:
    """The codes a slot's `binding` names: none where the slot is open."""
    members = binding.get("set") if isinstance(binding, dict) else [binding]
    return [code for code in members or () if isinstance(code, str)]


def _several_codes(base: BaseDataset) -> bool:
    return any(len(_codes(binding)) > 1 for binding in _slots(base.definition).values())


async def _calculate(
    client: UpstreamClient,
    base: BaseDataset,
    breakdown: Breakdown | None,
    *,
    made_from: Mapping[str, Any] | None = None,
    deadline: CallDeadline,
) -> _Calculation:
    """Store the sum of `base`'s series, or its `breakdown`. `made_from` is the facts of the
    base's version, where the caller has them. Else those of its latest version are read where
    dfo-apis names one, so a total over unnamed places is refused before it is built.

    A calculation keeps apart the lines of each role the definition binds or opens. A
    definition that names none covers every place where its measure is observed at places, and
    is one total otherwise. A version stating the sides of a flow and no place holds no column
    `place` (`_has_no_place`). Else dfo-apis knows: it refuses the column where the dataset has
    none, and the calculation is then posted again without it.

    A definition that leaves the code system out holds each of its codes, and dfo-apis breaks it
    down where those codes add up to its total. It refuses the column otherwise.

    The rows are the dataset's own, added up by code, so parties and years with no figure refuse
    nothing: the step states `allow_sparse`, and dfo-apis warns how many have one."""
    words = kept_apart(base.definition)
    argument = "stat_vars" if breakdown is None else "breakdown"
    if made_from is None and base.latest is not None:
        with suppress(Refused, UpstreamError):
            # A version withdrawn since, say. The one the build reads is checked in its place.
            made_from = await read_version(client, base.dataset_id, base.latest, deadline=deadline)
    if made_from is not None:
        _check_total(made_from, words or (ROLE_WORDS["place"],), argument=argument)

    async def post(by: Sequence[str]) -> PostedDerive:
        columns: list[Any] = list(by)
        if breakdown is not None:
            columns.append({"role": breakdown.code_system, "level": breakdown.level})
        step = {
            "as": _STEP,
            "op": "aggregate",
            "input": _INPUT,
            "by": columns or ["period"],
            "allow_sparse": True,
        }
        derive = {"inputs": {_INPUT: base.dataset_id}, "steps": [step]}
        try:
            with refusing():
                return await post_derived(client, derive, deadline=deadline)
        except UpstreamError as exc:
            if breakdown is None or not _lacks_column(exc, len(by)):
                raise
            raise _lists_no_codes(breakdown) from exc

    if words or (made_from is not None and _has_no_place(made_from)):
        posted = await post(words)
    else:
        try:
            words = (ROLE_WORDS["place"],)
            posted = await post(words)
        except UpstreamError as exc:
            if not _lacks_column(exc, 0):
                raise
            words = ()
            posted = await post(words)
    return _Calculation(
        posted=posted,
        argument=argument,
        by=words,
        read={} if base.latest is None else {_INPUT: base.latest},
        sources={} if made_from is None else {str(made_from.get("id")): made_from},
    )


async def _read_source(
    client: UpstreamClient,
    calculation: _Calculation,
    facts: Mapping[str, Any],
    *,
    deadline: CallDeadline,
) -> None:
    """Add to the `calculation`'s `sources` the facts of the version of the base that the build
    `facts` states was made from."""
    inputs = facts.get("inputs")
    built = inputs.get(_INPUT) if isinstance(inputs, dict) else None
    if isinstance(built, str) and built not in calculation.sources:
        calculation.sources[built] = await read_version(
            client, calculation.posted.inputs[_INPUT], built, deadline=deadline
        )


def _dimensions(made_from: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What the version `made_from` states varies in its data."""
    stated = made_from.get("dimensions")
    if not isinstance(stated, list):
        raise Refused(
            ToolRefusal.upstream_response_unusable(
                detail="the version the total is made from does not state its dimensions"
            )
        )
    return [entry for entry in stated if isinstance(entry, dict)]


def _has_no_place(made_from: Mapping[str, Any]) -> bool:
    """Whether the base `made_from` states is about the parties of a flow and no place."""
    axes = {axis_of(str(entry.get("name"))) for entry in _dimensions(made_from)} - {None}
    return bool(axes) and "place" not in axes


def _left_out(made_from: Mapping[str, Any], by: Collection[str]) -> list[dict[str, Any]]:
    """The roles of the base `made_from` states that a total by `by` does not keep apart."""
    return [
        entry
        for entry in _dimensions(made_from)
        if axis_of(role := str(entry.get("name"))) is not None and word_of(role) not in by
    ]


def _added_up(made_from: Mapping[str, Any], by: Collection[str]) -> list[dict[str, Any]]:
    """The roles of the base `made_from` states that a total by `by` adds up: those outside
    `by` with several members or with no count."""
    return [
        entry
        for entry in _left_out(made_from, by)
        if not (type(count := entry.get("count")) is int and count <= 1)
    ]


def _unstated_notes(
    made_from: Mapping[str, Any], by: Collection[str], *, facts: Mapping[str, Any]
) -> list[str]:
    """What the total by `by` whose version has `facts` covers on each side of the flow the
    definition leaves unstated. The digest names the group totals the facts state as left out."""
    if not reads_parties_alone(facts):
        return []
    return [
        f"Note: the dataset names no {word}, so each figure adds up every {word} in the data."
        for entry in _added_up(made_from, by)
        if (word := word_of(str(entry.get("name")))) in _GROUP_TOTALS
    ]


def _check_total(made_from: Mapping[str, Any], by: Collection[str], *, argument: str) -> None:
    """Refuse a total that adds up places the call has not been told of: a place the base
    `made_from` states, outside `by`, with several members or with no count."""
    for entry in _added_up(made_from, by):
        word, count = word_of(str(entry.get("name"))), entry.get("count")
        if word != ROLE_WORDS["place"]:
            continue
        several = f"all {count} {word}s" if type(count) is int else f"every {word}"
        raise invalid(
            f"/{argument}",
            f"the total would add up {several} of this dataset. Name the ones to keep under "
            f"{word} in scope.entities",
        )


def _lacks_column(exc: UpstreamError, position: int) -> bool:
    """Whether dfo-apis refused a calculation because its input lacks the column at `position`
    of those the step keeps apart."""
    problem = problem_of(exc)
    return (
        problem is not None
        and problem.code == DERIVE_STEP_INVALID
        and problem.cause == "role_ambiguous"
        and problem.pointer == f"/derive/steps/0/by/{position}"
    )


def _one_code(definition: Mapping[str, Any], breakdown: Breakdown) -> str | None:
    """The one code of the `breakdown`'s system the dataset holds, `None` where it lists several
    or leaves the system out. Refuses a system it states no code of."""
    slots, system = _slots(definition), breakdown.code_system
    if system not in slots:
        return None
    if not (codes := _codes(slots[system])):
        raise _lists_no_codes(breakdown)
    return codes[0] if len(codes) == 1 else None


def _lists_no_codes(breakdown: Breakdown) -> Refused:
    """The refusal of a `breakdown` by a system the dataset has no codes of that add up. It
    names no other system of the dataset, since the codes of some overlap."""
    return invalid(
        "/breakdown/code_system",
        f"this dataset lists no {breakdown.code_system} codes that add up. {_SEARCH_GROUPS}, or "
        "read this one without breakdown",
    )


async def _one_group(
    client: UpstreamClient, code: str, breakdown: Breakdown, *, deadline: CallDeadline
) -> str | None:
    """The note on a `breakdown` of a dataset that holds `code` alone, where its one group is
    the whole dataset, and `None` where the level is below the code and the code has codes
    there. Refuses a level above the code, whose group the dataset holds only part of."""
    system, asked = breakdown.code_system, breakdown.level
    place = await code_level(client, code, deadline=deadline)
    if place is None:
        raise invalid(
            "/breakdown/code_system",
            f"this dataset holds one {system} code, {code}, and the platform does not say which "
            "level it is at. Leave breakdown out to read the dataset",
        )
    if asked > place.level and place.below:
        return None
    named = f"one {system} code, {fenced_detail(place.label)} ({code}), at level {place.level}"
    if asked < place.level:
        raise invalid(
            "/breakdown/level",
            f"this dataset holds {named}, which is only part of its group at level {asked}. "
            f"Use level {place.level}, or leave breakdown out",
        )
    deeper = (
        f"The code system has codes below it, at level {place.level + 1}: break down at that level "
        "to see whether this data has amounts on them."
        if place.below
        else "The code system has no codes below it."
    )
    return (
        f"Note: this dataset holds {named}, so the breakdown has that one group. {deeper} The rows "
        "are the dataset's own: each series stands apart, not added up, and there is no "
        f"stat_var_{system} column."
    )


def _undivided(base: BaseDataset, breakdown: Breakdown, frame: RegisteredFrame) -> str | None:
    """The note on a `breakdown` below the one code `base` holds, where every row of its `frame`
    is on that code. The code system has codes below it (`_one_group`), and the data has none."""
    code = _one_code(base.definition, breakdown)
    held = frame.alone.get(f"stat_var_{breakdown.code_system}")
    if code is None or held is None or bare_dcid(held) != code:
        return None
    return (
        f"Note: every amount in the data asked for is recorded on {code} itself, so the breakdown "
        "has that one group. The code system has codes below it, and this data has no amounts on "
        "them."
    )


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


def _calculated(
    base: BaseDataset,
    calculation: _Calculation,
    facts: Mapping[str, Any],
    frame: RegisteredFrame,
    *,
    notes: Sequence[str],
    breakdown_note: str | None,
) -> ToolResult:
    """The result of a calculation. Its version states no sentence, citation or dimensions, so
    the digest takes them from the version of the base it was built from. `derived.added_up`
    states the roles the total does not keep apart as that version does, each with the count of
    its members, since no row of the total names them."""
    if doubled := reporters_summed(base.definition):
        warned: dict[str, Any] = {"warnings": [*(facts.get("warnings") or ()), *doubled]}
        facts = {**facts, **warned}
    with refusing():
        version = derived_version(facts, inputs=calculation.posted.inputs, read=calculation.read)
    [source] = version.inputs
    made_from = calculation.sources[source.built]
    _check_total(made_from, calculation.by, argument=calculation.argument)
    kept = [
        entry
        for entry in _dimensions(made_from)
        if word_of(str(entry.get("name"))) in calculation.by
    ]
    base_coverage, coverage = made_from.get("coverage") or {}, facts.get("coverage") or {}
    told = {
        **facts,
        "sentence": _sentence(made_from, calculation, frame),
        "citation": made_from.get("citation"),
        "dimensions": kept,
        "party_totals_left_out": [
            *(made_from.get("party_totals_left_out") or ()),
            *(facts.get("party_totals_left_out") or ()),
        ],
        "coverage": {**coverage, "held_back": base_coverage.get("held_back")},
        "warnings": [
            *(made_from.get("warnings") or ()),
            *(facts.get("warnings") or ()),
        ],
    }
    return version_result(
        facts,
        frame,
        told=told,
        notes=[
            *_moved_notes(version.moved),
            *notes,
            *_unstated_notes(made_from, calculation.by, facts=facts),
        ],
        breakdown_note=breakdown_note,
        entity_labels=base.labels,
        derived={
            **_derived(version, frame),
            "steps": [dict(step) for step in calculation.posted.steps],
            "sentence": told["sentence"],
            "citation": told["citation"],
            "dimensions": kept,
            "added_up": _left_out(made_from, calculation.by),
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
    """What the data covers on each side the call left out. An opened provider or recipient
    lists each one, without the totals a source publishes for groups of them unless the
    definition keeps those."""
    kept = base.definition.get("party_totals") == "kept"
    notes: list[str] = []
    for word in map(word_of, base.opened):
        note = (
            f"Note: scope.entities left out the {word}s the dataset named, so this data covers "
            f"every {word}. To read those {word}s alone, name them under {word} too."
        )
        if (group := _GROUP_TOTALS.get(word)) is not None and not kept:
            note += f" Totals for groups of {word}s, such as {group}, are left out."
        notes.append(note)
    return notes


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
        case ["set", "unit", *_]:
            at = "/scope/facets/unit"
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
        return f"{_apart('stat_vars')}."
    return (
        "Search again for the data and use the spec_id that search returns."
        if pointer == "/spec_id"
        else "Call get_data with the spec_id alone to read the dataset as it stands."
    )


def _apart(argument: str) -> str:
    """The edit of `argument` that reads each series in place of a total."""
    if argument == "stat_vars":
        return 'Use stat_vars "separate" to read each series'
    return "Leave breakdown out to read each series"


# Why an `aggregate` cannot add up a dataset, by the cause dfo-apis states: the argument at
# fault, `None` for the one that asked for the total, the reason, and an edit that works. An
# edit left `None` is to read each series.
_NO_TOTAL: Mapping[str, tuple[str | None, str, str | None]] = {
    "role_ambiguous": (
        None,
        "the platform cannot keep the places of this dataset apart while it adds up the series",
        "Name the places in scope.entities",
    ),
    "coverage_insufficient": (
        "/scope",
        "too few of the providers, recipients or places have data in every year for one total",
        "Name fewer of them in scope.entities, or a shorter scope.window",
    ),
    "unit_heterogeneous": (
        "/scope/facets/unit",
        "the figures are in more than one unit, which cannot be added up",
        "Name one unit under unit in scope.facets, or places that share one in scope.entities",
    ),
    "facet_heterogeneous": (
        "/scope/facets",
        "the figures come from more than one source or measurement method, which cannot be "
        "added up",
        "Name one under provenance or measurementMethod in scope.facets",
    ),
    "stat_var_unresolved": (
        None,
        "this dataset holds several variables that the platform cannot put into one total",
        None,
    ),
    "mixed_time_grain": (
        None,
        "the figures cover periods of different lengths, such as years and months, which cannot "
        "be added up",
        None,
    ),
    "composed_unit_sum_unsupported": (
        None,
        "the figures are ratios, and ratios cannot be added up",
        None,
    ),
}


def _refusal(problem: V2Problem, *, argument: str, exc: UpstreamError | None = None) -> ToolRefusal:
    """`get_data`'s refusal of a `/v2` problem, with its reason in the tool's own arguments.

    A calculation dfo-apis cannot add up refuses by its cause (`_NO_TOTAL`), or
    `rollup_not_summable` for any other, without dfo-apis' detail, which names steps and inputs
    a `get_data` caller does not have. A code with a refusal of its own keeps it. Any other problem the caller can mend refuses
    `request_invalid` at the argument at fault, with an edit that works."""
    pointer = _argument_pointer(problem.pointer, argument=argument)
    detail = " ".join(
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", problem.detail or "")
        if not _FOR_API_CALLERS.search(sentence)
    )
    if problem.code == DERIVE_STEP_INVALID and pointer != "/breakdown/level":
        if (fault := _NO_TOTAL.get(problem.cause or "")) is None:
            return ToolRefusal.rollup_not_summable(
                axes=[],
                detail=None,
                counted_twice=problem.cause == SERIES_COUNTED_TWICE,
                trace_id=problem.trace_id,
            )
        at, reason, edit = fault
        return ToolRefusal.request_invalid(
            tool=_TOOL,
            pointer=at or f"/{argument}",
            detail=f"{reason}. {edit or _apart(argument)}",
            trace_id=problem.trace_id,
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
