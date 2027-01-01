"""Turn record chips: the scope and count chips a card offers and the basis line beside them."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple, cast

from data_mcp.search.scope import REASON_COPY
from pydantic import ValidationError

from harness.cards.plan_card import display as plan_display
from harness.cards.records.search import newest_per_spec_id
from harness.cards.records.text import (
    BASIS_LEAD,
    CLAUSE_JOIN,
    HeldChoice,
    SearchReading,
    aligned_bases,
    part_name,
    used_readings,
)
from harness.plan.search.alternatives import AxisAlternatives, PartAlternatives
from harness.plan.search.scope_choices import ServedScope


def basis_line(
    readings: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, Mapping[str, Any]],
    plans: Sequence[Mapping[str, Any]],
    drawn: Collection[str] | None = None,
) -> str | None:
    """One line on how the turn's figures were counted, or `None`.

    The newest reading of a part speaks for it, but a part a plan read states the scope of the
    dataset the plan read, since its cards draw that one. Inputs moved onto a compile state the
    compile's basis, since their stated pin names the one they left. Clauses every part shares come
    first.
    """
    used = newest_per_spec_id(
        [
            reading
            for reading in used_readings(readings, plans=plans)
            if (reading.held_choices or reading.counted_as)
            and (drawn is None or reading.spec_id in drawn)
        ]
    )
    parts: dict[tuple[str, ...], list[str]] = {}
    for reading in used:
        served = reading.fetch.served if reading.fetch is not None else None
        clauses = _alternative_clauses(_read_axes(reading, plans), served)
        if reading.counted_as and not any(
            choice.axis == "measure_basis" for choice in reading.held_choices
        ):
            clauses = (reading.counted_as, *clauses)
        if clauses:
            parts.setdefault(clauses, []).append(
                part_name(reading, specs.get(reading.spec_id or ""))
            )
    scoped = {reading.spec_id for reading in used if reading.held_choices}
    for basis in aligned_bases(plans, read=scoped, drawn=drawn):
        axes = basis.scope_options.axes if basis.scope_options is not None else ()
        clauses = _alternative_clauses(axes, basis.served)
        if clauses:
            parts.setdefault(clauses, []).append(basis.name)
    if not parts:
        return None
    first, *others = parts
    shared = tuple(clause for clause in first if all(clause in other for other in others))
    remainders: dict[tuple[str, ...], list[str]] = {}
    for clauses, names in parts.items():
        remainder = tuple(clause for clause in clauses if clause not in shared)
        if remainder:
            remainders.setdefault(remainder, []).extend(names)
    pieces = [CLAUSE_JOIN.join(shared)] if shared else []
    pieces += [
        f"{' and '.join(names)}: {CLAUSE_JOIN.join(remainder)}"
        for remainder, names in remainders.items()
    ]
    return f"{BASIS_LEAD}{'; '.join(pieces)}."


# The axis of a part's other counts, which Search offers as datasets and not as a scope choice. No
# scope axis takes this name, so the two ids cannot be equal.
COUNT_AXIS = plan_display.COUNT_AXIS
# The order chips take by axis, and how many an answer offers.
_CHIP_AXES: tuple[str, ...] = (COUNT_AXIS, "sector", "region", "flow_scope", "measure_basis")
MAX_SCOPE_CHIPS = 4


class ScopeChip(NamedTuple):
    """A count chip's option is the spec_id of the other count, and a scope chip's the option's id."""

    label: str
    choice_id: str
    option_id: str
    spec_id: str


def count_choice_id(spec_id: str) -> str:
    return f"{spec_id}:{COUNT_AXIS}"


def is_count_choice(choice_id: str) -> bool:
    return choice_id.endswith(f":{COUNT_AXIS}")


def scope_chips(
    readings: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, Mapping[str, Any]],
    drawn: Collection[str] | None = None,
) -> list[ScopeChip]:
    """Only the newest reading with a scope choice offers it, the one a chip applies to. A choice
    that adds places to a role offers none when the fetch named its places, since the chip
    refetches with them and nothing would change.
    """
    used = newest_per_spec_id(
        [
            reading
            for reading in (SearchReading.model_validate(r) for r in readings)
            if reading.spec_id is not None
            and reading.fetch is not None
            and reading.fetch.refusal_code is None
            and not reading.fetch.plan_step
            and (drawn is None or reading.spec_id in drawn)
        ]
    )
    # Each chip's axis rank, reading, choice id, option id and label.
    offered: list[tuple[int, SearchReading, str, str, str]] = []
    for reading in used:
        assert reading.spec_id is not None
        assert reading.fetch is not None
        counted = stored_count(readings, count_choice_id(reading.spec_id))
        if counted is not None and counted.current == reading.spec_id:
            offered.extend(
                (0, reading, count_choice_id(reading.spec_id), other.spec_id, other.label)
                for other in reading.alternatives
            )
        placed = any(
            "roles" in ((args.get("edit") or {}).get("set") or {}) for args in reading.fetch.args
        )
        for choice in reading.held_choices:
            if placed and choice.axis == _PLACES_AXIS:
                continue
            newest = stored_choice(readings, choice.id)
            if newest is None or newest[0].spec_id != reading.spec_id:
                continue
            rank = _CHIP_AXES.index(choice.axis) if choice.axis in _CHIP_AXES else len(_CHIP_AXES)
            offered.extend(
                (rank, reading, choice.id, option.id, option.label)
                for option in choice.alternatives.options
                if option.id != choice.active and option.status != "unavailable"
            )
    offered.sort(key=lambda item: item[0])
    offered = offered[:MAX_SCOPE_CHIPS]
    several = len({id(reading) for _, reading, _, _, _ in offered}) > 1
    return [
        ScopeChip(
            label=(
                f"{part_name(reading, specs.get(reading.spec_id or ''))}: {label}"
                if several
                else label
            ),
            choice_id=choice_id,
            option_id=option_id,
            spec_id=cast(str, reading.spec_id),  # `used` holds readings with a spec_id
        )
        for _, reading, choice_id, option_id, label in offered
    ]


# Its options add places to a role, which `/v2` alternatives do not state.
_PLACES_AXIS = "region"


# What a chip that does not apply to its answer says.
CHIP_STALE_NOTE = "This answer has changed since that suggestion was offered, so nothing changed."


def stored_choice(
    readings: Sequence[Mapping[str, Any]], choice_id: str
) -> tuple[SearchReading, HeldChoice] | None:
    """A choice keeps its id through a switch, so the newest reading has its option now."""
    for raw in reversed(readings):
        try:
            reading = SearchReading.model_validate(raw)
        except ValidationError:
            continue
        if reading.spec_id is None:
            continue
        choice = next((c for c in reading.held_choices if c.id == choice_id), None)
        if choice is not None:
            return reading, choice
    return None


class CountChoice(NamedTuple):
    """`reading` offers the other counts, and `current` is the count the part reads now. A refused
    fetch read no data, so its reading does not set `current`.
    """

    reading: SearchReading
    current: str


def stored_count(readings: Sequence[Mapping[str, Any]], choice_id: str) -> CountChoice | None:
    """The count choice `choice_id` as `readings`, oldest first, have it."""
    if not is_count_choice(choice_id):
        return None
    spec_id = choice_id.removesuffix(f":{COUNT_AXIS}")
    current: str | None = None
    for raw in reversed(readings):
        try:
            reading = SearchReading.model_validate(raw)
        except ValidationError:
            continue
        refused = reading.fetch is not None and reading.fetch.refusal_code is not None
        if (
            current is None
            and not refused
            and reading.other_count_of == spec_id
            and reading.spec_id is not None
        ):
            current = reading.spec_id
        if reading.spec_id == spec_id:
            if not reading.alternatives:
                return None
            return CountChoice(reading=reading, current=current or spec_id)
    return None


def chip_kept(applied: Mapping[str, Any], readings: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the turn after one that applied a chip kept it. Only a newest reading back on the
    option the chip moved from reverses it, so a turn that read no such part kept it.
    """
    choice_id = str(applied.get("choice_id"))
    if is_count_choice(choice_id):
        counted = stored_count(readings, choice_id)
        return counted is None or counted.current != applied.get("from_option_id")
    found = stored_choice(readings, choice_id)
    return found is None or found[1].active != applied.get("from_option_id")


def _read_axes(
    reading: SearchReading, plans: Sequence[Mapping[str, Any]]
) -> list[AxisAlternatives]:
    """The newest plan's axes, else the fetch's."""
    for plan in reversed(plans):
        failed = {step.get("spec_id") for step in plan.get("steps") or () if step.get("failed")}
        for source in plan.get("sources") or ():
            if source["spec_id"] in failed or reading.spec_id not in (
                source["spec_id"],
                source.get("windowed_from"),
                source.get("series_of"),
            ):
                continue
            if not source.get("series_of"):
                return [choice.alternatives for choice in reading.held_choices]
            if source.get("series_options"):
                return _axes_in(reading, PartAlternatives.model_validate(source["series_options"]))
    return _served_axes(reading)


def _axes_in(reading: SearchReading, served: PartAlternatives | None) -> list[AxisAlternatives]:
    return [
        (served.axis(choice.axis) if served is not None else None) or choice.alternatives
        for choice in reading.held_choices
    ]


def _served_axes(reading: SearchReading) -> list[AxisAlternatives]:
    """A price default's series labels the axes with the unit it served."""
    return _axes_in(reading, reading.fetch.series_options if reading.fetch is not None else None)


def _alternative_clauses(
    axes: Sequence[AxisAlternatives], served: ServedScope | None
) -> tuple[str, ...]:
    """What a composite frame's components count replaces the axis it speaks for."""
    composite = served.composite_clause() if served is not None else None
    clauses = [
        composite[1]
        if composite is not None and axis.axis == composite[0]
        else _alternative_clause(axis)
        for axis in axes
    ]
    if composite is not None and all(axis.axis != composite[0] for axis in axes):
        clauses.append(composite[1])
    return tuple(dict.fromkeys(clause for clause in clauses if clause is not None))


def _alternative_clause(alternatives: AxisAlternatives) -> str | None:
    """One axis's active option, with why and for which years where it is partial."""
    active = alternatives.active
    if active is None:
        return None
    why = REASON_COPY.get(active.reason) if active.reason is not None else None
    if active.status != "partial" or why is None:
        return active.label
    years = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in active.years or ())
    return f"{active.label} ({why}: {years})" if years else f"{active.label} ({why})"


def named_spec_ids(reading: SearchReading) -> list[str]:
    own = [reading.spec_id] if reading.spec_id else []
    return own + [candidate.spec_id for candidate in reading.candidates]
