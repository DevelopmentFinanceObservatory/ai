"""Turn record chips: the scope and count chips a card offers and the basis line beside them."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple, cast

from common.reading.lists import joined
from data_mcp.search.scope import REASON_COPY
from pydantic import ValidationError

from harness.cards.plan_card import display as plan_display
from harness.cards.records.search import newest_per_spec_id
from harness.cards.records.text import (
    BASIS_LEAD,
    CLAUSE_JOIN,
    TURN_CARD_READS,
    TURN_CARD_STEP,
    HeldChoice,
    SearchReading,
    aligned_bases,
    left_out_of_all,
    part_name,
    used_readings,
)
from harness.plan.search.alternatives import AxisAlternatives, PartAlternatives
from harness.plan.search.scope_choices import ServedScope
from harness.plan.terms.records import LeftOut


def basis_line(
    readings: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, Mapping[str, Any]],
    plans: Sequence[Mapping[str, Any]],
    drawn: Collection[str] | None = None,
    cards: Sequence[Mapping[str, Any]] = (),
) -> str | None:
    """One line on how the turn's figures were counted, from its stored readings.

    `None` when the turn used no part with scope choices or an elected
    count. The line speaks for the parts the turn's cards draw (`drawn`), and for every
    part used where that is `None`.
    A part is used as `used_readings` reads it; its newest reading
    speaks for it. A part a plan read states the scope of the dataset the plan read, since
    its cards draw that one, whatever a fetch of the part returned (`_read_axes`). A compile
    alignment moved inputs onto speaks through its plan source's
    `PlanSource.aligned_basis`, the newest plan's, unless a reading of its
    own does. The stated pin's reading does not speak for it, since its
    choices on the moved axes name the basis the compile left. A part whose
    count search elected (`SearchReading.counted_as`) and that holds no
    scope choice on `measure_basis` states that count first. Each
    scope choice of a used part gives one clause (`_alternative_clauses`).
    Parts whose clauses are the same share them. Otherwise the clauses every
    part holds come first, in the first part's order, and each part's other
    clauses follow its name (`part_name`). Parts left with the same other
    clauses share one name list; a part left with none goes unnamed. A part's sector clause
    names the sectors every figure of it leaves out (`_sectors_left_out`).

        Counted as: health incl. population and reproductive health
        (CRS 120 + 130) · Africa incl. regional buckets · gross disbursements.

        Counted as: gross disbursements, current USD · bilateral plus
        imputed multilateral, 2023; health: health incl. population and
        reproductive health (CRS 120 + 130).

        Counted as: "health aid": ... · ...; "education aid": ... · ....

    Args:
        readings: The turn's search readings, as `SearchReading` JSON.
        specs: The spec blocks the turn's searches returned, by spec_id.
        plans: The turn's plan records, as `PlanRecord` JSON.
        drawn: The datasets the turn's cards draw (`harness.cards.records.text.drawn_datasets`).
        cards: The turn's cards, as `turn.components` entries.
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
        clauses = _alternative_clauses(
            _read_axes(reading, plans),
            served,
            sectors_left_out=_sectors_left_out(
                reading.spec_id, plans, cards=cards, fetched=_fetched(reading)
            ),
        )
        if reading.counted_as and not any(
            choice.axis == "measure_basis" for choice in reading.held_choices
        ):
            clauses = (reading.counted_as, *clauses)
        if clauses:
            parts.setdefault(clauses, []).append(
                part_name(reading, specs.get(reading.spec_id or ""))
            )
    scoped = {reading.spec_id for reading in used if reading.held_choices}
    for spec_id, basis in aligned_bases(plans, read=scoped, drawn=drawn).items():
        axes = basis.scope_options.axes if basis.scope_options is not None else ()
        clauses = _alternative_clauses(
            axes,
            basis.served,
            sectors_left_out=_sectors_left_out(spec_id, plans, cards=cards, fetched=False),
        )
        if clauses:
            parts.setdefault(clauses, []).append(basis.name)
    if not parts:
        return None
    first, *others = parts
    shared = tuple(clause for clause in first if all(clause in other for other in others))
    # Parts grouped again by the clauses they hold beyond the shared ones.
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


# The axis a count chip names: a part's other ways of counting its flow
# (`SearchReading.alternatives`), which Search offers as datasets of their own
# rather than as a scope choice of the part. No scope axis
# (`data_mcp.search.scope.ScopeAxis`) takes this name, so a count choice's id
# (`count_choice_id`) cannot equal a scope choice's. A plan card's count row
# names the same axis (`harness.cards.plan_card.display.count_choice_id`).
COUNT_AXIS = plan_display.COUNT_AXIS
# The order chips take by axis, and how many an answer offers.
_CHIP_AXES: tuple[str, ...] = (COUNT_AXIS, "sector", "region", "flow_scope", "measure_basis")
MAX_SCOPE_CHIPS = 4


class ScopeChip(NamedTuple):
    """One other option of a choice the answer's figures were counted on, and
    the spec_id of the reading that holds the choice. `label` is the
    option's label, such as "health, CRS 120 alone" on the sector axis or
    "net disbursements" for another count, after the part's name
    (`part_name`) and a colon when the answer's chips span several parts.

    A scope choice's chip has the choice's id (`"<base spec_id>:<axis>"`)
    and the option's id. A count chip has `count_choice_id` of the reading's
    spec_id and, as its option, the spec_id of the other count."""

    label: str
    choice_id: str
    option_id: str
    spec_id: str


def count_choice_id(spec_id: str) -> str:
    """The id of the choice between the count a reading of `spec_id` reads
    and the other counts it offers (`SearchReading.alternatives`):
    `"<spec_id>:count"`."""
    return f"{spec_id}:{COUNT_AXIS}"


def is_count_choice(choice_id: str) -> bool:
    """Whether `choice_id` names a count choice (`count_choice_id`)."""
    return choice_id.endswith(f":{COUNT_AXIS}")


def scope_chips(
    readings: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, Mapping[str, Any]],
    drawn: Collection[str] | None = None,
) -> list[ScopeChip]:
    """The chips an answer offers: one per other option of each choice on
    the parts its fetches used, at most `MAX_SCOPE_CHIPS`.

    A part is used when a `fetch` of its spec_id returned data and, where `drawn` is given,
    a card draws it; its newest reading speaks for it. A plan step's retrieval is no fetch, and the plan card
    switches those. A scope choice offers chips only on the newest of
    `readings` holding it (`stored_choice`), the one a chip applies to, so a
    reading a switch compiled again offers none on the choices it shares.
    Each scope choice offers every option other than its active one that
    Search can serve (`available` or `partial`), labelled with the option's
    label. A part offers a count chip for each other count it lists
    (`SearchReading.alternatives`), labelled with that count's label, while
    the count is on the part's own spec_id (`stored_count`). Each label
    follows the part's name (`part_name`) when the chips offered span
    several parts. Chips run by axis (`_CHIP_AXES`, the count first), then
    part, then option. A choice whose options add places to a role (a region's
    members, `_PLACES_AXIS`) offers none when the fetch named its own places
    (`roles` in the edit of any of `FetchReading.args`). The chip refetches with
    those places, so the choice would change nothing.

    Args:
        readings: The turn's search readings, as `SearchReading` JSON.
        specs: The spec blocks the turn's searches returned, by spec_id,
            which name a part `part_name` does not name by its words.
        drawn: The datasets the turn's cards draw (`harness.cards.records.text.drawn_datasets`).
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
    # Each chip offered: its axis's rank, the reading, the choice and the option's id and label.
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


# The rule axis whose options add places to a role (a region's members), in a `/v2`
# part's alternatives, which state no binding.
_PLACES_AXIS = "region"


# What a chip that does not apply to its answer says: the studio's refusal of
# it (`harness.studio.answers._scope_chip_refusal`) and the turn that finds it stale (`harness.graph.nodes.switch`).
CHIP_STALE_NOTE = "This answer has changed since that suggestion was offered, so nothing changed."


def stored_choice(
    readings: Sequence[Mapping[str, Any]], choice_id: str
) -> tuple[SearchReading, HeldChoice] | None:
    """The newest of `readings` holding the choice `choice_id`
    (`SearchReading.held_choices`), with that choice.

    A choice keeps its id through a switch (`"<base spec_id>:<axis>"`), so
    the newest reading holds the option it is on now. A reading this release
    cannot read is passed over.

    Args:
        readings: Stored readings, oldest first, as `SearchReading` JSON.
    """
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
    """A count choice as the stored readings hold it (`stored_count`).

    `reading` is the newest reading of the spec_id the choice names, whose
    `alternatives` are the other counts it offers. `current` is the spec_id
    of the count the part reads now: `reading`'s own, or that of a newer
    reading of one of its other counts (`SearchReading.other_count_of`),
    which a fetch of that count, a chip's among them, leaves. A reading
    whose fetch was refused (`FetchReading.refusal_code`) read no data, so
    the part does not read its count."""

    reading: SearchReading
    current: str


def stored_count(readings: Sequence[Mapping[str, Any]], choice_id: str) -> CountChoice | None:
    """The count choice `choice_id` (`count_choice_id`) as `readings` hold it.

    `None` when `choice_id` names no count choice or no reading of its
    spec_id offers another count. A reading this release cannot read is
    passed over.

    Args:
        readings: Stored readings, oldest first, as `SearchReading` JSON.
    """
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
    """Whether the turn after one that applied a chip kept it.

    `applied` is the earlier turn's `applied_choice` record
    (`harness.turn.slots.keys.ORCHESTRATOR_APPLIED_KEY`). The turn reversed it
    when its newest reading holding the chip's choice is back on the option
    the chip moved from, by a chip or a plan card's switch; it kept it
    otherwise, a turn that read no part with that choice included. A count
    chip's choice is back on its option when the turn's newest reading of
    the count it moved from (`stored_count`) is that count's own.

    Args:
        readings: The later turn's search readings, as `SearchReading` JSON.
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
    """The scope axes of `reading`'s part as the dataset the turn's cards read states
    them: the one the newest of `plans` retrieved the part from, whose own block labels
    them (`PlanSource.series_options`), or the reading's own where the plan read the part
    as search found it; else, for a part no plan retrieved, as its fetch was served
    (`_served_axes`)."""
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


def _fetched(reading: SearchReading) -> bool:
    """Whether the turn fetched `reading`'s part itself, whose figures leave nothing out."""
    fetch = reading.fetch
    return fetch is not None and fetch.refusal_code is None and not fetch.plan_step


def _sectors_left_out(
    spec_id: str | None,
    plans: Sequence[Mapping[str, Any]],
    *,
    cards: Sequence[Mapping[str, Any]],
    fetched: bool,
) -> tuple[str, ...]:
    """The names of the sectors each figure of the part `spec_id` leaves out.

    The figures are those `cards` draw: on a plan step's frame, what the step leaves out
    (`PlanRecord.sectors_left_out`), and on any other frame, or one that
    names no dataset, nothing. With no card they are
    the part's fetch (`fetched`) and the outputs of `plans`."""
    steps = {
        (plan.get("revision"), step): left_out
        for plan in plans
        for step, left_out in (plan.get("sectors_left_out") or {}).items()
    }
    reads = {spec_id} | {
        source["spec_id"]
        for plan in plans
        for source in plan.get("sources") or ()
        if spec_id in (source.get("windowed_from"), source.get("series_of"))
    }
    if cards:
        drawn = [
            steps.get(tuple(card.get(TURN_CARD_STEP) or ()))
            or dict.fromkeys(card.get(TURN_CARD_READS) or (spec_id,), ())
            for card in cards
        ]
    else:
        drawn = [
            steps.get((plan.get("revision"), output)) or {}
            for plan in plans
            for output in plan.get("outputs") or ()
        ]
        drawn += [{spec_id: ()}] if fetched else []
    figures = [
        [LeftOut.model_validate(one) for one in left_out]
        for figure in drawn
        for read, left_out in figure.items()
        if read in reads
    ]
    return tuple(dict.fromkeys(one.name for one in left_out_of_all(figures)))


def _axes_in(reading: SearchReading, served: PartAlternatives | None) -> list[AxisAlternatives]:
    """The axes of `reading`'s scope choices as `served` states each, else its own."""
    return [
        (served.axis(choice.axis) if served is not None else None) or choice.alternatives
        for choice in reading.held_choices
    ]


def _served_axes(reading: SearchReading) -> list[AxisAlternatives]:
    """The scope axes of `reading`'s part as the figures it fetched were served: each
    axis as the series a price default served the fetch through states it
    (`FetchReading.series_options`), whose labels name the unit served, else as the
    reading holds it."""
    return _axes_in(reading, reading.fetch.series_options if reading.fetch is not None else None)


def _alternative_clauses(
    axes: Sequence[AxisAlternatives],
    served: ServedScope | None,
    *,
    sectors_left_out: Sequence[str] = (),
) -> tuple[str, ...]:
    """The basis line's clauses for a used `/v2` part's scope `axes`: one per axis that
    names its active option (`_alternative_clause`). A composite frame's `served`
    components state what its figures count (`ServedScope.composite_clause`) in place
    of the axis that clause speaks for, or after the axes when the part lists none on
    it. The sector clause names `sectors_left_out`, in a clause of their own when the part
    has none."""
    composite = served.composite_clause() if served is not None else None
    clauses = [
        composite[1]
        if composite is not None and axis.axis == composite[0]
        else _alternative_clause(axis)
        for axis in axes
    ]
    if composite is not None and all(axis.axis != composite[0] for axis in axes):
        clauses.append(composite[1])
    if sectors_left_out:
        without = f"without {joined(sectors_left_out, oxford=False)}"
        at = next((i for i, axis in enumerate(axes) if axis.axis == "sector" and clauses[i]), None)
        if at is None:
            clauses.append(without)
        else:
            clauses[at] = f"{clauses[at]}, {without}"
    return tuple(dict.fromkeys(clause for clause in clauses if clause is not None))


def _alternative_clause(alternatives: AxisAlternatives) -> str | None:
    """One axis of a `/v2` part in the basis line: its active option's label, and for
    a partial one why (`REASON_COPY`) and the years it covers; `None` when the part
    lists no option active on it."""
    active = alternatives.active
    if active is None:
        return None
    why = REASON_COPY.get(active.reason) if active.reason is not None else None
    if active.status != "partial" or why is None:
        return active.label
    years = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in active.years or ())
    return f"{active.label} ({why}: {years})" if years else f"{active.label} ({why})"


def named_spec_ids(reading: SearchReading) -> list[str]:
    """The reading's own spec_id, when it has one, and each candidate's."""
    own = [reading.spec_id] if reading.spec_id else []
    return own + [candidate.spec_id for candidate in reading.candidates]
