"""Turn record chips: the scope and count chips a card offers and the basis line beside them."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple, cast

from data_mcp.search.scope import REASON_COPY, ChoiceOrigin, ScopeEntry, TextOrigin
from pydantic import ValidationError

from harness.cards.plan_card import display as plan_display
from harness.cards.records.search import newest_per_spec_id
from harness.cards.records.text import (
    BASIS_LEAD,
    CLAUSE_JOIN,
    HeldChoice,
    RoleNarrowing,
    SearchReading,
    aligned_bases,
    newest_narrowings,
    part_name,
    used_readings,
)
from harness.plan.search.alternatives import AxisAlternatives
from harness.plan.search.scope_choices import (
    PROVIDER_STREAMS,
    SERVED_OTHERWISE,
    EntitiesBinding,
    Option,
    PartScope,
    ProviderScope,
    ScopeChoice,
    ServedScope,
    ShapeBinding,
    dropped_changed_nothing,
)
from harness.plan.terms.parties import party_role


def basis_line(
    readings: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, Mapping[str, Any]],
    plans: Sequence[Mapping[str, Any]],
) -> str | None:
    """One line on how the turn's figures were counted, from its stored readings.

    `None` when the turn used no part with scope choices or an elected
    count. A part is used as `used_readings` reads it; its newest reading
    speaks for it. A compile
    alignment moved inputs onto speaks through its plan source's
    `PlanSource.aligned_basis`, the newest plan's, unless a reading of its
    own does. The stated pin's reading does not speak for it, since its
    choices on the moved axes name the basis the compile left. A part whose
    count search elected (`SearchReading.counted_as`) and that holds no
    scope choice on `measure_basis` states that count first. Each
    scope choice of a used part gives one clause (`_choice_clause`), and
    each entry search left out of the part another. Parts whose
    clauses are the same share them. Otherwise the clauses every part
    holds come first, in the first part's order, and each part's other
    clauses follow its name (`part_name`). Parts left with the same other
    clauses share one name list; a part left with none goes unnamed. An
    entry the user stated that Search dropped, on the axis of a role a
    filter of the newest plan narrows the part's rows on, reads as the
    filter's words (`PlanSource.narrowed`), since the plan met the request
    another way: "bilateral: read as only donor countries".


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
    """
    used = newest_per_spec_id(
        [
            reading
            for reading in used_readings(readings, plans=plans)
            if reading.held_choices or reading.counted_as
        ]
    )
    narrowed = newest_narrowings(plans)
    own_choices = {
        choice["id"]
        for reading in readings
        for choice in (reading.get("scope") or {}).get("choices") or ()
    }
    parts: dict[tuple[str, ...], list[str]] = {}
    for reading in used:
        served = reading.fetch.served if reading.fetch is not None else None
        if reading.scope is not None:
            clauses = _scope_clauses(
                reading.scope,
                served,
                narrowed=narrowed.get(reading.spec_id or "", ()),
                own_choices=own_choices,
            )
        else:
            clauses = _alternative_clauses(
                [choice.alternatives for choice in reading.held_choices], served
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
    for basis in aligned_bases(plans, read=scoped):
        if basis.scope is not None:
            clauses = _scope_clauses(basis.scope, basis.served, own_choices=own_choices)
        else:
            axes = basis.scope_options.axes if basis.scope_options is not None else ()
            clauses = _alternative_clauses(axes, basis.served)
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
_CHIP_AXES: tuple[str, ...] = (COUNT_AXIS, "sector", "region", "provider", "measure_basis")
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
    readings: Sequence[Mapping[str, Any]], *, specs: Mapping[str, Mapping[str, Any]]
) -> list[ScopeChip]:
    """The chips an answer offers: one per other option of each choice on
    the parts its fetches used, at most `MAX_SCOPE_CHIPS`.

    A part is used when a `fetch` of its spec_id returned data; its newest
    reading speaks for it. A plan step's retrieval is no fetch, and the plan card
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
    part, then option. A choice whose options bind entities (a region's
    members) offers none when the fetch named its own places (`entities` in
    the scope of any of `FetchReading.args`). The chip refetches with those
    places, which replace every role's entities, so the choice would change
    nothing.

    Args:
        readings: The turn's search readings, as `SearchReading` JSON.
        specs: The spec blocks the turn's searches returned, by spec_id,
            which name a part `part_name` does not name by its words.
    """
    used = newest_per_spec_id(
        [
            reading
            for reading in (SearchReading.model_validate(r) for r in readings)
            if reading.spec_id is not None
            and reading.fetch is not None
            and reading.fetch.refusal_code is None
            and not reading.fetch.plan_step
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
        placed = any("entities" in (args.get("scope") or {}) for args in reading.fetch.args)
        for choice in reading.held_choices:
            if placed and _binds_places(reading, choice):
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


def _binds_places(reading: SearchReading, choice: HeldChoice) -> bool:
    """Whether the options of `choice`, one of `reading`'s, add places to a role: a scope
    record's options binding entities, or a `/v2` part's options on `_PLACES_AXIS`."""
    if reading.scope is None:
        return choice.axis == _PLACES_AXIS
    held = next((c for c in reading.scope.choices if c.id == choice.id), None)
    return held is not None and any(isinstance(o.binding, EntitiesBinding) for o in held.options)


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


def _scope_clauses(
    scope: PartScope,
    served: ServedScope | None,
    *,
    narrowed: Sequence[RoleNarrowing] = (),
    own_choices: Collection[str] = (),
) -> tuple[str, ...]:
    """The basis line's clauses for one used part's `scope`: one per scope
    choice that names its active option, then one per entry Search dropped.

    A composite frame's `served` components state what its figures count
    (`ServedScope.composite_clause`) in place of the choice on that clause's
    axis, or after the choices when the part has none on it. An entry the
    user stated reads as what a filter keeps (`narrowed`) on the role its
    axis names (`harness.plan.terms.parties.party_role`), where one does; otherwise as
    why it was dropped (`REASON_COPY`). A carried entry that changed nothing
    (`dropped_changed_nothing`) reads as none when it was carried from a choice
    of one of the turn's own searches (`own_choices`, the choice ids of the turn's
    readings): the harness's search context, not a choice the user made.
    """
    composite = served.composite_clause() if served is not None else None
    clauses = [
        composite[1]
        if composite is not None and choice.axis == composite[0]
        else _choice_clause(choice, served)
        for choice in scope.choices
    ]
    clauses = [clause for clause in clauses if clause is not None]
    if composite is not None and all(choice.axis != composite[0] for choice in scope.choices):
        clauses.append(composite[1])
    active = {choice.axis: choice.active for choice in scope.choices}
    for dropped in scope.dropped_entries:
        if (
            dropped.code == "carried_choice_not_applied"
            and isinstance(dropped.entry.origin, ChoiceOrigin)
            and dropped.entry.origin.choice_id in own_choices
            and dropped_changed_nothing(
                dropped.cause, dropped.entry.option_id, active.get(dropped.entry.axis)
            )
        ):
            continue
        stood_in = (
            _stood_in(dropped.entry, narrowed)
            if dropped.code == "stated_choice_not_applied"
            else None
        )
        if stood_in is not None:
            clauses.append(f"{_asked_words(dropped.entry)}: read as {stood_in}")
            continue
        label = next(
            (
                option.label
                for choice in scope.choices
                if choice.axis == dropped.entry.axis
                for option in choice.options
                if option.option_id == dropped.entry.option_id
            ),
            None,
        )
        why = REASON_COPY[dropped.code]
        clauses.append(f"{why}: {label}" if label else why)
    return tuple(dict.fromkeys(clauses))


def _stood_in(entry: ScopeEntry, narrowed: Sequence[RoleNarrowing]) -> str | None:
    """The words of the narrowing in `narrowed` on the role `entry`'s axis
    names ("provider" names the donor), or `None` when none is on it."""
    role = party_role(entry.axis)
    if role is None:
        return None
    return next((n.words for n in narrowed if party_role(n.role) == role), None)


def _asked_words(entry: ScopeEntry) -> str:
    """The user's words `entry` was read from, else its option's value as
    words: "bilateral" for `provider:bilateral`."""
    if isinstance(entry.origin, TextOrigin):
        asked = entry.origin.text[entry.origin.start : entry.origin.end].strip()
        if asked:
            return asked
    return entry.option_id.partition(":")[2].replace("_", " ")


def _alternative_clauses(
    axes: Sequence[AxisAlternatives], served: ServedScope | None
) -> tuple[str, ...]:
    """The basis line's clauses for a used `/v2` part's scope `axes`: one per axis that
    names its active option (`_alternative_clause`). A composite frame's `served`
    components state what its figures count (`ServedScope.composite_clause`) in place
    of the axis that clause speaks for, or after the axes when the part lists none on
    it."""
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


def _choice_clause(choice: ScopeChoice, served: ServedScope | None) -> str | None:
    """One scope choice in the basis line.

    The active option's label, unless the served record says the figures
    hold another option of the choice: then that option's label, or the
    active label with `SERVED_OTHERWISE` when they match none. A partial
    active option adds why (`REASON_COPY`) and the years it covers. `None`
    when the record lists no option by the active id, or when the active
    option adds entities to a role the fetch narrowed (`ServedRole.narrowed`):
    figures for some of a region's places hold none of its options.
    """
    active = choice.active_option
    if active is None:
        return None
    binding = active.binding
    if (
        served is not None
        and isinstance(binding, EntitiesBinding)
        and served.narrowed(binding.role)
    ):
        return None
    if served is not None and _serves(active, served, choice=choice) is False:
        other = next(
            (
                option
                for option in choice.options
                if option.option_id != choice.active and _serves(option, served, choice=choice)
            ),
            None,
        )
        if other is None:
            return f"{active.label} ({SERVED_OTHERWISE})"
        return other.label
    availability = active.availability
    if availability.status != "partial" or availability.code is None:
        return active.label
    years = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in availability.years or ())
    why = REASON_COPY[availability.code]
    return f"{active.label} ({why}: {years})" if years else f"{active.label} ({why})"


def _serves(option: Option, served: ServedScope, *, choice: ScopeChoice) -> bool | None:
    """Whether the served figures hold `option`, one of `choice`'s; `None` when the record cannot tell.

    An entities option holds when the residual buckets served on its role
    are the ones it adds, and cannot be told on a role the fetch narrowed;
    a measure option when the served measure and
    netting are its own. A provider option counts whose spending is counted,
    by its scope binding or, binding a published total's slot, by its id
    (`Option.provider_scope`):
    one whose scope counts imputed multilateral aid (`PROVIDER_STREAMS`)
    holds exactly when that is a served component, and any other (bilateral
    flows, core contributions to multilaterals, or both, as published totals
    count them) only when it is not. The record does not tell those apart,
    so with no imputed component such an option holds only when `choice`
    offers no other. The record holds no what/how slot, so any other slot
    option cannot be told.
    """
    binding = option.binding
    if isinstance(binding, EntitiesBinding):
        if all(role.role != binding.role for role in served.roles) or served.narrowed(binding.role):
            return None
        return frozenset(binding.add) == served.residuals(binding.role)
    if isinstance(binding, ShapeBinding):
        if served.measured_property is None:
            return None
        return (binding.measured_property, binding.netting_basis) == (
            served.measured_property,
            served.netting_basis,
        )
    if (scope := option.provider_scope) is not None:
        return _serves_provider(scope, served, choice=choice)
    return None


def _serves_provider(
    scope: ProviderScope, served: ServedScope, *, choice: ScopeChoice
) -> bool | None:
    """`_serves` for a provider option of `choice` counting `scope`
    (`Option.provider_scope`), whether it binds the scope or a slot."""
    imputed = any(component.role == "imputed" for component in served.components)
    if _counts_imputed(scope) or imputed:
        return _counts_imputed(scope) == imputed
    untold = {
        offered
        for option in choice.options
        if (offered := option.provider_scope) is not None and not _counts_imputed(offered)
    }
    return None if len(untold) > 1 else True


def _counts_imputed(scope: ProviderScope) -> bool:
    """Whether `scope` counts an imputed share of multilateral spending (`PROVIDER_STREAMS`)."""
    return "imputed_multilateral" in PROVIDER_STREAMS[scope]


def named_spec_ids(reading: SearchReading) -> list[str]:
    """The reading's own spec_id, when it has one, and each candidate's."""
    own = [reading.spec_id] if reading.spec_id else []
    return own + [candidate.spec_id for candidate in reading.candidates]
