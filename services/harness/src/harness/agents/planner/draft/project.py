"""Projects a proposal back to a draft program."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import TypeAdapter

from harness.agents.planner.draft.lower import lower
from harness.agents.planner.draft.lower_ops import requirement_inputs
from harness.agents.planner.draft.lower_reads import is_place_level, latest_years_kept, party
from harness.agents.planner.draft.model import (
    DEFAULT_TOP_N,
    LATEST,
    NO_PARTY,
    PICKED_FIXES,
    PLACE_COLUMN,
    PLACE_WORD,
    SECTOR,
    STEP_DEFAULTS,
    VALUE_OPS,
    YEARS,
    Declined,
    Draft,
    DraftError,
    InexpressibleError,
    Op,
    Party,
    Picked,
    Readings,
    Step,
    Unit,
    Without,
    before_latest,
)
from harness.agents.planner.draft.program import OPTIONAL_ORDER
from harness.agents.planner.submit.chain import Proposal
from harness.pipeline.evidence.entities import own_parties
from harness.plan.checks.references import AnswerMode
from harness.plan.model.requirements import (
    DatasetRequirement,
    EvidenceRequirement,
    answer_mode_of,
    inputs_of,
)
from harness.plan.terms.parties import flow_side
from harness.plan.terms.records import key_phrases
from harness.plan.terms.workflow import SelectedSource


def project(proposal: Proposal, readings: Readings) -> Draft:
    """The smallest draft whose lowering states `proposal`'s requirements.

    Raises `InexpressibleError` for a proposal the draft vocabulary cannot state, and for one the
    draft lowers to another plan, so a draft shown as a plan is always that plan. A total of the
    years folds into the step it totals, unless the step without it lowers to another plan.
    """
    if totals := _year_totals(proposal):
        try:
            return _projected(proposal, readings, totals)
        except InexpressibleError:
            pass
    return _projected(proposal, readings, frozenset())


def _projected(proposal: Proposal, readings: Readings, totals: frozenset[str]) -> Draft:
    requirements = _yearly_shares(
        _sides_unnarrowed([dict(r) for r in proposal.evidence_requirements], readings)
    )
    by_id = {r["id"]: r for r in requirements}
    asks: dict[str, list[int]] = {}
    for answer in proposal.answered:
        for output in answer["outputs"]:
            asks.setdefault(output, []).append(answer["ask"])
    picked = _picked_steps(proposal)
    steps = [
        step.model_copy(update={"picked": picked[step.id]}) if step.id in picked else step
        for step in _full_steps(
            requirements,
            by_id,
            asks,
            _defaulted_limits(proposal) | {i for i, p in picked.items() if p.n is not None},
            totals,
        )
    ]
    if unreferred := [d for d in proposal.declined if d.get("ask_ref") is None]:
        raise InexpressibleError(
            f"a decline names its ask only in words: {unreferred[0].get('ask')!r}"
        )
    declined = tuple(Declined(ask=d["ask_ref"], why=d["code"]) for d in proposal.declined)
    draft = Draft(
        steps=tuple(steps),
        declined=declined,
        removed_asks=tuple(int(ask) for ask in proposal.removed_asks),
    )
    # A sum the user agreed to add stays theirs: the plan's record of the pick.
    readings = dataclasses.replace(readings, picks={**_user_picks(proposal), **readings.picks})
    try:
        lowered = lower(draft, readings)
    except DraftError as exc:
        raise InexpressibleError(f"the full draft does not lower: {exc}") from exc
    _unstated_fields(requirements, lowered)
    _scope_fields(requirements, lowered)
    _same_plan(
        readings,
        dataclasses.replace(
            proposal,
            evidence_requirements=tuple(
                _sides_unnarrowed(
                    [dict(r) for r in proposal.evidence_requirements], readings, to_filters=False
                )
            ),
        ),
        lowered,
    )
    return _minimal(draft, readings, _comparable(lowered))


def _user_picks(proposal: Proposal) -> dict[str, str]:
    chosen = {
        d["slot"]: str(d["chosen"]) for d in proposal.decisions if d.get("resolved_by") == "user"
    }
    return {
        f"{r['id']}_combine": chosen[slot]
        for r in proposal.evidence_requirements
        if r.get("kind") == "sum_of"
        for slot in r.get("decision_ids") or ()
        if slot in chosen
    }


def _same_plan(readings: Readings, proposal: Proposal, lowered: Proposal) -> None:
    """Refuse a proposal the full draft lowers to another plan, once both are in `_canonical` form.

    A pinned read's `unit` and `source` stated on one side alone are its reading's, so they are
    compared only where both state them. A decision the planner settled by default that lowering
    does not write is left out, since the requirements state its value.
    """
    stated, found = _canonical(proposal, readings), _canonical(lowered, readings)
    stated = dataclasses.replace(
        stated,
        decisions=[
            d for d in stated.decisions if d[2] != "planner_default" or d in found.decisions
        ],
    )
    for theirs, mine in zip(stated.requirements, found.requirements, strict=False):
        if theirs.get("source_spec_id") and theirs["source_spec_id"] == mine.get("source_spec_id"):
            for name in _READING_STATED:
                if name not in theirs or name not in mine:
                    theirs.pop(name, None)
                    mine.pop(name, None)
    if stated == found:
        return
    for named, theirs, mine in zip(
        stated.ids, stated.requirements, found.requirements, strict=False
    ):
        if theirs != mine:
            raise InexpressibleError(
                f"the draft lowers to another plan: {named} states {theirs}, the draft {mine}"
            )
    if len(stated.requirements) != len(found.requirements):
        raise InexpressibleError(
            f"the draft lowers to another plan: {len(stated.requirements)} requirements "
            f"stated, {len(found.requirements)} lowered"
        )
    if stated.answered != found.answered:
        raise InexpressibleError(
            f"the draft lowers to another plan: answered {stated.answered}, the draft "
            f"{found.answered}"
        )
    if stated.decisions != found.decisions:
        raise InexpressibleError(
            f"the draft lowers to another plan: decisions {stated.decisions}, the draft "
            f"{found.decisions}"
        )
    if stated.declined != found.declined:
        raise InexpressibleError(
            f"the draft lowers to another plan: declined {stated.declined}, the draft "
            f"{found.declined}"
        )
    raise InexpressibleError(
        f"the draft lowers to another plan: the answering results {stated.results}, the "
        f"draft's {found.results}"
    )


_REQUIREMENTS = TypeAdapter(list[EvidenceRequirement])
# The pinned read fields a reading supplies where a proposal leaves them out.
_READING_STATED = ("unit", "source")
_ID_FIELDS = frozenset({"id", "input_id", "left_id", "right_id", "part"})
# The compiler reads these by the side of the flow the word names, so "debtor" and "recipient"
# compile alike.
_AXIS_FIELDS = ("axis", "denominator_axis")


@dataclass(frozen=True)
class _Canonical:
    ids: list[str] = field(compare=False)
    requirements: list[dict[str, Any]]
    answered: list[tuple[int, list[str]]]
    results: list[str]
    decisions: list[tuple[list[str], str, str | None]]
    declined: list[tuple[str, int | None]]


def _canonical(proposal: Proposal, readings: Readings) -> _Canonical:
    """`proposal`'s plan with what does not change it left out or put in one form."""
    requirements = _REQUIREMENTS.validate_python([dict(r) for r in proposal.evidence_requirements])
    dumped = [r.model_dump(mode="json", exclude_defaults=True) for r in requirements]
    names = {r["id"]: f"r{index}" for index, r in enumerate(dumped)}

    def renamed(value: Any, key: str | None = None) -> Any:
        if isinstance(value, dict):
            return {k: renamed(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [renamed(v, key) for v in value]
        return names.get(value, value) if key in _ID_FIELDS else value

    out = []
    for model, requirement in zip(requirements, dumped, strict=True):
        requirement.pop("decision_ids", None)
        if requirement.get("source_spec_id") or requirement.get("whole_of"):
            # A pin decides the series, and a whole is its part's, so neither is searched for by its
            # measure.
            requirement.pop("measure", None)
        reading = readings.readings.get(str(requirement.get("source_spec_id")))
        if isinstance(model, DatasetRequirement) and reading and reading.source:
            requirement.pop("entities", None)
            requirement.pop("across", None)
            requirement["parties"] = _resolved_parties(model, reading.source, reading.words)
        if "entities" in requirement:
            requirement["entities"] = sorted(
                requirement["entities"], key=lambda e: (str(e.get("role")), str(e.get("name")))
            )
        if "without" in requirement:
            requirement["without"] = sorted(
                requirement["without"],
                key=lambda one: (one["role"], one["name"], one.get("dcid") or ""),
            )
        for name in ("across", "group_by"):
            if name in requirement:
                requirement[name] = sorted(requirement[name])
        for name in _AXIS_FIELDS:
            if name in requirement:
                words = key_phrases(requirement[name])
                requirement[name] = [flow_side(word) or word for word in words]
        out.append(renamed(requirement))
    answered = sorted(
        (int(a["ask"]), sorted(names.get(o, o) for o in a["outputs"])) for a in proposal.answered
    )
    # The answer mode changes the plan only through the results that answer. Under `computed`, or
    # with no ask answered, every requirement nothing reads answers too.
    mode = (
        AnswerMode(proposal.answer_mode) if proposal.answer_mode else answer_mode_of(requirements)
    )
    results = {output for _, outputs in answered for output in outputs}
    if mode is AnswerMode.COMPUTED or not answered:
        read = {names.get(i, i) for requirement in requirements for i in inputs_of(requirement)}
        results |= {names[r.id] for r in requirements if names[r.id] not in read}
    # A decision is told by the requirements citing it, since a slot's name is the author's. One no
    # requirement cites is told by its slot.
    citing: dict[str, list[str]] = {}
    for model in requirements:
        for slot in model.decision_ids:
            citing.setdefault(slot, []).append(names[model.id])
    decisions = sorted(
        (
            sorted(citing.get(d["slot"], [f"slot:{d['slot']}"])),
            str(d["chosen"]),
            d.get("resolved_by"),
        )
        for d in proposal.decisions
    )
    declined = sorted((str(d["code"]), d.get("ask_ref")) for d in proposal.declined)
    return _Canonical(list(names), out, answered, sorted(results), decisions, declined)


def _resolved_parties(
    requirement: DatasetRequirement,
    source: SelectedSource,
    words: Mapping[str, str],
) -> list[list[Any]]:
    """What a pinned read has on each side, by the graph refs its source resolves its parties to, so
    "G7" and "Group of Seven" are the same party.

    A side the source covers in full is open only where the read's `across` names it. A name the
    source resolves nothing for is kept as the name. A set the source reads as its published total
    is that total, whatever words state the set.
    """
    open_columns = {axis.column for axis in source.open_entity_axes or ()}
    named: dict[str, set[str]] = {}
    for entity in requirement.entities:
        members = own_parties(entity, source)
        for member in members:
            named.setdefault(member.role, set()).add(member.ref)
        if not members:
            named.setdefault(f"name:{entity.role}", set()).add(entity.name.casefold())
    across = set(requirement.across)
    sides = {**words, PLACE_COLUMN: PLACE_WORD}
    bound: dict[str, set[str]] = {}
    for one in source.entities:
        bound.setdefault(one.role, set()).add(one.ref)
    columns = set(bound) | open_columns | set(named)
    held: list[list[Any]] = []
    for column in sorted(columns):
        refs = named.get(column, set())
        if column in open_columns:
            how = "open" if sides.get(column, column) in across else "named"
        else:
            how = "bound"
            refs = refs or bound.get(column, set())
        held.append([column, how, sorted(refs)])
    return held


def _scope_fields(requirements: Sequence[Mapping[str, Any]], lowered: Proposal) -> None:
    """Refuse a proposal whose provider option lowering does not derive. A draft has no field for
    it.
    """
    derived = {r["id"]: r for r in lowered.evidence_requirements}
    declared = {
        requirement["id"]: list(requirement.get("scope_options") or ())
        for requirement in requirements
        if requirement["kind"] == "dataset"
    }
    options = {option for chosen in declared.values() for option in chosen}
    for requirement_id, chosen in declared.items():
        if chosen == list(derived.get(requirement_id, {}).get("scope_options") or ()):
            continue
        if len(options) > 1:
            raise InexpressibleError(
                f"one provider option per figure: the reads declare {len(options)}, and the draft "
                "states one for all"
            )
        raise InexpressibleError(
            f"provider scope: {requirement_id} declares {chosen or 'none'}, and the user's "
            "words state another"
        )


_SIDES = ("numerator", "denominator", "minuend", "subtrahend", "left", "right")


def _sides_unnarrowed(
    requirements: list[dict[str, Any]], readings: Readings, *, to_filters: bool = True
) -> list[dict[str, Any]]:
    """`requirements` with no side narrowed to one entity. A narrowing its input already satisfies
    is dropped; any other becomes a filter before the step, or stays where `to_filters` is false.
    """
    by_id = {r["id"]: _as_read(r, readings) for r in requirements}
    out: list[dict[str, Any]] = []
    for original in requirements:
        requirement = dict(original)
        for name in _SIDES:
            side = requirement.get(name)
            if not isinstance(side, Mapping) or side.get("entity") is None:
                continue
            entity, input_id = side["entity"], side["input_id"]
            reads = [by_id[read] for read in _dataset_roots(by_id, input_id)]
            role = next(
                (
                    member.get("role")
                    for read in reads
                    for member in read.get("entities") or ()
                    if member["name"] == entity
                ),
                None,
            )
            if reads and all(_holds_only(read, entity, role) for read in reads):
                requirement[name] = {"input_id": input_id}
                continue
            if not to_filters:
                continue
            kept = f"{requirement['id']}_{name}"
            predicate: dict[str, Any] = {"kind": "entity_in", "names": [entity]}
            if role is not None:
                predicate["role"] = role
            out.append(
                {"kind": "filter", "id": kept, "input_id": input_id, "predicates": [predicate]}
            )
            requirement[name] = {"input_id": kept}
        out.append(requirement)
    return out


def _as_read(requirement: dict[str, Any], readings: Readings) -> dict[str, Any]:
    reading = readings.readings.get(str(requirement.get("source_spec_id")))
    if requirement["kind"] != "dataset" or reading is None:
        return requirement
    return {
        **requirement,
        "entities": [party(member) for member in reading.parties],
        "across": list(reading.across),
    }


def _dataset_roots(by_id: Mapping[str, Mapping[str, Any]], step_id: str) -> list[str]:
    requirement = by_id.get(step_id)
    if requirement is None:
        return []
    if requirement["kind"] == "dataset":
        return [step_id]
    found: list[str] = []
    for ref in requirement_inputs(requirement):
        found += [root for root in _dataset_roots(by_id, ref) if root not in found]
    return found


def _holds_only(read: Mapping[str, Any], entity: str, role: str | None) -> bool:
    on_role = [p["name"] for p in read.get("entities") or () if p.get("role") == role]
    return on_role == [entity] and (role is None or role not in (read.get("across") or ()))


# The read fields the draft has no word for, each with what the vocabulary lacks.
_UNSTATED_FIELDS = {
    "stat_vars": "no word to sum a reading's series",
    "breakdown": "no word for a breakdown below a reading's top level",
}


def _unstated_fields(requirements: Sequence[Mapping[str, Any]], lowered: Proposal) -> None:
    """Refuse a proposal whose reads state a `stat_vars` or `breakdown` lowering does not derive."""
    derived = {r["id"]: r for r in lowered.evidence_requirements}
    for requirement in requirements:
        if requirement["kind"] != "dataset":
            continue
        mine = derived.get(requirement["id"], {})
        for name, lacking in _UNSTATED_FIELDS.items():
            if requirement.get(name) != mine.get(name):
                raise InexpressibleError(
                    f"{lacking}: {requirement['id']} reads {name} {requirement.get(name)!r}"
                )


def _comparable(proposal: Proposal) -> tuple[Any, ...]:
    def bare(requirement: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in requirement.items() if k != "decision_ids"}

    return (
        [bare(r) for r in proposal.evidence_requirements],
        list(proposal.answered),
        proposal.answer_mode,
        sorted((d["slot"], d["chosen"], d.get("resolved_by")) for d in proposal.decisions),
        sorted((d["code"], d.get("ask_ref")) for d in proposal.declined),
    )


def _minimal(draft: Draft, readings: Readings, target: tuple[Any, ...]) -> Draft:
    steps = list(draft.steps)
    for index in range(len(steps)):
        for name in OPTIONAL_ORDER:
            current = steps[index]
            if getattr(current, name) == STEP_DEFAULTS[name]:
                continue
            trial = steps.copy()
            trial[index] = current.model_copy(update={name: STEP_DEFAULTS[name]})
            try:
                lowered = _comparable(
                    lower(draft.model_copy(update={"steps": tuple(trial)}), readings)
                )
            except DraftError:
                continue
            if lowered == target:
                steps = trial
    return draft.model_copy(update={"steps": tuple(steps)})


def _defaulted_limits(proposal: Proposal) -> frozenset[str]:
    slots = {
        d["slot"]
        for d in proposal.decisions
        if d.get("resolved_by") == "planner_default"
        and _fixed(d) == ("limit",)
        and str(d.get("chosen")) == str(DEFAULT_TOP_N)
    }
    return frozenset(
        r["id"] for r in proposal.evidence_requirements if slots & set(r.get("decision_ids") or ())
    )


def _year_totals(proposal: Proposal) -> frozenset[str]:
    """The totals over the years lowering writes: each cites a default reduction, and no step reads
    it.
    """
    slots = {
        d["slot"]
        for d in proposal.decisions
        if d.get("resolved_by") == "planner_default" and _fixed(d) == (PICKED_FIXES["years"],)
    }
    read = {ref for r in proposal.evidence_requirements for ref in requirement_inputs(r)}
    return frozenset(
        r["id"]
        for r in proposal.evidence_requirements
        if r.get("kind") == "aggregate"
        and r["id"] not in read
        and slots & set(r.get("decision_ids") or ())
    )


def _fixed(decision: Mapping[str, Any]) -> tuple[str, ...]:
    fixes = decision.get("fixes")
    if isinstance(fixes, Mapping):
        return tuple(sorted(name for name, value in fixes.items() if value is not None))
    return tuple(str(name) for name in fixes or ())


def _picked_steps(proposal: Proposal) -> dict[str, Picked]:
    chosen = {
        str(d["slot"]): (str(d["chosen"]), _fixed(d))
        for d in proposal.decisions
        if d.get("resolved_by") == "user"
    }
    picked: dict[str, Picked] = {}
    for requirement in proposal.evidence_requirements:
        for slot in requirement.get("decision_ids") or ():
            option, fixed = chosen.get(slot, ("", ()))
            if (
                requirement.get("kind") == "rank"
                and fixed == (PICKED_FIXES["n"],)
                and option.isdigit()
            ):
                picked[requirement["id"]] = Picked(n=int(option))
            elif (
                requirement.get("kind") == "share_of"
                and fixed == (PICKED_FIXES["scope"],)
                and option in ("pooled", "per_axis")
            ):
                picked[requirement["id"]] = Picked(scope=option)
    return picked


def _full_steps(
    requirements: list[dict[str, Any]],
    by_id: Mapping[str, dict[str, Any]],
    asks: Mapping[str, list[int]],
    defaulted: frozenset[str] = frozenset(),
    totals: frozenset[str] = frozenset(),
) -> list[Step]:
    """One step per requirement, with the server's expansions folded back."""
    skipped = _folded(requirements, by_id) | totals
    steps: list[Step] = []
    rewire = {
        r["id"]: r["input_id"]
        for r in requirements
        if r["id"] in skipped and r["kind"] in ("filter", "aggregate")
    }

    def unfolded(ref: str) -> str:
        return unfolded(rewire[ref]) if ref in rewire else ref

    rewire = {folded: unfolded(source) for folded, source in rewire.items()}
    last = {rewire[i]: years for i, years in _year_filters(requirements).items()}
    owned = {key: list(value) for key, value in asks.items()}
    for folded, read in rewire.items():
        owned[read] = sorted({*owned.get(read, ()), *asks.get(folded, ())})
    for requirement in requirements:
        if requirement["id"] in skipped:
            continue
        step = _step(requirement, by_id, rewire, defaulted)
        years = {"from_": None, "to": None, "last": last[step.id]} if step.id in last else {}
        steps.append(step.model_copy(update={"ask": tuple(owned.get(step.id, ())), **years}))
    return steps


def _place_filters(requirements: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    by_id = {r["id"]: r for r in requirements}
    found: dict[str, str] = {}
    for requirement in requirements:
        predicates = requirement.get("predicates") or ()
        if (
            requirement["kind"] == "filter"
            and len(predicates) == 1
            and is_place_level(predicates[0])
        ):
            source = _unfiltered(requirement["input_id"], by_id)
            if source.get("kind") == "dataset" and "country" in (source.get("across") or ()):
                found[requirement["id"]] = requirement["input_id"]
    return found


def _year_filters(requirements: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    by_id = {r["id"]: r for r in requirements}
    return {
        r["id"]: last
        for r in requirements
        if (last := latest_years_kept(r)) is not None
        and by_id.get(r["input_id"], {}).get("kind") == "dataset"
    }


def _unfiltered(step_id: str, by_id: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    requirement = by_id.get(step_id, {})
    if requirement and latest_years_kept(requirement) is not None:
        return by_id.get(requirement["input_id"], {})
    return requirement


def _totalled(ref: str, by_id: Mapping[str, dict[str, Any]], whole: str) -> str:
    """What `ref` totals where `whole` is a total of the whole Search derives, else `ref`."""
    top, bottom = by_id.get(ref, {}), by_id.get(whole, {})
    if bottom.get("kind") != "aggregate" or top.get("kind") != "aggregate":
        return ref
    return top["input_id"] if top["reduction"] == bottom["reduction"] else ref


_WINDOW = {"gte": "window_start", "lte": "window_end"}


def _yearly_shares(requirements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`requirements` with each share of multi-year totals that a ranking alone reads stated as
    lowering takes it: the share of the sides it totals, ranked over their years.
    """
    by_id = {r["id"]: dict(r) for r in requirements}
    folded: set[str] = set()
    for top in by_id.values():
        share = by_id.get(top.get("input_id") or "", {}) if top["kind"] == "rank" else {}
        if share.get("kind") != "share_of" or top.get("reduction") is not None:
            continue
        each, total = (by_id[share[side]["input_id"]] for side in ("numerator", "denominator"))
        if each["kind"] != "rank" or total["kind"] != "aggregate" or total["group_by"]:
            continue
        for side, source in (("numerator", each), ("denominator", total)):
            folded.add(source["id"])
            kept = by_id[source["input_id"]]
            predicates = kept.get("predicates") or ()
            if predicates and kept["id"] == f"{kept['input_id']}_years":
                folded.add(kept["id"])
                bounds = {_WINDOW[p["op"]]: p for p in predicates}
                top |= {name: p["year"] for name, p in bounds.items()}
                if rolling := {n: p["rolling"] for n, p in bounds.items() if p.get("rolling")}:
                    top["rolling"] = rolling
                kept = by_id[kept["input_id"]]
            share[side] = {"input_id": kept["id"]}
    return [r for id_, r in by_id.items() if id_ not in folded]


def _folded(requirements: list[dict[str, Any]], by_id: Mapping[str, dict[str, Any]]) -> set[str]:
    """The requirements lowering writes itself, told by their shape alone."""
    folded = {*_place_filters(requirements), *_year_filters(requirements)}
    readers: dict[str, list[dict[str, Any]]] = {}
    for requirement in requirements:
        for ref in requirement_inputs(requirement):
            readers.setdefault(ref, []).append(requirement)

    def through(ref: str) -> str:
        while ref in folded:
            ref = by_id[ref]["input_id"]
        return ref

    for requirement in requirements:
        if requirement["kind"] == "dataset" and requirement.get("whole_of"):
            read, users = requirement["id"], readers.get(requirement["id"], [])
            if len(users) == 1 and latest_years_kept(users[0]) is not None:
                # The whole of a read of its latest years, kept to the same years.
                read, users = users[0]["id"], readers.get(users[0]["id"], [])
            added = {requirement["id"]}
            if len(users) == 1 and users[0]["kind"] == "aggregate":
                # The whole of a total of its part, totalled the same way.
                added.add(read := users[0]["id"])
                users = readers.get(read, [])
            share = users[0] if len(users) == 1 else {}
            if (
                share.get("kind") == "share_of"
                and share["denominator"]["input_id"] == read
                and through(_totalled(share["numerator"]["input_id"], by_id, read))
                == requirement["whole_of"]["part"]
            ):
                folded |= added
            else:
                raise InexpressibleError(
                    f"{requirement['id']}: a whole read by anything but the share of its part"
                )
    return folded


def _bounds(requirement: Mapping[str, Any]) -> tuple[str | None, str | None]:
    rolling = requirement.get("rolling") or {}

    def bound(name: str) -> str | None:
        relative = rolling.get(name)
        if relative is not None:
            return before_latest(-int(relative.get("offset") or 0))
        year = requirement.get(name)
        return None if year is None else str(year)

    return bound("window_start"), bound("window_end")


def _side(requirement: Mapping[str, Any], name: str) -> str:
    side = requirement[name]
    if side.get("entity") is not None:
        raise InexpressibleError(
            f"{requirement['id']}: {name} narrows to one entity ({side['entity']})"
        )
    return side["input_id"]


def _step(  # noqa: PLR0911 -- one return per requirement kind
    requirement: Mapping[str, Any],
    by_id: Mapping[str, dict[str, Any]],
    rewire: Mapping[str, str],
    defaulted: frozenset[str] = frozenset(),
) -> Step:
    def ref(step_id: str) -> str:
        return rewire.get(step_id, step_id)

    kind, step_id = requirement["kind"], requirement["id"]
    match kind:
        case "dataset":
            return _read_step(requirement)
        case "aggregate":
            group_by = list(requirement.get("group_by") or ())
            if "entity" in group_by and "breakdown" in group_by:
                raise InexpressibleError(f"{step_id}: groups by entity and by sector at once")
            by = None
            if "breakdown" in group_by:
                by = SECTOR
            elif requirement.get("by") is not None:
                by = requirement["by"]
            elif "entity" in group_by:
                by = _group_side(by_id, step_id) or _role_word(by_id, ref(requirement["input_id"]))
            elif "period" not in group_by and _adds_named(by_id, step_id):
                by = NO_PARTY
            return Step(
                id=step_id,
                op=Op.AGGREGATE,
                of=ref(requirement["input_id"]),
                by=by,
                over=None if "period" in group_by else YEARS,
                how=requirement["reduction"],
                # A name the user picked several nodes for is stated once in a draft.
                without=tuple(
                    Without(name=name, role=role)
                    for name, role in dict.fromkeys(
                        (one["name"], one["role"]) for one in requirement.get("without") or ()
                    )
                ),
            )
        case "rank":
            if requirement.get("among") not in (None, "population"):
                raise InexpressibleError(f"{step_id}: ranks among {requirement['among']!r}")
            start, end = _bounds(requirement)
            last = None
            if end == "latest" and (counted := LATEST.match(start or "")) and counted.group(1):
                start, end, last = None, None, int(counted.group(1)) + 1
            return Step(
                id=step_id,
                op=Op.TOP_N,
                of=ref(requirement["input_id"]),
                by=requirement.get("axis"),
                n=None if step_id in defaulted else requirement.get("limit") or 0,
                how="lowest" if requirement["direction"] == "lowest_first" else "largest",
                from_=start,
                to=end,
                last=last,
                per_period=bool(requirement.get("per_period")),
            )
        case "growth":
            start, end = _bounds(requirement)
            return Step(
                id=step_id,
                op=Op.CHANGE_OVER,
                of=ref(requirement["input_id"]),
                from_=start,
                to=end,
                change=requirement.get("change") or "relative",
            )
        case "comparison":
            return Step(
                id=step_id,
                op=Op.COMPARE,
                of=ref(_side(requirement, "minuend")),
                with_=ref(_side(requirement, "subtrahend")),
                how="difference",
            )
        case "sum_of":
            return Step(
                id=step_id,
                op=Op.COMPARE,
                of=ref(_side(requirement, "left")),
                with_=ref(_side(requirement, "right")),
                how="sum",
            )
        case "join":
            return Step(
                id=step_id,
                op=Op.JOIN,
                of=ref(requirement["left_id"]),
                with_=ref(requirement["right_id"]),
            )
        case "filter":
            return _filter_step(requirement, by_id, ref)
        case "share_of":
            return _share_step(requirement, by_id, ref)
        case "quotient_of":
            return Step(
                id=step_id,
                op=Op.SHARE_OF,
                of=ref(_side(requirement, "numerator")),
                per=ref(_side(requirement, "denominator")),
                how="ratio",
                over=_step_over(requirement),
            )
    raise InexpressibleError(f"{step_id}: no op for kind {kind!r}")


def _adds_named(by_id: Mapping[str, Mapping[str, Any]], step_id: str) -> bool:
    """Whether a share reads `step_id` over several parties in one role, kept apart by lowering."""
    shared = any(
        each["kind"] in ("share_of", "quotient_of") and step_id in requirement_inputs(each)
        for each in by_id.values()
    )
    return shared and any(
        len({party["name"] for party in parties if party.get("role") == role}) > 1
        for read in _dataset_roots(by_id, step_id)
        if (parties := by_id[read].get("entities") or ())
        for role in {party.get("role") for party in parties}
    )


def _read_step(requirement: Mapping[str, Any]) -> Step:
    step_id = requirement["id"]
    for unstated in ("source_ref", "source_exclude", "whole_of"):
        if requirement.get(unstated):
            raise InexpressibleError(f"{step_id}: states {unstated}")
    if requirement.get("coverage", {}).get("on_missing", "report_gaps") != "report_gaps":
        raise InexpressibleError(f"{step_id}: coverage fails on a gap")
    if requirement.get("period_latest"):
        return Step(id=step_id, op=Op.READ, spec=requirement["source_spec_id"])
    period = requirement["period"]
    open_end = bool(requirement.get("period_end_open"))
    from_ = str(period["start"])
    to = "latest" if open_end else str(period["end"])
    if requirement.get("source_spec_id"):
        return Step(id=step_id, op=Op.READ, spec=requirement["source_spec_id"], from_=from_, to=to)
    unit = requirement.get("unit")
    if unit is None and (searched := requirement.get("search_unit")):
        unit = {**searched, "model_chosen": True}
    across = tuple(requirement.get("across") or ())
    if _sector_breakdown(requirement):
        # Read member by member, sector is the read's breakdown.
        across += (SECTOR,)
    return Step(
        id=step_id,
        op=Op.READ,
        measure=requirement["measure"],
        who=tuple(Party.model_validate(entity) for entity in requirement.get("entities") or ()),
        across=across,
        unit=None if unit is None else Unit.model_validate(unit),
        code=requirement.get("source_code"),
        source=requirement.get("source"),
        from_=from_,
        to=to,
    )


def _sector_breakdown(requirement: Mapping[str, Any]) -> bool:
    return (
        requirement.get("breakdown")
        == {
            "dimension": SECTOR,
            "level": 0,
        }
        and requirement.get("stat_vars") == "separate"
    )


def _filter_step(
    requirement: Mapping[str, Any], by_id: Mapping[str, dict[str, Any]], ref: Any
) -> Step:
    keep: list[str] = []
    role: str | None = None
    source = _unfiltered(requirement["input_id"], by_id)
    predicates = list(requirement["predicates"])
    if source.get("kind") == "dataset" and "country" in (source.get("across") or ()):
        if not predicates or not is_place_level(predicates[0]):
            raise InexpressibleError(
                f"{requirement['id']}: a filter over every country without the place level"
            )
        predicates = predicates[1:]
    symbols = {op: symbol for symbol, op in VALUE_OPS.items()}
    for predicate in predicates:
        match predicate["kind"]:
            case "place_level":
                keep.append(predicate["level"])
            case "value_threshold":
                keep.append(f"{symbols[predicate['op']]}{predicate['value']:g}")
            case "period_threshold":
                keep.append(f"year{symbols[predicate['op']]}{predicate['year']}")
            case "entity_in":
                keep += list(predicate["names"])
                role = predicate.get("role")
            case "member_in":
                keep += dict.fromkeys(one["name"] for one in predicate["members"])
                role = predicate["members"][0]["role"]
            case other:
                raise InexpressibleError(f"{requirement['id']}: a {other} filter")
    return Step(
        id=requirement["id"],
        op=Op.FILTER,
        of=source["id"] if source else requirement["input_id"],
        keep=tuple(keep),
        by=role,
    )


def _share_step(
    requirement: Mapping[str, Any], by_id: Mapping[str, dict[str, Any]], ref: Any
) -> Step:
    step_id = requirement["id"]
    numerator = _side(requirement, "numerator")
    denominator = _side(requirement, "denominator")
    divided = by_id.get(denominator, {})
    under = divided["input_id"] if divided.get("kind") == "aggregate" else denominator
    whole = _unfiltered(under, by_id).get("whole_of")
    if whole is not None:
        if whole["part"] != ref(_totalled(numerator, by_id, denominator)):
            raise InexpressibleError(f"{step_id}: divides by the whole of another part")
        return Step(id=step_id, op=Op.SHARE_OF_TOTAL, of=ref(numerator), over=whole["axis"])
    if numerator == denominator:
        sides = key_phrases(requirement.get("axis"))
        if requirement.get("denominator_scope") is None or len(sides) != 1:
            raise InexpressibleError(f"{step_id}: a share of itself over no side")
        return Step(id=step_id, op=Op.SHARE_OF_TOTAL, of=ref(numerator), over=sides[0])
    # Lowering keys a share by the sides its inputs are on member by member, and `_same_plan` judges
    # whether that is the key the plan states.
    return Step(
        id=step_id,
        op=Op.SHARE_OF,
        of=ref(numerator),
        per=ref(denominator),
        how="share",
        over=_step_over(requirement),
    )


def _step_over(requirement: Mapping[str, Any]) -> str | None:
    over = requirement.get("over")
    if over is None:
        return None
    if len(over) > 1:
        raise InexpressibleError(f"{requirement['id']}: totals across {len(over)} parties")
    return over[0] if over else NO_PARTY


def _group_side(by_id: Mapping[str, dict[str, Any]], step_id: str) -> str | None:
    """The side whose group read by member the total `step_id` splits. Lowering splits a group only
    by a total stated by its side.
    """

    def under(ref: str) -> list[str]:
        requirement = by_id.get(ref, {})
        if requirement.get("kind") in ("filter", "aggregate"):
            return [ref, *under(requirement["input_id"])]
        return [ref]

    for share in by_id.values():
        if share["kind"] != "share_of":
            continue
        sides = key_phrases(share.get("axis"))
        for side in ("numerator", "denominator"):
            path = under(str(share[side].get("input_id")))
            for entity in by_id.get(path[-1], {}).get("entities") or ():
                role = entity.get("role") or "country"
                if step_id in path and entity.get("members") and role in sides:
                    return role
    return None


def _role_word(by_id: Mapping[str, dict[str, Any]], step_id: str) -> str:
    """A side word for an aggregate keeping its named entities: a side with several parties or a
    group's members, whose total keeps the lone party of any other side on its rows, else the
    role of its first named entity, else `country`.
    """
    requirement = by_id.get(step_id, {})
    if requirement.get("kind") == "dataset":
        entities = requirement.get("entities") or ()
        roles = [entity.get("role") for entity in entities if entity.get("role")]
        for entity in entities:
            role = entity.get("role")
            if role and (entity.get("members") or roles.count(role) > 1):
                return role
        return roles[0] if roles else "country"
    for ref in requirement_inputs(requirement):
        return _role_word(by_id, ref)
    return "country"
