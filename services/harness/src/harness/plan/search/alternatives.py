"""Read how a `/v2` part was counted on each rule axis, and the options it offers instead."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Any, Literal, NamedTuple, cast, get_args

from data_mcp.search.scope import REASON_COPY, ChoiceOrigin, ScopeAxis, ScopeEntry
from pydantic import Field

from harness.plan.search.answer import ANSWER_ENTRY_KEY
from harness.plan.search.groups import mapping, sequence, text
from harness.plan.search.scope_choices import (
    PROVIDER_AXIS,
    ProviderScope,
    StatedDrop,
    WholeAxis,
    dropped_changed_nothing,
    mark_planner_axes,
)
from harness.plan.terms.records import OptionStatus, StrictModel

# Each option has the same id on every part.
RULE_AXES = ("sector", "region", "measure_basis", "flow_scope", "donor", "recipient")

# `asked` covers a switch as well as the question's words. `held` is the option a described dataset
# has.
SettledBy = Literal["asked", "carried", "assumed", "held"]

YearSpan = tuple[int, int]


class ScopeAlternative(StrictModel):
    """One option of a rule axis as a `/v2` part lists it.

    `status` reads `available`, `reason` and `years` as one word: `unavailable` for
    an option that cannot serve, `partial` for one serving some `years`, else
    `available`. `edit` is the route 5 body that stores the part's dataset counted on
    this option, on an available option that is not active.
    """

    axis: str
    id: str
    label: str
    active: bool = False
    settled_by: SettledBy | None = None
    concept: str | None = None
    available: bool = True
    reason: str | None = None
    params: dict[str, str] = Field(default_factory=dict)
    years: tuple[YearSpan, ...] | None = None
    edit: dict[str, Any] | None = None

    @property
    def status(self) -> OptionStatus:
        if not self.available:
            return "unavailable"
        return "partial" if self.years else "available"

    @property
    def provider_scope(self) -> ProviderScope | None:
        axis, _, value = self.id.partition(":")
        if axis != PROVIDER_AXIS:
            return None
        return next((scope for scope in get_args(ProviderScope) if scope == value), None)


class AxisAlternatives(StrictModel):
    """Every option a part lists on one rule axis, in the part's order."""

    axis: str
    options: tuple[ScopeAlternative, ...]

    @property
    def active(self) -> ScopeAlternative | None:
        return next((option for option in self.options if option.active), None)

    def option(self, option_id: str) -> ScopeAlternative | None:
        return next((option for option in self.options if option.id == option_id), None)

    def label(self, option_id: str) -> str:
        option = self.option(option_id)
        return option.label if option is not None else option_id


class PartAlternatives(StrictModel):
    """How a `/v2` part was counted on each rule axis it offers, in the part's order."""

    axes: tuple[AxisAlternatives, ...] = ()

    def axis(self, axis: str) -> AxisAlternatives | None:
        return next((held for held in self.axes if held.axis == axis), None)

    def option(self, option_id: str) -> ScopeAlternative | None:
        held = self.axis(option_id.partition(":")[0])
        return held.option(option_id) if held is not None else None


def part_alternatives(part: Mapping[str, Any]) -> PartAlternatives:
    """The rule-axis options `part` lists, by axis, each at its first listing.

    A part folding several readings lists an axis once per reading.
    """
    grouped: dict[str, dict[str, ScopeAlternative]] = {}
    for alternative in sequence(part.get("alternatives")):
        axis = text(alternative.get("axis"))
        option_id = text(alternative.get("id"))
        label = text(alternative.get("label"))
        if alternative.get("relation") != "scope" or axis not in RULE_AXES:
            continue
        if option_id is None or label is None:
            continue
        options = grouped.setdefault(axis, {})
        if option_id not in options:
            options[option_id] = _alternative(axis, option_id, label, alternative)
    return PartAlternatives(
        axes=tuple(
            AxisAlternatives(axis=axis, options=tuple(options.values()))
            for axis, options in grouped.items()
        )
    )


class UnitAlternative(StrictModel):
    """One option of a part's unit axis as a `/v2` part lists it: its `label`, whether
    the part is served in it (`active`), on an option that is not active the route 5
    `edit` that stores the part's dataset in that unit, and the `unit` the option
    stands for as its `params.unit` states it (`currency`, `prices`, `base_year` at
    constant prices, and the currency's `noun`), `None` where it states none."""

    label: str
    active: bool = False
    edit: dict[str, Any] | None = None
    unit: dict[str, Any] | None = None


def unit_alternatives(part: Mapping[str, Any]) -> tuple[UnitAlternative, ...]:
    return tuple(
        UnitAlternative(
            label=label,
            active=alternative.get("active") is True,
            edit=dict(edit) if (edit := mapping(alternative.get("edit"))) else None,
            unit=dict(unit)
            if (unit := mapping(mapping(alternative.get("params")).get("unit")))
            else None,
        )
        for alternative in sequence(part.get("alternatives"))
        if alternative.get("relation") == "scope"
        and alternative.get("axis") == "unit"
        and (label := text(alternative.get("label"))) is not None
    )


class HeldScope(NamedTuple):
    """How a held pin was counted on each rule axis.

    `settled` is the harness's record of the edit that stored the part, which `settled_by` does not
    state.
    """

    alternatives: PartAlternatives
    settled: Mapping[str, str]

    def settled_by(self, axis: str) -> str | None:
        held = self.alternatives.axis(axis)
        active = held.active if held is not None else None
        return self.settled.get(axis) or (active.settled_by if active is not None else None)

    def choice_id(self, axis: str, *, pin: str) -> str:
        return f"{pin}:{axis}"


def held_scope(
    spec_id: str, block: Mapping[str, Any] | None, *, answer: Mapping[str, Any] | None = None
) -> HeldScope | None:
    """How the pin `spec_id` was counted, `None` where neither `answer` nor `block` has a `/v2`
    part.
    """
    part = answer or answered_part(block)
    return part_held(part, block) if part is not None else None


def part_held(part: Mapping[str, Any], block: Mapping[str, Any] | None) -> HeldScope:
    return HeldScope(alternatives=part_alternatives(part), settled=settled_axes(block))


def carried_entries(
    readings: Iterable[tuple[str, HeldScope, Collection[str]]],
) -> list[ScopeEntry]:
    """The entries a later search carries from `readings`, oldest first: pin, scope and planner's
    axes.

    Only an axis the user's words, a switch or a carried choice settled is carried on. The newest
    per axis and concept wins.
    """
    newest: dict[tuple[str, str | None], ScopeEntry] = {}
    for pin, held, planner in readings:
        for axis in held.alternatives.axes:
            active = axis.active
            if active is None or axis.axis in planner:
                continue
            if held.settled_by(axis.axis) not in ("asked", "carried", SWITCHED):
                continue
            key = (axis.axis, active.concept)
            newest.pop(key, None)
            newest[key] = ScopeEntry(
                axis=cast("ScopeAxis", axis.axis),
                option_id=active.id,
                provenance="carried",
                concept=active.concept,
                origin=ChoiceOrigin(choice_id=held.choice_id(axis.axis, pin=pin)),
            )
    return list(newest.values())


def settled_alternatives(block: Mapping[str, Any] | None) -> PartAlternatives | None:
    """The alternatives of the `/v2` part `block` keeps, as a stored search reading keeps them.

    No option keeps its `edit`, which is a request for the turn that read it.
    """
    part = answered_part(block)
    if part is None:
        return None
    settled = settled_axes(block)

    def stored(option: ScopeAlternative) -> ScopeAlternative:
        how = settled.get(option.axis) if option.active else None
        settled_by = "asked" if how == SWITCHED else how
        return option.model_copy(
            update={
                "edit": None,
                **({"settled_by": settled_by} if settled_by in get_args(SettledBy) else {}),
            }
        )

    return PartAlternatives(
        axes=tuple(
            axis.model_copy(update={"options": tuple(stored(option) for option in axis.options)})
            for axis in part_alternatives(part).axes
        )
    )


def _alternative(axis: str, option_id: str, label: str, raw: Mapping[str, Any]) -> ScopeAlternative:
    settled_by = raw.get("settled_by")
    years = tuple(_year_spans(raw.get("years")))
    edit = mapping(raw.get("edit"))
    return ScopeAlternative(
        axis=axis,
        id=option_id,
        label=label,
        active=raw.get("active") is True,
        settled_by=settled_by if settled_by in get_args(SettledBy) else None,
        concept=text(raw.get("concept")),
        available=raw.get("available") is not False,
        reason=text(raw.get("reason")),
        params={
            key: value
            for key, value in mapping(raw.get("params")).items()
            if isinstance(value, str)
        },
        years=years or None,
        edit=dict(edit) if edit else None,
    )


def _year_spans(value: object) -> list[tuple[int, int]]:
    if not isinstance(value, list):
        return []
    return [
        (span[0], span[1])
        for span in value
        if isinstance(span, list)
        and len(span) == 2
        and all(isinstance(year, int) and not isinstance(year, bool) for year in span)
    ]


class LabelledOption(StrictModel):
    """A scope option id with its label, as route 5 states one."""

    id: str
    label: str


class DatasetWhole(StrictModel):
    """The whole of a part route 5 minted for a `whole` edit (`{base, whole: {axis}}`),
    as its response states it: the `axis` widened, the `kind` of whole (`option` for a
    provider option counting every stream the part counts, `published_total` for a
    side's published total, `sum_of_members` for a side left open and summed over its
    members), the `option` the whole takes on that axis, and `rebind`, the side option
    a provider whole takes beside it, as DAC2a's provider whole moves the recipients to
    all recipients; `None` where no side moved."""

    axis: WholeAxis
    kind: Literal["option", "published_total", "sum_of_members"]
    option: LabelledOption
    rebind: LabelledOption | None = None

    @classmethod
    def of(cls, raw: object) -> DatasetWhole:
        return cls.model_validate(raw, extra="ignore")


SETTLED_AXES_BLOCK_KEY = "_settled_axes"
"""What settled each rule axis of a part the harness stored through an edit, by axis.

A described dataset states `held` on every axis, so the edit's caller has to record it.
"""

SWITCHED = "switched"


def settled_axes(block: Mapping[str, Any] | None) -> dict[str, str]:
    raw = mapping((block or {}).get(SETTLED_AXES_BLOCK_KEY))
    return {axis: how for axis, how in raw.items() if isinstance(how, str)}


def settled_after_edit(before: PartAlternatives, *, moved: Iterable[str]) -> dict[str, str]:
    """What settled each axis after an edit: `SWITCHED` on those `moved`, and what it was on the
    others.
    """
    settled = {
        axis.axis: axis.active.settled_by
        for axis in before.axes
        if axis.active is not None and axis.active.settled_by is not None
    }
    return {**settled, **dict.fromkeys(moved, SWITCHED)}


def mark_settled_axes(digest: dict[str, Any], settled: Mapping[str, str]) -> None:
    for holder in (digest, *(digest.get("part_digests") or ())):
        if isinstance(holder.get("spec_block"), Mapping):
            holder["spec_block"] = {**holder["spec_block"], SETTLED_AXES_BLOCK_KEY: dict(settled)}


def mark_searched_axes(digest: dict[str, Any], *, spec_id: str) -> None:
    """Mark each axis the words or a carried choice settled as the planner's.

    For a search made in the planner's words.
    """
    held = held_scope(spec_id, digest["spec_block"])
    mark_planner_axes(
        digest,
        (
            axis.axis
            for axis in held.alternatives.axes
            if axis.active is not None and axis.active.settled_by in ("asked", "carried")
        )
        if held is not None
        else (),
    )


def answered_part(block: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    part = (block or {}).get(ANSWER_ENTRY_KEY)
    return part if isinstance(part, Mapping) else None


def measure_named_by_words(part: Mapping[str, Any]) -> bool:
    """Whether the words of the question `part` answers named the measure it serves.

    `assumed` is a measure the answer elected among its alternatives.
    """
    offers_other = any(
        alternative.get("relation") == "measure" and alternative.get("axis") == "what"
        for alternative in sequence(part.get("alternatives"))
    )
    return offers_other and any(
        name.get("kind") == "measure" and name.get("origin") == "asked"
        for name in sequence(part.get("names"))
    )


_STATED_DROP_DEPARTURE = "stated_choice_not_applied"


def stated_drops(part: Mapping[str, Any]) -> tuple[StatedDrop, ...]:
    """The scope options `part`'s words stated that it did not apply, where that changes what it
    counts.
    """
    alternatives = part_alternatives(part)
    drops = []
    for departure in sequence(part.get("departures")):
        if departure.get("code") != _STATED_DROP_DEPARTURE:
            continue
        requested = text(mapping(departure.get("asked")).get("id"))
        if requested is None:
            continue
        axis = requested.partition(":")[0]
        offered = alternatives.axis(axis)
        held = offered.active if offered is not None else None
        served = text(mapping(departure.get("served")).get("id")) or (held.id if held else None)
        cause = "axis_absent" if offered is None else _STATED_DROP_DEPARTURE
        if dropped_changed_nothing(cause, requested, served):
            continue
        option = offered.option(requested) if offered is not None else None
        drops.append(
            StatedDrop(
                axis=axis,
                requested=requested,
                served=served,
                cause=_STATED_DROP_DEPARTURE,
                why=option.params.get("why") if option is not None else None,
                available=option is not None and option.available,
            )
        )
    return tuple(drops)


def moved_alternatives(
    before: PartAlternatives, after: PartAlternatives, *, switched: str
) -> list[dict[str, str]]:
    """Each rule axis, other than `switched`, that a switch moved."""
    moved: list[dict[str, str]] = []
    for axis in before.axes:
        now = after.axis(axis.axis)
        held = axis.active
        holds = now.active if now is not None else None
        if axis.axis == switched or now is None or held is None or holds is None:
            continue
        if holds.id == held.id:
            continue
        kept = now.option(held.id)
        code = (kept.reason if kept is not None else None) or "option_not_covered"
        copy = REASON_COPY.get(code)
        moved.append(
            {
                "axis": axis.axis,
                "from_label": held.label,
                "to_label": holds.label,
                "reason": f"{copy[:1].upper()}{copy[1:]}."
                if copy
                else "Search counts it this way with the option you chose.",
            }
        )
    return moved
