"""Reads a `/v2` part's scope alternatives: how the part was counted on each rule axis.

A route 4 part lists every option of each rule axis it offers (sector, region, measure
basis, provider, donor, recipient) as an `AlternativeScope` alternative: the option's
`id`, its `label`, whether it is `active`, and on the active one what settled it
(`settled_by`) and the `concept` an entry made for one settled it for. An option that
cannot serve has `available` false with its `reason` and the reason's `params`; a
partial one states the `years` it covers. Every available option that is not active
carries its ready `edit`, the route 5 body that stores the part's dataset counted on
that option, which a switch posts as it is
(`harness.plan.search.dataset_edit.edited_answer`).

`part_alternatives` reads them, grouped by axis in the part's order, into
`PartAlternatives`; every reader of how a `/v2` part was counted reads it there.
`unit_alternatives` reads the part's unit options, each other unit with its ready
`edit`.
`stated_drops` reads the options the part's words stated that it did not apply, and
`measure_named_by_words` whether its words named its measure.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal, get_args

from data_mcp.search.scope import REASON_COPY
from pydantic import Field

from harness.plan.search.answer import ANSWER_ENTRY_KEY
from harness.plan.search.groups import mapping, sequence, text
from harness.plan.search.scope_choices import (
    ProviderScope,
    ScopeChoice,
    StatedDrop,
    WholeAxis,
    dropped_changed_nothing,
    mark_planner_axes,
    part_scope,
)
from harness.plan.terms.records import OptionStatus, StrictModel

# The axes whose options a part lists whole, each option under an id the same on every part.
RULE_AXES = ("sector", "region", "measure_basis", "provider", "donor", "recipient")

# What settled the active option of a rule axis: the question's words or a switch
# (`asked`), an entry carried from an earlier turn (`carried`), the axis's default rule
# (`assumed`), or the option a described dataset holds (`held`).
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
        """`unavailable`, `partial` or `available`, as the part states the option."""
        if not self.available:
            return "unavailable"
        return "partial" if self.years else "available"

    @property
    def provider_scope(self) -> ProviderScope | None:
        """Whose spending the option counts, the scope its id names on the provider
        axis (`provider:inclusive`); `None` off that axis or for a scope this release
        does not read."""
        axis, _, value = self.id.partition(":")
        if axis != "provider":
            return None
        return next((scope for scope in get_args(ProviderScope) if scope == value), None)


class AxisAlternatives(StrictModel):
    """Every option a part lists on one rule axis, in the part's order."""

    axis: str
    options: tuple[ScopeAlternative, ...]

    @property
    def active(self) -> ScopeAlternative | None:
        """The option the part is counted on; `None` when it lists none active."""
        return next((option for option in self.options if option.active), None)

    def option(self, option_id: str) -> ScopeAlternative | None:
        """The option under `option_id`; `None` when the axis lists none."""
        return next((option for option in self.options if option.id == option_id), None)

    def label(self, option_id: str) -> str:
        """The label of `option_id` on this axis, or the id when the axis lists none."""
        option = self.option(option_id)
        return option.label if option is not None else option_id


class PartAlternatives(StrictModel):
    """How a `/v2` part was counted on each rule axis it offers, in the part's order."""

    axes: tuple[AxisAlternatives, ...] = ()

    def axis(self, axis: str) -> AxisAlternatives | None:
        """The options of `axis`; `None` when the part offers none on it."""
        return next((held for held in self.axes if held.axis == axis), None)

    def option(self, option_id: str) -> ScopeAlternative | None:
        """The option under `option_id` on its own axis; `None` when the part lists none."""
        held = self.axis(option_id.partition(":")[0])
        return held.option(option_id) if held is not None else None


def part_alternatives(part: Mapping[str, Any]) -> PartAlternatives:
    """The rule-axis options `part`, a `/v2` part, lists, grouped by axis.

    Only scope alternatives on a rule axis that state an `id` and a `label` are read.
    A part folding several readings lists an axis once per reading; each option is
    read once, at its first listing.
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
    the part is served in it (`active`), and on an option that is not active the route 5
    `edit` that stores the part's dataset in that unit."""

    label: str
    active: bool = False
    edit: dict[str, Any] | None = None


def unit_alternatives(part: Mapping[str, Any]) -> tuple[UnitAlternative, ...]:
    """The unit options `part`, a `/v2` part, lists, in its order: each scope
    alternative on the `unit` axis that states a `label`."""
    return tuple(
        UnitAlternative(
            label=label,
            active=alternative.get("active") is True,
            edit=dict(edit) if (edit := mapping(alternative.get("edit"))) else None,
        )
        for alternative in sequence(part.get("alternatives"))
        if alternative.get("relation") == "scope"
        and alternative.get("axis") == "unit"
        and (label := text(alternative.get("label"))) is not None
    )


# What settled a v1 scope choice (`ScopeChoice.provenance`), as a `/v2` part states it.
_SETTLED_BY_PROVENANCE: Mapping[str, SettledBy] = {
    "explicit": "asked",
    "carried": "carried",
    "default": "assumed",
}


def choice_alternatives(choice: ScopeChoice) -> AxisAlternatives:
    """`choice`, a scope choice of a resolve block's scope record
    (`harness.plan.search.scope_choices.PartScope`), as the options a `/v2` part lists
    on its axis, so one reader serves both. Its options carry no `edit`: a part read
    from a resolve block is switched by posting entries."""
    return AxisAlternatives(
        axis=choice.axis,
        options=tuple(
            ScopeAlternative(
                axis=choice.axis,
                id=option.option_id,
                label=option.label,
                active=option.option_id == choice.active,
                settled_by=_SETTLED_BY_PROVENANCE.get(choice.provenance)
                if option.option_id == choice.active
                else None,
                available=option.availability.status != "unavailable",
                reason=option.availability.code,
                params=dict(option.availability.detail),
                years=option.availability.years
                if option.availability.status == "partial"
                else None,
            )
            for option in choice.options
        ),
    )


def _alternative(axis: str, option_id: str, label: str, raw: Mapping[str, Any]) -> ScopeAlternative:
    """One scope alternative of `axis` as the part states it."""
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
    """The closed `[first, last]` year spans `value` lists, each of two whole years."""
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
        """Read route 5's `whole` member, ignoring a member a later contract adds.

        Raises:
            ValidationError: If a declared member is missing or does not fit.
        """
        return cls.model_validate(raw, extra="ignore")


SETTLED_AXES_BLOCK_KEY = "_settled_axes"
"""The key a spec block of a `/v2` part the harness stored through an edit
(`harness.plan.search.dataset_edit.edited_answer`) carries: what settled each rule axis,
by axis. A described dataset states `held` on every axis, so the edit's caller records
`SWITCHED` on the axis it moved and the `settled_by` of the part it moved from on the
others (`settled_after_edit`)."""

SWITCHED = "switched"
"""`SETTLED_AXES_BLOCK_KEY`'s word for an axis a switch or an alignment moved."""


def settled_axes(block: Mapping[str, Any] | None) -> dict[str, str]:
    """What `block` records settled each axis (`SETTLED_AXES_BLOCK_KEY`), by axis."""
    raw = mapping((block or {}).get(SETTLED_AXES_BLOCK_KEY))
    return {axis: how for axis, how in raw.items() if isinstance(how, str)}


def settled_after_edit(before: PartAlternatives, *, moved: Iterable[str]) -> dict[str, str]:
    """What settled each rule axis of a dataset an edit stored from a part read as
    `before`, the axes `moved` names moved by the edit: `SWITCHED` on those, and on
    the others what settled them on `before`, which the edit kept."""
    settled = {
        axis.axis: axis.active.settled_by
        for axis in before.axes
        if axis.active is not None and axis.active.settled_by is not None
    }
    return {**settled, **dict.fromkeys(moved, SWITCHED)}


def mark_settled_axes(digest: dict[str, Any], settled: Mapping[str, str]) -> None:
    """Record `settled` (`SETTLED_AXES_BLOCK_KEY`) on each spec block of `digest`, a
    search's digest of a dataset an edit stored."""
    for holder in (digest, *(digest.get("part_digests") or ())):
        if isinstance(holder.get("spec_block"), Mapping):
            holder["spec_block"] = {**holder["spec_block"], SETTLED_AXES_BLOCK_KEY: dict(settled)}


def mark_searched_axes(digest: dict[str, Any], *, spec_id: str) -> None:
    """Mark each axis the scope choices of `digest`'s spec block (`spec_id`) settled
    other than by default as the planner's (`mark_planner_axes`).

    For a search made in the planner's own words, as
    `harness.agents.planner.reads.source_reads.pin_by_search` makes and
    `harness.pipeline.translation.discovery.discover_source.found_blocks` reads from discovery's. A
    block holding a `/v2` part marks each rule axis whose active option the words or
    a carried choice settled (`settled_by` `asked` or `carried`,
    `part_alternatives`). A block whose scope choices
    this release cannot read (`part_scope`) marks none.
    """
    block = digest["spec_block"]
    part = answered_part(block)
    if part is not None:
        mark_planner_axes(
            digest,
            (
                axis.axis
                for axis in part_alternatives(part).axes
                if axis.active is not None and axis.active.settled_by in ("asked", "carried")
            ),
        )
        return
    scope = part_scope(spec_id, block)
    mark_planner_axes(
        digest,
        (choice.axis for choice in scope.choices if choice.provenance != "default")
        if scope is not None
        else (),
    )


def answered_part(block: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The `/v2` part `block`, a spec block put in the resolve envelope's shape
    (`harness.plan.search.answer.spec_block_view`), keeps whole; `None` for a block
    of the resolve route."""
    part = (block or {}).get(ANSWER_ENTRY_KEY)
    return part if isinstance(part, Mapping) else None


def measure_named_by_words(part: Mapping[str, Any]) -> bool:
    """Whether the words of the question `part` answers named the measure it serves.

    They did when the part offers another measure of the same subject (a `measure`
    alternative on the `what` axis) and its measure name has role `asked`: the answer
    gives that role only where the words set the measure apart from every measure
    alternative the part lists, and `assumed` where it elected the measure among them.
    """
    offers_other = any(
        alternative.get("relation") == "measure" and alternative.get("axis") == "what"
        for alternative in sequence(part.get("alternatives"))
    )
    return offers_other and any(
        name.get("kind") == "measure" and name.get("role") == "asked"
        for name in sequence(part.get("names"))
    )


# The departure a part states for a scope option its words stated and it did not apply.
_STATED_DROP_DEPARTURE = "stated_choice_not_applied"


def stated_drops(part: Mapping[str, Any]) -> tuple[StatedDrop, ...]:
    """The scope options `part`'s words stated that it did not apply, where that changes
    what it counts: one per `stated_choice_not_applied` departure whose axis offers
    another option than the one stated (`dropped_changed_nothing`).

    `requested` is the departure's `asked` option and `served` its `served` one, each
    by id. `why` is the `why` parameter of the stated option's reason
    (`constant_prices`), and `available` whether the part lists the stated option as
    able to serve.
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
    """Each rule axis of `before`, other than `switched`, whose active option `after`
    holds another of, as a switch's moved row: `{axis, from_label, to_label, reason}`.
    The reason is the option it held being limited now (`REASON_COPY`, by the reason
    `after` states for it), else the answer counting it this way with the switch."""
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
