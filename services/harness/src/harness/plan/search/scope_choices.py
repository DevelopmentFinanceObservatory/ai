"""How Search counted one part: its scope choices, as the harness stores and carries them.

`PartScope` mirrors a definite Spec block's `resolved.scope_choices`, the
record dfo-apis writes for each part (`search.models.scope` there): one
`ScopeChoice` per axis a declared rule or the request settled (sector,
region, measure basis, provider scope), each with its options and their
availability, the explicit and carried entries applied
(`data_mcp.search.scope.ScopeEntry`), and the identity they compile to.
`harness.cards.records.text.SearchReading.scope` stores it. Identities stay the JSON documents
Search wrote, since a later resubmit posts them back byte for byte.

`carried_entries` turns the choices a conversation settled into the
entries a later search posts as `carried_entries`. Search attaches each to
a part by axis and concept and reports those it drops in
`PartScope.dropped_entries`; the harness never matches an entry to a part.

A switch on the plan card moves one choice to another option.
`switch_entries` builds the entries the switch posts over the part's base
identity, and `moved_choices` names each other choice the compiled answer
moved with it.

`ServedScope` is how the figures a retrieval served were counted, read from
its `get_data` manifest (`served_facts`): the entities bound on each role,
the measure basis and the components. `harness.cards.records.chips.basis_line`
states the turn's choices in their options' labels, correcting each from
it where the served figures hold another option. `REASON_COPY` holds that
line's words for reason codes, the ones the search digest uses
(`data_mcp.search.scope`).
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping
from typing import Annotated, Any, Literal, NamedTuple, get_args

from common.apis.composite import manifest_components, year_spans, years_of
from common.apis.identity_view import engine_view
from data_mcp.search.scope import (
    REASON_COPY,
    ChoiceOrigin,
    ChoiceProvenance,
    OptionId,
    ScopeAxis,
    ScopeEntry,
    ScopeReasonCode,
)
from pydantic import Field, ValidationError, ValidationInfo, field_validator

from harness.plan.terms.records import OptionStatus, StrictModel

logger = logging.getLogger(__name__)

# The scope axis of whose spending a part counts.
PROVIDER_AXIS = "provider"

# The words the plan card's provider rows name each provider option in
# (`harness.agents.planner.submit.chain._provider_line`), and the question about a stated choice
# Search left out names it in (`harness.pipeline.translation.stated_drop`). An option missing here is
# named by the label its provider choice gives it.
PROVIDER_OPTION_LABELS: Mapping[str, str] = {
    "provider:bilateral": "bilateral aid only",
    "provider:multilateral": "core contributions to multilateral agencies",
    "provider:inclusive": "bilateral aid plus imputed multilateral aid",
    "provider:contributions": "bilateral aid plus core contributions to multilateral agencies",
}

# Whose spending a provider option counts: bilateral flows alone, with imputed
# shares of multilateral spending, with core contributions to multilaterals as a
# published donor total such as DAC1's counts them, or the core contributions
# alone (`PROVIDER_STREAMS`).
ProviderScope = Literal["bilateral", "inclusive", "contributions", "multilateral"]

# A stream of a donor's aid a provider scope counts: its bilateral flows, its core
# contributions to multilateral organisations in the year it pays them, or its
# imputed share of what those organisations spend.
ProviderStream = Literal["bilateral", "core_contributions", "imputed_multilateral"]

# The streams each provider scope counts, the one statement of how scopes relate.
# The scopes do not nest by name. Bilateral flows sit in three scopes, and the
# multilateral scope holds none.
PROVIDER_STREAMS: Mapping[ProviderScope, frozenset[ProviderStream]] = {
    "bilateral": frozenset({"bilateral"}),
    "inclusive": frozenset({"bilateral", "imputed_multilateral"}),
    "contributions": frozenset({"bilateral", "core_contributions"}),
    "multilateral": frozenset({"core_contributions"}),
}

# The money each stream counts. Core contributions and the imputed share count one
# money, the donor's aid through multilaterals, as it is paid in and as the
# multilaterals spend it. They differ in timing and amount, so neither stream holds
# the other, yet two figures counting one each count that money twice.
ProviderMoney = Literal["bilateral", "multilateral"]
_STREAM_MONEY: Mapping[ProviderStream, ProviderMoney] = {
    "bilateral": "bilateral",
    "core_contributions": "multilateral",
    "imputed_multilateral": "multilateral",
}


def holds_streams(scope: ProviderScope, other: ProviderScope) -> bool:
    """Whether a figure counted on `scope` holds every stream one counted on `other`
    counts (`PROVIDER_STREAMS`), as the inclusive and contributions scopes hold the
    bilateral one and the contributions scope the multilateral one."""
    return PROVIDER_STREAMS[other] <= PROVIDER_STREAMS[scope]


# The money a reporter's own flows count, the bilateral stream of every scope: a
# country's bilateral aid, a multilateral organisation's outflows, which spend the
# core contributions its funders paid it, or either where the reporters are not known.
BILATERAL_REPORTERS: frozenset[ProviderMoney] = frozenset({"bilateral"})
MULTILATERAL_REPORTERS: frozenset[ProviderMoney] = frozenset({"multilateral"})
ANY_REPORTERS: frozenset[ProviderMoney] = frozenset(get_args(ProviderMoney))


def scope_money(
    scope: ProviderScope | None, *, own_flows: frozenset[ProviderMoney]
) -> frozenset[ProviderMoney]:
    """The money a figure counted on provider scope `scope` counts (`PROVIDER_STREAMS`,
    `_STREAM_MONEY`), its reporters' own flows, the bilateral stream, counting
    `own_flows`: a multilateral's outflows count multilateral money. A scope that is
    `None`, unstated, may count any money."""
    if scope is None:
        return ANY_REPORTERS
    return frozenset(
        money
        for stream in PROVIDER_STREAMS[scope]
        for money in (own_flows if stream == "bilateral" else {_STREAM_MONEY[stream]})
    )


DroppedCode = Literal["carried_choice_not_applied", "stated_choice_not_applied"]

YearSpan = tuple[int, int]


class BlockDataset(NamedTuple):
    """The dataset a spec block counts from, as its `resolved.facets.provenance` names it:
    `ref` (`provenance/OECDDAC1`) and `title` ("OECD DAC1"), each `None` when unstated."""

    ref: str | None
    title: str | None

    @property
    def name(self) -> str | None:
        """The dataset's name for a reader: its title, else the last part of its ref
        (`OECDDAC1`), `None` when the block states neither."""
        return self.title or (self.ref.rsplit("/", 1)[-1] if self.ref else None)


def block_dataset(block: Mapping[str, Any] | None) -> BlockDataset:
    """The dataset `block`, a spec block, counts from (`BlockDataset`)."""
    facets = ((block or {}).get("resolved") or {}).get("facets") or {}
    provenance = facets.get("provenance") or {}
    ref, title = provenance.get("ref"), provenance.get("label")
    return BlockDataset(
        ref if isinstance(ref, str) and ref else None,
        title if isinstance(title, str) and title else None,
    )


def option_axis(option_id: str) -> str:
    """The axis an `OptionId` names, the part before its colon (`provider` of `provider:inclusive`)."""
    return option_id.split(":", 1)[0]


# The axes, provider scopes and reason codes this release reads. Search's
# vocabularies are open: a later release can add to any, and a record holding
# a value outside them stays readable (`_on_known_axes`, `_readable_choices`,
# `OptionAvailability.code`, `DroppedEntry.code`).
_KNOWN_AXES = frozenset(get_args(ScopeAxis))
_KNOWN_PROVIDER_SCOPES = frozenset(get_args(ProviderScope))
_KNOWN_REASONS = frozenset(get_args(ScopeReasonCode))


def _on_known_axes(items: Any, *path: str) -> Any:
    """`items`, a raw list from Search, less each item whose axis at `path` this release does not read.

    An item holding no axis string there is kept, so validation refuses it.
    """

    def known(item: Any) -> bool:
        for key in path:
            item = item.get(key) if isinstance(item, Mapping) else None
        return not isinstance(item, str) or item in _KNOWN_AXES

    return [item for item in items if known(item)] if isinstance(items, list | tuple) else items


def _named_provider_scope(option: Any) -> object:
    """The provider scope a raw option from Search counts: its provider binding's
    scope, or, for an option binding anything else, the value its id names on the
    provider axis (`provider:bilateral` binding DAC1 bilateral ODA's code); `None`
    for an option naming none."""
    if not isinstance(option, Mapping):
        return None
    binding = option.get("binding")
    if isinstance(binding, Mapping) and binding.get("kind") == "provider":
        return binding.get("scope")
    option_id = option.get("option_id")
    if not isinstance(option_id, str):
        return None
    axis, _, value = option_id.partition(":")
    return value if axis == PROVIDER_AXIS else None


def _readable_choices(items: Any) -> Any:
    """`items`, a scope's raw choices from Search, without each choice on an axis this
    release does not read (`_on_known_axes`), and each choice without its options of
    a provider scope it does not read (`_named_provider_scope`). A choice holding
    such an option active would hold nothing, so it is left out whole, and the
    part's other choices stay.

    An option holding no scope string is kept, so validation refuses it.
    """
    kept = _on_known_axes(items, "axis")
    if not isinstance(kept, list):
        return kept
    readable = []
    for choice in kept:
        options = choice.get("options") if isinstance(choice, Mapping) else None
        if not isinstance(options, list | tuple):
            readable.append(choice)
            continue
        unread = {
            option.get("option_id")
            for option in options
            if isinstance(scope := _named_provider_scope(option), str)
            and scope not in _KNOWN_PROVIDER_SCOPES
        }
        if not unread:
            readable.append(choice)
            continue
        if choice.get("active") in unread:
            continue
        readable.append(
            {
                **choice,
                "options": [
                    option
                    for option in options
                    if not isinstance(option, Mapping) or option.get("option_id") not in unread
                ],
            }
        )
    return readable


class SlotBinding(StrictModel):
    """An option that binds one what/how slot of the identity."""

    kind: Literal["slot"] = "slot"
    slot: str
    state: Literal["value", "set"]
    refs: tuple[str, ...]


class EntitiesBinding(StrictModel):
    """An option that adds entities to one role beside its members."""

    kind: Literal["entities"] = "entities"
    role: str
    add: tuple[str, ...]


class ShapeBinding(StrictModel):
    """An option that sets the identity's measure and netting basis."""

    kind: Literal["shape"] = "shape"
    measured_property: str
    netting_basis: str | None = None


class ProviderBinding(StrictModel):
    """An option that sets whose spending the answer counts."""

    kind: Literal["provider"] = "provider"
    scope: ProviderScope


class OptionAvailability(StrictModel):
    """Whether an option can be served: `years` are the years a partial option
    covers, `code` why it is partial or unavailable, `detail` the code's
    parameters."""

    status: OptionStatus
    years: tuple[YearSpan, ...] | None = None
    code: ScopeReasonCode | None = None
    detail: dict[str, str] = Field(default_factory=dict)

    @field_validator("code", mode="before")
    @classmethod
    def _known_code(cls, code: object) -> object:
        """A reason code this release does not read, as none: the status still says what holds."""
        return code if not isinstance(code, str) or code in _KNOWN_REASONS else None


class Option(StrictModel):
    """One value a scope choice can take."""

    option_id: OptionId
    label: str
    binding: Annotated[
        SlotBinding | EntitiesBinding | ShapeBinding | ProviderBinding,
        Field(discriminator="kind"),
    ]
    availability: OptionAvailability

    @property
    def provider_scope(self) -> ProviderScope | None:
        """Whose spending this option counts, on the provider axis: its binding's
        scope, or, for an option binding a slot, the scope its id names, as a
        published total's sibling row (`provider:bilateral` binding DAC1 bilateral
        ODA's code under DAC1 total ODA); `None` off the provider axis."""
        if isinstance(self.binding, ProviderBinding):
            return self.binding.scope
        axis, _, value = self.option_id.partition(":")
        if axis != PROVIDER_AXIS:
            return None
        return next((scope for scope in get_args(ProviderScope) if scope == value), None)


class ScopeChoice(StrictModel):
    """How one axis of the part was counted: `id` is `"<PartScope.id>:<axis>"`,
    `active` the option the compiled identity holds, `provenance` what
    settled it."""

    id: str
    axis: ScopeAxis
    rule: str
    provenance: ChoiceProvenance
    active: OptionId
    options: tuple[Option, ...]

    @property
    def active_option(self) -> Option | None:
        """The option `active` names; `None` when the record lists none by that id."""
        return next((option for option in self.options if option.option_id == self.active), None)


class DroppedEntry(StrictModel):
    """An entry Search left out of this part, with its cause: a carried one
    (`carried_choice_not_applied`) or an option the user's words asked for
    that the part cannot serve (`stated_choice_not_applied`)."""

    entry: ScopeEntry
    code: DroppedCode = "carried_choice_not_applied"
    cause: str

    @field_validator("code", mode="before")
    @classmethod
    def _known_code(cls, code: object, info: ValidationInfo) -> object:
        """A code this release does not read, as the one the entry's provenance gives."""
        if not isinstance(code, str) or code in get_args(DroppedCode):
            return code
        entry = info.data.get("entry")
        explicit = isinstance(entry, ScopeEntry) and entry.provenance == "explicit"
        return "stated_choice_not_applied" if explicit else "carried_choice_not_applied"


AXIS_ABSENT = "axis_absent"


def dropped_changed_nothing(cause: str, option_id: str, active: str | None) -> bool:
    """Whether an entry Search dropped (`DroppedEntry.cause`) changed nothing: the
    part has no choice on its axis (`axis_absent`), or the option that axis holds
    (`active`, `None` where it has no choice) is the entry's own (`option_id`)."""
    return cause == AXIS_ABSENT or active == option_id


class StatedDrop(NamedTuple):
    """An entry the words of a search state that Search left out of a part which
    counts another option on its axis (`measure_changing_drops`).

    `requested` is the option the words state, `served` the option the axis holds
    (`None` where the part has no choice on it), `cause` Search's cause for the drop,
    `why` the reason the stated option's availability names (`constant_prices` for an
    inclusive provider asked in constant prices), and `available` whether the part
    offers the stated option other than unavailable, so a compile of the part on it
    can count it.
    """

    axis: str
    requested: str
    served: str | None
    cause: str
    why: str | None
    available: bool


def measure_changing_drops(scope: PartScope) -> tuple[StatedDrop, ...]:
    """The stated entries Search dropped from `scope` that change what the part counts.

    A stated entry (`stated_choice_not_applied`) changes nothing where the part has
    no choice on its axis or the axis holds the stated option
    (`dropped_changed_nothing`). Every other stated drop leaves the part counting
    another option than the words ask for. A carried entry is the conversation's
    context, not the words of the search, so it is left out.
    """
    choices = {choice.axis: choice for choice in scope.choices}
    drops: list[StatedDrop] = []
    for dropped in scope.dropped_entries:
        if dropped.code != "stated_choice_not_applied":
            continue
        entry = dropped.entry
        choice = choices.get(entry.axis)
        served = choice.active if choice is not None else None
        if dropped_changed_nothing(dropped.cause, entry.option_id, served):
            continue
        option = next(
            (o for o in (choice.options if choice else ()) if o.option_id == entry.option_id),
            None,
        )
        availability = option.availability if option is not None else None
        drops.append(
            StatedDrop(
                axis=entry.axis,
                requested=entry.option_id,
                served=served,
                cause=dropped.cause,
                why=availability.detail.get("why") if availability is not None else None,
                available=availability is not None and availability.status != "unavailable",
            )
        )
    return tuple(drops)


class ScopeDefinition(StrictModel):
    """The identity a part resolved before its scope compiled, and its spec_id."""

    schema_version: Literal[1] = 1
    spec_id: str
    identity: dict[str, Any]


class Component(StrictModel):
    """One series the compiled identity is served from, by its `role` as Search names it."""

    role: str
    periods: tuple[YearSpan, ...] | None = None
    provenance: str | None = None
    content_version: str | None = None
    identity: dict[str, Any]


class CompiledScope(StrictModel):
    """The identity the active options compile to."""

    spec_id: str
    identity: dict[str, Any]
    components: tuple[Component, ...]


class LedgerStep(StrictModel):
    """One switch, kept so it can be undone with its prior provenance."""

    axis: ScopeAxis
    prior: ScopeEntry | None = None
    applied: ScopeEntry
    revision: int


# The axes a share's whole can open, as Search's `whole` request names them: whose
# spending it counts, or the donor or recipient side of the flow.
WholeAxis = Literal["provider", "donor", "recipient"]


class DerivedSide(StrictModel):
    """One figure of a whole Search derived from its part (`DerivedWhole`): its
    spec_id, the option it holds on the derived axis and on the provider axis
    (`None` where it has no provider axis), and the dcids each flow side names, by
    role key, a side left open absent. A side axis's option names a party, as
    `donor:DACOfficialDonors`, so it reads as text."""

    spec_id: str
    option_id: str
    provider: OptionId | None = None
    populations: dict[str, tuple[str, ...]]


class DerivedWhole(StrictModel):
    """The whole Search derived from a part (`resolved.scope_choices.derived`): the
    part's choices held and `axis` switched to the whole's option.

    `kind` is `option` for a provider option counting every stream the part counts,
    `published_total` for a side's published total, `sum_of_members` for a side left
    open and summed over its `members`, the parties the open side holds. `years` are
    the years both figures serve, where both state their periods. `alternatives` are
    the other options whose whole derives, and `rebind` the recipient option a
    provider whole takes beside its own, where its dataset declares one."""

    axis: WholeAxis
    kind: Literal["option", "published_total", "sum_of_members"]
    part: DerivedSide
    whole: DerivedSide
    years: tuple[YearSpan, ...] | None = None
    members: tuple[str, ...] | None = None
    alternatives: tuple[str, ...] = ()
    rebind: str | None = None


class PartScope(StrictModel):
    """Every scope choice of one part, the entries that settled them and the
    identity they compile to. `id` is the spec_id of `base`. `derived` states the
    part a whole was derived from, on a whole's answer alone."""

    id: str
    base: ScopeDefinition
    rule_version: str
    entries: tuple[ScopeEntry, ...]
    dropped_entries: tuple[DroppedEntry, ...] = ()
    choices: tuple[ScopeChoice, ...]
    compiled: CompiledScope
    ledger: tuple[LedgerStep, ...] = ()
    derived: DerivedWhole | None = None

    @field_validator("entries", "ledger", mode="before")
    @classmethod
    def _known_axes(cls, items: object) -> object:
        """Each entry and switch on an axis this release reads; the others are left out."""
        return _on_known_axes(items, "axis")

    @field_validator("choices", mode="before")
    @classmethod
    def _known_choices(cls, items: object) -> object:
        """Each choice this release reads (`_readable_choices`); the others are left out."""
        return _readable_choices(items)

    @field_validator("dropped_entries", mode="before")
    @classmethod
    def _known_dropped_axes(cls, items: object) -> object:
        """Each dropped entry on an axis this release reads; the others are left out."""
        return _on_known_axes(items, "entry", "axis")

    @classmethod
    def from_search(cls, raw: object) -> PartScope:
        """Read a part's `resolved.scope_choices` as Search wrote it.

        A field Search added that this mirror does not declare, anywhere in
        the record, is ignored, so an additive dfo-apis release leaves the
        part's scope choices readable. The record keeps the declared fields
        alone, and a stored one is read back with no field ignored. A value
        Search added to an open vocabulary degrades only what holds it: a
        choice or entry on an unknown axis is left out, as is an option of an
        unknown provider scope, or the choice holding one active
        (`_readable_choices`), an unknown reason
        code reads as none, a dropped entry's unknown code as the one its
        provenance gives, and a component keeps whatever role it names.

        Raises:
            ValidationError: If a declared field is missing or does not fit.
        """
        return cls.model_validate(raw, extra="ignore")


# The key a spec block carries naming the scope axes whose entries the
# planner's own words settled, so they are the planner's. They are the
# measure basis or provider scope of a pin compiled to put a calculation's
# inputs on one basis or one provider scope
# (`harness.agents.planner.reads.source_reads.compile_on_basis`), and every axis an entry settled
# on a pin searched for an input the planner pinned no dataset for, posted
# with the planner's words and no message of the user's
# (`harness.agents.planner.reads.source_reads.pin_by_search`). The block is the one source of truth.
# `harness.pipeline.contracts.reading_facts` copies it to the stored reading
# (`harness.plan.search.scope_choices.planner_axes`), which
# `carried_entries`' callers read; `harness.agents.planner.submit.alignment.bases.input_bases` and
# `harness.agents.planner.submit.chain.scope_choice_decisions` read it off the pin's block. A
# block Search answers afresh carries none, so a switch on the plan card
# drops the switched axis from it and keeps the others (`harness.graph.nodes.switch`).
PLANNER_AXES_BLOCK_KEY = "_planner_axes"


def planner_axes(block: Mapping[str, Any] | None) -> frozenset[str]:
    """The axes `block`, a spec block, marks as settled by the planner (`PLANNER_AXES_BLOCK_KEY`)."""
    return frozenset((block or {}).get(PLANNER_AXES_BLOCK_KEY) or ())


def mark_planner_axes(digest: dict[str, Any], axes: Iterable[str]) -> None:
    """Mark each spec block of `digest`, a `harness.pipeline.contracts.resolver_digest`,
    as settled by the planner on `axes` (`PLANNER_AXES_BLOCK_KEY`); no axes marks nothing."""
    marked = sorted(set(axes))
    if not marked:
        return
    for holder in (digest, *(digest.get("part_digests") or ())):
        if isinstance(holder.get("spec_block"), Mapping):
            holder["spec_block"] = {**holder["spec_block"], PLANNER_AXES_BLOCK_KEY: marked}


def part_scope(spec_id: str, block: Mapping[str, Any] | None) -> PartScope | None:
    """The scope choices `block`, the spec block of `spec_id`, carries; `None` when it carries none or none this release reads.

    Every reader of a block's scope choices parses them here, so a record
    this release cannot read is read as none, and logged, by one rule.
    """
    raw = ((block or {}).get("resolved") or {}).get("scope_choices")
    if raw is None:
        return None
    try:
        return PartScope.from_search(raw)
    except ValidationError as exc:
        logger.warning("scope choices unreadable: spec_id=%s: %s", spec_id, exc)
        return None


def mark_searched_axes(digest: dict[str, Any], *, spec_id: str) -> None:
    """Mark each axis the scope choices of `digest`'s spec block (`spec_id`) settled
    other than by default as the planner's (`mark_planner_axes`).

    For a search made in the planner's own words, as
    `harness.agents.planner.reads.source_reads.pin_by_search` makes and
    `harness.pipeline.translation.discovery.discover_source.found_blocks` reads from discovery's. A
    block whose scope choices this release cannot read (`part_scope`) marks none.
    """
    scope = part_scope(spec_id, digest["spec_block"])
    mark_planner_axes(
        digest,
        (choice.axis for choice in scope.choices if choice.provenance != "default")
        if scope is not None
        else (),
    )


def carried_entries(
    scopes: Iterable[PartScope], *, planner: Mapping[str, Collection[str]] | None = None
) -> list[ScopeEntry]:
    """The entries a later search carries from `scopes`, oldest first.

    Every choice an explicit or carried entry settled becomes a `carried`
    entry for its active option, with the concept of the entry that settled
    it and a `choice` origin naming the choice. A choice a declared default
    settled carries nothing, and neither does a choice on an axis `planner`
    names for the scope's compiled spec_id (`PLANNER_AXES_BLOCK_KEY`): the
    planner's words settled it, and the scope's other choices, the user's,
    still carry. The newest choice per axis and concept wins.
    """
    planner = planner or {}
    newest: dict[tuple[str, str | None], ScopeEntry] = {}
    for scope in scopes:
        for choice in scope.choices:
            if choice.provenance == "default" or choice.axis in planner.get(
                scope.compiled.spec_id, ()
            ):
                continue
            concept = next(
                (
                    entry.concept
                    for entry in scope.entries
                    if entry.axis == choice.axis and entry.option_id == choice.active
                ),
                None,
            )
            key = (choice.axis, concept)
            newest.pop(key, None)
            newest[key] = ScopeEntry(
                axis=choice.axis,
                option_id=choice.active,
                provenance="carried",
                concept=concept,
                origin=ChoiceOrigin(choice_id=choice.id),
            )
    return list(newest.values())


def switch_entries(scope: PartScope, *, choice: ScopeChoice, option_id: str) -> list[ScopeEntry]:
    """The scope entries a switch of `choice` to `option_id` posts over `scope.base`.

    The scope's own entries, less any on the choice's axis, then the switch
    as an explicit entry from the choice (`ChoiceOrigin`), so Search
    compiles the other choices as they were settled. The switch keeps the
    concept of the entry it replaces, so a later search carries it to the
    same concept only.
    """
    replaced = next((entry for entry in scope.entries if entry.axis == choice.axis), None)
    return [
        *(entry for entry in scope.entries if entry.axis != choice.axis),
        ScopeEntry(
            axis=choice.axis,
            option_id=option_id,
            provenance="explicit",
            concept=replaced.concept if replaced is not None else None,
            origin=ChoiceOrigin(choice_id=choice.id),
        ),
    ]


def moved_choices(before: PartScope, after: PartScope, *, switched: str) -> list[dict[str, str]]:
    """Each choice of `before`, other than the one on axis `switched`, whose active option `after` moved.

    Each is `{choice_id, from_label, to_label, reason}`: the option it held,
    the one it holds now, and why, as a sentence. The reason is the option
    it held being limited now (`REASON_COPY`), else Search's default
    following the switch.
    """
    now = {choice.axis: choice for choice in after.choices}
    moved: list[dict[str, str]] = []
    for choice in before.choices:
        changed = now.get(choice.axis)
        if choice.axis == switched or changed is None or changed.active == choice.active:
            continue
        held, holds = choice.active_option, changed.active_option
        if held is None or holds is None:
            continue
        kept = next(
            (option for option in changed.options if option.option_id == choice.active), None
        )
        code = kept.availability.code if kept is not None else "option_not_covered"
        moved.append(
            {
                "choice_id": changed.id,
                "from_label": held.label,
                "to_label": holds.label,
                "reason": _sentence(REASON_COPY[code])
                if code in REASON_COPY
                else "Search counts it this way with the option you chose.",
            }
        )
    return moved


def _sentence(clause: str) -> str:
    """`clause` as a sentence: its first letter capitalised and a full stop after it."""
    return f"{clause[:1].upper()}{clause[1:]}."


class ServedRole(StrictModel):
    """The entities a served frame binds on one role: how many are members,
    which are the part's regional residual buckets, and whether the fetch
    `narrowed` the role to fewer members than the part's compiled identity
    binds (a fetch of one country of a region), when no option of the part
    describes what it served."""

    role: str
    members: int
    residuals: tuple[str, ...] = Field(default=(), exclude_if=lambda refs: not refs)
    narrowed: bool = Field(default=False, exclude_if=lambda narrowed: not narrowed)


class ServedComponent(StrictModel):
    """One series the served figures were drawn from, with the years its
    frame covers; `periods` is `None` when the manifest states no window."""

    role: str
    periods: tuple[YearSpan, ...] | None = None


class ServedScope(StrictModel):
    """How the figures one retrieval served were counted.

    `spec_id` is the definition the frame was minted for, which a fetch
    narrowed by places or period mints apart from the part's own.
    `measured_property` and `netting_basis` are the served identity's
    measure and netting slot, `None` when it binds none.
    """

    spec_id: str
    roles: tuple[ServedRole, ...]
    measured_property: str | None = None
    netting_basis: str | None = None
    components: tuple[ServedComponent, ...]

    @classmethod
    def of(cls, facts: Mapping[str, Any], *, scope: PartScope) -> ServedScope:
        """Compact `served_facts(...)` against the part's `scope`: a bound
        entity is a residual when one of the scope's options adds it beside
        the members (`EntitiesBinding.add`), and a member otherwise. A role
        is narrowed when it leaves out a member the scope's compiled
        identity binds on it (`CompiledScope.identity["entities"]`)."""
        residual_refs = {
            ref
            for choice in scope.choices
            for option in choice.options
            if isinstance(option.binding, EntitiesBinding)
            for ref in option.binding.add
        }
        compiled = engine_view(scope.compiled.identity).get("entities") or {}
        roles = []
        for role, refs in facts["entities"].items():
            residuals = tuple(ref for ref in refs if ref in residual_refs)
            members = {ref for ref in compiled.get(role) or () if ref not in residual_refs}
            roles.append(
                ServedRole(
                    role=role,
                    members=len(refs) - len(residuals),
                    residuals=residuals,
                    narrowed=not members <= set(refs),
                )
            )
        return cls(
            spec_id=facts["spec_id"],
            roles=tuple(roles),
            measured_property=facts.get("measured_property"),
            netting_basis=facts.get("netting_basis"),
            components=tuple(
                ServedComponent.model_validate(component) for component in facts["components"]
            ),
        )

    def composite_clause(self) -> tuple[ScopeAxis, str] | None:
        """What a composite frame's served components count, as one basis-line clause, with
        the axis whose choice it speaks for; `None` for figures served whole.

        Bilateral and imputed components stacked over the same years read "bilateral
        plus imputed multilateral" with the years served ("2011 to 2024"), on the
        provider axis. The OECD headline's net and grant-equivalent components read
        "net to 2017, grant equivalents from 2018", by the last year served net and the
        first served in grant equivalents, on the measure-basis axis.
        """
        years = {served.role: years_of(served.periods or ()) for served in self.components}
        if years.keys() == {"bilateral", "imputed"}:
            held = sorted(years["bilateral"] | years["imputed"])
            served_years = f", {_years_text(held)}" if held else ""
            return PROVIDER_AXIS, f"bilateral plus imputed multilateral{served_years}"
        if years.keys() and years.keys() <= {"headline_net", "headline_ge"}:
            pieces = []
            if net := years.get("headline_net"):
                pieces.append(f"net to {max(net)}")
            if grant := years.get("headline_ge"):
                pieces.append(f"grant equivalents from {min(grant)}")
            return ("measure_basis", ", ".join(pieces)) if pieces else None
        return None

    def narrowed(self, role: str) -> bool:
        """Whether the fetch bound fewer of `role`'s members than the part compiles to."""
        return any(served.role == role and served.narrowed for served in self.roles)

    def residuals(self, role: str) -> frozenset[str]:
        """The residual buckets served on `role`; empty for a role the frame does not bind."""
        return frozenset(
            ref for served in self.roles if served.role == role for ref in served.residuals
        )


def _years_text(years: list[int]) -> str:
    """Sorted, distinct `years` as runs: "2011 to 2024", or "2005, 2011 to 2024"."""
    return ", ".join(
        str(first) if first == last else f"{first} to {last}" for first, last in year_spans(years)
    )


_NETTING_SLOT = "nettingBasis"


def served_facts(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    """What a `get_data` manifest says the frame was counted as, for `ServedScope.of`.

    Read from the minted definition's identity (`definition.identity`): the
    refs bound on each entity role, the shape's measured property and the
    `nettingBasis` slot's bound value. A composite frame's components are its
    trace's (`common.apis.composite.manifest_components`), each role with the
    years it serves; any other frame is one `whole` component over the
    manifest's covered window (`coverage.window`). JSON only, so a `get_data`
    result can carry it. `None` for a manifest naming no definition.
    """
    definition = manifest.get("definition") or {}
    spec_id = definition.get("spec_id")
    if not isinstance(spec_id, str):
        return None
    identity = definition.get("identity") or {}
    shape = engine_view(identity).get("shape") or {}
    netting = next(
        (
            binding.get("ref")
            for slot in engine_view(identity).get("slots") or ()
            if slot.get("property") == _NETTING_SLOT
            and (binding := slot.get("binding") or {}).get("state") in ("value", "exact")
        ),
        None,
    )
    window = (manifest.get("coverage") or {}).get("window") or {}
    start, end = window.get("start_year"), window.get("end_year")
    periods = [[start, end]] if isinstance(start, int) and isinstance(end, int) else None
    measured = shape.get("measured_property")
    listed = manifest_components(manifest.get("trace") or {})
    components = (
        [
            {"role": component.role, "periods": [list(span) for span in component.periods] or None}
            for component in listed
        ]
        if listed
        else [{"role": "whole", "periods": periods}]
    )
    return {
        "spec_id": spec_id,
        "entities": {
            str(role): [str(ref) for ref in refs]
            for role, refs in (engine_view(identity).get("entities") or {}).items()
        },
        "measured_property": measured if isinstance(measured, str) else None,
        "netting_basis": netting if isinstance(netting, str) else None,
        "components": components,
    }


# What a basis line says when the served figures match no option of a choice.
SERVED_OTHERWISE = "the figures served differ from this choice"
