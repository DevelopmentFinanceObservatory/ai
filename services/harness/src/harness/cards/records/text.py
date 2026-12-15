"""Turn record text: `SearchReading`, `PlanStep` and the other reading records, and the lines that render them."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, NamedTuple, cast

from common.apis.held_back import HeldBack
from common.mcp.echoed_text import quoted_value
from common.mcp.warning_audience import for_model
from common.reading.held_note import (
    NO_PROJECTIONS_NOTE,
    held_fact_line,
    held_period_facts,
    held_period_notes,
)
from common.reading.lists import joined
from data_mcp.search.scope import ScopeAxis
from dfo_analysis_engine.vocabulary.place_type import FLOW_ROLE_COLUMNS
from pydantic import Field, model_validator

from harness.cards.plan_card import titles
from harness.pipeline.contracts import reading_facts, series_description
from harness.pipeline.evidence.units import read_unit_currency
from harness.pipeline.translation.discovery.pins import NARROWING_WARNING_CODES
from harness.plan.model.decisions import ResolvedBy
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import DatasetRequirement, FilterRequirement, inputs_of
from harness.plan.model.text import cut_user_text
from harness.plan.search.alternatives import (
    AxisAlternatives,
    PartAlternatives,
    choice_alternatives,
)
from harness.plan.search.envelope import PROVIDER_ACCOUNT, warning_code
from harness.plan.search.groups import block_concept_label
from harness.plan.search.scope_choices import PartScope, ScopeChoice, ServedScope, block_dataset
from harness.plan.terms.parties import PARTY_ROLES, column_party_roles
from harness.plan.terms.records import (
    AmbiguousSourceReading,
    PlaceLevel,
    StatVarReading,
    StrictModel,
)
from harness.plan.terms.workflow import MeasureAlternative, ResolvedGroup
from harness.wire.frames import SuggestionItem

# Where a source or reading came from: the orchestrator's `search`, the
# translator's own discovery, or a dataset the user brought from Search
# (`harness.graph`'s `seed` node).
Origin = Literal["search", "translator", "seed"]
_SENTENCE_CUT = 160
_LABEL_CUT = 60
_REFUSED_PHRASES_CUT = 80
_FLAGGED_MATCH_CUT = 160
_TIGHT_REFUSED_PHRASES_CUT = 40
_TIGHT_FLAGGED_MATCH_CUT = 80
_FOLDED_REFUSED_PHRASES_CUT = 30
_FOLDED_FLAGGED_MATCH_CUT = 60


class YearSpan(StrictModel):
    """An inclusive range of years."""

    start: int
    end: int

    def text(self) -> str:
        return f"{self.start}-{self.end}"


class PlanPeriod(StrictModel):
    """A period the plan's dataset requirements ask for.

    `decision` is the slot of the cited decision that fixes the period, and
    `assumed` holds when that decision is a `planner_default`. With no such
    decision the period is the one the requirements state.
    """

    start: int
    end: int
    assumed: bool
    decision: str | None = None
    requirement_ids: tuple[str, ...]


class AlignedBasis(StrictModel):
    """How a compile alignment moved inputs onto counts them, for the basis line.

    `scope` is the compile's own scope record (`SearchReading.scope` of its
    block), and `scope_options` the scope alternatives of a compile holding a
    `/v2` part (`SearchReading.scope_options`); a compile holds one of the two.
    `name` is the part's name in a basis line naming several parts
    (`part_name`), read off the compile's block under the words of the
    stated input's reading (`aligned_basis`). `served` is how the plan's
    retrieval of the compile was counted, as a search reading's fetch keeps
    it (`FetchReading.served`); `None` when no retrieval of it was recorded. Only `basis_line` reads it: a later turn takes no
    block, pin or marks from it.
    """

    name: str
    scope: PartScope | None = Field(default=None, exclude_if=lambda scope: scope is None)
    scope_options: PartAlternatives | None = Field(
        default=None, exclude_if=lambda options: options is None
    )
    served: ServedScope | None = Field(default=None, exclude_if=lambda served: served is None)


class RoleNarrowing(StrictModel):
    """The level of place a filter keeps on one `role` of a source's rows,
    in a decision option's words (`harness.cards.plan_card.titles.place_level_words`)."""

    role: str
    words: str


class PlanStep(StrictModel):
    """One workflow step: its id, the card's label, and the source and reading of a retrieval."""

    id: str
    label: str
    spec_id: str | None = None
    reading: StatVarReading | None = None
    failed: bool = False


class WindowReading(StrictModel):
    """The window a search part states and which side settled it.

    `source` is `requested` when the window echoes the question's own range,
    `coverage` when it is the span the resolved items hold data across, and
    `elected` when it is the one year Search chose for a question naming no
    period (`harness.pipeline.contracts.settled_window`).
    """

    start: int
    end: int
    source: str


class WarningReading(StrictModel):
    """One search warning, by code."""

    code: str
    severity: str | None = None
    message: str | None = None


class DepartureReading(StrictModel):
    """One way a search part's answer differs from what was asked: its code and its text."""

    code: str
    text: str


class CandidateReading(StrictModel):
    """One spec a `candidates` part offers."""

    spec_id: str
    label: str


class SiblingReading(StrictModel):
    """The reading that offered a reading's spec_id as another reading of its flow.

    `spec_id` is the offering reading's own. `axis` is `what` for another
    count (`SearchReading.alternatives`) and `unit` for the same count in
    other prices (`SearchReading.other_prices`). `label` is the offer's own
    label ("net disbursements", "constant prices"), `None` when the
    stored reading carries no label.
    """

    spec_id: str
    axis: Literal["what", "unit"]
    label: str | None = None


class OpenAxisReading(StrictModel):
    """An entity axis a search left open, and how many members it holds when counted."""

    column: str
    members: int | None = None


class YearCount(StrictModel):
    """Observations, and series when stated, in one recent year."""

    year: int
    observations: int
    series: int | None = None


class FetchReading(StrictModel):
    """What a retrieval of the reading's spec_id returned: a `fetch`'s summary
    or refusal code, or, when `plan_step`, a plan step's retrieval, which the
    planner's ledger text does not show (`render_readings`). `served` is how
    the figures served were counted, kept for a reading with scope choices
    whose retrieval stated it. `args` holds, for each distinct `fetch` of the
    reading that returned data, oldest first, the arguments that shaped its
    frame (`scope`, `stat_vars`, `breakdown`), as JSON, so a chip fetches the
    switched reading, or the other count it moves to, each of those ways
    (`harness.graph.nodes.switch.apply_stored_choice`)."""

    summary: str | None = None
    refusal_code: str | None = None
    plan_step: bool = Field(default=False, exclude_if=lambda plan_step: not plan_step)
    served: ServedScope | None = Field(default=None, exclude_if=lambda served: served is None)
    args: tuple[dict[str, Any], ...] = Field(default=(), exclude_if=lambda args: not args)


class HeldChoice(NamedTuple):
    """One rule axis a reading's part was counted on, read one way for a resolve block's
    scope record and a `/v2` part's alternatives (`SearchReading.held_choices`): `id` is
    the choice's id (`"<base>:<axis>"`), which a chip names and a switch keeps, and
    `alternatives` the options on the axis, the active one among them."""

    id: str
    alternatives: AxisAlternatives

    @property
    def axis(self) -> str:
        return self.alternatives.axis

    @property
    def active(self) -> str | None:
        """The id of the option the part is counted on; `None` when it lists none active."""
        active = self.alternatives.active
        return active.id if active is not None else None


class SearchReading(StrictModel):
    """One search part as the turn read it.

    `text` is the part's variable text and `sentence` the resolved sentence
    of a `definite` part. `separate` preserves the part's comparison intent
    when search keeps it independent of other parts. `departures` are the ways search says the answer
    differs from what was asked. `skills` are the ids of the skills the search
    result named. `coverage_kind` (`exact`, `breadth`, `bare`),
    `requested_window_kind` (`range`, `all`, `latest`), `roles` and
    `open_axes` are empty when the part did not state them. `recent_years`
    is read from a stored conversation only: no reading gains it and it is
    not rendered. `roles` and `open_axes` are the series' own;
    `asked_roles` are the flow parties the search part asked for, each a
    `harness.plan.terms.parties.PARTY_ROLES` word, empty when it named none, and
    `open_roles` those of them it asked to hold open, every member listed,
    rather than name: each a `PARTY_ROLES` word, or the role column
    (`origin`, `destination`) for a word that names a side of the flow
    alone (`harness.plan.terms.parties.open_party`). `refusal_code` is the
    reason code a `no_data` part gave, and `category` its category: `unresolved` when search
    could not read the words, `absent` when it read them and found nothing.
    `unbound_qualifiers` and `flagged_match` explain a
    `qualifier_not_bound` refusal: its rejected phrase and the broader match
    search left unused. `fetch` is what a later `fetch` of `spec_id` returned.
    `counted_as` is the measure the part's block names, `alternatives`
    each other way of counting the flow it offers and `other_prices` the
    same count in each other prices it offers, each with its spec_id
    (`harness.pipeline.contracts.measure_choice`); all empty when it offers
    none. `sibling_of` names the reading that offered this one's spec_id
    among its `alternatives` or `other_prices`, set on the reading a `fetch`
    of such a spec_id gains (`harness.tools.fetch`), whose
    `counted_as` is then the count it reads: the offered count, or the
    offering reading's own in other prices. `scope` is how search counted
    the part (`harness.plan.search.scope_choices.PartScope`), its scope choices with
    their options and the entries that settled them; `None` when the part's
    block carries none. `scope_options` are the scope alternatives of a `/v2` part,
    and `choice_base` the dataset their choice ids name (`held_choices`): the one a
    switch moved this reading from, so a choice keeps its id through a switch; `None`
    for a part no switch stored. `planner_axes` are the scope axes the planner's own
    words settled on the part (`harness.plan.search.scope_choices.PLANNER_AXES_BLOCK_KEY`,
    copied from its block): their entries are the planner's.
    `entity_groups` are the named sets the part's places were asked for as
    (`resolved.entity_groups`), each holding what a resubmit of the reading posts
    again (`harness.graph.nodes.switch`); stored and not rendered.
    `entity_groups_unreadable` is true when the part's block named sets whose
    posted identity this release could not read (`harness.plan.search.groups.block_wire_groups`), so
    `entity_groups` is empty without the part having none, and that resubmit
    refuses. It is stored and not rendered, as is `observed_at`. `held_back`
    is each run of partial or projected years the part's read reached
    (`resolved.coverage.held_back`), rendered as the data line a get_data
    digest gives it (`common.reading.held_note.held_fact_line`), such as
    "held: 2026-2030 projected (World Bank IDS), left out".
    """

    text: str | None
    status: str
    separate: bool = Field(default=False, exclude_if=lambda separate: not separate)
    spec_id: str | None = None
    sentence: str | None = None
    warnings: tuple[WarningReading, ...] = ()
    departures: tuple[DepartureReading, ...] = ()
    candidates: tuple[CandidateReading, ...] = ()
    ambiguous_sources: tuple[AmbiguousSourceReading, ...] = Field(
        default=(), exclude_if=lambda groups: not groups
    )
    provenance_ref: str | None = Field(default=None, exclude_if=lambda ref: ref is None)
    provenance_account: str | None = Field(default=None, exclude_if=lambda account: account is None)
    window: WindowReading | None = None
    wide: bool | None = None
    skills: tuple[str, ...] = ()
    coverage_kind: str | None = None
    requested_window_kind: str | None = None
    roles: tuple[str, ...] = ()
    open_axes: tuple[OpenAxisReading, ...] = ()
    asked_roles: tuple[str, ...] = ()
    open_roles: tuple[str, ...] = Field(default=(), exclude_if=lambda roles: not roles)
    recent_years: tuple[YearCount, ...] = ()
    refusal_code: str | None = None
    category: str | None = Field(default=None, exclude_if=lambda category: category is None)
    # Search may refuse a same-variable match rather than silently widen the
    # request. These carry the rejected user language and the broader match it
    # deliberately left unused; neither is a source a later turn may fetch.
    unbound_qualifiers: tuple[str, ...] = ()
    flagged_match: str | None = None
    fetch: FetchReading | None = None
    counted_as: str | None = None
    alternatives: tuple[CandidateReading, ...] = ()
    other_prices: tuple[CandidateReading, ...] = Field(
        default=(), exclude_if=lambda prices: not prices
    )
    sibling_of: SiblingReading | None = Field(default=None, exclude_if=lambda link: link is None)
    scope: PartScope | None = Field(default=None, exclude_if=lambda scope: scope is None)
    scope_options: PartAlternatives | None = Field(
        default=None, exclude_if=lambda options: options is None
    )
    choice_base: str | None = Field(default=None, exclude_if=lambda base: base is None)
    planner_axes: tuple[ScopeAxis, ...] = Field(default=(), exclude_if=lambda axes: not axes)
    entity_groups: tuple[ResolvedGroup, ...] = Field(
        default=(), exclude_if=lambda groups: not groups
    )
    entity_groups_unreadable: bool = Field(
        default=False, exclude_if=lambda unreadable: not unreadable
    )
    held_back: tuple[HeldBack, ...] = Field(default=(), exclude_if=lambda runs: not runs)
    origin: Origin = "search"
    observed_at: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def _stored_count_link(cls, data: Any) -> Any:
        """A stored `other_count_of`, the bare spec_id of the offering reading,
        reads as a `sibling_of` on axis `what`."""
        if not isinstance(data, Mapping) or "other_count_of" not in data:
            return data
        data = dict(data)
        offering = data.pop("other_count_of")
        if offering is not None and "sibling_of" not in data:
            data["sibling_of"] = {"spec_id": offering, "axis": "what"}
        return data

    @model_validator(mode="before")
    @classmethod
    def _stored_share_over(cls, data: Any) -> Any:
        """Drop a stored `share_over`, a field of earlier readings. A
        conversation can be reopened at any time, and a reading that fails
        validation is skipped when its ledger is read."""
        if not isinstance(data, Mapping) or "share_over" not in data:
            return data
        return {key: value for key, value in data.items() if key != "share_over"}

    @property
    def held_choices(self) -> tuple[HeldChoice, ...]:
        """The part's choices on each rule axis: each of `scope`'s choices under its own
        id, else each axis of `scope_options` under `"<choice_base>:<axis>"`, the
        reading's own spec_id standing for an unset `choice_base`. Empty for a reading
        holding neither."""
        if self.scope is not None:
            return tuple(
                HeldChoice(choice.id, choice_alternatives(choice)) for choice in self.scope.choices
            )
        if self.scope_options is None or self.spec_id is None:
            return ()
        base = self.choice_base or self.spec_id
        return tuple(HeldChoice(f"{base}:{axis.axis}", axis) for axis in self.scope_options.axes)

    @property
    def other_count_of(self) -> str | None:
        """The spec_id of the reading that offered this one as another count of
        its flow (`sibling_of` on axis `what`): search elected that reading's
        measure for the part, not this one's `counted_as`. `None` for any other
        reading, a fetched price sibling included, whose count is the one search
        elected."""
        link = self.sibling_of
        return link.spec_id if link is not None and link.axis == "what" else None

    @classmethod
    def from_part(
        cls,
        part: Mapping[str, Any],
        *,
        skills: Sequence[str] = (),
        origin: Origin = "search",
        observed_at: datetime | None = None,
    ) -> SearchReading:
        """Read one `_part_summary` entry.

        Besides the keys `_part_summary` writes, reads the keys
        `harness.pipeline.contracts.reading_facts` writes and `asked_roles` and
        `open_roles` (`harness.tools.search`) when present, `scope` and `scope_options`
        among them, `planner_axes`, `entity_groups`,
        `entity_groups_unreadable` and `held_back` too. A `no_data` part's `reason` is the
        reading's `refusal_code` and its `category` the reading's own, and
        `counted_as`, `alternatives` and
        `other_prices` are `harness.pipeline.contracts.measure_choice`'s.
        """
        window = part.get("window")
        return cls(
            text=str_or_none(part.get("variable")),
            status=str(part.get("status") or "unsupported"),
            separate=part.get("separate") is True,
            spec_id=str_or_none(part.get("spec_id")),
            sentence=str_or_none(part.get("resolved")),
            warnings=tuple(
                WarningReading(
                    code=warning_code(warning),
                    severity=str_or_none(warning.get("severity")),
                    message=str_or_none(warning.get("message")),
                )
                for warning in part.get("warnings") or ()
                if isinstance(warning, Mapping)
            ),
            departures=tuple(
                DepartureReading.model_validate(departure)
                for departure in part.get("departures") or ()
            ),
            candidates=tuple(
                CandidateReading(spec_id=str(c["spec_id"]), label=str(c.get("label") or ""))
                for c in part.get("candidates") or ()
                if isinstance(c, Mapping) and c.get("spec_id")
            ),
            ambiguous_sources=tuple(
                AmbiguousSourceReading.model_validate(group)
                for group in part.get("ambiguous_sources") or ()
            ),
            provenance_ref=str_or_none(part.get("provenance_ref")),
            provenance_account=str_or_none(part.get("provenance_account")),
            window=WindowReading.model_validate(window) if isinstance(window, Mapping) else None,
            wide=part.get("wide"),
            skills=tuple(skills),
            coverage_kind=str_or_none(part.get("coverage_kind")),
            requested_window_kind=str_or_none(part.get("requested_window_kind")),
            roles=tuple(str(role) for role in part.get("entity_roles") or ()),
            open_axes=tuple(
                OpenAxisReading(column=str(axis["column"]), members=axis.get("members"))
                for axis in part.get("open_entity_axes") or ()
                if isinstance(axis, Mapping) and axis.get("column")
            ),
            asked_roles=tuple(str(role) for role in part.get("asked_roles") or ()),
            open_roles=tuple(str(role) for role in part.get("open_roles") or ()),
            refusal_code=str_or_none(part.get("reason")),
            category=str_or_none(part.get("category")),
            unbound_qualifiers=tuple(
                dict.fromkeys(
                    qualifier
                    for qualifier in part.get("unbound_qualifiers") or ()
                    if isinstance(qualifier, str) and qualifier
                )
            ),
            flagged_match=(
                flagged_match
                if isinstance(flagged_match := part.get("flagged_match"), str)
                else None
            ),
            counted_as=str_or_none(part.get("counted_as")),
            alternatives=_offers(part.get("alternatives")),
            other_prices=_offers(part.get("other_prices")),
            scope=part.get("scope"),
            scope_options=part.get("scope_options"),
            choice_base=str_or_none(part.get("choice_base")),
            planner_axes=tuple(part.get("planner_axes") or ()),
            entity_groups=tuple(part.get("entity_groups") or ()),
            entity_groups_unreadable=part.get("entity_groups_unreadable") is True,
            held_back=tuple(part.get("held_back") or ()),
            origin=origin,
            observed_at=observed_at,
        )

    def with_fetch(
        self,
        result: Mapping[str, Any],
        *,
        served: Mapping[str, Any] | None = None,
        args: Mapping[str, Any] | None = None,
    ) -> SearchReading:
        """This reading with the outcome of a `fetch` result for its spec_id,
        and `served`, the retrieval's `harness.plan.search.scope_choices.served_facts`,
        when the reading has scope choices. A fetch that returned data adds
        `args`, the arguments that shaped it, to those of the reading's earlier
        fetches (`FetchReading.args`) unless they hold the same; a refused one
        keeps the earlier ones. Only a reading that offers chips keeps them,
        since only its chips read them: one with scope choices, or one
        offering other counts (`alternatives`)."""
        held = self.fetch.args if self.fetch is not None else ()
        if result.get("code"):
            fetched = FetchReading(refusal_code=str(result["code"]), args=held)
        else:
            shaped = dict(args or {})
            fetched = FetchReading(
                summary=str_or_none(result.get("summary")),
                args=(
                    held
                    if (not self.held_choices and not self.alternatives) or shaped in held
                    else (*held, shaped)
                ),
            )
        reading = self.model_copy(update={"fetch": fetched})
        return reading.with_served(served) if served is not None else reading

    def with_served(self, served: Mapping[str, Any]) -> SearchReading:
        """This reading with `served`, a retrieval's
        `harness.plan.search.scope_choices.served_facts`, kept on its fetch. A reading
        no `fetch` reached gains a `plan_step` one. A reading with no scope
        choices, neither a scope record nor a `/v2` part's scope alternatives, is
        returned as it is, since nothing reads the record without them."""
        if self.scope is None and self.scope_options is None:
            return self
        fetched = self.fetch or FetchReading(plan_step=True)
        record = ServedScope.of(served, scope=self.scope)
        return self.model_copy(update={"fetch": fetched.model_copy(update={"served": record})})


def _offers(offers: Sequence[Any] | None) -> tuple[CandidateReading, ...]:
    """A `measure_choice` list of `{spec_id, label}` offers, each with a spec_id."""
    return tuple(
        CandidateReading(spec_id=str(offer["spec_id"]), label=str(offer.get("label") or ""))
        for offer in offers or ()
        if isinstance(offer, Mapping) and offer.get("spec_id")
    )


def measure_choice_text(
    counted_as: str,
    alternatives: Sequence[CandidateReading | MeasureAlternative],
    *,
    other_prices: Sequence[CandidateReading] = (),
    cap: int | None = None,
) -> str:
    """How a source is counted, each other count and each other prices, with its spec_id.

    For example "counted as gross disbursements; other counts: net
    disbursements [spec_…]; other prices: constant prices [spec_…]", at
    most `cap` characters when set. An offer past the cap is left out
    whole, since a cut spec_id pins nothing, and so is every offer after it.
    Empty when none is offered or none fits.
    """
    text = f"counted as {counted_as}"
    offered = False
    for lead, offers in (("other counts", alternatives), ("other prices", other_prices)):
        listed: list[str] = []
        for offer in offers:
            entry = f"{offer.label} [{offer.spec_id}]"
            section = f"; {lead}: " + ", ".join([*listed, entry])
            if cap is not None and len(text) + len(section) > cap:
                break
            listed.append(entry)
        if listed:
            text += f"; {lead}: " + ", ".join(listed)
            offered = True
        if len(listed) < len(offers):
            break
    return text if offered else ""


# What marks a search part as a loose match: its departure saying the answer
# shows the closest measure it holds. Search's weak-score warning marks nothing:
# on recorded searches a reading was wrong 4.5% of the time when it fired and
# 4.8% when it did not.
CLOSEST_MATCH = "closest_match"
# What a loose match whose scope is the one place `Earth` lacks.
_WORLDWIDE = "a worldwide total with no breakdown by country"


def loose_match_notes(
    readings: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, Mapping[str, Any]],
    plans: Sequence[Mapping[str, Any]],
) -> list[str]:
    """One sentence for each spec_id the turn used as a loose match, on what its series covers and lacks.

    A reading is a loose match when it carries a `closest_match` departure.
    The turn used it as `used_readings` reads it, a stated pin alignment moved onto a compile
    (`PlanSource.aligned_from`) included: the looseness is the Search's that
    answered the user's words with that pin, and the compile moved only the
    input's basis or provider. The sentence
    names what was asked and the series' heading and byline
    (`harness.pipeline.contracts.series_description` of its block in `specs`,
    the reading's resolved sentence when the block is missing), then what
    the series lacks, read from its block:

    - "a worldwide total with no breakdown by country" when the block's
      scope (`resolved.scope.members`) is the one place `Earth`;
    - "no donor or recipient detail" when the search part asked for a flow
      party (`SearchReading.asked_roles`), the series measures money, and
      neither flow side is one of its entity roles or open axes. The clause
      names the two parties of each kind of flow asked about, so a creditor
      asked gives "no creditor or debtor detail". A block
      measures money when its unit (`resolved.facets.unit`) names a
      currency (`harness.pipeline.evidence.units.read_unit_currency`) or its provenance
      (`resolved.facets.provenance`) states account `provider`
      (`harness.plan.search.envelope.PROVIDER_ACCOUNT`).

    A reading with no block gets neither clause.

    Args:
        readings: The turn's search readings, as `SearchReading` JSON.
        specs: The spec blocks the turn's searches returned, by spec_id.
        plans: The turn's plan records, as `PlanRecord` JSON.
    """
    notes: dict[str, str] = {}
    for reading in used_readings(readings, plans=plans, stated=True):
        assert reading.spec_id is not None
        if reading.spec_id not in notes and _loose(reading):
            notes[reading.spec_id] = _loose_match_note(reading, specs.get(reading.spec_id))
    return list(notes.values())


def used_readings(
    readings: Sequence[Mapping[str, Any]],
    *,
    plans: Sequence[Mapping[str, Any]],
    stated: bool = False,
) -> list[SearchReading]:
    """The turn's readings of parts it used, in order.

    The turn used a part when a fetch of its spec_id returned data, or a
    plan record names it as a source, directly or as the spec_id a windowed
    copy was copied from (`PlanSource.windowed_from`), and, when `stated`,
    as a pin alignment moved onto a compile (`PlanSource.aligned_from`).

    Args:
        readings: The turn's search readings, as `SearchReading` JSON.
        plans: The turn's plan records, as `PlanRecord` JSON.
        stated: Whether the stated pins of aligned inputs count as used.
    """
    planned = {
        spec_id
        for plan in plans
        for source in plan.get("sources") or ()
        if isinstance(source, Mapping)
        for spec_id in (
            source.get("spec_id"),
            source.get("windowed_from"),
            *(source.get("aligned_from") or () if stated else ()),
        )
        if spec_id is not None
    }
    return [
        reading
        for reading in (SearchReading.model_validate(r) for r in readings)
        if reading.spec_id is not None
        and (
            (reading.fetch is not None and reading.fetch.refusal_code is None)
            or reading.spec_id in planned
        )
    ]


def _loose(reading: SearchReading) -> bool:
    return any(d.code == CLOSEST_MATCH for d in reading.departures)


def _loose_match_note(reading: SearchReading, block: Mapping[str, Any] | None) -> str:
    asked = f" to {quoted_value(reading.text, cap=False)}" if reading.text else ""
    described = series_description(block) if block else None
    if described is not None:
        heading, byline = described
        series = f"{heading} ({', '.join(byline)})" if byline else heading
    else:
        series = (reading.sentence or "").strip().removesuffix(".")
    lead = f"The closest series{asked} is a loose match"
    lacks = _lacks(reading, block) if block else ""
    return f"{lead}: {series}{lacks}." if series else f"{lead}{lacks}."


# Each `PARTY_ROLES` word's flow kind, as its giving and receiving words:
# `PartyRole` lists one giving and one receiving word per kind, in that order.
_FLOW_PARTIES: dict[str, tuple[str, str]] = {
    role: pair for pair in zip(PARTY_ROLES[::2], PARTY_ROLES[1::2], strict=True) for role in pair
}


def _lacks(reading: SearchReading, block: Mapping[str, Any]) -> str:
    """The clause `loose_match_notes` closes a note with, on what the series lacks."""
    worldwide = _worldwide(block)
    sides = set(reading.roles) | {axis.column for axis in reading.open_axes}
    parties = list(
        dict.fromkeys(word for role in reading.asked_roles for word in _FLOW_PARTIES.get(role, ()))
    )
    no_parties = bool(parties) and _measures_money(block) and not sides & FLOW_ROLE_COLUMNS.keys()
    detail = f"no {joined(parties, conjunction='or')} detail"
    if worldwide and no_parties:
        return f", {_WORLDWIDE} and {detail}"
    if worldwide:
        return f", {_WORLDWIDE}"
    return f", with {detail}" if no_parties else ""


def _worldwide(block: Mapping[str, Any]) -> bool:
    """Whether a spec block's scope is the one place `Earth`."""
    members = ((block.get("resolved") or {}).get("scope") or {}).get("members") or ()
    return (
        len(members) == 1 and isinstance(members[0], Mapping) and members[0].get("ref") == "Earth"
    )


def _measures_money(block: Mapping[str, Any]) -> bool:
    """Whether a spec block's unit names a currency or its dataset is a table of a provider's flows."""
    facets = (block.get("resolved") or {}).get("facets") or {}
    unit = facets.get("unit") or {}
    ref, label = unit.get("ref"), unit.get("label")
    currency = read_unit_currency(
        ref if isinstance(ref, str) else None, label if isinstance(label, str) else None
    )
    return (
        currency is not None or (facets.get("provenance") or {}).get("account") == PROVIDER_ACCOUNT
    )


def aligned_basis(
    block: Mapping[str, Any], *, words: str | None, served: Mapping[str, Any] | None
) -> AlignedBasis | None:
    """How the compile `block` counts the inputs alignment moved onto it, as
    a reading of it under `words`, the stated input's, would read: its scope
    record or, for a compile holding a `/v2` part, its scope alternatives, and
    its name (`part_name`), with `served`, the plan's retrieval of it as
    `harness.plan.search.scope_choices.served_facts` reads it, when one was
    recorded. `None` when the block carries neither."""
    reading = SearchReading.from_part(
        {"variable": words, "status": "definite", **reading_facts(block)}
    )
    if reading.scope is None and reading.scope_options is None:
        return None
    return AlignedBasis(
        name=part_name(reading, block),
        scope=reading.scope,
        scope_options=reading.scope_options if reading.scope is None else None,
        served=ServedScope.of(served, scope=reading.scope) if served is not None else None,
    )


def aligned_bases(
    plans: Sequence[Mapping[str, Any]], *, read: Collection[str | None]
) -> list[AlignedBasis]:
    """The basis of each compile `plans` moved inputs onto and no spec_id in
    `read` names, the newest plan's for each, in the order the plans first
    name them. A windowed copy of a compile is that compile."""
    bases: dict[str, AlignedBasis] = {}
    for plan in plans:
        for source in plan.get("sources") or ():
            if not isinstance(source, Mapping) or not source.get("aligned_basis"):
                continue
            compiled = str(source.get("windowed_from") or source["spec_id"])
            if compiled not in read and source["spec_id"] not in read:
                bases[compiled] = AlignedBasis.model_validate(source["aligned_basis"])
    return list(bases.values())


# How the basis line opens and joins one part's clauses.
BASIS_LEAD = "Counted as: "
CLAUSE_JOIN = " · "


# The keys of a `turn.components` entry stating the card's partial and
# projected runs (`harness.turn.conversation.digest.card_runs`): every run its manifests
# state, from its own first year, as `HeldPeriod` JSON with `source` and
# `reached`. Also whether any manifest states a projected run (`None` for a
# card read from no manifest, whose runs are unknown) and the spec_ids its
# data reads (`harness.wire.base.Provenance.inputs`).
TURN_CARD_RUNS = "runs"
TURN_CARD_PROJECTED = "projected"
TURN_CARD_SPECS = "specs"


def held_back_line(cards: Sequence[Mapping[str, Any]], *, projection_asked: bool) -> str | None:
    """The sentences saying the turn's cards drew, or stopped short of,
    partial or projected years: each run a card reaches (`_said_runs`) said
    once across the cards, in the words `common.reading.held_note` gives it, the
    runs a card drew first (`common.reading.held_note.held_period_notes`). A run is
    worded from its own first year, so a card drawing part of a projected
    run names the latest reported year before it, and a drawn run ends where
    the card's window ends. Where the turn's own words asked about
    projections (`projection_asked`) and no card's manifests state a
    projected run, or may (`TURN_CARD_PROJECTED`, true or `None`),
    `NO_PROJECTIONS_NOTE` follows. `None` when there is nothing to say, and
    always for a turn that drew no card.

    Args:
        cards: The cards the turn drew that the user still sees
            (`harness.turn.conversation.state.ConversationState.turn_cards_shown`).
        projection_asked: Whether the turn's own words asked about
            projections.
    """
    if not cards:
        return None
    notes = held_period_notes(_said_runs(cards, projection_asked=projection_asked))
    if projection_asked and not any(TURN_CARD_PROJECTED in card for card in cards):
        notes.append(NO_PROJECTIONS_NOTE)
    return " ".join(notes) or None


def projection_chip(
    cards: Sequence[Mapping[str, Any]],
    *,
    block_of: Callable[[str], Mapping[str, Any] | None],
    projection_asked: bool = False,
) -> SuggestionItem | None:
    """The chip that asks for the projected years a card of the turn left
    out (`_said_runs`), where no card drew and reaches a projected run of the
    same source (`source`): "Show projections for 2026 to 2030", sending
    "Show projected {part} for 2026 to 2030" with what the card's data
    counts as its spec block names it (`_block_name`, the first of the
    spec_ids of the first card leaving the run out, `TURN_CARD_SPECS`, whose
    block `block_of` finds and names), or sending the label where none does.
    The first such run gives it, its years merged across the cards as the
    closing line merges them (`common.reading.held_note.held_period_facts`); `None`
    when there is none.

    Args:
        cards: The cards the turn drew that the user still sees.
        block_of: The spec block of a spec_id, `None` where none is held.
        projection_asked: Whether the turn's own words asked about
            projections.
    """
    said = [
        (card, run)
        for card in cards
        for run in _said_runs([card], projection_asked=projection_asked)
        if run.get("status") == "projected"
    ]
    drawn = {run.get("source") for _, run in said if run.get("served")}
    left_out = [(card, run) for card, run in said if run.get("source") not in drawn]
    fact = next(iter(held_period_facts(run for _, run in left_out)), None)
    if fact is None:
        return None
    card = next(card for card, run in left_out if str(run.get("source") or "") == fact.source)
    years = fact.start if fact.start == fact.end else f"{fact.start} to {fact.end}"
    label = f"Show projections for {years}"
    name = next(
        (
            named
            for spec_id in card.get(TURN_CARD_SPECS) or ()
            if (named := _block_name(block_of(str(spec_id))))
        ),
        None,
    )
    return SuggestionItem(
        label=label, prompt=f"Show projected {name} for {years}" if name else label
    )


def _said_runs(
    cards: Sequence[Mapping[str, Any]], *, projection_asked: bool
) -> list[Mapping[str, Any]]:
    """The runs of `cards` the reply speaks of, a served run ending where its
    card's drawn years end (`harness.turn.conversation.digest.card_runs`): each run a card's
    window reaches (`reached`), and, on a turn whose own words asked about
    projections, each projected run a card left out wherever its window
    ends."""
    return [
        run
        for card in cards
        for run in _card_runs(card)
        if run.get("reached")
        or (projection_asked and run.get("status") == "projected" and not run.get("served"))
    ]


def _card_runs(card: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The runs a turn card states (`TURN_CARD_RUNS`)."""
    runs = card.get(TURN_CARD_RUNS)
    return [run for run in runs if isinstance(run, Mapping)] if isinstance(runs, list) else []


def _block_name(block: Mapping[str, Any] | None) -> str | None:
    """What `block` counts, as Search labels it (`_served_name`), else its
    measure label, else the name of the dataset it counts from; `None` when
    it states none of them."""
    measure = ((block or {}).get("resolved") or {}).get("measure_label")
    return (
        _served_name(block)
        or (measure if isinstance(measure, str) and measure else None)
        or block_dataset(block).name
    )


def part_name(reading: SearchReading, block: Mapping[str, Any] | None) -> str:
    """The part's name, for a basis line naming several parts and for a
    sentence naming a requirement that pins it (`harness.agents.host.adapter`).

    The part's own words, quoted, while they describe the pin it was served
    from. They do not once the pin was compiled again from one of its scope
    choices, by a switch on the plan card (`harness.graph.nodes.switch`) or onto
    its calculation's basis (`harness.agents.planner.reads.source_reads.compile_on_basis`), each an
    explicit entry from a choice (`ChoiceOrigin`): the reading keeps the
    words written for the pin it replaced. Nor do they when an option they
    stated is not the one the part's choice on that axis holds. Then the
    part is named by Search's label for its block (`_served_name`), unquoted,
    or by Search's sentence for the pin when the block yields no label.

    A part with no scope choices keeps its own words. A part with no words
    of its own, or none left to name it by, is named
    by what its block measures (`_served_name`, else `measure_label`), else
    by the title of the dataset it counts from, else "these figures".
    """
    words = reading.text or reading.sentence
    scope = reading.scope
    if scope is None:
        return quoted_value(words, cap=False) if words else _unworded_name(block)
    active = {choice.axis: choice.active for choice in scope.choices}
    stated = [*scope.entries, *(dropped.entry for dropped in scope.dropped_entries)]
    repinned = any(
        entry.provenance == "explicit" and entry.origin.kind == "choice" for entry in scope.entries
    )
    contradicted = any(
        entry.origin.kind == "text" and active.get(entry.axis) != entry.option_id
        for entry in stated
    )
    if repinned or contradicted:
        return _served_name(block) or reading.sentence or _unworded_name(block)
    return quoted_value(words, cap=False) if words else _unworded_name(block)


def _unworded_name(block: Mapping[str, Any] | None) -> str:
    """A part's name with none of its own words: what `block` counts
    (`_block_name`), else "these figures"."""
    return _block_name(block) or "these figures"


def _served_name(block: Mapping[str, Any] | None) -> str | None:
    """Search's name for what `block` counts: `resolved.concept_label`, which
    states no basis, since the basis line states the measure as a clause, else
    `resolved.shape.label`, the `measure` the search digest shows the model
    (`data_mcp.search.digest`), as Search composed it. `None` when the block states
    neither.
    """
    concept = block_concept_label(block)
    if concept:
        return concept
    resolved = (block or {}).get("resolved") or {}
    label = (resolved.get("shape") or {}).get("label")
    return label if isinstance(label, str) and label else None


def newest_narrowings(
    plans: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[RoleNarrowing, ...]]:
    """What the newest of `plans` keeps by filter on each role of each
    source's rows (`PlanSource.narrowed`), by the source's spec_id and the
    spec_id a windowed copy was copied from."""
    if not plans:
        return {}
    narrowed: dict[str, tuple[RoleNarrowing, ...]] = {}
    for source in plans[-1].get("sources") or ():
        if not isinstance(source, Mapping) or not source.get("narrowed"):
            continue
        kept = tuple(RoleNarrowing.model_validate(n) for n in source["narrowed"])
        for spec_id in (source.get("spec_id"), source.get("windowed_from")):
            if spec_id is not None:
                narrowed[str(spec_id)] = kept
    return narrowed


class RenderedReadings(NamedTuple):
    """`render_readings`' text, the spec_ids it names, and the other counts it names.

    `spec_ids` are the readings' own and their candidates', in the order the
    text names them. `other_counts` are the spec_ids of the other ways of
    counting a reading's flow the text names (`measure_choice_text`). A pin
    of one is honoured through the measure choice of the reading that
    offered it (`harness.agents.planner.submit.chain.measure_choices`), so it needs no pin source
    of its own.
    """

    text: str
    spec_ids: tuple[str, ...]
    other_counts: tuple[str, ...] = ()


def render_readings(
    readings: Sequence[SearchReading], *, budget: int, skills_read: Collection[str] = ()
) -> RenderedReadings:
    """Number `readings` oldest first, as text of at most `budget` characters.

    Every warning code shows once per reading, one under which a pin of the
    reading's source answers a narrower question (`NARROWING_WARNING_CODES`)
    marked `!`. The skills every reading named
    close the text, once each, those in `skills_read` marked `*`.

    Levels, tried in order until one fits: everything, then sentences cut to
    160 characters and candidate and scope option labels to 60, then
    sentences and labels dropped, then the oldest readings folded one at a
    time to their first line and whether a fetch ran, then the oldest
    readings dropped one at a time with a count of how many. The last level's text is cut to `budget`
    if it still does not fit, and by then it names no reading.

    `spec_ids` holds each reading's own spec_id and, unless the reading is
    folded, each of its candidates', for every reading the text shows.
    `other_counts` holds the spec_id of each other count an unfolded
    reading names. A folded reading drops its measure choice and its scope
    choices, each otherwise one line (`_scope_text`).
    """
    rendered = RenderedReadings("", ())
    for detail in range(3):
        rendered = _ledger(readings, detail=detail, folded=0, dropped=0, skills_read=skills_read)
        if len(rendered.text) <= budget:
            return rendered
    for folded in range(1, len(readings) + 1):
        rendered = _ledger(readings, detail=2, folded=folded, dropped=0, skills_read=skills_read)
        if len(rendered.text) <= budget:
            return rendered
    for dropped in range(1, len(readings) + 1):
        rendered = _ledger(
            readings, detail=2, folded=len(readings), dropped=dropped, skills_read=skills_read
        )
        if len(rendered.text) <= budget:
            return rendered
    return rendered._replace(text=cut_user_text(rendered.text, budget))


def _ledger(
    readings: Sequence[SearchReading],
    *,
    detail: int,
    folded: int,
    dropped: int,
    skills_read: Collection[str],
) -> RenderedReadings:
    lines = ["Search readings (oldest first):"]
    named: dict[str, None] = {}
    counts: dict[str, None] = {}
    if dropped:
        lines.append(f"({dropped} earlier reading{'s' if dropped > 1 else ''} not shown)")
    for number, reading in enumerate(readings, 1):
        if number <= dropped:
            continue
        lines.extend(_reading_lines(number, reading, detail=detail, folded=number <= folded))
        if reading.spec_id:
            named[reading.spec_id] = None
        if number > folded:
            named.update(dict.fromkeys(candidate.spec_id for candidate in reading.candidates))
            if _measure_choice(reading):
                counts.update(dict.fromkeys(other.spec_id for other in reading.alternatives))
    skills = dict.fromkeys(skill for reading in readings for skill in reading.skills)
    if skills:
        listed = ", ".join(skill + ("*" if skill in skills_read else "") for skill in skills)
        lines.append(f"Skills named (* = already read): {listed}")
    return RenderedReadings("\n".join(lines), tuple(named), tuple(counts))


def _reading_lines(number: int, reading: SearchReading, *, detail: int, folded: bool) -> list[str]:
    status = f"no data: {reading.refusal_code}" if reading.refusal_code else reading.status
    if reading.category:
        status += f" ({reading.category})"
    head = (
        f"{number}. {quoted_value(reading.text, cap=False)} {status}"
        if reading.text
        else f"{number}. {status}"
    )
    if reading.spec_id:
        head += f" {reading.spec_id}"
    if reading.origin != "search":
        head += f" (from {reading.origin})"
    codes = _warning_codes(reading)
    if folded:
        if reading.fetch is not None and not reading.fetch.plan_step:
            head += "; fetch refused" if reading.fetch.refusal_code else "; fetched"
        if refusal := _refusal_context(reading, detail=3):
            head += f"; {refusal}"
        return [head + (f"; warnings: {codes}" if codes else "")]
    lines = [head]
    if reading.sentence and detail < 2:
        sentence = reading.sentence if detail == 0 else cut(reading.sentence, _SENTENCE_CUT)
        lines.append(f"   {sentence}")
    if refusal := _refusal_context(reading, detail=detail):
        lines.append(f"   {refusal}")
    for candidate in reading.candidates:
        label = "" if detail == 2 else f" {cut(candidate.label, _LABEL_CUT if detail else None)}"
        lines.append(f"   candidate {candidate.spec_id}{label}")
    for group in reading.ambiguous_sources:
        lines.append(f"   source {group.text!r} could mean:")
        lines.extend(
            f"   {candidate.label} [{candidate.ref}] ({candidate.kind})"
            for candidate in group.candidates
        )
    facts = _reading_facts(reading)
    if facts:
        lines.append(f"   {facts}")
    if choice := _measure_choice(reading):
        lines.append(f"   {choice}")
    if sibling := _sibling_text(reading):
        lines.append(f"   {sibling}")
    if reading.scope is not None:
        lines.extend(f"   {_scope_text(choice, detail=detail)}" for choice in reading.scope.choices)
    if codes:
        lines.append(f"   warnings: {codes}")
    if reading.fetch is not None and not reading.fetch.plan_step:
        if reading.fetch.refusal_code:
            lines.append(f"   fetch refused: {reading.fetch.refusal_code}")
        else:
            lines.append(f"   fetched: {reading.fetch.summary or 'no summary'}")
    return lines


def _measure_choice(reading: SearchReading) -> str:
    if reading.counted_as is None:
        return ""
    return measure_choice_text(
        reading.counted_as, reading.alternatives, other_prices=reading.other_prices
    )


def _scope_text(choice: ScopeChoice, *, detail: int) -> str:
    """One scope choice: its axis, active option, what settled it and how many
    other options could be served.

    "scope region: region:members_and_residuals Africa incl. regional buckets
    (default; 1 of 1 other options available)". The label is cut to 60
    characters at detail 1 and dropped at detail 2. A partial option, served
    for some of the years asked, is counted apart.
    """
    active = choice.active_option
    label = (
        ""
        if active is None or detail == 2
        else f" {cut(active.label, _LABEL_CUT if detail else None)}"
    )
    others = [
        option.availability.status for option in choice.options if option.option_id != choice.active
    ]
    served = f"{others.count('available')} of {len(others)} other options available"
    if partial := others.count("partial"):
        served += f", {partial} partial"
    return f"scope {choice.axis}: {choice.active}{label} ({choice.provenance}; {served})"


def _sibling_text(reading: SearchReading) -> str:
    """What a fetched sibling reads and the reading that offered it.

    "counted as net disbursements, another count of spec_…" on axis
    `what`; "counted as gross disbursements in constant prices, other prices
    of spec_…" on axis `unit`. Empty for a reading no other offered.
    """
    link = reading.sibling_of
    if link is None:
        return ""
    if link.axis == "what":
        measure = f"counted as {reading.counted_as}, " if reading.counted_as else ""
        return f"{measure}another count of {link.spec_id}"
    prices = f" in {link.label}" if link.label else ""
    measure = f"counted as {reading.counted_as}{prices}, " if reading.counted_as else ""
    return f"{measure}other prices of {link.spec_id}"


def _reading_facts(reading: SearchReading) -> str:
    facts: list[str] = []
    if reading.window is not None:
        facts.append(
            f"window {reading.window.start}-{reading.window.end} ({reading.window.source})"
        )
    if reading.coverage_kind:
        facts.append(f"coverage {reading.coverage_kind}")
    if reading.requested_window_kind:
        facts.append(f"asked {reading.requested_window_kind}")
    if reading.wide:
        facts.append("wide")
    if reading.roles:
        facts.append(f"roles {', '.join(column_party_roles(role) for role in reading.roles)}")
    for axis in reading.open_axes:
        members = f" ({axis.members:,} members)" if axis.members is not None else ""
        facts.append(f"open {column_party_roles(axis.column)}{members}")
    facts.extend(held_fact_line(run) for run in reading.held_back)
    return "; ".join(facts)


def _refusal_context(reading: SearchReading, *, detail: int) -> str:
    """The user language a `qualifier_not_bound` refusal must keep visible.

    The flagged sentence is explanatory only. It has no spec id and is not a
    candidate, so rendering it cannot make the broader match fetchable.
    """
    facts: list[str] = []
    if detail == 0:
        phrase_cap, match_cap = None, None
    elif detail == 1:
        phrase_cap, match_cap = _REFUSED_PHRASES_CUT, _FLAGGED_MATCH_CUT
    elif detail == 2:
        phrase_cap, match_cap = _TIGHT_REFUSED_PHRASES_CUT, _TIGHT_FLAGGED_MATCH_CUT
    else:
        phrase_cap, match_cap = _FOLDED_REFUSED_PHRASES_CUT, _FOLDED_FLAGGED_MATCH_CUT
    if reading.unbound_qualifiers:
        phrases = ", ".join(reading.unbound_qualifiers)
        facts.append(f"refused phrases: {cut(phrases, phrase_cap)}")
    if reading.flagged_match:
        facts.append(f"broader unused match: {cut(reading.flagged_match, match_cap)}")
    return "; ".join(facts)


def _warning_codes(reading: SearchReading) -> str:
    """The codes of `reading`'s warnings a model reads (`common.mcp.warning_audience`),
    once each, a narrowing code marked `!`."""
    codes = dict.fromkeys(warning.code for warning in for_model(reading.warnings))
    return ", ".join(("!" if code in NARROWING_WARNING_CODES else "") + code for code in codes)


def periods(plan: Plan) -> tuple[PlanPeriod, ...]:
    """One entry per distinct period the dataset requirements ask for, with the decision fixing it."""
    decisions = {decision.slot: decision for decision in plan.decisions}
    grouped: dict[tuple[int, int, str | None], list[str]] = {}
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement):
            continue
        fixing = next(
            (
                slot
                for slot in requirement.decision_ids
                if (fixes := decisions[slot].fixes) is not None and fixes.period is not None
            ),
            None,
        )
        key = (requirement.period.start, requirement.period.end, fixing)
        grouped.setdefault(key, []).append(requirement.id)
    return tuple(
        PlanPeriod(
            start=start,
            end=end,
            assumed=slot is not None and decisions[slot].resolved_by is ResolvedBy.PLANNER_DEFAULT,
            decision=slot,
            requirement_ids=tuple(ids),
        )
        for (start, end, slot), ids in grouped.items()
    )


def narrowed(plan: Plan, spec_id: str) -> tuple[RoleNarrowing, ...]:
    """The level each filter of compiled `plan` reading the rows retrieved
    from `spec_id`, directly or through other steps, keeps on a role, the
    first filter's words for each role. A level keeps a class of party
    ("only donor countries"), which can stand in for a class the user stated;
    a list of names (`EntityIn`) applies no class, so it is not one."""
    assert plan.workflow is not None
    retrieved = {b.requirement_id for b in plan.workflow.evidence_bindings if b.spec_id == spec_id}
    kept: dict[str, str] = {}
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, FilterRequirement) or not _reads(
            requirement, retrieved, plan
        ):
            continue
        for predicate in requirement.predicates:
            if isinstance(predicate, PlaceLevel) and predicate.role is not None:
                kept.setdefault(
                    predicate.role,
                    titles.place_level_words(predicate.level, role=predicate.role),
                )
    return tuple(RoleNarrowing(role=role, words=words) for role, words in kept.items())


def _reads(requirement: FilterRequirement, retrieved: Collection[str], plan: Plan) -> bool:
    """Whether `requirement` reads the result of a requirement in `retrieved`,
    directly or through the steps between them."""
    pending = list(inputs_of(requirement))
    while pending:
        upstream = pending.pop()
        if upstream in retrieved:
            return True
        pending.extend(inputs_of(plan.requirement(upstream)))
    return False


def period_basis(period: PlanPeriod) -> str:
    if period.decision is None:
        return "as the requirements state it, no period decision"
    if period.assumed:
        return f"assumed by the planner (decision {period.decision})"
    return f"chosen by the user (decision {period.decision})"


def step_text(step: PlanStep) -> str:
    text = f"{step.id}: {step.label}"
    retrieval = ", ".join(
        part for part in (step.spec_id, step.reading.value if step.reading else None) if part
    )
    if retrieval:
        text += f" ({retrieval})"
    if step.failed:
        text += " [failed]"
    return text


def args(row: Mapping[str, object]) -> dict[str, Any]:
    return cast("dict[str, Any]", row["args"])


def reading(value: object) -> StatVarReading | None:
    return StatVarReading(value) if value is not None else None


def str_or_none(value: object) -> str | None:
    return str(value) if value is not None else None


def first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


def cut(text: str, cap: int | None) -> str:
    """`text` cut to `cap` characters ending in `CUT_MARKER`, or whole when `cap` is `None`."""
    return text if cap is None else cut_user_text(text, cap)
