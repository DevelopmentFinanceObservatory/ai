"""What the translator hands back when a plan cannot be carried out as stated, typed because the
planner has to act on it.

Code fills `candidates` from what discovery recorded, never a model. `NO_DATA` lists its nearest
sources without a `spec_id`, since the planner may not pin one without a fresh search.
`REQUIREMENT_UNMEETABLE` has candidates only when marked `source_mismatch`: otherwise no source of
the same search would meet it. A source that drops the scope of the pin it would replace is under
`withheld`, so the planner cannot pin it. `budget_spent` means a retry cannot search, and
`not_issued` that the entry ran out of time.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from enum import StrEnum
from typing import Final

from common.mcp.search_gap import Gap
from pydantic import Field, ValidationError, ValidationInfo, field_validator, model_validator

from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.results import Outcome
from harness.plan.state.slot import SessionState, Slot
from harness.plan.terms.parties import flow_side, party_role
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    AmbiguousSourceReading,
    Identifier,
    StrictModel,
    warn_left_out,
)
from harness.plan.terms.workflow import SelectedSource
from harness.plan.texts import PLANNER_ASK

logger = logging.getLogger(__name__)

# One key, since only the most recent referral is ever pending.
REFERRAL_STATE_KEY = "translator:referral"
REFERRAL_SLOT: Final[Slot[str | None]] = Slot(REFERRAL_STATE_KEY)


class ReferralKind(StrEnum):
    """Why the translator stopped."""

    SOURCE_AMBIGUOUS = "source_ambiguous"
    SOURCE_NAME_AMBIGUOUS = "source_name_ambiguous"
    ENTITY_NAME_AMBIGUOUS = "entity_name_ambiguous"
    NO_DATA = "no_data"
    UNSUPPORTED_ASK = "unsupported_ask"
    REQUIREMENT_UNMEETABLE = "requirement_unmeetable"
    NO_OPERATION_COVERS = "no_operation_covers"
    DISCOVERY_BUDGET_EXHAUSTED = "discovery_budget_exhausted"
    PINNED_SOURCE_NOT_FOUND = "pinned_source_not_found"
    ASK_NOT_UNDERSTOOD = "ask_not_understood"
    # A fact about the data service, so never `requirement_unmeetable`: the requirement does not
    # change for a retry to work.
    DISCOVERY_UNAVAILABLE = "discovery_unavailable"
    # The same call is answered the same way, so the requirement changes or its ask is declined.
    SEARCH_REFUSED = "search_refused"
    # The issue's code is `constraint` and the permitted change `repair`.
    REQUIREMENT_NEEDS_REPAIR = "requirement_needs_repair"
    # The tool surface could not be listed to compile against.
    SURFACE_UNAVAILABLE = "surface_unavailable"
    # No change to the plan repairs it. It is logged under the referral's `reference`.
    INTERNAL_FAILURE = "internal_failure"


ENTITY_CHOICE_REPAIR = (
    "Search could not tell which graph node an entity's words name. Each reading in "
    "`ambiguous_entities` names one `entity` and the `candidates` its words could mean. "
    "Restate each entity whose node the question or the brief settles with the "
    "candidate's `ref` as its `dcid`, keeping its name and role. Ask the user about each "
    f"other reading: one reading per `{PLANNER_ASK}` call, and the next once the user "
    "has answered. Offer exactly that reading's candidates as options, each as `spec_id` "
    "(the candidate's `pick`) and `label`. State the `ref` of the candidate the user "
    "picked as that entity's `dcid`. A candidate with `restate_as` is stated instead by "
    "setting the entity's `name` to its `restate_as`, `members` true and no `dcid`, keeping "
    "its role."
)

# The kinds whose every referral has this `repair`, so the planner's instruction need not name them.
# `Referral` refuses any other `repair` on one.
REPAIR_OF: Mapping[ReferralKind, str] = {
    ReferralKind.ENTITY_NAME_AMBIGUOUS: ENTITY_CHOICE_REPAIR,
}


OUTCOME_OF: Mapping[ReferralKind, Outcome] = {
    ReferralKind.SOURCE_AMBIGUOUS: Outcome.CHOICE_REQUIRED,
    ReferralKind.SOURCE_NAME_AMBIGUOUS: Outcome.CHOICE_REQUIRED,
    ReferralKind.ENTITY_NAME_AMBIGUOUS: Outcome.CHOICE_REQUIRED,
    ReferralKind.PINNED_SOURCE_NOT_FOUND: Outcome.CHOICE_REQUIRED,
    ReferralKind.NO_DATA: Outcome.INVALID_INPUT,
    ReferralKind.REQUIREMENT_UNMEETABLE: Outcome.INVALID_INPUT,
    ReferralKind.ASK_NOT_UNDERSTOOD: Outcome.INVALID_INPUT,
    ReferralKind.DISCOVERY_BUDGET_EXHAUSTED: Outcome.INVALID_INPUT,
    ReferralKind.SEARCH_REFUSED: Outcome.INVALID_INPUT,
    ReferralKind.REQUIREMENT_NEEDS_REPAIR: Outcome.INVALID_INPUT,
    ReferralKind.UNSUPPORTED_ASK: Outcome.UNSUPPORTED,
    ReferralKind.NO_OPERATION_COVERS: Outcome.UNSUPPORTED,
    ReferralKind.DISCOVERY_UNAVAILABLE: Outcome.TRANSIENT,
    ReferralKind.SURFACE_UNAVAILABLE: Outcome.TRANSIENT,
    ReferralKind.INTERNAL_FAILURE: Outcome.INTERNAL,
}

# What to change is the user's to choose, so a plan over one of these is held until the user has
# answered.
USER_DECIDES = frozenset(
    {
        ReferralKind.REQUIREMENT_UNMEETABLE,
        ReferralKind.UNSUPPORTED_ASK,
        ReferralKind.SOURCE_NAME_AMBIGUOUS,
    }
)


ABOUT_A_REQUIREMENT = frozenset(
    {
        ReferralKind.SOURCE_AMBIGUOUS,
        ReferralKind.SOURCE_NAME_AMBIGUOUS,
        ReferralKind.ENTITY_NAME_AMBIGUOUS,
        ReferralKind.NO_DATA,
        ReferralKind.UNSUPPORTED_ASK,
        ReferralKind.REQUIREMENT_UNMEETABLE,
        ReferralKind.PINNED_SOURCE_NOT_FOUND,
        ReferralKind.ASK_NOT_UNDERSTOOD,
        ReferralKind.DISCOVERY_UNAVAILABLE,
        ReferralKind.SEARCH_REFUSED,
        ReferralKind.NO_OPERATION_COVERS,
        ReferralKind.REQUIREMENT_NEEDS_REPAIR,
    }
)

# `SOURCE_AMBIGUOUS` must have at least two. `PINNED_SOURCE_NOT_FOUND` and `NO_DATA` may have none,
# when the search found nothing to offer.
MAY_CARRY_CANDIDATES = frozenset(
    {
        ReferralKind.SOURCE_AMBIGUOUS,
        ReferralKind.PINNED_SOURCE_NOT_FOUND,
        ReferralKind.NO_DATA,
        ReferralKind.REQUIREMENT_UNMEETABLE,
    }
)


class WithheldSource(StrictModel):
    """A source found in place of a pin that drops the scope the pinned source held.

    `dropped` names each role column whose scope it drops, one sentence a
    column (`dropped_scope`).
    """

    source: SelectedSource
    dropped: tuple[str, ...] = Field(min_length=1)


def dropped_scope(
    held: SelectedSource, found: SelectedSource, *, columns: Collection[str] | None = None
) -> tuple[str, ...]:
    """The scope `held`, a pinned dataset's source, has on each role column that `found` drops.

    A column `held` closes is dropped when `found` leaves it open, binds fewer entities than `held`
    there, or names no group of that label where `held` reads the group as its published total
    alone. A column `held` leaves open is never dropped: closing it narrows the population to what
    the requirement names.
    """
    found_open = {axis.column: axis.member_count for axis in found.open_entity_axes or ()}
    held_open = {axis.column for axis in held.open_entity_axes or ()}
    closed = {entity.role for entity in held.entities} | {group.role for group in held.groups}
    dropped: list[str] = []
    judged = closed - held_open if columns is None else (closed - held_open) & set(columns)
    for column in sorted(judged):
        refs = {entity.ref for entity in held.entities if entity.role == column}
        group = next((group for group in held.groups if group.role == column), None)
        if group is not None and group.total is not None:
            refs -= {group.total}
        if group is not None:
            scope = group.label
        elif len(refs) == 1:
            scope = next(entity.label for entity in held.entities if entity.role == column)
        else:
            scope = f"{len(refs)} named members"
        if column in found_open:
            count = found_open[column]
            over = "every member" if count is None else f"{count} members"
            dropped.append(
                f"{column!r}: the pinned source holds it to {scope}; this one leaves it "
                f"open over {over}"
            )
            continue
        kept = refs & {entity.ref for entity in found.entities if entity.role == column}
        if kept != refs:
            dropped.append(
                f"{column!r}: the pinned source holds it to {scope}; this one binds "
                f"{len(kept)} of those {len(refs)} members"
            )
        elif not refs and not any(
            other.role == column and other.label.casefold() == scope.casefold()
            for other in found.groups
        ):
            dropped.append(
                f"{column!r}: the pinned source holds it to {scope}; this one names no "
                f"{scope} there"
            )
    return tuple(dropped)


def closing_group(held: SelectedSource, across: str) -> str | None:
    """The label of the one group `held` limits the side the `across` word names to. `None` when it
    names no group there, or several.
    """
    side = flow_side(across)
    if side is None:
        return None
    labels = {group.label for group in held.groups if flow_side(group.role) == side}
    return next(iter(labels)) if len(labels) == 1 else None


def scope_repair(held: SelectedSource, across: str, *, members: bool = False) -> str | None:
    """The change to a requirement that restates the scope of `held` on the side the `across` word
    opens: name its one group or entity there and drop the word. `None` for several named
    members.

    It leaves one member on the side, so it answers readers that sum the side away. With `members`,
    for readers that rank over it, only a group is named, for its members.
    """
    role = party_role(across)
    side = flow_side(across)
    if role is None or side is None:
        return None
    groups = {group.label: group.ref for group in held.groups if flow_side(group.role) == side}
    entities = {
        entity.label: entity.ref for entity in held.entities if flow_side(entity.role) == side
    }
    parties = groups if members else groups or entities
    if len(parties) != 1:
        return None
    ((label, ref),) = parties.items()
    named = _entity_fields(ref, members=members)
    return f"name {label!r} as {role} in `entities`{named} and drop {across!r} from `across`"


def _entity_fields(ref: str | None, *, members: bool) -> str:
    """The `entities` fields a repair sets beside the name, as " with `dcid: ref`, `members: true`".
    The `dcid` is the node the system already resolved the party to, so the label is only a
    reading aid.
    """
    fields = [f"`dcid: {ref}`"] if ref else []
    if members:
        fields.append("`members: true`")
    return f" with {', '.join(fields)}" if fields else ""


def kept_scope_repair(kept: Sequence[Mapping[str, object]]) -> str | None:
    """The change to a requirement that names each party in `kept`, the `search` entities a
    set-aside pin limits its other sides to, or `None` when it is empty. Naming Kenya as
    recipient does so for "Japan's ODA to Kenya".
    """
    return (
        "; ".join(
            f"name {party['text']!r} as {party['role']} in `entities`"
            + _entity_fields(
                dcid if isinstance(dcid := party.get("dcid"), str) else None,
                members=bool(party.get("members")),
            )
            for party in kept
        )
        or None
    )


class StalePin(StrictModel):
    """A requirement whose pin discovery did not find, and the sources found in its place.

    `withheld` are the sources found that drop the scope its pinned source
    held (`WithheldSource`), which it may not pin, and `repair` the change
    to the requirement that keeps that scope (`scope_repair`,
    `kept_scope_repair`), when one does.
    """

    requirement_id: Identifier
    candidates: tuple[SelectedSource, ...] = ()
    withheld: tuple[WithheldSource, ...] = ()
    repair: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _repairs_a_withheld_scope(self) -> StalePin:
        if self.repair is not None and not self.withheld:
            raise ValueError("a stale pin states a repair only for a scope it withholds")
        return self


class UnitRefused(StrictModel):
    """Why a read cannot be served in the unit its plan needs, apart from the referral's
    `reason`, which can be longer than the planner is shown: `cause`, in dfo-apis' words where
    it gives any; `way_on`, what the planner can do; and `gap`, the reason a decline of the ask
    keeps for the reader (`harness.plan.state.plan_slots.DECLINE_REASONS_SLOT`)."""

    cause: str = Field(min_length=1)
    way_on: str = Field(min_length=1)
    gap: str = Field(min_length=1)


class Referral(StrictModel):
    """One reason the plan goes back to the planner, and what it is about."""

    kind: ReferralKind
    reason: str = Field(min_length=1)
    requirement_id: Identifier | None = None
    candidates: tuple[SelectedSource, ...] = ()
    no_data_reason: str | None = None
    gap: Gap | None = Field(default=None, exclude_if=lambda gap: gap is None)
    ambiguous_sources: tuple[AmbiguousSourceReading, ...] = ()
    ambiguous_entities: tuple[AmbiguousEntityReading, ...] = Field(
        default=(), exclude_if=lambda groups: not groups
    )
    constraint: CompileIssueCode | None = None
    repair: str | None = Field(default=None, min_length=1)
    reference: str | None = Field(default=None, min_length=1)
    repeated: bool = False
    budget_spent: bool = False
    not_issued: bool = False
    source_mismatch: bool = False
    stop_code: str | None = Field(default=None, min_length=1)
    stale_pins: tuple[StalePin, ...] = ()
    withheld: tuple[WithheldSource, ...] = ()
    # The requirements whose units a `unit_not_served` referral's requirement was paired with.
    partners: tuple[Identifier, ...] = Field(default=(), exclude_if=lambda partners: not partners)
    # The requirement of the operation whose two sides no unit reconciles, on the referral of its
    # pinned side.
    unreconciled: Identifier | None = Field(default=None, exclude_if=lambda found: found is None)
    # What a `unit_not_served` referral tells the planner and, in a decline, the reader.
    unit_refused: UnitRefused | None = Field(default=None, exclude_if=lambda found: found is None)

    @property
    def outcome(self) -> Outcome:
        return OUTCOME_OF[self.kind]

    def offered(self) -> dict[str, tuple[SelectedSource, ...]]:
        """The sources each requirement this referral is about may pin, by requirement id. One under
        `withheld` is never offered.
        """
        offers = {pin.requirement_id: pin.candidates for pin in self.stale_pins}
        if self.requirement_id is not None:
            offers = {self.requirement_id: self.candidates, **offers}
        return offers

    @field_validator("ambiguous_entities")
    @classmethod
    def _picks_name_the_requirement(
        cls, readings: tuple[AmbiguousEntityReading, ...], info: ValidationInfo
    ) -> tuple[AmbiguousEntityReading, ...]:
        """Each reading's candidates with their `pick` naming the referral's requirement, so a
        user's earlier answer still names its reading and none about another requirement can.
        """
        requirement_id = info.data.get("requirement_id")
        if requirement_id is None:
            return readings
        return tuple(reading.picked_under(requirement_id) for reading in readings)

    @model_validator(mode="after")
    def _names_what_it_is_about(self) -> Referral:
        about_requirement = self.kind in ABOUT_A_REQUIREMENT
        if about_requirement != (self.requirement_id is not None):
            raise ValueError(
                f"a {self.kind.value} referral "
                + (
                    "names the requirement it is about"
                    if about_requirement
                    else "names no requirement"
                )
            )
        if self.kind is ReferralKind.REQUIREMENT_NEEDS_REPAIR:
            if self.constraint is None or self.repair is None:
                raise ValueError(
                    f"a {self.kind.value} referral names the constraint and the permitted repair"
                )
        elif self.constraint is not None:
            raise ValueError(f"a {self.kind.value} referral names no constraint")
        elif self.kind in REPAIR_OF:
            if self.repair != REPAIR_OF[self.kind]:
                raise ValueError(f"a {self.kind.value} referral carries its own guidance as repair")
        elif self.repair is not None and not self.withheld:
            raise ValueError(
                f"a {self.kind.value} referral names a repair only for a scope it withholds"
            )
        if (self.kind is ReferralKind.INTERNAL_FAILURE) != (self.reference is not None):
            raise ValueError(
                f"a {self.kind.value} referral "
                + (
                    "carries its diagnostic reference"
                    if self.kind is ReferralKind.INTERNAL_FAILURE
                    else "carries no diagnostic reference"
                )
            )
        if self.kind is ReferralKind.SOURCE_NAME_AMBIGUOUS:
            if not self.ambiguous_sources or any(
                len(group.candidates) < 2 for group in self.ambiguous_sources
            ):
                raise ValueError(
                    "a source_name_ambiguous referral carries the offered source references"
                )
        elif self.ambiguous_sources:
            raise ValueError("only a source_name_ambiguous referral carries ambiguous_sources")
        if self.kind is ReferralKind.ENTITY_NAME_AMBIGUOUS:
            # A name can fit one node loosely, which the user confirms.
            if not self.ambiguous_entities or any(
                not reading.candidates for reading in self.ambiguous_entities
            ):
                raise ValueError(
                    "an entity_name_ambiguous referral carries the offered graph nodes"
                )
        elif self.ambiguous_entities:
            raise ValueError("only an entity_name_ambiguous referral carries ambiguous_entities")
        if self.kind is ReferralKind.SOURCE_AMBIGUOUS and len(self.candidates) < 2:
            raise ValueError("a source_ambiguous referral carries the candidate sources")
        if self.kind not in MAY_CARRY_CANDIDATES and self.candidates:
            raise ValueError(f"a {self.kind.value} referral carries no candidates")
        if self.source_mismatch and self.kind is not ReferralKind.REQUIREMENT_UNMEETABLE:
            raise ValueError(f"a {self.kind.value} referral is never marked source_mismatch")
        if (
            self.kind is ReferralKind.REQUIREMENT_UNMEETABLE
            and self.candidates
            and not self.source_mismatch
        ):
            raise ValueError(
                "a requirement_unmeetable referral carries candidates only for a stated "
                "source the sources found do not name"
            )
        if self.unreconciled and self.kind is not ReferralKind.REQUIREMENT_UNMEETABLE:
            raise ValueError(f"a {self.kind.value} referral names no unreconciled operation")
        if self.kind is not ReferralKind.NO_DATA and (
            self.no_data_reason is not None or self.gap is not None
        ):
            raise ValueError(f"a {self.kind.value} referral carries no reason code")
        if self.stale_pins and self.kind is not ReferralKind.PINNED_SOURCE_NOT_FOUND:
            raise ValueError(f"a {self.kind.value} referral carries no stale pins")
        if self.withheld and self.kind is not ReferralKind.PINNED_SOURCE_NOT_FOUND:
            raise ValueError(f"a {self.kind.value} referral withholds no sources")
        if self.budget_spent and self.kind is not ReferralKind.DISCOVERY_UNAVAILABLE:
            raise ValueError(f"a {self.kind.value} referral is never marked budget_spent")
        if self.not_issued and self.kind is not ReferralKind.DISCOVERY_UNAVAILABLE:
            raise ValueError(f"a {self.kind.value} referral is never marked not_issued")
        return self


def save_referral(state: SessionState, referral: Referral) -> None:
    REFERRAL_SLOT.write(state, referral.model_dump_json())


def load_referral(state: SessionState) -> Referral | None:
    """The session's pending referral. One stored in a shape `Referral` rejects, as another release
    wrote, is logged and read as none: the plan is then translated again.
    """
    raw = REFERRAL_SLOT.read(state)
    if not raw:
        return None
    try:
        return Referral.model_validate_json(raw)
    except ValidationError as exc:
        warn_left_out(logger, REFERRAL_STATE_KEY, [exc])
        return None


def clear_referral(state: SessionState) -> None:
    REFERRAL_SLOT.write(state, None)
