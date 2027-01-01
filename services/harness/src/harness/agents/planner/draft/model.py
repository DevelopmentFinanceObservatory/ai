"""A draft program, and its lowering to the `propose_plan` arguments the server admits.

A draft is a flat list of steps in the shared op vocabulary: `read`, `aggregate`,
`top_n`, `share_of_total`, `share_of`, `change_over`, `compare`, `join` and
`filter`, plus the asks it declines. The model writes which reading each read uses
(or the measure and parties when no reading fits), the ops, the side an op runs
over, years only where the question names them, and which ask each step answers.

`lower(draft, readings)` writes everything else, as a pure function of the draft and
what the turn already holds (`Readings`): the question, `answer_mode`, every
`Decision` and the `decision_ids` citing it, `answered`; for a pinned read its
parties, open sides, measure, period and open end, from the reading's spec
block; rank `among` and `reduction`, the year a ranking reads, a growth window, the
place-level filter before a step over every country, the sector breakdown a
by-sector step needs, a share's `whole_of` total and its pooled denominator, and
the keys of a per-entity quotient. Its result is a `harness.agents.planner.submit.chain.Proposal`,
so admission, translation and compiling run on it unchanged.

`lowered(draft, readings)` is `lower` with the decision slots it writes, each with
the step a card switch of the slot edits and how (`Site`). `store_program` keeps the
draft a plan was compiled from beside it in the turn's state, under `PROGRAM_STATE_KEY`,
and `load_program` reads it back for that plan alone. A card switch of a slot with a
site edits the stored draft and lowers it again (`switched`), so the plan's decisions
are always lowering's own.

`project(proposal, readings)` is the inverse of `lower`, for stored plans that keep
no draft: the smallest draft that lowers to the same
requirements, or `InexpressibleError` naming what the draft vocabulary cannot say.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Literal, cast

from common.apis.identity_view import engine_view, identity_window
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from harness.agents.planner.call import (
    CallSession,
    PlannerCall,
    combination_picks,
    elected_spec_ids,
    standing_picks,
)
from harness.agents.planner.call import Step as SessionStep
from harness.agents.planner.reads.reading_pins import HeldReadings, pin_sources
from harness.agents.planner.submit.held import held_units
from harness.agents.planner.submit.pins import left_out_picks, stated_nodes, statement
from harness.cards.records.chips import named_spec_ids
from harness.cards.records.text import SearchReading
from harness.cards.units.offer import served_base_years, served_unit
from harness.pipeline.contracts import chosen_part
from harness.pipeline.prices import USER_PRICES_SLOT_PREFIXES
from harness.pipeline.stated_scope import StatedOption, stated_scope_record, stated_uncompiled
from harness.pipeline.translation.referral import ReferralKind
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import DatasetRequirement, UnsupportedOperation
from harness.plan.search.alternatives import held_scope
from harness.plan.search.dataset_definition import HeldCurrencies
from harness.plan.search.envelope import readable_source
from harness.plan.search.scope_choices import PROVIDER_AXIS
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    ASK_BREAKDOWNS_SLOT,
    ASKS_ACROSS_YEARS_SLOT,
    ASKS_SLOT,
    DECLINE_REASONS_SLOT,
    PLAN_STATE_KEY,
    READ_GAPS_SLOT,
    UNSUPPORTED_SLOT,
    windowed_origins,
)
from harness.plan.state.slot import Slot, tuple_of_list
from harness.plan.terms.parties import PARTY_ROLES, BreakdownWord, PartyRole
from harness.plan.terms.records import MIN_ROLLING_OFFSET, EntityKey
from harness.plan.terms.workflow import ResolvedGroup, SelectedSource
from harness.turn.price_gate import DraftedRead, drafted_units
from harness.turn.slots.keys import ORCHESTRATOR_BRIEF_SLOT
from harness.turn.slots.units import definitions_on_record, held_currency_offers
from harness.wire.units import UnitChoice, UnitPrices

__all__ = [
    "PICKED_FIXES",
    "PICK_OPS",
    "Ask",
    "Declined",
    "Draft",
    "DraftError",
    "InexpressibleError",
    "Op",
    "Party",
    "Picked",
    "Reading",
    "Readings",
    "Step",
    "Unit",
    "asks_served",
    "picked_candidates",
    "raw_steps",
    "standing_picks_of",
    "wire_form",
]


class Op(StrEnum):
    """What a step does."""

    READ = "read"
    AGGREGATE = "aggregate"
    TOP_N = "top_n"
    SHARE_OF_TOTAL = "share_of_total"
    SHARE_OF = "share_of"
    CHANGE_OVER = "change_over"
    COMPARE = "compare"
    JOIN = "join"
    FILTER = "filter"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class Party(_Model):
    """Who a read is about, by name, with its side of a flow when it has one.

    `members` reads every member of a named set, such as each African country.
    """

    name: str = Field(min_length=1)
    role: str | None = None
    members: bool = False


class Without(_Model):
    """Who an aggregate's sum leaves out, by name, with the side it is on. The graph node
    of a name that fits several is the user's to pick (`Readings.nodes`), so a step
    states none."""

    name: str = Field(min_length=1)
    role: str = Field(min_length=1)


class Unit(_Model):
    """The currency and price basis an unpinned read is stated in. The server sets
    `model_chosen` where the user named no such prices: the read is searched in them, and the
    plan settles the prices it is read in."""

    currency: str = Field(pattern=r"^[A-Z]{3}$")
    prices: str = Field(pattern=r"^(current|constant)$")
    base_year: int | None = None
    model_chosen: bool = Field(default=False, exclude_if=lambda chosen: not chosen)


class Picked(_Model):
    """The options the user picked on the plan card for what the server writes on a
    step: `n`, how many a ranking keeps; `years`, whether the years of a step whose
    asks are marked across years are summed or averaged; and `scope`, whether each
    member's share divides by the total over every member or by its own. The server
    writes it (`project`) and carries it from one draft to the next
    (`harness.agents.planner.carried.carried_picks`)."""

    n: int | None = Field(default=None, gt=0)
    years: Literal["sum", "mean"] | None = None
    scope: Literal["pooled", "per_axis"] | None = None


# The requirement field the decision lowering writes for each pick of `Picked` fixes,
# and fixes alone: a ranking's limit, the reduction of a total of years, a share's
# denominator. A card pick on any other field is no pick a draft carries.
PICKED_FIXES: Mapping[str, str] = {
    "n": "limit",
    "years": "reduction",
    "scope": "denominator_scope",
}


# The ops a step's pick of each kind lands on (`Picked`): a count on a ranking, the
# years on any step but a ranking, and the share's denominator on a share.
PICK_OPS: Mapping[str, frozenset[Op]] = {
    "n": frozenset({Op.TOP_N}),
    "years": frozenset(Op) - {Op.TOP_N},
    "scope": frozenset({Op.SHARE_OF, Op.SHARE_OF_TOTAL}),
}


class Step(_Model):
    """One step of a draft. Which fields an op takes is checked by `lower`."""

    id: str = Field(min_length=1)
    op: Op
    ask: tuple[int, ...] = ()
    spec: str | None = None
    measure: str | None = None
    who: tuple[Party, ...] = ()
    across: tuple[str, ...] = ()
    of: str | None = None
    with_: str | None = Field(
        default=None, validation_alias=AliasChoices("with_", "with"), serialization_alias="with"
    )
    per: str | None = None
    by: str | None = None
    over: str | None = None
    n: int | None = Field(default=None, ge=0)
    from_: str | None = Field(
        default=None, validation_alias=AliasChoices("from_", "from"), serialization_alias="from"
    )
    to: str | None = None
    # How many of the latest years a read or a ranking takes, in place of `from_` and `to`:
    # the server counts them back from the newest year, here and at each later run.
    last: int | None = Field(default=None, ge=1, le=1 - MIN_ROLLING_OFFSET)
    how: str | None = None
    change: str | None = None
    keep: tuple[str, ...] = ()
    per_period: bool = False
    unit: Unit | None = None
    code: str | None = None
    source: str | None = None
    picked: Picked | None = None
    # The parties, groups or sectors an aggregate's sum leaves out, each on its side.
    without: tuple[Without, ...] = ()

    @field_validator("without", mode="before")
    @classmethod
    def _names_and_sides(cls, value: Any) -> Any:
        """Each member left out as an object. `members` says nothing of a member left out, so
        it is dropped."""
        stated = [value] if isinstance(value, str | Mapping) else value
        if not isinstance(stated, list | tuple):
            return value
        return [
            {"name": one}
            if isinstance(one, str)
            else {key: held for key, held in one.items() if key != "members"}
            if isinstance(one, Mapping)
            else one
            for one in stated
        ]

    @field_validator("ask", mode="before")
    @classmethod
    def _one_ask_or_several(cls, value: Any) -> Any:
        return (value,) if isinstance(value, int) else value

    @field_validator("how", mode="before")
    @classmethod
    def _how_in_plain_words(cls, value: Any, info: ValidationInfo) -> Any:
        """`average`, `total` and the like as the values they name on the step's op."""
        words = _HOW_WORDS.get(info.data.get("op"), {})
        return words.get(value, value) if isinstance(value, str) else value


# Plain words for a reduction, as an op's `how` takes them.
_HOW_WORDS: Mapping[Op | None, Mapping[str, str]] = {
    Op.AGGREGATE: {
        "average": "mean",
        "total": "sum",
        "highest": "max",
        "largest": "max",
        "lowest": "min",
        "smallest": "min",
    },
    Op.COMPARE: {"total": "sum"},
    Op.TOP_N: {"highest": "largest", "smallest": "lowest"},
}


# The read fields a reading supplies, so a read naming a spec states none of them.
READING_FIELDS = ("measure", "who", "across", "unit", "code", "source")


class Declined(_Model):
    """An ask no step answers, and the code of the answer that earned its decline."""

    ask: int = Field(ge=0)
    why: str = Field(min_length=1)


class Draft(_Model):
    """The whole program: read steps, the steps computed from them, declines, and on
    a change of a plan the asks the user's change removes.

    The `plan` tool sends the reads apart, under `reads`, and the steps computed from
    them under `steps` (`raw_steps`); a draft holds them as one list, the reads first.
    A draft with no steps declines every ask: it states at least one decline, and
    lowering checks that the declines cover every ask (`_declines_cover`)."""

    steps: tuple[Step, ...] = ()
    declined: tuple[Declined, ...] = ()
    removed_asks: tuple[int, ...] = ()
    # The reads as the `plan` tool sends them, which validation folds into `steps`: a
    # draft holds none here. Only `reads` sent as something other than a list reaches
    # this field, which refuses it.
    reads: tuple[Step, ...] = Field(default=(), max_length=0, exclude=True, repr=False)

    @model_validator(mode="before")
    @classmethod
    def _number_unnamed_steps(cls, data: Any) -> Any:
        """Fold `reads` into `steps` (`raw_steps`), and name each step that states no
        `id` `step_<n>`, its place in that list, so a step nothing reads, such as the
        last, needs none. `reads` sent as null is absent; sent as anything else but a
        list, it stays, and fails."""
        if isinstance(data, Mapping) and "reads" in data and data["reads"] is None:
            data = {key: value for key, value in data.items() if key != "reads"}
        if not isinstance(data, Mapping) or (raw := raw_steps(data)) is None:
            return data
        taken = {str(s.get("id")) for s in raw if isinstance(s, Mapping) and s.get("id")}
        steps: list[Any] = []
        for index, step in enumerate(raw, start=1):
            if not isinstance(step, Mapping) or step.get("id"):
                steps.append(step)
                continue
            name = f"step_{index}"
            while name in taken:
                name += "_"
            taken.add(name)
            steps.append({**step, "id": name})
        folded = isinstance(data.get("reads"), list | tuple)
        kept = {key: value for key, value in data.items() if key != "reads" or not folded}
        return {**kept, "steps": steps}

    @model_validator(mode="after")
    def _steps_or_declines(self) -> Draft:
        if not self.steps and not self.declined:
            raise ValueError("send reads and steps, or decline every ask in declined")
        return self


def raw_steps(args: Mapping[str, Any]) -> list[Any] | None:
    """The steps a `plan` call's `args` send, in the order a draft holds them: each of
    `reads`, a read unless it states another `op`, then each of `steps`. `None` where
    `args` sends neither as a list."""
    reads, steps = args.get("reads"), args.get("steps")
    if not isinstance(reads, list | tuple) and not isinstance(steps, list | tuple):
        return None
    folded: list[Any] = [
        {"op": Op.READ.value, **read} if isinstance(read, Mapping) else read
        for read in (reads if isinstance(reads, list | tuple) else ())
    ]
    return folded + list(steps if isinstance(steps, list | tuple) else ())


def wire_form(draft: Draft) -> dict[str, Any]:
    """`draft` in the shape the `plan` tool takes: its reads under `reads`, with no
    `op`, its other steps under `steps`, then its declines and removed asks."""
    body = draft.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    steps = body.pop("steps", [])
    reads = [
        {key: value for key, value in step.items() if key != "op"}
        for step in steps
        if step["op"] == Op.READ.value
    ]
    computed = [step for step in steps if step["op"] != Op.READ.value]
    return {
        **({"reads": reads} if reads else {}),
        **({"steps": computed} if computed else {}),
        **body,
    }


@dataclass(frozen=True)
class Ask:
    """One ask the brief lists, whether it puts several years to one figure, the parties
    its answer lists one by one (`harness.plan.model.asks.AskBreakdown.by`), and those it
    totals across (`over`)."""

    text: str
    across_years: bool = False
    by: tuple[BreakdownWord, ...] = ()
    over: tuple[PartyRole, ...] = ()


@dataclass(frozen=True)
class Reading:
    """What lowering reads of one search reading: its spec id, the words it was
    searched by, the years it holds, whether its window runs to the newest data or is the one
    latest year, and, from its spec block, the parties it names and the sides it holds
    open."""

    spec_id: str
    text: str | None = None
    window: tuple[int, int] | None = None
    open_end: bool = False
    latest_year: bool = False
    parties: tuple[Party, ...] = ()
    across: tuple[str, ...] = ()
    providers: ProviderChoice | None = None
    # Whether the members of the spec block sum over the CRS purpose, so the reading
    # can be broken down by sector, and the sectors its block lists for that
    # breakdown, by label: possibly not every sector, since a block may cut the list.
    sector: bool = False
    sectors: tuple[str, ...] = ()
    # The source the spec block states, read with the definition on record for its
    # dataset (`harness.plan.search.envelope.readable_source`), which resolves a read's
    # party names to graph refs and states the entity axes it leaves open, and the party
    # word of each of its role columns.
    source: SelectedSource | None = None
    words: Mapping[str, str] = field(default_factory=dict)
    # The base years constant prices are offered at, in words, on a reading served in
    # constant prices (`harness.cards.units.offer.served_base_years`).
    base_years: str | None = None


@dataclass(frozen=True)
class ProviderOption:
    """One way a reading's source can count whose spending a figure is."""

    option_id: str
    scope: str | None = None
    available: bool = True


@dataclass(frozen=True)
class ProviderChoice:
    """The provider options a reading's spec block offers, and the one it is counted on."""

    active: str
    options: tuple[ProviderOption, ...] = ()


# The steps of the session a draft entry keeps itself (`session_steps`), as a served
# turn's transcript holds them for the readers of what the user answered
# (`harness.agents.planner.call.Step`).
SESSION_STEPS_KEY = "planner:draft_session_steps"
SESSION_STEPS_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    SESSION_STEPS_KEY, load=tuple_of_list
)


def session_steps(state: Mapping[str, Any]) -> tuple[SessionStep, ...]:
    """The steps of its session a draft entry's `state` holds, each numbered by its
    place among them (`SessionStep.record`): the clock the plan on record's
    `harness.agents.planner.call.PLAN_READ_STATE_KEY` is read on in a draft session."""
    return tuple(
        SessionStep(
            kind=held["kind"],
            call_id=held.get("call_id"),
            args=held.get("args"),
            body=held.get("body") or {},
            name=held.get("name"),
            record=index,
        )
        for index, held in enumerate(SESSION_STEPS_SLOT.read(state))
    )


def note_step(state: dict[str, Any], step: SessionStep) -> None:
    """Add `step` to the steps of its session `state` holds."""
    held = {"kind": step.kind, "call_id": step.call_id, "args": step.args, "body": dict(step.body)}
    if step.name is not None:
        held["name"] = step.name
    SESSION_STEPS_SLOT.write(state, [*SESSION_STEPS_SLOT.read(state), held])


def note_name_referral(state: dict[str, Any], translation: Mapping[str, Any]) -> None:
    """Note the response whose `translation` refers a name that fits several nodes to the
    user, where it does. A pick answers a referral the session's steps hold
    (`harness.agents.planner.call.answers_since_referral`), so the user's pick of a node is
    read against this one. `members` are the names in it that a step leaves out or keeps,
    which a draft states alike once their nodes are picked."""
    if translation.get("kind") == ReferralKind.ENTITY_NAME_AMBIGUOUS:
        named = {key: translation.get(key) for key in ("kind", "requirement_id")}
        members = [
            reading["entity"]
            for reading in translation.get("ambiguous_entities") or ()
            if reading.get("member")
        ]
        body = {"translation": named, "members": members}
        note_step(state, SessionStep(kind="response", body=body))


@dataclass(frozen=True)
class _SessionCall:
    """The steps a draft entry holds, and its session state, as the readers of a
    planner call read them."""

    held: tuple[SessionStep, ...]
    state: Mapping[str, Any] = field(default_factory=dict)

    def steps(self) -> Sequence[SessionStep]:
        return self.held


def combine_picks(state: Mapping[str, Any]) -> dict[str, str]:
    """The user's pick on each sum they were asked to add, by the decision slot a
    compare step's sum cites (`{step id}_combine`), read as admission reads it
    (`harness.agents.planner.call.combination_picks`) off the steps `state` holds."""
    picks, _ = combination_picks(cast(PlannerCall, _SessionCall(session_steps(state))))
    return {
        f"{requirement_id}_combine": option
        for (requirement_id, _), option in picks.items()
        if option is not None
    }


def picked_candidates(state: Mapping[str, Any]) -> dict[str, str]:
    """Each candidate the user picked answering an ask, by spec id, with the label it
    was offered under, read as admission reads a pick
    (`harness.agents.planner.call.elected_spec_ids`) off the steps `state` holds."""
    steps = session_steps(state)
    labels = {
        str(candidate["spec_id"]): str(candidate.get("label") or candidate["spec_id"])
        for step in steps
        if step.kind == "call"
        for candidate in (step.args or {}).get("candidates") or ()
        if isinstance(candidate, Mapping) and candidate.get("spec_id")
    }
    elected = elected_spec_ids(cast(PlannerCall, _SessionCall(steps, state)))
    return {spec_id: labels.get(spec_id, spec_id) for spec_id in sorted(elected)}


def standing_picks_of(state: Mapping[str, Any]) -> tuple[str, ...]:
    """The ids the user picked answering an ask and has not taken back, in the order they
    picked them, read as admission reads them (`harness.agents.planner.call.standing_picks`)
    off the steps `state` holds."""
    return tuple(standing_picks(cast(PlannerCall, _SessionCall(session_steps(state), state))))


def user_units(state: Mapping[str, Any], plan: Plan | None = None) -> dict[str, dict[str, Any]]:
    """The unit admission holds a read of each part the user chose prices for to, by
    the part's spec id, as admission's own function reads it
    (`harness.agents.planner.submit.held.held_units`): over the steps `state` holds, against `plan`,
    the plan admission reads the draft against, as the planner states it
    (`harness.agents.planner.submit.pins.statement`). A part whose prices only another series
    serves, or that no series shown serves, has none: its read states no unit, and
    admission says what it needs."""
    if plan is not None:
        state = {**state, PLAN_STATE_KEY: plan.model_dump_json()}
    session = cast(Any, state)
    view = CallSession(cast(PlannerCall, _SessionCall(session_steps(state), state)))
    previous = (
        statement(
            plan, to_origin=windowed_origins(session), alignments=ALIGNMENTS_SLOT.read(session)
        )
        if plan is not None
        else None
    )
    units = {
        part: unit.model_dump(mode="json", exclude_none=True)
        for part, unit in held_units(view, previous).items()
    }
    # A read the user's prices or unit row put in a unit keeps the unit `plan`
    # states for it where admission holds it to none, as after an amendment releases
    # the row: the plan's stated unit wins over the earlier pick.
    for requirement in previous.evidence_requirements if previous is not None else ():
        if (
            isinstance(requirement, DatasetRequirement)
            and requirement.source_spec_id is not None
            and requirement.unit is not None
            and any(slot.startswith(USER_PRICES_SLOT_PREFIXES) for slot in requirement.decision_ids)
        ):
            units.setdefault(
                requirement.source_spec_id,
                requirement.unit.model_dump(mode="json", exclude_none=True),
            )
    return units


def left_out_nodes(
    state: Mapping[str, Any], plan: Plan | None = None
) -> dict[EntityKey, tuple[str, ...]]:
    """The graph nodes the user picked for each name a sum leaves out or a filter keeps: those
    the plan `state` holds, else `plan`, states, and over them the user's picks, as admission reads both
    (`harness.agents.planner.submit.pins.left_out_picks`)."""
    session = cast(Any, state)
    view = CallSession(cast(PlannerCall, _SessionCall(session_steps(state), state)))
    held = load_plan(session) or plan
    return stated_nodes(held) | left_out_picks(view, held)


def _picked_reading(spec_id: str, label: str, block: Mapping[str, Any]) -> SearchReading:
    """The reading of `block`, the candidate `spec_id` the user picked, as a search
    stores a definite part's (`harness.turn.slots.searches.store_search`): its years the
    years the `/v2` entry the block keeps is served across, its measure the label it was
    offered under (`harness.pipeline.contracts.chosen_part`)."""
    return SearchReading.from_part(
        {**chosen_part(block, variable=label), "status": "definite", "spec_id": spec_id}
    )


# The unit a plan settles each drafted read in, with Search's words for it
# (`harness.turn.price_gate.drafted_units`), over the reads, those an operation holds to one
# unit, and those a join sets side by side.
type PlanUnits = Callable[
    [Sequence[DraftedRead], Sequence[Container[str]], Sequence[Container[str]]],
    Mapping[str, tuple[UnitChoice, str | None]],
]


@dataclass(frozen=True)
class Readings:
    """What the turn holds that lowering reads: the brief's question and asks, the
    readings by spec id, the user's picks, the one provider option the user's words
    state, if any, and the options Search refused to compile on a pin, as
    `(spec_id, option_id)`.

    `picks` are the answers the user gave in this entry, by the decision slot they
    answer. A pick on the plan card travels on the step it belongs to
    (`Step.picked`)."""

    question: str
    asks: tuple[Ask, ...] = ()
    readings: Mapping[str, Reading] = field(default_factory=dict)
    picks: Mapping[str, str] = field(default_factory=dict)
    stated: StatedOption | None = None
    uncompiled: frozenset[tuple[str, str]] = frozenset()
    # The spec ids a part with no spec of its own offers the user to pick among.
    candidates: frozenset[str] = frozenset()
    # The unit each part the user chose prices for is read in, by spec id
    # (`user_units`), which the server writes on a read of it.
    units: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # The unit the plan would settle each read in, asked only for a read that states one.
    plan_units: PlanUnits = lambda _reads, _combined, _tabled: {}
    # Why Search gave no series for a read, by each ask that rests on it
    # (`READ_GAPS_SLOT`), and the codes an `unsupported` answer earned in the entry.
    gaps: Mapping[int, str] = field(default_factory=dict)
    earned: frozenset[UnsupportedOperation] = frozenset()
    # The code the plan being changed declines each ask under, and the reasons kept
    # beside that plan (`DECLINE_REASONS_SLOT`).
    declines: Mapping[int, UnsupportedOperation] = field(default_factory=dict)
    decline_reasons: Mapping[int, str] = field(default_factory=dict)
    # The graph nodes the user picked for a name a step leaves out or keeps, by the name and
    # its side (`left_out_nodes`), which the server writes on it.
    nodes: Mapping[EntityKey, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any],
        *,
        picks: Mapping[str, str] | None = None,
        plan: Plan | None = None,
        held: HeldReadings | None = None,
    ) -> Readings:
        """The readings a planner entry's session state holds, newest per spec id,
        each read from the block a pin of it reads
        (`harness.agents.planner.reads.reading_pins.pin_sources`): an earlier turn's from the block
        its own turn stored. A candidate the user picked answering an ask is a reading of its own
        block (`picked_candidates`). The user's combination picks among the entry's own steps
        (`combine_picks`) come with `picks` over them. The units of the parts the user chose prices
        for are read against `plan`, else the plan `state` holds (`user_units`). `held` are the
        readings `state` holds as the entry's preparation took them
        (`harness.agents.planner.reads.reading_pins.HeldReadings`), read from `state` when not
        given."""
        session = dict(state)
        marked = set(ASKS_ACROSS_YEARS_SLOT.read(session))
        parties = {each.ask: each for each in ASK_BREAKDOWNS_SLOT.read(session)}
        asks = tuple(
            Ask(
                text=text,
                across_years=number in marked,
                by=parties[number].by if number in parties else (),
                over=parties[number].over if number in parties else (),
            )
            for number, text in enumerate(ASKS_SLOT.read(session))
        )
        held = held if held is not None else HeldReadings.from_state(session)
        parsed = held.readings
        named = list(dict.fromkeys(i for reading in parsed for i in named_spec_ids(reading)))
        # Each spec block as a pin of it reads it: an earlier turn's reading the
        # block its own turn stored, through one index of the earlier turns,
        # any other this turn's.
        sources = pin_sources(session, held, named)
        earlier = held.blocks
        definitions = definitions_on_record(session)
        currencies = held_currency_offers(session)
        found: dict[str, Reading] = {}
        blocks: dict[str, Mapping[str, Any]] = {}
        candidates: set[str] = set()
        for reading in parsed:
            if (spec_id := reading.spec_id) is not None:
                block = sources[spec_id].spec_block(spec_id, earlier)
                found[spec_id] = _reading(reading, block, definitions(spec_id), currencies)
                if block is not None:
                    blocks[spec_id] = block
            candidates |= {c.spec_id for c in reading.candidates if c.spec_id}
        # A candidate the user picked is a reading of its own block.
        for spec_id, label in picked_candidates(session).items():
            source = sources.get(spec_id)
            block = source.spec_block(spec_id, earlier) if source is not None else None
            if spec_id not in found and block is not None:
                found[spec_id] = _reading(
                    _picked_reading(spec_id, label, block),
                    block,
                    definitions(spec_id),
                    currencies,
                )
                blocks[spec_id] = block
        record = stated_scope_record(session)
        words = record.readings.get(record.words) if record is not None else None
        return cls(
            question=str(ORCHESTRATOR_BRIEF_SLOT.read(state) or ""),
            asks=asks,
            readings=found,
            picks={**combine_picks(state), **(picks or {})},
            stated=words.stated if words is not None else None,
            uncompiled=frozenset(stated_uncompiled(session)),
            candidates=frozenset(candidates - set(found)),
            units=user_units(state, plan),
            plan_units=lambda reads, combined, tabled: drafted_units(
                session, reads, combined=combined, tabled=tabled, editing=plan
            ),
            gaps=READ_GAPS_SLOT.read(state),
            earned=UNSUPPORTED_SLOT.read(state),
            declines={
                decline.ask_ref: decline.code
                for decline in (plan.declined if plan is not None else ())
                if decline.ask_ref is not None
            },
            decline_reasons=DECLINE_REASONS_SLOT.read(state),
            nodes=left_out_nodes(state, plan),
        )


# The party words for each side of a flow, by the kind of flow a spec block reads.
_AID_WORDS = {"origin": "donor", "destination": "recipient"}


_DEBT_WORDS = {"origin": "creditor", "destination": "debtor"}


def _reading(
    reading: SearchReading,
    block: Mapping[str, Any] | None,
    definition: Mapping[str, Any] | None,
    currencies: HeldCurrencies,
) -> Reading:
    """What lowering reads of `reading`, its spec block and `definition`, the
    definition on record for its dataset
    (`harness.turn.slots.units.definitions_on_record`): the window the definition asks
    for, the parties and sets the source the block keeps binds, read with the
    definition so it states the entity axes the part leaves open, the party words
    the definition's slots call for (`_party_words`), whether the part leaves the
    CRS purpose open (`_sector_open`), and, for a part served in constant prices, the base
    years `currencies`, the conversation's held map, offers them at. A `/v2` part names no
    sector options, so a reading leaves `sectors` unset."""
    window = None if reading.window is None else (reading.window.start, reading.window.end)
    if block is None:
        return Reading(spec_id=str(reading.spec_id), text=reading.text, window=window)
    asked = identity_window(definition or {}) or {}
    words = _party_words(definition)
    source = readable_source(block, definition=definition)
    unit = served_unit(block)
    constant = unit is not None and unit.prices is UnitPrices.CONSTANT
    return Reading(
        spec_id=str(reading.spec_id),
        text=reading.text,
        window=window,
        open_end=asked.get("kind") == "range" and asked.get("end_year") is None,
        # Data that moves leaves out the held-back years a window includes.
        latest_year=asked.get("kind") == "latest" and not asked.get("include"),
        parties=_source_parties(source, words),
        across=_open_sides(reading, words),
        providers=_provider_choice(str(reading.spec_id), block),
        sector=_sector_open(source),
        source=source,
        words=words,
        base_years=served_base_years(block, currencies=currencies) if constant else None,
    )


# The column of the place a measure is about, and the `across` word that reads it
# member by member: a read across it reads countries only, through the place-level
# filter lowering puts after it (`_finish_read`).
PLACE_COLUMN = "observationAbout"
PLACE_WORD = "country"


def _open_sides(reading: SearchReading, words: Mapping[str, str]) -> tuple[str, ...]:
    """The party word of each axis `reading` holds open: a flow side by `words`, and the
    place axis, where the reading names no place, as `country`. A place axis holding one
    place, such as the one member `Earth` for a worldwide total, is that place alone and
    open on no side. One Search did not count stays `country`, which the compiler
    refuses by name, since it cannot show the axis holds every country
    (`harness.pipeline.evidence.entities.open_axes_for`)."""
    sides = {**words, PLACE_COLUMN: PLACE_WORD}
    return tuple(
        sides[axis.column]
        for axis in reading.open_axes
        if axis.column in sides and (axis.column != PLACE_COLUMN or axis.members != 1)
    )


# The property a CRS part's sector codes are read on.
_SECTOR_PROPERTY = "crsPurpose"


def _sector_open(source: SelectedSource | None) -> bool:
    """Whether `source` can be broken down by CRS purpose: its members sum over the axis
    (`SelectedSource.open_axes`), which its definition leaves open or binds to several codes,
    or to one code and those below it."""
    return source is not None and any(
        axis.property == _SECTOR_PROPERTY and axis.summable for axis in source.open_axes
    )


def _provider_choice(spec_id: str, block: Mapping[str, Any]) -> ProviderChoice | None:
    """The provider choice `block` carries, `None` where it carries none: its provider
    options (`harness.plan.search.alternatives.held_scope`)."""
    scope = held_scope(spec_id, block)
    held = scope.alternatives.axis(PROVIDER_AXIS) if scope is not None else None
    active = held.active if held is not None else None
    if held is None or active is None:
        return None
    return ProviderChoice(
        active=active.id,
        options=tuple(
            ProviderOption(
                option_id=option.id,
                scope=option.provider_scope,
                available=option.status != "unavailable",
            )
            for option in held.options
        ),
    )


def _party_words(definition: Mapping[str, Any] | None) -> dict[str, str]:
    """The party word for each flow column: creditor and debtor for a dataset whose
    definition's shape lists a debt table's slots (an `ids` property), else donor and
    recipient. The dataset decides, since the words a search was asked by can name aid
    roles for a debt measure."""
    slots = engine_view(definition or {}).get("slots")
    debt = isinstance(slots, list) and any(
        str(slot.get("property")).startswith("ids") for slot in slots if isinstance(slot, Mapping)
    )
    return dict(_DEBT_WORDS if debt else _AID_WORDS)


def _source_parties(source: SelectedSource | None, words: Mapping[str, str]) -> tuple[Party, ...]:
    """The parties `source` binds: a named set once by its label, with `members` when
    it binds the set's members rather than its total, else each entity by label. A
    party beside the set, neither the set's own node nor one of its members, is a party
    of its own ("Africa (DAC)" and India). A column holding several sets, such as
    official and private donors' totals beside Saudi Arabia for "all donors", binds each
    entity as a party of its own, since no one set's members are its entities. A
    place a measure is about takes no role."""
    if source is None:
        return ()
    by_column: dict[str, list[ResolvedGroup]] = {}
    for group in source.groups:
        by_column.setdefault(group.role, []).append(group)
    groups = {role: sets[0] for role, sets in by_column.items() if len(sets) == 1}
    parties: list[Party] = []
    grouped: set[str] = set()
    for entity in source.entities:
        role = words.get(entity.role)
        if (group := groups.get(entity.role)) is not None:
            if entity.role not in grouped:
                grouped.add(entity.role)
                parties.append(Party(name=group.label, role=role, members=group.total is None))
            if entity.ref in {group.ref, group.total, group.group_id, *group.members}:
                continue
        parties.append(Party(name=entity.label, role=role))
    return tuple(parties)


@dataclass(frozen=True)
class Problem:
    """One fault in a draft: the step and field, a code, what to change, and the
    corrected steps when the server can write them."""

    step: str
    field: str
    code: str
    say: str
    fix: tuple[Mapping[str, Any], ...] = ()


class DraftError(ValueError):
    """A draft `lower` refuses, with every problem it found."""

    def __init__(self, problems: Sequence[Problem]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(f"{p.step}.{p.field}: {p.code}: {p.say}" for p in problems))


class InexpressibleError(ValueError):
    """A proposal the draft vocabulary cannot state, with the reason."""


# The fields each op takes beside `id`, `op` and `ask`.
_OP_FIELDS: dict[Op, frozenset[str]] = {
    Op.READ: frozenset({"spec", "from_", "to", "last", *READING_FIELDS}),
    Op.AGGREGATE: frozenset({"of", "by", "over", "how", "without"}),
    Op.TOP_N: frozenset({"of", "by", "n", "from_", "to", "last", "how", "per_period"}),
    Op.SHARE_OF_TOTAL: frozenset({"of", "over"}),
    Op.SHARE_OF: frozenset({"of", "per", "how", "over"}),
    Op.CHANGE_OVER: frozenset({"of", "from_", "to", "change"}),
    Op.COMPARE: frozenset({"of", "with_", "how"}),
    Op.JOIN: frozenset({"of", "with_"}),
    Op.FILTER: frozenset({"of", "keep", "by"}),
}
_REQUIRED: dict[Op, tuple[str, ...]] = {
    Op.AGGREGATE: ("of",),
    Op.TOP_N: ("of",),
    Op.SHARE_OF_TOTAL: ("of", "over"),
    Op.SHARE_OF: ("of", "per", "how"),
    Op.CHANGE_OVER: ("of",),
    Op.COMPARE: ("of", "with_"),
    Op.JOIN: ("of", "with_"),
    Op.FILTER: ("of", "keep"),
}
_HOW: dict[Op, tuple[str, ...]] = {
    Op.AGGREGATE: ("sum", "mean", "max", "min"),
    Op.TOP_N: ("largest", "lowest"),
    Op.SHARE_OF: ("share", "ratio"),
    Op.COMPARE: ("difference", "sum"),
}
STEP_DEFAULTS = {name: info.default for name, info in Step.model_fields.items()}
# The codes a decline takes. `harness.agents.planner.draft.lower` settles the code of a
# decline whose `why` is a reason in words, and admission judges whether it is earned.
DECLINE_CODES = frozenset(code.value for code in UnsupportedOperation)

# The rank limit the server applies when a top_n states none, and the options its
# decision shows.
DEFAULT_TOP_N = 10
TOP_N_OPTIONS = ("5", "10")
SECTOR = "sector"
YEARS = "years"
# The `over` of a share_of whose `per` totals across no party, as a sector's share of all
# aid from one donor to one recipient.
NO_PARTY = "none"
COUNTRY_LEVEL = "Country"
_PLACE_LEVELS = frozenset(
    {
        "Country",
        "Continent",
        "AdministrativeArea1",
        "AdministrativeArea2",
        "City",
        "EurostatNUTS1",
        "EurostatNUTS2",
        "EurostatNUTS3",
    }
)
# Each place level by the word a draft may write for it, in any case.
PLACE_LEVEL_WORDS = {level.lower(): level for level in _PLACE_LEVELS}
VALUE_OPS = {">": "gt", ">=": "gte", "<": "lt", "<=": "lte", "=": "eq", "!=": "ne"}
THRESHOLD = re.compile(r"^(year\s*)?(>=|<=|!=|>|<|=)\s*(-?[\d.eE+]+)$")
# The newest year, or a year counted back from it (`before_latest`).
LATEST = re.compile(r"^(?:(\d+) years? before )?latest$")
# A first year counted back from the newest, `latest-4` among them, which no field takes.
_COUNTED_BACK = re.compile(r"^(?:latest-[1-9]\d*|[1-9]\d* years? before latest)$")


def year_of(text: str, *, latest: int | None) -> int | None:
    """The year a draft states as `2019`, `latest` or `5 years before latest`, `latest`
    being the newest year there is; `None` where `text` states none, or names the newest with
    `latest` unknown."""
    if text.isdigit():
        return int(text)
    if (match := LATEST.match(text)) is not None and latest is not None:
        return latest - int(match.group(1) or 0)
    return None


def before_latest(years: int) -> str:
    """The year `years` before the newest, as a draft states it."""
    if years == 0:
        return "latest"
    return f"{years} year{'' if years == 1 else 's'} before latest"


def inputs(step: Step) -> list[str]:
    return [ref for ref in (step.of, step.with_, step.per) if ref is not None]


def asks_served(draft: Draft) -> dict[str, tuple[int, ...]]:
    """The asks each step of `draft` serves, by step id: those it answers, and those of
    every step that reads its result."""
    serves: dict[str, set[int]] = {}
    for step in reversed(draft.steps):
        asks = serves.setdefault(step.id, set())
        asks.update(step.ask)
        for ref in inputs(step):
            serves.setdefault(ref, set()).update(asks)
    return {step_id: tuple(sorted(asks)) for step_id, asks in serves.items()}


def check(draft: Draft) -> dict[str, Step]:
    """The steps by id, or `DraftError` naming every structural problem. A step reads
    only steps before it, so a draft holds no cycle."""
    problems: list[Problem] = []
    steps: dict[str, Step] = {}
    for step in draft.steps:
        if step.id in steps:
            problems.append(Problem(step.id, "id", "duplicate_id", "give each step its own id"))
        problems += _field_problems(step)
        problems += [
            Problem(step.id, "of", "unknown_step", f"no earlier step {ref!r}")
            for ref in inputs(step)
            if ref not in steps
        ]
        steps[step.id] = step
    if problems:
        raise DraftError(problems)
    return steps


def _field_problems(step: Step) -> list[Problem]:
    """The fields `step` sets that its op does not take, lacks, or sets to a value it refuses."""
    allowed = _OP_FIELDS[step.op] | {"id", "op", "ask", "picked"}
    problems = [
        Problem(step.id, name.rstrip("_"), "field_not_taken", f"{step.op} takes no {name}")
        for name in Step.model_fields
        if name not in allowed and getattr(step, name) != STEP_DEFAULTS[name]
    ]
    problems += [
        Problem(step.id, name.rstrip("_"), "field_missing", f"{step.op} needs {name}")
        for name in _REQUIRED.get(step.op, ())
        if getattr(step, name) in (None, ())
    ]
    if step.op is Op.READ and step.spec is None and step.measure is None:
        problems.append(Problem(step.id, "spec", "field_missing", "read a spec or a measure"))
    if "last" in allowed:
        problems += _counted_years(step)
    picked = step.picked or Picked()
    problems += [
        Problem(step.id, "picked", "field_not_taken", f"{step.op} takes no picked {name}")
        for name, ops in PICK_OPS.items()
        if getattr(picked, name) is not None and step.op not in ops
    ]
    if step.op is Op.SHARE_OF and step.over not in (None, NO_PARTY, *PARTY_ROLES):
        options = ", ".join((*PARTY_ROLES, NO_PARTY))
        problems.append(Problem(step.id, "over", "bad_value", f"over takes {options}"))
    if step.how is not None and step.how not in _HOW.get(step.op, ()):
        options = ", ".join(_HOW.get(step.op, ())) or "none"
        problems.append(Problem(step.id, "how", "bad_value", f"how takes {options}"))
    if step.without and step.how not in (None, "sum"):
        problems.append(Problem(step.id, "without", "bad_value", "only how=sum leaves members out"))
    problems += [
        Problem(step.id, "keep", "bad_value", f"{item!r} is no number; keep '>1e9' or 'year>=2020'")
        for item in step.keep
        if (match := THRESHOLD.match(item)) is not None and threshold_value(match) is None
    ]
    return problems


def _counted_years(step: Step) -> list[Problem]:
    """The problem of a read or a ranking that states its latest years other than by
    `last` alone: a first year counted back to run to the newest, which can hold one year
    more or fewer than the question names, or `last` beside `from` or `to`."""
    if step.last is not None:
        if step.from_ is None and step.to is None:
            return []
        say = "last states the years alone; leave out from and to"
        return [Problem(step.id, "last", "bad_value", say)]
    if _COUNTED_BACK.match(step.from_ or "") is None or step.to not in (None, "latest"):
        return []
    say = (
        "state last, the number of years the question names, and leave out from and to: "
        "last 5 is the latest five years"
    )
    return [Problem(step.id, "from", "bad_year", say)]


def share_over(step: Step) -> dict[str, list[str]]:
    """The `over` a share_of `step` lowers to: none where it states none, an empty one for
    `NO_PARTY`, else its one party."""
    if step.over is None:
        return {}
    return {"over": [] if step.over == NO_PARTY else [step.over]}


def threshold_value(match: re.Match[str]) -> int | float | None:
    """The number a `keep` threshold states: a year for a `year` one, else a finite
    value; `None` where it states none."""
    years, _, text = match.groups()
    try:
        value = int(text) if years else float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None
