"""A draft program, and its lowering to the `propose_plan` arguments the server admits.

A draft is a flat list of steps in the shared op vocabulary: `read`, `aggregate`,
`top_n`, `share_of_total`, `share_of`, `change_over`, `compare`, `join` and
`filter`, plus the asks it declines. The model writes which reading each read uses
(or the measure and parties when no reading fits), the ops, the side an op runs
over, years only where the question names them, and which ask each step answers.

`lower(draft, readings)` writes everything else, as a pure function of the draft and
what the turn already holds (`Readings`): the question, `answer_mode`, every
`Decision` and the `decision_ids` citing it, `answered`; for a pinned read its
parties, open sides, measure, period, open end and unit, from the reading's spec
block; rank `among` and `reduction`, the year a ranking reads, a growth window, the
place-level filter before a step over every country, the sector breakdown a
by-sector step needs, a share's `whole_of` total and its pooled denominator, and
the keys of a per-entity quotient. Its result is a `submission.service.Proposal`,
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

import dataclasses
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, cast

from common.canonical import canonical_digest
from common.reading.lists import joined
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

from harness.agents.planner.call import (
    CallSession,
    PlannerCall,
    combination_picks,
    elected_spec_ids,
)
from harness.agents.planner.call import Step as SessionStep
from harness.agents.planner.reads.reading_pins import HeldReadings, pin_sources
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.held import held_units
from harness.agents.planner.submit.pins import COMBINE_OPTION, statement
from harness.graph.state import ORCHESTRATOR_BRIEF_KEY
from harness.pipeline.contracts import reading_facts, resolver_digest
from harness.pipeline.evidence.entities import named_members
from harness.pipeline.prices import PRICES_SLOT_PREFIX, USER_PRICES_SLOT_PREFIXES
from harness.pipeline.results import ProblemCode
from harness.pipeline.stated_scope import StatedOption, stated_scope_record, stated_uncompiled
from harness.plan.checks.references import AnswerMode
from harness.plan.model.plan import Plan, authored
from harness.plan.model.requirements import (
    DatasetRequirement,
    EvidenceRequirement,
    UnsupportedOperation,
    answer_mode_of,
    inputs_of,
)
from harness.plan.search.envelope import readable_source
from harness.plan.search.scope_choices import PROVIDER_AXIS, part_scope
from harness.plan.state.plan_slots import (
    PLAN_STATE_KEY,
    alignments,
    load_asks,
    load_asks_across_years,
    windowed_origins,
)
from harness.plan.terms.workflow import SelectedSource
from harness.turn_records import SearchReading, named_spec_ids

__all__ = [
    "PICKED_FIXES",
    "PICK_OPS",
    "PROGRAM_STATE_KEY",
    "Ask",
    "Declined",
    "Draft",
    "DraftError",
    "InexpressibleError",
    "Lowered",
    "Op",
    "Party",
    "Picked",
    "Reading",
    "Readings",
    "Site",
    "Step",
    "Unit",
    "drop_program",
    "edited",
    "load_program",
    "lower",
    "lowered",
    "picked_candidates",
    "prices_sites",
    "program_key",
    "project",
    "raw_steps",
    "repinned_program",
    "store_program",
    "unpinned_read",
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


class Unit(_Model):
    """The currency and price basis an unpinned read is stated in."""

    currency: str = Field(pattern=r"^[A-Z]{3}$")
    prices: str = Field(pattern=r"^(current|constant)$")
    base_year: int | None = None


class Picked(_Model):
    """The options the user picked on the plan card for what the server writes on a
    step: `n`, how many a ranking keeps; `years`, whether the years of a step whose
    asks are marked across years are summed or averaged; and `scope`, whether each
    member's share divides by the total over every member or by its own. The server
    writes it (`project`) and carries it from one draft to the next
    (`planner.minimal.agent.carried_picks`)."""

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
    how: str | None = None
    change: str | None = None
    keep: tuple[str, ...] = ()
    per_period: bool = False
    unit: Unit | None = None
    code: str | None = None
    source: str | None = None
    picked: Picked | None = None

    @field_validator("ask", mode="before")
    @classmethod
    def _one_ask_or_several(cls, value: Any) -> Any:
        return (value,) if isinstance(value, int) else value

    @field_validator("how", mode="before")
    @classmethod
    def _how_in_plain_words(cls, value: Any) -> Any:
        """`average`, `total` and `smallest` as the values they name."""
        return _HOW_WORDS.get(value, value) if isinstance(value, str) else value


# Plain words for a reduction, as an op's `how` takes them.
_HOW_WORDS = {"average": "mean", "total": "sum", "smallest": "lowest"}


# The read fields a reading supplies, so a read naming a spec states none of them.
_READING_FIELDS = ("measure", "who", "across", "unit", "code", "source")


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
    """One ask the brief lists, and whether it puts several years to one figure."""

    text: str
    across_years: bool = False


@dataclass(frozen=True)
class Reading:
    """What lowering reads of one search reading: its spec id, the words it was
    searched by, the years it holds and whether its window runs to the newest data,
    and, from its spec block, the parties it names, the sides it holds open and its unit."""

    spec_id: str
    text: str | None = None
    window: tuple[int, int] | None = None
    open_end: bool = False
    parties: tuple[Party, ...] = ()
    across: tuple[str, ...] = ()
    unit: Mapping[str, Any] | None = None
    providers: ProviderChoice | None = None
    # Whether the spec block leaves a summable CRS purpose unbound, so the reading
    # can be broken down by sector, and the sectors its block lists for that
    # breakdown, by label: possibly not every sector, since a block may cut the list.
    sector: bool = False
    sectors: tuple[str, ...] = ()
    # The source the spec block states (`harness.plan.search.envelope.readable_source`), which
    # resolves a read's party names to graph refs, and the party word of each of its
    # role columns.
    source: SelectedSource | None = None
    words: Mapping[str, str] = field(default_factory=dict)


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


def session_steps(state: Mapping[str, Any]) -> tuple[SessionStep, ...]:
    """The steps of its session a draft entry's `state` holds, each numbered by its
    place among them (`SessionStep.record`): the clock the plan on record's
    `planner.call.PLAN_READ_STATE_KEY` is read on in a draft session."""
    return tuple(
        SessionStep(
            kind=held["kind"],
            call_id=held.get("call_id"),
            args=held.get("args"),
            body=held.get("body") or {},
            name=held.get("name"),
            record=index,
        )
        for index, held in enumerate(state.get(SESSION_STEPS_KEY) or ())
    )


def note_step(state: dict[str, Any], step: SessionStep) -> None:
    """Add `step` to the steps of its session `state` holds."""
    held = {"kind": step.kind, "call_id": step.call_id, "args": step.args, "body": dict(step.body)}
    if step.name is not None:
        held["name"] = step.name
    state[SESSION_STEPS_KEY] = [*(state.get(SESSION_STEPS_KEY) or ()), held]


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
    (`planner.call.combination_picks`) off the steps `state` holds."""
    picks, _ = combination_picks(cast(PlannerCall, _SessionCall(session_steps(state))))
    return {
        f"{requirement_id}_combine": option
        for (requirement_id, _), option in picks.items()
        if option is not None
    }


def picked_candidates(state: Mapping[str, Any]) -> dict[str, str]:
    """Each candidate the user picked answering an ask, by spec id, with the label it
    was offered under, read as admission reads a pick (`planner.call.elected_spec_ids`)
    off the steps `state` holds."""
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


def user_units(state: Mapping[str, Any], plan: Plan | None = None) -> dict[str, dict[str, Any]]:
    """The unit admission holds a read of each part the user chose prices for to, by
    the part's spec id, as admission's own function reads it
    (`submission.service.held_units`): over the steps `state` holds, against `plan`,
    the plan admission reads the draft against, as the planner states it
    (`submission.service.statement`). A part whose prices only another series serves,
    or that no series shown serves, has none: its read keeps its reading's unit, and
    admission says what it needs."""
    if plan is not None:
        state = {**state, PLAN_STATE_KEY: plan.model_dump_json()}
    session = cast(Any, state)
    view = CallSession(cast(PlannerCall, _SessionCall(session_steps(state), state)))
    previous = (
        statement(plan, to_origin=windowed_origins(session), alignments=alignments(session))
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


def _picked_reading(spec_id: str, label: str, block: Mapping[str, Any]) -> SearchReading:
    """The reading of `block`, the candidate `spec_id` the user picked, as a search
    stores a definite part's (`harness.graph.state.store_search`): its years the
    window Search's block states, its measure the label it was offered under."""
    digest = resolver_digest({"parts": [{"status": "definite", "spec": dict(block)}]})
    (part, *_) = digest["part_digests"]
    stored = {k: v for k, v in part.items() if k not in ("spec_block", "candidate_blocks")}
    return SearchReading.from_part(
        {**stored, "spec_id": spec_id, "variable": label, **reading_facts(block)}
    )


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
        each read from the block a pin of it reads (`harness.reading_pins.pin_sources`):
        an earlier turn's from the block its own turn stored. A candidate the user picked
        answering an ask is a reading of its own block (`picked_candidates`). The user's
        combination picks among the entry's own steps (`combine_picks`) come with
        `picks` over them. The units of the parts the user chose prices for are read
        against `plan`, else the plan `state` holds (`user_units`). `held` are the
        readings `state` holds as the entry's preparation took them
        (`harness.reading_pins.HeldReadings`), read from `state` when not given."""
        session = dict(state)
        marked = set(load_asks_across_years(session))
        asks = tuple(
            Ask(text=text, across_years=number in marked)
            for number, text in enumerate(load_asks(session))
        )
        held = held if held is not None else HeldReadings.from_state(session)
        parsed = held.readings
        named = list(dict.fromkeys(i for reading in parsed for i in named_spec_ids(reading)))
        # Each spec block as a pin of it reads it: an earlier turn's reading the
        # block its own turn stored, through one index of the earlier turns,
        # any other this turn's.
        sources = pin_sources(session, held, named)
        earlier = held.blocks
        found: dict[str, Reading] = {}
        candidates: set[str] = set()
        for reading in parsed:
            if (spec_id := reading.spec_id) is not None:
                found[spec_id] = _reading(reading, sources[spec_id].spec_block(spec_id, earlier))
            candidates |= {c.spec_id for c in reading.candidates if c.spec_id}
        # A candidate the user picked is a reading of its own block.
        for spec_id, label in picked_candidates(session).items():
            source = sources.get(spec_id)
            block = source.spec_block(spec_id, earlier) if source is not None else None
            if spec_id not in found and block is not None:
                found[spec_id] = _reading(_picked_reading(spec_id, label, block), block)
        record = stated_scope_record(session)
        words = record.readings.get(record.words) if record is not None else None
        return cls(
            question=str(state.get(ORCHESTRATOR_BRIEF_KEY) or ""),
            asks=asks,
            readings=found,
            picks={**combine_picks(state), **(picks or {})},
            stated=words.stated if words is not None else None,
            uncompiled=frozenset(stated_uncompiled(session)),
            candidates=frozenset(candidates - set(found)),
            units=user_units(state, plan),
        )


# The party words for each side of a flow, by the kind of flow a spec block reads.
_AID_WORDS = {"origin": "donor", "destination": "recipient"}
_DEBT_WORDS = {"origin": "creditor", "destination": "debtor"}


def _reading(reading: SearchReading, block: Mapping[str, Any] | None) -> Reading:
    """What lowering reads of `reading` and its spec block."""
    window = None if reading.window is None else (reading.window.start, reading.window.end)
    if block is None:
        return Reading(spec_id=str(reading.spec_id), text=reading.text, window=window)
    identity = (block.get("definition") or {}).get("identity") or {}
    resolved = block.get("resolved") or {}
    requested = identity.get("requested_window") or {}
    words = _party_words(resolved)
    return Reading(
        spec_id=str(reading.spec_id),
        text=reading.text,
        window=window,
        open_end=requested.get("kind") == "range" and requested.get("end_year") is None,
        parties=_block_parties(resolved, words),
        across=_open_sides(reading, words),
        unit=_block_unit(resolved),
        providers=_provider_choice(str(reading.spec_id), block),
        sector=_sector_open(resolved),
        sectors=_sector_labels(resolved),
        source=readable_source(block),
        words=words,
    )


# The column of the place a measure is about, and the `across` word that reads it
# member by member: a read across it reads countries only, through the place-level
# filter lowering puts after it (`_finish_read`).
_PLACE_COLUMN = "observationAbout"
_PLACE_WORD = "country"


def _open_sides(reading: SearchReading, words: Mapping[str, str]) -> tuple[str, ...]:
    """The party word of each axis `reading` holds open: a flow side by `words`, and the
    place axis, where the reading names no place, as `country`. A place axis holding one
    place, such as the one member `Earth` for a worldwide total, is that place alone and
    open on no side. One Search did not count stays `country`, which the compiler
    refuses by name, since it cannot show the axis holds every country
    (`compiler.evidence.open_axes_for`)."""
    sides = {**words, _PLACE_COLUMN: _PLACE_WORD}
    return tuple(
        sides[axis.column]
        for axis in reading.open_axes
        if axis.column in sides and (axis.column != _PLACE_COLUMN or axis.members != 1)
    )


# The property a CRS block's sector codes are read on.
_SECTOR_PROPERTY = "crsPurpose"


def _sector_open(resolved: Mapping[str, Any]) -> bool:
    """Whether `resolved` holds the CRS purpose as a summable slot it binds to no code."""
    return any(
        ((slot.get("key") or {}).get("property") or {}).get("ref") == _SECTOR_PROPERTY
        and slot.get("summable") is True
        and (slot.get("binding") or {}).get("kind") == "unbound"
        for slot in resolved.get("slots") or ()
    )


def _sector_labels(resolved: Mapping[str, Any]) -> tuple[str, ...]:
    """The label of each CRS purpose `resolved` lists as an option of its sector slot."""
    return tuple(
        str(label)
        for slot in resolved.get("slot_options") or ()
        if ((slot.get("key") or {}).get("property") or {}).get("ref") == _SECTOR_PROPERTY
        for option in slot.get("options") or ()
        if (label := ((option.get("value") or {}).get("ref") or {}).get("label"))
    )


def _provider_choice(spec_id: str, block: Mapping[str, Any]) -> ProviderChoice | None:
    """The provider choice `block` carries, `None` where it carries none."""
    scope = part_scope(spec_id, block)
    choice = next(
        (choice for choice in (scope.choices if scope else ()) if choice.axis == PROVIDER_AXIS),
        None,
    )
    if choice is None:
        return None
    return ProviderChoice(
        active=choice.active,
        options=tuple(
            ProviderOption(
                option_id=option.option_id,
                scope=option.provider_scope,
                available=option.availability.status != "unavailable",
            )
            for option in choice.options
        ),
    )


def _party_words(resolved: Mapping[str, Any]) -> dict[str, str]:
    """The party word for each flow column: creditor and debtor for a block whose
    slots are a debt table's, else donor and recipient. The block decides, since the
    words a search was asked by can name aid roles for a debt measure."""
    slots = ((resolved.get("shape") or {}).get("slot_keys")) or ()
    debt = any(str((slot.get("property") or {}).get("ref", "")).startswith("ids") for slot in slots)
    return dict(_DEBT_WORDS if debt else _AID_WORDS)


def _block_parties(resolved: Mapping[str, Any], words: Mapping[str, str]) -> tuple[Party, ...]:
    """The parties a spec block names: a named set once by its label, with `members`
    when the block lists its members rather than its total, else each entity by label.
    A place a measure is about takes no role."""
    groups: Mapping[str, Any] = resolved.get("entity_groups") or {}
    parties: list[Party] = []
    grouped: set[str] = set()
    for entity in resolved.get("entities") or ():
        column = entity.get("role")
        role = words.get(column) if column else None
        if column in groups:
            if column not in grouped:
                group = groups[column]
                grouped.add(column)
                parties.append(
                    Party(name=group["label"], role=role, members=group.get("total") is None)
                )
            continue
        parties.append(Party(name=entity["label"], role=role))
    return tuple(parties)


def _block_unit(resolved: Mapping[str, Any]) -> dict[str, Any] | None:
    """The unit a spec block states: its currency, when the block also states the
    series are in current prices. A block's currency alone says nothing of the price
    basis (a DAC table in constant prices still reads `USD` and `Nominal`), so a
    block that states no prices gives no unit."""
    unit = (resolved.get("facets") or {}).get("unit") or {}
    currency = unit.get("currency")
    if not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency):
        return None
    if list(unit.get("stated_prices") or ()) != ["current"]:
        return None
    return {"currency": currency, "prices": "current"}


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
    Op.READ: frozenset({"spec", "from_", "to", *_READING_FIELDS}),
    Op.AGGREGATE: frozenset({"of", "by", "over", "how"}),
    Op.TOP_N: frozenset({"of", "by", "n", "from_", "to", "how", "per_period"}),
    Op.SHARE_OF_TOTAL: frozenset({"of", "over"}),
    Op.SHARE_OF: frozenset({"of", "per", "how"}),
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
    Op.AGGREGATE: ("sum", "mean", "max"),
    Op.TOP_N: ("largest", "lowest"),
    Op.SHARE_OF: ("share", "ratio"),
    Op.COMPARE: ("difference", "sum"),
}
_STEP_DEFAULTS = {name: info.default for name, info in Step.model_fields.items()}
# The codes a decline takes. A decline whose `why` is a reason in words declines as
# `no_operation_covers`, and admission judges whether it is earned.
_DECLINE_CODES = frozenset(code.value for code in UnsupportedOperation)

# The rank limit the server applies when a top_n states none, and the options its
# decision shows.
DEFAULT_TOP_N = 10
_TOP_N_OPTIONS = ("5", "10")
_SECTOR = "sector"
_YEARS = "years"
_COUNTRY_LEVEL = "Country"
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
_PLACE_LEVEL_WORDS = {level.lower(): level for level in _PLACE_LEVELS}
_VALUE_OPS = {">": "gt", ">=": "gte", "<": "lt", "<=": "lte", "=": "eq", "!=": "ne"}
_THRESHOLD = re.compile(r"^(year\s*)?(>=|<=|!=|>|<|=)\s*(-?[\d.eE+]+)$")
_LATEST = re.compile(r"^latest(?:-(\d+))?$")


def _inputs(step: Step) -> list[str]:
    return [ref for ref in (step.of, step.with_, step.per) if ref is not None]


def _check(draft: Draft) -> dict[str, Step]:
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
            for ref in _inputs(step)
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
        if name not in allowed and getattr(step, name) != _STEP_DEFAULTS[name]
    ]
    problems += [
        Problem(step.id, name.rstrip("_"), "field_missing", f"{step.op} needs {name}")
        for name in _REQUIRED.get(step.op, ())
        if getattr(step, name) in (None, ())
    ]
    if step.op is Op.READ and step.spec is None and step.measure is None:
        problems.append(Problem(step.id, "spec", "field_missing", "read a spec or a measure"))
    picked = step.picked or Picked()
    problems += [
        Problem(step.id, "picked", "field_not_taken", f"{step.op} takes no picked {name}")
        for name, ops in PICK_OPS.items()
        if getattr(picked, name) is not None and step.op not in ops
    ]
    if step.how is not None and step.how not in _HOW.get(step.op, ()):
        options = ", ".join(_HOW.get(step.op, ())) or "none"
        problems.append(Problem(step.id, "how", "bad_value", f"how takes {options}"))
    problems += [
        Problem(step.id, "keep", "bad_value", f"{item!r} is no number; keep '>1e9' or 'year>=2020'")
        for item in step.keep
        if (match := _THRESHOLD.match(item)) is not None and _threshold_value(match) is None
    ]
    return problems


def _threshold_value(match: re.Match[str]) -> int | float | None:
    """The number a `keep` threshold states: a year for a `year` one, else a finite
    value; `None` where it states none."""
    years, _, text = match.groups()
    try:
        value = int(text) if years else float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


@dataclass
class _Lowering:
    """The state one `lower` call builds: the draft, what it reads, and the requirements so far."""

    draft: Draft
    readings: Readings
    steps: dict[str, Step]
    consumers: dict[str, list[Step]]
    requirements: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    periods: dict[str, tuple[int, int]] = field(default_factory=dict)
    latest: dict[str, int] = field(default_factory=dict)
    problems: list[Problem] = field(default_factory=list)
    # The parties and open sides each read was lowered with, the reading's for a pinned one.
    parties: dict[str, tuple[Party, ...]] = field(default_factory=dict)
    across: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # The reads lowered with a period that runs to the newest data.
    open_reads: set[str] = field(default_factory=set)
    # The place-level filter the server put after each read over every country, by read.
    countries: dict[str, str] = field(default_factory=dict)
    # The requirement that answers a step's asks in its place: the total the server
    # adds after a step left spanning the years an ask puts to one figure.
    outputs: dict[str, str] = field(default_factory=dict)
    # Each decision slot lowering wrote, with the step a card switch of it edits.
    sites: dict[str, Site] = field(default_factory=dict)
    # The fields of `Step.picked` lowering used, as (step id, field).
    used: set[tuple[str, str]] = field(default_factory=set)
    # The share steps lowered as a share of one total, which hold no picked scope.
    one_total: set[str] = field(default_factory=set)

    def reads_of(self, step_id: str) -> list[Step]:
        """The read steps `step_id`'s result rests on, in draft order."""
        step = self.steps[step_id]
        if step.op is Op.READ:
            return [step]
        found: list[Step] = []
        for ref in _inputs(step):
            found += [read for read in self.reads_of(ref) if read not in found]
        return found

    def asks_reached(self, step: Step) -> set[int]:
        """The asks `step` answers, and those of every step reading its result."""
        asks = set(step.ask)
        for consumer in self.consumers.get(step.id, ()):
            asks |= self.asks_reached(consumer)
        return asks

    def marked(self, asks: Iterable[int]) -> bool:
        """Whether every ask in `asks` is marked across years, and there is one."""
        asks = list(asks)
        known = self.readings.asks
        return bool(asks) and all(n < len(known) and known[n].across_years for n in asks)

    def year(self, text: str, step: Step, field_name: str, *, latest: int | None) -> int | None:
        """A year as a draft states it: `2019`, `latest` or `latest-5`."""
        if (year := year_of(text, latest=latest)) is not None:
            return year
        self.problems.append(
            Problem(step.id, field_name, "bad_year", "state a year, 'latest' or 'latest-N'")
        )
        return None


def year_of(text: str, *, latest: int | None) -> int | None:
    """The year a draft states as `2019`, `latest` or `latest-5`, `latest` being the
    newest year there is; `None` where `text` states none, or names the newest with
    `latest` unknown."""
    if text.isdigit():
        return int(text)
    if (match := _LATEST.match(text)) is not None and latest is not None:
        return latest - int(match.group(1) or 0)
    return None


# How a card switch of a decision slot edits the program it was lowered from: set the
# step's picked count (`n`), sum or mean of years (`years`) or share denominator
# (`scope`); take a sum out, its two inputs answering its asks (`separate`); or leave
# the program as it is and lower it again on the user's prices (`prices`).
type Edit = Literal["n", "years", "scope", "separate", "prices"]


@dataclass(frozen=True)
class Site:
    """Where a card switch of one decision slot lands on a program: the `edit` and
    the steps it applies to, the one step lowering wrote the slot for, or for a
    part's prices each read citing it."""

    edit: Edit
    steps: tuple[str, ...]


@dataclass(frozen=True)
class Lowered:
    """A draft's lowering: the `propose_plan` arguments, and the site of each decision
    slot lowering wrote (`Site`)."""

    proposal: Proposal
    sites: Mapping[str, Site]


def lower(draft: Draft, readings: Readings) -> Proposal:
    """The `propose_plan` arguments `draft` stands for, given what the turn holds
    (`lowered`)."""
    return lowered(draft, readings).proposal


def lowered(draft: Draft, readings: Readings) -> Lowered:
    """The `propose_plan` arguments `draft` stands for, given what the turn holds, and
    the site of each decision slot they hold.

    Pure: the same draft and readings give the same proposal. Raises `DraftError`
    with every problem found when the draft cannot be lowered. A field of a step's
    `picked` that lowering left unused is a `picked_not_used` problem, whose fix is the
    step without it, so every dropped pick is said.

    An ask in `draft.removed_asks` goes in the proposal's `removed_asks`, and the
    steps that answered only removed asks, with the steps only they read, are left out.
    """
    state = _lowering(draft, readings)
    draft, consumers = state.draft, state.consumers
    if not state.problems:
        state.problems += _picks_not_used(state)
    if state.problems:
        raise DraftError(state.problems)
    answered: dict[int, list[str]] = {}
    for step in draft.steps:
        for ask in step.ask:
            # A read over every country answers through the place-level filter after it.
            answered.setdefault(ask, []).append(
                state.outputs.get(step.id) or _input_id(state, step.id)
            )
    read_ids = {step.id for step in draft.steps if step.op is Op.READ}
    computed = all(consumers.get(read) or read in state.outputs for read in read_ids)
    proposal = Proposal(
        question=readings.question,
        answer_mode=AnswerMode.COMPUTED if computed else AnswerMode.SERIES,
        decisions=tuple(state.decisions),
        evidence_requirements=tuple(state.requirements),
        answered=tuple(
            {"ask": ask, "outputs": outputs} for ask, outputs in sorted(answered.items())
        ),
        declined=tuple(
            {
                "ask": readings.asks[d.ask].text if d.ask < len(readings.asks) else str(d.ask),
                "code": d.why
                if d.why in _DECLINE_CODES
                else UnsupportedOperation.NO_OPERATION_COVERS,
                "ask_ref": d.ask,
            }
            for d in draft.declined
        ),
        removed_asks=tuple(sorted(set(draft.removed_asks))),
    )
    return Lowered(proposal=proposal, sites=dict(state.sites))


def _lowering(draft: Draft, readings: Readings) -> _Lowering:
    """Every step of `draft` lowered on `readings`, with the problems found, which
    `lowered` raises."""
    _check(draft)
    uncovered = _declines_cover(draft, readings)
    draft = _without_removed(draft)
    steps = _check(draft)
    consumers: dict[str, list[Step]] = {}
    for step in draft.steps:
        for ref in dict.fromkeys(_inputs(step)):
            consumers.setdefault(ref, []).append(step)
    state = _Lowering(draft=draft, readings=readings, steps=steps, consumers=consumers)
    state.problems += uncovered
    for step in draft.steps:
        _lower_step(state, step)
    for step in draft.steps:
        _sum_marked_years(state, step)
    return state


def _declines_cover(draft: Draft, readings: Readings) -> list[Problem]:
    """A `field_missing` problem on `declined` for a draft with no steps that leaves
    an ask the brief lists neither declined nor removed: no step answers it, and a
    plan of declines alone ends the entry."""
    if draft.steps:
        return []
    covered = {decline.ask for decline in draft.declined} | set(draft.removed_asks)
    left = [str(ask) for ask in range(len(readings.asks)) if ask not in covered]
    if not left:
        return []
    return [
        Problem(
            "",
            "declined",
            "field_missing",
            f"no step answers ask {', '.join(left)}: send the steps that answer it, or "
            "decline it too",
        )
    ]


def shares_of_one_total(draft: Draft, readings: Readings) -> frozenset[str]:
    """The ids of the share steps of `draft` that lowering on `readings` makes a share
    of one total, which hold no picked share denominator (`_scope_not_taken`); empty
    where the draft is malformed, whose problems lowering reports."""
    try:
        return frozenset(_lowering(draft, readings).one_total)
    except DraftError:
        return frozenset()


# The picks of `Picked`, by field, in words for a problem naming one.
_PICK_NAMES = {"n": "count", "years": "sum or mean of the years", "scope": "share denominator"}


def _picks_not_used(state: _Lowering) -> list[Problem]:
    """A `picked_not_used` problem for each field of a step's `picked` lowering left
    unused, as on a step whose asks the draft marks across years nowhere or whose
    span is one year: the fix is the step without it."""
    problems: list[Problem] = []
    for step in state.draft.steps:
        picked = step.picked
        if picked is None:
            continue
        unused = [
            name
            for name in PICK_OPS
            if getattr(picked, name) is not None and (step.id, name) not in state.used
        ]
        if not unused:
            continue
        kept = picked.model_copy(update=dict.fromkeys(unused))
        fixed = step.model_copy(update={"picked": kept if kept != Picked() else None}).model_dump(
            mode="json", by_alias=True, exclude_defaults=True
        )
        problems.append(
            Problem(
                step.id,
                "picked",
                "picked_not_used",
                f"the user's pick of the {', '.join(_PICK_NAMES[name] for name in unused)} "
                f"applies to nothing {step.id} writes",
                fix=(fixed,),
            )
        )
    return problems


def _without_removed(draft: Draft) -> Draft:
    """`draft` without the steps that answer only asks the user's change removed, nor
    the steps only those read, and with the removed asks struck from every step left.
    A step a kept step reads is kept, whatever asks it answered."""
    removed = set(draft.removed_asks)
    if not removed:
        return draft
    consumers: dict[str, list[str]] = {}
    for step in draft.steps:
        for ref in dict.fromkeys(_inputs(step)):
            consumers.setdefault(ref, []).append(step.id)
    dropped: set[str] = set()
    for step in reversed(draft.steps):
        readers = consumers.get(step.id, [])
        unread = all(reader in dropped for reader in readers)
        if (set(step.ask) <= removed if step.ask else readers) and unread:
            dropped.add(step.id)
    return draft.model_copy(
        update={
            "steps": tuple(
                step.model_copy(update={"ask": tuple(a for a in step.ask if a not in removed)})
                for step in draft.steps
                if step.id not in dropped
            )
        }
    )


def _lower_step(state: _Lowering, step: Step) -> None:
    match step.op:
        case Op.READ:
            _lower_read(state, step)
        case Op.AGGREGATE:
            _lower_aggregate(state, step)
        case Op.TOP_N:
            _lower_top_n(state, step)
        case Op.SHARE_OF_TOTAL:
            _lower_share_of_total(state, step)
        case Op.SHARE_OF:
            _lower_share_of(state, step)
        case Op.CHANGE_OVER:
            _lower_change_over(state, step)
        case Op.COMPARE:
            _lower_compare(state, step)
        case Op.JOIN:
            assert step.of is not None
            assert step.with_ is not None
            _add(
                state,
                step,
                {
                    "kind": "join",
                    "left_id": _input_id(state, step.of),
                    "right_id": _input_id(state, step.with_),
                },
            )
        case Op.FILTER:
            _lower_filter(state, step)


def _add(state: _Lowering, step: Step, body: dict[str, Any], *, id_: str | None = None) -> None:
    step_id = id_ or step.id
    state.requirements.append({"kind": body.pop("kind"), "id": step_id, **body})
    if step_id not in state.periods:
        source = step.of if step.op is not Op.READ else None
        if source is not None and source in state.periods:
            state.periods[step_id] = state.periods[source]
            state.latest[step_id] = state.latest[source]


def _derived_breakdown(state: _Lowering, read: Step) -> str | None:
    """The breakdown a read gets: by sector when it reads sector member by member, or
    a step over it groups, ranks or takes shares by sector."""
    if _SECTOR in read.across:
        return _SECTOR
    for consumer in state.consumers.get(read.id, ()):
        if consumer.op in (Op.AGGREGATE, Op.TOP_N) and consumer.by == _SECTOR:
            return _SECTOR
        if consumer.op is Op.SHARE_OF_TOTAL and consumer.over == _SECTOR:
            return _SECTOR
    return None


def _lower_read(state: _Lowering, step: Step) -> None:
    if step.spec is not None:
        _lower_pinned_read(state, step)
        return
    if step.from_ is None or step.to is None:
        state.problems.append(
            Problem(
                step.id, "from", "years_unknown", "state from and to for a read with no reading"
            )
        )
        return
    if not step.who and not [side for side in step.across if side != _SECTOR]:
        # A dataset requirement names an entity or states its parties in `across`, and
        # sector is no party (`unpinned_read`).
        state.problems.append(
            Problem(
                step.id,
                "who",
                "field_missing",
                "a read of a measure names who it is about, or in across the sides it "
                "reads member by member",
            )
        )
        return
    start = state.year(step.from_, step, "from", latest=None)
    end = state.year(step.to, step, "to", latest=None)
    if start is None or end is None or step.measure is None:
        return
    body = unpinned_read(step, (start, end))
    sides = tuple(body.get("across", ()))
    _finish_read(state, step, body, parties=step.who, across=sides, span=(start, end))


def unpinned_read(step: Step, span: tuple[int, int]) -> dict[str, Any]:
    """The dataset requirement a read no reading serves lowers to over `span`, before
    any filter after it: its measure, parties, sides, series code, publisher and unit."""
    body: dict[str, Any] = {
        "kind": "dataset",
        "id": step.id,
        "measure": step.measure,
        "entities": [_party(party) for party in step.who],
        "period": {"start": span[0], "end": span[1]},
    }
    # Sector is no party: read member by member, it is the read's breakdown.
    if sides := [side for side in step.across if side != _SECTOR]:
        body["across"] = sides
    if step.code is not None:
        body["source_code"] = step.code
    if step.source is not None:
        body["source"] = step.source
    if step.unit is not None:
        body["unit"] = step.unit.model_dump(exclude_none=True)
    return body


def _lower_pinned_read(state: _Lowering, step: Step) -> None:
    """A read of a reading: everything but its years, and those unless stated, from the reading."""
    stated = [name for name in _READING_FIELDS if getattr(step, name) != _STEP_DEFAULTS[name]]
    if stated:
        state.problems.append(_fields_not_taken(state, step, stated))
        return
    reading = state.readings.readings.get(str(step.spec))
    if reading is None:
        say = (
            f"{step.spec} is a candidate the user picks; ask them with ask_user, the "
            "part's candidates as its options"
            if step.spec in state.readings.candidates
            else "read a spec id the readings list"
        )
        state.problems.append(Problem(step.id, "spec", "unknown_spec", say))
        return
    window = reading.window or _stated_years(step)
    if window is None:
        # Search settled no years for the reading (`harness.pipeline.contracts.settled_window`),
        # such as a `latest` whose places hold different newest years: the read states its own.
        say = f"{step.spec} holds no settled years; state from and to as years"
        state.problems.append(Problem(step.id, "from", "window_unknown", say))
        return
    latest = window[1]
    start, end = window
    open_end = reading.open_end
    if step.from_ is not None:
        start = state.year(step.from_, step, "from", latest=latest)
    if step.to is not None:
        end = state.year(step.to, step, "to", latest=latest)
        open_end = step.to == "latest"
    if start is None or end is None:
        return
    body: dict[str, Any] = {
        "kind": "dataset",
        "measure": reading.text or step.spec,
        "entities": [_party(party) for party in reading.parties],
        "period": {"start": start, "end": end},
    }
    if open_end:
        body["period_end_open"] = True
    if reading.across:
        body["across"] = list(reading.across)
    body["source_spec_id"] = step.spec
    # The unit the user chose prices for, else the reading's: the server writes it,
    # and a draft states none.
    if (unit := state.readings.units.get(str(step.spec)) or reading.unit) is not None:
        body["unit"] = dict(unit)
    if (option := _stated_option(state, step, reading)) is not None:
        body["scope_options"] = [option]
    _finish_read(
        state, step, body, parties=reading.parties, across=reading.across, span=(start, end)
    )
    state.latest[step.id] = latest
    if open_end:
        state.open_reads.add(step.id)


def _stated_years(step: Step) -> tuple[int, int] | None:
    """The years a read states as whole years in both `from` and `to`, else `None`."""
    if step.from_ is None or step.to is None:
        return None
    start, end = year_of(step.from_, latest=None), year_of(step.to, latest=None)
    return (start, end) if start is not None and end is not None else None


def _fields_not_taken(state: _Lowering, step: Step, stated: Sequence[str]) -> Problem:
    """The problem of a read of a reading that states `stated`, which the reading
    fixes; its fix reads the reading as it stands, still pinned. Where `who` names a
    party the reading does not, the problem is `party_not_in_reading`, naming those
    parties: a filter keeps only the parties a read names (`_members_unnamed`), so the
    model adds a read naming them or declines the asks that need them, and the server
    applies no fix of it alone (`planner.minimal.agent._settled_alone`). Any other is
    `field_not_taken`, whose fix the server applies."""
    fixed = step.model_copy(update={name: _STEP_DEFAULTS[name] for name in stated})
    fix = (fixed.model_dump(mode="json", by_alias=True, exclude_defaults=True),)
    reading = state.readings.readings.get(str(step.spec))
    own = [party.name for party in reading.parties] if reading is not None else []
    names = [party.name for party in step.who if party.name not in own]
    if reading is not None and names:
        return Problem(
            step.id,
            "who",
            "party_not_in_reading",
            f"{step.spec} names {joined(own, oxford=False) if own else 'no party'}, not "
            f"{joined(names, oxford=False)}; a read of a reading takes its parties from it: read it "
            f"without {joined(list(stated), oxford=False)}, and add a read naming "
            f"{joined(names, oxford=False)}, or decline the asks that need them",
            fix=fix,
        )
    say = f"a read of a reading states no {', '.join(stated)}; the reading fixes them"
    return Problem(step.id, stated[0], "field_not_taken", say, fix=fix)


def _stated_option(state: _Lowering, step: Step, reading: Reading) -> str | None:
    """The provider option a pinned read declares: the one the user's words state,
    where the reading's provider choice offers it, other than unavailable or refused
    by Search for this pin. Words summing the bilateral and multilateral lines take the
    choice's option counting core contributions. A reading whose choice cannot count
    the stated option is a `stated_provider_dropped` problem naming those it offers;
    a reading with no provider choice declares none."""
    stated, choice = state.readings.stated, reading.providers
    if stated is None or choice is None:
        return None
    offered = [
        option
        for option in choice.options
        if option.available and (reading.spec_id, option.option_id) not in state.readings.uncompiled
    ]
    summing = [o for o in offered if stated.sums_providers and o.scope == "contributions"]
    named = summing or [o for o in offered if o.option_id == stated.option_id]
    if named:
        return named[0].option_id
    if stated.option_id == choice.active and not stated.sums_providers:
        return choice.active
    state.problems.append(
        Problem(
            step.id,
            "spec",
            "stated_provider_dropped",
            f"the user's words {stated.words!r} ask for {stated.option_id}, which this "
            "reading cannot count; read one that can, or decline the ask",
            fix=({"offered": [option.option_id for option in offered]},),
        )
    )
    return None


def _finish_read(
    state: _Lowering,
    step: Step,
    body: dict[str, Any],
    *,
    parties: tuple[Party, ...],
    across: tuple[str, ...],
    span: tuple[int, int],
) -> None:
    """Add a lowered read: the sector breakdown a by-sector step over it needs, and the
    place-level filter after a read over every country."""
    if _derived_breakdown(state, step) is not None:
        body["breakdown"] = {"dimension": _SECTOR, "level": 0}
        body["stat_vars"] = "separate"
    state.parties[step.id], state.across[step.id] = parties, across
    _add(state, step, body)
    state.periods[step.id] = span
    state.latest[step.id] = span[1]
    if "country" in across and not _country_filter_follows(state, step):
        countries = _free_id(state, f"{step.id}_countries")
        _add(
            state,
            step,
            {"kind": "filter", "input_id": step.id, "predicates": [_place_level()]},
            id_=countries,
        )
        state.countries[step.id] = countries
        state.periods[countries] = span
        state.latest[countries] = span[1]


def _country_filter_follows(state: _Lowering, read: Step) -> bool:
    """Whether the read's only reader is a filter, which takes the place level itself."""
    readers = state.consumers.get(read.id, [])
    return len(readers) == 1 and readers[0].op is Op.FILTER


def _place_level() -> dict[str, Any]:
    return {"kind": "place_level", "level": _COUNTRY_LEVEL}


def _is_place_level(predicate: Mapping[str, Any]) -> bool:
    """Whether `predicate` is the place-level filter to countries lowering writes
    (`_place_level`), as a stored plan states it, with its defaults filled in."""
    return (
        predicate.get("kind") == "place_level"
        and predicate.get("level") == _COUNTRY_LEVEL
        and predicate.get("role") is None
        and not predicate.get("strict")
    )


def _input_id(state: _Lowering, ref: str) -> str:
    """The requirement a step reads for draft step `ref`: the place-level filter the
    server put after a read over every country, else `ref`'s own."""
    return state.countries.get(ref, ref)


def _party(party: Party) -> dict[str, Any]:
    body: dict[str, Any] = {"name": party.name}
    if party.role is not None:
        body["role"] = party.role
    if party.members:
        body["members"] = True
    return body


def _collapses_years(state: _Lowering, step: Step) -> bool:
    """Whether an aggregate puts its years to one figure: stated with `over='years'`, or
    the nearest aggregate to asks that are all marked across years."""
    if step.over == _YEARS:
        return True
    if not state.marked(state.asks_reached(step)):
        return False
    return not any(
        _aggregates_downstream(state, consumer) for consumer in state.consumers.get(step.id, ())
    )


def _aggregates_downstream(state: _Lowering, step: Step) -> bool:
    """Whether `step` or a step reading its result reduces rows itself: an aggregate,
    or a ranking, which sums each entity's years first."""
    if step.op in (Op.AGGREGATE, Op.TOP_N):
        return True
    return any(
        _aggregates_downstream(state, consumer) for consumer in state.consumers.get(step.id, ())
    )


def _lower_aggregate(state: _Lowering, step: Step) -> None:
    assert step.of is not None
    group_by: list[str] = []
    collapses = _collapses_years(state, step)
    # A total over the years that answers an ask keeps its parties' labels.
    if (step.by is not None and step.by != _SECTOR) or (
        step.by is None and collapses and step.ask and _one_party_per_side(state, step.of)
    ):
        group_by.append("entity")
    if not collapses:
        group_by.append("period")
    if step.by == _SECTOR:
        group_by.append("breakdown")
    _add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": _input_id(state, step.of),
            "reduction": step.how or "sum",
            "group_by": group_by,
        },
    )
    if collapses:
        _one_span(state, step.id)


def _one_party_per_side(state: _Lowering, step_id: str) -> bool:
    """Whether every read under `step_id` names one party on each side it names, and
    none read member by member or broken down by sector. Grouping such a result by
    `entity` changes no figure and keeps the parties' labels on it."""
    reads = state.reads_of(step_id)
    if not _keeps_roles(state, step_id):
        return False
    for read in reads:
        parties = state.parties.get(read.id, ())
        roles = [party.role for party in parties]
        if (
            not parties
            or len(set(roles)) != len(roles)
            or any(party.members for party in parties)
            or _derived_breakdown(state, read) is not None
        ):
            return False
    return bool(reads)


def _keeps_roles(state: _Lowering, requirement_id: str) -> bool:
    """Whether the rows of `requirement_id` still carry their parties: no aggregate
    on the way from the reads summed them away by grouping without `entity`."""
    lowered = {r["id"]: r for r in state.requirements}
    pending = [requirement_id]
    while pending:
        requirement = lowered.get(pending.pop())
        if requirement is None:
            continue
        if requirement["kind"] == "aggregate" and "entity" not in requirement["group_by"]:
            return False
        pending += _requirement_inputs(requirement)
    return True


def _sum_marked_years(state: _Lowering, step: Step) -> None:
    """Total the years of a step whose asks are all marked across years and whose
    result still spans several: an aggregate summing each party's years, which
    answers those asks in the step's place, with the sum shown on the card as a
    default the user can change to an average, or the user's pick of the two
    (`Step.picked`). A ranking sums its own years, and a
    result over a side read member by member is left as it is: summing would also
    sum that side away."""
    if not step.ask or step.op is Op.TOP_N or not state.marked(step.ask):
        return
    span = state.periods.get(step.id)
    if span is None or span[0] == span[1]:
        return
    reads = state.reads_of(step.id)
    if any(state.across.get(read.id) for read in reads):
        return
    total = _free_id(state, f"{step.id}_total")
    slot = f"{total}_years"
    named = all(state.parties.get(read.id) for read in reads) and _keeps_roles(state, step.id)
    picked = step.picked.years if step.picked is not None else None
    if picked is not None:
        state.used.add((step.id, "years"))
    state.sites[slot] = Site("years", (step.id,))
    reduction = picked or "sum"
    state.decisions.append(
        _default_decision(
            slot,
            description="How the years are put to one figure.",
            options=["sum", "mean"],
            chosen=reduction,
            picked=picked,
            rationale="The ask puts several years to one figure and names no way.",
            fixes=[PICKED_FIXES["years"]],
        )
    )
    _add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": step.id,
            "reduction": reduction,
            "group_by": ["entity"] if named else [],
            "decision_ids": [slot],
        },
        id_=total,
    )
    _one_span(state, total)
    state.outputs[step.id] = total


def _default_decision(
    slot: str,
    *,
    description: str,
    options: list[str],
    chosen: str,
    picked: str | None,
    rationale: str,
    fixes: list[str],
) -> dict[str, Any]:
    """The decision under `slot` a value the program leaves to the server settles: the
    planner's default, or the option the user `picked` for it, which is theirs."""
    theirs = picked == chosen
    return {
        "slot": slot,
        "description": description,
        "options": options,
        "chosen": chosen,
        "resolved_by": "user" if theirs else "planner_default",
        "rationale": "The user picked it." if theirs else rationale,
        "fixes": fixes,
    }


def _free_id(state: _Lowering, wanted: str, *, also: Iterable[str] = ()) -> str:
    """`wanted`, or it with underscores after it, as no step or requirement is named,
    nor any of `also`, the ids a fix being built has given already."""
    taken = set(state.steps) | {r["id"] for r in state.requirements} | set(also)
    while wanted in taken:
        wanted += "_"
    return wanted


def _lower_top_n(state: _Lowering, step: Step) -> None:
    assert step.of is not None
    source = state.steps[step.of]
    span = state.periods.get(_input_id(state, step.of))
    latest = state.latest.get(_input_id(state, step.of))
    body: dict[str, Any] = {
        "kind": "rank",
        "input_id": _input_id(state, step.of),
        "direction": "lowest_first" if step.how == "lowest" else "highest_first",
        "among": "population",
    }
    marked = state.marked(step.ask)
    if step.by is not None:
        body["axis"] = _rank_axis(state, step.of, step.by)
    if step.by is not None or source.op is Op.AGGREGATE or marked:
        # Per-unit figures add up to no figure in their unit: a ranking of a quotient
        # takes each member's mean (`harness.plan.shapes.roles._rejects_summed_rate`).
        body["reduction"] = "mean" if _per_unit(state, body["input_id"]) else "sum"
    slot = f"{step.id}_n"
    if step.n is None:
        # A count the program leaves out is the server's default, or the user's pick on
        # the card (`Step.picked`); a count it states is a plan fact, the user's words.
        picked = str(step.picked.n) if step.picked is not None and step.picked.n else None
        if picked is not None:
            state.used.add((step.id, "n"))
        chosen = picked or str(DEFAULT_TOP_N)
        body["limit"] = int(chosen)
        state.sites[slot] = Site("n", (step.id,))
        state.decisions.append(
            _default_decision(
                slot,
                description="How many the ranking keeps.",
                options=list(dict.fromkeys([*_TOP_N_OPTIONS, chosen])),
                chosen=chosen,
                picked=picked,
                rationale="The question names no number.",
                fixes=[PICKED_FIXES["n"]],
            )
        )
        body["decision_ids"] = [slot]
    elif step.n > 0:
        body["limit"] = step.n
    if step.per_period:
        body["per_period"] = True
    # One rule for the years a ranking reads: those the question names (`from` alone
    # runs to the latest year, `to` alone is one year), else every year for an ask
    # marked across years or a per-period ranking, else the latest.
    # Over reads running to the newest data, a bound stated as `latest` or `latest-N`,
    # and the latest-year default, follow the newest data (`rolling`); over fixed reads
    # they stay the years they resolve to.
    start = end = None
    bounds: tuple[str | None, str | None] = (None, None)
    if step.from_ is not None or step.to is not None:
        bounds = (step.from_ or step.to, step.to or "latest")
        start = state.year(bounds[0] or "", step, "from", latest=latest)
        end = state.year(bounds[1] or "", step, "to", latest=latest)
    elif not step.per_period and not marked and span is not None and span[0] != span[1]:
        start = end = latest
        bounds = ("latest", "latest")
    if start is not None and end is not None:
        body["window_start"], body["window_end"] = start, end
        if _rests_on_open_reads(state, step.of) and (rolling := _rolling(*bounds)) is not None:
            body["rolling"] = rolling
    _add(state, step, body)


def _rank_axis(state: _Lowering, step_id: str, by: str) -> str:
    """The side a ranking over `step_id` runs on: `by`, or, where the reads under it
    carry no side of that name and exactly one side at all, that one, as a party
    read member by member or a place takes no word of its own in the draft."""
    sides: set[str] = set()
    for read in state.reads_of(step_id):
        sides |= {party.role or "country" for party in state.parties.get(read.id, ())}
        sides |= set(state.across.get(read.id, ()))
        if _derived_breakdown(state, read) is not None:
            sides.add(_SECTOR)
    if by in sides or len(sides) != 1:
        return by
    return sides.pop()


def _rests_on_open_reads(state: _Lowering, step_id: str) -> bool:
    """Whether every read under `step_id` runs to the newest data."""
    reads = state.reads_of(step_id)
    return bool(reads) and all(read.id in state.open_reads for read in reads)


def _rolling(start: str | None, end: str | None) -> dict[str, Any] | None:
    """The `rolling` form of a window whose bounds a draft states as `start` and `end`:
    each `latest` or `latest-N` bound as years back from the newest; `None` where
    neither bound is one."""
    rolling: dict[str, Any] = {}
    for name, text in (("window_start", start), ("window_end", end)):
        if text is not None and (match := _LATEST.match(text)) is not None:
            rolling[name] = {"anchor": "latest", "offset": -int(match.group(1) or 0)}
    return rolling or None


def _lower_change_over(state: _Lowering, step: Step) -> None:
    assert step.of is not None
    span = state.periods.get(_input_id(state, step.of))
    latest = state.latest.get(_input_id(state, step.of))
    start = span[0] if span is not None else None
    end = span[1] if span is not None else None
    if step.from_ is not None:
        start = state.year(step.from_, step, "from", latest=latest)
    if step.to is not None:
        end = state.year(step.to, step, "to", latest=latest)
    if start is None or end is None:
        state.problems.append(Problem(step.id, "from", "years_unknown", "state from and to"))
        return
    body: dict[str, Any] = {
        "kind": "growth",
        "input_id": _input_id(state, step.of),
        "window_start": start,
        "window_end": end,
    }
    if step.change is not None and step.change != "relative":
        body["change"] = step.change
    # Over reads running to the newest data, an end left out, the span's own end, is
    # the newest year and follows it, as a ranking's does.
    if (
        _rests_on_open_reads(state, step.of)
        and (rolling := _rolling(step.from_, step.to or "latest")) is not None
    ):
        body["rolling"] = rolling
    _add(state, step, body)
    _one_span(state, step.id)


def _one_span(state: _Lowering, step_id: str) -> None:
    """Mark `step_id`'s rows as one span each, so no step after it picks a year."""
    state.periods.pop(step_id, None)
    state.latest.pop(step_id, None)


def _same_years(state: _Lowering, step: Step, left: str, right: str) -> tuple[str, str]:
    """The inputs a step over two results reads, `left` and `right` as lowered: where
    an aggregate put one side's years to one figure and the other still spans several,
    the other side totalled over its years the same way, since two sides match on
    their periods."""
    sides = [left, right]
    for index, (side, other) in enumerate(((left, right), (right, left))):
        span = state.periods.get(side)
        if span is None or span[0] == span[1] or other in state.periods:
            continue
        collapsed = next((r for r in state.requirements if r["id"] == other), None)
        if collapsed is None or collapsed["kind"] != "aggregate":
            continue
        total = _free_id(state, f"{side}_years")
        group_by = ["entity"] if "entity" in collapsed["group_by"] else []
        _add(
            state,
            step,
            {
                "kind": "aggregate",
                "input_id": side,
                "reduction": collapsed["reduction"],
                "group_by": group_by,
            },
            id_=total,
        )
        _one_span(state, total)
        sides[index] = total
    return sides[0], sides[1]


def _one_span_when_collapsed(state: _Lowering, step: Step) -> None:
    """Mark `step` one span when either input's years were put to one figure."""
    if any(ref not in state.periods for ref in _inputs(step)):
        _one_span(state, step.id)


def _lower_compare(state: _Lowering, step: Step) -> None:
    assert step.of is not None and step.with_ is not None
    left_id, right_id = _same_years(
        state, step, _input_id(state, step.of), _input_id(state, step.with_)
    )
    left_sides, right_sides = _member_sides(state, left_id), _member_sides(state, right_id)
    # Two sides holding the same places member by member cannot be paired member by
    # member, and their totals answer another question (`_member_sides`).
    matched = left_sides == right_sides and _spans_places(left_sides)
    _sides_read_whole(state, step, {"of": left_id, "with_": right_id}, pool=not matched)
    left = {"input_id": left_id}
    right = {"input_id": right_id}
    if step.how != "sum":
        _add(state, step, {"kind": "comparison", "minuend": left, "subtrahend": right})
        _one_span_when_collapsed(state, step)
        return
    slot = f"{step.id}_combine"
    picked = state.readings.picks.get(slot) or state.readings.picks.get("combine")
    if picked is not None and picked != COMBINE_OPTION:
        _shown_apart(state, step)
    state.decisions.append(
        {
            "slot": slot,
            "description": "Whether the two series are added into one total.",
            "options": [COMBINE_OPTION, "show them separately"],
            "chosen": COMBINE_OPTION,
            "resolved_by": "user" if picked == COMBINE_OPTION else "planner_default",
            "rationale": "The question adds them.",
        }
    )
    if not state.consumers.get(step.id):
        # A sum another step reads stays: the server takes out only a sum no step reads.
        state.sites[slot] = Site("separate", (step.id,))
    _add(state, step, {"kind": "sum_of", "left": left, "right": right, "decision_ids": [slot]})
    _one_span_when_collapsed(state, step)


def _sides_read_whole(
    state: _Lowering,
    step: Step,
    inputs: Mapping[str, str],
    *,
    pool: bool = True,
    ratio: bool = False,
) -> None:
    """A `side_read_whole` problem for a step over two results that takes a read holding
    every member of a side nobody named as one of them, `inputs` each side's field and
    the requirement it reads as lowered: the read itself, or its years totalled per
    party (`_same_years`). The side cannot say which member it takes, so admission
    refuses it (`planner.shapes.open_on_whole_side`). With `pool`, the fix totals each
    such read per period, once however many sides take it, and points the step at the
    total. Without it, a total answers another question than the step asks, so the
    problem names the members to read instead and offers no fix, and with `ratio`, a
    share of another side that a ratio answers member by member, it names that ratio."""
    lowered = {r["id"]: r for r in state.requirements}
    whole: dict[str, str] = {}
    for name, lowered_id in inputs.items():
        ref = getattr(step, name)
        if ref is None or state.steps[ref].op is not Op.READ or not state.across.get(ref):
            continue
        read = _input_id(state, ref)
        taken = lowered.get(lowered_id, {})
        if lowered_id == read or (
            taken.get("kind") == "aggregate"
            and taken.get("input_id") == read
            and "entity" in taken.get("group_by", ())
        ):
            whole[name] = ref
    if not whole:
        return
    if not pool:
        said = "; ".join(
            f"{ref} reads every {', '.join(state.across[ref])} and names none"
            for ref in dict.fromkeys(whole.values())
        )
        state.problems.append(
            Problem(
                step.id,
                next(iter(whole)).rstrip("_"),
                "side_read_whole",
                f"{said}, so {step.id} cannot pair their members; "
                + ("write how=ratio to divide member by member, " if ratio else "")
                + "name the members the answer needs in each read, or keep one side open "
                "on one read only",
            )
        )
        return
    totals: dict[str, str] = {}
    for ref in dict.fromkeys(whole.values()):
        totals[ref] = _free_id(state, f"{ref}_total", also=totals.values())
    fix = [{"id": total, "op": Op.AGGREGATE.value, "of": ref} for ref, total in totals.items()]
    fix.append(
        step.model_copy(update={name: totals[ref] for name, ref in whole.items()}).model_dump(
            mode="json", by_alias=True, exclude_defaults=True
        )
    )
    said = "; ".join(
        f"{ref} reads every {', '.join(state.across[ref])} and names none" for ref in totals
    )
    state.problems.append(
        Problem(
            step.id,
            next(iter(whole)).rstrip("_"),
            "side_read_whole",
            f"{said}, so {step.id} cannot say which it takes; total it per period first",
            fix=tuple(fix),
        )
    )


def _shown_apart(state: _Lowering, step: Step) -> None:
    """Note that `step` adds two series the user chose to see side by side: the fix is
    the draft without it, its two inputs answering its asks."""
    assert step.of is not None and step.with_ is not None
    fix = tuple(
        state.steps[ref]
        .model_copy(update={"ask": tuple(sorted({*state.steps[ref].ask, *step.ask}))})
        .model_dump(mode="json", by_alias=True, exclude_defaults=True)
        for ref in (step.of, step.with_)
    )
    state.problems.append(
        Problem(
            step.id,
            "",
            ProblemCode.USER_PICK_NOT_HELD.value,
            f"The user chose to see the two series side by side; leave {step.id} out, "
            f"and let {step.of} and {step.with_} answer its asks.",
            fix,
        )
    )


def _lower_share_of_total(state: _Lowering, step: Step) -> None:
    """Each member's share of the whole of side `over`: a pooled share over a read
    holding that side open, else a share of the total Search reads for the part's whole."""
    assert step.of is not None and step.over is not None
    part = state.steps[step.of]
    of = _input_id(state, step.of)
    if step.over == _SECTOR and _by_sector(part):
        assert part.of is not None
        # Each sector's share of the total of every sector: the by-sector total's
        # input summed over its sectors, in the periods the part keeps.
        lowered = next(r for r in state.requirements if r["id"] == part.id)
        whole_id = _free_id(state, f"{step.id}_whole")
        _add(
            state,
            step,
            {
                "kind": "aggregate",
                "input_id": lowered["input_id"],
                "reduction": lowered["reduction"],
                "group_by": [c for c in lowered["group_by"] if c != "breakdown"],
            },
            id_=whole_id,
        )
        _add_pooled_share(state, step, of, whole_id, axis=_SECTOR)
        return
    if step.over == _SECTOR and part.op is Op.READ:
        # Each sector's share of the read's total: its sectors totalled, then their sum.
        sectors_id = _free_id(state, f"{step.id}_sectors")
        whole_id = _free_id(state, f"{step.id}_whole")
        for requirement_id, group_by in (
            (sectors_id, ["period", "breakdown"]),
            (whole_id, ["period"]),
        ):
            _add(
                state,
                step,
                {"kind": "aggregate", "input_id": of, "reduction": "sum", "group_by": group_by},
                id_=requirement_id,
            )
        _add_pooled_share(state, step, sectors_id, whole_id, axis=_SECTOR)
        return
    if _open_upstream(state, part, step.over):
        _add_pooled_share(state, step, of, of, axis=step.over)
        return
    if part.op is not Op.READ:
        state.problems.append(
            Problem(
                step.id,
                "of",
                "whole_needs_read",
                "share_of_total takes a read, or an aggregate by sector over sector; "
                "for a share of another step's total, use share_of with how=share",
            )
        )
        return
    # The read itself, which `of` may name through the place-level filter after it.
    lowered = next((r for r in state.requirements if r["id"] == step.of), None)
    if lowered is None:
        # The read did not lower; its own problem says why.
        return
    _scope_not_taken(state, step)
    whole_id = _free_id(state, f"{step.of}_whole")
    _add(
        state,
        step,
        {
            "kind": "dataset",
            "measure": lowered["measure"],
            "period": dict(lowered["period"]),
            "whole_of": {"part": step.of, "axis": step.over},
        },
        id_=whole_id,
    )
    _add(
        state,
        step,
        {
            "kind": "share_of",
            "numerator": {"input_id": of},
            "denominator": {"input_id": whole_id},
        },
    )


def _by_sector(step: Step) -> bool:
    """Whether `step` totals its input per sector."""
    return step.op is Op.AGGREGATE and step.by == _SECTOR


def _add_pooled_share(
    state: _Lowering, step: Step, numerator: str, denominator: str, *, axis: str
) -> None:
    """A share of each member of side `axis` in the total over every member, with
    the pooled denominator on the card as the planner's default, which admission
    needs a decision to state (`planner.plan`'s check of a pooled share over
    entities nobody named). The per-axis option the decision lists would divide by a
    total with no `axis` side, or by one resting on the numerator's own rows; a
    switch to it is the server's revision, whose refusal shows under the row. The
    option the user picked on the card (`Step.picked`) is theirs."""
    slot = f"{step.id}_total"
    picked = step.picked.scope if step.picked is not None else None
    if picked is not None:
        state.used.add((step.id, "scope"))
    state.sites[slot] = Site("scope", (step.id,))
    chosen = picked or "pooled"
    state.decisions.append(
        _default_decision(
            slot,
            description="What each share is a share of.",
            options=["pooled", "per_axis"],
            chosen=chosen,
            picked=picked,
            rationale="A share of the whole is a share of the total across every member.",
            fixes=[PICKED_FIXES["scope"]],
        )
    )
    _add(
        state,
        step,
        {
            "kind": "share_of",
            "numerator": {"input_id": numerator},
            "denominator": {"input_id": denominator},
            "axis": axis,
            "denominator_scope": chosen,
            "decision_ids": [slot],
        },
    )


def _scope_not_taken(state: _Lowering, step: Step) -> None:
    """Mark `step` a share of one total (`shares_of_one_total`), with a problem for a
    picked share denominator on it, which has no choice of it to hold."""
    state.one_total.add(step.id)
    if step.picked is not None and step.picked.scope is not None:
        # Said here, so no `picked_not_used` problem says it again.
        state.used.add((step.id, "scope"))
        state.problems.append(
            Problem(step.id, "picked", "field_not_taken", "this share takes no picked scope")
        )


def _open_upstream(state: _Lowering, step: Step, side: str) -> bool:
    return any(side in state.across.get(read.id, ()) for read in state.reads_of(step.id))


def _lower_share_of(state: _Lowering, step: Step) -> None:
    assert step.of is not None and step.per is not None
    if (
        step.how == "share"
        and _by_sector(state.steps[step.of])
        and state.reads_of(step.per) == state.reads_of(step.of)
    ):
        # Each sector's share of a total of the same reads: keyed on sector, every
        # sector over the one total.
        _add_pooled_share(
            state,
            step,
            _input_id(state, step.of),
            _input_id(state, step.per),
            axis=_SECTOR,
        )
        return
    numerator, denominator = _same_years(
        state, step, _input_id(state, step.of), _input_id(state, step.per)
    )
    top, bottom = _member_sides(state, numerator), _member_sides(state, denominator)
    # A share of a read in itself, or of a result resting on that read, is each member's
    # share of the read's one total.
    whole = step.how == "share" and _rests_on(state, numerator, denominator)
    key = _member_key(step, top, () if whole else bottom)
    if key is not None and key.get("denominator_scope") == "pooled":
        if whole and numerator != denominator:
            # A result resting on the read, such as its ranking, over that read: each
            # member's share of the read's total in each period.
            denominator = _period_total(state, step, denominator)
        # Each member's share of one total: the card states that total as a choice.
        _add_pooled_share(state, step, numerator, denominator, axis=key["axis"])
        _one_span_when_collapsed(state, step)
        return
    _scope_not_taken(state, step)
    if key is None:
        # A numerator holding places member by member is answered per member or not at
        # all: a total of it answers another question.
        pool = not top or not _spans_places(top, bottom)
        as_ratio = _member_key(step.model_copy(update={"how": "ratio"}), top, bottom)
        _sides_read_whole(
            state,
            step,
            {"of": numerator, "per": denominator},
            pool=pool,
            ratio=as_ratio is not None,
        )
    body: dict[str, Any] = {
        "kind": "quotient_of" if step.how == "ratio" else "share_of",
        "numerator": {"input_id": numerator},
        "denominator": {"input_id": denominator},
        **(key or {}),
    }
    if key is None and step.how == "ratio" and (keys := _quotient_keys(state, step)) is not None:
        body["axis"], body["denominator_axis"] = keys
    _add(state, step, body)
    _one_span_when_collapsed(state, step)


def _member_sides(state: _Lowering, requirement_id: str) -> tuple[str, ...]:
    """The sides the rows of lowered requirement `requirement_id` hold member by member:
    a read's `across`, kept through a filter, a rank and a growth, and the `axis` a keyed
    share or quotient answers per member. An aggregate sums every open side away, even
    grouping by `entity`, which keeps only the parties a read names
    (`planner.shapes.aggregated`), and any other step holds none.

    A share or quotient answers per member only where one of these sides is the place
    (`_member_key`). The kind of axis stands in for whether the question enumerates the
    side: a flow side is open whenever Search binds no party on it, so a question that
    never mentions donors reads every donor and means their total, while the place axis
    is open only when the question spans places. The draft holds no better signal, and
    a two-sided step over an open place axis is a shape admission refuses unkeyed, so
    keying it changes no plan admission takes. A question about each donor's own share
    is the case the rule reads as a total."""
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None:
        return ()
    match requirement["kind"]:
        case "dataset":
            return tuple(requirement.get("across") or ())
        case "filter" | "rank" | "growth":
            return _member_sides(state, requirement["input_id"])
        case "quotient_of" | "share_of" if requirement.get("axis") is not None:
            return (requirement["axis"],)
    return ()


def _per_unit(state: _Lowering, requirement_id: str) -> bool:
    """Whether lowered requirement `requirement_id` holds a quotient's per-unit figures,
    kept through each step that keeps their unit (`planner.shapes`' `composed_unit`): a
    filter, an aggregate, an absolute growth, and a rank that collapses its years or
    keeps a limited number of members."""
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None:
        return False
    match requirement["kind"]:
        case "quotient_of":
            return True
        case "filter" | "aggregate":
            return _per_unit(state, requirement["input_id"])
        case "growth" if requirement.get("change") == "absolute":
            return _per_unit(state, requirement["input_id"])
        case "rank" if requirement.get("limit") is not None or not requirement.get("per_period"):
            return _per_unit(state, requirement["input_id"])
    return False


def _period_total(state: _Lowering, step: Step, requirement_id: str) -> str:
    """Add the total of lowered requirement `requirement_id` across its members in each
    period, as `aggregate(of=...)` lowers it, for share `step`; its id."""
    total = _free_id(state, f"{requirement_id}_total")
    _add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": requirement_id,
            "reduction": "sum",
            "group_by": ["period"],
        },
        id_=total,
    )
    if requirement_id in state.periods:
        state.periods[total] = state.periods[requirement_id]
        state.latest[total] = state.latest[requirement_id]
    return total


def _rests_on(state: _Lowering, requirement_id: str, read_id: str) -> bool:
    """Whether lowered requirement `requirement_id` is `read_id` or rests on it through
    steps that keep its rows' source: a filter, a rank and a growth."""
    if requirement_id == read_id:
        return True
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None or requirement["kind"] not in ("filter", "rank", "growth"):
        return False
    return _rests_on(state, requirement["input_id"], read_id)


def _spans_places(*sides: tuple[str, ...]) -> bool:
    """Whether any of `sides` (`_member_sides`) holds the place axis open."""
    return any(_PLACE_WORD in held for held in sides)


def _member_key(step: Step, top: tuple[str, ...], bottom: tuple[str, ...]) -> dict[str, str] | None:
    """The key a share or quotient answers per member on, from the sides its numerator
    (`top`) and denominator (`bottom`) hold member by member (`_member_sides`), where
    one of them is the place (`_spans_places`): the numerator's one side matched to the
    denominator's one side, or, over a denominator holding none, each member over its
    one figure. A quotient matches any numerator side to a denominator read across
    `country` (`recipient`, `donor` or `country` over each country's figure); a share,
    being part of its whole, only the same side. `None` where no side is the place, the
    numerator holds no side or several, the denominator several, or a quotient's
    denominator side is a flow side."""
    if not _spans_places(top, bottom) or len(top) != 1 or len(bottom) > 1:
        return None
    (axis,) = top
    if step.how == "ratio":
        if not bottom:
            return {"axis": axis}
        return {"axis": axis, "denominator_axis": _PLACE_WORD} if bottom == (_PLACE_WORD,) else None
    if not bottom:
        return {"axis": axis, "denominator_scope": "pooled"}
    return {"axis": axis, "denominator_scope": "per_axis"} if bottom == top else None


def _quotient_keys(state: _Lowering, step: Step) -> tuple[str, str] | None:
    """The role a per-entity quotient matches its numerator's entities by, and the
    denominator's: when the numerator names several entities of one role, and the
    denominator names the same places by no role, the quotient divides entity by entity."""
    assert step.of is not None and step.per is not None
    top = state.reads_of(step.of)
    bottom = state.reads_of(step.per)
    if len(top) != 1 or len(bottom) != 1:
        return None
    named = [party for party in state.parties.get(top[0].id, ()) if party.role is not None]
    roles = {party.role for party in named if party.role is not None}
    places = {party.name for party in state.parties.get(bottom[0].id, ()) if party.role is None}
    for role in sorted(roles):
        members = {party.name for party in named if party.role == role}
        if len(members) > 1 and members <= places:
            return role, "country"
    return None


def _lower_filter(state: _Lowering, step: Step) -> None:
    assert step.of is not None
    predicates: list[dict[str, Any]] = []
    source = state.steps[step.of]
    countries = source.op is Op.READ and "country" in state.across.get(source.id, ())
    if countries:
        predicates.append(_place_level())
    names: list[str] = []
    for item in step.keep:
        if (level := _PLACE_LEVEL_WORDS.get(item.lower())) is not None and countries:
            # A filter over every country keeps countries already, on any side.
            if level != _COUNTRY_LEVEL:
                state.problems.append(
                    Problem(
                        step.id,
                        "keep",
                        "level_not_held",
                        f"{step.of} reads countries only, so a filter of it keeps no "
                        f"{level}; drop {item!r} from keep",
                    )
                )
        elif level is not None:
            predicates.append(_kept_level(state, step.of, level))
        elif (match := _THRESHOLD.match(item)) is not None:
            years, op, _ = match.groups()
            value = _threshold_value(match)
            if years:
                predicates.append({"kind": "period_threshold", "op": _VALUE_OPS[op], "year": value})
            else:
                predicates.append({"kind": "value_threshold", "op": _VALUE_OPS[op], "value": value})
        else:
            names.append(item)
    if names:
        _members_unnamed(state, step, names)
        role = step.by or _role_of(state, step.of, names[0])
        predicate: dict[str, Any] = {"kind": "entity_in", "names": names}
        if role is not None:
            predicate["role"] = role
        predicates.append(predicate)
    _add(state, step, {"kind": "filter", "input_id": step.of, "predicates": predicates})
    kept = [p["year"] for p in predicates if p["kind"] == "period_threshold" and p["op"] == "eq"]
    if len(kept) == 1:
        state.periods[step.id] = (kept[0], kept[0])
        state.latest[step.id] = kept[0]


def _members_unnamed(state: _Lowering, step: Step, names: Sequence[str]) -> None:
    """An `unnamed_member` problem for a filter keeping names no read under it names: a
    filter keeps a party only by the name a read states, so admission refuses it
    (`planner.plan.unknown_names`), and a sector's code is no party either.

    The problem carries a fix in one case alone: the filter reads a read open by sector
    directly, and every name it keeps is a sector that read's reading lists
    (`Reading.sectors`). The fix then puts that read totalled by sector, every sector
    kept, in the filter's place (`_by_sector_in_place`). Every other case is told what
    to do and offered no fix: a sector kept over computed steps is totalled by sector
    before them, and a party is named in a read's `who`."""
    assert step.of is not None
    reads = state.reads_of(step.of)
    named = sorted({party.name for read in reads for party in state.parties.get(read.id, ())})
    unknown = [name for name in names if name not in named]
    if not unknown or any(read.id not in state.parties for read in reads):
        # A read that did not lower has its own problem.
        return
    by_sector = [read for read in reads if _breaks_down_by_sector(state, read)]
    listed = {label.casefold() for read in by_sector for label in _sectors_listed(state, read)}
    sectors = all(name.casefold() in listed for name in names)
    source = state.steps[step.of]
    fix: tuple[Mapping[str, Any], ...] = ()
    if sectors and source.op is Op.READ:
        fix, total = _by_sector_in_place(state, step, source)
        remedy = (
            f"a sector is no party a filter keeps: in {step.id}'s place, take {total}, "
            f"{source.id} totalled by sector, every sector kept"
        )
    elif sectors:
        remedy = (
            f"a sector is no party a filter keeps: leave {step.id} out, and total "
            f"{joined([read.id for read in by_sector], oxford=False)} by sector before the steps "
            "that read it, every sector kept"
        )
    else:
        remedy = "name them in a read's who, or read a reading that names them"
        if by_sector:
            remedy += "; a sector is no party a filter keeps either: total by sector instead"
    state.problems.append(
        Problem(
            step.id,
            "keep",
            "unnamed_member",
            f"{step.id} keeps {joined(unknown, oxford=False)}, which no read under {step.of} names "
            f"(they name {joined(named, oxford=False) if named else 'no party'}); {remedy}",
            fix=fix,
        )
    )


def _sectors_listed(state: _Lowering, read: Step) -> tuple[str, ...]:
    """The sectors the reading `read` reads lists for its sector breakdown, none for a
    read of no reading."""
    reading = state.readings.readings.get(str(read.spec)) if read.spec is not None else None
    return reading.sectors if reading is not None else ()


def _by_sector_in_place(
    state: _Lowering, step: Step, read: Step
) -> tuple[tuple[Mapping[str, Any], ...], str]:
    """The steps that replace filter `step`, which reads `read`, with `read` totalled by
    sector, and that total's id. The draft's own such total serves where it comes
    before the filter, so before every step reading the filter; else the fix adds one,
    for the filter's place. The total answers the filter's asks, and each step reading
    the filter is pointed at it instead."""
    plain = Step(id=read.id, op=Op.AGGREGATE, of=read.id, by=_SECTOR)
    before = state.draft.steps[
        : next(i for i, s in enumerate(state.draft.steps) if s.id == step.id)
    ]
    held = next(
        (s for s in before if s.model_copy(update={"id": read.id, "ask": ()}) == plain), None
    )
    total = held or plain.model_copy(update={"id": _free_id(state, f"{read.id}_by_sector")})
    total = total.model_copy(update={"ask": tuple(sorted({*total.ask, *step.ask}))})
    readers = [
        reader.model_copy(
            update={
                name: total.id
                for name in ("of", "with_", "per")
                if getattr(reader, name) == step.id
            }
        )
        for reader in state.consumers.get(step.id, ())
    ]
    fix = tuple(
        s.model_dump(mode="json", by_alias=True, exclude_defaults=True) for s in (total, *readers)
    )
    return fix, total.id


def _breaks_down_by_sector(state: _Lowering, read: Step) -> bool:
    """Whether `read` can be broken down by sector: it reads sector member by member,
    or its reading leaves a CRS purpose open (`Reading.sector`)."""
    if _SECTOR in read.across:
        return True
    reading = state.readings.readings.get(str(read.spec)) if read.spec is not None else None
    return reading is not None and reading.sector


def _kept_level(state: _Lowering, step_id: str, level: str) -> dict[str, Any]:
    """A place level a draft's filter keeps: on the one side the reads under `step_id`
    hold open, refusing a place of unknown type, else on the places a measure is about."""
    sides = {side for read in state.reads_of(step_id) for side in state.across.get(read.id, ())}
    sides.discard("country")
    if len(sides) != 1:
        return {"kind": "place_level", "level": level}
    return {"kind": "place_level", "level": level, "role": sides.pop(), "strict": True}


def _role_of(state: _Lowering, step_id: str, name: str) -> str | None:
    """The role the read under `step_id` names `name` by, if any read does."""
    for read in state.reads_of(step_id):
        for party in state.parties.get(read.id, ()):
            if party.name == name:
                return party.role
    return None


# The stored program.

# The draft the plan on record was compiled from, keyed on the plan
# (`store_program`, `load_program`). A `planner:` key, so a switch that fails puts it
# back as it stood (`harness.graph.switch._restore`).
PROGRAM_STATE_KEY = "planner:program"

logger = logging.getLogger(__name__)


def program_key(plan: Plan) -> str:
    """The key a program is stored under for `plan`: a digest of what the program
    lowers to, as `plan` states it once authored (`planner.plan.authored`): its
    question, answer mode, requirements, decisions, answered asks, declines and
    dropped asks. An approval and a run change none of these, and two plans of one
    version differ in them."""
    written = authored(plan)
    content = {
        "question": written.question,
        "answer_mode": written.answer_mode.value,
        "requirements": [r.model_dump(mode="json") for r in written.evidence_requirements],
        "decisions": [d.model_dump(mode="json") for d in written.decisions],
        "answered": [a.model_dump(mode="json") for a in written.answered],
        "declined": [d.model_dump(mode="json") for d in written.declined],
        "dropped_asks": list(written.dropped_asks),
    }
    return canonical_digest(content)


def store_program(state: dict[str, Any], plan: Plan, draft: Draft) -> None:
    """Keep `draft`, as lowered to `plan`, in `state` against `plan`. The draft is kept
    as lowering reads it (`_without_removed`), so an edit of it and its lowering see
    the same steps."""
    state[PROGRAM_STATE_KEY] = {
        "plan": program_key(plan),
        "draft": _without_removed(draft).model_dump(
            mode="json", by_alias=True, exclude_defaults=True
        ),
    }


def load_program(state: Mapping[str, Any], plan: Plan) -> Draft | None:
    """The program `state` keeps for `plan` (`store_program`), `None` where it keeps
    none for that plan, such as a plan stored before programs were kept. A program kept
    for another plan is logged as an error: a revision of the plan that carried no
    program onto it (`repinned_program`)."""
    held = state.get(PROGRAM_STATE_KEY)
    if not isinstance(held, Mapping):
        return None
    if held.get("plan") != program_key(plan):
        logger.error(
            "plan %s: the program kept in the state is another plan's; the plan reads as "
            "one with none",
            plan.version,
        )
        return None
    try:
        return Draft.model_validate(held["draft"])
    except (KeyError, TypeError, ValueError):
        logger.exception("the program stored for plan %s cannot be read", plan.version)
        return None


def prices_sites(plan: Plan, draft: Draft) -> dict[str, Site]:
    """The site of each part's prices `plan` decides: the pinned reads of `draft`
    citing it, which a switch of the prices lowers again with no edit."""
    reads = {step.id for step in draft.steps if step.op is Op.READ and step.spec is not None}
    written = authored(plan)
    sites = {
        decision.slot: Site(
            "prices",
            tuple(
                r.id
                for r in written.evidence_requirements
                if decision.slot in r.decision_ids and r.id in reads
            ),
        )
        for decision in written.decisions
        if decision.slot.startswith(PRICES_SLOT_PREFIX)
    }
    return {slot: site for slot, site in sites.items() if site.steps}


def drop_program(state: dict[str, Any]) -> None:
    """Forget the program `state` keeps, so the next entry reads the plan as one with
    none."""
    state[PROGRAM_STATE_KEY] = None


def repinned_program(
    state: dict[str, Any],
    prior: Plan,
    revised: Plan,
    requirements: Sequence[Mapping[str, Any]],
) -> None:
    """Carry the program kept for `prior` onto `revised`, the plan a revision in code
    made of it with `requirements`, dataset requirements as the planner states them.
    Each requirement's step is a read, which reads the requirement's pin: a pinned
    read takes the pin as its `spec`; a read Search settled the pin for takes it as
    its `spec` with its own years, and leaves the rest to the pin's reading. A whole
    lowering derives from its part (`DatasetRequirement.whole_of`) follows its part.
    A requirement naming no read step drops the program, logged as an error, and the
    next entry reads `revised` as a plan with none. A plan with no program keeps
    none."""
    stored = load_program(state, prior)
    if stored is None:
        return
    steps = {step.id: step for step in stored.steps}
    pinned: dict[str, Step] = {}
    for requirement in requirements:
        if requirement.get("whole_of"):
            continue
        step = steps.get(str(requirement.get("id")))
        pin = requirement.get("source_spec_id")
        if step is None or step.op is not Op.READ or not pin:
            logger.error(
                "plan %s revised in code: requirement %s names no read of its program, "
                "which is dropped",
                revised.version,
                requirement.get("id"),
            )
            drop_program(state)
            return
        pinned[step.id] = step.model_copy(
            update={"spec": str(pin), **{name: _STEP_DEFAULTS[name] for name in _READING_FIELDS}}
        )
    draft = stored.model_copy(
        update={"steps": tuple(pinned.get(step.id, step) for step in stored.steps)}
    )
    store_program(state, revised, draft)


def edited(program: Draft, site: Site, chosen: str) -> Draft | None:
    """`program` with `site`'s edit for option `chosen`, `None` where the edit takes no
    such option or finds its step gone. A part's prices leave the program as it is:
    its switch is lowered again on the user's prices."""
    if site.edit == "prices":
        return program
    (step_id,) = site.steps
    step = next((s for s in program.steps if s.id == step_id), None)
    if step is None:
        return None
    if site.edit == "separate":
        return _without_sum(program, step, chosen)
    try:
        value: Any = int(chosen) if site.edit == "n" else chosen
        picked = (step.picked or Picked()).model_copy(update={site.edit: value})
        Picked.model_validate(picked.model_dump())
    except ValueError:
        return None
    return program.model_copy(
        update={
            "steps": tuple(
                s.model_copy(update={"picked": picked}) if s.id == step_id else s
                for s in program.steps
            )
        }
    )


def _without_sum(program: Draft, step: Step, chosen: str) -> Draft | None:
    """`program` without the sum `step`, its two inputs answering its asks, for the
    option `chosen` of showing them apart; `None` for the option of adding them,
    where a step reads the sum, or where an input holds a sum or mean of years other
    than the one the user picked for the sum. An input holding none takes the sum's."""
    if chosen == COMBINE_OPTION or step.op is not Op.COMPARE or step.how != "sum":
        return None
    if any(step.id in _inputs(other) for other in program.steps):
        return None
    inputs = {step.of, step.with_}
    years = step.picked.years if step.picked is not None else None
    held = {s.picked.years for s in program.steps if s.id in inputs and s.picked and s.picked.years}
    if years is not None and held - {years}:
        return None

    def taking_over(s: Step) -> Step:
        update: dict[str, Any] = {"ask": tuple(sorted({*s.ask, *step.ask}))}
        if years is not None:
            update["picked"] = (s.picked or Picked()).model_copy(update={"years": years})
        return s.model_copy(update=update)

    return program.model_copy(
        update={
            "steps": tuple(
                taking_over(s) if s.id in inputs else s for s in program.steps if s.id != step.id
            )
        }
    )


# Projection.

_OPTIONAL_ORDER = (
    "measure",
    "who",
    "across",
    "from_",
    "to",
    "by",
    "over",
    "n",
    "how",
    "change",
    "per_period",
    "unit",
    "code",
    "source",
)


def project(proposal: Proposal, readings: Readings) -> Draft:
    """The smallest draft whose lowering states `proposal`'s requirements.

    Raises `InexpressibleError` for a proposal whose requirements the draft vocabulary
    cannot state, naming why, and for one the full draft lowers to another plan
    (`_same_plan`), so a draft shown as a plan is always that plan.
    """
    requirements = _sides_unnarrowed([dict(r) for r in proposal.evidence_requirements], readings)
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
    # A sum the user agreed to add stays theirs: the plan's own record of the pick.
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
    """The user's pick on each sum `proposal` adds, by the slot its compare step's
    sum cites (`{step id}_combine`): the option a decision resolved by the user that
    the sum cites chose."""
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
    """Refuse a proposal the full draft lowers to another plan: one whose
    requirements, answered asks, answering results, decisions (what each settles,
    the option chosen, who chose it) or declines (code and ask) differ from the
    lowering's once both are in `_canonical` form. A pinned read's `unit` and
    `source` stated on one side alone are its reading's, so they are compared only
    where both state them. A decision the planner settled by default that the
    lowering does not write, such as a stored plan's growth kind or ranked
    year, is left out: the requirements state the value it settled, and a decision
    compiles to nothing in the workflow."""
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
# The requirement fields that name a requirement, which `_canonical` renames.
_ID_FIELDS = frozenset({"id", "input_id", "left_id", "right_id", "part"})


@dataclass(frozen=True)
class _Canonical:
    ids: list[str] = field(compare=False)
    requirements: list[dict[str, Any]]
    answered: list[tuple[int, list[str]]]
    results: list[str]
    decisions: list[tuple[list[str], str, str | None]]
    declined: list[tuple[str, int | None]]


def _canonical(proposal: Proposal, readings: Readings) -> _Canonical:
    """`proposal`'s plan with what does not change it left out: each requirement
    validated and dumped without its defaults or `decision_ids`; a pinned read or a
    whole without its `measure`, since neither is searched for by it; a pinned read's
    parties and open sides as the refs its reading's source resolves them to
    (`_resolved_parties`); grouped sides sorted; each requirement renamed by its
    position; the answered asks sorted;
    and the results that answer under its answer mode, or the mode admission takes
    for one left unstated. The place-level filter after a read over every country
    stays a requirement: a step reading the read past it reads other rows."""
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
            # A pin decides the series, and a whole is its part's; neither is
            # searched for by its measure.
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
        for name in ("across", "group_by"):
            if name in requirement:
                requirement[name] = sorted(requirement[name])
        out.append(renamed(requirement))
    answered = sorted(
        (int(a["ask"]), sorted(names.get(o, o) for o in a["outputs"])) for a in proposal.answered
    )
    # The answer mode changes the plan only through the results that answer, as
    # `harness.plan.model.plan.answering_results` reads them: under `computed`, or with no ask
    # answered, every requirement nothing reads answers too.
    mode = (
        AnswerMode(proposal.answer_mode) if proposal.answer_mode else answer_mode_of(requirements)
    )
    results = {output for _, outputs in answered for output in outputs}
    if mode is AnswerMode.COMPUTED or not answered:
        read = {names.get(i, i) for requirement in requirements for i in inputs_of(requirement)}
        results |= {names[r.id] for r in requirements if names[r.id] not in read}
    # A decision is told by the requirements citing it, since a slot's name is the
    # author's own; one no requirement cites, by its slot.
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
    """What a pinned read holds on each side, by the graph refs its pinned source
    resolves its parties to (`compiler.evidence.named_members`), so "G7" and "Group of
    Seven" hold the same party. A side the source covers in full
    (`SelectedSource.open_entity_axes`) is held open where the read's `across` names
    its party word (`_open_sides`); any other side holds the parties the read names on it, else every party
    the source binds there. A name the source resolves nothing for is kept as the
    name."""
    open_columns = {axis.column for axis in source.open_entity_axes or ()}
    named: dict[str, set[str]] = {}
    for entity in requirement.entities:
        members = named_members(entity, source)
        for member in members:
            named.setdefault(member.role, set()).add(member.ref)
        if not members:
            named.setdefault(f"name:{entity.role}", set()).add(entity.name.casefold())
    across = set(requirement.across)
    sides = {**words, _PLACE_COLUMN: _PLACE_WORD}
    columns = {entity.role for entity in source.entities} | open_columns | set(named)
    held: list[list[Any]] = []
    for column in sorted(columns):
        refs = named.get(column, set())
        if column in open_columns:
            how = "open" if sides.get(column, column) in across else "named"
        else:
            how = "bound"
            refs = refs or {one.ref for one in source.entities if one.role == column}
        held.append([column, how, sorted(refs)])
    return held


def _scope_fields(requirements: Sequence[Mapping[str, Any]], lowered: Proposal) -> None:
    """Refuse a proposal whose reads declare a provider option lowering does not
    derive from the user's words: two options, one per figure, are a judgement the
    draft has no field for, and one option the words do not state has no source."""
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
    """`requirements` with no side narrowed to one entity: a narrowing its input
    already satisfies, every read under it holding that entity alone on its role and
    not holding the role open, is dropped; any other becomes a filter keeping the
    entity, placed before the step, or stays as stated where `to_filters` is false.
    A pinned read holds what its reading holds."""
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
                    party.get("role")
                    for read in reads
                    for party in read.get("entities") or ()
                    if party["name"] == entity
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
    """`requirement` with the parties and open sides lowering writes for it: a pinned
    read's from its reading, any other's as stated."""
    reading = readings.readings.get(str(requirement.get("source_spec_id")))
    if requirement["kind"] != "dataset" or reading is None:
        return requirement
    return {
        **requirement,
        "entities": [_party(party) for party in reading.parties],
        "across": list(reading.across),
    }


def _dataset_roots(by_id: Mapping[str, Mapping[str, Any]], step_id: str) -> list[str]:
    requirement = by_id.get(step_id)
    if requirement is None:
        return []
    if requirement["kind"] == "dataset":
        return [step_id]
    found: list[str] = []
    for ref in _requirement_inputs(requirement):
        found += [root for root in _dataset_roots(by_id, ref) if root not in found]
    return found


def _holds_only(read: Mapping[str, Any], entity: str, role: str | None) -> bool:
    """Whether `read` names `entity` alone on `role` and does not hold `role` open."""
    on_role = [p["name"] for p in read.get("entities") or () if p.get("role") == role]
    return on_role == [entity] and (role is None or role not in (read.get("across") or ()))


# The read fields the draft has no word for, each with what the vocabulary lacks.
_UNSTATED_FIELDS = {
    "stat_vars": "no word to sum a reading's series",
    "breakdown": "no word for a breakdown below a reading's top level",
}


def _unstated_fields(requirements: Sequence[Mapping[str, Any]], lowered: Proposal) -> None:
    """Refuse a proposal whose reads state a `stat_vars` or `breakdown` lowering does
    not derive: the draft has no field for either."""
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
        for name in _OPTIONAL_ORDER:
            current = steps[index]
            if getattr(current, name) == _STEP_DEFAULTS[name]:
                continue
            trial = steps.copy()
            trial[index] = current.model_copy(update={name: _STEP_DEFAULTS[name]})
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
    """The rankings whose limit a planner default of `DEFAULT_TOP_N` settles, which a
    draft states by leaving `n` out."""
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


def _fixed(decision: Mapping[str, Any]) -> tuple[str, ...]:
    """The requirement fields `decision` fixes: the names a lowered decision lists, or
    the fields a stored one states a value for."""
    fixes = decision.get("fixes")
    if isinstance(fixes, Mapping):
        return tuple(sorted(name for name, value in fixes.items() if value is not None))
    return tuple(str(name) for name in fixes or ())


def _picked_steps(proposal: Proposal) -> dict[str, Picked]:
    """The user's picks `proposal` records on what lowering writes, by the step each
    lands on (`Step.picked`): the count of a ranking whose limit decision the user
    resolved, and the denominator of a share whose scope decision the user resolved,
    as a card switch of a stored plan with no program records them
    (`harness.switch_outcome.picked_revision`)."""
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
) -> list[Step]:
    """One step per requirement, every field the vocabulary has stated, with the
    server's own expansions `_folded` tells by shape folded back into the step they
    came from."""
    skipped = _folded(requirements, by_id)
    steps: list[Step] = []
    rewire = {
        r["id"]: r["input_id"]
        for r in requirements
        if r["id"] in skipped and r["kind"] in ("filter", "aggregate")
    }
    # A folded filter's asks are those of the step it follows, which answers through it.
    owned = {key: list(value) for key, value in asks.items()}
    for folded, read in rewire.items():
        owned[read] = sorted({*owned.get(read, ()), *asks.get(folded, ())})
    for requirement in requirements:
        if requirement["id"] in skipped:
            continue
        step = _step(requirement, by_id, rewire, defaulted)
        steps.append(step.model_copy(update={"ask": tuple(owned.get(step.id, ()))}))
    return steps


def _place_filters(requirements: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The read each place-level filter lowering writes follows, by the filter's id:
    a filter to countries alone (`_is_place_level`) whose input is a read over every
    country (`_finish_read`)."""
    by_id = {r["id"]: r for r in requirements}
    found: dict[str, str] = {}
    for requirement in requirements:
        predicates = requirement.get("predicates") or ()
        if (
            requirement["kind"] == "filter"
            and len(predicates) == 1
            and _is_place_level(predicates[0])
        ):
            source = by_id.get(requirement["input_id"], {})
            if source.get("kind") == "dataset" and "country" in (source.get("across") or ()):
                found[requirement["id"]] = requirement["input_id"]
    return found


def _folded(requirements: list[dict[str, Any]], by_id: Mapping[str, dict[str, Any]]) -> set[str]:
    """The requirements lowering writes itself, told by their shape alone: a
    place-level filter alone after a read over every country, and a whole that a share
    divides the whole's part by."""
    folded = set(_place_filters(requirements))
    readers: dict[str, list[dict[str, Any]]] = {}
    for requirement in requirements:
        for ref in _requirement_inputs(requirement):
            readers.setdefault(ref, []).append(requirement)

    def through(ref: str) -> str:
        return by_id[ref]["input_id"] if ref in folded else ref

    for requirement in requirements:
        if requirement["kind"] == "dataset" and requirement.get("whole_of"):
            users = readers.get(requirement["id"], [])
            share = users[0] if len(users) == 1 else {}
            if (
                share.get("kind") == "share_of"
                and share["denominator"]["input_id"] == requirement["id"]
                and through(share["numerator"]["input_id"]) == requirement["whole_of"]["part"]
            ):
                folded.add(requirement["id"])
            else:
                raise InexpressibleError(
                    f"{requirement['id']}: a whole read by anything but the share of its part"
                )
    return folded


def _requirement_inputs(requirement: Mapping[str, Any]) -> list[str]:
    refs = [requirement.get("input_id"), requirement.get("left_id"), requirement.get("right_id")]
    sides = ("numerator", "denominator", "minuend", "subtrahend", "left", "right")
    refs += [
        requirement[side]["input_id"]
        for side in sides
        if isinstance(requirement.get(side), Mapping)
    ]
    return [ref for ref in refs if isinstance(ref, str)]


def _bounds(requirement: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """A rank's or growth's window as a draft states it: a bound that follows the
    newest data as `latest` or `latest-N`, a fixed one as its year."""
    rolling = requirement.get("rolling") or {}

    def bound(name: str) -> str | None:
        relative = rolling.get(name)
        if relative is not None:
            offset = int(relative.get("offset") or 0)
            return "latest" if offset == 0 else f"latest{offset}"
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
                by = _SECTOR
            elif "entity" in group_by:
                by = _role_word(by_id, ref(requirement["input_id"]))
            return Step(
                id=step_id,
                op=Op.AGGREGATE,
                of=ref(requirement["input_id"]),
                by=by,
                over=None if "period" in group_by else _YEARS,
                how=requirement["reduction"],
            )
        case "rank":
            if requirement.get("among") not in (None, "population"):
                raise InexpressibleError(f"{step_id}: ranks among {requirement['among']!r}")
            start, end = _bounds(requirement)
            return Step(
                id=step_id,
                op=Op.TOP_N,
                of=ref(requirement["input_id"]),
                by=requirement.get("axis"),
                n=None if step_id in defaulted else requirement.get("limit") or 0,
                how="lowest" if requirement["direction"] == "lowest_first" else "largest",
                from_=start,
                to=end,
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
            return _filter_step(requirement, by_id)
        case "share_of":
            return _share_step(requirement, by_id, ref)
        case "quotient_of":
            return Step(
                id=step_id,
                op=Op.SHARE_OF,
                of=ref(_side(requirement, "numerator")),
                per=ref(_side(requirement, "denominator")),
                how="ratio",
            )
    raise InexpressibleError(f"{step_id}: no op for kind {kind!r}")


def _read_step(requirement: Mapping[str, Any]) -> Step:
    """A read of `requirement`: a pinned one by its spec and years alone, an unpinned
    one by everything it states."""
    step_id = requirement["id"]
    for unstated in ("source_ref", "source_exclude", "whole_of"):
        if requirement.get(unstated):
            raise InexpressibleError(f"{step_id}: states {unstated}")
    if requirement.get("coverage", {}).get("on_missing", "report_gaps") != "report_gaps":
        raise InexpressibleError(f"{step_id}: coverage fails on a gap")
    period = requirement["period"]
    open_end = bool(requirement.get("period_end_open"))
    from_ = str(period["start"])
    to = "latest" if open_end else str(period["end"])
    if requirement.get("source_spec_id"):
        return Step(id=step_id, op=Op.READ, spec=requirement["source_spec_id"], from_=from_, to=to)
    unit = requirement.get("unit")
    across = tuple(requirement.get("across") or ())
    if _sector_breakdown(requirement):
        # Read member by member, sector is the read's breakdown (`unpinned_read`).
        across += (_SECTOR,)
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
    """Whether a read states the sector breakdown lowering derives (`_finish_read`)."""
    return (
        requirement.get("breakdown")
        == {
            "dimension": _SECTOR,
            "level": 0,
        }
        and requirement.get("stat_vars") == "separate"
    )


def _filter_step(requirement: Mapping[str, Any], by_id: Mapping[str, dict[str, Any]]) -> Step:
    keep: list[str] = []
    role: str | None = None
    source = by_id.get(requirement["input_id"], {})
    predicates = list(requirement["predicates"])
    if source.get("kind") == "dataset" and "country" in (source.get("across") or ()):
        if not predicates or not _is_place_level(predicates[0]):
            raise InexpressibleError(
                f"{requirement['id']}: a filter over every country without the place level"
            )
        predicates = predicates[1:]
    symbols = {op: symbol for symbol, op in _VALUE_OPS.items()}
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
            case other:
                raise InexpressibleError(f"{requirement['id']}: a {other} filter")
    return Step(
        id=requirement["id"], op=Op.FILTER, of=requirement["input_id"], keep=tuple(keep), by=role
    )


def _share_step(
    requirement: Mapping[str, Any], by_id: Mapping[str, dict[str, Any]], ref: Any
) -> Step:
    step_id = requirement["id"]
    numerator = _side(requirement, "numerator")
    denominator = _side(requirement, "denominator")
    whole = by_id.get(denominator, {}).get("whole_of")
    if whole is not None:
        if whole["part"] != ref(numerator):
            raise InexpressibleError(f"{step_id}: divides by the whole of another part")
        return Step(id=step_id, op=Op.SHARE_OF_TOTAL, of=ref(numerator), over=whole["axis"])
    if numerator == denominator:
        if requirement.get("denominator_scope") is None or requirement.get("axis") is None:
            raise InexpressibleError(f"{step_id}: a share of itself over no side")
        return Step(id=step_id, op=Op.SHARE_OF_TOTAL, of=ref(numerator), over=requirement["axis"])
    # A keyed share is the share step: lowering keys it by the sides its inputs hold
    # member by member, or by sector (`_lower_share_of`), and `_same_plan` judges
    # whether that is the key the plan states, as for a keyed quotient.
    return Step(id=step_id, op=Op.SHARE_OF, of=ref(numerator), per=ref(denominator), how="share")


def _role_word(by_id: Mapping[str, dict[str, Any]], step_id: str) -> str:
    """A side word for an aggregate keeping its named entities: the role of the first
    named entity of a read under `step_id`, else `country`."""
    requirement = by_id.get(step_id, {})
    if requirement.get("kind") == "dataset":
        for entity in requirement.get("entities") or ():
            if entity.get("role"):
                return entity["role"]
        return "country"
    for ref in _requirement_inputs(requirement):
        return _role_word(by_id, ref)
    return "country"
