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

`project(proposal, readings)` is the inverse: the smallest draft that lowers to the
same requirements, or `InexpressibleError` naming what the draft vocabulary cannot say.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, cast

from compiler.evidence import named_members
from compiler.sources import readable_source
from harness.graph.state import ORCHESTRATOR_BRIEF_KEY, conversation_readings
from harness.planner_adapter import pin_sources
from harness.scope_choices import PROVIDER_AXIS, part_scope
from harness.tool_contracts import reading_facts, resolver_digest
from harness.turn_records import SearchReading, named_spec_ids
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)
from submission.service import COMBINE_OPTION, Proposal

from planner.call import PlannerCall, combination_picks, elected_spec_ids
from planner.call import Step as SessionStep
from planner.plan import (
    AnswerMode,
    DatasetRequirement,
    EvidenceRequirement,
    UnsupportedOperation,
    answer_mode_of,
    inputs_of,
    load_asks,
    load_asks_across_years,
)
from planner.stated_scope import StatedOption, stated_scope_record, stated_uncompiled
from planner.workflow import SelectedSource

__all__ = [
    "Ask",
    "Declined",
    "Draft",
    "DraftError",
    "InexpressibleError",
    "Op",
    "Party",
    "Reading",
    "Readings",
    "Step",
    "Unit",
    "lower",
    "picked_candidates",
    "project",
    "unpinned_read",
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
    a change of a plan the asks the user's change removes."""

    steps: tuple[Step, ...] = Field(min_length=1)
    declined: tuple[Declined, ...] = ()
    removed_asks: tuple[int, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _number_unnamed_steps(cls, data: Any) -> Any:
        """Name each step that states no `id` `step_<n>`, its place in the list, so
        a step nothing reads, such as the last, needs none."""
        if not isinstance(data, Mapping) or not isinstance(data.get("steps"), list | tuple):
            return data
        raw_steps = list(data["steps"])
        taken = {
            str(raw.get("id")) for raw in raw_steps if isinstance(raw, Mapping) and raw.get("id")
        }
        steps: list[Any] = []
        for index, raw in enumerate(raw_steps, start=1):
            if not isinstance(raw, Mapping) or raw.get("id"):
                steps.append(raw)
                continue
            name = f"step_{index}"
            while name in taken:
                name += "_"
            taken.add(name)
            steps.append({**raw, "id": name})
        return {**data, "steps": steps}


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
    # can be broken down by sector.
    sector: bool = False
    # The source the spec block states (`compiler.sources.readable_source`), which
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
# (`planner.call.Step`).
SESSION_STEPS_KEY = "planner:draft_session_steps"


def session_steps(state: Mapping[str, Any]) -> tuple[SessionStep, ...]:
    """The steps of its session a draft entry's `state` holds."""
    return tuple(
        SessionStep(
            kind=held["kind"],
            call_id=held.get("call_id"),
            args=held.get("args"),
            body=held.get("body") or {},
            name=held.get("name"),
        )
        for held in state.get(SESSION_STEPS_KEY) or ()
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
    readings by spec id, the user's picks on earlier asks by decision slot, the one
    provider option the user's words state, if any, and the options Search refused to
    compile on a pin, as `(spec_id, option_id)`."""

    question: str
    asks: tuple[Ask, ...] = ()
    readings: Mapping[str, Reading] = field(default_factory=dict)
    picks: Mapping[str, str] = field(default_factory=dict)
    stated: StatedOption | None = None
    uncompiled: frozenset[tuple[str, str]] = frozenset()
    # The spec ids a part with no spec of its own offers the user to pick among.
    candidates: frozenset[str] = frozenset()

    @classmethod
    def from_state(
        cls, state: Mapping[str, Any], *, picks: Mapping[str, str] | None = None
    ) -> Readings:
        """The readings a planner entry's session state holds, newest per spec id,
        each read from the block a pin of it reads (`harness.planner_adapter.pin_sources`):
        an earlier turn's from the block its own turn stored. A candidate the user picked
        answering an ask is a reading of its own block (`picked_candidates`). The user's
        combination picks among the entry's own steps (`combine_picks`) come with
        `picks` over them."""
        session = dict(state)
        marked = set(load_asks_across_years(session))
        asks = tuple(
            Ask(text=text, across_years=number in marked)
            for number, text in enumerate(load_asks(session))
        )
        raws = conversation_readings(session)
        parsed = [SearchReading.model_validate(raw) for raw in raws]
        named = list(dict.fromkeys(i for reading in parsed for i in named_spec_ids(reading)))
        # Each spec block as a pin of it reads it: an earlier turn's reading the
        # block its own turn stored, any other this turn's.
        sources = pin_sources(session, raws, named)
        held: dict[str, Reading] = {}
        candidates: set[str] = set()
        for reading in parsed:
            if (spec_id := reading.spec_id) is not None:
                held[spec_id] = _reading(reading, sources[spec_id].spec_block(spec_id))
            candidates |= {c.spec_id for c in reading.candidates if c.spec_id}
        # A candidate the user picked is a reading of its own block.
        for spec_id, label in picked_candidates(session).items():
            source = sources.get(spec_id)
            block = source.spec_block(spec_id) if source is not None else None
            if spec_id not in held and block is not None:
                held[spec_id] = _reading(_picked_reading(spec_id, label, block), block)
        record = stated_scope_record(session)
        words = record.readings.get(record.words) if record is not None else None
        return cls(
            question=str(state.get(ORCHESTRATOR_BRIEF_KEY) or ""),
            asks=asks,
            readings=held,
            picks={**combine_picks(state), **(picks or {})},
            stated=words.stated if words is not None else None,
            uncompiled=frozenset(stated_uncompiled(session)),
            candidates=frozenset(candidates - set(held)),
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
        across=tuple(words[axis.column] for axis in reading.open_axes if axis.column in words),
        unit=_block_unit(resolved),
        providers=_provider_choice(str(reading.spec_id), block),
        sector=_sector_open(resolved),
        source=readable_source(block),
        words=words,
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
    allowed = _OP_FIELDS[step.op] | {"id", "op", "ask"}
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


def lower(draft: Draft, readings: Readings) -> Proposal:
    """The `propose_plan` arguments `draft` stands for, given what the turn holds.

    Pure: the same draft and readings give the same proposal. Raises `DraftError`
    with every problem found when the draft cannot be lowered.

    An ask in `draft.removed_asks` goes in the proposal's `removed_asks`, and the
    steps that answered only removed asks, with the steps only they read, are left out.
    """
    _check(draft)
    draft = _without_removed(draft)
    steps = _check(draft)
    consumers: dict[str, list[Step]] = {}
    for step in draft.steps:
        for ref in dict.fromkeys(_inputs(step)):
            consumers.setdefault(ref, []).append(step)
    state = _Lowering(draft=draft, readings=readings, steps=steps, consumers=consumers)
    for step in draft.steps:
        _lower_step(state, step)
    for step in draft.steps:
        _sum_marked_years(state, step)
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
    return Proposal(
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
        fixed = step.model_copy(update={name: _STEP_DEFAULTS[name] for name in stated})
        fix: list[Mapping[str, Any]] = [
            fixed.model_dump(mode="json", by_alias=True, exclude_defaults=True)
        ]
        reading = state.readings.readings.get(str(step.spec))
        own = {party.name for party in reading.parties} if reading is not None else set()
        if names := [party.name for party in step.who if party.name not in own]:
            fix.append({"id": f"{step.id}_kept", "op": "filter", "of": step.id, "keep": names})
        state.problems.append(
            Problem(
                step.id,
                stated[0],
                "field_not_taken",
                f"a read of a reading states no {', '.join(stated)}; the reading fixes them",
                fix=tuple(fix),
            )
        )
        return
    reading = state.readings.readings.get(str(step.spec))
    if reading is None or reading.window is None:
        say = (
            f"{step.spec} is a candidate the user picks; ask them with ask_user, the "
            "part's candidates as its options"
            if step.spec in state.readings.candidates
            else "read a spec id the readings list"
        )
        state.problems.append(Problem(step.id, "spec", "unknown_spec", say))
        return
    latest = reading.window[1]
    start, end = reading.window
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
    if reading.unit is not None:
        body["unit"] = dict(reading.unit)
    if (option := _stated_option(state, step, reading)) is not None:
        body["scope_options"] = [option]
    _finish_read(
        state, step, body, parties=reading.parties, across=reading.across, span=(start, end)
    )
    state.latest[step.id] = latest
    if open_end:
        state.open_reads.add(step.id)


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
    default the user can change to an average. A ranking sums its own years, and a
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
    state.decisions.append(
        {
            "slot": slot,
            "description": "How the years are put to one figure.",
            "options": ["sum", "mean"],
            "chosen": "sum",
            "resolved_by": "planner_default",
            "rationale": "The ask puts several years to one figure and names no way.",
            "fixes": ["reduction"],
        }
    )
    named = all(state.parties.get(read.id) for read in reads) and _keeps_roles(state, step.id)
    _add(
        state,
        step,
        {
            "kind": "aggregate",
            "input_id": step.id,
            "reduction": "sum",
            "group_by": ["entity"] if named else [],
            "decision_ids": [slot],
        },
        id_=total,
    )
    _one_span(state, total)
    state.outputs[step.id] = total


def _free_id(state: _Lowering, wanted: str) -> str:
    """`wanted`, or it with underscores after it, as no step or requirement is named."""
    taken = set(state.steps) | {r["id"] for r in state.requirements}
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
        body["reduction"] = "sum"
    if step.n is None:
        body["limit"] = DEFAULT_TOP_N
        slot = f"{step.id}_n"
        state.decisions.append(
            {
                "slot": slot,
                "description": "How many the ranking keeps.",
                "options": list(_TOP_N_OPTIONS),
                "chosen": str(DEFAULT_TOP_N),
                "resolved_by": "planner_default",
                "rationale": "The question names no number.",
                "fixes": ["limit"],
            }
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
    left = {"input_id": left_id}
    right = {"input_id": right_id}
    if step.how != "sum":
        _add(state, step, {"kind": "comparison", "minuend": left, "subtrahend": right})
        _one_span_when_collapsed(state, step)
        return
    slot = f"{step.id}_combine"
    picked = state.readings.picks.get(slot) or state.readings.picks.get("combine")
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
    _add(state, step, {"kind": "sum_of", "left": left, "right": right, "decision_ids": [slot]})
    _one_span_when_collapsed(state, step)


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
    the pooled denominator shown on the card as a default."""
    slot = f"{step.id}_total"
    state.decisions.append(
        {
            "slot": slot,
            "description": "What each share is a share of.",
            "options": ["pooled", "per_axis"],
            "chosen": "pooled",
            "resolved_by": "planner_default",
            "rationale": "A share of the whole is a share of the total across every member.",
            "fixes": ["denominator_scope"],
        }
    )
    _add(
        state,
        step,
        {
            "kind": "share_of",
            "numerator": {"input_id": numerator},
            "denominator": {"input_id": denominator},
            "axis": axis,
            "denominator_scope": "pooled",
            "decision_ids": [slot],
        },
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
    body: dict[str, Any] = {
        "kind": "quotient_of" if step.how == "ratio" else "share_of",
        "numerator": {"input_id": numerator},
        "denominator": {"input_id": denominator},
    }
    if step.how == "ratio" and (keys := _quotient_keys(state, step)) is not None:
        body["axis"], body["denominator_axis"] = keys
    _add(state, step, body)
    _one_span_when_collapsed(state, step)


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
    steps = _full_steps(requirements, by_id, asks, _defaulted_limits(proposal))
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
    where both state them."""
    stated, found = _canonical(proposal, readings), _canonical(lowered, readings)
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
    for one left unstated."""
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
    # `planner.plan.answering_results` reads them: under `computed`, or with no ask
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
    requirement: DatasetRequirement, source: SelectedSource, words: Mapping[str, str]
) -> list[list[Any]]:
    """What a pinned read holds on each side, by the graph refs its pinned source
    resolves its parties to (`compiler.evidence.named_members`), so "G7" and "Group of
    Seven" hold the same party. A side the source covers in full
    (`SelectedSource.open_entity_axes`) is held open where the read states it in
    `across`; any other side holds the parties the read names on it, else every party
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
    columns = {entity.role for entity in source.entities} | open_columns | set(named)
    held: list[list[Any]] = []
    for column in sorted(columns):
        refs = named.get(column, set())
        if column in open_columns:
            how = "open" if words.get(column, column) in across else "named"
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
        and "limit" in (d.get("fixes") or ())
        and str(d.get("chosen")) == str(DEFAULT_TOP_N)
    }
    return frozenset(
        r["id"] for r in proposal.evidence_requirements if slots & set(r.get("decision_ids") or ())
    )


def _full_steps(
    requirements: list[dict[str, Any]],
    by_id: Mapping[str, dict[str, Any]],
    asks: Mapping[str, list[int]],
    defaulted: frozenset[str] = frozenset(),
) -> list[Step]:
    """One step per requirement, every field the vocabulary has stated, with the
    server's own expansions folded back into the step they came from."""
    skipped = _folded(requirements, by_id)
    steps: list[Step] = []
    rewire = {
        r["id"]: r["input_id"] for r in requirements if r["id"] in skipped and r["kind"] == "filter"
    }
    # A folded filter's asks are the read's it follows, which answers through it.
    owned = {key: list(value) for key, value in asks.items()}
    for folded, read in rewire.items():
        owned[read] = sorted({*owned.get(read, ()), *asks.get(folded, ())})
    for requirement in requirements:
        if requirement["id"] in skipped:
            continue
        step = _step(requirement, by_id, rewire, defaulted)
        steps.append(step.model_copy(update={"ask": tuple(owned.get(step.id, ()))}))
    return steps


def _folded(requirements: list[dict[str, Any]], by_id: Mapping[str, dict[str, Any]]) -> set[str]:
    """The requirements lowering writes itself, told by their shape alone: a
    place-level filter alone after a read over every country, and a whole that a share
    divides the whole's part by."""
    folded: set[str] = set()
    readers: dict[str, list[dict[str, Any]]] = {}
    for requirement in requirements:
        for ref in _requirement_inputs(requirement):
            readers.setdefault(ref, []).append(requirement)
    for requirement in requirements:
        if requirement["kind"] == "filter" and requirement["predicates"] == [_place_level()]:
            source = by_id.get(requirement["input_id"], {})
            if source.get("kind") == "dataset" and "country" in (source.get("across") or ()):
                folded.add(requirement["id"])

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
    years = {"from_": str(period["start"]), "to": "latest" if open_end else str(period["end"])}
    if requirement.get("source_spec_id"):
        return Step(id=step_id, op=Op.READ, spec=requirement["source_spec_id"], **years)
    unit = requirement.get("unit")
    return Step(
        id=step_id,
        op=Op.READ,
        measure=requirement["measure"],
        who=tuple(Party.model_validate(entity) for entity in requirement.get("entities") or ()),
        across=tuple(requirement.get("across") or ()),
        unit=None if unit is None else Unit.model_validate(unit),
        code=requirement.get("source_code"),
        source=requirement.get("source"),
        **years,
    )


def _filter_step(requirement: Mapping[str, Any], by_id: Mapping[str, dict[str, Any]]) -> Step:
    keep: list[str] = []
    role: str | None = None
    source = by_id.get(requirement["input_id"], {})
    predicates = list(requirement["predicates"])
    if source.get("kind") == "dataset" and "country" in (source.get("across") or ()):
        if not predicates or predicates[0] != _place_level():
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
        if requirement.get("denominator_scope") != "pooled" or requirement.get("axis") is None:
            raise InexpressibleError(f"{step_id}: a share of itself that is not pooled over a side")
        return Step(id=step_id, op=Op.SHARE_OF_TOTAL, of=ref(numerator), over=requirement["axis"])
    if requirement.get("axis") is not None or requirement.get("denominator_scope") is not None:
        raise InexpressibleError(f"{step_id}: a keyed or scoped share of another result")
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
