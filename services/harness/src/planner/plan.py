"""The plan object: method specification, control surface, and record in one.

A `Plan` states the question, each `Decision` the planner made (or proposed)
with the alternatives it considered and who resolved it, and the
`EvidenceRequirement`s those decisions fix. A dataset requirement is evidence
for a calculation the plan states -- the series a retrieved result rests on,
stated in fields code can check a retrieved frame against -- and every
calculation is itself a typed requirement (aggregate, growth, comparison,
rank, share of, quotient of, join, filter), citing the decisions that fixed it, if any
were weighed, and naming the requirements it reads. Once a plan states
requirements, every decision has to be cited by at least one of them, which
is how the plan shows what each decision is for.

A plan is filled in stages, and every stage returns a new instance. The
planner records the question, the decisions and the requirements, leaving a
`DRAFT`. The translator's `Translation` -- the operations that resolve the
requirements -- and the `Workflow` the compiler builds from it arrive together
through `with_translation`, which is what moves a `DRAFT` to
`PENDING_APPROVAL`, the first status the user sees. That workflow is what the
executor runs.

Every model here is a `StrictModel`: frozen, and closed to fields it does not
declare. A revision is therefore a value. `plan_revision` hashes one,
`approve` records that hash on the plan, and `start_execution` refuses a plan
whose content no longer matches what was approved.

`Plan.amend()` returns a new `Plan` with `version` incremented, so the original
stays in the record and a reviewer can reconstruct what changed. An amendment
is a patch. It names the decisions and requirements that change, by `slot` and
by `id`, and carries forward every item it does not mention. `removed_decisions`
and `removed_evidence_requirements` are the deletion channel, since an item
absent from a patch means unchanged. Whether a given revision amends at all is
`submission.service`'s call (see `_resolve_intent` there). A call that states the
version it amends routes through `amend()`, and its own `question` is held to the
one already recorded. A call stating `starts_new_plan` while a plan is recorded is
refused before it reaches this module.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import logging
import re
import weakref
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, MutableMapping, Sequence
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, NamedTuple, Protocol, get_args, overload

import rfc8785
from compiler.sources import (
    named_by_part,
    open_side_column,
    source_from_spec_block,
    warning_code,
)
from data_mcp.definition_store import IdentityMismatch
from data_mcp.definition_writes import IdentityUnusable, caller_definition, windowed_identity
from data_mcp.scope import ChoiceProvenance, ScopeAxis
from dfo_analysis_engine.hashed_fields import HASHED_WHEN_SET, revision_content
from harness.scope_choices import PLANNER_AXES_BLOCK_KEY, WholeAxis
from pydantic import Field, ValidationError, field_validator, model_validator

from planner.licence import Licence, include_for, pin_block_held_back
from planner.operations import Translation
from planner.parties import (
    PARTY_ROLES,
    Party,
    PartyRole,
    across_party,
    flow_side,
    party_among,
    role_party,
    same_party,
    singular,
    words_for_one_party,
)
from planner.records import (
    MAX_ENTITIES,
    MAX_ENTITY_NAME_CHARS,
    MAX_ENTITY_ROLE_CHARS,
    Breakdown,
    DenominatorScope,
    EntityIn,
    GroupBy,
    GrowthChange,
    Identifier,
    OpenPeriodFault,
    OptionStatus,
    Period,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    Predicate,
    RankAmong,
    RankDirection,
    RankLimit,
    Reduction,
    RelativePeriod,
    ResolvedSourceMention,
    RollingIssue,
    RollingPlanError,
    RollingWindow,
    SpecId,
    StatVarReading,
    StrictModel,
    TaggedModel,
    TitlelessEnum,
    Year,
    check_rolling_window,
    warn_left_out,
)
from planner.shapes import (
    EndDrift,
    FrameShape,
    PeriodDrift,
    RoleDimension,
    ShapeVerb,
    TimeLabel,
    aggregated,
    anchor_misses,
    anchor_year_stays,
    compared,
    filtered,
    grown,
    growth_endpoint_leaves,
    joined,
    level_filter,
    open_on_whole_side,
    open_whole_side_reason,
    place_role,
    quotiented,
    ranked,
    retrieved,
    role_named,
    roles_named,
    shared,
    summed_sides,
    window_outside,
    windowed,
    year_filter,
    years_run_out,
)
from planner.shapes import rejects as shape_rejects
from planner.workflow import ResolvedGroup, SelectedSource, Workflow

logger = logging.getLogger(__name__)

# The session-state slot holding the current `Plan`. One key, because a plan is
# filled in stages by more than one agent and each stage reads the last.
PLAN_STATE_KEY = "planner:plan"

# The session-state slot counting how many plans the planner has proposed in its
# current entry (see `MAX_PLAN_ROUNDS`). Kept beside the plan rather than on it:
# a count on `Plan` would enter `plan_revision`, and every re-proposal would
# change the very hash it counts.
PLAN_ROUNDS_STATE_KEY = "planner:rounds"

# The session-state slot holding the `UnsupportedOperation` of every
# `unsupported` answer `propose_plan` or its `translation` gave in the
# planner's current entry, each of which the recorded plan has to decline.
# Cleared with `PLAN_ROUNDS_STATE_KEY` when an entry starts, so an
# ask-the-user resume inside one entry keeps it.
UNSUPPORTED_STATE_KEY = "planner:unsupported"

# The session-state slot saying whether the planner's current entry opened
# with the user's own amendment of the plan at the approval card.
# `harness.planner_adapter.PlannerAdapter` writes it with `PLAN_ROUNDS_STATE_KEY`
# when an entry starts, so an ask-the-user resume inside one entry keeps it.
# Unset, the entry carries no amendment.
AMENDMENT_ENTRY_STATE_KEY = "planner:amendment_entry"
# The steps holding a user's pick that a draft of the planner's current entry left
# out, each named once in a problem on an amendment
# (`planner.minimal.agent.carried_picks`); an entry that opens clears it
# (`harness.planner_adapter.open_entry`).
PICKS_WARNED_STATE_KEY = "planner:picks_warned"
# The steps holding a user's picked share denominator that a draft of the current
# entry made a share of one total, each named once in a problem on an amendment
# (`planner.minimal.agent.carried_picks`). An entry that opens clears it, and so does
# a run resumed on the user's answer, whose model never read those problems
# (`harness.minimal_planner.MinimalPlannerAdapter._run`).
PICKS_WARNED_ONE_TOTAL_STATE_KEY = "planner:picks_warned_one_total"

# The session-state slot saying whether the run the planner's current call
# makes reads the user's own-words answer to a question the planner asked
# (`harness.planner_adapter.PlannerAdapter` writes it on every call). Unset,
# the run reads none.
ANSWERED_IN_WORDS_STATE_KEY = "planner:answered_in_words"

# The session-state slot holding the option the user picked for a planner
# decision on the plan card, as a `DecisionPick` dump, when the planner's
# current entry replans to hold that pick. `harness.planner_adapter.PlannerAdapter`
# writes it, or clears it, with `AMENDMENT_ENTRY_STATE_KEY` when an entry
# starts, so an ask-the-user resume inside one entry keeps it. Admission
# refuses a plan that does not state the pick (`submission.service.admit`).
DECISION_PICK_STATE_KEY = "planner:decision_pick"

# The session-state slot holding the `UnsupportedOperation` of every decline
# earned in the planner's current entry that the recorded plan may make but
# need not: a first-draft entry or a translation that refers a requirement
# back as unmeetable (`translator.tool._earned_decline`) earns one. It holds for the rest of the
# entry, whatever later plans change, and no plan owes it. Cleared and kept
# with `UNSUPPORTED_STATE_KEY`.
OPTIONAL_DECLINES_STATE_KEY = "planner:optional_declines"

# Optional declines that may end the entry when every ask is declined and
# no evidence requirements remain, including first-draft asks no kind states.
TERMINAL_DECLINES_STATE_KEY = "planner:terminal_declines"

# The asks a `period_reduction_unstated` refusal named in the planner's
# current entry, by number. No optional decline covers one of them
# (`submission.service._declinable`). Cleared and kept with
# `UNSUPPORTED_STATE_KEY`.
REDUCTION_REFUSED_ASKS_STATE_KEY = "planner:reduction_refused_asks"

# Every spec_id the executor refused since the session's last first-draft
# entry, as a list of bare spec_ids. `harness.planner_adapter.PlannerAdapter` writes
# it on each entry and clears it on a first draft, and admission refuses a plan
# pinning one still in force (`submission.service.refused_in_force`,
# `submission.service.admit`).
REFUSED_SPECS_STATE_KEY = "planner:refused_spec_ids"
# Each refused spec_id's `RefusedSpec`, its code and time, by spec_id. Kept
# under a key of its own so `REFUSED_SPECS_STATE_KEY` keeps the shape a build
# that reads only the ids expects; a spec_id with no entry here reads as
# refused with no code or time (`load_refused_specs`).
REFUSAL_DETAILS_STATE_KEY = "planner:refused_spec_details"
# The time of the latest Search call made that settled on each spec_id, by
# spec_id: the search for an input the planner pinned no dataset for
# (`planner.source_reads.pin_by_search`) and each compile
# (`planner.source_reads.compile_on_basis`, `compile_whole`). An answer served
# again keeps the time of the call that made it
# (`translator.discovery.answered_once_at`), so it
# moves nothing (`record_spec_searched`). Kept beside the pins, whose stored
# shape it leaves as it was.
SPEC_SEARCHED_STATE_KEY = "planner:spec_searched_at"

# The session-state slot holding a `PinSource` for every spec_id the
# planner was shown this entry, keyed by spec_id in the order it was shown
# (`pin_sources`). `harness.planner_adapter` writes it from the search
# readings its first message renders, one entry per spec_id they name.
# `propose_plan` (`planner.tools`) reads a settled entry's measure choice and
# the identity its block carries, and `translator.discovery.discover_source`
# builds a pinned requirement's source from an entry with no `search` call.
PIN_SOURCES_STATE_KEY = "planner:pin_sources"

# The session-state slot holding a `WindowedPin` for every pin of a dataset
# whose identity a search in the conversation recorded
# (`recorded_identity`), that the plan `propose_plan` (`planner.tools.propose`) last
# recorded moves to that identity over a dataset requirement's own period.
# `translator.discovery.discover_source` takes such a requirement's source
# from Search's answer for the copy's identity, with no `search` call. Each
# is stored whole, its identity included.
# Unset until a plan pins such a copy.
WINDOWED_PINS_STATE_KEY = "planner:windowed_pins"

# The session-state slot holding each pin compiled to put a calculation's
# inputs on one measure basis or provider scope, or a declared whole over its
# part (`AlignedPin`), which `submission.service._aligned_bases` reads and
# `planner.source_reads.with_source_reads` writes
# (`submission.service.save_aligned_pin`).
ALIGNED_PINS_STATE_KEY = "planner:aligned_pins"

# The session-state slot holding the spec block of each source a referral
# offers the planner in place of a pin (`translator.discovery.discover_source`),
# or that a scope read answered (`planner.source_reads.read_scope`), by spec_id.
# `held_sources` reads it. Recording a plan drops each block it
# cannot pin (`keep_found_sources`).
FOUND_SOURCES_STATE_KEY = "planner:found_sources"

# The key a spec block carries when Search served it other than as a definite
# search part's own spec, as a candidate, a nearest series or a resolve posting
# no scope entries, and it states no `resolved.scope_choices` (`scope_unread`):
# whether its series has any is unknown until its identity is resolved
# (`submission.service._aligned_bases`).
SCOPE_UNREAD_BLOCK_KEY = "_scope_unread"

# The session-state slot holding, for each pin compiled (`AlignedPin.key`),
# the warning codes on its origin's record when it was compiled
# (`CompileWarnings`), written beside it by
# `submission.service.save_aligned_pin`, an empty list included. Kept off
# `AlignedPin`, so a build that predates it still loads the compiles. A
# compile with no entry was held before the slot existed.
ALIGNED_PIN_WARNINGS_STATE_KEY = "planner:aligned_pin_warnings"

# The session-state slot holding an `AlignedInput` for every dataset
# requirement of the plan `propose_plan` (`planner.tools.propose`) last recorded that
# admission pinned to a compiled pin (`AlignedPin`) in place of the pin it
# states. Unset until a plan holds one.
ALIGNMENTS_STATE_KEY = "planner:alignments"

# The session-state slot holding a `PinVerdict` for every pinned dataset
# requirement of the plan `propose_plan` (`planner.tools.propose`) last
# recorded: whether admission judged its pin to answer a narrower question
# than the one asked
# (`submission.service._pin_verdicts`), which the translator reads in place
# of judging it again. Unset until a plan is recorded with them.
PIN_VERDICTS_STATE_KEY = "planner:pin_verdicts"

# The session-state slot holding what `propose_plan` (`planner.tools.propose`)
# read about every year a pinned dataset holds, by the pin's spec_id, as its
# first year and its rows, or null when Search's answer over no window stated
# no first year.
# One read answers every requirement and every later proposal of the turn that
# pins the dataset. Unset until a start that follows the newest data needs one.
FULL_HISTORIES_STATE_KEY = "planner:full_histories"

# The session-state slot holding the outputs the user asked for, as a JSON
# list of strings numbered by position, at most `MAX_PLAN_ASKS` of at most
# `MAX_ASK_CHARS` characters each (`load_asks`). The orchestrator's
# `plan_start` node writes it beside the brief on every plan call, and the
# `plan` tool refuses a call that lists none
# (`harness.orchestrator_tools._asks_refusal`). `harness.planner_adapter` lists the asks in the
# planner's first message, and `propose_plan` (`planner.tools.propose`) copies them onto
# every plan it records, so `Plan` refuses one that does not account for each
# exactly once. Unset, a plan carries no asks and no ask is accounted for.
ASKS_STATE_KEY = "orchestrator:asks"

# The session-state slot holding the parties the asks break down by, as a JSON
# list of `AskBreakdown`, one per ask that names any (`load_ask_breakdowns`).
# `plan_start` writes it beside `ASKS_STATE_KEY`, and `propose_plan` copies it
# onto every plan it records beside the asks. Unset, no ask breaks down by a
# party.
ASK_BREAKDOWNS_STATE_KEY = "orchestrator:ask_breakdowns"

# The session-state slot holding the numbers of the asks the user put to one
# figure, or one ranking, over several years taken together, as a JSON list of
# ints (`load_asks_across_years`). `plan_start` writes it beside
# `ASKS_STATE_KEY`, and `propose_plan` copies it onto every plan it records
# beside the asks. Unset, no ask is across years.
ASKS_ACROSS_YEARS_STATE_KEY = "orchestrator:asks_across_years"

# How many plans one entry into the planner may propose -- a first draft and
# three more, each patching the recorded plan. Each proposal
# opens a fresh discovery budget, so without a cap a refer-and-repropose loop
# is unbounded in calls and spend. The count starts over on every entry into
# the planner (a new turn, a user amendment, a replan), while `Plan.version`
# keeps climbing across entries, so a plan's version can exceed this.
MAX_PLAN_ROUNDS = 4

# The most decisions one plan may state. A plan is something a person approves
# from a card, and a decision is only recorded where the planner genuinely
# weighed alternatives; the largest plan any fixture in this repository builds
# states three, and `translator.discovery`'s own budget comment records typical
# plans as carrying one to three requirements. The cap leaves that headroom by
# an order of magnitude and still bounds what a single model call can draft.
MAX_PLAN_DECISIONS = 24

# The most evidence requirements one plan may state. A plan that spends
# `translator.discovery.DISCOVERY_CALL_BUDGET` (8, one search per dataset
# requirement) carries about eight dataset requirements and about as many
# calculations over them; the realistic upper end the planner brief is sized
# from is nine requirements in total. Sixteen dataset requirements with their
# calculations is roughly twice the budget, so a plan at the cap is refused
# for its size rather than for a discovery budget it can never spend.
MAX_PLAN_REQUIREMENTS = 24

# The most requirements a plan holds: the model writes at most
# `MAX_PLAN_REQUIREMENTS` (`Plan._record_fits_the_size_limit`), `propose_plan`
# adds a sum for at most half of them, since each sums a whole the model wrote
# with its part and a share reading it (`WholeSum`, `_whole_read_fault`), and
# `whole_history_split` copies each of these at most once.
MAX_HELD_REQUIREMENTS = 3 * MAX_PLAN_REQUIREMENTS

# The most asks one brief may list, and the longest each may run. An ask is a
# short line naming one output the user asked for, such as a chart or a
# figure.
MAX_PLAN_ASKS = 6
MAX_ASK_CHARS = 300

# Length limits on the plan's free text, and count limits on its collections.
# Each rides on the JSON schema as `maxLength` or `maxItems`, so the model reads
# it from the declaration and no field description restates one. Each sits
# several times above the longest value in the plans the translator eval set
# (`services/harness/tests/fixtures/harness-translator-v1.evalset.json`)
# records, and every one of those plans validates. A plan a limit refuses comes
# back to the model as an invalid plan naming the field, without spending a
# proposal round. The entity limits sit in `planner.records` beside `EntityIn`,
# which shares them. Per-field limits multiply through the nesting (a decision's
# `fixes` can list fifty entities and eight predicates of fifty names), so
# `MAX_PLAN_RECORD_CHARS` below bounds the plan as a whole.
#
# The question limit sits well above a question a person types. `Plan.question`
# restates the user's, and `cut_user_text` shortens a longer one before it
# reaches a plan or the brief.
MAX_QUESTION_CHARS = 2_000
MAX_DECISION_DESCRIPTION_CHARS = 500
MAX_DECISION_RATIONALE_CHARS = 800
# A decision's options list every candidate the planner weighed, among them each
# candidate a referral offers.
MAX_DECISION_OPTIONS = 24
MAX_OPTION_CHARS = 200
MAX_MEASURE_CHARS = 200
# The most characters `search` takes for one source's wording, so a plan never
# holds a source `search` would refuse.
MAX_SOURCE_CHARS = 120
# The most characters `search` takes for a publisher's series code.
MAX_SOURCE_CODE_CHARS = 64
MAX_PREDICATES = 8
MAX_GROUP_BY = 2

# The most characters the model-authored part of one plan may serialise to: its
# `question`, `decisions` and `evidence_requirements`, as compact JSON with
# non-ASCII characters left as written. The count is raw characters, which is
# what `harness.planner_adapter` renders: free text as it is, and entities,
# predicates and a decision's `fixes` as JSON in the same encoding. The brief
# renders these fields in full, so this is what bounds the plan section to this
# many characters plus the render's own line framing. The largest plan in the
# eval sets serialises to 2,244 characters and the nine-requirement plan
# `tests/test_context_budget.py` sizes the brief from to 7,992; the limit is 7
# times the first and twice the second. `translation`, `workflow`,
# `approved_revision` and `approved_at` are the compiler's and `approve`'s, and
# do not count, so a compiled plan re-validates however large its workflow.
MAX_PLAN_RECORD_CHARS = 16_000

# What `cut_user_text` ends a cut text with, so a reader of the result can tell
# a cut from a short text.
CUT_MARKER = "[cut]"


def cut_user_text(text: str, cap: int) -> str:
    """Return `text` when it is at most `cap` characters, else a prefix of it ending in `CUT_MARKER`.

    The result is never longer than `cap`. For text the user wrote and a
    bounded field or a prompt line has to carry, where refusing it would
    end the turn over its length.
    """
    if len(text) <= cap:
        return text
    return (text[: max(cap - len(CUT_MARKER), 0)] + CUT_MARKER)[:cap]


def truncate(text: str, cap: int) -> str:
    """Return `text` when it is at most `cap` characters, else a prefix of it ending in "…".

    The ellipsis is inside `cap`, so for a positive `cap` the result is never
    longer than `cap`, and every caller passes a positive constant. Use it for
    text the harness renders for a model, such as a candidate's label or a
    decision's prose. `cut_user_text` marks a cut of the user's own words.
    """
    return text if len(text) <= cap else text[: cap - 1] + "…"


# One word of a requirement's `across`, a party as the party word alone. A
# requirement states each party once, so it holds at most one word per
# `planner.parties.Party`.
AcrossWord = Annotated[str, Field(min_length=1, max_length=MAX_ENTITY_ROLE_CHARS)]
MAX_ACROSS_WORDS = len(get_args(Party))


# `role` is one of `PARTY_ROLES` in what a model writes: `propose_plan`
# refuses any other word. A plan read back from session state is not held to
# it, so one recorded with an older role word still loads. The docstring is
# the schema's description, so this note stays out of it.
class Entity(StrictModel):
    """Who or where a requirement is about, in the words of the question."""

    name: str = Field(
        min_length=1,
        max_length=MAX_ENTITY_NAME_CHARS,
        description="The entity as the question names it, in its own words.",
    )
    role: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        description=(
            "This entity's side of a flow of aid, lending and debt, or trade. Unset for a "
            "place a measure is about, and unless the question or measure identifies it."
        ),
        json_schema_extra={"enum": list(PARTY_ROLES)},
    )
    # Left out of every dump while unset, so a plan naming no set's members
    # keeps its serialised form, rendering and size against
    # `MAX_PLAN_RECORD_CHARS`.
    members: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
        exclude_if=lambda members: not members,
        description=(
            "Set when `name` is a set, such as a region or a group of countries or donors, "
            "and the question asks about its members one by one: 'African countries' is "
            "'Africa' with `members` set. Unset, a set named alone is one entity, its own "
            "figure. A set is named once, never listed member by member."
        ),
    )
    dcid: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=200,
        exclude_if=lambda dcid: dcid is None,
        description=(
            "The graph node this entity is, as a referral or repair names it, such as an "
            "entity_name_ambiguous candidate's ref or a dcid a repair or kept scope gives; "
            "Search reads the node, so copy it exactly."
        ),
    )


class BaseYearUnstatedError(ValueError):
    """A `Unit` states constant prices with no `base_year`.

    Typed so `propose_plan` answers it with the base year the requirement's
    source states, where one does (`submission.prices_choice.base_year_refusal`).
    """


# Stated in the frame grammar's own `currency`, `prices` and `base_year`,
# `current` or `constant`, so a retrieved frame's unit compares to a
# requirement field by field.
class Unit(StrictModel):
    """The unit an acceptable result is stated in."""

    currency: str = Field(
        pattern=r"^[A-Z]{3}$",
        description="The three-letter currency code an acceptable result is denominated in.",
    )
    prices: Literal["current", "constant"] = Field(
        description=(
            "Whether an acceptable result holds prices at the time observed ('current') or with "
            "inflation removed to one reference year ('constant')."
        )
    )
    base_year: Year | None = Field(
        default=None,
        description="The reference year constant prices are expressed in; unset for current prices.",
    )

    @model_validator(mode="after")
    def _base_year_goes_with_constant_prices(self) -> Unit:
        if self.prices == "constant" and self.base_year is None:
            raise BaseYearUnstatedError("constant prices need a base_year")
        if self.prices == "current" and self.base_year is not None:
            raise ValueError("current prices take no base_year")
        return self


class Coverage(StrictModel):
    """What an acceptable result does when its evidence cannot be confirmed."""

    on_missing: Literal["report_gaps", "fail"] = Field(
        default="report_gaps",
        description=(
            "What to do when a year or entity's coverage cannot be confirmed: 'report_gaps' "
            "accepts the result and records the gap, 'fail' refuses it."
        ),
    )


class ResolvedBy(TitlelessEnum):
    """Who settled a `Decision`."""

    USER = "user"
    PLANNER_DEFAULT = "planner_default"


class DecisionFixes(StrictModel):
    """The requirement fields a `Decision` fixes, with their values.

    `settle_decisions` writes it from the field names a `DecisionDraft`
    lists, reading each value off the requirements that cite the decision.
    `propose_plan` sets `source_spec_id` on the measure and scope decisions
    it writes for a pin (`submission.service._measure_decisions`,
    `_scope_decisions`) and moves it with the pin
    (`submission.service._repinned`). Every requirement citing a decision
    states each value it fixes, `source_spec_id` aside (`fix_disagreements`).
    """

    period: Period | None = Field(
        default=None, description="The period this decision fixes, when it fixes one."
    )
    unit: Unit | None = Field(
        default=None, description="The unit this decision fixes, when it fixes one."
    )
    entities: tuple[Entity, ...] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITIES,
        description="The entities this decision fixes, when it fixes them.",
    )
    across: Annotated[tuple[AcrossWord, ...] | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=MAX_ACROSS_WORDS,
        description="The parties whose every member this decision fixes a requirement to cover, when it fixes them.",
    )
    measure: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_MEASURE_CHARS,
        description="The measure this decision fixes, when it fixes one.",
    )
    source_spec_id: SpecId | None = Field(
        default=None,
        description="The dataset definition id this decision pins, when it pins a source.",
    )
    stat_vars: StatVarReading | None = Field(
        default=None,
        description=(
            "Whether a family of StatVars this decision fixes is read summed ('sum') or as "
            "separate series ('separate'), when it fixes that."
        ),
    )
    reduction: Reduction | None = Field(
        default=None,
        description="The reduction (sum, mean, max or min) this decision fixes, when it fixes one.",
    )
    group_by: tuple[GroupBy, ...] | None = Field(
        default=None,
        max_length=MAX_GROUP_BY,
        description=(
            "The group_by columns this decision fixes, when it fixes them; empty for one "
            "figure over every row."
        ),
    )
    window_start: Year | None = Field(
        default=None, description="The window's start year this decision fixes, when it fixes one."
    )
    window_end: Year | None = Field(
        default=None, description="The window's end year this decision fixes, when it fixes one."
    )
    direction: RankDirection | None = Field(
        default=None,
        description="The rank direction (highest or lowest first) this decision fixes, when it fixes one.",
    )
    predicates: tuple[Predicate, ...] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_PREDICATES,
        description="The predicates this decision fixes, when it fixes them.",
    )
    among: RankAmong | None = Field(
        default=None,
        description=(
            "Whether a rank this decision fixes compares named entities or the whole "
            "population, when it fixes that."
        ),
    )
    axis: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        description="The role dimension this decision fixes, when it fixes one.",
    )
    denominator_scope: DenominatorScope | None = Field(
        default=None,
        description=(
            "Whether a share_of this decision fixes divides per axis key or by one pooled "
            "total, when it fixes that."
        ),
    )
    change: GrowthChange | None = Field(
        default=None,
        description=(
            "Whether a growth this decision fixes reads a relative ratio or an absolute "
            "difference, when it fixes that."
        ),
    )
    per_period: bool | None = Field(
        default=None,
        description="Whether a rank this decision fixes ranks each period on its own, when it fixes that.",
    )
    limit: Annotated[RankLimit | None, HASHED_WHEN_SET] = Field(
        default=None,
        description="How many places a rank this decision fixes keeps, when it fixes that.",
    )
    # Set only on the decision `propose_plan` writes for the prices the user
    # chose for a part (`submission.prices_choice`): the unit's price basis
    # alone, so each requirement keeps its own currency and base year. Not a
    # `FixedField`, so a draft cannot name it, and left out of every dump
    # while unset.
    prices: Annotated[Literal["current", "constant"] | None, HASHED_WHEN_SET] = Field(
        default=None,
        exclude_if=lambda prices: prices is None,
        description="The price basis of the unit this decision fixes, when it fixes that alone.",
    )


class _Choice(StrictModel):
    """What a `Decision` and a `DecisionDraft` share: the choice, its alternatives and its reason."""

    slot: Identifier = Field(
        description="This decision's name; unique within a plan, so a requirement can cite it."
    )
    description: str = Field(
        min_length=1,
        max_length=MAX_DECISION_DESCRIPTION_CHARS,
        description="What choice this decision states, in plain words.",
    )
    options: tuple[Annotated[str, Field(max_length=MAX_OPTION_CHARS)], ...] = Field(
        max_length=MAX_DECISION_OPTIONS,
        description=(
            "The alternatives considered for this decision; at least two, since one option "
            "is no choice at all."
        ),
    )
    chosen: str = Field(
        min_length=1,
        max_length=MAX_OPTION_CHARS,
        description="Which of `options` this decision settles on.",
    )
    resolved_by: ResolvedBy = Field(
        description="Who settled this decision: the user, or the planner's own default."
    )
    rationale: str = Field(
        min_length=1,
        max_length=MAX_DECISION_RATIONALE_CHARS,
        description=(
            "The one-line reason `chosen` was picked over the other options; for a "
            "user's choice, saying so is enough."
        ),
    )

    @model_validator(mode="after")
    def _options_are_a_real_alternative(self) -> _Choice:
        """Reject a `Decision` with fewer than two distinct options.

        A decision whose only option is what was chosen records no decision:
        the reviewer sees a choice with nothing it was chosen over. The same
        option listed twice is one option dressed as two. The message tells
        the caller what to do about it, not only what the rule is, since a
        caller retrying past this error is prone to inventing a second,
        uninvestigated option rather than dropping the decision, recording a
        choice that was never actually weighed, worse than recording none.
        """
        if len(self.options) < 2:
            raise ValueError(
                f"a decision states at least two options to choose between; got {list(self.options)!r}. "
                "If nothing else was genuinely weighed, delete this decision rather than inventing a "
                "second option to pass this check -- a value the question already states outright is "
                "not a decision at all and needs no `Decision` entry."
            )
        _reject_repeats(self.options, what="decision option")
        return self

    @model_validator(mode="after")
    def _chosen_is_an_option(self) -> _Choice:
        """Reject a `Decision` whose `chosen` value isn't one of `options`.

        Catches a typo in `chosen` or `options` edited without updating
        `chosen` -- either way, a plan that states alternatives and a choice
        which don't agree with each other shouldn't construct successfully.
        The comparison is exact: normalizing case or whitespace here would
        just as easily paper over the same kind of mistake it's meant to
        catch.
        """
        if self.chosen not in self.options:
            raise ValueError(
                f"chosen {self.chosen!r} is not one of the stated options {list(self.options)!r}"
            )
        return self


# The longest scope choice id, option id and reason code a scope decision
# holds, and the most year spans a partial option lists. A choice id is a
# spec_id and an axis (51 characters at most), an option id an axis and a
# value such as `sector:120+130`, and a partial option covers one span or a
# few; each limit sits several times above that.
MAX_SCOPE_ID_CHARS = 200

# The provider options a dataset requirement may declare
# (`DatasetRequirement.scope_options`): one per provider scope the harness reads
# (`harness.scope_choices.ProviderScope`), which is every scope Search publishes.
ProviderOptionId = Literal[
    "provider:bilateral", "provider:inclusive", "provider:contributions", "provider:multilateral"
]
MAX_SCOPE_YEAR_SPANS = 50


class ScopeOptionState(StrictModel):
    """One option of a scope choice as Search offered it for the pinned part:
    its id, whether it can be served, the years a partial option covers and
    the reason code of a partial or unavailable one."""

    option_id: str = Field(max_length=MAX_SCOPE_ID_CHARS)
    status: OptionStatus
    years: tuple[tuple[int, int], ...] | None = Field(default=None, max_length=MAX_SCOPE_YEAR_SPANS)
    code: str | None = Field(default=None, max_length=MAX_SCOPE_ID_CHARS)


class DecisionScope(StrictModel):
    """The scope choice a scope decision states (`harness.scope_choices.ScopeChoice`).

    `choice_id` names the choice and `axis` the axis it settles. `options`
    holds one state per `Decision.options` label, in the same order.
    `provenance` is how the choice came to hold its option, `"default"` when
    Search's default settled it, and `None` on a decision recorded without it.
    `line` says the decision's rationale is the plan card's line where the option
    a figure is counted on and the user's words part
    (`submission.service._provider_line`); the card shows it on the row.
    """

    choice_id: str = Field(max_length=MAX_SCOPE_ID_CHARS)
    axis: ScopeAxis
    options: tuple[ScopeOptionState, ...] = Field(max_length=MAX_DECISION_OPTIONS)
    provenance: Annotated[ChoiceProvenance | None, HASHED_WHEN_SET] = None
    line: Annotated[bool, HASHED_WHEN_SET] = Field(default=False, exclude_if=lambda line: not line)


# How a calculation qualifies the answer where its inputs differ on one aligned
# axis, one caveat per axis (`submission.service._DIFFERENCES`).
DifferenceCaveat = Literal["providers_differ", "bases_differ"]

# How a decision `propose_plan` writes qualifies the answer (`Decision.caveat`): a
# calculation's inputs differing on an axis, a whole compiled from its part, or a
# figure counted otherwise than the user's words ask because its dataset does not
# publish it that way (`scope_unpublished`).
DecisionCaveat = Literal[DifferenceCaveat, "derived_whole", "scope_unpublished"]

# The most decisions qualifying the answer one requirement carries: a calculation
# states at most one per axis its inputs differ on, a whole, a dataset requirement,
# only `derived_whole`, and any other dataset requirement only `scope_unpublished`.
MAX_REQUIREMENT_CAVEATS = len(get_args(DifferenceCaveat))


class Decision(_Choice):
    """One methodological choice the plan makes explicit."""

    fixes: DecisionFixes | None = Field(
        default=None,
        description=(
            "The requirement fields this decision settles; unset when it is a rationale only."
        ),
    )
    # Set only on a decision `propose_plan` writes for a scope choice of a
    # pinned source (`submission.service._scope_decisions`). Left out of
    # every dump while unset, so a plan stating none keeps its serialised
    # form and its `plan_revision`.
    scope: Annotated[DecisionScope | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda scope: scope is None
    )
    # Set only on a decision `propose_plan` writes for a choice that qualifies
    # the answer, whose `rationale` says how: a calculation whose inputs count
    # different providers (`providers_differ`) or are counted on different
    # measure bases (`bases_differ`), or a total compiled from its part
    # (`derived_whole`) (`submission.service._difference_decisions`,
    # `_whole_decisions`). Absent from `DecisionDraft`, so the planner cannot
    # set it.
    caveat: Annotated[DecisionCaveat | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda caveat: caveat is None
    )

    @model_validator(mode="after")
    def _scope_states_each_option(self) -> Decision:
        """Reject a scope decision whose option states do not match its options one for one."""
        if self.scope is not None and len(self.scope.options) != len(self.options):
            raise ValueError(
                f"a scope decision states {len(self.scope.options)} option states for "
                f"{len(self.options)} options"
            )
        return self

    @property
    def active_option_id(self) -> str | None:
        """The option id of `chosen` on a scope decision; `None` on any other."""
        if self.scope is None:
            return None
        return self.scope.options[self.options.index(self.chosen)].option_id


def search_pin_slot(spec_id: str) -> str:
    """The `Decision.slot` `propose_plan` records its decision for a pin of `spec_id` under.

    `propose_plan` writes that decision itself when a requirement pins a
    measure offered by a source a search settled on
    (`submission.service._measure_decisions`).
    Derived from `spec_id`, so two pins never collide; `spec_id` already
    matches `Identifier`'s pattern, so the prefixed slot does too.
    """
    return f"source_{spec_id}"


def is_search_pin(decision: Decision) -> bool:
    """Whether `decision` is one `propose_plan` wrote for a pin of a source a search settled on."""
    fixes = decision.fixes
    return (
        fixes is not None
        and fixes.source_spec_id is not None
        and decision.slot == search_pin_slot(fixes.source_spec_id)
    )


def scope_choice_slot(spec_id: str, axis: ScopeAxis) -> str:
    """The `Decision.slot` `propose_plan` records the scope choice on `axis` of a pin of `spec_id` under.

    Derived from the pin as `search_pin_slot` is, so each source's choices
    have slots of their own.
    """
    return f"scope_{axis}_{spec_id}"


def is_scope_choice(decision: Decision) -> bool:
    """Whether `decision` is one `propose_plan` wrote for a scope choice of a pinned source."""
    fixes = decision.fixes
    return (
        decision.scope is not None
        and fixes is not None
        and fixes.source_spec_id is not None
        and decision.slot == scope_choice_slot(fixes.source_spec_id, decision.scope.axis)
    )


def pin_slot_moves(origin: str, target: str) -> dict[str, str]:
    """Each slot `propose_plan` may write for a pin of `origin`, mapped to the one a pin of `target` takes.

    The measure decision's (`search_pin_slot`) and one scope decision's per
    axis (`scope_choice_slot`), so a moved pin renames every decision code
    wrote for it and every citation of one.
    """
    moves = {search_pin_slot(origin): search_pin_slot(target)}
    for axis in get_args(ScopeAxis):
        moves[scope_choice_slot(origin, axis)] = scope_choice_slot(target, axis)
    return moves


# The name of each `DecisionFixes` field a `DecisionDraft` may list.
# `source_spec_id` is absent. A pin needs no decision, and `propose_plan`
# writes the one a measure pin states (`submission.service._measure_decisions`).
FixedField = Literal[
    "period",
    "unit",
    "entities",
    "across",
    "measure",
    "stat_vars",
    "reduction",
    "group_by",
    "window_start",
    "window_end",
    "direction",
    "predicates",
    "axis",
    "denominator_scope",
    "change",
    "per_period",
    "limit",
]


# `settle_decisions` builds the `Decision` from a draft, reading each named
# field's value off the requirements that cite it.
# The fields a draft names whose value is one member of an enum. A decision fixing one of
# them alone chooses between that enum's values, and the plan card words each value
# (`harness.plan_display.FIXED_VALUE_WORDS`).
ENUM_FIXED_FIELDS: Mapping[str, type[StrEnum]] = {
    "stat_vars": StatVarReading,
    "reduction": Reduction,
    "direction": RankDirection,
    "denominator_scope": DenominatorScope,
    "change": GrowthChange,
}


class DecisionDraft(_Choice):
    """One methodological choice, as a proposal states it: the fields it fixes, by name."""

    fixes: tuple[FixedField, ...] | None = Field(
        default=None,
        max_length=len(get_args(FixedField)),
        description=(
            "The requirement fields this decision settles, by name, whenever it settles "
            "what a requirement carries: the period, the unit, the entities, the measure, "
            "or a calculation field a derived requirement reads. Each value is read off the "
            "requirements citing it. Empty when it is a rationale only."
        ),
    )

    @model_validator(mode="after")
    def _options_are_the_fields_values(self) -> DecisionDraft:
        """Reject an option that is no value of the one enum field this decision fixes (`ENUM_FIXED_FIELDS`).

        The card shows each value in its own words, which a slug such as
        "among_population" never matches.
        """
        if self.fixes is None or len(self.fixes) != 1 or self.fixes[0] not in ENUM_FIXED_FIELDS:
            return self
        (field,) = self.fixes
        values = [value.value for value in ENUM_FIXED_FIELDS[field]]
        if unknown := [option for option in self.options if option not in values]:
            raise ValueError(
                f"decision {self.slot!r} fixes `{field}` alone, so each option is one of its "
                f"values {values!r}; replace {unknown!r}"
            )
        return self


# The whole axes that open a side of the flow (`whole_side`). "provider" names none,
# though `role_party` reads it as the giving side.
_WHOLE_SIDE_AXES = frozenset({"donor", "recipient"})


def whole_side(axis: str) -> Party | None:
    """The side of the flow a whole over every `axis` opens (`WholeOf.axis`): the
    giving side for "donor", the receiving one for "recipient", `None` for
    "provider", whose whole keeps the part's parties."""
    return role_party(axis) if axis in _WHOLE_SIDE_AXES else None


class WholeOf(StrictModel):
    """The part a dataset requirement is the whole of: that part's figure with one axis widened.

    `propose_plan` asks Search for the part's whole on `axis`
    (`planner.source_reads.compile_whole`), which holds every other choice of
    the part, and pins the requirement to Search's answer
    (`submission.service._declared_wholes`).
    """

    part: Identifier = Field(description="The dataset requirement this one is the whole of.")
    axis: WholeAxis = Field(
        description=(
            "What the whole widens: 'provider' for every provider, as all US aid holds US "
            "bilateral aid, 'donor' for every donor, 'recipient' for every recipient."
        )
    )


# The compiler writes a pinned requirement's retrieval, and which column a
# retrieved frame carries for an entity is learnt only when data is found.
class DatasetRequirement(TaggedModel):
    """The series one part of the plan rests on, in fields a retrieved frame is checked against."""

    kind: Literal["dataset"] = Field(
        default="dataset", description="Tags this requirement as a dataset requirement."
    )
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description=(
            "The decisions that fixed this requirement's fields; empty when the question "
            "states them outright and nothing was weighed."
        ),
    )
    measure: str = Field(
        min_length=1,
        max_length=MAX_MEASURE_CHARS,
        description=("What this requirement retrieves, in the words of the question."),
    )
    entities: tuple[Entity, ...] = Field(
        default=(),
        max_length=MAX_ENTITIES,
        description="Who or where this requirement is about, by name.",
    )
    across: Annotated[tuple[AcrossWord, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_ACROSS_WORDS,
        description=(
            "The parties whose every member this requirement covers, each as the party word "
            "alone, such as 'donor', 'recipient' or 'country', when the question ranks them or "
            "its answer is their total, and names none of them: one word per party, so every "
            "donor by every recipient is ['donor', 'recipient']. No stand-in entity such as "
            "'World' is named for them, and no entity in a party it covers. A narrower "
            "population, such as a region, an income group or a donor type, is named itself "
            "in `entities` instead (see `members`). A world figure set beside a named entity names "
            "'World' instead."
        ),
    )
    period: Period = Field(description="The years an acceptable result has to cover.")
    period_end_open: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
        description=(
            "Set when the period follows the newest data: the dataset is retrieved with no "
            "end year, so later years reach it. `period` still states the years. Needs a "
            "pinned `source_spec_id`."
        ),
    )
    frequency: Literal["annual"] = Field(
        default="annual",
        description="How often an acceptable result is observed; annual is the only frequency this plan states.",
    )
    unit: Unit | None = Field(
        default=None,
        description=(
            "The unit and price basis an acceptable result has to be stated in. Unset unless "
            "the question itself names a currency or price basis: a unit read off a search "
            "result, a source or a skill is never stated here."
        ),
    )
    source: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SOURCE_CHARS,
        description="The source the question names for this requirement, when it names one, in the question's own words.",
    )
    source_ref: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="The admitted source reference the user chose from Search's source ambiguity candidates; leave unset before the user chooses.",
    )
    source_exclude: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False,
        description="Set when the question excludes the named source instead of requesting it.",
    )
    source_code: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None,
        min_length=1,
        max_length=MAX_SOURCE_CODE_CHARS,
        description=(
            "A publisher's own series code for this requirement, such as 'DT.TDS.DEGG.CD', "
            "copied exactly from the question or from a search result that names it. Search "
            "finds the series by this code. `measure` keeps the question's words."
        ),
    )
    source_spec_id: SpecId | None = Field(
        default=None,
        description="The exact dataset definition discovery has to use for this requirement.",
    )
    coverage: Coverage = Field(
        default=Coverage(),
        description="What to do when this requirement's evidence cannot be confirmed.",
    )
    stat_vars: StatVarReading | None = Field(
        default=None,
        description=(
            "How to read a source that binds a family of StatVars, such as aid split by "
            "sector and flow type, or population by sex: 'sum' totals the family into one "
            "series, 'separate' keeps one series per StatVar. Set 'sum' when the question "
            "asks for the total and 'separate' when it asks for the parts, as 'by flow type' "
            "or 'by sector' does. Leave it unset to let the source's summable axes decide; a "
            "choice you weigh is a decision fixing stat_vars. A summed flow keeps one row per "
            "entity on a side the question leaves open, such as every recipient of a donor's "
            "aid, so charting or totalling it over time needs an aggregate summing by "
            "period. No effect on a source binding one StatVar."
        ),
    )
    breakdown: Annotated[Breakdown | None, HASHED_WHEN_SET] = Field(
        default=None,
        description=(
            "The classification to split the total by, at one level of its hierarchy: what a "
            "total by sector is split by, as is a ranking of which sectors received the most. "
            "Adds a role named for the dimension, which a rank's axis or an aggregate's "
            "group_by 'breakdown' reads. Needs stat_vars 'separate'."
        ),
    )
    # Left out of every dump while unset, as `Entity.members` is.
    whole_of: Annotated[WholeOf | None, HASHED_WHEN_SET] = Field(
        default=None,
        exclude_if=lambda whole_of: whole_of is None,
        description=(
            "Set on the total a share_of or quotient_of divides its part by: the total Search "
            "derives from the part over every provider, donor or recipient, all US aid for US "
            "bilateral aid, all aid to Kenya for US aid to Kenya. Search derives it with no "
            "search, so it states no `entities` or `across`. Read only as that denominator."
        ),
    )
    # The provider option the user's words ask this figure to count, which admission
    # counts its pin on (`submission.service._declared_claims`). No description: the
    # enum names each option, and one would put the declaration over
    # `PROPOSE_PLAN_DECLARATION_CEILING`.
    scope_options: Annotated[tuple[ProviderOptionId, ...], HASHED_WHEN_SET] = Field(
        default=(), max_length=1, exclude_if=lambda options: not options
    )

    @property
    def provider_option(self) -> str | None:
        """The provider option this requirement declares (`scope_options`), `None`
        where it declares none."""
        return self.scope_options[0] if self.scope_options else None

    @field_validator("source_code", mode="before")
    @classmethod
    def _source_code_is_normalised(cls, code: object) -> object:
        """Strip and upper-case a series code, as Search reads it."""
        return code.strip().upper() if isinstance(code, str) else code

    @model_validator(mode="after")
    def _source_modifiers_name_a_source(self) -> DatasetRequirement:
        if self.source is None and (self.source_ref is not None or self.source_exclude):
            raise ValueError("source_ref and source_exclude require source wording")
        return self

    @model_validator(mode="after")
    def _entities_are_unique(self) -> DatasetRequirement:
        """Reject a requirement naming the same entity, role and node more than once."""
        keys = [(entity.name, entity.role, entity.dcid) for entity in self.entities]
        seen: set[tuple[str, str | None, str | None]] = set()
        repeated = sorted(
            {"/".join(part for part in key if part) for key in keys if key in seen or seen.add(key)}
        )
        if repeated:
            raise ValueError(
                f"every entity must be unique by name, role and node; repeated: {repeated!r}"
            )
        return self

    @model_validator(mode="after")
    def _nodes_are_unique(self) -> DatasetRequirement:
        """Reject two entities stating one `dcid`: Search reads rows pinning one node
        as one entity, so the second would lose its role or name the first again."""
        dcids = [entity.dcid for entity in self.entities if entity.dcid is not None]
        if repeated := sorted({dcid for dcid in dcids if dcids.count(dcid) > 1}):
            raise ValueError(f"each entity's dcid must be its own node; repeated: {repeated!r}")
        return self

    @model_validator(mode="after")
    def _breakdown_is_its_own_role(self) -> DatasetRequirement:
        """Reject a breakdown read summed, or one named like a role the requirement states.

        A summed family is one series with no code left to break down by, and
        the breakdown's role is the dimension's name, which a rank's `axis`
        could not tell apart from an entity role or `across` of the same name.
        """
        if self.breakdown is None:
            return self
        if self.stat_vars is StatVarReading.SUM:
            raise ValueError(
                "a breakdown splits the family by its codes, and stat_vars='sum' totals it "
                "into one series; state stat_vars='separate'"
            )
        role = self.breakdown.dimension.value
        if role in self.across or any(entity.role == role for entity in self.entities):
            raise ValueError(
                f"breakdown {role!r} names the role its own codes take, so no entity role or "
                f"`across` may also be {role!r}"
            )
        return self

    @model_validator(mode="after")
    def _states_who_it_covers(self) -> DatasetRequirement:
        """Reject a requirement about nobody, one stating a party twice in `across`, or one
        naming an entity in a party `across` covers whole.

        Parties are compared by what they name, so `role='donors'` sits in
        `across=('donor',)`, an entity with no role or a place role sits in
        `across=('country',)`, and 'donor' and 'provider' state one party. A
        word outside the party vocabulary is left for
        `compiler.evidence.open_axes_for` to refuse. A whole (`whole_of`)
        covers what its part covers (`whole_read`), so it may name nobody.
        """
        if not self.across:
            if not self.entities and self.whole_of is None:
                raise ValueError(
                    "a dataset requirement names at least one entity, or states in `across` "
                    "the parties whose every member it covers"
                )
            return self
        parties = [across_party(word) for word in self.across]
        stated = [
            party or word.casefold() for word, party in zip(self.across, parties, strict=True)
        ]
        if repeated := sorted(
            word for word, key in zip(self.across, stated, strict=True) if stated.count(key) > 1
        ):
            raise ValueError(
                f"`across` states each party once, and {repeated!r} name the same one; keep one "
                "word for it"
            )
        for word, party in zip(self.across, parties, strict=True):
            self._names_none_of(word, party)
        return self

    def _names_none_of(self, word: str, party: Party | None) -> None:
        """Reject an entity named in the party the `across` word covers whole."""
        every = f"across word {word!r} covers every {singular(word)}"
        named_in_across = sorted(
            entity.name
            for entity in self.entities
            if entity.role is not None
            and (
                entity.role.casefold() == word.casefold()
                or (party is not None and role_party(entity.role) == party)
            )
        )
        if named_in_across:
            raise ValueError(
                f"{every}, so no entity may also be named in that party; named: "
                f"{named_in_across!r}. Drop them to cover every member, or drop the word from "
                "`across` and name every entity the answer needs"
            )
        unplaced = sorted(entity.name for entity in self.entities if entity.role is None)
        if party == "place" and unplaced:
            raise ValueError(
                f"{every}, and {unplaced!r} carry no `role`, so each names one of them and "
                "leaves no population open. To rank every member, drop them; to rank them "
                "against every member, drop the word from `across` and state the rank's "
                "among='population'"
            )


# --- Calculation vocabulary -----------------------------------------------
#
# Every calculation a plan needs beyond "retrieve this series" is a typed
# derived requirement below. Each states what analysis-mcp computes and what
# analysis-mcp fixes on its own -- the actual column names, the join keys --
# so the plan states only what a reviewer has to check.


class RequirementSide(StrictModel):
    """One side of a two-sided calculation.

    It names which requirement's result it reads, narrowed to one entity when
    it reads a single row of that result.
    """

    input_id: Identifier = Field(description="Which requirement's result this side reads.")
    entity: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_NAME_CHARS,
        description="The one entity from `input_id`'s requirement this side narrows to; unset to take the whole frame.",
    )


class AggregateRequirement(TaggedModel):
    """Collapse `input_id`'s rows into one figure per group."""

    kind: Literal["aggregate"] = Field(
        default="aggregate", description="Tags this requirement as an aggregate."
    )
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description="The decisions that fixed this requirement's fields.",
    )
    input_id: Identifier = Field(description="The requirement whose result this aggregate reduces.")
    reduction: Reduction = Field(
        description="How to collapse each group's rows into one figure: sum, mean, max or min."
    )
    group_by: tuple[GroupBy, ...] = Field(
        max_length=MAX_GROUP_BY,
        description=(
            "Which columns to group by before reducing: period, entity (the roles of the "
            "entities named, plus a breakdown's codes when the input has them; an `across` "
            "party is summed), breakdown (its codes alone), or two of them. Without period, "
            "the years reduce to one figure per group. Empty reduces every row to one figure, "
            "over every year, party and code. Over an input naming no entity, `entity` keeps "
            "nothing: rank that input, or group by period alone."
        ),
    )

    @field_validator("group_by")
    @classmethod
    def _each_column_once(cls, group_by: tuple[GroupBy, ...]) -> tuple[GroupBy, ...]:
        """Reject a column named twice, which groups by nothing more than naming it once."""
        _reject_repeats(group_by, what="`group_by` column")
        return group_by


_ROLLING_WINDOW_DESCRIPTION = (
    "Set when the window follows the newest data: which ends are relative and how far back "
    "each sits. `window_start` and `window_end` still state the years. Needs "
    "`period_end_open` on the dataset requirement read."
)


def _years_disagree(requirement_id: str, fault: str) -> RollingPlanError:
    """`RollingIssue.YEARS_DISAGREE` for `fault`, naming the requirement."""
    return RollingPlanError(
        RollingIssue.YEARS_DISAGREE,
        f"{requirement_id!r}: {fault}",
        requirement_ids=[requirement_id],
    )


class GrowthRequirement(TaggedModel):
    """The growth of `input_id`'s value from `window_start` to `window_end`."""

    kind: Literal["growth"] = Field(
        default="growth", description="Tags this requirement as a growth."
    )
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description="The decisions that fixed this requirement's fields.",
    )
    input_id: Identifier = Field(
        description="The requirement whose result this growth reads its two endpoint values from."
    )
    window_start: Year = Field(description="The year growth is measured from.")
    window_end: Year = Field(description="The year growth is measured to.")
    change: GrowthChange = Field(
        default=GrowthChange.RELATIVE,
        description=(
            "How the two endpoint values are compared: 'relative' divides the difference by the "
            "start value and reads a fraction, 0.316 for +31.6%, under RelativeChange, so a share "
            "moving 10% to 15% reads 0.5; "
            "'absolute' subtracts and reads a difference in the input's own unit, so the same move "
            "reads +5 percentage points."
        ),
    )
    rolling: Annotated[RollingWindow | None, HASHED_WHEN_SET] = Field(
        default=None, description=_ROLLING_WINDOW_DESCRIPTION
    )

    @model_validator(mode="after")
    def _window_ends_after_it_starts(self) -> GrowthRequirement:
        if self.window_end <= self.window_start:
            raise ValueError(
                f"growth window must end after it starts; got {self.window_start}-{self.window_end}"
            )
        return self

    @model_validator(mode="after")
    def _rolling_agrees_with_the_years(self) -> GrowthRequirement:
        check_rolling_window(
            self.rolling,
            window_start=self.window_start,
            window_end=self.window_end,
            error=functools.partial(_years_disagree, self.id),
        )
        return self


class _ProviderAligned(TaggedModel):
    """A calculation whose inputs alignment counts on one provider scope.

    A stored plan, or a proposal resent from one, can carry
    `accept_provider_difference`, a field these calculations do not have; it is
    dropped on read, so such a plan validates and its turn amends it.
    """

    @model_validator(mode="before")
    @classmethod
    def _drop_accept_provider_difference(cls, data: Any) -> Any:
        if isinstance(data, dict) and "accept_provider_difference" in data:
            return {
                key: value for key, value in data.items() if key != "accept_provider_difference"
            }
        return data


class ComparisonRequirement(_ProviderAligned):
    """The difference between two requirements' results, at each common period.

    A comparison answers the question and feeds nothing further, so no other
    requirement may read one.
    """

    kind: Literal["comparison"] = Field(
        default="comparison", description="Tags this requirement as a comparison."
    )
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description="The decisions that fixed this requirement's fields.",
    )
    minuend: RequirementSide = Field(
        description="The side the difference starts from: the result is `minuend` minus `subtrahend`."
    )
    subtrahend: RequirementSide = Field(description="The side subtracted from `minuend`.")

    @model_validator(mode="after")
    def _sides_differ(self) -> ComparisonRequirement:
        if (self.minuend.input_id, self.minuend.entity) == (
            self.subtrahend.input_id,
            self.subtrahend.entity,
        ):
            raise ValueError("a comparison's minuend and subtrahend must differ")
        return self


class SumOfRequirement(_ProviderAligned):
    """Two single-series results added together, at each period both report.

    Each side reads one series: one entity's, or a result holding one. A
    period only one side reports is left out of the sum, never counted as
    zero.
    """

    kind: Literal["sum_of"] = Field(
        default="sum_of", description="Tags this requirement as a sum of two series."
    )
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description="The decisions that fixed this requirement's fields.",
    )
    left: RequirementSide = Field(description="One of the two series added together.")
    right: RequirementSide = Field(description="The series added to `left`.")

    @model_validator(mode="after")
    def _sides_read_different_requirements(self) -> SumOfRequirement:
        if self.left.input_id == self.right.input_id:
            raise ValueError(
                "a sum_of adds two different sources, so its sides read different "
                f"requirements; both read {self.left.input_id!r}. To total several entities "
                "of one series, aggregate it"
            )
        return self


class RankRequirement(TaggedModel):
    """Rank `input_id`'s entities against each other.

    Entities tied on value share a rank.
    """

    kind: Literal["rank"] = Field(default="rank", description="Tags this requirement as a rank.")
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description="The decisions that fixed this requirement's fields.",
    )
    input_id: Identifier = Field(description="The requirement whose result this rank orders.")
    direction: RankDirection = Field(
        description="Which end of the ranking comes first: the highest value or the lowest."
    )
    among: RankAmong | None = Field(
        default=None,
        description=(
            "Who this rank compares an entity against: 'named' for exactly the entities a "
            "filter has narrowed to, 'population' for every entity the retrieved definition "
            "holds: every member of the party its `across` states, or, where entities are "
            "named, those entities as the focus among the rest. Unset takes the one value "
            "the input admits: 'named' over an axis a filter narrowed, else 'population'."
        ),
    )
    axis: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        description="Which role dimension of the input this rank keeps; required once the input carries more than one.",
    )
    reduction: Reduction | None = Field(
        default=None,
        description=(
            "How to collapse an entity's rows to one value first. Required when a role "
            "other than the axis holds several parties, to collapse that role's rows, and "
            "when the window leaves an entity more than one row."
        ),
    )
    window_start: Year | None = Field(
        default=None,
        description=(
            "The year this rank's window starts, when it is windowed. The same year as "
            "`window_end` ranks that one year."
        ),
    )
    window_end: Year | None = Field(
        default=None,
        description=(
            "The year this rank's window ends, when it is windowed. The same year as "
            "`window_start` ranks that one year."
        ),
    )
    per_period: bool = Field(
        default=False,
        description="Whether this rank orders each period on its own rather than collapsing the window into one value per entity.",
    )
    limit: Annotated[RankLimit | None, HASHED_WHEN_SET] = Field(
        default=None,
        description=(
            "Keep only the entities ranked at this place or better: 10 with 'highest_first' "
            "is the top 10, 2 with 'lowest_first' the bottom 2. A value shared at the last "
            "place kept keeps every entity sharing it. Applies within each period under "
            "per_period, whose kept rows then carry measured values, not rank positions, and "
            "each entity only in the periods it made the cut. Unset keeps every entity "
            "ranked."
        ),
    )
    rolling: Annotated[RollingWindow | None, HASHED_WHEN_SET] = Field(
        default=None, description=_ROLLING_WINDOW_DESCRIPTION
    )

    @model_validator(mode="after")
    def _window_is_paired_and_ordered(self) -> RankRequirement:
        if (self.window_start is None) != (self.window_end is None):
            raise ValueError("a rank window needs both window_start and window_end, or neither")
        if (
            self.window_start is not None
            and self.window_end is not None
            and self.window_end < self.window_start
        ):
            raise ValueError(
                f"rank window ends before it starts; got {self.window_start}-{self.window_end}"
            )
        return self

    @model_validator(mode="after")
    def _rolling_agrees_with_the_years(self) -> RankRequirement:
        check_rolling_window(
            self.rolling,
            window_start=self.window_start,
            window_end=self.window_end,
            error=functools.partial(_years_disagree, self.id),
        )
        return self


class ShareOfRequirement(_ProviderAligned):
    """The share `numerator` holds of `denominator`, at each period.

    Both sides cover the same years, because a period only one side covers
    has no defined share. Each member's share of all of them, as each donor's
    share of all ODA to one recipient, reads one side as both, keyed by `axis`
    and 'pooled', from a frame keeping that role open, which an aggregate by
    entity sums away. One named member's share divides that member's series
    by every member's total per period.
    """

    kind: Literal["share_of"] = Field(
        default="share_of", description="Tags this requirement as a share_of."
    )
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description="The decisions that fixed this requirement's fields.",
    )
    numerator: RequirementSide = Field(description="The side this share is a share of.")
    denominator: RequirementSide = Field(description="The side `numerator` is divided by.")
    axis: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        description="The role dimension to compute one share per entity on, rather than one figure overall.",
    )
    denominator_scope: DenominatorScope | None = Field(
        default=None,
        description=(
            "Whose total a keyed share divides by: 'per_axis' divides each entity by its own "
            "total, 'pooled' divides every entity by one total summed across the population."
        ),
    )

    @property
    def pools_its_own_axis(self) -> bool:
        """Whether one side is both numerator and denominator, each `axis` member's share of their total."""
        return self.numerator == self.denominator

    @model_validator(mode="after")
    def _sides_differ(self) -> ShareOfRequirement:
        # Keyed by `axis` and pooled across it, one side divides each member by
        # the members' total; read any other way it divides a series by itself.
        if self.pools_its_own_axis and self.denominator_scope is not DenominatorScope.POOLED:
            raise ValueError(
                "a share_of's numerator and denominator must differ, unless it keys that one "
                "side by `axis` with denominator_scope 'pooled', each member's share of the "
                "total across them"
            )
        return self

    @model_validator(mode="after")
    def _denominator_scope_needs_an_axis(self) -> ShareOfRequirement:
        if (self.axis is None) != (self.denominator_scope is None):
            raise ValueError(
                "denominator_scope is stated exactly when axis is: an un-keyed share has one "
                "denominator value and the question does not arise, a keyed share must state it"
            )
        return self


class QuotientRequirement(_ProviderAligned):
    """One measure divided by another, at each period both report.

    For a per-head, per-capita or "divide one by the other" figure, in the
    unit the two compose.
    """

    kind: Literal["quotient_of"] = Field(
        default="quotient_of", description="Tags this requirement as a quotient_of."
    )
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description="The decisions that fixed this requirement's fields.",
    )
    numerator: RequirementSide = Field(description="The side that is divided.")
    denominator: RequirementSide = Field(description="The side `numerator` is divided by.")
    axis: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        description=(
            "The numerator's role dimension to compute one quotient per entity on, rather "
            "than one figure overall. Alone, every entity divides by the denominator's one "
            "total."
        ),
    )
    denominator_axis: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ENTITY_ROLE_CHARS,
        description=(
            "The denominator's name for the same entities, so each divides by its own "
            "counterpart: the role they state there, or 'country' where they state none."
        ),
    )

    @model_validator(mode="after")
    def _sides_differ(self) -> QuotientRequirement:
        if (self.numerator.input_id, self.numerator.entity) == (
            self.denominator.input_id,
            self.denominator.entity,
        ):
            raise ValueError("a quotient_of's numerator and denominator must differ")
        return self

    @model_validator(mode="after")
    def _denominator_axis_needs_an_axis(self) -> QuotientRequirement:
        if self.denominator_axis is not None and self.axis is None:
            raise ValueError(
                "denominator_axis names the denominator's role for the entities axis keys the "
                "numerator by, so it is stated only with axis"
            )
        return self


# analysis-mcp inner-joins on `time_period` and the keys the compiler writes,
# the role pairs `planner.shapes.join_key_pairs` finds. `_join_shape` refuses
# a join with none.
class JoinRequirement(TaggedModel):
    """Join two requirements' results into one frame.

    Only the period and the entities both sides carry survive, so the two
    requirements' periods and entities have to overlap for the join to hold
    anything. A join answers the question and feeds nothing further, so no
    other requirement may read one.
    """

    kind: Literal["join"] = Field(default="join", description="Tags this requirement as a join.")
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description="The decisions that fixed this requirement's fields.",
    )
    left_id: Identifier = Field(description="One of the two requirements this join combines.")
    right_id: Identifier = Field(description="The other requirement this join combines.")

    @model_validator(mode="after")
    def _ids_are_distinct(self) -> JoinRequirement:
        if self.left_id == self.right_id:
            raise ValueError(
                f"a join's left_id and right_id must differ; both are {self.left_id!r}"
            )
        return self


class FilterRequirement(TaggedModel):
    """Keep only `input_id`'s rows that satisfy every one of `predicates`."""

    kind: Literal["filter"] = Field(
        default="filter", description="Tags this requirement as a filter."
    )
    id: Identifier = Field(
        description="This requirement's name; unique within a plan, so a calculation can cite it."
    )
    decision_ids: tuple[Identifier, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS,
        description="The decisions that fixed this requirement's fields.",
    )
    input_id: Identifier = Field(description="The requirement whose rows this filter narrows.")
    predicates: tuple[Predicate, ...] = Field(
        min_length=1,
        max_length=MAX_PREDICATES,
        description=(
            "The conditions a row has to satisfy, all of them, to survive this filter. Years "
            "asked for apart, as 2019 and 2023, are a `period_in` listing them, over a "
            "dataset whose `period` runs from the first to the last."
        ),
    )

    @model_validator(mode="after")
    def _keeps_at_most_one_level(self) -> FilterRequirement:
        levels = [p.level.value for p in self.predicates if isinstance(p, PlaceLevel)]
        if len(levels) > 1:
            raise ValueError(
                f"a filter keeps one level of place, so it states one place_level; got {levels!r}"
            )
        return self

    @model_validator(mode="after")
    def _states_each_predicate_once(self) -> FilterRequirement:
        """Reject a predicate stated twice, which analysis-mcp's filter op spec refuses.

        analysis-mcp compares predicates by their canonical form
        (`analysis_mcp.identity._sorted_unique_predicates`), which sorts an
        entity list, and two predicates equal here compile to one form
        (`compiler.compile._filter_arguments`). So do two whose names
        resolve to one entity, which only the sources show, and the
        compiler refuses those (`compiler.arguments.op_spec_errors`).
        """
        _reject_repeats((predicate_key(p) for p in self.predicates), what="predicate")
        return self


def predicate_key(predicate: Predicate) -> str:
    """`predicate` in a form two statements of it share, its names in any order."""
    if isinstance(predicate, EntityIn):
        predicate = predicate.model_copy(update={"names": tuple(sorted(set(predicate.names)))})
    return predicate.model_dump_json()


DerivedRequirement = (
    AggregateRequirement
    | GrowthRequirement
    | ComparisonRequirement
    | SumOfRequirement
    | RankRequirement
    | ShareOfRequirement
    | QuotientRequirement
    | JoinRequirement
    | FilterRequirement
)

# Pydantic does not discriminate on a default: JSON input has to carry
# `kind` explicitly. Constructing a concrete class from Python still gets
# the field's default, since the discriminator only governs how the union
# picks a member from an already-parsed mapping.
EvidenceRequirement = Annotated[
    DatasetRequirement | DerivedRequirement, Field(discriminator="kind")
]


def is_dataset(requirement: EvidenceRequirement) -> bool:
    """Return whether `requirement` is a `DatasetRequirement`."""
    return isinstance(requirement, DatasetRequirement)


def answer_mode_of(requirements: Sequence[EvidenceRequirement]) -> AnswerMode:
    """The one `AnswerMode` `requirements` validate under as its definition reads.

    `series` where a dataset requirement is unread by every other one, which
    is then the answer and which `computed` refuses; `computed` where every
    dataset requirement feeds a calculation, whose result is the answer.
    """
    read = {input_id for requirement in requirements for input_id in inputs_of(requirement)}
    unread = any(is_dataset(r) and r.id not in read for r in requirements)
    return AnswerMode.SERIES if unread else AnswerMode.COMPUTED


def inputs_of(requirement: EvidenceRequirement) -> tuple[Identifier, ...]:
    """Return the requirement ids `requirement` reads.

    Empty for a dataset requirement, which reads nothing upstream. A
    comparison, sum_of, share_of or quotient_of reads both its sides, a
    comparison's minuend first; a join reads its left and right id; every
    other derived requirement reads its one `input_id`.
    """
    if isinstance(requirement, DatasetRequirement):
        return ()
    if isinstance(requirement, ComparisonRequirement):
        return (requirement.minuend.input_id, requirement.subtrahend.input_id)
    if isinstance(requirement, SumOfRequirement):
        return (requirement.left.input_id, requirement.right.input_id)
    if isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        return (requirement.numerator.input_id, requirement.denominator.input_id)
    if isinstance(requirement, JoinRequirement):
        return (requirement.left_id, requirement.right_id)
    return (requirement.input_id,)


def _find_cycle(requirements_by_id: Mapping[str, EvidenceRequirement]) -> tuple[str, ...] | None:
    """Return one cycle of requirement ids, if the requirements do not form a DAG.

    A depth-first search with a coloring scheme: white is unvisited, gray is
    on the current path, black is fully explored. Finding a gray node again
    while walking `inputs_of` means the path back to it is a cycle. An input
    `requirements_by_id` does not hold reads nothing, so it closes no cycle.
    """
    white, gray, black = 0, 1, 2
    color: dict[str, int] = dict.fromkeys(requirements_by_id, white)
    path: list[str] = []

    def visit(requirement_id: str) -> tuple[str, ...] | None:
        color[requirement_id] = gray
        path.append(requirement_id)
        for input_id in inputs_of(requirements_by_id[requirement_id]):
            if color.get(input_id) == gray:
                return tuple(path[path.index(input_id) :])
            if color.get(input_id) == white:
                found = visit(input_id)
                if found is not None:
                    return found
        path.pop()
        color[requirement_id] = black
        return None

    for requirement_id in requirements_by_id:
        if color[requirement_id] == white:
            found = visit(requirement_id)
            if found is not None:
                return found
    return None


_TERMINAL_REQUIREMENTS: tuple[type, ...] = (ComparisonRequirement, JoinRequirement)

MAX_DECLINE_ASK_CHARS = 300


# `translator.referral.OUTCOME_OF` maps a referral `kind` to its outcome.
class UnsupportedOperation(TitlelessEnum):
    """An ask the system cannot answer, as an `unsupported` answer names it.

    `propose_plan` names one in `detail.operation`; its `translation` names
    one as the `kind` of a referral whose outcome is `unsupported`.
    """

    # Any calculation over a `comparison` or `join` result: both are terminal,
    # so nothing reads either.
    CALCULATION_OVER_COMBINED = "calculation_over_combined"
    # A requirement no operation the translator builds carries out.
    NO_OPERATION_COVERS = "no_operation_covers"
    # An ask search found the data cannot answer as stated.
    UNSUPPORTED_ASK = "unsupported_ask"
    # The parties an ask breaks its answer down by, where no source the ask's
    # own answer pins holds more of them than the answer keeps
    # (`submission.service`).
    BREAKDOWN_NOT_KEPT = "breakdown_not_kept"


# The most declines one plan may carry: one per code for the question as a
# whole and one per code for each ask.
MAX_DECLINES = len(UnsupportedOperation) * (MAX_PLAN_ASKS + 1)


class UnsupportedPlanError(ValueError):
    """A plan rule refused a calculation the system cannot carry out.

    Distinct from a malformed draft. No reshaping of the plan states the
    calculation, so `propose_plan` (`planner.tools.propose`) answers with the
    `unsupported` outcome and requires a `Decline` naming `operation`.
    """

    def __init__(self, operation: UnsupportedOperation, message: str) -> None:
        super().__init__(message)
        self.operation = operation


class Decline(StrictModel):
    """A part of the question the plan leaves unanswered."""

    ask: str = Field(
        min_length=1,
        max_length=MAX_DECLINE_ASK_CHARS,
        description="That part, in the user's words.",
    )
    code: UnsupportedOperation = Field(
        description=(
            "The code of the answer that earned this decline: its `detail.operation`, "
            "its referral `kind`, or the code a replan names; `breakdown_not_kept` "
            "when an `ask_role_dropped` problem names the ask and the source its "
            "answer pins cannot hold that party open."
        )
    )
    ask_ref: Annotated[int | None, HASHED_WHEN_SET] = Field(
        default=None,
        ge=0,
        lt=MAX_PLAN_ASKS,
        description="The number of the ask this declines, when the brief lists asks.",
    )

    @property
    def key(self) -> str:
        """What a plan holds one decline per: its code, and the ask it names if any."""
        return self.code.value if self.ask_ref is None else f"{self.code.value}@{self.ask_ref}"


class AskAnswer(StrictModel):
    """The requirements whose results answer one ask the brief lists."""

    ask: int = Field(ge=0, lt=MAX_PLAN_ASKS, description="The ask's number in the brief.")
    outputs: tuple[Identifier, ...] = Field(
        min_length=1,
        max_length=MAX_PLAN_REQUIREMENTS,
        description=(
            "The `id` of each requirement whose result answers it, whether or not another "
            "requirement reads that result too."
        ),
    )


class AskBreakdown(StrictModel):
    """The parties one ask the brief lists breaks its answer down by, and those it totals across.

    `by` holds one word for each side of the flow: one ask is one output,
    whose flow has one giving and one receiving party, so two words for one
    side (`planner.parties.words_for_one_party`) are two outputs and are
    rejected. `over` may hold several words for one side, as a total of aid
    and debt from every donor and creditor does: a total sums each away. At
    least one of them names a party.
    """

    ask: int = Field(ge=0, lt=MAX_PLAN_ASKS, description="The ask's number in the brief.")
    by: tuple[PartyRole, ...] = Field(
        default=(),
        max_length=len(PARTY_ROLES),
        description="Each party the answer lists one by one, as `search` takes `open_roles`.",
    )
    over: Annotated[tuple[PartyRole, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=len(PARTY_ROLES),
        description="Each party the answer totals across into one figure.",
    )

    @field_validator("by")
    @classmethod
    def _one_word_per_party(cls, by: tuple[PartyRole, ...]) -> tuple[PartyRole, ...]:
        """Reject two words for one side of the flow."""
        if shared := words_for_one_party(by):
            raise ValueError(
                f"{', '.join(shared)} name one side of a flow: an ask breaks down by one "
                "party on each side"
            )
        return by

    @model_validator(mode="after")
    def _names_a_party(self) -> AskBreakdown:
        if not self.by and not self.over:
            raise ValueError("an ask breakdown names at least one party in `by` or `over`")
        return self


class PeriodLicence(StrictModel):
    """A step the user's own words asked to combine its years, as `propose_plan` granted it.

    `propose_plan` writes it, never the model (`period_licences`), and it
    holds while the step keeps this id and `step_kind` and combines its
    years with this `reduction`, over however many years, or is a `rank`
    stating no `reduction` (`period_licences_held`).
    """

    step_id: Identifier = Field(description="The step that combines its years.")
    step_kind: Literal["aggregate", "rank"] = Field(description="The step's kind.")
    reduction: Reduction = Field(description="How the step combines the years.")


class RollingCopy(StrictModel):
    """A requirement `whole_history_split` added, as a copy of one the model wrote.

    `propose_plan` writes it, never the model (`Plan.rolling_copies`).
    """

    copy_id: Identifier = Field(description="The copy's id.")
    origin_id: Identifier = Field(description="The id of the requirement it copies.")


class WholeSum(StrictModel):
    """The aggregate `propose_plan` added to sum the side a whole leaves open.

    A whole (`DatasetRequirement.whole_of`) reads its part with one side of
    the flow taken over every party there. Search compiles it either binding
    that side to one total, as DAC2a binds developing countries, or leaving
    it open with one row per party, as the CRS does over every donor. Where
    it is left open, `propose_plan` adds an aggregate summing it by period
    (`whole_sum`), which every reader of the whole reads in its place
    (`with_whole_sums`). Only `propose_plan` writes it (`Plan.whole_sums`),
    and the model is shown the plan without it (`authored`).

    The aggregate keeps apart every party the whole leaves open beside that
    side, the `across` words of its part on its other sides (`whole_read`),
    one total per party there, as each donor's total over every recipient.
    They are read off the part as the plan states it (`HistorySplit.kept_open`),
    so a part the translator rewrites keeps its sum in step.
    """

    whole_id: Identifier = Field(description="The whole whose open side the aggregate sums.")
    sum_id: Identifier = Field(description="The aggregate's id.")


class FirstYear(StrictModel):
    """The first year on record of the dataset a dataset requirement pins, as `propose_plan` read it.

    `propose_plan` writes it, never the model (`Plan.first_years`). It keys
    on the model's requirement id, which a windowed pin never moves, and a
    copy of the requirement reads its origin's entry.
    """

    requirement_id: Identifier = Field(description="The dataset requirement.")
    year: Year = Field(description="The first year its dataset holds.")


class AsksUnaccountedError(ValueError):
    """A plan leaves an ask the brief lists unaccounted for, or answers or declines one twice.

    `propose_plan` (`planner.tools.propose`) answers it with a typed problem naming the
    asks, so the model adds the missing `answered` or `declined` entry
    rather than reshaping requirements.
    """

    def __init__(
        self, *, asks: Sequence[str], uncovered: Sequence[int], repeated: Sequence[int]
    ) -> None:
        self.uncovered = tuple(uncovered)
        self.repeated = tuple(repeated)
        parts = []
        if self.uncovered:
            parts.append(f"neither answered nor declined: {_named_asks(asks, self.uncovered)}")
        if self.repeated:
            parts.append(f"accounted for more than once: {_named_asks(asks, self.repeated)}")
        super().__init__(
            "every ask the brief lists is answered by one `answered` entry, declined by one "
            "`declined` entry naming it in `ask_ref`, or both when the plan computes part of "
            f"it and the decline names the part it does not; {'; '.join(parts)}"
        )


def _named_asks(asks: Sequence[str], numbers: Iterable[int]) -> str:
    return ", ".join(f"ask {number} ({asks[number]!r})" for number in numbers)


def _check_asks_accounted(
    asks: Sequence[str],
    answered: Sequence[AskAnswer],
    declined: Sequence[Decline],
    dropped: Sequence[int],
    requirements: Sequence[EvidenceRequirement],
) -> None:
    """Reject a plan that leaves an ask unaccounted for, or answers or declines one twice.

    Each ask the brief lists is answered by one `AskAnswer`, declined by one
    `Decline` whose `ask_ref` names it, or both: an answer for the part the
    plan computes and a decline naming, in `Decline.ask`, the part it does
    not. An ask the user's amendment removed (`dropped`) is accounted for
    by that alone, and an answer or decline of it is a repeat. An answer
    names any requirement the plan states, one another requirement reads
    included. `translator.mechanical.build_translation`
    makes each a terminal, so its result reaches the answer. A number past
    the asks listed is a malformed draft. A gap, two answers or two declines
    is `AsksUnaccountedError`.
    """
    answer_numbers = [answer.ask for answer in answered]
    decline_numbers = [decline.ask_ref for decline in declined if decline.ask_ref is not None]
    numbers = answer_numbers + decline_numbers + list(dropped)
    unlisted = sorted(set(numbers) - set(range(len(asks))))
    if unlisted:
        listed = f"numbered 0 to {len(asks) - 1}" if asks else "none"
        raise ValueError(f"the brief lists {len(asks)} asks ({listed}); no ask {unlisted!r}")
    ids = {requirement.id for requirement in requirements}
    outputs = {output for answer in answered for output in answer.outputs}
    if unknown := sorted(outputs - ids):
        raise ValueError(
            f"an ask is answered by requirements this plan does not state: {unknown!r}"
        )
    uncovered = [number for number in range(len(asks)) if number not in numbers]
    repeated = [
        number
        for number in range(len(asks))
        if answer_numbers.count(number) > 1
        or decline_numbers.count(number) > 1
        or (number in dropped and numbers.count(number) > 1)
    ]
    if uncovered or repeated:
        raise AsksUnaccountedError(asks=asks, uncovered=uncovered, repeated=repeated)


class DecisionsUncitedError(ValueError):
    """A plan stating requirements makes decisions none of them cites.

    `slots` are those decisions' slots, sorted (`check_references`).
    """

    def __init__(self, slots: Iterable[str]) -> None:
        self.slots = tuple(sorted(slots))
        super().__init__(f"no evidence requirement cites the decisions {list(self.slots)!r}")


class WholeIsItsMemberError(ValueError):
    """A share or quotient answering an ask that totals across a party divides by its own members of that party.

    `requirement_id` is the share or quotient, `ask` the ask it answers,
    `party` the party the ask totals across, `denominator_id` the dataset
    requirement its denominator reads, and `named` the entities that
    requirement names alone on that side, each of which the numerator names
    too (`check_wholes_span_their_totals`). `propose_plan`
    (`planner.tools.propose`) answers it with a typed problem naming the ways
    out.
    """

    def __init__(
        self,
        *,
        requirement_id: str,
        ask: int,
        ask_text: str,
        party: str,
        denominator_id: str,
        named: Collection[str],
    ) -> None:
        self.requirement_id = requirement_id
        self.ask = ask
        self.party = party
        self.denominator_id = denominator_id
        self.named = tuple(sorted(named))
        super().__init__(
            f"{requirement_id!r} answers ask {ask} ({ask_text!r}), which totals across "
            f"{party}, but its denominator ({denominator_id!r}) names {list(self.named)!r} "
            f"alone as {party}, each of which its numerator names too, so it divides the "
            "member by itself"
        )


class AskRoleDroppedError(ValueError):
    """A plan answers an ask without keeping a party the ask breaks its answer down by.

    `dropped` holds each such ask's dropped parties (`roles_not_kept`) and
    `together` every party of each of those asks that breaks down by both
    parties of a flow, which one output keeps at once, each in the word its
    `AskBreakdown.by` holds. `propose_plan` (`planner.tools.propose`) answers
    it with a typed problem naming each ask and party, so the model keeps
    the party or declines that part.
    """

    def __init__(
        self,
        *,
        asks: Sequence[str],
        dropped: Mapping[int, Sequence[str]],
        together: Mapping[int, Sequence[str]] | None = None,
    ) -> None:
        self.dropped = {number: tuple(roles) for number, roles in dropped.items()}
        self.together = {number: tuple(roles) for number, roles in (together or {}).items()}
        named = "; ".join(
            f"ask {number} ({asks[number]!r}) by {', '.join(roles)}"
            + (
                f", which no one output keeps with the rest of {', '.join(self.together[number])}"
                if number in self.together
                else ""
            )
            for number, roles in self.dropped.items()
        )
        super().__init__(
            "the requirements answering an ask keep each party it breaks down by, open in "
            f"`across` or named in `entities`, and these drop one: {named}"
        )


def roles_not_kept(plan: Plan) -> dict[int, tuple[PartyRole, ...]]:
    """Each ask of `plan.ask_breakdowns` whose answer drops a party it breaks down by, with those parties.

    An output keeps a party when a role dimension of its shape names it, in
    the ask's word or another on the same side of the flow
    (`planner.parties.same_party`), since the frame then holds one row per
    member: a dataset requirement's `across`, or its entities named with
    that role, carried to the output as the shape algebra carries it
    (`frame_shapes`). An output is one flow, with one party on each side,
    so side decides. A
    breakdown's dimension holds a classification's codes and keeps no party. The
    parties of one ask are one result, so an answer keeps the breakdown when
    one of its outputs keeps every party at once; an output per party keeps
    none of the pairs. Otherwise the parties dropped are the ones the output
    keeping the most of them lacks, the first such output on a tie: the
    shortest way to an output that keeps them all. An ask `answered` does
    not answer keeps none.
    """
    if not plan.ask_breakdowns:
        return {}
    shapes = frame_shapes(plan)
    outputs = {answer.ask: answer.outputs for answer in plan.answered}
    dropped: dict[int, tuple[PartyRole, ...]] = {}
    for breakdown in plan.ask_breakdowns:
        kept = [
            [
                dimension.role
                for dimension in shapes[output].roles
                if dimension.role is not None and not dimension.breakdown
            ]
            for output in outputs.get(breakdown.ask, ())
        ]
        lacking = [
            tuple(role for role in breakdown.by if not party_among(role, roles)) for roles in kept
        ]
        if missing := min(lacking, key=len, default=breakdown.by):
            dropped[breakdown.ask] = missing
    return dropped


def _check_asks_keep_their_parties(plan: Plan) -> None:
    """Reject a plan whose answer to an ask drops a party the ask breaks down by.

    Each breakdown names an ask the brief lists, once. An answered ask whose
    answer drops a party, or keeps its parties only in separate outputs
    (`roles_not_kept`), needs a `BREAKDOWN_NOT_KEPT`
    decline naming it, since a decline under another code names another part
    of the ask. Without one the plan raises `AskRoleDroppedError`.
    """
    asks, breakdowns = plan.asks, plan.ask_breakdowns
    numbers = [breakdown.ask for breakdown in breakdowns]
    if unlisted := sorted(set(numbers) - set(range(len(asks)))):
        raise ValueError(f"the brief lists {len(asks)} asks; no breakdown of ask {unlisted!r}")
    _reject_repeats([str(number) for number in numbers], what="ask breakdown")
    exempt = {
        decline.ask_ref
        for decline in plan.declined
        if decline.code is UnsupportedOperation.BREAKDOWN_NOT_KEPT
    }
    answer_numbers = {answer.ask for answer in plan.answered}
    dropped = {
        number: roles
        for number, roles in roles_not_kept(plan).items()
        if number in answer_numbers and number not in exempt
    }
    if dropped:
        together = {
            breakdown.ask: breakdown.by
            for breakdown in breakdowns
            if breakdown.ask in dropped and len(breakdown.by) > 1
        }
        raise AskRoleDroppedError(asks=asks, dropped=dropped, together=together)


def side_entities(
    requirements_by_id: Mapping[str, EvidenceRequirement], side: RequirementSide
) -> tuple[Entity, ...]:
    """The entities a calculation's `side` names, its requirements looked up in `requirements_by_id`.

    A side names the entities of the dataset requirement it reads, directly
    or through aggregates; narrowed to one `entity`, it names the entities
    of that name alone, or that name with no role when it reads no dataset
    requirement naming it. A side reading through any other kind names none.
    """
    dataset = _side_dataset(requirements_by_id, side.input_id)
    entities = () if dataset is None else dataset.entities
    if side.entity is None:
        return entities
    return tuple(entity for entity in entities if entity.name == side.entity) or (
        Entity(name=side.entity),
    )


def _side_dataset(
    requirements_by_id: Mapping[str, EvidenceRequirement], input_id: str
) -> DatasetRequirement | None:
    """The dataset requirement `input_id` reads, directly or through aggregates, or `None` through any other kind."""
    item = requirements_by_id[input_id]
    while isinstance(item, AggregateRequirement):
        item = requirements_by_id[item.input_id]
    return item if isinstance(item, DatasetRequirement) else None


def no_refs(_dataset: DatasetRequirement | None, _entity: Entity) -> frozenset[str]:
    """No graph ref, so the entity is compared by its name (`check_wholes_span_their_totals`)."""
    return frozenset()


def check_wholes_span_their_totals(
    plan: Plan,
    *,
    refs: Callable[[DatasetRequirement | None, Entity], frozenset[str]] = no_refs,
) -> None:
    """Reject a share or quotient whose denominator, on a party its ask totals across, names the numerator's members alone.

    An ask's `over` (`AskBreakdown.over`) is a party its answer totals
    across, as "the share of ODA to Kenya from the United States" totals
    across donors, so a share_of or quotient_of computing that answer, as
    an output of the ask or upstream of one, divides by a whole spanning
    that party. When every entity its denominator names on that side is one
    its numerator names, the whole holds the numerator's members alone and
    the result divides the member by itself, whatever source each side
    reads: the United States' ODA to Kenya over a total naming the United
    States and Kenya. A denominator naming no entity on that side keeps it
    open or reads a source's total, and one naming another entity there
    too, as G7 beside Germany or the United Kingdom beside the United
    States, holds a whole the user may have named; neither is refused. A
    share keyed by that party and pooled across it divides each member by
    the members' total, a whole spanning more than any one member once it
    holds two, so only a pool of one is refused. A share pooling its own
    axis from one side is checked by `_pools_one_member`.

    The check is open where `over` is empty: an ask the orchestrator handed
    with no party totalled across is not checked, which is right for a
    share by measure, as health ODA within all ODA to one donor and
    recipient. The orchestrator states `over` for the side a search's
    `share_of` operation runs over (`harness.orchestrator_tools._breakdowns_missing`).
    An ask listing a party in `by` is answered by an output keeping it
    (`_check_asks_keep_their_parties`), which an unkeyed share does not.

    Each entity is compared by the graph refs `refs` resolves it to, given
    the dataset requirement its side reads, `None` through any other kind,
    and by its name where either entity of a pair resolves none
    (`_among_members`). `Plan` validation resolves none (`no_refs`), so it
    compares names as the plan writes them, and an alias, or a group on one
    side beside its members on the other, is not seen there.
    `submission.service.admit` checks again with the refs each side's pinned
    source resolves its names to, so "United States" and "United States of
    America" compare equal when both resolve to one ref. The requirements
    are those the model wrote (`authored`), so a refusal names its ids.

    Raises:
        WholeIsItsMemberError: For the first such share or quotient.
    """
    over = {breakdown.ask: breakdown.over for breakdown in plan.ask_breakdowns if breakdown.over}
    if not over:
        return
    written = authored(plan).evidence_requirements
    by_id = {requirement.id: requirement for requirement in written}
    for answer in plan.answered:
        words = over.get(answer.ask, ())
        if not words:
            continue
        upstream = {key for output in answer.outputs for key in _upstream(output, by_id)}
        for requirement in written:
            if (
                requirement.id not in upstream
                or not isinstance(requirement, ShareOfRequirement | QuotientRequirement)
                or (isinstance(requirement, ShareOfRequirement) and requirement.pools_its_own_axis)
            ):
                continue
            numerator = side_entities(by_id, requirement.numerator)
            denominator = side_entities(by_id, requirement.denominator)
            numerator_dataset = _side_dataset(by_id, requirement.numerator.input_id)
            dataset = _side_dataset(by_id, requirement.denominator.input_id)
            for word in words:
                held = [(entity, refs(dataset, entity)) for entity in _on_side(denominator, word)]
                part = [
                    (entity, refs(numerator_dataset, entity))
                    for entity in _on_side(numerator, word)
                ]
                if not held or not all(_among_members(one, part) for one in held):
                    continue
                # A pool's members are every ref its entities resolve to, a
                # group counting each of its members, and the names that resolve none.
                members = {ref for _, found in held for ref in found} | {
                    entity.name for entity, found in held if not found
                }
                if len(members) > 1 and _pools_across(requirement, word):
                    continue
                raise WholeIsItsMemberError(
                    requirement_id=requirement.id,
                    ask=answer.ask,
                    ask_text=plan.asks[answer.ask],
                    party=word,
                    denominator_id=requirement.denominator.input_id
                    if dataset is None
                    else dataset.id,
                    named={entity.name for entity, _ in held},
                )


def _pools_across(requirement: ShareOfRequirement | QuotientRequirement, word: str) -> bool:
    """Whether `requirement` is a share keyed by the party `word` names and pooled across it."""
    return (
        isinstance(requirement, ShareOfRequirement)
        and requirement.denominator_scope is DenominatorScope.POOLED
        and requirement.axis is not None
        and same_party(requirement.axis, word)
    )


def _among_members(
    resolved: tuple[Entity, frozenset[str]], part: Sequence[tuple[Entity, frozenset[str]]]
) -> bool:
    """Whether an entity of a whole, with the refs it resolves to, is among the members `part` names.

    By ref, when every ref it resolves to is one `part`'s entities resolve
    to, so a group the part names stands for each of its members; by name,
    against an entity of `part` with the same name where either of the two
    resolves no ref.
    """
    entity, found = resolved
    if found and found <= {ref for _, theirs in part for ref in theirs}:
        return True
    return any(one.name == entity.name for one, theirs in part if not (found and theirs))


def _on_side(entities: Iterable[Entity], word: str) -> tuple[Entity, ...]:
    """The entities of `entities` whose role names the party `word` names (`planner.parties.same_party`)."""
    return tuple(
        entity for entity in entities if entity.role is not None and same_party(entity.role, word)
    )


def _check_asks_across_years(asks: Sequence[str], numbers: Sequence[int]) -> None:
    """Reject a plan whose across-years asks name an ask the brief does not list, or one twice."""
    if unlisted := sorted(set(numbers) - set(range(len(asks)))):
        raise ValueError(
            f"the brief lists {len(asks)} asks; no ask {unlisted!r} to put across years"
        )
    _reject_repeats([str(number) for number in numbers], what="ask across years")


# How a calculation reading a comparison or a join is named to the user.
_READER_PHRASES = {
    "aggregate": "a total or other summary",
    "growth": "a growth rate",
    "rank": "a ranking",
    "share_of": "a share",
    "quotient_of": "a quotient",
    "sum_of": "a sum",
    "filter": "a filter",
    "comparison": "a comparison",
    "join": "a join",
}
_COMBINED_PHRASES = {
    "comparison": "the difference between two series",
    "join": "two series combined",
}


class AnswerMode(TitlelessEnum):
    """What kind of answer a plan's requirements have to add up to.

    `series` answers a question that asks to see a level or a trend: a lone
    dataset requirement, unread by anything else, is itself the answer, its
    frame carrying one series per entity for a chart to draw. `computed`
    answers a question that asks for a figure the series does not state on
    its own -- a difference, growth, share, quotient, rank or total -- so every dataset
    requirement has to feed a calculation; one left unread would leave the
    plan without the figure the question asked for. Either way, `answered`
    may name a dataset requirement a calculation reads.
    """

    SERIES = "series"
    COMPUTED = "computed"


def check_references(
    requirements: Sequence[EvidenceRequirement],
    *,
    slots: Sequence[str],
    declines: Iterable[str],
    made: Collection[str] | None,
) -> None:
    """Reject a plan's parts that do not name each other once each.

    Slots (`slots`), declines by key (`declines`) and requirement ids are
    unique, so a citation is unambiguous. When `made`, every slot the plan
    makes, is given, every citation names one of them. Once `requirements`
    holds any, a requirement cites each of `slots` (`DecisionsUncitedError`),
    and every input a requirement reads names one of `requirements`, with no
    cycle.

    `Plan` validation passes every decision as both `slots` and `made`.
    `propose_plan` checks the model's drafts the same way before any Search
    read the plan waits on (`submission.service._draft_unreferenced`), since
    none of these rules reads a pin.

    Raises:
        DecisionsUncitedError: If a decision of `slots` is cited by none of
            `requirements`.
        ValueError: If any other rule is broken.
    """
    _reject_repeats(slots, what="decision slot")
    _reject_repeats(declines, what="decline")
    _reject_repeats(
        [requirement.id for requirement in requirements], what="evidence requirement id"
    )
    cited = {
        decision_id for requirement in requirements for decision_id in requirement.decision_ids
    }
    if made is not None:
        unknown = sorted(cited - set(made))
        if unknown:
            raise ValueError(
                f"evidence requirements cite decisions the plan does not make: {unknown!r}"
            )
    if requirements:
        uncited = set(slots) - cited
        if uncited:
            raise DecisionsUncitedError(uncited)
    _check_reads_resolve({r.id: r for r in requirements})


def _check_reads_resolve(requirements_by_id: Mapping[str, EvidenceRequirement]) -> None:
    """Reject requirements reading one the plan does not state, or reading in a cycle."""
    read_ids = {
        input_id
        for requirement in requirements_by_id.values()
        for input_id in inputs_of(requirement)
    }
    unknown_inputs = sorted(read_ids - set(requirements_by_id))
    if unknown_inputs:
        raise ValueError(
            f"evidence requirements read requirements this plan does not state: {unknown_inputs!r}"
        )
    check_acyclic(requirements_by_id)


def check_acyclic(requirements_by_id: Mapping[str, EvidenceRequirement]) -> None:
    """Reject requirements reading in a cycle (`_find_cycle`), so a walk down what each
    reads ends. An input `requirements_by_id` does not hold is left for
    `_check_reads_resolve` to refuse.
    """
    cycle = _find_cycle(requirements_by_id)
    if cycle is not None:
        raise ValueError(f"evidence requirements do not form a DAG; cycle: {list(cycle)!r}")


def _check_wholes_name_their_parts(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> None:
    """Reject a `whole_of` that cannot be compiled from its part (`whole_of_fault`)."""
    for requirement in requirements_by_id.values():
        if isinstance(requirement, DatasetRequirement) and (
            fault := whole_of_fault(requirement, requirements_by_id)
        ):
            raise ValueError(fault)


def whole_of_fault(
    whole: DatasetRequirement, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> str | None:
    """Why the `whole_of` `whole` states cannot be compiled from its part, `None` when
    it can or `whole` states none.

    The whole is the total Search derives from the part's pin on one axis,
    so the part is another dataset requirement, itself no whole.
    A whole over every donor or recipient opens the side the part names a
    party on (`_opened_side_fault`). The whole covers the part's parties
    with that side one total (`whole_read`). It
    follows its part wherever the part is counted, so it is read only as
    the denominator of a share or quotient of its part (`_whole_read_fault`).
    """
    if whole.whole_of is None:
        return None
    part_id = whole.whole_of.part
    part = requirements_by_id.get(part_id)
    if not isinstance(part, DatasetRequirement) or part_id == whole.id:
        return (
            f"{whole.id!r} states whole_of part {part_id!r}, which is not another dataset "
            "requirement of this plan"
        )
    if part.whole_of is not None:
        return (
            f"{whole.id!r} states whole_of part {part_id!r}, which is a whole itself; name the "
            "part both are counted from"
        )
    if fault := _opened_side_fault(whole, part, whole.whole_of.axis):
        return fault
    return _whole_read_fault(whole, part_id, requirements_by_id)


def _opened_side_fault(
    whole: DatasetRequirement, part: DatasetRequirement, axis: str
) -> str | None:
    """Why `part` names no party on the side of the flow `whole` opens over every
    `axis`, `None` when it does or `axis` opens no side (`whole_side`)."""
    side = whole_side(axis)
    if side is None:
        return None
    if _sitting_on(part.entities, side):
        return None
    if roleless := [e.name for e in part.entities if e.role is None]:
        return (
            f"{whole.id!r} is the whole of {part.id!r} over every {axis}, and the side of "
            f"{part.id!r}'s entities ({', '.join(sorted(roleless))}) is not stated; state each "
            "entity's role, donor or recipient"
        )
    return (
        f"{whole.id!r} is the whole of {part.id!r} over every {axis}, and {part.id!r} names "
        f"no {axis} to leave open; state the whole over another axis, or a total of its own "
        "without `whole_of`"
    )


def _sits_on(entity: Entity, side: Party) -> bool:
    """Whether `entity`'s role names the party `side`."""
    return entity.role is not None and role_party(entity.role) == side


def _sitting_on(entities: Iterable[Entity], side: Party) -> list[Entity]:
    """The entities of `entities` whose role names the party `side`."""
    return [e for e in entities if _sits_on(e, side)]


def stated_coverage_fault(whole: DatasetRequirement) -> str | None:
    """Why `whole` states who it covers though its `whole_of` derives it, `None` when it
    states nothing or is no whole.

    A whole covers what its part covers, widened on its axis (`whole_read`),
    so `entities` or `across` on it could only disagree with that. A proposal
    stating either is refused (`submission.service._Patch`). A plan stored with
    them keeps them and reads them as derived (`without_stated_coverage`).
    """
    if whole.whole_of is None:
        return None
    stated = [field for field in ("entities", "across") if getattr(whole, field)]
    if not stated:
        return None
    return (
        f"{whole.id!r} states `whole_of`, so it covers what Search derives from its part "
        f"{whole.whole_of.part!r}, its total over every {whole.whole_of.axis}; drop its "
        f"{' and '.join(f'`{field}`' for field in stated)}"
    )


def without_stated_coverage(requirement: EvidenceRequirement) -> EvidenceRequirement:
    """`requirement` without the `entities` and `across` it states where it is a whole
    (`stated_coverage_fault`).

    A proposal stating them is refused (`submission.service._Patch`), and a stored
    plan can still hold them. The stored plan keeps them, since they feed the
    revision its user approved (`plan_revision`), and every reader of the whole's
    coverage derives it from the part (`whole_read`). The planner's view of the
    plan drops them (`harness.planner_adapter.as_authored`), so an amendment
    repeating what it was shown is not refused.
    """
    if (
        not isinstance(requirement, DatasetRequirement)
        or requirement.whole_of is None
        or not (requirement.entities or requirement.across)
    ):
        return requirement
    return requirement.model_copy(update={"entities": (), "across": ()})


def whole_read(whole: DatasetRequirement, part: DatasetRequirement) -> DatasetRequirement:
    """`whole` covering what its part `part` covers, less the side it opens.

    The whole states no `entities` or `across` of its own. It keeps the part's
    entities and `across` words on every role but the side of the flow its
    `WholeOf.axis` opens, which it reads as one total (`opened_role`). A
    provider whole opens no side and covers the part's parties exactly.
    """
    side = whole_side(whole.whole_of.axis) if whole.whole_of is not None else None
    return whole.model_copy(
        update={
            "entities": tuple(e for e in part.entities if side is None or not _sits_on(e, side)),
            "across": tuple(w for w in part.across if side is None or across_party(w) != side),
        }
    )


def opened_role(whole: DatasetRequirement, part: DatasetRequirement) -> str | None:
    """The role phrase of the party `part` names on the side `whole` opens, the
    role the whole reads that side's one total under; `None` for a provider whole."""
    if whole.whole_of is None or (side := whole_side(whole.whole_of.axis)) is None:
        return None
    named = _sitting_on(part.entities, side)
    return named[0].role if named else None


def covered(requirement: DatasetRequirement, plan: Plan) -> DatasetRequirement:
    """Who `requirement` covers, in its own fields. Any requirement but a whole is as stated.

    A whole (`whole_of`) covers what it reads on the source its plan's
    workflow retrieves it from (`whole_on_source`), as the compiler reads it
    (`compiler.compile.wholes_on_their_sources`). Before compile, it reads the
    side it opens open where `plan.whole_sums` sums that side, a copy of the
    whole included.
    """
    if requirement.whole_of is None:
        return requirement
    part = next((r for r in plan.evidence_requirements if r.id == requirement.whole_of.part), None)
    if not isinstance(part, DatasetRequirement):
        return requirement
    origin = copy_origins(plan.rolling_copies).get(requirement.id, requirement.id)
    return whole_on_source(
        requirement,
        part,
        compiled_source(plan, requirement.id),
        summed=any(entry.whole_id == origin for entry in plan.whole_sums),
        part_source=compiled_source(plan, part.id),
    )


def whole_on_source(
    whole: DatasetRequirement,
    part: DatasetRequirement,
    source: SelectedSource | None,
    *,
    summed: bool,
    part_source: SelectedSource | None = None,
) -> DatasetRequirement:
    """`whole`, the whole of `part`, covering what it reads on `source`, the source
    compile retrieves it from, `None` before compile.

    It covers its part's parties less the side it opens (`whole_read`), and on
    that side what the source serves there. Where the source leaves that side
    open (`compiler.sources.open_side_column`), that is the side's word in
    `across`, one row per party there, which the aggregate `propose_plan` added
    sums (`WholeSum`). Otherwise it is the parties the source binds there, as
    entities by their refs, the total Search counts the side as. With no
    source, or a source whose open axes were never read, the side reads open
    where `summed`, as admission read Search's answer for the whole, and as
    `whole_read` reads it otherwise. A provider whole opens no side. On a side
    the whole does not open, the source's parties replace the part's where it
    binds parties other than those `part_source`, the source the part is
    retrieved from, binds there, as DAC2a's provider whole binds all recipients
    for a part to developing countries; where it binds none there, or the
    same, or the part's source is unknown, the part's stay as the part names
    them.
    """
    read = whole_read(whole, part)
    role = opened_role(whole, part)
    if source is None or source.open_entity_axes is None:
        open_side = summed
    else:
        open_side = open_side_column(source.open_entity_axes, role or "") is not None
    if source is not None and part_source is not None:
        opened = role_party(role) if role is not None else None
        for axis in sorted(_WHOLE_SIDE_AXES):
            side = role_party(axis)
            bound = _refs_on(source, side)
            if side != opened and bound and bound != _refs_on(part_source, side):
                read = _side_on_source(read, part, source, axis)
    if role is None:
        return read
    if open_side:
        return read.model_copy(update={"across": (*read.across, role)})
    side = flow_side(role)
    held = [
        Entity(name=entity.label, role=role, dcid=entity.ref)
        for entity in (source.entities if source is not None else ())
        if flow_side(entity.role) == side
    ]
    return read.model_copy(update={"entities": (*read.entities, *held)})


def _refs_on(source: SelectedSource, side: Party | None) -> set[str]:
    """The refs of the entities `source` binds on the side of the flow `side`."""
    return {entity.ref for entity in source.entities if role_party(entity.role) == side}


def _side_on_source(
    read: DatasetRequirement, part: DatasetRequirement, source: SelectedSource, axis: str
) -> DatasetRequirement:
    """`read` covering on the side of the flow `axis` names ("recipient") the parties
    `source` binds there, as entities by their refs under the role phrase `part` names
    that side by, else `axis`, in place of the entities and `across` words it held
    there. An axis naming no side leaves `read` as it is."""
    side = role_party(axis)
    if side is None:
        return read
    named = _sitting_on(part.entities, side)
    role = named[0].role if named else axis
    held = [
        Entity(name=entity.label, role=role, dcid=entity.ref)
        for entity in source.entities
        if role_party(entity.role) == side
    ]
    return read.model_copy(
        update={
            "entities": (*(e for e in read.entities if not _sits_on(e, side)), *held),
            "across": tuple(w for w in read.across if across_party(w) != side),
        }
    )


def compiled_source(plan: Plan, requirement_id: str) -> SelectedSource | None:
    """The source `plan`'s workflow retrieves `requirement_id` from, `None` before
    compile or where no step retrieves it. A whole's (`DatasetRequirement.whole_of`)
    is viewed with its part's name facts (`compiler.sources.named_by_part`), as
    compile read it, so the names it keeps from its part read as the part's search
    bound them. The sources are read once per plan (`_compiled_sources`)."""
    return _compiled_sources(plan).get(requirement_id)


# `_compiled_sources` by the id of the plan it read, with a weak reference to that
# plan, so a card render reads each plan's sources once and a dropped plan's go.
_COMPILED_SOURCES: dict[int, tuple[weakref.ref[Plan], dict[str, SelectedSource]]] = {}


def _compiled_sources(plan: Plan) -> dict[str, SelectedSource]:
    """The source `plan`'s workflow retrieves each requirement from, by requirement
    id, each whole's viewed with its part's (`compiled_source`); empty before
    compile."""
    key = id(plan)
    held = _COMPILED_SOURCES.get(key)
    if held is not None and held[0]() is plan:
        return held[1]
    sources: dict[str, SelectedSource] = {}
    if plan.workflow is not None:
        for binding in plan.workflow.evidence_bindings:
            source = plan.workflow.source_of(binding.step_id)
            if source is not None:
                sources.setdefault(binding.requirement_id, source)
    stated = {r.id: r for r in plan.evidence_requirements}
    viewed = dict(sources)
    for whole in stated.values():
        if not isinstance(whole, DatasetRequirement) or whole.whole_of is None:
            continue
        part = stated.get(whole.whole_of.part)
        if not isinstance(part, DatasetRequirement) or part.whole_of is not None:
            continue
        whole_source, part_source = sources.get(whole.id), sources.get(part.id)
        if whole_source is not None and part_source is not None:
            viewed[whole.id] = named_by_part(
                whole_source, part_source, opened=whole_side(whole.whole_of.axis)
            )
    _COMPILED_SOURCES[key] = (
        weakref.ref(plan, lambda _, key=key: _COMPILED_SOURCES.pop(key, None)),
        viewed,
    )
    return viewed


def _stored_source(plan: Plan, requirement_id: str) -> SelectedSource | None:
    """The source `plan`'s workflow stores for the step retrieving `requirement_id`,
    `None` before compile or where no step retrieves it."""
    if plan.workflow is None:
        return None
    step_id = next(
        (
            binding.step_id
            for binding in plan.workflow.evidence_bindings
            if binding.requirement_id == requirement_id
        ),
        None,
    )
    return None if step_id is None else plan.workflow.source_of(step_id)


def wholes_as_read(
    requirements_by_id: Mapping[str, EvidenceRequirement], *, summed: Collection[str] = ()
) -> dict[str, EvidenceRequirement]:
    """`requirements_by_id` with each whole whose part it holds read before compile
    (`whole_on_source`), the side it opens open, one row per party there, where
    `summed` names it, one an aggregate sums the open side of (`WholeSum`)."""
    read: dict[str, EvidenceRequirement] = dict(requirements_by_id)
    for requirement_id, requirement in requirements_by_id.items():
        if not isinstance(requirement, DatasetRequirement) or requirement.whole_of is None:
            continue
        part = requirements_by_id.get(requirement.whole_of.part)
        if not isinstance(part, DatasetRequirement) or part.whole_of is not None:
            continue
        read[requirement_id] = whole_on_source(
            requirement, part, None, summed=requirement_id in summed
        )
    return read


def _whole_and_part(
    requirements_by_id: Mapping[str, EvidenceRequirement], whole_id: str
) -> tuple[DatasetRequirement, DatasetRequirement] | None:
    """The whole `whole_id` names and its part, both dataset requirements of
    `requirements_by_id`; `None` where either is not."""
    whole = requirements_by_id.get(whole_id)
    if not isinstance(whole, DatasetRequirement) or whole.whole_of is None:
        return None
    part = requirements_by_id.get(whole.whole_of.part)
    return (whole, part) if isinstance(part, DatasetRequirement) else None


def whole_sum(
    whole: DatasetRequirement, part: DatasetRequirement, entry: WholeSum
) -> AggregateRequirement:
    """The aggregate `entry` names, summing the side `whole`, the whole of `part`, opens.

    It sums by period, keeping every party the whole names on its other
    sides and each party it leaves open there (`whole_read`), and its
    breakdown's codes, so its result is the whole as the plan reads it,
    that side one total.
    """
    read = whole_read(whole, part)
    group_by: tuple[GroupBy, ...] = (GroupBy.PERIOD,)
    if read.entities or read.across:
        group_by = (GroupBy.PERIOD, GroupBy.ENTITY)
    elif read.breakdown is not None:
        group_by = (GroupBy.PERIOD, GroupBy.BREAKDOWN)
    return AggregateRequirement(
        id=entry.sum_id, input_id=whole.id, reduction=Reduction.SUM, group_by=group_by
    )


def whole_sums_made(
    requirements: Sequence[EvidenceRequirement], sums: Iterable[WholeSum]
) -> tuple[WholeSum, ...]:
    """The entries of `sums` whose aggregate `with_whole_sums` adds to `requirements`:
    each naming a whole `requirements` states with its part."""
    by_id = {requirement.id: requirement for requirement in requirements}
    return tuple(entry for entry in sums if _whole_and_part(by_id, entry.whole_id) is not None)


def with_whole_sums(
    requirements: Sequence[EvidenceRequirement], sums: Iterable[WholeSum]
) -> list[EvidenceRequirement]:
    """`requirements` with the aggregate each of `sums` names (`whole_sum`) placed after
    its whole, and every other requirement reading the whole reading the aggregate.

    A planner's aggregate over the whole reads the added one too. A sum whose
    whole `requirements` does not state, or states without its part, is left
    out.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    made: dict[str, AggregateRequirement] = {
        entry.whole_id: whole_sum(*pair, entry)
        for entry in sums
        if (pair := _whole_and_part(by_id, entry.whole_id)) is not None
    }
    renamed = {whole_id: aggregate.id for whole_id, aggregate in made.items()}
    summed: list[EvidenceRequirement] = []
    for requirement in requirements:
        summed.append(_reading(requirement, renamed))
        if requirement.id in made:
            summed.append(made[requirement.id])
    return summed


def without_whole_sums(
    requirements: Sequence[EvidenceRequirement], sums: Iterable[WholeSum]
) -> list[EvidenceRequirement]:
    """`requirements` without the aggregates `sums` names, each reader of one reading its
    whole again: the inverse of `with_whole_sums`."""
    wholes = sum_origins(sums)
    return [
        _reading(requirement, wholes)
        for requirement in requirements
        if requirement.id not in wholes
    ]


def sum_origins(sums: Iterable[WholeSum]) -> dict[str, str]:
    """Each aggregate's id in `sums` mapped to its whole's, the requirement outward text
    names in its place (`authored_text`)."""
    return {entry.sum_id: entry.whole_id for entry in sums}


def _dataset_reach(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> Callable[[str], set[str]]:
    """The dataset requirements a requirement or input reads, directly or through
    the calculations between, by its id."""
    reads: dict[str, Sequence[str]] = {
        input_id: ()
        for requirement in requirements_by_id.values()
        for input_id in inputs_of(requirement)
    }
    reads |= {rid: inputs_of(requirement) for rid, requirement in requirements_by_id.items()}

    def datasets(node: str) -> set[str]:
        return {
            rid
            for rid in reached(node, reads)
            if isinstance(requirements_by_id.get(rid), DatasetRequirement)
        }

    return datasets


def requirements_over(
    whole_id: str, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> set[str]:
    """The ids of the whole `whole_id` and of every calculation over it alone, such as
    the whole summed by year: the reads that end in a divisor of the part."""
    datasets = _dataset_reach(requirements_by_id)
    return {rid for rid in requirements_by_id if datasets(rid) == {whole_id}}


def _whole_read_fault(
    whole: DatasetRequirement,
    part_id: str,
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> str | None:
    """Why `whole`, the whole of `part_id`, is read other than as the denominator of a
    share or quotient of its part, `None` when it is read only so.

    The whole is read directly or through calculations over it alone, such
    as the whole summed by year. Each such read ends in a share or quotient
    whose denominator reads it and whose numerator reads no dataset but the
    part, directly or summed the same way. Anything else reading it, and a
    read that ends unread, takes a plain total of its own.
    """
    datasets = _dataset_reach(requirements_by_id)
    over_whole = requirements_over(whole.id, requirements_by_id)
    readers: dict[str, list[EvidenceRequirement]] = {rid: [] for rid in over_whole}
    for reader in requirements_by_id.values():
        for input_id in inputs_of(reader):
            if input_id in readers:
                readers[input_id].append(reader)
    rule = (
        f"{whole.id!r} states `whole_of`, so it is read only as the denominator of a "
        f"share_of or quotient_of whose numerator is its part {part_id!r}"
    )
    for read_id in sorted(over_whole):
        if not readers[read_id]:
            return (
                f"{rule}, and nothing reads {read_id!r}. For a total of its own, state a "
                "plain total: another dataset requirement without `whole_of`"
            )
        for reader in readers[read_id]:
            if reader.id in over_whole or (
                isinstance(reader, ShareOfRequirement | QuotientRequirement)
                and reader.denominator.input_id == read_id
                and datasets(reader.numerator.input_id) == {part_id}
            ):
                continue
            return (
                f"{rule}, and {reader.id!r} reads {read_id!r} otherwise. For "
                f"{reader.id!r}, state a plain total: another dataset requirement without "
                "`whole_of`, read in its place"
            )
    return None


def _check_requirement_graph(
    requirements_by_id: dict[str, EvidenceRequirement],
    *,
    answer_mode: AnswerMode,
    whole_history: Mapping[str, int],
    origins: Mapping[str, str],
    summed: Collection[str] = (),
    kept_open: Mapping[str, tuple[str, ...]] | None = None,
) -> None:
    """Reject requirements that do not agree with each other.

    The requirements read only requirements they state and form a DAG
    (`_check_reads_resolve`, which `Plan` runs on the requirements the model
    wrote; a copy the split adds reads only copies and their origins).
    Nothing reads a comparison or a join -- both are terminal, and a calculation over either is `UnsupportedPlanError`, the one
    rule here that refuses what the system cannot do rather than a malformed
    draft -- and every requirement's output shape is legal
    under `planner.shapes.rejects`: a side's entity or a rank axis names a
    role the shape it reads actually carries, a growth window fits that
    shape's own period and keeps both its years there as newer data arrives
    (`planner.shapes.growth_endpoint_leaves`), and a rank without a reduction leaves one value per
    entity to rank on. A period that follows the newest data rests only on
    dataset requirements stating `period_end_open`
    (`_check_rolling_reads_open_periods`), and every period a run reads from
    one newest year states that year, one the datasets it rests on hold
    (`_check_rolling_years_agree`). An `ne`
    removes a fixed year from fixed years (`_check_exclusions_fixed`).
    `whole_history`, `origins`, `summed` and `kept_open` are as `_build_shapes`
    takes them.

    Under `AnswerMode.SERIES`, a dataset requirement left unread by every
    other requirement is legal: it is the answer. Under `AnswerMode.COMPUTED`,
    the same requirement is rejected -- a retrieved series carries a
    reference and statistics, not the figure a computed answer asks for.
    """
    requirements = tuple(requirements_by_id.values())
    read_ids = {input_id for requirement in requirements for input_id in inputs_of(requirement)}
    terminal_kinds = {r.id: r.kind for r in requirements if isinstance(r, _TERMINAL_REQUIREMENTS)}
    over_combined = sorted(
        f"{_READER_PHRASES[reader.kind]} of {_COMBINED_PHRASES[terminal_kinds[input_id]]} "
        f"({reader.id!r} reads {input_id!r})"
        for reader in requirements
        for input_id in inputs_of(reader)
        if input_id in terminal_kinds
    )
    if over_combined:
        raise UnsupportedPlanError(
            UnsupportedOperation.CALCULATION_OVER_COMBINED,
            "this system cannot compute a calculation over the result of a comparison or a "
            f"join: {'; '.join(over_combined)}",
        )
    if answer_mode == AnswerMode.COMPUTED:
        # A copy read stands for its origin read in the plan the model wrote.
        read_ids |= {origins[input_id] for input_id in read_ids if input_id in origins}
        unread_datasets = sorted(
            r.id for r in requirements if is_dataset(r) and r.id not in read_ids
        )
        if unread_datasets:
            raise ValueError(
                "answer_mode is computed, so a retrieved series carries a reference and "
                "statistics, not the figure the question asks for; unread dataset "
                f"requirements: {unread_datasets!r}"
            )
    _check_exclusions_fixed(requirements_by_id)
    _check_rolling_reads_open_periods(requirements_by_id)
    _check_rolling_years_agree(requirements_by_id)
    _build_shapes(
        requirements_by_id,
        whole_history=whole_history,
        origins=origins,
        summed=summed,
        kept_open=kept_open,
    )


def rolls(requirement: EvidenceRequirement) -> bool:
    """Whether a period `requirement` states follows the newest data."""
    if isinstance(requirement, GrowthRequirement | RankRequirement):
        return requirement.rolling is not None
    if isinstance(requirement, FilterRequirement):
        return any(
            isinstance(predicate, PeriodThreshold) and predicate.rolling is not None
            for predicate in requirement.predicates
        )
    return False


# The comparisons under which a threshold's year is the earliest year kept.
_LOWER_BOUND_OPS = frozenset({"gt", "gte", "eq"})


def rolls_from_its_start(requirement: EvidenceRequirement) -> bool:
    """Whether the earliest year `requirement` reads follows the newest data.

    A growth or a rank whose `rolling` names `window_start`, and a filter
    whose rolling threshold keeps the years at or after it. Such a
    requirement can read a year earlier than its dataset's stated period,
    once the newest year the data holds sits behind the one the plan read.
    """
    if isinstance(requirement, GrowthRequirement | RankRequirement):
        return requirement.rolling is not None and requirement.rolling.window_start is not None
    if isinstance(requirement, FilterRequirement):
        return any(
            isinstance(predicate, PeriodThreshold)
            and predicate.rolling is not None
            and predicate.op in _LOWER_BOUND_OPS
            for predicate in requirement.predicates
        )
    return False


def dataset_roots(
    requirements_by_id: Mapping[str, EvidenceRequirement], requirement_id: str
) -> frozenset[str]:
    """The ids of the dataset requirements `requirement_id`'s result rests on, itself included."""
    requirement = requirements_by_id[requirement_id]
    if isinstance(requirement, DatasetRequirement):
        return frozenset({requirement_id})
    return frozenset().union(
        *(dataset_roots(requirements_by_id, input_id) for input_id in inputs_of(requirement))
    )


def reached(node: str, reads: Mapping[str, Iterable[str]]) -> set[str]:
    """`node` and every node it reads under `reads`, directly or through others."""
    found: set[str] = set()
    pending = [node]
    while pending:
        current = pending.pop()
        if current not in found:
            found.add(current)
            pending.extend(reads[current])
    return found


def rolling_groups(
    reads: Mapping[str, Iterable[str]], *, rolling: Sequence[str]
) -> list[list[str]]:
    """`rolling` split into the groups that count from one newest year.

    Two nodes share a group when some node of `reads` reads both, directly
    or through others, and the relation is transitive. Each group and the
    list of them keep the order of `rolling`. A plan's requirements and a
    workflow's steps group alike (`compiler.rolling.anchor_groups`), so the
    rule a plan is held to is the one its run resolves by.
    """
    group_of = {node: {node} for node in rolling}
    for node in reads:
        below = reached(node, reads)
        together = [member for member in rolling if member in below]
        merged = set().union(*(group_of[member] for member in together))
        for member in merged:
            group_of[member] = merged
    return [
        [member for member in rolling if member in group_of[node]]
        for node in rolling
        if node == min(group_of[node], key=rolling.index)
    ]


def anchored_over(
    reads: Mapping[str, Iterable[str]], *, rolling: Sequence[str], retrievals: Collection[str]
) -> dict[str, frozenset[str]]:
    """The retrievals each node of `reads` has the newest year it counts from resolved over.

    A node counts from the newest year of the one group of `rolling` it
    reaches (`rolling_groups`), and the run resolves that year over the
    retrievals the group's members reach, whatever reads them beside or
    above (`compiler.rolling.anchor_groups`). A node reaching no rolling
    node maps to an empty set.
    """
    found = dict.fromkeys(reads, frozenset[str]())
    for members in rolling_groups(reads, rolling=rolling):
        below = set().union(*(reached(member, reads) for member in members))
        roots = frozenset(below.intersection(retrievals))
        for node in reads:
            if not reached(node, reads).isdisjoint(members):
                found[node] = roots
    return found


def _rolling_reads(
    requirements_by_id: Mapping[str, EvidenceRequirement], *, joining: str | None = None
) -> tuple[dict[str, tuple[Identifier, ...]], list[str]]:
    """What each requirement reads, and the requirements that roll, `joining` among them when named."""
    reads = {
        requirement_id: inputs_of(requirement)
        for requirement_id, requirement in requirements_by_id.items()
    }
    rolling = [
        requirement_id
        for requirement_id, requirement in requirements_by_id.items()
        if rolls(requirement) or requirement_id == joining
    ]
    return reads, rolling


def passes_observation_years(
    requirements_by_id: Mapping[str, EvidenceRequirement], reader_id: str, dataset_id: str
) -> bool:
    """Whether `reader_id` reads dataset requirement `dataset_id` through steps that keep its years.

    Every step on the way, `dataset_id` included and `reader_id` left out,
    has to pass the years each row was observed in up to the next: a growth
    does not, nor does a step that combines the years it reads
    (`_licence_for`), and a two-sided step does only when both its sides
    do. A start that follows the newest data, read through such steps,
    bounds the years the dataset holds; read above a collapse, it bounds
    the years the collapse picked or summed, and the dataset keeps its
    stated period (`whole_history_split`).
    """
    return any(
        dataset_id in dataset_roots(requirements_by_id, input_id)
        and _keeps_observation_years(requirements_by_id, input_id)
        for input_id in inputs_of(requirements_by_id[reader_id])
    )


def _keeps_observation_years(
    requirements_by_id: Mapping[str, EvidenceRequirement], step_id: str
) -> bool:
    """Whether `step_id` and every step it is computed from pass their input's years on (`passes_observation_years`)."""
    step = requirements_by_id[step_id]
    if isinstance(step, DatasetRequirement):
        return True
    if isinstance(step, GrowthRequirement) or _licence_for(step) is not None:
        return False
    return all(
        _keeps_observation_years(requirements_by_id, input_id) for input_id in inputs_of(step)
    )


class HistorySplit(NamedTuple):
    """A plan's requirements once every read of a dataset's whole history serves only its rolling-start readers.

    `requirements` are the requirements as split, `copies` each clone with
    its origin (the plan's own `rolling_copies` first), and `whole_history`
    each dataset requirement read from its first year on record, by id,
    with that year, the year its shape starts at (`_build_shapes`).
    `first_years_read` names the model's dataset requirements whose first
    year the split reads, and `first_year_unknown` those of them the plan's
    `first_years` holds no year for (`whole_history_split`). `summed` names
    each whole an aggregate sums the open side of (`Plan.whole_sums`), a copy
    of one included, `sums` those aggregates, and `kept_open` maps each such
    aggregate, a copy of one included, to the parties it keeps open, read off
    its whole's part (`whole_sum`, `split_of`).
    """

    requirements: tuple[EvidenceRequirement, ...]
    copies: tuple[RollingCopy, ...]
    whole_history: dict[str, int]
    first_years_read: tuple[str, ...]
    first_year_unknown: tuple[str, ...]
    summed: frozenset[str] = frozenset()
    sums: tuple[WholeSum, ...] = ()
    kept_open: Mapping[str, tuple[str, ...]] = {}

    def origins(self) -> dict[str, str]:
        """Each clone's id mapped to its origin's."""
        return copy_origins(self.copies)

    def names(self) -> dict[str, str]:
        """Each id the model did not write mapped to the requirement outward text names
        in its place: a clone's to its origin's, an added aggregate's to its whole's,
        and a clone of an added aggregate to that aggregate's whole."""
        wholes = sum_origins(self.sums)
        clones = {copy: wholes.get(origin, origin) for copy, origin in self.origins().items()}
        return clones | wholes

    def summing(self) -> frozenset[str]:
        """The ids `names` maps to a whole because they sum it: each added aggregate
        and each clone of one (`authored_text`'s `sums`)."""
        wholes = sum_origins(self.sums)
        return frozenset(wholes) | {
            copy for copy, origin in self.origins().items() if origin in wholes
        }


def copy_origins(copies: Iterable[RollingCopy]) -> dict[str, str]:
    """Each copy's id in `copies` mapped to the id of the requirement it copies."""
    return {copy.copy_id: copy.origin_id for copy in copies}


def origin_of(split: HistorySplit, step_id: str) -> str:
    """The id of the model's requirement `step_id` copies, or the whole an added
    aggregate sums (`WholeSum`), or `step_id` itself where it is neither.

    Outward text names a step by it: a refusal's requirement ids and the
    dataset requirement a period-reduction gap reads.
    """
    return split.names().get(step_id, step_id)


def authored_text(
    text: str, origins: Mapping[str, str], *, sums: Collection[str] = frozenset()
) -> str:
    """`text` naming, in place of each copy `origins` maps, the requirement it copies.

    `origins` maps each copy's id to its origin's (`copy_origins`,
    `HistorySplit.names`), and each aggregate `propose_plan` added to sum a
    whole to the whole (`sum_origins`). Each copy id is matched as a whole identifier in
    prose, so an id the model wrote that only starts with one
    (`aid_history_2` beside `aid_history`) keeps its name, and so does a ref
    holding one: a path or dcid segment (`dc/topic/aid_history`,
    `/aid_history.csv`) or a prefixed name (`dc:aid_history`), where a `/`,
    `.` or `:` joins it to another identifier character or a `/` follows.
    `sums` are the ids of `origins` that sum their whole (`HistorySplit.summing`).
    Where `text` names one of them beside its whole, it reads "the sum of" the
    whole, inside the quotes around the id, so the sentence still tells the
    two apart.
    Outward text built on the split plan reads through it: the refusals its
    rules raise (`Plan`'s validation), the referrals the translator hands
    back (`translator.tool.authored_answer`), and the prose of what a run
    reports (`harness.graph.plan_done.authored_report`).
    """
    if not origins:
        return text
    copy_id = re.compile(
        "(['\"`]?)" + _identifier_in_prose("|".join(map(re.escape, origins))) + r"\1"
    )
    beside = {
        hidden
        for hidden in sums
        if hidden in origins
        and re.search(_identifier_in_prose(re.escape(origins[hidden])), text) is not None
    }

    def named(match: re.Match[str]) -> str:
        quote, hidden = match[1], match[2]
        name = f"{quote}{origins[hidden]}{quote}"
        return f"the sum of {name}" if hidden in beside else name

    return copy_id.sub(named, text)


def _identifier_in_prose(alternatives: str) -> str:
    """A pattern matching one of `alternatives` as a whole identifier in prose, in a
    group of its own, as `authored_text` reads ids."""
    return rf"(?<![A-Za-z0-9_/.:])({alternatives})(?![A-Za-z0-9_/]|[.:][A-Za-z0-9_])"


def whole_history_split(
    requirements: Sequence[EvidenceRequirement],
    *,
    answering: Collection[str],
    first_years: Iterable[FirstYear],
    copies: Iterable[RollingCopy],
) -> HistorySplit:
    """`requirements` split so a dataset read from its first year serves only its rolling-start readers.

    A dataset requirement D stating `period_end_open` is read from its first
    year on record by its rolling-start readers R: each requirement
    `rolls_from_its_start` holds for that reads D through steps keeping its
    years (`passes_observation_years`). Its first year is the one
    `first_years` holds for D, or for the origin `copies` names when D is a
    clone. Where that year is at or after D's stated start, the whole
    history and the stated period hold the same rows and nothing splits.

    Otherwise let H be the steps on R's paths from D, D included and R left
    out, and O those of H that a step outside H and R reads or that answer
    the plan (`answering`). With O empty, D itself is the whole-history
    read. Else O and every step of H a step of O is computed from are each
    copied under the first free id of `{stem}_history`, `{stem}_history_2`
    and on (`stem` the origin's first 52 characters), placed after the
    origin, with each input among them naming its copy, and every other
    step of H and every reader in R reading a step among them reads its
    copy instead. The copy of D is the whole-history read, and the
    originals keep their stated years for every other reader. Nothing is
    dropped, so no origin is left unread.

    On its own output, with its `copies`, it changes nothing, since every
    whole-history read is then read only by its rolling-start readers and
    the steps between.
    """
    years = {entry.requirement_id: entry.year for entry in first_years}
    made = list(copies)
    origins = copy_origins(made)
    split = list(requirements)
    whole: dict[str, int] = {}
    read: list[str] = []
    unknown: list[str] = []
    datasets = [r for r in requirements if isinstance(r, DatasetRequirement) and r.period_end_open]
    for dataset in datasets:
        by_id = {requirement.id: requirement for requirement in split}
        readers = {
            reader.id
            for reader in split
            if rolls_from_its_start(reader)
            and passes_observation_years(by_id, reader.id, dataset.id)
        }
        if not readers:
            continue
        origin = origins.get(dataset.id, dataset.id)
        read.append(origin)
        first_year = years.get(origin)
        if first_year is None:
            unknown.append(origin)
            continue
        if first_year >= dataset.period.start:
            continue
        cloned, rerouted = _history_copies(by_id, dataset.id, readers=readers, answering=answering)
        if not cloned:
            whole[dataset.id] = first_year
            continue
        split = _with_copies(split, cloned, rerouted=rerouted)
        made.extend(RollingCopy(copy_id=copy_id, origin_id=step_id) for step_id, copy_id in cloned)
        whole[dict(cloned)[dataset.id]] = first_year
    return HistorySplit(
        requirements=tuple(split),
        copies=tuple(made),
        whole_history=whole,
        first_years_read=tuple(read),
        first_year_unknown=tuple(unknown),
    )


def _history_copies(
    requirements_by_id: Mapping[str, EvidenceRequirement],
    dataset_id: str,
    *,
    readers: Collection[str],
    answering: Collection[str],
) -> tuple[list[tuple[str, str]], set[str]]:
    """The steps `whole_history_split` copies for `dataset_id`, each with its copy's id, and the steps to read the copies.

    The copies are in plan order, and none where no step between the
    dataset and its rolling-start `readers` is read by anything else or
    answers the plan. The steps to read them are the `readers` and the
    steps between left uncopied.
    """
    reads_of: dict[str, list[str]] = {step_id: [] for step_id in requirements_by_id}
    for requirement in requirements_by_id.values():
        for input_id in inputs_of(requirement):
            reads_of[input_id].append(requirement.id)
    between = {
        step_id
        for reader in readers
        for step_id in _upstream(reader, requirements_by_id)
        if step_id not in readers and dataset_id in _upstream(step_id, requirements_by_id)
    }
    shared = {
        step_id
        for step_id in between
        if step_id in answering
        or any(user not in between and user not in readers for user in reads_of[step_id])
    }
    if not shared:
        return [], set()
    copied = between & set().union(*(_upstream(step_id, requirements_by_id) for step_id in shared))
    taken = set(requirements_by_id)
    cloned = [
        (step_id, _copy_id(step_id, taken)) for step_id in requirements_by_id if step_id in copied
    ]
    return cloned, (between - copied) | set(readers)


def _copy_id(origin_id: str, taken: set[str]) -> str:
    """The first free id of `{stem}_history`, `{stem}_history_2` and on, which it then takes."""
    stem = origin_id[:52]
    copy_id = next(
        candidate
        for candidate in itertools.chain(
            (f"{stem}_history",), (f"{stem}_history_{n}" for n in itertools.count(2))
        )
        if candidate not in taken
    )
    taken.add(copy_id)
    return copy_id


def _with_copies(
    requirements: Sequence[EvidenceRequirement],
    cloned: Sequence[tuple[str, str]],
    *,
    rerouted: Collection[str],
) -> list[EvidenceRequirement]:
    """`requirements` with each step of `cloned` followed by its copy, and each step `rerouted` reading the copies."""
    renamed = dict(cloned)
    split: list[EvidenceRequirement] = []
    for requirement in requirements:
        if requirement.id in rerouted:
            split.append(_reading(requirement, renamed))
            continue
        split.append(requirement)
        if requirement.id in renamed:
            copy = _reading(requirement, renamed).model_copy(update={"id": renamed[requirement.id]})
            split.append(copy)
    return split


def _reading(requirement: EvidenceRequirement, renamed: Mapping[str, str]) -> EvidenceRequirement:
    """`requirement` reading, for each input `renamed` names, the requirement it maps to."""
    if isinstance(requirement, DatasetRequirement) or renamed.keys().isdisjoint(
        inputs_of(requirement)
    ):
        return requirement

    def side(read: RequirementSide) -> RequirementSide:
        return read.model_copy(update={"input_id": renamed.get(read.input_id, read.input_id)})

    if isinstance(requirement, ComparisonRequirement):
        update: dict[str, object] = {
            "minuend": side(requirement.minuend),
            "subtrahend": side(requirement.subtrahend),
        }
    elif isinstance(requirement, SumOfRequirement):
        update = {"left": side(requirement.left), "right": side(requirement.right)}
    elif isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        update = {
            "numerator": side(requirement.numerator),
            "denominator": side(requirement.denominator),
        }
    elif isinstance(requirement, JoinRequirement):
        update = {
            "left_id": renamed.get(requirement.left_id, requirement.left_id),
            "right_id": renamed.get(requirement.right_id, requirement.right_id),
        }
    else:
        update = {"input_id": renamed.get(requirement.input_id, requirement.input_id)}
    return requirement.model_copy(update=update)


def _check_rolling_reads_open_periods(
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> None:
    """Reject a period that follows the newest data over a dataset retrieved with a closed end.

    A dataset retrieved over fixed years never holds a later one, so a
    relative period over it would stop moving at the plan's own end year.

    Raises:
        RollingPlanError: `RollingIssue.NEEDS_OPEN_PERIOD`, naming the dataset
            requirements to state `period_end_open` on.
    """
    fixed_end = {
        requirement.id
        for requirement in requirements_by_id.values()
        if isinstance(requirement, DatasetRequirement) and not requirement.period_end_open
    }
    closed: set[str] = set()
    readers: list[str] = []
    for requirement in requirements_by_id.values():
        if not rolls(requirement):
            continue
        unopened = dataset_roots(requirements_by_id, requirement.id) & fixed_end
        if unopened:
            closed |= unopened
            readers.append(requirement.id)
    if closed:
        raise RollingPlanError(
            RollingIssue.NEEDS_OPEN_PERIOD,
            f"{sorted(readers)!r} state a period that follows the newest data, over "
            f"{sorted(closed)!r}, retrieved with a fixed end year; state `period_end_open` "
            "on those dataset requirements, or drop `rolling` for fixed years",
            requirement_ids=sorted(closed),
            fault=OpenPeriodFault.DATASET_CLOSED,
        )


def _rolling_years(requirement: EvidenceRequirement) -> list[tuple[int, RelativePeriod]]:
    """Each year `requirement` states that follows the newest data, with its relative period."""
    if isinstance(requirement, GrowthRequirement | RankRequirement):
        rolling = requirement.rolling
        if rolling is None:
            return []
        bounds = (
            (requirement.window_start, rolling.window_start),
            (requirement.window_end, rolling.window_end),
        )
        return [
            (year, period) for year, period in bounds if year is not None and period is not None
        ]
    if isinstance(requirement, FilterRequirement):
        return [
            (predicate.year, predicate.rolling)
            for predicate in requirement.predicates
            if isinstance(predicate, PeriodThreshold) and predicate.rolling is not None
        ]
    return []


def _check_rolling_years_agree(requirements_by_id: Mapping[str, EvidenceRequirement]) -> None:
    """Reject rolling years that stand for different newest years where a run reads one, or for one the data lacks.

    The run resolves one newest year for each group of rolling requirements
    (`rolling_groups`, as `compiler.rolling.anchor_groups` groups their
    steps) and writes every rolling year of the group as that year moved by
    its offset (`compiler.rolling.resolved_arguments`). Every rule here
    reads the years a plan states, so all of a group's rolling years state
    one newest year (`RelativePeriod.latest_implied_by`): within one filter
    or window, and across the steps one result reads. That year is one the
    datasets the group rests on hold today: no later than the last year of
    any of their periods, the years Search found them over. A newest year
    before it stays, since translation restates a group's rolling years from
    the newest year at least half its series hold where that is earlier than
    the last year Search states (`restated_to_anchors`).

    Raises:
        RollingPlanError: `RollingIssue.YEARS_DISAGREE`, naming the group's
            requirements.
    """
    reads, rolling = _rolling_reads(requirements_by_id)
    for members in rolling_groups(reads, rolling=rolling):
        implied = {
            member: sorted(
                {
                    period.latest_implied_by(year)
                    for year, period in _rolling_years(requirements_by_id[member])
                }
            )
            for member in members
        }
        newest = {year for years in implied.values() for year in years}
        if len(newest) > 1:
            stated = "; ".join(f"{member!r} {years!r}" for member, years in implied.items())
            raise RollingPlanError(
                RollingIssue.YEARS_DISAGREE,
                f"{members!r} count from one newest year, and their rolling years, less their "
                f"offsets, give different ones ({stated}); state each rolling year as the "
                "newest year the data holds today moved by its offset",
                requirement_ids=members,
            )
        held = min(
            root.period.end
            for member in members
            for root_id in dataset_roots(requirements_by_id, member)
            if isinstance(root := requirements_by_id[root_id], DatasetRequirement)
        )
        if any(year > held for year in newest):
            raise RollingPlanError(
                RollingIssue.YEARS_DISAGREE,
                f"{members!r} state rolling years, less their offsets, as newest year {min(newest)}, "
                f"after {held}, the last year the datasets they read hold; state each rolling "
                "year as the newest year the data holds today moved by its offset",
                requirement_ids=members,
            )


def _check_exclusions_fixed(requirements_by_id: Mapping[str, EvidenceRequirement]) -> None:
    """Reject a filter's `ne` that follows the newest data, or that reads years newer data moves.

    A rolling `ne` removes another year each time newer data arrives. Over
    a dataset retrieved with `period_end_open`, a year a fixed `ne` removes
    can become the newest year, or the year a later bound that follows the
    newest data names, which then holds no row. So an `ne` names a fixed
    year over datasets of fixed years alone.

    Raises:
        RollingPlanError: `RollingIssue.EXCLUSION_ROLLS`, naming the filters.
    """
    open_ends = {
        requirement.id
        for requirement in requirements_by_id.values()
        if isinstance(requirement, DatasetRequirement) and requirement.period_end_open
    }
    refused = sorted(
        requirement.id
        for requirement in requirements_by_id.values()
        if isinstance(requirement, FilterRequirement)
        and any(
            isinstance(predicate, PeriodThreshold)
            and predicate.op == "ne"
            and (
                predicate.rolling is not None
                or not open_ends.isdisjoint(dataset_roots(requirements_by_id, requirement.id))
            )
            for predicate in requirement.predicates
        )
    )
    if refused:
        raise RollingPlanError(
            RollingIssue.EXCLUSION_ROLLS,
            f"{refused!r} remove a year with `ne` that follows the newest data, or from a "
            "dataset retrieved with `period_end_open`, so newer data can make the removed year "
            "the one a step reads; state `ne` on a fixed "
            "year over datasets retrieved without `period_end_open`, and to leave out the "
            "newest year keep the years up to the one before it with op `lte` and `rolling` "
            "at offset -1",
            requirement_ids=refused,
        )


def frame_shapes(plan: Plan) -> dict[str, FrameShape]:
    """Return each requirement's output shape, by id, for a plan that already validated.

    The shapes are those of the plan as it runs (`split_of`), so they hold
    a key for each copy the split adds beside the plan's own requirements.
    """
    return _split_shapes(split_of(plan))


def _split_shapes(split: HistorySplit) -> dict[str, FrameShape]:
    """The shapes of `split`'s requirements, each whole-history read starting at its first year."""
    return _build_shapes(
        {requirement.id: requirement for requirement in split.requirements},
        whole_history=split.whole_history,
        origins=split.origins(),
        summed=split.summed,
        kept_open=split.kept_open,
    )


def _build_shapes(
    requirements_by_id: dict[str, EvidenceRequirement],
    *,
    whole_history: Mapping[str, int],
    origins: Mapping[str, str],
    summed: Collection[str] = (),
    kept_open: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, FrameShape]:
    """Walk every requirement in the order the plan states them, each after its inputs
    (`requirement_step_order`), rejecting an illegal shape as it is found.

    Each requirement's output shape is computed from its inputs' -- already
    built, since the walk is topological -- through the one transform
    `planner.shapes` states for its kind, after `planner.shapes.rejects`
    confirms the input may feed it. Nothing here skips a check for want of a
    single upstream dataset requirement to walk to: a role dimension always
    names exactly one, by construction of every transform. `whole_history`
    names each dataset requirement read from the first year its dataset
    holds on record, with that year, where its shape starts
    (`_dataset_shape`). Every other one starts at its stated period. A
    whole covers what its part covers (`wholes_as_read`), and one `summed`
    names reads the side it opens open, for the aggregate `propose_plan`
    added to sum (`WholeSum`), which keeps apart the parties `kept_open`
    names for it.
    `origins` maps each copy `whole_history_split` added to the requirement
    it copies, which a refusal names in its place: a copy reads other
    years than its origin, and the model wrote only the origin. A copy
    that is not a dataset requirement passes its input's years on
    (`passes_observation_years`), so it writes no span named for itself,
    and its shape is built under its origin's id.

    Raises:
        RollingPlanError: `RollingIssue.SIDE_UNANCHORED`, naming the first
            two-sided step pairing an open side with a side on a newest year
            not resolved over it (`planner.shapes.anchor_misses`), or
            `RollingIssue.YEARS_RUN_OUT`, naming the first step whose years
            newer data leaves empty (`planner.shapes.years_run_out`), or
            the first growth whose window year newer data takes out of its
            input (`planner.shapes.growth_endpoint_leaves`).
    """
    requirements_by_id = wholes_as_read(requirements_by_id, summed=summed)
    reads, rolling = _rolling_reads(requirements_by_id)
    over = anchored_over(
        reads,
        rolling=rolling,
        retrievals=[
            requirement_id
            for requirement_id, requirement in requirements_by_id.items()
            if isinstance(requirement, DatasetRequirement)
        ],
    )
    shapes_by_id: dict[str, FrameShape] = {}
    for requirement_id in requirement_step_order(requirements_by_id):
        requirement = requirements_by_id[requirement_id]
        named = origins.get(requirement_id, requirement_id)
        if named != requirement_id and not isinstance(requirement, DatasetRequirement):
            requirement = requirement.model_copy(update={"id": named})
        shape = _shape_of(
            requirement,
            shapes_by_id,
            requirements_by_id,
            first_year=whole_history.get(requirement_id),
            summed=requirement_id in summed,
            kept_open=(kept_open or {}).get(requirement_id, ()),
        )
        sides = [shapes_by_id[input_id] for input_id in reads[requirement_id]]
        missed = anchor_misses(sides, over[requirement_id]) if len(sides) > 1 else None
        if missed is not None:
            raise RollingPlanError(
                RollingIssue.SIDE_UNANCHORED,
                f"{named!r}: {missed}",
                requirement_ids=[named],
            )
        run_out = years_run_out(shape)
        if run_out is not None:
            raise RollingPlanError(
                RollingIssue.YEARS_RUN_OUT,
                f"{named!r}: {run_out}",
                requirement_ids=[named],
            )
        shapes_by_id[requirement_id] = shape
    return shapes_by_id


def requirement_step_order(requirements_by_id: Mapping[str, EvidenceRequirement]) -> list[str]:
    """Every requirement id in the order `requirements_by_id` holds them, each after
    every id it reads, one per requirement.

    A post-order depth-first walk taking the requirements in the order the
    mapping holds them, the order the plan states them, and each one's inputs
    (`inputs_of`) in the order it reads them. So `_build_shapes` meets the
    steps the model wrote in the order it wrote them, each after its inputs.
    An input missing from `requirements_by_id` is skipped. Assumes the
    requirements form a DAG, which `_check_reads_resolve` guarantees by calling
    `_find_cycle` before shapes are built.
    """
    order: list[str] = []
    visited: set[str] = set()

    def visit(requirement_id: str) -> None:
        if requirement_id in visited or requirement_id not in requirements_by_id:
            return
        visited.add(requirement_id)
        for input_id in inputs_of(requirements_by_id[requirement_id]):
            visit(input_id)
        order.append(requirement_id)

    for requirement_id in requirements_by_id:
        visit(requirement_id)
    return order


def _dataset_shape(
    requirement: DatasetRequirement, *, first_year: int | None, opened: str | None = None
) -> FrameShape:
    """The shape a fresh retrieval carries: one role dimension per role phrase the entities
    state, then one open dimension per `across` word, then the breakdown's.

    A whole's side it opens is one more role dimension, closed, under the
    role phrase `opened` (`opened_role`), read as the side's one total.

    A role phrase one entity states alone, not as a set's members, is
    `single`. The plan cannot tell whether Search binds the name to one party,
    so `submission.service._rank_roles_expand` and the compiler check it. The
    opened side is not `single`, since no entity of the whole states it and
    `_rank_roles_expand` has no name to check, and a rank over another of the
    whole's roles states a reduction.

    Its years run on past `period` with `period_end_open`, and start at
    `first_year` for a read of its dataset's whole history, the first year
    the dataset holds on record (`_build_shapes`).

    A requirement reading its source's StatVars separately carries an
    uncounted number of measures (`None`): the plan has no source yet to
    count them from, and a source binding one StatVar gives it one, so no
    single-measure verb refuses it here. The compiler counts them once the
    source is known and refuses a family of several there
    (`compiler.shapes`). Summed or unset, it carries one, and so does a
    breakdown, which sums the family within each code.
    """
    role_names = sorted(
        {entity.role for entity in requirement.entities} | ({opened} if opened else set()),
        key=lambda role: (role is None, role),
    )
    stating = Counter(entity.role for entity in requirement.entities)
    roles = tuple(
        RoleDimension(
            role=name,
            requirement_id=requirement.id,
            place=place_role(name),
            single=stating[name] == 1
            and not any(entity.members for entity in requirement.entities if entity.role == name),
        )
        for name in role_names
    )
    roles = (
        *roles,
        *(
            RoleDimension(
                role=word,
                requirement_id=requirement.id,
                open=True,
                place=place_role(word),
                level_filterable=True,
            )
            for word in requirement.across
        ),
    )
    if requirement.breakdown is not None:
        breakdown = RoleDimension(
            role=requirement.breakdown.dimension.value,
            requirement_id=requirement.id,
            breakdown=True,
        )
        roles = (*roles, breakdown)
    separate = requirement.stat_vars is StatVarReading.SEPARATE and requirement.breakdown is None
    measures = None if separate else 1
    return retrieved(
        requirement_id=requirement.id,
        roles=roles,
        period=retrieved_period(requirement, first_year=first_year),
        measures=measures,
        end_open=requirement.period_end_open,
    )


def repinned(
    requirement: DatasetRequirement, spec_id: str, exact_codes: frozenset[str]
) -> DatasetRequirement:
    """`requirement` pinned to `spec_id`, a dataset code chose in place of the one it named.

    The source it stated goes with the pin it left: `source`, `source_ref`
    and `source_exclude`, and `source_code` unless `exact_codes`, the codes
    `spec_id` is exactly (`exact_codes`), hold it. Discovery checks a pin
    against a stated source and searches again by it when they differ, so a
    pin a scope switch (`harness.graph.switch`) or `propose_plan`'s alignment
    (`submission.service._aligned_bases`) chose would otherwise be searched
    back to the dataset it replaced.
    """
    update: dict[str, Any] = {
        "source_spec_id": spec_id,
        "source": None,
        "source_ref": None,
        "source_exclude": False,
    }
    if requirement.source_code not in exact_codes:
        update["source_code"] = None
    return requirement.model_copy(update=update)


def exact_codes(block: Mapping[str, Any] | None) -> frozenset[str]:
    """The publisher codes the dataset of the spec block `block` is exactly, none when it
    cannot be read (`compiler.sources.source_from_spec_block`)."""
    if block is None:
        return frozenset()
    try:
        return frozenset(source_from_spec_block(block).exact_codes)
    except ValueError:
        return frozenset()


def retrieved_period(requirement: DatasetRequirement, *, first_year: int | None) -> Period:
    """The years a retrieval of `requirement` reads.

    Its stated period, started at `first_year` for a read of its dataset's
    whole history (`HistorySplit.whole_history`). The plan's shapes and the
    compiler's both start a retrieval here, so both check a growth window
    against the same years (`planner.shapes.window_outside`).
    """
    if first_year is None:
        return requirement.period
    return Period(start=first_year, end=requirement.period.end)


def _aggregate_shape(
    requirement: AggregateRequirement, input_shape: FrameShape, *, kept_open: Collection[str] = ()
) -> FrameShape:
    by_entity = GroupBy.ENTITY in requirement.group_by
    by_period = GroupBy.PERIOD in requirement.group_by
    by_breakdown = GroupBy.BREAKDOWN in requirement.group_by
    reason = shape_rejects(
        ShapeVerb.AGGREGATE,
        input_shape,
        by_entity=by_entity,
        by_period=by_period,
        by_breakdown=by_breakdown,
        reduction=requirement.reduction,
        kept_open=kept_open,
    )
    if reason is not None:
        raise ValueError(f"{requirement.id!r}: {reason}")
    return aggregated(
        input_shape,
        reduction=requirement.reduction,
        by_entity=by_entity,
        by_period=by_period,
        by_breakdown=by_breakdown,
        kept_open=kept_open,
        step_id=requirement.id,
    )


def _growth_shape(requirement: GrowthRequirement, input_shape: FrameShape) -> FrameShape:
    window = Period(start=requirement.window_start, end=requirement.window_end)
    reason = shape_rejects(ShapeVerb.GROWTH, input_shape, change=requirement.change, window=window)
    if reason is not None:
        raise ValueError(f"{requirement.id!r}: {reason}")
    outside = window_outside(input_shape, window)
    if outside is not None:
        raise ValueError(f"{requirement.id!r}'s {outside}")
    leaves = growth_endpoint_leaves(input_shape, window, requirement.rolling)
    if leaves is not None:
        raise RollingPlanError(
            RollingIssue.YEARS_RUN_OUT,
            f"{requirement.id!r}: {leaves}",
            requirement_ids=[requirement.id],
        )
    return grown(
        input_shape,
        change=requirement.change,
        window=window,
        rolling=requirement.rolling,
        step_id=requirement.id,
    )


def _selected_role(roles: Sequence[RoleDimension], axis: str | None) -> RoleDimension:
    """Return the role dimension `axis` selects, once `shapes.rejects` has confirmed it may.

    `shapes.rejects` is what proves `axis` (or the lone role, when `axis` is
    `None`) resolves to exactly one dimension of `roles`; this only repeats
    that resolution (`shapes.role_named`), to read a field off the one it
    finds.
    """
    selected = roles[0] if axis is None else role_named(roles, axis)
    assert selected is not None
    return selected


def _rank_shape(requirement: RankRequirement, input_shape: FrameShape) -> FrameShape:
    window = (
        Period(start=requirement.window_start, end=requirement.window_end)
        if requirement.window_start is not None and requirement.window_end is not None
        else None
    )
    reason = shape_rejects(
        ShapeVerb.RANK,
        input_shape,
        axis=requirement.axis,
        among=requirement.among,
        window=window,
        per_period=requirement.per_period,
        reduction=requirement.reduction,
        rolling=requirement.rolling,
    )
    if reason is not None:
        raise ValueError(f"{requirement.id!r}: {reason}")
    axis_role = _selected_role(input_shape.roles, requirement.axis)
    if requirement.among is None:
        raise ValueError(
            f"{requirement.id!r} states no `among`, and axis {axis_role.role!r} admits only "
            f"among={_admitted_among(axis_role).value!r}; state it"
        )
    if requirement.among is RankAmong.NAMED and not axis_role.narrowed:
        raise ValueError(
            f"{requirement.id!r} states among='named', but axis {axis_role.role!r} carries no "
            "narrowing filter; a named rank needs a visible FilterRequirement with an EntityIn "
            "on that role, or state among='population' instead"
        )
    reduction_reason = _rank_reduction_reason(requirement, input_shape)
    if reduction_reason is not None:
        raise ValueError(reduction_reason)
    return ranked(
        input_shape,
        axis=requirement.axis,
        window=window,
        per_period=requirement.per_period,
        limit=requirement.limit,
        rolling=requirement.rolling,
        step_id=requirement.id,
    )


def _admitted_among(axis_role: RoleDimension) -> RankAmong:
    """The one `among` a rank over `axis_role` may state.

    A filter that narrowed the axis to named entities leaves only them to
    rank, so the rank is 'named', and `_rank_shape` refuses 'named' over an
    axis no filter narrowed. Over any other axis the rank is 'population',
    which `planner.shapes.rejects` refuses over a narrowed one.
    """
    return RankAmong.NAMED if axis_role.narrowed else RankAmong.POPULATION


def ranks_among_settled(
    requirements: Sequence[EvidenceRequirement],
    *,
    graph: Sequence[EvidenceRequirement],
    first_years: Sequence[FirstYear] = (),
) -> list[EvidenceRequirement]:
    """`requirements`, each rank stating no `among` given the one its input admits.

    `graph` is every requirement the plan will state, which a rank's input
    chain is read from. The input's shape is built from the requirements
    that chain reads alone (`_build_shapes`), each dataset requirement
    `first_years` names starting at its first year on record, as the split
    can read it (`whole_history_split`), and gives `_admitted_among` the
    axis the rank keeps. A rank whose input shape cannot be built, or whose
    axis names no role of it, keeps `among` unset, and `Plan` validation
    refuses the fault that stops it.
    """
    by_id = {requirement.id: requirement for requirement in graph}
    whole_history = {first.requirement_id: first.year for first in first_years}
    settled: list[EvidenceRequirement] = []
    for requirement in requirements:
        among = (
            _among_of_input(requirement, by_id, whole_history)
            if isinstance(requirement, RankRequirement) and requirement.among is None
            else None
        )
        settled.append(
            requirement if among is None else requirement.model_copy(update={"among": among})
        )
    return settled


def _among_of_input(
    rank: RankRequirement,
    by_id: Mapping[str, EvidenceRequirement],
    whole_history: Mapping[str, int],
) -> RankAmong | None:
    """The `among` `rank`'s input admits, or `None` when its shape or axis cannot be read."""
    chain: dict[str, EvidenceRequirement] = {}
    pending = [rank.input_id]
    while pending:
        requirement_id = pending.pop()
        if requirement_id in chain or requirement_id not in by_id:
            continue
        chain[requirement_id] = by_id[requirement_id]
        pending.extend(inputs_of(by_id[requirement_id]))
    try:
        shapes = _build_shapes(
            chain,
            whole_history={key: year for key, year in whole_history.items() if key in chain},
            origins={},
        )
    except ValueError:
        return None
    shape = shapes.get(rank.input_id)
    if shape is None:
        return None
    if rank.axis is None:
        axis_role = shape.roles[0] if len(shape.roles) == 1 else None
    else:
        axis_role = role_named(shape.roles, rank.axis)
    return None if axis_role is None else _admitted_among(axis_role)


def _other_roles_single(requirement: RankRequirement, input_shape: FrameShape) -> bool:
    """Whether every role of `input_shape` but the one `requirement` ranks by is `single`."""
    axis_role = (
        None if requirement.axis is None else role_named(input_shape.roles, requirement.axis)
    )
    return axis_role is not None and all(
        role.single for role in input_shape.roles if role is not axis_role
    )


def rank_single_roles(plan: Plan) -> list[tuple[RankRequirement, RoleDimension]]:
    """Each rank of `plan` stating no `reduction` over an input of several roles, with each other role it rests on.

    Plan validation admits such a rank only where every other role is
    `single` (`_rank_reduction_reason`); whether each name binds one party
    is a fact of the source (`submission.service._rank_roles_expand`). The
    shapes are those of the plan as it runs (`split_of`), which validation
    built, and each rank and role is named by the model's requirement
    (`origin_of`), once.
    """
    split = split_of(plan)
    shapes = _split_shapes(split)
    found: dict[tuple[str, str | None, str], tuple[RankRequirement, RoleDimension]] = {}
    for requirement in split.requirements:
        if not isinstance(requirement, RankRequirement) or requirement.reduction is not None:
            continue
        shape = shapes.get(requirement.input_id)
        if shape is None or len(shape.roles) < 2 or requirement.axis is None:
            continue
        rank = plan.requirement(origin_of(split, requirement.id))
        assert isinstance(rank, RankRequirement)
        axis_role = role_named(shape.roles, requirement.axis)
        for role in shape.roles:
            if role is axis_role or not role.single:
                continue
            origin = replace(role, requirement_id=origin_of(split, role.requirement_id))
            found.setdefault((rank.id, origin.role, origin.requirement_id), (rank, origin))
    return list(found.values())


def _rank_reduction_reason(requirement: RankRequirement, input_shape: FrameShape) -> str | None:
    """Return why `requirement` needs a reduction it does not state, or `None` when it has enough.

    A rank orders entities by one value each. An axis over an input carrying
    more than one role needs a reduction, in either mode, to collapse the
    other roles' rows to one value per axis entity per (period, in
    per-period mode), unless each other role is `single` and so holds one
    row per axis entity already. Short of that, `per_period=True` ranks each period on
    its own and never needs a reduction just to collapse years together;
    `per_period=False` needs one unless its input holds one row per entity,
    or the years of its input its window keeps (`_years_read`) are one and
    newer data adds none: a 2020-2025 window over 2015-2020 ranks each
    entity's 2020 row. 2024 alone today is 2024 and 2025 once 2025 arrives
    when the window's end alone follows the newest data, or when nothing
    fixes the last year of a dataset retrieved with no end year. A window
    stays one year with both ends fixed on it, or both following the newest
    data at one offset.
    """
    if requirement.reduction is not None:
        return None
    if len(input_shape.roles) > 1 and not _other_roles_single(requirement, input_shape):
        return (
            f"{requirement.id!r} ranks by axis {requirement.axis!r} over an input carrying more "
            "than one role, which needs a reduction to collapse the other role's rows to one "
            "value per axis entity"
        )
    if requirement.per_period or input_shape.one_row_per_entity:
        return None
    held = _years_read(requirement, input_shape)
    if held is None or not held.several:
        return None
    if not held.follows_newest:
        return (
            f"{requirement.id!r} ranks entities over {held.phrase()} with no reduction, so no "
            "entity has a single value to rank on; to rank one year set window_start and "
            "window_end to that year, or, only for an ask marked (across years), state a "
            "reduction to combine the years"
        )
    return (
        f"{requirement.id!r} ranks entities over {held.phrase()} with no reduction, so no "
        "entity keeps a single value to rank on; to rank one year state window_start and "
        "window_end on that year, with `rolling` unset for a fixed year or naming both at "
        "one offset for a year that follows the newest data, or, only for an ask marked "
        "(across years), state a reduction to combine the years"
    )


def stated_under(entity: Entity, role: str | None) -> bool:
    """Whether the phrase `role` names the dimension `entity` sits on; any does when `role` is `None`.

    The rule is `planner.shapes.roles_named`'s: a phrase names the role it
    equals, and a place word names the place dimension, whose entities
    state no role or a place phrase.
    """
    if role is None or entity.role == role:
        return True
    return across_party(role) == "place" and place_role(entity.role)


def entities_named(requirement: DatasetRequirement, name: str, role: str | None) -> list[Entity]:
    """The entities of `requirement` called `name`, under `role` when one is given (`stated_under`)."""
    return [
        entity
        for entity in requirement.entities
        if entity.name == name and stated_under(entity, role)
    ]


def unknown_names(
    names: Iterable[str], role: str | None, requirements: Sequence[DatasetRequirement]
) -> list[str]:
    """Each of `names` that none of `requirements` states, under `role` when one is given.

    A filter keeps entities by the names the requirements behind its input
    state. A name they do not state matches no row the compiler can write,
    since a breakdown's codes are no entities and analysis-mcp matches the
    code labels apis decodes, which no plan knows. `_filter_shape` refuses such a
    filter and `compiler.compile` reports it as `unknown_entity`.
    """
    return [
        name
        for name in names
        if not any(entities_named(requirement, name, role) for requirement in requirements)
    ]


def stated_names(requirements: Sequence[DatasetRequirement], role: str | None) -> list[str]:
    """Every entity name `requirements` state, under `role` when one is given, sorted.

    What a refusal of `unknown_names` lists as the names a filter may keep.
    """
    return sorted(
        {
            entity.name
            for requirement in requirements
            for entity in requirement.entities
            if stated_under(entity, role)
        }
    )


def _requirements_behind(
    shape: FrameShape, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> list[DatasetRequirement]:
    """The dataset requirements whose entities `shape`'s role dimensions hold, each once.

    A frame with no role dimension resting on one retrieval answers with
    that retrieval's requirement; one resting on several holds one series
    and no entity to name.
    """
    ids = list(dict.fromkeys(role.requirement_id for role in shape.roles))
    if not ids and len(shape.roots) == 1:
        ids = list(shape.roots)
    return [
        requirement
        for requirement_id in ids
        if isinstance(requirement := requirements_by_id[requirement_id], DatasetRequirement)
    ]


def _check_filter_names_known(
    requirement: FilterRequirement,
    input_shape: FrameShape,
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> None:
    """Reject an `EntityIn` naming what no requirement behind the filter's input states (`unknown_names`)."""
    behind = _requirements_behind(input_shape, requirements_by_id)
    for predicate in requirement.predicates:
        if not isinstance(predicate, EntityIn):
            continue
        unknown = unknown_names(predicate.names, predicate.role, behind)
        if not unknown:
            continue
        under = f" under role {predicate.role!r}" if predicate.role is not None else ""
        stated = stated_names(behind, predicate.role)
        codes = predicate.role is not None and any(
            role.breakdown for role in roles_named(input_shape.roles, predicate.role)
        )
        remedy = (
            f"; {predicate.role!r} is a breakdown, whose codes are no entities a filter keeps: "
            "to read one code, state a dataset requirement whose measure names it, or keep "
            "every code"
            if codes
            else ""
        )
        raise ValueError(
            f"{requirement.id!r} keeps {unknown!r}{under}, which no requirement behind "
            f"{requirement.input_id!r} names; the entities they name{under} are "
            f"{stated!r}{remedy}"
        )


def _filter_shape(
    requirement: FilterRequirement,
    input_shape: FrameShape,
    requirements_by_id: Mapping[str, EvidenceRequirement],
) -> FrameShape:
    _check_filter_names_known(requirement, input_shape, requirements_by_id)
    years = year_filter(input_shape.period, requirement.predicates, drift=input_shape.drift)
    if isinstance(years, str):
        raise ValueError(f"{requirement.id!r}: {years}")
    levels = level_filter(input_shape.roles, requirement.predicates)
    if isinstance(levels, str):
        raise ValueError(f"{requirement.id!r}: {levels}")
    reason = shape_rejects(
        ShapeVerb.FILTER,
        input_shape,
        place_level=keeps_one_level(requirement.predicates),
        place_level_available=levels.available,
        period_threshold=states_period_threshold(requirement.predicates),
        years=years,
    )
    if reason is not None:
        raise ValueError(f"{requirement.id!r}: {reason}")
    narrowed_roles = tuple(p.role for p in requirement.predicates if isinstance(p, EntityIn))
    return filtered(
        input_shape,
        narrowed_roles=narrowed_roles,
        years=years,
        levelled_role_keys=levels.role_keys,
    )


def keeps_one_level(predicates: Iterable[Predicate]) -> bool:
    """Whether `predicates` state a `PlaceLevel`, which keeps one level of place."""
    return any(isinstance(predicate, PlaceLevel) for predicate in predicates)


def states_period_threshold(predicates: Iterable[Predicate]) -> bool:
    """Whether `predicates` state a `PeriodThreshold` or a `PeriodIn`, which read each row's year."""
    return any(isinstance(predicate, PeriodThreshold | PeriodIn) for predicate in predicates)


def _check_side_entity_is_named(
    requirement_id: str,
    field: str,
    side: RequirementSide,
    side_shape: FrameShape,
    requirements_by_id: dict[str, EvidenceRequirement],
    *,
    keyed: str | None = None,
    one_figure: bool = False,
    keyable: bool = False,
) -> None:
    """Reject `side` narrowed to an entity none of its shape's role dimensions' requirements name,
    or read whole over a dimension nobody named.

    A side naming no entity is one series on every dimension but the one
    `keyed` names, so an open dimension left on it is refused
    (`planner.shapes.open_on_whole_side`), as the compiler refuses it.
    `one_figure` is whether the reader takes one figure from each side, and
    `keyable` whether `side` is an un-keyed reader's numerator, which `axis`
    would key (`planner.shapes.open_whole_side_reason`).
    """
    if side.entity is None:
        role = open_on_whole_side(side_shape.roles, keyed=keyed)
        if role is not None:
            raise ValueError(
                f"{requirement_id!r} reads its {field} ({side.input_id!r}) whole, "
                f"{open_whole_side_reason(role, one_figure=one_figure, keyable=keyable)}"
            )
        return
    names: set[str] = set()
    for role in side_shape.roles:
        dataset = requirements_by_id[role.requirement_id]
        assert isinstance(dataset, DatasetRequirement)
        names.update(entity.name for entity in dataset.entities)
    if not names:
        raise ValueError(
            f"{requirement_id!r} narrows its {field} ({side.input_id!r}) to entity "
            f"{side.entity!r}, but that input carries no entity: it is a total, so the side "
            "names none"
        )
    if side.entity not in names:
        raise ValueError(
            f"{requirement_id!r} narrows its {field} ({side.input_id!r}) to entity "
            f"{side.entity!r}, which is not one of {sorted(names)!r}"
        )


def _pools_one_member(
    requirement: ShareOfRequirement,
    shape: FrameShape,
    requirements_by_id: dict[str, EvidenceRequirement],
) -> str | None:
    """Why a share pooling its own axis divides one member by itself, or `None` when it does not.

    Its key holds every member of an open dimension, or the entities its
    requirement names on that dimension less any the side narrows to. One
    member is the whole of its own total, 100% every period.
    """
    assert requirement.axis is not None
    role = role_named(shape.roles, requirement.axis)
    if role is None or role.open:
        return None
    dataset = requirements_by_id[role.requirement_id]
    assert isinstance(dataset, DatasetRequirement)
    members = [entity.name for entity in dataset.entities if entity.role == role.role]
    if requirement.numerator.entity in members:
        held = f"narrows to {requirement.numerator.entity!r} on {requirement.axis!r}"
    elif len(members) < 2:
        held = f"names {members!r} alone on {requirement.axis!r}"
    else:
        return None
    return (
        f"{requirement.id!r} reads one side as both numerator and denominator, and that side "
        f"{held}, so the share divides the member by itself; for a named member's share, "
        "divide that member's series by every member's total per period"
    )


def _share_of_shape(
    requirement: ShareOfRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
) -> FrameShape:
    numerator_shape = shapes_by_id[requirement.numerator.input_id]
    denominator_shape = shapes_by_id[requirement.denominator.input_id]
    one_figure = requirement.axis is None
    # A per-axis denominator reads one series per member, and one pooling its
    # own axis sums exactly the members its numerator keeps apart.
    keys_denominator = (
        requirement.denominator_scope is DenominatorScope.PER_AXIS or requirement.pools_its_own_axis
    )
    _check_side_entity_is_named(
        requirement.id,
        "numerator",
        requirement.numerator,
        numerator_shape,
        requirements_by_id,
        keyed=requirement.axis,
        one_figure=one_figure,
        keyable=one_figure,
    )
    _check_side_entity_is_named(
        requirement.id,
        "denominator",
        requirement.denominator,
        denominator_shape,
        requirements_by_id,
        keyed=requirement.axis if keys_denominator else None,
        one_figure=one_figure,
    )
    if requirement.pools_its_own_axis:
        reason = _pools_one_member(requirement, numerator_shape, requirements_by_id)
        if reason is not None:
            raise ValueError(reason)
    # The denominator's own *in* rule (measures, time, not ordinal) is
    # checked with no axis: the numerator's side alone gives the output its
    # role lineage, so only the numerator's call states the real axis, with
    # the denominator passed as `other` for the per-axis cross-check.
    reason = shape_rejects(
        ShapeVerb.SHARE_OF,
        denominator_shape,
        axis=None,
        entity=requirement.denominator.entity,
    )
    if reason is not None:
        raise ValueError(f"{requirement.id!r}: {reason}")
    reason = shape_rejects(
        ShapeVerb.SHARE_OF,
        numerator_shape,
        axis=requirement.axis,
        scope=requirement.denominator_scope,
        other=denominator_shape,
        entity=requirement.numerator.entity,
    )
    if reason is not None:
        raise ValueError(f"{requirement.id!r}: {reason}")
    return shared(
        numerator_shape,
        denominator_shape,
        axis=requirement.axis,
        scope=requirement.denominator_scope,
    )


def _quotient_of_shape(
    requirement: QuotientRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
) -> FrameShape:
    numerator_shape = shapes_by_id[requirement.numerator.input_id]
    denominator_shape = shapes_by_id[requirement.denominator.input_id]
    one_figure = requirement.axis is None
    _check_side_entity_is_named(
        requirement.id,
        "numerator",
        requirement.numerator,
        numerator_shape,
        requirements_by_id,
        keyed=requirement.axis,
        one_figure=one_figure,
        keyable=one_figure,
    )
    _check_side_entity_is_named(
        requirement.id,
        "denominator",
        requirement.denominator,
        denominator_shape,
        requirements_by_id,
        keyed=requirement.denominator_axis,
        one_figure=one_figure,
    )
    # As for a share_of, the denominator's own *in* rule is checked with no
    # axis, and the numerator's call states both, with the denominator passed
    # as `other` for the periods and for `denominator_axis`.
    reason = shape_rejects(ShapeVerb.QUOTIENT_OF, denominator_shape)
    if reason is not None:
        raise ValueError(f"{requirement.id!r}: {reason}")
    reason = shape_rejects(
        ShapeVerb.QUOTIENT_OF,
        numerator_shape,
        axis=requirement.axis,
        denominator_axis=requirement.denominator_axis,
        other=denominator_shape,
    )
    if reason is not None:
        raise ValueError(f"{requirement.id!r}: {reason}")
    return quotiented(
        numerator_shape,
        denominator_shape,
        axis=requirement.axis,
        denominator_axis=requirement.denominator_axis,
    )


def _comparison_shape(
    requirement: ComparisonRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
) -> FrameShape:
    minuend_shape = shapes_by_id[requirement.minuend.input_id]
    subtrahend_shape = shapes_by_id[requirement.subtrahend.input_id]
    _check_side_entity_is_named(
        requirement.id, "minuend", requirement.minuend, minuend_shape, requirements_by_id
    )
    _check_side_entity_is_named(
        requirement.id, "subtrahend", requirement.subtrahend, subtrahend_shape, requirements_by_id
    )
    for shape, other in ((minuend_shape, subtrahend_shape), (subtrahend_shape, minuend_shape)):
        reason = shape_rejects(ShapeVerb.COMPARE, shape, other=other)
        if reason is not None:
            raise ValueError(f"{requirement.id!r}: {reason}")
    return compared(minuend_shape, subtrahend_shape)


def _sum_of_shape(
    requirement: SumOfRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
) -> FrameShape:
    left_shape = shapes_by_id[requirement.left.input_id]
    right_shape = shapes_by_id[requirement.right.input_id]
    _check_side_entity_is_named(
        requirement.id, "left", requirement.left, left_shape, requirements_by_id
    )
    _check_side_entity_is_named(
        requirement.id, "right", requirement.right, right_shape, requirements_by_id
    )
    for shape, other in ((left_shape, right_shape), (right_shape, left_shape)):
        reason = shape_rejects(ShapeVerb.SUM_OF, shape, other=other)
        if reason is not None:
            raise ValueError(f"{requirement.id!r}: {reason}")
    return summed_sides(left_shape, right_shape)


def _join_shape(requirement: JoinRequirement, shapes_by_id: dict[str, FrameShape]) -> FrameShape:
    left_shape = shapes_by_id[requirement.left_id]
    right_shape = shapes_by_id[requirement.right_id]
    for shape, other in ((left_shape, right_shape), (right_shape, left_shape)):
        reason = shape_rejects(ShapeVerb.JOIN, shape, other=other)
        if reason is not None:
            raise ValueError(f"{requirement.id!r}: {reason}")
    return joined(left_shape, right_shape)


def _shape_of(  # noqa: PLR0911 -- one isinstance branch per requirement kind narrows `ty`'s
    # type for each `_xxx_shape` call; a dict keyed by `type(requirement)` cannot narrow it
    # and every branch would need an `assert isinstance(...)` restoring the same length.
    requirement: EvidenceRequirement,
    shapes_by_id: dict[str, FrameShape],
    requirements_by_id: dict[str, EvidenceRequirement],
    *,
    first_year: int | None,
    summed: bool = False,
    kept_open: Collection[str] = (),
) -> FrameShape:
    """Return the output shape `requirement` produces, raising on the first illegal input.

    `first_year` starts a dataset requirement's shape (`_dataset_shape`). A
    whole reads the side it opens as one closed total, unless it is `summed`
    (`WholeSum`), when `wholes_as_read` has read that side open. An aggregate
    summing such a side keeps the open parties `kept_open` names apart.
    """
    if isinstance(requirement, DatasetRequirement):
        part = (
            requirements_by_id.get(requirement.whole_of.part)
            if requirement.whole_of is not None and not summed
            else None
        )
        opened = opened_role(requirement, part) if isinstance(part, DatasetRequirement) else None
        return _dataset_shape(requirement, first_year=first_year, opened=opened)
    if isinstance(requirement, AggregateRequirement):
        return _aggregate_shape(
            requirement, shapes_by_id[requirement.input_id], kept_open=kept_open
        )
    if isinstance(requirement, GrowthRequirement):
        return _growth_shape(requirement, shapes_by_id[requirement.input_id])
    if isinstance(requirement, RankRequirement):
        return _rank_shape(requirement, shapes_by_id[requirement.input_id])
    if isinstance(requirement, FilterRequirement):
        return _filter_shape(requirement, shapes_by_id[requirement.input_id], requirements_by_id)
    if isinstance(requirement, ShareOfRequirement):
        return _share_of_shape(requirement, shapes_by_id, requirements_by_id)
    if isinstance(requirement, QuotientRequirement):
        return _quotient_of_shape(requirement, shapes_by_id, requirements_by_id)
    if isinstance(requirement, ComparisonRequirement):
        return _comparison_shape(requirement, shapes_by_id, requirements_by_id)
    if isinstance(requirement, SumOfRequirement):
        return _sum_of_shape(requirement, shapes_by_id, requirements_by_id)
    assert isinstance(requirement, JoinRequirement)
    return _join_shape(requirement, shapes_by_id)


def _check_population_claims_are_cited(
    requirements: Iterable[EvidenceRequirement], decisions_by_slot: dict[str, Decision]
) -> None:
    """Reject a pooled share no cited decision states structurally.

    A keyed share_of stating `denominator_scope='pooled'` divides by a total
    over entities nobody named, so it needs a cited `Decision` whose own
    `fixes` states 'pooled'. A rank's `among` needs none: its input admits
    one value (`_admitted_among`), and the rank's step states the population
    it ranks. Every slot in `decision_ids` is already known to name a
    decision the plan makes.
    """
    for requirement in requirements:
        if not (
            isinstance(requirement, ShareOfRequirement)
            and requirement.denominator_scope is DenominatorScope.POOLED
        ):
            continue
        cited = (decisions_by_slot[slot] for slot in requirement.decision_ids)
        if not any(
            decision.fixes is not None
            and decision.fixes.denominator_scope is DenominatorScope.POOLED
            for decision in cited
        ):
            raise ValueError(
                f"{requirement.id!r} holds denominator_scope='pooled', a total over entities "
                "nobody named, but cites no decision whose `fixes` names `denominator_scope`; "
                "cite one"
            )


# The fields whose empty value is a value stated: an empty `group_by` is one
# figure over every row. Every other empty tuple states nothing, as `entities`
# and `across` leave it.
_EMPTY_STATED = frozenset({"group_by"})


# A `DecisionFixes` field a requirement states inside one of its own fields:
# the price basis of its `unit`.
_NESTED_FIXES = {"prices": ("unit", "prices")}


def _held(requirement: EvidenceRequirement, field: str) -> Any:
    """The value `requirement` holds for `field`, read inside its own field for a `_NESTED_FIXES` one."""
    if field not in _NESTED_FIXES:
        return getattr(requirement, field)
    outer, inner = _NESTED_FIXES[field]
    value = getattr(requirement, outer)
    return getattr(value, inner) if value is not None else None


def _declares(requirement: EvidenceRequirement, field: str) -> bool:
    """Whether `requirement`'s kind states `field`, a `_NESTED_FIXES` one inside its own field."""
    return _NESTED_FIXES.get(field, (field,))[0] in type(requirement).model_fields


def _stated(requirement: EvidenceRequirement, field: str) -> Any:
    """The value `requirement` states for `field`, a field its kind declares, or `None`."""
    value = _held(requirement, field)
    return None if value == () and field not in _EMPTY_STATED else value


def _same(first: Any, second: Any) -> bool:
    """Whether two stated values agree, tuples (`entities`, `group_by`, `predicates`) as sets."""
    if isinstance(first, tuple) and isinstance(second, tuple):
        return set(first) == set(second)
    return first == second


# The `DecisionFixes` field no requirement is held to. Code writes
# `source_spec_id` on the decisions a pin states and moves it with the pin
# (`submission.service._measure_decisions`, `_scope_decisions`, `_repinned`);
# a draft cannot name it.
_UNCHECKED_FIXES = frozenset({"source_spec_id"})


class FixDisagreement(NamedTuple):
    """One value a cited decision fixes that the requirement citing it states otherwise."""

    field: str
    fixed: Any
    stated: Any


def bound_fixes(requirement: EvidenceRequirement, decision: Decision) -> dict[str, Any]:
    """The values `decision.fixes` states that `requirement`, citing it, is held to, by field.

    A field the decision leaves unset is left out, and so is one the
    requirement's kind does not declare (`_declares`) and `source_spec_id`
    (`_UNCHECKED_FIXES`).
    """
    if decision.fixes is None:
        return {}
    return {
        field: fixed
        for field, fixed in decision.fixes
        if fixed is not None and _declares(requirement, field) and field not in _UNCHECKED_FIXES
    }


def fix_disagreements(
    requirement: EvidenceRequirement, decision: Decision
) -> list[FixDisagreement]:
    """Each value of `bound_fixes` that `requirement` states otherwise, tuples compared as sets (`_same`)."""
    return [
        FixDisagreement(field, fixed, _held(requirement, field))
        for field, fixed in bound_fixes(requirement, decision).items()
        if not _same(fixed, _stated(requirement, field))
    ]


def fixes_changes(
    before: DecisionFixes | None, after: DecisionFixes | None
) -> list[FixDisagreement]:
    """Each field whose value `after` states differently from `before`, tuples compared as sets.

    `fixed` is the value `before` states and `stated` the one `after` does,
    either `None` where it states none.
    """
    empty = DecisionFixes()
    first, second = before or empty, after or empty
    return [
        FixDisagreement(field, getattr(first, field), getattr(second, field))
        for field in DecisionFixes.model_fields
        if not _same(getattr(first, field), getattr(second, field))
    ]


def _check_requirements_honour_their_decisions(
    requirements: Iterable[EvidenceRequirement], decisions_by_slot: Mapping[str, Decision]
) -> None:
    """Reject a requirement stating a value a decision it cites fixes otherwise.

    `propose_plan` upholds this by construction: `settle_decisions` reads a
    drafted decision's values off its citing requirements, and
    `submission.service.admit` drops or refuses a carried decision an
    amendment contradicts. Every slot in `decision_ids` is already known to
    name a decision the plan makes.
    """
    for requirement in requirements:
        for slot in requirement.decision_ids:
            disagreements = fix_disagreements(requirement, decisions_by_slot[slot])
            if disagreements:
                field, fixed, stated = disagreements[0]
                raise ValueError(
                    f"{requirement.id!r} states {field} {stated!r}, but the decision "
                    f"{slot!r} it cites fixes {fixed!r}"
                )


def settle_decisions(
    drafts: Iterable[DecisionDraft], requirements: Sequence[EvidenceRequirement]
) -> list[Decision]:
    """Build each `Decision` from its draft, reading the fields it fixes off the requirements citing it.

    A named field takes the value the citing requirements that declare it
    state, when they all state the same one. A field none of them states,
    or that they state differently, is left out. `fixes` is read off the
    requirements, so the model never restates a value, nothing is refused
    for it, and every built `Decision` agrees with the requirements citing
    it (`fix_disagreements`). A draft naming no field that settles builds a
    `Decision` with no `fixes`.

    A field the citing requirements disagree on is dropped because its
    readers (`harness.turn_records._periods`, `harness.graph.answer.
    _reading_set_by`) only describe the plan and fall back to their default
    wording.

    Args:
        drafts: The decisions as `propose_plan` took them.
        requirements: Every requirement the plan states once the call lands,
            carried forward or new.
    """
    return [
        Decision(
            **draft.model_dump(exclude={"fixes"}),
            fixes=read_fixes(requirements, slot=draft.slot, fields=draft.fixes or ()),
        )
        for draft in drafts
    ]


def read_fixes(
    requirements: Sequence[EvidenceRequirement], *, slot: str, fields: Iterable[str]
) -> DecisionFixes | None:
    """The value of each of `fields` that the requirements citing `slot` and
    declaring it all state, or `None` when no field settles (`settle_decisions`)."""
    citing = [requirement for requirement in requirements if slot in requirement.decision_ids]
    fixed: dict[str, Any] = {}
    for field in dict.fromkeys(fields):
        stated = [_stated(r, field) for r in citing if field in type(r).model_fields]
        if stated and stated[0] is not None and all(_same(stated[0], v) for v in stated):
            fixed[field] = stated[0]
    return DecisionFixes(**fixed) if fixed else None


class PlanStatus(TitlelessEnum):
    """Where a plan sits in the plan-approve-execute cycle.

    `DRAFT` is a plan whose decisions and requirements are recorded and whose
    workflow is not. `PENDING_APPROVAL` carries that workflow and awaits the
    user. `APPROVED` and `REJECTED` record their answer. `EXECUTING`,
    `COMPLETED` and `FAILED` belong to the run an approved plan starts: it
    completes when every step succeeds and every requirement is met, and fails
    when one is not.
    """

    DRAFT = "draft"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"


# Statuses a plan can still be rejected from. Once a run has started, the
# answer to "may this run?" has been given and acted on.
_REJECTABLE = frozenset(
    {PlanStatus.DRAFT, PlanStatus.PENDING_APPROVAL, PlanStatus.APPROVED, PlanStatus.REJECTED}
)


# The `Plan` fields a model writes, which the size limit counts. `declined` is
# left out: one decline per `UnsupportedOperation`, each ask capped at
# `MAX_DECLINE_ASK_CHARS`, bounds it on its own.
_MODEL_AUTHORED = {"question", "answer_mode", "decisions", "evidence_requirements"}


def _serialised_chars(value: Any) -> int:
    """Characters of `value` as compact JSON with non-ASCII left as written, as
    the adapter renders it."""
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False))


# The most calendar years a plan holds as the user's words name them
# (`Plan.named_years`). Search lists a range's ends only, so a question names a
# handful. Past this, the newest are kept (`planner.stated_scope.turn_licence`).
MAX_NAMED_YEARS = 64

# The most provider options one turn's words are read to name. Search names at most
# one per provider scope, four today; the limit sits several times above that.
MAX_SCOPE_MENTIONS = 16


class ScopeWords(StrictModel):
    """The provider options the user's words name, as Search read the latest turn whose
    words name one (`planner.stated_scope.TextReading.mentions`), which the plan card's
    lines are judged against (`submission.service._provider_records`).

    `summing` is the option Search read where those words sum the bilateral and
    multilateral lines (`planner.stated_scope.StatedOption.sums_providers`), which a
    dataset reads as its own option counting core contributions; `None` otherwise.

    `total` is set where those words ask for a total (`TextReading.total`, "total US
    ODA"), which names a dataset's option counting core contributions as the figure's
    denominator, though Search reads no option from it.
    """

    mentions: tuple[Annotated[str, Field(max_length=MAX_SCOPE_ID_CHARS)], ...] = Field(
        default=(), max_length=MAX_SCOPE_MENTIONS
    )
    summing: str | None = Field(default=None, max_length=MAX_SCOPE_ID_CHARS)
    # Left out of every dump while unset, so a stored plan keeps its revision.
    total: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False, exclude_if=lambda total: not total
    )


class Plan(StrictModel):
    """The plan object.

    A plan is filled in stages, and every stage returns a new instance:
    `question`, `decisions` and `evidence_requirements` are what you record,
    and `translation` and `workflow` arrive once the plan is translated. Say
    something in a `Decision` only where you genuinely weighed more than one
    alternative. A value the question states outright belongs in a
    requirement's own fields.
    """

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    answer_mode: AnswerMode = Field(
        default=AnswerMode.SERIES,
        description=(
            "Whether the answer is a computed figure or the series itself. `series` (the "
            "default, and what a plan persisted before this field existed means) leaves an "
            "unread dataset requirement as the answer in its own right; `computed` requires "
            "every dataset requirement to feed a calculation. The planner's proposal tool reads "
            "a first draft stating none from its requirements (`answer_mode_of`), so the "
            "default only governs a plan built another way, such as a legacy record "
            "deserialising without the field."
        ),
    )
    # Past `MAX_PLAN_DECISIONS`, a plan carries the decisions qualifying its answer
    # (`Decision.caveat`, `_decisions_fit_the_cap`), at most `MAX_REQUIREMENT_CAVEATS`
    # for each requirement it states.
    decisions: tuple[Decision, ...] = Field(
        default=(),
        max_length=MAX_PLAN_DECISIONS + MAX_REQUIREMENT_CAVEATS * MAX_HELD_REQUIREMENTS,
        description=(
            f"The methodological choices this plan makes, at most "
            f"{MAX_PLAN_DECISIONS}; a plan names its parts by `slot`, so no two decisions "
            "share one. Every decision has to be cited by at least one evidence "
            "requirement."
        ),
    )
    evidence_requirements: tuple[EvidenceRequirement, ...] = Field(
        default=(),
        max_length=MAX_HELD_REQUIREMENTS,
        description=(
            f"What the answer rests on, at most {MAX_PLAN_REQUIREMENTS} requirements: a "
            "dataset requirement per measure and source, naming every entity, and a derived "
            "requirement per calculation over them. Requirements are named by `id`. Under "
            "`answer_mode='series'`, a dataset requirement no calculation reads is itself "
            "the answer; under `answer_mode='computed'`, every dataset requirement has to "
            "feed one."
        ),
    )
    declined: Annotated[tuple[Decline, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_DECLINES,
        description=(
            "The parts of the question this plan does not answer because an `unsupported` "
            "answer earned their decline, one per `code` and `ask_ref`."
        ),
    )
    asks: Annotated[
        tuple[Annotated[str, Field(min_length=1, max_length=MAX_ASK_CHARS)], ...],
        HASHED_WHEN_SET,
    ] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
        description="The outputs the user asked for, numbered by position, as the brief lists them.",
    )
    answered: Annotated[tuple[AskAnswer, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
        description="The requirements that answer each ask this plan does not decline.",
    )
    dropped_asks: Annotated[tuple[int, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
        exclude_if=lambda dropped: not dropped,
        description=(
            "The numbers of the asks the user's amendment removed from the plan, as "
            "`propose_plan`'s `removed_asks` names them (`Plan.amend`)."
        ),
    )
    ask_breakdowns: Annotated[tuple[AskBreakdown, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
        description="The parties each ask breaks its answer down by, for the asks that name any.",
    )
    asks_across_years: Annotated[tuple[int, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_ASKS,
        description=(
            "The numbers of the asks the user put to one figure, or one ranking, over "
            "several years taken together."
        ),
    )
    period_licences: Annotated[tuple[PeriodLicence, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        description=(
            "The steps whose years the user's own words, as the planner read them, ask "
            "to combine into one figure or one ranking, each held while its step "
            "combines them that way (`period_licences_held`)."
        ),
    )
    rolling_copies: Annotated[tuple[RollingCopy, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        description=(
            "The requirements `propose_plan` added so that only a step rolling from its "
            "start reads a dataset's whole history, each with the requirement it copies "
            "(`whole_history_split`)."
        ),
    )
    first_years: Annotated[tuple[FirstYear, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        description=(
            "The first year on record of the dataset each dataset requirement pins, for the "
            "requirements a step rolling from its start reads."
        ),
    )
    whole_sums: Annotated[tuple[WholeSum, ...], HASHED_WHEN_SET] = Field(
        default=(),
        max_length=MAX_PLAN_REQUIREMENTS,
        exclude_if=lambda sums: not sums,
        description=(
            "The aggregates `propose_plan` added to sum the side a whole's dataset leaves "
            "open, each with its whole (`with_whole_sums`)."
        ),
    )
    # The provider options the user's words name, as the latest turn naming one
    # stated them (`submission.service.scope_words`); the planner cannot set it.
    scope_words: Annotated[ScopeWords | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda words: words is None
    )
    # The calendar years the user's words name, ascending, and whether they ask about
    # the future. They are the conversation's licence as the proposal's turn holds
    # it (`planner.stated_scope.turn_licence`), and the planner cannot set either.
    # Each is left out of every dump while unset, so a plan holding neither keeps
    # its revision.
    named_years: Annotated[tuple[int, ...], HASHED_WHEN_SET] = Field(
        default=(), max_length=MAX_NAMED_YEARS, exclude_if=lambda years: not years
    )
    projection_asked: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False, exclude_if=lambda asked: not asked
    )
    translation: Translation | None = None
    workflow: Workflow | None = None
    version: int = 1
    previous_version: int | None = None
    status: PlanStatus = PlanStatus.DRAFT
    approved_revision: str | None = None
    approved_at: Annotated[datetime | None, HASHED_WHEN_SET] = None

    @model_validator(mode="before")
    @classmethod
    def _reopen_approval_over_accept_provider_difference(cls, data: Any) -> Any:
        """An approved plan stored with `accept_provider_difference` on a requirement
        reads without it (`_ProviderAligned`), so its content hashes to another revision
        than the one the user approved. It loads awaiting approval, with no approval
        recorded, and the `execute` node offers its card again
        (`harness.graph.execute`)."""
        if not isinstance(data, dict) or data.get("status") != PlanStatus.APPROVED:
            return data
        requirements = data.get("evidence_requirements")
        if not isinstance(requirements, list | tuple) or not any(
            isinstance(r, dict) and "accept_provider_difference" in r for r in requirements
        ):
            return data
        return {
            **data,
            "status": PlanStatus.PENDING_APPROVAL,
            "approved_revision": None,
            "approved_at": None,
        }

    @field_validator("question")
    @classmethod
    def _question_is_stated(cls, question: str) -> str:
        """Reject a question of whitespace alone, since a plan answers something."""
        if not question.strip():
            raise ValueError("the question is blank; state the question this plan answers")
        return question

    @model_validator(mode="after")
    def _decisions_fit_the_cap(self) -> Plan:
        """Reject a plan stating more than `MAX_PLAN_DECISIONS` decisions that qualify
        nothing. A decision qualifying the answer (`Decision.caveat`) is not counted:
        `propose_plan` writes it for the plan whatever else it states."""
        counted = sum(decision.caveat is None for decision in self.decisions)
        if counted > MAX_PLAN_DECISIONS:
            raise ValueError(
                f"the plan states {counted} decisions, over the {MAX_PLAN_DECISIONS} a plan "
                "may take"
            )
        return self

    @model_validator(mode="after")
    def _record_fits_the_size_limit(self) -> Plan:
        """Reject a plan whose model-authored part states more than `MAX_PLAN_REQUIREMENTS` requirements or serialises past `MAX_PLAN_RECORD_CHARS`.

        The field limits bound each string and collection on its own, and a
        plan that fills many of them at once is still far past what the
        planner's brief can carry. The message names the measured size and the
        parts that take the most of it, so the model can shorten those. Both
        limits measure the plan the model wrote (`authored`), without the
        copies `whole_history_split` adds or the sums `propose_plan` adds over a
        whole's open side (`Plan.whole_sums`). The size leaves out the scope
        decisions and the decisions qualifying the answer that `propose_plan`
        writes (`is_scope_choice`, `Decision.caveat`): the model cannot shorten
        them, and `MAX_PLAN_DECISIONS` and the requirements bound how many a
        plan holds.
        """
        written = authored(self)
        if len(written.evidence_requirements) > MAX_PLAN_REQUIREMENTS:
            raise ValueError(
                f"the plan states {len(written.evidence_requirements)} evidence requirements, "
                f"over the {MAX_PLAN_REQUIREMENTS} a plan may take"
            )
        record = written.model_dump(mode="json", include=_MODEL_AUTHORED)
        record["decisions"] = [
            dumped
            for dumped, decision in zip(record["decisions"], written.decisions, strict=True)
            if not is_scope_choice(decision) and decision.caveat is None
        ]
        size = _serialised_chars(record)
        if size <= MAX_PLAN_RECORD_CHARS:
            return self
        parts = sorted(
            [
                (_serialised_chars(decision), f"decision {decision['slot']!r}")
                for decision in record["decisions"]
            ]
            + [
                (_serialised_chars(requirement), f"requirement {requirement['id']!r}")
                for requirement in record["evidence_requirements"]
            ]
            + [(_serialised_chars(record["question"]), "the question")],
            reverse=True,
        )
        largest = ", ".join(f"{name} ({chars:,})" for chars, name in parts[:3])
        raise ValueError(
            f"the plan is {size:,} characters as serialised, over the {MAX_PLAN_RECORD_CHARS:,} "
            f"a plan may take. Shorten the longest parts, or drop entities, options and "
            f"predicates that do not change the answer: {largest}"
        )

    @model_validator(mode="after")
    def _references_resolve(self) -> Plan:
        """Reject a plan whose parts do not agree with each other.

        Slots, requirement ids and declines (by code and ask) are unique, so a
        citation is unambiguous (`check_references`).
        Every `decision_ids` entry names a decision the plan makes, and once
        the plan states any requirement, every decision is cited by one: a
        decision no requirement rests on is either a decision about nothing or
        a requirement the planner left out. Beyond decisions, the requirements
        themselves have to agree: every input a requirement reads names a
        requirement the plan states, the requirements form a DAG, nothing reads
        a comparison, a `RequirementSide.entity` or a growth window has to fit
        the one dataset requirement its input chain rests on, where that chain
        is single-input all the way down, a rank over more than one year per
        entity states a reduction, and under `answer_mode == AnswerMode.COMPUTED`
        every dataset requirement feeds a calculation. Then every requirement
        states each value a decision it cites fixes
        (`_check_requirements_honour_their_decisions`), and a population-wide
        share (`denominator_scope='pooled'`) has to cite a decision whose
        `fixes` states it. Last, each ask the plan
        carries is answered or declined exactly once, an answer naming any
        requirement the plan states, one another reads included
        (`_check_asks_accounted`), and an answer keeps in one output every
        party its ask breaks down by unless that part is declined
        (`_check_asks_keep_their_parties`), and a share or quotient answering
        an ask that totals across a party divides by a whole spanning more
        than the numerator's own members of it (`check_wholes_span_their_totals`).

        The requirements are judged as they run: split so each dataset read
        from its first year serves only its rolling-start readers
        (`split_of`), the split being the identity on a plan already split.
        A dataset requirement whose first year the split reads and
        `first_years` does not hold is refused before any shape is built
        (`OpenPeriodFault.FIRST_YEAR_UNKNOWN`). A plan carrying
        `rolling_copies` carries exactly the split of the plan the model
        wrote (`_check_copies_are_the_split`). A refusal of the split
        requirements names the requirements the model wrote, in its ids and
        its text (`_naming_origins`).
        """
        slots = [decision.slot for decision in self.decisions]
        check_references(
            self.evidence_requirements,
            slots=slots,
            declines=[decline.key for decline in self.declined],
            made=slots,
        )
        # The model's own requirements: a copy the split adds reads copies of a
        # whole's part.
        copied = copy_origins(self.rolling_copies)
        _check_wholes_name_their_parts(
            {r.id: _reading(r, copied) for r in self.evidence_requirements if r.id not in copied}
        )
        _check_first_years(self)
        split = split_of(self)
        if split.first_year_unknown:
            raise _first_year_unknown(self, split.first_year_unknown[0])
        if self.rolling_copies:
            _check_copies_are_the_split(self)
        if self.whole_sums:
            _check_whole_sums(self)
        try:
            _check_requirement_graph(
                {requirement.id: requirement for requirement in split.requirements},
                answer_mode=self.answer_mode,
                whole_history=split.whole_history,
                origins=split.origins(),
                summed=split.summed,
                kept_open=split.kept_open,
            )
        except ValueError as error:
            raise _naming_origins(error, split) from error
        decisions_by_slot = {decision.slot: decision for decision in self.decisions}
        _check_requirements_honour_their_decisions(self.evidence_requirements, decisions_by_slot)
        _check_population_claims_are_cited(self.evidence_requirements, decisions_by_slot)
        _check_asks_accounted(
            self.asks, self.answered, self.declined, self.dropped_asks, self.evidence_requirements
        )
        _check_asks_keep_their_parties(self)
        check_wholes_span_their_totals(self)
        _check_asks_across_years(self.asks, self.asks_across_years)
        self._translation_and_workflow_agree()
        return self

    def requirement(self, requirement_id: str) -> EvidenceRequirement:
        """Return the requirement this plan states with id `requirement_id`.

        Raises:
            KeyError: If this plan states no requirement by that id.
        """
        for candidate in self.evidence_requirements:
            if candidate.id == requirement_id:
                return candidate
        raise KeyError(f"this plan states no requirement {requirement_id!r}")

    def _translation_and_workflow_agree(self) -> None:
        """Reject a translation or a workflow that does not prove this plan's requirements.

        The compiler builds a `Workflow` from a `Translation` only once every
        requirement is carried out, exactly once, by an operation that agrees
        with it field for field (`planner.proof.mismatches`); a step naming an
        operation the translation lacks, or evidence bound to a requirement
        the plan lacks or a source the workflow never selected, is a wiring
        fault rather than a proposal to report back.

        `planner.proof` is imported here, not at this module's own top level,
        to break the cycle its own docstring explains: `planner.proof`
        imports `planner.plan` for the requirement classes, so `planner.plan`
        cannot import it back at module scope.
        """
        if (self.translation is None) != (self.workflow is None):
            raise ValueError("a plan carries its translation and its workflow together")
        if self.translation is None or self.workflow is None:
            return

        from planner.proof import mismatches  # noqa: PLC0415 -- breaks a module-level import cycle

        by_id = {requirement.id: requirement for requirement in self.evidence_requirements}
        carried_out: dict[str, list[str]] = {rid: [] for rid in by_id}
        unknown_requirements = sorted(
            operation.id
            for operation in self.translation.operations
            if operation.requirement_id not in by_id
        )
        if unknown_requirements:
            raise ValueError(
                f"operations name requirements this plan does not state: {unknown_requirements!r}"
            )
        for operation in self.translation.operations:
            carried_out[operation.requirement_id].append(operation.id)
        unsatisfied = sorted(rid for rid, op_ids in carried_out.items() if not op_ids)
        if unsatisfied:
            raise ValueError(f"requirements no operation carries out: {unsatisfied!r}")
        duplicated = sorted(rid for rid, op_ids in carried_out.items() if len(op_ids) > 1)
        if duplicated:
            raise ValueError(f"requirements carried out by more than one operation: {duplicated!r}")

        satisfied_by = {rid: op_ids[0] for rid, op_ids in carried_out.items()}
        operations_by_id = {operation.id: operation for operation in self.translation.operations}
        disagreements = sorted(
            f"{op_id!r} on requirement {rid!r}: {problems!r}"
            for rid, op_id in satisfied_by.items()
            if (problems := mismatches(by_id[rid], operations_by_id[op_id], satisfied_by))
        )
        if disagreements:
            raise ValueError(f"operations disagree with what they carry out: {disagreements!r}")

        operation_ids = set(operations_by_id)
        orphaned = sorted({step.operation_id for step in self.workflow.steps} - operation_ids)
        if orphaned:
            raise ValueError(
                f"workflow steps compile operations the translation lacks: {orphaned!r}"
            )

        unknown_bindings = sorted(
            binding.requirement_id
            for binding in self.workflow.evidence_bindings
            if binding.requirement_id not in by_id
        )
        if unknown_bindings:
            raise ValueError(
                f"evidence is bound to requirements the plan lacks: {unknown_bindings!r}"
            )
        known_spec_ids = {source.spec_id for source in self.workflow.sources}
        unpinned_bindings = sorted(
            binding.step_id
            for binding in self.workflow.evidence_bindings
            if binding.spec_id not in known_spec_ids
        )
        if unpinned_bindings:
            raise ValueError(
                f"evidence is bound to a spec_id the workflow never selected: {unpinned_bindings!r}"
            )

    def amend(
        self,
        *,
        decisions: Sequence[Decision] = (),
        evidence_requirements: Sequence[EvidenceRequirement] = (),
        removed_decisions: Sequence[str] = (),
        removed_evidence_requirements: Sequence[str] = (),
        question: str | None = None,
        answer_mode: AnswerMode | None = None,
        declined: Sequence[Decline] = (),
        asks: Sequence[str] | None = None,
        ask_breakdowns: Sequence[AskBreakdown] = (),
        asks_across_years: Sequence[int] = (),
        answered: Sequence[AskAnswer] = (),
        first_years: Sequence[FirstYear] | None = None,
        dropped: Sequence[int] = (),
    ) -> Plan:
        """Return a new, incremented-version `Plan` with a patch applied.

        The patch is keyed: a decision by its `slot`, a requirement by its
        `id`. An item in `decisions` whose slot this plan already states
        replaces the decision under that slot. One whose slot is new is added.
        An item this plan states and the patch does not mention is carried
        forward unchanged. Removal is stated in `removed_decisions` and
        `removed_evidence_requirements`. It is never inferred from an item's
        absence, since absence means unchanged. `answer_mode` works the same
        way: omitted, the amended plan keeps the mode this plan already
        carries; given, it switches, and the requirements are re-validated
        under the new one.

        The patched plan is validated in full, exactly as a first draft is, so
        it cannot introduce a repeated slot, a citation of a decision it does
        not make, or an uncited decision. Returns to `DRAFT` and clears
        `approved_revision`, `approved_at`, `translation` and `workflow`. An amendment
        (whether it lands before approval or mid-execution) always needs a
        fresh look, and the operations translated from the previous decisions
        may no longer fit the new ones, so the new version starts where a first
        draft does. It clears `period_licences` too, which `propose_plan`
        writes on the amended plan from this one's
        (`period_licences_held`). It keeps `named_years` and
        `projection_asked`, which `propose_plan` replaces with the licence the
        amending turn holds (`planner.stated_scope.turn_licence`). The patch
        applies to the plan the model wrote (`authored`), so the amended plan
        carries no `rolling_copies`, and its validation splits it again.

        Args:
            decisions: The decisions this patch adds or replaces, keyed by
                `slot`. Omit a decision to leave it as it is.
            evidence_requirements: Likewise for the requirements, keyed by
                `id`.
            removed_decisions: The slots of decisions this patch removes.
            removed_evidence_requirements: The ids of requirements this patch
                removes.
            question: The question the amended plan answers. Omitted, the plan
                keeps its own. The requirements and the question are read
                together, so a patch that moves one states the other.
            answer_mode: The mode the amended plan answers under. Omitted, the
                plan keeps its own.
            declined: The declines this patch adds or replaces, keyed by
                `code` and `ask_ref`. A decline naming no ask stays for the
                plan's life: the system still cannot compute what it names.
                One naming an ask replaces whatever accounted for that ask
                before.
            asks: The asks the amended plan accounts for. Omitted, the plan
                keeps its own. A list other than this plan's drops every
                answer and every decline naming an ask, so the patch accounts
                for the new list from scratch.
            ask_breakdowns: The parties each of `asks` breaks down by, read
                with `asks`: omitted with them, the plan keeps its own.
            asks_across_years: The numbers of the asks of `asks` put to one
                figure over several years, read with `asks` as
                `ask_breakdowns` is.
            answered: The answers this patch adds or replaces, keyed by
                `ask`. One replaces whatever accounted for its ask before,
                a decline included.
            first_years: The first years on record the amended plan reads
                its datasets' whole history from (`whole_history_split`).
                Omitted, it keeps this plan's for the dataset requirements
                it still states.
            dropped: The numbers of the asks the user's amendment removes
                from the plan, which join `dropped_asks`. Whatever answered
                or declined one before goes. An ask recorded there stays
                until a patch answers or declines it, or replaces the asks.

        Returns:
            A new `Plan`; `self` is unchanged.

        Raises:
            ValueError: If a removal names a slot or id this plan does not
                state.
        """
        breakdowns = self.ask_breakdowns if asks is None else tuple(ask_breakdowns)
        across_years = self.asks_across_years if asks is None else tuple(asks_across_years)
        asks = self.asks if asks is None else tuple(asks)
        requirements = _patched(
            authored(self).evidence_requirements,
            evidence_requirements,
            removed_evidence_requirements,
            key="id",
        )
        if first_years is None:
            stated = {r.id for r in requirements if isinstance(r, DatasetRequirement)}
            first_years = [entry for entry in self.first_years if entry.requirement_id in stated]
        return Plan.model_validate(
            {
                **self.model_dump(),
                "question": self.question if question is None else question,
                "answer_mode": self.answer_mode if answer_mode is None else answer_mode,
                "decisions": _patched(self.decisions, decisions, removed_decisions, key="slot"),
                "evidence_requirements": requirements,
                "rolling_copies": (),
                "whole_sums": (),
                "first_years": tuple(first_years),
                **_patched_accounts(
                    self,
                    answered=answered,
                    declined=declined,
                    same_asks=asks == self.asks,
                    dropped=dropped,
                ),
                "asks": asks,
                "ask_breakdowns": breakdowns,
                "asks_across_years": across_years,
                "period_licences": (),
                "translation": None,
                "workflow": None,
                "version": self.version + 1,
                "previous_version": self.version,
                "status": PlanStatus.DRAFT,
                "approved_revision": None,
                "approved_at": None,
            }
        )

    def with_translation(self, *, translation: Translation, workflow: Workflow) -> Plan:
        """Return a new `PENDING_APPROVAL` `Plan` carrying what will run.

        `version` is unchanged: translating a draft completes it, so one
        version stays one thing the user reviewed and approves by number.

        Args:
            translation: The operations the plan's requirements resolve into.
            workflow: The steps the compiler built from them.

        Returns:
            A new `Plan`; `self` is unchanged.

        Raises:
            ValueError: If this plan is not a `DRAFT`, since translating a
                plan the user has already seen would overwrite what they saw;
                or if the workflow does not compile this translation.
        """
        self._require(PlanStatus.DRAFT, to_be="translated")
        return Plan.model_validate(
            {
                **self.model_dump(),
                "decisions": self.decisions,
                "evidence_requirements": self.evidence_requirements,
                "translation": translation,
                "workflow": workflow,
                "status": PlanStatus.PENDING_APPROVAL,
            }
        )

    def approve(self, *, at: datetime) -> Plan:
        """Return a new `Plan` marked `APPROVED`, recording what was approved and when.

        The harness workflow's `approve` node enforces the actual gate; this
        records the resulting state, the revision it applies to, which
        `start_execution` checks against, and `at` as `approved_at`, from
        which `executor.run.execute_approved_plan` measures how long the
        approval stays in force.

        Args:
            at: When the user approved the plan, timezone-aware.

        Raises:
            ValueError: If the plan is not awaiting approval. Approving a
                second time, or approving a plan already answered, would
                overwrite the record of the first answer.
        """
        self._require(PlanStatus.PENDING_APPROVAL, to_be="approved")
        return self.model_copy(
            update={
                "status": PlanStatus.APPROVED,
                "approved_revision": plan_revision(self),
                "approved_at": at,
            }
        )

    def reject(self) -> Plan:
        """Return a new `Plan` marked `REJECTED`.

        Nothing in this plan may run afterwards. `planner.tools.declare_ready`
        checks the status and refuses. The planner's own tools
        stay callable, so the user can ask for a revision.

        Raises:
            ValueError: If a run has already started or finished; the answer
                that run rested on cannot be withdrawn after the fact.
        """
        self._require(*_REJECTABLE, to_be="rejected")
        return self.model_copy(update={"status": PlanStatus.REJECTED})

    def start_execution(self) -> Plan:
        """Return a new `Plan` marked `EXECUTING`.

        Raises:
            ValueError: If the plan is not `APPROVED`, or if its content no
                longer hashes to `approved_revision` -- the user approved
                something else.
        """
        self._require(PlanStatus.APPROVED, to_be="executed")
        current = plan_revision(self)
        if current != self.approved_revision:
            raise ValueError(
                f"this plan's content ({current}) is not what was approved "
                f"({self.approved_revision}); it needs approving again"
            )
        return self.model_copy(update={"status": PlanStatus.EXECUTING})

    def complete(self) -> Plan:
        """Return a new `Plan` marked `COMPLETED`; only a run in progress completes."""
        self._require(PlanStatus.EXECUTING, to_be="completed")
        return self.model_copy(update={"status": PlanStatus.COMPLETED})

    def fail(self) -> Plan:
        """Return a new `Plan` marked `FAILED`; only a run in progress fails."""
        self._require(PlanStatus.EXECUTING, to_be="marked failed")
        return self.model_copy(update={"status": PlanStatus.FAILED})

    def _require(self, *allowed: PlanStatus, to_be: str) -> None:
        if self.status not in allowed:
            wanted = " or ".join(status.value for status in allowed)
            raise ValueError(
                f"this plan is {self.status.value}, so it cannot be {to_be}; "
                f"that takes a plan that is {wanted}"
            )


def plan_revision(plan: Plan) -> str:
    """Return the content hash identifying one revision of `plan`.

    Covers everything a user reviews -- question, decisions, requirements,
    translation, workflow, version -- and leaves out `status`,
    `approved_revision` and `approved_at`, so approving a revision does not
    change the value that was approved. A `HASHED_WHEN_SET` field enters once it holds
    something other than its default (`dfo_analysis_engine.hashed_fields.revision_content`), so
    a plan saved without the field keeps its revision. Canonical JSON
    (RFC 8785) under SHA-256, the same discipline the data services use for
    their own identities.
    """
    content = revision_content(plan, exclude={"status", "approved_revision", "approved_at"})
    return hashlib.sha256(rfc8785.dumps(content)).hexdigest()


def split_of(plan: Plan) -> HistorySplit:
    """`plan`'s requirements as they run, each whole-history read serving only its rolling-start readers.

    The split of its requirements under the results answering it and its
    `first_years`, continued from its `rolling_copies` (`whole_history_split`).
    On a plan already split it is the identity. It names each whole
    `plan.whole_sums` sums, and each copy of one (`HistorySplit.summed`).
    """
    split = whole_history_split(
        plan.evidence_requirements,
        answering=answering_results(plan),
        first_years=plan.first_years,
        copies=plan.rolling_copies,
    )
    if not plan.whole_sums:
        return split
    wholes = {entry.whole_id for entry in plan.whole_sums}
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    kept = {
        entry.sum_id: whole_read(*pair).across
        for entry in plan.whole_sums
        if (pair := _whole_and_part(by_id, entry.whole_id)) is not None
    }
    origins = split.origins()
    return split._replace(
        summed=frozenset(
            requirement.id
            for requirement in split.requirements
            if origins.get(requirement.id, requirement.id) in wholes
        ),
        sums=plan.whole_sums,
        kept_open={
            requirement.id: kept[origin]
            for requirement in split.requirements
            if (origin := origins.get(requirement.id, requirement.id)) in kept
        },
    )


def unsplit(plan: Plan) -> Plan:
    """`plan` without the copies `rolling_copies` names and with both fields the split writes empty.

    Every input naming a copy names its origin again, and `rolling_copies`
    and `first_years` are empty. The aggregates `whole_sums` names stay. The
    split of the result under `plan`'s `first_years` is `plan` again, and on
    a plan with no copies this changes only `first_years`. The result is not
    validated, since a rolling-start read in it needs the first years it no
    longer carries. `translation` and `workflow` are `plan`'s own.
    """
    origins = copy_origins(plan.rolling_copies)
    return plan.model_copy(
        update={
            "evidence_requirements": tuple(
                _reading(requirement, origins)
                for requirement in plan.evidence_requirements
                if requirement.id not in origins
            ),
            "rolling_copies": (),
            "first_years": (),
        }
    )


def authored(plan: Plan) -> Plan:
    """`plan` as the model wrote it: `unsplit`, and without the aggregates `whole_sums` names.

    Every input naming such an aggregate names its whole again, and
    `whole_sums` is empty (`without_whole_sums`). `propose_plan` adds them
    again from Search's answer for each whole (`submission.service.admit`),
    and `with_authored_requirements` from the plan's record of them.
    """
    written = unsplit(plan)
    if not plan.whole_sums:
        return written
    return written.model_copy(
        update={
            "evidence_requirements": tuple(
                without_whole_sums(written.evidence_requirements, plan.whole_sums)
            ),
            "whole_sums": (),
        }
    )


def with_authored_requirements(plan: Plan, requirements: Sequence[EvidenceRequirement]) -> Plan:
    """`plan` stating `requirements` in place of those the model wrote, split again under its `first_years`.

    `requirements` stand for `authored(plan)`'s. The result carries them with
    the aggregates `plan.whole_sums` names over wholes they state with their
    parts (`whole_sums_made`, `with_whole_sums`), and their
    split (`split_of`) in `evidence_requirements` and `rolling_copies`, and a
    copy that copies the same origin in `plan` keeps `plan`'s pin for it,
    its own windowed pin (`submission.service._window_pins`).

    Raises:
        ValueError: If the plan stating `requirements`, or its split, does
            not validate.
    """
    origins = copy_origins(plan.rolling_copies)
    pins = {
        requirement.id: requirement.source_spec_id
        for requirement in plan.evidence_requirements
        if requirement.id in origins and isinstance(requirement, DatasetRequirement)
    }
    sums = whole_sums_made(requirements, plan.whole_sums)
    stated = Plan.model_validate(
        {
            **plan.model_dump(),
            "evidence_requirements": tuple(with_whole_sums(requirements, sums)),
            "rolling_copies": (),
            "whole_sums": sums,
        }
    )
    split = split_of(stated)
    if not split.copies:
        return stated
    kept = split.origins()
    return Plan.model_validate(
        {
            **stated.model_dump(),
            "evidence_requirements": tuple(
                requirement.model_copy(update={"source_spec_id": pins[requirement.id]})
                if requirement.id in pins and kept.get(requirement.id) == origins[requirement.id]
                else requirement
                for requirement in split.requirements
            ),
            "rolling_copies": split.copies,
        }
    )


def restated_to_anchors(plan: Plan, *, anchors: Mapping[str, int]) -> Plan:
    """`plan` with each rolling requirement's years stated from the newest year `anchors` gives it.

    `anchors` holds a newest year for every requirement of `plan` that rolls
    (`rolls`), copies included, as the run resolves it for the requirement's
    group. Each rolling year moves by that year less the newest year the
    requirement states (`RelativePeriod.latest_implied_by`), either way, and
    keeps its offset. A fixed year stays. A copy moves with the requirement
    it copies. Where no year moves, `plan` itself comes back, with its
    revision. Otherwise the result is `plan` stating the moved requirements,
    split again (`with_authored_requirements`), and so held to every rule a
    proposal is. `plan` is a draft. A translation states the years too, and
    `restated_translation` moves them by the same years.

    Raises:
        KeyError: `anchors` does not name exactly the rolling requirements of
            `plan`.
        RollingPlanError: `RollingIssue.YEARS_DISAGREE`, naming each
            requirement that `anchors` gives one newest year and a copy of it
            another, since the one year the model wrote cannot state both.
        ValueError: A moved requirement or the moved plan breaks a plan rule,
            raised as validating a proposal raises it.
    """
    moves = _rolling_moves(plan, anchors=anchors)
    if not any(moves.values()):
        return plan
    return with_authored_requirements(
        plan,
        [
            _moved(requirement, by=moves[requirement.id])
            if moves.get(requirement.id)
            else requirement
            for requirement in authored(plan).evidence_requirements
        ],
    )


def restated_translation(
    translation: Translation, *, plan: Plan, anchors: Mapping[str, int]
) -> Translation:
    """`translation` of `plan` with each operation's years moved as `restated_to_anchors` moves its requirement's.

    An operation repeats its requirement's years and `rolling`
    (`planner.proof.mismatches`), so each operation carrying out a rolling
    requirement, a copy's included, moves by that requirement's years. Where
    no year moves, `translation` itself comes back.

    Raises:
        KeyError, RollingPlanError, ValueError: As `restated_to_anchors`.
    """
    moves = _rolling_moves(plan, anchors=anchors)
    if not any(moves.values()):
        return translation
    return Translation.model_validate(
        {
            **translation.model_dump(),
            "operations": [
                _moved(operation, by=moves[operation.requirement_id])
                if moves.get(operation.requirement_id)
                else operation
                for operation in translation.operations
            ],
        }
    )


class Restatement(StrictModel):
    """One requirement's rolling years, as written and as translation stated them from the data.

    `anchor` is the newest year the data holds that they now count from,
    and `years_from` and `years_to` the years the requirement states that
    follow the newest data, in the order it states them (a window's first
    and last, a filter's predicates), before and after.
    """

    requirement_id: Identifier
    anchor: Year
    years_from: tuple[Year, ...]
    years_to: tuple[Year, ...]


def restatements(plan: Plan, restated: Plan) -> tuple[Restatement, ...]:
    """Each requirement of `plan` whose rolling years `restated` states otherwise, in plan order.

    `restated` is `plan` as `restated_to_anchors` returns it. A copy is left
    out: it moves with the requirement it copies, and the model wrote only
    that one.
    """
    copies = copy_origins(plan.rolling_copies)
    moved: list[Restatement] = []
    for requirement in plan.evidence_requirements:
        if requirement.id in copies or not rolls(requirement):
            continue
        after = restated.requirement(requirement.id)
        years_from = tuple(year for year, _ in _rolling_years(requirement))
        years_to = tuple(year for year, _ in _rolling_years(after))
        if years_from != years_to:
            moved.append(
                Restatement(
                    requirement_id=requirement.id,
                    anchor=_stated_newest(after),
                    years_from=years_from,
                    years_to=years_to,
                )
            )
    return tuple(moved)


def _rolling_moves(plan: Plan, *, anchors: Mapping[str, int]) -> dict[str, int]:
    """How many years each rolling requirement of `plan` moves to the newest year `anchors` gives it.

    Keyed by every rolling requirement's id, each copy's beside its origin's,
    the two moving alike. Raises as `restated_to_anchors`.
    """
    rolling = {requirement.id for requirement in plan.evidence_requirements if rolls(requirement)}
    if anchors.keys() != rolling:
        raise KeyError(
            f"anchors name {sorted(anchors)!r} where the plan's rolling requirements are "
            f"{sorted(rolling)!r}"
        )
    origins = copy_origins(plan.rolling_copies)
    newest: dict[str, set[int]] = {}
    for requirement_id, year in anchors.items():
        newest.setdefault(origins.get(requirement_id, requirement_id), set()).add(year)
    if torn := sorted(origin for origin, years in newest.items() if len(years) > 1):
        stated = "; ".join(f"{origin!r} {sorted(newest[origin])!r}" for origin in torn)
        raise RollingPlanError(
            RollingIssue.YEARS_DISAGREE,
            f"{torn!r} and their copies over the dataset's whole history count from different "
            f"newest years ({stated}), and one requirement states one; read the whole history "
            "and the stated years through requirements of their own",
            requirement_ids=torn,
        )
    moves: dict[str, int] = {}
    for requirement in plan.evidence_requirements:
        if requirement.id in rolling:
            (year,) = newest[origins.get(requirement.id, requirement.id)]
            moves[requirement.id] = year - _stated_newest(requirement)
    return moves


def _stated_newest(requirement: EvidenceRequirement) -> int:
    """The one newest year a rolling `requirement` of a validated plan states."""
    (year,) = {period.latest_implied_by(year) for year, period in _rolling_years(requirement)}
    return year


def _moved[T: StrictModel](carried: T, *, by: int) -> T:
    """`carried`, a rolling requirement or the operation carrying one out, with each year that follows the newest data moved `by` years, validated again.

    A growth or a rank states `rolling` beside its window, and a filter on
    each period predicate.
    """
    fields = carried.model_dump()
    if (rolling := fields.get("rolling")) is not None:
        for bound in ("window_start", "window_end"):
            if rolling[bound] is not None:
                fields[bound] += by
    else:
        fields["predicates"] = [
            {**predicate, "year": predicate["year"] + by}
            if predicate.get("rolling") is not None
            else predicate
            for predicate in fields["predicates"]
        ]
    return type(carried).model_validate(fields)


def _check_first_years(plan: Plan) -> None:
    """Reject `first_years` naming a requirement twice, or one that is no dataset requirement of `plan`."""
    named = [entry.requirement_id for entry in plan.first_years]
    _reject_repeats(named, what="first year")
    datasets = {r.id for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)}
    if unknown := sorted(set(named) - datasets):
        raise ValueError(f"first years name no dataset requirement of this plan: {unknown!r}")


def _first_year_unknown(plan: Plan, requirement_id: str) -> RollingPlanError:
    """`RollingIssue.NEEDS_OPEN_PERIOD` for a dataset requirement read from a first year `plan` does not hold.

    It carries the requirement's pin as `spec_id`, `None` when it pins
    none. `submission.service` words it from what the session read.
    """
    requirement = plan.requirement(requirement_id)
    assert isinstance(requirement, DatasetRequirement), requirement
    return RollingPlanError(
        RollingIssue.NEEDS_OPEN_PERIOD,
        f"{requirement_id!r} is read from a start that follows the newest data, which needs "
        "the first year its dataset holds, and none is on record. Where the window covers "
        "several years, state the start as a fixed year and roll only the end; a window of "
        "one year cannot, so drop `rolling` and `period_end_open` there for fixed years",
        requirement_ids=[requirement_id],
        fault=OpenPeriodFault.FIRST_YEAR_UNKNOWN,
        spec_id=requirement.source_spec_id,
    )


def _check_copies_are_the_split(plan: Plan) -> None:
    """Reject `rolling_copies` other than the split of the plan the model wrote.

    The split of `unsplit(plan)` under `plan.first_years` has to give
    `plan`'s requirements and copies, apart from each copy's
    `source_spec_id`, which `submission.service._window_pins` moves to the
    copy's own windowed pin.
    """
    written = unsplit(plan)
    again = whole_history_split(
        written.evidence_requirements,
        answering=answering_results(written),
        first_years=plan.first_years,
        copies=(),
    )
    copies = {copy.copy_id for copy in plan.rolling_copies}

    def unpinned(requirements: Iterable[EvidenceRequirement]) -> list[EvidenceRequirement]:
        return [
            requirement.model_copy(update={"source_spec_id": None})
            if requirement.id in copies and isinstance(requirement, DatasetRequirement)
            else requirement
            for requirement in requirements
        ]

    if again.copies != plan.rolling_copies or unpinned(again.requirements) != unpinned(
        plan.evidence_requirements
    ):
        raise ValueError(
            "the plan's rolling copies are not the split of the requirements the model wrote"
        )


def _check_whole_sums(plan: Plan) -> None:
    """Reject `whole_sums` other than the aggregates `with_whole_sums` adds to the plan the
    model wrote.

    Each names a whole opening a side of the flow, one sum per whole, under an
    id of its own, and the plan less its copies (`unsplit`) states exactly the
    plan the model wrote (`authored`) with those aggregates added.
    """
    by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    for entry in plan.whole_sums:
        pair = _whole_and_part(by_id, entry.whole_id)
        if pair is None or opened_role(*pair) is None:
            raise ValueError(
                f"the plan's sum {entry.sum_id!r} names {entry.whole_id!r}, which is no whole "
                "opening a donor or recipient side of this plan"
            )
    wholes = [entry.whole_id for entry in plan.whole_sums]
    if len(set(wholes)) != len(wholes):
        raise ValueError("the plan sums one whole twice")
    written = unsplit(plan).evidence_requirements
    if with_whole_sums(authored(plan).evidence_requirements, plan.whole_sums) != list(written):
        raise ValueError(
            "the plan's whole sums are not the aggregates its wholes take over the requirements "
            "the model wrote"
        )


def _naming_origins(error: ValueError, split: HistorySplit) -> ValueError:
    """`error` naming, in its text and its requirements, the requirement each copy among them copies.

    The rules over the requirements as they run raise a `RollingPlanError`,
    an `UnsupportedPlanError` or a plain `ValueError`
    (`_check_requirement_graph`). Each comes back as its own kind.
    """
    message = authored_text(str(error), split.names(), sums=split.summing())
    if isinstance(error, RollingPlanError):
        named = dict.fromkeys(origin_of(split, step_id) for step_id in error.requirement_ids)
        return RollingPlanError(
            error.issue,
            message,
            requirement_ids=list(named),
            fault=error.fault,
            spec_id=error.spec_id,
        )
    if isinstance(error, UnsupportedPlanError):
        return UnsupportedPlanError(error.operation, message)
    if type(error) is ValueError:
        return ValueError(message)
    return error


class ResultScopeGap(NamedTuple):
    """A result given per member of a party nobody named, with no decision saying it should be.

    `output_id` is the requirement whose result answers, `ask` the number of
    the ask it answers (`None` for a terminal of a computed plan no ask
    names), `role` the `across` word of the party it keeps one figure per
    member of, and
    `dataset_id` the dataset requirement whose `across` opened that role.
    """

    output_id: str
    ask: int | None
    role: str
    dataset_id: str


def answering_results(plan: Plan) -> dict[str, int | None]:
    """The requirements whose results answer `plan`, each with the ask it answers.

    Every output `plan.answered` names, keyed to its ask, and, under
    `AnswerMode.COMPUTED` or for a plan that answers no ask, every
    requirement nothing else reads, keyed to `None`. The validator
    (`unstated_result_scopes`) and the plan card
    (`harness.plan_display.answer_scopes`) read this one set.
    """
    outputs: dict[str, int | None] = {}
    for answer in plan.answered:
        for output in answer.outputs:
            outputs.setdefault(output, answer.ask)
    if plan.answer_mode is AnswerMode.COMPUTED or not plan.answered:
        read = {
            input_id
            for requirement in plan.evidence_requirements
            for input_id in inputs_of(requirement)
        }
        for requirement in plan.evidence_requirements:
            if requirement.id not in read:
                outputs.setdefault(requirement.id, None)
    return outputs


def unstated_result_scopes(plan: Plan) -> list[ResultScopeGap]:
    """Each answering result of `plan` that keeps an open role no step or decision states.

    A dataset requirement's `across` reads every member of a party nobody
    named (`planner.shapes.RoleDimension.open`). Every verb but an
    aggregate carries that dimension through, so a growth read straight off
    it is one growth per member, which a question asking for the total does
    not want. A result kept per member of such a party passes when the plan
    states that scope: a step on its way to the result operates over the
    role by name (`_operand_roles`: a rank ordering it, a share or quotient
    keyed on it, or a place-level filter on it, since `_filter_shape`
    refuses an `EntityIn` naming a member of an open role, by
    `unknown_names`), or, like `denominator_scope='pooled'`
    (`_check_population_claims_are_cited`), the dataset requirement that
    opened the role cites a decision whose `fixes` states its `across`, every
    word of it. An ask the result answers states the scope too when it
    breaks down by that party (`AskBreakdown.by`), in the role's word or
    another on the same side of the flow (`planner.parties.same_party`): it
    asks for one figure per member. A
    result that sums the role away first, through an aggregate, keeps no
    open role and passes.

    The results checked are those `answering_results` names, except a
    dataset requirement of an `AnswerMode.SERIES` plan that no ask names:
    that is the series retrieved as asked, one per member, for a chart to
    draw. Requires a plan whose requirements already validated, and reads
    them as they run (`split_of`), naming for each gap the dataset
    requirement the model wrote.
    """
    split = split_of(plan)
    requirements_by_id = {requirement.id: requirement for requirement in split.requirements}
    decisions = {decision.slot: decision for decision in plan.decisions}
    shapes = _split_shapes(split)
    by = {breakdown.ask: breakdown.by for breakdown in plan.ask_breakdowns}
    listed: dict[str, set[str]] = {}
    for answer in plan.answered:
        for output in answer.outputs:
            listed.setdefault(output, set()).update(by.get(answer.ask, ()))
    gaps: list[ResultScopeGap] = []
    for output_id, ask in answering_results(plan).items():
        if (
            ask is None
            and plan.answer_mode is AnswerMode.SERIES
            and is_dataset(requirements_by_id[output_id])
        ):
            continue
        operated = {
            key
            for step_id in _upstream(output_id, requirements_by_id)
            for key in _operand_roles(requirements_by_id[step_id], shapes)
        }
        for role in shapes[output_id].roles:
            if not role.open or (role.role, role.requirement_id) in operated:
                continue
            dataset = requirements_by_id[role.requirement_id]
            assert isinstance(dataset, DatasetRequirement)
            assert role.role is not None, "an open dimension is one `across` word"
            if party_among(role.role, listed.get(output_id, ())):
                continue
            if any(
                (fixes := decisions[slot].fixes) is not None and _same(fixes.across, dataset.across)
                for slot in dataset.decision_ids
            ):
                continue
            gaps.append(ResultScopeGap(output_id, ask, role.role, origin_of(split, dataset.id)))
    return gaps


class PeriodReductionGap(NamedTuple):
    """A step that turns several years into one figure for a result no ask across years asks for.

    `step_id` is the reducing step and `held` the years it reduces
    (`YearsHeld`), with the dataset requirement it rests on.
    `output_id` is the first answering result computed from it
    (`answering_results`) that answers an ask `plan.asks_across_years` does
    not number, or answers no ask, and `asks` the numbers of those asks,
    empty when it answers none. `asked_across` says another answering
    result computed from the step answers an ask across years, so the step
    itself is asked for. `together_with` names the other steps whose
    one-year changes the plan has to make with this one for
    `held.one_year` to be admitted, empty where it is admitted alone
    (`_one_year_offered`).
    """

    step_id: str
    output_id: str
    asks: tuple[int, ...]
    held: YearsHeld
    asked_across: bool
    together_with: tuple[str, ...] = ()


def unstated_period_reductions(plan: Plan) -> list[PeriodReductionGap]:
    """Each step of `plan` that reduces across years for a result no ask across years asks for.

    A dataset requirement's `period` is the window of the search that found
    its source, which for a question naming no years is every year the
    source holds. An `aggregate` whose `group_by` lacks `period`, or a `rank`
    with a `reduction` and `per_period` unset, turns the years of its input
    into one figure per entity (`_years_reduced`). Such a step passes when
    every answering result computed from it (`answering_results`), the step
    included, answers at least one ask and every ask it answers is one
    `plan.asks_across_years` numbers: the asks the orchestrator, which holds
    the user's words, marked as one figure over several years. It passes
    too when `plan.period_licences` holds a licence for it, with its kind
    and `reduction`: the planner, where it reads the user's own words, said
    they ask for that figure (`period_licences_held`). Otherwise a result
    that answers no ask, a step no answering result is computed from, and a
    plan with no asks license nothing.

    Requires a plan whose requirements already validated, and reads them as
    they run (`split_of`). A copy the split adds passes its input's years on
    (`passes_observation_years`), so it reduces none, and each gap's
    `held.dataset_id` names the dataset requirement the model wrote.
    """
    split = split_of(plan)
    requirements_by_id = {requirement.id: requirement for requirement in split.requirements}
    shapes = _split_shapes(split)
    across_years = set(plan.asks_across_years)
    licensed = set(plan.period_licences)
    asks_of: dict[str, list[int]] = {output: [] for output in answering_results(plan)}
    for answer in plan.answered:
        for output in answer.outputs:
            asks_of[output].append(answer.ask)
    gaps: list[PeriodReductionGap] = []
    for step in split.requirements:
        reduced = _years_reduced(step, shapes)
        if reduced is None or _licence_for(step) in licensed:
            continue
        reduced = reduced._replace(dataset_id=origin_of(split, reduced.dataset_id))
        computed = [
            output for output in asks_of if step.id in _upstream(output, requirements_by_id)
        ] or [step.id]
        offending: tuple[str, tuple[int, ...]] | None = None
        asked_across = False
        for output_id in computed:
            asks = asks_of.get(output_id, ())
            unmarked = tuple(ask for ask in asks if ask not in across_years)
            if unmarked or not asks:
                offending = offending or (output_id, unmarked)
            if any(ask in across_years for ask in asks):
                asked_across = True
        if offending is not None:
            gaps.append(
                PeriodReductionGap(
                    step_id=step.id,
                    output_id=offending[0],
                    asks=offending[1],
                    held=reduced,
                    asked_across=asked_across,
                )
            )
    return _one_year_offered(gaps, plan)


def _one_year_offered(gaps: list[PeriodReductionGap], plan: Plan) -> list[PeriodReductionGap]:
    """`gaps` with the one year a refusal offers each step: one `plan` is admitted with once it reads it.

    Each step is offered the first year tried (`_one_year_tried`) whose
    change, made to that step alone, gives a plan that passes
    (`_one_year_admits`). The steps not asked across years that no such
    year passes for are then tried together, each on its first year tried
    and then each on its last: the two sides of one pairing can each match
    the other only once both read one year. Where one of those plans
    passes, each of them is offered its year in it, together with the
    others (`PeriodReductionGap.together_with`). Every other step is
    offered none.
    """
    tried = {gap.step_id: _one_year_tried(gap.held, gap.step_id, plan) for gap in gaps}
    alone: dict[str, OneYearRead] = {}
    for step_id, candidates in tried.items():
        read = next((read for read in candidates if _one_year_admits(plan, {step_id: read})), None)
        if read is not None:
            alone[step_id] = read
    unmet = [
        gap.step_id
        for gap in gaps
        if tried[gap.step_id] and gap.step_id not in alone and not gap.asked_across
    ]
    together: dict[str, OneYearRead] = {}
    if len(unmet) > 1:
        joint = ({step_id: tried[step_id][at] for step_id in unmet} for at in (0, -1))
        together = next((reads for reads in joint if _one_year_admits(plan, reads)), {})
    return [
        gap._replace(
            held=gap.held._replace(one_year=alone.get(gap.step_id, together.get(gap.step_id))),
            together_with=tuple(step_id for step_id in together if step_id != gap.step_id)
            if gap.step_id in together
            else (),
        )
        for gap in gaps
    ]


def _one_year_tried(held: YearsHeld, step_id: str, plan: Plan) -> list[OneYearRead]:
    """The one years tried for `step_id` in `plan`, in order; none where `held` holds no year it can read alone.

    The year first tried is `held.one_year`. Where it follows the newest
    data, the change that reads it makes the step roll, or read a filter
    that rolls, so its rolling year joins the group the step's own rolling
    years would (`rolling_groups`) and is stated under the newest year the
    other rolling years of that group stand for. Where they stand for
    several, the year tried disagrees with one of them, so
    `_one_year_admits` refuses it (`rolling_years_disagree`). The year tried
    next is the last year the step holds today, fixed.
    """
    read = held.one_year
    if read is None:
        return []
    requirements_by_id = {requirement.id: requirement for requirement in plan.evidence_requirements}
    tried = [OneYearRead(year=held.years.end, offset=None)]
    if read.offset is not None:
        reads, rolling = _rolling_reads(requirements_by_id, joining=step_id)
        (members,) = [group for group in rolling_groups(reads, rolling=rolling) if step_id in group]
        newest = {
            period.latest_implied_by(year)
            for member in members
            if member != step_id
            for year, period in _rolling_years(requirements_by_id[member])
        }
        year = read.year if not newest else newest.pop() + read.offset
        tried.insert(0, OneYearRead(year=year, offset=read.offset))
    return tried


def _one_year_admits(plan: Plan, reads: Mapping[str, OneYearRead]) -> bool:
    """Whether `plan` passes once each step `reads` names reads its year there (`one_year_followed`).

    The change is made to the plan the model wrote (`authored`), as the
    planner would make it, and passes when that plan validates as a
    `Plan` under `plan`'s `first_years`, the rules every plan
    `propose_plan` records is built under: a rolling year can leave the
    step no year, a fixed year can be passed by a first year that follows
    the newest data, and a window a decision the rank cites fixes stays as
    the decision states it. Validation splits it (`split_of`), so a year
    that follows the newest data reads its dataset's whole history through
    copies of its own and every other result keeps the years it read. A
    dataset whose first year `plan` does not hold cannot be read so, and
    the change fails there.
    """
    followed = list(authored(plan).evidence_requirements)
    for step_id, read in reads.items():
        followed = one_year_followed(followed, step_id, read)
    return _admits(plan, followed)


def keep_years_admits(plan: Plan, step_id: str, change: Mapping[str, object]) -> bool:
    """Whether `plan` passes once the step `step_id` takes the fields `change` states.

    `change` is how a `period_reduction_unstated` refusal has the step keep
    its years (`submission.service._keep_years`): a `group_by` keeping
    `period`, or `per_period` true. It is made and checked as
    `_one_year_admits` makes and checks a one-year change, so a decision
    the step cites that fixes the field otherwise refuses it. A step the
    model did not write is no change it can make.
    """
    written = authored(plan).evidence_requirements
    if all(step.id != step_id for step in written):
        return False
    followed = [
        type(step).model_validate({**step.model_dump(), **change}) if step.id == step_id else step
        for step in written
    ]
    return _admits(plan, followed)


def _admits(plan: Plan, requirements: Sequence[EvidenceRequirement]) -> bool:
    """Whether the plan `plan`'s author wrote validates with `requirements`, under `plan`'s `first_years`."""
    try:
        Plan.model_validate(
            {
                **authored(plan).model_dump(),
                "evidence_requirements": requirements,
                "first_years": plan.first_years,
                "translation": None,
                "workflow": None,
            }
        )
    except ValueError:
        return False
    return True


def one_year_followed(
    requirements: Sequence[EvidenceRequirement], step_id: str, read: OneYearRead
) -> list[EvidenceRequirement]:
    """`requirements` once the step `step_id` reads the one year `read` names, and nothing else changes.

    This is the change a `period_reduction_unstated` refusal offers
    (`submission.service.OneYear`). A rank sets its own window on the year,
    both ends rolling at `read.offset` where it follows the newest data. An
    aggregate reads its own input through a new filter keeping the year with
    op `eq`, rolling at that offset, under the first free id of `one_year`,
    `one_year_2` and on.
    """
    rolling = None if read.offset is None else RelativePeriod(offset=read.offset)
    (index,) = [i for i, step in enumerate(requirements) if step.id == step_id]
    step = requirements[index]
    followed = list(requirements)
    if isinstance(step, RankRequirement):
        window = (
            None if rolling is None else RollingWindow(window_start=rolling, window_end=rolling)
        )
        followed[index] = step.model_copy(
            update={"window_start": read.year, "window_end": read.year, "rolling": window}
        )
        return followed
    assert isinstance(step, AggregateRequirement), step
    taken = {requirement.id for requirement in requirements}
    filter_id = next(
        candidate
        for candidate in itertools.chain(
            ("one_year",), (f"one_year_{n}" for n in itertools.count(2))
        )
        if candidate not in taken
    )
    one_year = FilterRequirement(
        id=filter_id,
        input_id=step.input_id,
        predicates=(PeriodThreshold(op="eq", year=read.year, rolling=rolling),),
    )
    followed[index : index + 1] = [one_year, step.model_copy(update={"input_id": filter_id})]
    return followed


def period_licences_held(
    plan: Plan, *, named: Sequence[str], previous: Plan | None
) -> tuple[PeriodLicence, ...]:
    """The licences `plan` holds: those of `previous` it keeps, and one for each step `named`.

    `named` is the `across_years` of the `propose_plan` call that states
    `plan`, the steps whose years the user's own words, as the planner read
    them, ask to combine. `submission.service.admit` empties it for a call
    made where the planner reads none of those words. A licence of `previous`,
    the plan the call amends, holds while `plan` states a step of its id and
    kind that combines its years with the licensed reduction
    (`_keeps_licence`), whatever years it reads: a replan that narrows the
    years to one and a later one that widens them again keep the figure the
    user asked for. It lies unused while a `rank` of its id states no
    `reduction`, and admits the rank again once it states the licensed
    one. An `aggregate` grouping by `period`, a `rank` set `per_period`, a
    step stating another reduction, a step of another kind and a removed
    step drop it, since each states another figure. A step
    renamed together with its decisions holds no licence of its old id, and
    one named again in the same call takes a new one. A first draft
    (`previous` `None`) holds only the steps it names.

    Raises:
        ValueError: If `named` names a step `plan` does not state, or one
            that keeps its years.
    """
    steps = {requirement.id: requirement for requirement in plan.evidence_requirements}
    granted = {name: _licence_for(steps.get(name)) for name in named}
    refused = sorted(name for name, licence in granted.items() if licence is None)
    if refused:
        raise ValueError(
            f"`across_years` names {', '.join(map(repr, refused))}, which the plan states as "
            "no step that combines years: name an `aggregate` whose `group_by` leaves out "
            "`period`, or a `rank` with a `reduction` and `per_period` false"
        )
    held = {
        licence.step_id: licence
        for licence in (previous.period_licences if previous is not None else ())
        if _keeps_licence(steps.get(licence.step_id), licence)
    }
    held.update((name, licence) for name, licence in granted.items() if licence is not None)
    return tuple(held[step_id] for step_id in steps if step_id in held)


def _keeps_licence(step: EvidenceRequirement | None, licence: PeriodLicence) -> bool:
    """Whether `step`, of the licence's id, keeps `licence`.

    It keeps it while it combines its years with the licensed reduction, or
    is a `rank` of that kind stating no `reduction`, which reads one year.
    An `aggregate` grouping by `period` and a `rank` set `per_period` state
    a figure for each year, which drops it.
    """
    if step is None or step.kind != licence.step_kind:
        return False
    if isinstance(step, RankRequirement) and step.reduction is None:
        return not step.per_period
    return _licence_for(step) == licence


def _licence_for(step: EvidenceRequirement | None) -> PeriodLicence | None:
    """The licence `step` needs to combine its years; `None` when it keeps them.

    An `aggregate` whose `group_by` lacks `period`, and a `rank` with a
    `reduction` and `per_period` false, combine the years they read.
    """
    if isinstance(step, AggregateRequirement):
        if GroupBy.PERIOD in step.group_by:
            return None
    elif isinstance(step, RankRequirement):
        if step.reduction is None or step.per_period:
            return None
    else:
        return None
    return PeriodLicence(step_id=step.id, step_kind=step.kind, reduction=step.reduction)


class OneYearRead(NamedTuple):
    """The one year a step can read in place of the years it holds, and how newer data moves it.

    `year` is the year it reads today, and `offset` the offset from the
    anchor at which a bound following the newest data keeps it, `None` for
    a fixed year.
    """

    year: int
    offset: int | None


class YearsHeld(NamedTuple):
    """The years a step reads from its input, one row per entity for each (`_years_held`).

    `years` are the years it holds today. `follows_newest` says newer data
    adds later years, and `until` the last year a fixed bound lets them
    reach, `None` when nothing stops them. `one_year` is the year the step
    can read alone and every series keeps holding as newer data arrives
    (`_one_year_read`). A refusal offers one the plan reading it is admitted
    with, `None` where no year is (`_one_year_offered`).
    """

    years: Period
    follows_newest: bool
    until: int | None
    one_year: OneYearRead | None
    dataset_id: str

    @property
    def several(self) -> bool:
        """Whether they are, or newer data makes them, more than one year."""
        return self.years.end > self.years.start or self.follows_newest

    def phrase(self) -> str:
        """The years as a refusal names them."""
        start, end = self.years.start, self.years.end
        stops = "" if self.until is None else f", as far as {self.until},"
        if self.follows_newest:
            return f"the years from {start} to the newest{stops}"
        return f"{start}-{end}"


def _years_reduced(
    requirement: EvidenceRequirement, shapes_by_id: Mapping[str, FrameShape]
) -> YearsHeld | None:
    """The years `requirement` turns into one figure per entity; `None` when it reduces none.

    A step that combines the years it reads (`_licence_for`) reduces the
    years its input holds (`_years_held`) when they are several
    (`YearsHeld.several`). An `aggregate` that groups by `period`, and a
    `rank` that is `per_period` or states no `reduction`, keep them.
    """
    if _licence_for(requirement) is None:
        return None
    assert isinstance(requirement, AggregateRequirement | RankRequirement)
    held = _years_held(requirement, shapes_by_id[requirement.input_id])
    return held if held is not None and held.several else None


def _years_held(
    requirement: AggregateRequirement | RankRequirement, input_shape: FrameShape
) -> YearsHeld | None:
    """The years `requirement` reads per entity from `input_shape`; `None` when it holds no series of years.

    The input holds years per entity when its rows are labelled with the
    years they were observed in (`TimeLabel.OBSERVATION`). Every
    `planner.shapes` transform keeps that reading: a step that collapses the
    years labels its rows a `SPAN`, one that picks a year per entity labels
    them `PICKED`, each two-sided verb takes the narrower label of its sides
    and the years both hold, and a filter or a window that leaves one year
    narrows `period` to it. The years are those `_years_read` finds.
    """
    if input_shape.time is not TimeLabel.OBSERVATION:
        return None
    return _years_read(requirement, input_shape)


def _years_read(
    requirement: AggregateRequirement | RankRequirement, input_shape: FrameShape
) -> YearsHeld | None:
    """The years of `input_shape` `requirement` reads; `None` when no dataset requirement bounds them.

    They are the input's `period` and its `drift` once a rank's own window
    is applied (`shapes.windowed`). Each `planner.shapes` transform states
    how newer data moves them: a dataset retrieved with no end year adds
    each newer year until a fixed bound stops it. They stay one year when
    the last year is fixed there, or when the first year and the last both
    follow the anchor, which a window does with both ends at one offset. A
    first year that follows the anchor ahead of an end open to the data
    keeps every later year a series reports (`PeriodDrift.widens`).
    """
    window: Period | None = None
    if (
        isinstance(requirement, RankRequirement)
        and requirement.window_start is not None
        and requirement.window_end is not None
    ):
        window = Period(start=requirement.window_start, end=requirement.window_end)
    rolling = requirement.rolling if isinstance(requirement, RankRequirement) else None
    years, drift = windowed(input_shape, window, rolling)
    if years is None:
        return None
    return YearsHeld(
        years=years,
        follows_newest=drift.widens,
        until=drift.until if drift.widens else None,
        one_year=_one_year_read(years, drift),
        dataset_id=input_shape.roots[0],
    )


def _one_year_read(years: Period, drift: PeriodDrift) -> OneYearRead:
    """The one year of `years`, moving as `drift` says, that a step can read and keep holding.

    It is the last year held today. A last year that newer data moves
    follows the anchor at the offset of the bound that sets it, or at 0
    where it is open to each series' newest, which at offset 0 the anchor
    marks for half the series at least. A fixed last year, and one a fixed
    bound stops (`until`), give a fixed year, since a year on the anchor
    over years a fixed bound caps runs out (`planner.shapes.anchor_year_stays`).
    """
    if not anchor_year_stays(drift):
        return OneYearRead(year=years.end, offset=None)
    if drift.end is EndDrift.DATA:
        return OneYearRead(year=years.end, offset=0)
    return OneYearRead(year=years.end, offset=drift.end_offset)


def _upstream(
    requirement_id: str, requirements_by_id: Mapping[str, EvidenceRequirement]
) -> set[str]:
    """`requirement_id` and every requirement its result is computed from."""
    seen: set[str] = set()
    pending = [requirement_id]
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(inputs_of(requirements_by_id[current]))
    return seen


def _operand_roles(
    requirement: EvidenceRequirement, shapes_by_id: Mapping[str, FrameShape]
) -> set[tuple[str | None, str]]:
    """The role dimensions `requirement` operates over by name, each as its role and dataset requirement.

    A rank orders the dimension its `axis` selects, the lone one when it
    states none. A share_of or quotient_of states `axis` to give one figure
    per member of the numerator's dimension it names. A filter narrows the
    dimensions its `EntityIn` predicates name, and a predicate naming no
    role counts only over an input with one dimension, since its names may
    sit in any of several. An `EntityIn` names only what the requirements
    state (`unknown_names`), so it reaches an open dimension only where a
    named one shares its role phrase. A `PlaceLevel` keeps one level of the place
    dimension. Each is resolved against its input's shape the way the
    shape transform resolves it (`planner.shapes.roles_named`).
    """
    selected: list[RoleDimension] = []
    if isinstance(requirement, RankRequirement):
        selected.append(_selected_role(shapes_by_id[requirement.input_id].roles, requirement.axis))
    elif isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        if requirement.axis is not None:
            selected.extend(
                roles_named(shapes_by_id[requirement.numerator.input_id].roles, requirement.axis)
            )
    elif isinstance(requirement, FilterRequirement):
        roles = shapes_by_id[requirement.input_id].roles
        for predicate in requirement.predicates:
            if isinstance(predicate, EntityIn):
                if predicate.role is not None:
                    selected.extend(roles_named(roles, predicate.role))
                elif len(roles) == 1:
                    selected.extend(roles)
            elif isinstance(predicate, PlaceLevel):
                if predicate.role is not None:
                    selected.extend(roles_named(roles, predicate.role))
                else:
                    selected.extend(role for role in roles if role.place)
    return {(role.role, role.requirement_id) for role in selected}


def _patched[T](
    current: tuple[T, ...],
    amended: Sequence[T],
    removed: Sequence[str],
    *,
    key: str,
) -> tuple[T, ...]:
    """Apply `amended` and `removed` to `current`, keyed on `key` in that order.

    An item in `amended` whose key `current` already holds replaces the item in
    place, so a patch that changes one field of one decision does not reorder
    the plan. One whose key is new is appended. Removal is applied after the
    replaces and additions, and a removal naming a key the patch has just
    added removes that item too. A removal naming no key at all is refused. A
    slot or id that names nothing is a mistake to report back, not a silently
    ignored line in the patch.
    """
    order = [getattr(item, key) for item in current]
    by_key: dict[str, T] = {getattr(item, key): item for item in current}
    for item in amended:
        name = getattr(item, key)
        if name not in by_key:
            order.append(name)
        by_key[name] = item
    unknown = sorted(set(removed) - set(by_key))
    if unknown:
        raise ValueError(f"every removed {key} must name one the plan states; unknown: {unknown!r}")
    dropped = set(removed)
    return tuple(by_key[name] for name in order if name not in dropped)


def _patched_accounts(
    plan: Plan,
    *,
    answered: Sequence[AskAnswer],
    declined: Sequence[Decline],
    same_asks: bool,
    dropped: Collection[int],
) -> dict[str, tuple[Any, ...]]:
    """Apply a patch's answers and declines to `plan`'s, and its drops.

    An ask the patch answers or declines is accounted for by the patch alone:
    whatever answered, declined or dropped it before is dropped. A decline
    naming no ask replaces the one with its code, as `_patched` keys it.
    An ask in `dropped` joins `dropped_asks`, and whatever answered or
    declined it before goes. Unless `same_asks`, the patch accounts for
    every ask: `plan`'s answers, drops and the declines naming an ask are
    numbered against a list that no longer holds.
    """
    restated = {answer.ask for answer in answered} | {
        decline.ask_ref for decline in declined if decline.ask_ref is not None
    }
    if not same_asks:
        restated |= (
            {answer.ask for answer in plan.answered}
            | {decline.ask_ref for decline in plan.declined if decline.ask_ref is not None}
            | set(plan.dropped_asks)
        )
    dropped = {*dropped, *(number for number in plan.dropped_asks if number not in restated)}
    return {
        "answered": _patched(
            tuple(
                answer
                for answer in plan.answered
                if answer.ask not in restated and answer.ask not in dropped
            ),
            answered,
            (),
            key="ask",
        ),
        "declined": _patched(
            tuple(
                decline
                for decline in plan.declined
                if decline.ask_ref not in restated and decline.ask_ref not in dropped
            ),
            declined,
            (),
            key="key",
        ),
        "dropped_asks": tuple(sorted(dropped)),
    }


def _reject_repeats(names: Iterable[str], *, what: str) -> None:
    seen: set[str] = set()
    repeated = sorted({name for name in names if name in seen or seen.add(name)})
    if repeated:
        raise ValueError(f"every {what} must be unique; repeated: {repeated!r}")


class SessionState(Protocol):
    """What the agents need of session state: read a key, write a key."""

    def get(self, key: str, default: Any = None, /) -> Any: ...

    def __setitem__(self, key: str, value: Any, /) -> None: ...


def period_window(
    period: Period, *, end_open: bool = False, include: Iterable[str] = ()
) -> dict[str, object]:
    """`period` as an identity's `requested_window`.

    With `end_open` the range states `start_year` alone, the form apis
    ends at the current year at every mint
    (`datasets_api.adapter.window_to_identity` writes no `end_year` key
    either), so the definition reaches years published after the plan.

    `include` names the held-back classes (`"partial"`, `"projected"`) the
    window opts into, in the identity's normal form: sorted, de-duplicated,
    and omitted when empty. An open window never carries it, since apis
    leaves held-back rows out of open reads.
    """
    if end_open:
        return open_window(period.start)
    window: dict[str, object] = {
        "kind": "range",
        "start_year": period.start,
        "end_year": period.end,
    }
    if classes := sorted(set(include)):
        window["include"] = classes
    return window


def open_window(start_year: int) -> dict[str, object]:
    """The `requested_window` from `start_year` with no end year."""
    return {"kind": "range", "start_year": start_year}


def licensed_include(
    requirement: DatasetRequirement, plan: Plan, block: Mapping[str, Any] | None
) -> tuple[str, ...]:
    """The held-back classes `requirement` is retrieved with, as a window's `include`:
    those the plan's licence (`Plan.named_years`, `Plan.projection_asked`) grants its
    `period` over the runs `block` states (`planner.licence.include_for`). `block`
    is the one `include_block` resolves, `None` where none is on record. A
    requirement stating `period_end_open` opts into none."""
    if requirement.period_end_open:
        return ()
    period = requirement.period
    licence = Licence(named=plan.named_years, projection=plan.projection_asked)
    runs = None if block is None else pin_block_held_back(block)
    return include_for(period.start, period.end, licence=licence, runs=runs)


def include_block(
    spec_id: str,
    *,
    blocks: Mapping[str, PinSource],
    copies: Mapping[str, WindowedPin],
) -> Mapping[str, Any] | None:
    """The spec block a retrieval of the pin `spec_id` reads its `include` against
    (`licensed_include`): for a windowed copy in `copies` (`windowed_pins`), the
    block of the pin it was copied from; otherwise the pin's own, from `blocks`,
    the blocks on record. Admission (`submission.service._window_pins`) and
    discovery (`translator.discovery`) both resolve it here. `None` where neither
    is on record."""
    copy = copies.get(spec_id)
    origin = copy.windowed_from if copy is not None else spec_id
    source = blocks.get(origin)
    return source.spec_block(origin) if source is not None else None


def retrieves_period(
    window: object,
    requirement: DatasetRequirement,
    *,
    first_year: int | None,
    include: Iterable[str] = (),
) -> bool:
    """Whether `window`, an identity's `requested_window`, is one `requirement` is retrieved over.

    A closed requirement is retrieved over its `period` exactly, opting into
    the held-back classes `include` names (`licensed_include`). One stating
    `period_end_open` is retrieved over a range with no end year, from
    `first_year` where it reads its dataset's whole history, the year the
    plan's split reads it from (`HistorySplit.whole_history`), and from its
    period's start otherwise (`submission.service._window_pins`).
    """
    if not requirement.period_end_open:
        return window == period_window(requirement.period, include=include)
    start = requirement.period.start if first_year is None else first_year
    return window == open_window(start)


class FullHistory(NamedTuple):
    """The first year a dataset holds, and the rows of every year it holds when Search counted them."""

    first_year: int
    rows: int | None


def _whole_year(value: object) -> int | None:
    """`value` as a year when it is one: an integer, or the text of one."""
    if isinstance(value, bool) or not isinstance(value, int | str):
        return None
    try:
        return int(value)
    except ValueError:
        return None


def full_history(block: Mapping[str, Any]) -> FullHistory | None:
    """What Search's answer `block` states about every year its dataset holds.

    Only an answer for a definition over no window (`requested_window` of
    kind `all`) states it: any other answer reads the years inside the
    window it was asked for. The first year is `resolved.download.window`'s,
    the first year of the points a mint writes, or else
    `resolved.stat_vars.data_date_range`'s, as `harness.tool_contracts`
    reads the `window` the planner is shown. The rows are
    `resolved.download.rows`, which counts through any projection years the
    definition holds, so they bound the rows of the same years retrieved up
    to the current one. `None` when the answer is over a window or states no
    first year.
    """
    identity = block_identity(block)
    requested = identity.get("requested_window") if identity is not None else None
    if not isinstance(requested, Mapping) or requested.get("kind") != "all":
        return None
    resolved = block.get("resolved")
    if not isinstance(resolved, Mapping):
        return None
    download = resolved.get("download")
    download = download if isinstance(download, Mapping) else {}
    window = download.get("window")
    first_year = _whole_year(window.get("start_year")) if isinstance(window, Mapping) else None
    if first_year is None:
        stat_vars = resolved.get("stat_vars")
        dates = stat_vars.get("data_date_range") if isinstance(stat_vars, Mapping) else None
        first_year = _whole_year(dates.get("start")) if isinstance(dates, Mapping) else None
    if first_year is None:
        return None
    rows = download.get("rows")
    counted = isinstance(rows, int) and not isinstance(rows, bool)
    return FullHistory(first_year=first_year, rows=rows if counted else None)


class RecordedDefinition(Protocol):
    """A dataset's definition as a search in the conversation recorded it (`recorded_identity`).

    `identity` is the identity document its spec_id hashes from, and
    `groups` the sets a role's places were asked for as.
    """

    @property
    def identity(self) -> Mapping[str, Any]: ...

    @property
    def groups(self) -> tuple[ResolvedGroup, ...]: ...


class WindowedPin(StrictModel):
    """A pinned dataset whose identity is on record, copied over a requirement's window.

    `spec_id` and `identity` are the recorded identity of `windowed_from`
    over that window (`data_mcp.definition_writes.windowed_identity`), the
    ones `get_data`'s `scope.window` would mint (`windowed_pin`). The window
    is the requirement's period, or a range with no end year for a
    requirement stating `period_end_open`. `groups` are the sets its places
    were asked for as, posted again beside the copy.
    """

    spec_id: SpecId
    identity: dict[str, Any]
    windowed_from: SpecId
    resolved_sources: tuple[ResolvedSourceMention, ...] = Field(
        default=(), exclude_if=lambda mentions: not mentions
    )
    groups: tuple[ResolvedGroup, ...] = Field(default=(), exclude_if=lambda groups: not groups)


def full_histories(state: SessionState) -> dict[str, FullHistory | None]:
    """What `FULL_HISTORIES_STATE_KEY` holds, by spec_id; empty when unset.

    A spec_id held with `None` was read, and its answer stated no first year.
    """
    stored = state.get(FULL_HISTORIES_STATE_KEY) or {}
    return {
        spec_id: None if raw is None else FullHistory(raw["first_year"], raw["rows"])
        for spec_id, raw in stored.items()
    }


def save_full_history(state: SessionState, spec_id: str, history: FullHistory | None) -> None:
    """Record `history` as what a read of the dataset `spec_id` over no window stated."""
    stored = dict(state.get(FULL_HISTORIES_STATE_KEY) or {})
    stored[spec_id] = None if history is None else history._asdict()
    state[FULL_HISTORIES_STATE_KEY] = stored


def block_identity(block: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The identity `block`'s definition carries; `None` when either is not a mapping."""
    definition = block.get("definition")
    identity = definition.get("identity") if isinstance(definition, Mapping) else None
    return identity if isinstance(identity, Mapping) else None


def windowed_pin(
    spec_id: str, recorded: RecordedDefinition, window: Mapping[str, Any]
) -> WindowedPin:
    """The dataset `spec_id`, whose definition is `recorded`, over `window` in place of its own years."""
    copy_id, copied = windowed_identity(recorded.identity, window)
    return WindowedPin(
        spec_id=copy_id,
        identity=copied,
        windowed_from=spec_id,
        groups=recorded.groups,
        resolved_sources=getattr(recorded, "resolved_sources", ()),
    )


def windowed_pins(state: SessionState) -> dict[str, WindowedPin]:
    """The copies `WINDOWED_PINS_STATE_KEY` holds, by spec_id; empty when unset.

    A copy stored in a shape `WindowedPin` rejects, one a release with other
    fields wrote, is left out, and the omission is logged. A requirement
    pinned to it is then discovered through `search`.
    """
    pins: dict[str, WindowedPin] = {}
    errors: list[ValidationError] = []
    for raw in state.get(WINDOWED_PINS_STATE_KEY) or []:
        try:
            pin = WindowedPin.model_validate(raw)
        except ValidationError as exc:
            errors.append(exc)
        else:
            pins[pin.spec_id] = pin
    if errors:
        warn_left_out(logger, WINDOWED_PINS_STATE_KEY, errors, entries=len(errors))
    return pins


def windowed_origins(state: SessionState) -> dict[str, str]:
    """Each windowed copy's spec_id and the origin it was copied from (`windowed_pins`)."""
    return {pin.spec_id: pin.windowed_from for pin in windowed_pins(state).values()}


def save_windowed_pins(state: SessionState, pins: Iterable[WindowedPin]) -> None:
    """Record `pins` as the copies the recorded plan pins."""
    state[WINDOWED_PINS_STATE_KEY] = [pin.model_dump(mode="json") for pin in pins]


# The current conversation's lookup of the spec block an earlier turn stored
# for a spec_id (`harness.studio_state.ConversationState.earlier_block`), set
# by `harness.studio` for each segment. A turn's session state holds no
# earlier turn's block, so a pin or a fetch of one reads it here.
current_earlier_block: ContextVar[Callable[[str], Mapping[str, Any] | None] | None] = ContextVar(
    "earlier_block", default=None
)


def earlier_block(spec_id: str) -> Mapping[str, Any] | None:
    """The spec block an earlier turn of the current conversation stored for
    `spec_id`; `None` outside a conversation or when no earlier turn stored
    one."""
    lookup = current_earlier_block.get()
    return lookup(spec_id) if lookup is not None else None


# The current conversation's lookup of the definition a search in it
# recorded for a spec_id, this turn or an earlier one
# (`harness.studio_state.ConversationState.recorded_identity`), set by
# `harness.studio` for each segment beside `current_earlier_block`. Every
# identity it returns hashes to its spec_id.
current_recorded_identity: ContextVar[Callable[[str], RecordedDefinition | None] | None] = (
    ContextVar("recorded_identity", default=None)
)


def recorded_identity(spec_id: str) -> RecordedDefinition | None:
    """The definition a search in the current conversation recorded for
    `spec_id`; `None` outside a conversation or when none recorded one."""
    lookup = current_recorded_identity.get()
    return lookup(spec_id) if lookup is not None else None


class _ShownDefinition(NamedTuple):
    """The definition of a dataset the planner was shown, as its block carries it,
    with the sets its places were asked for as."""

    identity: Mapping[str, Any]
    groups: tuple[ResolvedGroup, ...] = ()
    resolved_sources: tuple[ResolvedSourceMention, ...] = ()


class DefinitionOnRecord(NamedTuple):
    """Whether a dataset's definition can be put on record, and if not, why.

    `definition` is the definition on record. `reason` says why none is when
    a block carries a definition that cannot be put on record. Both are
    `None` when no definition is on record and none is refused.
    """

    definition: RecordedDefinition | None = None
    reason: str | None = None


def shown_definition(spec_id: str, block: Mapping[str, Any]) -> DefinitionOnRecord:
    """The definition `block`, a spec block for `spec_id`, puts on record.

    Neither field is set when the block carries no definition. `reason` is
    set when it carries one that cannot be put on record: data-mcp's refusal
    (`caller_definition`: it does not hash to `spec_id`, has no RFC 8785
    form, or its compact JSON is past `MAX_IDENTITY_BYTES`;
    `harness.studio_state._turn_identities` leaves such an identity off the
    record too), or the named sets of a block that is not readable as a
    source (`compiler.sources.source_from_spec_block`).
    """
    identity = block_identity(block)
    if identity is None:
        return DefinitionOnRecord()
    try:
        caller_definition({"schema_version": 1, "spec_id": spec_id, "identity": identity})
    except (IdentityMismatch, IdentityUnusable) as exc:
        return DefinitionOnRecord(reason=str(exc))
    try:
        source = source_from_spec_block(block)
    except ValueError:
        return DefinitionOnRecord(reason="its named sets cannot be read")
    return DefinitionOnRecord(_ShownDefinition(identity, source.groups, source.resolved_sources))


def identity_or_refusal(
    pin: str,
    *,
    shown: Mapping[str, PinSource],
    definition_lookup: Callable[[str], RecordedDefinition | None] | None = None,
) -> DefinitionOnRecord:
    """The definition on record for `pin`, and why none is when `pin`'s block in `shown` carries one that cannot be.

    The definition is the one a search in the conversation recorded
    (`recorded_identity`), else the one `definition_lookup` answers:
    `submission.service.admit` and the translator pass the discovery log's
    (`translator.discovery.DiscoveryLog.recorded_definition`), which holds
    each source the translator offered. Otherwise it is the one `pin`'s
    block in `shown` carries, when data-mcp would take it
    (`shown_definition`). A pin compiled in code is on record through that
    block alone. A scope choice switched on the plan card
    (`harness.graph.switch`) or an input put on its calculation's basis
    (`planner.source_reads.compile_on_basis`, `planner.source_reads.compile_whole`)
    is held in `held_sources` and in no search record.

    The reason is `None` with a definition, and when none is on record
    because no search recorded one and `pin`'s block, if any, carries none.
    """
    recorded: RecordedDefinition | None = recorded_identity(pin)
    if recorded is None and definition_lookup is not None:
        recorded = definition_lookup(pin)
    if recorded is not None or pin not in shown:
        return DefinitionOnRecord(recorded)
    block = shown[pin].spec_block(pin)
    return shown_definition(pin, block) if block is not None else DefinitionOnRecord()


def identity_on_record(
    pin: str,
    *,
    shown: Mapping[str, PinSource],
    definition_lookup: Callable[[str], RecordedDefinition | None] | None = None,
) -> RecordedDefinition | None:
    """The definition on record for `pin`; `None` when none is (`identity_or_refusal`).

    A shown block that cannot be put on record, or is not readable as a
    source (`compiler.sources.source_from_spec_block`), puts none on record.
    """
    return identity_or_refusal(pin, shown=shown, definition_lookup=definition_lookup).definition


# The seconds a discovery call made now may take inside a planner entry. That is
# what remains of the request's wall-clock bound (`harness.turn_budget.TurnBudget`).
# Set by `harness.planner_adapter` for each planner run inside a request. Unset
# otherwise, where a call takes its capability row's own timeout.
current_discovery_time_left: ContextVar[Callable[[], float] | None] = ContextVar(
    "discovery_time_left", default=None
)


def discovery_time_left() -> float | None:
    """The seconds a discovery call made now may take; `None` outside a planner entry."""
    time_left = current_discovery_time_left.get()
    return time_left() if time_left is not None else None


class PinSource(StrictModel):
    """A dataset the planner was shown this entry, as a pin of it is honoured.

    `block` is the spec block this turn's search returned for it, `None` when
    none was carried forward. `warnings` are the warning codes of the search
    part that returned it. `settled` says the search settled on it: a
    `definite` part, or a candidate or nearest series the orchestrator
    fetched (`chosen`); a pin of a settled source's measure states the
    measure decision `propose_plan` writes (`submission.service.measure_choices`).
    `earlier_turn` says an earlier turn of the conversation
    read it and no search this turn returned it; its block is then not held
    here but read through `earlier_block` (`spec_block`). `other_count_of`
    is the spec_id of the source that offered this one as another way of
    counting its flow, when only a `fetch` of it settled it
    (`harness.turn_records.SearchReading.other_count_of`): its block then
    names its own measure, which search did not elect. A source offered as
    the same count in other prices has none: its block elects the count
    search elected for the source that offered it. `asked_roles` are the
    flow parties the search part that settled on it asked for, each a
    `planner.parties.PARTY_ROLES` word, empty when it named none.
    """

    provenance_ref: str | None = None
    provenance_account: str | None = None
    block: dict[str, Any] | None = None
    warnings: tuple[str, ...] = ()
    settled: bool = False
    earlier_turn: bool = False
    other_count_of: str | None = None
    asked_roles: tuple[str, ...] = Field(default=(), exclude_if=lambda roles: not roles)

    def spec_block(self, spec_id: str) -> Mapping[str, Any] | None:
        """The spec block a pin of `spec_id`, this source, reuses."""
        return earlier_block(spec_id) if self.earlier_turn else self.block


def warning_codes(warnings: object) -> tuple[str, ...]:
    """The `warning_code` of each warning dict in `warnings`, a list as search returns it.

    Every pin source reads its warnings here, whether `pin_by_search` took
    them from a digest or the orchestrator's stored block did, so a warning
    stating no code is `unspecified` on both.
    """
    if not isinstance(warnings, list):
        return ()
    return tuple(warning_code(warning) for warning in warnings if isinstance(warning, Mapping))


class PinVerdict(StrictModel):
    """Whether admission judged the pin `spec_id` of the dataset requirement
    `requirement_id` to answer a narrower question than the one asked
    (`narrowed`, `translator.discovery.narrowed_pin`). `spec_id` is the pin the
    requirement holds in the plan recorded with the verdict: the copy
    (`WindowedPin`) or the dataset on record admission moved it to."""

    requirement_id: str
    spec_id: SpecId
    narrowed: bool


def pin_verdicts(state: SessionState) -> dict[str, PinVerdict]:
    """The verdicts `PIN_VERDICTS_STATE_KEY` holds, by requirement id; empty when unset.

    An entry stored in a shape `PinVerdict` rejects is left out, and the
    omission is logged; the translator then judges that pin itself.
    """
    held: dict[str, PinVerdict] = {}
    errors: list[ValidationError] = []
    for raw in state.get(PIN_VERDICTS_STATE_KEY) or []:
        try:
            verdict = PinVerdict.model_validate(raw)
        except ValidationError as exc:
            errors.append(exc)
        else:
            held[verdict.requirement_id] = verdict
    if errors:
        warn_left_out(logger, PIN_VERDICTS_STATE_KEY, errors, entries=len(errors))
    return held


def save_pin_verdicts(state: SessionState, verdicts: Iterable[PinVerdict]) -> None:
    """Record `verdicts` as admission's judgement of the recorded plan's pins."""
    state[PIN_VERDICTS_STATE_KEY] = [verdict.model_dump(mode="json") for verdict in verdicts]


def pin_sources(state: SessionState) -> dict[str, PinSource]:
    """The datasets `PIN_SOURCES_STATE_KEY` holds, by spec_id in the order shown; empty when unset."""
    stored = state.get(PIN_SOURCES_STATE_KEY) or {}
    return {spec_id: PinSource.model_validate(raw) for spec_id, raw in stored.items()}


def save_pin_sources(state: SessionState, sources: Mapping[str, PinSource]) -> None:
    """Record `sources` as the datasets the planner was shown this entry."""
    state[PIN_SOURCES_STATE_KEY] = {
        spec_id: source.model_dump(mode="json") for spec_id, source in sources.items()
    }


class AlignedPin(StrictModel):
    """A pin compiled from the pin `origin` on the options `option_ids`, which Search answered as `spec_id`.

    `option_ids` holds one option per axis moved, measure basis or provider
    scope, sorted (`submission.service.Realignment.option_ids`). `digest` is
    Search's answer as a search's digest
    (`harness.tool_contracts.resolver_digest`), which the planner adapter stores
    as a reading of the conversation.

    A declared whole (`whole_axis` set, `DatasetRequirement.whole_of`) is
    the total Search derives from the part pinned to `origin` on `whole_axis`,
    every other choice held on the part's options, and moves no option
    (`option_ids` empty, `submission.service.Realignment.whole_axis`).

    The warning codes on the origin's record when it was compiled are held
    beside it (`compile_warnings`).
    """

    origin: str
    option_ids: tuple[str, ...]
    spec_id: str
    digest: dict[str, Any]
    whole_axis: str | None = None

    @property
    def key(self) -> tuple[str, tuple[str, ...], str | None]:
        """What this pin was compiled for: its origin, its options and the axis it leaves open."""
        return self.origin, self.option_ids, self.whole_axis

    @property
    def block(self) -> Mapping[str, Any] | None:
        """The spec block Search answered the compile with, `None` where it states none."""
        block = self.digest.get("spec_block")
        return block if isinstance(block, Mapping) else None

    @property
    def current(self) -> bool:
        """Whether this release reads the pin: any pin but a declared whole, and a
        whole whose block states the whole Search derived from its part
        (`resolved.scope_choices.derived`), as the answer to a `whole` request does.
        A whole compiled by an earlier release, through an identity edit, states
        none, nor does one held with no block."""
        if self.whole_axis is None:
            return True
        resolved = (self.block or {}).get("resolved")
        scope = resolved.get("scope_choices") if isinstance(resolved, Mapping) else None
        return isinstance(scope, Mapping) and isinstance(scope.get("derived"), Mapping)


def aligned_pins(state: SessionState) -> tuple[AlignedPin, ...]:
    """The pins `ALIGNED_PINS_STATE_KEY` holds that this release reads
    (`AlignedPin.current`), oldest first; empty when unset.

    A declared whole compiled by an earlier release is left out, and the
    omission is logged at debug level, since every reader of a turn reads the
    pins again, so every reader holds the same pins: admission asks
    Search for the whole again (`submission.service._declared_wholes`), and its
    compile replaces the old pin (`submission.service.save_aligned_pin`).
    """
    pins = [AlignedPin.model_validate(raw) for raw in state.get(ALIGNED_PINS_STATE_KEY) or ()]
    stale = [pin.spec_id for pin in pins if not pin.current]
    if stale:
        logger.debug(
            "left out %d whole pins of %s that state no derived whole: %s",
            len(stale),
            ALIGNED_PINS_STATE_KEY,
            stale,
        )
    return tuple(pin for pin in pins if pin.current)


def stale_whole_pins(state: SessionState) -> frozenset[str]:
    """The spec_ids of the whole pins `ALIGNED_PINS_STATE_KEY` holds that
    `aligned_pins` leaves out, as compiled by an earlier release
    (`AlignedPin.current`)."""
    return frozenset(
        pin.spec_id
        for raw in state.get(ALIGNED_PINS_STATE_KEY) or ()
        if not (pin := AlignedPin.model_validate(raw)).current
    )


def rests_on_stale_whole(plan: Plan, state: SessionState) -> bool:
    """Whether a whole of `plan` (`DatasetRequirement.whole_of`) is pinned, or
    retrieved, from a whole pin an earlier release compiled (`stale_whole_pins`),
    or from a copy of one over another window (`windowed_origins`)."""
    stale = stale_whole_pins(state)
    if not stale:
        return False
    origins = windowed_origins(state)
    for requirement in plan.evidence_requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.whole_of is None:
            continue
        source = _stored_source(plan, requirement.id)
        pinned = {requirement.source_spec_id, source.spec_id if source is not None else None}
        if any(origins.get(spec_id, spec_id) in stale for spec_id in pinned if spec_id):
            return True
    return False


def found_sources(state: SessionState) -> dict[str, dict[str, Any]]:
    """The spec blocks `FOUND_SOURCES_STATE_KEY` holds, by spec_id; empty when unset."""
    return dict(state.get(FOUND_SOURCES_STATE_KEY) or {})


def save_found_sources(state: SessionState, blocks: Mapping[str, Mapping[str, Any]]) -> None:
    """Hold `blocks`, by spec_id, beside the found sources' blocks already held
    (`with_blocks`)."""
    state[FOUND_SOURCES_STATE_KEY] = with_blocks(found_sources(state), blocks)


def _states_scope_choices(block: Mapping[str, Any]) -> bool:
    """Whether `block` states `resolved.scope_choices`, so it says how its series
    is counted: as a choice, or as no choice where it has none."""
    return (block.get("resolved") or {}).get("scope_choices") is not None


def scope_unread(block: Mapping[str, Any]) -> dict[str, Any]:
    """`block`, a spec block Search served other than as a `definite` search
    part's own spec, marked `SCOPE_UNREAD_BLOCK_KEY` where it states no
    `resolved.scope_choices`.

    Search states a part's scope choices on a `definite` search part, and on
    a resolve that posts scope entries, alone. A candidate, a nearest series,
    or a resolve posting none states none whatever choices its series has, so
    admission reads them first (`submission.service._aligned_bases`). A
    block stating them says how it is counted wherever it came from.
    """
    if _states_scope_choices(block):
        return dict(block)
    return {**block, SCOPE_UNREAD_BLOCK_KEY: True}


# The keys a spec block carries for the search answer that served it rather
# than for the series its spec_id names: the source constraints the part was
# asked with and the entity rows it bound (`compiler.sources.outcome_from_envelope`).
_SHOWING_KEYS = ("_resolved_sources", "_bound_refs")


@overload
def standing_block(
    holder: Mapping[str, Any],
    *rivals: Mapping[str, Any] | None,
    compiled: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]: ...


@overload
def standing_block(
    holder: Mapping[str, Any] | None,
    *rivals: Mapping[str, Any] | None,
    compiled: Mapping[str, Any] | None = None,
) -> Mapping[str, Any] | None: ...


def standing_block(
    holder: Mapping[str, Any] | None,
    *rivals: Mapping[str, Any] | None,
    compiled: Mapping[str, Any] | None = None,
) -> Mapping[str, Any] | None:
    """The block read for one spec_id that an entry holds as `holder`, where
    `rivals`, blocks a search or a scope read answered, and `compiled`, the
    block of a compile, are held for the same spec_id. `holder` itself, the
    same object, when it stands; `None` when every block is `None`.

    Every reader that meets two blocks of one spec_id decides by this rule
    (`with_blocks`, `held_sources`):

    - One spec_id names one series, so its blocks differ in what they say
      about its scope choices (`_scope_rank`): stated, then none where
      Search counts it no other way, then unread (`SCOPE_UNREAD_BLOCK_KEY`).
      The block saying most stands: `holder`'s on a tie, then `compiled`'s,
      then each of `rivals` in order.
    - Only the scope content moves. `holder` keeps the record of the answer
      that served it (`_SHOWING_KEYS`, and the warnings its entry holds
      beside the block), and no other block's record moves to it.
    - The axes a block marks as the planner's (`PLANNER_AXES_BLOCK_KEY`) say
      who settled the scope choices it states, so they move with a search's
      or a read's choices. A compile's marks name the axes alignment moved
      for the pin it was compiled from, so a compile standing for `holder`
      keeps `holder`'s marks, and the user's or Search's choices on those
      axes are not read as the planner's.
    """
    best, marks = holder, holder
    for rival, moves_marks in ((compiled, False), *((rival, True) for rival in rivals)):
        if rival is not None and _scope_rank(rival) > _scope_rank(best):
            best, marks = rival, rival if moves_marks else holder
    if best is holder or best is None:
        return best
    record = {key: holder[key] for key in _SHOWING_KEYS if holder is not None and key in holder}
    axes = (marks or {}).get(PLANNER_AXES_BLOCK_KEY)
    return {
        **{
            key: value
            for key, value in best.items()
            if key not in _SHOWING_KEYS and key != PLANNER_AXES_BLOCK_KEY
        },
        **record,
        **({PLANNER_AXES_BLOCK_KEY: axes} if axes else {}),
    }


def _scope_rank(block: Mapping[str, Any] | None) -> int:
    """How much `block` says about its spec_id's scope choices: 2 where it states
    them, 1 where it states none and is not marked, as a series Search counts
    no other way, 0 where it is marked unread (`SCOPE_UNREAD_BLOCK_KEY`), and
    -1 where it is absent."""
    if block is None:
        return -1
    if block.get(SCOPE_UNREAD_BLOCK_KEY):
        return 0
    return 2 if _states_scope_choices(block) else 1


def with_blocks(
    held: Mapping[str, Mapping[str, Any]], blocks: Mapping[str, Mapping[str, Any]]
) -> dict[str, Mapping[str, Any]]:
    """`held`, spec blocks by spec_id, with each of `blocks`, a newer answer,
    held for its spec_id: the newer answer holds it, and the held block's
    scope content stands where it says more (`standing_block`). A held
    block `blocks` does not answer is kept as the same object: writers
    replace a block whole, so the shared object stays as stored."""
    return {
        **held,
        **{
            spec_id: dict(standing_block(block, held.get(spec_id)))
            for spec_id, block in blocks.items()
        },
    }


def keep_found_sources(
    state: SessionState,
    plan: Plan,
    *,
    alignments: Iterable[AlignedInput],
    windowed_pins: Iterable[WindowedPin],
    offered: Collection[str],
) -> None:
    """Drop each found source's block `plan` cannot pin, as it is recorded.

    Kept are the block of each requirement's pin, of the pin each compile in
    `alignments` was compiled from (`AlignedInput.origin`), of the pin each
    copy in `windowed_pins` copies (`WindowedPin.windowed_from`), and of each
    source in `offered`: those a referral of `plan` can still offer from the
    discovery log with no search made for it in that translation
    (`translator.discovery.DiscoveryLog.offered_for`). Translation of `plan`
    holds the blocks each search it makes offers. Writes nothing when
    nothing drops.
    """
    held = found_sources(state)
    pinned = {
        *(
            requirement.source_spec_id
            for requirement in plan.evidence_requirements
            if isinstance(requirement, DatasetRequirement)
        ),
        *(alignment.origin for alignment in alignments),
        *(pin.windowed_from for pin in windowed_pins),
        *offered,
    }
    kept = {spec_id: block for spec_id, block in held.items() if spec_id in pinned}
    if len(kept) < len(held):
        state[FOUND_SOURCES_STATE_KEY] = kept


type CompileKey = tuple[str, tuple[str, ...], str | None]


class CompileWarnings(StrictModel):
    """The warning codes under which Search dropped part of the ask for the
    origin of the compile `origin`, `option_ids`, `whole_axis` names
    (`AlignedPin.key`), as the origin's record held them when it was compiled
    (`translator.discovery.pin_warnings`). A compile from a part that
    answered a narrower question answers that narrower question too."""

    origin: str
    option_ids: tuple[str, ...]
    whole_axis: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def key(self) -> CompileKey:
        """The compile these warnings are for (`AlignedPin.key`)."""
        return self.origin, self.option_ids, self.whole_axis


def compile_warnings(state: SessionState) -> dict[CompileKey, tuple[str, ...]]:
    """The warning codes `ALIGNED_PIN_WARNINGS_STATE_KEY` holds, by compile; empty when unset.

    An entry stored in a shape `CompileWarnings` rejects is left out, and the
    omission is logged; its compile is then read as one held before the slot
    existed.
    """
    held: dict[CompileKey, tuple[str, ...]] = {}
    errors: list[ValidationError] = []
    for raw in state.get(ALIGNED_PIN_WARNINGS_STATE_KEY) or []:
        try:
            entry = CompileWarnings.model_validate(raw)
        except ValidationError as exc:
            errors.append(exc)
        else:
            held[entry.key] = entry.warnings
    if errors:
        warn_left_out(logger, ALIGNED_PIN_WARNINGS_STATE_KEY, errors, entries=len(errors))
    return held


def held_sources(state: SessionState) -> dict[str, PinSource]:
    """The spec block on record for each spec_id `state` holds one for: the datasets
    the planner was shown (`pin_sources`), then each compiled pin's
    (`AlignedPin.block`) the planner was not shown, then each source
    translation's discovery found or a scope read answered (`found_sources`)
    that neither holds.

    Read for what a spec_id is, its identity, years and codes, which every
    holder of the spec_id shares. A compiled pin's or found source's entry
    states that block alone, so nothing about how the pin was chosen is read
    from it. Where several hold a block for one spec_id, the entry is the
    first of them and its block the one `standing_block` reads: a shown
    entry keeps what it records of the showing, and reads the scope content
    of a compiled or found block that says more about its scope choices.
    Only the spec_ids held more than once are ranked.
    """
    return held_blocks(pin_sources(state), aligned_pins(state), found_sources(state))


def held_blocks(
    shown: Mapping[str, PinSource],
    compiled: Iterable[AlignedPin],
    found: Mapping[str, Mapping[str, Any]],
) -> dict[str, PinSource]:
    """`held_sources` of a state whose `pin_sources` are `shown`, whose
    `aligned_pins` are `compiled` and whose `found_sources` are `found`."""
    compiled_blocks = {pin.spec_id: block for pin in compiled if (block := pin.block) is not None}
    held = {
        **{
            spec_id: PinSource(block=dict(block))
            for spec_id, block in compiled_blocks.items()
            if spec_id not in shown
        },
        **shown,
    }
    held |= {
        spec_id: PinSource(block=dict(block))
        for spec_id, block in found.items()
        if spec_id not in held
    }
    rivalled = shown.keys() & (compiled_blocks.keys() | found.keys()) | (
        compiled_blocks.keys() & found.keys()
    )
    for spec_id in rivalled:
        source = held[spec_id]
        if spec_id in shown:
            holder = source.spec_block(spec_id)
            block = standing_block(
                holder, found.get(spec_id), compiled=compiled_blocks.get(spec_id)
            )
        else:
            holder = compiled_blocks[spec_id]
            block = standing_block(holder, found.get(spec_id))
        if block is not holder and block is not None:
            held[spec_id] = source.model_copy(update={"block": dict(block), "earlier_turn": False})
    return held


class AlignedInput(StrictModel):
    """A dataset requirement admission pinned to the compiled pin `spec_id` in place of the pin it states.

    `submission.service._aligned_bases` derives it on every proposal, from
    the requirement as the planner states it and the pins compiled so far,
    as `key` names the compile (`AlignedPin.key`). The recorded plan pins
    `spec_id`. `stated_pin` and the source fields are the requirement's as
    stated, which the pin to `spec_id` cleared (`repinned`), so the
    requirement reads as stated again (`unaligned_requirement`).
    """

    requirement_id: str
    spec_id: SpecId
    origin: str
    option_ids: tuple[str, ...] = ()
    whole_axis: str | None = None
    stated_pin: SpecId | None
    source: str | None = None
    source_ref: str | None = None
    source_exclude: bool = False
    source_code: str | None = None

    @property
    def key(self) -> tuple[str, tuple[str, ...], str | None]:
        """The compile the requirement is pinned to (`AlignedPin.key`)."""
        return self.origin, self.option_ids, self.whole_axis


def aligned_input(requirement: DatasetRequirement, pin: AlignedPin) -> AlignedInput:
    """`requirement`, as stated, pinned to the compiled `pin`."""
    return AlignedInput(
        requirement_id=requirement.id,
        spec_id=pin.spec_id,
        origin=pin.origin,
        option_ids=pin.option_ids,
        whole_axis=pin.whole_axis,
        stated_pin=requirement.source_spec_id,
        source=requirement.source,
        source_ref=requirement.source_ref,
        source_exclude=requirement.source_exclude,
        source_code=requirement.source_code,
    )


def alignments(state: SessionState) -> dict[str, AlignedInput]:
    """The entries `ALIGNMENTS_STATE_KEY` holds, by requirement id; empty when unset.

    An entry stored in a shape `AlignedInput` rejects is left out, and the
    omission is logged. Its requirement then reads as pinned to the compile.
    """
    held: dict[str, AlignedInput] = {}
    errors: list[ValidationError] = []
    for raw in state.get(ALIGNMENTS_STATE_KEY) or []:
        try:
            entry = AlignedInput.model_validate(raw)
        except ValidationError as exc:
            errors.append(exc)
        else:
            held[entry.requirement_id] = entry
    if errors:
        warn_left_out(logger, ALIGNMENTS_STATE_KEY, errors, entries=len(errors))
    return held


def aligned_stated_pins(state: SessionState) -> dict[str, set[str]]:
    """The pins the inputs alignment moved onto each compile state, by the
    compile's spec_id (`alignments`, `AlignedInput.stated_pin`)."""
    stated: dict[str, set[str]] = {}
    for entry in alignments(state).values():
        if entry.stated_pin is not None:
            stated.setdefault(entry.spec_id, set()).add(entry.stated_pin)
    return stated


def save_alignments(state: SessionState, entries: Iterable[AlignedInput]) -> None:
    """Record `entries` as the requirements the recorded plan pins to compiled pins."""
    state[ALIGNMENTS_STATE_KEY] = [entry.model_dump(mode="json") for entry in entries]


def compiled_pin(state: SessionState, entry: AlignedInput) -> AlignedPin | None:
    """The compile `entry` pins its requirement to (`AlignedInput.key`), `None` when none is held."""
    return next((pin for pin in aligned_pins(state) if pin.key == entry.key), None)


def aligned_entry(
    requirement: EvidenceRequirement, held: Mapping[str, AlignedInput]
) -> AlignedInput | None:
    """The record of `held` pinning `requirement` to a compiled pin, when the
    requirement pins that compile. `None` where its pin is the planner's own,
    as for a declared whole restated on its compile without `whole_of`, which
    is a plain requirement the planner pins to that compile directly."""
    entry = held.get(requirement.id)
    if (
        entry is None
        or not isinstance(requirement, DatasetRequirement)
        or requirement.source_spec_id != entry.spec_id
        or (entry.whole_axis is not None and requirement.whole_of is None)
    ):
        return None
    return entry


def unaligned_requirement(
    requirement: EvidenceRequirement, held: Mapping[str, AlignedInput]
) -> EvidenceRequirement:
    """`requirement` as the planner states it: one `held` pins to a compiled pin
    (`aligned_entry`) reads its stated pin and source fields again; any other
    pin is the planner's own."""
    entry = aligned_entry(requirement, held)
    if entry is None:
        return requirement
    return requirement.model_copy(
        update={
            "source_spec_id": entry.stated_pin,
            "source": entry.source,
            "source_ref": entry.source_ref,
            "source_exclude": entry.source_exclude,
            "source_code": entry.source_code,
        }
    )


def dataset_of(identity: Mapping[str, Any]) -> dict[str, Any]:
    """`identity` without its years: what a dataset and every copy of it over another window share."""
    return {key: value for key, value in identity.items() if key != "requested_window"}


def load_asks(state: SessionState) -> tuple[str, ...]:
    """Return the asks session `state` holds (`ASKS_STATE_KEY`); empty when none are."""
    return tuple(state.get(ASKS_STATE_KEY) or ())


def load_ask_breakdowns(state: SessionState) -> tuple[AskBreakdown, ...]:
    """Return the ask breakdowns session `state` holds (`ASK_BREAKDOWNS_STATE_KEY`); empty when none are."""
    return tuple(
        AskBreakdown.model_validate(raw) for raw in state.get(ASK_BREAKDOWNS_STATE_KEY) or ()
    )


def load_asks_across_years(state: SessionState) -> tuple[int, ...]:
    """Return the ask numbers session `state` holds across years (`ASKS_ACROSS_YEARS_STATE_KEY`); empty when none are."""
    return tuple(state.get(ASKS_ACROSS_YEARS_STATE_KEY) or ())


def stored_plan(raw: str | None, *, state_key: str) -> Plan | None:
    """The plan `raw` holds, the text stored under `state_key`; `None` when it holds none.

    A plan stored in a shape `Plan` rejects, one a release with other fields
    wrote, is no plan, and the omission is logged. Its revision cannot be
    computed, so the answer to its approval card names nothing, and its
    workflow cannot run: the question is planned again. A caller that owns
    the slot tells the two `None`s apart by `raw` and clears it.
    """
    if not raw:
        return None
    try:
        return Plan.model_validate_json(raw)
    except ValidationError as exc:
        warn_left_out(logger, state_key, [exc])
        return None


def load_plan(state: SessionState) -> Plan | None:
    """Return the plan held in session `state`, or `None` when none is (`stored_plan`)."""
    return stored_plan(state.get(PLAN_STATE_KEY), state_key=PLAN_STATE_KEY)


def save_plan(state: SessionState, plan: Plan) -> None:
    """Record `plan` as the one session `state` holds."""
    state[PLAN_STATE_KEY] = plan.model_dump_json()


def clear_plan(state: MutableMapping[str, Any]) -> None:
    """Clear the plan `state` holds and remove the alignments that belong to it
    (`ALIGNMENTS_STATE_KEY`), so the next plan reads none of them. A state with
    no alignments holds no such key."""
    state[PLAN_STATE_KEY] = None
    state.pop(ALIGNMENTS_STATE_KEY, None)


def load_plan_rounds(state: SessionState) -> int:
    """Return how many plans the planner has proposed in its current entry; 0 when none."""
    raw = state.get(PLAN_ROUNDS_STATE_KEY)
    return int(raw) if raw else 0


def save_plan_rounds(state: SessionState, rounds: int) -> None:
    """Record `rounds` as the number of plans the planner has proposed in its current entry."""
    state[PLAN_ROUNDS_STATE_KEY] = rounds


def amendment_entry(state: SessionState) -> bool:
    """Whether the planner's current entry opened with the user's amendment (`AMENDMENT_ENTRY_STATE_KEY`)."""
    return bool(state.get(AMENDMENT_ENTRY_STATE_KEY))


def save_amendment_entry(state: SessionState, amended: bool) -> None:
    """Record whether the planner's current entry opened with the user's amendment of the plan."""
    state[AMENDMENT_ENTRY_STATE_KEY] = amended


def answered_in_words(state: SessionState) -> bool:
    """Whether the planner's current run reads the user's own-words answer to its question (`ANSWERED_IN_WORDS_STATE_KEY`)."""
    return bool(state.get(ANSWERED_IN_WORDS_STATE_KEY))


def save_answered_in_words(state: SessionState, answered: bool) -> None:
    """Record whether the planner's current run reads the user's own-words answer to its question."""
    state[ANSWERED_IN_WORDS_STATE_KEY] = answered


class NewQuestionSource(TitlelessEnum):
    """Which of the user's messages a `starts_new_plan` call on the user's
    amendment says asks the new question: `amendment`, the change they
    asked for on the plan card, or `answer`, their own-words answer to the
    question the planner asked about it, which the harness hands on, as
    stored, as the next turn; or `none`, which ends the turn asking the user
    to send their question (`harness.graph.planning`)."""

    AMENDMENT = "amendment"
    ANSWER = "answer"
    NONE = "none"


class DecisionPick(StrictModel):
    """The option `chosen` the user picked on the plan card for the planner
    decision under `slot`, exactly as the decision's `options` states it,
    with the scope the replan for it may change.

    `origin_fixes` is what that decision fixed on the card, which the picked
    option must change. Call C the card's requirements citing `slot`. The
    replan replaces them: `replaced_readings` holds what each root of C
    read (`requirement_roots`, `requirement_readings`), `replaced_kinds`
    the kinds of those roots, which tell a change of shape apart,
    `cited_by_every`
    the decisions every replacing requirement cites, `slot` and each
    decision of the user's every member of C cited, and `cited_by_any` each
    other decision of the user's some member of C cited, which some
    replacing requirement cites. Decisions code writes (`is_code_written`)
    are left out of both, `slot` too when code writes it, as it writes the
    user's prices: admission derives their citations. Everything
    else on the card stands as the planner wrote it: `kept_requirements`
    holds each other requirement's `requirement_digest` by id, and
    `kept_decisions` the `content_digest` of each decision but `slot` and
    those code writes that the user made or a kept requirement cites, by
    slot. Every proposal of the replan is held against them
    (`submission.service._outside_pick`, `_picked_decision`). Built by
    `on_card`.
    """

    slot: str
    chosen: str
    origin_fixes: DecisionFixes
    replaced_readings: tuple[str, ...]
    replaced_kinds: tuple[str, ...]
    cited_by_every: tuple[str, ...]
    cited_by_any: tuple[str, ...]
    kept_requirements: dict[str, str]
    kept_decisions: dict[str, str]

    @classmethod
    def on_card(cls, card: Plan, *, slot: str, chosen: str, sited: bool = False) -> DecisionPick:
        """The pick of `chosen` for the decision under `slot` on `card`, which fixes
        something, or which the program `card` was lowered from holds a site for
        (`sited`, `planner.draft.Site`), whose switch the server applies as an edit
        of that program: its `origin_fixes` are then empty.

        `card` is the plan as the model wrote it (`authored`), with every
        windowed copy's pin moved back to the pin it copies, as admission
        reads the plan a proposal amends.
        """
        requirements = card.evidence_requirements
        replaced = [r for r in requirements if slot in r.decision_ids]
        kept = [r for r in requirements if slot not in r.decision_ids]
        readings = requirement_readings(requirements)
        code_written = {d.slot for d in card.decisions if is_code_written(d)}
        users = {
            d.slot
            for d in card.decisions
            if d.resolved_by is ResolvedBy.USER and d.slot not in code_written
        }
        cited_by_kept = {cited for requirement in kept for cited in requirement.decision_ids}
        every = users.intersection(*(r.decision_ids for r in replaced))
        some = {cited for requirement in replaced for cited in requirement.decision_ids}
        origin = next(d for d in card.decisions if d.slot == slot)
        if origin.fixes is None and not sited:
            raise ValueError(f"decision {slot!r} fixes nothing, so no option of it can be picked")
        return cls(
            slot=slot,
            chosen=chosen,
            origin_fixes=origin.fixes if origin.fixes is not None else DecisionFixes(),
            replaced_readings=tuple(sorted({readings[r.id] for r in requirement_roots(replaced)})),
            replaced_kinds=tuple(sorted({r.kind for r in requirement_roots(replaced)})),
            cited_by_every=tuple(sorted(({slot} - code_written) | every)),
            cited_by_any=tuple(sorted((users & some) - every)),
            kept_requirements={
                r.id: requirement_digest(r, code_written=code_written) for r in kept
            },
            kept_decisions={
                d.slot: content_digest(d)
                for d in card.decisions
                if d.slot != slot
                and d.slot not in code_written
                and (d.slot in users or d.slot in cited_by_kept)
            },
        )


def requirement_roots(requirements: Sequence[EvidenceRequirement]) -> list[EvidenceRequirement]:
    """Each of `requirements` that no other of them reads (`inputs_of`): the figures they end in."""
    read = {input_id for requirement in requirements for input_id in inputs_of(requirement)}
    return [requirement for requirement in requirements if requirement.id not in read]


def is_code_written(decision: Decision) -> bool:
    """Whether `propose_plan` wrote `decision` itself: a search pin's measure
    (`is_search_pin`), a scope choice (`Decision.scope`), a caveat
    (`Decision.caveat`), or the prices the user chose for a part, the one
    decision fixing `DecisionFixes.prices` (`submission.prices_choice`).
    Admission rewrites these on every proposal."""
    return (
        decision.scope is not None
        or decision.caveat is not None
        or is_search_pin(decision)
        or (decision.fixes is not None and decision.fixes.prices is not None)
    )


def content_digest(item: StrictModel) -> str:
    """The digest of `item`'s whole content. Canonical JSON (RFC 8785) under SHA-256."""
    return _digest(item.model_dump(mode="json"))


def requirement_digest(requirement: EvidenceRequirement, *, code_written: Collection[str]) -> str:
    """The `content_digest` of `requirement` less its citations of the decisions
    under `code_written`, which admission derives itself."""
    content = requirement.model_dump(mode="json")
    content["decision_ids"] = [
        slot for slot in requirement.decision_ids if slot not in code_written
    ]
    return _digest(content)


def requirement_readings(requirements: Sequence[EvidenceRequirement]) -> dict[str, str]:
    """The digest of what each of `requirements` reads, by id.

    Each requirement enters as its content less `id` and `decision_ids`,
    with every input it reads (`inputs_of`) standing for that input's own
    reading. So a digest moves only when the requirement, or one under it,
    reads something else: renaming one or citing other decisions from it
    leaves it as it was. `requirements` must not read one another in a
    cycle. Canonical JSON (RFC 8785) under SHA-256, as `plan_revision`.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    digests: dict[str, str] = {}

    def digest(requirement: EvidenceRequirement) -> str:
        if requirement.id not in digests:
            read = _reading(
                requirement,
                {
                    input_id: digest(by_id[input_id])
                    for input_id in inputs_of(requirement)
                    if input_id in by_id
                },
            )
            digests[requirement.id] = _digest(
                read.model_dump(mode="json", exclude={"id", "decision_ids"})
            )
        return digests[requirement.id]

    return {requirement.id: digest(requirement) for requirement in requirements}


def _digest(content: dict[str, Any] | list[str]) -> str:
    return hashlib.sha256(rfc8785.dumps(content)).hexdigest()


class UnreadablePickError(ValueError):
    """A pick stored in a shape this release does not read, such as one an
    earlier release wrote mid-entry. Read as no pick, it would let the
    replan change the plan unchecked, so every reader refuses it."""


def decision_pick(state: SessionState) -> DecisionPick | None:
    """The pick on the plan card that the planner's current entry holds
    (`DECISION_PICK_STATE_KEY`), or `None`.

    Raises:
        UnreadablePickError: If the slot holds a pick this release cannot read.
    """
    return pick_of(state.get(DECISION_PICK_STATE_KEY))


def pick_of(raw: object) -> DecisionPick | None:
    """The `DecisionPick` a pick stored as its JSON dump states, or `None` when none is stored.

    Raises:
        UnreadablePickError: If `raw` is something other than `None` or a
            dump of a `DecisionPick` this release reads.
    """
    if raw is None:
        return None
    try:
        return DecisionPick.model_validate(raw)
    except ValidationError as exc:
        raise UnreadablePickError("the pick on the plan card cannot be read") from exc


def save_decision_pick(state: SessionState, pick: DecisionPick | None) -> None:
    """Record the pick the planner's current entry holds, or clear it with `None`."""
    state[DECISION_PICK_STATE_KEY] = None if pick is None else pick.model_dump(mode="json")


def load_unsupported(state: SessionState) -> frozenset[UnsupportedOperation]:
    """Return every `unsupported` answer's operation in the planner's current entry."""
    return frozenset(UnsupportedOperation(code) for code in state.get(UNSUPPORTED_STATE_KEY) or ())


def record_unsupported(state: SessionState, operation: UnsupportedOperation) -> None:
    """Add `operation` to the `unsupported` answers of the planner's current entry."""
    recorded = load_unsupported(state) | {operation}
    state[UNSUPPORTED_STATE_KEY] = sorted(code.value for code in recorded)


def load_optional_declines(state: SessionState) -> frozenset[UnsupportedOperation]:
    """Return every decline the planner's current entry earned without requiring it."""
    return frozenset(
        UnsupportedOperation(code) for code in state.get(OPTIONAL_DECLINES_STATE_KEY) or ()
    )


def load_terminal_declines(state: SessionState) -> frozenset[UnsupportedOperation]:
    """Return the optional declines that may close this planner entry on their own."""
    return frozenset(
        UnsupportedOperation(code) for code in state.get(TERMINAL_DECLINES_STATE_KEY) or ()
    )


def record_optional_decline(
    state: SessionState, operation: UnsupportedOperation, *, terminal: bool = False
) -> None:
    """Permit `operation` optionally, and with `terminal` allow it to close the entry alone."""
    recorded = load_optional_declines(state) | {operation}
    state[OPTIONAL_DECLINES_STATE_KEY] = sorted(code.value for code in recorded)
    if terminal:
        state[TERMINAL_DECLINES_STATE_KEY] = sorted(
            code.value for code in load_terminal_declines(state) | {operation}
        )


def load_reduction_refused_asks(state: SessionState) -> frozenset[int]:
    """Return every ask a `period_reduction_unstated` refusal named in the planner's current entry."""
    return frozenset(state.get(REDUCTION_REFUSED_ASKS_STATE_KEY) or ())


def record_reduction_refused_asks(state: SessionState, asks: Iterable[int]) -> None:
    """Add `asks` to those a `period_reduction_unstated` refusal named in the planner's current entry."""
    state[REDUCTION_REFUSED_ASKS_STATE_KEY] = sorted(load_reduction_refused_asks(state) | set(asks))


class RefusedSpec(StrictModel):
    """A spec_id the executor refused, with the refusal's `code` and the time the planner entry answering it began.

    `code` and `refused_at` are `None` for a spec_id `REFUSAL_DETAILS_STATE_KEY`
    holds nothing for, which `harness.turn_records.refusals_in_force` holds in
    force for good.
    """

    spec_id: str
    code: str | None = None
    refused_at: datetime | None = None


def load_refused_specs(state: SessionState) -> tuple[RefusedSpec, ...]:
    """Return every spec_id the executor refused since the session's last first-draft entry, with its code and time where held."""
    details = state.get(REFUSAL_DETAILS_STATE_KEY) or {}
    return tuple(
        RefusedSpec.model_validate(details[spec_id])
        if spec_id in details
        else RefusedSpec(spec_id=spec_id)
        for spec_id in state.get(REFUSED_SPECS_STATE_KEY) or ()
    )


def save_refused_specs(state: SessionState, refused: Iterable[RefusedSpec]) -> None:
    """Hold `refused` as every spec_id the executor refused since the session's last first-draft entry.

    The ids go under `REFUSED_SPECS_STATE_KEY` and each one's code and time
    under `REFUSAL_DETAILS_STATE_KEY`.
    """
    ordered = sorted(refused, key=lambda spec: spec.spec_id)
    state[REFUSED_SPECS_STATE_KEY] = [spec.spec_id for spec in ordered]
    state[REFUSAL_DETAILS_STATE_KEY] = {
        spec.spec_id: spec.model_dump(mode="json")
        for spec in ordered
        if spec.code is not None or spec.refused_at is not None
    }


def spec_searched_at(state: SessionState) -> dict[str, datetime]:
    """When a Search call made last settled on each spec_id (`SPEC_SEARCHED_STATE_KEY`)."""
    return {
        spec_id: datetime.fromisoformat(at)
        for spec_id, at in (state.get(SPEC_SEARCHED_STATE_KEY) or {}).items()
    }


def record_spec_searched(state: SessionState, spec_id: str, at: datetime | None) -> None:
    """Hold that a Search call made at `at` settled on `spec_id`, unless a later one is held; `None` holds nothing."""
    if at is None:
        return
    held = spec_searched_at(state)
    if spec_id in held and held[spec_id] >= at:
        return
    state[SPEC_SEARCHED_STATE_KEY] = {
        **(state.get(SPEC_SEARCHED_STATE_KEY) or {}),
        spec_id: at.isoformat(),
    }


def clear_unsupported(state: SessionState) -> None:
    """Forget the `unsupported` answers, optional declines and refused asks, as a new planner entry starts."""
    state[UNSUPPORTED_STATE_KEY] = []
    state[OPTIONAL_DECLINES_STATE_KEY] = []
    state[TERMINAL_DECLINES_STATE_KEY] = []
    state[REDUCTION_REFUSED_ASKS_STATE_KEY] = []
