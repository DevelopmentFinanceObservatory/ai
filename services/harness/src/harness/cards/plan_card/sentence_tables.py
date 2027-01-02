"""The stop, refusal, compile, referral and failure sentence tables and the codes they are keyed by."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from common.mcp.allowance import ALLOWANCE_EXHAUSTED, ALLOWANCE_SPENT
from common.mcp.search_gap import Gap, gap_clause

from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.execution.classify import ExecutorCode
from harness.pipeline.results import ProblemCode
from harness.pipeline.translation.referral import ReferralKind
from harness.pipeline.window_copy import INVALID_ROLE_REF
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.search.scope_choices import option_axis
from harness.plan.state.plan_slots import (
    MAX_PLAN_ROUNDS,
    NO_SHARED_UNIT_REASON,
    ONE_SECTOR_REASON,
    UNIT_REFUSED_REASON,
    UNITS_APART_REASON,
    UNSPLIT_SECTOR_REASON,
    UNSTATED_REASON,
    YEARS_APART_REASON,
)


class StopCode(StrEnum):
    """Why `harness.agents.host.adapter` ended an entry into the planner without a plan,
    or `harness.turn.budget` ended a request before it finished."""

    # The request spent its model-time budget (`harness.turn.budget.TurnBudget`).
    TURN_MODEL_TIME_SPENT = "turn_model_time_spent"
    # The request made as many model calls as its cap allows.
    TURN_MODEL_CALLS_SPENT = "turn_model_calls_spent"
    # The request reached its wall-clock bound, tool time included.
    TURN_WALL_TIME_SPENT = "turn_wall_time_spent"
    # A translation answered with an `internal_failure` referral.
    TRANSLATION_INTERNAL_FAILURE = "translation_internal_failure"
    # A translation failed the way it failed before, on an unchanged plan.
    TRANSLATION_REPEATED = "translation_repeated"
    # A search spent the discovery budget and timed out, or the entry had no
    # discovery time left after a transient referral.
    DISCOVERY_UNAVAILABLE = "discovery_unavailable"
    # One of the planner's own tools raised.
    PLANNER_TOOL_FAILED = "planner_tool_failed"
    # The planner stopped, or repeated a referral with nothing new, before the
    # plan compiled.
    PLAN_NOT_READY = "plan_not_ready"


# Clauses more than one vocabulary gives.
_CANNOT_ANSWER = "the data found cannot answer this as asked"
_NO_BREAKDOWN = "the data found does not break this down by the party asked"
_NO_CALCULATION = "the system has no calculation that does this"
# Why an ask by sector has no answer where its data holds one sector, and the code system has
# none below it (`ONE_SECTOR_REASON`).
ONE_SECTOR = "the source's sector list has no smaller sectors below that one"
# Why it has none where the sector has smaller ones and its data states one code for every
# amount (`UNSPLIT_SECTOR_REASON`).
UNSPLIT_SECTOR = "that sector has smaller sectors, but this data does not tell them apart"
# Why an ask has no answer where its figures cannot be had in one unit (`UNITS_APART_REASON`).
UNITS_APART = (
    "the figures it needs are not all in the same prices, and you can ask for current prices"
)
# Why, where current prices do not serve them either (`NO_SHARED_UNIT_REASON`).
NO_SHARED_UNIT = "the figures it needs cannot be had in the same prices, current prices included"
# Why a share or ratio has no answer where its amounts cover different years
# (`YEARS_APART_REASON`).
YEARS_APART = "both amounts of a share or ratio must cover the same years"
# A draft that calculates over a comparison or a join. Another draft can calculate from the
# figures behind either, so this states what the plan lacks and no limit of the system.
_OVER_COMBINED = "the plan drafted for this has no step that works it out"
_NOT_COVERED = (
    "the data found does not cover what was asked, such as the period or the places named"
)
# Why a switch on the plan card did not apply where the compiled plan could not read the
# option's dataset. The option is one Search offers for the same data, so the plan's own
# reading of it failed, which says nothing of what the data covers.
_NOT_SWITCHED = "the plan could not be changed to that option, so it stays as it was"
_SOURCE_MISMATCH = "the source named holds none of this data, but other sources do"
_PLAN_FAULT = "the drafted plan was malformed, a fault in the system rather than in the request"
_ROLLING_FAULT = (
    "the system could not work out the period that follows the newest data, a fault in the "
    "system rather than in the request"
)
_TOOLS_FAULT = (
    "the calculation tools did not match what the system expects, a fault in the system "
    "rather than in the request"
)

_ASKED = "what was asked"

REFERRAL_REASONS: Mapping[ReferralKind, str] = {
    ReferralKind.SOURCE_AMBIGUOUS: "more than one dataset fits, and which one to use is not settled",
    ReferralKind.SOURCE_NAME_AMBIGUOUS: (
        "the source named could be more than one publisher or table"
    ),
    ReferralKind.ENTITY_NAME_AMBIGUOUS: "a place or party named could be more than one in the data",
    # A referral that states why reads `_no_series_reason`.
    ReferralKind.NO_DATA: gap_clause(Gap.UNKNOWN, _ASKED),
    ReferralKind.UNSUPPORTED_ASK: _CANNOT_ANSWER,
    ReferralKind.REQUIREMENT_UNMEETABLE: _NOT_COVERED,
    ReferralKind.NO_OPERATION_COVERS: _NO_CALCULATION,
    ReferralKind.DISCOVERY_BUDGET_EXHAUSTED: (
        "the request asks for more data at once than one plan can look up"
    ),
    ReferralKind.PINNED_SOURCE_NOT_FOUND: "the dataset the plan named could not be found again",
    ReferralKind.ASK_NOT_UNDERSTOOD: "part of the request could not be matched to data",
    ReferralKind.DISCOVERY_UNAVAILABLE: "the data service did not answer in time",
    ReferralKind.SEARCH_REFUSED: "the data service could not carry out the search",
    ReferralKind.REQUIREMENT_NEEDS_REPAIR: (
        "the plan asked for its data in a form the calculation cannot use"
    ),
    ReferralKind.SURFACE_UNAVAILABLE: "a service the plan needs could not be reached",
    ReferralKind.INTERNAL_FAILURE: "a fault inside the system stopped the plan",
}

# What the compiler's check and dfo-apis' (`share_part_outside`) both tell the user.
PART_OUTSIDE_WHOLE = "a share divides by a total that does not include the part it is a share of"

COMPILE_REASONS: Mapping[CompileIssueCode, str] = {
    CompileIssueCode.DUPLICATE_ID: _PLAN_FAULT,
    CompileIssueCode.REQUIREMENT_UNKNOWN: _PLAN_FAULT,
    CompileIssueCode.REQUIREMENT_UNSATISFIED: "part of the plan has no calculation that carries it out",
    CompileIssueCode.DUPLICATE_SATISFACTION: _PLAN_FAULT,
    CompileIssueCode.KIND_MISMATCH: _PLAN_FAULT,
    CompileIssueCode.OPERATION_MISMATCH: _PLAN_FAULT,
    CompileIssueCode.DANGLING_INPUT: _PLAN_FAULT,
    CompileIssueCode.INPUT_IS_TERMINAL: _OVER_COMBINED,
    CompileIssueCode.INPUT_SHAPE_UNSUPPORTED: (
        "a calculation was asked of data in a shape it cannot read"
    ),
    CompileIssueCode.RANK_AXIS_REQUIRED: "a ranking needs to know what it ranks",
    CompileIssueCode.RANK_REDUCTION_REQUIRED: (
        "a ranking needs each entry's figures combined into one before it can order them"
    ),
    CompileIssueCode.SHARE_AXIS_REQUIRED: "a share needs to know what it is a share of",
    CompileIssueCode.SHARE_KEY_UNKNOWN: "a share names a part the data does not hold",
    CompileIssueCode.QUOTIENT_AXIS_REQUIRED: "a division needs to know which values to pair",
    CompileIssueCode.QUOTIENT_KEY_UNKNOWN: "a division names a value the data does not hold",
    CompileIssueCode.KEYS_DISJOINT: "the two sides being paired share no place or party",
    CompileIssueCode.CYCLE: _PLAN_FAULT,
    CompileIssueCode.UNKNOWN_TERMINAL: _PLAN_FAULT,
    CompileIssueCode.OPERATION_UNREACHABLE: _PLAN_FAULT,
    CompileIssueCode.SOURCE_UNSELECTED: "no dataset was chosen for one part of the plan",
    CompileIssueCode.SOURCE_NOT_DISCOVERED_FOR_REQUIREMENT: (
        "the plan used a dataset the search did not find for that part of it"
    ),
    CompileIssueCode.SOURCE_PIN_VIOLATED: "the plan used a different dataset from the one it named",
    CompileIssueCode.SOURCE_UNUSABLE: "the dataset found cannot serve that part of the request",
    CompileIssueCode.MEMBERS_NOT_READ: (
        "the dataset found holds the group as one figure and none of its members"
    ),
    CompileIssueCode.SECTOR_UNDIVIDED: ONE_SECTOR,
    CompileIssueCode.SECTOR_UNSPLIT: UNSPLIT_SECTOR,
    CompileIssueCode.COUNTRY_NOT_LISTED: (
        "the dataset found does not list the countries the question asks for"
    ),
    CompileIssueCode.SOURCE_WIDER_THAN_REQUIREMENT: (
        "the dataset found covers more than was asked, and the plan did not narrow it"
    ),
    CompileIssueCode.WINDOW_OUTSIDE_PERIOD: (
        "the years asked for fall outside the period the plan covers"
    ),
    CompileIssueCode.ROLLING_NEEDS_OPEN_PERIOD: (
        "a rolling window needs a period that runs to the newest data"
    ),
    CompileIssueCode.ROLLING_POPULATION_UNUSABLE: (
        "the period that follows the newest data cannot be worked out for these series"
    ),
    CompileIssueCode.ROLLING_ANCHOR_BEHIND: (
        "the latest year most of these series report leaves the period asked for no years"
    ),
    CompileIssueCode.ENTITY_REQUIRED: (
        "a calculation needs one country or entity on each side, and the plan named several"
    ),
    CompileIssueCode.UNKNOWN_ENTITY: "the plan names a country or entity the data does not hold",
    CompileIssueCode.MEMBER_UNKNOWN: "the plan names a country or entity the data does not hold",
    CompileIssueCode.ENTITY_AMBIGUOUS: (
        "a country or entity named could be more than one in the data"
    ),
    CompileIssueCode.ENTITY_UNRESOLVED: "a country or entity named could not be matched in the data",
    CompileIssueCode.ENTITY_NOT_ON_FRAME: (
        "a country or entity named is not broken out in the data the calculation reads"
    ),
    CompileIssueCode.DEGENERATE_SIDES: "a step set one series against itself",
    CompileIssueCode.SUM_SIDES_OVERLAP: (
        "the parts of a sum overlap, so adding them would count some values twice"
    ),
    CompileIssueCode.FAMILY_UNSUMMABLE: (
        "these figures are different measures that cannot be added into one total"
    ),
    CompileIssueCode.SUM_UNITS_DIFFER: "the parts of a sum are in different units",
    CompileIssueCode.SHARE_UNITS_DIFFER: "a share sets figures in different units against each other",
    CompileIssueCode.SHARE_PART_OUTSIDE_WHOLE: PART_OUTSIDE_WHOLE,
    CompileIssueCode.WHOLE_SUM_UNMATCHED: (
        "a total was planned for another dataset than the one it is read from"
    ),
    CompileIssueCode.FRAME_UNITS_DIFFER: "the figures being combined are in different units",
    CompileIssueCode.FRAME_UNIT_UNBOUND: "one of the figures being combined states no unit",
    CompileIssueCode.FRAME_PRICE_BASES_DIFFER: (
        "the figures being combined are in prices of different base years"
    ),
    CompileIssueCode.FRAME_UNITS_IRRECONCILABLE: (
        "the figures being combined are in units that cannot be converted to one another"
    ),
    CompileIssueCode.PERIODS_DISJOINT: "the figures being compared share no year",
    CompileIssueCode.NO_CAPABILITY: "the calculation service has no tool for one of the steps",
    CompileIssueCode.AMBIGUOUS_CAPABILITY: _TOOLS_FAULT,
    CompileIssueCode.UNKNOWN_TOOL: _TOOLS_FAULT,
    CompileIssueCode.BAD_TOOL_SCHEMA: _TOOLS_FAULT,
    CompileIssueCode.CAPABILITY_SCHEMA_DRIFT: _TOOLS_FAULT,
    CompileIssueCode.CAPABILITY_UNPINNED: _TOOLS_FAULT,
    CompileIssueCode.ARTIFACT_MISMATCH: _PLAN_FAULT,
    CompileIssueCode.ROLLING_STEPS_REFUSED: _ROLLING_FAULT,
    CompileIssueCode.BAD_ARGS: _PLAN_FAULT,
}

DECLINE_REASONS: Mapping[UnsupportedOperation, str] = {
    UnsupportedOperation.CALCULATION_OVER_COMBINED: _OVER_COMBINED,
    # The code the planner may decline a first draft's ask by with no answer of the system's
    # behind it (`harness.plan.state.plan_slots.OPTIONAL_DECLINES_SLOT`), so it claims no cause.
    UnsupportedOperation.NO_OPERATION_COVERS: "the planner found no way to answer this",
    UnsupportedOperation.UNSUPPORTED_ASK: _CANNOT_ANSWER,
    UnsupportedOperation.BREAKDOWN_NOT_KEPT: _NO_BREAKDOWN,
}

# Why an ask is declined where no `UnsupportedOperation` says, with no cause claimed.
_UNSTATED = "the system could not calculate this"

# Why an ask is declined, by why Search gave no series for a read it rests on. Each is a
# whole clause that reads after "because", with "it" the ask.
GAP_REASONS: Mapping[Gap, str] = {
    Gap.NO_DATA: "there is no data for a series it needs",
    Gap.OTHER_MEASURE: "a series it needs has data only for a different measure",
    Gap.MISSING_FIGURES: "some of the figures it needs are missing",
    Gap.TERM_NOT_APPLIED: "part of the request for a series it needs could not be applied",
    Gap.MEASURE_NOT_FOUND: "no measure matched a series it needs",
    Gap.PLACE_NOT_FOUND: "a place or organisation it names was not recognised",
    Gap.PLACE_AMBIGUOUS: "a place or organisation it names could be read as more than one",
    Gap.SOURCE_NOT_FOUND: "the source it names was not recognised",
    Gap.SOURCE_AMBIGUOUS: "the source it names could be read as more than one",
    Gap.UNIT_NOT_AVAILABLE: "a series it needs is not available in the unit asked for",
    Gap.TOO_BROAD: "the request for a series it needs is too broad for one search",
    Gap.TIMED_OUT: ("the search for a series it needs ran out of time, and asking again may work"),
    Gap.UNREAD: "a source for a series it needs could not be read",
    Gap.WITHHELD: "the figures for a series it needs are withheld",
    Gap.NOT_SUPPORTED: "no supported dataset covers a series it needs",
    Gap.NEEDS_ANALYSIS: "a series it needs must itself be calculated",
    Gap.ABOUT_CATALOGUE: "part of it is a question about the sources",
    Gap.UNKNOWN: "the search could not answer for a series it needs",
}


# The clause for each reason of `harness.plan.state.plan_slots` that words nothing itself.
_WORDED_REASONS: Mapping[str, str] = {
    ONE_SECTOR_REASON: ONE_SECTOR,
    UNSPLIT_SECTOR_REASON: UNSPLIT_SECTOR,
    UNITS_APART_REASON: UNITS_APART,
    NO_SHARED_UNIT_REASON: NO_SHARED_UNIT,
    YEARS_APART_REASON: YEARS_APART,
}


def _clause(sentence: str) -> str:
    """`sentence`, one dfo-apis words for a reader, as it follows "because": with no closing stop,
    and a lower-case first word where that word opens a sentence only."""
    first, _, rest = sentence.strip().rstrip(".").partition(" ")
    opens = first in {"A", "An", "Constant", "Current", "No", "The", "There", "These", "This"}
    return f"{first.lower() if opens else first} {rest}".strip()


def decline_reason(code: UnsupportedOperation, reason: str | None = None) -> str:
    """Why a plan declines an ask, as a clause: `code`'s, unless `reason`, kept beside
    the plan (`harness.plan.state.plan_slots.DECLINE_REASONS_SLOT`), says it. A reason
    this release does not know claims no cause."""
    if reason is None or code is not UnsupportedOperation.UNSUPPORTED_ASK:
        return DECLINE_REASONS[code]
    if reason in _WORDED_REASONS:
        return _WORDED_REASONS[reason]
    if reason.startswith(UNIT_REFUSED_REASON):
        return _clause(reason.removeprefix(UNIT_REFUSED_REASON))
    if reason != UNSTATED_REASON:
        with suppress(ValueError):
            return GAP_REASONS[Gap(reason)]
    return _UNSTATED


# The reason the plan card gives for an ask the user's amendment removed
# (`harness.plan.model.plan.Plan.dropped_asks`), in `DECLINE_REASONS`' form.
DROPPED_REASON = "you removed it from the plan"

# A problem the planner's model repairs within its entry, which ends a
# revision in code (`harness.agents.host.adapter.PlannerAdapter.revise`), where no model
# is there to repair it.
_NOT_DRAFTED = (
    "The plan could not be drafted{at}, a fault in the system rather than in the request, "
    "so nothing was recorded."
)
_NOT_DRAFTED_CODES = frozenset(
    {
        ProblemCode.PLAN_MISSING,
        ProblemCode.PLAN_NOT_DRAFT,
        ProblemCode.WORKFLOW_MISSING,
        ProblemCode.REFERRAL_PENDING,
        ProblemCode.TRANSITION_REFUSED,
        ProblemCode.INVALID_REFERRAL,
        ProblemCode.PLAN_WRITE_REPEATED,
        ProblemCode.NO_CANDIDATES_RECORDED,
        ProblemCode.SCOPE_UNREAD,
        ProblemCode.WINDOW_UNMINTED,
    }
)
# A refusal of what a draft says, which judges the draft and not the question.
_DRAFT_REFUSED = "the plan drafted{at} did not pass the checks made before a calculation"
_DRAFT_REFUSED_CODES = frozenset(
    {
        ProblemCode.REQUIREMENT_UNKNOWN,
        ProblemCode.REQUIREMENT_NOT_A_DATASET,
        ProblemCode.DECISION_UNKNOWN,
        ProblemCode.INVALID_PLAN,
        ProblemCode.INVALID_ARGUMENTS,
        ProblemCode.COMPILE_FAILED,
        ProblemCode.SOURCE_NOT_OFFERED,
        ProblemCode.SOURCE_REFUSED,
        ProblemCode.COMBINATION_UNASKED,
        ProblemCode.DECLINE_MISSING,
        ProblemCode.DECLINE_UNEARNED,
        ProblemCode.ASKS_UNACCOUNTED,
        ProblemCode.ASK_ROLE_DROPPED,
        ProblemCode.SHARE_WHOLE_UNSTATED,
        ProblemCode.RESULT_SCOPE_UNSTATED,
        ProblemCode.PERIOD_REDUCTION_UNSTATED,
        ProblemCode.BASIS_UNKNOWN,
        ProblemCode.MEASURE_FIXED_BY_PIN,
    }
)
_DECISION_KEPT = (
    "The plan would have changed a choice already made{at}, so nothing was recorded. Make "
    "that choice again on the plan to change it."
)

# Filled by `refusal_sentence` for the planner and the orchestrator, which
# repair a plan by its requirement ids: `about` names the requirement a refusal
# is about by its id ("the plan" when it names none), `at` is " for <about>"
# or nothing,
# `why` the reason clause of the referral it ended on, `asks` the declined asks,
# `unsupported` why a calculation cannot be made, `reading` the series a
# requirement pins, by its spec_id, `chosen` the prices the user chose, and `rounds`,
# `tool` and `reference` come straight from the refusal's detail.
STOP_SENTENCES: Mapping[StopCode | ProblemCode, str] = {
    StopCode.TURN_MODEL_TIME_SPENT: (
        "This request used all the time it allows the model to work before it finished, so "
        "it stopped here. Your next message starts with a fresh budget."
    ),
    StopCode.TURN_MODEL_CALLS_SPENT: (
        "This request took as many model steps as it allows before it finished, so it "
        "stopped here. Your next message starts with a fresh budget."
    ),
    StopCode.TURN_WALL_TIME_SPENT: (
        "This request ran for as long as one request may before it finished, so it stopped "
        "here. Your next message starts with a fresh budget."
    ),
    StopCode.TRANSLATION_INTERNAL_FAILURE: (
        "Translation failed internally (reference {reference}), so nothing was recorded. The "
        "fault is in the system, not the request, and planning the same request again fails "
        "the same way."
    ),
    StopCode.TRANSLATION_REPEATED: (
        "The plan failed the same way twice{at}: {why}. Nothing was recorded, and "
        "planning the same request again fails the same way; what that part of the request "
        "asks for has to change."
    ),
    StopCode.DISCOVERY_UNAVAILABLE: (
        "The data service did not answer while finding data for {about}, so nothing was "
        "recorded. The service is unavailable; try again shortly."
    ),
    StopCode.PLANNER_TOOL_FAILED: (
        "The planner's {tool} tool failed inside DFO, so no plan was made. The fault is in "
        "the system, not the request."
    ),
    StopCode.PLAN_NOT_READY: "No plan was made{at}: {why}.",
    ProblemCode.QUESTION_FIXED: (
        "The plan already on record answers this turn's question, so this was not recorded "
        "as a change to it. Ask the other question as its own message."
    ),
    ProblemCode.BUDGET_EXHAUSTED: (
        "This request has used its budget of {rounds} plan drafts, so nothing was recorded. "
        "Your next message starts with a fresh budget."
    ),
    ProblemCode.NOTHING_TO_PLAN: "This could not be calculated, so nothing was planned: {asks}.",
    ProblemCode.PRICES_UNSERVED: (
        "The plan reads {reading}, and no series this turn's searches found measures it in "
        "{chosen}, which the user chose, so nothing was recorded. Search once for {reading} in "
        "{chosen}."
    ),
    ProblemCode.STATED_SCOPE_UNREADABLE: (
        "The providers' spending the question asks for could not be read from Search, and "
        "reading it again fails the same way, so nothing was recorded. The fault is in the "
        "system, not the request."
    ),
    ProblemCode.STATED_SCOPE_UNAVAILABLE: (
        "The providers' spending the question asks for could not be read from Search, so "
        "nothing was recorded. The service is unavailable; try again shortly."
    ),
    ProblemCode.STATED_COMPILE_UNREACHABLE: (
        "The data could not be fetched from Search counted the way the question asks, and "
        "fetching it again fails the same way, so nothing was recorded. The fault is in the "
        "system, not the request."
    ),
    ProblemCode.OPERATION_UNSUPPORTED: (
        "This cannot be calculated as planned{at}, because {unsupported}, so nothing was recorded."
    ),
    ProblemCode.BASES_UNALIGNED: (
        "The figures the plan combines{at} could not be put on one measure basis and provider "
        "scope, so nothing was recorded."
    ),
    ProblemCode.WHOLE_IS_ITS_MEMBER: (
        "A share{at} would divide by one of its own parts in place of their total, so nothing "
        "was recorded."
    ),
    ProblemCode.SHARE_WHOLE_UNDERIVABLE: (
        "A share{at} could not be divided by the total Search derives from its part, so "
        "nothing was recorded."
    ),
    ProblemCode.PROVIDERS_UNALIGNED: (
        "The figures the plan combines{at} count different providers' spending, so nothing "
        "was recorded."
    ),
    ProblemCode.SHARE_OF_ITSELF: (
        "A share{at} would divide a figure by itself, so nothing was recorded."
    ),
    ProblemCode.PARTY_TOTALS_KEPT: (
        "A rank, total, share or ratio{at} would count the data's group totals as parties, "
        "so nothing was recorded."
    ),
    ProblemCode.SIDE_NOT_OPENED: (
        "The data the plan reads{at} does not list each member of a side the question "
        "asks about one by one, so nothing was recorded."
    ),
    ProblemCode.STATED_PROVIDER_DROPPED: (
        "The data the plan reads{at} cannot count the providers' spending the question asks "
        "for, so nothing was recorded."
    ),
    ProblemCode.STATED_SCOPE_UNATTRIBUTED: (
        "The plan{at} says whose spending some figures of one calculation count and not "
        "others, so nothing was recorded."
    ),
    ProblemCode.ASK_NOT_UNDERSTOOD: (
        "Part of the request could not be matched to data{at}, so nothing was recorded."
    ),
    ProblemCode.STATED_CHOICE_NOT_APPLIED: (
        "The data found is counted another way than the request states{at}, so nothing "
        "was recorded.{readings}"
    ),
    ProblemCode.SEARCH_REFUSED: "Search refused to look up the data{at}, so nothing was recorded.",
    ProblemCode.SURFACE_UNAVAILABLE: (
        "A service the plan needs could not be reached{at}, so nothing was recorded. Try "
        "again shortly."
    ),
    ProblemCode.RUN_WOULD_STOP: (
        "The newest year the plan counts from could not be read{at}, so nothing was recorded."
    ),
    ProblemCode.PLAN_REJECTED: "The plan was rejected, so nothing was recorded.",
    ProblemCode.APPROVAL_DECLINED: "The plan was not approved, so nothing was run.",
    ProblemCode.USER_DECISION_CONTRADICTED: _DECISION_KEPT,
    ProblemCode.USER_DECISION_DROPPED: _DECISION_KEPT,
    ProblemCode.SHARED_DECISION_CONTRADICTED: _DECISION_KEPT,
    ProblemCode.USER_PICK_NOT_HELD: "The plan {kept}, so nothing was recorded.",
    ProblemCode.PERIOD_PARTIAL_UNNAMED: (
        "The plan reads a year its source has reported only in part, which the user did not "
        "name, so nothing was recorded. End its years at the newest complete year unless the "
        "user names that year."
    ),
    ProblemCode.PERIOD_PROJECTED_UNASKED: (
        "The plan reads projected years the user did not ask about, so nothing was recorded. "
        "End its years at the newest actual year unless the user asks about projections."
    ),
    **dict.fromkeys(_NOT_DRAFTED_CODES, _NOT_DRAFTED),
    **dict.fromkeys(_DRAFT_REFUSED_CODES, f"No plan was made: {_DRAFT_REFUSED}."),
}

# Why a refusal ended a planner entry or a revision in code, as a clause with
# no advice and no account of what was kept, filled as `STOP_SENTENCES` is,
# with `lead` "for <name>, " or nothing and `mixed` why a calculation cannot
# be made. `refusal_reason` makes it a sentence.
STOP_REASONS: Mapping[StopCode | ProblemCode, str] = {
    StopCode.TURN_MODEL_TIME_SPENT: "this request used all the time it allows the model to work",
    StopCode.TURN_MODEL_CALLS_SPENT: "this request took as many model steps as it allows",
    StopCode.TURN_WALL_TIME_SPENT: "this request ran for as long as one request may",
    StopCode.TRANSLATION_INTERNAL_FAILURE: "a fault inside the system stopped the plan",
    StopCode.TRANSLATION_REPEATED: "{lead}{why}, and it failed the same way twice",
    StopCode.DISCOVERY_UNAVAILABLE: "the data service did not answer while finding data for {about}",
    StopCode.PLANNER_TOOL_FAILED: "the planner's {tool} tool failed inside the system",
    StopCode.PLAN_NOT_READY: "{lead}{why}",
    ProblemCode.QUESTION_FIXED: "the plan on record answers another question",
    ProblemCode.BUDGET_EXHAUSTED: "this request has used its budget of {rounds} plan drafts",
    ProblemCode.NOTHING_TO_PLAN: "what was asked could not be calculated{because}",
    ProblemCode.PRICES_UNSERVED: "{lead}no series found is in the prices chosen",
    ProblemCode.STATED_SCOPE_UNREADABLE: (
        "the providers' spending the question asks for could not be read from Search"
    ),
    ProblemCode.STATED_SCOPE_UNAVAILABLE: (
        "the providers' spending the question asks for could not be read from Search just now"
    ),
    ProblemCode.STATED_COMPILE_UNREACHABLE: (
        "the data could not be fetched from Search counted the way the question asks"
    ),
    ProblemCode.OPERATION_UNSUPPORTED: "{mixed}",
    ProblemCode.BASES_UNALIGNED: (
        "{lead}the figures the plan combines could not be put on one measure basis and "
        "provider scope"
    ),
    ProblemCode.WHOLE_IS_ITS_MEMBER: (
        "{lead}a share would divide by one of its own parts in place of their total"
    ),
    ProblemCode.SHARE_WHOLE_UNDERIVABLE: (
        "{lead}a share could not be divided by the total Search derives from its part"
    ),
    ProblemCode.PROVIDERS_UNALIGNED: (
        "{lead}the figures the plan combines count different providers' spending"
    ),
    ProblemCode.SHARE_OF_ITSELF: "{lead}a share would divide a figure by itself",
    ProblemCode.PARTY_TOTALS_KEPT: (
        "{lead}a rank, total, share or ratio would count the data's group totals as parties"
    ),
    ProblemCode.SIDE_NOT_OPENED: (
        "{lead}the data does not list each member of a side the question asks about one by one"
    ),
    ProblemCode.STATED_PROVIDER_DROPPED: (
        "{lead}the data the plan reads cannot count the providers' spending the question asks for"
    ),
    ProblemCode.STATED_SCOPE_UNATTRIBUTED: (
        "{lead}the plan says whose spending some figures of one calculation count and not others"
    ),
    ProblemCode.ASK_NOT_UNDERSTOOD: "{lead}part of the request could not be matched to data",
    ProblemCode.STATED_CHOICE_NOT_APPLIED: (
        "{lead}the data found is counted another way than the request states"
    ),
    ProblemCode.SEARCH_REFUSED: "Search refused to look up the data{at}",
    ProblemCode.SURFACE_UNAVAILABLE: "a service the plan needs could not be reached",
    ProblemCode.RUN_WOULD_STOP: "the newest year the plan counts from could not be read{at}",
    ProblemCode.PLAN_REJECTED: "the plan was rejected",
    ProblemCode.APPROVAL_DECLINED: "the plan was not approved",
    ProblemCode.USER_DECISION_CONTRADICTED: "the plan would have changed a choice already made{at}",
    ProblemCode.USER_DECISION_DROPPED: "the plan would have changed a choice already made{at}",
    ProblemCode.SHARED_DECISION_CONTRADICTED: (
        "the plan would have changed a choice already made{at}"
    ),
    ProblemCode.USER_PICK_NOT_HELD: "the plan {kept}",
    ProblemCode.PERIOD_PARTIAL_UNNAMED: (
        "the plan reads a year its source has reported only in part, which the request does "
        "not name"
    ),
    ProblemCode.PERIOD_PROJECTED_UNASKED: (
        "the plan reads projected years the request does not ask about"
    ),
    **dict.fromkeys(
        _NOT_DRAFTED_CODES,
        "the plan could not be drafted{at}, a fault in the system rather than in the request",
    ),
    **dict.fromkeys(_DRAFT_REFUSED_CODES, _DRAFT_REFUSED),
}

# What an input that cannot be counted on its calculation's options would
# then do beside the calculation's other inputs, by the axis of those options.
_REALIGNED: Mapping[str | None, str] = {
    "measure_basis": "be counted on a different measure basis from",
    "flow_scope": "count different providers' spending from",
    None: "be counted on a different measure basis or provider scope from",
}

# Why a calculation cannot be made, for an `operation_unsupported` refusal
# whose input cannot be counted on its calculation's basis or provider scope
# (`detail.basis`), by the axis of the options it was wanted on.
_UNALIGNED: Mapping[str | None, str] = {
    "measure_basis": "its figures would be counted on different measure bases",
    "flow_scope": "its figures would count different providers' spending",
    None: "its figures would be counted on different measure bases or provider scopes",
}

# The sentence for a code no table names: a refusal built outside this
# module's vocabularies.
_UNKNOWN_REFUSAL = "No plan was made for this request, and nothing was recorded."

# The reason clause for a referral that names no kind any table holds, and for
# an entry that ended with no referral at all.
_STOPPED = "the planner stopped before the plan was ready"


def _no_series_reason(gap: Gap) -> str:
    if gap is Gap.NO_DATA:
        return f"no data was found for {_ASKED}"
    return gap_clause(gap, _ASKED)


def referral_reason(
    kind: object, constraint: object = None, *, source_mismatch: bool = False, gap: object = None
) -> str:
    """The reason clause for a referral of `kind`.

    A `requirement_needs_repair` referral reads the compile issue it names as
    `constraint`, which says more than the kind. A `requirement_unmeetable`
    referral marked `source_mismatch` says the source named holds none of the
    data. A `no_data` referral says why Search gave no series, its `gap`
    (`common.mcp.search_gap.Gap`). A kind or constraint outside the vocabularies gives the plain stop
    clause.
    """
    if source_mismatch and kind == ReferralKind.REQUIREMENT_UNMEETABLE:
        return _SOURCE_MISMATCH
    if kind == ReferralKind.REQUIREMENT_NEEDS_REPAIR and isinstance(constraint, str):
        with suppress(ValueError):
            return COMPILE_REASONS[CompileIssueCode(constraint)]
    if kind == ReferralKind.NO_DATA and isinstance(gap, str):
        with suppress(ValueError):
            return _no_series_reason(Gap(gap))
    if isinstance(kind, str):
        with suppress(ValueError):
            return REFERRAL_REASONS[ReferralKind(kind)]
    return _STOPPED


@dataclass(frozen=True)
class PlanWords:
    """How the requirements of the plan a refusal is about read
    (`harness.cards.plan_card.display.plan_words`): `names`, each one's name on the plan
    card, `inputs`, the ids each one reads, and `options`, the scope axes
    ("flow_scope", "measure_basis") whose option a retrieval's name states, by
    requirement id. A requirement with no name is left unnamed, and its id
    reaches no reader."""

    names: Mapping[str, str] = field(default_factory=dict)
    inputs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    options: Mapping[str, frozenset[str]] = field(default_factory=dict)


_NO_WORDS = PlanWords()


def refusal_sentence(refused: Mapping[str, object]) -> str:
    """The sentence a refusal that ends a planner entry becomes for the
    planner and the orchestrator, naming a requirement by its id, which a
    repair cites.

    `refused` is `{"code", "detail"}`, the shape `harness.agents.host.adapter` stamps
    and `propose_plan` refuses with. A code in no table gives a plain
    sentence that claims nothing about why.
    """
    code = refused.get("code")
    template = STOP_SENTENCES.get(code, _UNKNOWN_REFUSAL) if isinstance(code, str) else None
    return (template or _UNKNOWN_REFUSAL).format_map(_refusal_fields(refused, None))


def refusal_clause(
    refused: Mapping[str, object], *, words: PlanWords = _NO_WORDS, switched: bool = False
) -> str:
    """Why `refused` refused, as `refusal_reason` words it, as a clause a longer
    sentence can hold."""
    code = refused.get("code")
    template = STOP_REASONS.get(code, _STOPPED) if isinstance(code, str) else _STOPPED
    fields = _refusal_fields(refused, words)
    if switched and fields["why"] == _NOT_COVERED:
        fields["why"] = _NOT_SWITCHED
    return template.format_map(fields)


def refusal_reason(
    refused: Mapping[str, object], *, words: PlanWords = _NO_WORDS, switched: bool = False
) -> str:
    """Why `refused` refused, as one sentence for the user (`STOP_REASONS`),
    naming the plan's requirements by `words`, since an id reads as a
    fault. A code in no table gives a plain clause that claims nothing
    about why. `switched` is a revision a switch on the plan card made in code,
    whose `requirement_unmeetable` refusal states that the option was not
    applied (`_NOT_SWITCHED`) and nothing about the data."""
    reason = refusal_clause(refused, words=words, switched=switched)
    first = next(index for index, char in enumerate(reason) if char.isalpha())
    return f"{reason[:first]}{reason[first].upper()}{reason[first + 1 :]}."


def _refusal_fields(refused: Mapping[str, object], words: PlanWords | None) -> dict[str, object]:
    detail = refused.get("detail")
    return _fields(detail if isinstance(detail, Mapping) else {}, words)


def _fields(detail: Mapping[Any, object], words: PlanWords | None) -> dict[str, object]:
    """What a `STOP_SENTENCES` or `STOP_REASONS` template reads, from a
    refusal's `detail`: a requirement by its reader's name in `words`, or by
    its id when `words` is `None`, the user's picks a plan did not keep
    (`picks`), in the card's words, and the readings a stated choice's refusal
    names (`readings`, `harness.pipeline.translation.stated_drop`)."""
    basis = detail.get("basis")
    basis = basis if isinstance(basis, Mapping) else None
    requirement_id = detail.get("requirement_id") or (basis or {}).get("requirement_id")
    about = None
    if isinstance(requirement_id, str) and requirement_id:
        about = (
            f"requirement {requirement_id!r}" if words is None else words.names.get(requirement_id)
        )
    words = words or _NO_WORDS
    declined = _declines(detail)
    unsupported = _unsupported_reason(detail.get("operation"), basis)
    return {
        "about": about or "the plan",
        "at": f" for {about}" if about else "",
        "lead": f"for {about}, " if about else "",
        "mixed": _realigned(basis, about, words)
        if basis is not None
        else f"{f'for {about}, ' if about else ''}{unsupported}",
        "why": declined_because(detail)
        or referral_reason(detail.get("kind"), detail.get("constraint"), gap=detail.get("gap")),
        "asks": "; ".join(
            f"{decline.get('ask')} ({why})"
            if (why := _declined_why(decline))
            else str(decline.get("ask"))
            for decline in declined
        ),
        "because": f" because {only}" if (only := declined_because(detail)) else "",
        "unsupported": unsupported,
        "rounds": detail.get("rounds", MAX_PLAN_ROUNDS),
        "tool": detail.get("tool"),
        "reference": detail.get("reference"),
        "reading": f"the reading {reading}"
        if isinstance(reading := detail.get("reading") or detail.get("part"), str)
        else "one reading",
        "chosen": detail.get("chosen") or "other prices",
        "kept": f"could not keep your choice of {' and '.join(str(pick) for pick in picks)}"
        if isinstance(picks := detail.get("picks"), list) and picks
        else "did not keep the option picked on the plan card",
        "readings": f" It may be read as {', or as '.join(readings)}."
        if (readings := _reading_labels(detail.get("readings")))
        else "",
    }


def _declines(detail: Mapping[Any, object]) -> list[Mapping[str, object]]:
    declined = detail.get("declined")
    return [d for d in (declined if isinstance(declined, list) else []) if isinstance(d, Mapping)]


def _declined_why(decline: Mapping[str, object]) -> str | None:
    """Why a refusal's `decline` was made (`decline_reason`), `None` where it names no code."""
    reason = decline.get("reason")
    with suppress(ValueError):
        code = UnsupportedOperation(str(decline.get("code")))
        return decline_reason(code, reason if isinstance(reason, str) else None)
    return None


def declined_because(detail: Mapping[Any, object]) -> str | None:
    """The one cause the declines of a refusal's `detail` share, `None` where they differ
    or one claims none."""
    causes = {_declined_why(decline) for decline in _declines(detail)}
    cause = next(iter(causes)) if len(causes) == 1 else None
    return None if cause == _UNSTATED else cause


def search_timed_out(detail: Mapping[Any, object]) -> bool:
    """Whether a decline of a refusal's `detail` rests on a search that ran out of time,
    which the same plan may get past when it is made again."""
    return any(decline.get("reason") == Gap.TIMED_OUT for decline in _declines(detail))


def _reading_labels(readings: object) -> list[str]:
    """The label of each reading a stated choice's refusal names, given as the label
    or as the reading with its `label` (`harness.pipeline.translation.stated_drop`)."""
    labels = [
        reading.get("label") if isinstance(reading, Mapping) else reading
        for reading in (readings if isinstance(readings, list) else [])
    ]
    return [label for label in labels if isinstance(label, str) and label]


def _realigned(basis: Mapping[Any, object], about: str | None, words: PlanWords) -> str:
    """What the input `basis` names would then count beside its
    calculation's other inputs, each by its name on the card: "official
    development assistance would then count different providers' spending
    from health aid"."""
    requirement_id, step_id = basis.get("requirement_id"), basis.get("step_id")
    others = [
        words.names[input_id]
        for input_id in (words.inputs.get(step_id, ()) if isinstance(step_id, str) else ())
        if input_id != requirement_id and input_id in words.names
    ]
    return (
        f"{about or 'one of its figures'} would then {_REALIGNED[_option_axis(basis)]} "
        f"{' and '.join(others) or 'the other figures'}"
    )


def _option_axis(basis: Mapping[Any, object]) -> str | None:
    """The one axis the options `basis` names are on, `None` for none or several."""
    option_ids = basis.get("option_ids")
    axes = {
        option_axis(str(option)) for option in (option_ids if isinstance(option_ids, list) else [])
    }
    axis = next(iter(axes)) if len(axes) == 1 else None
    return axis if axis in _REALIGNED else None


def _unsupported_reason(operation: object, basis: Mapping[Any, object] | None) -> str:
    """Why an `operation_unsupported` refusal's calculation cannot be made.

    One whose input cannot be counted on its calculation's options (`basis`)
    names the axis those options are on; any other reads the operation
    it names, which the system itself found it cannot carry out.
    """
    if basis is not None:
        return _UNALIGNED[_option_axis(basis)]
    if operation == UnsupportedOperation.NO_OPERATION_COVERS:
        return _NO_CALCULATION
    if isinstance(operation, str):
        with suppress(ValueError):
            return DECLINE_REASONS[UnsupportedOperation(operation)]
    return _CANNOT_ANSWER


class FailureClass(StrEnum):
    """What a user can do about a failure, which is what its sentence says."""

    TRANSIENT = "transient"
    TOO_BIG = "too_big"
    EMPTY = "empty"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"
    NOT_COVERED = "not_covered"
    UNITS = "units"
    CANNOT_CALCULATE = "cannot_calculate"
    SOURCE_GONE = "source_gone"
    UNVERIFIED = "unverified"
    CARD_REFUSED = "card_refused"
    EDIT_CONFLICT = "edit_conflict"
    SYSTEM_FAULT = "system_fault"
    UNAVAILABLE = "unavailable"
    NEEDS_DETAIL = "needs_detail"
    BUDGET_SPENT = "budget_spent"
    CANCELLED = "cancelled"
    STEP_FAILED = "step_failed"


@dataclass(frozen=True)
class FailureText:
    """The parts `failure_sentence` joins into one sentence."""

    # What happened, with no full stop.
    cause: str
    # What the user can do, joined to the cause by a comma. Without one the
    # refusal's retry mode gives the advice (`_RETRY_ADVICE`).
    advice: str | None = None
    # `cause` with a `{fill}` slot for the code's `_FILL_KEYS` value.
    filled: str | None = None
    # `cause` with a slot for `{one}` and `{other}`, for a fill-in of two values.
    filled_pair: str | None = None


# The longest sentence Studio's Activity log shows whole. It cuts a step's
# detail at the first full stop followed by a space, at a line break, and at
# this many characters.
MAX_SENTENCE_CHARS = 139

TRY_AGAIN = "and trying again in a moment may work"

# One text for each class, whose cause is true of every code in the class.
FAILURE_SENTENCES: Mapping[FailureClass, FailureText] = {
    FailureClass.TRANSIENT: FailureText("A service this step needs did not complete the request"),
    FailureClass.TOO_BIG: FailureText(
        "That covers more than one request or chart can hold",
        "so ask about something narrower",
    ),
    FailureClass.EMPTY: FailureText("Nothing was found for what was asked"),
    FailureClass.NOT_FOUND: FailureText(
        "A place or organisation you named is not in the data", "so check its name or try another"
    ),
    FailureClass.AMBIGUOUS: FailureText(
        "Part of the question could mean more than one thing in the data",
        "so say which one you mean",
    ),
    FailureClass.NOT_COVERED: FailureText(
        "The data does not cover what was asked for, such as the period or the breakdown"
    ),
    FailureClass.UNITS: FailureText("The figures are in units this step cannot work with"),
    FailureClass.CANNOT_CALCULATE: FailureText(
        "The system cannot work that out from the data it found"
    ),
    FailureClass.SOURCE_GONE: FailureText(
        "The data this step needed has changed or is not held",
        "so ask again to fetch it afresh",
    ),
    FailureClass.UNVERIFIED: FailureText(
        "The data found could not be confirmed as what was asked for"
    ),
    FailureClass.CARD_REFUSED: FailureText("The card could not be drawn as asked"),
    FailureClass.EDIT_CONFLICT: FailureText(
        "The card changed while it was being edited",
        "so ask again to edit the latest version",
    ),
    FailureClass.SYSTEM_FAULT: FailureText(
        "A fault inside the system stopped this step", "and your question did not cause it"
    ),
    FailureClass.UNAVAILABLE: FailureText("The system is not set up to do this"),
    FailureClass.NEEDS_DETAIL: FailureText(
        "This needs one more detail, or an agreed plan, before it can run"
    ),
    FailureClass.BUDGET_SPENT: FailureText(
        "This request used all the work allowed for one question",
        "so ask again for a fresh start",
    ),
    FailureClass.CANCELLED: FailureText(
        "The request was stopped before it finished", "so ask again to run it"
    ),
    FailureClass.STEP_FAILED: FailureText("This step could not be completed"),
}

# Every code a user can be told about, under the class that words it. A code
# two vocabularies share (`service_unavailable`, `internal_error`) sits once.
# A code of `STOP_SENTENCES` sits here too, since its class or its own text
# words the failed step a refused plan shows, with none of the refusal's detail.
_CLASS_CODES: Mapping[FailureClass, frozenset[str]] = {
    FailureClass.TRANSIENT: frozenset(
        {
            "capacity_exhausted",
            "model_unavailable",
            "upstream_unavailable",
            "service_unavailable",
            "upstream_error",
            "operation_still_processing",
            "transport_failed",
            "timeout",
            "rate_limited",
            "caller_over_share",
            # A derived root's recipe waits on dfo-apis' recipe migration, as a
            # rolling card's replay does (`ROLLING_REPLAY_PENDING`). Its own text
            # in `CODE_SENTENCES` says so.
            "recipe_not_migrated",
            HarnessCode.TRANSIENT_UNAVAILABLE,
            HarnessCode.DEADLINE_EXCEEDED,
            HarnessCode.ROLLING_REPLAY_PENDING,
            HarnessCode.STATE_NOT_SAVED,
            HarnessCode.WRITE_UNCONFIRMED,
            "component_stored_unread",
            ExecutorCode.PUBLICATION_UNFINISHED,
            ExecutorCode.RUN_NOT_STARTED,
            ExecutorCode.LEDGER_UNAVAILABLE,
            StopCode.DISCOVERY_UNAVAILABLE,
            ProblemCode.SURFACE_UNAVAILABLE,
            ProblemCode.STATED_SCOPE_UNAVAILABLE,
        }
    ),
    FailureClass.TOO_BIG: frozenset(
        {
            "too_many_rows",
            "select_limit_exceeded",
            "scope_too_broad",
            "over_ceiling",
            "frame_too_large",
            "calculation_too_long",
            "collection_probe_ceiling",
            "resource_exhausted",
            "payload_too_large",
        }
    ),
    FailureClass.EMPTY: frozenset(
        {
            "population_empty",
            "empty_answer",
            "rows_empty",
            "no_data_at_source",
            HarnessCode.EMPTY_RESULT,
            ProblemCode.ASK_NOT_UNDERSTOOD,
        }
    ),
    FailureClass.NOT_FOUND: frozenset({"entity_not_found", "entity_missing", INVALID_ROLE_REF}),
    FailureClass.AMBIGUOUS: frozenset(
        {"entity_ambiguous", "entity_role_ambiguous", "breakdown_label_ambiguous"}
    ),
    FailureClass.NOT_COVERED: frozenset(
        {
            "requested_option_unavailable",
            "conflicting_requested_options",
            "facet_not_available",
            "default_facet_undefined",
            "coverage_insufficient",
            "coverage_gaps",
            "entity_no_series",
            "window_short",
            "scope_window_short",
            "scope_entities_unbound",
            "group_read_as_total",
            "group_read_as_entity",
            "requirement_unmet",
            "comparison_periods_disjoint",
            "growth_gap_year",
            "period_ends_before_it_starts",
            "facet_heterogeneous",
            "cross_frame_facet_mismatch",
            "quotient_of_no_key_matched",
            "compare_no_key_matched",
            "sum_of_no_key_matched",
            "excluded_by_registry",
            "rate_coverage_gap",
            "share_of_key_unmatched",
            "left_out_member_absent",
            "left_out_group_without_members",
            "left_out_member_held",
            "share_of_grain_mismatch",
            "rolling_anchor_unresolved",
            "open_role_unavailable",
            ExecutorCode.ROLLING_WINDOW_OUTSIDE_DATASET,
            ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN,
            ExecutorCode.ROLLING_PAIR_UNMATCHED,
            HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW,
            ProblemCode.RUN_WOULD_STOP,
            ProblemCode.PRICES_UNSERVED,
            ProblemCode.STATED_CHOICE_NOT_APPLIED,
        }
    ),
    FailureClass.UNITS: frozenset(
        {
            "unit_request_unsupported",
            "unit_heterogeneous",
            "cross_frame_unit_mismatch",
            "cross_frame_unit_unbound",
            "unit_mismatch",
            "unit_price_basis_mismatch",
            "unit_price_basis_unverified",
            "unit_unverified",
            "filter_unit_conversion_unsupported",
            "composed_unit_sum_unsupported",
            "quotient_of_side_unit_unsupported",
            "recipe_not_declared",
            HarnessCode.UNIT_NOT_SERVED,
        }
    ),
    FailureClass.CANNOT_CALCULATE: frozenset(
        {
            "role_incompatible",
            "no_family",
            "placement_error",
            "pinned_variable",
            "merge_unverified",
            "edit_changes_shape",
            "non_finite_result",
            "share_of_zero_denominator",
            "quotient_of_zero_denominator",
            "rollup_not_summable",
            "series_counted_twice",
            "stock_added_over_years",
            "share_of_itself",
            "share_part_outside",
            "mixed_time_grain",
            "rolling_grain_unsupported",
            "operation_uncovered",
            "derived_input_ordinal",
            "derived_input_unrecoverable",
            # A derived root's recipe its owner accepted as one no replay settles.
            "recipe_frozen",
            "rolling_reanchor_unavailable",
            "derived_input_unusable",
            "derive_step_invalid",
            "rendering_not_recorded",
            "several_members",
            "role_signature_incompatible",
            "join_output_collision",
            "grain_ambiguous",
            "spec_not_exportable",
            "derived_dataset_unavailable",
            "step_result_unusable",
            "shape_mismatch",
            "column_unbound",
            ExecutorCode.FAMILY_NOT_SUMMED,
            ProblemCode.NOTHING_TO_PLAN,
            ProblemCode.OPERATION_UNSUPPORTED,
            ProblemCode.BASES_UNALIGNED,
            ProblemCode.WHOLE_IS_ITS_MEMBER,
            ProblemCode.SHARE_WHOLE_UNDERIVABLE,
            ProblemCode.PROVIDERS_UNALIGNED,
            ProblemCode.STATED_PROVIDER_DROPPED,
            ProblemCode.STATED_SCOPE_UNATTRIBUTED,
            ProblemCode.SHARE_OF_ITSELF,
            ProblemCode.PARTY_TOTALS_KEPT,
            ProblemCode.SIDE_NOT_OPENED,
        }
    ),
    FailureClass.SOURCE_GONE: frozenset(
        {
            "dataset_unknown",
            "version_unknown",
            "dataset_not_carried_over",
            "version_expired",
            "version_replaced",
            "version_withdrawn",
            "component_withdrawn",
            "frame_expired",
            "frame_not_held",
            "frame_not_served",
            "frame_unavailable",
            "definition_not_held",
            "node_not_held",
            "upstream_version_changed",
            "stale_revision",
            "surface_changed",
            "source_drift",
            "stat_var_family_moved",
            "artifact_expired",
            "snapshot_not_found",
            "snapshot_revoked",
            "recipe_not_found",
            "spec_not_found",
            "definition_not_reproducible",
            "not_found",
            HarnessCode.REDISCOVERY_NEEDED,
            HarnessCode.RESOLVED_REVISION_UNAVAILABLE,
            HarnessCode.REPLAY_UNAVAILABLE,
        }
    ),
    FailureClass.UNVERIFIED: frozenset(
        {
            "stat_var_membership_drift",
            "data_unverified",
            "identity_unverified",
            "entity_unverified",
            "source_mismatch",
            "source_pin_mismatch",
            "source_substituted",
            "source_unverified",
            "entity_role_mismatch",
            "entity_role_unverified",
            "period_unverified",
            "scope_entities_wider",
            "stat_var_unresolved",
            "member_not_resolvable",
            "derived_membership_requires_version",
            "members_not_held",
            "open_axis_unresolved",
            "statistics_unavailable",
            "sum_overlap_undecided",
            "authorisation_mismatch",
            "manifest_outside_authorisation",
            HarnessCode.PROVENANCE_UNAVAILABLE,
        }
    ),
    FailureClass.CARD_REFUSED: frozenset(
        {
            "authentication_required",
            "subject_inactive",
            "forbidden",
            "licence_not_redistributable",
            "binding_invalid",
            "constraint_violation",
            "schema_invalid",
            "write_refused",
            "allowance_exhausted",
            "share_not_replaceable",
            "share_not_convertible",
            "version_required",
            "write_token_invalid",
            "write_token_required",
            "render_target_mismatch",
            "unsupported_schema_version",
            "unsupported_version",
            "unsupported_component_type",
            "release_mismatch",
            HarnessCode.SELECT_INVALID,
            HarnessCode.SHOW_OVER_CAP,
            HarnessCode.CHART_OVER_LIMIT,
            HarnessCode.FRAME_HOLDS_ONE_SPAN,
            HarnessCode.CHART_NOT_DRAWN,
            HarnessCode.TITLE_NAMES_PERIOD,
            HarnessCode.FIELD_CREATE_ONLY,
            HarnessCode.TITLE_QUOTES_ROLLING_PERIOD,
            HarnessCode.ROLLING_REPLAY_REFUSED,
            HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME,
            HarnessCode.FRAME_UNKNOWN,
        }
    ),
    FailureClass.EDIT_CONFLICT: frozenset({"edit_conflict", "precondition_required"}),
    FailureClass.SYSTEM_FAULT: frozenset(
        {
            "unauthenticated",
            "invalid_api_key",
            "method_not_allowed",
            "unsupported_media_type",
            "idempotency_key_reused",
            "response_invalid",
            "internal_error",
            "op_spec_invalid",
            "frame_ref_incomplete",
            "role_ambiguous",
            "join_no_common_key_columns",
            "filter_predicate_type_mismatch",
            "share_of_key_unknown",
            "place_levels_mixed",
            "frame_integrity_failed",
            "share_id_taken",
            "rolling_populations_differ",
            "identity_collision",
            "identity_quarantined",
            ExecutorCode.MALFORMED_REFUSAL,
            HarnessCode.UNKNOWN_TOOL,
            HarnessCode.RUN_RECORD_UNREADABLE,
            HarnessCode.RESUME_FAILED,
            HarnessCode.FIGURES_UNREAD,
            HarnessCode.STORED_CARD_UNREADABLE,
            HarnessCode.RECIPE_UNBUILDABLE,
            ExecutorCode.PUBLICATION_ERROR,
            StopCode.TRANSLATION_INTERNAL_FAILURE,
            StopCode.PLANNER_TOOL_FAILED,
            ProblemCode.STATED_SCOPE_UNREADABLE,
            ProblemCode.STATED_COMPILE_UNREACHABLE,
            *_NOT_DRAFTED_CODES,
        }
    ),
    FailureClass.UNAVAILABLE: frozenset(
        {
            "capability_unavailable",
            "skill_not_found",
            "skill_resource_not_found",
            "refresh_not_permitted",
            "share_import_not_permitted",
            "facet_binding_unsupported",
            "verify_not_permitted",
            "not_configured",
            HarnessCode.TOOL_NOT_CONFIGURED,
        }
    ),
    FailureClass.NEEDS_DETAIL: frozenset(
        {
            "not_approved",
            "authorisation_expired",
            HarnessCode.HAND_OFF_PENDING,
            HarnessCode.CHOICE_IS_THE_USERS,
            ProblemCode.PLAN_REJECTED,
            ProblemCode.APPROVAL_DECLINED,
            ProblemCode.PERIOD_PARTIAL_UNNAMED,
            ProblemCode.PERIOD_PROJECTED_UNASKED,
        }
    ),
    FailureClass.BUDGET_SPENT: frozenset(
        {
            HarnessCode.TOOL_BUDGET_SPENT,
            StopCode.TURN_MODEL_TIME_SPENT,
            StopCode.TURN_MODEL_CALLS_SPENT,
            StopCode.TURN_WALL_TIME_SPENT,
            ProblemCode.BUDGET_EXHAUSTED,
        }
    ),
    FailureClass.CANCELLED: frozenset(
        {
            "run_abandoned",
            "cancelled",
            ExecutorCode.PUBLICATION_ABANDONED,
            ExecutorCode.COMPUTATION_ABANDONED,
        }
    ),
    FailureClass.STEP_FAILED: frozenset(
        {
            "step_refused",
            "unit_matches",
            "request_invalid",
            HarnessCode.NO_SEARCH_PARTS,
            HarnessCode.TOOL_ARGUMENTS_INVALID,
            HarnessCode.UNSPECIFIED,
            HarnessCode.CARD_NOT_FOUND,
            HarnessCode.RAISED,
            StopCode.TRANSLATION_REPEATED,
            StopCode.PLAN_NOT_READY,
            ProblemCode.QUESTION_FIXED,
            ProblemCode.SEARCH_REFUSED,
            ProblemCode.USER_DECISION_CONTRADICTED,
            ProblemCode.USER_DECISION_DROPPED,
            ProblemCode.SHARED_DECISION_CONTRADICTED,
            ProblemCode.USER_PICK_NOT_HELD,
            *_DRAFT_REFUSED_CODES,
        }
    ),
}

FAILURE_CLASS: Mapping[str, FailureClass] = {
    str(code): failure_class for failure_class, codes in _CLASS_CODES.items() for code in codes
}

# A card refused for something the model wrote, such as its select. The user
# has nothing to change.
MODEL_MAY_CORRECT = FailureText(
    FAILURE_SENTENCES[FailureClass.CARD_REFUSED].cause, "and asking for it again may work"
)

# A call refused for its arguments, by its schema or by the tool that read them
# (`request_invalid`). The model writes them, and a later try may write them well.
ARGUMENTS_MAY_CORRECT = FailureText(
    "This step was written in a form the system could not run", "and asking again may work"
)

# The text of a code the user can act on, read in place of its class's.
CODE_SENTENCES: Mapping[str, FailureText] = {
    "operation_still_processing": FailureText(
        "The data is still being prepared", "and asking again in a moment may pick it up"
    ),
    ALLOWANCE_EXHAUSTED: FailureText(ALLOWANCE_SPENT, filled=f"{ALLOWANCE_SPENT}, in {{fill}}"),
    # Only an operator's run of dfo-apis' `normalise-recipes` clears it, and
    # dfo-apis names an hour's wait.
    "recipe_not_migrated": FailureText(
        "A saved calculation this step builds on is waiting on maintenance",
        "and asking again later should work",
    ),
    # dfo-apis withdrew these, so asking again for the same thing meets the same answer.
    "version_withdrawn": FailureText(
        "The publisher's data behind this step was withdrawn", "so ask for another source"
    ),
    "component_withdrawn": FailureText("This card was withdrawn", "so ask for a new one"),
    # A card saved with no sign-in would have no owner, and nobody could edit it.
    "authentication_required": FailureText(
        "Saving this card needs a current sign-in", "so send your message again to renew it"
    ),
    "subject_inactive": FailureText(
        "The sign-in behind this card is no longer in use",
        "so send your message again to save it under your current one",
    ),
    "forbidden": FailureText("This account may not change this card", "so ask for a new card"),
    "licence_not_redistributable": FailureText(
        "The publisher's licence does not let this data be shared", "so ask for another source"
    ),
    "response_invalid": FailureText(
        "A service this step needs answered in a form that could not be read",
        "and your question did not cause it",
    ),
    "entity_ambiguous": FailureText(
        "A place or organisation you named could be more than one in the data",
        "so say which one you mean",
    ),
    # Route 5 refuses an edit naming a place that is no graph node, or a node its role
    # cannot take: a name written for a node id, or a place of the wrong kind.
    INVALID_ROLE_REF: FailureText("A place this step named could not be matched in the data"),
    "facet_not_available": FailureText(
        "The data is not broken down the way that was asked",
        "so ask for a breakdown it holds",
    ),
    ProblemCode.STATED_CHOICE_NOT_APPLIED: FailureText(
        "The data found is counted another way than the request states"
    ),
    "member_not_resolvable": FailureText(
        "The data holds indicators the system cannot confirm", "so ask for it from another source"
    ),
    # The data is held and fits the question: only the copy read earlier does not
    # take the calculation, so its class's text would blame the data.
    "derived_dataset_unavailable": FailureText(
        "The data was fetched in an earlier form that this calculation cannot read",
        "so ask for it again",
    ),
    "calculation_too_long": FailureText(
        "This figure takes more steps than one calculation can hold",
        "so ask for its parts one at a time",
    ),
    "growth_gap_year": FailureText(
        "The data has no figure in the first or the last year of that period",
        "so name years it holds",
    ),
    "period_ends_before_it_starts": FailureText(
        "The period asked for starts after the latest year the data holds",
        "so ask for an earlier start",
    ),
    "series_counted_twice": FailureText(
        "Some of the figures added here cover the same amounts, and a sum counts them twice",
        "so ask for the total alone or the parts alone",
        filled="The sum has {fill} in it twice",
        # Whether one includes the other or they overlap, they share amounts.
        filled_pair="{one} and {other} share amounts, and a sum counts those twice",
    ),
    "stock_added_over_years": FailureText(
        "Adding years of a debt or another amount at one date counts the same money again",
        "so ask for one year or the change between years",
        filled="Adding years of {fill} counts the same money again",
        # The second is a series inside the first.
        filled_pair="Adding years of {one} counts the same money again",
    ),
    "composed_unit_sum_unsupported": FailureText(
        "The percentages or rates of several years do not add up to one",
        "so ask for their average, or one figure for the whole period",
    ),
    "share_of_itself": FailureText(
        "That share divides each amount by itself", "so ask for a share of a total"
    ),
    # The words of the compiler's own check, `SHARE_PART_OUTSIDE_WHOLE`, which has no names.
    "share_part_outside": FailureText(
        PART_OUTSIDE_WHOLE[0].upper() + PART_OUTSIDE_WHOLE[1:],
        "so ask for a share of a total that includes it",
        filled_pair="{one} is no part of {other}",
    ),
    "left_out_member_absent": FailureText(
        "What you asked to leave out has no figures of its own in this data",
        "so ask for the total with it included",
    ),
    "left_out_group_without_members": FailureText(
        "The members of the group you asked to leave out are not known",
        "so name the members to leave out",
    ),
    "left_out_member_held": FailureText(
        "What you asked to leave out is counted inside a larger group here",
        "so ask to leave out that whole group",
    ),
    "comparison_periods_disjoint": FailureText(
        "The figures being compared have no matching period", "so name the same years for both"
    ),
    "binding_invalid": FailureText(
        "The data behind this card cannot be shown the way it was asked",
        filled="The data behind this card holds no figures for {fill}",
    ),
    ExecutorCode.ROLLING_WINDOW_OUTSIDE_DATASET: FailureText(
        "The period asked for starts before the data does", "so ask for a later start"
    ),
    ExecutorCode.ROLLING_ANCHOR_BEHIND_PLAN: FailureText(
        "Fewer than half of these series now report the year the plan counted from",
        "so ask again from the latest year",
        filled=(
            "The latest year at least half of these series report is {fill}, before the year "
            "the plan counted from"
        ),
    ),
    ExecutorCode.ROLLING_PAIR_UNMATCHED: FailureText(
        "The two sides of this calculation have no figures in common for the latest year",
        "so ask for a year both report",
        filled=(
            "The two sides of this calculation have no figures in common for the latest year, "
            "which is {fill}"
        ),
    ),
    HarnessCode.EMPTY_RESULT: FailureText(
        "The data holds no figures for the places and period asked",
        "so try other places or another period",
    ),
    HarnessCode.DEADLINE_EXCEEDED: FailureText(
        "Fetching the data took longer than one request allows",
        "so ask about fewer places or a shorter period",
    ),
    HarnessCode.FIELD_CREATE_ONLY: FailureText(
        "That part of a card is set when the card is made", "so ask for a new card instead"
    ),
    HarnessCode.SELECT_INVALID: MODEL_MAY_CORRECT,
    HarnessCode.SHOW_OVER_CAP: MODEL_MAY_CORRECT,
    HarnessCode.CHART_OVER_LIMIT: MODEL_MAY_CORRECT,
    HarnessCode.FRAME_HOLDS_ONE_SPAN: MODEL_MAY_CORRECT,
    HarnessCode.TITLE_NAMES_PERIOD: MODEL_MAY_CORRECT,
    HarnessCode.TITLE_QUOTES_ROLLING_PERIOD: FailureText(
        "The title names a period this card will move past as newer data arrives",
        "so ask for a title without it",
        filled="The title names {fill}, which this card will move past as newer data arrives",
    ),
    HarnessCode.ROLLING_REPLAY_PENDING: FailureText(
        "The latest period of the series on this card could not be worked out in time",
        "and asking again shortly may work",
    ),
    HarnessCode.WRITE_UNCONFIRMED: FailureText(
        "The request to draw this card got no answer and the card may already be on the canvas",
        "so look there before asking again",
    ),
    "component_stored_unread": FailureText(
        "This card was saved but could not be read back just now",
        "so asking for it again would save a second one",
    ),
    HarnessCode.STORED_CARD_UNREADABLE: FailureText(
        "A card was saved but could not be read back, so it is not shown",
        "and asking again will not fix it",
    ),
    HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME: FailureText(
        "The series now chosen have another latest period than this card was made for",
        "so ask for a new card",
    ),
    HarnessCode.TOOL_ARGUMENTS_INVALID: ARGUMENTS_MAY_CORRECT,
    "request_invalid": ARGUMENTS_MAY_CORRECT,
    HarnessCode.NO_SEARCH_PARTS: FailureText(
        "The question could not be turned into a search", "so try wording it another way"
    ),
    # The model names the frame and the cards, as it writes the select.
    HarnessCode.FRAME_UNKNOWN: MODEL_MAY_CORRECT,
    HarnessCode.CARD_NOT_FOUND: FailureText(
        "No card matched the one that was to be taken off", "and asking for it again may work"
    ),
    HarnessCode.CHOICE_IS_THE_USERS: FailureText(
        "A name in the question has several meanings", "so say which one you mean"
    ),
    HarnessCode.HAND_OFF_PENDING: FailureText(
        "This request is already waiting on your answer or on a plan"
    ),
    StopCode.TRANSLATION_REPEATED: FailureText(
        "The plan for this failed the same way twice", "so ask for it another way"
    ),
    StopCode.PLAN_NOT_READY: FailureText(
        "A plan for what was asked could not be completed",
        filled="What was asked could not be calculated because {fill}",
    ),
    ProblemCode.QUESTION_FIXED: FailureText(
        "The plan on record already answers this question",
        "so ask the other question as its own message",
    ),
    ProblemCode.BUDGET_EXHAUSTED: FailureText(
        "This request used all the plan drafts it allows", "so ask again for a fresh start"
    ),
    ProblemCode.NOTHING_TO_PLAN: FailureText(
        "What was asked could not be calculated",
        filled="What was asked could not be calculated because {fill}",
    ),
    # The orchestrator searches for the prices next, and plans again when it may.
    ProblemCode.PRICES_UNSERVED: FailureText(
        "The data found so far is not in the prices you chose", "so a search for them runs next"
    ),
}
