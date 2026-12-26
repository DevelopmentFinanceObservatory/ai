"""Admission's and translation's refusals in the draft program's words.

The minimal planner writes a draft (`harness.agents.planner.draft.model.Draft`); admission and
translation refuse the lowered plan in `propose_plan`'s words, naming
requirement ids, plan fields and the calls an `action` names. Each refusal a
`plan` call answers is turned here into problems the draft can act on, each
`{step, field, code, say, fix}`. Two kinds of refusal take two kinds of text.

Refusals with a shape of their own carry their own text:

- a `result_scope_unstated` refusal listing gaps offers, per gap, a total of the
  read or one figure per member (`_scope_problems`);
- an `ask_role_dropped` refusal gives one problem per ask, naming the ask, the side it
  lost and the step to change (`_dropped_side_problems`);
- a refusal whose `detail` lists validation errors gives one problem per error,
  with the requirement id, the field path and admission's own message;
- a refusal of rolling years says what the draft can change for the rule it names
  (`ROLLING_WORDS`), whole, with none of admission's message;
- a `requirement_unmeetable` translation offers each candidate as a read, or, where a
  step pairs two results no unit reconciles, the join that shows them side by side
  (`_apart_problem`);
- a `requirement_needs_repair` translation says what the step can change for the
  compile issue it names (`_REPAIRS`, else `UNMAPPED_REPAIR`), whole, cutting the
  reason before it to keep within `SAY_CHARS`;
- a translation whose choice is the user's (`harness.pipeline.translation.referral.USER_DECIDES`)
  passes on the translator's reason and repair after "The choice is the user's."

Every other refusal opens with draft words (`WORDS`), which name only draft
ops, draft fields and the minimal planner's own tools. A translation's `reason`
follows them, as do the asks and decline codes an admission refusal's `detail`
lists, and an invalid plan's message. `WORDS` holds an entry for every
`harness.pipeline.results.ProblemCode` and every
`harness.pipeline.translation.referral.ReferralKind`
outside `KEPT_KINDS`; a code no entry holds says `UNMAPPED`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from common.mcp.search_gap import GAP_MENDS, Gap, Mend, gap_clause

from harness.agents.planner.draft.model import Op, inputs
from harness.agents.planner.submit.pins import COMBINATION_OPTIONS
from harness.agents.planner.translate.repairs import IssueResolution, issue_resolution
from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.translation.referral import USER_DECIDES, ReferralKind
from harness.plan.model.requirements import reached
from harness.plan.terms.parties import (
    COUNTRY,
    BreakdownWord,
    across_party,
    flow_word,
    on_side,
    same_party,
)
from harness.plan.terms.records import RollingIssue
from harness.plan.texts import ASK_USER_NAME

if TYPE_CHECKING:
    from harness.agents.planner.draft.model import Step

# The longest a problem's `say` runs.
SAY_CHARS = 300

# The translation kinds whose text keeps its own shape (`translation_problems`).
KEPT_KINDS: frozenset[str] = frozenset(
    kind.value
    for kind in (
        ReferralKind.REQUIREMENT_UNMEETABLE,
        ReferralKind.REQUIREMENT_NEEDS_REPAIR,
        *USER_DECIDES,
    )
)

# The change to a program that asks a read for sectors it does not have.
_TOTAL_NO_SECTORS = (
    "total the read with no sector in by or over for the asks that need no sectors, and "
    "decline the asks by sector"
)
# What a step can change for each compile issue a `requirement_needs_repair`
# referral names, in the draft's words; the referral's own `repair` names the
# lowered plan's fields.
_REPAIRS: Mapping[CompileIssueCode, str] = {
    CompileIssueCode.SHARE_AXIS_REQUIRED: (
        "share_of divides a result holding several members by a total: use "
        "share_of_total over the side, or filter the result to one member first"
    ),
    CompileIssueCode.SHARE_PART_OUTSIDE_WHOLE: (
        "take share_of_total of the part, or of its total over the years, over the side the "
        "whole leaves open: its whole is counted from the part's own data"
    ),
    CompileIssueCode.SHARE_KEY_UNKNOWN: "share_of_total over a side both results hold",
    CompileIssueCode.RANK_AXIS_REQUIRED: "set top_n's by to the side it ranks",
    CompileIssueCode.RANK_REDUCTION_REQUIRED: (
        "set top_n's by to the side it ranks, or filter to the members"
    ),
    CompileIssueCode.INPUT_SHAPE_UNSUPPORTED: (
        "compute from a step whose result has the shape this op takes"
    ),
    CompileIssueCode.SUM_SIDES_OVERLAP: (
        "leave out the side the other holds, as the larger one is already their total"
    ),
    CompileIssueCode.DEGENERATE_SIDES: (
        "read the part and the whole apart; where they are the same parties, the part is the "
        "whole, so decline the share"
    ),
    CompileIssueCode.KEYS_DISJOINT: "read the same members on both sides",
    CompileIssueCode.MEMBERS_NOT_READ: (
        "name the members the question needs in the read's who; where the name stands for "
        "every member of a side, as World does for countries, name no party there and list "
        "the side in across"
    ),
    CompileIssueCode.SECTOR_UNDIVIDED: _TOTAL_NO_SECTORS,
    CompileIssueCode.SECTOR_UNSPLIT: _TOTAL_NO_SECTORS,
    CompileIssueCode.COUNTRY_NOT_LISTED: (
        "use a reading open on the side receiving the flow, such as recipient, or read by "
        "measure across that side; where the ask is about the side giving it, decline the ask"
    ),
    CompileIssueCode.WINDOW_OUTSIDE_PERIOD: "state from and to inside the read's years",
    CompileIssueCode.PERIODS_DISJOINT: "read years both steps hold",
}
# The change a repair constraint `_REPAIRS` does not hold names.
UNMAPPED_REPAIR = "change the step or what it reads"

# Draft words for each refusal that reaches the draft in the server's own text.
# A refusal no change to the program causes:
_SERVER_SIDE = (
    "The server could not take this program for a reason in its own state, not in "
    "the program. Send the same program again once."
)
# A service that did not answer just now:
_TRY_AGAIN = "A service did not answer just now. Send the same program again once."
# A step the system has no operation for:
_DECLINE = (
    "The system cannot compute this; no change to the step makes it work. Put the ask "
    "in declined with this code as why, and plan the rest."
)
# A reading Search counted another way than a read's words state, which the run puts
# to the user in code before the model reads any problem (`harness.agents.planner.run`):
_STATED_NOT_APPLIED = (
    "Search counts a read another way than its words state. The user is asked which reading to use."
)
# A refusal that lowering is meant to prevent:
_LOWERING = (
    "The server wrote this step's plan fields wrong. Send the program again with the "
    "step stated more simply, or decline the ask."
)

_COMBINE_LABELS = " and ".join(repr(option["label"]) for option in COMBINATION_OPTIONS)

_ADMISSION_WORDS: Mapping[ProblemCode, str] = {
    ProblemCode.PLAN_MISSING: _SERVER_SIDE,
    ProblemCode.PLAN_NOT_DRAFT: _SERVER_SIDE,
    ProblemCode.WORKFLOW_MISSING: _SERVER_SIDE,
    ProblemCode.PLAN_REJECTED: _SERVER_SIDE,
    ProblemCode.REFERRAL_PENDING: _SERVER_SIDE,
    ProblemCode.TRANSITION_REFUSED: _SERVER_SIDE,
    ProblemCode.APPROVAL_DECLINED: _SERVER_SIDE,
    ProblemCode.REQUIREMENT_UNKNOWN: "A step reads a step the program does not hold.",
    ProblemCode.REQUIREMENT_NOT_A_DATASET: "Only a read step names a reading or a measure.",
    ProblemCode.DECISION_UNKNOWN: _LOWERING,
    ProblemCode.INVALID_PLAN: "The program cannot be planned as written.",
    ProblemCode.INVALID_REFERRAL: _SERVER_SIDE,
    ProblemCode.INVALID_ARGUMENTS: (
        "The question is refused. Ask one question; for a choice a problem names, "
        "offer exactly the options it lists, as labels; for readings, offer each with "
        "its spec id."
    ),
    ProblemCode.PLAN_WRITE_REPEATED: "Send one plan call at a time.",
    ProblemCode.COMPILE_FAILED: _SERVER_SIDE,
    ProblemCode.BUDGET_EXHAUSTED: _TRY_AGAIN,
    ProblemCode.QUESTION_FIXED: _SERVER_SIDE,
    ProblemCode.SEARCH_REFUSED: (
        "Search refused a read. Read a listed reading, or decline the ask."
    ),
    ProblemCode.SURFACE_UNAVAILABLE: _TRY_AGAIN,
    ProblemCode.RUN_WOULD_STOP: (
        "The newest year a read's latest counts from cannot be read. State the years as numbers."
    ),
    ProblemCode.NO_CANDIDATES_RECORDED: _SERVER_SIDE,
    ProblemCode.ASK_NOT_UNDERSTOOD: (
        "A read's measure was not understood. Read a listed reading, or name the "
        "measure in plainer words."
    ),
    ProblemCode.STATED_CHOICE_NOT_APPLIED: _STATED_NOT_APPLIED,
    ProblemCode.SOURCE_NOT_OFFERED: (
        "A read names a reading no search offered. Read a spec id the readings list."
    ),
    ProblemCode.COMBINATION_UNASKED: (
        "A compare with how=sum adds two datasets, and whether they add up without "
        "counting a flow twice is the user's to decide. Call "
        f"{ASK_USER_NAME} with the options {_COMBINE_LABELS}, or compare them with "
        "how=difference."
    ),
    ProblemCode.OPERATION_UNSUPPORTED: _DECLINE,
    ProblemCode.DECLINE_MISSING: (
        "An earlier answer said the system cannot compute part of the question. Put "
        "that ask in declined with this code as why."
    ),
    ProblemCode.DECLINE_UNEARNED: (
        "declined names a code no answer this turn gave. Answer the ask with a step, "
        "or give why in words. Where Search gave no series for a read, change what the "
        f"read names, or call {ASK_USER_NAME}."
    ),
    ProblemCode.NOTHING_TO_PLAN: (
        "The program answers no ask. Mark each step that answers one with its number."
    ),
    ProblemCode.ASKS_UNACCOUNTED: (
        "Each ask needs a step marked with its number, or a decline, and only one of each."
    ),
    ProblemCode.ASK_ROLE_DROPPED: (
        "An ask lists a side the step answering it no longer holds. Answer it with a "
        "read holding that side open, since a total sums an open side away, or keep the "
        "step and put the ask in declined with breakdown_not_kept as why."
    ),
    ProblemCode.WHOLE_IS_ITS_MEMBER: (
        "A share_of_total's whole is one of its own members. Take the share over the "
        "side the members sit on."
    ),
    ProblemCode.SHARE_WHOLE_UNSTATED: (
        "A share_of answering an ask that totals across no side states no over. Set over "
        "to the side its per totals across, as donor for one donor's share of the aid every "
        "donor gives, or to none where it totals across no side."
    ),
    ProblemCode.RESULT_SCOPE_UNSTATED: (
        "A step answering an ask keeps one figure per member of a side the ask does "
        "not name. Total the read, or rank or group by that side."
    ),
    ProblemCode.PERIOD_REDUCTION_UNSTATED: (
        "A step puts several years to one figure for an ask that asks for each year. "
        "Answer that ask from a step that keeps the years."
    ),
    ProblemCode.PERIOD_PARTIAL_UNNAMED: (
        "A read reaches a year the source has only in part. State to as the last "
        "full year, unless the question names that year."
    ),
    ProblemCode.PERIOD_PROJECTED_UNASKED: (
        "A read reaches a projected year the question does not ask about. State to "
        "as the last year that is not projected."
    ),
    ProblemCode.USER_DECISION_CONTRADICTED: (
        "The program goes against a choice the user made. Keep the user's choice."
    ),
    ProblemCode.USER_DECISION_DROPPED: (
        "The program leaves out a choice the user made. Keep the step the choice was about."
    ),
    ProblemCode.SHARED_DECISION_CONTRADICTED: (
        "Two steps make the same choice differently. Make it the same way in both."
    ),
    ProblemCode.PRICES_UNSERVED: (
        "No reading serves the prices the user chose. Decline the ask, or read one that does."
    ),
    ProblemCode.USER_PICK_NOT_HELD: (
        "The program does not hold the option the user picked on the card. Keep it."
    ),
    ProblemCode.BASES_UNALIGNED: (
        "A step combines reads counted on different bases. Read readings counted the same way."
    ),
    ProblemCode.BASIS_UNKNOWN: (
        "A step combines a read with no reading and one whose reading counts on a "
        "basis. Read a listed reading on both sides."
    ),
    ProblemCode.SCOPE_UNREAD: (
        "A step combines a read whose reading's scope is not on record. Read a "
        "listed reading on both sides."
    ),
    ProblemCode.WINDOW_UNMINTED: (
        "A read covers other years than its dataset. Read a listed reading over the "
        "years it covers."
    ),
    ProblemCode.PARTY_TOTALS_KEPT: (
        "A rank, total, share or ratio reads a reading that holds group totals among its "
        "parties. Read another reading, or drop that step."
    ),
    ProblemCode.SHARE_WHOLE_UNDERIVABLE: (
        "The whole of a share_of_total cannot be counted from the read's source. Read "
        "the whole yourself and use share_of with how=share."
    ),
    ProblemCode.PROVIDERS_UNALIGNED: (
        "A step combines reads counting whose spending a figure is in different ways. "
        "Read readings that count it the same way on every side."
    ),
    ProblemCode.STATED_PROVIDER_DROPPED: (
        "A read's reading cannot count the provider the user's words name. Read one "
        "that can, or decline the ask."
    ),
    ProblemCode.STATED_SCOPE_UNATTRIBUTED: (
        "Some reads a step combines count the provider the user's words name and some "
        "do not. Read readings that all can."
    ),
    ProblemCode.STATED_SCOPE_UNREADABLE: (
        "The provider the user's words name cannot be read. Decline the ask."
    ),
    ProblemCode.STATED_SCOPE_UNAVAILABLE: _TRY_AGAIN,
    ProblemCode.STATED_COMPILE_UNREACHABLE: (
        "The provider the user's words name cannot be counted on this reading. Decline the ask."
    ),
    ProblemCode.SHARE_OF_ITSELF: (
        "A share_of divides a figure by itself. Read the part and the whole apart. Where "
        "they are the same parties, the part is the whole: put the ask in declined and say "
        "so as why. Use share_of_total only for an ask of each member's share."
    ),
    ProblemCode.MEASURE_FIXED_BY_PIN: (
        "A read of a reading states its own measure. Read the reading by spec alone."
    ),
}


def no_series_words(gap: Gap) -> str:
    """What a read Search gives no series for says, by why (`common.mcp.search_gap.Gap`),
    and what the planner does next: a decline only where no other call can put it right."""
    why = (
        "Search finds no data for this read" if gap is Gap.NO_DATA else gap_clause(gap, "this read")
    )
    past = (
        f"name what it reads another way, or call {ASK_USER_NAME}"
        if GAP_MENDS[gap] is Mend.ANOTHER_CALL
        else "or decline the ask"
    )
    return f"{why[0].upper()}{why[1:]}. Read a listed reading, {past}."


_REFERRAL_WORDS: Mapping[ReferralKind, str] = {
    ReferralKind.SOURCE_AMBIGUOUS: (
        f"Several readings fit a read. Pick the one the question names, or call "
        f"{ASK_USER_NAME} with them as options."
    ),
    ReferralKind.ENTITY_NAME_AMBIGUOUS: (
        f"A party's name fits several places. Name it as the question settles it, or "
        f"call {ASK_USER_NAME} with the places as options."
    ),
    ReferralKind.NO_DATA: no_series_words(Gap.UNKNOWN),
    ReferralKind.NO_OPERATION_COVERS: _DECLINE,
    ReferralKind.DISCOVERY_BUDGET_EXHAUSTED: (
        "Search ran out of tries for the reads with no reading. Read listed readings."
    ),
    ReferralKind.PINNED_SOURCE_NOT_FOUND: (
        "The reading this step reads no longer serves it. Read another listed reading."
    ),
    ReferralKind.ASK_NOT_UNDERSTOOD: (
        "A read's measure was not understood. Read a listed reading, or name the "
        "measure in plainer words."
    ),
    ReferralKind.DISCOVERY_UNAVAILABLE: _TRY_AGAIN,
    ReferralKind.SURFACE_UNAVAILABLE: _TRY_AGAIN,
    ReferralKind.INTERNAL_FAILURE: _SERVER_SIDE,
}

# The text a code no entry holds says.
UNMAPPED = "The program was refused. Change the step it names, or decline the ask."

WORDS: Mapping[str, str] = {
    **{code.value: words for code, words in _ADMISSION_WORDS.items()},
    **{kind.value: words for kind, words in _REFERRAL_WORDS.items()},
}


# What a draft changes for each rule of rolling years a plan breaks (`detail.issue`), within
# `SAY_CHARS`.
ROLLING_WORDS: Mapping[RollingIssue, str] = {
    RollingIssue.NEEDS_OPEN_PERIOD: (
        "A step counts from the newest year, and a read under it cannot follow new data. State "
        "from and to as numbers on every read and step there, with no last and no latest."
    ),
    RollingIssue.YEARS_DISAGREE: (
        "Steps that count from one newest year rest on reads whose newest years differ. State "
        "from and to as numbers on each of them, up to the last year every read holds, with no "
        "last and no latest."
    ),
    RollingIssue.YEARS_RUN_OUT: (
        "A step mixes years that move with new data and a fixed year. State last on every read "
        "and no fixed year on any step, or from and to as numbers on every read and no last."
    ),
    RollingIssue.SIDE_UNANCHORED: (
        "One side of a step over two results counts from the newest year and the other does not. "
        "State the same last on the reads of both sides, or from and to as numbers on both."
    ),
    RollingIssue.EXCLUSION_ROLLS: (
        "A filter takes a year out of years that move with new data. State from and to as "
        "numbers on the read, with no last, or drop the filter on that year."
    ),
    RollingIssue.FRAME_TOO_LARGE: (
        "Following new data reads the whole history of the reading, which is too many rows. "
        "State from and to as numbers, with no last and no latest, or name fewer parties."
    ),
}


def repairable_codes() -> frozenset[CompileIssueCode]:
    """The compile issue codes a `requirement_needs_repair` referral names."""
    return frozenset(
        code for code in CompileIssueCode if issue_resolution(code) is IssueResolution.REPAIR
    )


def repair_words(constraint: str) -> str:
    """What a step can change for compile issue `constraint`."""
    try:
        return _REPAIRS[CompileIssueCode(constraint)]
    except (KeyError, ValueError):
        return UNMAPPED_REPAIR


def problem(step: str, field_name: str, code: str, say: str, fix: Any = None) -> dict[str, Any]:
    """One problem a `plan` call answers, its `say` cut at `SAY_CHARS`."""
    found: dict[str, Any] = {
        "step": step,
        "field": field_name,
        "code": code,
        "say": say[:SAY_CHARS],
    }
    if fix:
        found["fix"] = fix
    return found


def draft_step(requirement_id: str, ids: Sequence[str]) -> str:
    """The draft step a lowered requirement came from: the step of that id, else the
    longest step id it extends with `_`, as the server names the steps it adds (a
    place-level filter, a share's whole, a total over the years); else the id itself."""
    if requirement_id in ids:
        return requirement_id
    owners = [step for step in ids if requirement_id.startswith(f"{step}_")]
    return max(owners, key=len) if owners else requirement_id


def _mapping(value: object) -> dict[str, Any]:
    return {str(key): item for key, item in value.items()} if isinstance(value, Mapping) else {}


def _said(code: str, *facts: str) -> str:
    """The words for `code`, then each fact that is not empty."""
    return " ".join([WORDS.get(code, UNMAPPED), *(fact for fact in facts if fact)])


def _listed(detail: Mapping[str, Any]) -> str:
    """The asks and decline codes `detail` lists, in the draft's words."""
    asks = [*(detail.get("uncovered") or ()), *(detail.get("asks") or ())]
    codes = [detail["operation"]] if detail.get("operation") else []
    codes += list(detail.get("operations") or ())
    facts = []
    if asks:
        facts.append(f"Asks: {', '.join(str(ask) for ask in dict.fromkeys(asks))}.")
    if codes:
        facts.append(f"Code: {', '.join(str(code) for code in dict.fromkeys(codes))}.")
    return " ".join(facts)


def admission_problems(
    answer: Mapping[str, Any],
    arguments: Mapping[str, Any],
    ids: Sequence[str] = (),
    steps: Sequence[Step] = (),
    unkeyed: Mapping[str, Mapping[str, str]] = MappingProxyType({}),
) -> list[dict[str, Any]]:
    """Admission's refusal `answer` of the lowered `arguments` of a draft of `steps`, whose
    shares are `unkeyed` for the reasons lowering gave, as problems: one per ask of an `ask_role_dropped` refusal (`_dropped_side_problems`), one
    per gap of a `result_scope_unstated` refusal (`_scope_problems`), else one per
    validation error its `detail` lists, else one in `WORDS`."""
    code = str(answer.get("code") or answer.get("outcome"))
    detail = _mapping(answer.get("detail"))
    if code == ProblemCode.RESULT_SCOPE_UNSTATED and (scoped := _scope_problems(detail, ids)):
        return scoped
    if code == ProblemCode.ASK_ROLE_DROPPED and (
        sides := _dropped_side_problems(detail, arguments, steps, unkeyed)
    ):
        return sides
    if code == ProblemCode.OPERATION_UNSUPPORTED and (
        whole := _whole_not_found(detail, ids, steps)
    ):
        return [whole]
    errors = detail.get("errors")
    if isinstance(errors, list) and errors:
        return [_validation_problem(error, code, arguments, ids) for error in errors]
    # A refusal of rolling years names each requirement it covers, the first the one to change.
    named = detail.get("requirement_id") or next(iter(detail.get("requirement_ids") or ()), "")
    step = draft_step(str(named), ids)
    if detail.get("issue") in set(RollingIssue):
        return [problem(step, "", code, ROLLING_WORDS[RollingIssue(str(detail["issue"]))])]
    message = str(answer.get("message") or "") if code == ProblemCode.INVALID_PLAN else ""
    return [problem(step, "", code, _said(code, message, _listed(detail)))]


def _whole_not_found(
    detail: Mapping[str, Any], ids: Sequence[str], steps: Sequence[Step]
) -> dict[str, Any] | None:
    """An `operation_unsupported` refusal of an input no search settles on a dataset
    (`detail.basis`), where a share divides by that input alone: the share can count its whole
    from its part's own data. None for any other input."""
    basis = _mapping(detail.get("basis"))
    if not basis or basis.get("spec_id") is not None:
        return None
    read = draft_step(str(basis.get("requirement_id") or ""), ids)
    reads = {step.id: inputs(step) for step in steps}
    for step in steps:
        if step.op is not Op.SHARE_OF or step.how != "share" or not (step.of and step.per):
            continue
        if read in reached(step.per, reads) and read not in reached(step.of, reads):
            say = (
                f"No data was found for {read}, the whole of {step.id}. Make {step.id} a "
                f"share_of_total of {step.of}, over the side {read} totals, and drop {read}: "
                "the whole is then counted from the part's own data."
            )
            return problem(step.id, "per", ProblemCode.OPERATION_UNSUPPORTED.value, say)
    return None


def _validation_problem(
    error: Mapping[str, Any], code: str, arguments: Mapping[str, Any], ids: Sequence[str]
) -> dict[str, Any]:
    """One validation error as a problem: the draft step the requirement it names
    came from (`draft_step`), the field path inside it, and admission's message."""
    requirements = list(arguments.get("evidence_requirements") or ())
    loc = list(error.get("loc") or ())
    step = ""
    if (
        len(loc) > 1
        and loc[0] == "evidence_requirements"
        and isinstance(loc[1], int)
        and loc[1] < len(requirements)
    ):
        step = draft_step(str(requirements[loc[1]].get("id") or ""), ids)
    named = [str(element) for element in loc[2:] if isinstance(element, str)]
    return problem(step, ".".join(named), code, str(error.get("msg") or ""))


def _dropped_side_problems(
    detail: Mapping[str, Any],
    arguments: Mapping[str, Any],
    steps: Sequence[Step],
    unkeyed: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    """An `ask_role_dropped` refusal in the draft's words: for each ask whose total, or whose
    comparison of two results, loses a side the ask lists, the ask, the step and the side. The
    fix has the ask answered by the steps that keep the side (`_keeping`), beside the
    comparison, which holds no side whatever it compares, or in place of the total.

    `held` names the sides admission finds a read can keep, which it lets no decline cover
    (`harness.agents.planner.submit.pins.sides_held`). A side it names counts as held where
    the read names one party, whose figure is its whole list. Where it names none, and no read
    states one, the ask keeps its step and declines the breakdown."""
    drafted = {step.id: step for step in steps}
    reads = {step.id: inputs(step) for step in steps}
    lowered = {str(r.get("id")): r for r in arguments.get("evidence_requirements") or ()}
    problems = []
    for dropped in detail.get("dropped") or ():
        ask, sides = dropped["ask"], list(dropped["by"])
        held = list(dropped.get("held") or ())
        answering = [s for s in steps if ask in s.ask]
        under = {id_ for step in answering for id_ in reached(step.id, reads)} & lowered.keys()
        if (
            answering
            and not held
            and not any(_holds(lowered[id_], side) for id_ in under for side in sides)
        ):
            say = (
                f"Ask {ask} lists each {' and '.join(sides)}, and no read holds that side. Keep "
                f"{answering[0].id} answering ask {ask}, and add "
                f'{{"ask": {ask}, "why": "breakdown_not_kept"}} to declined.'
            )
            problems.append(problem(answering[0].id, "", ProblemCode.ASK_ROLE_DROPPED.value, say))
            continue
        step = next((s for s in answering if s.op in ("aggregate", "compare")), None)
        if step is None or len(sides) != 1 or "together" in dropped:
            problems += _lost_problem(dropped, arguments, answering, tuple(drafted), unkeyed)
            continue
        [side] = sides
        compares = step.op == "compare"
        read_from = (step.of, step.with_) if compares else (step.id,)
        keeping = [
            _keeping(id_, side, ask, drafted, lowered, lone=side in held) for id_ in read_from
        ]
        fix = [_sent(kept) for kept in keeping if kept is not None]
        if len(fix) != len(read_from):
            problems += _lost_problem(dropped, arguments, answering, tuple(drafted), unkeyed)
            continue
        ids = " and ".join(kept["id"] for kept in fix)
        if compares:
            say = f"Ask {ask} lists each {side}, and {step.id} compares two results with no {side}."
            say += f" Send the fix, which has {ids} answer ask {ask} too, and keep {step.id}."
        else:
            say = f"Ask {ask} lists each {side}, and {step.id} sums every {side} into one figure."
            say += f" Send the fix, which has {ids} answer ask {ask} with one figure per {side}"
            if fix[0]["id"] == step.id:
                say += "."
            else:
                say += f"; leave {step.id} out unless a step reads it."
                if rest := tuple(number for number in step.ask if number != ask):
                    fix.append(_sent(step.model_copy(update={"ask": rest})))
        problems.append(problem(step.id, "", ProblemCode.ASK_ROLE_DROPPED.value, say, fix))
    return problems


def _lost_side(
    dropped: Mapping[str, Any],
    arguments: Mapping[str, Any],
    ids: Sequence[str],
    unkeyed: Mapping[str, Mapping[str, str]],
) -> tuple[str, str, bool] | None:
    """Where the answer to an ask loses a side (`requirement_id`, `lost`): the draft step, the
    sentence naming the ask, the side and the step, and whether it says why. A share says
    why lowering left it unkeyed (`harness.agents.planner.draft.lower_ops.Lowering.unkeyed`).
    A total by no party says the `by` that keeps a side whose members its reads name, and,
    of a side a read holds open, which any total sums away, the read that keeps it. `None`
    where no step under the answer loses one."""
    lost = dropped.get("requirement_id")
    if lost is None:
        return None
    step, sides = draft_step(lost, ids), list(dropped["lost"])
    fact = f"Ask {dropped['ask']} loses {' and '.join(sides)} at {step}"
    for role, why in unkeyed.get(lost, {}).items():
        if any(on_side(role, side) for side in sides):
            return step, f"{fact}: {why}.", True
    lowered = {r["id"]: r for r in arguments.get("evidence_requirements") or ()}
    total = lowered.get(lost) or {}
    if total.get("kind") != "aggregate" or step != lost or len(sides) != 1:
        return step, f"{fact}.", False
    [side] = sides
    read = lowered.get(total["input_id"]) or {}
    while read.get("kind") == "filter":
        read = lowered.get(read["input_id"]) or {}
    if not {"entity", "breakdown"} & set(total["group_by"]) and _names(read, side):
        return step, f"{fact}: set its by to {side}.", True
    opened = [COUNTRY if across_party(p) == "place" else p for p in read.get("across") or ()]
    if any(on_side(party, side) for party in opened):
        kept = draft_step(read["id"], ids)
        return step, f"{fact}, which sums every {side}; {kept} keeps each {side}.", True
    return step, f"{fact}.", False


def _lost_problem(
    dropped: Mapping[str, Any],
    arguments: Mapping[str, Any],
    answering: Sequence[Step],
    ids: Sequence[str],
    unkeyed: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    """The problem of an ask whose dropped sides no fix is known for: where the answer loses
    one (`_lost_side`), or, where no step is known to, that one step has to keep the sides a
    read can keep, those in `held`. Any other side may be declined, unless the words say what
    keeps it. None where no step in the draft answers the ask."""
    if not answering:
        return []
    ask, sides, held = dropped["ask"], list(dropped["by"]), list(dropped.get("held") or ())
    code, kept = ProblemCode.ASK_ROLE_DROPPED.value, " and ".join(held)
    decline = f'{{"ask": {ask}, "why": "breakdown_not_kept"}} to declined'
    if (lost := _lost_side(dropped, arguments, ids, unkeyed)) is not None:
        step, say, explained = lost
        if not held and not explained:
            say += f" Keep it, or add {decline}."
    elif held:
        step = answering[0].id
        say = (
            f"Ask {ask} lists each {kept}, which a read under {step} can hold. Answer it "
            f"with one step that keeps {kept}: that read with {kept} in across, or a total by it."
        )
    else:
        step = answering[0].id
        say = _said(code, f"Ask {ask} lists each {' and '.join(sides)}, and {step} keeps none.")
    if held and set(sides) - set(held):
        say += f" Add {decline} for the rest."
    return [problem(step, "", code, say)]


def _names(read: Mapping[str, Any], side: BreakdownWord, *, lone: bool = False) -> bool:
    """Whether the lowered `read` names several members of `side`, or a set for its members,
    or, with `lone`, any party there."""
    named = [entity for entity in read.get("entities") or () if on_side(entity.get("role"), side)]
    return len(named) > (0 if lone else 1) or any(entity.get("members") for entity in named)


def _holds(read: Mapping[str, Any], side: BreakdownWord) -> bool:
    """Whether the lowered `read` names members of `side` or holds it open."""
    return _names(read, side) or any(
        same_party(flow_word(side), party) or (side == COUNTRY and across_party(party) == "place")
        for party in read.get("across") or ()
    )


def _keeping(
    id_: str | None,
    side: BreakdownWord,
    ask: int,
    drafted: Mapping[str, Step],
    lowered: Mapping[str, Mapping[str, Any]],
    *,
    lone: bool,
) -> Step | None:
    """The step answering `ask` with one figure per `side` where the step `id_` is a read or a
    total of one: the total by that side where the read names its members, else the read, where
    it holds the side open, since a total sums an open side away. `None` where neither does.
    With `lone`, one party named is all the members the read has."""
    step = drafted.get(id_ or "")
    read = drafted.get(step.of or "") if step is not None and step.op == "aggregate" else step
    if step is None or read is None or read.op != "read" or read.id not in lowered:
        return None
    held = lowered[read.id]
    if _names(held, side, lone=lone):
        kept = step if step is read else step.model_copy(update={"by": side})
    elif _holds(held, side):
        kept = read
    else:
        return None
    return kept.model_copy(update={"ask": tuple(sorted({*kept.ask, ask}))})


def _sent(step: Step) -> dict[str, Any]:
    """`step` as the `plan` tool takes it, holding the fields it states."""
    return step.model_dump(mode="json", by_alias=True, exclude_defaults=True)


def _scope_problems(detail: Mapping[str, Any], ids: Sequence[str]) -> list[dict[str, Any]]:
    """A `result_scope_unstated` refusal in the draft's words: for each result kept
    per member of a side nobody named, the two programs that settle it, a total of
    the read, or one figure per member, by sector through an aggregate and by party
    through a whole ranking.

    The rule reads the step an ask is on, so a step added beside a read or a result that
    keeps its ask leaves the draft refused. Each fix that ends the calculation holds the
    ask, and the words say which step gives it up."""
    problems = []
    for gap in detail.get("gaps") or ():
        if not isinstance(gap, Mapping):
            continue
        output = draft_step(str(gap.get("requirement_id") or ""), ids)
        read = draft_step(str(gap.get("dataset_requirement_id") or ""), ids)
        side = str(gap.get("role") or "")
        asks = {"ask": [gap["ask"]]} if gap.get("ask") is not None else {}
        total: dict[str, Any] = {"id": f"{read}_total", "op": "aggregate", "of": read}
        each: dict[str, Any] = (
            {"id": f"{read}_by_{side}", "op": "aggregate", "of": read, "by": side}
            if side == "sector"
            else {"id": f"{output}_ranked", "op": "top_n", "of": output, "by": side, "n": 0}
        )
        kept = f"{output} gives one figure per {side}, since {read} reads every {side}."
        if output == read:
            total |= asks
            each |= asks
            say = (
                f"{kept} Take the ask off {read} and add one step that holds it: {total['id']} "
                f"for one total, or {each['id']} for a figure per {side}."
            )
        elif side == "sector":
            say = (
                f"{kept} Add one step and have {output} compute from it: {total['id']} for one "
                f"total, or {each['id']} for a figure per {side}."
            )
        else:
            each |= asks
            say = (
                f"{kept} For one total, add {total['id']} and have {output} compute from it. "
                f"For a figure per {side}, take the ask off {output} and add {each['id']}, "
                "which holds it."
            )
        problems.append(
            problem(output, "", ProblemCode.RESULT_SCOPE_UNSTATED.value, say, [total, each])
        )
    return problems


def _apart_problem(step: Step, code: str, steps: Sequence[Step]) -> dict[str, Any] | None:
    """The problem of a `step` of a draft of `steps` pairing two results whose prices or
    currencies no operation states in one unit: its fix is a join of the two, which shows both
    by year and computes nothing between them. No step reads a join, so the words leave out
    each step reading `step`, with those only they read (`_left_out`). The join answers the
    asks of those that read nothing it does not hold; an ask resting on another read too is
    declined, unless a step left in the draft answers it. The steps to leave out come last, so
    that a cut at `SAY_CHARS` loses none but their names. None for a step that pairs no two
    results."""
    other = step.with_ or step.per
    if step.of is None or other is None:
        return None
    left_out = _left_out(step, steps)
    reads = {drafted.id: inputs(drafted) for drafted in steps}
    sides = reached(step.id, reads)
    wider = {
        ask
        for reader in left_out
        for ask in reader.ask
        if any(not reads[id_] and id_ not in sides for id_ in reached(reader.id, reads))
    }
    gone = {step.id, *(reader.id for reader in left_out)}
    answered = {ask for kept in steps if kept.id not in gone for ask in kept.ask}
    asks = sorted(
        {*step.ask, *(ask for reader in left_out for ask in reader.ask if ask not in wider)}
    )
    declined = sorted(wider - answered - set(step.ask))
    say = (
        f"No operation can state {step.of} and {other} in one unit. Send the fix's join in place "
        f"of {step.id}: it shows both side by side, by year."
    )
    if declined:
        entries = ", ".join(f'{{"ask": {ask}, "why": "no_operation_covers"}}' for ask in declined)
        say += f" Add {entries} to declined, as the join lacks a figure needed there."
    if left_out:
        say += f" No step can read a join: leave out {', '.join(r.id for r in left_out)}."
    return problem(
        step.id,
        "",
        code,
        say,
        [{"id": step.id, "op": "join", "of": step.of, "with": other, "ask": asks}],
    )


def _left_out(paired: Step, steps: Sequence[Step]) -> list[Step]:
    """The steps of a draft that go when `paired` becomes a join: each one reading it, through
    others too, and each step answering no ask that only those read."""
    joined = {paired.of, paired.with_, paired.per}
    gone = {paired.id}
    for step in steps:
        if not gone.isdisjoint(inputs(step)):
            gone.add(step.id)
    for step in reversed(steps):
        readers = [reader.id for reader in steps if step.id in inputs(reader)]
        if readers and not step.ask and step.id not in joined and gone.issuperset(readers):
            gone.add(step.id)
    return [step for step in steps if step.id in gone and step.id != paired.id]


def translation_problems(
    translation: Mapping[str, Any], ids: Sequence[str] = (), steps: Sequence[Step] = ()
) -> list[dict[str, Any]]:
    """A translation that did not compile, as one problem; none for one that did.
    An unmeetable read offers the candidates as reads, a step among the draft's `steps`
    that pairs two results no unit reconciles the join of the two, a step needing repair says
    what the step can change, a choice that is the user's passes on the
    translator's reason and repair; any other opens with its `WORDS` and the reason."""
    if translation.get("outcome") == Outcome.OK.value:
        return []
    kind = str(translation.get("kind") or translation.get("code") or translation.get("outcome"))
    step = draft_step(str(translation.get("requirement_id") or ""), ids)
    reason = str(translation.get("reason") or translation.get("message") or "").rstrip(". ")
    candidates = [
        {"spec": c.get("spec_id"), "label": c.get("label") or c.get("measure")}
        for c in translation.get("candidates") or ()
        if isinstance(c, Mapping) and c.get("spec_id")
    ]
    if kind == ReferralKind.REQUIREMENT_UNMEETABLE:
        paired = draft_step(str(translation.get("unreconciled") or ""), ids)
        apart = next(
            (_apart_problem(drafted, kind, steps) for drafted in steps if drafted.id == paired),
            None,
        )
        head, tail = (
            f"{step} cannot be served as written: ",
            (". Read a listed reading that holds what the ask needs, or decline the ask."),
        )
        if told := _mapping(translation.get("unit_refused")):
            # What the planner can do reaches it whole, after as much of the cause as fits.
            tail = f". {told['way_on']}."
            reason = str(told["cause"]).rstrip(". ")[: max(SAY_CHARS - len(head) - len(tail), 0)]
        say = f"{head}{reason}{tail}"
        fix = [{"id": step, "op": "read", "spec": c["spec"]} for c in candidates]
        return [apart or problem(step, "", kind, say, fix)]
    if kind == ReferralKind.REQUIREMENT_NEEDS_REPAIR:
        # The reason is cut so the repair reaches the draft whole, however long the
        # compile issue's reason runs.
        head = f"{step} cannot be computed: "
        tail = f". To fix, {repair_words(str(translation.get('constraint') or ''))}."
        kept = reason[: max(SAY_CHARS - len(head) - len(tail), 0)]
        return [problem(step, "", kind, f"{head}{kept}{tail}")]
    if kind in KEPT_KINDS:
        given = str(translation.get("reason") or translation.get("message") or "").strip()
        said = " ".join(text for text in (given, str(translation.get("repair") or "")) if text)
        return [problem(step, "", kind, f"The choice is the user's. {said}", candidates)]
    stated = str(translation.get("reason") or "").strip()
    if kind == ReferralKind.NO_DATA and (gap := translation.get("gap")):
        words = no_series_words(Gap(gap))
        return [problem(step, "", kind, f"{words} {stated}".strip(), candidates)]
    return [problem(step, "", kind, _said(kind, stated), candidates)]


def tool_problem(answer: Mapping[str, Any]) -> dict[str, Any]:
    """A tool's refusal other than `plan`'s, such as `ask_user`'s, as one problem."""
    code = str(answer.get("code") or answer.get("outcome"))
    detail = _mapping(answer.get("detail"))
    return problem(str(detail.get("requirement_id") or ""), "", code, _said(code))


__all__ = [
    "KEPT_KINDS",
    "ROLLING_WORDS",
    "SAY_CHARS",
    "UNMAPPED",
    "UNMAPPED_REPAIR",
    "WORDS",
    "admission_problems",
    "draft_step",
    "problem",
    "repair_words",
    "repairable_codes",
    "tool_problem",
    "translation_problems",
]
