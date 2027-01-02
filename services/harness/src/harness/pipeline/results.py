"""One typed result shape for the planner's tools and the translator's core functions: `ok`,
`problem` or `referred`, with a `code` a caller can branch on and, where the next step is known,
the `action` to take.

`ProblemCode` is one vocabulary for the planner and the translator, so a code is not renamed when a
function moves from one to the other.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal

from pydantic import JsonValue, model_serializer

from harness.plan.terms.records import StrictModel


class Outcome(StrEnum):
    """How a tool call landed, at the coarsest grain a caller branches on.

    `UNSUPPORTED` means the call asked for something the system cannot do:
    no change to the input makes it work, so the caller records a decline.

    A translator referral's own `outcome` (`harness.pipeline.translation.referral.OUTCOME_OF`)
    reads from this vocabulary too, with three members only a translation
    lands on: `CHOICE_REQUIRED`, a choice between sources the planner or
    the user settles; `TRANSIENT`, a service that did not answer just now,
    so the same input is worth one more try; and `INTERNAL`, a fault in the
    system itself, carrying a diagnostic reference and never retried.
    `INVALID_INPUT` there is input the planner can repair.
    """

    OK = "ok"
    INVALID_INPUT = "invalid_input"
    STATE_MISSING = "state_missing"
    REFERRED = "referred"
    REFUSED = "refused"
    UNSUPPORTED = "unsupported"
    CHOICE_REQUIRED = "choice_required"
    TRANSIENT = "transient"
    INTERNAL = "internal"


class ProblemCode(StrEnum):
    """What, specifically, stopped a tool from doing what it was asked.

    One vocabulary for every tool of the planner and the translator, so a
    code names the same thing wherever it appears.
    """

    PLAN_MISSING = "plan_missing"
    PLAN_NOT_DRAFT = "plan_not_draft"
    WORKFLOW_MISSING = "workflow_missing"
    PLAN_REJECTED = "plan_rejected"
    REFERRAL_PENDING = "referral_pending"
    TRANSITION_REFUSED = "transition_refused"
    APPROVAL_DECLINED = "approval_declined"
    REQUIREMENT_UNKNOWN = "requirement_unknown"
    REQUIREMENT_NOT_A_DATASET = "requirement_not_a_dataset"
    DECISION_UNKNOWN = "decision_unknown"
    INVALID_PLAN = "invalid_plan"
    INVALID_REFERRAL = "invalid_referral"
    INVALID_ARGUMENTS = "invalid_arguments"
    # No planner sends either call now, but a stored conversation with this refusal still has to
    # read.
    PLAN_WRITE_REPEATED = "plan_write_repeated"
    COMPILE_FAILED = "compile_failed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    QUESTION_FIXED = "question_fixed"
    SEARCH_REFUSED = "search_refused"
    SURFACE_UNAVAILABLE = "surface_unavailable"
    # Reading the newest year a plan's rolling years count from, before approval, stopped where the
    # plan's run would.
    RUN_WOULD_STOP = "run_would_stop"
    NO_CANDIDATES_RECORDED = "no_candidates_recorded"
    ASK_NOT_UNDERSTOOD = "ask_not_understood"
    # Search answered with a part that left out a scope choice the planner's words state, so the
    # answer counts another option than they ask for.
    STATED_CHOICE_NOT_APPLIED = "stated_choice_not_applied"
    SOURCE_NOT_OFFERED = "source_not_offered"
    # A plan reads a dataset an earlier run of the turn refused, which no later search lifted.
    SOURCE_REFUSED = "source_refused"
    COMBINATION_UNASKED = "combination_unasked"
    OPERATION_UNSUPPORTED = "operation_unsupported"
    DECLINE_MISSING = "decline_missing"
    DECLINE_UNEARNED = "decline_unearned"
    NOTHING_TO_PLAN = "nothing_to_plan"
    ASKS_UNACCOUNTED = "asks_unaccounted"
    ASK_ROLE_DROPPED = "ask_role_dropped"
    WHOLE_IS_ITS_MEMBER = "whole_is_its_member"
    SHARE_WHOLE_UNSTATED = "share_whole_unstated"
    RESULT_SCOPE_UNSTATED = "result_scope_unstated"
    PERIOD_REDUCTION_UNSTATED = "period_reduction_unstated"
    # A plan reads a year a source holds back that the user's words do not license: a partly
    # reported one they did not name, or a projected one when they neither named it nor asked about
    # the future.
    PERIOD_PARTIAL_UNNAMED = "period_partial_unnamed"
    PERIOD_PROJECTED_UNASKED = "period_projected_unasked"
    USER_DECISION_CONTRADICTED = "user_decision_contradicted"
    USER_DECISION_DROPPED = "user_decision_dropped"
    SHARED_DECISION_CONTRADICTED = "shared_decision_contradicted"
    # The user kept constant prices for a part and no series shown serves them, so the entry ends
    # for a search to find one.
    PRICES_UNSERVED = "prices_unserved"
    USER_PICK_NOT_HELD = "user_pick_not_held"
    BASES_UNALIGNED = "bases_unaligned"
    BASIS_UNKNOWN = "basis_unknown"
    # An input of an aligning calculation pins a candidate Search offered with no scope choices, so
    # its scope is read first.
    SCOPE_UNREAD = "scope_unread"
    # dfo-apis has not yet stored the pinned dataset's copy over the requirement's years.
    WINDOW_UNMINTED = "window_unminted"
    # A step reads across the parties of a `/v2` dataset that keeps their group totals, and dfo-apis
    # gave no copy that leaves them out, so the totals would read as parties.
    PARTY_TOTALS_KEPT = "party_totals_kept"
    # A step needs a side its `/v2` dataset does not open, and dfo-apis stored no copy that opens
    # it.
    SIDE_NOT_OPENED = "side_not_opened"
    SHARE_WHOLE_UNDERIVABLE = "share_whole_underivable"
    PROVIDERS_UNALIGNED = "providers_unaligned"
    # A dataset requirement declares a provider option its pin cannot count.
    STATED_PROVIDER_DROPPED = "stated_provider_dropped"
    STATED_SCOPE_UNATTRIBUTED = "stated_scope_unattributed"
    # Search refused to read the provider scope the user's words state, for a reason no retry
    # changes.
    STATED_SCOPE_UNREADABLE = "stated_scope_unreadable"
    # Search did not answer that read after the reader's retries, in a way that can pass.
    STATED_SCOPE_UNAVAILABLE = "stated_scope_unavailable"
    # A compile of a pin on the provider scope the user's words state cannot reach Search, and no
    # retry changes that.
    STATED_COMPILE_UNREACHABLE = "stated_compile_unreachable"
    # Both sides of a share or quotient read one series over the same years and entities.
    SHARE_OF_ITSELF = "share_of_itself"
    MEASURE_FIXED_BY_PIN = "measure_fixed_by_pin"


class Action(StrictModel):
    """What to call next to move past a problem, and with which arguments.

    `arguments` is left unset when the next call needs judgement a tool
    cannot supply -- which requirement to describe, say -- and set when the
    tool already knows exactly what the retry looks like. A third case sits
    between those two: `arguments` holds what is already known and `needs`
    names the rest, the arguments the caller has to supply itself before the
    call is complete.
    """

    call: str
    arguments: dict[str, JsonValue] | None = None
    needs: tuple[str, ...] = ()

    @model_serializer(mode="wrap")
    def _omit_needs_at_its_default(self, handler: Any) -> dict[str, object]:
        """Drop `needs` from the dump when it is `()`. `exclude_defaults` on an enclosing dump would
        apply to every field of every model in the tree, and could hide a future `ToolProblem`
        field from the model.
        """
        data = handler(self)
        if not self.needs:
            data.pop("needs", None)
        return data


class ToolProblem(StrictModel):
    """One reason a tool call did not succeed, and what to do about it."""

    outcome: Literal[
        Outcome.INVALID_INPUT, Outcome.STATE_MISSING, Outcome.REFUSED, Outcome.UNSUPPORTED
    ]
    code: ProblemCode
    message: str
    action: Action | None = None
    detail: dict[str, JsonValue] | None = None


def problem(
    code: ProblemCode,
    message: str,
    *,
    outcome: Literal[
        Outcome.INVALID_INPUT, Outcome.STATE_MISSING, Outcome.REFUSED, Outcome.UNSUPPORTED
    ],
    action: Action | None = None,
    detail: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """The shape a tool answers with when it does not succeed. A type checker cannot prove that
    `detail` is JSON, so `ToolProblem` validates it here.
    """
    fields = {
        "outcome": outcome,
        "code": code,
        "message": message,
        "action": action,
        "detail": detail,
    }
    return ToolProblem.model_validate(fields).model_dump(mode="json", exclude_none=True)


def ok(**fields: object) -> dict[str, object]:
    if "outcome" in fields:
        raise TypeError("ok() sets 'outcome' itself; a caller may not pass one")
    return {"outcome": Outcome.OK.value, **fields}


def referred(referral: dict[str, object]) -> dict[str, object]:
    return {"outcome": Outcome.REFERRED.value, "referral": referral}
