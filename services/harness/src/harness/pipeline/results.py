"""One typed result shape for the planner's tools and the translator's core functions.

A tool that answers `{"error": "..."}` hands its caller a sentence to parse
back into a decision: does this fail because a plan is missing, because a
budget ran out, because a proposal has a bad shape? A model has to guess from
prose, and every caller that wants to branch on the answer has to guess the
same way independently. Every tool below returns one of `ok`, `problem` or
`referred` instead: a stable `outcome` a caller switches on, a `code` from one
shared vocabulary (`ProblemCode`) that names what went wrong without parsing a
sentence, and, where the next step is known, an `action` -- which tool to call
next and with which arguments -- so a model that hits a problem is pointed at
its recovery rather than left to reason about the message.

`ProblemCode` is one vocabulary for the planner and the translator so that a
code never has to be renamed when a function moves from one to the other, and
so a caller reading both learns one set of names, not two.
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
    # A `propose_plan` or `reject_plan` call after the first of the two in its
    # model response, refused before it read or wrote any state. No planner sends
    # either call now; a conversation stored with this refusal still reads
    # (`harness.studio.translate.translator`).
    PLAN_WRITE_REPEATED = "plan_write_repeated"
    COMPILE_FAILED = "compile_failed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    QUESTION_FIXED = "question_fixed"
    SEARCH_REFUSED = "search_refused"
    SURFACE_UNAVAILABLE = "surface_unavailable"
    # Reading the newest year a plan's rolling years count from, before
    # approval, stopped where the plan's run would (`harness.agents.planner.translate.tool`).
    RUN_WOULD_STOP = "run_would_stop"
    NO_CANDIDATES_RECORDED = "no_candidates_recorded"
    ASK_NOT_UNDERSTOOD = "ask_not_understood"
    # Search answered a search in the planner's words with a part that left out a scope
    # choice those words state, so the answer counts another option than they ask for
    # (`harness.plan.search.alternatives.stated_drops`; `harness.pipeline.translation.discovery.discover_source`,
    # `harness.agents.planner.submit.alignment.derivations.aligned_bases`).
    STATED_CHOICE_NOT_APPLIED = "stated_choice_not_applied"
    SOURCE_NOT_OFFERED = "source_not_offered"
    # A plan reading a dataset an earlier run of the turn refused, which no later search
    # lifted (`harness.agents.planner.submit.chain.refused_in_force`).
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
    # A plan reading a year a source holds back that the user's words do not
    # license: a partly reported one they did not name, or a projected one
    # when they neither named it nor asked about the future
    # (`harness.agents.planner.submit.pins._held_back_years_read`).
    PERIOD_PARTIAL_UNNAMED = "period_partial_unnamed"
    PERIOD_PROJECTED_UNASKED = "period_projected_unasked"
    USER_DECISION_CONTRADICTED = "user_decision_contradicted"
    USER_DECISION_DROPPED = "user_decision_dropped"
    SHARED_DECISION_CONTRADICTED = "shared_decision_contradicted"
    # The user kept constant prices for a part when the planner asked, and no
    # series shown serves them, so the entry ends for a search to find one
    # (`harness.pipeline.prices`).
    PRICES_UNSERVED = "prices_unserved"
    # The plan does not state the option the user picked for a decision on
    # the plan card, which the entry replanning for that pick holds
    # (`harness.agents.planner.submit.chain._picked_decision`).
    USER_PICK_NOT_HELD = "user_pick_not_held"
    # A calculation's inputs are counted on different measure bases or
    # provider scopes, and an input still needs compiling on the options they
    # share (`harness.agents.planner.submit.alignment.derivations.aligned_bases`).
    BASES_UNALIGNED = "bases_unaligned"
    # An input of a calculation pins no dataset while another input carries
    # a basis choice, so the input is searched for before the plan records
    # (`harness.agents.planner.submit.alignment.derivations.aligned_bases`).
    BASIS_UNKNOWN = "basis_unknown"
    # An input of an aligning calculation pins a candidate Search offered with
    # no scope choices, so its scope is read before the plan records
    # (`harness.agents.planner.submit.alignment.derivations.aligned_bases`).
    SCOPE_UNREAD = "scope_unread"
    # A requirement pins a `/v2` dataset over other years than its own, and dfo-apis
    # has not yet stored the dataset's copy over those years, so it is asked for before
    # the plan records (`harness.agents.planner.submit.chain._window_pins`).
    WINDOW_UNMINTED = "window_unminted"
    # A rank, an aggregate, a share or a quotient reads across the parties of a `/v2`
    # dataset whose definition keeps the group totals of its open party roles, and
    # dfo-apis refused, or could not answer, the copy that leaves them out, so no plan
    # reading those totals as parties is admitted
    # (`harness.agents.planner.submit.chain._window_pins`).
    PARTY_TOTALS_KEPT = "party_totals_kept"
    # A step names members of a side its `/v2` dataset does not open, or needs a row per
    # member of it, and dfo-apis stored no copy that opens it, so the step would find no
    # column for that side (`harness.agents.planner.submit.chain._window_pins`).
    SIDE_NOT_OPENED = "side_not_opened"
    # A whole the planner declared (`harness.plan.model.requirements.DatasetRequirement.whole_of`)
    # cannot be compiled from its part's own dataset with the axis left open
    # (`harness.agents.planner.submit.alignment.bases.share_whole_underivable`).
    SHARE_WHOLE_UNDERIVABLE = "share_whole_underivable"
    # A comparison, share, quotient or sum reads an input its dataset does not serve on the
    # provider scope of its other inputs, which the planner repairs
    # (`harness.agents.planner.submit.alignment.derivations._providers_unaligned`).
    PROVIDERS_UNALIGNED = "providers_unaligned"
    # A dataset requirement declares a provider option its pin cannot count
    # (`harness.agents.planner.submit.alignment.bases.declared_claims`).
    STATED_PROVIDER_DROPPED = "stated_provider_dropped"
    # Some dataset inputs of a share, quotient or comparison declare a provider option
    # and some do not (`harness.agents.planner.submit.alignment.bases.half_declared`).
    STATED_SCOPE_UNATTRIBUTED = "stated_scope_unattributed"
    # Search's reader of the provider scope the user's words state refused the read for a
    # reason no retry changes, so no plan can be admitted on a reading
    # (`harness.pipeline.stated_scope.read_stated_scope`).
    STATED_SCOPE_UNREADABLE = "stated_scope_unreadable"
    # Search's reader of the provider scope the user's words state did not answer after
    # the reader's retries, in a way that can pass, so no plan can be admitted on a
    # reading this entry (`harness.pipeline.stated_scope.read_stated_scope`).
    STATED_SCOPE_UNAVAILABLE = "stated_scope_unavailable"
    # A compile of a pin on the provider scope the user's words state cannot reach
    # Search, and no retry changes that, so no plan counting it can be admitted
    # (`harness.agents.planner.reads.source_reads.compile_on_basis`).
    STATED_COMPILE_UNREACHABLE = "stated_compile_unreachable"
    # A share or quotient whose two sides read one series over the same years and
    # entities, which divides a figure by itself
    # (`harness.agents.planner.submit.alignment.derivations._share_of_itself`).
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
        """Drop `needs` from the dump when it is `()`, scoped to this model alone.

        `exclude_none`/`exclude_defaults` on an enclosing `model_dump` call
        would apply to every field of every model in the tree, including
        ones a future field could add to `ToolProblem` with a non-`None`
        default -- a field silently missing from the model-facing payload
        because it happened to hold its default. Serializing the omission
        here keeps it local to the one field it is for.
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
    """Return the typed shape a tool answers with when it does not succeed.

    Callers build `detail` from the `dict[str, object]` shapes the planner's records dump,
    which a type checker cannot prove are JSON, so `ToolProblem` validates it as JSON here.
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
    """Return the typed shape a tool answers with when it succeeds.

    Raises:
        TypeError: If `fields` names `outcome`; the shape sets it, and every
            caller is code in this repository, so passing one is a programmer error.
    """
    if "outcome" in fields:
        raise TypeError("ok() sets 'outcome' itself; a caller may not pass one")
    return {"outcome": Outcome.OK.value, **fields}


def referred(referral: dict[str, object]) -> dict[str, object]:
    """Return the typed shape a tool answers with when it hands the plan back."""
    return {"outcome": Outcome.REFERRED.value, "referral": referral}
