"""The ends of a planner entry the adapter answers in code: the error it raises
when no plan is ready (`PlannerAdapterError`), a tool's failure as the model reads
it (`failed_tool_answer`), and the refusals a translation's referral ends an entry
on (`closing_refusal`, `not_ready`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harness.cards.plan_card.sentence_tables import StopCode
from harness.pipeline.execution.classify import internal_fault
from harness.pipeline.results import Outcome
from harness.plan.state.plan_slots import discovery_time_left


class PlannerAdapterError(RuntimeError):
    """The planner produced no plan ready for the user's answer.

    Raised so that a plan the user approves is a plan
    `harness.agents.planner.tools.declare_ready` declared ready.

    `refusal` is the shape `harness.studio.translate.fatal.stream_fatal`
    reads (`code`, `retry_mode`), so the user reads the sentence of its code. The
    default code is `internal_error`, because the adapter stopping on its own
    account is a fault of the system, whatever the question. The wire
    grammar has no member for it, so the frame states
    `capability_unavailable`. Every way this adapter fails on its own account
    replays the same way against the same state, so the default is
    `do_not_retry`: a caller told to retry a deterministic failure pays for
    the same stall again. `fix.detail` holds the message for the log.
    """

    def __init__(self, message: str, *, refusal: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.refusal = refusal or internal_fault(message)


def failed_tool_answer(name: str, error: BaseException) -> dict[str, Any]:
    """The function response for tool `name`, which raised `error`."""
    return {"error": f"{name} failed inside DFO ({type(error).__name__}). Do not repeat this call."}


def not_ready(referral: Mapping[str, Any] | None) -> dict[str, Any]:
    """The refusal for an entry that ended with no plan ready, carrying `referral` if any."""
    return {
        "code": StopCode.PLAN_NOT_READY,
        "detail": _referral_detail(referral) if referral is not None else {},
    }


def referral_of(response: dict[str, Any] | None) -> dict[str, Any] | None:
    """The referral a translation answers with, or `None` for any other answer.

    A referral is the one answer that names a `kind`, and `ok` and a problem name
    none.
    """
    if not isinstance(response, dict) or "kind" not in response:
        return None
    return response


def closing_refusal(referral: dict[str, Any] | None) -> dict[str, Any] | None:
    """The refusal a referral ends the planner entry on, or `None` when the
    planner may still settle it in this entry.

    An `internal` referral ends it with its reference. One marked
    `budget_spent` ends it as the data service unavailable, whatever else
    it carries. One marked `not_issued`, for a call the request's
    wall-clock bound left no time to make, ends it as that bound spent.
    Any other `transient` referral once no discovery time is left
    (`harness.plan.state.plan_slots.discovery_time_left`) ends it as the data service
    unavailable. The call was made and did not answer, and no discovery
    can run again in this request. Each of these carries the requirement
    the referral is about and its reason. One marked `repeated` ends it
    with what it is about, and the compile issue a
    `requirement_needs_repair` one names as its `constraint`.
    """
    if referral is None:
        return None
    if referral.get("outcome") == Outcome.INTERNAL.value:
        return {
            "code": StopCode.TRANSLATION_INTERNAL_FAILURE,
            "detail": {"reference": str(referral.get("reference"))},
        }
    requirement_id = referral.get("requirement_id")
    reason = referral.get("reason")
    if referral.get("not_issued") and not referral.get("budget_spent"):
        return {
            "code": StopCode.TURN_WALL_TIME_SPENT,
            "detail": {"requirement_id": requirement_id, "reason": reason},
        }
    time_left = discovery_time_left()
    out_of_time = (
        referral.get("outcome") == Outcome.TRANSIENT.value
        and time_left is not None
        and time_left <= 0
    )
    if referral.get("budget_spent") or out_of_time:
        return {
            "code": StopCode.DISCOVERY_UNAVAILABLE,
            "detail": {"requirement_id": requirement_id, "reason": reason},
        }
    if referral.get("repeated"):
        return {
            "code": StopCode.TRANSLATION_REPEATED,
            "detail": _referral_detail(referral),
        }
    return None


def _referral_detail(referral: Mapping[str, Any]) -> dict[str, Any]:
    """What a refusal ending on `referral` carries for its sentence and its reader."""
    detail = {key: referral.get(key) for key in ("kind", "requirement_id", "reason", "constraint")}
    return detail | ({"gap": referral["gap"]} if referral.get("gap") else {})
