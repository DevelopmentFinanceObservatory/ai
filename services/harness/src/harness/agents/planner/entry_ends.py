"""The ends of a planner entry the adapter answers in code."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from harness.cards.plan_card.sentence_tables import StopCode
from harness.pipeline.execution.classify import internal_fault
from harness.pipeline.results import Outcome
from harness.plan.state.plan_slots import discovery_time_left


class PlannerAdapterError(RuntimeError):
    """The planner produced no plan ready for the user's answer.

    The default code is `internal_error`, because the adapter stopping by itself is a fault of the
    system, whatever the question. Such a failure replays the same way against the same state, so
    the default is `do_not_retry`. `fix.detail` has the message for the log.
    """

    def __init__(self, message: str, *, refusal: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.refusal = refusal or internal_fault(message)


def failed_tool_answer(name: str, error: BaseException) -> dict[str, Any]:
    return {"error": f"{name} failed inside DFO ({type(error).__name__}). Do not repeat this call."}


def not_ready(referral: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        "code": StopCode.PLAN_NOT_READY,
        "detail": _referral_detail(referral) if referral is not None else {},
    }


def referral_of(response: dict[str, Any] | None) -> dict[str, Any] | None:
    """The referral a translation answers with, or `None`: only a referral names a `kind`."""
    if not isinstance(response, dict) or "kind" not in response:
        return None
    return response


def closing_refusal(referral: dict[str, Any] | None) -> dict[str, Any] | None:
    """The refusal a referral ends the planner entry on, or `None` when the planner may still settle
    it in this entry.

    A `transient` referral ends the entry only once no discovery time is left, since no discovery
    can run again in this request. `budget_spent` ends it as the data service unavailable, and
    `not_issued`, a call the wall-clock bound left no time to make, as that bound spent.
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
    detail = {key: referral.get(key) for key in ("kind", "requirement_id", "reason", "constraint")}
    return detail | ({"gap": referral["gap"]} if referral.get("gap") else {})
