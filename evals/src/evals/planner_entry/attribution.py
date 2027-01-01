"""What counts as a fault of dev, as opposed to the arm's result.

A fault is handled at the stage that observed it, never read back from how an entry ended. A draft
fault (a provider transient among them) voids the attempt, which runs again. A translation or run
fault runs that stage again on the same plan, with no model call. Any other exception of the draft
is the arm's, and so is a stop that a repeat on the same plan reproduces. An exception in scoring
that is neither is a bug of the eval and aborts the run.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import cast

import httpx
from google.genai import errors as genai_errors
from harness.pipeline.execution.classify import parse_tool_failure
from harness.pipeline.execution.outcomes import RefusalKind, Refused, StopCause, stop_cause

NO_PLAN = "no_plan"
PLAN_NOT_COMPILED = "plan_not_compiled"
NO_WORKFLOW = "no_workflow"
PLAN_NOT_PENDING = "plan_not_pending"
RUN_ABANDONED = "run_abandoned"
ENTRY_RAISED = "entry_raised"
PLAN_INVALID = "plan_invalid"
ANSWER_NOT_HELD = "answer_not_held"
DERIVED_UNREAD = "derived_unread"
TRANSLATION_UNFINISHED = "translation_unfinished"
TRANSLATION_FAILED = "translation_failed"
PINNED_SOURCE_NOT_FOUND = "pinned_source_not_found"
ENDING_DIFFERS = "ending_differs"
# The translation answers that say the plan is wrong, as opposed to `transient`, `internal` or none.
PLAN_TRANSLATION_OUTCOMES = frozenset({"choice_required", "invalid_input", "unsupported"})

TRANSPORT_FAILURE = "transport_failure"
DEGRADED_FETCH = "degraded_fetch"
TRANSIENT_ANSWER = "transient_answer"
STAGE_ATTEMPTS = 3
# The outcomes that say a later try may differ.
FAULT_OUTCOMES = frozenset({"transient", "internal"})
UNREAD_ANSWER_CODES = frozenset({ANSWER_NOT_HELD, DERIVED_UNREAD})

FRAME_NOT_HELD = "frame_not_held"
FRAME_EXPIRED = "frame_expired"
FRAME_LOST_CODES = frozenset({FRAME_NOT_HELD, FRAME_EXPIRED})
DATASET_SPEC_PREFIX = "spec_"


def frame_lost(code: str | None, spec_ids: Sequence[str]) -> bool:
    """Only a dataset frame (`spec_`) counts: `get_data` can mint no other kind again."""
    return code in FRAME_LOST_CODES and any(
        spec_id.startswith(DATASET_SPEC_PREFIX) for spec_id in spec_ids
    )


def model_transient(error: BaseException | None) -> bool:
    """HTTP 429, any 5xx, or a connection or read error. Any other 4xx, a first-chunk timeout (a
    `TimeoutError`) and an empty response are the arm's.
    """
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, genai_errors.APIError):
            return error.code == 429 or error.code >= 500
        if isinstance(error, httpx.TransportError | ConnectionError):
            return True
        error = error.__cause__
    return False


INTERNAL_CODE = "internal"


def refusal_is_dev_fault(*, cause: str | None = None, code: str | None = None) -> bool:
    return cause in {StopCause.TRANSIENT.value, StopCause.HARNESS.value} or code == INTERNAL_CODE


def tool_refusal_is_dev_fault(payload: object) -> bool:
    if not isinstance(payload, Mapping) or "code" not in payload:
        return False
    failure = parse_tool_failure(cast(Mapping[str, object], payload))
    refused = Refused.model_construct(refusal=RefusalKind.STEP_REFUSED, payload=failure)
    return refusal_is_dev_fault(cause=stop_cause(refused).value, code=failure.code)


def stop_key(code: str | None, cause: str | None) -> tuple[str, str | None] | None:
    """What two stops share when the plan reproduces the stop. None when a stop has no code to tell
    it apart by.
    """
    if code is None:
        return None
    return (code, cause)


def stage_faults(
    own: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    draft: Sequence[Mapping[str, str]],
    translate: Sequence[Mapping[str, str]],
) -> dict[str, list[dict[str, str]]]:
    """Translations whose answers shaped the draft (`own["draft"]`) count as the draft's."""
    return {
        "draft": [dict(f) for f in (*draft, *own.get("draft", ()))],
        "translate": [dict(f) for f in own.get("translate", translate)],
    }


def observed_fault(
    *,
    faults: Sequence[Mapping[str, str]] = (),
    outcomes: Iterable[str | None] = (),
    cause: str | None = None,
    code: str | None = None,
    spec_ids: Sequence[str] = (),
    error: BaseException | None = None,
) -> bool:
    """Whether a stage saw dev fail: the one predicate for it."""
    return (
        bool(faults)
        or model_transient(error)
        or any(outcome in FAULT_OUTCOMES for outcome in outcomes)
        or refusal_is_dev_fault(cause=cause, code=code)
        or frame_lost(code, spec_ids)
        or code in UNREAD_ANSWER_CODES
    )
