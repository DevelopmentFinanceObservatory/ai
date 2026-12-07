"""What counts as a fault of dev, as opposed to the arm's result.

An entry has three stages: the draft (the model, the planner's tool calls and
admission), the translation of the plan it recorded, and the run of the workflow that
translation compiled. A fault is handled at the stage that observed it, never read
back from how an entry ended:

- a draft fault voids the attempt, which is written as an error and run again;
- a translation or run fault runs that stage again on the same plan, with no model call;
- a cell still faulted after its attempts is `unscored`, and `decide.py` names it.

A provider transient from the model (HTTP 429, any 5xx, a connection or read error:
`model_transient`) is a fault of the draft. Any other exception of the draft (a 4xx, a
first-chunk timeout, an empty response, a state the store refuses) is the arm's: the
cell is `NOT_EXECUTED` with `ENTRY_RAISED` and the error, as a timeout is. So is a plan
that fails to validate (`PLAN_INVALID`). An exception in scoring that is neither is a
bug of the eval and aborts the run.

`observed_fault` is the one predicate. A fault is a call that raised, a degraded
fetch, a refusal that is dev's (`refusal_is_dev_fault`: the executor's cause for it is
transient or the harness's, or its code is `internal`), a dataset frame lost, or an
answer frame not held. Any other stop, one a repeat on the same plan reproduces, is
the arm's.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import cast

import httpx
from google.genai import errors as genai_errors
from harness.pipeline.execution.classify import parse_tool_failure
from harness.pipeline.execution.outcomes import RefusalKind, Refused, StopCause, stop_cause

# The `failure_code` of a plan that did not run to a result.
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
# The translation answers that say the plan is wrong, as opposed to `transient`,
# `internal` or none.
PLAN_TRANSLATION_OUTCOMES = frozenset({"choice_required", "invalid_input", "unsupported"})

# What a watch (`live_surface.FaultWatch`) keeps: a call that raised, an answer that says
# a frame was not fetched, and a refusal that says to retry after a delay.
TRANSPORT_FAILURE = "transport_failure"
DEGRADED_FETCH = "degraded_fetch"
TRANSIENT_ANSWER = "transient_answer"
# How many times a stage runs on one plan before a cell is left `unscored`.
STAGE_ATTEMPTS = 3
# The outcomes of a planner tool or a translation that say a later try may differ.
FAULT_OUTCOMES = frozenset({"transient", "internal"})
# The codes of an answer frame the run could not read.
UNREAD_ANSWER_CODES = frozenset({ANSWER_NOT_HELD, DERIVED_UNREAD})

# The refusal an analysis verb answers for a frame its store does not hold or has let
# age out, and the prefix of a dataset frame's spec id, the only kind `get_data` can
# mint again.
FRAME_NOT_HELD = "frame_not_held"
FRAME_EXPIRED = "frame_expired"
FRAME_LOST_CODES = frozenset({FRAME_NOT_HELD, FRAME_EXPIRED})
DATASET_SPEC_PREFIX = "spec_"


def frame_lost(code: str | None, spec_ids: Sequence[str]) -> bool:
    """Whether a refusal `code` naming `spec_ids` says a dataset frame (`spec_`) is
    not held (`frame_not_held`) or aged out (`frame_expired`), whether it names the
    frame in `fix.spec_id` or, for a call whose frames carried no version, in
    `fix.spec_ids`."""
    return code in FRAME_LOST_CODES and any(
        spec_id.startswith(DATASET_SPEC_PREFIX) for spec_id in spec_ids
    )


def model_transient(error: BaseException | None) -> bool:
    """Whether `error`, raised by the planner's model, is a provider transient: HTTP
    429, any 5xx, or a connection or read error of the client. A 400 or another 4xx, a
    first-chunk timeout (a `TimeoutError`) and an empty response are the arm's."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, genai_errors.APIError):
            return error.code == 429 or error.code >= 500
        if isinstance(error, httpx.TransportError | ConnectionError):
            return True
        error = error.__cause__
    return False


# The code of a refusal that says a server failed of itself.
INTERNAL_CODE = "internal"


def refusal_is_dev_fault(*, cause: str | None = None, code: str | None = None) -> bool:
    """Whether a refusal is dev's rather than the arm's or the data's: the executor's
    cause for it (`harness.pipeline.execution.outcomes.stop_cause`) is transient or the harness's,
    or its `code` is `internal`. The execute stage reads it off a stop, the draft off a tool's
    answer (`tool_refusal_is_dev_fault`)."""
    return cause in {StopCause.TRANSIENT.value, StopCause.HARNESS.value} or code == INTERNAL_CODE


def tool_refusal_is_dev_fault(payload: object) -> bool:
    """Whether a tool's error answer `payload` (its `structured_content`) is dev's:
    `refusal_is_dev_fault` on the cause the executor gives a stop on that refusal."""
    if not isinstance(payload, Mapping) or "code" not in payload:
        return False
    failure = parse_tool_failure(cast(Mapping[str, object], payload))
    refused = Refused.model_construct(refusal=RefusalKind.STEP_REFUSED, payload=failure)
    return refusal_is_dev_fault(cause=stop_cause(refused).value, code=failure.code)


def stop_key(code: str | None, cause: str | None) -> tuple[str, str | None] | None:
    """What two stops of one plan share when the plan reproduces the stop: the refusal's
    code and the executor's cause. A stop with no code is no stop that can be told
    apart, so it has no key."""
    if code is None:
        return None
    return (code, cause)


def stage_faults(
    own: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    draft: Sequence[Mapping[str, str]],
    translate: Sequence[Mapping[str, str]],
) -> dict[str, list[dict[str, str]]]:
    """An entry's faults by stage for its record: the draft watch's `draft` and those
    of the translations the entry counts as the draft's, which its answers shaped
    (`own["draft"]`, `minimal_entry`); and the translation watch's `translate`, or the
    entry's own share of them where it splits them (`own["translate"]`)."""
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
    """Whether a stage saw dev fail: a fault its watch kept (`faults`), an outcome of
    `FAULT_OUTCOMES` among `outcomes`, a refusal that is dev's (`cause`, `code`), a lost
    dataset frame (`code` and `spec_ids`), an answer frame not held, or a
    provider transient raised by the model (`error`, `model_transient`)."""
    return (
        bool(faults)
        or model_transient(error)
        or any(outcome in FAULT_OUTCOMES for outcome in outcomes)
        or refusal_is_dev_fault(cause=cause, code=code)
        or frame_lost(code, spec_ids)
        or code in UNREAD_ANSWER_CODES
    )
