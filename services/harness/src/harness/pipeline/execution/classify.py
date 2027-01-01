"""What to do with a tool's refusal.

The executor never corrects a call, since a corrected call is a different plan. So it retries a
refusal when waiting helps, hands it to the planner when it offers a choice, sends it to discovery
when only a fresh discovery can change the answer, and stops otherwise.

Every code either server can answer with is in exactly one of the five sets below: a code left out
would stop the run by omission. A `METHOD_CHOICE_CODES` refusal offers alternatives, and choosing
one changes the plan. A `COMPILER_PROVABLE_CODES` refusal is a compiler bug. A `STOP_CODES` refusal
is a dead end, or asks for a different plan without candidates to pick from.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import cast

from common.mcp.refusal import (
    MINTED_FRAME,
    REPOST_RECOVERS_CODES,
    SERVICE_FAILURE,
    RefusalEnvelope,
)
from pydantic import Field, JsonValue, ValidationError

from harness.plan.terms.records import StrictModel

METHOD_CHOICE_CODES = frozenset(
    {
        "entity_ambiguous",
        "breakdown_label_ambiguous",
        "unit_heterogeneous",
        "facet_heterogeneous",
        "growth_gap_year",
        "comparison_periods_disjoint",
        "share_of_grain_mismatch",
        "cross_frame_unit_mismatch",
        "cross_frame_unit_unbound",
        "cross_frame_facet_mismatch",
        "coverage_insufficient",
        "share_of_zero_denominator",
        "share_of_key_unmatched",
        "quotient_of_zero_denominator",
        "quotient_of_no_key_matched",
        "compare_no_key_matched",
        "sum_of_no_key_matched",
    }
)

REDISCOVERY_CODES = frozenset(
    {"upstream_version_changed", "definition_not_held", "open_role_unavailable"}
)

# The `REDISCOVERY_CODES` whose refused `spec_id` can serve again once Search answers it. A
# `spec_id` hashes a definition's content, so a refreshed or re-registered definition keeps it.
# `open_role_unavailable` is left out: the `StatVar`s its identity elects declare no role on the
# open axis, so the same `spec_id` refuses every time.
RECOVERABLE_SPEC_CODES = frozenset({"upstream_version_changed", "definition_not_held"})

TRANSIENT_CODES = frozenset(
    {
        "upstream_error",
        # data-mcp also answers this for a mint that got no response: apis may still be running it,
        # and a repeat call rejoins the operation apis recorded or runs the request again.
        "service_unavailable",
        # A repeat `get_data` call for the same `spec_id` and scope resumes the mint's operation
        # while the dataset's coverage is unchanged.
        "operation_still_processing",
        "timeout",
        # The caller has its share of analysis requests in flight; one of them ending frees a place.
        "caller_over_share",
    }
)

COMPILER_PROVABLE_CODES = frozenset(
    {
        "role_ambiguous",
        "op_spec_invalid",
        "request_invalid",
        "frame_ref_incomplete",
        "operation_uncovered",
        "join_no_common_key_columns",
        "filter_predicate_type_mismatch",
        "share_of_key_unknown",
        "place_levels_mixed",
        # The executor resolves one anchor record over one set of populations and states it on every
        # rolling step of a run.
        "rolling_populations_differ",
    }
)

STOP_CODES = frozenset(
    {
        "facet_not_available",
        "default_facet_undefined",
        "over_ceiling",
        # The graph cannot resolve the spec's `StatVar`s, and no scope edit changes that.
        "member_not_resolvable",
        "capability_unavailable",
        "allowance_exhausted",
        "entity_not_found",
        "node_not_held",
        # apis cannot sum the family; reading it separately is a different plan.
        "rollup_not_summable",
        # No workflow step calls the skill tools.
        "skill_not_found",
        "skill_resource_not_found",
        # No workflow step calls `download_data`.
        "frame_unavailable",
        "stat_var_unresolved",
        "frame_too_large",
        # A plan with fewer steps and inputs answers the question.
        "calculation_too_long",
        "non_finite_result",
        "frame_not_held",
        "version_expired",
        "version_replaced",
        "version_withdrawn",
        # Both reproduce on the identical `frame_ref`.
        "mixed_time_grain",
        "frame_integrity_failed",
        "filter_unit_conversion_unsupported",
        "join_output_collision",
        "derived_input_unusable",
        "derived_input_ordinal",
        "quotient_of_side_unit_unsupported",
        # Reading the side another way, or leaving something else out, is a different plan.
        "left_out_member_absent",
        "left_out_group_without_members",
        "left_out_member_held",
        # The frame's mint options include one dfo-apis' analysis runner reads no root with, so the
        # frame has to be fetched another way.
        "rendering_not_recorded",
        # Both are facts of the data, which the same plan meets again.
        "rolling_anchor_unresolved",
        "rolling_grain_unsupported",
        "period_ends_before_it_starts",
        # Each way past it is a different plan, and none is a candidate in `fix`.
        "series_counted_twice",
        "stock_added_over_years",
        "share_of_itself",
        # dfo-apis refuses to add a series in a composed unit, such as dollars per person. The mean
        # of its years is a different plan.
        "composed_unit_sum_unsupported",
        "share_part_outside",
        "internal_error",
        # Refusals of dfo-apis' analysis runner. Each reproduces on the same plan.
        "artifact_expired",
        "snapshot_revoked",
        "recipe_not_found",
        "several_members",
        "collection_probe_ceiling",
        "definition_not_reproducible",
        "excluded_by_registry",
        "facet_binding_unsupported",
        "identity_collision",
        "identity_quarantined",
        "rate_coverage_gap",
        "recipe_not_declared",
        "role_signature_incompatible",
        # Its owner accepted a `recipe_frozen` as unsettleable, so no retry clears it.
        "recipe_frozen",
        "recipe_not_migrated",
    }
)

# Only an operator's step clears these. dfo-apis answers `recipe_not_migrated` as
# `retry_after_delay`, but no wait the executor may make gets past it, so `classify_refusal` stops
# before it reads the mode.
OPERATOR_GATED_CODES = frozenset({"recipe_not_migrated"})

MAX_ATTEMPTS_PER_STEP = 3

# Doubled on each further attempt, where the refusal names no delay.
BACKOFF_SECONDS = 0.5

# A server naming an hour does not get to hold a run for an hour.
MAX_RETRY_AFTER_SECONDS = 30.0

# Each wait is drawn between `retry_delay` and this multiple of it, so calls refused together (a
# full row budget refuses every call that arrives) do not collide again.
RETRY_JITTER_FACTOR = 2.0

type Jitter = Callable[[float, float], float]


class Disposition(StrEnum):
    """What the executor does with a refusal."""

    RETRY_LATER = "retry_later"
    REDISCOVER = "rediscover"
    METHOD_CHOICE = "method_choice"
    STOP = "stop"


# Anything not named here stops; the exhaustiveness test keeps "not named" from being a new code.
_CORRECTION_DISPOSITIONS: dict[str, Disposition] = (
    dict.fromkeys(METHOD_CHOICE_CODES, Disposition.METHOD_CHOICE)
    | dict.fromkeys(REDISCOVERY_CODES, Disposition.REDISCOVER)
    | dict.fromkeys(COMPILER_PROVABLE_CODES | STOP_CODES, Disposition.STOP)
)

# The `over_ceiling` kinds a narrower scope can pass. A refusal naming no kind stops, since the
# executor cannot tell whether it narrows and a wrong guess spends a replan reproducing the same
# failing call.
_NARROWABLE_CEILING_KINDS = frozenset({"rows", "bytes", "requests"})


def _ceiling_kind(fix: Mapping[str, JsonValue]) -> object:
    return fix.get("ceiling_kind")


class ExecutorCode(StrEnum):
    """The `code` of a refusal the executor mints itself."""

    # In none of the five sets, but it stops the run whatever mode the broken payload named.
    MALFORMED_REFUSAL = "malformed_refusal"
    # A retrieval asked to sum its family of `StatVar`s returned them unsummed. This and the next
    # three travel with `do_not_retry`, since the same plan meets them again.
    FAMILY_NOT_SUMMED = "family_not_summed"
    # A rolling step's resolved start falls before the first year of its dataset.
    ROLLING_WINDOW_OUTSIDE_DATASET = "rolling_window_outside_dataset"
    # The newest period a group of rolling steps resolves is before the one the plan states.
    ROLLING_ANCHOR_BEHIND_PLAN = "rolling_anchor_behind_plan"
    # The two sides of a paired step have no row in common for the latest year they count from.
    ROLLING_PAIR_UNMATCHED = "rolling_pair_unmatched"
    INTERNAL_ERROR = "internal_error"
    CANCELLED = "cancelled"
    # A run still unfinished after its last resumption or past its age bound, by the stage it stood
    # at.
    PUBLICATION_ABANDONED = "publication_abandoned"
    COMPUTATION_ABANDONED = "computation_abandoned"
    PUBLICATION_UNFINISHED = "publication_unfinished"
    PUBLICATION_ERROR = "publication_error"
    RUN_NOT_STARTED = "run_not_started"
    LEDGER_UNAVAILABLE = "ledger_unavailable"


# The codes that say the harness wrote a call wrong or a server failed of itself, so nothing the
# user asked for is wrong.
HARNESS_FAULT_CODES = COMPILER_PROVABLE_CODES | {
    ExecutorCode.MALFORMED_REFUSAL,
    ExecutorCode.INTERNAL_ERROR,
}

# The code whose `fix.kind` says whose failure it is.
FRAME_INTEGRITY_FAILED = "frame_integrity_failed"


def internal_fault(detail: str | None = None) -> dict[str, JsonValue]:
    """The refusal of a fault of the system itself, such as a bug, with `detail` for the log."""
    refusal: dict[str, JsonValue] = {
        "code": ExecutorCode.INTERNAL_ERROR.value,
        "retry_mode": "do_not_retry",
    }
    if detail is not None:
        refusal["fix"] = {"detail": detail}
    return refusal


class ToolFailure(StrictModel):
    """A tool's refusal, typed off the raw MCP payload.

    `code` and `retry_mode` are read against the five sets above, not
    against a closed enum here -- the served vocabulary belongs to
    `data_mcp.refusals.codes.ToolErrorCode` and `analysis_mcp.errors.codes.ToolErrorCode`,
    and this model exists to stop `classify.py` and its callers from
    indexing an untyped mapping, not to duplicate those enums.
    """

    code: str
    message: str
    retry_mode: str
    fix: dict[str, JsonValue] = Field(default_factory=dict)


def parse_tool_failure(payload: Mapping[str, object]) -> ToolFailure:
    envelope = RefusalEnvelope.read(payload)
    if envelope is None:
        return _tolerant_failure(payload)
    try:
        return ToolFailure(
            code=envelope.code,
            message=envelope.message,
            retry_mode=envelope.retry_mode.value,
            fix=cast(dict[str, JsonValue], dict(envelope.fix)),
        )
    except ValidationError:  # a fix value that is not JSON
        return _tolerant_failure(payload)


def _tolerant_failure(payload: Mapping[str, object]) -> ToolFailure:
    """`payload` as a `ToolFailure`, whatever its shape. One that does not fit becomes
    `MALFORMED_REFUSAL` rather than raising, since the executor still has to report something
    back to the plan.
    """
    fix = payload.get("fix")
    try:
        return ToolFailure(
            code=cast(str, payload.get("code")),
            message=str(payload.get("message", "")),
            retry_mode=str(payload.get("retry_mode", "do_not_retry")),
            fix=cast(dict[str, JsonValue], dict(fix)) if isinstance(fix, Mapping) else {},
        )
    except ValidationError as exc:
        return ToolFailure(
            code=ExecutorCode.MALFORMED_REFUSAL,
            message=f"the refusal payload does not fit ToolFailure: {exc}",
            retry_mode="do_not_retry",
            fix={"payload": cast(JsonValue, dict(payload))},
        )


def classify_refusal(failure: ToolFailure) -> Disposition:
    if failure.code in OPERATOR_GATED_CODES:
        return Disposition.STOP
    if failure.retry_mode == "retry_after_delay":
        return Disposition.RETRY_LATER
    if failure.retry_mode == "refresh_then_retry":
        return Disposition.REDISCOVER
    if failure.retry_mode == "correct_and_retry":
        if (
            failure.code == "over_ceiling"
            and _ceiling_kind(failure.fix) in _NARROWABLE_CEILING_KINDS
        ):
            return Disposition.METHOD_CHOICE
        return _CORRECTION_DISPOSITIONS.get(failure.code, Disposition.STOP)
    return Disposition.STOP


def is_upstream_fault(failure: ToolFailure) -> bool:
    """Whether an upstream service failed of itself: its server marked the refusal
    `SERVICE_FAILURE`, and neither its code nor its mode names a recovery.

    A definition the platform refused and a refusal under a code the server does not map have no
    such mark, since another spec or request may avoid them.
    """
    return (
        failure.fix.get("kind") == SERVICE_FAILURE and classify_refusal(failure) is Disposition.STOP
    )


def is_store_fault(failure: ToolFailure) -> bool:
    """Whether a stored frame failed its integrity check in the store itself. Only a frame data-mcp
    minted (`MINTED_FRAME`) is minted anew by a narrower scope; any other is the same corrupted
    object for every plan.
    """
    return failure.code == FRAME_INTEGRITY_FAILED and failure.fix.get("kind") != MINTED_FRAME


def is_harness_fault(failure: ToolFailure) -> bool:
    return (
        failure.code in HARNESS_FAULT_CODES or is_upstream_fault(failure) or is_store_fault(failure)
    )


def retry_delay(payload: Mapping[str, object], attempt: int) -> float:
    """How long to wait before `attempt` (zero-based). The refusal's `retry_after_s` counts up to
    `MAX_RETRY_AFTER_SECONDS`; the doubling backoff applies otherwise, and as a floor.
    """
    backoff = BACKOFF_SECONDS * 2**attempt
    named = _named_delay(payload.get("retry_after_s"))
    if named is None:
        return backoff
    return min(max(named, backoff), MAX_RETRY_AFTER_SECONDS)


def jittered_retry_delay(payload: Mapping[str, object], attempt: int, *, jitter: Jitter) -> float:
    floor = retry_delay(payload, attempt)
    return jitter(floor, max(floor, min(floor * RETRY_JITTER_FACTOR, MAX_RETRY_AFTER_SECONDS)))


def delay_before_retry(
    payload: Mapping[str, object], attempt: int, *, jitter: Jitter
) -> float | None:
    """How long to wait before retrying the call refused on `attempt` (zero-based), or `None` when
    it is not retried. The plan path and the Studio graph's direct calls both ask here, so they
    retry on one policy.
    """
    if attempt + 1 >= MAX_ATTEMPTS_PER_STEP:
        return None
    if classify_refusal(parse_tool_failure(payload)) is not Disposition.RETRY_LATER:
        return None
    return jittered_retry_delay(payload, attempt, jitter=jitter)


def repost_recovers(payload: Mapping[str, object]) -> bool:
    """Whether calling again at once with the same arguments can get past the refusal. Only a step
    bound to no evidence does so, since it has nothing to rediscover.
    """
    failure = parse_tool_failure(payload)
    return (
        failure.code in REPOST_RECOVERS_CODES
        and classify_refusal(failure) is Disposition.REDISCOVER
    )


def _named_delay(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    seconds = float(value)
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def candidates_of(failure: ToolFailure) -> JsonValue:
    if "candidates" in failure.fix:
        return failure.fix["candidates"]
    return cast(JsonValue, failure.fix) if failure.fix else None
