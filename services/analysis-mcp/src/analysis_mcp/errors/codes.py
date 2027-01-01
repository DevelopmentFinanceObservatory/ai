"""The refusal codes of the analysis tools and the retry mode each one carries."""

from __future__ import annotations

from enum import StrEnum

from common.mcp.refusal import RetryMode


class ToolErrorCode(StrEnum):
    """The refusal codes, each mapped to exactly one `RetryMode`."""

    OP_SPEC_INVALID = "op_spec_invalid"
    STAT_VAR_UNRESOLVED = "stat_var_unresolved"
    ROLE_AMBIGUOUS = "role_ambiguous"
    OPERATION_UNCOVERED = "operation_uncovered"
    FRAME_TOO_LARGE = "frame_too_large"
    CALCULATION_TOO_LONG = "calculation_too_long"
    UNIT_HETEROGENEOUS = "unit_heterogeneous"
    FACET_HETEROGENEOUS = "facet_heterogeneous"
    COVERAGE_INSUFFICIENT = "coverage_insufficient"
    NON_FINITE_RESULT = "non_finite_result"
    FRAME_NOT_HELD = "frame_not_held"
    FRAME_EXPIRED = "frame_expired"
    FRAME_REF_INCOMPLETE = "frame_ref_incomplete"
    MIXED_TIME_GRAIN = "mixed_time_grain"
    FRAME_INTEGRITY_FAILED = "frame_integrity_failed"
    COMPARISON_PERIODS_DISJOINT = "comparison_periods_disjoint"
    GROWTH_GAP_YEAR = "growth_gap_year"
    PERIOD_ENDS_BEFORE_IT_STARTS = "period_ends_before_it_starts"
    # The figure would count amounts twice, or be a share of a total without the part.
    SERIES_COUNTED_TWICE = "series_counted_twice"
    STOCK_ADDED_OVER_YEARS = "stock_added_over_years"
    SHARE_OF_ITSELF = "share_of_itself"
    SHARE_PART_OUTSIDE = "share_part_outside"
    CROSS_FRAME_UNIT_MISMATCH = "cross_frame_unit_mismatch"
    CROSS_FRAME_UNIT_UNBOUND = "cross_frame_unit_unbound"
    CROSS_FRAME_FACET_MISMATCH = "cross_frame_facet_mismatch"
    SHARE_OF_GRAIN_MISMATCH = "share_of_grain_mismatch"
    FILTER_PREDICATE_TYPE_MISMATCH = "filter_predicate_type_mismatch"
    FILTER_UNIT_CONVERSION_UNSUPPORTED = "filter_unit_conversion_unsupported"
    SHARE_OF_ZERO_DENOMINATOR = "share_of_zero_denominator"
    SHARE_OF_KEY_UNKNOWN = "share_of_key_unknown"
    SHARE_OF_KEY_UNMATCHED = "share_of_key_unmatched"
    QUOTIENT_OF_ZERO_DENOMINATOR = "quotient_of_zero_denominator"
    QUOTIENT_OF_NO_KEY_MATCHED = "quotient_of_no_key_matched"
    COMPARE_NO_KEY_MATCHED = "compare_no_key_matched"
    SUM_OF_NO_KEY_MATCHED = "sum_of_no_key_matched"
    QUOTIENT_OF_SIDE_UNIT_UNSUPPORTED = "quotient_of_side_unit_unsupported"
    COMPOSED_UNIT_SUM_UNSUPPORTED = "composed_unit_sum_unsupported"
    JOIN_OUTPUT_COLLISION = "join_output_collision"
    JOIN_NO_COMMON_KEY_COLUMNS = "join_no_common_key_columns"
    DERIVED_INPUT_UNUSABLE = "derived_input_unusable"
    DERIVED_INPUT_UNRECOVERABLE = "derived_input_unrecoverable"
    DERIVED_INPUT_ORDINAL = "derived_input_ordinal"
    PLACE_LEVELS_MIXED = "place_levels_mixed"
    LEFT_OUT_MEMBER_ABSENT = "left_out_member_absent"
    LEFT_OUT_GROUP_WITHOUT_MEMBERS = "left_out_group_without_members"
    LEFT_OUT_MEMBER_HELD = "left_out_member_held"
    BREAKDOWN_LABEL_AMBIGUOUS = "breakdown_label_ambiguous"
    SEVERAL_MEMBERS = "several_members"
    ROLLING_ANCHOR_UNRESOLVED = "rolling_anchor_unresolved"
    ROLLING_GRAIN_UNSUPPORTED = "rolling_grain_unsupported"
    ROLLING_POPULATIONS_DIFFER = "rolling_populations_differ"
    ROLLING_REANCHOR_UNAVAILABLE = "rolling_reanchor_unavailable"
    SERVICE_UNAVAILABLE = "service_unavailable"
    ALLOWANCE_EXHAUSTED = "allowance_exhausted"
    RENDERING_NOT_RECORDED = "rendering_not_recorded"
    DERIVED_DATASET_UNAVAILABLE = "derived_dataset_unavailable"
    # dfo-apis no longer serves the version a frame was read from: its file aged out, a
    # corrected version replaced it, or its publisher withdrew it.
    VERSION_EXPIRED = "version_expired"
    VERSION_REPLACED = "version_replaced"
    VERSION_WITHDRAWN = "version_withdrawn"
    UPSTREAM_ERROR = "upstream_error"
    INTERNAL_ERROR = "internal_error"


# `do_not_retry` codes share one shape: nothing about the call's arguments
# was wrong, so retrying unchanged reaches the identical failure.
# `non_finite_result`/`internal_error`: no specific argument to change.
# `mixed_time_grain`: the frame `frame_ref` names is fixed between calls.
# `derived_input_unrecoverable`: a derived input whose root dfo-apis does not
# hold, so only a fresh run from the source data fixes it.
# `frame_integrity_failed`: a corrupted or tampered stored object, so the
# identical frame_ref reaches the identical bytes.
# `rolling_grain_unsupported`: the root frames' periods are fixed between calls.
# `derived_input_ordinal` is `correct_and_retry`: `growth` retries with
# `change="absolute"` over the identical frame_ref, `rank` retries over the
# frame_ref the per-period rank read, and `share_of` and `quotient_of` retry
# with a frame_ref that is not a per-period rank's own output. A different
# input fixes it, as for `derived_input_unusable`.
# `allowance_exhausted`: the day's allowance starts again at the next UTC midnight, which no
# caller waits for.
# `service_unavailable` is `retry_after_delay`: the identical call succeeds
# once the wait it names has passed.
# Every other code names something a caller can change (a different
# frame_ref, a supported aggregation, a narrower group_by, a unit pin).
# `RetryMode.REFRESH_THEN_RETRY` (the data the call read changed upstream: find
# it again, then retry) has no entry here; only a runner refusal takes it
# (`analysis_mcp.runner.legacy.client._FIXED_MODES`).
RETRY_MODE_BY_CODE: dict[ToolErrorCode, RetryMode] = {
    ToolErrorCode.OP_SPEC_INVALID: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.STAT_VAR_UNRESOLVED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.ROLE_AMBIGUOUS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.OPERATION_UNCOVERED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.FRAME_TOO_LARGE: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.CALCULATION_TOO_LONG: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.UNIT_HETEROGENEOUS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.FACET_HETEROGENEOUS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.COVERAGE_INSUFFICIENT: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.NON_FINITE_RESULT: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.FRAME_NOT_HELD: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.FRAME_EXPIRED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.FRAME_REF_INCOMPLETE: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.MIXED_TIME_GRAIN: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.FRAME_INTEGRITY_FAILED: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.COMPARISON_PERIODS_DISJOINT: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.GROWTH_GAP_YEAR: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.PERIOD_ENDS_BEFORE_IT_STARTS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SERIES_COUNTED_TWICE: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.STOCK_ADDED_OVER_YEARS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SHARE_OF_ITSELF: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SHARE_PART_OUTSIDE: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.CROSS_FRAME_UNIT_MISMATCH: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.CROSS_FRAME_UNIT_UNBOUND: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.CROSS_FRAME_FACET_MISMATCH: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SHARE_OF_GRAIN_MISMATCH: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.FILTER_PREDICATE_TYPE_MISMATCH: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.FILTER_UNIT_CONVERSION_UNSUPPORTED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SHARE_OF_ZERO_DENOMINATOR: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SHARE_OF_KEY_UNKNOWN: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SHARE_OF_KEY_UNMATCHED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.QUOTIENT_OF_ZERO_DENOMINATOR: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.QUOTIENT_OF_NO_KEY_MATCHED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.COMPARE_NO_KEY_MATCHED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SUM_OF_NO_KEY_MATCHED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.QUOTIENT_OF_SIDE_UNIT_UNSUPPORTED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.COMPOSED_UNIT_SUM_UNSUPPORTED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.JOIN_OUTPUT_COLLISION: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.JOIN_NO_COMMON_KEY_COLUMNS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.DERIVED_INPUT_UNUSABLE: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.DERIVED_INPUT_UNRECOVERABLE: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.DERIVED_INPUT_ORDINAL: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.PLACE_LEVELS_MIXED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.LEFT_OUT_MEMBER_ABSENT: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.LEFT_OUT_GROUP_WITHOUT_MEMBERS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.LEFT_OUT_MEMBER_HELD: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.BREAKDOWN_LABEL_AMBIGUOUS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SEVERAL_MEMBERS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.ROLLING_ANCHOR_UNRESOLVED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.ROLLING_GRAIN_UNSUPPORTED: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.ROLLING_POPULATIONS_DIFFER: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.ROLLING_REANCHOR_UNAVAILABLE: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SERVICE_UNAVAILABLE: RetryMode.RETRY_AFTER_DELAY,
    ToolErrorCode.ALLOWANCE_EXHAUSTED: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.RENDERING_NOT_RECORDED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.DERIVED_DATASET_UNAVAILABLE: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.VERSION_EXPIRED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.VERSION_REPLACED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.VERSION_WITHDRAWN: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.UPSTREAM_ERROR: RetryMode.RETRY_AFTER_DELAY,
    ToolErrorCode.INTERNAL_ERROR: RetryMode.DO_NOT_RETRY,
}
if set(RETRY_MODE_BY_CODE) != set(ToolErrorCode):
    # A `raise`, since `python -O` strips asserts and this import-time guard
    # holds under `-O`.
    raise AssertionError("every ToolErrorCode needs exactly one RETRY_MODE_BY_CODE entry")
