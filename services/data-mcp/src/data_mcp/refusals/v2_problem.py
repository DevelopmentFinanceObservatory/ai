"""The refusal of a failed dfo-apis `/v2` call, read from its RFC 9457 problem
(`common.apis.v2_problem`).

`refusal_for_v2_error` relays the problem as a v1 problem of the same code
(`upstream.errors.v2_upstream_error`), so a code `UPSTREAM_CODE_MAP` maps reaches its typed
factory (`from_upstream_error`): a `facet_not_available` keeps its issues and remedy, a
`too_many_rows` refuses `over_ceiling`. An unmapped code refuses `upstream_error`. The
problem's `action` sets the retry mode of either and the wait comes with `retry` alone.
A `derive_step_invalid` relays under its `cause`, the derive step's own reason (such as
`quotient_of_zero_denominator`), which the refusal tables and their readers key on. A cause
`DERIVE_CAUSES` does not hold relays under `derive_step_invalid` itself, which they know.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import replace

from common.apis.errors import absent_route_group, route_group_absent_detail
from common.apis.v2_problem import V2Problem

from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error
from data_mcp.upstream.errors import UpstreamError, v2_upstream_error

logger = logging.getLogger(__name__)

# The code under which `/v2` derive refuses a step, its reason in `cause`.
DERIVE_STEP_INVALID = "derive_step_invalid"

# The causes the `/v2` problem registry lists for `derive_step_invalid`.
DERIVE_CAUSES = frozenset(
    {
        "breakdown_label_ambiguous",
        "compare_no_key_matched",
        "comparison_periods_disjoint",
        "composed_unit_sum_unsupported",
        "coverage_insufficient",
        "cross_frame_facet_mismatch",
        "cross_frame_unit_mismatch",
        "cross_frame_unit_unbound",
        "derived_input_ordinal",
        "derived_input_unusable",
        "facet_heterogeneous",
        "filter_predicate_type_mismatch",
        "filter_unit_conversion_unsupported",
        "growth_gap_year",
        "join_no_common_key_columns",
        "join_output_collision",
        "left_out_group_without_members",
        "left_out_member_absent",
        "left_out_member_held",
        "mixed_time_grain",
        "non_finite_result",
        "operation_uncovered",
        "period_ends_before_it_starts",
        "place_levels_mixed",
        "quotient_of_no_key_matched",
        "quotient_of_side_unit_unsupported",
        "quotient_of_zero_denominator",
        "role_ambiguous",
        "rolling_anchor_unresolved",
        "rolling_grain_unsupported",
        "rolling_populations_differ",
        "series_counted_twice",
        "several_members",
        "share_of_grain_mismatch",
        "share_of_itself",
        "share_of_key_unknown",
        "share_of_key_unmatched",
        "share_of_zero_denominator",
        "share_part_outside",
        "stat_var_unresolved",
        "stock_added_over_years",
        "sum_of_no_key_matched",
        "unit_heterogeneous",
    }
)


def problem_of(exc: UpstreamError) -> V2Problem | None:
    """The `/v2` problem `exc` answered, `None` for a transport error or any other body."""
    return exc.problem


def relayed(
    problem: V2Problem,
    *,
    exc: UpstreamError | None = None,
    pointer_of: Callable[[str], str] | None = None,
) -> UpstreamError:
    """`problem`, answered by the call that failed with `exc` (`None` for a problem a
    failed job states), as the v1 `UpstreamError` of the same code (`v2_upstream_error`).
    A `derive_step_invalid` that names a cause of `DERIVE_CAUSES` relays under that cause as
    its code. Its `pointer` is rebased by `pointer_of` when one is given; a `parameter` is a query
    parameter or header and stays as stated. A trace id and a wait the document leaves out
    are `exc`'s."""
    if problem.code == DERIVE_STEP_INVALID and problem.cause in DERIVE_CAUSES:
        problem = replace(problem, code=problem.cause, cause=None)
    rebased = (
        pointer_of(problem.pointer)
        if pointer_of is not None and problem.pointer is not None
        else None
    )
    error = v2_upstream_error(
        problem,
        body=exc.body if exc is not None else json.dumps(dict(problem.document)).encode(),
        pointer=rebased,
    )
    if exc is not None:
        error.trace_id = error.trace_id or exc.trace_id
        error.capability_version = exc.capability_version
        if error.retry_after_s is None:
            error.retry_after_s = exc.retry_after_s
    return error


def refusal_for_v2_error(
    exc: UpstreamError,
    *,
    tool: str,
    route: tuple[str, str] | None = None,
    pointer_of: Callable[[str], str] | None = None,
) -> ToolRefusal:
    """`tool`'s refusal of a failed `/v2` call.

    `route` is the call's method and path template, given when dfo-apis may leave the
    route's group unmounted. A 404 saying the group is not mounted
    (`absent_route_group`) refuses as `capability_unavailable` naming the setting and
    logs an error, since no retry mends a misconfigured deployment. A `/v2` problem
    refuses as the v1 problem of the same code (`relayed`). Any other failure refuses
    as `from_upstream_error` does."""
    problem = problem_of(exc)
    code = problem.code if problem is not None else exc.code
    if (
        route is not None
        and (setting := absent_route_group(*route, status=exc.status, code=code)) is not None
    ):
        detail = route_group_absent_detail(*route, setting)
        logger.error("%s", detail)
        return ToolRefusal.capability_unavailable(
            detail=detail, trace_id=exc.trace_id, capability_version=exc.capability_version
        )
    if problem is None:
        return from_upstream_error(exc, tool=tool)
    return from_upstream_error(relayed(problem, exc=exc, pointer_of=pointer_of), tool=tool)


def refusal_for_v2_problem(problem: V2Problem, *, tool: str) -> ToolRefusal:
    """`tool`'s refusal of `problem`, a `/v2` problem a failed job states with its own
    `status`, as `refusal_for_v2_error` refuses an answered one."""
    return from_upstream_error(relayed(problem), tool=tool)
