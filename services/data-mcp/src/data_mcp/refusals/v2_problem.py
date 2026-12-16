"""The refusal of a failed dfo-apis `/v2` call, read from its RFC 9457 problem.

A `/v2` problem states a `code` and an `action` (`retry`, `fix` or `stop`) and no
`retryable` member, so `UpstreamClient` leaves its code unset (`problem_of` reads it off
the body). `refusal_for_v2_error` relays the problem as a v1 problem of the same code, so
a code `UPSTREAM_CODE_MAP` maps reaches its typed factory (`from_upstream_error`): a
`facet_not_available` keeps its issues and remedy, a `too_many_rows` refuses
`over_ceiling`. The problem's `action` is the relayed `retryable`, so an unmapped code
refuses `upstream_error` with a wait exactly when the action is `retry`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from typing import Any

from common.apis.errors import absent_route_group, route_group_absent_detail

from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error
from data_mcp.upstream.errors import UpstreamError, UpstreamTransportError

logger = logging.getLogger(__name__)

# A `/v2` problem's `action`: retry the same request, fix it, or stop.
ACTIONS = frozenset({"retry", "fix", "stop"})
# The members of a `/v2` problem `UpstreamError` names itself; the rest are extensions.
_NAMED_MEMBERS = frozenset(
    {"type", "status", "code", "title", "detail", "action", "retry_after", "trace_id"}
)


def problem_of(exc: UpstreamError) -> dict[str, Any] | None:
    """The `/v2` problem `exc` answered: a JSON object with a string `code` and an
    `action`, `None` for a transport error or any other body."""
    if isinstance(exc, UpstreamTransportError):
        return None
    try:
        problem = json.loads(exc.body)
    except ValueError:
        return None
    if not isinstance(problem, dict) or not isinstance(problem.get("code"), str):
        return None
    return problem if problem.get("action") in ACTIONS else None


def relayed(
    problem: Mapping[str, Any],
    *,
    status: int | None,
    exc: UpstreamError | None = None,
    pointer_of: Callable[[str], str] | None = None,
) -> UpstreamError:
    """`problem`, answered with `status` by the call that failed with `exc` (`None` for
    a problem a failed job states), as the v1 `UpstreamError` of the same code. Its
    `pointer` is rebased by `pointer_of` when one is given, and its `cause`, a sub-code,
    becomes `{"code": cause}` as a v1 refusal states it."""
    extensions = {k: v for k, v in problem.items() if k not in _NAMED_MEMBERS}
    if pointer_of is not None and isinstance(pointer := extensions.get("pointer"), str):
        extensions["pointer"] = pointer_of(pointer)
    if isinstance(cause := extensions.get("cause"), str):
        extensions["cause"] = {"code": cause}
    retry_after = problem.get("retry_after")
    title, detail, trace_id = problem.get("title"), problem.get("detail"), problem.get("trace_id")
    return UpstreamError(
        status=status,
        code=str(problem["code"]),
        title=title if isinstance(title, str) else None,
        detail=detail if isinstance(detail, str) else None,
        retryable=problem.get("action") == "retry",
        trace_id=trace_id
        if isinstance(trace_id, str)
        else (exc.trace_id if exc is not None else None),
        capability_version=exc.capability_version if exc is not None else None,
        body=exc.body if exc is not None else json.dumps(dict(problem)).encode(),
        extensions=extensions,
        retry_after_s=float(retry_after)
        if isinstance(retry_after, int | float) and not isinstance(retry_after, bool)
        else (exc.retry_after_s if exc is not None else None),
    )


def refusal_for_v2_error(
    exc: UpstreamError,
    *,
    tool: str,
    route: tuple[str, str] | None = None,
    pointer_of: Callable[[str], str] | None = None,
) -> ToolRefusal:
    """`tool`'s refusal of a failed `/v2` call to `route`, its method and path template,
    when it is one whose group dfo-apis may leave unmounted: a 404 that says dfo-apis
    does not mount the route's group (`absent_route_group`) as
    `capability_unavailable` naming the setting, logged as an error, since no retry
    mends a deployment that is the wrong one; a `/v2` problem refused as the v1 problem
    of the same code (`relayed`); and any other failure as `from_upstream_error`
    refuses it."""
    problem = problem_of(exc)
    code = problem["code"] if problem is not None else exc.code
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
    return from_upstream_error(
        relayed(problem, status=exc.status, exc=exc, pointer_of=pointer_of), tool=tool
    )


def refusal_for_v2_problem(
    problem: Mapping[str, Any], *, status: int | None, tool: str
) -> ToolRefusal:
    """`tool`'s refusal of `problem`, a `/v2` problem a failed job states with its own
    `status`, as `refusal_for_v2_error` refuses an answered one."""
    return from_upstream_error(relayed(problem, status=status), tool=tool)
