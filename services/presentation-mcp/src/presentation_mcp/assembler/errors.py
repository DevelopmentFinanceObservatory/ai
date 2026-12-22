"""Errors raised by `PlatformAssembler` for apis presentation-surface call failures.

Two classes: a parsed or classified RFC 9457 problem, and the transport
failure that never got a response. `assembler/client.py`'s `request()` raises one of
these on every non-2xx or unreachable call; its callers translate them into
the `Refusal` the `Assembler` Protocol returns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from common.apis.v2_problem import Action


class PlatformError(Exception):
    """An apis service presentation call failed with a parsed or classified RFC 9457 problem.

    `code` is only ever read off the wire, so an unmapped code and a body
    that never parsed as a problem document (both leave `code` as `None`)
    stay distinguishable from one another. `cause_code` is the problem's `cause.code`,
    why a refusal fired beneath its `code`, `None` on a refusal with no cause.
    `limit_name` is the limit a `resource_exhausted` refusal names, the problem
    body's `limit_name` member. `retry_mode` is the body's `retry_mode` member, what
    the platform says a caller does with this occurrence, `None` from a platform
    that states none. `ceiling_kind`, `cap` and `count` are the members of an
    `over_ceiling` problem, naming the unit the limit counts, the limit in that
    unit and the size that went over it. All are `None` on any other problem. `action` is
    what a `/v2` problem says to do next, `None` for any other failure, and
    `retry_after_s` the wait it names. `pointer` is the body member a problem is about and
    `parameter` the query parameter or header, which a `/v2` problem names in place of a
    pointer. `validator` is the strong entity tag a problem about a stored component states,
    in `ETag` or its `current` member: the component is stored whatever the problem says,
    and an owner's change to it can send the tag as `If-Match`.
    """

    def __init__(
        self,
        *,
        status: int | None,
        code: str | None,
        retryable: bool,
        detail: str | None = None,
        pointer: str | None = None,
        parameter: str | None = None,
        alternatives: Sequence[Mapping[str, Any]] | None = None,
        issues: Sequence[Mapping[str, Any]] | None = None,
        constraint_id: str | None = None,
        truncated: bool = False,
        trace_id: str | None = None,
        cause_code: str | None = None,
        limit_name: str | None = None,
        retry_mode: str | None = None,
        ceiling_kind: str | None = None,
        cap: int | None = None,
        count: int | None = None,
        action: Action | None = None,
        retry_after_s: float | None = None,
        validator: str | None = None,
    ) -> None:
        self.status = status
        self.code = code
        self.retryable = retryable
        self.detail = detail
        self.pointer = pointer
        self.parameter = parameter
        self.alternatives = alternatives
        self.issues = issues
        self.constraint_id = constraint_id
        self.truncated = truncated
        self.trace_id = trace_id
        self.cause_code = cause_code
        self.limit_name = limit_name
        self.retry_mode = retry_mode
        self.ceiling_kind = ceiling_kind
        self.cap = cap
        self.count = count
        self.action = action
        self.retry_after_s = retry_after_s
        self.validator = validator
        super().__init__(f"platform call failed: status={status} code={code}")


class PlatformTransportError(PlatformError):
    """Raised when a call never got a response, e.g. a connection error or a
    read timeout. `status` and `code` stay `None`.
    """

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=None, retryable=True, detail=detail)
