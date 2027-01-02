"""Errors raised by `UpstreamClient` for apis call failures."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, override

from common.apis.errors import ApisCallError
from common.apis.v2_problem import Action, V2Problem, read_v2_problem
from common.mcp.refusal import relayed_problem


class UpstreamError(ApisCallError):
    """An apis call failed with a parsed or classified RFC 9457 problem.

    A response without a parseable problem body has `status` alone, and a call that never landed has
    neither `status` nor `code`. `code` is only ever read off the wire, which keeps an unmapped code
    and an absent one apart.
    """

    def __init__(
        self,
        *,
        status: int | None,
        code: str | None,
        title: str | None = None,
        detail: str | None = None,
        retryable: bool = False,
        trace_id: str | None = None,
        body: bytes = b"",
        extensions: Mapping[str, Any] | None = None,
        retry_after_s: float | None = None,
        action: Action | None = None,
    ) -> None:
        self.status = status
        self.code = code
        self.title = title
        self.detail = detail
        self.retryable = retryable
        self.trace_id = trace_id
        self.body = body
        self.extensions: dict[str, Any] = dict(extensions or {})
        # Only a `/v2` problem's refusal reads the `Retry-After`. Every other derives its wait from
        # the two fields below.
        self.retry_after_s = retry_after_s
        # `None` for any failure but a `/v2` problem.
        self.action = action
        # Filled in by the retry loop.
        self.attempts = 1
        self.elapsed_s = 0.0
        super().__init__(f"upstream call failed: status={status} code={code} title={title}")

    @property
    @override
    def problem(self) -> V2Problem | None:
        return read_v2_problem(self.body, status=self.status)


# The members `UpstreamError` names itself. The rest are extensions.
_NAMED_V2_MEMBERS = frozenset(
    {"type", "status", "code", "title", "detail", "action", "retry_after", "trace_id"}
)


def v2_upstream_error(
    problem: V2Problem, *, body: bytes, pointer: str | None = None
) -> UpstreamError:
    """`cause`, a sub-code, becomes `{"code": cause}`, and `pointer` stands in for the problem's
    when given. The text is fenced, and a refused credential's action is `stop`.
    """
    problem = relayed_problem(problem)
    extensions = {k: v for k, v in problem.document.items() if k not in _NAMED_V2_MEMBERS}
    if "alternatives" in extensions:
        extensions["alternatives"] = list(problem.alternatives)
    if pointer is not None:
        extensions["pointer"] = pointer
    if problem.cause is not None:
        extensions["cause"] = {"code": problem.cause}
    return UpstreamError(
        status=problem.status,
        code=problem.code,
        title=problem.title,
        detail=problem.detail,
        retryable=problem.retryable,
        trace_id=problem.trace_id,
        body=body,
        extensions=extensions,
        retry_after_s=problem.retry_after_s,
        action=problem.action,
    )


class UpstreamTransportError(UpstreamError):
    """A call that never got a response. `status` and `code` stay `None`."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=None, detail=detail, retryable=True)


class UpstreamAuthUnavailable(UpstreamTransportError):  # noqa: N818 -- a kind of transport error, named for its cause
    """The auth provider could not mint an ID token, so nothing was sent. Catch it before
    `UpstreamTransportError` to tell "never sent" from "sent but unanswered".
    """


class UpstreamNotConfigured(UpstreamError):  # noqa: N818 -- a configuration state, not a failed call
    """This deployment has neither a principal nor an ID token for the call, so nothing was sent. No
    retry mends it. `detail` reaches the caller and names no setting.
    """

    def __init__(self) -> None:
        super().__init__(
            status=None,
            code=None,
            detail="this deployment is not set up to look up names and places at dfo-apis",
            retryable=False,
        )


class UpstreamSurfaceUnavailable(UpstreamError):  # noqa: N818 -- named for the probe's verdict, not a generic "Error"
    """The surface probe confirmed that apis has not mounted `prefix`, which answers `not_found` on
    every path as a genuine "no such id" does.

    `code` is synthesised rather than read off the wire.
    """

    def __init__(
        self,
        *,
        prefix: str,
        probe_path: str,
        trace_id: str | None = None,
        attempts: int = 1,
        elapsed_s: float = 0.0,
    ) -> None:
        self.prefix = prefix
        super().__init__(
            status=404,
            code="surface_unavailable",
            title="Upstream surface unavailable",
            detail=(
                f"GET {probe_path} answered 404 as well, so dfo-apis has "
                f"not mounted the surface at {prefix}. The id in the original "
                "request may well exist once the surface is deployed."
            ),
            retryable=False,
            trace_id=trace_id,
        )
        self.attempts = attempts
        self.elapsed_s = elapsed_s
