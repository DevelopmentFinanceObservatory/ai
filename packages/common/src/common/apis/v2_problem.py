"""The problem document of a dfo-apis `/v2` route, read once for every client.

A `/v2` problem states its `type`, `status`, `code` and `action` (`retry`, `fix` or
`stop`), where an earlier apis problem states a boolean `retryable`, which is what tells the
two apart. Its `code` is a row of the contract's problem registry, `cause` a sub-code
string, `params` the values it names, `pointer` the body member and `parameter` the query
parameter or header it is about, and `next` the requests it offers as the way on. Every client that calls `/v2` reads a refused call through
`read_v2_problem`, or `v2_problem` for a problem another document states, such as a failed
job's.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

type Action = Literal["retry", "fix", "stop"]

_ACTIONS = frozenset({"retry", "fix", "stop"})


@dataclass(frozen=True, kw_only=True)
class V2Problem:
    """One `/v2` problem. A member the document leaves out, or states in another form than
    the contract's, is `None` or empty. `document` is the whole object as answered."""

    code: str
    action: Action
    status: int | None = None
    title: str | None = None
    detail: str | None = None
    # The JSON pointer of the body member the problem is about.
    pointer: str | None = None
    # The query parameter or header the problem is about, such as `view` or `rebuild`.
    parameter: str | None = None
    cause: str | None = None
    # The values the problem names, such as `rows_estimated` and `cap` under
    # `unauthenticated` with cause `build_over_anonymous_cap`.
    params: Mapping[str, Any] = field(default_factory=dict)
    retry_after_s: float | None = None
    trace_id: str | None = None
    # On a 422 only: the other things dfo-apis could serve, each with its `relation` and
    # `label`, and its ready `edit`, `ask` or `dataset`.
    alternatives: tuple[dict[str, Any], ...] = ()
    # The requests that go on from here, each a `method`, an `href` and, where the request
    # has one ready, a `body`.
    next: tuple[dict[str, Any], ...] = ()
    document: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @property
    def retryable(self) -> bool:
        """Whether the same request may pass later."""
        return self.action == "retry"


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _objects(value: object) -> tuple[dict[str, Any], ...]:
    entries = value if isinstance(value, list) else []
    return tuple(dict(entry) for entry in entries if isinstance(entry, Mapping))


def _seconds(value: object) -> float | None:
    """A `retry_after` member or a `Retry-After` header in delay-seconds."""
    if isinstance(value, str):
        return float(value) if value.strip().isdigit() else None
    if isinstance(value, int | float) and not isinstance(value, bool) and value >= 0:
        return float(value)
    return None


def v2_problem(
    document: object, *, status: int | None = None, retry_after: str | None = None
) -> V2Problem | None:
    """`document` as a `/v2` problem, `None` for anything else, a document missing one of
    `type`, `status`, `code` and `action` included.

    Args:
        document: The decoded JSON value.
        status: The response's status, the document's own `status` when omitted.
        retry_after: The response's `Retry-After`, read when the document states no
            `retry_after`.
    """
    if not isinstance(document, Mapping) or "retryable" in document:
        return None
    code, action = _text(document.get("code")), document.get("action")
    if code is None or not isinstance(action, str) or action not in _ACTIONS:
        return None
    stated = document.get("status")
    if _text(document.get("type")) is None or type(stated) is not int:
        return None
    params = document.get("params")
    wait = _seconds(document.get("retry_after"))
    return V2Problem(
        code=code,
        action=cast("Action", action),
        status=status if status is not None else stated,
        title=_text(document.get("title")),
        detail=_text(document.get("detail")),
        pointer=_text(document.get("pointer")),
        parameter=_text(document.get("parameter")),
        cause=_text(document.get("cause")),
        params=dict(params) if isinstance(params, Mapping) else {},
        retry_after_s=wait if wait is not None else _seconds(retry_after),
        trace_id=_text(document.get("trace_id")),
        alternatives=_objects(document.get("alternatives")),
        next=_objects(document.get("next")),
        document=document,
    )


def read_v2_problem(
    body: bytes, *, status: int | None = None, retry_after: str | None = None
) -> V2Problem | None:
    """The `/v2` problem a response `body` holds (`v2_problem`), whatever its media type;
    `None` for an earlier apis problem, a proxy's answer and a body that is not JSON."""
    try:
        document = json.loads(body)
    except ValueError:
        return None
    return v2_problem(document, status=status, retry_after=retry_after)
