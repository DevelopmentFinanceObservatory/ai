"""Errors of the platform client's calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from common.apis.v2_problem import Action


class PlatformError(Exception):
    """A presentation call failed.

    `code` is only read off the wire, so it is `None` for a body that is no problem document.
    `validator` is the entity tag a problem about a stored component states: the component is stored
    whatever the problem says, and its owner can send the tag as `If-Match`.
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
        alternatives: Sequence[Mapping[str, Any]] = (),
        trace_id: str | None = None,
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
        self.trace_id = trace_id
        self.action = action
        self.retry_after_s = retry_after_s
        self.validator = validator
        super().__init__(f"platform call failed: status={status} code={code}")


class PlatformTransportError(PlatformError):
    """A call never got a response, so `status` and `code` are `None`."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=None, retryable=True, detail=detail)
