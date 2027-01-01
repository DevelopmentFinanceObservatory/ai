"""The code and retry mode a stream-fatal `error` frame states. The turn's record must close on the
code of the frame the client got.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.mcp.refusal import RetryMode

from harness.pipeline.execution.classify import internal_fault
from harness.wire.base import ErrorCode


def stated_refusal(refusal: Mapping[str, Any] | None, *, transient: bool) -> Mapping[str, Any]:
    """The refusal an error states. Without one, a transient error reads as no refusal and any other
    as an internal fault.
    """
    return refusal or ({} if transient else internal_fault())


def wire_error(
    refusal: Mapping[str, Any], *, timed_out: bool = False
) -> tuple[ErrorCode, RetryMode]:
    """The code and retry mode of the frame for `refusal`. A timed-out MCP call reads as
    `transient_unavailable` whatever its code. A code the wire grammar does not know is decided
    by its `retry_mode`, so that a do-not-retry refusal tells the user the capability is
    unavailable.
    """
    wire_code = ErrorCode.TRANSIENT_UNAVAILABLE.value if timed_out else refusal.get("code")
    try:
        return ErrorCode(wire_code), RetryMode(refusal.get("retry_mode", RetryMode.DO_NOT_RETRY))
    except ValueError:
        try:
            retry = RetryMode(refusal.get("retry_mode", RetryMode.RETRY_AFTER_DELAY))
        except ValueError:
            retry = RetryMode.RETRY_AFTER_DELAY
        code = (
            ErrorCode.TRANSIENT_UNAVAILABLE
            if retry is RetryMode.RETRY_AFTER_DELAY
            else ErrorCode.CAPABILITY_UNAVAILABLE
        )
        return code, retry


def recorded_code(error: Mapping[str, Any]) -> ErrorCode:
    """The code of the frame for a turn closed on `error`, the record `harness.turn.loop.failure`
    writes on the cursor.
    """
    if error.get("timeout_tool") is not None:
        return ErrorCode.TRANSIENT_UNAVAILABLE
    refusal = stated_refusal(error.get("refusal"), transient=bool(error.get("transient")))
    return wire_error(refusal)[0]
