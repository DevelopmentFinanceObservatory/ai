"""Tool-facing refusal grammar, following `data_mcp.refusals.refusal`'s shape: a
`StrEnum` code, the shared `common.mcp.refusal.RetryMode`, a frozen kw-only `ToolRefusal`
with one classmethod factory per refusal this service words, and `to_tool_result` to render
one.

dfo-apis computes every verb and refuses a calculation with a cause of its own.
`analysis_mcp.derive.refusals` turns that cause into the `code`, `message` and `fix` here,
and a code or cause it does not know refuses `upstream_error` naming it in `upstream_code`.
The factories below are the refusals this service raises before a calculation is sent, or
words in the terms of its tools.

- `role_ambiguous` for a `place_level` whose column the call's keys did not settle:
  `fix["available"]` lists the frame's `{role}_type` columns, and `fix["retry_without"]` the
  argument to leave out, since sending it again repeats the refused step.
- `cross_frame_unit_mismatch` for a share whose sides have two units: `fix["operation"]` is
  `quotient`, the form that divides across units.
- `frame_not_held` for a pair the store and dfo-apis hold nothing under, and
  `frame_ref_incomplete` for an id other than a `spec_` one given with no `content_version`.
- `frame_integrity_failed` for a stored object that is not what was written. The same
  reference reaches the same object, so the fix is a fresh result.
- `place_levels_mixed` for a frame whose places share no level of
  `dfo_analysis_engine.vocabulary.place_type.PLACE_LEVELS`, or that pools a flow side's totals
  with its members. `fix["place_level"]` names a level some of the places sit at.
- `rolling_anchor_unresolved` for a relative year over data whose latest year is not
  established. It asks for fixed years.
- `rendering_not_recorded` for a frame fetched with an option no calculation reads.
- `service_unavailable` while an input is still building (`analysis_pending`) or when the frame
  store fails a read (`frame_store_unavailable`). The same call succeeds after the wait named.
- `allowance_exhausted` when the caller's allowance for the UTC day is used up.
- `internal_error` from the registration-site catch-all (`server.py`), for an exception no
  code anticipated.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from common.apis.v2_problem import Action
from common.mcp.allowance import allowance_spent
from common.mcp.echoed_text import truncate_value
from common.mcp.refusal import (
    RETRY_MODE_BY_ACTION,
    SERVICE_FAILURE,
    RefusalEnvelope,
    RetryMode,
    internal_error_message,
    is_upstream_error_without_wait,
)
from common.mcp.refusal_result import refusal_result
from fastmcp.tools import ToolResult

from analysis_mcp.errors.codes import RETRY_MODE_BY_CODE, ToolErrorCode


@dataclass(frozen=True, kw_only=True)
class ToolRefusal:
    """A tool's structured refusal, built by one of its typed factories, or passed
    through from dfo-apis, whose refusal keeps its own `code`, which may be one this
    module does not define, and the retry mode its problem document states
    (`runner_retry_mode`)."""

    code: ToolErrorCode | str
    message: str
    fix: dict[str, Any]
    retry_after_s: float | None = None
    upstream_code: str | None = None
    runner_retry_mode: RetryMode | None = None

    @property
    def retry_mode(self) -> RetryMode:
        if self.runner_retry_mode is not None:
            return self.runner_retry_mode
        if is_upstream_error_without_wait(self.code, self.retry_after_s):
            # A runner refusal that was not retryable names no delay to wait.
            return RetryMode.DO_NOT_RETRY
        if isinstance(self.code, ToolErrorCode):
            return RETRY_MODE_BY_CODE[self.code]
        # A runner code this module does not define, whose problem document stated
        # no retry mode.
        return RetryMode.DO_NOT_RETRY

    def envelope(self) -> RefusalEnvelope:
        """This refusal's envelope, its code as text."""
        return RefusalEnvelope(
            code=str(self.code),
            retry_mode=self.retry_mode,
            message=self.message,
            fix=self.fix,
            retry_after_s=self.retry_after_s,
            upstream_code=self.upstream_code,
        )

    @classmethod
    def op_spec_invalid(cls, *, detail: str) -> Self:
        return cls(
            code=ToolErrorCode.OP_SPEC_INVALID,
            message=f"The op-spec was invalid: {detail}. Correct it and retry.",
            fix={"detail": detail},
        )

    @classmethod
    def calculation_too_long(cls, *, detail: str, reason: str) -> Self:
        """A calculation past a bound of one derived dataset, named by `reason`
        (`analysis_mcp.derive.compile.Reason`). `detail` says how to shorten it."""
        return cls(
            code=ToolErrorCode.CALCULATION_TOO_LONG,
            message=detail,
            fix={"detail": detail, "reason": reason},
        )

    @classmethod
    def frame_not_held(cls, *, spec_id: str, content_version: str) -> Self:
        """No result held for this pair. Three causes: never registered (call
        get_data, or produce a fresh verb result); fabricated (invented rather
        than copied from a prior tool response; a fabricated pair parses, since
        it need only match the {spec_id, content_version} shape); or aged out of
        the store's retention, by a durable store's bucket lifecycle rule or an
        in-memory store's TTL sweep."""
        return cls(
            code=ToolErrorCode.FRAME_NOT_HELD,
            message=(
                f"No frame has spec_id {spec_id}, content_version {content_version}. Use a "
                "pair a get_data or run_steps result printed, or call get_data again."
            ),
            fix={"spec_id": spec_id, "content_version": content_version},
        )

    @classmethod
    def bare_frames_lost(cls, *, spec_ids: Sequence[str]) -> Self:
        """`frame_not_held` for a call whose frames `spec_ids`, passed without a
        `content_version`, cannot be read at their newest version."""
        named = ", ".join(spec_ids)
        return cls(
            code=ToolErrorCode.FRAME_NOT_HELD,
            message=(
                f"The newest version of {named} cannot be read, and retrying with the same "
                "spec_id reaches the same refusal. Call get_data with the spec_id, or search "
                "for the data again, and retry with the frame_ref it returns."
            ),
            fix={"spec_ids": list(spec_ids)},
        )

    @classmethod
    def frame_ref_incomplete(cls, *, argument: str, spec_id: str) -> Self:
        """The frame argument `argument` names `spec_id`, which is no `spec_` id, with
        no `content_version`. The caller's `spec_id` is echoed capped
        (`echoed_text.truncate_value`)."""
        shown = truncate_value(spec_id)
        return cls(
            code=ToolErrorCode.FRAME_REF_INCOMPLETE,
            message=(
                f"{argument} names {shown!r} without its content_version, and only a "
                "spec_ id is fetched by itself. Pass the full {spec_id, content_version} "
                "pair from the result that made the frame."
            ),
            fix={"argument": argument, "spec_id": shown},
        )

    @classmethod
    def frame_integrity_failed(cls, *, spec_id: str, content_version: str, reason: str) -> Self:
        """The durable store found the stored bytes for this pair don't
        match what was recorded at write time: {reason}. Retrying the
        identical frame_ref reaches the identical corrupted object -- the
        fix is a fresh result under a new reference."""
        return cls(
            code=ToolErrorCode.FRAME_INTEGRITY_FAILED,
            message=(
                f"The stored frame for spec_id={spec_id!r}, content_version={content_version!r} "
                f"failed an integrity check: {reason}. Retrying this reference will not help -- "
                "produce a fresh result and retry with its own reference instead: call get_data "
                "with this spec_id, or re-run the verb call that produced it."
            ),
            fix={"spec_id": spec_id, "content_version": content_version, "reason": reason},
        )

    @classmethod
    def latest_year_unresolved(cls, *, fix: Mapping[str, Any], derived: Sequence[str] = ()) -> Self:
        """`rolling_anchor_unresolved` for a call with no `anchor_key` to resolve and
        retry with. `fix` is the runner's, whose `detail` names the check that failed.
        A year counted from the latest year stands in the call or in the recipe of one
        of its `derived` inputs, which the call computes again."""
        fixed_years = (
            f"State each such year as a fixed year, in this call and in the calls that made "
            f"{', '.join(derived)}, then retry with the frame_ref those return."
            if derived
            else "State the periods as fixed years instead."
        )
        return cls(
            code=ToolErrorCode.ROLLING_ANCHOR_UNRESOLVED,
            message=(
                f"The latest year of the data is not established ({fix.get('detail')}), so "
                f"a year counted from it cannot be worked out. {fixed_years}"
            ),
            fix=dict(fix),
        )

    @classmethod
    def frame_store_unavailable(
        cls,
        *,
        spec_id: str,
        content_version: str,
        retry_after_s: float,
        service: str = "frame-store",
    ) -> Self:
        """`service`, the frame store or dfo-apis, failed a read of the mint record of a
        `get_data` frame, which names the dataset version the runner reads it as."""
        return cls(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message=(
                f"The record of the frame spec_id={spec_id!r}, "
                f"content_version={content_version!r} could not be read just now. Retry "
                f"the same call after {retry_after_s:.1f}s."
            ),
            fix={"service": service, "spec_id": spec_id, "content_version": content_version},
            retry_after_s=retry_after_s,
        )

    @classmethod
    def allowance_exhausted(cls, *, allowance: str | None, wait_s: float | None) -> Self:
        """The caller's `allowance` for the day is used up, and starts again in `wait_s`
        (`common.mcp.allowance.allowance_spent`)."""
        message, fix = allowance_spent(allowance=allowance, wait_s=wait_s)
        return cls(code=ToolErrorCode.ALLOWANCE_EXHAUSTED, message=message, fix=fix)

    @classmethod
    def analysis_pending(cls, *, retry_after_s: float, operations: Sequence[str]) -> Self:
        """The runner answered 202 because a root dataset of the call is still
        building. `operations` are the rebuilds it waits on, none for a call the
        runner is already computing."""
        queued = f" ({len(operations)} rebuild(s) queued)" if operations else ""
        return cls(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message=(
                f"The data this call reads is still being prepared upstream{queued}. "
                f"Retry the same call after {retry_after_s:.1f}s."
            ),
            fix={"service": "dfo-apis", "operations": list(operations)},
            retry_after_s=retry_after_s,
        )

    @classmethod
    def rendering_not_recorded(
        cls, *, spec_id: str, content_version: str, options: Sequence[str]
    ) -> Self:
        """`options` are the mint options of the frame the runner cannot read a root with,
        empty for a frame no mint record states the rendering of."""
        frame = f"The frame spec_id={spec_id!r}, content_version={content_version!r}"
        return cls(
            code=ToolErrorCode.RENDERING_NOT_RECORDED,
            message=(
                f"{frame} was fetched with {', '.join(options)}, which the analysis service "
                "cannot read a frame with. Call get_data for the same data without those "
                "options and retry with that frame_ref."
                if options
                else f"{frame} is no longer held, and no record states how it was fetched, "
                "so it cannot be read again with the same rows. Call get_data for the same "
                "data and retry with that frame_ref."
            ),
            fix={
                "spec_id": spec_id,
                "content_version": content_version,
                "options": list(options),
                "tool": "get_data",
            },
        )

    @classmethod
    def upstream_error(
        cls,
        *,
        upstream_code: str | None,
        detail: str,
        retry_after_s: float | None,
        service_failure: bool,
        fix: Mapping[str, Any] | None = None,
        action: Action | None = None,
    ) -> Self:
        """A runner refusal under a code this module does not define, or a call the
        runner could not answer. `retry_after_s` is `None` when a retry is not
        expected to succeed. `service_failure` is true when the runner itself failed,
        and `fix.kind` then says so (`common.mcp.refusal.SERVICE_FAILURE`). `action` is
        what a `/v2` problem says to do next, which the retry mode and the message's last
        sentence follow."""
        if retry_after_s is not None:
            retry = f"Retry after {retry_after_s:.1f}s."
        elif action == "fix":
            retry = "Correct the request, then call again."
        else:
            retry = "A repeated call is unlikely to succeed unmodified."
        return cls(
            code=ToolErrorCode.UPSTREAM_ERROR,
            message=(
                f"The analysis service refused the call ({upstream_code or 'unclassified'}): "
                f"{detail}. {retry}"
            ),
            fix={
                "detail": detail,
                **(fix or {}),
                **({"kind": SERVICE_FAILURE} if service_failure else {}),
            },
            retry_after_s=retry_after_s,
            upstream_code=upstream_code,
            runner_retry_mode=None if action is None else RETRY_MODE_BY_ACTION[action],
        )

    @classmethod
    def internal_error(cls, *, tool: str) -> Self:
        """The registration-site catch-all's own refusal (see `server.py`'s
        module docstring), for an exception no verb's own typed handling
        anticipated. The exception's text stays in the log
        (`common.mcp.refusal.log_unexpected_error`): it can hold a bucket path or
        a service account, and it gives a retry nothing to act on, which is
        why this code is `do_not_retry`.
        """
        return cls(
            code=ToolErrorCode.INTERNAL_ERROR,
            message=internal_error_message(subject=tool),
            fix={"tool": tool},
        )


def to_tool_result(refusal: ToolRefusal, *, preamble: str | None = None) -> ToolResult:
    """Render `refusal` as the `ToolResult` a tool returns to signal an error.

    `preamble`, when given, is prepended to `refusal.message` in `content`
    -- the mechanism for a partial success: what resolved, followed by why
    the rest didn't. `structured_content` is unaffected either way.

    `content` is `common.mcp.refusal.refusal_text`: `refusal.message`, then a blank
    line, then `code`, `retry_mode`, `fix` and `retry_after_s` when set as one
    line of compact JSON, so a client that renders only `content` still sees
    them. `structured_content` carries `retry_after_s` under the same rule.

    `structured_content` also carries `upstream_code` when set, and `meta` is
    `common.mcp.refusal.refusal_meta` of `code` and `upstream_code`.
    """
    # `structured_content` carries `refusal.message` too: a caller that reads it alone
    # (`harness.pipeline.execution.classify.parse_tool_failure`, reading the raw MCP
    # payload) needs the prose a reader of `content` gets, preamble aside.
    return refusal_result(refusal.envelope(), preamble=preamble)
