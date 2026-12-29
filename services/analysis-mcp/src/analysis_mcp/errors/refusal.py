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

import json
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
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    PLACE_LEVELS,
    WHOLE_CELL,
    WHOLE_SIDE_POPULATIONS,
    PartyKind,
    class_column,
    enrichment_role,
    levels_of,
    whole_column,
)
from fastmcp.tools import ToolResult

from analysis_mcp.errors.codes import RETRY_MODE_BY_CODE, ToolErrorCode

# The level a `place_levels_mixed` fix names first when the places sit at it.
_COUNTRY_LEVEL = "Country"

# The party kinds a filter keeps to compare or rank a flow side's members: private parties
# are of kind `party` too, told apart by their class.
_MEMBER_KINDS: tuple[PartyKind, ...] = ("party",)
# The kinds a filter keeps to sum the members of a role alone: its parties and the
# unallocated residuals, which add to a sum though no ranking compares them.
_POOLED_MEMBER_KINDS: tuple[PartyKind, ...] = ("party", "residual")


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
    def place_level_side_unnamed(cls, *, columns: list[str], available: list[str]) -> Self:
        """A `place_level` step read `columns`, which this frame lacks. `available`
        holds the frame's `{role}_type` columns. Choosing a side here could drop every
        row, as on a frame whose provider is a DAC group, so the caller chooses. `filter`
        is the one route for every verb, since a pooled `share_of` denominator has no key to
        name a side with and a key added to `group_by` changes the rows the call returns.
        """
        next_step = (
            "Call filter with a place_level predicate on the column of the side to keep, on "
            "each frame this call reads. Then repeat this call on the filtered frames without "
            "place_level. Or leave place_level out."
            if available
            else "Leave place_level out."
        )
        return cls(
            code=ToolErrorCode.ROLE_AMBIGUOUS,
            message=(
                f"place_level reads {columns}, which this frame does not have. Its place "
                f"type columns: {available}. {next_step}"
            ),
            fix={
                "parameter": "place_level",
                "columns": columns,
                "available": available,
                "retry_without": "place_level",
            },
        )

    @classmethod
    def frame_not_held(cls, *, spec_id: str, content_version: str) -> Self:
        """No result held for this pair. Three causes: never registered (call
        get_data, or produce a fresh verb result); fabricated (invented rather
        than copied from a prior tool response; a fabricated pair parses, since
        it need only match the {spec_id, content_version} shape); or aged out of
        the store's retention (a durable store's bucket lifecycle rule deleted
        it; an in-memory store's TTL sweep surfaces the same pair as
        `frame_expired`, since it can tell "was held" from "never held")."""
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
    def share_units_differ(cls, *, numerator_unit: object, denominator_unit: object) -> Self:
        """A share whose numerator and denominator resolved to two units, each a
        unit as the runner's refusal states it: a unit ref, or a converted or
        composed unit's object. Two units make a quotient, so `fix` names that
        form beside the runner's two units."""
        units = (json.dumps(numerator_unit), json.dumps(denominator_unit))
        return cls(
            code=ToolErrorCode.CROSS_FRAME_UNIT_MISMATCH,
            message=(
                f"The numerator is in {units[0]} and the denominator in {units[1]}, so the "
                "numerator is no share of the denominator. Repeat the call with "
                'operation="quotient" and the same arguments to divide one by the other.'
            ),
            fix={
                "operation": "quotient",
                "numerator": numerator_unit,
                "denominator": denominator_unit,
            },
        )

    @classmethod
    def place_levels_mixed(
        cls,
        *,
        column: str,
        types: Sequence[str],
        whole_total: str | None = None,
        whole_class: str | None = None,
        member_count: int = 0,
        members: Sequence[str] = (),
        takes_place_level: bool = True,
    ) -> Self:
        """`types` are the distinct cells of `column`, sorted and capped by
        the engine that found them, and empty when the frame carries no such
        column. A flow party role's type or kind column (`PARTY_ROLES`) gets a
        message naming the role and the group-total exclusion, since a
        `place_level` filter is not what its refusal asks for. It names a
        search naming the population for a total across the whole side, a
        filter keeping party and residual for a sum of members, and for a
        comparison of members a filter keeping the kinds a kind column's
        `fix.member_kinds` lists. `whole_total` names a whole total of
        `whole_class`, or of no class when None, pooled beside `member_count`
        members it may hold, of which `members` are examples. The message asks
        to keep the whole totals alone, by a filter on the role's whole column,
        or the members alone, by a filter on `column`, and `fix.filters` holds
        both. Any other column's message asks for `place_level` where the
        tool takes it (`takes_place_level`), and otherwise for a `place_level`
        predicate through `filter`."""
        role = enrichment_role(column, roles=PARTY_ROLES)
        if role is not None and whole_total is not None:
            counted = f"{member_count} member{'' if member_count == 1 else 's'}"
            held = (
                f"a whole total of the {whole_class} {role} parties, and {counted} beside "
                "it are of that class or of none"
                if whole_class is not None
                else f"a whole total of no one class, and it may hold the {counted} beside it"
            )
            whole = whole_column(role)
            return cls(
                code=ToolErrorCode.PLACE_LEVELS_MIXED,
                message=(
                    f"The {role} parties in this frame cannot be pooled: {whole_total} is "
                    f"{held}, such as {', '.join(members)}. A sum across them would count "
                    "those members twice. Filter the frame with a category_match on "
                    f"{whole!r} keeping {WHOLE_CELL}, to sum the whole totals alone, or a "
                    f"category_match on {column!r} keeping {' and '.join(_POOLED_MEMBER_KINDS)}, "
                    "to sum the members alone, then retry with that result's frame_ref."
                ),
                fix={
                    "column": column,
                    "types": list(types),
                    "whole_total": whole_total,
                    "whole_class": whole_class,
                    "member_count": member_count,
                    "example_members": list(members),
                    "filters": [
                        {"column": whole, "values": [WHOLE_CELL]},
                        {"column": column, "values": list(_POOLED_MEMBER_KINDS)},
                    ],
                },
            )
        if role is not None and not types:
            return cls(
                code=ToolErrorCode.PLACE_LEVELS_MIXED,
                message=(
                    f"The {role} parties in this frame cannot be pooled or ranked: the frame "
                    f"carries no {column!r} column, so its parties cannot be told apart from "
                    "the group totals that hold them. Call get_data again for this spec_id, "
                    "with place_types=true where get_data takes that argument (otherwise it "
                    "adds the party kinds by default), and repeat the call with the frame_ref "
                    f"it returns, or filter the frame to a single {role} party."
                ),
                fix={"column": column, "types": []},
            )
        if role is not None:
            return cls(
                code=ToolErrorCode.PLACE_LEVELS_MIXED,
                message=(
                    f"The {role} parties in this frame cannot be pooled: {column!r} holds "
                    f"{', '.join(types)}. Parties of kind total, such as a DAC regional total, "
                    "are left out of sums and ranks beside their members, and totals alone are "
                    f"summed when {whole_column(role)!r} is true on every row. So a party here has "
                    "no declared kind, or every party is a total and not all are whole. For a "
                    "total across the whole side, search naming the population "
                    f'("{WHOLE_SIDE_POPULATIONS[role]}") with no operation over that side. '
                    f"Otherwise filter the frame with a category_match on {role!r} naming the "
                    f"parties to keep, or a category_match on {column!r}: to sum the members, "
                    f"keep party and residual; to compare or rank them, keep "
                    f"{', '.join(_MEMBER_KINDS)} alone. Then retry with that result's frame_ref; "
                    f"{class_column(role)!r} tells private parties from official ones."
                ),
                fix={"column": column, "types": list(types), "member_kinds": list(_MEMBER_KINDS)},
            )
        levels = sorted({level for cell in types for level in levels_of(cell) & PLACE_LEVELS})
        level = _COUNTRY_LEVEL if _COUNTRY_LEVEL in levels else next(iter(levels), None)
        keep_one_level = (
            "Repeat the call with place_level set to the level to keep, for example "
            'place_level="Country".'
            if takes_place_level
            else f"Filter the frame first with a place_level predicate on {column!r} naming "
            "the level to keep, such as Country, then retry with that result's frame_ref."
        )
        return cls(
            code=ToolErrorCode.PLACE_LEVELS_MIXED,
            message=(
                f"This frame's places share no level a filter can keep: {column!r} holds "
                f"{', '.join(types)}, and no one of {', '.join(sorted(PLACE_LEVELS))} is "
                "among every place's types. A frame that names no place holds the world, "
                "regions, World Bank groups, countries and their subdivisions side by side, "
                "and ranking or summing them together counts a place beside the places inside "
                "it. A type outside those levels, such as Place or ProvisionalNode, names no "
                f"level, and no level kept leaves the places that carry it alone. {keep_one_level}"
            ),
            fix={"column": column, "types": list(types)}
            | ({} if level is None or not takes_place_level else {"place_level": level}),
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
