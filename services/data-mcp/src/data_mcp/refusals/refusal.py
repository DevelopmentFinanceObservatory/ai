"""Tool-facing refusal grammar.

`ToolRefusal` is the code, retry mode, `fix` and message a tool returns via `to_tool_result`
in place of letting an `UpstreamError` propagate.

`from_upstream_error` refuses a failed dfo-apis call. A `/v2` problem keeps its own code,
detail and action: the message is what dfo-apis said, then what to do next, in the names of
the tools and arguments a caller has where the problem's code has such words
(`_PROBLEMS`). Every other refusal is this service's own, and has a factory.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Self

from common.apis.dcid import ENTITY_DCID_MARKER
from common.apis.v2_problem import Action
from common.mcp.allowance import allowance_named, allowance_spent
from common.mcp.echoed_text import quoted_value, truncate_value
from common.mcp.refusal import (
    BUILD_OVER_ANONYMOUS_CAP,
    MINTED_FRAME,
    RETRY_MODE_BY_ACTION,
    SERIES_COUNTED_TWICE,
    SERVICE_FAILURE,
    RefusalEnvelope,
    RetryMode,
    detail_sentence,
    is_upstream_error_without_wait,
)
from common.mcp.refusal_result import refusal_result
from common.reading.lists import joined
from common.service.row_budget import ROW_BUDGET_RETRY_AFTER_S
from fastmcp.tools import ToolResult

from data_mcp.refusals.codes import (
    ENTITY_CANDIDATE_CAP,
    RETRY_MODE_BY_CODE,
    TOOL_ARGUMENTS,
    CeilingKind,
    ToolErrorCode,
)
from data_mcp.upstream.errors import (
    UpstreamError,
    UpstreamNotConfigured,
    UpstreamSurfaceUnavailable,
    UpstreamTransportError,
)

logger = logging.getLogger(__name__)


# A `request_invalid` under `get_data`'s `scope.facets` closes on where the other
# choices a facet is mistaken for are made, since a search's scope choices read like
# facet axes.
_FACETS_POINTER = "/scope/facets/"
_FACETS_CLOSE = (
    "Providers and recipients change through scope.entities, and a choice such as net or "
    "gross through a new search in the user's words."
)


# What each ceiling counts, in words, for a refusal's message.
_CEILING_NOUNS: dict[CeilingKind, str] = {
    "rows": "rows",
    "bytes": "bytes",
    "requests": "requests to the data source",
}


@dataclass(frozen=True, kw_only=True)
class EntityCandidate:
    """One candidate in an `entity_ambiguous` refusal."""

    dcid: str
    label: str
    type: str


@dataclass(frozen=True, kw_only=True)
class _Problem:
    """How a data tool refuses one `/v2` problem code: under `code`, after what dfo-apis said,
    with what to do next: `edit` for `get_data`, in the names of its arguments, and `_next_step`
    for any other tool. `remedy` is the same for the end user, whom a closing text shows it
    to."""

    code: ToolErrorCode
    edit: str
    remedy: str | None = None


# What a caller does next where no argument of its tool is known to be at fault.
_CORRECT_THE_REQUEST = "Correct the request, then call again."

# dfo-apis answers `too_many_rows` on a file for an xlsx too large for one sheet.
_ANOTHER_FORMAT = "Call download_data again with format csv or parquet."

# The `/v2` problems whose way on, for `get_data`, names a tool or one of its arguments.
_PROBLEMS: Mapping[str, _Problem] = {
    "facet_not_available": _Problem(
        code=ToolErrorCode.FACET_NOT_AVAILABLE,
        edit="Call get_data again with another value in scope.facets, or search again.",
    ),
    "default_facet_undefined": _Problem(
        code=ToolErrorCode.DEFAULT_FACET_UNDEFINED,
        edit="Change scope.facets, or search again, before calling get_data again.",
    ),
    "too_many_rows": _Problem(
        code=ToolErrorCode.OVER_CEILING,
        # Some limits behind the code count what the definition covers, which no scope narrows.
        edit="Search again for a narrower question and use the spec_id it returns.",
    ),
    "rollup_not_summable": _Problem(
        code=ToolErrorCode.ROLLUP_NOT_SUMMABLE,
        edit='A get_data call with stat_vars "separate" returns the series one by one.',
        remedy="Ask about one of the series it combines instead of the total.",
    ),
    "open_role_unavailable": _Problem(
        code=ToolErrorCode.OPEN_ROLE_UNAVAILABLE,
        edit="Search again for the breakdown and use the spec_id it returns.",
    ),
    "member_not_resolvable": _Problem(
        code=ToolErrorCode.MEMBER_NOT_RESOLVABLE,
        edit="Search again for a different ask.",
        remedy=(
            "This dataset holds indicators the platform cannot confirm, so its figures cannot "
            "be fetched. Ask for them from another source."
        ),
    ),
}

# The codes a caller mends by changing the argument the problem points at.
_ARGUMENT_CODES = frozenset({"request_invalid", "invalid_role_ref", "role_incompatible"})

# The codes of a version whose data were withdrawn.
_WITHDRAWN_CODES = frozenset({"version_withdrawn", "version_replaced"})

# The `/v2` codes with a refusal of their own: `get_data` names no argument for them.
REFUSED_BY_CODE = frozenset(_PROBLEMS) | _ARGUMENT_CODES | _WITHDRAWN_CODES


@dataclass(frozen=True, kw_only=True)
class ToolRefusal:
    """A tool's structured refusal, built by one of its typed factories. `action` is what
    the `/v2` problem behind it says to do next, which its `retry_mode` then follows;
    `None` for any other refusal."""

    code: ToolErrorCode
    message: str
    fix: dict[str, Any]
    upstream_code: str | None = None
    retry_after_s: float | None = None
    # `to_tool_result` logs it and leaves it out of the result.
    trace_id: str | None = None
    action: Action | None = None

    @property
    def retry_mode(self) -> RetryMode:
        if self.action is not None:
            return RETRY_MODE_BY_ACTION[self.action]
        if is_upstream_error_without_wait(self.code, self.retry_after_s):
            # `RETRY_MODE_BY_CODE` pins this code to `retry_after_delay`, which fits
            # every instance with a wait.
            return RetryMode.DO_NOT_RETRY
        return RETRY_MODE_BY_CODE[self.code]

    def envelope(self) -> RefusalEnvelope:
        """This refusal's envelope: everything but `trace_id`."""
        return RefusalEnvelope(
            code=self.code.value,
            retry_mode=self.retry_mode,
            message=self.message,
            fix=self.fix,
            retry_after_s=self.retry_after_s,
            upstream_code=self.upstream_code,
        )

    @classmethod
    def over_ceiling(
        cls,
        *,
        detail: str,
        ceiling_kind: CeilingKind | None = "rows",
        count: int | None = None,
        cap: int | None = None,
        trace_id: str | None = None,
    ) -> Self:
        # `None` is a ceiling of unknown kind, which `fix` leaves out, so no caller reads it
        # as one that narrows with scope.
        detail_sep = "" if detail.endswith(".") else "."
        if ceiling_kind is None:
            lead = f"The request is too large to serve: {detail}{detail_sep}"
        else:
            noun = _CEILING_NOUNS[ceiling_kind]
            needs = f"too many {noun}" if count is None else f"{count:,} {noun}"
            over = f", over the {cap:,} one request can serve" if cap is not None else ""
            lead = f"The request needs {needs}{over}: {detail}{detail_sep}"
        message = lead if ceiling_kind is None else f"{lead} Narrow the scope and retry."
        # An unknown count or cap is left out of `fix`, where a default would read as zero.
        fix: dict[str, Any] = {"detail": detail}
        if ceiling_kind is not None:
            fix["ceiling_kind"] = ceiling_kind
            if count is not None:
                fix["count"] = count
            if cap is not None:
                fix["cap"] = cap
        return cls(
            code=ToolErrorCode.OVER_CEILING,
            message=message,
            fix=fix,
            trace_id=trace_id,
        )

    @classmethod
    def capability_unavailable(
        cls,
        *,
        detail: str | None,
        option: str | None = None,
        trace_id: str | None = None,
    ) -> Self:
        # Without `option`, this surfaces the prose pointer upstream gives to a
        # separate capabilities call. With it, the refusal names the one tool
        # argument this deployment cannot serve, and the call succeeds without it.
        if option is None:
            return cls(
                code=ToolErrorCode.CAPABILITY_UNAVAILABLE,
                message=(
                    f"This capability isn't live: {detail}. Check capabilities "
                    "before calling this tool again."
                ),
                fix={"detail": detail},
                trace_id=trace_id,
            )
        return cls(
            code=ToolErrorCode.CAPABILITY_UNAVAILABLE,
            message=(
                f"The {option!r} option isn't live: {detail}. Do not retry with "
                f"{option!r}; the call without it is still served."
            ),
            fix={"detail": detail, "option": option},
            trace_id=trace_id,
        )

    @classmethod
    def upstream_version_changed(
        cls,
        *,
        trace_id: str | None = None,
        retry_after_s: float | None = None,
    ) -> Self:
        return cls(
            code=ToolErrorCode.UPSTREAM_VERSION_CHANGED,
            message=(
                "The source data refreshed while it was being retrieved, so the frame could "
                "not be built from one consistent version. Run the request again"
                f"{'' if retry_after_s is None else f' after {retry_after_s:.1f}s'}."
            ),
            fix={},
            retry_after_s=retry_after_s,
            trace_id=trace_id,
        )

    @classmethod
    def upstream_error(
        cls,
        *,
        upstream_code: str | None,
        detail: str | None,
        retry_after_s: float | None,
        service_failure: bool,
        cause: str | None = None,
        alternatives: Sequence[Mapping[str, Any]] = (),
        trace_id: str | None = None,
        action: Action | None = None,
    ) -> Self:
        """An upstream call that failed. `service_failure` is true when the service
        itself failed, and `fix.kind` then says so (`SERVICE_FAILURE`). `cause` and
        `alternatives` are the refusal's own `cause.code` and `alternatives`
        (`{ref, label}`, or a `/v2` alternative with its ready request), carried in
        `fix` where it states them, as a whole request's refusal does. `action` is a
        `/v2` problem's own, which the message's last sentence follows."""
        if retry_after_s is not None:
            next_step = f"Retry after {retry_after_s:.1f}s."
        elif action == "fix":
            next_step = _CORRECT_THE_REQUEST
        else:
            next_step = (
                "Upstream marked this non-retryable; a repeated call is unlikely to succeed "
                "unmodified."
            )
        return cls(
            code=ToolErrorCode.UPSTREAM_ERROR,
            message=f"Upstream call failed ({upstream_code or 'unclassified'}): {detail}. {next_step}",
            fix={
                "detail": detail,
                **({"kind": SERVICE_FAILURE} if service_failure else {}),
                **({"cause": cause} if cause else {}),
                **({"alternatives": [dict(a) for a in alternatives]} if alternatives else {}),
            },
            upstream_code=upstream_code,
            retry_after_s=retry_after_s,
            trace_id=trace_id,
            action=action,
        )

    @classmethod
    def upstream_response_unusable(
        cls,
        *,
        detail: str,
        trace_id: str | None = None,
    ) -> Self:
        # Shares `upstream_error`'s code rather than its factory: there is no
        # `UpstreamError` here to carry an `upstream_code`/`retryable` flag,
        # since the call itself succeeded -- what failed is turning a 2xx
        # body into the shape this service expects (bad JSON, a schema-drifted
        # manifest, or a manifest shaped for a request this tool never sends).
        # This factory is shared by every upstream call this service makes
        # (mint, search, resolve) rather than one -- `detail` is what names
        # which operation failed, not this classmethod, so the message itself
        # stays call-neutral. `upstream_error`'s own message text claims
        # "upstream marked this non-retryable", which would misattribute a
        # local parse failure to a flag that was never set, so this gets its
        # own message instead.
        # `do_not_retry`, not `retry_after_delay`: a body truncated in transit
        # surfaces as a transport error under HTTP's own content-length
        # framing, not as a clean 2xx, so the realistic cause of a 2xx this
        # service can't use is schema drift between this service and its own
        # upstream -- deterministic, not transient. Retrying the identical
        # call reaches the identical response, and no argument here was
        # wrong either, so `retry_after_s=None` puts this on `do_not_retry`
        # via the same instance-level rule `upstream_error` itself relies on
        # -- telling a model to retry a deterministic failure would just burn
        # its turns.
        return cls(
            code=ToolErrorCode.UPSTREAM_ERROR,
            message=(
                f"The upstream call succeeded, but its response couldn't be used: {detail}. "
                "Retrying the same call would reach the same response, and no argument "
                "here was wrong either."
            ),
            fix={"detail": detail, "kind": SERVICE_FAILURE},
            retry_after_s=None,
            trace_id=trace_id,
        )

    @classmethod
    def service_unavailable(
        cls,
        *,
        service: str,
        retry_after_s: float,
        detail: str | None = None,
        trace_id: str | None = None,
    ) -> Self:
        message = f"{service} is unreachable right now"
        message += f": {detail}." if detail else "."
        message += f" Retry after {retry_after_s:.1f}s."
        fix: dict[str, Any] = {"service": service}
        if detail is not None:
            fix["detail"] = detail
        return cls(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message=message,
            fix=fix,
            retry_after_s=retry_after_s,
            trace_id=trace_id,
        )

    @classmethod
    def allowance_exhausted(
        cls,
        *,
        allowance: str | None,
        wait_s: float | None,
        trace_id: str | None = None,
    ) -> Self:
        """The caller's `allowance` is used up (`allowance_spent`), and starts
        again in `wait_s`."""
        message, fix = allowance_spent(allowance=allowance, wait_s=wait_s)
        return cls(
            code=ToolErrorCode.ALLOWANCE_EXHAUSTED,
            message=message,
            fix=fix,
            trace_id=trace_id,
        )

    @classmethod
    def entity_not_found(
        cls,
        *,
        role: str,
        query: str,
        near_matches: Sequence[str],
        not_held: bool = False,
        memberless_kind: str | None = None,
    ) -> Self:
        """A `get_data` scope name that binds no place. `not_held` says that the name is a
        known entity the graph holds no node for, and `memberless_kind` that it is a group of
        that kind with no member country. Both set `fix.not_held`."""
        near = list(near_matches)
        if memberless_kind is not None:
            message = (
                f"{query!r} as {role} resolved to a {memberless_kind} with no member "
                "countries, so it names no entity to fetch data for."
            )
        elif not_held:
            message = (
                f"{query!r} as {role} names a real place or organisation, but this "
                "deployment's graph holds no node for it, so it has no data here -- "
                "distinct from matching nothing at all."
            )
        elif near:
            message = f"No match for {query!r} as {role}. Nearest: {near}."
        else:
            message = f"No match for {query!r} as {role}, and nothing close."
        fix: dict[str, Any] = {
            "role": role,
            "near_matches": near,
            "had_near_matches": bool(near),
            "not_held": not_held or memberless_kind is not None,
        }
        if memberless_kind is not None:
            fix["entity_type"] = memberless_kind
        return cls(code=ToolErrorCode.ENTITY_NOT_FOUND, message=message, fix=fix)

    @classmethod
    def entity_ambiguous(
        cls, *, role: str, query: str, candidates: Sequence[EntityCandidate]
    ) -> Self:
        """A `get_data` scope name that matches several entities. The message shows each
        candidate's dcid behind `ENTITY_DCID_MARKER`, the string `get_data` takes in place of
        the name, since a client may show the model the text alone. The count is that of every
        candidate, of which at most `ENTITY_CANDIDATE_CAP` are listed."""
        total = len(candidates)
        capped = list(candidates)[:ENTITY_CANDIDATE_CAP]
        shown = f"{len(capped)} of {total}" if len(capped) < total else str(total)
        named = [f"{c.label} ({ENTITY_DCID_MARKER}{c.dcid})" for c in capped]
        return cls(
            code=ToolErrorCode.ENTITY_AMBIGUOUS,
            message=(
                f"{query!r} as {role} is ambiguous among {shown} candidates: "
                f"{named}. Retry with the one meant in place of {query!r}, written as shown "
                f"with its {ENTITY_DCID_MARKER} prefix."
            ),
            fix={
                "role": role,
                "candidates": [
                    {**asdict(c), "entity": f"{ENTITY_DCID_MARKER}{c.dcid}"} for c in capped
                ],
                "candidate_count": total,
                "truncated": total > len(capped),
            },
        )

    @classmethod
    def definition_not_held(
        cls,
        *,
        definition_id: str,
        trace_id: str | None = None,
    ) -> Self:
        # `definition_not_held` means dfo-apis answered and holds no such id,
        # distinct from `service_unavailable`, where dfo-apis itself is down.
        return cls(
            code=ToolErrorCode.DEFINITION_NOT_HELD,
            message=(
                f"No dataset definition has spec_id {definition_id}. Use a spec_id a search "
                "result printed, or run search again for the question."
            ),
            fix={"definition_id": definition_id, "next_step": "search"},
            trace_id=trace_id,
        )

    @classmethod
    def request_invalid(
        cls,
        *,
        tool: str,
        pointer: str | None,
        detail: str | None,
        role: str | None = None,
        parameter: str | None = None,
        trace_id: str | None = None,
    ) -> Self:
        # `pointer` is a JSON Pointer into `tool`'s arguments, naming the one at
        # fault. `parameter` is the query parameter or header of a `/v2` problem
        # with no `pointer`, which names the field instead. `role` is
        # the scope role at fault, which the message names. `fix` takes the shape of the combined server's
        # validation refusal: the tool, one `field: problem` line, and the
        # arguments the tool accepts (`TOOL_ARGUMENTS`).
        stated = detail_sentence(str(detail))
        at = pointer or parameter
        if pointer and pointer.startswith(_FACETS_POINTER):
            close = _FACETS_CLOSE
        elif at:
            close = "Correct that argument and retry."
        else:
            close = "Correct the argument and retry."
        if at and role:
            message = f"The request was invalid at {at} (role {role!r}): {stated} {close}"
        elif at:
            message = f"The request was invalid at {at}: {stated} {close}"
        else:
            message = f"The request was invalid: {stated} {close}"
        field = ".".join(pointer.strip("/").split("/")) if pointer else parameter
        return cls(
            code=ToolErrorCode.REQUEST_INVALID,
            message=message,
            fix={
                "tool": tool,
                "problems": [f"{field}: {detail}" if field else str(detail)],
                "accepted": list(TOOL_ARGUMENTS[tool]),
            },
            trace_id=trace_id,
        )

    @classmethod
    def node_not_held(
        cls,
        *,
        dcids: Sequence[str],
        trace_id: str | None = None,
    ) -> Self:
        # Every offending dcid is named in `message` itself, not only in
        # `fix` -- the two halves of a partial-success reply reach the model
        # through different paths (the digest preamble and this message),
        # and only the message is guaranteed to survive both.
        names = list(dcids)
        message = (
            f"This deployment's graph does not hold: {', '.join(names)}. "
            "Describe a different dcid, or drop these from the call and retry."
        )
        return cls(
            code=ToolErrorCode.NODE_NOT_HELD,
            message=message,
            fix={"dcids": names},
            trace_id=trace_id,
        )

    @classmethod
    def frame_integrity_failed(cls, *, spec_id: str, content_version: str, reason: str) -> Self:
        # Raised by `data_mcp.frames.register._check_store`:
        # the frame store already holds an object under this exact
        # `{spec_id, content_version}` pair, and reading it back failed an integrity
        # check. The store is content-addressed and insert-only (`GcsMaterialisationStore`'s
        # own docstring), so re-registering under this identical pair cannot heal it --
        # a fresh write only lands when nothing is held there yet.
        return cls(
            code=ToolErrorCode.FRAME_INTEGRITY_FAILED,
            message=(
                f"The frame already held for spec_id={spec_id!r}, "
                f"content_version={content_version!r} failed an integrity check: {reason}. "
                "Retrying this identical call reaches the identical stored object -- call "
                "get_data again with a narrower scope.entities or scope.window instead, "
                "which mints a different content_version."
            ),
            fix={
                "kind": MINTED_FRAME,
                "spec_id": spec_id,
                "content_version": content_version,
                "reason": reason,
            },
        )

    @classmethod
    def rollup_not_summable(cls, *, counted_twice: bool, trace_id: str | None = None) -> Self:
        """`get_data`'s refusal of a total its series do not have. `counted_twice` says that two
        of the series share amounts, which `fix.kind` states for the caller that words the
        refusal for the user."""
        told = _PROBLEMS["rollup_not_summable"]
        reason = (
            "some of them cover the same amounts, which a total would count twice"
            if counted_twice
            else "a total could count the same amount twice or merge different measures"
        )
        return cls(
            code=told.code,
            message=(
                f"The series in this dataset can't be added into one total: {reason}. "
                f"{told.remedy} Repeating the call refuses the same way. {told.edit}"
            ),
            fix={
                "remedy": told.remedy,
                **({"kind": SERIES_COUNTED_TWICE} if counted_twice else {}),
            },
            trace_id=trace_id,
        )

    @classmethod
    def operation_still_processing(
        cls,
        *,
        operation_id: str,
        last_status: str,
        last_poll_error: str | None,
        elapsed_s: float,
        retry_after_s: float,
        trace_id: str | None = None,
    ) -> Self:
        # Raised by `data_mcp.get_data.version_path` once a version request's job has
        # not ended within its share of the call deadline
        # (`CallBudget.post_mint_reserve_s` is kept back). apis'
        # `datasets_api.operation_store.compute_operation_id` hashes
        # `{request_identity, coverage_stamp, rendering}`, so a repeat `get_data` call
        # for this spec_id and scope rejoins the same operation while the dataset's
        # coverage is unchanged, and starts a fresh one once newer coverage lands.
        # Either way the fix is to wait and repeat the call, never to pick a different
        # spec_id or narrow the request. `last_status` is the last status apis
        # reported, and `last_poll_error` names the last failure when every poll since
        # then failed. A `done`/`failed` operation never runs again, so for those the
        # message states the status and says only that its result was not fetched.
        if last_status in ("done", "failed"):
            detail = f"{elapsed_s:.0f}s of polling"
            if last_poll_error:
                detail += f"; the last attempt ended with {last_poll_error}"
            status = (
                f"dfo-apis reported operation {operation_id!r} {last_status}, but this call "
                f"could not fetch its result before its own budget ran out ({detail})."
            )
        elif last_poll_error is None:
            status = (
                f"This dataset is still being prepared upstream (operation {operation_id!r}, "
                f"{elapsed_s:.0f}s of polling within this call's own budget) -- it has not "
                "finished yet, not failed."
            )
        else:
            status = (
                f"This call could not confirm the status of operation {operation_id!r} "
                f"after {elapsed_s:.0f}s of polling: every poll since dfo-apis last reported "
                f"it {last_status} ended in error, the last with {last_poll_error}. It may "
                "still be running, or it may have finished or failed."
            )
        fix: dict[str, Any] = {
            "operation_id": operation_id,
            "last_status": last_status,
            "elapsed_s": round(elapsed_s, 1),
        }
        if last_poll_error is not None:
            fix["last_poll_error"] = last_poll_error
        return cls(
            code=ToolErrorCode.OPERATION_STILL_PROCESSING,
            message=(
                f"{status} Call get_data again with the same spec_id and scope: while the "
                "dataset's coverage is unchanged, the repeat call picks this same operation "
                "back up; if newer coverage has been published since, it starts a fresh one "
                f"against that instead. Retry after {retry_after_s:.1f}s."
            ),
            fix=fix,
            retry_after_s=retry_after_s,
            trace_id=trace_id,
        )

    @classmethod
    def file_pending(cls, *, file_name: str, retry_after_s: float) -> Self:
        # Raised by `data_mcp.export.version_file` when dfo-apis' rows route (route 11)
        # answers `503 file_pending`: the version is built and the job writing this
        # file is still running, so the same `download_data` call links it once the
        # file is stored.
        return cls(
            code=ToolErrorCode.OPERATION_STILL_PROCESSING,
            message=(
                f"The file {file_name} is still being written. Call download_data again "
                f"with the same frame_ref and format after {retry_after_s:.0f}s."
            ),
            fix={"file_name": file_name},
            retry_after_s=retry_after_s,
        )

    @classmethod
    def row_budget_full(cls, *, requested: int, free: int, max_rows: int) -> Self:
        # Raised when `common.service.row_budget` has no room for the rows of a held pair's
        # read or of a fetched artifact.
        return cls(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message=(
                f"This server is already working on as many frame rows as its memory allows "
                f"at once ({max_rows:,}). This dataset needs room for {requested:,} rows and "
                f"{free:,} are free. Retry after {ROW_BUDGET_RETRY_AFTER_S:.1f}s."
            ),
            fix={
                "service": "data-mcp",
                "rows_requested": requested,
                "rows_free": free,
                "rows_in_flight_max": max_rows,
            },
            retry_after_s=ROW_BUDGET_RETRY_AFTER_S,
        )

    @classmethod
    def frame_ref_incomplete(cls, *, argument: str, spec_id: str) -> Self:
        """The frame argument `argument` names `spec_id` with no `content_version`.
        The caller's `spec_id` is echoed capped (`echoed_text.truncate_value`)."""
        return cls(
            code=ToolErrorCode.FRAME_REF_INCOMPLETE,
            message=(
                f"{argument} names spec_id {truncate_value(spec_id)!r} without its "
                "content_version. Pass the full {spec_id, content_version} pair from the "
                "get_data or verb result that made the frame."
            ),
            fix={"argument": argument},
        )

    @classmethod
    def frame_unavailable(cls, *, spec_id: str, upstream_code: str) -> Self:
        """dfo-apis cannot find or read back the frame `spec_id` names (`upstream_code`).
        A fetched frame comes back from `get_data` and a derived one from the verb calls
        that made it. The caller's `spec_id` is echoed capped
        (`echoed_text.truncate_value`)."""
        fix: dict[str, Any] = {"next_step": "get_data"} if spec_id.startswith("spec_") else {}
        return cls(
            code=ToolErrorCode.FRAME_UNAVAILABLE,
            message=(
                f"The platform no longer holds the frame {truncate_value(spec_id)!r}. Call "
                "get_data with the spec_id (spec_...) to register it again and pass the "
                "frame_ref it returns; "
                "for an ops_ result, repeat the verb calls that made it."
            ),
            fix=fix,
            upstream_code=upstream_code,
        )

    @classmethod
    def version_withdrawn(
        cls,
        *,
        replaced: bool,
        trace_id: str | None = None,
    ) -> Self:
        """The data the call reads were withdrawn, so the same call never answers.
        `replaced` says that a corrected version stands in their place."""
        return cls(
            code=ToolErrorCode.SNAPSHOT_REVOKED if replaced else ToolErrorCode.VERSION_WITHDRAWN,
            message=(
                "The data behind this dataset was withdrawn and replaced with a corrected "
                "version. Search again to find it."
                if replaced
                else "The data behind this dataset was withdrawn, so it cannot be used. Search "
                "again for another source of the data."
            ),
            fix={"next_step": "search"},
            trace_id=trace_id,
        )

    @classmethod
    def frame_not_held(cls, *, spec_id: str, content_version: str) -> Self:
        """No stored file holds the frame `{spec_id, content_version}`: an `ops_` frame
        is a computed result, which DFO keeps no file of, and a `spec_` pair is one no
        `/v2` dataset version holds, such as a frame fetched before the `/v2` cutover.
        The caller's ids are echoed capped (`echoed_text.truncate_value`)."""
        frame = f"{truncate_value(spec_id)!r}, {truncate_value(content_version)!r}"
        if spec_id.startswith("ops_"):
            return cls(
                code=ToolErrorCode.FRAME_NOT_HELD,
                message=(
                    f"The frame {frame} is a computed result, and DFO keeps no file of "
                    "one. Download the datasets it was computed from instead, each by the "
                    "{spec_id, content_version} pair get_data returned for it."
                ),
                fix={"kind": "computed"},
            )
        return cls(
            code=ToolErrorCode.FRAME_NOT_HELD,
            message=(
                f"No stored dataset version holds the frame {frame}. Call get_data with "
                "the spec_id to read the current version, then pass the frame_ref it "
                "returns."
            ),
            fix={"kind": "no_version", "next_step": "get_data"},
        )

    @classmethod
    def skill_not_found(
        cls,
        *,
        skill_id: str,
        trace_id: str | None = None,
    ) -> Self:
        # Raised by `data_mcp.skills.client` on the Skills API's own
        # `skill_not_found`, and for an id that API reserves for a route of its
        # own. Skill ids come from a `search` result, so the fix points there.
        return cls(
            code=ToolErrorCode.SKILL_NOT_FOUND,
            message=(
                f"No skill has the id {skill_id!r}. Skill ids come from the skills "
                "list beneath a search result; call get_skill with an id named there."
            ),
            fix={"skill_id": skill_id, "next_step": "search"},
            trace_id=trace_id,
        )

    @classmethod
    def skill_resource_not_found(
        cls,
        *,
        skill_id: str,
        path: str,
        trace_id: str | None = None,
    ) -> Self:
        # Raised by `data_mcp.skills.client` on the Skills API's own
        # `skill_resource_not_found`: the skill exists and its manifest has no
        # such path. `get_skill` lists the paths it has.
        return cls(
            code=ToolErrorCode.SKILL_RESOURCE_NOT_FOUND,
            message=(
                f"Skill {skill_id!r} has no file {path!r}. Call "
                f'get_skill(skill_id="{skill_id}") for its file list and read a path '
                "named there; do not retry under a guessed path."
            ),
            fix={"skill_id": skill_id, "path": path, "next_step": "get_skill"},
            trace_id=trace_id,
        )

    @classmethod
    def skill_file_changed(
        cls, *, skill_id: str, path: str, digest: str, current_digest: str
    ) -> Self:
        # A paging continuation whose `digest` is not the file's current one:
        # a replica rebuilt between pages, so the pages read so far belong to
        # another version and the file restarts at offset 0.
        restart = f'get_skill(skill_id="{skill_id}", path="{path}", offset=0)'
        return cls(
            code=ToolErrorCode.UPSTREAM_VERSION_CHANGED,
            message=(
                f"Skill {skill_id!r} file {path!r} changed since the page read with digest "
                f"{digest}; its current digest is {current_digest}. Read it again from the "
                f"start with {restart}."
            ),
            fix={
                "skill_id": skill_id,
                "path": path,
                "digest": current_digest,
                "restart": restart,
            },
        )


def _offered(alternatives: Sequence[Mapping[str, Any]]) -> str:
    """What dfo-apis could serve instead: the label of each alternative, with the ref an
    argument takes where it states one, as `ref` or as a `/v2` alternative's `node`."""
    named = []
    for one in alternatives:
        label, ref = one.get("label"), one.get("ref") or one.get("node")
        if isinstance(label, str):
            named.append(f"{label} (ref {quoted_value(ref)})" if isinstance(ref, str) else label)
    return f"It offers {joined(named, conjunction='or')}." if named else ""


def argument_pointer(pointer: str | None, *, tool: str) -> str | None:
    """A pointer into a dfo-apis request body as one into `tool`'s arguments, `None` when its
    first segment names none of them. A body's `input` holds arguments of the tool, so a leading
    `input` is taken off."""
    steps = (pointer or "").strip("/").split("/")
    if steps[0] == "input":
        steps = steps[1:]
    if not steps or steps[0] not in TOOL_ARGUMENTS.get(tool, ()):
        return None
    return "/" + "/".join(steps)


def _derive_retry_after_s(exc: UpstreamError) -> float:
    """The wait dfo-apis named (`UpstreamError.retry_after_s`: a `/v2` problem's
    `retry_after` or the `Retry-After` header), else at least as long as the failed
    attempt sequence already took.

    Heuristic: `elapsed_s` (filled in by the retry loop, per `errors.py`'s own
    docstring) floored at 1.0s so a first-attempt failure still gets a sane wait.
    """
    if exc.retry_after_s is not None:
        return exc.retry_after_s
    return max(1.0, round(exc.elapsed_s, 1))


def to_tool_result(refusal: ToolRefusal, *, preamble: str | None = None) -> ToolResult:
    """Render `refusal` as the `ToolResult` a tool returns to signal an error.

    Args:
        refusal: The refusal to render.
        preamble: Prepended to `refusal.message` in `content`, followed by a
            blank line -- the mechanism that lets a partial success (what
            resolved) and a refusal (what didn't) coexist in one reply.
            `structured_content` is unaffected: it stays exactly what
            `refusal` alone would produce, so a caller reading structured
            content sees an ordinary refusal envelope whether or not a
            preamble was rendered into `content`.

    `content` is `common.mcp.refusal.refusal_text`: `refusal.message` alone, which
    states in words what the fix holds. `structured_content` is `refusal.envelope()`'s
    fields, with `upstream_code` and `retry_after_s` only when
    set. `trace_id`, the upstream's own trace id for the refused call, is logged and
    left out of the result.

    `meta` is the envelope under `REFUSAL_META_KEY`, as
    `common.mcp.refusal_result.refusal_result` writes it.
    """
    if refusal.trace_id:
        logger.warning(
            "tool refused code=%s upstream_code=%s upstream_trace_id=%s",
            refusal.code.value,
            refusal.upstream_code,
            refusal.trace_id,
        )
    # `structured_content` carries `refusal.message` too: a caller that reads it alone
    # (`harness.pipeline.execution.classify.parse_tool_failure`, reading the raw MCP
    # payload) needs the prose a reader of `content` gets, preamble aside.
    return refusal_result(refusal.envelope(), preamble=preamble)


def _over_anonymous_cap_refusal(exc: UpstreamError) -> ToolRefusal:
    """A build too large for a caller who is not signed in, as the ceiling it is over: the
    rows, or the source requests where the rows are within theirs. `fix.kind` says that a
    signed-in caller has a larger one."""
    raw = exc.extensions.get("params")
    params = raw if isinstance(raw, Mapping) else {}
    rows = _int_member(params, "rows_estimated")
    refusal = ToolRefusal.over_ceiling(
        detail=exc.detail or "the build is too large for a caller who is not signed in",
        ceiling_kind="requests" if rows is None else "rows",
        count=_int_member(params, "requests_estimated") if rows is None else rows,
        cap=_int_member(params, "requests_cap" if rows is None else "cap"),
        trace_id=exc.trace_id,
    )
    return replace(refusal, fix={**refusal.fix, "kind": BUILD_OVER_ANONYMOUS_CAP})


def _next_step(told: _Problem, *, tool: str) -> str:
    """What the caller of `tool` does after the problem `told` words."""
    if tool == "get_data":
        return told.edit
    if tool == "download_data" and told.code is ToolErrorCode.OVER_CEILING:
        return _ANOTHER_FORMAT
    return _CORRECT_THE_REQUEST


def _problem_refusal(exc: UpstreamError, told: _Problem, *, tool: str) -> ToolRefusal:
    """`tool`'s refusal of a `/v2` problem whose code `_PROBLEMS` words: what dfo-apis said and
    of which argument, what it offers instead, and what to do next."""
    alternatives = _objects(exc.extensions.get("alternatives"))
    said = detail_sentence(exc.detail or exc.title or "The platform refused the request")
    pointer = argument_pointer(_text_member(exc.extensions, "pointer"), tool=tool)
    field = next((p for p in reversed((pointer or "").split("/")) if p and not p.isdigit()), None)
    about = f"This is about {field}." if field else ""
    return ToolRefusal(
        code=told.code,
        message=" ".join(
            part
            for part in (said, about, _offered(alternatives), _next_step(told, tool=tool))
            if part
        ),
        fix={
            "detail": exc.detail,
            **({"pointer": pointer} if pointer else {}),
            **({"alternatives": alternatives} if alternatives else {}),
            **({"remedy": told.remedy} if told.remedy else {}),
        },
        upstream_code=None if exc.code == told.code.value else exc.code,
        trace_id=exc.trace_id,
    )


def _objects(value: object) -> list[dict[str, Any]]:
    """The entries of `value` that are objects, when `value` is a list."""
    entries = value if isinstance(value, list) else []
    return [dict(entry) for entry in entries if isinstance(entry, Mapping)]


def _int_member(members: Mapping[str, Any], key: str) -> int | None:
    value = members.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _text_member(members: Mapping[str, Any], key: str) -> str | None:
    value = members.get(key)
    return value if isinstance(value, str) else None


def _cause(exc: UpstreamError) -> str | None:
    """The sub-code (`{code}`) that narrows the problem `exc` carries."""
    raw = exc.extensions.get("cause")
    code = raw.get("code") if isinstance(raw, Mapping) else None
    return code if isinstance(code, str) and code else None


def from_upstream_error(exc: UpstreamError, *, tool: str) -> ToolRefusal:
    """The refusal of `tool` for a dfo-apis call that failed with `exc`.

    A `/v2` problem's `action` sets the retry mode (`ToolRefusal.action`), and a code without
    a refusal of its own answers `upstream_error` under that code as `upstream_code`."""
    if isinstance(exc, UpstreamSurfaceUnavailable):
        return ToolRefusal.capability_unavailable(detail=exc.detail, trace_id=exc.trace_id)
    if isinstance(exc, UpstreamNotConfigured):
        return ToolRefusal.capability_unavailable(detail=exc.detail)
    if isinstance(exc, UpstreamTransportError):
        return ToolRefusal.service_unavailable(
            service="dfo-apis",
            detail=exc.detail,
            retry_after_s=_derive_retry_after_s(exc),
            trace_id=exc.trace_id,
        )
    cause = _cause(exc)
    if cause == BUILD_OVER_ANONYMOUS_CAP:
        return _over_anonymous_cap_refusal(exc)
    refusal = _refusal_by_code(exc, tool=tool)
    if refusal is not None:
        return replace(refusal, action=exc.action)
    return ToolRefusal.upstream_error(
        upstream_code=exc.code,
        detail=exc.detail,
        retry_after_s=_derive_retry_after_s(exc) if exc.retryable else None,
        # An answer with no problem document comes from a proxy, an IAM check or a body limit
        # in front of dfo-apis, and is the service's own failure as a 5xx is.
        service_failure=exc.status is None or exc.status >= 500 or exc.code is None,
        cause=cause,
        alternatives=_objects(exc.extensions.get("alternatives")),
        trace_id=exc.trace_id,
        action=exc.action,
    )


def _refusal_by_code(exc: UpstreamError, *, tool: str) -> ToolRefusal | None:
    """The refusal of a code this service has its own words for, `None` for any other."""
    if exc.code in _ARGUMENT_CODES:
        return ToolRefusal.request_invalid(
            tool=tool,
            pointer=argument_pointer(_text_member(exc.extensions, "pointer"), tool=tool),
            parameter=_text_member(exc.extensions, "parameter"),
            detail=exc.detail,
            trace_id=exc.trace_id,
        )
    if exc.code is not None and (told := _PROBLEMS.get(exc.code)) is not None:
        return _problem_refusal(exc, told, tool=tool)
    if exc.code in _WITHDRAWN_CODES:
        return ToolRefusal.version_withdrawn(
            replaced=exc.code == "version_replaced", trace_id=exc.trace_id
        )
    match exc.code:
        case "upstream_version_changed":
            refusal = ToolRefusal.upstream_version_changed(
                trace_id=exc.trace_id, retry_after_s=_derive_retry_after_s(exc)
            )
        case "service_unavailable":
            refusal = ToolRefusal.service_unavailable(
                service="a dfo-apis dependency",
                retry_after_s=_derive_retry_after_s(exc),
                detail=exc.detail,
                trace_id=exc.trace_id,
            )
        case "allowance_exhausted":
            refusal = ToolRefusal.allowance_exhausted(
                allowance=allowance_named(exc.extensions.get("params")),
                wait_s=exc.retry_after_s,
                trace_id=exc.trace_id,
            )
        case _:
            refusal = None
    return refusal
