"""Tool-facing refusal grammar.

`ToolRefusal` is the stable code/retry-mode/fix/message contract a tool
returns via `to_tool_result` instead of letting a raw `UpstreamError`
propagate. Twenty-seven codes span four retry modes (`RetryMode`), most with a
typed factory whose `fix` payload is the machine-readable detail a calling
model needs to correct and retry, wait, refresh, or give up.

`from_upstream_error` routes an apis service call failure onto this grammar.
`entity_not_found`, `entity_ambiguous`, `definition_not_held`, and
`node_not_held` come from resolver/lookup code instead, which already has
the query/role/candidates/definition_id/dcids in hand. `definition_not_held`
in particular is what a caller should raise on catching an `UpstreamError`
with `code="spec_not_found"` from the definitions door, using the id it
requested itself: `SpecNotFound`'s wire body carries that id only in
free-text `detail`, not in any structural field, so it isn't recoverable
generically from `UpstreamError` alone. `node_not_held` is never reached
through `from_upstream_error` either: the node batch route answers an unheld
dcid as a `not_held` entry, which `data_mcp.upstream.nodes` returns as data, so
this code has no
`UPSTREAM_CODE_MAP` entry -- it is unreachable there. `operation_still_processing`
is never reached through `from_upstream_error` either: its one source is
`data_mcp.upstream.operations.resolve_operation_response`, when the call deadline ends its
wait on a 202 operation without a manifest. `service_unavailable` comes from
`from_upstream_error` (apis' own `service_unavailable` code, or a
transport error), `mint_unanswered` (a mint POST sent that got no response),
`mint_not_sent` (a mint POST that failed before it was sent) and
`mint_rejoinable` (a mint POST still open that another call waits on), an
unreachable definition store (`search` and `get_data`), `get_data`'s refusals
for work the call deadline left no time for, or for a mint the mint ledger
(`data_mcp.get_data.ledger`) has no slot for (`mint_still_running`, `mint_slots_full`),
and `row_budget_full`, for a held pair or a fetched artifact whose rows the
process's frame row budget (`common.service.row_budget`) has no room for.

`skill_not_found` and `skill_resource_not_found` bypass `from_upstream_error`
too. `data_mcp.skills.client` reads the Skills API's own codes of those names
and builds each refusal with the id and path it asked for, since the problem
body carries neither as a structural field.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Self

from common.apis.dcid import ENTITY_DCID_MARKER
from common.mcp.echoed_text import truncate_value
from common.mcp.refusal import (
    MINTED_FRAME,
    SERVICE_FAILURE,
    SPEC_NOT_REGISTERED,
    RefusalEnvelope,
    RetryMode,
    detail_sentence,
    is_upstream_error_without_wait,
)
from common.mcp.refusal_result import refusal_result
from common.service.row_budget import ROW_BUDGET_RETRY_AFTER_S
from fastmcp.tools import ToolResult

from data_mcp.refusals.codes import (
    CEILING_REMEDIES,
    ENTITY_CANDIDATE_CAP,
    RETRY_MODE_BY_CODE,
    TOOL_ARGUMENTS,
    CeilingKind,
    ToolErrorCode,
)
from data_mcp.refusals.upstream_map import (
    FAILED_OPERATION_CAUSES_RETRIED_IN_PLACE,
    MEMBER_NOT_RESOLVABLE_REMEDY,
    OPERATION_FAILED_CODE,
    SPEC_ID_PREFIX,
    UPSTREAM_CODE_MAP,
    EntityCandidate,
    FacetIssue,
    argument_pointer,
    facet_issues_from,
    first_issue,
    int_member,
    issue_axes,
    objects,
    over_ceiling_kind,
    ref_alternatives,
    refusal_cause,
    refusal_code,
)
from data_mcp.upstream.errors import (
    UpstreamError,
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
    "member_cardinality": "member series",
    "candidate_window": "candidate series",
}


@dataclass(frozen=True, kw_only=True)
class ToolRefusal:
    """A tool's structured refusal, built by one of its typed factories."""

    code: ToolErrorCode
    message: str
    fix: dict[str, Any]
    upstream_code: str | None = None
    retry_after_s: float | None = None
    # `to_tool_result` logs it and leaves it out of the result.
    trace_id: str | None = None
    capability_version: str | None = None

    @property
    def retry_mode(self) -> RetryMode:
        if is_upstream_error_without_wait(self.code, self.retry_after_s):
            # `RETRY_MODE_BY_CODE` pins this code to `retry_after_delay`, which fits
            # the six other `upstream_error` instances: every one of them has a
            # numeric wait.
            return RetryMode.DO_NOT_RETRY
        if self.code is ToolErrorCode.DEFAULT_FACET_UNDEFINED:
            # apis' `retryable` says whether the same request might succeed
            # (`dfo_platform/problem.py`). When it can't, a changed request can
            # only when an issue lists values to change to.
            if self.fix.get("retryable"):
                return RetryMode.RETRY_AFTER_DELAY
            if any(issue["alternatives"] for issue in self.fix.get("issues", [])):
                return RetryMode.CORRECT_AND_RETRY
            return RetryMode.DO_NOT_RETRY
        return RETRY_MODE_BY_CODE[self.code]

    def envelope(self) -> RefusalEnvelope:
        """This refusal's envelope: everything but `trace_id` and `capability_version`."""
        return RefusalEnvelope(
            code=self.code.value,
            retry_mode=self.retry_mode,
            message=self.message,
            fix=self.fix,
            retry_after_s=self.retry_after_s,
            upstream_code=self.upstream_code,
        )

    @classmethod
    def facet_not_available(
        cls,
        *,
        issues: Sequence[FacetIssue],
        detail: str | None = None,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # `mint.py`'s `classify_mint_exception` sets only `issues`
        # for this code, never a top-level `pointer`/`alternatives` — the
        # failed ref itself has no machine-readable field anywhere, only
        # `detail` prose. A failed operation with no stored refusal carries no
        # `issues`, and search omits `alternatives` for an axis with no live
        # value, so the message points at alternatives only when `issues` lists
        # some, and otherwise states the axis and that none was listed, which is
        # all the body shows.
        axes = [i.axis for i in issues if i.axis]
        named = f"The {' and '.join(axes)} value" if axes else "The facet value"
        sentences = [f"{named} asked for is not held."]
        sentences += [line for issue in issues if (line := _facet_issue_sentence(issue))]
        if detail:
            sentences.append(detail_sentence(detail))
        offered = next((i for i in issues if i.axis and i.alternatives), None)
        if offered is not None:
            sentences.append(
                f'Call get_data again with one in scope.facets, e.g. {{"{offered.axis}": '
                f'{{"ref": "{offered.alternatives[0].ref}"}}}}.'
            )
        else:
            sentences.append("No other value was listed.")
        message = " ".join(sentences)
        return cls(
            code=ToolErrorCode.FACET_NOT_AVAILABLE,
            message=message,
            fix={"issues": [asdict(i) for i in issues], "detail": detail},
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def default_facet_undefined(
        cls,
        *,
        issues: Sequence[FacetIssue],
        detail: str | None,
        retryable: bool,
        spec_id: str | None = None,
        entities: Mapping[str, Sequence[str]] | None = None,
        places: str | None = None,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # Relays apis' `detail`, `issues[]` (each with its own code and
        # detail) and `retryable` in `fix`. The message names what was asked
        # for; `get_data` adds the spec_id and the places it was minting, which
        # the operation-poll path does not have.
        sentences = [
            f"The platform refused {spec_id or 'the requested data'}"
            f"{f' for {places}' if places else ''}."
        ]
        if detail:
            sentences.append(detail_sentence(detail))
        sentences += [line for issue in issues if (line := _facet_issue_sentence(issue))]
        # The sentence `retry_mode` reads off `retryable` and the issues' alternatives.
        offered = next((i for i in issues if i.axis and i.alternatives), None)
        if retryable:
            sentences.append("The same request may work later: wait a moment, then repeat it.")
        elif offered is not None:
            sentences.append(
                f'Call get_data again with one of them in scope.facets, e.g. {{"{offered.axis}": '
                f'{{"ref": "{offered.alternatives[0].ref}"}}}}.'
            )
        else:
            sentences.append("Repeating the request will not help.")
        message = " ".join(sentences)
        fix: dict[str, Any] = {
            "issues": [asdict(i) for i in issues],
            "detail": detail,
            "retryable": retryable,
        }
        if spec_id is not None:
            fix["spec_id"] = spec_id
        if entities is not None:
            fix["entities"] = {role: list(refs) for role, refs in entities.items()}
        return cls(
            code=ToolErrorCode.DEFAULT_FACET_UNDEFINED,
            message=message,
            fix=fix,
            trace_id=trace_id,
            capability_version=capability_version,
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
        capability_version: str | None = None,
    ) -> Self:
        # `OverCeilingError` (`src/materialise/errors.py`) and
        # `classify_mint_exception` (`mint.py`) carry
        # `row_count`/`distinct_counts_by_role` only in `detail` prose
        # (`window.py`), never as structured fields, and the entity
        # sets behind them are discarded before `Coverage` is even built
        # (`ceiling.py`). `ceiling_kind` is a second, independent signal: a
        # member-cardinality or candidate-window ceiling is fixed by the
        # spec_id's own five-tuple and slots, so only a row, byte or request
        # ceiling narrows with `scope.entities` and `scope.window`.
        # `frames/register.py` raises this factory for its own local
        # row-count ceiling with no upstream code to dispatch on, which is what
        # the "rows" default is for. `None` is a ceiling of unknown kind (a body
        # that names no kind this module maps), which `fix` leaves out, so no
        # caller reads it as one that narrows with scope.
        detail_sep = "" if detail.endswith(".") else "."
        # `remedy`, when set, is the one sentence a caller-facing close can
        # append verbatim: unlike `detail` (upstream's own prose about what
        # was over the ceiling), it is written for the end user, plain
        # words already, naming the thing they can actually do about it --
        # `harness.graph.nodes.execute._failed_step`/`narrate` read it off `fix` and
        # place it in the turn's closing text by code, not by asking a
        # narrator model to restate it.
        remedy = CEILING_REMEDIES.get(ceiling_kind) if ceiling_kind is not None else None
        if ceiling_kind is None:
            lead = f"The request is too large to serve: {detail}{detail_sep}"
        else:
            noun = _CEILING_NOUNS[ceiling_kind]
            needs = f"too many {noun}" if count is None else f"{count:,} {noun}"
            over = f", over the {cap:,} one request can serve" if cap is not None else ""
            lead = f"The request needs {needs}{over}: {detail}{detail_sep}"
        if remedy is not None:
            message = f"{lead} {remedy}"
        elif ceiling_kind is None:
            message = lead
        else:
            message = f"{lead} Narrow the scope and retry."
        # `count` and `cap` are absent on the deployment's own member-cardinality
        # branch, where the enumeration can't page fast enough to produce a
        # count at all -- that's "unknown", not "zero", so the keys are left
        # out of `fix` rather than carrying a default that would read as zero.
        # They are in the ceiling's own unit, so a ceiling of unknown kind
        # carries neither.
        fix: dict[str, Any] = {"detail": detail}
        if ceiling_kind is not None:
            fix["ceiling_kind"] = ceiling_kind
            if count is not None:
                fix["count"] = count
            if cap is not None:
                fix["cap"] = cap
        if remedy is not None:
            fix["remedy"] = remedy
        return cls(
            code=ToolErrorCode.OVER_CEILING,
            message=message,
            fix=fix,
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def capability_unavailable(
        cls,
        *,
        detail: str | None,
        option: str | None = None,
        trace_id: str | None = None,
        capability_version: str | None = None,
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
                capability_version=capability_version,
            )
        return cls(
            code=ToolErrorCode.CAPABILITY_UNAVAILABLE,
            message=(
                f"The {option!r} option isn't live: {detail}. Do not retry with "
                f"{option!r}; the call without it is still served."
            ),
            fix={"detail": detail, "option": option},
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def upstream_version_changed(
        cls, *, capability_version: str | None, trace_id: str | None = None
    ) -> Self:
        # apis raises it when a source's revision, or a rate table's
        # provenance, moved during materialisation and its own retry did not
        # converge (`materialise/revision.py`, `materialise/rate_tables.py`).
        # This is the synchronous mint's refusal; a queued operation that fails
        # on it is retried in place (`FAILED_OPERATION_CAUSES_RETRIED_IN_PLACE`).
        return cls(
            code=ToolErrorCode.UPSTREAM_VERSION_CHANGED,
            message=(
                "The source data refreshed while it was being retrieved, so the frame could "
                "not be built from one consistent version. Run the request again."
            ),
            fix={"capability_version": capability_version},
            capability_version=capability_version,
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
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # `not_held` is `data_mcp.upstream.resolution`'s `NotHeld` outcome: `query` names a real
        # entity, but this deployment's graph holds no node for it, so no data can bind it.
        # `memberless_kind` is a group or region of that kind that resolved with no member
        # country, so it scopes nothing. Both set `fix.not_held`, which makes "resolved, but
        # unusable here" machine-readable the way `had_near_matches` makes the
        # near-miss/total-whiff distinction readable, and `entity_type` names the kind where
        # the door gave one; a `not_held` entity has none.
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
        return cls(
            code=ToolErrorCode.ENTITY_NOT_FOUND,
            message=message,
            fix=fix,
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def entity_ambiguous(
        cls,
        *,
        role: str,
        query: str,
        candidates: Sequence[EntityCandidate],
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # `candidates` arrives here uncapped (`resolution.Ambiguous.candidates`), so `total` is the real count this refusal can see --
        # counted before `ENTITY_CANDIDATE_CAP` narrows what's actually shown. Interpolating
        # `len(capped)` here instead would state the capped count as if it were the true one:
        # a name matching nine held countries would tell the model "ambiguous among 5
        # candidates" with nothing marking the list partial, and the correct entity could be
        # the uncounted seventh.
        total = len(candidates)
        capped = list(candidates)[:ENTITY_CANDIDATE_CAP]
        # True when `ENTITY_CANDIDATE_CAP` cut the list, so the model is picking from a list
        # that may not include the entity it meant.
        list_truncated = total > len(capped)
        shown = f"{len(capped)} of {total}" if len(capped) < total else str(len(capped))
        # Each candidate's `entity`, its dcid behind `ENTITY_DCID_MARKER`, rides beside its
        # label in the message itself, not only in `fix["candidates"]`: a client that shows the
        # model only `content` (an external caller with no `structuredContent` surface, see the
        # module docstring) still needs the exact string `get_data` takes in place of the name.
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
                "truncated": list_truncated,
            },
            trace_id=trace_id,
            capability_version=capability_version,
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
        capability_version: str | None = None,
    ) -> Self:
        """An upstream call that failed. `service_failure` is true when the service
        itself failed, and `fix.kind` then says so (`SERVICE_FAILURE`). `cause` and
        `alternatives` are the refusal's own `cause.code` and `alternatives`
        (`{ref, label}`, or a `/v2` alternative with its ready request), carried in
        `fix` where it states them, as a whole request's refusal does."""
        message = (
            f"Upstream call failed ({upstream_code or 'unclassified'}): {detail}. "
            f"Retry after {retry_after_s:.1f}s."
            if retry_after_s is not None
            else f"Upstream call failed ({upstream_code or 'unclassified'}): {detail}. "
            "Upstream marked this non-retryable; a repeated call is unlikely to succeed unmodified."
        )
        return cls(
            code=ToolErrorCode.UPSTREAM_ERROR,
            message=message,
            fix={
                "detail": detail,
                **({"kind": SERVICE_FAILURE} if service_failure else {}),
                **({"cause": cause} if cause else {}),
                **({"alternatives": [dict(a) for a in alternatives]} if alternatives else {}),
            },
            upstream_code=upstream_code,
            retry_after_s=retry_after_s,
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def upstream_response_unusable(
        cls,
        *,
        detail: str,
        trace_id: str | None = None,
        capability_version: str | None = None,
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
            capability_version=capability_version,
        )

    @classmethod
    def service_unavailable(
        cls,
        *,
        service: str,
        retry_after_s: float,
        detail: str | None = None,
        trace_id: str | None = None,
        capability_version: str | None = None,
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
            capability_version=capability_version,
        )

    @classmethod
    def definition_not_held(
        cls,
        *,
        definition_id: str,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # `definition_not_held` means the store answered and holds no such id,
        # distinct from `service_unavailable`, where the store itself is down.
        return cls(
            code=ToolErrorCode.DEFINITION_NOT_HELD,
            message=(
                f"No dataset definition has spec_id {definition_id}. Use a spec_id a search "
                "result printed, or run search again for the question."
            ),
            fix={"definition_id": definition_id, "next_step": "search"},
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def open_role_unavailable(
        cls,
        *,
        pointer: str | None,
        detail: str | None,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # Search refuses a `dataset_resubmit` with this 422 when the posted
        # identity holds a role open and the StatVars the definition elects
        # declare no role on that axis. `pointer` is
        # the identity's `open_roles` and `detail` names the axis. The same
        # identity refuses the same way every time. A fresh `search` asking for
        # the role elects whichever source breaks the measure down by it.
        stated = f": {detail}" if detail else ""
        return cls(
            code=ToolErrorCode.OPEN_ROLE_UNAVAILABLE,
            message=(
                f"This definition can no longer give one series per member of the role "
                f"its identity holds open{stated}. Search again for the breakdown and "
                "use the spec_id it returns."
            ),
            fix={"pointer": pointer, "detail": detail, "next_step": "search"},
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def request_invalid(
        cls,
        *,
        tool: str,
        pointer: str | None,
        detail: str | None,
        role: str | None = None,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # `pointer` is a JSON Pointer into `tool`'s arguments, naming the one at
        # fault. `role` is `invalid_role_ref`/`role_incompatible`'s own addition
        # (`mint.py`), which the message names. `fix` takes the shape of the
        # combined server's validation refusal: the tool, one `field: problem`
        # line, and the arguments the tool accepts (`TOOL_ARGUMENTS`).
        stated = detail_sentence(str(detail))
        if pointer and pointer.startswith(_FACETS_POINTER):
            close = _FACETS_CLOSE
        elif pointer:
            close = "Correct that argument and retry."
        else:
            close = "Correct the argument and retry."
        if pointer and role:
            message = f"The request was invalid at {pointer} (role {role!r}): {stated} {close}"
        elif pointer:
            message = f"The request was invalid at {pointer}: {stated} {close}"
        else:
            message = f"The request was invalid: {stated} {close}"
        field = ".".join(pointer.strip("/").split("/")) if pointer else None
        return cls(
            code=ToolErrorCode.REQUEST_INVALID,
            message=message,
            fix={
                "tool": tool,
                "problems": [f"{field}: {detail}" if field else str(detail)],
                "accepted": list(TOOL_ARGUMENTS[tool]),
            },
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def spec_not_registered(
        cls, *, tool: str, spec_id: str, upstream_code: str | None, detail: str | None
    ) -> Self:
        """dfo-apis' importer refused the version 1 definition of `spec_id`, which `tool`
        was passed alone, so no `/v2` dataset reads it. Its message names `tool`, whose
        caller never asked for an import. The same id reaches the same refusal, so
        it names no delay. It shares `upstream_error` with an upstream service's own
        failures, and `fix.kind` (`SPEC_NOT_REGISTERED`) tells it apart. Another
        definition gets past it, and waiting on the service does not."""
        return cls(
            code=ToolErrorCode.UPSTREAM_ERROR,
            message=(
                f"{tool} cannot read {spec_id}: the platform refused its definition "
                f"({upstream_code or 'unclassified'}): {detail}. This spec_id cannot be read, "
                "and repeating the call reaches the same refusal."
            ),
            fix={"kind": SPEC_NOT_REGISTERED, "tool": tool, "problems": [f"{spec_id}: {detail}"]},
            upstream_code=upstream_code,
        )

    @classmethod
    def node_not_held(
        cls,
        *,
        dcids: Sequence[str],
        trace_id: str | None = None,
        capability_version: str | None = None,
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
            capability_version=capability_version,
        )

    @classmethod
    def frame_integrity_failed(cls, *, spec_id: str, content_version: str, reason: str) -> Self:
        # Raised by `data_mcp.frames.register.materialise_and_register`'s own cache check:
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
    def spec_not_exportable(
        cls,
        *,
        detail: str,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # Upstream's own raise site (`adapter.resolve_definition_members`, 409) fires when
        # a described-arm ask enumerates no member consistent with its own five-tuple and
        # slots against the graph -- a fact about the graph, not a retryable argument
        # mistake. `get_data` maps it through here rather than guessing at this outcome
        # itself ahead of the call.
        detail_sep = "" if detail.endswith(".") else "."
        return cls(
            code=ToolErrorCode.SPEC_NOT_EXPORTABLE,
            message=(
                f"This spec can't be exported: {detail}{detail_sep} This is a dead end for "
                "this definition -- search again for a narrower or different ask."
            ),
            fix={"detail": detail},
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def rollup_not_summable(
        cls,
        *,
        axes: Sequence[str],
        detail: str | None,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # apis refuses a `get_data(stat_vars="sum")` mint with this code when the
        # family's StatVars cannot be added into one total: two members are distinct
        # measures with the same codes (gross and net), a member has no decoded code, or
        # the rows span several sources (`datasets_api/groupby.py`). The 422 names the
        # axis in `issues[].axis` and the precondition in `detail` prose. A summed mint
        # that ran as an operation reports both when apis stored its refusal, and
        # otherwise only the code (`cause.code`), so both can be empty. The same
        # request refuses the same way every time. `detail` stays in `fix` for
        # diagnosis. `remedy` is written for the end user, like
        # `over_ceiling`'s: it offers a breakdown by each axis other than `stat_var`
        # the sum failed on, and apis names `provenance` when the rows span
        # several sources. The message's last sentence is for a caller that sets
        # `stat_vars` itself.
        axis_list = list(axes)
        remedy = "Ask about one of the series it combines instead of the total"
        breakdown_axes = [
            "source" if axis == "provenance" else axis for axis in axis_list if axis != "stat_var"
        ]
        if breakdown_axes:
            remedy = f"{remedy}, or for the figures broken down by {' or '.join(breakdown_axes)}"
        remedy = f"{remedy}."
        return cls(
            code=ToolErrorCode.ROLLUP_NOT_SUMMABLE,
            message=(
                "The series in this dataset can't be added into one total: a total could "
                f"count the same amount twice or merge different measures. {remedy} "
                "Repeating the call refuses the same way. A get_data call with stat_vars "
                '"separate" returns the series one by one.'
            ),
            fix={"axes": axis_list, "detail": detail, "remedy": remedy},
            trace_id=trace_id,
            capability_version=capability_version,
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
        capability_version: str | None = None,
    ) -> Self:
        # Raised by `data_mcp.upstream.operations.resolve_operation_response` once a mint's own
        # 202 operation has not produced a manifest within its share of the call
        # deadline (`CallBudget.post_mint_reserve_s` is kept back). apis'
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
            capability_version=capability_version,
        )

    @classmethod
    def mint_unanswered(
        cls,
        *,
        spec_id: str,
        elapsed_s: float,
        retry_after_s: float,
        waits_out_sync_mint: bool,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # Raised by `data_mcp.get_data.mint._send_mint` on an `UpstreamTransportError` after the mint
        # POST's body was written out: a timeout, whether its own
        # `CallBudget.mint_timeout_s` cap or the call deadline ended it, or a connection
        # that broke before the answer. A POST that failed before its body was written
        # refuses `mint_not_sent`. A mint within apis' sync budget runs inline and keeps
        # running after its client leaves, with no operation record. Only a mint over
        # that budget becomes an operation a repeat submit rejoins
        # (`datasets_api.operations.submit.submit_over_budget`). A repeat call is
        # therefore safe but may run the request again. `waits_out_sync_mint` is
        # `CallBudget.waits_out_sync_mint`: when the call's mint cap is shorter than
        # apis' own synchronous mint timeout, the mint ledger holds the mint until that
        # timeout and `retry_after_s` is the time left.
        # apis' mint route materialises a repeat from the start, so a slow inline
        # mint runs out of time on every repeat, and the message names a narrower scope
        # as the way through.
        prefix = f"The mint for {spec_id!r} got no answer after {elapsed_s:.0f}s. "
        if waits_out_sync_mint:
            message = (
                f"{prefix}dfo-apis may still be running it. Calling get_data again with the "
                "same spec_id and scope is safe: a mint dfo-apis moved to a background "
                "operation is picked up while the dataset's coverage is unchanged, and "
                f"otherwise the request runs again. Retry after {retry_after_s:.1f}s."
            )
        else:
            message = (
                f"{prefix}dfo-apis may still be running it upstream for up to "
                f"{retry_after_s:.0f}s more, and this server instance refuses the same "
                "spec_id and scope until then. A call after that, or one that reaches "
                "another instance, runs the request again from the start, and a request "
                "this large can run out of time the same way on every call. A narrower "
                "scope, such as fewer entities or a shorter window, mints faster. Retry "
                f"after {retry_after_s:.1f}s."
            )
        return cls(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message=message,
            fix={"service": "dfo-apis", "spec_id": spec_id, "elapsed_s": round(elapsed_s, 1)},
            retry_after_s=retry_after_s,
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def mint_not_sent(
        cls,
        *,
        spec_id: str,
        retry_after_s: float,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # Raised by `data_mcp.get_data.mint._send_mint` when the mint POST failed before its body was
        # written out: a refused or timed-out connection, a pool timeout, or a call
        # cancelled first. dfo-apis received nothing, so no build started, the mint
        # ledger frees the call's slot at once, and a repeat after a short wait is safe.
        # Also raised by `_post_mint` and `posted_in_background` for a call made once
        # the process lifecycle's gate has shut, which sends and joins no POST.
        return cls(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message=(
                f"The mint for {spec_id!r} did not reach dfo-apis, so no build "
                "started. Calling get_data again with the same spec_id and scope is safe. "
                f"Retry after {retry_after_s:.1f}s."
            ),
            fix={"service": "dfo-apis", "spec_id": spec_id},
            retry_after_s=retry_after_s,
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def mint_rejoinable(
        cls,
        *,
        spec_id: str,
        waited_s: float,
        retry_after_s: float,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # Raised by `get_data.mint._OpenPost.left_unanswered` for a call, the POST's
        # sender or one that joined it, whose own deadline ended while the mint POST of
        # the same request stays open because another call waits on it, and by
        # `_post_mint` for an outside call refused a seat among the calls joining one.
        # This server instance does not refuse a repeat call: it joins the POST while it
        # runs, and once it has ended finds the frame the mint built or meets the ledger.
        # `waited_s` is how long this call waited on the POST.
        return cls(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message=(
                f"The mint for {spec_id!r} with this scope is still running: this call "
                f"waited {waited_s:.0f}s for its answer, and another call waiting on it "
                "keeps it open. Calling get_data again with the same spec_id and scope "
                "joins it while it runs; once it has ended, a repeat finds the frame it "
                "built or says how long to wait before the request can run again. Retry "
                f"after {retry_after_s:.1f}s."
            ),
            fix={"service": "dfo-apis", "spec_id": spec_id, "waited_s": round(waited_s, 1)},
            retry_after_s=retry_after_s,
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def mint_still_running(
        cls,
        *,
        spec_id: str,
        started_s_ago: float,
        retry_after_s: float,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # Raised by `MintLedger.admit_within` for a mint whose request matches one the
        # ledger holds: a repeat call would start the same work in apis a second time.
        return cls(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message=(
                f"A get_data call with spec_id {spec_id!r} and this scope started a mint "
                f"{started_s_ago:.0f}s ago that dfo-apis may still be running, and this "
                "server instance does not start the same mint twice. A call after the "
                "wait, or one that reaches another instance, runs the request again from "
                "the start, and a request this large can run out of "
                "time the same way on every call. A narrower scope, such as fewer entities "
                f"or a shorter window, mints faster. Retry after {retry_after_s:.1f}s."
            ),
            fix={
                "service": "dfo-apis",
                "spec_id": spec_id,
                "started_s_ago": round(started_s_ago, 1),
            },
            retry_after_s=retry_after_s,
            trace_id=trace_id,
            capability_version=capability_version,
        )

    @classmethod
    def mint_slots_full(
        cls,
        *,
        limit: int,
        retry_after_s: float,
        waiting_ahead: int = 0,
        post_open: bool = False,
        trace_id: str | None = None,
        capability_version: str | None = None,
    ) -> Self:
        # Raised by `MintLedger.admit_within` when no slot came free for the call within
        # its wait. `post_open` says a held mint's POST was still open then, so a mint is
        # in flight and may answer at any moment. Otherwise every held mint got no
        # answer and keeps its place until dfo-apis finishes it. `waiting_ahead` is the
        # calls queued before it when it gave up: with any, the free slots went to them,
        # which the message and `fix` say.
        fix: dict[str, Any] = {"service": "dfo-apis", "limit": limit, "post_open": post_open}
        if post_open:
            message = (
                f"This server runs at most {limit} dataset mints in dfo-apis at once, and a "
                "mint is in flight, so no place came free in time. "
                f"Retry after {retry_after_s:.1f}s."
            )
        elif waiting_ahead:
            message = (
                f"This server runs at most {limit} dataset mints in dfo-apis at once, and "
                f"{waiting_ahead} earlier "
                f"{'call is' if waiting_ahead == 1 else 'calls are'} waiting for the next "
                "free places. "
                f"Retry after {retry_after_s:.1f}s."
            )
        else:
            message = (
                "This server is already running as many dataset mints in dfo-apis as it "
                f"allows at once ({limit}). A mint that got no answer keeps its place until "
                f"dfo-apis finishes it. Retry after {retry_after_s:.1f}s."
            )
        if waiting_ahead:
            fix["waiting_ahead"] = waiting_ahead
        return cls(
            code=ToolErrorCode.SERVICE_UNAVAILABLE,
            message=message,
            fix=fix,
            retry_after_s=retry_after_s,
            trace_id=trace_id,
            capability_version=capability_version,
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
    def export_over_ceiling(cls, *, export_format: str, count: int | None, cap: int | None) -> Self:
        """A CSV or xlsx export of a frame with more rows than either holds. Parquet has no
        row ceiling, so `fix` names it."""
        size = f" ({count:,} rows; at most {cap:,})" if count is not None and cap else ""
        return cls(
            code=ToolErrorCode.OVER_CEILING,
            message=(
                f"This frame has too many rows for {export_format}{size}. "
                'Call export_data again with format="parquet".'
            ),
            fix={"format": "parquet"},
        )

    @classmethod
    def allowance_exhausted(cls, *, retry_after_s: float | None, detail: str | None) -> Self:
        """The caller has spent today's allowance of new exported files."""
        return cls(
            code=ToolErrorCode.ALLOWANCE_EXHAUSTED,
            message=(
                "This client has used today's allowance of new exported files"
                f"{f': {detail}' if detail else ''}. It resets at the next UTC midnight; "
                "files exported earlier keep their links."
            ),
            fix={},
            retry_after_s=retry_after_s,
        )

    @classmethod
    def provenance_unavailable(cls, *, spec_id: str) -> Self:
        """A derived frame stored without a recipe, so its sources cannot be named. The
        caller's `spec_id` is echoed capped (`echoed_text.truncate_value`)."""
        return cls(
            code=ToolErrorCode.PROVENANCE_UNAVAILABLE,
            message=(
                f"{truncate_value(spec_id)!r} was stored without the record of how it was "
                "made, so its "
                "sources and their licences cannot be named, and it cannot be exported."
            ),
            fix={},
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
    def rendering_not_recorded(
        cls, *, spec_id: str, content_version: str, options: Sequence[str]
    ) -> Self:
        """The frame's mint record holds `options` no stored version's file is read with,
        so no stored version is known to hold its rows."""
        return cls(
            code=ToolErrorCode.RENDERING_NOT_RECORDED,
            message=(
                f"The frame {spec_id}, {content_version} was fetched with {', '.join(options)}, "
                "which cannot be exported. Call get_data for the same data without those "
                "options and pass that frame_ref."
            ),
            fix={"next_step": "get_data", "options": list(options)},
        )

    @classmethod
    def derived_dataset_unavailable(cls, *, asks: Sequence[str]) -> Self:
        """`get_data` reads a stored dataset as it stands, and the call `asks` for a
        derived one: a changed `scope`, a sum (`stat_vars`), a `breakdown` or a cut of
        party totals (`without_party_totals`), each named by its argument. No service
        builds a derived dataset for this deployment yet, so the call makes no request."""
        named = list(asks)
        return cls(
            code=ToolErrorCode.DERIVED_DATASET_UNAVAILABLE,
            message=(
                f"This call sets {', '.join(named)}, which needs a derived dataset, and "
                "this deployment cannot build one yet. Call get_data with the spec_id "
                "alone to read the dataset as stored, or first get a dataset that holds "
                "what you want, by search or by editing this one with resolve_definition "
                "where it is offered, and read that."
            ),
            fix={"asks": named},
        )

    @classmethod
    def licence_not_redistributable(cls, *, detail: str | None) -> Self:
        """A source of the frame is listed as one whose licence forbids redistribution."""
        return cls(
            code=ToolErrorCode.LICENCE_NOT_REDISTRIBUTABLE,
            message=(
                "A source of this frame does not allow its data to be redistributed, so "
                f"the frame cannot be exported{f': {detail}' if detail else ''}."
            ),
            fix={},
        )

    @classmethod
    def skill_not_found(
        cls,
        *,
        skill_id: str,
        trace_id: str | None = None,
        capability_version: str | None = None,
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
            capability_version=capability_version,
        )

    @classmethod
    def skill_resource_not_found(
        cls,
        *,
        skill_id: str,
        path: str,
        trace_id: str | None = None,
        capability_version: str | None = None,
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
            capability_version=capability_version,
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


def _facet_issue_sentence(issue: FacetIssue) -> str:
    """One facet issue in words: its own detail, then the values its axis takes in place
    of the one refused, each as `ref (label)`."""
    sentences = [detail_sentence(issue.detail)] if issue.detail else []
    if issue.alternatives:
        named = ", ".join(f"{a.ref} ({a.label})" for a in issue.alternatives)
        among = ", among others" if issue.truncated else ""
        sentences.append(f"{issue.axis or 'The axis'} takes {named}{among}.")
    return " ".join(sentences)


def _derive_retry_after_s(exc: UpstreamError) -> float:
    """Wait at least as long as the failed attempt sequence already took.

    Heuristic: `elapsed_s` (filled in by the retry loop, per `errors.py`'s own
    docstring) floored at 1.0s so a first-attempt failure still gets a sane wait.
    """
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
    fields, with `upstream_code`, `retry_after_s` and `capability_version` only when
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
    return refusal_result(
        refusal.envelope(),
        preamble=preamble,
        structured_extra=(
            {}
            if refusal.capability_version is None
            else {"capability_version": refusal.capability_version}
        ),
    )


def _request_invalid_refusal(exc: UpstreamError, *, tool: str) -> ToolRefusal:
    """`request_invalid` itself sets a top-level `pointer` with no `issues`.
    `invalid_role_ref`/`role_incompatible` set no top-level `pointer`,
    carrying the offending scope role instead in a single-entry `issues[]`
    (`mint.py`'s `InvalidRoleRef`/`RoleIncompatible` branches) — `role` stays
    unset for the plain shape, which names no axis. The pointer is rebased onto
    the tool's own arguments (`argument_pointer`).
    """
    pointer = exc.extensions.get("pointer")
    role = None
    if pointer is None:
        issue = first_issue(exc.extensions)
        pointer = issue.get("pointer")
        role = issue.get("axis")
    if isinstance(pointer, str):
        pointer = argument_pointer(pointer, tool=tool)
    return ToolRefusal.request_invalid(
        tool=tool,
        pointer=pointer,
        role=role,
        detail=exc.detail,
        trace_id=exc.trace_id,
        capability_version=exc.capability_version,
    )


def _definition_not_reproducible_refusal(exc: UpstreamError, *, tool: str) -> ToolRefusal:
    """`DefinitionNotReproducible` (`mint_errors.py`) names the spec_id in
    `issues[].member` and each entity role the stored identity binds and the
    graph's current account of the StatVar no longer declares in an
    `issues[].axis` (`adapter.py`'s `check_reproducible`). The caller is
    `get_data`, which takes a spec_id and can only edit `scope.entities`, so
    the message points to the two moves `get_data` can make: rerun `search`
    for a fresh spec_id, or retry `get_data` with those roles left out of
    `scope.entities`. A body that names no role, such as a failed operation
    with no stored refusal, offers only the `search` move. `fix` takes
    `request_invalid`'s shape, with one problem per role, or one on `spec_id`
    when the body names none.
    """
    roles = list(dict.fromkeys(issue_axes(exc.extensions)))
    problems = [
        f"scope.entities.{role}: the source no longer declares this role" for role in roles
    ] or ["spec_id: the stored definition binds an entity role the source no longer declares"]
    fix = {"tool": tool, "problems": problems, "accepted": list(TOOL_ARGUMENTS[tool])}
    rerun = "Run search again without the role phrase and use the spec_id it returns."
    if roles:
        named = ", ".join(roles)
        fields = " and ".join(f"scope.entities.{role}" for role in roles)
        message = (
            f"The stored definition cannot be rebuilt: at {fields}, the source no longer "
            f"declares this role. {rerun} Or call get_data again with scope.entities, "
            f"leaving out {named}."
        )
    else:
        message = (
            "The stored definition cannot be rebuilt: at spec_id, the stored definition "
            f"binds an entity role the source no longer declares. {rerun}"
        )
    return ToolRefusal(
        code=ToolErrorCode.REQUEST_INVALID,
        message=message,
        fix=fix,
        trace_id=exc.trace_id,
        capability_version=exc.capability_version,
    )


def _rollup_not_summable_refusal(exc: UpstreamError) -> ToolRefusal:
    """`RollupNotSummableError`'s refusal names its axis in `issues[]`. A failed
    operation whose body names no axis carries only its refusal's code, and its
    `detail` is the poll route's sentence about the operation, which says
    nothing of the refusal and stays out of `fix`.
    """
    axes = issue_axes(exc.extensions)
    carries_refusal = bool(axes) or exc.code != OPERATION_FAILED_CODE
    return ToolRefusal.rollup_not_summable(
        axes=axes,
        detail=exc.detail if carries_refusal else None,
        trace_id=exc.trace_id,
        capability_version=exc.capability_version,
    )


def _member_not_resolvable_refusal(exc: UpstreamError) -> ToolRefusal:
    """`member_not_resolvable` as a refusal listing its StatVars in `fix`.

    Each issue names one StatVar or spec_id whose graph arcs could not be resolved in
    `member`: `fix.members` lists them all, and the message counts the StatVars alone,
    as indicators, since a spec_id is the dataset and no StatVar of it. The message names
    no StatVar, since a model reads it and repeats it to the user. A failed operation
    with no stored refusal carries no issues, so its refusal counts no StatVar.
    `fix.remedy` is written for the end user, like `over_ceiling`'s.
    """
    members = [
        issue["member"]
        for issue in objects(exc.extensions.get("issues"))
        if isinstance(issue.get("member"), str) and issue["member"]
    ]
    stat_vars = [member for member in members if not member.startswith(SPEC_ID_PREFIX)]
    counted = f" ({len(stat_vars):,} the graph defines inconsistently)" if stat_vars else ""
    message = (
        f"This dataset holds indicators the platform cannot confirm{counted}, so this spec "
        "can't be minted. Retrying it refuses the same way -- search again for a "
        "different ask."
    )
    return ToolRefusal(
        code=ToolErrorCode.MEMBER_NOT_RESOLVABLE,
        message=message,
        fix={"members": members, "remedy": MEMBER_NOT_RESOLVABLE_REMEDY},
        trace_id=exc.trace_id,
        capability_version=exc.capability_version,
    )


def _map_known_upstream_code(
    code: str | None, exc: UpstreamError, *, tool: str
) -> ToolRefusal | None:
    """Dispatch the upstream-exact codes to their typed factories.

    `code` is the refusal's own code (`refusal_code`). Several upstream codes
    can share one entry here — `UPSTREAM_CODE_MAP` is what narrows many wire
    codes onto few `ToolErrorCode`s, this table only needs one factory per
    `ToolErrorCode`. Returns `None` for `upstream_error` and anything
    unmapped, so the caller falls through to the `upstream_error` factory. A
    dispatch table rather than an if-chain, so a growing set of exact codes
    doesn't trip PLR0911.

    A failed operation's body carries its refusal's code, and that refusal's
    own fields only when the worker stored it, so each factory falls back on
    what it cannot read: no `issues[]`, the operation's own `detail`, and no
    `ceiling_kind`.
    """
    tool_code = UPSTREAM_CODE_MAP.get(code) if code is not None else None
    factories: dict[ToolErrorCode, Callable[[], ToolRefusal]] = {
        ToolErrorCode.FACET_NOT_AVAILABLE: lambda: ToolRefusal.facet_not_available(
            issues=facet_issues_from(exc.extensions),
            detail=exc.detail,
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        ),
        ToolErrorCode.DEFAULT_FACET_UNDEFINED: lambda: ToolRefusal.default_facet_undefined(
            issues=facet_issues_from(exc.extensions),
            detail=exc.detail,
            retryable=exc.retryable,
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        ),
        ToolErrorCode.OVER_CEILING: lambda: ToolRefusal.over_ceiling(
            # `OverCeilingError` and `ParquetSizeBoundError`
            # (`materialise/errors.py`, `materialise/formats.py`) both set
            # `detail` at every real raise site; the fallback only satisfies
            # `exc.detail`'s generic `str | None` parse-time type.
            detail=exc.detail or "the coverage ceiling was exceeded",
            ceiling_kind=over_ceiling_kind(code, exc),
            # Siblings of `ceiling_kind` in the same problem document;
            # absent on the member-cardinality branch where the enumeration
            # can't page fast enough to produce either.
            count=int_member(exc.extensions, "count"),
            cap=int_member(exc.extensions, "cap"),
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        ),
        ToolErrorCode.CAPABILITY_UNAVAILABLE: lambda: ToolRefusal.capability_unavailable(
            detail=exc.detail, trace_id=exc.trace_id, capability_version=exc.capability_version
        ),
        ToolErrorCode.UPSTREAM_VERSION_CHANGED: lambda: ToolRefusal.upstream_version_changed(
            capability_version=exc.capability_version, trace_id=exc.trace_id
        ),
        ToolErrorCode.SERVICE_UNAVAILABLE: lambda: ToolRefusal.service_unavailable(
            # Every raise site for this code emits the same generic body
            # (store, registry, graph/LLM infra, and door backpressure
            # alike), so "an apis service dependency" is what's actually
            # knowable. Most raise sites do name what's backed up in
            # `detail` (e.g. mint.py, register.py); only the search
            # engine's infra-failure path (app.py) carries none.
            service="a dfo-apis dependency",
            retry_after_s=_derive_retry_after_s(exc),
            detail=exc.detail,
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        ),
        ToolErrorCode.REQUEST_INVALID: lambda: (
            _definition_not_reproducible_refusal(exc, tool=tool)
            if code == "definition_not_reproducible"
            else _request_invalid_refusal(exc, tool=tool)
        ),
        ToolErrorCode.SPEC_NOT_EXPORTABLE: lambda: ToolRefusal.spec_not_exportable(
            detail=exc.detail or "this spec resolves to no exportable member",
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        ),
        ToolErrorCode.MEMBER_NOT_RESOLVABLE: lambda: _member_not_resolvable_refusal(exc),
        ToolErrorCode.ROLLUP_NOT_SUMMABLE: lambda: _rollup_not_summable_refusal(exc),
        ToolErrorCode.OPEN_ROLE_UNAVAILABLE: lambda: ToolRefusal.open_role_unavailable(
            pointer=exc.extensions.get("pointer"),
            detail=exc.detail,
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        ),
    }
    factory = factories.get(tool_code) if tool_code is not None else None
    return factory() if factory is not None else None


def from_upstream_error(exc: UpstreamError, *, tool: str) -> ToolRefusal:
    """Translate an apis service call failure of `tool` into the tool-facing
    refusal grammar.

    The refusal's own code (`refusal_code`) picks the refusal: the problem's
    `code`, or for a failed operation (`operation_failed`) the code of the
    refusal that failed it. A mapped code reaches its typed factory either
    way, so a deferred mint that `rollup_not_summable` failed refuses with the
    code, retry mode, and remedy of the synchronous one. An unmapped code is
    an `upstream_error` refusal relayed under that code, and its `retryable`
    flag says whether submitting the mint again could succeed. A failed
    operation whose cause is in `FAILED_OPERATION_CAUSES_RETRIED_IN_PLACE` is
    relayed the same way, always with a wait.
    """
    if isinstance(exc, UpstreamSurfaceUnavailable):
        # An unmounted surface counts as `capability_unavailable` —
        # `errors.py`'s own docstring says the id "may well exist once the
        # surface is deployed", which is `do_not_retry` framing.
        return ToolRefusal.capability_unavailable(
            detail=exc.detail, trace_id=exc.trace_id, capability_version=exc.capability_version
        )
    if isinstance(exc, UpstreamTransportError):
        # No response ever came back — closer to "the store is unreachable"
        # than to a graph/SDMX 502, so it gets `retry_after_delay` rather than
        # folding into the generic `upstream_error` bucket.
        return ToolRefusal.service_unavailable(
            service="dfo-apis",
            detail=exc.detail,
            retry_after_s=_derive_retry_after_s(exc),
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        )

    code = refusal_code(exc)
    retried_in_place = (
        exc.code == OPERATION_FAILED_CODE and code in FAILED_OPERATION_CAUSES_RETRIED_IN_PLACE
    )
    if not retried_in_place:
        mapped = _map_known_upstream_code(code, exc, tool=tool)
        if mapped is not None:
            return mapped
    # The refusal's code — the explicit `upstream_error` entry or any other,
    # including `None` — survives verbatim as `upstream_code`. `retry_mode`
    # reads a fixed `retry_after_delay` from `RETRY_MODE_BY_CODE` regardless
    # of `exc.retryable`, since the static per-code table can't vary by
    # instance. The mapped codes avoid this gap because their `retryable`
    # value is a fixed upstream constant per code, verified against real
    # apis raise sites. A failed operation records `retryable: false` for
    # a refusal whose own flag is false (apis `operations/worker.py`), so
    # a mapped cause keeps it too.
    retry_after_s = _derive_retry_after_s(exc) if exc.retryable or retried_in_place else None
    # A failure with no status, no problem document or a 5xx is the service's
    # own. A 4xx with no problem document comes from a proxy, an IAM check or a
    # body limit in front of apis, and is the service's too. A failed operation
    # retried in place names a source revision that moved, and a 4xx problem is
    # a refusal of the request under a code this service does not map.
    service_failure = not retried_in_place and (
        exc.status is None or exc.status >= 500 or exc.code is None
    )
    return ToolRefusal.upstream_error(
        upstream_code=code,
        detail=exc.detail,
        retry_after_s=retry_after_s,
        service_failure=service_failure,
        cause=refusal_cause(exc),
        alternatives=ref_alternatives(exc.extensions.get("alternatives")),
        trace_id=exc.trace_id,
        capability_version=exc.capability_version,
    )
