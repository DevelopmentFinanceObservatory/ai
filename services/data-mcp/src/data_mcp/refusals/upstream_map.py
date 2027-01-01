"""Mapping apis errors to refusal codes and facet issues."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from data_mcp.refusals.codes import CeilingKind, ToolErrorCode
from data_mcp.upstream.errors import UpstreamError


@dataclass(frozen=True, kw_only=True)
class EntityCandidate:
    """One candidate in an `entity_ambiguous` refusal."""

    dcid: str
    label: str
    type: str


@dataclass(frozen=True, kw_only=True)
class FacetAlternative:
    """One `ref`/`label` pair apis offers in place of a rejected facet."""

    ref: str
    label: str


@dataclass(frozen=True, kw_only=True)
class FacetIssue:
    """One axis's worth of a `facet_not_available` refusal.

    Mirrors apis' `ProblemIssue` (`src/dfo_platform/problem.py`):
    `mint.py`'s `classify_mint_exception` aggregates every failing axis into
    a single `issues` list before raising, so a refusal can name more than
    one axis at once.
    """

    axis: str | None
    alternatives: list[FacetAlternative]
    truncated: bool
    # The issue's own cause, when apis sends one.
    code: str | None = None
    detail: str | None = None


# Upstream codes recognised by name. `upstream_error` is listed explicitly
# rather than left implicit, so a `code="upstream_error"` refusal and a
# genuinely unmapped code both reach the same fallback branch below.
UPSTREAM_CODE_MAP: dict[str, ToolErrorCode] = {
    "facet_not_available": ToolErrorCode.FACET_NOT_AVAILABLE,
    "default_facet_undefined": ToolErrorCode.DEFAULT_FACET_UNDEFINED,
    "over_ceiling": ToolErrorCode.OVER_CEILING,
    # `parquet_size_bound` (`materialise/formats.py`'s `ParquetSizeBoundError`,
    # raised by `write_parquet`) is the same "the materialised output is too
    # big, narrow the request and retry" refusal as `over_ceiling`, just
    # measured in encoded bytes rather than row/entity count, and it carries
    # `detail` prose only, exactly like `over_ceiling` does. The `get_data`
    # tool always requests Parquet rendering, so this code is reachable on
    # every call.
    "parquet_size_bound": ToolErrorCode.OVER_CEILING,
    # `/v2`'s code for a version past dfo-apis' row ceiling (422, action `fix`).
    "too_many_rows": ToolErrorCode.OVER_CEILING,
    "capability_unavailable": ToolErrorCode.CAPABILITY_UNAVAILABLE,
    "upstream_version_changed": ToolErrorCode.UPSTREAM_VERSION_CHANGED,
    "upstream_error": ToolErrorCode.UPSTREAM_ERROR,
    "service_unavailable": ToolErrorCode.SERVICE_UNAVAILABLE,
    "allowance_exhausted": ToolErrorCode.ALLOWANCE_EXHAUSTED,
    "request_invalid": ToolErrorCode.REQUEST_INVALID,
    # `invalid_role_ref`/`role_incompatible` (both 422, `mint.py`) fire when a
    # caller names a scope role a definition doesn't accept — the single most
    # likely mistake a model makes with `get_data`, guessing at role names.
    # Both carry a single-entry `issues[]` with `pointer`/`axis` naming the
    # offending role and no top-level `pointer`, a `request_invalid`-shaped
    # refusal in every way that matters, so they share its code and factory
    # rather than inventing a new one; the mapped factory below reads `role`
    # out of that issue so a caller isn't left parsing it back out of prose.
    "invalid_role_ref": ToolErrorCode.REQUEST_INVALID,
    "role_incompatible": ToolErrorCode.REQUEST_INVALID,
    # `DefinitionNotReproducible` (`datasets_api/doors/mint_errors.py`) fires
    # when a stored definition's identity binds a scope role the graph's
    # current account of the StatVar does not declare
    # (`adapter.py`'s `check_reproducible`). Its `issues[]` names the spec_id
    # as `member` and each undeclared role as `axis`, with no `pointer`, so
    # this shares `request_invalid`'s code but not its pointer/role factory;
    # the mapped factory below reads `member` for `spec_id` and every `axis`
    # for `roles`.
    "definition_not_reproducible": ToolErrorCode.REQUEST_INVALID,
    # `SpecNotExportable` (`datasets_api/doors/mint_errors.py`, 409) fires when a
    # described-arm ask enumerates no member consistent with its own five-tuple and slots
    # against the graph.
    "spec_not_exportable": ToolErrorCode.SPEC_NOT_EXPORTABLE,
    # `member_not_resolvable` (422, not retryable) fires when the definition's StatVars
    # cannot be resolved as it stands: the graph's arcs for a member are inconsistent,
    # so the platform cannot confirm what the member measures and does not mint the
    # spec. `_member_not_resolvable_refusal` names the StatVars.
    "member_not_resolvable": ToolErrorCode.MEMBER_NOT_RESOLVABLE,
    # `RollupNotSummableError` (`datasets_api/doors/mint_errors.py`, 422): a
    # `get_data(stat_vars="sum")` mint over StatVars that do not add into one total.
    "rollup_not_summable": ToolErrorCode.ROLLUP_NOT_SUMMABLE,
    # dfo-apis' answer and dataset routes (422, `search`, `resolve_definition`): the
    # definition holds open a role the elected StatVars do not declare.
    "open_role_unavailable": ToolErrorCode.OPEN_ROLE_UNAVAILABLE,
    # A 410 of every `/v2` route that reads a version: its data were withdrawn, with no
    # version in its place or a corrected one. No service failed.
    "version_withdrawn": ToolErrorCode.VERSION_WITHDRAWN,
    "version_replaced": ToolErrorCode.SNAPSHOT_REVOKED,
}


def facet_issues_from(extensions: Mapping[str, Any]) -> list[FacetIssue]:
    """Datasets aggregates failing axes into `issues[]`; Search sets a single
    top-level `pointer`/`alternatives` pair with no `issues` array — both
    wire shapes are live for a client that calls both surfaces.
    """
    raw_issues = objects(extensions.get("issues"))
    if raw_issues:
        return [_facet_issue_from_raw(raw) for raw in raw_issues]
    # `search/engine/region/facet_refusals.py` sets `pointer`
    # unconditionally on every raise but collapses `alternatives` to `None`
    # (omitted from the wire) whenever the failing axis has zero live
    # values — `pointer` is the reliable signal, so the branch keys off it,
    # not off `alternatives`.
    pointer = extensions.get("pointer")
    if not isinstance(pointer, str):
        return []
    return [
        FacetIssue(
            axis=pointer.rsplit("/", 1)[-1],
            alternatives=_facet_alternatives_from_raw(extensions.get("alternatives")),
            truncated=bool(extensions.get("truncated")),
        )
    ]


def _facet_issue_from_raw(raw: Mapping[str, Any]) -> FacetIssue:
    axis, code, detail = raw.get("axis"), raw.get("code"), raw.get("detail")
    return FacetIssue(
        axis=axis if isinstance(axis, str) else None,
        alternatives=_facet_alternatives_from_raw(raw.get("alternatives")),
        truncated=bool(raw.get("truncated")),
        code=code if isinstance(code, str) else None,
        detail=detail if isinstance(detail, str) else None,
    )


def _facet_alternatives_from_raw(raw: object) -> list[FacetAlternative]:
    return [
        FacetAlternative(ref=a["ref"], label=a["label"])
        for a in objects(raw)
        if "ref" in a and "label" in a
    ]


def objects(value: object) -> list[Mapping[str, Any]]:
    """The entries of `value` that are objects, when `value` is a list.

    apis sends `issues[]` and `alternatives[]` as lists of objects.
    Anything else is skipped, so a malformed entry costs the refusal that one
    entry's fields and the refusal itself still reaches the caller.
    """
    if not isinstance(value, list):
        return []
    return [cast("Mapping[str, Any]", entry) for entry in value if isinstance(entry, Mapping)]


def first_issue(extensions: Mapping[str, Any]) -> Mapping[str, Any]:
    """The first object in the problem's `issues[]`, or an empty mapping when it holds none."""
    return next(iter(objects(extensions.get("issues"))), {})


def issue_axes(extensions: Mapping[str, Any]) -> list[str]:
    """Every axis the problem's `issues[]` names as a non-empty string, in order."""
    return [
        axis
        for issue in objects(extensions.get("issues"))
        if isinstance(axis := issue.get("axis"), str) and axis
    ]


# apis' search and mint bodies wrap the tool's arguments under `input`, so an
# upstream pointer such as `/input/scope/entities/donor` names the tool's own
# `scope` argument once the prefix is taken off.
_UPSTREAM_INPUT_POINTER_PREFIX = "/input/"

# The `get_data` argument behind each mint option a caller can move. `stat_vars="sum"`
# writes a fixed `groupby`, so only a `breakdown` can make one invalid. The other
# options are values the tool writes itself and name no argument.
_GET_DATA_OPTION_ARGUMENTS = {"groupby": "breakdown"}


def argument_pointer(pointer: str, *, tool: str) -> str | None:
    """Upstream `pointer` as a pointer into `tool`'s own arguments, or `None` when
    it names none of them. A mint's `options` are `get_data`'s arguments by other names, and its
    `definition` sidecar is what the caller's `spec_id` stands for."""
    if tool == "get_data" and pointer.startswith("/options/"):
        argument = _GET_DATA_OPTION_ARGUMENTS.get(pointer.split("/")[2])
        return None if argument is None else f"/{argument}"
    if not pointer.startswith(_UPSTREAM_INPUT_POINTER_PREFIX):
        return pointer
    rebased = "/" + pointer.removeprefix(_UPSTREAM_INPUT_POINTER_PREFIX)
    if tool == "get_data" and (rebased == "/definition" or rebased.startswith("/definition/")):
        return "/spec_id"
    return rebased


# Every `ceiling_kind` apis' Datasets surface raises, mapped to the kind
# this module names it by. The `sync_` and `operation_` kinds are the admission
# ceilings of a preview (`refuse_preview_over_budget`) and of an operation
# (`refuse_async_over_ceiling`), counted in the same units as the inline ones.
_UPSTREAM_CEILING_KINDS: dict[str, CeilingKind] = {
    "rows": "rows",
    "sync_rows": "rows",
    "operation_rows": "rows",
    "bytes": "bytes",
    "sync_requests": "requests",
    "operation_requests": "requests",
    "member_cardinality": "member_cardinality",
    "candidate_window": "candidate_window",
}


def _ceiling_kind_from_extensions(extensions: Mapping[str, Any]) -> CeilingKind | None:
    """The kind the wire's `ceiling_kind` names, or `None` when it names none
    `_UPSTREAM_CEILING_KINDS` maps.

    apis publishes `ceiling_kind` as a top-level RFC 9457 problem-document
    member, which `_to_upstream_error` files into `UpstreamError.extensions`
    with every other member it doesn't name explicitly. A failed operation
    carries it when the worker stored the refusal. An absent or unmapped kind
    is a ceiling of unknown kind.
    """
    wire_kind = extensions.get("ceiling_kind")
    return _UPSTREAM_CEILING_KINDS.get(wire_kind) if isinstance(wire_kind, str) else None


def int_member(extensions: Mapping[str, Any], key: str) -> int | None:
    """The integer extension member `key`, or `None` when it is absent or not an integer."""
    value = extensions.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# How every spec_id starts (apis `SpecIdInput.spec_id`). A `member_not_resolvable`
# issue names the spec_id as its `member` when the identity as a whole did not resolve.
SPEC_ID_PREFIX = "spec_"


# The end-user remedy for a `member_not_resolvable` refusal.
MEMBER_NOT_RESOLVABLE_REMEDY = (
    "This dataset holds indicators the platform cannot confirm, so its figures cannot be "
    "fetched. Ask for them from another source."
)


# The poll route's code for an operation that ran and did not complete
# (apis' `OperationFailed`). Its body names the refusal that failed the
# operation as `cause: {code}`. When the worker stored that refusal, the body
# also carries its detail, pointer, issues and ceiling fields; otherwise its
# detail is the poll route's own sentence and it carries none of them.
OPERATION_FAILED_CODE = "operation_failed"

# The causes a failed operation relays as `upstream_error` with a wait, where the
# synchronous refusal of the same code has a typed factory: submitting the same mint
# again fixes a source revision that moved mid-materialisation, and discovering the
# source again changes nothing about it.
FAILED_OPERATION_CAUSES_RETRIED_IN_PLACE = frozenset({"upstream_version_changed"})


def over_ceiling_kind(code: str | None, exc: UpstreamError) -> CeilingKind | None:
    """Which ceiling an `over_ceiling`-mapped refusal names, or `None` when it cannot say.

    `parquet_size_bound` is the one upstream code this map sends to
    `over_ceiling` that is never a row or member ceiling -- a structured wire
    fact, read from the code ahead of the wire's own `ceiling_kind`
    extension.
    """
    if code == "parquet_size_bound":
        return "bytes"
    return _ceiling_kind_from_extensions(exc.extensions)


def refusal_code(exc: UpstreamError) -> str | None:
    """The code of the refusal `exc` reports, which picks its `ToolRefusal`.

    A failed operation names the refusal that failed it in `cause.code`, the
    code a caller can act on, so that is read in place of
    `operation_failed`. Every other problem reports its own `code`, including
    one that carries a `cause` of its own (`recipe_not_declared`,
    `rate_coverage_gap`).
    """
    if exc.code != OPERATION_FAILED_CODE:
        return exc.code
    cause = exc.extensions.get("cause")
    cause_code = cause.get("code") if isinstance(cause, Mapping) else None
    return cause_code if isinstance(cause_code, str) and cause_code else exc.code


def refusal_cause(exc: UpstreamError) -> str | None:
    """The code of the `cause` extension (`{code, entities}`) of the refusal `exc`
    carries, `None` where it states none. A failed operation's cause names the refusal
    that failed it, which `refusal_code` already reads, so it is left out."""
    raw = exc.extensions.get("cause")
    code = raw.get("code") if isinstance(raw, Mapping) else None
    if exc.code == OPERATION_FAILED_CODE or not isinstance(code, str) or not code:
        return None
    return code


def ref_alternatives(raw: object) -> list[dict[str, Any]]:
    """A problem document's `alternatives` extension: a v1 alternative as its `{ref,
    label}` pair, each stating both as strings, and a `/v2` alternative, a `label` beside
    its ready `edit` or `ask`, whole. The others are left out."""
    pairs: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else ():
        fields = dict(item) if isinstance(item, Mapping) else {}
        ref, label = fields.get("ref"), fields.get("label")
        if isinstance(ref, str) and isinstance(label, str):
            pairs.append({"ref": ref, "label": label})
        elif isinstance(label, str) and any(
            isinstance(fields.get(request), Mapping) for request in ("edit", "ask")
        ):
            pairs.append(fields)
    return pairs
