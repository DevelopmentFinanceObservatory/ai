"""`ToolErrorCode` and the retry mode each code carries."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Literal

from common.mcp.refusal import RetryMode


class ToolErrorCode(StrEnum):
    """The refusal codes, each mapped to exactly one `RetryMode`."""

    FACET_NOT_AVAILABLE = "facet_not_available"
    DEFAULT_FACET_UNDEFINED = "default_facet_undefined"
    OVER_CEILING = "over_ceiling"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    UPSTREAM_VERSION_CHANGED = "upstream_version_changed"
    ENTITY_NOT_FOUND = "entity_not_found"
    ENTITY_AMBIGUOUS = "entity_ambiguous"
    UPSTREAM_ERROR = "upstream_error"
    SERVICE_UNAVAILABLE = "service_unavailable"
    DEFINITION_NOT_HELD = "definition_not_held"
    REQUEST_INVALID = "request_invalid"
    NODE_NOT_HELD = "node_not_held"
    FRAME_INTEGRITY_FAILED = "frame_integrity_failed"
    SPEC_NOT_EXPORTABLE = "spec_not_exportable"
    OPERATION_STILL_PROCESSING = "operation_still_processing"
    SKILL_NOT_FOUND = "skill_not_found"
    SKILL_RESOURCE_NOT_FOUND = "skill_resource_not_found"
    ROLLUP_NOT_SUMMABLE = "rollup_not_summable"
    OPEN_ROLE_UNAVAILABLE = "open_role_unavailable"
    MEMBER_NOT_RESOLVABLE = "member_not_resolvable"
    FRAME_REF_INCOMPLETE = "frame_ref_incomplete"
    ALLOWANCE_EXHAUSTED = "allowance_exhausted"
    PROVENANCE_UNAVAILABLE = "provenance_unavailable"
    LICENCE_NOT_REDISTRIBUTABLE = "licence_not_redistributable"
    FRAME_UNAVAILABLE = "frame_unavailable"
    RENDERING_NOT_RECORDED = "rendering_not_recorded"
    DERIVED_DATASET_UNAVAILABLE = "derived_dataset_unavailable"


# Locked table: two upstream `retryable: false` codes land on different modes
# (`facet_not_available` vs. `capability_unavailable`), and two `retryable:
# true` codes do too (`upstream_version_changed` vs. `upstream_error`) — the
# upstream flag alone can't pick a mode, so this table is the source of truth.
RETRY_MODE_BY_CODE: dict[ToolErrorCode, RetryMode] = {
    ToolErrorCode.FACET_NOT_AVAILABLE: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.DEFAULT_FACET_UNDEFINED: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.OVER_CEILING: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.CAPABILITY_UNAVAILABLE: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.UPSTREAM_VERSION_CHANGED: RetryMode.REFRESH_THEN_RETRY,
    ToolErrorCode.ENTITY_NOT_FOUND: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.ENTITY_AMBIGUOUS: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.UPSTREAM_ERROR: RetryMode.RETRY_AFTER_DELAY,
    ToolErrorCode.SERVICE_UNAVAILABLE: RetryMode.RETRY_AFTER_DELAY,
    ToolErrorCode.DEFINITION_NOT_HELD: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.REQUEST_INVALID: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.NODE_NOT_HELD: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.FRAME_INTEGRITY_FAILED: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.SPEC_NOT_EXPORTABLE: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.OPERATION_STILL_PROCESSING: RetryMode.RETRY_AFTER_DELAY,
    ToolErrorCode.SKILL_NOT_FOUND: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.SKILL_RESOURCE_NOT_FOUND: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.ROLLUP_NOT_SUMMABLE: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.OPEN_ROLE_UNAVAILABLE: RetryMode.CORRECT_AND_RETRY,
    ToolErrorCode.MEMBER_NOT_RESOLVABLE: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.FRAME_REF_INCOMPLETE: RetryMode.CORRECT_AND_RETRY,
    # The allowance resets at the next UTC midnight and `retry_after_s` names when,
    # but a model should not hold the conversation open that long.
    ToolErrorCode.ALLOWANCE_EXHAUSTED: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.PROVENANCE_UNAVAILABLE: RetryMode.DO_NOT_RETRY,
    ToolErrorCode.LICENCE_NOT_REDISTRIBUTABLE: RetryMode.DO_NOT_RETRY,
    # Every server gives this code this mode. The receiver fetches the frame again,
    # then retries with the frame_ref that fetch returns.
    ToolErrorCode.FRAME_UNAVAILABLE: RetryMode.REFRESH_THEN_RETRY,
    ToolErrorCode.RENDERING_NOT_RECORDED: RetryMode.CORRECT_AND_RETRY,
    # The same call refuses the same way; a different call (the stored dataset, or a
    # dataset that holds what was asked) is the caller's to choose.
    ToolErrorCode.DERIVED_DATASET_UNAVAILABLE: RetryMode.DO_NOT_RETRY,
}
if set(RETRY_MODE_BY_CODE) != set(ToolErrorCode):
    # A plain `raise` rather than `assert` — `python -O` strips asserts, and
    # this import-time guard should hold even under `-O`.
    raise AssertionError("every ToolErrorCode needs exactly one RETRY_MODE_BY_CODE entry")

# The arguments each tool's public schema accepts, which a `request_invalid`
# refusal's `fix.accepted` lists. `get_data`'s `place_types` is the harness's
# and the public schema hides it (`server.PUBLIC_SHAPES`).
TOOL_ARGUMENTS: Mapping[str, tuple[str, ...]] = {
    "search": ("parts",),
    "get_data": ("spec_id", "scope", "stat_vars", "without_party_totals", "breakdown", "goal"),
    "describe": ("ids",),
    "get_skill": ("skill_id", "path", "offset", "digest"),
    "sources": ("ref",),
    "export_data": ("frame_ref", "format", "bundle"),
    "resolve_definition": ("spec_id", "scope_options", "set", "clear"),
}

# Five keeps `entity_ambiguous` payloads bounded without starving the model
# of real choices.
ENTITY_CANDIDATE_CAP = 5

# The ceilings `over_ceiling`'s `fix.ceiling_kind` can name, each by the unit
# its `count` and `cap` measure. `_UPSTREAM_CEILING_KINDS` maps apis' own
# kinds onto these. `candidate_window` is apis' member walk stopping at its
# candidate page before it could prove the family complete;
# `member_cardinality` is a family counted and found over the member cap.
CeilingKind = Literal["bytes", "candidate_window", "member_cardinality", "requests", "rows"]


# The end-user remedy for the ceilings `scope.entities` and `scope.window`
# cannot narrow, keyed by kind.
CEILING_REMEDIES: dict[CeilingKind, str] = {
    "member_cardinality": (
        "This spec_id's definition has more member series than one request can "
        "serve. scope.entities and scope.window do not change that. A narrower "
        "question, such as one naming a sector for aid flows, resolves to a "
        "smaller definition."
    ),
    "candidate_window": (
        "This spec_id's definition covers too broad a family of series to list in "
        "one request. scope.entities and scope.window do not change that. A "
        "narrower question, such as one naming a breakdown, resolves to a smaller "
        "definition."
    ),
}
