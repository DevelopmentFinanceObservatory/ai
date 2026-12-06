"""Studio wire base types: the shared model config, provenance, units, attribution and tool errors."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from common.mcp.refusal import RetryMode
from pydantic import BaseModel, ConfigDict, Field, JsonValue


class _WireModel(BaseModel):
    """Base for every wire shape: unknown members are refused, mirroring the
    contract schemas' `additionalProperties: false`."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Shared shapes the studio frames use
# ---------------------------------------------------------------------------


class SpecRef(_WireModel):
    """The canonical query reference: `spec_id` names a definition and is
    stable for it; `content_version` pins the materialised numbers. Both are
    needed -- a reference pinned only by `spec_id` silently changes under a
    refresh."""

    spec_id: str
    content_version: str


class Source(_WireModel):
    """One data source. Licence lives per source because a mixed-source card
    carries mixed rights."""

    id: str
    name: str
    licence: str
    publisher: str | None = None
    url: str | None = None
    retrieved: str | None = None


class HeldPeriod(_WireModel):
    """A run of periods a source marks partial or projected. `served` is true
    when the card's data includes them and false when the read held them back.
    `start` equals `end` for one period. `share` and `basis` state how much of
    the `against` period a partial run holds so far."""

    status: Literal["partial", "projected"]
    start: str
    end: str
    served: bool
    source_name: str | None = None
    share: float | None = None
    basis: Literal["value", "series"] | None = None
    against: str | None = None


class Freshness(_WireModel):
    """`data_through` is the latest reported (non-projected) year of the
    card's data, which a card drawing projected years only does not hold."""

    data_through: str
    last_refreshed: str
    partial_period: bool
    next_expected: str | None = None
    held: list[HeldPeriod] = Field(default_factory=list)


class WarningSeverity(StrEnum):
    INFO = "info"
    WARN = "warn"
    DEGRADED = "degraded"


class WireWarning(_WireModel):
    """A structured qualification passed through from a source, the analysis
    layer or the resolver. `part_index` or `spec_id` is set when it attaches
    to one conjunction part or one returned spec."""

    code: str
    severity: WarningSeverity
    message: str
    part_index: int | None = Field(default=None, ge=0)
    spec_id: str | None = None


class Provenance(_WireModel):
    """Mandatory on every card. Travels inside the payload so displaying it
    never needs a second fetch."""

    inputs: list[SpecRef] = Field(min_length=1)
    sources: list[Source] = Field(min_length=1)
    freshness: Freshness
    warnings: list[WireWarning]
    generated_at: str
    citation: str
    execution_ref: str | None = None
    refreshed_from: int | None = None


# A unit named in words: the unit's graph name, or its ref where the graph has
# none.
UnitName = Annotated[str, Field(min_length=1, max_length=200)]

# The unit slot of a card's fact summary: a name, or the platform's unit object
# forwarded as it is. The Presentation contract owns the object's members, and
# the platform validates them, so a member it adds never stops a card.
type Unit = UnitName | dict[str, JsonValue]


class Attribution(_WireModel):
    """The always-visible source line, e.g. "OECD DAC · 4 indicators".
    Rendered on every card regardless of source count."""

    label: str
    source_count: int = Field(ge=1)
    indicator_count: int = Field(ge=1)
    source_detail_url: str | None = None


class ErrorCode(StrEnum):
    """The platform's shared error grammar -- the codes the Presentation
    surface refuses with (verified live against the hosted dev deployment)
    -- plus `cancelled`, a studio-side code for a turn aborted by
    POST /api/studio/cancel."""

    SCHEMA_INVALID = "schema_invalid"
    BINDING_INVALID = "binding_invalid"
    CONSTRAINT_VIOLATION = "constraint_violation"
    UNSUPPORTED_COMPONENT_TYPE = "unsupported_component_type"
    UNSUPPORTED_VERSION = "unsupported_version"
    EDIT_CONFLICT = "edit_conflict"
    NOT_FOUND = "not_found"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    TRANSIENT_UNAVAILABLE = "transient_unavailable"
    RATE_LIMITED = "rate_limited"
    CANCELLED = "cancelled"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"


class ToolError(_WireModel):
    """Machine behaviour keys on `error`/`retry`/`constraint_id`/`pointer`;
    `detail` and `fix` are display text."""

    error: ErrorCode
    retry: RetryMode
    detail: str
    constraint_id: str | None = None
    pointer: str | None = None
    fix: str | None = None
    retry_after_seconds: int | None = Field(default=None, ge=0)
