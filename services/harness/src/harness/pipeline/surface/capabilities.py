"""What each tool implements, takes and returns: the compiler's hand-maintained mapping table.

The pinned hashes and versions are a gate. When a server changes a tool, the compiler refuses to
compile against it until someone re-reads the schema and re-pins the row, and a row that pins no
output schema or version is drift once the live tool declares one. The hash covers the schema's
structure, so a wording change moves no pin.

Every tool on the live surface is in exactly one of `CAPABILITIES` and `EXCLUDED_TOOLS`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Literal

from pydantic import field_validator

from harness.pipeline.surface.tool_surface import ToolSchema, UnhashableSchemaError
from harness.plan.terms.operations import OperationKind
from harness.plan.terms.records import StrictModel
from harness.plan.terms.workflow import ArtifactKind, ToolId


class Phase(StrEnum):
    """When a tool may be called."""

    DISCOVERY = "discovery"
    WORKFLOW = "workflow"


class Extract(StrEnum):
    """How a value of the declared artifact kind is read from a tool's structured result."""

    SPEC_IDS_FROM_ENVELOPE = "spec_ids_from_envelope"
    FRAME_REF_FROM_MANIFEST = "frame_ref_from_manifest"
    FRAME_REF_PAIR = "frame_ref_pair"


class ToolInput(StrictModel):
    """An argument that takes a value another step produced."""

    parameter: str
    artifact: ArtifactKind


class ToolOutput(StrictModel):
    """A value a tool's structured result carries, and how to read it."""

    extract: Extract
    artifact: ArtifactKind


class ToolCapability(StrictModel):
    """One tool's row in the mapping table.

    `implementation_version` is the version this row pins for the tool, or
    `None` while it pins none; `output_schema_hash` is the same for the
    tool's declared output schema. `schema_drift` compares both fields
    strictly against the live surface: a row that pins a value the live tool
    no longer declares is drift, and so is a row that pins nothing while the
    live tool now declares something (`CAPABILITY_UNPINNED`) -- fail-closed
    both ways, once a tool states either.

    `retry_on_transport_failure` says whether the executor may retry a call
    to this tool after a transport failure -- one where the call never
    reached the server, or its answer never came back, so whether the
    server-side effect happened is unknown. Default `True`. `get_data`'s
    mint is not safely retryable and sets this `False`; every other tool's
    calculation is idempotent under a retry (the frame store is keyed by
    content, `common.materialisation`), so the default holds. `call_timeout_s`
    is the per-call deadline `harness.pipeline.surface.parent.CallDeadlines` reads
    through `call_timeouts()`, for Studio's surface,
    `harness.pipeline.surface.parent.ParentSurface` (wired in by
    `harness.agents.host.surface.build_studio_surface`), and `harness.studio.clients`'s
    `McpResolver` / `McpExecutor`; `None` leaves the tool at the general
    default (`Settings.mcp_call_timeout_s`). Must be a finite number greater
    than zero when set -- see `_finite_positive_when_set` below.

    `empty_is_an_answer` says whether a terminal call to this tool may
    legitimately return zero rows. `filter` is the one row that sets it --
    a filter matching nothing is a real answer; every other verb either
    refuses on an empty input already or would be answering a question with
    nothing.
    """

    tool: ToolId
    phase: Phase
    implements: tuple[OperationKind, ...] = ()
    inputs: tuple[ToolInput, ...] = ()
    outputs: tuple[ToolOutput, ...] = ()
    implementation_version: str | None = None
    input_schema_hash: str
    output_schema_hash: str | None = None
    empty_is_an_answer: bool = False
    retry_on_transport_failure: bool = True
    call_timeout_s: float | None = None

    @field_validator("call_timeout_s")
    @classmethod
    def _finite_positive_when_set(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(
                f"call_timeout_s must be a finite number greater than zero, got {value!r}. "
                "A zero, negative, or non-finite deadline either has no sane meaning or is "
                "FastMCP's own signal for an unbounded wait -- exactly what this override "
                "exists to rule out."
            )
        return value


def _data(name: str) -> ToolId:
    return ToolId(server="data-mcp", name=name)


def _analysis(name: str) -> ToolId:
    return ToolId(server="analysis-mcp", name=name)


CALCULATE = _analysis("calculate")

_FRAME_IN = ToolInput(parameter="frame_ref", artifact=ArtifactKind.FRAME_REF)
_FRAME_OUT = ToolOutput(extract=Extract.FRAME_REF_PAIR, artifact=ArtifactKind.FRAME_REF)
# The nine analysis verbs declare one output schema.
_VERB_RESULT_HASH = "9df9ac6f1d48818d0fa8afe4d0b959edfb0d4a760caf4384e5932d156accc73c"

# Above analysis-mcp's `Settings.analysis_runner_timeout_s` (130 s) and the labels and store write
# that follow, so a long build is answered as a refusal that asks for the call again, which joins
# the build under way.
_VERB_CALL_TIMEOUT_S = 150.0

CAPABILITIES: tuple[ToolCapability, ...] = (
    ToolCapability(
        tool=_data("search"),
        phase=Phase.DISCOVERY,
        outputs=(
            ToolOutput(extract=Extract.SPEC_IDS_FROM_ENVELOPE, artifact=ArtifactKind.SPEC_ID),
        ),
        implementation_version="1",
        input_schema_hash="e823da6135f1f2a9da9c849eb6b12db775dde08adb995bd7e457cbb0bc693fb5",
        # Above data-mcp's `Settings.upstream_read_timeout_s` (50 s), itself above the apis
        # service's 45 s search deadline, so a slow search returns a typed refusal before this call
        # times out.
        call_timeout_s=60.0,
    ),
    ToolCapability(
        tool=_data("describe"),
        phase=Phase.DISCOVERY,
        implementation_version="1",
        input_schema_hash="7fb4385f87f51e1303e61cab922d1658d0f2c876a0cb1f178bd6b09bfe633d7d",
        call_timeout_s=30.0,
    ),
    # No workflow step calls it: the harness reads and edits datasets through it.
    ToolCapability(
        tool=_data("resolve_definition"),
        phase=Phase.DISCOVERY,
        implementation_version="1",
        input_schema_hash="f1763be11c4155dd2ce0e7158efa5f31b4b4bdf47727c2d403617ae94b67a9c3",
        # Above data-mcp's `RESOLVE_CALL_BUDGET_S` (100 s), itself above the apis service's 90 s
        # deadline for a describe whose member walk reads a family's whole subject set.
        call_timeout_s=110.0,
    ),
    # No workflow step calls it: a chart cut reads the types of its members through it.
    ToolCapability(
        tool=_data("read_version_types"),
        phase=Phase.DISCOVERY,
        implementation_version="1",
        input_schema_hash="7d40f7d3896ab3e3abd6e779fda59c67d2d5977d06f44c1eab8748d22f857445",
        # Above data-mcp's `Settings.get_data_deadline_s`, as for `get_data`.
        call_timeout_s=180.0,
    ),
    ToolCapability(
        tool=_data("get_data"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.RETRIEVE,),
        inputs=(ToolInput(parameter="spec_id", artifact=ArtifactKind.SPEC_ID),),
        outputs=(
            ToolOutput(extract=Extract.FRAME_REF_FROM_MANIFEST, artifact=ArtifactKind.FRAME_REF),
        ),
        implementation_version="1",
        # A plan never sends `question`.
        input_schema_hash="1be3e320632438cf41ddf1782308459439bd4065a95fcf3eb6f6adb6e3f4dfd4",
        # A transport failure is not retried: data-mcp follows the version request's job within its
        # deadline. The timeout is above data-mcp's `Settings.get_data_deadline_s`, so `get_data`
        # returns a result or a typed refusal first.
        retry_on_transport_failure=False,
        call_timeout_s=180.0,
    ),
    ToolCapability(
        tool=_analysis("aggregate"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.AGGREGATE,),
        inputs=(_FRAME_IN,),
        outputs=(_FRAME_OUT,),
        implementation_version="1",
        input_schema_hash="aebe66533dd9e04e1a36f0d7d3455ffda725d9f48d9067753ea53e2fa0499564",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
    ),
    ToolCapability(
        tool=_analysis("growth"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.GROWTH,),
        inputs=(_FRAME_IN,),
        outputs=(_FRAME_OUT,),
        implementation_version="1",
        input_schema_hash="900404917f7febde9a3949908dbf6773dbf5fa732248777c3d40f49e212560d4",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
    ),
    ToolCapability(
        tool=_analysis("compare"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.COMPARE,),
        inputs=(_FRAME_IN, ToolInput(parameter="right_frame_ref", artifact=ArtifactKind.FRAME_REF)),
        outputs=(_FRAME_OUT,),
        implementation_version="1",
        input_schema_hash="360ede112c513b1ab578b017b83fd0fe2f2e9d5cd27780da2b9db506c6c3e1c5",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
    ),
    ToolCapability(
        tool=_analysis("rank"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.RANK,),
        inputs=(_FRAME_IN,),
        outputs=(_FRAME_OUT,),
        implementation_version="1",
        input_schema_hash="6b7ef298aa5ba1c3fb855620c3a5bd35af7fd22439f59dc9d5d81182bf88e31d",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
    ),
    ToolCapability(
        tool=_analysis("share_of"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.SHARE_OF,),
        inputs=(
            _FRAME_IN,
            ToolInput(parameter="denominator_frame_ref", artifact=ArtifactKind.FRAME_REF),
        ),
        outputs=(_FRAME_OUT,),
        implementation_version="1",
        input_schema_hash="6dbfb35f6f1951534d0d39cb289f4baa1c61f50116028915ccff8192b0952b5b",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
    ),
    ToolCapability(
        tool=_analysis("quotient_of"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.QUOTIENT_OF,),
        inputs=(
            _FRAME_IN,
            ToolInput(parameter="denominator_frame_ref", artifact=ArtifactKind.FRAME_REF),
        ),
        outputs=(_FRAME_OUT,),
        implementation_version="1",
        input_schema_hash="4c837cc47e775f82f30a3f71262ac76cd991675c5b58f96b52f517eabc3d7e99",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
    ),
    ToolCapability(
        tool=_analysis("join"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.JOIN,),
        inputs=(_FRAME_IN, ToolInput(parameter="right_frame_ref", artifact=ArtifactKind.FRAME_REF)),
        outputs=(_FRAME_OUT,),
        implementation_version="1",
        input_schema_hash="09e49f0f3c4b30f77b2aa36c0d8a54a8d0b5d18dda4bcce5fa1eae850082364e",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
    ),
    ToolCapability(
        tool=_analysis("filter"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.FILTER,),
        inputs=(_FRAME_IN,),
        outputs=(_FRAME_OUT,),
        implementation_version="1",
        input_schema_hash="3e477188cf1c02bc14d4d366369976707b4bbc9c7ee7ae3f038eacf9087ccde4",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
        empty_is_an_answer=True,
    ),
    ToolCapability(
        tool=_analysis("sum_of"),
        phase=Phase.WORKFLOW,
        implements=(OperationKind.SUM_OF,),
        inputs=(_FRAME_IN, ToolInput(parameter="right_frame_ref", artifact=ArtifactKind.FRAME_REF)),
        outputs=(_FRAME_OUT,),
        implementation_version="1",
        input_schema_hash="6c8dfced5d51511e2e9c7c8a583a8ae36c085ab82c5b1687505f0e5121c003dd",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
    ),
    # Computes a step with the steps under it whose years follow the newest data. No workflow step
    # names it.
    ToolCapability(
        tool=CALCULATE,
        phase=Phase.WORKFLOW,
        implementation_version="1",
        input_schema_hash="6cfd10fe43fdf4637f2e00f927d96f9215ae436ce43df4e1f16e5549305d08fb",
        output_schema_hash=_VERB_RESULT_HASH,
        call_timeout_s=_VERB_CALL_TIMEOUT_S,
    ),
)


class ExcludedTool(StrictModel):
    """A tool a server serves that neither the planner nor the translator may use."""

    tool: ToolId
    reason: str


_SKILL_TOOL_REASON = (
    "the planner reads skills through its own tools, and no workflow step takes a skill"
)

EXCLUDED_TOOLS: tuple[ExcludedTool, ...] = (
    ExcludedTool(tool=_data("get_skill"), reason=_SKILL_TOOL_REASON),
    ExcludedTool(
        tool=_data("sources"),
        reason=(
            "Serves the source catalogue and a dataset's documentation to an outside "
            "model and to the orchestrator's sources tool, for a question about the data "
            "itself; no workflow step reads it."
        ),
    ),
    ExcludedTool(
        tool=_data("download_data"),
        reason=(
            "Turns a frame into a file and a public link for an outside model's user; "
            "no workflow step reads it."
        ),
    ),
)


def capabilities_for(
    kind: OperationKind, capabilities: Sequence[ToolCapability] = CAPABILITIES
) -> tuple[ToolCapability, ...]:
    """Every workflow-phase capability implementing `kind`. The compiler wants exactly one and
    reports zero or several as an issue.
    """
    return tuple(
        capability
        for capability in capabilities
        if capability.phase is Phase.WORKFLOW and kind in capability.implements
    )


def call_timeouts(capabilities: Sequence[ToolCapability] = CAPABILITIES) -> dict[ToolId, float]:
    return {
        capability.tool: capability.call_timeout_s
        for capability in capabilities
        if capability.call_timeout_s is not None
    }


class SchemaDrift(StrictModel):
    """A tool whose live schema or version no longer matches what its row pins.

    `field` says which of the three a row pins independently: its argument
    schema, its output schema, or its declared version. `pinned` is `None`
    exactly when the row pins nothing for that field while the live tool now
    declares something -- unpinned, not merely stale.
    """

    tool: ToolId
    field: Literal["input_schema", "output_schema", "version"]
    pinned: str | None
    live: str | None


def schema_drift(
    capabilities: Sequence[ToolCapability], schemas: Mapping[str, ToolSchema]
) -> list[SchemaDrift]:
    """Every capability whose tool is on the surface with a different hash or version.

    A missing tool and a live schema RFC 8785 cannot hash are left out, since the compiler reports
    them as an unknown tool and as `BAD_TOOL_SCHEMA`.
    """
    drift: list[SchemaDrift] = []
    for capability in capabilities:
        schema = schemas.get(capability.tool.name)
        if schema is None or schema.server != capability.tool.server:
            continue
        try:
            input_hash = schema.input_schema_hash
            output_hash = schema.output_schema_hash
        except UnhashableSchemaError:
            continue
        if input_hash != capability.input_schema_hash:
            drift.append(
                SchemaDrift(
                    tool=capability.tool,
                    field="input_schema",
                    pinned=capability.input_schema_hash,
                    live=input_hash,
                )
            )
        if output_hash != capability.output_schema_hash:
            drift.append(
                SchemaDrift(
                    tool=capability.tool,
                    field="output_schema",
                    pinned=capability.output_schema_hash,
                    live=output_hash,
                )
            )
        if schema.version != capability.implementation_version:
            drift.append(
                SchemaDrift(
                    tool=capability.tool,
                    field="version",
                    pinned=capability.implementation_version,
                    live=schema.version,
                )
            )
    return drift
