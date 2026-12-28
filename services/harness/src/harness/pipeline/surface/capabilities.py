"""What each tool implements, takes and returns: the compiler's mapping table.

Hand-maintained. A `ToolCapability` names the tool, the operation kinds it
implements, the arguments that take a value another step produced and what
kind of value each returns, and the hash of the argument schema the row was
written against. The MCP server stays the source of truth for the full
schema; this table says how the compiler uses it.

The pinned hash is a gate. It covers the schema's structure, as
`harness.pipeline.surface.tool_surface.structural_schema` keeps it, so a wording change to a
description moves no pin. When a server changes a tool's arguments, the live
hash no longer matches, the compiler refuses to compile against that tool,
and `tests/pipeline/surface/test_capabilities.py` fails until someone re-reads the
schema and re-pins the row. That is the intended cost of a change to a tool
the compiler builds calls for. `output_schema_hash` and
`implementation_version` are the same gate for a tool's output schema and its
declared version, once a server states either: `schema_drift` reports a row
that pins one and no longer matches (`capability_schema_drift`) and, just as
much, a row that pins neither while the live tool now declares one
(`capability_unpinned`) -- silently trusting an unpinned schema is exactly
what the gate exists to rule out.

`EXCLUDED_TOOLS` lists the tools a server serves that the harness never
calls, each with its reason. Every tool on the live surface sits in exactly
one of the two tables, so a new tool is classified before the harness runs
beside it.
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
# The nine analysis verbs declare one output schema (`analysis_mcp.summary.result.VERB_OUTPUT_SCHEMA`),
# so they share this one pin.
_VERB_RESULT_HASH = "9df9ac6f1d48818d0fa8afe4d0b959edfb0d4a760caf4384e5932d156accc73c"

# A verb's call waits while dfo-apis builds its result. The bound sits above
# analysis-mcp's `Settings.analysis_runner_timeout_s` (130 s), the labels and the store
# write that follow, so a build that runs long is answered as a refusal that asks for the
# call again, which joins the build under way.
_VERB_CALL_TIMEOUT_S = 150.0

# The pin of `get_data` covers its `goal` parameter, which orders the `Next:` line its
# digest ends with on `/mcp` (`harness.public_mcp.server.next_line`).
CAPABILITIES: tuple[ToolCapability, ...] = (
    ToolCapability(
        tool=_data("search"),
        phase=Phase.DISCOVERY,
        outputs=(
            ToolOutput(extract=Extract.SPEC_IDS_FROM_ENVELOPE, artifact=ArtifactKind.SPEC_ID),
        ),
        implementation_version="1",
        input_schema_hash="e823da6135f1f2a9da9c849eb6b12db775dde08adb995bd7e457cbb0bc693fb5",
        # Above data-mcp's `Settings.upstream_read_timeout_s` (50 s), itself above
        # the apis service's 45 s search deadline, so a slow search returns the apis service's own
        # 503 or 504 as a typed refusal before this call times out.
        call_timeout_s=60.0,
    ),
    ToolCapability(
        tool=_data("describe"),
        phase=Phase.DISCOVERY,
        implementation_version="1",
        input_schema_hash="7fb4385f87f51e1303e61cab922d1658d0f2c876a0cb1f178bd6b09bfe633d7d",
        call_timeout_s=30.0,
    ),
    # The harness's own read: `harness.graph`'s `seed` node describes each seed's
    # dataset through it, and discovery, the planner's reads and the plan card's
    # switch edit a dataset through it (a window, a scope option) before describing
    # the dataset the edit stores (`data_mcp.definitions.resolve_tool`).
    ToolCapability(
        tool=_data("resolve_definition"),
        phase=Phase.DISCOVERY,
        implementation_version="1",
        input_schema_hash="2e387eb0829d1bd87e95186131b68d41ece4ff5902b8f4d98f43a2c181acaef8",
        # Above data-mcp's budget for the edit and the describe together
        # (`data_mcp.definitions.resolve_tool.RESOLVE_CALL_BUDGET_S`, 100 s), itself
        # above the apis service's 90 s deadline for a describe whose member walk reads a
        # family's whole subject set.
        call_timeout_s=110.0,
    ),
    # The harness's own read: a chart cut reads the types of the members of the
    # version it draws through it (`harness.cards.charts.rows.member_kinds`,
    # `data_mcp.get_data.version_types_tool`).
    ToolCapability(
        tool=_data("read_version_types"),
        phase=Phase.DISCOVERY,
        implementation_version="1",
        input_schema_hash="7d40f7d3896ab3e3abd6e779fda59c67d2d5977d06f44c1eab8748d22f857445",
        # A read of a stored version and its two files, under data-mcp's
        # `Settings.get_data_deadline_s` as `get_data` is.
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
        # Pins the `question`, `place_types` and `breakdown` parameters. A plan sends
        # `spec_id` alone, never a question.
        input_schema_hash="1be3e320632438cf41ddf1782308459439bd4065a95fcf3eb6f6adb6e3f4dfd4",
        # Not retried on a transport failure: data-mcp follows the version request's
        # job within its own deadline (`data_mcp.get_data.version_path`).
        # The call timeout sits above data-mcp's `Settings.get_data_deadline_s`,
        # so get_data returns a result or a typed refusal before it fires.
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
        # Pins the `change`, `rolling` and `anchor_key` parameters.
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
        # Pins the `per_period`, `limit`, `rolling` and `anchor_key` parameters.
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
        # Pins the `numerator_by`/`denominator_by` parameters.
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
        # Pins the `place_level` predicate, the 21-character period operand, a
        # threshold's `rolling`, and the `rolling` and `anchor_key` parameters.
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
    # Finds the latest period of stored frames of the earlier kind, for the replay of a
    # stored card (`harness.cards.rolling`). No workflow step calls it. It takes every root frame at once, in `roots`,
    # and answers with an `anchor_key`, a period and the series that period left out.
    ToolCapability(
        tool=_analysis("resolve_anchor"),
        phase=Phase.WORKFLOW,
        implementation_version="1",
        input_schema_hash="b224fd1e21eb002766ab8824e3137838d407b14417dc4183bdb3ed2508bb2339",
        output_schema_hash="ffdf1f6391fc47ddc06800966ce926284776edee051f9744de1fdbc42578ab18",
    ),
    # Computes a step with the steps under it whose years follow the newest data
    # (`harness.pipeline.execution.run.Run._calculation`). No workflow step names it.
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
    """Return every workflow-phase capability implementing `kind`.

    The compiler wants exactly one; zero and several are each an issue it
    reports, so this returns all of them rather than choosing.
    """
    return tuple(
        capability
        for capability in capabilities
        if capability.phase is Phase.WORKFLOW and kind in capability.implements
    )


def call_timeouts(capabilities: Sequence[ToolCapability] = CAPABILITIES) -> dict[ToolId, float]:
    """The per-tool call deadline each row states, for a surface to be built with.

    Only rows that pin `call_timeout_s` appear; a tool absent from the
    mapping gets the surface's own default (`harness.pipeline.surface.parent.CallDeadlines`
    reads it for the harness's surface and child calls).
    """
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
    """Return every capability whose tool is on the surface with a different hash or version.

    Checks all three: the argument schema (always pinned), the output schema,
    and the declared version. A tool missing from the surface is not drift --
    the compiler reports that as an unknown tool -- so it is left out here.

    A live schema RFC 8785 cannot hash (`UnhashableSchemaError`) skips that
    capability entirely rather than raising: `compile.py` reports the same
    tool as `BAD_TOOL_SCHEMA`, and a drift row for a hash that cannot be
    computed would say nothing.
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
