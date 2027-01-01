"""The toolkit's trace schema.

`upstream_trace` is the upstream pipeline's `ManifestTrace` as an opaque JSON mapping, so no field
it owns is defined again here. `execution_record.content` must be `canonicalize_op_spec`'s bytes
exactly: that is what makes a result replayable. `content_version` is of the toolkit's `ocv_`
family, and `frame_content_version` and `input_content_versions` of the frame grammar's `cv_`
family.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from common.materialisation.trace_codec import register_trace_codec
from dfo_analysis_engine.identity.execution_identity import ExecutionIdentity
from dfo_analysis_engine.run.artifact import Exclusion, Observation, Time
from dfo_analysis_engine.spec.steps import Step
from pydantic import BaseModel, ConfigDict, Field

from analysis_mcp.opspec.identity import OP_SPEC_HASH_PATTERN, TOOLKIT_CONTENT_VERSION_PATTERN

# Duplicates the pattern of this name that is private to `identity.py`.
_INPUT_CONTENT_VERSION_PATTERN = r"^cv_[0-9a-f]{32}$"


class ExecutionRecord(BaseModel):
    """The replay witness: what was actually run, in a form a replayer can rehash."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["op_spec_canonical"] = "op_spec_canonical"
    content: str = Field(
        description=(
            "The canonical JCS serialisation of the fully expanded op-spec, "
            "decoded as text -- `analysis_mcp.identity.canonicalize_op_spec(op_spec)` "
            "output. Feeding this back through `recompute_op_spec_hash` "
            "(after re-encoding to bytes) must reproduce `Trace.op_spec_hash`."
        )
    )


class AppliedPolicy(BaseModel):
    """The null/coverage policy actually applied, populated per verb.

    Every field is optional: each verb's policy decides what it fills in.

    `realised_coverage_fraction` and `skipped_row_count` name grain coverage,
    not null coverage. Frame-grammar cannot represent an in-frame null
    observation (`Frame.build` refuses a non-finite `value`, and `status` is
    reserved, always `None` at this grammar version; see
    `analysis_mcp.frames.seed`), so "skip nulls" means "skip absent grain
    cells". The two fields give cells present versus cells expected for the
    grouped grain, and the expected-but-absent count. If `status` ever
    populates, the policy extends to real null cells without a shape change.

    `resolved_unit` and `resolved_facets` carry what
    `dfo_analysis_engine.kernel.common.narrow_and_resolve` decided before
    computing. `resolved_unit` is the single unit the result was computed over
    (`None` when the input frame carried no `unit`; a converted unit as its
    request object, `units.unit_json`). `resolved_facets` is `axis -> ref` for
    every facet axis auto-selected from a frame that left it unbound on some
    rows.

    `detail` is a JSON mapping, free-form below its keys, for structured extras
    beyond `realised_coverage_fraction`: `compare`'s per-side coverages,
    `growth`'s per-entity coverage breakdown and window bounds, `rank`'s
    coverage of each kept entity and the entity count and coverage range of its
    whole ranked population, and every verb's `detail["derived"]` marker (see
    `analysis_mcp.frames.resolution.DerivedMarker`). Each verb documents its
    own `detail` shape in its tool module.
    """

    model_config = ConfigDict(extra="forbid")

    policy_name: str | None = None
    realised_coverage_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    skipped_row_count: int | None = Field(default=None, ge=0)
    resolved_unit: str | dict[str, Any] | None = None
    resolved_facets: dict[str, str] = Field(default_factory=dict)
    detail: dict[str, Any] = Field(default_factory=dict)


class Trace(BaseModel):
    """The toolkit's own trace: upstream lineage plus the toolkit's replay witness."""

    model_config = ConfigDict(extra="forbid")

    upstream_trace: dict[str, Any] = Field(
        description="The upstream `ManifestTrace.to_dict()` output, carried verbatim."
    )
    frame_content_version: str = Field(
        pattern=_INPUT_CONTENT_VERSION_PATTERN,
        description=(
            "This result's own stored frame's frame-grammar `cv_`, derived once at write "
            "time from the frame's own bytes alone. A later hop that resolves this "
            "result as its own input reads this field directly."
        ),
    )
    op_spec_hash: str = Field(pattern=OP_SPEC_HASH_PATTERN)
    execution_record: ExecutionRecord
    applied_policy: AppliedPolicy
    exclusions: tuple[Exclusion, ...] = ()
    time: Time = Field(default_factory=Observation)
    steps: tuple[Step, ...] = Field(
        default=(),
        max_length=1,
        description=(
            "The step record of this result's own operation, whose inputs name the "
            "frames it read. Empty on a trace stored before steps were."
        ),
    )
    content_version: str = Field(pattern=TOOLKIT_CONTENT_VERSION_PATTERN)
    input_content_versions: tuple[
        Annotated[str, Field(pattern=_INPUT_CONTENT_VERSION_PATTERN)], ...
    ] = Field(
        description=(
            "Every input frame's own `cv_` content_version this result was minted from -- "
            "exactly the values `identity.mint_toolkit_content_version`'s own "
            "`input_content_versions` argument was called with (one for a single-frame "
            "verb, more than one for `join`/`compare`/`share_of`/`sum_of`/`quotient_of` when "
            "their two sides differ). `content_version` above names the mint's own output; "
            "this names its "
            "inputs, so a stored result can be traced back to what it was computed from "
            "without re-deriving `input_content_version` from `upstream_trace` by hand. "
            "Every one of this toolkit's nine verbs populates it; `()` only ever appears "
            "on a `Trace` predating this field (e.g. a frozen test fixture)."
        ),
    )
    execution_identity: ExecutionIdentity


class _LenientTrace(Trace):
    """The decode-side shape for a durable `Trace` record: it ignores unknown
    members, so a record a newer deploy wrote with an added field decodes on an
    older one. It only parses; `_decode_trace` rebuilds a `Trace` from the
    parsed fields, so a value round-tripped through the store keeps `Trace`'s
    runtime type.
    """

    model_config = ConfigDict(extra="ignore")


def _encode_trace(trace: Trace) -> dict[str, Any]:
    return trace.model_dump(mode="json")


def _decode_trace(record: dict[str, Any]) -> Trace:
    lenient = _LenientTrace.model_validate(record)
    return Trace(**lenient.model_dump())


register_trace_codec(
    Trace,
    kind="analysis_mcp_trace",
    version=1,
    encode=_encode_trace,
    decode=_decode_trace,
)
