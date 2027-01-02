"""The trace shapes `MaterialisationStore` reads and writes.

`common` never imports `analysis_mcp`. Structural typing is what lets
`analysis_mcp.frames.trace.Trace` satisfy `StoredFrameTrace` without either module
depending on the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class StoredFrameTrace(Protocol):
    """Structural: anything with `upstream_trace` and `frame_content_version`
    satisfies this, whether or not it carries op_spec_hash/execution_identity/
    applied_policy."""

    @property
    def upstream_trace(self) -> dict[str, Any]: ...

    @property
    def frame_content_version(self) -> str:
        """The stored frame's own frame-grammar `cv_` content version.

        For a version's canonical frame (`MaterialisationTrace`), this is the
        manifest's own minted token, already known at registration and
        equal to the `FrameRef.content_version` it's stored under. For a
        rendering, it is the token its writer derived from the frame
        (`MaterialisationTrace.rendered_content_version`). For a toolkit verb
        result (`analysis_mcp.frames.trace.Trace`), this is the value derived once
        when that result was written.
        """
        ...


# The format of a trace written now, whose `v2_version` is authoritative, and of a
# trace stored before it had the member.
TRACE_FORMAT_VERSION = 2
LEGACY_TRACE_FORMAT = 1


@dataclass(frozen=True, kw_only=True)
class MaterialisationTrace:
    """The trace for a frame nobody computed -- a direct materialisation,
    not a toolkit verb result. Carries only what's true of that: the
    upstream lineage, and the pair it's named by. No op_spec_hash, no
    execution_identity, no applied_policy, and no `kind`/discriminator
    field -- nothing reads one. The store types traces structurally via
    `StoredFrameTrace`, and the one place that tells a toolkit trace apart
    from a bare materialisation (`read_derived_marker`) does it with
    `isinstance(trace, Trace)`, not by inspecting a tag.

    `options` is the apis mint request's `options` the frame was registered
    from, or `None` for a frame registered before the trace kept them. A frame
    registered under a pair `common.materialisation.frame_name.frame_ref_for` derives
    from its columns and groupby carries what that pair was derived from.

    `enrichment_stamp` is the stamp the pair is named under: set on a frame minted with
    party kinds whose artifact carried one, and `None` on any other frame and on one
    registered with a trace that lacks the member.

    `artifact_digest` is the digest of the file the pair is named by
    (`common.materialisation.frame_name.frame_ref_for`): set on a frame read from a rendering's
    file, and `None` on the canonical frame and on one registered with a trace that
    lacks the member.

    `dataset_content_version` is the `content_version` of the apis pair the frame was
    minted under (the mint record's `dataset`), from which `frame_ref_for` derives the
    pair a rendering is named by. `None` on a frame registered with a trace that lacks
    the member.

    `v2_version` is true on a frame read from a `/v2` dataset version, its canonical frame
    or a rendering of it, which only `data_mcp.get_data.version_path` writes; such a
    frame has no mint record, and no version 1 route serves its pair
    (`common.materialisation.stores.holder.stored_version`). False on a v1 mint's frame,
    whose trace names its dataset pair too, and on one registered with a trace that
    lacks the member.

    `format_version` is `TRACE_FORMAT_VERSION` on every trace written now, and
    `LEGACY_TRACE_FORMAT` on one stored before the trace kept `v2_version`. In a current
    trace `v2_version` decides whether the frame was read from a `/v2` version; a legacy
    trace cannot say (`common.materialisation.stores.holder.version_of`).

    `derivation` is what a version of a derived dataset states about how it was made, beside
    its rows: `inputs`, the version of each input the build read by the input's name, and
    where it states them `data_built_at`, the oldest build time of the stored data under it,
    `resolved_periods`, what the relative periods of its steps resolved to, and `warnings`, which name the members a step left out. `None` on a frame of a
    base dataset and on one registered with a trace that lacks the member.

    `rendered_content_version` is a rendering's own frame-grammar `cv_`
    (`mint_content_version` over the stored frame's `dfo_frame_grammar.frame_sha256`, the hash of its rows), which its pair does
    not hash. data-mcp records it while the frame store checks content versions on read
    (`frame_store_verify_content_version`). `None` on the canonical frame, whose pair's
    `content_version` is its own, and on a rendering registered without the check.
    """

    upstream_trace: dict[str, Any]
    spec_id: str
    content_version: str
    options: dict[str, Any] | None = None
    enrichment_stamp: str | None = None
    artifact_digest: str | None = None
    dataset_content_version: str | None = None
    rendered_content_version: str | None = None
    derivation: dict[str, Any] | None = None
    v2_version: bool = False
    format_version: int = TRACE_FORMAT_VERSION

    @property
    def frame_content_version(self) -> str:
        """The stored frame's own frame-grammar `cv_`: a rendering's
        `rendered_content_version` when recorded, else `content_version`, which for the
        canonical frame is minted upstream from its rows."""
        return self.rendered_content_version or self.content_version
