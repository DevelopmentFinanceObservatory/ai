"""The `export_data` tool: a frame as a file the user keeps, behind a public link.

A frame a dfo-apis `/v2` dataset version holds, which is every frame `get_data` reads,
exports as the link to the version's stored file (`data_mcp.export.version_file`): a
bare `spec_id`, and a `spec_` pair no mint record names. The rest of this docstring
covers the frames the version 1 exports door serves: a pair a mint record names, an
`ops_` frame, and an id or pair dfo-apis holds no `/v2` version under.

The tool asks dfo-apis to prepare the export (`POST /api/datasets/exports`). dfo-apis
renders the exact frame version as CSV, xlsx or Parquet, alone or in a zip bundle,
copies the file to its pinned tier and answers the file's facts with the link's path,
`/api/datasets/exports/{export_id}`. The tool puts that path on the public site
(`UpstreamClient.public_url`), where a GET answers 302 to a URL signed for five
minutes. The tool never calls the link, so no signed URL reaches its result.

The prepare spends one unit of the caller's daily pin allowance for a new file, and
nothing for a repeat. The caller rides on the call, as on every dfo-apis call
(`UpstreamClient.caller_headers`).

A fetched frame (`spec_`) exports its long layout, with a `_label` column beside each
code. A derived frame (`ops_`) exports its own columns, which carry no labels. A bare
`spec_id` goes to dfo-apis alone, which exports the newest version it holds and names the
pair it resolved; the result names that pair, and the tool writes its mint record
(`common.materialisation.rendering.record_bare_read`), so a later call can export it by name. Any
other bare id refuses `frame_ref_incomplete`.

A `spec_` pair `get_data` fetched with options, such as the type columns, is held under a
pair of its own, which dfo-apis never stored. The mint record the frame store keeps beside
that frame, or the name dfo-apis keeps for it, names the dataset version dfo-apis holds
(`MintRecord.dataset`), and the tool exports that version (`_exported_pair`). The result
names the pair the caller passed and the version exported. A summed frame (a `breakdown`
or a `stat_vars` sum) exports the same way: its mint record names the dataset pair whose
file holds the summed rows. A pair neither the store nor dfo-apis names
(`common.materialisation.records.record_verdict.frame_verdict`) goes to dfo-apis as given, and dfo-apis refuses
it unless it is a stored version's own pair. Before any call to dfo-apis, a record
naming an option no stored file is read with refuses `rendering_not_recorded`, a record
that does not decode `frame_integrity_failed`, and a failed read of the record
`service_unavailable`.

The result's text names the link once and the version exported as the frame line
(`common.mcp.frame_line`), so a model can cite the snapshot the file holds. Its `_meta`
names the link as a `resource_link` block, the pair the caller passed or a bare `spec_id`
resolved to, and the version exported (`EXPORT_META_KEY`), which reach the host through
the public parent.

dfo-apis answers `snapshot_not_found`, `artifact_expired`, `snapshot_revoked` or
`spec_not_found` for a frame it cannot export, and the tool refuses `frame_unavailable`. It never exports
another version in place of the one named.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal, NotRequired, TypedDict

from common.apis.client import ARTIFACT_EXPIRED, SNAPSHOT_REVOKED
from common.apis.derived_replay import DEFAULT_RETRY_AFTER_S
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import RecordVerdict, Verdict, frame_verdict
from common.materialisation.rendering import record_bare_read
from common.mcp.frame_line import frame_line
from common.mcp.meta_keys import EXPORT_META_KEY
from common.mcp.refusal import shape_mismatch_detail
from common.service.call_limit import (
    EXTERNAL_CALL_LIMIT_S,
    EXTERNAL_CALL_MARGIN_S,
    CallDeadline,
    current_call_deadline,
)
from fastmcp.tools import ToolResult
from mcp.types import ResourceLink, TextContent
from pydantic import BaseModel, ConfigDict, Field, ValidationError, with_config

from data_mcp.export.version_file import version_export
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.upstream.client import DATASETS_PREFIX
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)

_PREPARE_ROUTE = f"{DATASETS_PREFIX}/exports"

# The prepare must answer before the combined server cancels an outside call
# (`EXTERNAL_CALL_LIMIT_S`). dfo-apis finishes a prepare the tool stopped waiting
# for, so a repeat call then finds the file and renders nothing.
_PREPARE_DEADLINE_S = EXTERNAL_CALL_LIMIT_S - EXTERNAL_CALL_MARGIN_S

_FORMAT_NAMES = {"csv": "CSV", "xlsx": "Excel (xlsx)", "parquet": "Parquet"}

_DERIVED_PREFIX = "ops_"
_FETCHED_PREFIX = "spec_"

# The codes dfo-apis answers for a frame it cannot find or read back.
_FRAME_UNAVAILABLE_CODES = frozenset(
    {"snapshot_not_found", "artifact_expired", "snapshot_revoked", "spec_not_found"}
)


@with_config(ConfigDict(extra="forbid"))
class ExportFrameRef(TypedDict):
    """The frame to export: `spec_id`, and its `content_version`, which a `spec_` id may
    leave out."""

    spec_id: str
    content_version: NotRequired[str]


class ExportLicence(BaseModel):
    """One source of the exported frame and its licence, as dfo-apis names them."""

    source: str
    label: str
    licence: str | None
    url: str | None


class ExportedFrame(BaseModel):
    """The `{spec_id, content_version}` pair dfo-apis exported."""

    spec_id: str
    content_version: str


class ExportFacts(BaseModel):
    """The facts dfo-apis answers for a prepared export. A repeat answers the same."""

    url_path: str
    file_name: str
    media_type: str
    format: Literal["csv", "xlsx", "parquet"]
    bundle: bool
    bytes: int
    rows: int
    columns: int
    sha256: str
    frame: ExportedFrame
    citation: str
    licences: list[ExportLicence]
    pinned: bool


def _size(n: int) -> str:
    """A byte count as a reader scans it: `812 B`, `5.5 KB`, `3.2 MB`."""
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def _licence_terms(licence: ExportLicence) -> str:
    terms = licence.licence or "licence not stated"
    return f"{terms}{f' ({licence.url})' if licence.url else ''}"


async def _exported_pair(
    spec_id: str, content_version: str
) -> tuple[str, str] | ToolRefusal | None:
    """The pair dfo-apis exports for the frame `{spec_id, content_version}`, the refusal
    for a frame no stored version is known to hold the rows of, or `None` for a `spec_`
    pair neither the store nor dfo-apis names (`Verdict.SEND_AS_GIVEN`).

    An `ops_` pair is its own stored version. A `spec_` pair maps to its mint record's
    dataset pair (`MintRecord.dataset`), summed or not. A pair no record names is a
    `/v2` version's frame or pair (`version_file.version_export`), and otherwise is
    exported as given, as every other reader sends it. Every other verdict of the
    record read (`common.materialisation.records.record_verdict.frame_verdict`) refuses
    as `_record_refusal` says. A pair that is no frame's goes to dfo-apis, which refuses
    it.
    """
    if not spec_id.startswith(_FETCHED_PREFIX):
        return spec_id, content_version
    try:
        ref = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        return spec_id, content_version
    read = await frame_verdict(ref.spec_id, ref.content_version, logger=logger)
    if read.verdict is Verdict.SEND_AS_GIVEN:
        return None
    if read.verdict is Verdict.READ:
        return read.held or (spec_id, content_version)
    return _record_refusal(spec_id, content_version, read)


def _record_refusal(spec_id: str, content_version: str, read: RecordVerdict) -> ToolRefusal:
    """The refusal of the frame whose record read gave the refusing verdict `read`, here
    and nowhere else: an option no read carries `rendering_not_recorded`, a record that
    does not decode `frame_integrity_failed` with the store's reason, a file dfo-apis no
    longer serves or a version it took down `frame_unavailable` with `artifact_expired`
    or `snapshot_revoked`, as a store hit dfo-apis refuses so answers
    (`_FRAME_UNAVAILABLE_CODES`), and a failed read `service_unavailable`."""
    match read.verdict:
        case Verdict.UNKNOWN_RENDERING:
            return ToolRefusal.rendering_not_recorded(
                spec_id=spec_id, content_version=content_version, options=read.options
            )
        case Verdict.UNDECODABLE:
            # A record that does not decode reads the same on every retry.
            return ToolRefusal.frame_integrity_failed(
                spec_id=spec_id, content_version=content_version, reason=read.reason or ""
            )
        case Verdict.GONE | Verdict.REVOKED:
            code = ARTIFACT_EXPIRED if read.verdict is Verdict.GONE else SNAPSHOT_REVOKED
            return ToolRefusal.frame_unavailable(spec_id=spec_id, upstream_code=code)
        case _:
            # `Verdict.RETRY`, the one refusing verdict left.
            return ToolRefusal.service_unavailable(
                service="dfo-apis" if read.service == "dfo-apis" else "the frame store",
                retry_after_s=DEFAULT_RETRY_AFTER_S,
                detail=f"the record of {spec_id}, {content_version} could not be read",
            )


def _render_digest(facts: ExportFacts, *, url: str) -> str:
    """The digest: the file with its shape and size, its link, the frame version the file
    holds (`frame_line`), the citation, the licence of each source, and the columns the
    file holds. The file's hash stays in `structuredContent`."""
    shape = f"{facts.rows:,} rows, {facts.columns:,} columns, {_size(facts.bytes)}"
    if facts.bundle:
        shape = (
            f"{_FORMAT_NAMES[facts.format]} in a zip with README.md, datapackage.json and "
            f"CITATION.cff; {shape}"
        )
    lines = [
        f"File: {facts.file_name} ({shape})",
        f"Link: {url} (no key needed, no expiry)",
        frame_line(spec_id=facts.frame.spec_id, content_version=facts.frame.content_version),
        f"Citation: {facts.citation}",
    ]
    if len(facts.licences) == 1:
        lines.append(f"Licence: {_licence_terms(facts.licences[0])}")
    elif facts.licences:
        lines.append("Licences:")
        lines += [f"- {licence.label}: {_licence_terms(licence)}" for licence in facts.licences]
    if facts.frame.spec_id.startswith(_DERIVED_PREFIX):
        lines.append("Columns: as the computed result holds them, with no _label columns.")
    else:
        lines.append("Columns: one row per observation, with a _label column beside each code.")
    return "\n".join(lines)


def _refusal(exc: UpstreamError, *, frame: ExportFrameRef, export_format: str) -> ToolRefusal:
    """The refusal for a prepare dfo-apis refused. Codes the exports door owns map here.
    Every other code maps as it does for `get_data`."""
    match exc.code:
        case "over_ceiling":
            count = exc.extensions.get("count")
            cap = exc.extensions.get("cap")
            refusal = ToolRefusal.export_over_ceiling(
                export_format=export_format,
                count=count if isinstance(count, int) else None,
                cap=cap if isinstance(cap, int) else None,
            )
        case "allowance_exhausted":
            refusal = ToolRefusal.allowance_exhausted(
                retry_after_s=exc.retry_after_s, detail=exc.detail
            )
        case "provenance_unavailable":
            refusal = ToolRefusal.provenance_unavailable(spec_id=frame["spec_id"])
        case "licence_not_redistributable":
            refusal = ToolRefusal.licence_not_redistributable(detail=exc.detail)
        case "not_found":
            # The exports door never answers `not_found`, so one from its path means
            # the deployment serves no exports route.
            refusal = ToolRefusal.capability_unavailable(
                detail="this deployment of dfo-apis serves no exports route",
                trace_id=exc.trace_id,
                capability_version=exc.capability_version,
            )
        case code if code in _FRAME_UNAVAILABLE_CODES:
            refusal = ToolRefusal.frame_unavailable(spec_id=frame["spec_id"], upstream_code=code)
        case "service_unavailable" if exc.retry_after_s is not None:
            refusal = ToolRefusal.service_unavailable(
                service="dfo-apis exports",
                retry_after_s=exc.retry_after_s,
                detail=exc.detail,
                trace_id=exc.trace_id,
                capability_version=exc.capability_version,
            )
        case _:
            refusal = from_upstream_error(exc, tool="export_data")
    return refusal


async def export_data(
    frame_ref: Annotated[
        ExportFrameRef,
        Field(
            description=(
                "The frame to export, as a get_data or verb result names it. A bare "
                "spec_id exports its newest version."
            )
        ),
    ],
    format: Annotated[
        Literal["csv", "xlsx", "parquet"], Field(description="The file format.")
    ] = "csv",
    bundle: Annotated[
        bool,
        Field(
            description="Wrap the file in a zip with README.md, datapackage.json and CITATION.cff."
        ),
    ] = False,
) -> ToolResult:
    """Export a frame, fetched or derived, as a file and return a public link to it.

    The link needs no key and does not expire. CSV and xlsx hold up to 250,000 rows;
    Parquet has no limit.
    """
    spec_id = frame_ref["spec_id"]
    content_version = frame_ref.get("content_version")
    if not content_version and not spec_id.startswith(_FETCHED_PREFIX):
        return to_tool_result(
            ToolRefusal.frame_ref_incomplete(argument="frame_ref", spec_id=spec_id)
        )
    deadline = current_call_deadline() or CallDeadline.after(_PREPARE_DEADLINE_S)
    exported = await _exported_pair(spec_id, content_version) if content_version else None
    if isinstance(exported, ToolRefusal):
        return to_tool_result(exported)
    if exported is None:
        on_version = await version_export(
            spec_id=spec_id,
            content_version=content_version or None,
            export_format=format,
            bundle=bundle,
            deadline=deadline,
        )
        if on_version is not None:
            return on_version
    if exported is not None:
        frame = {"spec_id": exported[0], "content_version": exported[1]}
    elif content_version:
        frame = {"spec_id": spec_id, "content_version": content_version}
    else:
        frame = {"spec_id": spec_id}
    client = get_client()
    body = {"frame": frame, "format": format, "bundle": bundle}
    try:
        response = await client.request(
            "POST",
            _PREPARE_ROUTE,
            route=_PREPARE_ROUTE,
            json=body,
            deadline=deadline,
            caller_required=True,
        )
    except UpstreamError as exc:
        return to_tool_result(_refusal(exc, frame=frame_ref, export_format=format))
    try:
        facts = ExportFacts.model_validate_json(response.content)
    except ValidationError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=shape_mismatch_detail("export response", exc, ExportFacts)
            )
        )
    if not content_version:
        await record_bare_read(facts.frame.spec_id, facts.frame.content_version, logger=logger)
    url = client.public_url(facts.url_path)
    # The pair dfo-apis exported, as plain JSON for the structured answer and `_meta`.
    exported = facts.frame.model_dump()
    # The caller's pair, or the one dfo-apis resolved a bare spec_id to.
    named = (
        {"spec_id": spec_id, "content_version": content_version} if content_version else exported
    )
    structured = {
        "url": url,
        **facts.model_dump(
            include={
                "file_name",
                "media_type",
                "bytes",
                "rows",
                "columns",
                "sha256",
                "citation",
                "licences",
                "pinned",
            }
        ),
        "frame_ref": named,
        "exported_frame_ref": exported,
    }
    link = ResourceLink(
        type="resource_link",
        uri=url,
        name=facts.file_name,
        mime_type=facts.media_type,
        size=facts.bytes,
    )
    export = {
        "link": link.model_dump(mode="json", by_alias=True, exclude_none=True),
        "frame_ref": named,
        "exported_frame_ref": exported,
    }
    return ToolResult(
        content=[TextContent(type="text", text=_render_digest(facts, url=url))],
        structured_content=structured,
        meta={EXPORT_META_KEY: export},
        is_error=False,
    )
