"""The `export_data` tool: a frame as a file the user keeps, behind a public link.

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
(`common.materialisation.record_bare_read`), so a later call can export it by name. Any
other bare id refuses `frame_ref_incomplete`.

A `spec_` pair `get_data` fetched with options, such as the type columns, is held under a
pair of its own, which dfo-apis never stored. The mint record the frame store keeps beside
that frame, or the name dfo-apis keeps for it, names the dataset version dfo-apis holds
(`MintRecord.dataset`), and the tool exports that version (`_exported_pair`). The result
names the pair the caller passed and the version exported. A summed frame (a `breakdown`
or a `stat_vars` sum) exports the same way: its mint record names the dataset pair whose
file holds the summed rows. A pair neither the store nor dfo-apis names
(`common.materialisation.frame_verdict`) goes to dfo-apis as given, and dfo-apis refuses
it unless it is a stored version's own pair. Before any call to dfo-apis, a record
naming an option no stored file is read with refuses `rendering_not_recorded`, a record
that does not decode `frame_integrity_failed`, and a failed read of the record
`service_unavailable`.

dfo-apis answers `snapshot_not_found`, `artifact_expired`, `snapshot_revoked` or
`spec_not_found` for a frame it cannot export, and the tool refuses `frame_unavailable`. It never exports
another version in place of the one named.

After a `spec_` export the tool pins the dataset version it exported
(`POST /api/datasets/{id}/{content_version}/pin`) and returns the pin reply's `url` as
`snapshot_url`, the version's permanent page on the public site, which is the link to
cite. The pin names one file the version lists (`GET /api/datasets/{id}/{content_version}`),
chosen by `_pin_digest`, and also keeps a frame that serves the version. The page's URL
comes from the pin reply, since only dfo-apis knows the public site it names. dfo-apis links
a dataset export's file to its version and pins it during the prepare, so the pin names that
file and spends nothing more. It spends a unit only when the listing names neither that file
nor any other pinned file, as after a code-index rotation between the two calls. A pin
dfo-apis refuses, such as a spent allowance (429 `allowance_exhausted`), or that fails,
leaves the export standing: the result has no `snapshot_url` and carries `snapshot_note`. An
`ops_` export sends no pin, since a derived frame has no dataset page, and its file link is
the link to cite. The result's `cite` names the field that holds the link to cite.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal, NamedTuple, NotRequired, TypedDict

from common.call_limit import (
    EXTERNAL_CALL_LIMIT_S,
    EXTERNAL_CALL_MARGIN_S,
    CallDeadline,
    current_call_deadline,
)
from common.derived_replay import DEFAULT_RETRY_AFTER_S
from common.live_apis import ARTIFACT_EXPIRED, SNAPSHOT_REVOKED
from common.materialisation import (
    FrameRef,
    RecordVerdict,
    Verdict,
    frame_verdict,
    record_bare_read,
)
from fastmcp.tools import ToolResult
from mcp.types import ResourceLink, TextContent
from pydantic import BaseModel, ConfigDict, Field, ValidationError, with_config

from data_mcp.client import DATASETS_PREFIX
from data_mcp.client_holder import get_client
from data_mcp.errors import UpstreamError
from data_mcp.tool_errors import ToolRefusal, from_upstream_error, to_tool_result

logger = logging.getLogger(__name__)

_PREPARE_ROUTE = f"{DATASETS_PREFIX}/exports"
_SNAPSHOT_ROUTE = f"{DATASETS_PREFIX}/{{id}}/{{content_version}}"
_PIN_ROUTE = f"{DATASETS_PREFIX}/{{id}}/{{content_version}}/pin"

# The prepare, the read of the version's files and the pin share one deadline, which ends
# before the combined server cancels an outside call (`EXTERNAL_CALL_LIMIT_S`). dfo-apis
# finishes a prepare the tool stopped waiting for, so a repeat call then finds the file and
# renders nothing.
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


class _ExportedVersion(NamedTuple):
    """The stored version dfo-apis exports for a frame, and the digest of the file the
    frame was read from when its mint record names one (`MintRecord.artifact_digest`)."""

    spec_id: str
    content_version: str
    artifact_digest: str | None = None


class _ListedFile(BaseModel):
    """One file a version lists, as the snapshot route answers it. Every other field is
    ignored."""

    artifact_digest: str
    tier: str


class _ListedFiles(BaseModel):
    artifacts: list[_ListedFile]


class _PinnedLink(BaseModel):
    """The version's page. A reply whose `url` is not an absolute http or https link is
    unusable, so the result carries a note in its place."""

    url: str = Field(pattern=r"^https?://[^\s/]+\S*$")


class _PinReply(BaseModel):
    """The pin reply's link to the version (`PinnedCoordinates.url`). Every other field
    is ignored."""

    pinned: _PinnedLink


class _Snapshot(NamedTuple):
    """The version's permanent page from a pin reply, or the note saying why there is
    none."""

    url: str | None = None
    note: str | None = None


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
    frame: dict[str, str]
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


def _licence_line(licence: ExportLicence) -> str:
    terms = licence.licence or "licence not stated"
    return f"- {licence.label}: {terms}{f' ({licence.url})' if licence.url else ''}"


async def _exported_pair(spec_id: str, content_version: str) -> _ExportedVersion | ToolRefusal:
    """The version dfo-apis exports for the frame `{spec_id, content_version}`, or the
    refusal for a frame no stored version is known to hold the rows of.

    An `ops_` pair is its own stored version. A `spec_` pair maps to its mint record's
    dataset pair (`MintRecord.dataset`), summed or not, with the record's file digest, and
    a pair neither the store nor dfo-apis names (`Verdict.SEND_AS_GIVEN`) is exported as
    given, as every other reader sends it. Every other verdict of the record read
    (`common.materialisation.frame_verdict`) refuses as `_record_refusal` says. A pair
    that is no frame's goes to dfo-apis, which refuses it.
    """
    if not spec_id.startswith(_FETCHED_PREFIX):
        return _ExportedVersion(spec_id, content_version)
    try:
        ref = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError:
        return _ExportedVersion(spec_id, content_version)
    read = await frame_verdict(ref.spec_id, ref.content_version, logger=logger)
    if read.verdict not in (Verdict.READ, Verdict.SEND_AS_GIVEN):
        return _record_refusal(spec_id, content_version, read)
    if read.record is None:
        return _ExportedVersion(spec_id, content_version)
    dataset = read.record.dataset
    return _ExportedVersion(dataset.spec_id, dataset.content_version, read.record.artifact_digest)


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


def _pin_digest(files: list[_ListedFile], *, export_sha256: str, record_digest: str | None) -> str:
    """The digest of the file to pin among `files`, the files the exported version lists.

    The export's own file comes first: when the version lists it, the export has pinned it
    already, so the pin spends nothing. Then a file the version keeps in the pinned tier,
    which spends nothing either. Then the file the frame was read from (`record_digest`),
    then the first file listed. `files` is never empty.
    """
    listed = {file.artifact_digest for file in files}
    exported = f"sha256:{export_sha256}"
    if exported in listed:
        return exported
    if pinned := next((file for file in files if file.tier == "pinned"), None):
        return pinned.artifact_digest
    if record_digest in listed:
        return record_digest
    return files[0].artifact_digest


type _PinStep = Literal["listing", "pin"]

# What each step of `_snapshot_url` reads, as its notes name it.
_STEP_NAMES: dict[_PinStep, str] = {
    "listing": "the read of the dataset version's files",
    "pin": "the pin",
}
_OUT_OF_TIME = "the call ran out of time before the pin finished"


def _failed(
    step: _PinStep,
    exc: UpstreamError,
    *,
    spec_id: str,
    content_version: str,
    deadline: CallDeadline,
) -> _Snapshot:
    """The note for `step` of `_snapshot_url` failing with `exc`, logged with the step. A
    call the deadline cut short says so, since nothing may have been sent."""
    logger.warning(
        "export_data %s of %s %s failed: status=%s code=%s",
        step,
        spec_id,
        content_version,
        exc.status,
        exc.code,
    )
    if exc.status is None and deadline.remaining() <= 0:
        return _Snapshot(note=_OUT_OF_TIME)
    if exc.code == "allowance_exhausted":
        return _Snapshot(note="the caller's daily pin allowance is spent")
    if exc.code is None:
        return _Snapshot(note=f"dfo-apis did not answer {_STEP_NAMES[step]}")
    return _Snapshot(note=f"dfo-apis refused {_STEP_NAMES[step]} ({exc.code})")


def _unusable(
    step: _PinStep, exc: ValidationError, *, spec_id: str, content_version: str
) -> _Snapshot:
    """The note for `step` of `_snapshot_url` answering a body this service does not read,
    logged with the step and the first field in error, such as a pin reply without `url`."""
    first = exc.errors()[0]["loc"] if exc.error_count() else ()
    logger.warning(
        "export_data %s of %s %s answered an unusable body: %d errors, first at %s",
        step,
        spec_id,
        content_version,
        exc.error_count(),
        ".".join(str(part) for part in first),
    )
    return _Snapshot(
        note=f"dfo-apis answered {_STEP_NAMES[step]} in a shape this service does not read"
    )


async def _listed_files(
    path: str, *, spec_id: str, content_version: str, deadline: CallDeadline
) -> list[_ListedFile] | _Snapshot:
    """The files the version at `path` lists, or the note for a listing that failed, answered
    an unusable body or lists none."""
    named = {"spec_id": spec_id, "content_version": content_version}
    try:
        listing = await get_client().request("GET", path, route=_SNAPSHOT_ROUTE, deadline=deadline)
        files = _ListedFiles.model_validate_json(listing.content).artifacts
    except UpstreamError as exc:
        return _failed("listing", exc, deadline=deadline, **named)
    except ValidationError as exc:
        return _unusable("listing", exc, **named)
    return files or _Snapshot(note="the dataset version lists no file to pin")


async def _snapshot_url(
    spec_id: str,
    content_version: str,
    *,
    export_sha256: str,
    record_digest: str | None,
    deadline: CallDeadline,
) -> _Snapshot:
    """The permanent page of the version `{spec_id, content_version}` from dfo-apis' pin
    reply, or the note saying why there is none.

    The pin names the file `_pin_digest` picks among the files the version lists
    (`_listed_files`). A failed or unusable listing, a refused or failed pin and an unusable
    pin reply each give a note naming the step, and a call the deadline cut short, such as
    one after a prepare that left no time, says so. The export stands either way.
    """
    named = {"spec_id": spec_id, "content_version": content_version}
    path = f"{DATASETS_PREFIX}/{spec_id}/{content_version}"
    files = await _listed_files(path, deadline=deadline, **named)
    if isinstance(files, _Snapshot):
        return files
    digest = _pin_digest(files, export_sha256=export_sha256, record_digest=record_digest)
    try:
        reply = await get_client().request(
            "POST",
            f"{path}/pin",
            route=_PIN_ROUTE,
            json={"schema_version": 1, "artifact_digest": digest},
            deadline=deadline,
            caller_required=True,
        )
        url = _PinReply.model_validate_json(reply.content).pinned.url
    except UpstreamError as exc:
        return _failed("pin", exc, deadline=deadline, **named)
    except ValidationError as exc:
        return _unusable("pin", exc, **named)
    return _Snapshot(url=url)


def _cite_line(snapshot: _Snapshot | None) -> str:
    """The line naming the link to cite: the dataset version's permanent page, else the
    file link, with the reason when a pin made no page. `None` is a derived frame's
    export, which sends no pin."""
    if snapshot is None:
        return "Cite: the link above, since a derived result has no dataset page."
    if snapshot.url is not None:
        return f"Cite: {snapshot.url}, the permanent page of this dataset version."
    return (
        "Cite: the link above. No permanent page of the dataset version was made, "
        f"because {snapshot.note}."
    )


def _render_digest(
    facts: ExportFacts, *, url: str, frame_ref: dict[str, str], snapshot: _Snapshot | None
) -> str:
    """The digest: file, format, shape, size, hash, link, the link to cite, citation,
    licences, how long the file is kept, the frame and the stored version exported, and
    which columns the file holds."""
    file_format = _FORMAT_NAMES[facts.format]
    if facts.bundle:
        file_format += " in a zip with README.md, datapackage.json and CITATION.cff"
    lines = [
        f"File: {facts.file_name}",
        f"Format: {file_format}",
        f"Rows and columns: {facts.rows:,} rows, {facts.columns:,} columns",
        f"Size: {_size(facts.bytes)}",
        f"SHA-256: {facts.sha256}",
        f"Link: {url}",
        _cite_line(snapshot),
        f"Citation: {facts.citation}",
        "Licences:",
        *(_licence_line(licence) for licence in facts.licences),
        "Kept: permanently. The link needs no key and does not expire.",
        f"Frame: {frame_ref['spec_id']} at content_version {frame_ref['content_version']}",
    ]
    if facts.frame != frame_ref:
        lines.append(
            f"Exported version: {facts.frame['spec_id']} at content_version "
            f"{facts.frame['content_version']}, the stored version the frame was fetched from"
        )
    if facts.frame["spec_id"].startswith(_DERIVED_PREFIX):
        lines.append("Columns: the derived frame's own. Code labels come with fetched frames only.")
    else:
        lines.append("Columns: the long layout, with a _label column beside each code.")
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
    """Export a frame as a CSV, Excel, Parquet or zip file and cite snapshot_url when
    present, else url.

    url is the file's link, which needs no key and does not expire. snapshot_url is the
    permanent page of the dataset version a fetched (spec_) frame came from, and a derived
    (ops_) frame has none. CSV and xlsx hold up to 250,000 rows; Parquet has no limit.
    """
    spec_id = frame_ref["spec_id"]
    content_version = frame_ref.get("content_version")
    if not content_version and not spec_id.startswith(_FETCHED_PREFIX):
        return to_tool_result(
            ToolRefusal.frame_ref_incomplete(argument="frame_ref", spec_id=spec_id)
        )
    record_digest = None
    if content_version:
        exported = await _exported_pair(spec_id, content_version)
        if isinstance(exported, ToolRefusal):
            return to_tool_result(exported)
        frame = {"spec_id": exported.spec_id, "content_version": exported.content_version}
        record_digest = exported.artifact_digest
    else:
        frame = {"spec_id": spec_id}
    client = get_client()
    body = {"frame": frame, "format": format, "bundle": bundle}
    deadline = current_call_deadline() or CallDeadline.after(_PREPARE_DEADLINE_S)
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
                detail=f"the export response did not match the shape this service expects: {exc}"
            )
        )
    if not content_version:
        await record_bare_read(
            facts.frame["spec_id"], facts.frame["content_version"], logger=logger
        )
    url = client.public_url(facts.url_path)
    # The caller's pair, or the one dfo-apis resolved a bare spec_id to.
    named = (
        {"spec_id": spec_id, "content_version": content_version} if content_version else facts.frame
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
        "exported_frame_ref": facts.frame,
    }
    snapshot = None
    if facts.frame["spec_id"].startswith(_FETCHED_PREFIX):
        snapshot = await _snapshot_url(
            facts.frame["spec_id"],
            facts.frame["content_version"],
            export_sha256=facts.sha256,
            record_digest=record_digest,
            deadline=deadline,
        )
        if snapshot.url is not None:
            structured["snapshot_url"] = snapshot.url
        else:
            structured["snapshot_note"] = snapshot.note
    structured["cite"] = (
        "snapshot_url" if snapshot is not None and snapshot.url is not None else "url"
    )
    link = ResourceLink(
        type="resource_link",
        uri=url,
        name=facts.file_name,
        mimeType=facts.media_type,
        size=facts.bytes,
    )
    return ToolResult(
        content=[
            TextContent(
                type="text",
                text=_render_digest(facts, url=url, frame_ref=named, snapshot=snapshot),
            ),
            link,
        ],
        structured_content=structured,
        is_error=False,
    )
