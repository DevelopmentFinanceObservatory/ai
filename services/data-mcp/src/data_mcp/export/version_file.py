"""`download_data`: the link to a file a dfo-apis `/v2` dataset version already holds.

The rows route (`GET /v2/datasets/{id}/versions/{cv}/data?format=`, route 11) answers
any caller with `302` to a storage URL signed for five minutes once the file is stored,
so the route itself is the link a user keeps. The tool reads the version's facts, which
name each file's link, and puts that link on the public site
(`UpstreamClient.public_url`). A version stores its CSV and Parquet at build, and its
facts state each one's bytes and SHA-256. Its xlsx and bundle are written by file jobs
after the build, and its facts list their links whatever those jobs' state, with no
bytes or SHA-256. For a file whose facts state no bytes and SHA-256, the tool asks the
rows route first without following its redirect (`_file_ready`): a `302` links the file,
a `503 file_pending` refuses `operation_still_processing` with the route's wait, and any
other refusal maps as `refusal_for_v2_error` maps it. No signed URL reaches its result,
and it makes only reads: no file is pinned and no version is built. The version's
`retention` says how long it lives: a `temporary` one until its `expires_at`, a `kept` one
while a component or a hold draws on it, a `permanent` one always. The result states it, a
value the tool does not know as `temporary`.

The frame is a `spec_` pair. It is a `/v2` version's frame when `holder.version_of`
names its version: the mark on the trace the store keeps with a frame `get_data` read
from one (`data_mcp.get_data.version_path`), or dfo-apis' version route (route 10) for a
legacy trace or a pair the store does not hold. A pair `version_of` names no version of
is read as a version pair. The facts, retention included, are the version read
(route 10).

`version_export` answers `None` for an id that is no `spec_` id and for a pair dfo-apis
holds no `/v2` version under, which the tool refuses. A pair the store holds under a
version dfo-apis no longer serves refuses `frame_unavailable` with dfo-apis' code, save a
withdrawn one, which refuses `version_withdrawn`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Literal

from common.apis import versions
from common.apis.parsers import dataset_ref_id
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import NameUnread, VersionUnverified
from common.materialisation.stores.holder import StoreUnread, version_of
from common.mcp.frame_line import frame_line
from common.mcp.meta_keys import EXPORT_META_KEY
from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult
from mcp.types import ResourceLink, TextContent
from pydantic import ValidationError

from data_mcp.get_data import version_path
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.refusals.v2_problem import problem_of, refusal_for_v2_error
from data_mcp.upstream.deadline import DEADLINE_RETRY_AFTER_S
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)

# The extension and media type of each stored file, as dfo-apis signs it
# (`{cv}.{extension}`).
_EXTENSIONS = {"csv": "csv", "parquet": "parquet", "xlsx": "xlsx", "bundle": "zip"}
_MEDIA_TYPES = {
    "csv": "text/csv",
    "parquet": "application/vnd.apache.parquet",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "bundle": "application/zip",
}
_FORMAT_NAMES = {"csv": "CSV", "xlsx": "Excel (xlsx)", "parquet": "Parquet"}

# The problem codes the version route (route 10) says it holds no version under the pair
# with.
_NOT_HELD_CODES = frozenset({"not_found", "version_unknown", "dataset_not_carried_over"})
# The problem codes of a version dfo-apis held and no longer serves, whose dataset
# `get_data` reads again. One withdrawn with nothing in its place refuses as that.
_GONE_CODES = frozenset({"version_expired", "version_replaced"})


class _NotAVersion(Exception):  # noqa: N818 -- a branch to the tool's refusal, not an error
    """dfo-apis holds no `/v2` version under the pair."""


def _problem_code(exc: UpstreamError) -> str | None:
    problem = problem_of(exc)
    return None if problem is None else problem.code


def _refusal(exc: UpstreamError, *, spec_id: str) -> ToolRefusal:
    """The refusal of a `/v2` read dfo-apis refused or failed: `frame_unavailable` for a
    version it does not hold or whose dataset `get_data` reads again, else the refusal
    the problem's code maps to (`v2_problem.refusal_for_v2_error`)."""
    code = _problem_code(exc)
    if code in _NOT_HELD_CODES | _GONE_CODES:
        return ToolRefusal.frame_unavailable(spec_id=spec_id, upstream_code=code)
    return refusal_for_v2_error(exc, tool="download_data")


async def _pair_facts(version: FrameRef, *, deadline: CallDeadline, stored: bool) -> dict[str, Any]:
    """The facts of `version` (route 10). `stored` says the frame store names the
    version, so a version dfo-apis does not hold refuses; otherwise it is no `/v2`
    version.

    Raises:
        _NotAVersion: dfo-apis holds no version under a pair the store did not name.
        UpstreamError: A dfo-apis read failed.
    """
    client = get_client()
    try:
        return await version_path.read_version(
            client, version.spec_id, version.content_version, deadline=deadline
        )
    except UpstreamError as exc:
        if not stored and _problem_code(exc) in _NOT_HELD_CODES:
            raise _NotAVersion from exc
        raise


# How long a version is kept, as the result states it (`_retention`).
type Retention = Literal["temporary", "kept", "permanent"]


def _size(n: int) -> str:
    """A byte count as a reader scans it: `812 B`, `5.5 KB`, `3.2 MB`."""
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def _int(value: object) -> int | None:
    return value if type(value) is int else None


def _licences(facts: Mapping[str, Any]) -> list[dict[str, str | None]]:
    """The version's cited sources with their licences, each source once."""
    citation = facts.get("citation")
    licences: dict[str, dict[str, str | None]] = {}
    for entry in citation if isinstance(citation, list) else []:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("source"), str):
            continue
        licence, url = entry.get("licence"), entry.get("url")
        licences.setdefault(
            entry["source"],
            {
                "source": entry["source"],
                "label": entry["source"],
                "licence": licence if isinstance(licence, str) else None,
                "url": url if isinstance(url, str) else None,
            },
        )
    return list(licences.values())


def _retention(facts: Mapping[str, Any]) -> Retention:
    """The version's `retention`, a value the contract does not list read as `temporary`."""
    retention = facts.get("retention")
    return retention if retention in ("kept", "permanent") else "temporary"


def _expires_at(facts: Mapping[str, Any]) -> str | None:
    """When a temporary version expires, `None` for any other."""
    expires_at = facts.get("expires_at")
    if _retention(facts) != "temporary" or not isinstance(expires_at, str) or not expires_at:
        return None
    return expires_at


def _link_lifetime(facts: Mapping[str, Any]) -> str:
    """How long the link opens, from the version's `retention`: a permanent version's link
    has no expiry, a kept version's opens while DFO keeps it, and a temporary one's until
    its `expires_at`."""
    retention = _retention(facts)
    if retention == "permanent":
        return "no key needed, no expiry"
    if retention == "kept":
        return "no key needed; it opens while DFO keeps this version"
    expires_at = _expires_at(facts)
    if expires_at is not None:
        return f"no key needed; it opens until the version expires on {expires_at[:10]}"
    return "no key needed; the version states no expiry date"


def _digest(
    *,
    facts: Mapping[str, Any],
    version: FrameRef,
    named: Mapping[str, str],
    file_key: str,
    file_name: str,
    entry: Mapping[str, Any],
    url: str,
) -> str:
    """The digest: the file with its shape and size, its link and how long it opens,
    the frame as the caller passed it (`frame_line`), the dataset version the file
    holds when that is another pair, the sources and their licences, and the columns the
    file holds.

    A frame `get_data` read with extra columns is a rendering of a version and has a
    `content_version` of its own, so the version's id differs from the frame's. The
    frame line keeps the caller's pair, which a later call passes back, and the version
    is named under its own label."""
    coverage = facts.get("coverage")
    rows = _int(coverage.get("rows")) if isinstance(coverage, Mapping) else None
    size = _int(entry.get("bytes"))
    shape = ", ".join(
        part
        for part in (
            f"{rows:,} rows" if rows is not None else None,
            _size(size) if size is not None else None,
        )
        if part
    )
    if file_key == "bundle":
        shape = (
            "zip with the CSV, README.md, datapackage.json, CITATION.cff, SOURCES.md and "
            f"codes.csv{f'; {shape}' if shape else ''}"
        )
    lines = [
        f"File: {file_name}{f' ({shape})' if shape else ''}",
        f"Link: {url} ({_link_lifetime(facts)})",
    ]
    lines.append(frame_line(spec_id=named["spec_id"], content_version=named["content_version"]))
    if dict(named) != version.model_dump():
        lines.append(
            f"Dataset version: spec_id={version.spec_id}, "
            f"content_version={version.content_version} (the version this file holds; "
            "the frame is a rendering of it)"
        )
    if (source := version_path.source_line(facts)) is not None:
        lines.append(source)
    licences = _licences(facts)
    terms = [
        f"{licence['label']}: {licence['licence'] or 'licence not stated'}" for licence in licences
    ]
    if len(terms) == 1:
        lines.append(f"Licence: {terms[0].split(': ', 1)[1]}")
    elif terms:
        lines.append("Licences:")
        lines += [f"- {term}" for term in terms]
    files = facts.get("files")
    # Facts that list `frame` have a `parquet` file with the CSV's columns.
    if file_key == "parquet" and not (isinstance(files, Mapping) and "frame" in files):
        lines.append("Columns: the frame's columns, with node ids and codes and no _label columns.")
    else:
        lines.append(
            "Columns: one row per observation, with _label and _code columns beside each "
            "code, and the places' types."
        )
    return "\n".join(lines)


async def _file_ready(
    path: str, *, entry: Mapping[str, Any], file_name: str, deadline: CallDeadline
) -> ToolRefusal | None:
    """`None` when the file at the rows route `path` is stored, else the refusal of the
    call. A file whose facts `entry` states its bytes and SHA-256 was stored at build.
    Any other is asked of the rows route once, unretried, with its redirect returned
    unfollowed, so no signed URL is read.

    Raises:
        version_path.Refused: The rows route answered outside the contract.
    """
    if _int(entry.get("bytes")) is not None and isinstance(entry.get("sha256"), str):
        return None
    try:
        response = await get_client().request(
            "GET",
            path,
            route=versions.ROWS_ROUTE,
            retry=False,
            deadline=deadline,
            redirects=True,
        )
    except UpstreamError as exc:
        problem = problem_of(exc)
        if problem is not None and problem.cause == "file_pending":
            # The error carries the wait of the document, or else of its `Retry-After`.
            wait = exc.retry_after_s if exc.retry_after_s is not None else DEADLINE_RETRY_AFTER_S
            return ToolRefusal.file_pending(file_name=file_name, retry_after_s=wait)
        return refusal_for_v2_error(exc, tool="download_data")
    if response.status_code in (200, 302):
        return None
    raise version_path.Refused(
        ToolRefusal.upstream_response_unusable(
            detail=f"the rows route answered {response.status_code} for {file_name}"
        )
    )


async def _result(
    facts: Mapping[str, Any],
    *,
    named: Mapping[str, str],
    export_format: str,
    bundle: bool,
    deadline: CallDeadline,
) -> ToolResult:
    """The result for the version `facts` state, or a refusal for facts outside the
    contract or for a file not yet stored (`_file_ready`). `named` is the pair the
    caller passed."""
    try:
        version = FrameRef.model_validate(
            {"spec_id": dataset_ref_id(facts.get("dataset")), "content_version": facts.get("id")}
        )
    except ValueError:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(detail="the version facts name no version")
        )
    file_key = "bundle" if bundle else export_format
    files = facts.get("files")
    entry = files.get(file_key) if isinstance(files, Mapping) else None
    href = entry.get("href") if isinstance(entry, Mapping) else None
    if not isinstance(entry, Mapping) or not isinstance(href, str):
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=f"the version facts link no {file_key} file"
            )
        )
    file_name = f"{version.content_version}.{_EXTENSIONS[file_key]}"
    try:
        path = version_path.api_path(href, what=f"{file_key} link")
        pending = await _file_ready(path, entry=entry, file_name=file_name, deadline=deadline)
    except version_path.Refused as refused:
        return to_tool_result(refused.refusal)
    if pending is not None:
        return to_tool_result(pending)
    url = get_client().public_url(path)
    media_type = _MEDIA_TYPES[file_key]
    exported = version.model_dump()
    frame_ref = dict(named)
    size = _int(entry.get("bytes"))
    sha256 = entry.get("sha256")
    coverage = facts.get("coverage")
    rows = _int(coverage.get("rows")) if isinstance(coverage, Mapping) else None
    structured = {
        "url": url,
        "file_name": file_name,
        "media_type": media_type,
        "bytes": size,
        "rows": rows,
        "sha256": sha256 if isinstance(sha256, str) else None,
        "licences": _licences(facts),
        "retention": _retention(facts),
        "expires_at": _expires_at(facts),
        "frame_ref": frame_ref,
        "exported_frame_ref": exported,
    }
    link = ResourceLink(
        type="resource_link", uri=url, name=file_name, mime_type=media_type, size=size
    )
    export = {
        "link": link.model_dump(mode="json", by_alias=True, exclude_none=True),
        "frame_ref": frame_ref,
        "exported_frame_ref": exported,
    }
    text = _digest(
        facts=facts,
        version=version,
        named=named,
        file_key=file_key,
        file_name=file_name,
        entry=entry,
        url=url,
    )
    return ToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=structured,
        meta={EXPORT_META_KEY: export},
        is_error=False,
    )


async def _held_facts(
    spec_id: str, content_version: str, *, deadline: CallDeadline
) -> dict[str, Any] | ToolRefusal:
    """The facts of the version holding the frame, or the refusal of a frame the store
    could not read. See the module docstring.

    Raises:
        _NotAVersion: dfo-apis holds no `/v2` version under the pair.
        version_path.Refused: A dfo-apis answer is outside the contract.
        UpstreamError: A dfo-apis call failed.
    """
    try:
        pair = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError as exc:
        # No version's pair.
        raise _NotAVersion from exc
    version = await version_of(pair, logger=logger)
    if isinstance(version, StoreUnread):
        return ToolRefusal.service_unavailable(
            service="the frame store",
            retry_after_s=DEADLINE_RETRY_AFTER_S,
            detail=f"the frame {spec_id}, {content_version} could not be read",
        )
    if isinstance(version, NameUnread):
        return ToolRefusal.service_unavailable(
            service="dfo-apis",
            retry_after_s=DEADLINE_RETRY_AFTER_S,
            detail=f"whether {spec_id}, {content_version} is a /v2 version could not be read",
        )
    stored = isinstance(version, FrameRef)
    if version is None or isinstance(version, VersionUnverified):
        # The version's own route says what the pair is, or refuses it.
        version = pair
    return await _pair_facts(version, deadline=deadline, stored=stored)


async def version_export(
    *,
    spec_id: str,
    content_version: str,
    export_format: str,
    bundle: bool,
    deadline: CallDeadline,
) -> ToolResult | None:
    """`download_data`'s result for the frame `{spec_id, content_version}` a `/v2` version
    holds, its refusal, or `None` for a frame no `/v2` version holds. See the module
    docstring."""
    if not spec_id.startswith("spec_"):
        return None
    try:
        facts = await _held_facts(spec_id, content_version, deadline=deadline)
    except _NotAVersion:
        return None
    except version_path.Refused as refused:
        return to_tool_result(refused.refusal)
    except UpstreamError as exc:
        return to_tool_result(_refusal(exc, spec_id=spec_id))
    if isinstance(facts, ToolRefusal):
        return to_tool_result(facts)
    named = {"spec_id": spec_id, "content_version": content_version}
    return await _result(
        facts, named=named, export_format=export_format, bundle=bundle, deadline=deadline
    )
