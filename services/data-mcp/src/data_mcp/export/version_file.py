"""`export_data` on a dfo-apis `/v2` dataset version: the link to the version's stored file.

A `/v2` version stores its files at build, and the rows route
(`GET /v2/datasets/{id}/versions/{cv}/data?format=`, route 11) answers any caller with
`302` to a storage URL signed for five minutes, so the route itself is the link a user
keeps. The tool reads the version's facts, which name each file's link, and puts that
link on the public site (`UpstreamClient.public_url`). It never calls the link, so no
signed URL reaches its result and no file is pinned. A version lives until its
`expires_at` unless something keeps it, and the result says so.

`data_mcp.export.tool` asks this for a bare `spec_id` and for a `spec_` pair no mint
record names, the store's or dfo-apis' (`Verdict.SEND_AS_GIVEN`). Which version holds
the frame:

- a `spec_` pair is a `/v2` version's frame when `holder.version_of` names its
  version: the mark on the trace the store keeps with a frame
  `get_data` read from one (`data_mcp.get_data.version_path`), or dfo-apis' version
  route for a legacy trace or a pair the store does not hold. Its facts are the version
  read (route 10), and its retention the version list's entry for it (route 9,
  `version=`);
- a `spec_` pair `version_of` names no version of is read as a version pair on routes 10
  and 9;
- a bare `spec_id` is the dataset's latest version, from the version request
  (`POST /v2/datasets/{id}/versions`, route 8), followed through its job as `get_data`
  follows it. Its facts state whether each file is stored or still being written.

`version_export` answers `None` for a pair or id dfo-apis holds no `/v2` version or
dataset under, which the version 1 exports door serves. A pair the store holds under a
version dfo-apis no longer serves refuses `frame_unavailable` with dfo-apis' code.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from common.apis.parsers import segment
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import NameUnread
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

# The problem codes that say dfo-apis holds no dataset or version under the id or pair.
_NOT_HELD_CODES = frozenset({"not_found", "dataset_unknown", "dataset_not_carried_over"})
# The problem codes of a version dfo-apis held and no longer serves.
_GONE_CODES = frozenset({"version_expired", "version_replaced", "version_withdrawn"})


class _NotAVersion(Exception):  # noqa: N818 -- a branch to the version 1 door, not an error
    """dfo-apis holds no `/v2` version under the pair or id."""


def _problem_code(exc: UpstreamError) -> str | None:
    problem = problem_of(exc)
    return None if problem is None else str(problem["code"])


def _refusal(exc: UpstreamError, *, spec_id: str) -> ToolRefusal:
    """The refusal of a `/v2` read dfo-apis refused or failed: `frame_unavailable` for a
    version it does not hold or no longer serves, else the refusal the problem's code
    maps to (`v2_problem.refusal_for_v2_error`)."""
    code = _problem_code(exc)
    if code in _NOT_HELD_CODES | _GONE_CODES:
        return ToolRefusal.frame_unavailable(spec_id=spec_id, upstream_code=code)
    return refusal_for_v2_error(exc, tool="export_data")


async def _pair_facts(version: FrameRef, *, deadline: CallDeadline, stored: bool) -> dict[str, Any]:
    """The facts of `version` (route 10) with its retention members from the version
    list (route 9, `version=`). `stored` says the frame store names the version, so a
    version dfo-apis does not hold refuses; otherwise it is no `/v2` version.

    Raises:
        _NotAVersion: dfo-apis holds no version under a pair the store did not name.
        UpstreamError: A dfo-apis read failed.
    """
    client = get_client()
    try:
        facts = await version_path.read_version(
            client, version.spec_id, version.content_version, deadline=deadline
        )
    except UpstreamError as exc:
        if not stored and _problem_code(exc) in _NOT_HELD_CODES:
            raise _NotAVersion from exc
        raise
    # Route 10 follows a pinned version's 308 to the version it kept, whose facts name
    # the dataset it is listed under.
    dataset = facts.get("dataset")
    cv = facts.get("id")
    response = await version_path.get_following(
        client,
        version_path.VERSIONS_ROUTE.format(
            id=segment(dataset if isinstance(dataset, str) else version.spec_id)
        ),
        route=version_path.VERSIONS_ROUTE,
        params={"version": cv if isinstance(cv, str) else version.content_version},
        deadline=deadline,
    )
    listed = version_path.json_object(response, what="version list")
    items = listed.get("items")
    entry = items[0] if isinstance(items, list) and items else None
    if isinstance(entry, Mapping):
        facts.update(
            {key: entry[key] for key in ("kept", "permanent", "expires_at") if key in entry}
        )
    return facts


async def _latest_facts(spec_id: str, *, deadline: CallDeadline) -> dict[str, Any]:
    """The facts of the latest version of the dataset `spec_id` (route 8).

    Raises:
        _NotAVersion: dfo-apis holds no `/v2` dataset under the id.
        UpstreamError: A dfo-apis call failed.
    """
    try:
        return await version_path.request_version(get_client(), spec_id, deadline=deadline)
    except UpstreamError as exc:
        if _problem_code(exc) in _NOT_HELD_CODES:
            raise _NotAVersion from exc
        raise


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


def _retention(facts: Mapping[str, Any]) -> str:
    """How long the link opens, from the version's retention members."""
    if facts.get("permanent") is True:
        return "no key needed, no expiry"
    expires_at = facts.get("expires_at")
    if isinstance(expires_at, str) and expires_at:
        return f"no key needed; it opens until the version expires on {expires_at[:10]}"
    return "no key needed"


def _digest(
    *,
    facts: Mapping[str, Any],
    version: FrameRef,
    file_key: str,
    file_name: str,
    entry: Mapping[str, Any],
    url: str,
) -> str:
    """The digest: the file with its shape and size, its link and how long it opens,
    whether it is still being written, the version the file holds (`frame_line`), the
    sources and their licences, and the columns the file holds."""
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
        f"Link: {url} ({_retention(facts)})",
    ]
    ready_in = _int(entry.get("ready_in"))
    if entry.get("state") == "pending":
        wait = f" in about {ready_in} s" if ready_in is not None else " shortly"
        lines.append(f"The file is still being written; the link serves it{wait}.")
    lines.append(frame_line(spec_id=version.spec_id, content_version=version.content_version))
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
    if file_key == "parquet":
        lines.append("Columns: the frame's columns, with node ids and codes and no _label columns.")
    else:
        lines.append(
            "Columns: one row per observation, with _label and _code columns beside each "
            "code, and the places' types."
        )
    return "\n".join(lines)


def _result(
    facts: Mapping[str, Any],
    *,
    named: Mapping[str, str] | None,
    export_format: str,
    bundle: bool,
) -> ToolResult:
    """The result for the version `facts` state, or a refusal for facts outside the
    contract. `named` is the pair the caller passed, `None` for a bare `spec_id`."""
    try:
        version = FrameRef.model_validate(
            {"spec_id": facts.get("dataset"), "content_version": facts.get("id")}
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
    client = get_client()
    try:
        url = client.public_url(version_path.api_path(href, what=f"{file_key} link"))
    except version_path.Refused as refused:
        return to_tool_result(refused.refusal)
    file_name = f"{version.content_version}.{_EXTENSIONS[file_key]}"
    media_type = _MEDIA_TYPES[file_key]
    exported = version.model_dump()
    frame_ref = dict(named) if named is not None else exported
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
        "state": entry.get("state") if isinstance(entry.get("state"), str) else None,
        "licences": _licences(facts),
        "kept": facts.get("kept") is True,
        "permanent": facts.get("permanent") is True,
        "expires_at": facts.get("expires_at") if isinstance(facts.get("expires_at"), str) else None,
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
        facts=facts, version=version, file_key=file_key, file_name=file_name, entry=entry, url=url
    )
    return ToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=structured,
        meta={EXPORT_META_KEY: export},
        is_error=False,
    )


async def _held_facts(
    spec_id: str, content_version: str | None, *, deadline: CallDeadline
) -> dict[str, Any] | ToolRefusal:
    """The facts of the version holding the frame, or the refusal of a frame the store
    could not read. See the module docstring.

    Raises:
        _NotAVersion: dfo-apis holds no `/v2` version under the pair or id.
        version_path.Refused: A dfo-apis answer is outside the contract.
        UpstreamError: A dfo-apis call failed.
    """
    if content_version is None:
        return await _latest_facts(spec_id, deadline=deadline)
    try:
        pair = FrameRef(spec_id=spec_id, content_version=content_version)
    except ValidationError as exc:
        # No version's pair; the version 1 door answers it.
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
    stored = version is not None
    if version is None:
        version = pair
    return await _pair_facts(version, deadline=deadline, stored=stored)


async def version_export(
    *,
    spec_id: str,
    content_version: str | None,
    export_format: str,
    bundle: bool,
    deadline: CallDeadline,
) -> ToolResult | None:
    """`export_data`'s result for a frame a `/v2` version holds, its refusal, or `None`
    for a frame the version 1 exports door serves. See the module docstring."""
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
    named = (
        None
        if content_version is None
        else {"spec_id": spec_id, "content_version": content_version}
    )
    return _result(facts, named=named, export_format=export_format, bundle=bundle)
