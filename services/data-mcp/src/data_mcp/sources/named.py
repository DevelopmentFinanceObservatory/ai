"""Reads of the sources a caller names, gathered as `NamedSourceReads`."""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any, NamedTuple

from common.apis.dcid import DCID_MAX_LENGTH, has_dot_segment, is_dcid
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult
from pydantic import BaseModel, ConfigDict

from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.search.answer import scope_sources
from data_mcp.sources.render import MAX_NAMED_SOURCES
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)


def _utc_today() -> date:
    return datetime.now(UTC).date()


# The clock that decides whether a next release is overdue. Tests replace it.
_today: Callable[[], date] = _utc_today
_LEADING_DATE = re.compile(r"(?P<year>\d{4})-(?P<month>\d{2})(?:-(?P<day>\d{2}))?")

_CATALOGUE_ROUTE = "/api/graph/sources"
_DOCUMENTATION_ROUTE = "/api/graph/documentation/{dcid}"

# A dataset's description is cut to its first sentence in the catalogue, and
# that sentence to this many characters, so the whole catalogue stays one tool result.
_CATALOGUE_DESCRIPTION_CAP = 240
# One result, catalogue or documentation, stays under this many characters,
# the same bound `get_skill` puts on a skill body. A catalogue over it drops
# its description sentences first; anything still over is cut at a line break.
RESULT_CAP_CHARS = 32_000


class _Ref(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ref: str
    label: str


class _DataCommons(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    label: str


class _Dataset(BaseModel):
    """One Dataset group of the catalogue, with the card facts the catalogue job computed."""

    model_config = ConfigDict(extra="ignore")

    ref: str
    label: str
    description: str | None = None
    license_type: str | None = None
    update_cadence: str | None = None
    years_covered: str | None = None
    source_url: str | None = None


class _Exclusion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ref: str
    reason: str


class _CatalogueEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source: _Ref
    data_commons: _DataCommons
    datasets: list[_Dataset] = []
    exclusions: list[_Exclusion] = []


class _Details(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name_of_source: str | None = None
    publisher: str | None = None
    data_commons: _DataCommons | None = None
    description: str | None = None
    source_url: str | None = None
    source_data_url: str | None = None
    citation: str | None = None


class _License(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str | None = None
    url: str | None = None
    update_cadence: str | None = None
    # The day DFO downloaded the data, an ISO 8601 date or timestamp.
    last_update: str | None = None
    # When the publisher's next release is expected, an ISO 8601 month or date.
    next_expected_update: str | None = None


class _ScopeAndUnits(BaseModel):
    model_config = ConfigDict(extra="ignore")

    countries: list[str] = []
    years_covered: str | None = None
    granularity: str | None = None
    currency: str | None = None


class _Methodology(BaseModel):
    model_config = ConfigDict(extra="ignore")

    description: str | None = None


class _Transformation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    transformation: str
    description: str


class _Change(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: str
    note: str


class _Release(BaseModel):
    model_config = ConfigDict(extra="ignore")

    date: str
    title: str
    changes: list[_Change] = []


class _DocumentError(BaseModel):
    """A member of the stored document the door holds but could not read."""

    model_config = ConfigDict(extra="ignore")

    member: str
    line: int | None = None
    reason: str


class _Documentation(BaseModel):
    """The fields of the documentation door's `SourceDocumentation` this tool reads."""

    model_config = ConfigDict(extra="ignore")

    details: _Details
    license: _License
    scope_and_units: _ScopeAndUnits = _ScopeAndUnits()
    methodology: _Methodology = _Methodology()
    data_notes: list[str] = []
    transformation_log: list[_Transformation] = []
    version_history: list[_Release] = []
    gaps: list[str] = []
    document_errors: list[_DocumentError] = []


def _ref_refusal(ref: str) -> ToolResult | None:
    """A refusal for a ref the documentation door could never serve, or `None`."""
    if not is_dcid(ref) or has_dot_segment(ref):
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="sources",
                pointer="/ref",
                detail=(
                    f"{ref!r} is not a well-formed dataset ref; expected one or more "
                    "'/'-separated segments of letters, digits, '_', '.', or '-', in at "
                    f"most {DCID_MAX_LENGTH} characters, as the catalogue names them"
                ),
            )
        )
    return None


def _refusal_from_upstream(exc: UpstreamError, ref: str | None) -> ToolResult:
    """Map a failed Graph source door read onto the refusal grammar.

    `node_not_held` is the door's answer for a dataset this deployment does
    not hold; `request_invalid` for a node that is not a source. A bare
    `not_found` comes from the platform's router, which answers it for every
    path under a surface this deployment does not mount.
    """
    if exc.code == "node_not_held" and ref is not None:
        refusal = ToolRefusal.node_not_held(
            dcids=[ref], trace_id=exc.trace_id, capability_version=exc.capability_version
        )
    elif exc.code == "request_invalid" and ref is not None:
        refusal = ToolRefusal.request_invalid(
            tool="sources",
            pointer="/ref",
            detail=exc.detail or f"{ref!r} is not a dataset the catalogue names",
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        )
    elif exc.code == "not_found":
        refusal = ToolRefusal.capability_unavailable(
            detail="this deployment does not serve the Graph API's source doors",
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        )
    else:
        refusal = from_upstream_error(exc, tool="sources")
    return to_tool_result(refusal)


def _first_sentence(text: str, cap: int) -> str:
    """`text` up to its first sentence end, then cut to `cap` characters."""
    flat = " ".join(text.split())
    ends = [at for at in (flat.find(end) for end in (". ", "! ", "? ")) if at != -1]
    if ends:
        flat = flat[: min(ends) + 1]
    if len(flat) <= cap:
        return flat
    return flat[: cap - 1].rstrip() + "…"


def _facts(*values: str | None) -> str:
    """The stated facts of `values`, joined; `""` when none is stated."""
    stated = [value for value in values if value]
    return "; ".join(stated)


def _bounded(content: str, *, what: str, cap: int = RESULT_CAP_CHARS) -> str:
    """`content` cut at its last line break under `cap`, with a closing line
    counting the lines left out; `content` itself when it fits."""
    if len(content) <= cap:
        return content
    cut = content.rfind("\n", 0, cap - 200)
    if cut < 0:
        cut = cap - 200
    kept = content[:cut]
    # A cut inside a line leaves that line's rest out too, so it counts as one.
    left = content[cut:].count("\n") + (0 if content[cut] == "\n" else 1)
    return f"{kept}\n[Cut to fit one result: {left} more lines of {what} left out.]"


def _dataset_line(dataset: _Dataset, *, with_description: bool) -> str:
    """`- label [ref] (years; cadence; licence)`, and `with_description` the
    first sentence of its description."""
    facts = _facts(dataset.years_covered, dataset.update_cadence, dataset.license_type)
    line = f"- {dataset.label} [{dataset.ref}]"
    if facts:
        line += f" ({facts})"
    if with_description and dataset.description:
        line += f" -- {_first_sentence(dataset.description, _CATALOGUE_DESCRIPTION_CAP)}"
    return line


def _superseded_line(entry: _CatalogueEntry) -> str | None:
    """The line counting an entry's datasets served through DFO's own version, or `None`."""
    superseded = [x for x in entry.exclusions if x.reason == "superseded_by_dfo"]
    if not superseded:
        return None
    return (
        f"- {len(superseded)} dataset(s) from this publisher are served through DFO's "
        "own version instead."
    )


def _release_dates(licence: _License, *, today: date) -> str:
    """The licence's dates, each labelled for what it is: the day DFO downloaded
    the data, and when the publisher's next release is expected. The expected
    date is marked overdue once it falls before `today`, by day for a
    `YYYY-MM-DD` value and by month for a `YYYY-MM` one. A date with no leading
    `YYYY-MM` is not marked. Returns `""` when neither date is stated."""
    downloaded = licence.last_update.split("T", 1)[0] if licence.last_update else None
    expected = licence.next_expected_update
    due = _LEADING_DATE.match(expected) if expected else None
    if due is not None:
        parts = tuple(int(part) for part in due.groups() if part is not None)
        if parts < (today.year, today.month, today.day)[: len(parts)]:
            expected = f"{expected} (overdue)"
    return _facts(
        f"Downloaded by DFO {downloaded}" if downloaded else None,
        f"Next release expected {expected}" if expected else None,
    )


async def _read_documentation(
    ref: str, *, deadline: CallDeadline | None
) -> _Documentation | ToolResult:
    """One dataset's documentation, or the refusal for a read that failed."""
    try:
        response = await get_client().request(
            "GET",
            f"/api/graph/documentation/{ref}",
            route=_DOCUMENTATION_ROUTE,
            deadline=deadline,
        )
    except UpstreamError as exc:
        return _refusal_from_upstream(exc, ref)
    try:
        return _Documentation.model_validate(response.json())
    except ValueError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=f"the source documentation did not match the shape this service expects: {exc}"
            )
        )


class NamedSourceReads(NamedTuple):
    """What `named_source_documents` read: each source's summary by ref, and the
    code of each source whose read a retry would not change, or `NOT_READABLE`
    for one never read, by ref."""

    documents: dict[str, str]
    refused: dict[str, str]


# The retry modes of a refusal that a retry may change; any other mode is final.
_RETRYABLE_MODES = frozenset({RetryMode.RETRY_AFTER_DELAY, RetryMode.REFRESH_THEN_RETRY})

# A named source's summary stays under this many characters, and a named
# publisher's summary lists at most this many datasets; `sources` reads the rest.
NAMED_SOURCE_CAP = 3_000
_NAMED_DATASET_LINES = 20


def _named_scope_sources(envelope: Mapping[str, Any]) -> list[dict[str, str]]:
    """The first `MAX_NAMED_SOURCES` sources a catalogue answer's scope names;
    empty for any other answer or a scope that cannot be read."""
    if envelope.get("kind") != "catalogue":
        return []
    try:
        return scope_sources(envelope)[:MAX_NAMED_SOURCES]
    except (AttributeError, TypeError):
        # The digest refuses an envelope of this shape as unusable.
        logger.warning("catalogue answer's scope is not readable; no named source read")
        return []


class _Read(NamedTuple):
    documents: dict[str, str]
    # The refusal's code when a retry would not change it; `None` otherwise.
    code: str | None


async def _guarded(what: str, read: Awaitable[dict[str, str] | ToolResult]) -> _Read:
    """`read`'s documents, or none with a WARNING when it refused or raised, and
    the refusal's code when its retry mode says a retry would not change it, so
    one failed read leaves the rest of a catalogue answer whole."""
    try:
        result = await read
    except Exception:
        logger.warning("named source read of %s raised", what, exc_info=True)
        return _Read({}, None)
    if isinstance(result, ToolResult):
        body = result.structured_content or {}
        logger.warning(
            "named source read of %s refused: code=%s message=%s",
            what,
            body.get("code"),
            body.get("message"),
        )
        final = body.get("retry_mode") not in _RETRYABLE_MODES
        return _Read({}, str(body["code"]) if final and body.get("code") else None)
    return _Read(result, None)


async def _named_documentation(
    ref: str, *, today: date, deadline: CallDeadline | None
) -> dict[str, str] | ToolResult:
    """`{ref: summary}`, or the refusal for a read that failed."""
    doc = await _read_documentation(ref, deadline=deadline)
    if isinstance(doc, ToolResult):
        return doc
    return {ref: _documentation_summary(ref, doc, today=today)}


def _documentation_summary(ref: str, doc: _Documentation, *, today: date) -> str:
    """A named dataset's summary: its heading, publisher, first description
    sentence, coverage, licence and release dates, under `NAMED_SOURCE_CAP`.
    It names no tool: the digest that shows it closes with its caller's
    pointer to the full documentation (`data_mcp.search.digest.render_digest`'s
    `sources_pointer`), since the public surface reads it through `describe`."""
    details, licence, scope = doc.details, doc.license, doc.scope_and_units
    lines = [f"# {details.name_of_source or ref} [{ref}]"]
    if details.publisher:
        lines.append(f"Publisher: {details.publisher}.")
    if details.description:
        lines.append(_first_sentence(details.description, _CATALOGUE_DESCRIPTION_CAP))
    coverage = _facts(scope.years_covered, scope.granularity, scope.currency)
    if scope.countries:
        coverage = _facts(coverage, f"{len(scope.countries)} countries")
    if coverage:
        lines.append(f"Coverage: {coverage}.")
    if licence.type:
        lines.append(f"Licence: {licence.type}.")
    if release_dates := _release_dates(licence, today=today):
        lines.append(f"{release_dates}.")
    return _bounded("\n".join(lines), what="documentation", cap=NAMED_SOURCE_CAP)


def _publisher_summary(ref: str, label: str, entries: Sequence[_CatalogueEntry]) -> str:
    """A named publisher's summary, under `NAMED_SOURCE_CAP`: a heading with its
    label, then one sub-heading per catalogue entry, with the data commons it
    sits in, over that entry's dataset lines without descriptions. It lists at
    most `_NAMED_DATASET_LINES` datasets and counts the rest. An entry past that
    limit loses its sub-heading too, unless it names a superseded edition.

    When the entries hold no dataset but name superseded editions, only those
    lines follow the heading, which the digest reads as a holding served through
    DFO's own version. The summary is `""` when they hold neither. Like
    `_documentation_summary`, it names no tool."""
    lines: list[str] = []
    listed = 0
    total = sum(len(entry.datasets) for entry in entries)
    if total == 0:
        superseded_only = [line for entry in entries if (line := _superseded_line(entry))]
        if not superseded_only:
            return ""
        return "\n".join([f"# {label} [{ref}]", *superseded_only])
    for entry in entries:
        superseded = _superseded_line(entry)
        full = listed >= _NAMED_DATASET_LINES
        if superseded is None and (full or not entry.datasets):
            continue
        lines.append(f"## {entry.source.label} [{entry.data_commons.label}]")
        shown = entry.datasets[: _NAMED_DATASET_LINES - listed]
        lines.extend(_dataset_line(dataset, with_description=False) for dataset in shown)
        listed += len(shown)
        if superseded is not None:
            lines.append(superseded)
    if total > listed:
        lines.append(f"- and {total - listed} more.")
    return _bounded(
        "\n".join(
            [
                f"# Datasets DFO holds from {label} [{ref}]",
                "One line per dataset: label [ref] (years; cadence; licence).",
                *lines,
            ]
        ),
        what="datasets",
        cap=NAMED_SOURCE_CAP,
    )
