"""The `sources` tool: what DFO holds, and how one dataset is made.

`search` answers a question that names data. A question about the data
itself -- what DFO holds, who publishes it, how a dataset is built -- names
no indicator to resolve, so it has no spec_id and `search` cannot answer it.
This tool reads the Graph API's two source doors instead and renders each
as a digest a model can quote from without inventing a dataset's name:

- with no `ref`, the source catalogue (`GET /api/graph/sources`): every
  publisher, each with the datasets DFO holds from it, one line per dataset
  with its years, cadence, licence and the first sentence of its
  description, opened by the counts of what DFO holds from the search
  catalogue (`data_mcp.catalogue_counts`), or a line saying they are
  unavailable;
- with a `ref`, one dataset's documentation (`GET /api/graph/documentation/
  {dcid}`): what it is, who publishes it, its licence and cadence, its
  coverage, its methodology and data notes when the publisher wrote any,
  how DFO transforms it, and, in plain words, what the door holds but
  could not read and what is not published for it.

Upstream access goes through the shared `UpstreamClient`; this module reads
the two doors' wire shapes and nothing else of the Graph API. A licence's
dates are labelled for what they are: `last_update` is the day DFO
downloaded the data, and `next_expected_update` the month the publisher's
next release is expected, marked overdue once that month has passed.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Annotated, Any, NamedTuple

from common.apis.dcid import DCID_MAX_LENGTH, has_dot_segment, is_dcid
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult
from pydantic import BaseModel, ConfigDict, Field

from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.search.answer import scope_sources
from data_mcp.sources.render import (
    DOCUMENTED_SOURCE_KINDS,
    MAX_NAMED_SOURCES,
    NOT_READABLE,
    PUBLISHER_SOURCE_KIND,
)
from data_mcp.upstream.catalogue_counts import (
    COUNTS_UNAVAILABLE,
    counts_sentence,
    read_catalogue_counts,
)
from data_mcp.upstream.deadline import within_current_call
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)


# The wall-clock budget for one `sources` call, every read and retry included. It
# sits below the harness's 60 s `mcp_call_timeout_s`, as `search`'s does, so a
# slow upstream ends in a typed refusal here before the harness gives up.
SOURCES_CALL_BUDGET_S = 55.0


def _call_deadline(budget_s: float) -> CallDeadline:
    """The deadline for one `sources` call: a retry starts only while time remains."""
    return CallDeadline.after(budget_s)


def _utc_today() -> date:
    return datetime.now(UTC).date()


# The clock that decides whether a next release is overdue. Tests replace it.
_today: Callable[[], date] = _utc_today
_LEADING_DATE = re.compile(r"(?P<year>\d{4})-(?P<month>\d{2})(?:-(?P<day>\d{2}))?")

_CATALOGUE_ROUTE = "/api/graph/sources"
_DOCUMENTATION_ROUTE = "/api/graph/documentation/{dcid}"

# The Graph API's own ceiling on a dcid in a path (`graph_api.routing.
# DCID_MAX_LENGTH`); a longer ref answers 400 before any read.
_REF_MAX_CHARS = 512

# A dataset's description is cut to its first sentence in the catalogue, and
# that sentence to this many characters, so the whole catalogue stays one tool result.
_CATALOGUE_DESCRIPTION_CAP = 240
# The documentation digest's own caps: a methodology past this is cut with a
# line saying so; data notes, transformation steps and releases past these
# counts collapse to a count.
_METHODOLOGY_CAP = 6_000
_DATA_NOTE_CAP = 10
_TRANSFORMATION_CAP = 10
_RELEASE_CAP = 3
# One result, catalogue or documentation, stays under this many characters,
# the same bound `get_skill` puts on a skill body. A catalogue over it drops
# its description sentences first; anything still over is cut at a line break.
RESULT_CAP_CHARS = 32_000

# The closing line of a catalogue cut to fit one result.
CUT_CATALOGUE_NOTE = (
    "This catalogue is cut: it leaves datasets out, so a dataset or publisher it "
    "does not show may still be held."
)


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


class _Catalogue(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sources: list[_CatalogueEntry]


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


def _render_catalogue(catalogue: _Catalogue, *, counts: str) -> tuple[str, dict[str, Any]]:
    """The catalogue as a digest grouped by publisher, opened by `counts`, and
    its small answer, under `RESULT_CAP_CHARS`: without description sentences
    when the full digest is over it, and cut at a line break when that is
    still over. A cut catalogue ends with `CUT_CATALOGUE_NOTE` and its answer
    carries `cut: True`."""
    content, answer = _catalogue_digest(catalogue, counts=counts, with_descriptions=True)
    if len(content) > RESULT_CAP_CHARS:
        content, answer = _catalogue_digest(catalogue, counts=counts, with_descriptions=False)
        answer["descriptions_left_out"] = True
    if len(content) <= RESULT_CAP_CHARS:
        return content, answer
    answer["cut"] = True
    cap = RESULT_CAP_CHARS - len(CUT_CATALOGUE_NOTE) - 1
    return f"{_bounded(content, what='datasets', cap=cap)}\n{CUT_CATALOGUE_NOTE}", answer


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


def _catalogue_digest(
    catalogue: _Catalogue, *, counts: str, with_descriptions: bool
) -> tuple[str, dict[str, Any]]:
    """The catalogue digest under its `counts` line, with or without each
    dataset's first description sentence."""
    lines = [
        counts,
        "Datasets by publisher, one line per dataset: label [ref] (years; cadence; licence)"
        + (
            " -- the first sentence of its description."
            if with_descriptions
            else ". Descriptions are left out to fit one result."
        )
        + " Pass a dataset's ref to this tool for its full documentation.",
    ]
    for entry in catalogue.sources:
        lines.append("")
        lines.append(f"## {entry.source.label} [{entry.data_commons.label}]")
        lines.extend(_entry_lines(entry, with_descriptions=with_descriptions))
    answer = {"publishers": [entry.source.label for entry in catalogue.sources]}
    return "\n".join(lines), answer


def _entry_lines(entry: _CatalogueEntry, *, with_descriptions: bool) -> list[str]:
    """One catalogue entry's datasets, a line each, and a line counting those
    served through DFO's own version."""
    lines = [
        _dataset_line(dataset, with_description=with_descriptions) for dataset in entry.datasets
    ]
    if superseded := _superseded_line(entry):
        lines.append(superseded)
    return lines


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


def _plain_gap(path: str) -> str:
    """A `gaps` entry, a dotted wire path, in plain words: `scope_and_units.countries` ->
    `countries covered`; the rest read as their last segment."""
    named = {
        "scope_and_units.countries": "countries covered",
        "scope_and_units.years_covered": "years covered",
        "scope_and_units.granularity": "granularity",
        "scope_and_units.currency": "currency",
        "methodology.description": "methodology",
        "data_notes": "data notes",
        "usage.api_access": "API usage example",
        "usage.python": "Python usage example",
        "license.type": "licence",
        "license.update_cadence": "update cadence",
        "details.citation": "citation",
        "transformation_log": "transformation log",
        "version_history": "version history",
    }
    return named.get(path, path.rsplit(".", 1)[-1].replace("_", " "))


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


def _render_documentation(
    ref: str, doc: _Documentation, *, today: date
) -> tuple[str, dict[str, Any]]:
    """One dataset's documentation as a digest, and its small answer; `today`
    decides whether the next release is overdue."""
    details, licence, scope = doc.details, doc.license, doc.scope_and_units
    title = details.name_of_source or ref
    lines = [f"# {title} [{ref}]"]
    who = _facts(
        f"Publisher: {details.publisher}" if details.publisher else None,
        f"part of {details.data_commons.label}" if details.data_commons else None,
    )
    if who:
        lines.append(who + ".")
    if details.description:
        lines.append(details.description.strip())
    licence_facts = _facts(
        licence.type,
        f"updated {licence.update_cadence.lower()}" if licence.update_cadence else None,
    )
    if licence_facts:
        line = f"Licence: {licence_facts}."
        if licence.url:
            line += f" Terms: {licence.url}"
        lines.append(line)
    release_dates = _release_dates(licence, today=today)
    if release_dates:
        lines.append(f"{release_dates}.")
    coverage = _facts(scope.years_covered, scope.granularity, scope.currency)
    if scope.countries:
        coverage = _facts(coverage, f"{len(scope.countries)} countries")
    if coverage:
        lines.append(f"Coverage: {coverage}.")
    if details.citation:
        lines.append(f"Citation: {details.citation}")
    methodology = (doc.methodology.description or "").strip()
    if methodology:
        if len(methodology) > _METHODOLOGY_CAP:
            cut = methodology[:_METHODOLOGY_CAP].rstrip()
            methodology = (
                f"{cut}\n[Methodology cut at {len(cut):,} of {len(methodology):,} characters.]"
            )
        lines.append(f"Methodology:\n{methodology}")
    if doc.data_notes:
        shown = doc.data_notes[:_DATA_NOTE_CAP]
        notes = "\n".join(f"- {note.strip()}" for note in shown)
        remaining = len(doc.data_notes) - len(shown)
        tail = f"\n- and {remaining} more" if remaining > 0 else ""
        lines.append(f"Data notes:\n{notes}{tail}")
    if doc.transformation_log:
        shown_steps = doc.transformation_log[:_TRANSFORMATION_CAP]
        steps = "\n".join(
            f"- {step.transformation}: {_first_sentence(step.description, _CATALOGUE_DESCRIPTION_CAP)}"
            for step in shown_steps
        )
        remaining = len(doc.transformation_log) - len(shown_steps)
        tail = f"\n- and {remaining} more steps" if remaining > 0 else ""
        lines.append(f"How DFO transforms it:\n{steps}{tail}")
    if doc.version_history:
        shown_releases = doc.version_history[:_RELEASE_CAP]
        releases = "\n".join(
            f"- {release.date}: {release.title} ({len(release.changes)} change(s))"
            for release in shown_releases
        )
        lines.append(f"Releases, newest first:\n{releases}")
    links = _facts(
        f"Source page: {details.source_url}" if details.source_url else None,
        f"Data download: {details.source_data_url}" if details.source_data_url else None,
    )
    if links:
        lines.append(links + ".")
    unreadable = {error.member: error.reason for error in doc.document_errors}
    if unreadable:
        # The door holds these members but could not read them; saying they
        # are not published would be false, so they get their own line.
        read_failures = ", ".join(
            f"{_plain_gap(member)} ({reason.replace('_', ' ')})"
            for member, reason in sorted(unreadable.items())
        )
        lines.append(f"Published but could not be read: {read_failures}.")
    absent = sorted({_plain_gap(path) for path in doc.gaps if path not in unreadable})
    if absent:
        lines.append(f"Not published for this dataset: {', '.join(absent)}.")
    answer = {
        "ref": ref,
        "name": details.name_of_source,
        "publisher": details.publisher,
        "license_type": licence.type,
        "years_covered": scope.years_covered,
        "gaps": list(doc.gaps),
        "document_errors": [error.member for error in doc.document_errors],
    }
    return "\n\n".join(lines), answer


async def sources(
    ref: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=_REF_MAX_CHARS,
            description=(
                "A dataset's ref as the catalogue names it, for that dataset's documentation; "
                "leave unset for the catalogue of everything DFO holds."
            ),
        ),
    ] = None,
) -> ToolResult:
    """What data DFO holds, and how one of its datasets is made.

    Call this with no `ref` to learn what DFO holds: how many indicators,
    datasets, publishers, countries and aid donors and recipients, then every
    publisher and, under each, the datasets DFO serves from it, one line per
    dataset with its years, update cadence, licence and the first sentence of
    its description. Use it
    for a question about the data itself rather than about a measure -- what
    datasets exist, who publishes them, how far back they go -- which `search`
    cannot answer because it names no indicator to resolve. The catalogue
    shows each dataset under one name and the publisher DFO reads it from, so
    an acronym, another title or another publisher's name for a dataset DFO
    holds may be missing from it, and a catalogue that ends saying it is cut
    leaves datasets out. A name it does not show proves no absence.

    Call it with a `ref` from the catalogue for that dataset's documentation:
    what it is, who publishes it, its licence and cadence, when DFO downloaded
    it and when the publisher's next release is expected, its coverage, its
    methodology and data notes when the publisher wrote any, how DFO transforms
    it, and what is not published for it, named plainly. A ref the catalogue
    does not name refuses `node_not_held`.

    Args:
        ref: A dataset's ref from the catalogue, or unset for the catalogue.

    Returns:
        The catalogue, or one dataset's documentation, as a digest.
    """
    deadline = within_current_call(_call_deadline(SOURCES_CALL_BUDGET_S))
    if ref is None:
        return await _catalogue_result(deadline=deadline)
    refusal = _ref_refusal(ref)
    if refusal is not None:
        return refusal
    return await _documentation_result(ref, today=_today(), deadline=deadline)


async def _counts_line(
    *, deadline: CallDeadline | None = None
) -> tuple[str, dict[str, Any] | None]:
    """The counts sentence and counts of the live search catalogue, or
    `COUNTS_UNAVAILABLE` and `None` when it could not be read."""
    try:
        _version, counts = await read_catalogue_counts(deadline=deadline)
    except (UpstreamError, ValueError) as exc:
        logger.warning("search catalogue counts not read: %s", exc)
        return COUNTS_UNAVAILABLE, None
    return counts_sentence(counts), counts.model_dump()


async def _source_catalogue(*, deadline: CallDeadline | None = None) -> _Catalogue | ToolResult:
    """The Graph API's source catalogue, or the refusal for a read that failed;
    `deadline` bounds the read, retries included."""
    try:
        response = await get_client().request(
            "GET", _CATALOGUE_ROUTE, route=_CATALOGUE_ROUTE, deadline=deadline
        )
    except UpstreamError as exc:
        return _refusal_from_upstream(exc, None)
    try:
        return _Catalogue.model_validate(response.json())
    except ValueError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=f"the source catalogue did not match the shape this service expects: {exc}"
            )
        )


async def _catalogue_result(*, deadline: CallDeadline | None = None) -> ToolResult:
    """The catalogue digest under the counts line, or the refusal for a
    source catalogue read that failed. The two reads run together."""
    (counts, counted), catalogue = await asyncio.gather(
        _counts_line(deadline=deadline), _source_catalogue(deadline=deadline)
    )
    if isinstance(catalogue, ToolResult):
        return catalogue
    content, answer = _render_catalogue(catalogue, counts=counts)
    answer["counts"] = counted
    return ToolResult(content=content, structured_content=answer, is_error=False)


async def _documentation(
    ref: str, *, today: date, deadline: CallDeadline | None = None
) -> tuple[str, dict[str, Any]] | ToolResult:
    """One dataset's documentation digest, under `RESULT_CAP_CHARS`, and small
    answer, or the refusal for a read that failed; `deadline` bounds the read,
    retries included."""
    doc = await _read_documentation(ref, deadline=deadline)
    if isinstance(doc, ToolResult):
        return doc
    content, answer = _render_documentation(ref, doc, today=today)
    return _bounded(content, what="documentation"), answer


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


async def _documentation_result(
    ref: str, *, today: date, deadline: CallDeadline | None = None
) -> ToolResult:
    """One dataset's documentation digest, or the refusal for a read that failed."""
    read = await _documentation(ref, today=today, deadline=deadline)
    if isinstance(read, ToolResult):
        return read
    content, answer = read
    return ToolResult(content=content, structured_content=answer, is_error=False)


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


def _classify_named_sources(
    sources: Sequence[Mapping[str, str]],
) -> tuple[dict[str, str], list[str], dict[str, str]]:
    """Split named sources with no I/O into publishers (ref to label), documented
    refs to read, and `refused`, `NOT_READABLE` for each of a missing or unknown
    `kind` or a malformed ref."""
    publishers: dict[str, str] = {}
    documented: list[str] = []
    refused: dict[str, str] = {}
    for source in sources:
        ref, kind = source["ref"], source.get("kind")
        if kind == PUBLISHER_SOURCE_KIND:
            publishers[ref] = source["label"]
        elif kind not in DOCUMENTED_SOURCE_KINDS:
            logger.warning("named source %s has kind %r, not a source kind; not read", ref, kind)
            refused[ref] = NOT_READABLE
        elif _ref_refusal(ref) is not None:
            logger.warning("named source %s is not a well-formed ref; not read", ref)
            refused[ref] = NOT_READABLE
        else:
            documented.append(ref)
    return publishers, documented, refused


def never_readable_sources(envelope: Mapping[str, Any]) -> dict[str, str]:
    """`NOT_READABLE` for each named source no read could accept (a missing or
    unknown `kind`, a malformed ref), keyed by ref. It does no I/O, so a caller
    short of time still states these as not readable, not as a temporary failure."""
    return _classify_named_sources(_named_scope_sources(envelope))[2]


async def named_source_documents(
    envelope: Mapping[str, Any], *, deadline: CallDeadline | None = None
) -> NamedSourceReads:
    """What this tool reads for each source a catalogue answer's `scope.sources`
    names: `documents`, keyed by ref, holds a short summary of each, under
    `NAMED_SOURCE_CAP` characters, with its full documentation left to a
    `sources` call with its ref. A `dataset`'s or `provenance`'s summary is its
    heading, publisher, first description sentence, coverage and licence
    (`_documentation_summary`); a publisher's (`source`) is its dataset lines
    without descriptions from one catalogue read (`_publisher_summary`), `""`
    when the catalogue groups none under it. `refused` holds the code of each
    source whose read a retry would not change, such as `node_not_held` or
    `capability_unavailable`, and `NOT_READABLE` for each one never read: a ref
    that is not well-formed, or a source with no source `kind`. A final refusal of
    the one catalogue read puts its code in `refused` for every named publisher:
    the digest states each as unknown, since the refusal says nothing about a
    publisher.

    Only the first `MAX_NAMED_SOURCES` (`data_mcp.digest.named_sources`) are
    read. `deadline` bounds every read; one still running when it passes fails.
    A read that fails or raises is left out with a WARNING, and the digest names
    that source as unread. Any other answer reads nothing. The reads run together.
    """
    sources = _named_scope_sources(envelope)
    if not sources:
        return NamedSourceReads({}, {})
    today = _today()
    publishers, documented, refused = _classify_named_sources(sources)
    reads: dict[tuple[str, ...], Awaitable[_Read]] = {
        (ref,): _guarded(ref, _named_documentation(ref, today=today, deadline=deadline))
        for ref in documented
    }
    publisher_refs = tuple(publishers)
    if publishers:
        reads[publisher_refs] = _guarded(
            "the source catalogue", _named_publishers(publishers, deadline=deadline)
        )
    results = await asyncio.gather(*reads.values())
    documents: dict[str, str] = {}
    for refs, read in zip(reads, results, strict=True):
        documents.update(read.documents)
        if read.code is not None:
            refused.update(dict.fromkeys(refs, read.code))
    # The order the scope names them in, which the digest renders.
    return NamedSourceReads(
        {
            source["ref"]: documents[source["ref"]]
            for source in sources
            if source["ref"] in documents
        },
        {source["ref"]: refused[source["ref"]] for source in sources if source["ref"] in refused},
    )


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
    pointer to the full documentation (`data_mcp.digest.render_digest`'s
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


async def _named_publishers(
    publishers: Mapping[str, str], *, deadline: CallDeadline | None
) -> dict[str, str] | ToolResult:
    """Each named publisher's summary from one catalogue read, keyed by its ref
    (`_publisher_summary`). A publisher the catalogue groups no datasets under
    maps to `""`, which the digest reads as "groups none"; the result is the
    catalogue read's refusal when that read failed."""
    catalogue = await _source_catalogue(deadline=deadline)
    if isinstance(catalogue, ToolResult):
        return catalogue
    return {
        ref: _publisher_summary(
            ref, label, [entry for entry in catalogue.sources if entry.source.ref == ref]
        )
        for ref, label in publishers.items()
    }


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


__all__ = ["NamedSourceReads", "named_source_documents", "never_readable_sources", "sources"]
