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
  catalogue (`data_mcp.upstream.catalogue_counts`), or a line saying they are
  unavailable;
- with a `ref`, one dataset's documentation (`GET /api/graph/documentation/{dcid}`):
  what it is, who publishes it, its licence and cadence, its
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
from collections.abc import Awaitable, Mapping, Sequence
from datetime import date
from typing import TYPE_CHECKING, Annotated, Any

from common.mcp.refusal import shape_mismatch_detail
from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult
from pydantic import BaseModel, ConfigDict, Field

from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.sources.catalogue import CUT_CATALOGUE_NOTE, entry_lines, render_documentation
from data_mcp.sources.named import (
    CATALOGUE_ROUTE,
    RESULT_CAP_CHARS,
    CatalogueEntry,
    NamedSourceReads,
    bounded,
    guarded,
    named_documentation,
    named_scope_sources,
    publisher_summary,
    read_documentation,
    ref_refusal,
    refusal_from_upstream,
    today,
)
from data_mcp.sources.render import DOCUMENTED_SOURCE_KINDS, NOT_READABLE, PUBLISHER_SOURCE_KIND
from data_mcp.upstream.catalogue_counts import (
    COUNTS_UNAVAILABLE,
    counts_sentence,
    read_catalogue_counts,
)
from data_mcp.upstream.deadline import within_current_call
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client

if TYPE_CHECKING:
    from data_mcp.sources.named import Read

logger = logging.getLogger(__name__)

# The wall-clock budget for one `sources` call, every read and retry included. It
# sits below the harness's 60 s `mcp_call_timeout_s`, as `search`'s does, so a
# slow upstream ends in a typed refusal here before the harness gives up.
SOURCES_CALL_BUDGET_S = 55.0


def _call_deadline(budget_s: float) -> CallDeadline:
    """The deadline for one `sources` call: a retry starts only while time remains."""
    return CallDeadline.after(budget_s)


# The Graph API's own ceiling on a dcid in a path (`graph_api.routing.DCID_MAX_LENGTH`);
# a longer ref answers 400 before any read.
_REF_MAX_CHARS = 512


class _Catalogue(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sources: list[CatalogueEntry]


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
    return f"{bounded(content, what='datasets', cap=cap)}\n{CUT_CATALOGUE_NOTE}", answer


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
        lines.extend(entry_lines(entry, with_descriptions=with_descriptions))
    answer = {"publishers": [entry.source.label for entry in catalogue.sources]}
    return "\n".join(lines), answer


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
    refusal = ref_refusal(ref)
    if refusal is not None:
        return refusal
    return await _documentation_result(ref, today=today(), deadline=deadline)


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
            "GET", CATALOGUE_ROUTE, route=CATALOGUE_ROUTE, deadline=deadline
        )
    except UpstreamError as exc:
        return refusal_from_upstream(exc, None)
    try:
        return _Catalogue.model_validate(response.json())
    except ValueError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=shape_mismatch_detail("source catalogue", exc, _Catalogue)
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
    doc = await read_documentation(ref, deadline=deadline)
    if isinstance(doc, ToolResult):
        return doc
    content, answer = render_documentation(ref, doc, today=today)
    return bounded(content, what="documentation"), answer


async def _documentation_result(
    ref: str, *, today: date, deadline: CallDeadline | None = None
) -> ToolResult:
    """One dataset's documentation digest, or the refusal for a read that failed."""
    read = await _documentation(ref, today=today, deadline=deadline)
    if isinstance(read, ToolResult):
        return read
    content, answer = read
    return ToolResult(content=content, structured_content=answer, is_error=False)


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
        elif ref_refusal(ref) is not None:
            logger.warning("named source %s is not a well-formed ref; not read", ref)
            refused[ref] = NOT_READABLE
        else:
            documented.append(ref)
    return publishers, documented, refused


def never_readable_sources(envelope: Mapping[str, Any]) -> dict[str, str]:
    """`NOT_READABLE` for each named source no read could accept (a missing or
    unknown `kind`, a malformed ref), keyed by ref. It does no I/O, so a caller
    short of time still states these as not readable, not as a temporary failure."""
    return _classify_named_sources(named_scope_sources(envelope))[2]


async def named_source_documents(
    envelope: Mapping[str, Any], *, deadline: CallDeadline | None = None
) -> NamedSourceReads:
    """What this tool reads for each source a catalogue answer's `scope.sources`
    names: `documents`, keyed by ref, holds a short summary of each, under
    `NAMED_SOURCE_CAP` characters, with its full documentation left to a
    `sources` call with its ref. A `dataset`'s or `provenance`'s summary is its
    heading, publisher, first description sentence, coverage and licence
    (`_documentation_summary`); a publisher's (`source`) is its dataset lines
    without descriptions from one catalogue read (`data_mcp.sources.named.publisher_summary`), `""`
    when the catalogue groups none under it. `refused` holds the code of each
    source whose read a retry would not change, such as `node_not_held` or
    `capability_unavailable`, and `NOT_READABLE` for each one never read: a ref
    that is not well-formed, or a source with no source `kind`. A final refusal of
    the one catalogue read puts its code in `refused` for every named publisher:
    the digest states each as unknown, since the refusal says nothing about a
    publisher.

    Only the first `MAX_NAMED_SOURCES` (`data_mcp.sources.render.named_sources`) are
    read. `deadline` bounds every read; one still running when it passes fails.
    A read that fails or raises is left out with a WARNING, and the digest names
    that source as unread. Any other answer reads nothing. The reads run together.
    """
    sources = named_scope_sources(envelope)
    if not sources:
        return NamedSourceReads({}, {})
    as_of = today()
    publishers, documented, refused = _classify_named_sources(sources)
    reads: dict[tuple[str, ...], Awaitable[Read]] = {
        (ref,): guarded(ref, named_documentation(ref, today=as_of, deadline=deadline))
        for ref in documented
    }
    publisher_refs = tuple(publishers)
    if publishers:
        reads[publisher_refs] = guarded(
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


async def _named_publishers(
    publishers: Mapping[str, str], *, deadline: CallDeadline | None
) -> dict[str, str] | ToolResult:
    """Each named publisher's summary from one catalogue read, keyed by its ref
    (`data_mcp.sources.named.publisher_summary`). A publisher the catalogue groups no datasets under
    maps to `""`, which the digest reads as "groups none"; the result is the
    catalogue read's refusal when that read failed."""
    catalogue = await _source_catalogue(deadline=deadline)
    if isinstance(catalogue, ToolResult):
        return catalogue
    return {
        ref: publisher_summary(
            ref, label, [entry for entry in catalogue.sources if entry.source.ref == ref]
        )
        for ref, label in publishers.items()
    }


__all__ = ["named_source_documents", "never_readable_sources", "sources"]
