"""The sentences that name, hold, refuse and list the sources a reply shows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from common.reading.lists import joined

from data_mcp.search.answer import scope_place, scope_sources

# The `kind`s of a scope source whose documentation the `sources` tool reads, and
# the `kind` of a publisher, whose datasets the catalogue lists.
DOCUMENTED_SOURCE_KINDS = frozenset({"dataset", "provenance"})
PUBLISHER_SOURCE_KIND = "source"

# The most sources a catalogue answer reads and renders; the rest are named, unread.
MAX_NAMED_SOURCES = 8

# The marker `refused` holds for a named source that was never read: its `kind`
# is missing or not a source kind, or its ref is not well-formed.
NOT_READABLE = "not_readable"


def named_sources(
    envelope: Mapping[str, Any],
    documents: Mapping[str, str],
    refused: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The first `MAX_NAMED_SOURCES` of a catalogue answer's `scope_sources`, each
    with what `documents` holds for it, and the rest the scope names, unread.

    A `dataset` or `provenance` with an entry carries it as `documentation`, a
    publisher (`source`) as `datasets`, the catalogue's lines for it
    (`data_mcp.sources.tool.named_source_documents`). Any other source carries
    `unread: True`: its read failed or ran out of search's time. One whose ref
    has a code in `refused` carries it as `refused`: a refusal a retry would not
    change, or `NOT_READABLE` for a source never read. A publisher whose document
    is `""` is one the catalogue groups no datasets under, and carries
    `unlisted: True`.
    """
    sources = scope_sources(envelope)
    shown: list[dict[str, Any]] = []
    for source in sources[:MAX_NAMED_SOURCES]:
        text = documents.get(source["ref"])
        kind = source.get("kind")
        if text == "" and kind == PUBLISHER_SOURCE_KIND:
            shown.append({**source, "unlisted": True})
        elif text and kind in DOCUMENTED_SOURCE_KINDS:
            shown.append({**source, "documentation": text})
        elif text and kind == PUBLISHER_SOURCE_KIND:
            shown.append({**source, "datasets": text})
        elif code := (refused or {}).get(source["ref"]):
            shown.append({**source, "refused": code})
        else:
            shown.append({**source, "unread": True})
    return shown, list(sources[MAX_NAMED_SOURCES:])


def holding_sentence(shown: Sequence[Mapping[str, Any]]) -> str:
    """What the reads confirmed DFO holds of the sources a catalogue answer names:
    each dataset whose documentation was read, and data from each publisher the
    catalogue lists datasets under. A source unread, refused or unlisted is left
    out, as are sources past the shown ones, so this is `""` when no read
    confirmed a holding."""
    held = [
        f"data from {source['label']}" if "datasets" in source else source["label"]
        for source in shown
        if "documentation" in source or "datasets" in source
    ]
    return f"DFO holds {', '.join(held)}." if held else ""


def holding_question(
    shown: Sequence[Mapping[str, Any]], rest: Sequence[Mapping[str, Any]], *, subject: str = "it"
) -> str:
    """`what it holds from them`, or `from it` for one named source."""
    pronoun = "it" if len(shown) + len(rest) == 1 else "them"
    return f"what {subject} holds from {pronoun}"


def unread_sentence(shown: Sequence[Mapping[str, Any]]) -> str | None:
    """The named sources whose read failed in a way a retry may change, stated as
    unknown, or `None` when there are none."""
    unread = [_unread_phrase(source) for source in shown if source.get("unread")]
    if not unread:
        return None
    return f"Could not be read just now, {_unknown(len(unread))}: {'; '.join(unread)}."


def _unknown(count: int) -> str:
    return f"so whether DFO holds {'it' if count == 1 else 'them'} is unknown"


def refused_sentence(shown: Sequence[Mapping[str, Any]]) -> str | None:
    """The named sources whose read a retry would not change, or `None` when there
    are none. Each code states what happened to the read and nothing more: no
    refusal says the graph holds no such source, so every source reads as
    unknown."""
    by_code: dict[str, list[Mapping[str, Any]]] = {}
    for source in shown:
        if code := source.get("refused"):
            by_code.setdefault(code, []).append(source)
    sentences = []
    for code, refused in by_code.items():
        named = f"{_unknown(len(refused))}: " + "; ".join(
            _unread_phrase(source) for source in refused
        )
        if code == "request_invalid":
            sentences.append(f"The documentation read refused as an invalid request, {named}.")
        elif code == NOT_READABLE:
            sentences.append(f"Not read, not a source the documentation read accepts, {named}.")
        elif code == "capability_unavailable":
            sentences.append(f"Unavailable on this deployment, {named}.")
        else:
            sentences.append(f"Could not be read ({code}), {named}.")
    return " ".join(sentences) or None


def unlisted_sentence(shown: Sequence[Mapping[str, Any]]) -> str | None:
    """The named publishers the catalogue groups no datasets under, or `None`.
    The catalogue groups datasets by the publisher DFO reads them from, so a
    publisher whose data DFO holds through another one has none of its own. The
    catalogue never proves a publisher's absence, so the sentence says DFO may
    still hold its data."""
    unlisted = [
        f"{source['label']} [{source['ref']}]" for source in shown if source.get("unlisted")
    ]
    if not unlisted:
        return None
    their = "its" if len(unlisted) == 1 else "their"
    return (
        f"The catalogue groups no datasets under {'; '.join(unlisted)}; DFO may hold "
        f"{their} data through another publisher."
    )


def catalogue_tail(
    shown: Sequence[Mapping[str, Any]], rest: Sequence[Mapping[str, Any]], *, pointer: str
) -> str:
    """What follows the sources a catalogue answer names: the ones unread, the
    ones refused, the publishers with no datasets, the rest it named and left
    unread, then `pointer`. The summaries name no tool, so `pointer`, the
    caller's own wording, is where a reader learns to read a full document."""
    sentences = [
        sentence
        for sentence in (
            unread_sentence(shown),
            refused_sentence(shown),
            unlisted_sentence(shown),
            rest_sentence(rest),
        )
        if sentence
    ]
    return " ".join([*sentences, pointer])


def _unread_phrase(source: Mapping[str, Any]) -> str:
    named = f"{source['label']} [{source['ref']}]"
    kind = source.get("kind")
    if kind in DOCUMENTED_SOURCE_KINDS:
        return f"the documentation of {named}"
    if kind == PUBLISHER_SOURCE_KIND:
        return f"the datasets listed under {named}"
    return named


def rest_sentence(rest: Sequence[Mapping[str, Any]]) -> str | None:
    """The named sources past the shown ones, each by label and ref, which went
    unread, or `None`."""
    if not rest:
        return None
    named = joined([f"{source['label']} [{source['ref']}]" for source in rest])
    return f"The question also named {named}, not read here, {_unknown(len(rest))}."


def _named_sentence(envelope: Mapping[str, Any], *, with_sources: bool) -> str:
    """` It named ...`, the confirmed country and, `with_sources`, the labels of the
    sources the scope names; `""` when it names none."""
    names = []
    if (place := scope_place(envelope)) is not None:
        names.append(place["label"])
    if with_sources:
        sources = scope_sources(envelope)
        names.extend(source["label"] for source in sources)
    return f" It named {', '.join(names)}." if names else ""


def render_answer_kind(
    envelope: Mapping[str, Any],
    kind: str,
    *,
    sources_pointer: str,
    documents: Mapping[str, str],
    refused: Mapping[str, str],
) -> str:
    """What a `catalogue` or `declined` answer means, stated as search's own
    reading of the question: it names no part to retrieve, so a model
    chooses what to do with that. A catalogue answer that names sources
    carries each one's documentation from `documents`. An unknown kind names
    itself."""
    if kind == "catalogue":
        return _render_catalogue(
            envelope,
            named=_named_sentence(envelope, with_sources=False),
            sources_pointer=sources_pointer,
            documents=documents,
            refused=refused,
        )
    if kind == "declined":
        named = _named_sentence(envelope, with_sources=True)
        reason = envelope.get("reason")
        if reason == "out_of_scope":
            why = "it is not about data DFO holds"
        elif reason == "requires_analysis":
            why = "it asks for a judgement and names no data to show"
        else:
            why = f"reason {reason!r}"
        return f"Search declined this question: {why}; it resolved no parts.{named}"
    return f"Search answered with kind {kind!r}, which this service does not know; it carries no parts."


def _render_catalogue(
    envelope: Mapping[str, Any],
    *,
    named: str,
    sources_pointer: str,
    documents: Mapping[str, str],
    refused: Mapping[str, str],
) -> str:
    """A catalogue answer: the question asked what DFO holds, from the sources
    it named when it named any, each followed by its documentation or, for a
    publisher, its datasets (`named_sources`), then the ones nothing could be
    read for."""
    shown, rest = named_sources(envelope, documents, refused)
    if not shown:
        return (
            f"Search read this question as asking what data DFO holds, so it resolved no "
            f"parts.{named} {sources_pointer}"
        )
    holding = holding_sentence(shown)
    opening = (
        f"{holding} Search read the question as asking {holding_question(shown, rest)}"
        if holding
        else "Search read the question as asking " + holding_question(shown, rest, subject="DFO")
    )
    blocks = [f"{opening}, so it resolved no parts.{named}"]
    blocks.extend(
        source.get("documentation") or source["datasets"]
        for source in shown
        if "documentation" in source or "datasets" in source
    )
    blocks.append(catalogue_tail(shown, rest, pointer=sources_pointer))
    return "\n\n".join(blocks)
