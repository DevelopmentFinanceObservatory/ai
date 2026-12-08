"""Rendering the source catalogue and its documentation lines."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any

from common.reading.sentences import first_sentence

from data_mcp.sources.named import (
    DESCRIPTION_WORDS,
    dataset_line,
    facts,
    release_dates,
    superseded_line,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from data_mcp.sources.named import CatalogueEntry, _Documentation, _Release
# The documentation digest's one cap: a methodology past this is cut with a line
# saying so.
_METHODOLOGY_CAP = 6_000

# The closing line of a catalogue cut to fit one result.
CUT_CATALOGUE_NOTE = (
    "This catalogue is cut: it leaves datasets out, so a dataset or publisher it "
    "does not show may still be held."
)


def entry_lines(entry: CatalogueEntry, *, with_descriptions: bool) -> list[str]:
    """One catalogue entry's datasets, a line each, and a line counting those
    served through DFO's own version."""
    lines = [
        dataset_line(dataset, with_description=with_descriptions) for dataset in entry.datasets
    ]
    if superseded := superseded_line(entry):
        lines.append(superseded)
    return lines


def _releases_line(history: Sequence[_Release]) -> str:
    """The release history, newest first, as its count and its newest release."""
    newest = history[0]
    changes = len(newest.changes)
    said = f"{newest.date}: {newest.title} ({changes:,} change{'' if changes == 1 else 's'})"
    if len(history) == 1:
        return f"One release, {said}."
    return f"{len(history):,} releases; the newest, {said}."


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


def render_documentation(
    ref: str, doc: _Documentation, *, today: date
) -> tuple[str, dict[str, Any]]:
    """One dataset's documentation as a digest, and its small answer; `today`
    decides whether the next release is overdue."""
    details, licence, scope = doc.details, doc.license, doc.scope_and_units
    title = details.name_of_source or ref
    lines = [f"# {title} [{ref}]"]
    who = facts(
        f"Publisher: {details.publisher}" if details.publisher else None,
        f"part of {details.data_commons.label}" if details.data_commons else None,
    )
    if who:
        lines.append(who + ".")
    if details.description:
        lines.append(details.description.strip())
    licence_facts = facts(
        licence.type,
        f"updated {licence.update_cadence.lower()}" if licence.update_cadence else None,
    )
    if licence_facts:
        line = f"Licence: {licence_facts}."
        if licence.url:
            line += f" Terms: {licence.url}"
        lines.append(line)
    dates = release_dates(licence, today=today)
    if dates:
        lines.append(f"{dates}.")
    coverage = facts(scope.years_covered, scope.granularity, scope.currency)
    if scope.countries:
        coverage = facts(coverage, f"{len(scope.countries)} countries")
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
        notes = "\n".join(f"- {note.strip()}" for note in doc.data_notes)
        lines.append(f"Data notes:\n{notes}")
    if doc.transformation_log:
        steps = "\n".join(
            f"- {step.transformation}: {first_sentence(step.description, cap=DESCRIPTION_WORDS)}"
            for step in doc.transformation_log
        )
        lines.append(f"How DFO transforms it:\n{steps}")
    if doc.version_history:
        lines.append(_releases_line(doc.version_history))
    links = facts(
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
