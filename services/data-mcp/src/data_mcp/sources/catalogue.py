"""Rendering the source catalogue and its documentation lines."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any

from data_mcp.sources.named import (
    _CATALOGUE_DESCRIPTION_CAP,
    _dataset_line,
    _facts,
    _first_sentence,
    _release_dates,
    _superseded_line,
)

if TYPE_CHECKING:
    from data_mcp.sources.named import _CatalogueEntry, _Documentation
# The documentation digest's own caps: a methodology past this is cut with a
# line saying so; data notes, transformation steps and releases past these
# counts collapse to a count.
_METHODOLOGY_CAP = 6_000
_DATA_NOTE_CAP = 10
_TRANSFORMATION_CAP = 10
_RELEASE_CAP = 3

# The closing line of a catalogue cut to fit one result.
CUT_CATALOGUE_NOTE = (
    "This catalogue is cut: it leaves datasets out, so a dataset or publisher it "
    "does not show may still be held."
)


def _entry_lines(entry: _CatalogueEntry, *, with_descriptions: bool) -> list[str]:
    """One catalogue entry's datasets, a line each, and a line counting those
    served through DFO's own version."""
    lines = [
        _dataset_line(dataset, with_description=with_descriptions) for dataset in entry.datasets
    ]
    if superseded := _superseded_line(entry):
        lines.append(superseded)
    return lines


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
