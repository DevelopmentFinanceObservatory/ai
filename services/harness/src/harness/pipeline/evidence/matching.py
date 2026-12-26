"""Matching of a source requirement against what a source holds."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

from harness.pipeline.evidence.entities import RetrievalEvidence
from harness.pipeline.evidence.series import evidence_from_source
from harness.pipeline.evidence.source_checks import reads_as_asked
from harness.pipeline.evidence.units import CAMEL_BOUNDARY, COMBINING_CATEGORIES, WORD_CHAR
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.envelope import source_constraint_matches
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, LeftOut, Severity
from harness.plan.terms.workflow import SelectedSource


def _is_latin_base(char: str) -> bool:
    """Whether `char` is a Latin letter, by its Unicode name.

    A single character with no name (an unassigned code point, or one that
    slipped in as an empty string when a combining mark opens `text` with no
    base before it) is not Latin.
    """
    if not char:
        return False
    try:
        return unicodedata.name(char).startswith("LATIN")
    except ValueError:
        return False


def _fold_accents(text: str) -> str:
    """`text` with each Latin accented letter reduced to its base letter.

    NFKD decomposes an accented letter into the base letter plus one or more
    combining marks; dropping marks of category Mn ("Cesky" from "Český")
    lets a requirement typed with diacritics match a source spelled without
    them, or the other way round. A mark is only dropped when the base
    character it decomposed from is Latin: the same decomposition also
    separates a Japanese kana from its voiced-sound mark ("か" from "が"), a
    Devanagari consonant from its nukta ("क" from "क़"), and other scripts'
    marks from their base letters, and those pairs name different characters
    once the mark is gone. What survives is renormalised to NFC, so a kept
    mark recomposes with its base into the precomposed form the rest of this
    module tokenizes.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    kept: list[str] = []
    base = ""
    for char in decomposed:
        if unicodedata.combining(char):
            if not _is_latin_base(base):
                kept.append(char)
            continue
        base = char
        kept.append(char)
    return unicodedata.normalize("NFC", "".join(kept))


def _words(text: str) -> list[str]:
    """`text` split into maximal runs of word characters, each carrying whatever
    combining marks (Mn, Mc, Me) are attached to it.

    A composition exclusion keeps some canonically-decomposed letters (a
    Devanagari consonant plus its nukta, among others) from ever recomposing
    under NFC, so `_fold_accents`'s output can still carry a mark as its own
    code point. `[^\\W_]+` alone does not see it: Python's `re` has no
    `\\p{M}` class, and a bare combining mark is not itself a word character,
    so a naive word-character scan would drop it and merge two distinct
    letters into one token, exactly the collision folding a Latin accent is
    supposed to cause and folding anything else is not. A mark can only
    extend a run already open; one with no preceding word character in this
    text is orphaned and dropped.
    """
    words: list[str] = []
    current: list[str] = []
    for char in text:
        if WORD_CHAR.fullmatch(char) is not None or (
            current and unicodedata.category(char) in COMBINING_CATEGORIES
        ):
            current.append(char)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def _tokens(text: str) -> tuple[str, ...]:
    """`text` split into lowercase word tokens, on every run of
    non-word characters, every camelCase boundary, and every
    acronym-to-word boundary.

    A source is spelled differently on the two sides: a requirement names
    "World Development Indicators" while the provenance serving it spells the
    same name "WorldDevelopmentIndicators", and a ref prefixes it further
    ("dc/base/WorldDevelopmentIndicators"). Splitting on word boundaries
    (non-word-character runs, a lower-to-upper transition inside one word,
    and an upper-to-upper-then-lower transition such as "UNICEFData") reads
    "WorldDevelopmentIndicators" as `("world", "development", "indicators")`,
    the same tokens spaces would have given, without
    collapsing the name to one blob a short, unrelated word could contain a
    substring of. A digit and the capital after it split only where the
    capital starts a word ("Covid19Deaths"), so "DAC2A" and "DAC2a", one
    table's name in two cases, are the one token `dac2a`. Matching is
    Unicode-aware in both directions: Latin accents are folded before
    splitting, so "Český" and "Cesky" tokenize the same,
    while a mark on a non-Latin base is left alone (recomposed with it into
    one code point by NFC where composition allows, kept as base-plus-mark by
    `_words` where it does not), so "が" and "か", or "क़" and "क", keep
    tokenizing as the distinct characters they are. The word boundary itself
    is a Unicode word character, not `[a-zA-Z0-9]`, so a name in a non-Latin
    script still splits on punctuation and case rather than vanishing letter
    by letter.
    """
    folded = _fold_accents(text)
    tokens = [piece.casefold() for word in _words(folded) for piece in CAMEL_BOUNDARY.split(word)]
    return tuple(token for token in tokens if token)


def _contains_run(haystack: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    """Whether `needle`'s tokens appear contiguously, in order, inside `haystack`."""
    if not needle:
        return False
    width = len(needle)
    return any(
        haystack[start : start + width] == needle for start in range(len(haystack) - width + 1)
    )


def _mentions(field: str | None, wanted: str) -> bool:
    """Whether `field` and `wanted` name the same source, loosely.

    Either side's token run containing the other's counts, so a label naming
    the source and a table ("OECD DAC CRS table 2a") matches the source
    alone. Comparison works on whole tokens: a short source name like "IDA"
    matches the word "IDA", not the three letters that happen to fall
    consecutively inside "Guidance". An empty token run matches nothing: a
    name made only of punctuation, or an empty one, would otherwise be
    contained in every source.
    """
    if not field:
        return False
    left = _tokens(field)
    right = _tokens(wanted)
    if not left or not right:
        return False
    return _contains_run(left, right) or _contains_run(right, left)


def source_requirement_matches(*, requirement: DatasetRequirement, source: SelectedSource) -> bool:
    """Whether this source already confirms the requirement's source constraint and series code.

    A requirement stating a `source_code` is confirmed only by a source whose
    `exact_codes` hold it. A source that states no exact codes confirms none.
    """
    if requirement.source_code is not None and requirement.source_code not in source.exact_codes:
        return False
    return not source_issues(requirement, evidence_from_source(source))


def names_source(source: SelectedSource, text: str) -> bool:
    """Whether `text` names the source of `source`: Search resolved it to that source, or
    its provenance's ref or label states it."""
    return (
        source_constraint_matches(source.resolved_sources, text=text, ref=None, exclude=False)
        or _mentions(source.provenance_ref, text)
        or _mentions(source.provenance_label, text)
    )


def source_issues(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource | None = None,
    *,
    left_out: Sequence[LeftOut] = (),
) -> list[EvidenceIssue]:
    """`SOURCE_PIN_MISMATCH` when the evidence is not the definition the requirement pins.

    A pin names one exact definition, so a differing `spec_id` is an error. A retrieval that
    read the `approved` source (`reads_as_asked`), summed or broken down where the plan asks it, is held to
    the pin by the approved id.
    """
    issues: list[EvidenceIssue] = []
    as_approved = approved is not None and reads_as_asked(
        requirement, evidence, approved, left_out=left_out
    )
    read = approved.spec_id if approved is not None and as_approved else evidence.spec_id
    if requirement.source_spec_id is not None and read != requirement.source_spec_id:
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.SOURCE_PIN_MISMATCH,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=(
                    f"the requirement pins {requirement.source_spec_id!r}, "
                    f"the source found is {evidence.spec_id!r}"
                ),
                found=evidence.spec_id,
                required=requirement.source_spec_id,
            )
        )
    if requirement.source is not None:
        mentions = evidence.resolved_sources
        if approved is not None and as_approved:
            mentions = approved.resolved_sources
        # Search resolves aliases and collection names against its catalogue.
        # Only the constraints attached to this answer can confirm the ask.
        confirmed = source_constraint_matches(
            mentions,
            text=requirement.source,
            ref=requirement.source_ref,
            exclude=requirement.source_exclude,
        )
        if confirmed:
            return issues
        if requirement.source_exclude or requirement.source_ref is not None:
            return [
                *issues,
                EvidenceIssue(
                    code=EvidenceIssueCode.SOURCE_UNVERIFIED,
                    severity=Severity.ERROR,
                    requirement_id=requirement.id,
                    detail="Search has not confirmed the requirement's source constraint",
                    required=requirement.source,
                ),
            ]
        known = evidence.provenance_ref is not None or evidence.provenance_label is not None
        if not known:
            issues.append(
                EvidenceIssue(
                    code=EvidenceIssueCode.SOURCE_UNVERIFIED,
                    severity=Severity.WARNING,
                    requirement_id=requirement.id,
                    detail="the evidence names no single source, so the requirement's stated source cannot be confirmed",
                    required=requirement.source,
                )
            )
        else:
            named = _mentions(evidence.provenance_ref, requirement.source) or _mentions(
                evidence.provenance_label, requirement.source
            )
            if not named:
                found = " ".join(
                    part for part in (evidence.provenance_ref, evidence.provenance_label) if part
                )
                issues.append(
                    EvidenceIssue(
                        code=EvidenceIssueCode.SOURCE_MISMATCH,
                        severity=Severity.ERROR,
                        requirement_id=requirement.id,
                        detail=(
                            f"the requirement states source {requirement.source!r}, "
                            f"the source found names {found!r}"
                        ),
                        found=found,
                        required=requirement.source,
                    )
                )
    return issues
