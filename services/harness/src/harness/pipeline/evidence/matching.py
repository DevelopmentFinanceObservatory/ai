from __future__ import annotations

import unicodedata

from harness.pipeline.evidence.entities import RetrievalEvidence
from harness.pipeline.evidence.series import evidence_from_source
from harness.pipeline.evidence.source_checks import reads_as_asked
from harness.pipeline.evidence.units import CAMEL_BOUNDARY, COMBINING_CATEGORIES, WORD_CHAR
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.envelope import source_constraint_matches
from harness.plan.terms.records import EvidenceIssue, EvidenceIssueCode, Severity
from harness.plan.terms.workflow import SelectedSource


def _is_latin_base(char: str) -> bool:
    if not char:
        return False
    try:
        return unicodedata.name(char).startswith("LATIN")
    except ValueError:
        return False


def _fold_accents(text: str) -> str:
    """`text` with each Latin accented letter reduced to its base letter, so "Český" matches
    "Cesky".

    A mark on another script's base stays, since it makes another character, as a voiced kana or a
    Devanagari nukta does. NFC puts it back together with its base.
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
    """`text` split into lowercase word tokens, on non-word characters, camelCase and
    acronym-to-word boundaries.

    One source is spelled "World Development Indicators" and "dc/base/WorldDevelopmentIndicators",
    and whole tokens match the two without a short word matching inside a longer one. A digit and
    the capital after it split only where the capital starts a word, so "DAC2A" and "DAC2a", one
    table's name, are one token. Word characters are Unicode's, so a name in another script keeps
    its letters.
    """
    folded = _fold_accents(text)
    tokens = [piece.casefold() for word in _words(folded) for piece in CAMEL_BOUNDARY.split(word)]
    return tuple(token for token in tokens if token)


def _contains_run(haystack: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    if not needle:
        return False
    width = len(needle)
    return any(
        haystack[start : start + width] == needle for start in range(len(haystack) - width + 1)
    )


def _mentions(field: str | None, wanted: str) -> bool:
    """Whether `field` and `wanted` name the same source: one's tokens contain the other's as a run,
    so "OECD DAC CRS table 2a" matches the source alone. Whole tokens keep "IDA" from matching
    inside "Guidance". An empty token run matches nothing, or it would be in every source.
    """
    if not field:
        return False
    left = _tokens(field)
    right = _tokens(wanted)
    if not left or not right:
        return False
    return _contains_run(left, right) or _contains_run(right, left)


def source_requirement_matches(*, requirement: DatasetRequirement, source: SelectedSource) -> bool:
    """Whether this source confirms the requirement's source constraint and series code. A source
    that states no exact codes confirms no `source_code`.
    """
    if requirement.source_code is not None and requirement.source_code not in source.exact_codes:
        return False
    return not source_issues(requirement, evidence_from_source(source))


def names_source(source: SelectedSource, text: str) -> bool:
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
    breakdown: tuple[str, int] | None = None,
) -> list[EvidenceIssue]:
    """A retrieval that read the `approved` source, summed or broken down where the plan asks it, is
    held to the pin by the approved id.
    """
    issues: list[EvidenceIssue] = []
    as_approved = approved is not None and reads_as_asked(evidence, approved, breakdown=breakdown)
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
        # Search resolves aliases and collection names against its catalogue, so only the
        # constraints attached to this answer can confirm the ask.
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
