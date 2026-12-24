"""Why a Search part has no series, by the reason code Search gives.

`GAPS` places every refusal code route 4 (`POST /v2/search/resolve`) lists in one `Gap`.
Only `Gap.NO_DATA` says DFO holds no figures for the ask, and `part_gap` gives a code the
table lacks, or no code, as `Gap.UNKNOWN`, so a reason dfo-apis adds never reads as
"no data".

`services/harness/tests/studio/translate/test_details.py` checks that every refusal code
of the pinned contract has a row.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from enum import StrEnum
from types import MappingProxyType

from common.mcp.warning_audience import WITHHELD_CODES


class Gap(StrEnum):
    """Why a Search part has no series."""

    NO_DATA = "no_data"
    OTHER_MEASURE = "other_measure"
    MISSING_FIGURES = "missing_figures"
    TERM_NOT_APPLIED = "term_not_applied"
    MEASURE_NOT_FOUND = "measure_not_found"
    PLACE_NOT_FOUND = "place_not_found"
    PLACE_AMBIGUOUS = "place_ambiguous"
    SOURCE_NOT_FOUND = "source_not_found"
    SOURCE_AMBIGUOUS = "source_ambiguous"
    UNIT_NOT_AVAILABLE = "unit_not_available"
    TOO_BROAD = "too_broad"
    TIMED_OUT = "timed_out"
    UNREAD = "unread"
    WITHHELD = "withheld"
    NOT_SUPPORTED = "not_supported"
    NEEDS_ANALYSIS = "needs_analysis"
    ABOUT_CATALOGUE = "about_catalogue"
    UNKNOWN = "unknown"


def _rows(gap: Gap, *codes: str) -> dict[str, Gap]:
    return dict.fromkeys(codes, gap)


GAPS: Mapping[str, Gap] = MappingProxyType(
    {
        **_rows(
            Gap.NO_DATA,
            "no_observations",
            "no_member_has_data_at_place",
            "no_matching_slice",
            "population_empty",
        ),
        **_rows(Gap.OTHER_MEASURE, "only_alternate_has_data"),
        # A rate whose denominator has no figures, or too few.
        **_rows(Gap.MISSING_FIGURES, "denominator_not_available", "rate_coverage_gap"),
        **_rows(
            Gap.TERM_NOT_APPLIED,
            "qualifier_not_bound",
            "binding_mismatch",
            "no_member_asserts_bound_properties",
            "entity_role_not_admitted",
            "role_not_resolved",
            "role_incompatible",
            "role_signature_incompatible",
            "open_role_unavailable",
            "facet_not_available",
            "default_facet_undefined",
            "facet_binding_unsupported",
            "requested_option_unavailable",
            "conflicting_requested_options",
        ),
        **_rows(Gap.MEASURE_NOT_FOUND, "variable_not_resolved"),
        **_rows(Gap.PLACE_NOT_FOUND, "entity_not_resolved"),
        **_rows(Gap.PLACE_AMBIGUOUS, "entity_ambiguous"),
        **_rows(Gap.SOURCE_NOT_FOUND, "source_not_resolved", "source_code_not_held"),
        **_rows(
            Gap.SOURCE_AMBIGUOUS,
            "source_ambiguous",
            "source_code_ambiguous",
            "source_code_shares_variable",
        ),
        **_rows(Gap.UNIT_NOT_AVAILABLE, "unit_not_resolved", "unit_request_unsupported"),
        **_rows(Gap.TOO_BROAD, "entity_set_too_large", "scope_too_broad"),
        **_rows(Gap.TIMED_OUT, "timed_out"),
        **_rows(Gap.WITHHELD, "excluded_by_registry", "identity_quarantined"),
        **_rows(
            Gap.NOT_SUPPORTED, "out_of_scope", "recipe_not_declared", "description_unavailable"
        ),
        **_rows(Gap.NEEDS_ANALYSIS, "requires_analysis"),
        **_rows(Gap.ABOUT_CATALOGUE, "catalogue_question"),
    }
)


class Mend(StrEnum):
    """Whether another call can put a `Gap` right."""

    ANOTHER_CALL = "another_call"
    NO_CALL = "no_call"


GAP_MENDS: Mapping[Gap, Mend] = MappingProxyType(
    {
        # Another measure, name, unit or scope may be served, or the reader may say which
        # one they mean.
        **dict.fromkeys(
            (
                Gap.OTHER_MEASURE,
                Gap.TERM_NOT_APPLIED,
                Gap.MEASURE_NOT_FOUND,
                Gap.PLACE_NOT_FOUND,
                Gap.PLACE_AMBIGUOUS,
                Gap.SOURCE_NOT_FOUND,
                Gap.SOURCE_AMBIGUOUS,
                Gap.UNIT_NOT_AVAILABLE,
                Gap.TOO_BROAD,
                Gap.NEEDS_ANALYSIS,
            ),
            Mend.ANOTHER_CALL,
        ),
        # Search read the ask as it was meant, or could not read the data for it. A search
        # that ran out of time has been repeated by then.
        **dict.fromkeys(
            (
                Gap.NO_DATA,
                Gap.MISSING_FIGURES,
                Gap.TIMED_OUT,
                Gap.UNREAD,
                Gap.WITHHELD,
                Gap.NOT_SUPPORTED,
                Gap.ABOUT_CATALOGUE,
                Gap.UNKNOWN,
            ),
            Mend.NO_CALL,
        ),
    }
)
"""Whether another call can put each gap right. A plan being repaired or amended declines
an ask only over a gap that none can."""

# The gaps that rest on what the data holds, so data Search left unread can account for them.
_FROM_DATA = frozenset({Gap.NO_DATA, Gap.OTHER_MEASURE, Gap.MISSING_FIGURES, Gap.UNKNOWN})
_UNREAD_CODES = frozenset({"un_system_unavailable", "availability_probe_failed"})
_WITHHELD_CODES = WITHHELD_CODES | {"withheld_by_registry"}


# What is said of an ask with no series, by why it has none. `{}` is what was asked for.
_CLAUSES: Mapping[Gap, str] = {
    Gap.NO_DATA: "no data for {}",
    Gap.OTHER_MEASURE: "only a different measure has data for {}",
    Gap.MISSING_FIGURES: "figures needed to work out {} are missing",
    Gap.TERM_NOT_APPLIED: "part of the request for {} could not be applied",
    Gap.MEASURE_NOT_FOUND: "no measure matched {}",
    Gap.PLACE_NOT_FOUND: "a place or organisation named for {} was not recognised",
    Gap.PLACE_AMBIGUOUS: "a place or organisation named for {} could be more than one",
    Gap.SOURCE_NOT_FOUND: "the source named for {} was not recognised",
    Gap.SOURCE_AMBIGUOUS: "the source named for {} could be more than one",
    Gap.UNIT_NOT_AVAILABLE: "the unit asked for {} is not available",
    Gap.TOO_BROAD: "the request for {} is too broad for one search",
    Gap.TIMED_OUT: "the search for {} ran out of time",
    Gap.UNREAD: "a source for {} could not be read",
    Gap.WITHHELD: "the figures for {} are withheld",
    Gap.NOT_SUPPORTED: "no supported dataset for {}",
    Gap.NEEDS_ANALYSIS: "{} needs a calculation",
    Gap.ABOUT_CATALOGUE: "{} is a question about the sources",
    Gap.UNKNOWN: "the search could not answer for {}",
}


UNREAD_IN_FULL = frozenset({Gap.TIMED_OUT, Gap.UNREAD, Gap.WITHHELD})
"""The gaps whose part Search answered without reading, or without giving, all the data the
ask needs. Search's own message can still say there is none, so no reader is shown it."""


def gap_clause(gap: Gap, about: str) -> str:
    """Why `about` has no series, as a clause: lower case, with no full stop."""
    return _CLAUSES[gap].format(about)


def part_gap(code: str | None, warnings: Collection[str | None] = ()) -> Gap:
    """Why a part refused with `code` has no series, `warnings` being the codes of its
    warnings. A part that rests on what the data holds is `UNREAD` where a warning says a
    source could not be read, else `WITHHELD` where one says figures were left out."""
    gap = GAPS.get(code, Gap.UNKNOWN) if code else Gap.UNKNOWN
    if gap in _FROM_DATA:
        if not _UNREAD_CODES.isdisjoint(warnings):
            return Gap.UNREAD
        if not _WITHHELD_CODES.isdisjoint(warnings):
            return Gap.WITHHELD
    return gap
