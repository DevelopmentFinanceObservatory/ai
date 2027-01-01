"""Which warnings a model reads, by warning code.

Only a text a model reads is filtered. Storage, harness logic, `structuredContent` and `_meta` keep
every warning. A code the table lacks shows to the model and logs once per process, so a caveat
dfo-apis adds is never hidden before it is classified. Codes that dfo-apis has retired stay in the
table, since a stored turn's warnings are filtered again when a model rereads it.

On a refused Search part only the `on_refusal` codes show, since the part's other warnings belong to
steps the refusal never reached.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

logger = logging.getLogger(__name__)

# A change between two years that rests on members with a figure in one of them alone.
ONE_YEAR_MEMBERS = "one_year_members"

# What a reader must know of one sum that leaves members out. An answer has one for each such sum.
LEAVE_OUT_NOTES = "leave_out_notes"


_GRAVITY = ("degraded", "warn", "info")


def gravity(severity: str | None) -> int:
    """The rank of a warning of `severity` where not all fit: the lowest shows first. An unknown
    severity ranks as `warn`."""
    return _GRAVITY.index(severity if severity in _GRAVITY else "warn")


class Audience(StrEnum):
    """Who reads a warning: the model, or only the harness and its logs."""

    MODEL = "model"
    HARNESS = "harness"


@dataclass(frozen=True)
class Rule:
    audience: Audience
    on_refusal: bool = False


_MODEL = Rule(Audience.MODEL)
_REFUSAL = Rule(Audience.MODEL, on_refusal=True)
_HARNESS = Rule(Audience.HARNESS)


def _rows(rule: Rule, *codes: str) -> dict[str, Rule]:
    return dict.fromkeys(codes, rule)


WITHHELD_CODES = frozenset({"observations_withdrawn", "withdrawal_check_failed"})


WARNING_AUDIENCE: Mapping[str, Rule] = MappingProxyType(
    {
        **_rows(
            _MODEL,
            "loose_match",
            "sums_components",
            "splices_components",
            "members_left_out",
            "combinations_missing",
            "measures_mixed",
            "places_or_donors_overlap",
            "amounts_overlap",
            "group_total_differs",
            "unit_per_series",
        ),
        **_rows(
            _MODEL,
            "unit_not_as_stated",
            # A version stored before `unit_not_as_stated` existed says it with this code.
            "unit_conversion_unavailable",
            "currency_not_yet_shared",
            "figures_differ_from_source",
            "years_not_final",
        ),
        # Which currencies the question means, and which way the source publishes the rate.
        **_rows(_MODEL, "exchange_rate_currency_unsettled", "exchange_rate_direction"),
        **_rows(_MODEL, "dataset_moved"),
        **_rows(_MODEL, "not_refreshed", "not_kept"),
        **_rows(
            _MODEL,
            "date_coverage_partial",
            "time_window_defaulted",
            "place_scope_defaulted",
            "role_scope_defaulted",
            "slot_defaulted",
            "slot_default_not_applied",
            "variable_text_entity_like",
            "query_qualifier_dropped",
            "stated_choice_not_applied",
            "bilateral_reading_unavailable",
            "whole_total_available",
            "family_total_absent",
            "members_absent_from_graph",
            "organisation_read_as_source",
            "organisation_read_as_party",
            "direction_discarded",
            "elected_shape_no_data",
            "binding_folded",
            "variables_clamped",
            "denominator_unverified",
            "coverage_below_scope",
            "empty_result",
            "stat_vars_summed",
            "reporters_summed",
            "reporters_combined",
            "official_donors_read",
            "currency_unmapped_omitted",
            "deflator_missing_omitted",
            "deflator_projected",
            "withheld_by_registry",
            "un_system_unavailable",
            ONE_YEAR_MEMBERS,
            LEAVE_OUT_NOTES,
        ),
        # A refused part can offer a dataset without figures as a near match, so these show there
        # too.
        **_rows(_REFUSAL, *WITHHELD_CODES),
        # Caller input the model can fix, and the only statement of why a part refused.
        **_rows(
            _REFUSAL,
            "saved_edit_stale",
            "default_not_declared",
            "role_text_not_recognised",
            "time_text_not_parsed",
            "facet_binding_unsupported",
            # dfo-ai's reasons for a refused Studio search part (`harness.pipeline.contracts`).
            "no_data",
            "unsupported",
        ),
        # Internal state, or a signal that predicts nothing. The answer stands without it.
        **_rows(
            _HARNESS,
            "skills_index_incomplete",
            "retrieval_score_weak",
            "skills_index_unavailable",
            "skills_not_matchable",
            "membership_unverified",
            "role_declaration_unverified",
            "availability_probe_failed",
            "alternates_unevaluated",
            "degenerate_binding_detected",
            "entity_label_unresolved",
            "candidates_collapsed_definite",
            "candidates_collapsed_no_data",
            "observations_omitted",
            "observations_probe_failed",
            "observations_timed_out",
            "observations_bulk_fetch_failed",
            "observations_no_dispatchable_facet",
            "observations_no_matching_source",
            "observations_scope_partial",
            "observations_series_truncated",
            "observations_preview_too_large",
            "observations_windowed_scope_unsupported",
            "observations_converted_scope_unsupported",
            "observations_clients_unavailable",
            "observations_no_points",
            "observations_nothing_to_probe",
            "option_coverage_probe_failed",
            "option_coverage_timed_out",
            "place_constraint_seam_off",
            "entity_role_disabled",
            "artifact_pair_stale",
            "catalogue_index_drift",
            "origin_catalogue_stale",
            "facet_default_selected",
            "enrichment_unavailable",
            "processing_level_undeclared",
            "observation_attributes_in_notes",
            "revision_unavailable",
            "near_neighbor_ambiguous",
            "near_neighbor_pool_widened",
            "redundant_binding_dropped",
            "part_restated",
            "child_places_clamped",
            "conjunction_cross_shape",
            "conjunction_part_ambiguous",
            "conjunction_part_no_data",
            "constraint_filter_fell_back",
            "multi_recipient_truncated",
            "standard_probe_places_clamped",
            "starved_axis_binding_restored",
            "members_deduplicated",
        ),
    }
)

_LOGGED_UNKNOWN: set[str | None] = set()


def shows_to_model(code: str | None, *, refused: bool = False) -> bool:
    rule = WARNING_AUDIENCE.get(code) if code else None
    if rule is None:
        if code not in _LOGGED_UNKNOWN:
            _LOGGED_UNKNOWN.add(code)
            logger.warning(
                "warning code %r has no audience in common.mcp.warning_audience; "
                "shown to the model",
                code,
            )
        return True
    if refused:
        return rule.on_refusal
    return rule.audience is Audience.MODEL


def stated_warnings(value: object) -> list[dict[str, Any]]:
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        return value
    return []


def warning_code(warning: object) -> str | None:
    code = warning.get("code") if isinstance(warning, Mapping) else getattr(warning, "code", None)
    return str(code) if code else None


def for_model[T](warnings: Iterable[T], *, refused: bool = False) -> list[T]:
    return [w for w in warnings if shows_to_model(warning_code(w), refused=refused)]


def split_withheld(
    warnings: Iterable[Mapping[str, Any]], offered: Sequence[Mapping[str, Any]]
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any] | None]]:
    """The warnings of a `/v2` part itself, and for each of `offered` the one about its figures, if
    any.

    An entry's warning is one of its `warnings`, or one of the part's that names its dataset.
    """
    ids = [_dataset_id(entry) for entry in offered]
    withheld = [
        next(
            (
                warning
                for warning in entry.get("warnings") or ()
                if warning_code(warning) in WITHHELD_CODES
                and (not spec_id or _dataset_id(warning) in (None, spec_id))
            ),
            None,
        )
        for entry, spec_id in zip(offered, ids, strict=True)
    ]
    own = []
    for warning in warnings:
        named = _dataset_id(warning)
        if warning_code(warning) in WITHHELD_CODES and named and named in ids:
            withheld = [
                stated or (warning if spec_id == named else None)
                for stated, spec_id in zip(withheld, ids, strict=True)
            ]
        else:
            own.append(warning)
    return own, withheld


def _dataset_id(entry: Mapping[str, Any]) -> str | None:
    return (entry.get("dataset") or {}).get("id")


def withheld_codes(warnings: Iterable[object], *, refused: bool = False) -> list[str]:
    codes: dict[str, None] = {}
    for warning in warnings:
        code = warning_code(warning)
        if code and not shows_to_model(code, refused=refused):
            codes.setdefault(code, None)
    return list(codes)
