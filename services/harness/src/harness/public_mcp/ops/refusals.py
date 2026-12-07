"""The refusal a public tool answers when a child tool it called refuses.

`chart`, `describe` and the ops of a `run_steps` step reach the children's tools
through an `harness.public_mcp.ops.executor.OpExecutor`. A child writes its refusal for its own
callers, so its message, its `fix` and its `_meta` can name tools `/mcp` does not list.
The executor narrows a child's refusal to a `ChildRefusal` (`narrowed`), which holds a
code, a retry mode, `retry_after_s`, `upstream_code`, the data the code's row names and
the argument the child named, and no field for a message, a problem, a path or a
`_meta` entry a caller is shown. Its `diagnostics`, the pointer and detail the child
states, are logged beside a seam gap and never shown. Nothing a child
wrote as text can reach a caller of `/mcp` past it.

The public refusal is built from that value alone (`public_envelope`):

- the message is `PUBLIC_REFUSALS[(child tool, code)].message`, written in `/mcp`'s
  terms, with the name of the public tool or op in place of `{name}`. One table holds
  every code each child tool behind a public tool can refuse with; a code outside it
  answers `UNMAPPED` and is logged. A macro or `chart` answers with the child's row
  only when it takes every argument that row names (`Row.arguments`), else with its own
  (`OP_ROWS`, `row_of`);
- `fix` holds the child's values under the keys the row's `Row.data` names, each a list
  of ids, labels, numbers, units or columns a caller corrects a call with, and the
  message says "fix lists" exactly when the row names any. `fix.argument` names the
  caller's own argument the refusal concerns: the public tool's, or the child's when the
  child is the verb a `run_steps` step names;
- at the boundary (`stamped`), `fix.tool`, or `fix.op` for a `run_steps` op, names the
  public tool or op and `fix.accepted` lists its arguments; an `argument` outside that
  list is dropped.

A row marked `Row.prevalidated` holds a code the public tool's own validation is meant
to refuse before any child call. When one arrives from a child,
`harness.public_mcp.ops.answers.public_refusal` logs it as a public seam gap. A row whose fault
no corrected call mends states its own retry mode (`Row.retry_mode`) in place of the
child's. A row with a `Row.minted` answers a child pointing at a value of the payload the
caller's arguments set with itself, naming that argument, and a child pointing anywhere
else, at a value DFO derived or into what the platform built, with `Row.minted`.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from common.mcp.refusal import RefusalEnvelope, RetryMode

from harness.cards.charts.revise import pointer_root
from harness.public_mcp.catalogue import (
    DATA_TOOLS,
    MACROS,
    OP_ARGUMENTS,
    PRESENTATION_TOOLS,
    VERBS,
)

logger = logging.getLogger(__name__)

# The message of a child refusal whose code the table does not hold.
UNMAPPED = "{name} could not complete this call. The code names why."


@dataclass(frozen=True, kw_only=True)
class Row:
    """How a public tool answers one code of one child tool.

    Attributes:
        message: The message, with `{name}` for the public tool or op.
        data: The keys of the child's `fix` the public refusal carries, each holding
            ids, labels, numbers, units or column names.
        prevalidated: Whether the public tool's own validation refuses the call this
            code answers before any child call, so its arrival from a child is a gap.
        capped: Pairs of a data key whose list the child does not cap and the most items
            the public refusal carries of it; a count beside it in `data` gives the whole.
        arguments: The child tool's arguments the row tells a caller to set or leave out,
            by a data key or by its message. An op that runs the child answers with this
            row only when it takes every one of them (`row_of`).
        listed: The data keys of a list the child cuts, the count of all its items and
            the flag saying it was cut, when the message must say how much of the list
            fix holds (`_listed_sentence`).
        retry_mode: The retry mode the public refusal states whatever the child's, for a
            code whose fault no corrected call mends; `None` keeps the child's.
        minted: The row answering instead when the child's pointer
            (`ChildRefusal.diagnostics`) is not at a value of the payload the caller's
            arguments set (`public_envelope`'s `sent`): a fault in a value DFO derived or
            in what the platform built, which no corrected call mends.
    """

    message: str
    data: tuple[str, ...] = ()
    prevalidated: bool = False
    capped: tuple[tuple[str, int], ...] = ()
    arguments: tuple[str, ...] = ()
    listed: tuple[str, str, str] | None = None
    retry_mode: RetryMode | None = None
    minted: Row | None = None


# ----------------------------------------------------------------------------
# The messages, by code

_FETCH_AGAIN = (
    "Call get_data again for the same data, repeat the steps that made the frame, and "
    "pass the frame that returns."
)
_DEFINITION = (
    "The data definition behind this call cannot be read as stated. Search again and "
    "pass a spec_id the new search returns."
)
_LOST = f"The data a frame {{name}} reads is no longer held. {_FETCH_AGAIN}"
_BUSY = "The service behind {name} is busy or out of reach. Wait, then repeat the call."
_NO_PAIRS = (
    "No member of one side pairs with a member of the other, so {name} has nothing to "
    "combine. Check that both frames name the same entities."
)

# analysis-mcp's `ToolRefusal.paired_no_key_matched`, which lists at most five members
# of each side.
_UNPAIRED = Row(
    message=(
        f"{_NO_PAIRS.removesuffix('.')}; fix lists some members of each side, and each "
        "side's count of members."
    ),
    data=("left_members", "left_member_count", "right_members", "right_member_count"),
)
# The most example members a `place_levels_mixed` refusal lists; `member_count` gives
# the whole.
_EXAMPLE_MEMBERS = 10

# The codes every child can answer with: the executor's own, and the platform's
# shared ones.
_COMMON: dict[str, str | Row] = {
    "request_invalid": Row(
        message=(
            "{name} was refused: an argument is not valid. Correct the argument fix names, "
            "when it names one, against the arguments fix accepts, and retry."
        ),
        prevalidated=True,
    ),
    "internal_error": (
        "{name} failed on the server with an unexpected error. Repeating the same call "
        "is unlikely to help."
    ),
    "service_unavailable": _BUSY,
    "transient_unavailable": _BUSY,
    "timeout": "{name} did not finish before its deadline. Repeat the call, or narrow it.",
    "upstream_error": (
        "A service {name} reads failed or refused the call. Repeat it only when the "
        "retry mode allows."
    ),
    "upstream_version_changed": (
        "The data {name} reads was refreshed while it read it. Repeat the call unchanged."
    ),
    "frame_ref_incomplete": Row(
        message="{name} needs a frame as the {spec_id, content_version} pair a result returned.",
        prevalidated=True,
    ),
    "frame_integrity_failed": (
        f"A stored frame {{name}} reads failed its integrity check. {_FETCH_AGAIN}"
    ),
    "frame_unavailable": f"A frame {{name}} reads is not held. {_FETCH_AGAIN}",
    "rendering_not_recorded": (
        "A frame {name} reads was fetched with an option it cannot read again. Call "
        "get_data for the same data without that option and pass the frame it returns."
    ),
    "allowance_exhausted": (
        "This caller has spent today's allowance for this kind of call. It resets at midnight UTC."
    ),
    "capability_unavailable": "This deployment does not support what {name} asks for.",
    "over_ceiling": "The data {name} reads is too large. Narrow the frame first.",
    "spec_not_exportable": _DEFINITION,
    "member_not_resolvable": _DEFINITION,
    "facet_not_available": (
        "No observations match the facet values asked for. Search again for another "
        "reading of the data."
    ),
    "default_facet_undefined": _DEFINITION,
}


def _common(*codes: str) -> dict[str, str | Row]:
    return {code: _COMMON[code] for code in codes}


# The codes `harness.public_mcp.ops.executor.ChildExecutor` answers any child tool with.
_EXECUTOR = _common("request_invalid", "internal_error", "capability_unavailable")

_DATA_MESSAGES: dict[str, str | Row] = {
    **_EXECUTOR,
    **_common(
        "service_unavailable",
        "upstream_error",
        "upstream_version_changed",
        "frame_ref_incomplete",
        "frame_integrity_failed",
        "frame_unavailable",
        "rendering_not_recorded",
        "allowance_exhausted",
        "over_ceiling",
        "spec_not_exportable",
        "member_not_resolvable",
        "facet_not_available",
        "default_facet_undefined",
    ),
    "entity_not_found": "A name {name} was given matches no entity DFO holds.",
    "entity_ambiguous": Row(
        message=(
            "A name {name} was given matches several entities. Pass the id of the one "
            "meant; fix lists them."
        ),
        data=("candidates", "candidate_count", "truncated"),
        listed=("candidates", "candidate_count", "truncated"),
    ),
    "definition_not_held": (
        "No data definition is held under this id. Search again for an id that is."
    ),
    "node_not_held": Row(
        message=(
            "DFO holds no node for one or more of these ids; fix lists them. Search for "
            "their names to find ids DFO holds. Call {name} again without them."
        ),
        data=("dcids",),
    ),
    "operation_still_processing": (
        "The work behind {name} is still running. Repeat the call shortly to collect it."
    ),
    "skill_not_found": "No skill is published under this id.",
    "skill_resource_not_found": "The skill publishes no file at this path.",
    "rollup_not_summable": "The data does not add up across the groups asked for.",
    "open_role_unavailable": _DEFINITION,
    "provenance_unavailable": (
        "The origins of this frame and their licences cannot be named, so no file is served."
    ),
    "licence_not_redistributable": (
        "A licence behind this frame forbids redistribution, so no file is served."
    ),
}

_ANALYSIS_MESSAGES: dict[str, str | Row] = {
    **_EXECUTOR,
    **_common(
        "service_unavailable",
        "timeout",
        "upstream_error",
        "upstream_version_changed",
        "frame_ref_incomplete",
        "frame_integrity_failed",
        "over_ceiling",
        "spec_not_exportable",
        "member_not_resolvable",
        "facet_not_available",
        "default_facet_undefined",
    ),
    "rendering_not_recorded": Row(
        message=(
            "A frame {name} reads cannot be read again with the same rows: it was fetched "
            "with options the analysis cannot read, or no record states how it was "
            "fetched. Call get_data for the same data, without those options, and pass the "
            "frame it returns; fix lists the frame's spec_id and content_version, and the "
            "options, none when no record states them."
        ),
        data=("spec_id", "content_version", "options"),
    ),
    "op_spec_invalid": Row(
        message=(
            "The arguments to {name} do not form an operation it runs. Correct the argument "
            "fix names, when it names one, and retry."
        ),
        prevalidated=True,
    ),
    "stat_var_unresolved": Row(
        message=(
            "{name} needs one StatVar, and the frame holds several or none it can use. "
            "Filter the frame to one stat_var first; fix lists the ones it holds."
        ),
        data=("distinct_stat_vars",),
    ),
    "role_ambiguous": Row(
        message=(
            "A column {name} names is not one the frame groups by. Name one of the frame's "
            "columns; fix lists them."
        ),
        data=("columns", "available"),
    ),
    "operation_uncovered": "{name} does not support that aggregation.",
    "frame_too_large": (
        "The result of {name} is too large to store. Filter the frame first, or group by "
        "fewer columns."
    ),
    "unit_heterogeneous": Row(
        message=(
            "The frame {name} reads holds several units. Pin one, or filter the frame to "
            "one unit first; fix lists them."
        ),
        data=("units", "pinned_unit"),
        arguments=("unit",),
    ),
    "facet_heterogeneous": Row(
        message=(
            "The frame {name} reads holds several values of a facet, such as the "
            "measurement method. Filter it to one first; fix lists them."
        ),
        data=("axis", "values"),
    ),
    "coverage_insufficient": Row(
        message=(
            "Too few cells of the grid {name} groups over hold a value. Group by fewer "
            "columns, or narrow the frame; fix lists the coverage and its floor."
        ),
        data=(
            "realised_coverage_fraction",
            "floor",
            "skipped_cell_count",
            "breakdown_columns",
            "allow_sparse_breakdowns",
        ),
        arguments=("allow_sparse_breakdowns",),
    ),
    "non_finite_result": (
        "{name} overflowed to a value that is not finite. The same frame gives the same result."
    ),
    "frame_not_held": f"A frame {{name}} reads is not held. {_FETCH_AGAIN}",
    "frame_expired": f"A frame {{name}} reads has aged out. {_FETCH_AGAIN}",
    "mixed_time_grain": (
        "The frame {name} reads mixes period grains, such as years and months, so no "
        "operation can read its periods."
    ),
    "comparison_periods_disjoint": "The two frames {name} combines share no period.",
    "growth_gap_year": Row(
        message=(
            "No entity has a value at both ends of the window {name} reads. Set "
            "window_start and window_end to years the frame holds; fix lists the entities "
            "missing each end and a window that holds values."
        ),
        data=(
            "window_start",
            "window_end",
            "entity_count",
            "missing_start",
            "missing_end",
            "suggested_window",
            "suggested_window_entities",
        ),
        arguments=("window_start", "window_end"),
    ),
    "cross_frame_unit_mismatch": Row(
        message="The two frames {name} combines are in different units; fix lists them.",
        data=("left", "right"),
    ),
    "cross_frame_unit_unbound": (
        "One frame {name} combines states a unit and the other states none."
    ),
    "cross_frame_facet_mismatch": (
        "The two frames {name} combines read one StatVar under different facet values."
    ),
    "share_of_grain_mismatch": (
        "The part and the whole share no period, so {name} has nothing to divide."
    ),
    "filter_predicate_type_mismatch": (
        "A predicate of {name} does not fit the column it applies to."
    ),
    "filter_unit_conversion_unsupported": (
        "A unit predicate cannot apply to a frame whose units are converted."
    ),
    "share_of_zero_denominator": (
        "The whole sums to zero in a period, so the share {name} computes is undefined."
    ),
    "share_of_key_unknown": (
        "The denominator mapping of {name} covers only some of the part's key columns."
    ),
    "share_of_key_unmatched": "No key of the part has a whole to divide by.",
    "quotient_of_zero_denominator": (
        "The denominator sums to zero in every matched cell, so {name} has no ratio to return."
    ),
    "quotient_of_no_key_matched": _NO_PAIRS,
    "compare_no_key_matched": _UNPAIRED,
    "sum_of_no_key_matched": _UNPAIRED,
    "quotient_of_side_unit_unsupported": (
        "A side of the ratio {name} computes is already a share, a growth rate or a ratio."
    ),
    "composed_unit_sum_unsupported": Row(
        message=(
            "{name} would add values whose unit is a ratio, and ratios do not add; fix "
            "lists the unit."
        ),
        data=("unit",),
    ),
    "join_output_collision": (
        "Both frames {name} joins hold the same StatVar, unit and facets, so the joined "
        "rows cannot be told apart."
    ),
    "join_no_common_key_columns": (
        "The frames {name} joins share no column to join on. Name the key columns."
    ),
    "derived_input_unusable": (
        "{name} reads a result whose rows hold spans of periods, which it cannot read "
        "over a window."
    ),
    "derived_input_unrecoverable": (
        f"A result {{name}} reads cannot be computed again. {_FETCH_AGAIN}"
    ),
    "derived_input_ordinal": (
        "{name} reads rank positions, which have no ratio or growth. Pass the frame the rank read."
    ),
    "place_levels_mixed": Row(
        message=(
            "{name} would pool places or parties that contain one another, such as a region "
            "and its countries, or a group total and its members. Filter the frame to one "
            "place level or one kind of party first, or set place_level where {name} takes "
            "it; fix lists the levels, and the filters, party kinds or place_level that "
            "keep one. Where a whole total sits beside members it may hold, fix lists the "
            "total, its class, the count of members beside it and some of them."
        ),
        data=(
            "column",
            "types",
            "filters",
            "member_kinds",
            "place_level",
            "whole_total",
            "whole_class",
            "member_count",
            "example_members",
        ),
        capped=(("example_members", _EXAMPLE_MEMBERS),),
        arguments=("place_level",),
    ),
    "rolling_anchor_unresolved": (
        "The latest period {name} counts from is not established. Name the window's years."
    ),
    "rolling_grain_unsupported": (
        "{name} counts from the latest period only over yearly data. Name the window's years."
    ),
    "rolling_reanchor_unavailable": (
        "A result {name} reads cannot be computed again under the latest period. Name "
        "the window's years."
    ),
    "rolling_populations_differ": (
        "The steps that count from the latest period read different series. Name the "
        "window's years."
    ),
    "artifact_expired": _LOST,
    "snapshot_not_found": _LOST,
    "snapshot_revoked": _LOST,
    "recipe_not_found": _LOST,
    "spec_not_found": _LOST,
    "recipe_frozen": f"A result {{name}} reads can never be computed again. {_FETCH_AGAIN}",
    "recipe_not_migrated": (
        "A result {name} reads cannot be computed again yet. Repeat the call later."
    ),
    "breakdown_label_ambiguous": Row(
        message="A filter value names several codes of its column. Pass the code; fix lists them.",
        data=("column", "value", "candidates"),
    ),
    "caller_over_share": (
        "Too many of this caller's requests are running. Wait, then repeat the call."
    ),
    "several_members": (
        "A frame {name} reads names a dataset of several readings. Fetch one reading with "
        "get_data and pass that frame."
    ),
    "verify_not_permitted": "{name} cannot run this check for this caller.",
    "collection_probe_ceiling": _DEFINITION,
    "definition_not_reproducible": _DEFINITION,
    "excluded_by_registry": _DEFINITION,
    "facet_binding_unsupported": _DEFINITION,
    "identity_collision": _DEFINITION,
    "identity_quarantined": _DEFINITION,
    "members_not_held": _DEFINITION,
    "rate_coverage_gap": _DEFINITION,
    "recipe_not_declared": _DEFINITION,
    "role_signature_incompatible": _DEFINITION,
}

_PRESENTATION_MESSAGES: dict[str, str | Row] = {
    **_EXECUTOR,
    **_common(
        "service_unavailable",
        "transient_unavailable",
        "timeout",
        "upstream_error",
        "frame_ref_incomplete",
        "frame_unavailable",
        "allowance_exhausted",
    ),
    # presentation-mcp's `spec_` frame no read is known to hold the rows of: its record
    # holds an option no read carries, or the frame is lost and cannot be built again.
    "rendering_not_recorded": (
        "A frame {name} reads cannot be read with the same rows: it was fetched with an "
        "option no read carries, or it is no longer held and no record states how to "
        "build it again, or the rebuild was refused. Call get_data for the same data and "
        "pass the frame it returns."
    ),
    "not_found": "No component or frame is held under this id.",
    "method_not_allowed": Row(
        message="{name} cannot reach the service that answers it.", prevalidated=True
    ),
    "binding_invalid": (
        "The chart names a column the frame does not hold, or a value the frame does not "
        "hold for it. describe the frame for its columns and values."
    ),
    "constraint_violation": (
        "The chart would break a rule of its type, such as mixing units across series. "
        "Narrow what it draws."
    ),
    "edit_conflict": (
        "The chart changed since its revision was read. Read it again with describe, "
        "then revise it."
    ),
    "release_mismatch": (
        "The chart was stored under a release this deployment does not read. Create it again."
    ),
    "resource_exhausted": (
        "The chart would draw more values, series or points than one chart holds. "
        "Narrow show, or filter the frame first."
    ),
    # The platform states `correct_and_retry`. A pointer into the intent `chart` sent
    # names a value the call's arguments set, which the caller corrects. A pointer
    # anywhere else names the payload the platform minted from that intent, such as a
    # card's `/description/gaps`: the fault is DFO's, no corrected call mends it, and the
    # same call meets it again, so `do_not_retry`.
    "schema_invalid": Row(
        message=(
            "The chart service refused a value {name} drew from this call's arguments. "
            "Correct the argument fix names, or change the call, and repeat it."
        ),
        prevalidated=True,
        minted=Row(
            message=(
                "The chart service could not store what {name} drew. The fault is on DFO's "
                "side, not in the call's arguments, so the same call meets it again."
            ),
            prevalidated=True,
            retry_mode=RetryMode.DO_NOT_RETRY,
        ),
    ),
    "unsupported_schema_version": (
        "The chart was stored in a form this deployment does not read. Create it again."
    ),
    "write_refused": (
        "The write_token sent does not grant revising this component: it is not the "
        "token its create returned, or the component predates write tokens. Call chart "
        "without component_id to create a new one; describe on this component_id "
        "returns the chart to start from."
    ),
}


# The verbs that take `place_level`, whose `role_ambiguous` may name it as the argument
# to leave out (analysis-mcp's `ToolRefusal.place_level_side_unnamed`).
_PLACE_LEVEL_VERBS = ("rank", "aggregate", "share_of")

# The rows of a code that differ for some verbs, since analysis-mcp writes keys into
# that verb's refusal alone.
_VERB_ROWS: dict[tuple[str, str], Row] = {
    **{
        (verb, "role_ambiguous"): Row(
            message=(
                "A column {name} names is not one the frame groups by. Name one of the "
                "frame's columns; fix lists them. Where fix names retry_without, leave "
                "that argument out instead."
            ),
            data=("columns", "available", "retry_without"),
            arguments=("place_level",),
        )
        for verb in _PLACE_LEVEL_VERBS
    },
    # `ToolRefusal.share_units_differ`: a share of two units is a quotient.
    ("share_of", "cross_frame_unit_mismatch"): Row(
        message=(
            "The two frames {name} combines are in different units; fix lists them. Where "
            "fix names operation quotient, repeat the call with that operation to divide one "
            "by the other."
        ),
        data=("left", "right", "operation", "numerator", "denominator"),
        arguments=("operation",),
    ),
}


# The row an op of `OP_ARGUMENTS` answers a code with when the child's row names an
# argument the op does not take (`row_of`): the child's data less those arguments, and a
# message naming none of them. A macro's refusal adds `fix.verb`, the verb to call
# directly for what the macro cannot express.
_OP_MESSAGES: dict[str, tuple[str, tuple[str, ...]]] = {
    "unit_heterogeneous": (
        "The frame {name} reads holds several units. Filter it to one unit first{instead}; "
        "fix lists them.",
        ("units", "pinned_unit"),
    ),
    "coverage_insufficient": (
        "Too few cells of the grid {name} groups over hold a value. Narrow the "
        "frame{instead}; fix lists the coverage and its floor.",
        ("realised_coverage_fraction", "floor", "skipped_cell_count", "breakdown_columns"),
    ),
    "place_levels_mixed": (
        "{name} would pool places or parties that contain one another, such as a region "
        "and its countries, or a group total and its members. Filter the frame to one "
        "place level or one kind of party first{instead}; fix lists the levels, and the "
        "filters or party kinds that keep one. Where a whole total sits beside members it "
        "may hold, fix lists the total, its class, the count of members beside it and "
        "some of them.",
        (
            "column",
            "types",
            "filters",
            "member_kinds",
            "whole_total",
            "whole_class",
            "member_count",
            "example_members",
        ),
    ),
    "growth_gap_year": (
        "No entity has a value at both ends of the window {name} reads. Filter the frame "
        "to entities that hold both ends{instead}; fix lists the entities missing each "
        "end and a window that holds values.",
        (
            "entity_count",
            "missing_start",
            "missing_end",
            "suggested_window",
            "suggested_window_entities",
        ),
    ),
    "role_ambiguous": (
        "A column {name} names is not one the frame groups by. Name one of the frame's "
        "columns{instead}; fix lists them.",
        ("columns", "available"),
    ),
    "cross_frame_unit_mismatch": (
        "The two frames {name} combines are in different units. Filter both to one "
        "unit{instead}; fix lists them.",
        ("left", "right", "numerator", "denominator"),
    ),
}


def _instead(op: str) -> str:
    return ", or call the verb fix.verb names directly" if op in MACROS else ""


# The ops whose own row of a code words it in their own arguments.
_OP_OVERRIDES: dict[tuple[str, str], str] = {
    ("chart", "growth_gap_year"): (
        "No entity has a value at both ends of the window {name} reads. Set window to "
        "years the frame holds; fix lists the entities missing each end and a window that "
        "holds values."
    ),
    ("share_of_total", "cross_frame_unit_mismatch"): (
        "The part and the whole {name} divides are in different units, so neither is a "
        "share of the other. Filter the frame to one unit first, or call the verb fix.verb "
        "names directly; fix lists the units."
    ),
}

# The own rows of each op of `OP_ARGUMENTS`, by op and code.
OP_ROWS: Mapping[tuple[str, str], Row] = MappingProxyType(
    {
        (op, code): Row(
            message=_OP_OVERRIDES.get((op, code), message.replace("{instead}", _instead(op))),
            data=data,
        )
        for op in OP_ARGUMENTS
        for code, (message, data) in _OP_MESSAGES.items()
    }
)


def _rows(messages: Mapping[str, str | Row]) -> dict[str, Row]:
    return {
        code: entry if isinstance(entry, Row) else Row(message=entry)
        for code, entry in messages.items()
    }


# The rows of every refusal `harness.cards.rolling.cards.RollingCards.admit` raises, as `chart`
# holds each write to the rules for a card whose period follows the latest data
# (`harness.public_mcp.tools.chart.run._Run.write`), with the retry mode each states there
# (`harness.public_mcp.tools.chart.readers._WITHHELD_RETRY`). The refusals of a window that is not stated
# are in `_CHART_WINDOW_ROWS`.
_CHART_WRITE_ROWS: dict[tuple[str, str], Row] = {
    ("write_component", "rolling_replay_pending"): Row(
        message=(
            "The latest period of the series this chart shows could not be worked out yet, "
            "in time or because the data service is not ready. Repeat the call after "
            "retry_after_s."
        )
    ),
    ("write_component", "rolling_replay_refused"): Row(
        message=(
            "The latest period of the series this chart shows could not be worked out, so "
            "{name} did not draw it."
        )
    ),
    ("write_component", "rolling_replay_not_configured"): Row(
        message=(
            "This deployment cannot work out the latest period of the series a chart shows, "
            "so {name} did not draw it."
        )
    ),
    ("write_component", "title_quotes_rolling_period"): Row(
        message=(
            "The title names a period the chart worked out from the latest data, and the "
            "chart will move past it when newer data arrives. Give {name} a title that "
            "leaves that period out; fix lists the period. When the chart was already stored, "
            "fix also lists its component_id and write_token: call {name} with them and the "
            "new title to patch it."
        ),
        data=("period", "component_id", "write_token"),
    ),
    ("write_component", "rolling_select_needs_new_frame"): Row(
        message=(
            "The series now selected have another latest period than the chart's data was "
            "computed for, so {name} cannot change it in place. Call {name} without "
            "component_id to draw a new chart."
        )
    ),
    ("write_component", "relative_period_on_closed_window"): Row(
        message=(
            "This data is defined to end at a stated year, so a period counted back from "
            "the latest data would never move on it; fix lists that year. Call get_data "
            'again with a scope window {"kind": "range", "start_year": Y} and no end_year '
            "(for a frame an analysis verb made, run the steps again on that new get_data "
            "frame), then pass that frame to {name} without component_id, since a revise "
            "keeps the stored chart's frame."
        ),
        data=("end_year",),
    ),
}

# The pseudo-tool whose refusals say that no stored object states the window a frame was
# fetched with (`harness.public_mcp.tools.chart.run._window_unread`). Its rows are its own, so the
# rows `presentation-mcp`'s `write_component` states for the same codes keep their words.
CHART_WINDOW = "chart_window"

# The codes dfo-apis states for a derived frame it does not serve and that trying again does
# not mend, which `chart_window` answers as they are.
WINDOW_UNREAD_CODES = frozenset(
    {
        "artifact_expired",
        "snapshot_not_found",
        "snapshot_revoked",
        "spec_not_found",
        "recipe_frozen",
    }
)

# The rows of those refusals, each corrected by stating the window's years.
_CHART_WINDOW_ROWS: dict[tuple[str, str], Row] = {
    **{
        (CHART_WINDOW, code): Row(
            message=(
                "The data the result {name} reads is no longer held, so the period it was "
                "fetched for cannot be read. Name the window's years in place of a period "
                "counted back from the latest data. Otherwise run the steps again on a new "
                "get_data frame and pass the frame that returns."
            )
        )
        for code in sorted(WINDOW_UNREAD_CODES)
    },
    (CHART_WINDOW, "frame_unavailable"): Row(
        message=(
            "A frame {name} reads is not held, or nothing stored says what period it was "
            "fetched for. Name the window's years in place of a period counted back from the "
            "latest data. Otherwise call get_data again for the same data, repeat the steps "
            "that made the frame, and pass the frame that returns."
        )
    ),
    (CHART_WINDOW, "frame_integrity_failed"): Row(
        message=(
            "A stored object that states the period the frame was fetched for failed its "
            "integrity check. Name the window's years in place of a period counted back from "
            "the latest data. Otherwise call get_data again for the same data, repeat the "
            "steps that made the frame, and pass the frame that returns."
        )
    ),
    (CHART_WINDOW, "recipe_not_found"): Row(
        message=(
            "dfo-apis holds no recipe of the result {name} reads, so the period its data was "
            "fetched for cannot be read. Name the window's years in place of a period counted "
            "back from the latest data. Otherwise run the steps again on a new get_data frame "
            "and pass the frame that returns."
        )
    ),
}

# The row of each code each child tool behind a public tool answers with.
PUBLIC_REFUSALS: Mapping[tuple[str, str], Row] = MappingProxyType(
    {
        (tool, code): row
        for tools, messages in (
            (DATA_TOOLS, _DATA_MESSAGES),
            (VERBS, _ANALYSIS_MESSAGES),
            (PRESENTATION_TOOLS, _PRESENTATION_MESSAGES),
        )
        for tool in tools
        for code, row in _rows(messages).items()
    }
    | _VERB_ROWS
    | _CHART_WRITE_ROWS
    | _CHART_WINDOW_ROWS
)


def _missing_op_rows() -> list[tuple[str, str]]:
    """Each op and code whose child row names an argument the op does not take, with no
    own row in `OP_ROWS`."""
    return sorted(
        {
            (op, code)
            for (_, code), row in PUBLIC_REFUSALS.items()
            for op, takes in OP_ARGUMENTS.items()
            if not takes.issuperset(row.arguments) and (op, code) not in OP_ROWS
        }
    )


if _missing := _missing_op_rows():
    raise RuntimeError(f"OP_ROWS lacks the own row of {_missing}")


def row_of(child: str, code: str, *, name: str) -> Row | None:
    """The row `name`, a public tool or op, answers the refusal `code` of the child tool
    `child` with: the child's row, unless `name` is an op of `OP_ARGUMENTS` that does not
    take every argument that row names (`Row.arguments`), when it is the op's own
    (`OP_ROWS`), which the module checks exists for every such op and code."""
    row = PUBLIC_REFUSALS.get((child, code))
    takes = OP_ARGUMENTS.get(name)
    if row is None or takes is None or takes.issuperset(row.arguments):
        return row
    return OP_ROWS[(name, code)]


def public_message(child: str, code: str, *, name: str) -> str:
    """The message `name`, a public tool or op, answers the refusal `code` of the
    child tool `child` with: its row (`row_of`), else `UNMAPPED`, logged."""
    row = row_of(child, code, name=name)
    if row is None:
        logger.warning("no public message for %s refusing %s", child, code)
    return (UNMAPPED if row is None else row.message).replace("{name}", name)


# ----------------------------------------------------------------------------
# The narrowed child refusal

# The `fix` keys a public tool writes itself, which no row's data names.
RESERVED = frozenset({"tool", "op", "accepted", "argument", "verb", "cause", "step", "problems"})
_TOKEN = re.compile(r"^[a-z][a-z0-9_]*$")
# A platform limit's name, such as `MAX_TABLE_ROWS`.
_LIMIT = re.compile(r"^[A-Z][A-Z0-9_]*$")


@dataclass(frozen=True, kw_only=True)
class ChildRefusal:
    """A child tool's refusal, as a public tool may read it.

    Attributes:
        tool: The child tool that refused.
        code: Its code, a lower-case token, else `internal_error`.
        retry_mode: Its retry mode, else `do_not_retry`.
        retry_after_s: Its `retry_after_s`, a non-negative number, else `None`.
        upstream_code: The upstream service's own code, a token, else `None`.
        data: The values of the child's `fix` under the keys its row names
            (`Row.data`).
        argument: The argument the child's `fix` names (`argument` or `parameter`),
            `None` when it names none as one string.
        limit_name: The limit a `resource_exhausted` refusal's `_meta` names, a token
            such as `MAX_LINE_CHART_SERIES`, which `chart` reads to cut a chart the
            platform refused; `None` when it names none. It is never shown.
        diagnostics: What the child states to diagnose the refusal, each where it states
            it: `pointer`, its `fix.pointer`; `detail`, its `_meta` `detail`, or else its
            `fix.detail` when that one is empty or absent. It is never shown:
            `harness.public_mcp.ops.answers.public_refusal` logs it beside a seam gap, each value
            quoted and cut to `harness.public_mcp.ops.answers._LOGGED_CHARS` (4,000 characters)
            by `harness.public_mcp.ops.answers._clipped`.
    """

    tool: str
    code: str
    retry_mode: RetryMode
    retry_after_s: float | None
    upstream_code: str | None
    data: Mapping[str, Any]
    argument: str | None
    limit_name: str | None = None
    # Log-only, so two refusals that differ in it alone compare equal.
    diagnostics: Mapping[str, str] = field(default_factory=dict, compare=False)


def narrowed(
    tool: str,
    envelope: Mapping[str, Any],
    *,
    upstream_code: object,
    limit_name: object = None,
    detail: object = None,
) -> ChildRefusal:
    """`envelope`, the refusal envelope of the child tool `tool`, as a `ChildRefusal`.
    `upstream_code`, `limit_name` and `detail` are the ones the refusal's `_meta` states;
    with no `detail` there, the envelope's `fix.detail` is read.

    An envelope `RefusalEnvelope.read` reads, whose code is a token and whose wait is
    absent or finite and not negative, is taken field for field; any other is read by
    `_tolerant_narrowed`."""
    read = RefusalEnvelope.read(envelope)
    if read is None or not _TOKEN.match(read.code) or not _usable_wait(read.retry_after_s):
        return _tolerant_narrowed(
            tool, envelope, upstream_code=upstream_code, limit_name=limit_name, detail=detail
        )
    row = PUBLIC_REFUSALS.get((tool, read.code))
    keys = row.data if row is not None else ()
    fix = read.fix
    argument = next(
        (fix[key] for key in ("argument", "parameter") if isinstance(fix.get(key), str)), None
    )
    return ChildRefusal(
        tool=tool,
        code=read.code,
        retry_mode=read.retry_mode,
        retry_after_s=float(read.retry_after_s) if read.retry_after_s is not None else None,
        upstream_code=upstream_code
        if isinstance(upstream_code, str) and _TOKEN.match(upstream_code)
        else None,
        data=MappingProxyType({key: _capped(row, key, fix[key]) for key in keys if key in fix}),
        argument=argument,
        limit_name=limit_name if isinstance(limit_name, str) and _LIMIT.match(limit_name) else None,
        diagnostics=_diagnostics(fix, detail=detail),
    )


def _usable_wait(wait: float | None) -> bool:
    """Whether `wait`, an envelope's `retry_after_s`, is absent or a finite number of
    seconds that is not negative."""
    return wait is None or (math.isfinite(wait) and wait >= 0)


def _tolerant_narrowed(
    tool: str,
    envelope: Mapping[str, Any],
    *,
    upstream_code: object,
    limit_name: object,
    detail: object,
) -> ChildRefusal:
    """`narrowed` of an envelope of any shape: a code that is not a token is
    `internal_error`, an unknown retry mode `do_not_retry`, an unusable wait none, and a
    fix that is not a mapping empty."""
    code = envelope.get("code")
    code = code if isinstance(code, str) and _TOKEN.match(code) else "internal_error"
    try:
        retry_mode = RetryMode(envelope.get("retry_mode"))
    except ValueError:
        retry_mode = RetryMode.DO_NOT_RETRY
    retry_after_s = envelope.get("retry_after_s")
    if not (
        isinstance(retry_after_s, int | float)
        and not isinstance(retry_after_s, bool)
        and math.isfinite(retry_after_s)
        and retry_after_s >= 0
    ):
        retry_after_s = None
    fix = envelope.get("fix")
    fix = fix if isinstance(fix, Mapping) else {}
    row = PUBLIC_REFUSALS.get((tool, code))
    keys = row.data if row is not None else ()
    argument = next(
        (fix[key] for key in ("argument", "parameter") if isinstance(fix.get(key), str)), None
    )
    return ChildRefusal(
        tool=tool,
        code=code,
        retry_mode=retry_mode,
        retry_after_s=float(retry_after_s) if retry_after_s is not None else None,
        upstream_code=upstream_code
        if isinstance(upstream_code, str) and _TOKEN.match(upstream_code)
        else None,
        data=MappingProxyType({key: _capped(row, key, fix[key]) for key in keys if key in fix}),
        argument=argument,
        limit_name=limit_name if isinstance(limit_name, str) and _LIMIT.match(limit_name) else None,
        diagnostics=_diagnostics(fix, detail=detail),
    )


def _diagnostics(fix: Mapping[str, Any], *, detail: object) -> Mapping[str, str]:
    """The pointer and detail a child's refusal states, each a non-empty string where it
    states one (`ChildRefusal.diagnostics`)."""
    stated = {
        "pointer": fix.get("pointer"),
        "detail": detail if isinstance(detail, str) and detail else fix.get("detail"),
    }
    return MappingProxyType(
        {key: value for key, value in stated.items() if isinstance(value, str) and value}
    )


def _capped(row: Row | None, key: str, value: Any) -> Any:
    """`value`, the child's `fix[key]`, cut to the items `row.capped` allows for it."""
    cap = dict(row.capped).get(key) if row is not None else None
    return value[:cap] if cap is not None and isinstance(value, list) else value


def public_envelope(
    child: ChildRefusal,
    *,
    name: str,
    argument: str | None = None,
    sent: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The refusal envelope `name`, a public tool or op, answers `child` with:
    `{code, retry_mode, retry_after_s?, message, fix}`, `fix` holding the row's data and
    `argument`. A caller-given `argument` wins; the child's is used only when the child
    is the verb `name` names.

    `sent` holds the top-level keys of the payload `name` sent the child whose value the
    caller's arguments set, each with the argument that set it; `None` when no payload is
    known. A row with a `Row.minted` answers with it unless the child's pointer starts at
    a key of `sent`, whose argument then stands for an `argument` not given."""
    if argument is None and child.tool == name and name in VERBS:
        argument = child.argument
    row = row_of(child.tool, child.code, name=name)
    if row is not None and row.minted is not None:
        root = pointer_root(child.diagnostics.get("pointer"))
        set_by = None if sent is None or root is None else sent.get(root)
        if set_by is None:
            row = row.minted
        elif argument is None:
            argument = set_by
    mode = row.retry_mode if row is not None and row.retry_mode is not None else child.retry_mode
    envelope: dict[str, Any] = {"code": child.code, "retry_mode": mode.value}
    # A row that states a mode of its own other than waiting drops the child's wait.
    waits = row is None or row.retry_mode in (None, RetryMode.RETRY_AFTER_DELAY)
    if child.retry_after_s is not None and waits:
        envelope["retry_after_s"] = child.retry_after_s
    envelope["message"] = (
        public_message(child.tool, child.code, name=name)
        if row is None
        else row.message.replace("{name}", name)
    )
    if row is not None and row.listed is not None:
        envelope["message"] += _listed_sentence(row.listed, child.data)
    fix = {key: value for key, value in child.data.items() if row is None or key in row.data}
    if argument is not None:
        fix["argument"] = argument
    envelope["fix"] = fix
    return envelope


def _listed_sentence(listed: tuple[str, str, str], data: Mapping[str, Any]) -> str:
    """How much of a list the child cuts its refusal's fix holds: all of it, some of a
    known count, or the first items of a count the child did not state. A list that may
    leave out the one meant says how to narrow the name."""
    items_key, count_key, cut_key = listed
    items = data.get(items_key)
    if not isinstance(items, list):
        return ""
    shown = len(items)
    count = data.get(count_key)
    narrow = (
        " The one meant may not be listed: narrow the name, for example by adding its "
        "country or type, and retry."
    )
    if isinstance(count, int) and not isinstance(count, bool) and count >= shown:
        if count > shown or data.get(cut_key) is True:
            return f" fix lists {shown} of the {count} that match.{narrow}"
        return f" fix lists all {count}."
    return f" fix lists the first {shown}, and more may match.{narrow}"


def stamped(
    envelope: Mapping[str, Any],
    *,
    kind: Literal["tool", "op"],
    name: str,
    accepted: Sequence[str],
) -> dict[str, Any]:
    """`envelope`, a refusal a public tool or op answers, with `fix[kind]` naming it and
    `fix.accepted` listing its arguments, written first; an `argument` it does not
    accept is dropped."""
    fix = {
        key: value
        for key, value in (envelope.get("fix") or {}).items()
        if key not in ("tool", "op", "accepted")
    }
    if fix.get("argument") not in (None, *accepted):
        del fix["argument"]
    return {**envelope, "fix": {kind: name, "accepted": list(accepted), **fix}}
