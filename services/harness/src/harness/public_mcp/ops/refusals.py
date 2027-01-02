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

- the message is `PUBLIC_REFUSALS[(child tool, code)].worded(...)`, written in `/mcp`'s
  terms, with the name of the public tool or op in place of `{name}`. One table holds
  every code each child tool behind a public tool can refuse with; a code outside it
  answers `UNMAPPED` and is logged. A macro or `chart` answers with the child's row
  only when it takes every argument that row names (`Row.arguments`), else with its own
  (`OP_ROWS`, `row_of`). A calculation that forms no operation states why as a token in
  its `fix.reason`, and the row of that reason (`REASON_ROWS`) answers in place of the
  code's;
- `fix` holds the child's values under the keys the row's `Row.data` names, each a list
  of ids, labels, numbers, units or columns a caller corrects a call with. `fix.argument`
  names the caller's own argument the refusal concerns: the public tool's, or the child's
  when the child is the verb a `run_steps` step names. A place type column and its
  Data Commons types cross as the levels the places sit at, in nouns (`_place_levels`);
- `/mcp` shows a model the message alone, so the message states each of those values
  after the row's own words, one sentence per group of keys (`_PHRASES`), and the
  argument where the row's words do not name it. No row's message names `fix`;
- at the boundary (`stamped`), `fix.tool`, or `fix.op` for a `run_steps` op, names the
  public tool or op and `fix.accepted` lists its arguments; an `argument` outside that
  list is dropped.

A row marked `Row.prevalidated` holds a code the public tool's own validation is meant
to refuse before any child call. When one arrives from a child,
`harness.public_mcp.ops.answers.public_refusal` logs it as a public seam gap. A row whose fault
no corrected call mends, or whose message calls for another mode than its child can state,
states its own (`Row.retry_mode`) in place of the child's. A row with a `Row.minted`
answers a child pointing at a value of the payload the caller's arguments set with itself,
naming that argument, and a child pointing anywhere else, at a value DFO derived or into
what the platform built, with `Row.minted`.

A public refusal states only a code the code registry defines for a caller of a tool
(`harness.public_mcp.codes.PublicCode`). A child's code whose definition speaks of
the server's own request, such as `invalid_api_key`, is replaced by its row's
(`Row.sends`), and a code with neither a row nor a definition by `sent_code`'s rule.
`harness.public_mcp.ops.answers.public_refusal` keeps the child's own code as
`upstream_code` in `_meta`.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from common.mcp.refusal import RefusalEnvelope, RetryMode
from common.reading.figures import printed, unit_reading
from common.reading.lists import joined
from common.reading.waits import wait_words
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE, UNTYPED, levels_of, type_column
from dfo_analysis_engine.vocabulary.unit_refs import RELATIVE_CHANGE_UNIT

from harness.cards.charts.revise import pointer_root
from harness.public_mcp.catalogue import (
    DATA_TOOLS,
    MACROS,
    OP_ARGUMENTS,
    PRESENTATION_TOOLS,
    VERBS,
)
from harness.public_mcp.codes import PublicCode, public_code

logger = logging.getLogger(__name__)

# The message of a child refusal whose code the table does not hold. `{retry}` stands
# for what the refusal's retry mode asks of the caller (`retry_sentence`).
UNMAPPED = "{name} could not complete this call. {retry}"


def retry_sentence(mode: RetryMode | None, retry_after_s: float | None = None) -> str:
    """What `mode` asks of a caller, in words, with the wait in seconds where it states
    one: the sentence a message gives in place of the envelope's `retry_mode` and
    `retry_after_s`, which `/mcp` shows no model."""
    match mode:
        case RetryMode.RETRY_AFTER_DELAY if retry_after_s is not None and retry_after_s > 0:
            return f"Wait {wait_words(retry_after_s)}, then repeat the call."
        case RetryMode.RETRY_AFTER_DELAY:
            return "Wait a moment, then repeat the call."
        case RetryMode.CORRECT_AND_RETRY:
            return "Change the call, then repeat it."
        case RetryMode.REFRESH_THEN_RETRY:
            return "Call get_data again for the same data, then repeat the call."
        case RetryMode.DO_NOT_RETRY:
            return "Repeating the call will not help."
    return ""


def _worded(template: str, *, name: str, mode: RetryMode | None, wait: float | None) -> str:
    """`template` with `{name}` and `{retry}` filled in."""
    return template.replace("{name}", name).replace("{retry}", retry_sentence(mode, wait)).rstrip()


@dataclass(frozen=True, kw_only=True)
class Row:
    """How a public tool answers one code of one child tool.

    Attributes:
        template: The message, with `{name}` for the public tool or op and `{retry}` for
            what the refusal's retry mode asks (`retry_sentence`). Read it through
            `worded`, which fills both.
        data: The keys of the child's `fix` the public refusal carries, each holding
            ids, labels, numbers, units or column names.
        prevalidated: Whether the public tool's own validation refuses the call this
            code answers before any child call, so its arrival from a child is a gap.
        arguments: The child tool's arguments the row tells a caller to set or leave out,
            by a data key or by its message. An op that runs the child answers with this
            row only when it takes every one of them (`row_of`).
        sends: The code the public refusal states in place of the child's, for a code
            whose definition does not hold for a caller of a tool; `None` sends the
            child's, which `PublicCode` then lists.
        retry_mode: The retry mode the public refusal states whatever the child's: for a
            fault no corrected call mends, and for a code whose child can state another
            mode than the one the message and the code sent call for; `None` keeps the
            child's.
        minted: The row answering instead when the child's pointer
            (`ChildRefusal.diagnostics`) is not at a value of the payload the caller's
            arguments set (`public_envelope`'s `sent`): a fault in a value DFO derived or
            in what the platform built, which no corrected call mends.
    """

    template: str
    data: tuple[str, ...] = ()
    prevalidated: bool = False
    arguments: tuple[str, ...] = ()
    sends: PublicCode | None = None
    retry_mode: RetryMode | None = None
    minted: Row | None = None

    def worded(self, *, name: str, mode: RetryMode | None = None, wait: float | None = None) -> str:
        """The message `name` answers with, every placeholder filled."""
        return _worded(self.template, name=name, mode=mode, wait=wait)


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
# A definition that reads, over data dfo-apis serves to no caller.
_UNSERVABLE = Row(
    template=(
        "The data behind this call cannot be served. Search again and pass a spec_id the "
        "new search returns."
    ),
    sends="definition_not_servable",
    retry_mode=RetryMode.CORRECT_AND_RETRY,
)
_UNHELD_DEFINITION = Row(
    template=_DEFINITION, sends="definition_not_held", retry_mode=RetryMode.CORRECT_AND_RETRY
)
_LOST = f"The data behind a frame passed to {{name}} is no longer held. {_FETCH_AGAIN}"
_UNHELD_FRAME = Row(template=_LOST, sends="frame_not_held", retry_mode=RetryMode.CORRECT_AND_RETRY)
# dfo-apis no longer serves the dataset version a frame was read from.
_GONE_VERSIONS: dict[str, str | Row] = {
    "version_expired": (
        f"The data behind a frame passed to {{name}} is no longer stored. {_FETCH_AGAIN}"
    ),
    # `version_withdrawn` states the action `stop`, where a corrected version stands.
    "version_replaced": Row(
        template=(
            f"The data behind a frame passed to {{name}} was withdrawn and a corrected version "
            f"stands in its place. {_FETCH_AGAIN}"
        ),
        sends="snapshot_revoked",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
    ),
    "version_withdrawn": (
        "The data behind a frame passed to {name} was withdrawn, so it cannot be used. "
        "Search again for another source of the data."
    ),
}
# Each way past a figure that counts amounts twice answers another question.
_ASK_WHICH = "When the question does not say which it wants, ask the user."


def _wrong_figure(template: str) -> Row:
    """The row of a calculation that is well formed and whose figure would be wrong."""
    return Row(template=template, sends="op_spec_invalid", retry_mode=RetryMode.CORRECT_AND_RETRY)


_BUSY = "The service behind {name} is busy or out of reach. {retry}"
_UNVOUCHED = Row(
    template=(
        "The chart service did not accept this server's credentials for {name}. The fault is "
        "on DFO's side, not in the call's arguments."
    ),
    sends="internal_error",
    retry_mode=RetryMode.DO_NOT_RETRY,
)
# A code that answers an edit, which a public chart never sends, so its arrival is DFO's
# fault.
_EDITED = Row(
    template=(
        "The chart service would not store the chart {name} sent. The fault is on DFO's side, "
        "and repeating the call will not help."
    ),
    sends="internal_error",
    retry_mode=RetryMode.DO_NOT_RETRY,
)
_NO_PAIRS = (
    "No member of one side pairs with a member of the other, so {name} has nothing to "
    "combine. Check that both frames name the same entities."
)

# analysis-mcp's `ToolRefusal.paired_no_key_matched`, which lists at most five members
# of each side.
_UNPAIRED = Row(
    template=_NO_PAIRS,
    data=("left_members", "left_member_count", "right_members", "right_member_count"),
)

# The codes every child can answer with: the executor's own, and the platform's
# shared ones.
_COMMON: dict[str, str | Row] = {
    "request_invalid": Row(
        template=(
            "{name} was refused: an argument is not valid. Correct it against the arguments "
            "{name} takes, and retry."
        ),
        prevalidated=True,
    ),
    "internal_error": "{name} failed on the server with an unexpected error. {retry}",
    "service_unavailable": _BUSY,
    "transient_unavailable": _BUSY,
    "timeout": "{name} did not finish before its deadline. Repeat the call, or narrow it.",
    "upstream_error": ("A service {name} calls failed or refused the call. {retry}"),
    "upstream_version_changed": (
        "The data behind {name} was refreshed while it was read. Repeat the call unchanged."
    ),
    "frame_ref_incomplete": Row(
        template="{name} needs a frame as the {spec_id, content_version} pair a result returned.",
        prevalidated=True,
    ),
    "frame_integrity_failed": (
        f"A stored frame passed to {{name}} failed its integrity check. {_FETCH_AGAIN}"
    ),
    "frame_unavailable": f"A frame passed to {{name}} is not held. {_FETCH_AGAIN}",
    "rendering_not_recorded": (
        "A frame passed to {name} was fetched with an option it cannot read again. Call "
        "get_data for the same data without that option and pass the frame it returns."
    ),
    # dfo-apis waits until the next UTC midnight, hours away, so the row names the reset
    # in place of a wait, as data-mcp pins the code (`data_mcp.refusals.codes`).
    "allowance_exhausted": Row(
        template=(
            "This caller has spent today's allowance for this kind of call. It resets at "
            "midnight UTC."
        ),
        retry_mode=RetryMode.DO_NOT_RETRY,
    ),
    "capability_unavailable": "This deployment does not support what {name} asks for.",
    "over_ceiling": "The data behind {name} is too large. Narrow the frame first.",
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
        "allowance_exhausted",
        "service_unavailable",
        "upstream_error",
        "upstream_version_changed",
        "frame_ref_incomplete",
        "frame_integrity_failed",
        "frame_unavailable",
        "over_ceiling",
        "spec_not_exportable",
        "member_not_resolvable",
        "facet_not_available",
        "default_facet_undefined",
    ),
    "frame_not_held": f"A frame passed to {{name}} is not held. {_FETCH_AGAIN}",
    "snapshot_revoked": (
        "The data behind this call was withdrawn and a corrected version stands in its "
        "place. Search again and pass a spec_id the new search returns."
    ),
    "version_withdrawn": (
        "The data behind this call was withdrawn, so it cannot be used. Search again for "
        "another source of the data."
    ),
    "entity_not_found": "A name {name} was given matches no entity DFO holds.",
    "entity_ambiguous": Row(
        template=(
            "A name {name} was given matches several entities. Pass the id of the one meant."
        ),
        data=("candidates", "candidate_count", "truncated"),
    ),
    "definition_not_held": (
        "No data definition is held under this id. Search again for an id that is."
    ),
    "node_not_held": Row(
        template=(
            "DFO holds nothing under one or more of these ids. Search for their names to "
            "find ids DFO holds. Call {name} again without them."
        ),
        data=("dcids",),
    ),
    "operation_still_processing": ("The work behind {name} is still running. {retry}"),
    "skill_not_found": "No skill is published under this id.",
    "skill_resource_not_found": "The skill publishes no file at this path.",
    "rollup_not_summable": "The data does not add up across the groups asked for.",
    "open_role_unavailable": _DEFINITION,
}

_ANALYSIS_MESSAGES: dict[str, str | Row] = {
    **_EXECUTOR,
    "derived_dataset_unavailable": Row(
        template=(
            "One frame passed to {name} was fetched the earlier way, and no calculation "
            "reads it beside a newer one. Search for its data again, call get_data on what "
            "the search finds, repeat the steps made on it, and pass the new frame."
        ),
        data=("spec_id",),
    ),
    **_GONE_VERSIONS,
    **_common(
        "allowance_exhausted",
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
        template=(
            "A frame passed to {name} cannot be read again with the same rows: it was fetched "
            "with options the analysis cannot read, or no record states how it was "
            "fetched. Call get_data for the same data, without those options, and pass the "
            "frame it returns."
        ),
        data=("spec_id", "content_version", "options"),
    ),
    "op_spec_invalid": Row(
        template=(
            "The arguments to {name} do not form an operation it runs. Correct them and retry."
        ),
        prevalidated=True,
    ),
    "stat_var_unresolved": Row(
        template=(
            "{name} needs one measure, and the frame holds several or none it can use. "
            "Filter the frame to one stat_var first."
        ),
        data=("distinct_stat_vars",),
    ),
    "role_ambiguous": Row(
        template=(
            "A column {name} names is not one the frame groups by. Name one of the frame's columns."
        ),
        data=("columns", "available"),
    ),
    "operation_uncovered": "{name} does not support that aggregation.",
    "frame_too_large": (
        "The result of {name} is too large to store. Filter the frame first, or group by "
        "fewer columns."
    ),
    "calculation_too_long": Row(
        template=(
            "The calculation of {name}, with the steps behind the frames it reads, is longer "
            "than one result can hold. Start from data get_data returns already summed, for "
            "the places and years needed, so that fewer steps stand behind each frame."
        ),
        sends="op_spec_invalid",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
    ),
    "unit_heterogeneous": Row(
        template=(
            "The frame holds several units. Pin one with unit, or filter the "
            "frame to one unit first."
        ),
        data=("units", "pinned_unit"),
        arguments=("unit",),
    ),
    "facet_heterogeneous": Row(
        template=(
            "The frame holds several values of a facet, such as the "
            "measurement method. Filter it to one first."
        ),
        data=("axis", "values"),
    ),
    "coverage_insufficient": Row(
        template=(
            "Too few cells of the grid hold a value. Group by fewer columns, or narrow the frame."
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
    "frame_not_held": f"A frame passed to {{name}} is not held. {_FETCH_AGAIN}",
    "frame_expired": f"A frame passed to {{name}} has aged out. {_FETCH_AGAIN}",
    "mixed_time_grain": (
        "The frame mixes period grains, such as years and months, so no "
        "operation can read its periods."
    ),
    "comparison_periods_disjoint": (
        "The two frames passed to {name} have no matching period. A figure over several years "
        "matches only a figure over the same years."
    ),
    "growth_gap_year": Row(
        template=(
            "No entity has a value at both ends of the window. Set "
            "window_start and window_end to years the frame holds."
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
        template="The two frames passed to {name} are in different units.",
        data=("left", "right"),
    ),
    "cross_frame_unit_unbound": (
        "One frame passed to {name} states a unit and the other states none."
    ),
    "cross_frame_facet_mismatch": (
        "The two frames passed to {name} read one StatVar under different facet values."
    ),
    "share_of_grain_mismatch": (
        "The part and the whole of {name} have no matching period. A figure over several years "
        "matches only a figure over the same years."
    ),
    "filter_predicate_type_mismatch": (
        "A predicate of {name} does not fit the column it applies to."
    ),
    "filter_unit_conversion_unsupported": (
        "A unit predicate cannot apply to a frame whose units are converted."
    ),
    "share_of_zero_denominator": ("The whole sums to zero in a period, so the share is undefined."),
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
        "A side of the ratio is already a share, a growth rate or a ratio."
    ),
    "composed_unit_sum_unsupported": Row(
        template=("{name} would add values whose unit is a ratio, and ratios do not add."),
        data=("unit",),
    ),
    "join_output_collision": (
        "Both frames passed to {name} hold the same StatVar, unit and facets, so the joined "
        "rows cannot be told apart."
    ),
    "join_no_common_key_columns": (
        "The frames passed to {name} share no column to join on. Name the key columns."
    ),
    "derived_input_unusable": (
        "{name} reads a result whose rows hold spans of periods, which it cannot read "
        "over a window."
    ),
    "derived_input_unrecoverable": (
        f"A result passed to {{name}} cannot be computed again. {_FETCH_AGAIN}"
    ),
    "derived_input_ordinal": (
        "{name} reads rank positions, which have no ratio or growth. Pass the frame the rank read."
    ),
    "place_levels_mixed": Row(
        template=(
            "{name} would pool places or parties that contain one another, such as a region "
            "and its countries, or a group total and its members. Filter the frame to one "
            "place level or one kind of party first, or set place_level where {name} takes "
            "it."
        ),
        data=(
            "place_levels",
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
        arguments=("place_level",),
    ),
    "rolling_anchor_unresolved": (
        "The latest period the window counts from is not established. Name the window's years."
    ),
    "period_ends_before_it_starts": Row(
        template=(
            "The window of {name} ends before it starts, counted from the latest year the data "
            "holds. Change its first or last year, then repeat the call."
        ),
        sends="op_spec_invalid",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
    ),
    # The code registry defines none of these three for a caller of a tool.
    "series_counted_twice": _wrong_figure(
        "Some of the series {name} would add cover the same amounts, so the figure would count "
        "them twice. Use the series that includes the others alone, or the ones inside it "
        f"without it. {_ASK_WHICH}"
    ),
    "stock_added_over_years": _wrong_figure(
        "The values are amounts at one date, such as a debt owed at the end of a year, so "
        "adding years counts the same money again. Read one year, or call growth for the "
        f"change between two. {_ASK_WHICH}"
    ),
    "share_of_itself": _wrong_figure(
        "{name} divides each amount by itself, so every share would be the whole. Pass a whole "
        "that adds up the parts, with no column of the parts mapped to it."
    ),
    "share_part_outside": _wrong_figure(
        "The whole {name} divides by does not include the part, so the result would be no "
        "share. Pass a whole that includes the part, or ask share_of for the ratio of the two "
        'with operation "quotient".'
    ),
    "rolling_grain_unsupported": (
        "{name} counts from the latest period only over yearly data. Name the window's years."
    ),
    "rolling_reanchor_unavailable": (
        "A result passed to {name} cannot be computed again under the latest period. Name "
        "the window's years."
    ),
    "rolling_populations_differ": (
        "The steps that count from the latest period read different series. Name the "
        "window's years."
    ),
    "artifact_expired": _LOST,
    "snapshot_not_found": _UNHELD_FRAME,
    "snapshot_revoked": _LOST,
    "recipe_not_found": _LOST,
    "spec_not_found": _UNHELD_FRAME,
    "recipe_frozen": f"A result passed to {{name}} can never be computed again. {_FETCH_AGAIN}",
    "recipe_not_migrated": ("A result passed to {name} cannot be computed again yet. {retry}"),
    "breakdown_label_ambiguous": Row(
        template="A value names several codes of its column. Pass the code of the one meant.",
        data=("column", "value", "candidates"),
    ),
    "left_out_member_absent": Row(
        template=(
            "leave_out names a member with no row of its own in the frame, so a total there may "
            "still include it. Fetch the frame member by member on that column, or drop the name."
        ),
        data=("member", "column"),
        arguments=("leave_out",),
    ),
    "left_out_group_without_members": Row(
        template=(
            "leave_out names a group whose members are not known. Name each member to leave out."
        ),
        data=("member", "column", "group"),
        arguments=("leave_out",),
    ),
    "left_out_member_held": Row(
        template=(
            "leave_out names a member another row of the frame already counts, so its figures "
            "would stay in the sum. Leave out what holds it, or fetch a finer breakdown."
        ),
        data=("member", "column", "held_by", "held_by_count"),
        arguments=("leave_out",),
    ),
    "caller_over_share": ("Too many of this caller's requests are running. {retry}"),
    "several_members": (
        "A frame passed to {name} names a dataset of several readings. Fetch one reading with "
        "get_data and pass that frame."
    ),
    "verify_not_permitted": Row(
        template="{name} cannot run this check for this caller.",
        sends="forbidden",
        retry_mode=RetryMode.DO_NOT_RETRY,
    ),
    "collection_probe_ceiling": _DEFINITION,
    "definition_not_reproducible": _DEFINITION,
    "excluded_by_registry": _UNSERVABLE,
    "facet_binding_unsupported": _DEFINITION,
    "identity_collision": _DEFINITION,
    "identity_quarantined": _DEFINITION,
    "members_not_held": _UNSERVABLE,
    "rate_coverage_gap": _DEFINITION,
    "recipe_not_declared": _DEFINITION,
    "role_signature_incompatible": _DEFINITION,
}

_PRESENTATION_MESSAGES: dict[str, str | Row] = {
    **_EXECUTOR,
    **_common(
        "service_unavailable",
        "transient_unavailable",
        "upstream_error",
        "frame_ref_incomplete",
        "frame_unavailable",
        "allowance_exhausted",
    ),
    # A narrowed call is a changed one, which can store a second chart.
    "timeout": "{name} did not finish before its deadline. Repeat the call unchanged.",
    # presentation-mcp's `spec_` frame no read is known to hold the rows of: its record
    # holds an option no read carries, or the frame is lost and cannot be built again.
    "rendering_not_recorded": (
        "A frame passed to {name} cannot be read with the same rows: it was fetched with an "
        "option no read carries, or it is no longer held and no record states how to "
        "build it again, or the rebuild was refused. Call get_data for the same data and "
        "pass the frame it returns."
    ),
    "not_found": "No component or frame is held under this id.",
    "method_not_allowed": Row(
        template="{name} cannot reach the service that answers it.",
        prevalidated=True,
        sends="internal_error",
        retry_mode=RetryMode.DO_NOT_RETRY,
    ),
    "binding_invalid": (
        "The chart names a column the frame does not hold, or a value the frame does not "
        "hold for it. describe the frame for its columns and values."
    ),
    "constraint_violation": (
        "The chart would break a rule of its type, such as mixing units across series. "
        "Narrow what it draws."
    ),
    # `edit_conflict` and `write_refused` answer a patch, which a public chart never
    # sends; the rows cover every code `write_component` emits.
    "edit_conflict": _EDITED,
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
        template=(
            "The chart service refused a value {name} drew from this call's arguments. "
            "Correct the argument, or change the call, and repeat it."
        ),
        prevalidated=True,
        sends="request_invalid",
        minted=Row(
            template=(
                "The chart service could not store what {name} drew. The fault is on DFO's "
                "side, not in the call's arguments, so the same call meets it again."
            ),
            prevalidated=True,
            sends="internal_error",
            retry_mode=RetryMode.DO_NOT_RETRY,
        ),
    ),
    "unsupported_schema_version": Row(
        template="The chart was stored in a form this deployment does not read. Create it again.",
        sends="release_mismatch",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
    ),
    "write_refused": Row(
        template="The chart service refused to store this chart.",
        sends="forbidden",
        retry_mode=RetryMode.DO_NOT_RETRY,
    ),
    # The `/v2` component and version routes, which `V2_COMPONENTS_ENABLED` sends to: each
    # code their contract lists, and the codes presentation-mcp states for them itself.
    **_GONE_VERSIONS,
    "component_withdrawn": "This chart was withdrawn. Draw another one from the data.",
    "dataset_unknown": _UNHELD_DEFINITION,
    "version_unknown": _UNHELD_DEFINITION,
    "dataset_not_carried_over": _UNHELD_DEFINITION,
    "identity_quarantined": _DEFINITION,
    "select_limit_exceeded": (
        "The chart would draw more values, series or points than one chart holds. "
        "Narrow show, or filter the frame first."
    ),
    "payload_too_large": Row(
        template=(
            "The call to {name} is too large to store. Shorten the title or narrow what it draws."
        ),
        sends="chart_too_large",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
    ),
    # The credential is this server's.
    "unauthenticated": _UNVOUCHED,
    "invalid_api_key": _UNVOUCHED,
    # A visitor's sign-in that moved to another account, which a public chart never sends.
    "subject_inactive": Row(
        template="The sign-in behind this call is no longer in use, so {name} stored nothing.",
        sends="forbidden",
        retry_mode=RetryMode.DO_NOT_RETRY,
    ),
    "forbidden": "This caller may not store or read this chart.",
    "rate_limited": "This caller has sent too many requests. {retry}",
    "capacity_exhausted": _BUSY,
    "upstream_unavailable": _BUSY,
    # `precondition_required` and `authentication_required` answer an edit or a signed-in
    # visitor's create, which a public chart never sends.
    "precondition_required": _EDITED,
    "authentication_required": "Only the chart's owner can change it. Draw another chart.",
    "idempotency_key_reused": Row(
        template=(
            "The chart service holds another chart for this call. Change the title or what the "
            "chart draws, then repeat the call."
        ),
        sends="chart_call_conflict",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
    ),
    # POST /v2/components and the component PATCH answer 415 to a body sent under
    # another Content-Type, which presentation-mcp never sends.
    "unsupported_media_type": Row(
        template=(
            "The chart service refused the form in which {name} sent the chart. The fault is on "
            "DFO's side, and repeating the call is unlikely to help."
        ),
        sends="internal_error",
        retry_mode=RetryMode.DO_NOT_RETRY,
    ),
    # presentation-mcp's `stored_unread`: the write stands, and the caller's own component
    # is named, so the caller reads it.
    "component_stored_unread": Row(
        template=(
            "The chart {name} wrote is stored, but it could not be read back just now. "
            "Pass it to describe as ref to read it. Do not call {name} for it again."
        ),
        data=("stored_component", "url"),
    ),
    "response_invalid": (
        "The chart service answered {name} in a form it could not read. The fault is on "
        "DFO's side, and repeating the call is unlikely to help."
    ),
    "not_configured": (
        "This deployment is not set up to read charts, so {name} drew and stored nothing. "
        "Repeating or changing the call will not help."
    ),
}


# The verbs that take `place_level`, whose `role_ambiguous` may name it as the argument
# to leave out (analysis-mcp's `ToolRefusal.place_level_side_unnamed`).
_PLACE_LEVEL_VERBS = ("rank", "aggregate", "share_of")

# What an op with no `leave_out` of its own answers each refusal of one with. dfo-apis
# computes a derived frame again from its recipe, so a sum with members left out that made
# the frame can refuse under any op that reads it.
_LEFT_OUT_OF_FRAME: dict[str, tuple[str, tuple[str, ...]]] = {
    "left_out_member_absent": (
        "A frame passed to {name} comes from a sum that left a member out, and the data that "
        "sum reads has no row for that member alone, so a total there may still include it. Make "
        "that sum again from a frame with a row for each member, or keep the member in "
        "it.",
        ("member", "column"),
    ),
    "left_out_group_without_members": (
        "A frame passed to {name} comes from a sum that left a group out, and the members of "
        "that group are not known. Make that sum again, naming each member to leave out.",
        ("member", "column", "group"),
    ),
    "left_out_member_held": (
        "A frame passed to {name} comes from a sum that left a member out, and another row "
        "that sum reads may include the member's figures. Make that sum again leaving out what "
        "holds the member too, or from a finer breakdown.",
        ("member", "column", "held_by", "held_by_count"),
    ),
}

# The rows of a code that differ for some verbs, since analysis-mcp writes keys into
# that verb's refusal alone, or the code's own row names an argument the verb does not take.
_VERB_ROWS: dict[tuple[str, str], Row] = {
    **{
        (verb, "role_ambiguous"): Row(
            template=(
                "A column {name} names is not one the frame groups by. Name one of the "
                "frame's columns."
            ),
            data=("columns", "available", "retry_without"),
            arguments=("place_level",),
        )
        for verb in _PLACE_LEVEL_VERBS
    },
    # `ToolRefusal.share_units_differ`: a share of two units is a quotient.
    ("share_of", "cross_frame_unit_mismatch"): Row(
        template=("The two frames passed to {name} are in different units."),
        data=("left", "right", "operation", "numerator", "denominator"),
        arguments=("operation",),
    ),
    **{
        (verb, code): Row(template=said, data=data)
        for verb in VERBS
        if verb != "aggregate"
        for code, (said, data) in _LEFT_OUT_OF_FRAME.items()
    },
}


# The row an op of `OP_ARGUMENTS` answers a code with when the child's row names an
# argument the op does not take (`row_of`): the child's data less those arguments, and a
# message naming none of them. A macro's message names the verb its refusal's `fix.verb`
# holds: the one to call directly for what the macro cannot express (`_instead`), or the
# one that meets the same refusal (`_same`).
_OP_MESSAGES: dict[str, tuple[str, tuple[str, ...]]] = {
    "unit_heterogeneous": (
        "The frame holds several units. Filter it to one unit first{instead}.",
        ("units", "pinned_unit"),
    ),
    "coverage_insufficient": (
        "Too few cells of the grid hold a value. Narrow the frame{instead}.",
        ("realised_coverage_fraction", "floor", "skipped_cell_count", "breakdown_columns"),
    ),
    "place_levels_mixed": (
        "{name} would pool places or parties that contain one another, such as a region "
        "and its countries, or a group total and its members. Filter the frame to one "
        "place level or one kind of party first{instead}.",
        (
            "place_levels",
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
        "No entity has a value at both ends of the window. Filter the frame "
        "to entities that hold both ends{instead}.",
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
        "columns{instead}.",
        ("columns", "available"),
    ),
    "cross_frame_unit_mismatch": (
        "The two frames passed to {name} are in different units. Filter both to one unit{instead}.",
        ("left", "right", "numerator", "denominator"),
    ),
    **{code: (said + "{same}", data) for code, (said, data) in _LEFT_OUT_OF_FRAME.items()},
}


# The row of each reason analysis-mcp states for a calculation that forms no operation
# (`analysis_mcp.derive.compile.Reason`), in place of the row of `op_spec_invalid`, which
# answers a reason with no row here and an op that lacks an argument the row names.
REASON_ROWS: Mapping[str, Row] = MappingProxyType(
    {
        "aggregation_unknown": Row(
            template="{name} knows no such aggregation. Use one that aggregation lists.",
            arguments=("aggregation",),
        ),
        "column_ambiguous": Row(
            template=(
                "Two of the columns {name} names are one column of the data. Name one of them."
            )
        ),
        "column_unknown": Row(
            template=(
                "A column {name} needs is not in the frame it reads. Name columns the frame "
                "has, and for two frames columns that both have."
            ),
            data=("columns", "open_roles", "spec_ids"),
        ),
        "filter_type": Row(
            template=(
                "A condition of {name} does not fit its column. Compare value with a number, "
                "time_period with a year, and any other column with the members to keep."
            )
        ),
        "frame_unknown": Row(
            template=(
                "A frame passed to {name} is neither one get_data returned nor the result of "
                "an earlier step. Pass one of those."
            )
        ),
        "join_with_itself": Row(
            template=(
                "{name} matches two different frames, and this call names one frame twice. "
                "Pass another as right_frame_ref."
            ),
            arguments=("right_frame_ref",),
        ),
        "no_step": Row(
            template="{name} changes nothing in the frame it reads. Use that frame as it is."
        ),
        "pairing_incomplete": Row(
            template=(
                "{name} pairs each column of numerator_by with one of the denominator's, and "
                "denominator_by leaves one out. Name a partner for each there, or leave "
                "denominator_by out to divide every group by one total."
            ),
            arguments=("denominator_by",),
        ),
        "leave_out_attribute": Row(
            template=(
                "leave_out of {name} names parties or places, and not a class or type of them. "
                "Keep the other classes or types with a filter first, a category_match on that "
                "column, and aggregate its result."
            ),
            arguments=("leave_out",),
        ),
        "partition_every_key": Row(
            template=(
                "{name} splits the frame by every column that tells its lines apart, which "
                "leaves nothing to rank. Leave one of them out of partition_by."
            ),
            arguments=("partition_by",),
        ),
        "party_attribute": Row(
            template=(
                "{name} cannot read whether a party is a total or a whole group. Leave that "
                "column out: a sum leaves out each group total that it would count twice."
            )
        ),
        "period_not_year": Row(
            template=(
                "{name} reads calendar years only. Write each period as a year of four digits, "
                "such as 2020."
            )
        ),
        "rank_per_span": Row(
            template=(
                "Each line of the frame is one figure for a span of years, so {name} has no "
                "single years to rank apart. Leave per_period out."
            ),
            arguments=("per_period",),
        ),
        "role_not_open": Row(
            template=(
                "The figures behind the frame are totals over a column {name} names. Search "
                "again for the data broken down by it, and repeat the steps on that frame."
            ),
            data=("columns", "open_roles", "spec_ids"),
        ),
        "several_periods": Row(
            template=(
                "The frame may hold several years for each line, and {name} was given neither "
                "one year nor a way to combine them. Set window_start and window_end to one "
                "year, or set aggregation."
            ),
            arguments=("window_start", "window_end", "aggregation"),
        ),
        "several_series": Row(
            template=(
                "The frame holds several series for each group {name} reads. Filter it to one, "
                "aggregate over them, or add to the group the columns that tell them apart."
            ),
            data=("differing_columns", "several_in"),
        ),
        "several_versions": Row(
            template=(
                "The frames passed to {name} come from two versions of the same data, and one "
                f"calculation reads one. {_FETCH_AGAIN}"
            )
        ),
        "span_periods": Row(
            template=(
                "Each line of the frame is one figure for a span of years, so {name} has no "
                "year to read in it. Pass the frame it was made from, which holds the years."
            )
        ),
        "stat_var": Row(
            template=(
                "{name} cannot read the stat_var column. Name the stat_var_ column of the "
                "breakdown that tells the measures apart, or call get_data for one measure at "
                "a time."
            )
        ),
        "too_many_keys": Row(
            template="{name} pairs its two sides by more columns than it takes. Name fewer."
        ),
        "unit_pin": Row(
            template=(
                "The frame's data is in another unit than the one {name} was given. Search "
                "again for the data in that unit, and name no unit in this call."
            ),
            arguments=("unit",),
        ),
    }
)


# The verb a caller calls directly for the call each macro states, which the macro's
# refusal names in `fix.verb` (`harness.public_mcp.tools.steps.macros`).
DIRECT_VERBS: Mapping[str, str] = MappingProxyType(
    {
        "top_n": "rank",
        "change_over": "growth",
        "total_by": "aggregate",
        "share_of_total": "share_of",
    }
)


def _instead(op: str) -> str:
    return f", or call {DIRECT_VERBS[op]} directly" if op in MACROS else ""


def _same(op: str) -> str:
    """That the macro `op`'s verb refuses the same frame too, for a fault of the frame."""
    return f" Calling {DIRECT_VERBS[op]} on this frame is refused too." if op in MACROS else ""


# The ops whose own row of a code words it in their own arguments.
_OP_OVERRIDES: dict[tuple[str, str], str] = {
    ("chart", "growth_gap_year"): (
        "No entity has a value at both ends of the window. Set window to years the frame holds."
    ),
    ("share_of_total", "cross_frame_unit_mismatch"): (
        "The part and the whole are in different units, so neither is a "
        f"share of the other. Filter the frame to one unit first{_instead('share_of_total')}."
    ),
}

# The own rows of each op of `OP_ARGUMENTS`, by op and code.
OP_ROWS: Mapping[tuple[str, str], Row] = MappingProxyType(
    {
        (op, code): Row(
            template=_OP_OVERRIDES.get(
                (op, code),
                message.replace("{instead}", _instead(op)).replace("{same}", _same(op)),
            ),
            data=data,
        )
        for op in OP_ARGUMENTS
        for code, (message, data) in _OP_MESSAGES.items()
    }
)


def _rows(messages: Mapping[str, str | Row]) -> dict[str, Row]:
    return {
        code: entry if isinstance(entry, Row) else Row(template=entry)
        for code, entry in messages.items()
    }


# The rows of every refusal `harness.cards.rolling.cards.RollingCards.admit` raises for a
# create, as `chart` holds each write to the rules for a card whose period follows the
# latest data (`harness.public_mcp.tools.chart.run._Run.write`), with the retry mode each
# states there (`harness.public_mcp.tools.chart.readers._WITHHELD_RETRY`). The refusals of
# a window that is not stated are in `_CHART_WINDOW_ROWS`.
_CHART_WRITE_ROWS: dict[tuple[str, str], Row] = {
    ("write_component", "rolling_replay_pending"): Row(
        template=(
            "The latest period of the data this chart shows could not be worked out yet. {retry}"
        )
    ),
    ("write_component", "rolling_replay_refused"): Row(
        template=(
            "This data was computed the earlier way, and its latest period does not hold for "
            "the series this chart shows. Search for the data again, call get_data on what the "
            "search finds, run the steps again on it, then pass that frame to {name}."
        )
    ),
    ("write_component", "title_quotes_rolling_period"): Row(
        template=(
            "The title names a period the chart worked out from the latest data, and the "
            "chart will move past it when newer data arrives. Give {name} a title that "
            "leaves that period out."
        ),
        data=("period",),
    ),
    ("write_component", "relative_period_on_closed_window"): Row(
        template=(
            "This data is defined to end at a stated year, so a period counted back from "
            "the latest data would never move on it. Call get_data "
            'again with a scope window {"kind": "range", "start_year": Y} and no end_year '
            "(for a frame an analysis verb made, run the steps again on that new get_data "
            "frame), then pass that frame to {name}."
        ),
        data=("end_year",),
    ),
}

# The pseudo-tool whose refusals say that no stored object states the window a frame was
# fetched with (`harness.public_mcp.tools.chart.run._window_unread`). Its rows are its own, so the
# rows `presentation-mcp`'s `write_component` states for the same codes keep their words.
CHART_WINDOW = "chart_window"

# The codes dfo-apis states for a derived frame it does not serve and that trying again does
# not mend, which `chart_window` words.
WINDOW_UNREAD_CODES = frozenset(
    {
        "artifact_expired",
        "snapshot_not_found",
        "snapshot_revoked",
        "spec_not_found",
        "recipe_frozen",
    }
)

# The codes of those that say the frame is not held, which go out as `frame_not_held`. No
# search returns the id of the derived frame `chart_window` reads, so
# `definition_not_held`, which sends a caller to one, does not hold.
_WINDOW_UNHELD = frozenset({"snapshot_not_found", "spec_not_found"})

# The rows of those refusals, each corrected by stating the window's years.
_CHART_WINDOW_ROWS: dict[tuple[str, str], Row] = {
    **{
        (CHART_WINDOW, code): Row(
            template=(
                "The data behind the result passed to {name} is no longer held, so the period it was "
                "fetched for cannot be read. Name the window's years in place of a period "
                "counted back from the latest data. Otherwise run the steps again on a new "
                "get_data frame and pass the frame that returns."
            ),
            sends="frame_not_held" if code in _WINDOW_UNHELD else None,
            retry_mode=RetryMode.CORRECT_AND_RETRY if code in _WINDOW_UNHELD else None,
        )
        for code in sorted(WINDOW_UNREAD_CODES)
    },
    (CHART_WINDOW, "frame_unavailable"): Row(
        template=(
            "A frame passed to {name} is not held, or nothing stored says what period it was "
            "fetched for. Name the window's years in place of a period counted back from the "
            "latest data. Otherwise call get_data again for the same data, repeat the steps "
            "that made the frame, and pass the frame that returns."
        )
    ),
    (CHART_WINDOW, "frame_integrity_failed"): Row(
        template=(
            "A stored object that states the period the frame was fetched for failed its "
            "integrity check. Name the window's years in place of a period counted back from "
            "the latest data. Otherwise call get_data again for the same data, repeat the "
            "steps that made the frame, and pass the frame that returns."
        )
    ),
    (CHART_WINDOW, "recipe_not_found"): Row(
        template=(
            "Nothing stored says how the result passed to {name} was made, so the period its data "
            "was fetched for cannot be read. Name the window's years in place of a period counted "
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


def reason_row(code: str, reason: str | None) -> Row | None:
    """The row of `reason`, which a child states beside `op_spec_invalid` (`REASON_ROWS`)."""
    return REASON_ROWS.get(reason) if code == "op_spec_invalid" and reason else None


def row_of(child: str, code: str, *, name: str, reason: str | None = None) -> Row | None:
    """The row `name`, a public tool or op, answers the refusal `code` of the child tool
    `child` with: the row of the `reason` the child states, else the child's row. An op of
    `OP_ARGUMENTS` that does not take every argument a row names (`Row.arguments`) passes
    over the reason's row, and answers with its own (`OP_ROWS`) in place of the child's,
    which the module checks exists for every such op and code."""
    row = PUBLIC_REFUSALS.get((child, code))
    takes = OP_ARGUMENTS.get(name)
    told = reason_row(code, reason)
    if told is not None and (takes is None or takes.issuperset(told.arguments)):
        return told
    if row is None or takes is None or takes.issuperset(row.arguments):
        return row
    return OP_ROWS[(name, code)]


def sent_code(
    child: str, code: str, *, row: Row | None, mode: RetryMode
) -> tuple[PublicCode, RetryMode]:
    """The code and retry mode a public refusal states for the refusal `code`, in `mode`,
    of the child tool `child`, which `row` answers: the row's own (`Row.sends`,
    `Row.retry_mode`) where it states them, else the child's.

    A code `PublicCode` does not list, and no row replaces, is logged as an error, so
    that a row gets written. It goes out as `service_unavailable` when the child asks for
    a wait, since `internal_error` is defined as not retryable, else as
    `internal_error`, not to retry."""
    if row is not None and row.retry_mode is not None:
        mode = row.retry_mode
    sends = row.sends if row is not None and row.sends is not None else public_code(code)
    if sends is not None:
        return sends, mode
    logger.error("no public code stands for %s refusing %s", child, code)
    if mode is RetryMode.RETRY_AFTER_DELAY:
        return "service_unavailable", mode
    return "internal_error", RetryMode.DO_NOT_RETRY


def public_message(
    child: str,
    code: str,
    *,
    name: str,
    mode: RetryMode | None = None,
    retry_after_s: float | None = None,
) -> str:
    """The message `name`, a public tool or op, answers the refusal `code` of the
    child tool `child` with: its row (`row_of`), else `UNMAPPED`, logged for a code
    `PublicCode` lists, since `sent_code` logs any other. A row that defers to the retry
    mode states `mode` and `retry_after_s` in words (`retry_sentence`)."""
    row = row_of(child, code, name=name)
    if row is None:
        if public_code(code) is not None:
            logger.warning("no public message for %s refusing %s", child, code)
        return _worded(UNMAPPED, name=name, mode=mode, wait=retry_after_s)
    return row.worded(name=name, mode=mode, wait=retry_after_s)


# ----------------------------------------------------------------------------
# The narrowed child refusal

# The `fix` keys a public tool writes itself, which no row's data names.
RESERVED = frozenset({"tool", "op", "accepted", "argument", "verb", "cause", "step", "problems"})
_FRACTION = unit_reading(RELATIVE_CHANGE_UNIT)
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
        reason: The child's `fix.reason`, a token such as `several_periods` that picks the
            row answering (`REASON_ROWS`), else `None`.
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
    reason: str | None = None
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
    with no `detail` there, the envelope's `fix.detail` is read. The envelope's own
    fields are read by `_child_fields`."""
    code, retry_mode, retry_after_s, fix = _child_fields(envelope)
    reason = fix.get("reason")
    reason = reason if isinstance(reason, str) and _TOKEN.match(reason) else None
    row = reason_row(code, reason) or PUBLIC_REFUSALS.get((tool, code))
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
        data=MappingProxyType({key: fix[key] for key in keys if key in fix}),
        argument=argument,
        reason=reason,
        limit_name=limit_name if isinstance(limit_name, str) and _LIMIT.match(limit_name) else None,
        diagnostics=_diagnostics(fix, detail=detail),
    )


# A child refusal's code, retry mode, wait and fix, as `narrowed` reads them.
type _ChildFields = tuple[str, RetryMode, float | None, Mapping[str, Any]]


def _child_fields(envelope: Mapping[str, Any]) -> _ChildFields:
    """The code, retry mode, wait and fix of `envelope`: field for field for an
    envelope `RefusalEnvelope.read` reads whose code is a token and whose wait is
    absent or finite and not negative, and as `_tolerant_child_fields` reads any
    other."""
    read = RefusalEnvelope.read(envelope)
    if read is None or not _TOKEN.match(read.code) or not _usable_wait(read.retry_after_s):
        return _tolerant_child_fields(envelope)
    return read.code, read.retry_mode, read.retry_after_s, read.fix


def _usable_wait(wait: float | None) -> bool:
    """Whether `wait`, an envelope's `retry_after_s`, is absent or a finite number of
    seconds that is not negative."""
    return wait is None or (math.isfinite(wait) and wait >= 0)


def _tolerant_child_fields(envelope: Mapping[str, Any]) -> _ChildFields:
    """`_child_fields` of an envelope of any shape: a code that is not a token is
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
    return code, retry_mode, retry_after_s, fix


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


def public_envelope(
    child: ChildRefusal,
    *,
    name: str,
    argument: str | None = None,
    sent: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The refusal envelope `name`, a public tool or op, answers `child` with:
    `{code, retry_mode, retry_after_s?, message, fix}`, its code and mode `sent_code`'s,
    `fix` holding the row's data and `argument`. A caller-given `argument` wins; the
    child's is used only when the child is the verb `name` names.

    `sent` holds the top-level keys of the payload `name` sent the child whose value the
    caller's arguments set, each with the argument that set it; `None` when no payload is
    known. A row with a `Row.minted` answers with it unless the child's pointer starts at
    a key of `sent`, whose argument then stands for an `argument` not given."""
    if argument is None and child.tool == name and name in VERBS:
        argument = child.argument
    row = row_of(child.tool, child.code, name=name, reason=child.reason)
    if row is not None and row.minted is not None:
        root = pointer_root(child.diagnostics.get("pointer"))
        set_by = None if sent is None or root is None else sent.get(root)
        if set_by is None:
            row = row.minted
        elif argument is None:
            argument = set_by
    code, mode = sent_code(child.tool, child.code, row=row, mode=child.retry_mode)
    envelope: dict[str, Any] = {"code": code, "retry_mode": mode.value}
    # A wait means something only to a caller told to wait and repeat: under any other
    # mode, the row's or the child's, the envelope drops it, as the message never states it.
    if child.retry_after_s is not None and mode is RetryMode.RETRY_AFTER_DELAY:
        envelope["retry_after_s"] = child.retry_after_s
    wait = envelope.get("retry_after_s")
    message = (
        public_message(child.tool, child.code, name=name, mode=mode, retry_after_s=wait)
        if row is None
        else row.worded(name=name, mode=mode, wait=wait)
    )
    carried = {key: value for key, value in child.data.items() if row is None or key in row.data}
    fix = _whole_lists(row, dict(carried))
    # A list `_whole_lists` cut is stated by its count. The types `_place_levels`
    # replaces are stated by their nouns, so they are not counted as dropped.
    dropped = frozenset(carried) - frozenset(fix)
    fix = _place_levels(row, fix)
    if argument is not None:
        fix["argument"] = argument
        message += _argument_sentence(argument, message)
    message += _data_sentences(row, fix, dropped=dropped, name=name)
    # A wait the envelope keeps is stated even where the row's text does not ask for it
    # (`{retry}`): `/mcp` shows a model the message alone. The row's own words say what
    # to repeat, so the sentence adds the wait alone. A zero wait states nothing.
    if wait is not None and wait > 0 and row is not None and "{retry}" not in row.template:
        message += f" Wait {wait_words(wait)} first."
    envelope["message"] = message
    envelope["fix"] = fix
    return envelope


# ----------------------------------------------------------------------------
# The values a public refusal states
#
# `/mcp` shows a model a refusal's message alone, so the message states every value its
# `fix` holds: `public_envelope` writes each one after the row's message, through the
# phrases below, and no row's message names `fix`.


_ARGUMENT_SENTENCE = " The argument concerned is {argument}."


def _argument_sentence(argument: str, message: str) -> str:
    """The sentence naming `argument`, the caller's argument a refusal concerns; empty
    when `message` already names it."""
    if re.search(rf"(?<![\w.]){re.escape(argument)}(?!\w)", message):
        return ""
    return _ARGUMENT_SENTENCE.format(argument=argument)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _plural(count: int, noun: str) -> str:
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def _literal(value: Any) -> str:
    """`value` as a caller types it: a string as it is, a whole number as a word, and
    anything else as compact JSON."""
    if isinstance(value, str):
        return value
    if _count(value) is not None:
        return str(value)
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _unit(value: Any) -> str:
    """A unit as it reads, followed by the form a unit argument takes when that differs:
    "current prices, US dollars ({"currency":"USD","prices":"current"})"."""
    literal = _literal(value)
    try:
        label = unit_reading(value).label
    except (TypeError, ValueError):
        return literal
    return literal if not label or label == literal else f"{label} ({literal})"


def _candidate(value: Any) -> str:
    """A candidate a name or a label matches: its label, then its type and its id, the
    `entity` a call takes where the child states one, else its `dcid`."""
    if not isinstance(value, Mapping):
        return _literal(value)
    ref = value.get("entity") or value.get("dcid")
    named = [_literal(value[key]) for key in ("type",) if value.get(key)]
    named += [_literal(ref)] if ref else []
    shown = [_literal(v) for k, v in value.items() if k not in ("label", "type", "entity", "dcid")]
    label = _literal(value["label"]) if value.get("label") else None
    inner = ", ".join([*named, *shown])
    if label is None:
        return inner
    return f"{label} ({inner})" if inner else label


def _listing(items: Sequence[str], *, conjunction: Literal["and", "or"] = "and") -> str:
    """`items` as an English list, split by semicolons when an item holds a comma."""
    if any("," in item for item in items):
        return "; ".join(items)
    return joined(items, conjunction=conjunction)


def _values(value: Any, *, each: Any = _literal) -> str:
    items = value if isinstance(value, list | tuple) else [value]
    return _listing([each(item) for item in items])


# The lists a child cuts to a few items, or may pass on long, each as its items' key, the
# key of the count of them all, and the key of the flag saying the child cut it. A
# public refusal names no part of a list: it keeps a list the count shows whole, of at
# most `LISTED_MOST` items, and drops any other (`_whole_lists`), and its message
# states the count.
_CUT_LISTS: tuple[tuple[str, str, str | None], ...] = (
    ("left_members", "left_member_count", None),
    ("right_members", "right_member_count", None),
    ("example_members", "member_count", None),
    ("candidates", "candidate_count", "truncated"),
)


LISTED_MOST = 8


def _whole_lists(row: Row | None, fix: dict[str, Any]) -> dict[str, Any]:
    """`fix` without each list of `_CUT_LISTS` the row counts that is not whole: its
    count is not stated, it holds fewer items than its count, it is marked cut, or it
    holds more than `LISTED_MOST`."""
    if row is None:
        return fix
    for items_key, count_key, cut_key in _CUT_LISTS:
        if items_key not in fix or count_key not in row.data:
            continue
        items, count = fix[items_key], _count(fix.get(count_key))
        whole = (
            isinstance(items, list | tuple)
            and count == len(items) <= LISTED_MOST
            and (cut_key is None or fix.get(cut_key) is not True)
        )
        if not whole:
            del fix[items_key]
    return fix


# The noun each place level reads as, in the order a refusal lists them, then the noun of
# each place type that names no level, which a place at no level reads as. Every noun is
# distinct, so places of distinct types never read as one noun.
_LEVEL_NOUNS: Mapping[str, str] = MappingProxyType(
    {
        "Country": "countries",
        "Continent": "continents",
        "AdministrativeArea1": "states or provinces",
        "AdministrativeArea2": "districts or counties",
        "City": "cities",
        "EurostatNUTS1": "NUTS 1 regions",
        "EurostatNUTS2": "NUTS 2 regions",
        "EurostatNUTS3": "NUTS 3 regions",
    }
)
_UNLEVELLED_NOUNS: Mapping[str, str] = MappingProxyType(
    {
        "UNGeoRegion": "UN regions",
        "ProvisionalNode": "World Bank groups",
        "Place": "the world",
        UNTYPED: "places with no type",
    }
)
_TABLE_NOUNS = frozenset(
    noun.casefold() for noun in (*_LEVEL_NOUNS.values(), *_UNLEVELLED_NOUNS.values())
)
# The words of a type name: a run of capitals before a capitalised word or the end (an
# acronym), a capitalised or lower-case word, or a number.
_TYPE_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def _plural_word(word: str) -> str:
    if word.isupper():
        return word + "s"
    if re.search(r"[^aeiou]y$", word):
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"


def _type_noun(place_type: str) -> str:
    """The plain noun of a place type no table names: its words lower-cased, acronyms
    and numbers kept, the last word made plural ("AdministrativeArea" reads
    "administrative areas", "AdministrativeArea3" "administrative areas 3"). A noun
    that reads as a table's noun is "other" ones, so it stays distinct."""
    words = [
        w if w.isupper() or w.isdigit() else w.lower() for w in _TYPE_WORDS.findall(place_type)
    ]
    last = next((i for i in reversed(range(len(words))) if not words[i].isdigit()), None)
    if last is None:
        return place_type
    words[last] = _plural_word(words[last])
    noun = " ".join(words)
    return f"other {noun}" if noun.casefold() in _TABLE_NOUNS else noun


def _level_nouns(types: Sequence[str]) -> list[str]:
    """The nouns of the levels the places of `types`, the distinct cells of a place type
    column, sit at (`levels_of`): a place at no level reads as the noun of each of its
    types, a table's (`_UNLEVELLED_NOUNS`) or its own (`_type_noun`). Distinct types read
    as distinct nouns, so places sharing no level read as two nouns or more."""
    nouns: set[str] = set()
    for cell in types:
        levels = levels_of(cell) & _LEVEL_NOUNS.keys()
        if levels:
            nouns.update(_LEVEL_NOUNS[level] for level in levels)
            continue
        nouns.update(_UNLEVELLED_NOUNS.get(t) or _type_noun(t) for t in cell.split(",") if t)
    tabled = [
        noun for noun in (*_LEVEL_NOUNS.values(), *_UNLEVELLED_NOUNS.values()) if noun in nouns
    ]
    return [*tabled, *sorted(nouns - set(tabled))]


def _place_levels(row: Row | None, fix: dict[str, Any]) -> dict[str, Any]:
    """`fix` with the place type column and its Data Commons types replaced by the
    levels the places sit at, in nouns (`place_levels`), where the row names them: a
    model reads the levels and the `place_level` to keep, and filters on no type."""
    if row is None or "place_levels" not in row.data:
        return fix
    types = fix.get("types")
    if fix.get("column") != type_column(PLACE_ROLE) or not isinstance(types, list | tuple):
        return fix
    if not types:
        return fix
    del fix["column"], fix["types"]
    fix["place_levels"] = _level_nouns([str(cell) for cell in types])
    return fix


def _place_level_words(d: Mapping[str, Any], _: str) -> str:
    """The levels the places sit at; places of one type that names no level, such as
    World Bank groups, which may contain one another, share none."""
    nouns = d["place_levels"]
    if len(nouns) == 1:
        return f" The places are all {nouns[0]}, which share no level."
    return f" The places sit at several levels: {_listing(nouns)}."


def _counted(subject: str, items: Any, count: Any, noun: str) -> str:
    """`subject` with its `count` of `noun`, and the items when the list is whole."""
    total = _count(count)
    if isinstance(items, list | tuple) and items:
        return f" {subject} holds {_plural(len(items), noun)}: {_values(items)}."
    return f" {subject} holds {_plural(total, noun)}." if total is not None else ""


type _Writer = Callable[[Mapping[str, Any], str], str]


def _members(side: str) -> _Writer:
    return lambda d, _: _counted(
        f"The {side} frame", d.get(f"{side}_members"), d.get(f"{side}_member_count"), "member"
    )


def _columns(d: Mapping[str, Any], _: str) -> str:
    said = ""
    if "columns" in d:
        said += f" The call reads {_values(d['columns'])}."
    if "available" in d:
        available = d["available"]
        said += (
            f" The frame's columns are {_values(available)}."
            if available
            else " The frame holds none it can read."
        )
    if "retry_without" in d:
        said += f" Or leave {_literal(d['retry_without'])} out."
    return said


def _units(d: Mapping[str, Any], _: str) -> str:
    said = f" The frame's units are {_values(d['units'], each=_unit)}." if "units" in d else ""
    if "pinned_unit" in d:
        pinned = _unit(d["pinned_unit"])
        said += (
            f" The unit pinned, {pinned}, is not among them."
            if "units" in d
            else f" The unit pinned is {pinned}."
        )
    return said


def _facet(d: Mapping[str, Any], _: str) -> str:
    axis = _literal(d["axis"]) if "axis" in d else "facet"
    if "values" not in d:
        return f" The values differ in {axis}."
    return f" The frame holds these {axis} values: {_values(d['values'])}."


def _share(value: Any) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return printed(value, unit=_FRACTION).text
    return _literal(value)


def _coverage(d: Mapping[str, Any], _: str) -> str:
    held, floor = d.get("realised_coverage_fraction"), d.get("floor")
    if held is not None and floor is not None:
        said = f" Only {_share(held)} of the cells hold a value, and {_share(floor)} must."
    elif held is not None:
        said = f" Only {_share(held)} of the cells hold a value."
    elif floor is not None:
        said = f" At least {_share(floor)} of the cells must hold a value."
    else:
        said = ""
    if (skipped := _count(d.get("skipped_cell_count"))) is not None:
        said += f" {_plural(skipped, 'cell')} {'is' if skipped == 1 else 'are'} empty."
    return said


def _breakdowns(d: Mapping[str, Any], _: str) -> str:
    said = ""
    if "breakdown_columns" in d:
        said += (
            f" The grid counts the breakdown columns {_values(d['breakdown_columns'])}, where an "
            "empty cell can be expected: not every code has a value in every year."
        )
    if d.get("allow_sparse_breakdowns") is True:
        said += " Set allow_sparse_breakdowns to true to count coverage without them."
    return said


def _entities(count: int) -> str:
    return f"{count:,} {'entity' if count == 1 else 'entities'}"


def _has(count: int) -> str:
    return "has" if count == 1 else "have"


def _window(d: Mapping[str, Any], _: str) -> str:
    """The ends of a growth window no entity holds both of, and a window that holds
    values at both ends."""
    start = _literal(d["window_start"]) if "window_start" in d else None
    end = _literal(d["window_end"]) if "window_end" in d else None
    entities = _count(d.get("entity_count"))
    lacking = []
    if (gone := _count(d.get("missing_start"))) is not None:
        lacking.append(
            f"{gone:,} {_has(gone)} no value {f'in {start}' if start else 'at the start'}"
        )
    if (gone := _count(d.get("missing_end"))) is not None:
        lacking.append(f"{gone:,} {_has(gone)} none {f'in {end}' if end else 'at the end'}")
    said = ""
    if start and end:
        said += f" The window runs from {start} to {end}."
    elif start:
        said += f" The window runs from {start} onward."
    elif end:
        said += f" The window runs up to {end}."
    if lacking:
        head = (
            f"Of {_entities(entities)} in the frame" if entities is not None else "Of the entities"
        )
        said += f" {head}, {' and '.join(lacking)}."
    elif entities is not None:
        said += f" The frame holds {_entities(entities)}."
    suggested = d.get("suggested_window")
    held = _count(d.get("suggested_window_entities"))
    if isinstance(suggested, list | tuple) and len(suggested) == 2:
        first, last = (_literal(year) for year in suggested)
        said += f" A window from {first} to {last} holds values at both ends"
        said += f" for {_entities(held)}." if held is not None else "."
    elif suggested is not None:
        said += f" A window that holds values: {_values(suggested)}."
    elif held is not None:
        holds = "holds" if held == 1 else "hold"
        said += f" {_entities(held).capitalize()} {holds} values at both ends of another window."
    return said


# What each side of a two-frame call is called: a share's sides are its part and whole.
_SIDE_NOUNS = {
    "left": "left frame",
    "right": "right frame",
    "numerator": "numerator",
    "denominator": "denominator",
}
_SHARE_SIDE_NOUNS = {"left": "part", "right": "whole", "numerator": "part", "denominator": "whole"}


def _sides(d: Mapping[str, Any], name: str) -> str:
    nouns = _SHARE_SIDE_NOUNS if name in ("share_of", "share_of_total") else _SIDE_NOUNS
    sentences = (f" The {nouns[side]} is in {_unit(d[side])}." for side in nouns if side in d)
    return "".join(dict.fromkeys(sentences))


def _operation(d: Mapping[str, Any], _: str) -> str:
    return f" Repeat the call with operation {_literal(d['operation'])} to divide one by the other."


def _code_label(d: Mapping[str, Any], _: str) -> str:
    """A label a value names several codes of, with those codes."""
    value = _literal(d["value"]) if "value" in d else "The value"
    column = f" in {_literal(d['column'])}" if "column" in d else ""
    if "candidates" not in d:
        return f" {value}{column} names several codes."
    return f" {value}{column} names these codes: {_values(d['candidates'], each=_candidate)}."


def _left_out(d: Mapping[str, Any], _: str) -> str:
    """The name `leave_out` gave, the group whose members are not known, and the rows
    that count the member already."""
    column = f" in {_literal(d['column'])}" if "column" in d else ""
    said = f" The name is {_literal(d['member'])}{column}."
    if "group" in d:
        said += f" The group is {_literal(d['group'])}."
    if d.get("held_by"):
        said += f" It is counted in {_values(d['held_by'])}"
        count = _count(d.get("held_by_count"))
        said += f", {count:,} in all." if count and count > len(d["held_by"]) else "."
    return said


def _levels(d: Mapping[str, Any], _: str) -> str:
    column = _literal(d["column"]) if "column" in d else "The column"
    if "types" not in d:
        return f" The column concerned is {column}."
    if not d["types"]:
        return f" The frame has no {column} column."
    return f" {column} holds {_values(d['types'])}."


def _filters(d: Mapping[str, Any], _: str) -> str:
    kept = [
        f"on {_literal(one.get('column'))} keeping {_values(one.get('values') or [])}"
        if isinstance(one, Mapping)
        else _literal(one)
        for one in d["filters"]
    ]
    return f" To keep one, filter {', or '.join(kept)}." if kept else ""


def _whole(d: Mapping[str, Any], _: str) -> str:
    """A group total pooled beside parties it may hold, and those parties when the list
    is whole (`_whole_lists`)."""
    whole = _literal(d["whole_total"]) if d.get("whole_total") else "A group total"
    kind = f" of the {_literal(d['whole_class'])} parties" if d.get("whole_class") else ""
    said = f" {whole} is a group total{kind}"
    members, count = d.get("example_members"), _count(d.get("member_count"))
    if isinstance(members, list | tuple) and members:
        beside = _values(members)
    elif count is not None:
        beside = f"{count:,} {'party' if count == 1 else 'parties'}"
    else:
        return f"{said}."
    return f"{said}, and {beside} beside it may be part of it, so a sum would count them twice."


def _matches(d: Mapping[str, Any], _: str) -> str:
    """The entities a name matches: each, when the child lists them all, else their
    count (`_whole_lists`) and how to narrow the name."""
    items, count = d.get("candidates"), _count(d.get("candidate_count"))
    if isinstance(items, list | tuple) and items:
        return f" The name matches {_entities(len(items))}: {_values(items, each=_candidate)}."
    counted = _entities(count) if count is not None else "several entities"
    return (
        f" The name matches {counted}. Narrow it, for example by adding its country or type, "
        "and retry."
    )


# The sentence each data key is stated in. A writer states the keys of its entry it is
# given: `_data_sentences` calls it when any of them is in a refusal's `fix` and not
# stated before, or, for an entry whose first key is in `_FIRST_KEY_ONLY`, when that one
# is. A key such an entry leaves is stated by a later entry.
_PHRASES: tuple[tuple[tuple[str, ...], _Writer], ...] = (
    (("left_members", "left_member_count"), _members("left")),
    (("right_members", "right_member_count"), _members("right")),
    (("dcids",), lambda d, _: f" DFO holds nothing under {_values(d['dcids'])}."),
    (
        ("stored_component", "url"),
        lambda d, _: (
            " The chart is "
            + " at ".join(_literal(d[key]) for key in ("stored_component", "url") if key in d)
            + "."
        ),
    ),
    (
        ("spec_id", "content_version"),
        lambda d, _: (
            " The frame is "
            + " and ".join(
                f"{key} {_literal(d[key])}" for key in ("spec_id", "content_version") if key in d
            )
            + "."
        ),
    ),
    (
        ("options",),
        lambda d, _: (
            f" It was fetched with the options {_values(d['options'])}."
            if d["options"]
            else " No record states how it was fetched."
        ),
    ),
    (
        ("distinct_stat_vars",),
        lambda d, _: f" The frame holds these stat_var values: {_values(d['distinct_stat_vars'])}.",
    ),
    (("columns", "available", "retry_without"), _columns),
    (
        ("differing_columns", "several_in"),
        lambda d, _: (
            f" They differ in {_values(d['differing_columns'])}"
            + (f", in the frame of dataset {d['several_in']}." if d.get("several_in") else ".")
        ),
    ),
    (
        ("spec_ids",),
        lambda d, _: f" get_data on {_values(d['spec_ids'])} returns the figures by that column.",
    ),
    (
        ("open_roles",),
        lambda d, _: f" In the search, name {_values(d['open_roles'])} in open_roles.",
    ),
    (("units", "pinned_unit"), _units),
    (("axis", "values"), _facet),
    (("realised_coverage_fraction", "floor", "skipped_cell_count"), _coverage),
    (("breakdown_columns", "allow_sparse_breakdowns"), _breakdowns),
    (
        (
            "window_start",
            "window_end",
            "entity_count",
            "missing_start",
            "missing_end",
            "suggested_window",
            "suggested_window_entities",
        ),
        _window,
    ),
    (("left", "right", "numerator", "denominator"), _sides),
    (("operation",), _operation),
    (("unit",), lambda d, _: f" The unit is {_unit(d['unit'])}."),
    (("value", "column", "candidates"), _code_label),
    (("member", "column", "group", "held_by", "held_by_count"), _left_out),
    (("candidates", "candidate_count", "truncated"), _matches),
    (("place_levels",), _place_level_words),
    (("column", "types"), _levels),
    (
        ("place_level",),
        lambda d, _: f" Set place_level to {_literal(d['place_level'])} to keep one level.",
    ),
    (
        ("member_kinds",),
        lambda d, _: (
            f" To compare or rank the members, keep the kinds {_values(d['member_kinds'])}."
        ),
    ),
    (("filters",), _filters),
    (("whole_total", "whole_class", "member_count", "example_members"), _whole),
    (("period",), lambda d, _: f" The title names {_literal(d['period'])}."),
    (("end_year",), lambda d, _: f" The data ends in {_literal(d['end_year'])}."),
)


# The keys whose entry of `_PHRASES` is written only when they are given: a label a
# filter value names several codes with, whose column alone is a place-level column.
_FIRST_KEY_ONLY = frozenset({"value", "member"})


def _data_sentences(
    row: Row | None, fix: Mapping[str, Any], *, dropped: frozenset[str], name: str
) -> str:
    """The sentences stating each value of `fix` the row names, in the order of
    `_PHRASES`. A list `_whole_lists` dropped is given as `None`, so its count, or that
    there are several, is still stated."""
    if row is None:
        return ""
    data = {key: fix.get(key) for key in row.data if key in fix or key in dropped}
    said = ""
    for keys, write in _PHRASES:
        if keys[0] in _FIRST_KEY_ONLY and keys[0] not in data:
            continue
        given = {key: data.pop(key) for key in keys if key in data}
        if given:
            said += write(given, name)
    for key, value in data.items():
        if value is None:
            continue
        logger.warning("no phrase states %s", key)
        said += f" {key}: {_literal(value)}."
    return said


def _unstated() -> list[tuple[str, str, str]]:
    """Each row and data key no phrase states."""
    phrased = {key for keys, _ in _PHRASES for key in keys}
    return sorted(
        (tool, code, key)
        for (tool, code), row in {
            **PUBLIC_REFUSALS,
            **OP_ROWS,
            **{("reason", reason): row for reason, row in REASON_ROWS.items()},
        }.items()
        for key in row.data
        if key not in phrased
    )


if _unphrased := _unstated():
    raise RuntimeError(f"no phrase states {_unphrased}")


def stamped(
    envelope: Mapping[str, Any],
    *,
    kind: Literal["tool", "op"],
    name: str,
    accepted: Sequence[str],
) -> dict[str, Any]:
    """`envelope`, a refusal a public tool or op answers, with `fix[kind]` naming it and
    `fix.accepted` listing its arguments, written first; an `argument` it does not
    accept is dropped, with the sentence `public_envelope` names it in."""
    fix = {
        key: value
        for key, value in (envelope.get("fix") or {}).items()
        if key not in ("tool", "op", "accepted")
    }
    stamped_envelope = dict(envelope)
    if (argument := fix.get("argument")) not in (None, *accepted):
        del fix["argument"]
        if isinstance(message := envelope.get("message"), str):
            stamped_envelope["message"] = message.replace(
                _ARGUMENT_SENTENCE.format(argument=argument), "", 1
            )
    return {**stamped_envelope, "fix": {kind: name, "accepted": list(accepted), **fix}}
