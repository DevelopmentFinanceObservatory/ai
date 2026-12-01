"""The refusal a public tool answers when a child tool it called refuses.

`chart`, `describe` and the ops of a `run_steps` step reach the children's tools
through an `harness.public_mcp.ops.OpExecutor`. A child writes its refusal for its own
callers, so its message, its `fix.tool` and its argument names can name tools `/mcp`
does not list. The public tool answers with a refusal it builds
(`harness.public_mcp.ops.public_refusal`), and passes none of the child's text:

- the message is `PUBLIC_REFUSALS[(child tool, code)]`, written in `/mcp`'s terms, with
  the name of the public tool or op in place of `{name}`. One table holds every code
  each child tool behind a public tool can refuse with; a code outside it answers
  `UNMAPPED` and is logged;
- `fix.tool`, or `fix.op` for a `run_steps` op, names the public tool or op, and
  `fix.accepted` lists its arguments (`PublicCaller`);
- the child's `fix` travels as data alone (`public_envelope`), decided by key: a key
  in `PROSE_KEYS` holds text the child wrote for its own callers and is dropped, a key
  in `DATA_KEYS` holds ids, values, candidates, columns, counts or pointers and is kept
  whole, and a key in neither is dropped and logged. A string at any depth that names a
  tool `/mcp` does not list as a word (`CHILD_ONLY_TOOLS`) is dropped. `tool`, `op` and
  `accepted` are the public tool's own. A `problems` entry keeps the argument it names
  and drops its text, and an argument the public tool takes under another name
  (`PublicCaller.renamed`) is given under that name. A
  problem, `argument`, `parameter` or `pointer` naming an argument the public tool does
  not take goes under `fix.expanded_call`, the call the public tool sent;
- a macro takes none of its verb's arguments as its own, so the whole of its verb's
  `fix` goes under `fix.expanded_call`, beside the arguments the macro sent and the
  verb's op, when the verb is one `run_steps` runs.

The code, retry mode, `retry_after_s` and `upstream_code` are the child's.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from harness.public_mcp.catalogue import OPS, VERBS

logger = logging.getLogger(__name__)

# The data-mcp tools `describe` sends a reference to.
DATA_TOOLS = ("describe", "get_skill", "sources")
# The presentation-mcp tools `chart` and `describe` call.
PRESENTATION_TOOLS = ("describe_frame", "describe_component", "write_component")
# The tools the children serve that `/mcp` lists neither as a tool nor as an op.
CHILD_ONLY_TOOLS = frozenset(
    {
        "catalogue_counts",
        "resolve_definition",
        "sources",
        "quotient_of",
        "resolve_anchor",
        "sum_of",
        "describe_frame",
        "describe_component",
        "write_component",
    }
)

# The message of a child refusal whose code the table does not hold.
UNMAPPED = "{name} could not complete this call. The code names why."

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

# The codes every child can answer with: the executor's own, and the platform's
# shared ones.
_COMMON = {
    "request_invalid": (
        "{name} was refused: an argument is not valid. Correct the arguments the problems "
        "name and retry."
    ),
    "internal_error": (
        "{name} failed on the server with an unexpected error. Repeating the same call "
        "is unlikely to help."
    ),
    "tool_not_found": "{name} cannot reach the service that answers it.",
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
    "frame_ref_incomplete": (
        "{name} needs a frame as the {spec_id, content_version} pair a result returned."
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


def _common(*codes: str) -> dict[str, str]:
    return {code: _COMMON[code] for code in codes}


_EXECUTOR = _common("request_invalid", "internal_error", "tool_not_found")

_DATA_MESSAGES = {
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
        "capability_unavailable",
        "over_ceiling",
        "spec_not_exportable",
        "member_not_resolvable",
        "facet_not_available",
        "default_facet_undefined",
    ),
    "entity_not_found": "A name {name} was given matches no entity DFO holds.",
    "entity_ambiguous": (
        "A name {name} was given matches several entities. Pass the id of the one meant; "
        "fix lists them."
    ),
    "definition_not_held": (
        "No data definition is held under this id. Search again for an id that is."
    ),
    "node_not_held": (
        "DFO holds no node for one or more of these ids; fix lists them. Search for the "
        "names to find ids it holds."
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

_ANALYSIS_MESSAGES = {
    **_EXECUTOR,
    **_common(
        "service_unavailable",
        "timeout",
        "upstream_error",
        "upstream_version_changed",
        "frame_ref_incomplete",
        "frame_integrity_failed",
        "rendering_not_recorded",
        "capability_unavailable",
        "over_ceiling",
        "spec_not_exportable",
        "member_not_resolvable",
        "facet_not_available",
        "default_facet_undefined",
    ),
    "op_spec_invalid": (
        "The arguments to {name} do not form an operation it runs. Correct the argument "
        "fix names and retry."
    ),
    "stat_var_unresolved": (
        "{name} needs one StatVar, and the frame holds several or none it can use. Filter "
        "the frame to one stat_var first."
    ),
    "role_ambiguous": (
        "A column {name} names is not one the frame groups by. describe the frame for its "
        "columns and name one of them."
    ),
    "operation_uncovered": "{name} does not support that aggregation.",
    "frame_too_large": (
        "The result of {name} is too large to store. Filter the frame first, or group by "
        "fewer columns."
    ),
    "unit_heterogeneous": (
        "The frame {name} reads holds several units. Filter it to one unit first; fix lists them."
    ),
    "facet_heterogeneous": (
        "The frame {name} reads holds several values of a facet, such as the measurement "
        "method. Filter it to one first; fix lists them."
    ),
    "coverage_insufficient": (
        "Too few cells of the grid {name} groups over hold a value. Group by fewer "
        "columns, or narrow the frame."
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
    "growth_gap_year": (
        "No entity has a value at both ends of the window {name} reads. Set window_start "
        "and window_end to years the frame holds."
    ),
    "cross_frame_unit_mismatch": "The two frames {name} combines are in different units.",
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
    "compare_no_key_matched": _NO_PAIRS,
    "sum_of_no_key_matched": _NO_PAIRS,
    "quotient_of_side_unit_unsupported": (
        "A side of the ratio {name} computes is already a share, a growth rate or a ratio."
    ),
    "composed_unit_sum_unsupported": (
        "{name} would add values whose unit is a ratio, and ratios do not add."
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
    "place_levels_mixed": (
        "{name} would pool places that contain one another, such as a region and its "
        "countries. Filter the frame to one place level first; fix lists the levels."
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
    "breakdown_label_ambiguous": (
        "A filter value names several codes of its column. Pass the code; fix lists them."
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

_PRESENTATION_MESSAGES = {
    **_EXECUTOR,
    **_common(
        "service_unavailable",
        "transient_unavailable",
        "timeout",
        "upstream_error",
        "frame_ref_incomplete",
        "frame_unavailable",
        "rendering_not_recorded",
        "allowance_exhausted",
    ),
    "not_found": "No component or frame is held under this id.",
    "method_not_allowed": "{name} cannot reach the service that answers it.",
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
    "schema_invalid": (
        "The chart service did not accept the chart {name} built from these arguments."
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

# The public message of each code each child tool behind a public tool answers with.
PUBLIC_REFUSALS: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        (tool, code): message
        for tools, messages in (
            (DATA_TOOLS, _DATA_MESSAGES),
            (VERBS, _ANALYSIS_MESSAGES),
            (PRESENTATION_TOOLS, _PRESENTATION_MESSAGES),
        )
        for tool in tools
        for code, message in messages.items()
    }
)


def public_message(child: str, code: str, *, name: str) -> str:
    """The message `name`, a public tool or op, answers the refusal `code` of the
    child tool `child` with: its `PUBLIC_REFUSALS` entry, else `UNMAPPED`, logged."""
    message = PUBLIC_REFUSALS.get((child, code))
    if message is None:
        logger.warning("no public message for %s refusing %s", child, code)
        message = UNMAPPED
    return message.replace("{name}", name)


# ----------------------------------------------------------------------------
# The envelope


@dataclass(frozen=True, kw_only=True)
class PublicCaller:
    """The public tool or op that answers a child's refusal.

    Attributes:
        name: The public tool or op, which the refusal's `fix` names.
        kind: `tool` for a tool `/mcp` lists, `op` for a `run_steps` op.
        accepted: The arguments it takes, which `fix.accepted` lists; `None` for an op
            that runs the child tool of its name, whose arguments are the child's.
        renamed: The child's arguments it takes under another name. `None` for a caller
            that takes none of the child's arguments as its own, a macro, so the whole
            of the child's `fix` describes the call it sent.
    """

    name: str
    kind: Literal["tool", "op"]
    accepted: tuple[str, ...] | None
    renamed: Mapping[str, str] | None = field(default_factory=dict)

    def argument(self, child_argument: str) -> str | None:
        """The public argument `child_argument` stands for, `None` when it is none."""
        if self.renamed is None:
            return None
        if child_argument in self.renamed:
            return self.renamed[child_argument]
        if self.accepted is None or child_argument in self.accepted:
            return child_argument
        return None


# Keys of a child's `fix` the public tool writes itself.
OWN_KEYS = frozenset({"tool", "op", "accepted"})
# Keys of a child's `fix` holding text the child wrote for its own callers, which can
# name its own tools and calls.
PROSE_KEYS = frozenset(
    {"advice", "detail", "hint", "last_poll_error", "message", "reason", "remedy", "restart"}
)
# Keys of a child's `fix` holding data a caller corrects a call with: ids, values,
# candidates and their labels, columns, counts, codes and argument pointers. The
# children's refusal constructors, the analysis engine's and recorded refusals name
# these (`test_public_mcp_refusals`); the rest are dfo-apis' own analysis and dataset
# refusal fields, which reach a verb's or `describe`'s refusal through its child.
DATA_KEYS = frozenset(
    {
        "actual_type",
        "aggregation",
        "allow_sparse_breakdowns",
        "alternatives",
        "anchor_key",
        "argument",
        "available",
        "axes",
        "axis",
        "bound_side",
        "bound_unit",
        "breakdown_columns",
        "candidate_count",
        "candidates",
        "cap",
        "capability_version",
        "caps",
        "cause",
        "ceiling_kind",
        "cell_count",
        "code",
        "column",
        "columns",
        "components",
        "constraint_id",
        "content_version",
        "count",
        "dcids",
        "definition_id",
        "denominator",
        "denominator_by_keys",
        "denominator_key_count",
        "denominator_keys",
        "denominator_periods",
        "digest",
        "disambiguation",
        "distinct_stat_vars",
        "elapsed_s",
        "entities",
        "entity_count",
        "entity_type",
        "example_members",
        "expected",
        "expected_type",
        "filters",
        "floor",
        "format",
        "frame_refs",
        "get_data",
        "grains",
        "group_key",
        "groupby",
        "groupby_refused",
        "had_near_matches",
        "issues",
        "key",
        "kind",
        "last_status",
        "latest",
        "left",
        "left_columns",
        "left_key_count",
        "left_keys",
        "left_member_count",
        "left_members",
        "left_stat_var",
        "limit",
        "literal",
        "member_count",
        "member_kinds",
        "members",
        "missing_end",
        "missing_start",
        "near_matches",
        "next_step",
        "non_finite",
        "not_held",
        "numerator",
        "numerator_by",
        "numerator_key_count",
        "numerator_keys",
        "numerator_periods",
        "offset",
        "operation",
        "operation_id",
        "operations",
        "option",
        "options",
        "parameter",
        "partition_by",
        "path",
        "period",
        "periods",
        "pinned_unit",
        "place_level",
        "places",
        "pointer",
        "populations",
        "predicate_kind",
        "problems",
        "realised_coverage_fraction",
        "retry_without",
        "retryable",
        "right",
        "right_columns",
        "right_key_count",
        "right_keys",
        "right_member_count",
        "right_members",
        "right_stat_var",
        "role",
        "root",
        "rows_free",
        "rows_in_flight_max",
        "rows_requested",
        "service",
        "side",
        "skill_id",
        "skipped_cell_count",
        "span",
        "spec_id",
        "spec_ids",
        "started_s_ago",
        "stat_var",
        "suggested_window",
        "suggested_window_entities",
        "supported",
        "time_period",
        "time_periods",
        "truncated",
        "types",
        "unbound_side",
        "unit",
        "units",
        "value",
        "values",
        "verb",
        "waited_s",
        "whole_class",
        "whole_total",
        "window_end",
        "window_start",
        "zero_or_sign_crossing_base",
    }
)
_CHILD_ONLY_NAME = re.compile(r"\b(?:" + "|".join(sorted(CHILD_ONLY_TOOLS)) + r")\b")
# Keys of a child's `fix` naming one of its arguments.
_ARGUMENT_KEYS = ("argument", "parameter")
# The envelope keys a public refusal keeps from the child's.
_KEPT_KEYS = ("code", "retry_mode", "retry_after_s", "upstream_code")
_SEGMENT = re.compile(r"[./\[]")


def public_envelope(
    envelope: Mapping[str, Any],
    *,
    child: str,
    caller: PublicCaller,
    sent: Mapping[str, Any] | None = None,
    path: str | None = None,
) -> dict[str, Any]:
    """The refusal envelope `caller` answers `envelope`, the refusal of the child tool
    `child`, with. `sent`, the arguments of the call that refused, and `path`, where
    in the caller's expansion it sits, are a macro's."""
    code = str(envelope.get("code") or "internal_error")
    public: dict[str, Any] = {key: envelope[key] for key in _KEPT_KEYS if key in envelope}
    public["code"] = code
    public.setdefault("retry_mode", "do_not_retry")
    public["message"] = public_message(child, code, name=caller.name)
    fix: dict[str, Any] = {caller.kind: caller.name}
    accepted = caller.accepted if caller.accepted is not None else _strings(envelope, "accepted")
    if accepted:
        fix["accepted"] = list(accepted)
    expanded: dict[str, Any] = {}
    child_fix = envelope.get("fix")
    data = _data(child_fix) if isinstance(child_fix, Mapping) else {}
    if caller.renamed is None:
        if child in OPS:
            expanded["op"] = child
        if sent is not None:
            expanded["arguments"] = dict(sent)
        if data:
            expanded["fix"] = data
    else:
        _place(data, caller=caller, fix=fix, expanded=expanded)
    if expanded:
        fix["expanded_call"] = expanded
    public["fix"] = fix
    if path is not None:
        public["path"] = path
    return public


def child_data(envelope: Mapping[str, Any] | None) -> dict[str, Any]:
    """A child's refusal as data a public refusal can carry: its code and its `fix`'s
    data (`public_envelope`), with no argument named for the public tool. Empty for no
    refusal."""
    if not envelope:
        return {}
    child_fix = envelope.get("fix")
    data = _data(child_fix) if isinstance(child_fix, Mapping) else {}
    return {"code": str(envelope.get("code") or "internal_error"), **data}


def _strings(envelope: Mapping[str, Any], key: str) -> list[str]:
    value = (envelope.get("fix") or {}).get(key)
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _data(child_fix: Mapping[str, Any]) -> dict[str, Any]:
    """The data of a child's `fix`: each `DATA_KEYS` entry whole, less the strings
    naming a tool `/mcp` does not list (`_unnamed`), and each problem as the argument it
    names. The public tool's own keys and `PROSE_KEYS` are dropped, and so is a key in
    neither, which is logged."""
    out: dict[str, Any] = {}
    for key, value in child_fix.items():
        if key in OWN_KEYS or key in PROSE_KEYS:
            continue
        if key not in DATA_KEYS:
            logger.warning("refusal fix key %r is neither data nor prose; dropped", key)
            continue
        if key == "problems":
            problems = value if isinstance(value, list) else []
            kept = [path for path in map(_problem_path, problems) if path is not None] or None
        else:
            kept = _unnamed(value)
        if kept is not None:
            out[key] = kept
    return out


def _unnamed(value: Any) -> Any:
    """`value` with every string naming a tool `/mcp` does not list, as a word, taken
    out at any depth, `None` when nothing is left."""
    if isinstance(value, str):
        return None if _CHILD_ONLY_NAME.search(value) else value
    if isinstance(value, Mapping):
        kept = {k: v for k, item in value.items() if (v := _unnamed(item)) is not None}
        return kept if kept or not value else None
    if isinstance(value, list | tuple):
        kept_items = [v for item in value if (v := _unnamed(item)) is not None]
        return kept_items if kept_items or not value else None
    return value


def _problem_path(problem: Any) -> str | None:
    """The argument path a problem names, `field: text` or `{path, problem}`, `None`
    for one that names none."""
    if isinstance(problem, Mapping):
        path = problem.get("path")
    elif isinstance(problem, str) and ": " in problem:
        path = problem.split(": ", 1)[0]
    else:
        return None
    return _unnamed(path) if isinstance(path, str) else None


def _place(
    data: Mapping[str, Any],
    *,
    caller: PublicCaller,
    fix: dict[str, Any],
    expanded: dict[str, Any],
) -> None:
    """Put each item of a child's `fix` data in the public `fix`, under the public
    argument it names, or under `expanded` when it names an argument the caller does
    not take."""
    for key, value in data.items():
        if key == "problems":
            for problem in value:
                public = _public_path(problem, caller)
                target = fix if public is not None else expanded
                target.setdefault("problems", []).append(public or problem)
        elif key in _ARGUMENT_KEYS and isinstance(value, str):
            public = caller.argument(value)
            if public is None:
                expanded[key] = value
            else:
                fix[key] = public
        elif key == "pointer" and isinstance(value, str):
            public = _public_path(value, caller)
            if public is None:
                expanded[key] = value
            else:
                fix[key] = public
        else:
            fix[key] = value


def _public_path(path: str, caller: PublicCaller) -> str | None:
    """`path`, an argument path such as `frame_ref.spec_id` or a JSON Pointer, with its
    first segment named as the caller takes it, `None` when the caller takes no such
    argument."""
    pointer = path.startswith("/")
    body = path.removeprefix("/")
    first = _SEGMENT.split(body, maxsplit=1)[0]
    public = caller.argument(first)
    if public is None:
        return None
    rest = body[len(first) :]
    return ("/" if pointer else "") + public + rest
