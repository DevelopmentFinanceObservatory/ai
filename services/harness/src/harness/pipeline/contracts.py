"""What the resolver and the MCP clients agree on.

The resolver's refusal type, the reads of a held spec block a stored search reading
keeps (`reading_facts`, `chosen_part`, `settled_window`, `measure_choice`), the
presentation tool names `McpExecutor` routes on, and the refusal helpers: the `origin`
values an executor stamps, `HarnessCode` and `harness_refusal` for a refusal the
harness mints. The digest of a `/v2` answer is `harness.pipeline.answer_digest`'s.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from common.apis.held_back import HeldBack, reaches_left_out
from common.apis.identity_view import identity_window
from common.mcp.refusal import RetryMode
from common.reading.held_note import pertinent

from harness.plan.search.alternatives import answered_part, settled_alternatives
from harness.plan.search.answer import (
    entry_sentence,
    measure_alternatives,
    measure_label,
    part_entity_roles,
    part_open_entity_axes,
    pin_block_held_back,
    served_years,
)
from harness.plan.search.envelope import warning_code
from harness.plan.search.groups import block_wire_groups, mapping, text
from harness.plan.search.scope_choices import planner_axes

PRESENTATION_TOOLS = frozenset({"describe_frame", "write_component", "describe_component"})

# Who minted a refusal an executor returns: an MCP service, or the harness
# itself (a decision it took after the service answered, or a routing defect).
# A refusal that states neither is treated as unattributed.
REFUSAL_ORIGIN_SERVICE = "service"
REFUSAL_ORIGIN_HARNESS = "harness"

# The platform states warning severities as info/warning/degraded; the wire
# vocabulary is info/warn/degraded. Anything unrecognised maps to "warn" --
# an unknown severity reads as a caution.
SEVERITY_TO_WIRE = {"info": "info", "warn": "warn", "warning": "warn", "degraded": "degraded"}

# The codes of the warnings the harness adds to a Search part it reads as refused:
# a `no_data` part with no nearest real spec, with Search's reason, and an
# `unsupported` part, with Search's detail.
NO_DATA_WARNING = "no_data"
UNSUPPORTED_WARNING = "unsupported"

# The key of a search digest's part summary holding the sentence a `definite` or
# chosen part resolved to; `None` on every other status.
SENTENCE_KEY = "resolved"


class ResolverError(RuntimeError):
    """A service-level search failure (not a resolve outcome): the resolver
    has no refusal channel, so this surfaces as the turn's stream-fatal
    error. `refusal` carries the service's structured refusal when there is
    one, so the stream error can state the real code (e.g.
    `capability_unavailable` on an identity-reproduction failure)."""

    def __init__(self, message: str, *, refusal: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.refusal = refusal or {}


class HarnessCode(StrEnum):
    """The `code` of a failure the harness mints itself."""

    # `harness.cards.charts.binding`: a chart select that is malformed.
    SELECT_INVALID = "select_invalid"
    # `harness.cards.charts.intent.decide`: a chart listing more members of a
    # dimension than it draws; one leaving a dimension unbound over that count
    # on a period that moves with the data, or with rows that give no ranking
    # (`uncut_over_cap`); or a compare with no column of one value to bind
    # beside it (`compare_unbindable`).
    SHOW_OVER_CAP = "show_over_cap"
    # `harness.cards.charts.intent.decide`: a chart counted over a chart limit on
    # several dimensions, or on a facet, or whose window spans more periods
    # than one series draws.
    CHART_OVER_LIMIT = "chart_over_limit"
    # `harness.cards.charts.intent.decide`: a chart a frame of one span period cannot
    # draw: a line chart, a bar chart of one series, or a window holding only
    # part of the span, or none of it.
    FRAME_HOLDS_ONE_SPAN = "frame_holds_one_span"
    # `harness.cards.rolling.cards`: what a card whose period moves can meet before
    # it is written.
    TITLE_QUOTES_ROLLING_PERIOD = "title_quotes_rolling_period"
    ROLLING_REPLAY_PENDING = "rolling_replay_pending"
    ROLLING_REPLAY_REFUSED = "rolling_replay_refused"
    ROLLING_REPLAY_NOT_CONFIGURED = "rolling_replay_not_configured"
    ROLLING_SELECT_NEEDS_NEW_FRAME = "rolling_select_needs_new_frame"
    RELATIVE_PERIOD_ON_CLOSED_WINDOW = "relative_period_on_closed_window"
    # `harness.studio.clients.executor`: a tool the executor does not route, a card the
    # platform stored with no revision to draw or no source to state, a search
    # with no parts, and a refusal that arrived with no code.
    UNKNOWN_TOOL = "unknown_tool"
    RESOLVED_REVISION_UNAVAILABLE = "resolved_revision_unavailable"
    PROVENANCE_UNAVAILABLE = "provenance_unavailable"
    NO_SEARCH_PARTS = "no_search_parts"
    UNSPECIFIED = "unspecified"
    # `harness.tools.build`: a `fetch` that served no observations, one
    # whose call did not complete, and one that ran past its deadline.
    EMPTY_RESULT = "empty_result"
    TRANSIENT_UNAVAILABLE = "transient_unavailable"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    # A read of a part decided in a unit (`harness.turn.price_gate.serve_part`),
    # by the user or by default, that could not be served in it: its scope
    # names another unit, or no series serves it in that unit.
    UNIT_NOT_SERVED = "unit_not_served"
    # A chart the `make_charts` tool was asked for and did not draw.
    CHART_NOT_DRAWN = "chart_not_drawn"
    # A `make_charts` title naming a year of the frame it draws: the tool
    # writes a card's period.
    TITLE_NAMES_PERIOD = "title_names_period"
    # A tool called after its budget of calls for the turn is spent.
    TOOL_BUDGET_SPENT = "tool_budget_spent"
    # A tool call whose arguments do not fit the tool's schema.
    TOOL_ARGUMENTS_INVALID = "tool_arguments_invalid"
    # A card edit that changes a field set only when the card is created.
    FIELD_CREATE_ONLY = "field_create_only"
    # A card write that was sent and got no answer, so the platform may hold
    # the card.
    WRITE_UNCONFIRMED = "write_unconfirmed"
    # A card the platform stored and the harness could not read back, so it
    # is not on the canvas.
    STORED_CARD_UNREADABLE = "stored_card_unreadable"
    # A card that was drawn, whose payload the figures of a reply could not
    # be read from.
    FIGURES_UNREAD = "figures_unread"
    # A turn whose state could not be saved.
    STATE_NOT_SAVED = "state_not_saved"
    # `harness.graph.nodes.execute`: a step whose source has to be found again.
    REDISCOVERY_NEEDED = "rediscovery_needed"
    # A chart that names a frame no `fetch` of the turn returned.
    FRAME_UNKNOWN = "frame_unknown"
    # A hand-off called while the turn already waits on one.
    HAND_OFF_PENDING = "hand_off_pending"
    # An exception that states no refusal: a tool call that raised, recorded
    # as its failed step, or one that ended the turn's stream.
    RAISED = "raised"
    # A tool this deployment has not wired.
    TOOL_NOT_CONFIGURED = "tool_not_configured"
    # A card removal that names no card of the conversation.
    CARD_NOT_FOUND = "card_not_found"
    # `harness.graph.nodes.resume`: a run whose stored submission cannot be read,
    # and one that raised while it was carried on.
    RUN_RECORD_UNREADABLE = "run_record_unreadable"
    RESUME_FAILED = "resume_failed"
    # `harness.studio.clients.executor.McpExecutor.publish_result`: why a derived frame was
    # not published. dfo-apis holds no recipe for the frame, or no such frame.
    RECIPE_UNBUILDABLE = "recipe_unbuildable"
    REPLAY_UNAVAILABLE = "replay_unavailable"


# The retry mode of a harness code whose refusal can be acted on. Every other
# code is `do_not_retry`, since the same call meets the same refusal.
_RETRY_MODES: Mapping[str, RetryMode] = {
    HarnessCode.TOOL_ARGUMENTS_INVALID: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.SELECT_INVALID: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.SHOW_OVER_CAP: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.CHART_OVER_LIMIT: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.FRAME_HOLDS_ONE_SPAN: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.TITLE_NAMES_PERIOD: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.FIELD_CREATE_ONLY: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.STATE_NOT_SAVED: RetryMode.RETRY_AFTER_DELAY,
    HarnessCode.FRAME_UNKNOWN: RetryMode.CORRECT_AND_RETRY,
    HarnessCode.CARD_NOT_FOUND: RetryMode.CORRECT_AND_RETRY,
}


def harness_retry_mode(code: HarnessCode | str) -> RetryMode:
    """The retry mode a failure the harness mints under `code` states."""
    return _RETRY_MODES.get(code, RetryMode.DO_NOT_RETRY)


def harness_refusal(
    *,
    code: HarnessCode | str,
    message: str,
    fix: Mapping[str, Any] | None = None,
    retry_mode: RetryMode | None = None,
) -> dict[str, Any]:
    """The refusal grammar's body for a refusal the harness mints itself: stamped
    `origin: harness`, with the `fix` given and the retry mode of its code.
    `retry_mode` states another mode than the code's own, for a refusal whose
    message names a corrected call the harness accepts, which is
    `correct_and_retry`. `code` is a `HarnessCode`, or the text of a code a service
    gave, such as `internal_error`."""
    return {
        "code": str(code),
        "retry_mode": (retry_mode or harness_retry_mode(code)).value,
        "fix": dict(fix) if fix is not None else None,
        "origin": REFUSAL_ORIGIN_HARNESS,
        "message": message,
    }


def float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _wire_warnings(warnings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "code": warning_code(warning),
            "severity": SEVERITY_TO_WIRE.get(str(warning.get("severity", "")), "warn"),
            "message": str(warning.get("message", "")),
        }
        for warning in warnings
    ]


def _year(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def requested_range(identity: Mapping[str, Any]) -> tuple[int, int] | None:
    """The years an identity's `requested_window` names outright: both ends
    of a `range` kind, as whole years. `None` for any other kind, and for a
    range naming one end or neither."""
    requested = identity_window(identity) or {}
    if not isinstance(requested, Mapping) or requested.get("kind") != "range":
        return None
    start = _year(requested.get("start_year"))
    end = _year(requested.get("end_year"))
    return (start, end) if start is not None and end is not None else None


def settled_window(block: Mapping[str, Any]) -> dict[str, int | str] | None:
    """The years the `/v2` part or entry `block` keeps is served across, as whole years
    (`harness.plan.search.answer.served_years`), `{"start", "end", "source":
    "coverage"}`; `None` where its coverage states no whole years or the block keeps
    no entry, leaving the period a decision for the caller."""
    entry = answered_part(block)
    served = served_years(entry) if entry is not None else None
    if served is None:
        return None
    return {"start": served[0], "end": served[1], "source": "coverage"}


def _stated_part(block: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The `/v2` part `block` keeps, `None` where it keeps a candidate or alternative
    the part offers, which states only its dataset and sentence."""
    entry = answered_part(block)
    return entry if entry is not None and entry.get("status") is not None else None


def reading_facts(
    block: Mapping[str, Any], *, definition: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """What a stored search reading holds of a `definite` part's spec block beyond its
    summary.

    `coverage_kind` is the kind of coverage the `/v2` part the block keeps states
    (`exact`, `breadth`, `bare`), `scope_options` the part's scope alternatives as a
    stored reading keeps them (`harness.plan.search.alternatives.settled_alternatives`),
    and `planner_axes` the axes the planner's own words settled
    (`harness.plan.search.scope_choices.PLANNER_AXES_BLOCK_KEY`). `entity_groups` are
    the named sets the part's places were asked for as, each holding only what a
    resubmit posts of it (`harness.plan.search.groups.block_wire_groups`), which a
    later resubmit of the reading, such as a chip's, posts again.

    For a block keeping a `/v2` part, `entity_roles` are the role columns its names bind
    (`harness.plan.search.answer.part_entity_roles`) and `open_entity_axes` the axes it
    leaves open, each by column with the members it counts there, read with
    `definition`, the definition dfo-apis stores for its dataset, where given
    (`harness.plan.search.answer.part_open_entity_axes`). `held_back` is each run of
    partial or projected years its coverage states (`coverage.held_back_runs`) that its
    served years reach and the definition's window bears on, served or left out, a
    served run ending where the served years do (`_held_runs`), as JSON, and is left out
    when there are none.

    These are keys `harness.cards.records.text.SearchReading.from_part` reads, and the
    orchestrator's search result shows the model none of them.
    """
    part = _stated_part(block)
    options = settled_alternatives(block)
    facts: dict[str, Any] = {
        "coverage_kind": text(mapping(part.get("coverage")).get("kind"))
        if part is not None
        else None,
        "scope_options": options.model_dump(mode="json", exclude_none=True)
        if options is not None
        else None,
        "planner_axes": sorted(planner_axes(block)),
        "entity_groups": [group.model_dump(mode="json") for group in block_wire_groups(block)],
    }
    if part is None:
        return facts
    facts["entity_roles"] = list(part_entity_roles(part))
    facts["open_entity_axes"] = [
        {"column": axis.column, "members": axis.member_count}
        for axis in part_open_entity_axes(part, definition)
    ]
    if runs := _held_runs(block, part, definition):
        facts["held_back"] = [run.model_dump(mode="json") for run in runs]
    return facts


def _held_runs(
    block: Mapping[str, Any], part: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> list[HeldBack]:
    """The partial or projected runs `part`'s coverage states
    (`harness.plan.search.answer.pin_block_held_back`) that its served years reach,
    every served run and each left-out run starting at most a year after them
    (`common.apis.held_back.reaches_left_out`), and that bear on the window
    `definition` asks for (`common.reading.held_note.pertinent`); a served run ends
    where the served years do."""
    years = served_years(part)
    last = years[1] if years is not None else None
    window = mapping((definition or {}).get("window"))
    asked = (
        {"kind": "range", "start_year": window.get("from"), "end_year": window.get("to")}
        if window.get("kind") == "range"
        else None
    )
    runs = []
    for run in pin_block_held_back(block):
        if not (run.served or reaches_left_out(run.start_year, last_year=last)):
            continue
        if not pertinent(run, asked):
            continue
        cut = run.served and last is not None and run.start_year <= last < run.end_year
        runs.append(run.model_copy(update={"end_year": last}) if cut else run)
    return runs


def chosen_part(block: Mapping[str, Any], *, variable: str | None) -> dict[str, Any]:
    """A candidate's spec block, chosen and fetched, as an `answer_digest` part summary
    with `reading_facts`.

    `status` is `chosen`, and `variable` is the text of the part that offered it. The
    window (`settled_window`), the sentence and the count Search elected with the other
    counts the block offers (`measure_choice`) are read from the `/v2` entry the block
    keeps, so a reading of another count offers the way back to the count that offered
    it. A `/v2` dataset is never wide.
    """
    entry = answered_part(block)
    summary: dict[str, Any] = {
        "variable": variable,
        "status": "chosen",
        "spec_id": block.get("spec_id"),
        SENTENCE_KEY: entry_sentence(entry) if entry is not None else None,
        "wide": False,
        **reading_facts(block),
        **measure_choice(block),
    }
    window = settled_window(block)
    if window is not None:
        summary["window"] = window
    return summary


def measure_choice(block: Mapping[str, Any]) -> dict[str, Any]:
    """The count Search elected for the `/v2` part `block` keeps and the other counts it
    offers, as data.

    `counted_as` is the label of the measure the part serves and `alternatives` its
    `measure` alternatives on axis "what" (another count, "net disbursements"), each as
    `{spec_id, label}` in wire order (`harness.plan.search.answer.measure_label`,
    `measure_alternatives`, read here and not through `harness.plan.search.part_reads`,
    which imports the dfo-apis client this module stays clear of). An offer on another
    axis is left out: a `/v2` part lists other units on its unit axis
    (`harness.plan.search.part_reads.unit_options`). Empty when the block keeps no part
    or no alternative remains.
    """
    part = answered_part(block)
    if part is None:
        return {}
    label = measure_label(part)
    offered = [
        {"spec_id": alternative.spec_id, "label": alternative.label}
        for alternative in measure_alternatives(part)
        if alternative.axis == "what"
    ]
    if not label or not offered:
        return {}
    return {"counted_as": label, "alternatives": offered}


__all__ = [
    "NO_DATA_WARNING",
    "SENTENCE_KEY",
    "UNSUPPORTED_WARNING",
    "ResolverError",
    "chosen_part",
    "measure_choice",
    "reading_facts",
    "settled_window",
]
