"""What the resolver and the MCP clients agree on: refusal types and codes, and the reads of a spec
block a stored search reading keeps.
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

# Who minted a refusal: an MCP service, or the harness itself. One that states neither is treated as
# unattributed.
REFUSAL_ORIGIN_SERVICE = "service"
REFUSAL_ORIGIN_HARNESS = "harness"

# Anything unrecognised maps to "warn".
SEVERITY_TO_WIRE = {"info": "info", "warn": "warn", "warning": "warn", "degraded": "degraded"}

NO_DATA_WARNING = "no_data"
UNSUPPORTED_WARNING = "unsupported"

# The sentence a `definite` or chosen part resolved to. `None` on every other status.
SENTENCE_KEY = "resolved"


class ResolverError(RuntimeError):
    """A service-level search failure. The resolver has no refusal channel, so this ends the turn's
    stream, and `refusal` lets the stream error state the service's code.
    """

    def __init__(self, message: str, *, refusal: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.refusal = refusal or {}


class HarnessCode(StrEnum):
    """The `code` of a failure the harness mints itself."""

    # A chart select that is malformed.
    SELECT_INVALID = "select_invalid"
    # A chart lists more members of a dimension than it draws, leaves one unbound over that count
    # where the cut would move or has no ranking, or compares with no column of one value to bind.
    SHOW_OVER_CAP = "show_over_cap"
    # A chart counted over a limit on several dimensions or on a facet, or whose window spans more
    # periods than one series draws.
    CHART_OVER_LIMIT = "chart_over_limit"
    # A chart a frame of one span period cannot draw: a line chart, a bar chart of one series, or a
    # window that does not cover the whole span.
    FRAME_HOLDS_ONE_SPAN = "frame_holds_one_span"
    TITLE_QUOTES_ROLLING_PERIOD = "title_quotes_rolling_period"
    ROLLING_REPLAY_PENDING = "rolling_replay_pending"
    ROLLING_REPLAY_REFUSED = "rolling_replay_refused"
    RELATIVE_PERIOD_ON_CLOSED_WINDOW = "relative_period_on_closed_window"
    UNKNOWN_TOOL = "unknown_tool"
    RESOLVED_REVISION_UNAVAILABLE = "resolved_revision_unavailable"
    PROVENANCE_UNAVAILABLE = "provenance_unavailable"
    NO_SEARCH_PARTS = "no_search_parts"
    UNSPECIFIED = "unspecified"
    EMPTY_RESULT = "empty_result"
    TRANSIENT_UNAVAILABLE = "transient_unavailable"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    # A part decided in a unit, by the user or by default, that could not be served in it.
    UNIT_NOT_SERVED = "unit_not_served"
    CHART_NOT_DRAWN = "chart_not_drawn"
    # The tool writes a card's period, so a title may not name a year.
    TITLE_NAMES_PERIOD = "title_names_period"
    TOOL_BUDGET_SPENT = "tool_budget_spent"
    TOOL_ARGUMENTS_INVALID = "tool_arguments_invalid"
    FIELD_CREATE_ONLY = "field_create_only"
    # A card write that got no answer, so the platform may have the card.
    WRITE_UNCONFIRMED = "write_unconfirmed"
    # A card the platform stored and the harness could not read back, so it is not on the canvas.
    STORED_CARD_UNREADABLE = "stored_card_unreadable"
    FIGURES_UNREAD = "figures_unread"
    STATE_NOT_SAVED = "state_not_saved"
    REDISCOVERY_NEEDED = "rediscovery_needed"
    FRAME_UNKNOWN = "frame_unknown"
    HAND_OFF_PENDING = "hand_off_pending"
    # A `fetch` of one meaning of a name whose meaning the user has not stated.
    CHOICE_IS_THE_USERS = "choice_is_the_users"
    RAISED = "raised"
    TOOL_NOT_CONFIGURED = "tool_not_configured"
    CARD_NOT_FOUND = "card_not_found"
    # A run whose stored submission cannot be read, or that raised while it was carried on.
    RUN_RECORD_UNREADABLE = "run_record_unreadable"
    RESUME_FAILED = "resume_failed"
    # dfo-apis has no recipe for the derived frame, so it was not published.
    RECIPE_UNBUILDABLE = "recipe_unbuildable"


# Every other code is `do_not_retry`, since the same call meets the same refusal.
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
    HarnessCode.CHOICE_IS_THE_USERS: RetryMode.CORRECT_AND_RETRY,
}


def harness_retry_mode(code: HarnessCode | str) -> RetryMode:
    return _RETRY_MODES.get(code, RetryMode.DO_NOT_RETRY)


def harness_refusal(
    *,
    code: HarnessCode | str,
    message: str,
    fix: Mapping[str, Any] | None = None,
    retry_mode: RetryMode | None = None,
) -> dict[str, Any]:
    """The body of a refusal the harness mints. `retry_mode` overrides the code's, for a refusal
    whose message names a corrected call the harness accepts. `code` may be the text of a code a
    service gave.
    """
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
    requested = identity_window(identity) or {}
    if not isinstance(requested, Mapping) or requested.get("kind") != "range":
        return None
    start = _year(requested.get("start_year"))
    end = _year(requested.get("end_year"))
    return (start, end) if start is not None and end is not None else None


def settled_window(block: Mapping[str, Any]) -> dict[str, int | str] | None:
    entry = answered_part(block)
    served = served_years(entry) if entry is not None else None
    if served is None:
        return None
    return {"start": served[0], "end": served[1], "source": "coverage"}


def _stated_part(block: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The `/v2` part `block` keeps. `None` for a candidate or alternative, which states only its
    dataset and sentence.
    """
    entry = answered_part(block)
    return entry if entry is not None and entry.get("status") is not None else None


def reading_facts(
    block: Mapping[str, Any], *, definition: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """What a stored search reading has of a `definite` part's spec block beyond its summary, under
    the keys `SearchReading.from_part` reads. The search result shows the model none of them.

    `entity_groups` has only what a later resubmit posts again. `definition`, where given, is the
    one dfo-apis stores for the dataset. `held_back` is left out when no partial or projected years
    bear on the window.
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
    """The partial or projected runs that bear on the window `definition` asks for. A left-out run
    starts at most a year after the served years, and a served run ends where they do.
    """
    years = served_years(part)
    last = years[1] if years is not None else None
    asked = identity_window(definition or {})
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
    """A candidate's spec block, chosen and fetched, as an `answer_digest` part summary. `variable`
    is the text of the part that offered it. The other counts the block offers are kept, so a
    reading of another count offers the way back.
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
    """The count Search elected for the block's `/v2` part and the other counts it offers, in wire
    order. Empty when no alternative remains.

    It is read from `harness.plan.search.answer`, since `part_reads` imports the dfo-apis client
    this module stays clear of.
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
