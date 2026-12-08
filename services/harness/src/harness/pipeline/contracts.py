"""What the resolver and the MCP clients agree on.

The resolver's refusal type, `resolver_digest` (the digest of a search
envelope the orchestrator's `search` tool stores and reads: status / spec_id /
candidates / parts / warnings / wide / skills, and each part's spec block),
the presentation tool names `McpExecutor` routes on, and the refusal helpers:
the `origin` values an executor stamps, `HarnessCode` and `harness_refusal`
for a refusal the harness mints. The full envelope, with its dozens of unbound definition slots,
never reaches session state.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from common.apis.held_back import HeldBack
from common.mcp.refusal import RetryMode
from common.mcp.skills import ordered_skill_ids
from common.reading.held_note import held_fact_line, pertinent, reached_runs
from data_mcp.search.answer import ambiguous_entities, source_codes
from data_mcp.sources.render import (
    catalogue_tail,
    holding_question,
    holding_sentence,
    named_sources,
)
from pydantic import ValidationError

from harness.plan.search.envelope import bound_refs, resolved_source_mentions, warning_code
from harness.plan.search.families import DESCRIBED_SHAPE_KIND, open_entity_axes_of
from harness.plan.search.groups import readable_groups, readable_wire_groups, total_reading
from harness.plan.search.scope_choices import PartScope, planner_axes

logger = logging.getLogger(__name__)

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
# The codes of the warning the harness adds to a declined Search answer: Search's
# reason, else the answer's kind.
DECLINED_WARNING_CODES = frozenset({"out_of_scope", "requires_analysis", "declined"})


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


def _search_warnings(envelope: dict[str, Any], part: dict[str, Any]) -> list[dict[str, Any]]:
    """The request-level warnings, then the part's own."""
    shared = (envelope.get("diagnostics") or {}).get("warnings") or []
    return _wire_warnings(list(shared) + list(part.get("warnings") or []))


def _spec_candidates(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per offered spec: its id, its sentence and its width facts (`_wide_facts`)."""
    return [
        {
            "spec_id": spec.get("spec_id"),
            "label": (spec.get("resolved") or {}).get("rendered_sentence") or spec.get("spec_id"),
            **_wide_facts(spec),
        }
        for spec in specs
    ]


def _identity(spec: dict[str, Any]) -> Mapping[str, Any]:
    """`spec.definition.identity` -- the identity the resolution actually
    carries, never `spec.resolved.shape`, a different, unrelated object of
    the same name."""
    return (spec.get("definition") or {}).get("identity") or {}


def _identity_shape_kind(spec: dict[str, Any]) -> str | None:
    return (_identity(spec).get("shape") or {}).get("kind")


def _entity_roles(spec: dict[str, Any]) -> list[str]:
    """The identity's own bound entity roles, sorted (`observationAbout`,
    or a role-bearing shape's `origin`/`destination`)."""
    return sorted((_identity(spec).get("entities") or {}).keys())


def _year(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coverage_window(resolved: dict[str, Any]) -> tuple[int, int] | None:
    """The first and last years the resolver found data across.

    `resolved.download.window`, the first and last years of the points a
    mint of the definition writes, when it states both. Otherwise
    `resolved.stat_vars.data_date_range`, the first and last dates of the
    points the answer serves across the family's served members. `None`
    when neither states a usable range."""
    download = resolved.get("download")
    window = download.get("window") if isinstance(download, Mapping) else None
    if isinstance(window, Mapping):
        start = _year(window.get("start_year"))
        end = _year(window.get("end_year"))
        if start is not None and end is not None:
            return start, end
    stat_vars = resolved.get("stat_vars")
    date_range = stat_vars.get("data_date_range") if isinstance(stat_vars, Mapping) else None
    if not isinstance(date_range, Mapping):
        return None
    start = _year(date_range.get("start"))
    end = _year(date_range.get("end"))
    return (start, end) if start is not None and end is not None else None


def _elected_year(resolved: Mapping[str, Any]) -> int | None:
    """The year Search's answer states it serves: `resolved.headline.year`,
    which for a `latest` identity is the year Search elected, or `None` when that
    year is not a whole year, as for data with periods shorter than a year. An
    answer with no headline year at all, as for data with no flow roles, states
    it as the one year a mint writes, `resolved.download.window` naming the same
    year at both ends; `None` for a download spanning several years, whose
    places hold different newest years."""
    headline = resolved.get("headline")
    stated = headline.get("year") if isinstance(headline, Mapping) else None
    if stated is not None:
        return _whole(stated)
    download = resolved.get("download")
    window = download.get("window") if isinstance(download, Mapping) else None
    if not isinstance(window, Mapping):
        return None
    start, end = _year(window.get("start_year")), _year(window.get("end_year"))
    return start if start is not None and start == end else None


def requested_range(identity: Mapping[str, Any]) -> tuple[int, int] | None:
    """The years an identity's `requested_window` names outright: both ends
    of a `range` kind, as whole years. `None` for any other kind, and for a
    range naming one end or neither."""
    requested = identity.get("requested_window") or {}
    if not isinstance(requested, Mapping) or requested.get("kind") != "range":
        return None
    start = _year(requested.get("start_year"))
    end = _year(requested.get("end_year"))
    return (start, end) if start is not None and end is not None else None


def settled_window(spec: dict[str, Any]) -> dict[str, int | str] | None:
    """The dataset requirement's settled time window, as whole years, and
    which side settled it.

    `spec.definition.identity.requested_window` (the same field
    `harness.pipeline.evidence.period_scope._scope_window_issues` reads) states a complete
    range only under its `range` kind, at `start_year`/`end_year`; that
    pair (`requested_range`) wins when both parse, `source: "requested"`.
    A `range` naming only one end ("since 1990"), or an `all` kind with no
    time text at all, falls back to the years the resolver found data
    across (`_coverage_window`): a bare open end is completed from it
    (`{"start": 1990, "end": <the coverage's latest year>}`), and a
    fully open request takes the whole span, `source: "coverage"`.
    `latest` names one year, the year Search elected to serve
    (`_elected_year`): that year is both ends, `source: "elected"`, and
    the coverage is not read, since it spans every year the members hold.
    Returns `None` when no side states a usable range or year, leaving
    `window` out of the envelope and the period a decision for the
    caller."""
    identity = _identity(spec)
    if (asked := requested_range(identity)) is not None:
        return {"start": asked[0], "end": asked[1], "source": "requested"}
    requested = identity.get("requested_window") or {}
    kind = requested.get("kind") if isinstance(requested, Mapping) else None
    start = _year(requested.get("start_year")) if kind == "range" else None
    end = _year(requested.get("end_year")) if kind == "range" else None
    if kind == "latest":
        elected = _elected_year(spec.get("resolved") or {})
        if elected is None:
            return None
        return {"start": elected, "end": elected, "source": "elected"}
    if kind not in (None, "range", "all"):
        return None
    coverage = _coverage_window(spec.get("resolved") or {})
    if coverage is None:
        return None
    coverage_start, coverage_end = coverage
    return {
        "start": start if start is not None else coverage_start,
        "end": end if end is not None else coverage_end,
        "source": "coverage",
    }


def _wide_facts(spec: dict[str, Any]) -> dict[str, Any]:
    """The single-series facts and derived `wide` verdict for one resolved
    spec: shape kind, entity roles, member count and whether it is exact or a
    floor, how many StatVars the mint serves once the membership settled, and
    whether the identity mints as one series (`graph_envelope`'s docstring
    has the full predicate). Also
    `open_entity_axes`, each entity axis `search` left open with how many members
    it holds, read by `harness.plan.search.families.open_entity_axes_of` as a selected source
    reads them, so a planner can state the party a rank covers. Used
    for the `definite` branch's chosen spec and for each offered spec in a
    `candidates` branch."""
    resolved = spec.get("resolved") or {}
    stat_vars = resolved.get("stat_vars") or {}
    member_count = _whole(stat_vars.get("member_count"))
    served_count = _whole(stat_vars.get("served_count"))
    shape_kind = _identity_shape_kind(spec)
    single_series = shape_kind == "stat_var" or served_count == 1
    several = shape_kind == DESCRIBED_SHAPE_KIND or (served_count or 0) > 1
    return {
        "wide": not single_series and several,
        "stat_var_shape_kind": shape_kind,
        "stat_var_item_count": member_count,
        "stat_var_member_count_exact": stat_vars.get("member_count_exact") is not False,
        "entity_roles": _entity_roles(spec),
        "stat_var_served_count": served_count,
        "open_entity_axes": [
            {"column": axis.column, "members": axis.member_count}
            for axis in open_entity_axes_of(resolved)
        ],
    }


def _whole(value: Any) -> int | None:
    """`value` when it is a whole number, `None` otherwise; a JSON `true` is no count."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def graph_envelope(
    envelope: dict[str, Any],
    *,
    documents: Mapping[str, str] | None = None,
    refused: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Map the search resolve envelope to its digest.

    A `catalogue` or `declined` answer carries no parts and digests apart
    (`_answer_kind_digest`). `documents` holds the documentation of the
    sources a catalogue answer names, keyed by ref, and `refused` the refusal
    code of each one the graph refused (`data_mcp.sources.render.named_sources`).

    The envelope carries one part per variable asked, each with its own
    status. The top-level fields read the first part, and the envelope's
    own `status` is the parts' shared value or `mixed`. `parts` reports how
    many parts search returned.

    `choice_points` counts the methodological forks the resolution settled
    by default on the user's behalf: facet axes on the resolved spec whose
    basis is a default or a fallback (anything but `bound`), plus per-series
    facet variation.

    `window`, on the `definite` branch only, and only when either side
    states a usable range or year (`settled_window` has the full read): the settled
    time window as whole years plus which side settled it,
    `{"start": ..., "end": ..., "source": "requested" | "coverage" | "elected"}`.
    `"requested"` is the
    identity's own `requested_window` when its `range` kind names both
    ends outright. Otherwise, when the question gave no time text at all or
    named only one end of an open range ("since 1990"), the years the
    resolver found data across (`_coverage_window`) fill in what's missing,
    `"coverage"`. The resolver has already found data across some span, so
    that is what the planner states rather than guessing. An identity
    naming the most recent observation (`requested_window.kind == "latest"`)
    carries the one year Search elected to serve
    (`resolved.headline.year`) as both ends, `"elected"`. Left out of the
    digest when a `latest` answer's headline states no year and when
    neither side states a usable range at all, in which case the period is
    left to the planner to decide, exactly as when the identity carries no
    window at all.

    `wide`, on the `definite` branch only, is a separate signal from
    `choice_points`: whether the resolved identity mints as more than a
    single series. It is not "every slot unbound" -- that condition is true
    of essentially every ordinary ask (the `when`/source slots are always
    unbound, and a demographic slot is unbound whenever the query did not
    name it), so treating it as wide would mark wide exactly the asks that
    mint as one series. A pinned-arm identity (`shape.kind == "stat_var"`)
    is one series. Any other identity
    is one series when `resolved.stat_vars.served_count` is one: `search`
    states how many StatVars the mint serves once the membership settled,
    so "population of Guatemala" (the family's root, `Count_Person`, serves
    alone) is one series. Every other described-arm identity is wide, a
    membership `search` did not settle (`served_count` null) included. Any
    other identity is wide when `search` states it serves more than one.

    The raw facts a later change to this predicate would need --
    `stat_var_shape_kind`, `stat_var_item_count` (the members `search`
    confirmed, `resolved.stat_vars.member_count`), `entity_roles`,
    `stat_var_served_count` -- ride alongside `wide` in the digest, so reading
    them never needs another trip back into `mcp_client.py`'s raw envelope.

    A `no_data` part maps by its `category`: `unresolved` (or nearest-real
    suggestions present) keeps `no_data` status, with the suggestions as its
    `candidates`. An understood-but-absent result maps to `unsupported`,
    with search's reason as a `no_data` warning.

    `part_digests` keeps every part, the first included, as a short summary
    (`_part_summary`): what was asked, its status, its spec_id or
    candidates, what it resolved to, for a `no_data` part its `category`
    (`unresolved`: search could not read the words, which says nothing of
    what DFO holds; `absent`: it read them and found nothing) and `reason`
    code (with, for `qualifier_not_bound`, the phrases search could not
    apply and the sentence of the match it found without them), and, when
    search states any, its `departures`, each a `code` and
    the `text` saying how the answer differs from what was asked. A
    `definite` part whose window reaches a partly reported or projected run
    carries `held`, a data line each (`_held_lines`). A
    `definite` part binding a named set as its published total carries
    `group_readings`, a sentence each saying so (`_total_readings`). A
    `definite` part whose count Search elected beside others carries
    `counted_as`, with `alternatives` (other counts) and `other_prices`, each
    by its own spec_id (`measure_choice`), and `source_codes`, the publisher
    codes of the family it found, each with its source's label when the part
    binds that source (`data_mcp.search.answer.source_codes`). The top-level fields
    above read the first part only.

    `skills`, on every branch, reads the whole envelope: the skills the
    envelope's `skills` map attaches to any part's specs, as
    `{"id", "description"}` pairs in `common.mcp.skills.ordered_skill_ids`
    order, every one of them. The orchestrator's `search` result shows the
    first five and counts the rest, and each stored reading keeps the ids.
    A resolve that names none gives an empty list.
    """
    return {
        **_decision_digest(envelope, documents or {}, refused or {}),
        "skills": _named_skills(envelope),
    }


def _named_skills(envelope: Mapping[str, Any]) -> list[dict[str, str]]:
    """The envelope's skills as `{"id", "description"}` pairs, most specific first."""
    skills = envelope.get("skills") or {}
    return [
        {
            "id": skill_id,
            "description": " ".join(str(skills[skill_id].get("description") or "").split()),
        }
        for skill_id in ordered_skill_ids(envelope)
    ]


def _decision_digest(
    envelope: dict[str, Any], documents: Mapping[str, str], refused: Mapping[str, str]
) -> dict[str, Any]:
    """`graph_envelope`'s fields: every one but `skills`."""
    kind = str(envelope.get("kind") or "resolution")
    if kind != "resolution":
        return _answer_kind_digest(envelope, kind, documents, refused)
    parts = list(envelope.get("parts") or [])
    count = len(parts) or 1
    digest = _part_digest(envelope, parts[0] if parts else {}, count)
    digest["part_digests"] = [_part_summary(envelope, part) for part in parts]
    return digest


def resolver_digest(
    envelope: dict[str, Any],
    *,
    documents: Mapping[str, str] | None = None,
    refused: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The digest a `harness.tools.search.Resolver` returns for a search envelope.

    `graph_envelope` reduces each spec to its `spec_id`. Each part digest
    also carries a `definite` part's own `spec` block whole as `spec_block`,
    `None` on every other status, and `candidate_blocks`, the block of each
    candidate its digest offers keyed by its spec_id (`_offered_specs`).
    `harness.turn.slots.searches.store_search` stores them, so `fetch` and the
    planner's pins read a part's or a picked candidate's block with no
    second `search` call. Each block a part carries holds the refs each
    of the part's entity rows bound (`harness.plan.search.envelope.bound_refs`), one
    `BoundEntity` per row in row order, under `_bound_refs`, which
    `harness.plan.search.envelope.source_from_spec_block` reads back, so a pin names
    an entity by the refs its own row bound. The
    top-level `spec_block` holds the first part's block the same way. `kind` is what the envelope says
    of itself: a resolution, a catalogue, or a declined question, `resolution`
    when it states none. The skills it names for `get_skill` are
    `graph_envelope`'s own `skills`. `documents` and `refused` pass to `graph_envelope`.
    A block whose part binds no rows keeps the ones its spec states: those a
    wordless resolve copied from the block it was compiled from
    (`harness.pipeline.translation.discovery.resolution.resolve_definition_at`).
    """
    digest = graph_envelope(envelope, documents=documents, refused=refused)
    raw_parts = envelope.get("parts") or []
    raw_part = raw_parts[0] if raw_parts else {}
    digest["spec_block"] = (
        _with_bound_refs(raw_part, raw_part.get("spec"))
        if digest.get("status") == "definite"
        else None
    )
    for part, summary in zip(raw_parts, digest.get("part_digests") or [], strict=False):
        summary["spec_block"] = (
            _with_bound_refs(part, part.get("spec"))
            if summary.get("status") == "definite"
            else None
        )
        summary["candidate_blocks"] = {
            spec["spec_id"]: _with_bound_refs(part, spec)
            for spec in _offered_specs(part)
            if spec.get("spec_id")
        }
    digest["kind"] = envelope.get("kind") or "resolution"
    return digest


def _with_bound_refs(part: Mapping[str, Any], spec: Any) -> Any:
    """`spec`, a block `part` carries, with the part's `bound_refs` rows under `_bound_refs` when it has any."""
    rows = bound_refs(part)
    if not rows or not isinstance(spec, Mapping):
        return spec
    return {**spec, "_bound_refs": [row.model_dump(mode="json") for row in rows]}


def _offered_specs(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The spec blocks `part` offers as its digest's `candidates` (`_part_digest`).

    A `candidates` part offers its `candidates.specs`; a `no_data` part its
    nearest real series (`no_data.nearest_real`), which the orchestrator may
    fetch and the planner pin as it would a candidate. Every other part
    offers none.
    """
    status = part.get("status")
    if status == "candidates":
        return list((part.get("candidates") or {}).get("specs") or [])
    if status == "no_data":
        return list((part.get("no_data") or {}).get("nearest_real") or [])
    return []


def reading_facts(spec: Mapping[str, Any]) -> dict[str, Any]:
    """What a stored search reading holds of a `definite` part's spec block beyond its summary.

    `coverage_kind` is `resolved.coverage.kind` (`exact`, `breadth`,
    `bare`); `requested_window_kind` the identity's `requested_window.kind`
    (`range`, `all`, `latest`); `entity_roles` and `open_entity_axes` as
    `_wide_facts` reads them; `scope` is `resolved.scope_choices` as
    `_scope` reads it, and `planner_axes` the axes the planner's own words
    settled (`harness.plan.search.scope_choices.PLANNER_AXES_BLOCK_KEY`). `entity_groups`
    are the named sets the part's places were asked for as, each holding only
    what a resubmit posts of it (`harness.plan.search.groups.readable_wire_groups`), which a
    later resubmit of the reading, such as a chip's, posts again. Where what one
    posts is not readable they are none, with a warning logged, and
    `entity_groups_unreadable` is true, and that resubmit refuses. `held_back`
    is each run of partial or projected years the read's window reaches and
    the years asked bear on, served or left out, a served run ending where the
    window does (`_held_runs`), as JSON, and is left out when there are none. These are keys
    `harness.cards.records.text.SearchReading.from_part` reads, and the
    orchestrator's search result shows the model none of them. The block's
    per-year counts (`resolved.headline.recent_years`) are left out, since a
    frame's own manifest states what its year holds
    (`common.reading.period_note.period_note`).
    """
    spec = dict(spec)
    resolved = spec.get("resolved") or {}
    requested = _identity(spec).get("requested_window")
    facts = _wide_facts(spec)
    groups = readable_wire_groups(spec)
    coverage = resolved.get("coverage") or {}
    held_back = [run.model_dump(mode="json") for run in _held_runs(spec)]
    return {
        "coverage_kind": coverage.get("kind"),
        "requested_window_kind": requested.get("kind") if isinstance(requested, Mapping) else None,
        "entity_roles": facts["entity_roles"],
        "open_entity_axes": facts["open_entity_axes"],
        "scope": _scope(spec.get("spec_id"), resolved.get("scope_choices")),
        "planner_axes": sorted(planner_axes(spec)),
        "entity_groups": [group.model_dump(mode="json") for group in groups or ()],
        "entity_groups_unreadable": groups is None,
        **({"held_back": held_back} if held_back else {}),
    }


def _scope(spec_id: object, scope: object) -> dict[str, Any] | None:
    """`scope`, a block's `resolved.scope_choices`, as `PartScope` JSON.

    `None` when the block carries none, or carries one this release cannot
    read, which is logged: the reading then stores no scope choices, and
    the search still answers.
    """
    if scope is None:
        return None
    try:
        return PartScope.from_search(scope).model_dump(mode="json")
    except ValidationError as exc:
        logger.warning("scope choices of %s left unread: %s", spec_id, exc)
        return None


def chosen_part(spec: Mapping[str, Any], *, variable: str | None) -> dict[str, Any]:
    """A candidate's spec block, chosen and fetched, as a `_part_summary` entry with `reading_facts`.

    `status` is `chosen`, and `variable` is the text of the part that offered
    it. Window, `wide`, the resolved sentence and the count Search elected
    with the other counts and prices the block offers (`measure_choice`) are
    read from the block the way a `definite` part's are, so a reading of
    another count offers the way back to the count that offered it.
    """
    spec = dict(spec)
    summary: dict[str, Any] = {
        "variable": variable,
        "status": "chosen",
        "spec_id": spec.get("spec_id"),
        "resolved": (spec.get("resolved") or {}).get("rendered_sentence"),
        "wide": _wide_facts(spec)["wide"],
        **reading_facts(spec),
        **measure_choice(spec),
    }
    window = settled_window(spec)
    if window is not None:
        summary["window"] = window
    return summary


def _part_summary(envelope: dict[str, Any], part: dict[str, Any]) -> dict[str, Any]:
    """One search part, as `graph_envelope`'s `part_digests` names it."""
    digest = _part_digest(envelope, part, 1)
    resolved = ((part.get("spec") or {}).get("resolved") or {}).get("rendered_sentence")
    summary = {
        "variable": part.get("variable_text"),
        "status": digest["status"],
        "spec_id": digest["spec_id"],
        "resolved": resolved if digest["status"] == "definite" else None,
        "warnings": digest["warnings"],
        "candidates": [
            {key: candidate[key] for key in ("spec_id", "label", "wide")}
            for candidate in digest["candidates"]
        ],
    }
    if part.get("separate") is True:
        summary["separate"] = True
    for key in ("window", "wide"):
        if key in digest:
            summary[key] = digest[key]
    if digest["status"] in ("definite", "candidates") and (
        mentions := resolved_source_mentions(part)
    ):
        summary["resolved_sources"] = [mention.model_dump(mode="json") for mention in mentions]
    no_data = part.get("no_data") or {}
    entities = ambiguous_entities(part)
    for key in ("category", "reason") if entities else ("category", "reason", "message"):
        if value := no_data.get(key):
            summary[key] = value
    if entities:
        summary["ambiguous_entities"] = entities
    if no_data.get("reason") == "qualifier_not_bound":
        summary.update(_unapplied_phrases(no_data))
    if ambiguous := no_data.get("ambiguous_sources"):
        summary["ambiguous_sources"] = ambiguous
    departures = [
        {"code": str(departure["code"]), "text": str(departure["text"])}
        for departure in part.get("departures") or ()
        if isinstance(departure, Mapping) and departure.get("code") and departure.get("text")
    ]
    if departures:
        summary["departures"] = departures
    if digest["status"] == "definite" and (held := _held_lines(part.get("spec") or {})):
        summary["held"] = held
    if digest["status"] == "definite" and (readings := _total_readings(part.get("spec") or {})):
        summary["group_readings"] = readings
    if digest["status"] == "definite":
        summary.update(measure_choice(part.get("spec") or {}))
        if codes := source_codes(part.get("spec") or {}):
            summary["source_codes"] = codes
    return summary


def _held_lines(spec: Mapping[str, Any]) -> list[str]:
    """One data line (`common.reading.held_note.held_fact_line`) per run `_held_runs`
    keeps, served or left out: the lines data-mcp's Search digest shows."""
    return [held_fact_line(run) for run in _held_runs(spec)]


def _held_runs(spec: Mapping[str, Any]) -> list[HeldBack]:
    """The partial or projected runs the block's coverage states that its window
    reaches (`common.reading.held_note.reached_runs`) and that bear on the years
    the identity's `requested_window` asked (`common.reading.held_note.pertinent`):
    a run outside a closed range asked is left out."""
    coverage = (spec.get("resolved") or {}).get("coverage") or {}
    requested = _identity(dict(spec)).get("requested_window")
    return [run for run in reached_runs(coverage) if pertinent(run, requested)]


def measure_choice(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The count Search elected for `spec` and the other counts and prices it offers, as data.

    `counted_as` is `resolved.measure_label`. `alternatives` holds each
    `resolved.alternative_measures` entry on axis "what" (another count,
    "net disbursements") and `other_prices` each on axis "unit" (the same
    count in other prices, "constant prices"), both as `{spec_id, label}`
    in wire order. An entry missing its spec_id or label is left out, as
    data-mcp's `digest.measure_choice` leaves it out, and so is a list
    left empty. Empty when no alternative remains.
    """
    resolved = spec.get("resolved") or {}
    label = resolved.get("measure_label")
    choice: dict[str, Any] = {}
    for axis, key in (("what", "alternatives"), ("unit", "other_prices")):
        offered = [
            {"spec_id": spec_id, "label": alternative["label"]}
            for alternative in resolved.get("alternative_measures") or ()
            if alternative.get("axis") == axis
            and alternative.get("label")
            and (spec_id := (alternative.get("definition") or {}).get("spec_id"))
        ]
        if offered:
            choice[key] = offered
    if not isinstance(label, str) or not label or not choice:
        return {}
    return {"counted_as": label, **choice}


def _total_readings(spec: Mapping[str, Any]) -> list[str]:
    """A sentence per named set `spec` binds as its published total
    (`harness.plan.search.groups.total_reading`).

    Search states no departure for a set read whole, so this is where the
    reading is said. A set read as its members has search's own
    `group_read_as_members` departure. A block whose sets are not readable
    has none.
    """
    groups = readable_groups(spec) or ()
    entities = (spec.get("resolved") or {}).get("entities") or ()
    labels = {
        str(entity["ref"]): str(entity["label"])
        for entity in entities
        if isinstance(entity, Mapping) and entity.get("ref") and entity.get("label")
    }
    return [text for group in groups if (text := total_reading(group, labels)) is not None]


def _unapplied_phrases(no_data: Mapping[str, Any]) -> dict[str, Any]:
    """A `qualifier_not_bound` refusal's phrases and the match it found without them.

    `unbound_qualifiers` is each phrase's text, in query order, without
    repeats. `flagged_match` is the rendered sentence of the same-variable
    spec search found but would not answer with. Either key is left out
    when the wire carries nothing for it.
    """
    facts: dict[str, Any] = {}
    texts = [
        str(qualifier["text"])
        for qualifier in no_data.get("unbound_qualifiers") or ()
        if isinstance(qualifier, Mapping) and qualifier.get("text")
    ]
    if texts:
        facts["unbound_qualifiers"] = list(dict.fromkeys(texts))
    flagged = no_data.get("flagged_match") or {}
    if sentence := (flagged.get("resolved") or {}).get("rendered_sentence"):
        facts["flagged_match"] = sentence
    return facts


def series_description(spec: Mapping[str, Any]) -> tuple[str, tuple[str, ...]] | None:
    """A spec block's heading and the terms of its byline, from `resolved.sentence_plan`.

    The heading is the text of every `heading` token, without its closing
    full stop: "Total climate-specific financial support provided worldwide,
    2011 to 2022". The byline's terms are its slot tokens' texts, in order:
    ("US dollars", "SDG Global Database"). `None` when the block carries no
    heading tokens.
    """
    plan = (spec.get("resolved") or {}).get("sentence_plan") or ()
    tokens = [token for token in plan if isinstance(token, Mapping)]
    heading = "".join(
        str(token.get("text") or "") for token in tokens if token.get("segment") == "heading"
    ).strip()
    if not heading:
        return None
    byline = tuple(
        text
        for token in tokens
        if token.get("segment") == "byline"
        and token.get("kind") == "slot"
        and (text := str(token.get("text") or "").strip())
    )
    return heading.removesuffix("."), byline


# Where a catalogue answer's reading says to read what DFO holds: the
# orchestrator's `sources` tool.
CATALOGUE_POINTER = "The `sources` tool lists the datasets DFO holds and documents each one."


def _answer_kind_digest(
    envelope: dict[str, Any],
    kind: str,
    documents: Mapping[str, str],
    refused: Mapping[str, str],
) -> dict[str, Any]:
    """The decision inputs for a `catalogue` or `declined` resolve answer.

    Neither carries parts, so nothing routes to a fetch or a plan. A
    `catalogue` answer (the question asked what DFO holds) is an answer, so
    it has no status, and `reading` states it in plain words. When its scope
    names sources, `sources` lists each as `{"ref", "label", "kind"}` with
    what data-mcp read for it from `documents` (`data_mcp.sources.render.named_sources`):
    a dataset's `documentation`, a publisher's `datasets`, `unread: True`, or
    `refused`, the code of a read the graph refused.
    `reading` says DFO holds only what a read confirmed: a dataset whose
    documentation was read and a publisher the catalogue lists datasets under
    (`data_mcp.sources.render.holding_sentence`). It states the unread, refused and
    unlisted ones as unknown, and the publishers as possibly held through
    another publisher. It ends with `CATALOGUE_POINTER`, which names the tool
    for the full documentation, since the summaries name none. A catalogue
    answer naming no source ends `reading` with `CATALOGUE_POINTER` and has no
    `sources`.

    A `declined` answer (out of scope, or a judgement with no data to show)
    is `unsupported`, with one warning stating search's reading in plain
    words, which is what the dead end tells the user. The warning names the
    sources its scope names, and `sources` marks each `unread: True` since
    none was read. `kind`, `reason` and the confirmed country ride along on
    both.
    """
    place = (envelope.get("scope") or {}).get("place") or {}
    label = place.get("label") or place.get("ref")
    named = f" It named {label}." if label else ""
    reason = envelope.get("reason")
    digest: dict[str, Any] = {
        "status": "unsupported",
        "spec_id": None,
        "choice_points": 0,
        "parts": 1,
        "warnings": _search_warnings(envelope, {}),
        "candidates": [],
        "kind": kind,
        "reason": reason,
        "scope_place": label,
        "part_digests": [],
    }
    if kind == "catalogue":
        digest["status"] = None
        shown, rest = named_sources(envelope, documents, refused)
        if not shown:
            digest["reading"] = (
                f"The question asked what data DFO holds.{named} {CATALOGUE_POINTER}"
            )
            return digest
        holding = holding_sentence(shown)
        if holding:
            reading = f"{holding} The question asked {holding_question(shown, rest)}.{named}"
        else:
            asking = holding_question(shown, rest, subject="DFO")
            reading = f"The question asked {asking}.{named}"
        reading += f" {catalogue_tail(shown, rest, pointer=CATALOGUE_POINTER)}"
        digest["reading"] = reading
        digest["sources"] = shown
        return digest
    # A declined answer reads no documentation, so each source it names is unread.
    sources, rest = named_sources(envelope, {})
    names = [name for name in (label, *(s["label"] for s in (*sources, *rest))) if name]
    named = f" It named {', '.join(names)}." if names else ""
    if reason == "out_of_scope":
        message = f"Search read this question as not about data DFO holds.{named}"
    elif reason == "requires_analysis":
        message = f"Search read this question as asking for a judgement and naming no data to show.{named}"
    else:
        message = f"Search answered with kind {kind!r} and resolved no data.{named}"
    digest["warnings"].append({"code": reason or kind, "severity": "warn", "message": message})
    if sources:
        digest["sources"] = sources
    return digest


def _part_digest(envelope: dict[str, Any], part: dict[str, Any], count: int) -> dict[str, Any]:
    """`graph_envelope`'s decision fields for one part of `envelope`."""
    status = str(part.get("status") or envelope.get("status") or "unsupported")
    warnings = _search_warnings(envelope, part)
    if status == "definite":
        spec = part.get("spec") or {}
        facets = (spec.get("resolved") or {}).get("facets") or {}
        choice_points = sum(
            1
            for facet in facets.values()
            if facet.get("selection") == "per_series" or facet.get("basis") != "bound"
        )
        digest = {
            "status": "definite",
            "spec_id": spec.get("spec_id"),
            "choice_points": choice_points,
            "parts": count,
            "warnings": warnings,
            "candidates": [],
            **_wide_facts(spec),
        }
        window = settled_window(spec)
        if window is not None:
            digest["window"] = window
        return digest
    if status == "candidates":
        candidates = _spec_candidates((part.get("candidates") or {}).get("specs") or [])
        return {
            "status": "candidates",
            "spec_id": None,
            "choice_points": len(candidates),
            "parts": count,
            "warnings": warnings,
            "candidates": candidates,
        }
    if status == "no_data":
        no_data = part.get("no_data") or {}
        nearest = no_data.get("nearest_real") or []
        if no_data.get("category") == "unresolved" or nearest:
            return {
                "status": "no_data",
                "spec_id": None,
                "choice_points": 0,
                "parts": count,
                "warnings": warnings,
                "candidates": _spec_candidates(nearest),
            }
        warnings.append(
            {
                "code": NO_DATA_WARNING,
                "severity": "warn",
                "message": str(no_data.get("reason") or "the data is not available"),
            }
        )
        return {
            "status": "unsupported",
            "spec_id": None,
            "choice_points": 0,
            "parts": count,
            "warnings": warnings,
            "candidates": [],
        }
    unsupported = part.get("unsupported") or {}
    if unsupported.get("detail"):
        warnings.append(
            {
                "code": UNSUPPORTED_WARNING,
                "severity": "warn",
                "message": str(unsupported["detail"]),
            }
        )
    return {
        "status": "unsupported",
        "spec_id": None,
        "choice_points": 0,
        "parts": count,
        "warnings": warnings,
        "candidates": [],
    }


__all__ = [
    "CATALOGUE_POINTER",
    "DECLINED_WARNING_CODES",
    "NO_DATA_WARNING",
    "UNSUPPORTED_WARNING",
    "ResolverError",
    "chosen_part",
    "graph_envelope",
    "reading_facts",
    "series_description",
]
