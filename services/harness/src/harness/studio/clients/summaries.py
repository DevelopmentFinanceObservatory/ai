"""The result summaries the executor returns: refusal outcomes, withheld cards, fact summaries, warnings and provenance."""

from __future__ import annotations

import dataclasses
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any

from analysis_mcp.runner.derived import DerivedUnread
from common.apis.derive import derivation_of
from common.apis.errors import ApisCallError
from common.apis.frame_reference import certified_saved_frame, read_saved_frame
from common.apis.held_back import held_back_of
from common.apis.versions import VersionUnread, read_version
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import stored_derivation
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.mcp.refusal import RefusalEnvelope, refusal_code
from common.mcp.warning_audience import ONE_YEAR_MEMBERS
from common.reading.held_note import (
    drawn_window,
    held_period,
    held_runs,
    reaches,
)
from common.reading.periods import period_year
from common.service.call_limit import CallDeadline, current_call_deadline
from data_mcp.upstream.holder import get_client as data_client

from harness.cards.frames.provenance import Lineage, lineage_retrieval_date
from harness.cards.frames.readers import derived_warnings
from harness.cards.rolling.cards import CardWithheld, WindowUnread, axis_window
from harness.pipeline.contracts import (
    REFUSAL_ORIGIN_SERVICE,
    SEVERITY_TO_WIRE,
    HarnessCode,
    float_or_none,
    harness_refusal,
)
from harness.pipeline.surface.retrieved import held_coverage, parse_retrieved
from harness.studio.clients.resolver import (
    LICENCE_NOT_STATED,
    UNKNOWN_SOURCE,
    WINDOW_PENDING_MESSAGE,
    WINDOW_UNKNOWN_MESSAGE,
)
from harness.wire.frames import log_unreadable_card, stored_card_fault

logger = logging.getLogger(__name__)
# The `spec_id` prefix of a frame dfo-apis' version 1 analysis runner computed.
_DERIVED_PREFIX = "ops_"


@dataclasses.dataclass(frozen=True)
class Written:
    """A `write_component` the platform stored, before its card is
    assembled: the result's model vocabulary, its resolved revision, the
    create's write token, the arguments sent and the period members the
    result carries in `_meta` under `PERIOD_META_KEY` (`period_members`).
    `McpExecutor._write` returns it through `_retried` to `__call__` alone,
    which assembles it (`_drawn`)."""

    body: dict[str, Any]
    envelope: dict[str, Any]
    write_token: Any
    args: dict[str, Any]
    period: dict[str, Any] = dataclasses.field(default_factory=dict)


def refusal_of(outcome: Mapping[str, Any] | Written) -> dict[str, Any] | None:
    """The refusal `outcome` states, or `None` for any other outcome."""
    if isinstance(outcome, Written) or outcome.get("outcome") != "refusal":
        return None
    return outcome.get("refusal")


def resolved_frame(envelope: Mapping[str, Any]) -> tuple[str, str] | None:
    """The frame the platform resolved a written card to, the complete pair
    its resolved revision names first (`provenance.inputs[0]`), or `None`."""
    inputs = (envelope.get("provenance") or {}).get("inputs") or []
    return complete_frame({"frame_ref": inputs[0] if inputs else None})


def complete_frame(intent: Any) -> tuple[str, str] | None:
    """The `(spec_id, content_version)` of the frame `intent` names, or `None`
    when it names no frame or not both members, such as a bare `spec_` id
    the platform resolves to a pair itself."""
    frame_ref = intent.get("frame_ref") if isinstance(intent, Mapping) else None
    if not isinstance(frame_ref, Mapping):
        return None
    spec_id, content_version = frame_ref.get("spec_id"), frame_ref.get("content_version")
    if (
        isinstance(spec_id, str)
        and spec_id
        and isinstance(content_version, str)
        and content_version
    ):
        return (spec_id, content_version)
    return None


def served_spec_ids(lineage: Lineage | None) -> list[str]:
    """The spec_id the datasets door serves each retrieval in `lineage`
    under (`ProvenanceInput.served_ref`), once each, so a card drawn from a
    derived frame names the retrievals behind it."""
    served = (member.served_ref["spec_id"] for member in lineage or ())
    return list(dict.fromkeys(spec_id for spec_id in served if spec_id))


def withheld_card(component: dict[str, Any] | None, args: dict[str, Any]) -> dict[str, Any] | None:
    """The refusal for a `write_component` result the platform accepted and the
    harness will not pass on, or `None` when `component` (as
    `McpExecutor._assemble_component` built it, `None` when no manifest is
    linked to its frame) can be.

    A card the harness cannot read is an orphan the platform stored. The frame
    the call emits (`harness.wire.frames.stored_card_fault`, `component.created` for a
    create and `component.revised` for a revise, which `args` name by its
    `component_id`) cannot be built from it. The refusal is a
    `stored_card_unreadable` one that names the card.
    """
    if component is None:
        return {
            "outcome": "refusal",
            "refusal": harness_refusal(
                code=HarnessCode.PROVENANCE_UNAVAILABLE,
                message=(
                    "no source manifest is linked to this frame; withholding the card "
                    "rather than stating a source it cannot support"
                ),
            ),
        }
    # A revise that patches nothing emits no `component.revised`, so it is
    # judged as a create.
    patch = args.get("intent") if args.get("component_id") else None
    fault = stored_card_fault(
        component, revised_by=patch if isinstance(patch, dict) and patch else None
    )
    if fault is None:
        return None
    log_unreadable_card(logger, component, fault, where="write_component")
    refusal = harness_refusal(
        code=HarnessCode.STORED_CARD_UNREADABLE,
        message=(
            f"the platform stored card {component['component_id']} but it fails the "
            "component contract, so it cannot be shown"
        ),
    )
    refusal["component_id"] = component["component_id"]
    return {"outcome": "refusal", "refusal": refusal}


def card_withheld_words(withheld: CardWithheld) -> dict[str, Any]:
    """The refusal of a card the rolling-card rules withheld, in Studio's words. A rule's
    own refusal carries them; a window read that failed (`WindowUnread`) is worded here,
    since its code is the store's or dfo-apis'."""
    if not isinstance(withheld, WindowUnread):
        return withheld.refusal
    pending = withheld.code == "service_unavailable"
    message = WINDOW_PENDING_MESSAGE if pending else WINDOW_UNKNOWN_MESSAGE
    return {**withheld.refusal, "message": message}


def safe_to_repeat(tool: str, refusal: dict[str, Any]) -> bool:
    """Whether a refused `tool` call may be made again.

    `write_component` mints a fresh write token per call, so repeating it after
    a refusal the platform may have committed (`transient_unavailable`, any
    other retryable code) can store a second draft. Only the row budget's
    refusal, whose `fix` carries `rows_requested`, is raised before any write.
    Reads and idempotent mints repeat freely.
    """
    if tool != "write_component":
        return True
    fix = refusal.get("fix")
    return isinstance(fix, dict) and "rows_requested" in fix


def envelope_title(envelope: dict[str, Any]) -> str | None:
    """The resolved component's title text, or `None` for a member that
    carries no title (a note, a source card)."""
    title = envelope["component"].get("title")
    return title.get("text") if isinstance(title, dict) else None


def requested_spec(args: Mapping[str, Any]) -> str | None:
    """The spec_id a `get_data` call's `args` ask for, `None` when they name none."""
    spec_id = args.get("spec_id")
    return spec_id if isinstance(spec_id, str) and spec_id else None


def refusal_outcome(
    structured: dict[str, Any] | None, *, fallback_text: str = "", advice: str | None = None
) -> dict[str, Any]:
    """A service refusal as the executor's `{"outcome": "refusal", ...}`.

    `origin` is `"service"`, since an MCP service minted the refusal. The
    two refusals this module builds itself (`unknown_tool`, and
    `provenance_unavailable` after the platform accepted a write) carry
    `"harness"`, so a consumer can tell who declined. `advice` is display
    text beside the fix (`presentation_refusal_outcome`). The payload's own
    fields are read by `_outcome_fields`.
    """
    code, retry_mode, fix, message, retry_after_s = _outcome_fields(structured)
    refusal: dict[str, Any] = {
        "code": code,
        "retry_mode": retry_mode,
        "origin": REFUSAL_ORIGIN_SERVICE,
        "fix": fix,
        "advice": advice,
        # fastmcp's own arg-validation errors carry NO structured content;
        # without the raw text the replanner redrafts blind.
        "message": str(message or fallback_text),
    }
    # Read by `McpExecutor.__call__`'s retry wait, which ignores an unusable value.
    if retry_after_s is not None:
        refusal["retry_after_s"] = retry_after_s
    return {"outcome": "refusal", "refusal": refusal}


# A service refusal's code, retry mode, fix, message and wait, as `refusal_outcome`
# reads them.
type _OutcomeFields = tuple[str, str, Any, object, object]


def _outcome_fields(structured: dict[str, Any] | None) -> _OutcomeFields:
    """The code, retry mode, fix, message and wait of `structured`: field for field
    for a `RefusalEnvelope`, and as `_tolerant_outcome_fields` reads any other payload."""
    envelope = RefusalEnvelope.read(structured)
    if envelope is None:
        return _tolerant_outcome_fields(structured)
    return (
        str(envelope.code),
        envelope.retry_mode.value,
        envelope.fix,
        envelope.message,
        envelope.retry_after_s,
    )


def _tolerant_outcome_fields(structured: dict[str, Any] | None) -> _OutcomeFields:
    """`_outcome_fields` of a payload of any shape: a missing code is `unspecified`, a
    missing retry mode `do_not_retry`, and a fix that is not a dict `None`."""
    body = structured or {}
    fix = body.get("fix")
    return (
        refusal_code(body) or HarnessCode.UNSPECIFIED.value,
        str(body.get("retry_mode") or "do_not_retry"),
        # The graph merges a mapping fix into retried args.
        fix if isinstance(fix, dict) else None,
        body.get("message"),
        body.get("retry_after_s"),
    )


def presentation_refusal_outcome(
    structured: dict[str, Any] | None, meta: dict[str, Any] | None, *, fallback_text: str
) -> dict[str, Any]:
    """A presentation-mcp refusal as `refusal_outcome` states it.

    presentation-mcp's `_meta` carries the refusal as the assembler gave it,
    beside its code: `detail`, display-text `advice` such as the values the
    platform would accept as `label (ref)` and the violated constraint id,
    and `values`, the mapping fix a retry can use. The refusal's `message` is
    the detail, its `advice` the text and its `fix` the values, or `None`
    when there are none. A refusal that names the limit it crossed, such as
    `resource_exhausted` with `MAX_TABLE_ROWS`, carries it as `limit_name`. A
    refusal with a ceiling (kind, cap and, when known, count) carries it as `ceiling`.
    A refusal whose envelope points into the call's arguments carries that JSON
    Pointer as `pointer`, beside the fix, which a retry merges into its arguments.
    The envelope in `structured` writes the advice into its message and a
    `request_invalid` fix as the arguments to correct.
    """
    body = structured or {}
    parts = (meta or {}).get(REFUSAL_META_KEY) or {}
    detail, advice, values = parts.get("detail"), parts.get("advice"), parts.get("values")
    outcome = refusal_outcome(
        {
            **body,
            "message": detail if isinstance(detail, str) else body.get("message"),
            "fix": values if isinstance(values, dict) else None,
        },
        fallback_text=fallback_text,
        advice=advice if isinstance(advice, str) else None,
    )
    if isinstance(limit_name := parts.get("limit_name"), str):
        outcome["refusal"]["limit_name"] = limit_name
    if isinstance(ceiling := parts.get("ceiling"), dict):
        outcome["refusal"]["ceiling"] = ceiling
    fix = body.get("fix")
    if isinstance(fix, dict) and isinstance(pointer := fix.get("pointer"), str):
        outcome["refusal"]["pointer"] = pointer
    return outcome


def _first_line(text: str, *, limit: int = 160) -> str | None:
    line = text.strip().splitlines()[0].strip() if text.strip() else ""
    if not line:
        return None
    return line if len(line) <= limit else line[: limit - 1] + "\u2026"


def retrieval_summary(structured_content: Mapping[str, Any]) -> str | None:
    """A one-line human result for the Activity feed ("64 observations,
    1960\u20132023 \u00b7 World Development Indicators"), read off the version a
    `get_data` result read: its coverage's rows and years, its cited sources
    (`Retrieved.citation_text`) and its series count, with no model involved. `None`
    for a version that states none of them.

    Raises:
        RetrievedError: If `structured_content` is not a version result.
    """
    retrieved = parse_retrieved(structured_content)
    coverage = retrieved.version.coverage
    start, end = coverage.start, coverage.end
    citation_text = retrieved.citation_text
    series_count = retrieved.version.series_total

    extent = []
    if rows := coverage.rows:
        extent.append(f"{rows} observations")
    if start is not None and end is not None:
        extent.append(str(start) if start == end else f"{start}\u2013{end}")
    parts = [", ".join(extent)] if extent else []
    if citation_text:
        parts.append(str(citation_text))
    if series_count and series_count > 1:
        parts.append(f"{series_count} series")
    return _first_line(" \u00b7 ".join(parts)) if parts else None


def result_text(result: Any) -> str:
    """Plain text of a tool result's content blocks, for refusal fallback."""
    return " ".join(
        text for block in (result.content or []) if (text := getattr(block, "text", ""))
    )


def wire_fact_summary(
    platform_facts: dict[str, Any],
    *,
    component: dict[str, Any],
    component_id: str,
    revision: int,
    manifest: dict[str, Any] | None,
    indicator_count: int,
) -> dict[str, Any]:
    """The wire fact summary. `indicator_count` is the frame's StatVar count,
    which the label states. Each series carries
    the periods of its first and last values, read from the drawn points:
    a series with gaps starts or ends inside the window. `series_truncated`
    states how many of the card's series the platform's list holds when it
    stopped at its series cap (`series_cut` counts the series left out).
    `unit` is the platform's, forwarded as it is: the unit slot of the card's
    payload."""
    platform_ids = Counter(entry.get("id") for entry in platform_facts.get("series") or [])
    periods = {
        series_id: dated
        for series_id, dated in _endpoint_periods(component).items()
        if platform_ids[series_id] == 1
    }
    series = [
        {
            "id": str(entry.get("id", "")),
            "label": str(entry.get("label") or entry.get("id", "")),
            "point_count": int(entry.get("point_count") or 0),
            "coordinates": {
                key: value
                for key, value in (entry.get("coordinates") or {}).items()
                if isinstance(value, str)
            },
            "first": float_or_none(entry.get("first_value")),
            "last": float_or_none(entry.get("last_value")),
            **periods.get(str(entry.get("id", "")), {}),
        }
        for entry in platform_facts.get("series") or []
    ]
    citation = (manifest or {}).get("citation") or {}
    source_label = citation.get("text") or _platform_source(platform_facts) or UNKNOWN_SOURCE
    total = max(indicator_count, 1)
    summary: dict[str, Any] = {
        "component_id": component_id,
        "revision": revision,
        "series": series,
        "attribution": {
            "label": f"{source_label} · {total} indicator(s)",
            "source_count": max(len(citation.get("sources") or []), 1),
            "indicator_count": total,
        },
    }
    if cut := int(platform_facts.get("series_cut") or 0):
        summary["series_truncated"] = {"showing": len(series), "total": len(series) + cut}
    window = platform_facts.get("window") or axis_window(component)
    if window.get("start") and window.get("end"):
        summary["window"] = {"start": str(window["start"]), "end": str(window["end"])}
    if (unit := platform_facts.get("unit")) is not None:
        summary["unit"] = unit
    if defaults := platform_facts.get("defaults"):
        summary["defaults"] = [
            {"pointer": str(entry["pointer"]), "detail": str(entry["detail"])} for entry in defaults
        ]
    return summary


def _endpoint_periods(component: dict[str, Any]) -> dict[str, dict[str, str]]:
    """`{first_period, last_period}` for each drawn series, by id: the
    periods of its first and last observed points, chosen as the platform
    chooses the points its `first_value` and `last_value` come from (a point
    holding a `value`; one marked missing holds none). Only these two
    periods leave the points, never the values between. An endpoint without
    a period gets none, and a series whose id is missing or repeated gets
    nothing, so a period is never attached to another value. Stat cards and
    tables draw no `series` and get nothing."""
    drawn_series = component.get("series") or []
    ids = Counter(drawn.get("id") for drawn in drawn_series)
    periods: dict[str, dict[str, str]] = {}
    for drawn in drawn_series:
        series_id = drawn.get("id")
        if not isinstance(series_id, str) or not series_id or ids[series_id] != 1:
            continue
        observed = [point for point in drawn.get("points") or [] if "value" in point]
        if not observed:
            continue
        endpoints = {
            key: str(point["period"])
            for key, point in (("first_period", observed[0]), ("last_period", observed[-1]))
            if point.get("period") is not None
        }
        if endpoints:
            periods[series_id] = endpoints
    return periods


def _platform_source(platform_facts: dict[str, Any]) -> str | None:
    for entry in platform_facts.get("series") or []:
        source = (entry.get("coordinates") or {}).get("provenance")
        if isinstance(source, str) and source:
            return source
    return None


def envelope_partial_period(envelope: Mapping[str, Any]) -> bool:
    """Whether the resolved revision `envelope` states that a row its card draws
    lies in a period its source marked partial.

    dfo-apis states it on a card without a description as
    `provenance.freshness.partial_period`, and on a card with one as a
    non-empty `description.freshness.partial_periods`. A payload stating
    neither reads false.
    """
    freshness = (envelope.get("provenance") or {}).get("freshness") or {}
    if freshness.get("partial_period") is True:
        return True
    described = ((envelope.get("description") or {}).get("freshness") or {}).get("partial_periods")
    return bool(described)


def _held_periods(lineage: Lineage, *, drawn: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The partial and projected runs the versions of `lineage` state that
    the card reaches, as wire `HeldPeriod` dicts.

    Each retrieval's runs are read from its own version's coverage
    (`harness.pipeline.surface.retrieved.held_coverage`,
    `common.reading.held_note.held_runs`), so a served run ends where that
    version's years end. A run the card does not reach
    (`common.reading.held_note.reaches`, against `drawn`, the window the card draws
    as `{start, end}` period labels) is dropped, and a drawn (`served`) run
    is cut to the years of `drawn`. A card stating no window end reads the
    span of its versions' years instead (`common.reading.held_note.drawn_window`).
    The reply reads the runs the turn's card entry keeps, each from its own
    first year (`harness.turn.conversation.digest.card_runs`).
    """
    manifests = [{"coverage": held_coverage(member.manifest)} for member in lineage]
    drawn = drawn_window(drawn, manifests)
    first, last = period_year(drawn.get("start")), period_year(drawn.get("end"))
    held: list[dict[str, Any]] = []
    for fact in held_runs(manifests):
        period = held_period(fact)
        if not reaches(period, drawn=drawn):
            continue
        start_year, end_year = period_year(fact.start), period_year(fact.end)
        if fact.served and first is not None and start_year is not None and start_year < first:
            period["start"] = str(first)
        if fact.served and last is not None and end_year is not None and end_year > last:
            period["end"] = str(last)
        held.append(period)
    return held


def _data_through(manifest: Mapping[str, Any], lineage: Lineage) -> str:
    """The latest reported year of the frame: the year before the earliest
    projected run a retrieval of `lineage` serves (its version's
    `coverage.held_back_runs`, `harness.pipeline.surface.retrieved.held_coverage`),
    at most the window's end, else the window's end. A card drawing projected
    years only, such as 2028 to 2030 of a served 2026 to 2030 run, states
    2025, a year its rows do not hold, as its label "Reported to 2025 ·
    projected 2026 to 2030" reads.

    The window's end is `manifest`'s `coverage.window.end_year`, the earliest last
    year the lineage's versions cover (`merged_manifest`). A version's last year is
    the last year its rows hold, and the rows a read holds back are cut before that
    count, so a partial or projected run left out does not extend it."""
    window_end = str(((manifest.get("coverage") or {}).get("window") or {}).get("end_year") or "")
    firsts = [
        run.start_year
        for member in lineage
        for run in held_back_of(held_coverage(member.manifest))
        if run.served and run.kind == "projected"
    ]
    if not firsts:
        return window_end
    last_actual = min(firsts) - 1
    window_year = period_year(window_end)
    return str(min(last_actual, window_year) if window_year is not None else last_actual)


@dataclasses.dataclass(frozen=True, kw_only=True)
class CalculatedFrame:
    """What dfo-apis states of a calculated frame: its warnings, and the day of the oldest
    stored data under it (`data_date`), `None` where it states none."""

    warnings: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    data_date: date | None = None


async def calculated_frame(frame_ref: Mapping[str, Any]) -> CalculatedFrame:
    """What dfo-apis states of the calculated frame `frame_ref`, one read per card. Its
    `data_date` is the `data_built_at` that the version of a derived `/v2` dataset states,
    and its warnings are those the version states with a `detail`, both from the trace the
    store keeps with its frame (`common.materialisation.stores.holder.stored_derivation`),
    or the exact certified version facts of a saved calculation. With the v2 graph disabled,
    an `ops_` frame uses its original manifest. Empty for a retrieval's frame or a
    pair that is not complete.

    A failed read logs the frame at WARNING and leaves the card to render
    with its retrievals' warnings and those the step that produced the frame
    raised (`harness.cards.frames.provenance.ProvenanceStore.warnings`).
    """
    spec_id, content_version = frame_ref.get("spec_id"), frame_ref.get("content_version")
    if not (isinstance(spec_id, str) and isinstance(content_version, str) and content_version):
        return CalculatedFrame()
    if not spec_id.startswith(_DERIVED_PREFIX):
        derivation = await stored_derivation(spec_id, content_version, logger=logger)
        return _calculation_facts(derivation)
    ref = FrameRef(spec_id=spec_id, content_version=content_version)
    client = data_client()
    if client.api_readers.native:
        try:
            canonical = certified_saved_frame(spec_id, content_version)
            if canonical is None:
                canonical = await read_saved_frame(client, ref)
            derivation = await stored_derivation(
                canonical.spec_id, canonical.content_version, logger=logger
            )
            if not derivation:
                facts = await read_version(
                    client,
                    canonical.spec_id,
                    canonical.content_version,
                    deadline=current_call_deadline() or CallDeadline.after(client.read_timeout_s),
                    allow_redirect=False,
                )
                derivation = derivation_of(facts) or {}
            return _calculation_facts(derivation)
        except (ApisCallError, VersionUnread) as exc:
            logger.warning(
                "the version facts for saved frame %s/%s were not read: %s",
                spec_id,
                content_version,
                exc,
            )
            return CalculatedFrame()
    try:
        return CalculatedFrame(warnings=await derived_warnings(ref))
    except DerivedUnread as exc:
        logger.warning(
            "card over derived frame spec_id=%r content_version=%r states no frame "
            "warnings: its derived manifest was not read (%s): %s",
            spec_id,
            content_version,
            exc.code,
            exc.detail,
        )
        return CalculatedFrame()


def _calculation_facts(derivation: Mapping[str, Any]) -> CalculatedFrame:
    built = derivation.get("data_built_at")
    return CalculatedFrame(
        warnings=[
            {**warning, "message": warning["detail"]}
            for warning in derivation.get("warnings") or ()
            if warning.get("detail")
        ],
        data_date=None if built is None else datetime.fromisoformat(built).date(),
    )


def _key(warning: Mapping[str, Any]) -> tuple[str, str]:
    """The code and message of a warning as a manifest or a step states it. One code can state
    several things, as `members_left_out` does for each reason a member is left out."""
    return str(warning.get("code", "unspecified")), str(warning.get("message", ""))


def _wire_warnings(
    manifest: Mapping[str, Any], frame_warnings: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The card's wire warnings: every warning of `manifest`, the retrievals',
    then each of `frame_warnings` none of those states, each code and message once. The
    one that a change rests on members with a figure in one year alone
    (`ONE_YEAR_MEMBERS`) comes before them all, since it is read beside the figure."""
    stated = list(manifest.get("warnings") or [])
    held = {_key(warning) for warning in stated}
    for warning in frame_warnings:
        if (key := _key(warning)) not in held:
            held.add(key)
            stated.append(warning)
    stated.sort(key=lambda warning: warning.get("code") != ONE_YEAR_MEMBERS)
    return [
        {
            "code": str(warning.get("code", "unspecified")),
            "severity": SEVERITY_TO_WIRE.get(str(warning.get("severity", "")), "warn"),
            "message": str(warning.get("message", "")),
            **({"spec_id": str(warning["spec_id"])} if warning.get("spec_id") else {}),
        }
        for warning in stated
    ]


def wire_provenance(
    *,
    frame_ref: dict[str, Any],
    lineage: Lineage,
    manifest: dict[str, Any],
    platform_facts: dict[str, Any],
    partial_period: bool = False,
    drawn: Mapping[str, Any] | None = None,
    frame_warnings: Sequence[Mapping[str, Any]] = (),
    data_date: date | None = None,
) -> dict[str, Any]:
    """Wire provenance built from the version results linked to `frame_ref`.

    `lineage` is never empty and `manifest` is `merged_manifest(lineage)`.
    `_assemble_component` calls this only for a frame that has a lineage,
    since a card that states a source it does not have is worse than no card.

    A frame resting on one retrieval lists itself as the one input. A frame
    resting on several lists itself first, then each retrieval it rests on.
    `last_refreshed` is the date of the oldest data the card rests on: `data_date`, which
    dfo-apis states for a calculated frame (`CalculatedFrame.data_date`), else that of the
    retrievals (`lineage_retrieval_date`), and empty where neither is known.

    `sources` and `citation` are the cited sources and citation text of the versions
    the lineage read (`merged_manifest`). Each source's `licence` is the licence its
    version's citation states, or `LICENCE_NOT_STATED` when it states none.

    A retrieval, the card's own frame among them, is listed under
    `ProvenanceInput.served_ref`, the pair the datasets door serves, while the
    lineage stays keyed by its frame key.

    `freshness` describes the periods the card draws. `partial_period` is
    true when the card's own resolved revision states a partial period
    (`envelope_partial_period`) or a partial period the card draws is held
    in `held`. `held` lists the partial and projected runs each retrieval's
    version states (`_held_periods`), the drawn ones cut to `drawn`, the
    window the card draws; `data_through` is the latest reported year of the
    frame (`_data_through`).

    `warnings` are the retrievals' (`manifest`'s), then each warning of
    `frame_warnings`, the derived frame's own, whose code they do not hold
    (`_wire_warnings`).

    Raises:
        RetrievedError: If a member's manifest is not a version result.
    """
    now = datetime.now(UTC)
    served = {(member.spec_id, member.content_version): member.served_ref for member in lineage}
    own = served.get((frame_ref.get("spec_id"), frame_ref.get("content_version")), frame_ref)
    inputs: list[dict[str, Any]] = (
        [own]
        if own.get("spec_id") and own.get("content_version")
        else [{"spec_id": "unknown", "content_version": "unknown"}]
    )
    if len(lineage) > 1:
        for member_ref in served.values():
            if member_ref["spec_id"] and member_ref["content_version"] and member_ref not in inputs:
                inputs.append(member_ref)
    citation = manifest.get("citation") or {}
    held = _held_periods(lineage, drawn=drawn or {})
    refreshed = data_date or lineage_retrieval_date(lineage)
    return {
        "inputs": inputs,
        "sources": [
            {
                "id": str(source.get("ref") or source.get("label") or "unknown"),
                "name": str(source.get("label") or source.get("ref") or "unknown"),
                "licence": str(source.get("license") or "").strip() or LICENCE_NOT_STATED,
            }
            for source in citation.get("sources") or [{}]
        ],
        "freshness": {
            "data_through": _data_through(manifest, lineage),
            "last_refreshed": "" if refreshed is None else refreshed.isoformat(),
            "partial_period": partial_period
            or any(entry["served"] and entry["status"] == "partial" for entry in held),
            "held": held,
        },
        "warnings": _wire_warnings(manifest, frame_warnings),
        "generated_at": now.isoformat(),
        "citation": str(citation.get("text") or "unknown"),
    }
