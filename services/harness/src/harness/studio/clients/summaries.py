"""The result summaries the executor returns."""

from __future__ import annotations

import dataclasses
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any

from common.apis.derive import PARTY_TOTALS_LEFT_OUT, derivation_of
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
_DERIVED_PREFIX = "ops_"


@dataclasses.dataclass(frozen=True)
class Written:
    """A `write_component` the platform stored, before its card is assembled."""

    body: dict[str, Any]
    envelope: dict[str, Any]
    write_token: Any
    args: dict[str, Any]
    period: dict[str, Any] = dataclasses.field(default_factory=dict)


def refusal_of(outcome: Mapping[str, Any] | Written) -> dict[str, Any] | None:
    if isinstance(outcome, Written) or outcome.get("outcome") != "refusal":
        return None
    return outcome.get("refusal")


def resolved_frame(envelope: Mapping[str, Any]) -> tuple[str, str] | None:
    """The complete pair the resolved revision names first, or `None`."""
    inputs = (envelope.get("provenance") or {}).get("inputs") or []
    return complete_frame({"frame_ref": inputs[0] if inputs else None})


def complete_frame(intent: Any) -> tuple[str, str] | None:
    """`None` when `intent` names no frame or not both members, as a bare `spec_` id."""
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
    """The `spec_id` each retrieval is served under, once each."""
    served = (member.served_ref["spec_id"] for member in lineage or ())
    return list(dict.fromkeys(spec_id for spec_id in served if spec_id))


def withheld_card(component: dict[str, Any] | None, args: dict[str, Any]) -> dict[str, Any] | None:
    """The refusal for a card the platform accepted and the harness will not pass on, or `None`.
    `component` is `None` when no manifest is linked to its frame. Such a card is an orphan the
    platform stored, so the refusal names it.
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
    # A revise that patches nothing emits no `component.revised`, so it is judged as a create.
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
    """A window read that failed is worded here, since its code is the store's or dfo-apis'."""
    if not isinstance(withheld, WindowUnread):
        return withheld.refusal
    pending = withheld.code == "service_unavailable"
    message = WINDOW_PENDING_MESSAGE if pending else WINDOW_UNKNOWN_MESSAGE
    return {**withheld.refusal, "message": message}


def safe_to_repeat(tool: str, refusal: dict[str, Any]) -> bool:
    """Whether a refused `tool` call may be made again. `write_component` mints a fresh token per
    call, so a repeat can store a second draft. Only the row budget's refusal, whose `fix` has
    `rows_requested`, is raised before any write.
    """
    if tool != "write_component":
        return True
    fix = refusal.get("fix")
    return isinstance(fix, dict) and "rows_requested" in fix


def envelope_title(envelope: dict[str, Any]) -> str | None:
    """`None` for a component with no title, such as a note."""
    title = envelope["component"].get("title")
    return title.get("text") if isinstance(title, dict) else None


def requested_spec(args: Mapping[str, Any]) -> str | None:
    spec_id = args.get("spec_id")
    return spec_id if isinstance(spec_id, str) and spec_id else None


def refusal_outcome(
    structured: dict[str, Any] | None, *, fallback_text: str = "", advice: str | None = None
) -> dict[str, Any]:
    """A service refusal, its `origin` `"service"` so a consumer can tell it from one the harness
    built.
    """
    code, retry_mode, fix, message, retry_after_s = _outcome_fields(structured)
    refusal: dict[str, Any] = {
        "code": code,
        "retry_mode": retry_mode,
        "origin": REFUSAL_ORIGIN_SERVICE,
        "fix": fix,
        "advice": advice,
        # fastmcp's argument-validation errors have no structured content, and without the raw text
        # the replanner redrafts blind.
        "message": str(message or fallback_text),
    }
    if retry_after_s is not None:
        refusal["retry_after_s"] = retry_after_s
    return {"outcome": "refusal", "refusal": refusal}


# Code, retry mode, fix, message and wait.
type _OutcomeFields = tuple[str, str, Any, object, object]


def _outcome_fields(structured: dict[str, Any] | None) -> _OutcomeFields:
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
    """The message, advice and fix come from `_meta`, where they are apart, since the envelope in
    `structured` writes the advice into its message. A `pointer` stays beside the fix, which a
    retry merges into its arguments.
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
    (`Retrieved.citation_text`), its series count and how many group totals it leaves out,
    which a reply can state, with no model involved. `None`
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
    if left_out := structured_content["version"].get(PARTY_TOTALS_LEFT_OUT):
        totals = "group total" if len(left_out) == 1 else "group totals"
        parts.append(f"{len(left_out)} {totals} left out")
    return _first_line(" \u00b7 ".join(parts)) if parts else None


def result_text(result: Any) -> str:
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
    """`indicator_count` is the frame's `StatVar` count. Each series gets the periods of its first
    and last values, since one with gaps starts or ends inside the window.
    """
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
    """`{first_period, last_period}` for each drawn series, by id. Only these periods leave the
    points, never the values between. A series whose id is missing or repeated gets nothing, so a
    period is never attached to another value.
    """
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
    """Whether the card draws a row in a partial period. dfo-apis states it under
    `provenance.freshness` on a card without a description and under `description.freshness` on
    one with it.
    """
    freshness = (envelope.get("provenance") or {}).get("freshness") or {}
    if freshness.get("partial_period") is True:
        return True
    described = ((envelope.get("description") or {}).get("freshness") or {}).get("partial_periods")
    return bool(described)


def _held_periods(lineage: Lineage, *, drawn: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The partial and projected runs the card reaches, as wire `HeldPeriod` dicts. A run outside
    `drawn`, the card's window, is dropped and a served run is cut to it. A card stating no
    window end reads the span of its versions' years instead.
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
    """The latest reported year of the frame: the year before the earliest projected run served, at
    most the window's end. A card drawing only 2028 to 2030 of a 2026 to 2030 run states 2025.

    The window's end is the earliest last year of the lineage's versions, and a run left out does
    not extend it.
    """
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
    """`data_date` is the day of the oldest stored data under it."""

    warnings: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    data_date: date | None = None


async def calculated_frame(frame_ref: Mapping[str, Any]) -> CalculatedFrame:
    """What dfo-apis states of the calculated frame, empty for a retrieval's. A failed read is
    logged and leaves the card its other warnings. With the v2 graph disabled, an `ops_` frame
    uses its original manifest.
    """
    spec_id, content_version = frame_ref.get("spec_id"), frame_ref.get("content_version")
    if not (isinstance(spec_id, str) and isinstance(content_version, str) and content_version):
        return CalculatedFrame()
    if not spec_id.startswith(_DERIVED_PREFIX):
        derivation = await stored_derivation(spec_id, content_version, logger=logger)
        return _calculation_facts(derivation)
    ref = FrameRef(spec_id=spec_id, content_version=content_version)
    client = data_client()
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
    """One code can state several things, as `members_left_out` does, so a warning is keyed by its
    message too.
    """
    return str(warning.get("code", "unspecified")), str(warning.get("message", ""))


def _wire_warnings(
    manifest: Mapping[str, Any], frame_warnings: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """`ONE_YEAR_MEMBERS` comes first, since it is read beside the figure."""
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
    """Wire provenance for a card on `frame_ref`. `lineage` must not be empty.

    A retrieval is listed under `served_ref`, the pair the datasets door serves, while the lineage
    stays keyed by its frame key. `last_refreshed` is the date of the oldest data the card rests on.
    `drawn` is the window to which served runs are cut.

    Raises `RetrievedError` if a member's manifest is not a version result.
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
