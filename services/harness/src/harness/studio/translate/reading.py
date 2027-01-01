"""The details of the agent's tool calls and of the reading line."""

from __future__ import annotations

from typing import Any

from harness.studio.translate.details import (
    LINE_DETAIL_CAP,
    LOOKING_AT_DATA,
    charts_detail,
    charts_outcome,
    cut_at_word,
    explain_detail,
    facts,
    listed_charts,
    search_detail,
    searched_for,
    sources_detail,
    year_span,
)
from harness.studio.translate.recording import ExecutorRecord, RecordingSurface
from harness.studio.translate.retries import RetryLedger
from harness.turn.conversation.state import ConversationState
from harness.wire.frames import StepStatus


def call_detail(name: str, args: dict[str, Any], *, retries: RetryLedger, calls: int) -> str | None:
    if name == "search":
        searched = searched_for(args)
        if not searched:
            return None
        return cut_at_word(searched, LINE_DETAIL_CAP)
    if name == "make_charts":
        listed = listed_charts(args)
        again = bool(listed) and bool(retries.redraws(listed, calls))
        return charts_detail(args, again=again)
    return None


def call_outcome(
    name: str, args: dict[str, Any], answer: dict[str, Any]
) -> tuple[StepStatus, str | None]:
    if name == "search":
        return StepStatus.COMPLETE, search_detail(searched_for(args), answer)
    if name == "fetch":
        return StepStatus.COMPLETE, facts(answer.get("summary"))
    if name == "make_charts":
        return charts_outcome(args, answer)
    if name == "explain_dfo":
        return StepStatus.COMPLETE, explain_detail(answer)
    if name == "sources":
        return StepStatus.COMPLETE, sources_detail(answer)
    return StepStatus.COMPLETE, None


def looking_at(
    conversation: ConversationState,
    fetched: list[tuple[dict[str, Any], dict[str, Any], bool]],
    records: list[ExecutorRecord],
    *,
    surface_recorder: RecordingSurface | None,
) -> tuple[str, str | None]:
    """The line and detail for a batch of fetches. One fetch names its measure and the years its
    data covers.
    """
    if len(fetched) == 1:
        args, answer, failed = fetched[0]
        measure = None if failed else measure_of(conversation, args.get("spec_id"))
        if measure is None:
            return LOOKING_AT_DATA, None
        years = _fetched_years(records, surface_recorder=surface_recorder).get(
            str(args.get("spec_id"))
        )
        label = f"Looking at {measure}, {years}" if years else f"Looking at {measure}"
        summary = answer.get("summary")
        return label, str(summary) if summary else None
    lines = []
    for args, answer, failed in fetched:
        if failed:
            continue
        pieces = (measure_of(conversation, args.get("spec_id")), answer.get("summary"))
        lines.append(": ".join(str(piece) for piece in pieces if piece))
    return LOOKING_AT_DATA, "; ".join(line for line in lines if line) or None


def _fetched_years(
    records: list[ExecutorRecord], *, surface_recorder: RecordingSurface | None
) -> dict[str, str]:
    """The years each retrieval covers, such as 2000-2023, by `spec_id`. Empty with no surface
    recorder to read manifests through.
    """
    if surface_recorder is None:
        return {}
    years: dict[str, str] = {}
    for record in records:
        if (
            record.tool != "get_data"
            or record.step_id is not None
            or record.result.get("outcome") != "ok"
        ):
            continue
        for ref in record.result.get("frame_refs") or []:
            manifest = surface_recorder.retrieval_manifest(frame_ref=ref) or {}
            window = (manifest.get("coverage") or {}).get("window") or {}
            start, end = window.get("start_year"), window.get("end_year")
            if isinstance(start, int) and isinstance(end, int):
                years[str(record.args.get("spec_id"))] = year_span(start, end)
    return years


def measure_of(conversation: ConversationState, spec_id: Any) -> str | None:
    """The measure a search returned `spec_id` for, in the question's words, newest first. `None`
    where those words are themselves a dataset id, as for a dataset brought from Search by its
    id.
    """
    turns = [conversation.turn.readings] + [
        turn.get("readings") or [] for turn in reversed(conversation.turns)
    ]
    held = {
        offered
        for readings in turns
        for reading in readings
        for offered in _offered(reading)
        if offered is not None
    }
    for readings in turns:
        for reading in reversed(readings):
            text = reading.get("text")
            if spec_id in _offered(reading) and text and text not in held:
                return str(text)
    return None


def _offered(reading: dict[str, Any]) -> list[Any]:
    return [reading.get("spec_id")] + [
        candidate.get("spec_id") for candidate in reading.get("candidates") or []
    ]
