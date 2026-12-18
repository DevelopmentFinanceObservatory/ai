"""Lossless translation of catalogue charts to the native component contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx2
from common.apis.components import COMPONENT_ID, DATASET_ID, VERSION_ID, chart_projection

from presentation_mcp.assembler.errors import PlatformError

CHART_KINDS = {
    "line_chart": "line",
    "bar_chart": "bar",
    "table": "table",
    "stat_card": "key_number",
}


def chart_create(intent: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build the v2 request when the source has a representable dataset and version."""
    kind = intent.get("type")
    frame = intent.get("frame_ref")
    if (
        kind == "note_narration"
        and len(intent) == 2
        and isinstance(text := intent.get("text"), str)
    ):
        return {"kind": "note", "text": text}
    if not isinstance(kind, str) or not isinstance(frame, Mapping):
        return None
    if kind not in CHART_KINDS and not (kind == "source_card" and len(intent) == 2):
        return None
    if (source := _dataset_source(frame)) is None:
        return None
    if kind == "source_card":
        return {"kind": "source", "source": source}
    authored = {
        key: value for key, value in intent.items() if key not in {"type", "frame_ref", "title"}
    }
    body: dict[str, Any] = {
        "kind": CHART_KINDS[kind],
        "source": source,
        "select": {"intent": authored},
    }
    if "title" in intent:
        body["title"] = intent["title"]
    return body


def _dataset_source(frame: Mapping[str, Any]) -> dict[str, str] | None:
    if frame.keys() - {"spec_id", "content_version"}:
        return None
    dataset, version = frame.get("spec_id"), frame.get("content_version")
    if not isinstance(dataset, str) or not DATASET_ID.fullmatch(dataset):
        return None
    source = {"dataset": dataset}
    if version is not None:
        if not isinstance(version, str) or not VERSION_ID.fullmatch(version):
            return None
        source["version"] = version
    return source


def response_object(response: httpx2.Response) -> dict[str, Any]:
    """Read an object without converting malformed successful replies into writes."""
    try:
        body = response.json()
    except ValueError:
        raise invalid_response() from None
    if not isinstance(body, dict):
        raise invalid_response()
    return body


def invalid_response() -> PlatformError:
    return PlatformError(
        status=502,
        code="response_invalid",
        retryable=False,
        detail="The platform returned an invalid component or dataset response.",
    )


def _caller_text(body: Mapping[str, Any], chart: Mapping[str, Any] | None) -> dict[str, Any]:
    intent = chart.get("stored_intent") if chart is not None else body
    if not isinstance(intent, Mapping):
        return {}
    result = {}
    for key in ("title", "text"):
        value = intent.get(key)
        if isinstance(value, dict):
            value = value.get("text")
        if isinstance(value, str):
            result[key] = {"origin": "caller", "text": value}
    return result


def presentation_body(
    body: dict[str, Any], *, requested_id: str | None = None, required: bool = False
) -> dict[str, Any]:
    """Keep the stored chart's renderer and metadata while carrying native handles."""
    component_id = body.get("id")
    revision = body.get("revision")
    if (
        not isinstance(component_id, str)
        or not COMPONENT_ID.fullmatch(component_id)
        or (requested_id is not None and component_id != requested_id)
        or type(revision) is not int
        or revision < 1
    ):
        raise invalid_response()
    chart = chart_projection(body)
    if required and chart is None:
        raise invalid_response()
    caller_text = _caller_text(body, chart) or None
    if chart is not None:
        return {
            **chart,
            "component_id": component_id,
            "revision": revision,
            "warnings": body.get("warnings"),
            "caller_text": caller_text,
        }
    return {
        "component_id": component_id,
        "revision": revision,
        "native_component": body,
        "warnings": body.get("warnings"),
        "caller_text": caller_text,
    }
