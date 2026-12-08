"""Helpers the search/test_digest tests share with other test modules."""

from __future__ import annotations

from typing import Any


def _spec(
    spec_id: str = "spec_1",
    *,
    sentence: str = "malaria grants from France to Togo, 2015 to 2024",
    confidence: str | None = "high",
    coverage: dict[str, Any] | None = None,
    member_count: int = 0,
    entities: list[dict[str, Any]] | None = None,
    facets: dict[str, Any] | None = None,
    facet_options: list[dict[str, Any]] | None = None,
    observations: dict[str, Any] | None = None,
    requested_window: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    resolved: dict[str, Any] = {
        "rendered_sentence": sentence,
        "confidence": confidence,
        "coverage": coverage if coverage is not None else {"kind": "bare", "has_data": True},
        "stat_vars": {
            "member_count": member_count,
            "member_count_exact": True,
            "served_count": member_count,
        },
        "entities": entities if entities is not None else [],
        "facets": facets if facets is not None else {},
        "facet_options": facet_options if facet_options is not None else [],
    }
    if observations is not None:
        resolved["observations"] = observations
    spec: dict[str, Any] = {"spec_id": spec_id, "resolved": resolved}
    if requested_window is not None:
        spec["definition"] = {"identity": {"requested_window": requested_window}}
    return spec


def _part(
    status: str,
    *,
    variable_text: str | None = "malaria grants",
    warnings: list[dict[str, Any]] | None = None,
    **status_payload: Any,
) -> dict[str, Any]:
    return {
        "status": status,
        "variable_text": variable_text,
        "warnings": warnings if warnings is not None else [],
        **status_payload,
    }


def _envelope(
    status: str,
    *,
    variable_text: str | None = "malaria grants",
    warnings: list[dict[str, Any]] | None = None,
    parts: list[dict[str, Any]] | None = None,
    sentence_plan: list[dict[str, Any]] | None = None,
    **status_payload: Any,
) -> dict[str, Any]:
    """A single-part envelope, unless `parts` supplies the parts list directly."""
    envelope = {
        "schema_version": 1,
        "query_echo": {"entry_path": "parsed", "extract_skipped": True},
        "diagnostics": {
            "engine_build": "test",
            "trace_id": "trace-1",
            "warnings": warnings if warnings is not None else [],
        },
        "status": status,
        "parts": parts
        if parts is not None
        else [_part(status, variable_text=variable_text, **status_payload)],
    }
    if sentence_plan is not None:
        envelope["sentence_plan"] = sentence_plan
    return envelope


def _with_skills(spec: dict[str, Any], *skill_ids: str) -> dict[str, Any]:
    spec["resolved"]["skills"] = list(skill_ids)
    return spec


def _skill(skill_id: str, description: str) -> dict[str, Any]:
    return {
        "id": skill_id,
        "name": skill_id,
        "description": description,
        "content_version": None,
    }
