"""Helpers the get_data/test_digest tests share with other test modules."""

from __future__ import annotations

from typing import Any

from common.materialisation.frame_ref import FrameRef
from data_mcp.get_data.manifest import Manifest


def _manifest_payload(
    *,
    spec_id: str = "spec_2dffbc390c1c97d9992ee162ce690b19",
    shape_id: str = "MalariaGrantDisbursements",
    entities: dict[str, list[str]] | None = None,
    rows: int = 5,
    dimensions: list[dict[str, Any]] | None = None,
    window: dict[str, Any] | None = None,
    content_version: str = "cv_1",
    citation_text: str = "OECD DAC2a",
    citation_sources: list[dict[str, Any]] | None = None,
    warnings: list[dict[str, Any]] | None = None,
    requested_window: dict[str, Any] | None = None,
    year_counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "content_version": content_version,
        "coverage": {
            "rows": rows,
            "dimensions": dimensions
            if dimensions is not None
            else [{"count": 1, "label": "recipient"}],
            "window": window if window is not None else {"start_year": 2015, "end_year": 2024},
            **(year_counts or {}),
        },
        "citation": {
            "text": citation_text,
            "sources": (
                citation_sources
                if citation_sources is not None
                else [{"ref": "OECD_DAC2A", "label": "OECD DAC2a"}]
            ),
        },
        "trace": {},
        "warnings": warnings if warnings is not None else [],
        "artifacts": [],
    }
    payload["definition"] = {
        "schema_version": 1,
        "spec_id": spec_id,
        "identity": {
            "identity_version": "spec1",
            "shape": {"id": shape_id, "kind": "stat_var"},
            "entities": entities if entities is not None else {"recipient": ["country/KEN"]},
            "facets": {},
            "requested_window": requested_window
            if requested_window is not None
            else {"kind": "all"},
            "slots": [],
        },
    }
    return payload


def _frame_ref(manifest: Manifest) -> FrameRef:
    """The manifest's own pair, the default rendering's frame reference. Built
    unvalidated, since these payloads use short `content_version`s."""
    spec_id = manifest.definition.spec_id if manifest.definition is not None else ""
    return FrameRef.model_construct(spec_id=spec_id, content_version=manifest.content_version)


def _series(
    *,
    stat_var: str = "dcid:MalariaGrantDisbursements",
    entities: list[dict[str, str]] | None = None,
    facet: dict[str, Any] | None = None,
    observations: int = 2,
    first: tuple[float, str] = (12_400_000.0, "2015"),
    latest: tuple[float, str] = (9_800_000.0, "2024"),
    minimum: tuple[float, str] = (7_100_000.0, "2020"),
    maximum: tuple[float, str] = (14_200_000.0, "2017"),
    change: tuple[float, float | None] | None = (-2_600_000.0, -21.0),
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "stat_var": stat_var,
        "entities": (
            entities if entities is not None else [{"role": "recipient", "ref": "country/TGO"}]
        ),
        "facet": facet if facet is not None else {"unit": "dcid:USDollar"},
        "observations": observations,
        "first": {"value": first[0], "period": first[1]},
        "latest": {"value": latest[0], "period": latest[1]},
        "minimum": {"value": minimum[0], "period": minimum[1]},
        "maximum": {"value": maximum[0], "period": maximum[1]},
    }
    if change is not None:
        entry["change"] = {"absolute": change[0]}
        if change[1] is not None:
            entry["change"]["percent"] = change[1]
    return entry
