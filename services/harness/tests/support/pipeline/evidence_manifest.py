from __future__ import annotations

import pyarrow as pa
from data_mcp.frames.series_statistics import series_index, series_statistics_table
from data_mcp.get_data.manifest import CitationModel, CoverageModel, SeriesStatisticsModel
from harness.pipeline.evidence.entities import RetrievalEvidence
from harness.pipeline.evidence.series import evidence_from_retrieved
from harness.pipeline.surface.retrieved import Retrieved
from pydantic import BaseModel

from ..agents.planner_translation import SPEC_KENYA as SPEC


class Definition(BaseModel):
    """The dataset a `Manifest` is of, with the identity it was defined by."""

    spec_id: str
    identity: dict[str, object]


class Manifest(BaseModel):
    """What the evidence tests state of one retrieval. `_retrieved_of` turns it into the
    version result `get_data` answers."""

    definition: Definition
    content_version: str
    coverage: CoverageModel
    citation: CitationModel
    trace: dict[str, object]


def _continuing_method(manifest: Manifest) -> str | None:
    continuations = manifest.trace.get("continuations") or []
    return next((entry["method"] for entry in continuations), None)


def _trace(*refs: str) -> dict[str, object]:
    return {"resolved_stat_vars": [{"ref": f"dcid:{ref}", "roles": ["recipient"]} for ref in refs]}


def _stat(stat_var: str, **overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "stat_var": f"dcid:{stat_var}",
        "entities": [{"role": "recipient", "ref": "country/KEN"}],
        "facet": {"unit": "USD"},
        "observations": 10,
        "first": {"value": 1.0, "period": "2015"},
        "latest": {"value": 2.0, "period": "2024"},
        "minimum": {"value": 1.0, "period": "2015"},
        "maximum": {"value": 2.0, "period": "2024"},
    }
    return fields | overrides


def _series_stats(*specs: dict[str, object]) -> pa.Table:
    return series_statistics_table([SeriesStatisticsModel.model_validate(spec) for spec in specs])


def _manifest(**overrides: object) -> Manifest:
    """A `get_data` manifest for ten annual Kenya observations, 2015 to 2024, in USD.

    By default `trace` has the digest of the `source` fixture's approved family, so a test that does
    not concern membership gets no finding from it.
    """
    fields: dict[str, object] = {
        "definition": {
            "spec_id": SPEC,
            "identity": {"stat_var": "DebtServicePaid"},
        },
        "content_version": "cv_" + "1" * 32,
        "coverage": {"rows": 10, "dimensions": []},
        "citation": {"text": "World Bank", "sources": []},
        "trace": _trace("DebtServicePaid"),
    }
    return Manifest.model_validate(fields | overrides)


def _retrieved_of(manifest: Manifest) -> Retrieved:
    spec_id = manifest.definition.spec_id
    sources = manifest.citation.sources
    return Retrieved.model_validate(
        {
            "version": {
                "id": manifest.content_version,
                "dataset": {"id": spec_id},
                "built_at": "2026-12-14T10:00:00Z",
                "coverage": {"rows": manifest.coverage.rows},
                "citation": [{"source": source.label} for source in sources],
                "dimensions": [
                    {"name": dimension.label, "axis": dimension.axis}
                    for dimension in manifest.coverage.dimensions
                ],
                "trace": {"sources": [{"source": source.ref} for source in sources]},
            },
            "frame_ref": {"spec_id": spec_id, "content_version": manifest.content_version},
            "role_keys": [],
            "stat_var_count": 1,
        }
    )


def evidence_from_manifest(
    manifest: Manifest, *, series_stats: pa.Table | None = None
) -> RetrievalEvidence:
    """The evidence of the retrieval `manifest` describes. A version result states no identity and
    no continued series, so both are added from `manifest` for the checks that read them.
    """
    evidence = evidence_from_retrieved(_retrieved_of(manifest), series_stats=series_stats)
    return evidence.model_copy(
        update={
            "identity": dict(manifest.definition.identity) or None,
            "series": None
            if series_stats is None
            else series_stats.append_column(
                "series", series_index(series_stats, continuing=_continuing_method(manifest))
            ),
        }
    )
