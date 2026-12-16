"""Manifests, series statistics and traces for the evidence tests."""

from __future__ import annotations

from collections.abc import Iterable

import pyarrow as pa
from common.apis.dcid import bare_dcid
from data_mcp.frames.series_statistics import (
    continuing_method,
    series_index,
    series_statistics_table,
)
from data_mcp.get_data.manifest import Manifest, SeriesStatisticsModel
from harness.pipeline.evidence.entities import RetrievalEvidence
from harness.pipeline.evidence.series import evidence_from_retrieved
from harness.pipeline.surface.retrieved import Retrieved
from harness.plan.search.families import member_digest

from ..agents.planner_translation import SPEC_KENYA as SPEC


def _trace(*refs: str) -> dict[str, object]:
    """A manifest `trace` binding the spec to `refs`, in the shape `trace.resolved_stat_vars` sends."""
    return {"resolved_stat_vars": [{"ref": f"dcid:{ref}", "roles": ["recipient"]} for ref in refs]}


def _family_trace(family: Iterable[str]) -> dict[str, object]:
    """The trace fields stating the family the mint admitted before reducing it."""
    members = list(family)
    return {"family_member_digest": member_digest(members), "family_member_count": len(members)}


def _stat(stat_var: str, **overrides: object) -> dict[str, object]:
    """One series-statistics row, `SeriesStatisticsModel`-shaped: ten annual Kenya
    observations, 2015-2024, in USD. Fed to `_series_stats`, not to `_manifest` --
    per-series figures travel to `evidence_from_manifest` as its own `series_stats`
    argument, separate from the manifest.
    """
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
    """`evidence_from_manifest`'s `series_stats` argument, built from `_stat`-shaped dicts."""
    return series_statistics_table([SeriesStatisticsModel.model_validate(spec) for spec in specs])


def _manifest(**overrides: object) -> Manifest:
    """A `get_data` manifest for ten annual Kenya observations, 2015 to 2024, in USD.

    `trace` serves `DebtServicePaid` alone by default and states the digest
    of that one-member family, matching the `source` fixture's approved
    digest, so a test that does not care about membership does not pick up a
    finding from it by accident. Carries no per-series
    statistics of its own: those move separately, through `evidence_from_manifest`'s
    `series_stats` argument (`_default_series_stats`/`_series_stats`), since
    the manifest itself carries only `series_count` and a reference to its
    statistics artifact.
    """
    fields: dict[str, object] = {
        "schema_version": 1,
        "definition": {
            "schema_version": 1,
            "spec_id": SPEC,
            "identity": {"stat_var": "DebtServicePaid"},
        },
        "content_version": "cv_" + "1" * 32,
        "coverage": {"rows": 10, "dimensions": []},
        "citation": {"text": "World Bank", "sources": []},
        "trace": _trace("DebtServicePaid") | _family_trace(["DebtServicePaid"]),
        "warnings": [],
        "artifacts": [],
    }
    return Manifest.model_validate(fields | overrides)


def _retrieved_of(manifest: Manifest) -> Retrieved:
    """The version result `get_data` answers in place of `manifest`: the same dataset,
    rows and column axes, its citation's sources named in `version.citation` and their
    refs listed in `version.trace.sources`."""
    spec_id = manifest.definition.spec_id
    sources = manifest.citation.sources
    return Retrieved.model_validate(
        {
            "version": {
                "id": manifest.content_version,
                "dataset": spec_id,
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
    """The run-time evidence of a retrieval `manifest` describes, with the identity and
    the StatVar binding it states, for tests of the checks that read them.

    A version result states neither: `evidence_from_retrieved` reads the version, and
    the identity, `trace.resolved_stat_vars`, the family digest and the series the
    estimates continue (`trace.continuations`) are added from `manifest`, so a check
    of drift, scope, membership or a continued series has what it reads.
    """
    evidence = evidence_from_retrieved(_retrieved_of(manifest), series_stats=series_stats)
    trace = manifest.trace
    listed = trace.get("resolved_stat_vars")
    count = trace.get("family_member_count")
    return evidence.model_copy(
        update={
            "identity": dict(manifest.definition.identity) or None,
            "resolved_stat_vars": (
                tuple(
                    bare_dcid(str(entry["ref"]))
                    for entry in listed
                    if isinstance(entry, dict) and entry.get("ref") is not None
                )
                if isinstance(listed, list)
                else None
            ),
            "family_member_digest": trace.get("family_member_digest") or None,
            "family_member_count": count if isinstance(count, int) else None,
            "series": None
            if series_stats is None
            else series_stats.append_column(
                "series", series_index(series_stats, continuing=continuing_method(manifest))
            ),
        }
    )
