"""A `MaterialisationTrace` shaped like a live apis manifest's `trace` member."""

from __future__ import annotations

from collections.abc import Mapping

from analysis_mcp.frames.seed import _STAT_VAR_ODA_DISBURSED, _UNIT_USD, _fixture_ref
from common.materialisation.trace import MaterialisationTrace
from dfo_frame_grammar import Frame


def live_shaped_trace(name: str, frame: Frame) -> MaterialisationTrace:
    """A `MaterialisationTrace` for `frame`, shaped like a real apis
    manifest's own `trace` field rather than `_fixture_trace`'s already-closed
    shape: each `facets` entry carries bookkeeping members
    (`default_policy`, `default_policy_version`, `dispatch_facet_id`,
    `selection_reason`) beyond `{axis, ref, basis}`, its `basis` is
    `"deployment_fallback"`, and a second entry carries `ref: None`, an
    axis with no facet selected. For checking that the toolkit stores and
    carries the wire shape a live materialisation actually produces.
    """
    ref = _fixture_ref(name)
    facets: tuple[Mapping[str, object], ...] = (
        {
            "axis": "unit",
            "ref": _UNIT_USD,
            "basis": "deployment_fallback",
            "default_policy": "latest",
            "default_policy_version": "v3",
            "dispatch_facet_id": "df_live_1",
            "selection_reason": "no explicit pin",
        },
        {
            "axis": "measurementMethod",
            "ref": None,
            "basis": "declared_default",
            "selection_reason": "absent_on_selected_facet",
        },
    )
    return MaterialisationTrace(
        upstream_trace={
            "applied_window": None,
            "graph_revision": "rev_live_2026_08_01",
            "source_revisions": [{"source": "live_finance_ledger", "revision": "2026-08-01"}],
            "resolved_stat_vars": [
                {
                    "ref": _STAT_VAR_ODA_DISBURSED,
                    "roles": ["reporter"],
                    "observation_count": frame.num_rows,
                }
            ],
            "facets": list(facets),
            "normalisations": [],
            "conversion": None,
            "materialiser_build": "live@#36",
            "capability_version": "cap_live_1",
        },
        spec_id=ref.spec_id,
        content_version=ref.content_version,
    )
