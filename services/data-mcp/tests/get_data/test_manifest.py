"""Tests for `data_mcp.manifest`: URL stripping, the `extra="ignore"`
policy, and the shapes `strip_manifest` accepts.

`_DEFINITION_MANIFEST` was captured by driving apis' own offline `TestClient`
(`tests/datasets_api/conftest.py::make_client`) through `POST /api/datasets`, the
same way `tests/datasets_api/test_mint_spec_id.py` does it, then rewriting each
artifact's `url` to the stable link `/api/datasets/{id}/{cv}/files/{digest}` --
pasted as JSON so a real production shape backs every assertion here, including
ones a hand-built fixture would happily satisfy while describing something
production never emits. The capture's inline `statistics` array is edited by hand,
replaced by `series_count` plus a `rendering: {"statistics": "series"}` artifact
entry, the shape apis uses for per-series figures stored in their own Parquet
artifact; nothing else in the capture is touched by hand."""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

import pytest
from common.mcp.refusal import render_validation_errors_without_input
from data_mcp.frames.series_statistics import find_statistics_artifact
from data_mcp.get_data.manifest import (
    ARTIFACT_URI_TEMPLATE,
    Manifest,
    SeriesStatisticsModel,
    strip_manifest,
)
from pydantic import ValidationError

_DEFINITION_MANIFEST = json.loads("""
{
  "artifacts": [
    {
      "artifact_digest": "sha256:8d82b3452a2f7ac2c03c9d611548ee8d63cb90f37a8e98978d325372547822a7",
      "bytes": 167,
      "created_at": "2026-08-11T20:00:17.015350+00:00",
      "media_type": "text/csv",
      "rendering": {"bundle": false, "format": "csv"},
      "tier": "working",
      "url": "/api/datasets/spec_2dffbc390c1c97d9992ee162ce690b19/cv_6b2c86ce87fdd1f7ab7b7bbca9cbf066/files/sha256:8d82b3452a2f7ac2c03c9d611548ee8d63cb90f37a8e98978d325372547822a7"
    },
    {
      "artifact_digest": "sha256:9999999999999999999999999999999999999999999999999999999999999999",
      "bytes": 512,
      "created_at": "2026-08-11T20:00:17.015350+00:00",
      "media_type": "application/vnd.apache.parquet",
      "rendering": {"statistics": "series"},
      "tier": "working",
      "url": "/api/datasets/spec_2dffbc390c1c97d9992ee162ce690b19/cv_6b2c86ce87fdd1f7ab7b7bbca9cbf066/files/sha256:9999999999999999999999999999999999999999999999999999999999999999"
    }
  ],
  "citation": {
    "sources": [{"label": "OECD DAC2a", "ref": "OECD_DAC2A"}],
    "text": "OECD DAC2a"
  },
  "content_version": "cv_6b2c86ce87fdd1f7ab7b7bbca9cbf066",
  "coverage": {
    "dimensions": [{"count": 1, "label": "recipient"}, {"count": 1, "label": "years"}],
    "rows": 1,
    "window": {"end_year": 2015, "kind": "all", "origin": "default", "start_year": 2015}
  },
  "definition": {
    "identity": {
      "entities": {"recipient": ["country/KEN"]},
      "facets": {
        "measurementMethod": {"ref": "GrantEquivalent", "state": "value"},
        "provenance": {"ref": "OECD_DAC2A", "state": "value"},
        "unit": {"ref": "USD", "state": "value"}
      },
      "identity_version": "spec1",
      "requested_window": {"kind": "all"},
      "shape": {"id": "MalariaGrantDisbursements", "kind": "stat_var"},
      "slots": []
    },
    "schema_version": 1,
    "spec_id": "spec_2dffbc390c1c97d9992ee162ce690b19"
  },
  "schema_version": 1,
  "series_count": 1,
  "trace": {
    "applied_window": {"end_year": 2015, "kind": "all", "origin": "default", "start_year": 2015},
    "capability_version": "dset_bbe643884591f64b",
    "facets": [
      {
        "axis": "provenance", "basis": "bound", "default_policy": null,
        "default_policy_version": null, "dispatch_facet_id": "facet1",
        "ref": "OECD_DAC2A", "selection_reason": null
      }
    ],
    "frame_grammar_version": "1.0.0",
    "graph_revision": "unavailable:dfo-dcp-revision-endpoint-absent",
    "materialiser_build": "datasets-materialiser-dev",
    "normalisations": [],
    "resolved_stat_vars": [{"ref": "dcid:MalariaGrantDisbursements", "roles": ["recipient"]}],
    "source_revisions": []
  },
  "warnings": [
    {
      "code": "processing_level_undeclared",
      "message": "A source StatVar lacks a processing-level declaration; the citation credits the source and omits the processing qualifier.",
      "severity": "info"
    }
  ]
}
""")


def _artifact_links(payload: dict) -> set[str]:
    """Every `url` string anywhere in `payload`'s artifact entries."""
    urls: set[str] = set()

    def _walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "url" and isinstance(value, str):
                    urls.add(value)
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(payload)
    return urls


# no artifact link survives anywhere in the output


def test_no_artifact_link_survives_stripping_a_definition_manifest() -> None:
    original_urls = _artifact_links(_DEFINITION_MANIFEST)
    assert original_urls, (
        "fixture must actually carry artifact links for this test to mean anything"
    )

    stripped = strip_manifest(_DEFINITION_MANIFEST)
    dumped = json.dumps(stripped.model_dump(mode="json"))

    assert '"url"' not in dumped
    for url in original_urls:
        assert url not in dumped


# artifact_digest survives


def test_artifact_digest_survives_stripping() -> None:
    stripped = strip_manifest(_DEFINITION_MANIFEST)

    assert [a.artifact_digest for a in stripped.artifacts] == [
        a["artifact_digest"] for a in _DEFINITION_MANIFEST["artifacts"]
    ]


# statistics is optional


def test_series_count_absent_validates_as_none() -> None:
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    del payload["series_count"]

    stripped = strip_manifest(payload)

    assert stripped.series_count is None


def test_series_count_present_on_a_definition_manifest_survives() -> None:
    stripped = strip_manifest(_DEFINITION_MANIFEST)

    assert stripped.series_count == 1
    artifact = find_statistics_artifact(stripped)
    assert artifact is not None
    assert artifact.rendering == {"statistics": "series"}


def test_a_coverage_dimension_carries_its_flow_axis_and_noun_when_dfo_apis_states_them() -> None:
    """A noun that is not a singular and a plural reads as absent, and the
    manifest still parses."""
    creditor = {"singular": "creditor", "plural": "creditors"}
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    payload["coverage"]["dimensions"] = [
        {"label": "financingProvider", "count": 1, "axis": "origin", "noun": creditor},
        {"label": "financingRecipient", "count": 3, "axis": "destination", "noun": "debtors"},
        {"label": "sector", "count": 4, "noun": {"singular": "", "plural": "sectors"}},
        {"label": "years", "count": 10},
    ]

    stripped = strip_manifest(payload)

    dumped = stripped.model_dump(mode="json")["coverage"]["dimensions"]
    assert [(d["label"], d["axis"], d["noun"]) for d in dumped] == [
        ("financingProvider", "origin", creditor),
        ("financingRecipient", "destination", None),
        ("sector", None, None),
        ("years", None, None),
    ]


def test_the_year_counts_dfo_apis_states_survive_stripping() -> None:
    fullest = {
        "year": 2021,
        "series": 3344,
        "role_counts": {"financingProvider": 120, "financingRecipient": 1},
    }
    recent = [
        {
            "year": 2025,
            "series": 9,
            "role_counts": {"financingProvider": 9, "financingRecipient": 1},
        },
        {
            "year": 2024,
            "series": 85,
            "role_counts": {"financingProvider": 85, "financingRecipient": 1},
        },
    ]
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    payload["coverage"] |= {"recent_years": recent, "elected_year": 2024, "fullest_year": fullest}

    coverage = strip_manifest(payload).model_dump(mode="json")["coverage"]

    assert coverage["recent_years"] == recent
    assert coverage["elected_year"] == 2024
    assert coverage["fullest_year"] == fullest


def test_a_manifest_without_year_counts_dumps_neither_member() -> None:
    coverage = strip_manifest(_DEFINITION_MANIFEST).model_dump(mode="json")["coverage"]

    assert coverage.keys() == _DEFINITION_MANIFEST["coverage"].keys()


_HELD_BACK = [
    {
        "kind": "partial",
        "source": "dfo/crs",
        "source_name": "OECD CRS",
        "start_year": 2025,
        "end_year": 2025,
        "reported_share": {"basis": "value", "share": 0.001, "against": 2024},
    },
    {
        "kind": "projected",
        "source": "dfo/ids",
        "source_name": "World Bank IDS",
        "start_year": 2026,
        "end_year": 2030,
        "reported_share": None,
        "served": True,
    },
]


def test_held_back_and_incomplete_after_parse_to_typed_values() -> None:
    entry = {
        "provenance": "dfo/crs",
        "stat_vars": ["sv1"],
        "source": "dfo/crs",
        "status": "partial",
        "partial_period": "2025",
        "reported_share": {"basis": "value", "share": 0.001, "against": 2024},
    }
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    payload["coverage"] |= {"held_back": _HELD_BACK}
    payload["incomplete_after"] = [entry]

    manifest = strip_manifest(payload)

    partial, projected = manifest.coverage.held_back
    assert (partial.served, projected.served) == (False, True)
    assert partial.reported_share is not None
    assert (partial.kind, partial.start_year, partial.reported_share.share) == (
        "partial",
        2025,
        0.001,
    )
    assert (projected.kind, projected.end_year, projected.reported_share) == (
        "projected",
        2030,
        None,
    )
    (incomplete,) = manifest.incomplete_after
    assert (incomplete.status, incomplete.partial_period) == ("partial", "2025")
    assert incomplete.reported_share is not None
    assert incomplete.reported_share.against == 2024


def test_an_entry_outside_the_contract_is_dropped_and_the_manifest_still_reads(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A status or kind apis adds later, or a null source, drops that entry alone."""
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    payload["coverage"] |= {"held_back": [{**_HELD_BACK[0], "source": None}, _HELD_BACK[1]]}
    payload["incomplete_after"] = [
        {"provenance": "dfo/crs", "status": "provisional"},
        {"provenance": "dfo/ids", "status": "projected", "partial_period": "2026"},
    ]

    with caplog.at_level(logging.WARNING, logger="common.apis.held_back"):
        manifest = strip_manifest(payload)

    assert [run.kind for run in manifest.coverage.held_back] == ["projected"]
    assert [entry.status for entry in manifest.incomplete_after] == ["projected"]
    spec_id = payload["definition"]["spec_id"]
    assert sorted(record.args[:3] for record in caplog.records) == [
        ("held_back", 0, spec_id),
        ("incomplete_after", 0, spec_id),
    ]
    assert payload["coverage"]["held_back"][0]["source"] is None


def test_a_manifest_without_held_back_or_incomplete_after_dumps_neither() -> None:
    manifest = strip_manifest(_DEFINITION_MANIFEST)

    assert manifest.coverage.held_back == []
    assert manifest.incomplete_after == []
    assert manifest.model_dump(mode="json").keys() == _DEFINITION_MANIFEST.keys()


# `move_facts` as dfo-apis states it on a mint manifest
# (`datasets_api.manifest_models.MoveFactsModel`).
# Move facts as a mint manifest states them: every field of dfo-apis'
# `datasets_api.manifest_models.MoveFactsModel`, which forbids any other, with `checked`
# left out as apis leaves it out when true.
MOVE_FACTS = {
    "version": 2,
    "rows": 120,
    "periods": {"count": 3, "first": "2022", "last": "2024", "complete_through": "2023"},
    "units": 1,
    "stat_vars": 1,
    "facets_uniform": True,
    "additive_across_entities": True,
    "dimensionless": False,
    "ordinal": False,
    "composed_unit": False,
    "summed_read": None,
    "sum_all": None,
    "roles": [{"column": "financingProvider", "count": 40, "sum_over": None}],
    "calls": [
        {
            "verb": "rank",
            "arguments": {
                "rank_by": ["financingProvider"],
                "aggregation": "sum",
                "window_start": "2023",
                "window_end": "2023",
            },
            "code": None,
        },
        {
            "verb": "growth",
            "arguments": {
                "window_start": "2022",
                "window_end": "2023",
                "entity_by": ["financingProvider"],
                "change": "relative",
            },
            "code": None,
        },
    ],
}


@pytest.mark.parametrize(
    ("move_facts", "complete_through", "additive", "warnings"),
    [
        (MOVE_FACTS, "2023", True, 0),
        ({"periods": 3}, None, None, 1),
        ({"additive_across_entities": True}, None, True, 0),
        ({**MOVE_FACTS, "periods": {"complete_through": 2023}}, None, True, 1),
        ({**MOVE_FACTS, "additive_across_entities": "maybe"}, "2023", None, 1),
    ],
    ids=[
        "stated",
        "periods-malformed",
        "periods-absent",
        "complete-through-malformed",
        "additive-malformed",
    ],
)
def test_move_facts_read_their_complete_period_and_stay_out_of_the_dump(
    move_facts: dict[str, Any],
    complete_through: str | None,
    additive: bool | None,
    warnings: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="common.apis.move_facts"):
        manifest = strip_manifest({**_DEFINITION_MANIFEST, "move_facts": move_facts})

    read = manifest.move_facts
    assert (None if read is None else read.periods.complete_through) == complete_through
    assert (None if read is None else read.additive_across_entities) == additive
    assert len(caplog.records) == warnings
    assert manifest.model_dump(mode="json").keys() == _DEFINITION_MANIFEST.keys()


def test_an_artifacts_enrichment_stamp_survives_stripping_and_stays_out_of_a_dump_without_one() -> (
    None
):
    [artifact, *others] = _DEFINITION_MANIFEST["artifacts"]
    stamped = strip_manifest(
        {
            **_DEFINITION_MANIFEST,
            "artifacts": [{**artifact, "enrichment_stamp": "stamp-a"}, *others],
        }
    )

    assert stamped.artifacts[0].enrichment_stamp == "stamp-a"
    assert stamped.model_dump(mode="json")["artifacts"][0]["enrichment_stamp"] == "stamp-a"
    bare = strip_manifest(_DEFINITION_MANIFEST)
    assert bare.artifacts[0].enrichment_stamp is None
    assert "enrichment_stamp" not in bare.model_dump(mode="json")["artifacts"][0]


def test_a_coverage_dimension_from_a_dfo_apis_without_axes_still_parses() -> None:
    stripped = strip_manifest(_DEFINITION_MANIFEST)

    assert stripped.coverage.dimensions
    assert all(dimension.axis is None for dimension in stripped.coverage.dimensions)


# a manifest without a definition does not validate


def test_a_manifest_without_a_definition_refuses() -> None:
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    del payload["definition"]

    with pytest.raises(ValidationError):
        strip_manifest(payload)


# extra="ignore": an unrecognised field is dropped, never forwarded, never fatal


def test_an_unrecognised_top_level_field_is_dropped_not_forwarded_and_not_fatal() -> None:
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    payload["a_field_this_service_has_never_seen"] = "some future upstream addition"

    stripped = strip_manifest(payload)

    assert "a_field_this_service_has_never_seen" not in json.dumps(stripped.model_dump(mode="json"))


def test_an_unrecognised_artifact_field_is_dropped_not_forwarded_and_not_fatal() -> None:
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    payload["artifacts"][0]["a_future_artifact_field"] = "not reviewed yet"

    stripped = strip_manifest(payload)

    assert "a_future_artifact_field" not in json.dumps(stripped.model_dump(mode="json"))


# a payload that doesn't validate raises a clear error


def test_a_missing_required_field_raises_validation_error() -> None:
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    del payload["content_version"]

    with pytest.raises(ValidationError):
        strip_manifest(payload)


def test_strip_manifest_returns_a_manifest_instance() -> None:
    assert isinstance(strip_manifest(_DEFINITION_MANIFEST), Manifest)


# resource_uri: derivation, no artifact link, and overwrite-on-input


def test_resource_uri_derived_from_definition_spec_id_content_version_and_digest() -> None:
    stripped = strip_manifest(_DEFINITION_MANIFEST)

    assert len(stripped.artifacts) == 2
    assert stripped.artifacts[0].resource_uri == (
        "dfo://artifact/spec_2dffbc390c1c97d9992ee162ce690b19"
        "/cv_6b2c86ce87fdd1f7ab7b7bbca9cbf066"
        "/sha256:8d82b3452a2f7ac2c03c9d611548ee8d63cb90f37a8e98978d325372547822a7"
    )


def test_resource_uri_is_never_an_artifact_link() -> None:
    payload = copy.deepcopy(_DEFINITION_MANIFEST)
    payload["artifacts"][0]["url"] = "/links/should-not-leak-into-resource-uri"

    stripped = strip_manifest(payload)
    dumped = json.dumps(stripped.model_dump(mode="json"))

    assert "/links/should-not-leak-into-resource-uri" not in dumped
    for artifact in stripped.artifacts:
        assert artifact.resource_uri is not None
        assert artifact.resource_uri.startswith("dfo://artifact/")


def test_a_resource_uri_already_on_the_input_is_overwritten_not_trusted() -> None:
    """A round-tripped, already-stripped document carries its own `resource_uri` from a
    prior validation. Re-validating it must derive the value fresh rather than accept
    whatever the input claims -- otherwise a stored or replayed document could carry a
    stale or forged URI forward.
    """
    once_stripped = strip_manifest(_DEFINITION_MANIFEST)
    payload = once_stripped.model_dump(mode="json")
    payload["artifacts"][0]["resource_uri"] = (
        "dfo://artifact/not_the_real/subject/sha256:" + "0" * 64
    )

    twice_stripped = strip_manifest(payload)

    assert twice_stripped.artifacts[0].resource_uri == once_stripped.artifacts[0].resource_uri
    assert twice_stripped.artifacts[0].resource_uri != (
        "dfo://artifact/not_the_real/subject/sha256:" + "0" * 64
    )


def test_artifact_uri_template_constant_is_the_dfo_artifact_grammar() -> None:
    assert (
        ARTIFACT_URI_TEMPLATE == "dfo://artifact/{subject_id}/{content_version}/{artifact_digest}"
    )


# A real `Manifest` failure renders through `render_validation_errors_without_input`.


def test_a_manifest_failure_renders_its_location_and_none_of_the_artifact_link() -> None:
    link = "/links/should-not-leak-into-a-refusal-message"

    with pytest.raises(ValidationError) as exc_info:
        strip_manifest({**copy.deepcopy(_DEFINITION_MANIFEST), "artifacts": [{"url": link}]})

    rendered = render_validation_errors_without_input(exc_info.value, Manifest)

    assert "artifacts.0.artifact_digest" in [pair.split(": ")[0] for pair in rendered.split("; ")]
    assert link not in rendered


def test_a_series_statistics_facet_value_renders_the_tags_of_its_union_and_no_key() -> None:
    link = "/links/should-not-leak-into-a-refusal-message"

    with pytest.raises(ValidationError) as exc_info:
        SeriesStatisticsModel.model_validate({"facet": {link: 1}})

    rendered = render_validation_errors_without_input(exc_info.value, SeriesStatisticsModel)

    assert link not in rendered
    locations = [pair.split(": ")[0] for pair in rendered.split("; ")]
    assert "facet.<key>.str" in locations
    assert "facet.<key>.dict[str,any]" in locations
