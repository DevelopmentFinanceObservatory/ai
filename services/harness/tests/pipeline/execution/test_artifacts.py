"""Tests for `harness.pipeline.execution.artifacts`: reading a frame reference out of a tool
result."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest
from analysis_mcp.summary.checks import VerbSummary
from common.mcp.meta_keys import DIGEST_LIST_LINES_META_KEY
from dfo_client_contract import rule
from harness.pipeline.execution.artifacts import (
    ArtifactError,
    declared_list_lines,
    declared_shape,
    extract_frame_ref,
    read_retrieval,
    retrieved_frame_columns,
)
from harness.pipeline.surface.capabilities import Extract

from ...support.pipeline.version_results import RECORDED_VERSION, version_result
from .conftest import CONTENT_VERSION, RESULT_FRAME, SPEC_KENYA

ManifestFactory = Callable[..., dict[str, Any]]


def test_a_verbs_pair_is_read_as_a_frame_reference() -> None:
    frame = extract_frame_ref(Extract.FRAME_REF_PAIR, RESULT_FRAME)

    assert (frame.spec_id, frame.content_version) == (
        RESULT_FRAME["spec_id"],
        RESULT_FRAME["content_version"],
    )


def test_a_retrievals_frame_reference_is_read_beside_its_version(
    manifest: ManifestFactory,
) -> None:
    """A frame that carries the places' types is held under a `content_version` of its
    own, so the version's own pair is not the frame's reference."""
    typed = {"spec_id": SPEC_KENYA, "content_version": "cv_" + "9" * 32}

    result = manifest(frame_ref=typed)
    frame = extract_frame_ref(Extract.FRAME_REF_FROM_MANIFEST, result)

    assert (frame.spec_id, frame.content_version) == (SPEC_KENYA, typed["content_version"])
    retrieved = read_retrieval(result)
    assert retrieved.version_ref.content_version == CONTENT_VERSION
    assert retrieved.place_types


def test_a_version_result_stating_no_frame_reference_is_refused(
    manifest: ManifestFactory,
) -> None:
    result = {key: value for key, value in manifest().items() if key != "frame_ref"}

    with pytest.raises(ArtifactError, match="not a version result"):
        extract_frame_ref(Extract.FRAME_REF_FROM_MANIFEST, result)


def test_a_v1_manifest_is_not_a_version_result() -> None:
    """A mint manifest names its frame beside its definition and holds no `version`, so
    no reader takes it for a retrieval."""
    manifest = {
        "schema_version": 1,
        "definition": {"schema_version": 1, "spec_id": SPEC_KENYA, "identity": {}},
        "content_version": CONTENT_VERSION,
        "coverage": {"rows": 10, "dimensions": []},
        "frame_ref": {"spec_id": SPEC_KENYA, "content_version": CONTENT_VERSION},
    }

    with pytest.raises(ArtifactError, match="not a version result"):
        read_retrieval(manifest)


def test_a_recorded_version_result_is_read_as_a_retrieval() -> None:
    """Every member a reader takes off a retrieval, read from a version dfo-apis served."""
    pair = {"spec_id": RECORDED_VERSION["dataset"]["id"], "content_version": RECORDED_VERSION["id"]}
    result = version_result(
        RECORDED_VERSION,
        role_keys=("financingProvider", "financingRecipient"),
        entity_labels={"country/KEN": "Kenya"},
    )

    retrieved = read_retrieval(result)

    assert retrieved.frame_ref.model_dump() == pair
    assert retrieved.version_ref == retrieved.frame_ref
    assert not retrieved.place_types
    assert retrieved.version.dataset.id == "spec_2ee84b3cac331a9c197255172106d1b8"
    assert retrieved.version.built_at.date().isoformat() == "2026-12-16"
    assert retrieved.version.coverage.rows == 3
    assert (retrieved.version.coverage.start, retrieved.version.coverage.end) == (2020, 2022)
    assert retrieved.axis_by_column == {
        "financingProvider": "origin",
        "financingRecipient": "destination",
        "years": None,
    }
    assert retrieved.version.dimensions[0].noun == {"plural": "providers", "singular": "provider"}
    assert retrieved.citation_text == "OECD DAC2A"
    assert [source.source for source in retrieved.version.trace.sources] == ["provenance/OECDDAC2A"]
    assert retrieved.entity_labels == {"country/KEN": "Kenya"}


def test_a_retrievals_columns_are_bound_by_the_axes_of_its_version_dimensions() -> None:
    result = version_result(RECORDED_VERSION, role_keys=("financingProvider", "financingRecipient"))

    columns = retrieved_frame_columns(result, compiled={"origin", "destination"})

    assert columns is not None
    assert columns.column("origin") == "financingProvider"
    assert columns.column("destination") == "financingRecipient"


@pytest.mark.parametrize(
    ("extract", "content", "expected"),
    [
        (Extract.FRAME_REF_PAIR, None, "no structured content"),
        (Extract.FRAME_REF_PAIR, {"spec_id": RESULT_FRAME["spec_id"]}, "valid frame reference"),
        (
            Extract.FRAME_REF_PAIR,
            {"spec_id": "nope", "content_version": "x"},
            "valid frame reference",
        ),
        (Extract.FRAME_REF_FROM_MANIFEST, {"schema_version": 1}, "not a version result"),
        (
            Extract.SPEC_IDS_FROM_ENVELOPE,
            {"status": "definite"},
            "does not yield a frame reference",
        ),
    ],
    ids=["missing", "half-a-pair", "malformed-pair", "not-a-version", "wrong-extractor"],
)
def test_a_result_that_carries_no_frame_reference_is_refused(
    extract: Extract, content: dict[str, Any] | None, expected: str
) -> None:
    with pytest.raises(ArtifactError, match=expected):
        extract_frame_ref(extract, content)


def test_declared_shape_reads_a_verb_results_own_wire_fields() -> None:
    content = {"rows": 3, "role_keys": ["reporter"], "stat_var_count": 1}

    assert declared_shape(content) == (3, ("reporter",), 1)


def test_declared_shape_reads_unstated_role_keys_as_unknown() -> None:
    """A verb result cut to its minimal header states its role keys as `null`, which
    reads as unknown, so no step's expected keys are compared against them."""
    (vector,) = (
        vector
        for vector in rule("analysis-summary")["vectors"]
        if vector["name"] == "rank-party-totals-long-keys"
    )
    content = VerbSummary.parse(vector["bounded"]).verb_result().model_dump(mode="json")

    assert content["role_keys"] is None
    assert declared_shape(content) == (vector["bounded"]["rows"], None, 1)


def test_declared_shape_reads_no_rows_off_a_version_result() -> None:
    # `get_data`'s result states its role keys and StatVar count, and its rows only
    # inside the version's facts.
    result = version_result(RECORDED_VERSION, role_keys=("financingProvider",))

    assert declared_shape(result) == (None, ("financingProvider",), 1)


def test_declared_shape_is_all_none_for_no_content() -> None:
    assert declared_shape(None) == (None, None, None)


def test_declared_shape_reads_each_field_independently() -> None:
    # A malformed or partial payload reads whatever fields it does carry;
    # the caller decides what a missing field means.
    assert declared_shape({"rows": 0}) == (0, None, None)
    assert declared_shape({"role_keys": ["donor", "sector"]}) == (None, ("donor", "sector"), None)
    assert declared_shape({"stat_var_count": 2}) == (None, None, 2)


@pytest.mark.parametrize(
    "role_keys",
    [
        ["donor", "value"],  # a reserved column name
        ["caf\u00e9", "cafe\u0301"],  # one key after NFC  # codespell:ignore
    ],
)
def test_declared_shape_refuses_role_keys_the_frame_grammar_rejects(role_keys: list[str]) -> None:
    with pytest.raises(ArtifactError, match="not valid role columns"):
        declared_shape({"rows": 3, "role_keys": role_keys, "stat_var_count": 1})


@pytest.mark.parametrize(
    ("declared", "runs"),
    [
        ([[1, 3], [4, 6]], ((1, 3), (4, 6))),
        ([], ()),
        (None, None),
        ([[1, 7]], None),
        ([[3, 3]], None),
        ([[1, 4], [3, 6]], None),
        ([[True, 3]], None),
        ([1, 3], None),
        ({"runs": [[1, 3]]}, None),
    ],
    ids=[
        "runs",
        "none-listed",
        "undeclared",
        "past-the-text",
        "empty-run",
        "overlapping",
        "not-a-count",
        "not-a-pair",
        "not-a-list",
    ],
)
def test_declared_list_lines_reads_ordered_runs_within_the_digest(
    declared: object,
    runs: tuple[tuple[int, int], ...] | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run that is not an ordered `[start, end)` pair within the digest's lines makes
    the whole declaration unread, so a hand-back keeps its leading lines, and the
    warning names the step and its tool."""
    meta = {} if declared is None else {DIGEST_LIST_LINES_META_KEY: declared}

    with caplog.at_level(logging.WARNING, logger="harness.pipeline.execution.artifacts"):
        read = declared_list_lines(meta, "a\nb\nc\nd\ne\nf", step_id="aid", tool="get_data")

    assert read == runs
    malformed = declared is not None and runs is None
    assert [(record.levelno, record.args[:2]) for record in caplog.records] == (
        [(logging.WARNING, ("aid", "get_data"))] if malformed else []
    )
