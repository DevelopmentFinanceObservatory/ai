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
    parse_manifest,
)
from harness.pipeline.surface.capabilities import Extract

from .conftest import CONTENT_VERSION, RESULT_FRAME, SPEC_KENYA

ManifestFactory = Callable[..., dict[str, Any]]


def test_a_verbs_pair_is_read_as_a_frame_reference() -> None:
    frame = extract_frame_ref(Extract.FRAME_REF_PAIR, RESULT_FRAME)

    assert (frame.spec_id, frame.content_version) == (
        RESULT_FRAME["spec_id"],
        RESULT_FRAME["content_version"],
    )


def test_a_retrievals_frame_reference_is_read_beside_its_manifest(
    manifest: ManifestFactory,
) -> None:
    """A frame minted with extra columns is held under a `content_version` of its
    own, so the manifest's own pair is not the frame's reference."""
    typed = {"spec_id": SPEC_KENYA, "content_version": "cv_" + "9" * 32}

    frame = extract_frame_ref(Extract.FRAME_REF_FROM_MANIFEST, manifest(frame_ref=typed))

    assert (frame.spec_id, frame.content_version) == (SPEC_KENYA, typed["content_version"])
    assert manifest()["content_version"] == CONTENT_VERSION


def test_a_manifest_stating_no_frame_reference_is_refused(manifest: ManifestFactory) -> None:
    result = {key: value for key, value in manifest().items() if key != "frame_ref"}

    with pytest.raises(ArtifactError, match="valid frame reference"):
        extract_frame_ref(Extract.FRAME_REF_FROM_MANIFEST, result)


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
        (Extract.FRAME_REF_FROM_MANIFEST, {"schema_version": 1}, "not a manifest"),
        (
            Extract.SPEC_IDS_FROM_ENVELOPE,
            {"status": "definite"},
            "does not yield a frame reference",
        ),
    ],
    ids=["missing", "half-a-pair", "malformed-pair", "not-a-manifest", "wrong-extractor"],
)
def test_a_result_that_carries_no_frame_reference_is_refused(
    extract: Extract, content: dict[str, Any] | None, expected: str
) -> None:
    with pytest.raises(ArtifactError, match=expected):
        extract_frame_ref(extract, content)


def test_parse_manifest_reads_the_series_count(manifest: ManifestFactory) -> None:
    parsed = parse_manifest(manifest())

    assert parsed.series_count == 1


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


def test_declared_shape_is_all_none_for_a_manifest() -> None:
    # `get_data`'s structured result is a `Manifest`, which carries none of
    # the three fields a `VerbResult` declares.
    assert declared_shape({"schema_version": 1, "coverage": {"rows": 10}}) == (None, None, None)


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
