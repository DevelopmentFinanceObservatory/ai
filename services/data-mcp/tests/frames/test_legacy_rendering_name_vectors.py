"""The frame names dfo-apis pins its own naming rule to.

`fixtures/frames/rendering_name_vectors.json` is a copy of dfo-apis'
`tests/datasets_api/rendering_name_vectors.json`, which dfo-apis' `test_rendering_names`
asserts its `frame_name.link_name` against. Each vector lists a manifest's artifacts, the
options a mint was sent, the artifact it reads and the frame pair it names. The check
`common.materialisation.records.legacy.named_record.named_record` makes of the answer dfo-apis
names each frame by must accept every pair, so a drift on either side fails one
repository's tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from common.apis.models import RenderingName
from common.materialisation.frame_name import requests_kinds
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.legacy.named_record import _record_of
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS
from data_mcp.legacy.frames import (
    complete_rendering,
)

_VECTORS: list[dict[str, Any]] = json.loads(
    (
        Path(__file__).parent.parent / "fixtures" / "frames" / "rendering_name_vectors.json"
    ).read_text()
)["vectors"]


# The members a name row keeps of a file's rendering (dfo-apis `frame_name.link_name`).
_NAMED_MEMBERS = ("columns", "groupby", "without_party_totals")


@pytest.mark.parametrize("vector", _VECTORS, ids=[vector["name"] for vector in _VECTORS])
def test_the_lookup_accepts_each_vectors_name(vector: dict[str, Any]) -> None:
    """The answer dfo-apis gives for each vector's frame resolves to the dataset version,
    with the file's complete rendering as options, or the default read's for a version's
    own pair, which names no file."""
    frame = FrameRef(**vector["frame"])
    dataset = FrameRef(spec_id=vector["spec_id"], content_version=vector["content_version"])
    selected = next(
        artifact
        for artifact in vector["artifacts"]
        if artifact["artifact_digest"] == vector["selected_artifact_digest"]
    )
    own_pair = frame == dataset
    answer = _own_pair_answer(vector) if own_pair else _name_answer(vector, frame, selected)
    name = RenderingName(
        spec_id=answer["spec_id"],
        frame_version=answer["frame_version"],
        content_version=answer["content_version"],
        rendering=answer["rendering"],
        artifact_digest=answer["artifact_digest"],
        enrichment_stamp=answer["enrichment_stamp"],
        artifact_rendering=answer["artifact_rendering"],
    )

    record = _record_of(frame, name)

    assert record is not None
    assert record.dataset == dataset
    assert record.options == (
        dict(DEFAULT_MINT_OPTIONS) if own_pair else complete_rendering(selected["rendering"])
    )


def _name_answer(mint: dict[str, Any], frame: FrameRef, file: dict[str, Any]) -> dict[str, Any]:
    """dfo-apis' rendering name answer for `frame` read from the current `file`
    (`frame_name.link_name` and the file's whole linked rendering)."""
    rendering = complete_rendering(file["rendering"])
    members = {key: rendering[key] for key in _NAMED_MEMBERS if rendering.get(key)}
    return {
        "spec_id": mint["spec_id"],
        "frame_version": frame.content_version,
        "content_version": mint["content_version"],
        "rendering": members,
        "artifact_digest": file["artifact_digest"],
        "enrichment_stamp": (
            file.get("enrichment_stamp") if requests_kinds(members.get("columns", ())) else None
        ),
        "artifact_rendering": file["rendering"],
        "current": True,
        "created_at": "2026-12-01T10:00:00Z",
    }


def _own_pair_answer(mint: dict[str, Any]) -> dict[str, Any]:
    """dfo-apis' rendering name answer for a version's own pair, which names no file."""
    return {
        "spec_id": mint["spec_id"],
        "frame_version": mint["content_version"],
        "content_version": mint["content_version"],
        "rendering": {},
        "artifact_digest": None,
        "enrichment_stamp": None,
        "artifact_rendering": None,
        "current": True,
        "created_at": None,
    }
