"""The frame names dfo-apis pins its own naming rule to.

`fixtures/frames/rendering_name_vectors.json` is a copy of dfo-apis'
`tests/datasets_api/rendering_name_vectors.json`, which dfo-apis' `test_rendering_names`
asserts its `frame_name.link_name` against. Each vector lists a manifest's artifacts, the
options `get_data` minted with, the artifact it reads and the frame pair it names. Here
`get_data`'s naming (`data_mcp.frames.register._ref_or_refusal`, `frame_ref_for`) must give
every pair, and so must the check `common.materialisation.records.record_lookup.named_record` makes of the
answer dfo-apis names the frame by, so a drift on either side fails one repository's
tests.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.apis.models import RenderingName
from common.materialisation.frame_name import requests_kinds
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.records.record_lookup import _record_of, set_record_lookup
from common.materialisation.records.record_verdict import frame_verdict
from common.materialisation.rendering import unread_options
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from data_mcp.frames.register import (
    _named_stamp,
    _ref_or_refusal,
    complete_rendering,
    resolved_options,
    select_requested_artifact,
)
from data_mcp.get_data.manifest import ArtifactEntry

_VECTORS: list[dict[str, Any]] = json.loads(
    (
        Path(__file__).parent.parent / "fixtures" / "frames" / "rendering_name_vectors.json"
    ).read_text()
)["vectors"]

_LOGGER = logging.getLogger("caller")
# The members of a listed file `get_data` names a frame from.
_LISTED_MEMBERS = ("artifact_digest", "rendering", "enrichment_stamp")

# The members a name row keeps of a file's rendering (dfo-apis `frame_name.link_name`).
_NAMED_MEMBERS = ("columns", "groupby", "without_party_totals")


def _manifest(vector: dict[str, Any]) -> Any:
    """The parts of a manifest `get_data` names a frame from."""
    return SimpleNamespace(
        definition=SimpleNamespace(spec_id=vector["spec_id"]),
        content_version=vector["content_version"],
        artifacts=[
            ArtifactEntry(
                bytes=1,
                media_type="application/vnd.apache.parquet",
                created_at="2026-11-17T16:07:02+00:00",
                tier="working",
                **{key: artifact[key] for key in _LISTED_MEMBERS if key in artifact},
            )
            for artifact in vector["artifacts"]
        ],
    )


@pytest.mark.parametrize("vector", _VECTORS, ids=[vector["name"] for vector in _VECTORS])
def test_get_data_names_each_vectors_frame(vector: dict[str, Any]) -> None:
    manifest = _manifest(vector)
    options = vector["options"]

    selected = select_requested_artifact(manifest, options=options)
    ref = _ref_or_refusal(manifest, options=options, stamp=_named_stamp(manifest, options=options))

    assert selected is not None
    assert selected.artifact_digest == vector["selected_artifact_digest"]
    assert ref == FrameRef(**vector["frame"])


def test_a_manifest_pair_out_of_frame_ref_shape_refuses_without_its_text() -> None:
    """A spec_id outside `FrameRef`'s pattern refuses with a count of the fields that
    did not match; the id itself, pydantic's text and its docs link stay out."""
    vector = _VECTORS[0] | {"spec_id": "not a spec id <script>"}
    manifest = _manifest(vector)

    outcome = _ref_or_refusal(manifest, options=vector["options"], stamp=None)

    assert not isinstance(outcome, FrameRef)
    assert outcome.refusal is not None
    assert outcome.refusal.code == "upstream_error"
    assert outcome.refusal.fix["detail"] == (
        "1 field in the mint response did not match the shape this service expects"
    )
    assert "<script>" not in outcome.refusal.message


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


# dfo-apis' default enrichment of a flow version (`tests/datasets_api/test_mint_default_enrichment
# .py`, `_FRAME` and `_FLOW`): apis resolves `enrichment: "default"` to these columns before it
# renders, and the file's `rendering` names them with no `enrichment`
# (`render.artifact_rendering`, `default_enrichment.resolve_enrichment`). With the cut, the
# rendering also holds `without_party_totals: true`.
_APIS_FRAME = {"format": "parquet", "bundle": False, "layout": "frame"}
_APIS_FLOW = [
    "financingProvider_type",
    "financingRecipient_type",
    "party_class",
    "party_kind",
    "party_whole",
]
_EVERY_PARTY = json.loads(
    (
        Path(__file__).parent.parent / "fixtures" / "get_data" / "mint_crs_health_every_party.json"
    ).read_text()
)["kinds"]
_STATISTICS_FILE = {"artifact_digest": "sha256:" + "9" * 64, "rendering": {"statistics": "series"}}
_PLACE_TYPES_CUT = {
    "content_version": "cv_" + "c" * 32,
    "spec_id": "spec_" + "c" * 32,
    "options": {**DEFAULT_MINT_OPTIONS, "enrichment": "default", "without_party_totals": True},
    "artifacts": [
        {
            "artifact_digest": "sha256:" + "1" * 64,
            "enrichment_stamp": "5" * 64,
            "rendering": {**_APIS_FRAME, "columns": _APIS_FLOW, "without_party_totals": True},
        },
        _STATISTICS_FILE,
    ],
}
_RECORDED_KINDS_CUT_SUM = {
    "content_version": _EVERY_PARTY["manifest"]["content_version"],
    "spec_id": _EVERY_PARTY["manifest"]["definition"]["spec_id"],
    "options": _EVERY_PARTY["options"],
    "artifacts": _EVERY_PARTY["manifest"]["artifacts"],
}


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


@pytest.fixture
def _lookup_cleared() -> Iterator[None]:
    yield
    set_record_lookup(None)
    set_store(None)


@pytest.mark.usefixtures("_lookup_cleared")
@pytest.mark.parametrize(
    "mint",
    [_PLACE_TYPES_CUT, _RECORDED_KINDS_CUT_SUM],
    ids=["place-types-with-cut", "recorded-kinds-cut-sum"],
)
async def test_a_named_frame_reads_as_get_datas_own_record_of_it(mint: dict[str, Any]) -> None:
    """The record `get_data` stores for a mint (`resolved_options` of the options it sent)
    and the one dfo-apis' name of the same frame gives state the same rendering."""
    manifest = _manifest(mint)
    options = resolved_options(mint["options"], manifest=manifest)
    stamp = _named_stamp(manifest, options=options)
    frame = _ref_or_refusal(manifest, options=options, stamp=stamp)
    assert isinstance(frame, FrameRef)
    file = select_requested_artifact(manifest, options=options)
    assert file is not None
    dataset = FrameRef(spec_id=mint["spec_id"], content_version=mint["content_version"])
    stored = InMemoryMaterialisationStore()
    await stored.put_mint_record(
        MintRecord(
            frame=frame,
            dataset=dataset,
            options=dict(options),
            enrichment_stamp=stamp,
            artifact_digest=file.artifact_digest,
        )
    )
    raw_file = next(a for a in mint["artifacts"] if a["artifact_digest"] == file.artifact_digest)
    name = _name_answer(mint, frame, raw_file)

    def apis(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=name)

    set_record_lookup(
        LiveApisClient(base_url="http://apis.test", transport=httpx2.MockTransport(apis))
    )
    set_store(InMemoryMaterialisationStore())
    named = (await frame_verdict(frame.spec_id, frame.content_version, logger=_LOGGER)).stated
    set_store(stored)
    recorded = (await frame_verdict(frame.spec_id, frame.content_version, logger=_LOGGER)).stated

    assert named is not None
    assert recorded is not None
    assert named.record.options == recorded.record.options
    assert unread_options(named.record) == unread_options(recorded.record) == []
    assert named.rendering == recorded.rendering
