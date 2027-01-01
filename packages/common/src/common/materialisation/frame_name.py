"""The pair a frame of a rendering is stored under, derived from the dataset pair and the options
that shape the frame.

`frame_ref_for` is the one rule. apis' `analysis_roots.frame_ref_for` names root frames by the same
preimage with its render format in place of the artifact digest, so the two name a rendering's frame
apart.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

import rfc8785

from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import normal_groupby

# The tokens apis expands to a `{column}_{token}` column for every party column of a flow table.
# Sorted, as dfo-apis reads a root's columns, so a mint that sends them as listed links the file a
# root of its frame reads.
KIND_COLUMNS: tuple[str, ...] = ("party_class", "party_kind", "party_whole")

# Asks apis for a flow frame without the group totals of the party roles its identity leaves open.
# Sent only when true, and apis records it in the artifact's `rendering` only then.
WITHOUT_PARTY_TOTALS = "without_party_totals"


def requests_kinds(columns: Iterable[str]) -> bool:
    return not set(KIND_COLUMNS).isdisjoint(columns)


def frame_ref_for(
    *,
    spec_id: str,
    content_version: str,
    columns: tuple[str, ...] = (),
    groupby: Mapping[str, Any] | None = None,
    without_party_totals: bool = False,
    enrichment_stamp: str | None = None,
    artifact_digest: str | None = None,
) -> FrameRef:
    """The reference of the frame minted from `{spec_id, content_version}` with these options.

    apis keeps one `content_version` for every rendering, so any but the default one is named by a
    hash of its options, and two renderings are two frames in the insert-only store. The preimage's
    form fixes stored names, so it must not change. A groupby or a cut is named even where apis
    mints a version for it: data-mcp cannot tell, and a recipe replays the cut.

    `enrichment_stamp` and `artifact_digest` name the facts and the file the cells came from, since
    apis keeps the `content_version` when either changes, and the store would serve the old cells.
    """
    ref = FrameRef(spec_id=spec_id, content_version=content_version)
    if not columns and groupby is None and not without_party_totals:
        return ref
    preimage: dict[str, Any] = {"columns": sorted(columns), "content_version": content_version}
    if groupby is not None:
        preimage["groupby"] = normal_groupby(groupby)
    if without_party_totals:
        preimage[WITHOUT_PARTY_TOTALS] = True
    if enrichment_stamp is not None and requests_kinds(columns):
        preimage["enrichment_stamp"] = enrichment_stamp
    if artifact_digest is not None:
        preimage["artifact_digest"] = artifact_digest
    rendering = rfc8785.dumps(preimage)
    return FrameRef(
        spec_id=spec_id, content_version=f"cv_{hashlib.sha256(rendering).hexdigest()[:32]}"
    )


def frame_ref_for_options(
    *,
    spec_id: str,
    content_version: str,
    options: Mapping[str, Any],
    enrichment_stamp: str | None = None,
    artifact_digest: str | None = None,
) -> FrameRef:
    """`options` is a mint's `options` as sent. Raises `ValueError` as `frame_ref_for` does."""
    return frame_ref_for(
        spec_id=spec_id,
        content_version=content_version,
        columns=tuple(options.get("columns") or ()),
        groupby=options.get("groupby"),
        without_party_totals=options.get(WITHOUT_PARTY_TOTALS) is True,
        enrichment_stamp=enrichment_stamp,
        artifact_digest=artifact_digest,
    )
