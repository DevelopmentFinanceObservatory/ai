"""Materialise artifacts and rendering identities named by a v1 manifest."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Callable, Mapping
from typing import Any

import pyarrow as pa
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import normal_groupby
from common.materialisation.store import MaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.service.call_limit import CallDeadline
from common.service.row_budget import RowClaim
from dfo_frame_grammar import FrameError, frame_sha256, mint_content_version

from data_mcp.frames.parse import frame_from_parquet_bytes
from data_mcp.frames.register import (
    MaterialisationOutcome,
    _claimed_rows,
    _put,
    _put_canonical,
    _unparseable,
    logger,
)
from data_mcp.get_data.manifest import ArtifactEntry, Manifest
from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.settings import Settings

# apis marks the rendering of a file it rendered after a failed graph metadata read with
# `metadata: "incomplete"` (apis' `render.incomplete_rendering`). No request sends it.
METADATA_KEY = "metadata"
METADATA_INCOMPLETE = "incomplete"


def _mints_content_version(ref: FrameRef) -> Callable[[str], ToolRefusal | None]:
    """The `verify` of a v1 canonical frame: its rows must mint `ref.content_version`, so
    the frame held under an apis service pair is the one its token names."""

    def verify(rows_sha256: str) -> ToolRefusal | None:
        minted = mint_content_version(frame_sha256=rows_sha256)
        if minted == ref.content_version:
            return None
        logger.warning(
            "the canonical frame of %s/%s re-mints %s",
            ref.spec_id,
            ref.content_version,
            minted,
        )
        return ToolRefusal.upstream_response_unusable(
            detail=f"the canonical frame of {ref.spec_id} hashes to {minted!r}, "
            f"not to its content_version {ref.content_version!r}"
        )

    return verify


async def verify_parse_and_register(
    *,
    fetched: bytes,
    artifact_digest: str,
    canonical: bool,
    ref: FrameRef,
    manifest: Manifest,
    options: Mapping[str, Any],
    stamp: str | None,
    settings: Settings,
    writer: str,
    store: MaterialisationStore,
    kinds_asked: bool,
    write_deadline: CallDeadline | None,
) -> MaterialisationOutcome:
    """Verify `fetched` against `artifact_digest`, bound and parse it into a
    `Frame`, and register the result under `ref` before `write_deadline` -- or the
    outcome for whichever step failed. A `canonical` artifact is decoded in the canonical
    layout and registered only when its rows mint `ref.content_version`
    (`_put_canonical`), any other is validated cell by cell (`_parse_and_register`).

    The artifact's rows are claimed from the process's frame row budget
    (`common.service.row_budget`) once its footer gives their count, and held through the parse
    and until the store write ends; a claim that does not fit refuses
    `service_unavailable`. Before the claim, a call that asks for the party kinds
    (`kinds_asked`) refuses when the footer's columns hold a flow party role without that
    role's kind column (`data_mcp.frames.fetch.kind_columns_refusal`), so no such frame is stored
    or recorded.
    """
    refused = _digest_refusal(fetched, artifact_digest=artifact_digest, ref=ref)
    if refused is not None:
        return refused
    claim = _claimed_rows(fetched, ref=ref, settings=settings, kinds_asked=kinds_asked)
    if isinstance(claim, MaterialisationOutcome):
        return claim
    with claim:
        if canonical:
            return await _put_canonical(
                fetched,
                ref=ref,
                verify=_mints_content_version(ref),
                trace=lambda _rows_sha256: _mint_trace(
                    manifest, options=options, stamp=stamp, ref=ref, rendered_content_version=None
                ),
                writer=writer,
                store=store,
                claim=claim,
                write_deadline=write_deadline,
            )
        return await _parse_and_register(
            fetched=fetched,
            record_rendered=settings.frame_store_verify_content_version,
            ref=ref,
            manifest=manifest,
            options=options,
            stamp=stamp,
            writer=writer,
            store=store,
            claim=claim,
            write_deadline=write_deadline,
        )


def _digest_refusal(
    fetched: bytes, *, artifact_digest: str, ref: FrameRef
) -> MaterialisationOutcome | None:
    """The refusal of `fetched` when it does not hash to `artifact_digest`, else `None`."""
    computed_digest = f"sha256:{hashlib.sha256(fetched).hexdigest()}"
    if computed_digest == artifact_digest:
        return None
    logger.warning(
        "fetched bytes for %s/%s do not hash to the "
        "advertised artifact_digest (advertised %s, computed %s)",
        ref.spec_id,
        ref.content_version,
        artifact_digest,
        computed_digest,
    )
    return MaterialisationOutcome(
        status="refused",
        attempts=1,
        refusal=ToolRefusal.upstream_response_unusable(
            detail="the fetched artifact bytes do not hash to the manifest's "
            f"advertised artifact_digest {artifact_digest!r}; "
            f"computed {computed_digest!r}"
        ),
    )


def _mint_trace(
    manifest: Manifest,
    *,
    options: Mapping[str, Any],
    stamp: str | None,
    ref: FrameRef,
    rendered_content_version: str | None,
) -> MaterialisationTrace:
    """The trace a v1 mint's frame is stored with. It keeps the mint's `options`,
    `stamp`, the digest `ref` is named by (`_named_digest`) and the manifest's
    `content_version`, which together name `ref` (`frame_ref_for_options`)."""
    return MaterialisationTrace(
        upstream_trace=manifest.trace,
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options=dict(options),
        enrichment_stamp=stamp,
        artifact_digest=_named_digest(manifest, options=options, ref=ref),
        dataset_content_version=manifest.content_version,
        rendered_content_version=rendered_content_version,
    )


async def _parse_and_register(
    *,
    fetched: bytes,
    record_rendered: bool,
    ref: FrameRef,
    manifest: Manifest,
    options: Mapping[str, Any],
    stamp: str | None,
    writer: str,
    store: MaterialisationStore,
    claim: RowClaim,
    write_deadline: CallDeadline | None,
) -> MaterialisationOutcome:
    """Parse the rendering `fetched` into a `Frame`, validated cell by cell
    (`frame_from_parquet_bytes`), and register it under its derived pair `ref`, unchecked,
    before `write_deadline`, or the outcome for whichever step failed. `claim` holds the
    frame's rows until the store write ends, even when it outlives `write_deadline`.

    With `record_rendered`, set while the frame store checks content versions on read, the
    trace also keeps the frame's own `content_version`, the one value its rows can be
    checked against, since its pair hashes none of them.
    """
    try:
        frame = frame_from_parquet_bytes(fetched)
        minted = mint_content_version(frame_sha256=frame_sha256(frame)) if record_rendered else None
    except (FrameError, pa.ArrowException, KeyError) as exc:
        return _unparseable(exc)
    return await _put(
        frame,
        ref=ref,
        trace=_mint_trace(
            manifest, options=options, stamp=stamp, ref=ref, rendered_content_version=minted
        ),
        writer=writer,
        store=store,
        claim=claim,
        write_deadline=write_deadline,
    )


def _requested_digest(manifest: Manifest, *, options: Mapping[str, Any]) -> str | None:
    """The `artifact_digest` of the artifact a frame minted with `options` is read from
    (`select_requested_artifact`), or `None` when the manifest lists none."""
    artifact = select_requested_artifact(manifest, options=options)
    return None if artifact is None else artifact.artifact_digest


def _named_digest(manifest: Manifest, *, options: Mapping[str, Any], ref: FrameRef) -> str | None:
    """The digest `ref` is named by (`frame_ref_for`), which its mint record keeps: the
    requested artifact's for a rendering, and `None` for the version's canonical frame,
    which `ref` names by the manifest's own pair."""
    if ref == FrameRef(
        spec_id=manifest.definition.spec_id, content_version=manifest.content_version
    ):
        return None
    return _requested_digest(manifest, options=options)


def select_requested_artifact(
    manifest: Manifest, *, options: Mapping[str, Any]
) -> ArtifactEntry | None:
    """The artifact whose `rendering` equals the mint request's `options` with their
    `columns` sorted (`canonical_columns`), else the one whose `rendering` equals `options`
    as sent, else the first whose `rendering` equals them under their normal form
    (`_normal_rendering`), else its incomplete twin (`is_incomplete_rendering`) whose
    `complete_rendering` does, or `None`.

    apis stores each artifact's `rendering` as the request's options with unset
    fields left out, `columns` and `groupby.by` in the order sent (dfo-apis
    `render.artifact_rendering`), and a manifest lists every rendering stored under its
    pair: other callers' groupby sums and column selections sit beside the requested
    one, in no set order. Two orders of one `columns` or one `by` hold the same cells
    and rows, and `frame_ref_for` names both by one pair, so they are matched as one
    rendering. A version can hold a file for each order of one `columns`, and dfo-apis
    reads a root's file under its `columns` sorted (`root_options.mint_options`) and
    refuses a root pinned to another file. So the sorted file is taken whatever order
    the request sent, and the digest a frame's mint record pins is the file its root
    reads. A root that states a `groupby` is read with no pin check, so a `by` sent in
    another order reads the file rendered for that order where one is listed. A
    manifest whose own artifact has expired lists none that matches.

    apis links a file whose graph metadata read failed under its incomplete rendering,
    and lists it alone when no complete file of that rendering is linked. That file is
    read under its own digest (`frame_ref_for`), so its frame stays apart from a
    complete one, and `get_data` warns that its labels or types are incomplete.
    """
    sorted_columns = canonical_columns(options)
    wanted = _normal_rendering(options)
    return (
        next((a for a in manifest.artifacts if a.rendering == sorted_columns), None)
        or next((a for a in manifest.artifacts if a.rendering == options), None)
        or next(
            (a for a in manifest.artifacts if _normal_rendering(a.rendering) == wanted),
            None,
        )
        or next(
            (
                a
                for a in manifest.artifacts
                if is_incomplete_rendering(a.rendering)
                and _normal_rendering(complete_rendering(a.rendering)) == wanted
            ),
            None,
        )
    )


def canonical_columns(rendering: Mapping[str, Any]) -> dict[str, Any]:
    """`rendering` with a frame layout's `columns` sorted and each listed once, as dfo-apis
    reads a root's file (`root_options.mint_options`) and `root_rendering` states it.
    A pivot, which apis refuses beside the frame layout, writes its columns in the order
    listed, so another layout's `columns` are kept as written, as are `columns` that
    are no list of names."""
    columns = rendering.get("columns")
    if (
        rendering.get("layout") != "frame"
        or not isinstance(columns, list)
        or not all(isinstance(column, str) for column in columns)
    ):
        return dict(rendering)
    return {**rendering, "columns": sorted(set(columns))}


def _normal_rendering(rendering: Mapping[str, Any]) -> dict[str, Any]:
    """`rendering` with its `columns` sorted (`canonical_columns`) and `groupby.by` sorted
    (`normal_groupby`), so two orders of one `columns` or one `by` compare equal. A
    `groupby` whose `by` is no list of names is kept as written."""
    normal = canonical_columns(rendering)
    groupby = normal.get("groupby")
    if isinstance(groupby, Mapping):
        with contextlib.suppress(ValueError):
            normal["groupby"] = normal_groupby(groupby)
    return normal


def is_incomplete_rendering(rendering: Mapping[str, Any]) -> bool:
    """Whether apis linked the file of `rendering` after a failed graph metadata read
    (apis' `render.incomplete_rendering`): `rendering` carries `metadata: "incomplete"`."""
    return rendering.get(METADATA_KEY) == METADATA_INCOMPLETE


def complete_rendering(rendering: Mapping[str, Any]) -> dict[str, Any]:
    """`rendering` without its `metadata` member: the rendering a request for its file
    sends (apis' `render.complete_rendering`)."""
    return {key: value for key, value in rendering.items() if key != METADATA_KEY}
