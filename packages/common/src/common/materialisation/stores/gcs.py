"""GCS-backed `MaterialisationStore`, one insert-only object per reference.

A pair is content-addressed, so a 412 means the same bytes are already stored, and is a success. The
trace rides in the Parquet file's metadata, so a frame never exists without it. Retention is the
bucket's lifecycle rule alone, and a deleted pair reads as one never registered.

Digests and the envelope catch bit rot, truncated writes and misfiling. They are no defence against
an actor with write access to the bucket, who can patch both.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import logging
import re
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import TYPE_CHECKING, Protocol, cast

import pyarrow.parquet as pq
from dfo_analysis_engine.vocabulary.place_type import PARTY_ROLES, kind_column
from dfo_frame_grammar import Frame, FrameError
from google.api_core.exceptions import NotFound, PreconditionFailed
from google.cloud import storage
from pydantic import ValidationError

from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from common.materialisation.frame_name import frame_ref_for_options
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import (
    MintRecord,
    decode_mint_record,
    encode_mint_record,
)
from common.materialisation.store import (
    FrameExpired,
    FrameIntegrityError,
    FrameListing,
    FrameTooLarge,
    HeldFrame,
)
from common.materialisation.trace import MaterialisationTrace
from common.materialisation.trace_codec import decode_trace, encode_trace
from common.service.lifecycle import LIFECYCLE
from common.service.threads import ThreadCalls

if TYPE_CHECKING:
    from common.materialisation.trace import StoredFrameTrace

logger = logging.getLogger(__name__)

_PARQUET_CONTENT_TYPE = "application/octet-stream"
_RECORD_CONTENT_TYPE = "application/json"
_SHA256_METADATA_KEY = "frame_sha256"
_WRITER_METADATA_KEY = "writer"
_ROWS_METADATA_KEY = "frame_rows"
_ENVELOPE_METADATA_KEY = "envelope"

# Constructor defaults, never threaded from a service's settings: several services build a store
# over one bucket, and per-service ceilings would let them diverge on what it serves.

# The default of the `max_frame_rows` setting too. A service may set a lower one, and claims and
# reads at that.
_DEFAULT_MAX_FRAME_ROWS = 250_000

# A frame has well under a dozen columns. This bounds a role set that could grow without limit.
_DEFAULT_MAX_COLUMNS = 64

# Checked against `blob.size` before the download. At `_DEFAULT_MAX_FRAME_ROWS` rows it allows 268
# bytes a row, and a row whose every text were unique would need about 180. The envelope counts
# within it.
_DEFAULT_MAX_ENCODED_BYTES = 64 * 1024 * 1024

# The encoded ceiling cannot catch a few highly compressible, oversized cells, which materialise to
# their real size when decoded.
_DEFAULT_MAX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024


class _Blob(Protocol):
    metadata: dict[str, str] | None
    size: int | None

    def upload_from_string(
        self, data: bytes, *, content_type: str, if_generation_match: int
    ) -> object: ...
    def download_as_bytes(self) -> bytes: ...
    def reload(self) -> None: ...


class _Bucket(Protocol):
    def blob(self, name: str) -> _Blob: ...


class _ListedBlob(Protocol):
    name: str
    time_created: datetime | None


class _StorageClient(Protocol):
    """The client's annotations are uneven, and a test's fake is checked against this instead."""

    def bucket(self, name: str) -> _Bucket: ...
    def list_blobs(self, bucket_or_name: str, *, prefix: str) -> Iterable[_ListedBlob]: ...
    def close(self) -> None: ...


# The layout version of every object this store keeps. It fixes which bytes a pair names, and a
# record describes its pair's frame, so a new frame layout moves the records too. An object under
# another version's prefix is a plain miss, never bytes decoded with the wrong layout.
_LAYOUT = "v5"
_FRAMES_PREFIX = f"frames/{_LAYOUT}"
_MINT_RECORD_PREFIX = f"mints/{_LAYOUT}"


def _with_party_kind_columns(frame: Frame) -> Frame:
    """Serves frames minted before the rename, which the bucket keeps with no age rule: every reader
    looks the column up as `{role}_party_kind`. Raises `FrameError` (`schema_violation`).
    """
    renames = {
        f"{role}_kind": kind_column(role) for role in PARTY_ROLES if f"{role}_kind" in frame.columns
    }
    if not renames:
        return frame
    columns = tuple(renames.get(column, column) for column in frame.columns)
    return Frame.from_table(columns=columns, table=frame.table.rename_columns(list(columns)))


# `FrameRef` decides whether the two ids are a frame's.
_FRAME_OBJECT_NAME = re.compile(
    re.escape(_FRAMES_PREFIX) + r"/(?P<spec_id>[^/]+)/(?P<content_version>[^/]+)\.parquet"
)


def _frame_object_name(ref: FrameRef) -> str:
    return f"{_FRAMES_PREFIX}/{ref.spec_id}/{ref.content_version}.parquet"


def _mint_record_object_name(ref: FrameRef) -> str:
    return f"{_MINT_RECORD_PREFIX}/{ref.spec_id}/{ref.content_version}.json"


class GcsMaterialisationStore:
    """`client` is injected so that a test reaches no bucket: a bare `storage.Client()` asks the
    metadata server for credentials.
    """

    def __init__(
        self,
        *,
        bucket_name: str,
        client: storage.Client | None = None,
        max_frame_rows: int = _DEFAULT_MAX_FRAME_ROWS,
        max_columns: int = _DEFAULT_MAX_COLUMNS,
        max_encoded_bytes: int = _DEFAULT_MAX_ENCODED_BYTES,
        max_uncompressed_bytes: int = _DEFAULT_MAX_UNCOMPRESSED_BYTES,
        verify_content_version_on_read: bool = False,
        derive_content_version: Callable[[Frame], str] | None = None,
    ) -> None:
        if verify_content_version_on_read and derive_content_version is None:
            raise ValueError(
                "verify_content_version_on_read=True requires a derive_content_version callable"
            )
        self._bucket_name = bucket_name
        self._max_frame_rows = max_frame_rows
        self._max_columns = max_columns
        self._max_encoded_bytes = max_encoded_bytes
        self._max_uncompressed_bytes = max_uncompressed_bytes
        # `storage.Client`'s methods have no annotations, so `ty` can't verify it satisfies
        # `_StorageClient`. One cast here beats an ignore comment on every call.
        self._client = cast("_StorageClient", client if client is not None else storage.Client())
        self._calls = ThreadCalls(name="frame store", logger=logger)
        self._verify_content_version_on_read = verify_content_version_on_read
        self._derive_content_version = derive_content_version

    async def put(
        self, ref: FrameRef, *, frame: Frame, trace: StoredFrameTrace, writer: str
    ) -> None:
        await self._calls.run(self._put_one, ref, frame, trace, writer)

    def _put_one(self, ref: FrameRef, frame: Frame, trace: StoredFrameTrace, writer: str) -> None:
        # Writes are insert-only, so a frame over this ceiling would take a name that every later
        # `get` refuses and no later `put` can replace. The other ceilings bound the encoded object,
        # which does not exist yet.
        if frame.num_rows > self._max_frame_rows:
            raise FrameTooLarge(
                ref,
                reason=(
                    f"frame has {frame.num_rows} rows, over this store's "
                    f"{self._max_frame_rows}-row ceiling"
                ),
            )
        bucket = self._client.bucket(self._bucket_name)

        envelope = {
            "ref": {"spec_id": ref.spec_id, "content_version": ref.content_version},
            "trace": encode_trace(trace),
        }
        frame_bytes = frame_to_parquet_bytes(
            frame, metadata={_ENVELOPE_METADATA_KEY: json.dumps(envelope).encode("utf-8")}
        )
        blob = bucket.blob(_frame_object_name(ref))
        blob.metadata = {
            _SHA256_METADATA_KEY: hashlib.sha256(frame_bytes).hexdigest(),
            _WRITER_METADATA_KEY: writer,
            _ROWS_METADATA_KEY: str(frame.num_rows),
        }
        # The object already exists, so another writer won the race with the same bytes.
        with contextlib.suppress(PreconditionFailed):
            blob.upload_from_string(
                frame_bytes, content_type=_PARQUET_CONTENT_TYPE, if_generation_match=0
            )

    async def get(self, ref: FrameRef) -> tuple[Frame, StoredFrameTrace] | None:
        held = await self.open(ref)
        return None if held is None else await held.read(max_rows=self._max_frame_rows)

    async def open(self, ref: FrameRef) -> HeldFrame | None:
        return await self._calls.run(self._open_one, ref)

    def _open_one(self, ref: FrameRef) -> HeldFrame | None:
        blob = self._client.bucket(self._bucket_name).blob(_frame_object_name(ref))
        try:
            # Fetches the size and metadata, so that `_admit` runs before a byte is downloaded.
            blob.reload()
        except NotFound:
            return None
        recorded_rows = self._admit(ref, blob)
        return self._held(ref, blob, recorded_rows)

    def _admit(self, ref: FrameRef, blob: _Blob) -> int | None:
        """The recorded row count, `None` for an object stored without one. Raises before any
        download.
        """
        if blob.size is not None and blob.size > self._max_encoded_bytes:
            raise FrameTooLarge(
                ref,
                reason=(
                    f"stored object is {blob.size} bytes, over the "
                    f"{self._max_encoded_bytes}-byte ceiling"
                ),
            )
        recorded = (blob.metadata or {}).get(_ROWS_METADATA_KEY)
        if recorded is None:
            return None
        if not re.fullmatch(r"[0-9]+", recorded):
            raise FrameIntegrityError(
                ref, reason=f"stored object's recorded row count {recorded!r} is not a count"
            )
        recorded_rows = int(recorded)
        if recorded_rows > self._max_frame_rows:
            raise FrameTooLarge(
                ref,
                reason=(
                    f"stored frame has {recorded_rows} rows, over this "
                    f"store's {self._max_frame_rows}-row ceiling"
                ),
            )
        return recorded_rows

    def _held(self, ref: FrameRef, blob: _Blob, recorded_rows: int | None) -> HeldFrame:
        async def read_in_thread(*, max_rows: int) -> tuple[Frame, StoredFrameTrace]:
            return await self._calls.run(self._read, ref, blob, recorded_rows, max_rows)

        return HeldFrame(num_rows=recorded_rows, read=read_in_thread)

    def _read(
        self,
        ref: FrameRef,
        blob: _Blob,
        recorded_rows: int | None,
        max_rows: int,
    ) -> tuple[Frame, StoredFrameTrace]:
        try:
            frame_bytes = blob.download_as_bytes()
        except NotFound as exc:
            raise FrameExpired(ref) from exc
        trace = self._verify(ref, blob, frame_bytes, recorded_rows, max_rows)
        return self._decode(ref, frame_bytes, trace), trace

    def _verify(
        self,
        ref: FrameRef,
        blob: _Blob,
        frame_bytes: bytes,
        recorded_rows: int | None,
        max_rows: int,
    ) -> StoredFrameTrace:
        """Runs every check on the downloaded bytes before a column is decoded."""
        recorded_digest = (blob.metadata or {}).get(_SHA256_METADATA_KEY)
        if recorded_digest != hashlib.sha256(frame_bytes).hexdigest():
            raise FrameIntegrityError(
                ref, reason="stored object bytes do not match the recorded sha256"
            )

        # The digest covers raw bytes, so a corrupt object is caught even when it is no valid
        # Parquet, and only then is the footer opened.
        parquet_file = pq.ParquetFile(io.BytesIO(frame_bytes))
        file_metadata = parquet_file.metadata
        if recorded_rows is not None and file_metadata.num_rows != recorded_rows:
            raise FrameIntegrityError(
                ref,
                reason=(
                    f"stored frame has {file_metadata.num_rows} rows, not the "
                    f"{recorded_rows} its metadata records"
                ),
            )
        if file_metadata.num_rows > self._max_frame_rows:
            raise FrameTooLarge(
                ref,
                reason=(
                    f"stored frame has {file_metadata.num_rows} rows, over this "
                    f"store's {self._max_frame_rows}-row ceiling"
                ),
            )
        if file_metadata.num_rows > max_rows:
            raise FrameTooLarge(
                ref,
                reason=(
                    f"stored frame has {file_metadata.num_rows} rows, over this "
                    f"read's {max_rows}-row limit"
                ),
            )
        if file_metadata.num_columns > self._max_columns:
            raise FrameTooLarge(
                ref,
                reason=(
                    f"stored frame has {file_metadata.num_columns} columns, over "
                    f"this store's {self._max_columns}-column ceiling"
                ),
            )
        uncompressed_bytes = sum(
            file_metadata.row_group(group).column(column).total_uncompressed_size
            for group in range(file_metadata.num_row_groups)
            for column in range(file_metadata.row_group(group).num_columns)
        )
        if uncompressed_bytes > self._max_uncompressed_bytes:
            raise FrameTooLarge(
                ref,
                reason=(
                    f"stored frame decodes to {uncompressed_bytes} uncompressed bytes, "
                    f"over this store's {self._max_uncompressed_bytes}-byte ceiling -- a "
                    "small on-disk footprint does not bound this"
                ),
            )

        # The envelope is in the footer, and can never be longer than the whole object's ceiling.
        schema_metadata = parquet_file.schema_arrow.metadata or {}
        envelope_bytes = schema_metadata.get(_ENVELOPE_METADATA_KEY.encode("utf-8"))
        if envelope_bytes is None or len(envelope_bytes) > self._max_encoded_bytes:
            raise FrameIntegrityError(ref, reason="stored object carries no valid envelope")
        envelope = json.loads(envelope_bytes)
        envelope_ref = envelope.get("ref", {})
        if (
            envelope_ref.get("spec_id") != ref.spec_id
            or envelope_ref.get("content_version") != ref.content_version
        ):
            raise FrameIntegrityError(
                ref, reason="stored object's envelope names a different reference"
            )
        return decode_trace(envelope["trace"])

    def _decode(self, ref: FrameRef, frame_bytes: bytes, trace: StoredFrameTrace) -> Frame:
        """The decoder trusts the rows, so rows out of order or stored twice are caught only by the
        recompute of `verify_content_version_on_read`.
        """
        try:
            frame = frame_from_verified_parquet_bytes(frame_bytes)
            recomputed = None
            if self._verify_content_version_on_read:
                assert self._derive_content_version is not None  # enforced in __init__
                recomputed = self._derive_content_version(frame)
        except FrameError as exc:
            raise FrameIntegrityError(
                ref, reason=f"stored object does not decode to a frame: {exc}"
            ) from exc
        if self._verify_content_version_on_read:
            expected = _expected_content_version(ref, trace)
            if expected is not None and recomputed != expected:
                raise FrameIntegrityError(
                    ref, reason="recomputed content_version does not match the expected value"
                )
        try:
            return _with_party_kind_columns(frame)
        except FrameError as exc:
            raise FrameIntegrityError(
                ref, reason=f"stored object's legacy party-kind column does not rename: {exc}"
            ) from exc

    async def get_trace(self, ref: FrameRef) -> StoredFrameTrace | None:
        return await self._calls.run(self._trace_of, ref)

    def _trace_of(self, ref: FrameRef) -> StoredFrameTrace | None:
        blob = self._client.bucket(self._bucket_name).blob(_frame_object_name(ref))
        try:
            blob.reload()
        except NotFound:
            return None
        recorded_rows = self._admit(ref, blob)
        try:
            frame_bytes = blob.download_as_bytes()
        except NotFound as exc:
            raise FrameExpired(ref) from exc
        return self._verify(ref, blob, frame_bytes, recorded_rows, self._max_frame_rows)

    async def list_frames(self) -> list[FrameListing]:
        return await self._calls.run(self._list_frames)

    def _list_frames(self) -> list[FrameListing]:
        listings: list[FrameListing] = []
        for blob in self._client.list_blobs(self._bucket_name, prefix=f"{_FRAMES_PREFIX}/"):
            named = _FRAME_OBJECT_NAME.fullmatch(blob.name)
            if named is None or blob.time_created is None:
                continue
            try:
                ref = FrameRef(**named.groupdict())
            except ValidationError:
                continue
            listings.append(FrameListing(ref=ref, created_at=blob.time_created))
        return sorted(
            listings,
            key=lambda listing: (
                listing.created_at,
                listing.ref.spec_id,
                listing.ref.content_version,
            ),
        )

    async def put_mint_record(self, record: MintRecord) -> None:
        await self._calls.run(self._put_mint_record, record)

    def _put_mint_record(self, record: MintRecord) -> None:
        blob = self._client.bucket(self._bucket_name).blob(_mint_record_object_name(record.frame))
        # A record already under this name stands.
        with contextlib.suppress(PreconditionFailed):
            blob.upload_from_string(
                encode_mint_record(record),
                content_type=_RECORD_CONTENT_TYPE,
                if_generation_match=0,
            )

    async def get_mint_record(self, ref: FrameRef) -> MintRecord | None:
        return await self._calls.run(self._mint_record_of, ref)

    def _mint_record_of(self, ref: FrameRef) -> MintRecord | None:
        blob = self._client.bucket(self._bucket_name).blob(_mint_record_object_name(ref))
        try:
            data = blob.download_as_bytes()
        except NotFound:
            return None
        try:
            record = decode_mint_record(data)
        except ValueError as exc:
            raise FrameIntegrityError(
                ref, reason=f"stored mint record does not decode: {exc}"
            ) from exc
        if record.frame != ref:
            raise FrameIntegrityError(ref, reason="stored mint record names a different reference")
        return record

    async def aclose(self) -> None:
        """Waits for running calls until the shutdown's deadline, then closes the client.

        With calls still running it leaves the client open, since closing would break them
        mid-download. A later call raises `StoreClosedError`.
        """
        left = await self._calls.close(until=LIFECYCLE.deadline())
        if left:
            logger.warning(
                "frame store: %d call(s) on worker threads still running at the shutdown "
                "deadline; its client is left open",
                left,
            )
            return
        await asyncio.to_thread(self._client.close)


def _expected_content_version(ref: FrameRef, trace: StoredFrameTrace) -> str | None:
    """The `cv_` the stored frame must recompute to, or `None` for a rendering written with the
    check off, which is logged and served.

    Only a version 1 canonical frame's rows hash to `ref` itself. Any other reference hashes options
    or a dataset beside the rows, so the trace's claim is checked. Raises `FrameIntegrityError` when
    the trace's rendering inputs do not name `ref`, so that options cannot pass a canonical frame
    off as a rendering. A trace with no apis pair expects `ref.content_version`, which refuses a
    rendering of that age.
    """
    if not ref.content_version.startswith("cv_"):
        return trace.frame_content_version
    if not isinstance(trace, MaterialisationTrace):
        return ref.content_version
    if trace.dataset_content_version is None:
        return ref.content_version
    try:
        dataset = FrameRef(spec_id=trace.spec_id, content_version=trace.dataset_content_version)
        named = frame_ref_for_options(
            spec_id=dataset.spec_id,
            content_version=dataset.content_version,
            options=trace.options or {},
            enrichment_stamp=trace.enrichment_stamp,
            artifact_digest=trace.artifact_digest,
        )
    except ValueError as exc:
        raise FrameIntegrityError(
            ref, reason=f"stored trace's rendering inputs name no reference: {exc}"
        ) from exc
    if named != ref:
        raise FrameIntegrityError(
            ref, reason="stored trace's rendering inputs name a different reference"
        )
    if named == dataset:
        if not trace.v2_version:
            return ref.content_version
        # A `/v2` version's `cv_` hashes the dataset beside the rows, so the rows' `cv_` is the
        # trace's.
        if trace.rendered_content_version is None:
            raise FrameIntegrityError(
                ref, reason="stored trace of a /v2 version records no rendered content_version"
            )
        return trace.rendered_content_version
    if trace.rendered_content_version is None:
        logger.warning(
            "frame store: %s/%s is a rendering whose trace records no rendered "
            "content_version, so its rows are served unchecked",
            ref.spec_id,
            ref.content_version,
        )
    return trace.rendered_content_version
