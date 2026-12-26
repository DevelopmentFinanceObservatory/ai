"""Tests for `GcsMaterialisationStore` against an injected fake client --
never the real `google.cloud.storage.Client()`, whose construction can
reach the metadata server for Application Default Credentials.

Hand-written fakes, structurally typed against this module's own narrow
Protocols, backed by plain dicts.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast, override

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.materialisation.frame_codec import frame_to_parquet_bytes
from common.materialisation.frame_name import frame_ref_for_options
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.legacy.anchor_record import (
    AnchorRecord,
    AnchorRecordIntegrityError,
    encode_anchor_record,
)
from common.materialisation.records.mint_record import MintRecord, encode_mint_record
from common.materialisation.store import (
    FrameExpired,
    FrameIntegrityError,
    FrameListing,
    FrameTooLarge,
)
from common.materialisation.stores import gcs as gcs_store
from common.materialisation.stores.gcs import GcsMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.materialisation.trace_codec import encode_trace
from common.service import lifecycle
from common.service.threads import StoreClosedError
from dfo_frame_grammar import (
    ComposedUnit,
    Frame,
    FrameError,
    StatVarPart,
    UnitRequest,
    canonical_frame_bytes,
    canonical_frame_schema,
    frame_sha256,
    mint_content_version,
)
from testkit.gcs import FakeBlob, FakeBucket

_BUCKET = "dev-fin-observatory-frames"
_WRITTEN_PREFIX = "frames/v5"


@dataclass(frozen=True)
class _FakeListedBlob:
    name: str
    time_created: datetime | None


class _FakeStorageClient:
    """Fakes the narrow `_StorageClient` interface `stores/gcs.py` calls through.

    `objects`/`metadata` are plain dicts, exposed so a test can pass the
    same pair to a second, independently constructed fake client -- standing
    in for a second store instance reading what a first instance, before a
    restart, wrote.
    """

    def __init__(
        self,
        objects: dict[str, bytes] | None = None,
        metadata: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.objects: dict[str, bytes] = objects if objects is not None else {}
        self.metadata: dict[str, dict[str, str]] = metadata if metadata is not None else {}
        self.created: dict[str, datetime] = {}
        self.closed = False

    def bucket(self, name: str) -> FakeBucket:
        assert name == _BUCKET
        return FakeBucket(self.objects, self.metadata)

    def list_blobs(self, bucket_or_name: str, *, prefix: str) -> list[_FakeListedBlob]:
        """Every object under `prefix`, in name order as a bucket lists them, created
        at the instant `created` gives its name."""
        assert bucket_or_name == _BUCKET
        return [
            _FakeListedBlob(name=name, time_created=self.created.get(name))
            for name in sorted(self.objects)
            if name.startswith(prefix)
        ]

    def close(self) -> None:
        self.closed = True


def _ref() -> FrameRef:
    return FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32)


def _frame() -> Frame:
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:USA",
                "time_period": "2020",
                "value": 100.5,
                "unit": "dcid:USDollar",
            }
        ],
    )


def _two_row_frame() -> Frame:
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:USA",
                "time_period": str(2020 + offset),
                "value": 100.5,
                "unit": "dcid:USDollar",
            }
            for offset in range(2)
        ],
    )


def _trace(ref: FrameRef) -> MaterialisationTrace:
    return MaterialisationTrace(
        upstream_trace={"graph_revision": "gr_1"},
        spec_id=ref.spec_id,
        content_version=ref.content_version,
    )


async def test_open_reads_the_recorded_row_count_without_downloading_and_read_returns_the_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller claims the rows `open` reports before any byte of the frame is downloaded."""
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=_FakeStorageClient())
    ref = _ref()
    frame = _frame()
    await store.put(ref, frame=frame, trace=_trace(ref), writer="writer-1")
    downloads: list[str] = []
    download = FakeBlob.download_as_bytes

    def _counting_download(self: FakeBlob) -> bytes:
        downloads.append(self._name)
        return download(self)

    monkeypatch.setattr(FakeBlob, "download_as_bytes", _counting_download)

    held = await store.open(ref)

    assert held is not None
    assert (held.num_rows, downloads) == (1, [])
    read_frame, read_trace = await held.read(max_rows=1)
    assert canonical_frame_bytes(read_frame) == canonical_frame_bytes(frame)
    assert read_trace == _trace(ref)
    assert downloads == [_object_name(ref, prefix=_WRITTEN_PREFIX)]


async def test_put_records_the_frames_row_count_beside_its_digest_and_writer() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()

    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")

    assert client.metadata[_object_name(ref, prefix=_WRITTEN_PREFIX)]["frame_rows"] == "1"


async def test_open_reports_no_row_count_for_an_object_stored_without_one() -> None:
    """An object written before `put` recorded a row count reads back under any claim
    its footer fits."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client, max_frame_rows=7)
    ref = _ref()
    _store_table(client, _object_name(ref, prefix=_WRITTEN_PREFIX), _frame().table, ref)

    held = await store.open(ref)

    assert held is not None
    assert held.num_rows is None
    read_frame, _ = await held.read(max_rows=1)
    assert read_frame.num_rows == 1


async def test_read_refuses_a_footer_over_the_claim_before_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller that claimed fewer rows than an object without a recorded count holds
    is refused with the footer's count, and nothing decodes the object."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    _store_table(client, _object_name(ref, prefix=_WRITTEN_PREFIX), _two_row_frame().table, ref)

    def _fail_if_called(data: bytes) -> Frame:
        raise AssertionError("the decode must not run past the claim")

    monkeypatch.setattr(gcs_store, "frame_from_verified_parquet_bytes", _fail_if_called)
    held = await store.open(ref)
    assert held is not None

    with pytest.raises(FrameTooLarge, match=r"has 2 rows, over this read's 1-row limit"):
        await held.read(max_rows=1)


async def test_open_refuses_a_recorded_row_count_over_the_ceiling_before_downloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    objects: dict[str, bytes] = {}
    metadata: dict[str, dict[str, str]] = {}
    ref = _ref()
    writer_store = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=_FakeStorageClient(objects, metadata)
    )
    await writer_store.put(ref, frame=_two_row_frame(), trace=_trace(ref), writer="writer-1")
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=_FakeStorageClient(objects, metadata), max_frame_rows=1
    )

    def _fail_if_called(self: FakeBlob) -> bytes:
        raise AssertionError("download_as_bytes must not run past the recorded row count")

    monkeypatch.setattr(FakeBlob, "download_as_bytes", _fail_if_called)

    with pytest.raises(FrameTooLarge, match=r"2 rows.*1-row ceiling"):
        await store.open(ref)


async def test_read_refuses_an_object_with_no_recorded_count_over_the_row_ceiling() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client, max_frame_rows=1)
    ref = _ref()
    _store_table(client, _object_name(ref, prefix=_WRITTEN_PREFIX), _two_row_frame().table, ref)
    held = await store.open(ref)
    assert held is not None

    with pytest.raises(FrameTooLarge, match=r"2 rows.*1-row ceiling"):
        await held.read(max_rows=5)


async def test_read_refuses_an_object_whose_footer_contradicts_its_recorded_row_count() -> None:
    """The claim a caller took covers the recorded count, so a footer holding more
    rows than that is refused before anything decodes it."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    await store.put(ref, frame=_two_row_frame(), trace=_trace(ref), writer="writer-1")
    client.metadata[_object_name(ref, prefix=_WRITTEN_PREFIX)]["frame_rows"] = "1"
    held = await store.open(ref)
    assert held is not None
    assert held.num_rows == 1

    with pytest.raises(FrameIntegrityError, match="has 2 rows, not the 1"):
        await held.read(max_rows=1)


async def test_open_refuses_a_recorded_row_count_that_is_not_a_count() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")
    client.metadata[_object_name(ref, prefix=_WRITTEN_PREFIX)]["frame_rows"] = "-1"

    with pytest.raises(FrameIntegrityError, match="not a count"):
        await store.open(ref)


async def test_read_raises_frame_expired_for_an_object_deleted_after_open() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")
    held = await store.open(ref)
    assert held is not None
    del client.objects[_object_name(ref, prefix=_WRITTEN_PREFIX)]

    with pytest.raises(FrameExpired):
        await held.read(max_rows=1)


async def test_open_returns_none_for_a_pair_never_registered() -> None:
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=_FakeStorageClient())

    assert await store.open(_ref()) is None


async def test_put_is_idempotent_on_a_412() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()

    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")
    # A second put under the identical ref must not raise, and must not
    # disturb what the first write recorded.
    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-2")

    result = await store.get(ref)
    assert result is not None


async def test_a_second_store_instance_over_the_same_bucket_reads_what_the_first_wrote() -> None:
    """Stands in for a process restart: a fresh `GcsMaterialisationStore`,
    constructed over a fresh fake client sharing the first client's own
    backing dicts, reads the pair back with no knowledge of the first
    store instance."""
    objects: dict[str, bytes] = {}
    metadata: dict[str, dict[str, str]] = {}
    ref = _ref()
    frame = _frame()
    trace = _trace(ref)

    first_store = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=_FakeStorageClient(objects, metadata)
    )
    await first_store.put(ref, frame=frame, trace=trace, writer="writer-1")

    second_store = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=_FakeStorageClient(objects, metadata)
    )
    result = await second_store.get(ref)

    assert result is not None
    round_tripped_frame, round_tripped_trace = result
    assert canonical_frame_bytes(round_tripped_frame) == canonical_frame_bytes(frame)
    assert round_tripped_trace == trace


async def test_get_returns_none_for_a_pair_never_registered() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)

    result = await store.get(_ref())

    assert result is None


async def test_get_raises_frame_integrity_error_on_a_digest_mismatch() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    frame_object_name = _object_name(ref, prefix=_WRITTEN_PREFIX)
    _store_table(client, frame_object_name, _frame().table, ref)
    # Tamper with the stored bytes directly, standing in for bit rot or a
    # tampered object -- the recorded sha256 in the blob's metadata no
    # longer matches.
    client.objects[frame_object_name] = client.objects[frame_object_name] + b"\x00"

    with pytest.raises(FrameIntegrityError, match="recorded sha256"):
        await store.get(ref)


async def test_verify_content_version_on_read_raises_on_a_mismatch() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=lambda frame: "cv_" + "z" * 32,
    )
    ref = _ref()
    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")

    with pytest.raises(FrameIntegrityError):
        await store.get(ref)


async def test_verify_content_version_on_read_passes_on_a_match() -> None:
    client = _FakeStorageClient()
    ref = _ref()
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=lambda frame: ref.content_version,
    )
    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")

    result = await store.get(ref)

    assert result is not None


@pytest.mark.parametrize("order", [[1, 0], [0, 0]], ids=["out-of-order", "duplicated"])
async def test_verify_content_version_on_read_refuses_rows_no_frame_holds(
    order: list[int],
) -> None:
    """The decoder wraps the canonical schema and trusts the rows, so the recompute
    is what finds them out of order."""
    client = _FakeStorageClient()
    ref = _ref()
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=lambda frame: mint_content_version(frame_sha256=frame_sha256(frame)),
    )
    table = _two_row_frame().table.take(order)
    _store_table(client, _object_name(ref, prefix=_WRITTEN_PREFIX), table, ref)

    with pytest.raises(FrameIntegrityError) as raised:
        await store.get(ref)

    assert raised.value.ref == ref
    assert isinstance(raised.value.__cause__, FrameError)
    assert raised.value.__cause__.category == "row_key_not_increasing"


def _derive(frame: Frame) -> str:
    return mint_content_version(frame_sha256=frame_sha256(frame))


_TYPED = {"format": "parquet", "columns": ["reporter_type"]}


@pytest.mark.parametrize(
    "dataset_content_version",
    ["cv_" + "b" * 32, "cv_" + "c" * 32],
    ids=["the-root-pair-itself", "another-pair"],
)
async def test_verify_content_version_on_read_refuses_rendering_inputs_naming_another_ref(
    dataset_content_version: str,
) -> None:
    """A trace whose options, stamp and digest do not name the reference from the apis
    pair it records refuses, so a root frame's trace cannot claim a rendering's rows."""
    client = _FakeStorageClient()
    ref = _ref()
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=_derive,
    )
    trace = MaterialisationTrace(
        upstream_trace={},
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options=_TYPED,
        dataset_content_version=dataset_content_version,
        rendered_content_version=_derive(_frame()),
    )
    await store.put(ref, frame=_frame(), trace=trace, writer="writer-1")

    with pytest.raises(FrameIntegrityError):
        await store.get(ref)


@pytest.mark.parametrize(
    ("rendered", "served"),
    [(_derive(_frame()), True), ("cv_" + "z" * 32, False), (None, False)],
    ids=["its-rows", "other-rows", "none-recorded"],
)
async def test_verify_content_version_on_read_checks_a_v2_canonical_frame_against_its_rows(
    rendered: str | None, served: bool
) -> None:
    """A `/v2` version's `cv_` hashes the dataset beside the rows, so its canonical
    frame recomputes to the rows' `cv_` its trace records, never to `ref`."""
    client = _FakeStorageClient()
    ref = _ref()
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=_derive,
    )
    trace = MaterialisationTrace(
        upstream_trace={},
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options={},
        dataset_content_version=ref.content_version,
        v2_version=True,
        rendered_content_version=rendered,
    )
    await store.put(ref, frame=_frame(), trace=trace, writer="writer-1")

    if served:
        assert await store.get(ref) is not None
    else:
        with pytest.raises(FrameIntegrityError):
            await store.get(ref)


async def test_verify_content_version_on_read_refuses_a_rendering_whose_trace_records_no_pair() -> (
    None
):
    """A trace with no apis pair expects the reference's own `content_version`, so a
    rendering stored before the trace recorded one is refused."""
    client = _FakeStorageClient()
    ref = _ref()
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=_derive,
    )
    trace = MaterialisationTrace(
        upstream_trace={}, spec_id=ref.spec_id, content_version=ref.content_version, options=_TYPED
    )
    await store.put(ref, frame=_frame(), trace=trace, writer="writer-1")

    with pytest.raises(FrameIntegrityError):
        await store.get(ref)


async def test_verify_content_version_on_read_refuses_a_changed_root_frame_whose_trace_reads_as_legacy() -> (
    None
):
    """Rewriting a canonical frame's footer trace into the legacy rendering form
    (rendering options, no apis pair) does not waive the check on its rows."""
    client = _FakeStorageClient()
    ref = FrameRef(spec_id=_ref().spec_id, content_version=_derive(_frame()))
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=_derive,
    )
    changed = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:USA",
                "time_period": "2020",
                "value": 101.5,
                "unit": "dcid:USDollar",
            }
        ],
    )
    trace = MaterialisationTrace(
        upstream_trace={}, spec_id=ref.spec_id, content_version=ref.content_version, options=_TYPED
    )
    await store.put(ref, frame=changed, trace=trace, writer="writer-1")

    with pytest.raises(FrameIntegrityError):
        await store.get(ref)


async def test_verify_content_version_on_read_serves_a_rendering_minted_with_the_check_off(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A rendering whose trace records the apis pair but no rendered content_version has
    nothing its rows can be checked against, so it is served and logged."""
    client = _FakeStorageClient()
    dataset_cv = "cv_" + "c" * 32
    ref = frame_ref_for_options(spec_id=_ref().spec_id, content_version=dataset_cv, options=_TYPED)
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=_derive,
    )
    trace = MaterialisationTrace(
        upstream_trace={},
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        options=_TYPED,
        dataset_content_version=dataset_cv,
    )
    await store.put(ref, frame=_frame(), trace=trace, writer="writer-1")

    with caplog.at_level("WARNING", logger=gcs_store.logger.name):
        assert await store.get(ref) is not None

    assert any(ref.content_version in record.getMessage() for record in caplog.records)


def test_constructor_requires_derive_content_version_when_verification_is_on() -> None:
    with pytest.raises(ValueError, match="derive_content_version"):
        GcsMaterialisationStore(
            bucket_name=_BUCKET, client=_FakeStorageClient(), verify_content_version_on_read=True
        )


async def test_aclose_closes_the_injected_client() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)

    await store.aclose()

    assert client.closed is True


class _BlockedDownloadClient(_FakeStorageClient):
    """A client whose downloads block on `release` once `entered` is set, and whose
    `close` records whether a download is still blocked, then sets `release`, so no
    download outlives the test."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.downloading = 0
        self.blocked_at_close: list[bool] = []

    def blocking_download(self, blob: FakeBlob) -> bytes:
        self.downloading += 1
        self.entered.set()
        self.release.wait()
        self.downloading -= 1
        return _DOWNLOAD(blob)

    @override
    def close(self) -> None:
        self.blocked_at_close.append(self.downloading > 0)
        self.release.set()
        super().close()


_DOWNLOAD = FakeBlob.download_as_bytes


async def _read_left_running(
    monkeypatch: pytest.MonkeyPatch, client: _BlockedDownloadClient
) -> GcsMaterialisationStore:
    """A store over `client` with one read cancelled while its download blocks on a
    worker thread."""
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=cast("Any", client))
    ref = _ref()
    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")
    held = await store.open(ref)
    assert held is not None

    def blocking_download(blob: FakeBlob) -> bytes:
        return client.blocking_download(blob)

    monkeypatch.setattr(FakeBlob, "download_as_bytes", blocking_download)
    reading = asyncio.ensure_future(held.read(max_rows=1))
    await asyncio.to_thread(client.entered.wait)
    reading.cancel()
    await asyncio.gather(reading, return_exceptions=True)
    return store


async def test_aclose_closes_the_client_only_once_a_read_on_a_worker_thread_ends(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A read whose caller was cancelled runs on in its worker thread. `aclose` waits for
    it before it closes the client the read downloads through; the download ends once
    the store logs that it waits."""
    client = _BlockedDownloadClient()
    store = await _read_left_running(monkeypatch, client)

    class _Releasing(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if "worker threads" in record.getMessage():
                client.release.set()

    caplog.set_level(logging.INFO, logger=gcs_store.logger.name)
    handler = _Releasing()
    gcs_store.logger.addHandler(handler)
    try:
        await store.aclose()
    finally:
        gcs_store.logger.removeHandler(handler)

    assert client.blocked_at_close == [False]
    assert client.closed is True


async def test_aclose_leaves_the_client_open_when_a_read_outlives_the_shutdown_deadline(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """At the shutdown deadline a read still running on its worker thread leaves the
    client open, logged at WARNING, and a call after the close refuses."""
    monkeypatch.setattr(lifecycle, "SHUTDOWN_BUDGET_S", 0.0)
    client = _BlockedDownloadClient()
    store = await _read_left_running(monkeypatch, client)

    with caplog.at_level(logging.WARNING, logger=gcs_store.logger.name):
        await store.aclose()
    client.release.set()

    assert (client.closed, client.blocked_at_close) == (False, [])
    assert [record.getMessage() for record in caplog.records] == [
        "frame store: 1 call(s) on worker threads still running at the shutdown deadline; "
        "its client is left open"
    ]
    with pytest.raises(StoreClosedError):
        await store.open(_ref())


async def test_put_refuses_an_over_row_ceiling_frame_and_writes_nothing() -> None:
    """A frame over `max_frame_rows` is refused before any object is
    created -- unlike the read-time ceilings below, this doesn't need a
    separate fixture producing the oversized bytes; it fires the moment
    `put` sees the frame's own row count. Insert-only writes mean a frame
    that landed anyway would be unreadable forever: no later `put` could
    replace it, and every later `get` would raise this same `FrameTooLarge`.
    """
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client, max_frame_rows=1)
    ref = _ref()
    over_ceiling_frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:USA",
                "time_period": str(2020 + offset),
                "value": 100.5,
                "unit": "dcid:USDollar",
            }
            for offset in range(2)
        ],
    )

    with pytest.raises(FrameTooLarge, match=r"2 rows.*1-row ceiling"):
        await store.put(ref, frame=over_ceiling_frame, trace=_trace(ref), writer="writer-1")

    assert client.objects == {}
    assert client.metadata == {}


async def test_get_refuses_an_over_row_ceiling_frame_without_decoding_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row ceiling is now also enforced at `put` (see
    `test_put_refuses_an_over_row_ceiling_frame_and_writes_nothing` above),
    so the over-ceiling object this test needs already stored is written
    through a second, permissive-ceiling store sharing the same backing
    dicts -- standing in for an object that landed under a looser ceiling
    (or before this store's own ceiling was lowered) and is now read back
    through a store configured with a stricter one.
    """
    objects: dict[str, bytes] = {}
    metadata: dict[str, dict[str, str]] = {}
    ref = _ref()
    over_ceiling_frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:USA",
                "time_period": str(2020 + offset),
                "value": 100.5,
                "unit": "dcid:USDollar",
            }
            for offset in range(2)
        ],
    )
    writer_store = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=_FakeStorageClient(objects, metadata)
    )
    await writer_store.put(ref, frame=over_ceiling_frame, trace=_trace(ref), writer="writer-1")

    store = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=_FakeStorageClient(objects, metadata), max_frame_rows=1
    )

    def _fail_if_called(data: bytes) -> Frame:
        raise AssertionError("no decoder may run past the row ceiling check")

    monkeypatch.setattr(
        "common.materialisation.stores.gcs.frame_from_verified_parquet_bytes", _fail_if_called
    )

    with pytest.raises(FrameTooLarge, match=r"2 rows.*1-row ceiling"):
        await store.get(ref)


async def test_get_refuses_an_over_column_ceiling_frame() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client, max_columns=3)
    ref = _ref()
    # `stat_var`, `time_period`, `value`, `unit`, `reporter`, `recipient` --
    # six columns, over a three-column ceiling.
    over_ceiling_frame = Frame.build(
        role_keys=["reporter", "recipient"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:USA",
                "recipient": "dcid:BGD",
                "time_period": "2020",
                "value": 100.5,
                "unit": "dcid:USDollar",
            }
        ],
    )
    await store.put(ref, frame=over_ceiling_frame, trace=_trace(ref), writer="writer-1")

    with pytest.raises(FrameTooLarge, match=r"columns.*3-column ceiling"):
        await store.get(ref)


async def test_get_refuses_an_oversized_object_before_downloading_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client, max_encoded_bytes=10)
    ref = _ref()
    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")

    def _fail_if_called(self: FakeBlob) -> bytes:
        raise AssertionError("download_as_bytes must not run past the size ceiling check")

    monkeypatch.setattr(FakeBlob, "download_as_bytes", _fail_if_called)

    with pytest.raises(FrameTooLarge, match="byte ceiling"):
        await store.get(ref)


async def test_get_refuses_a_one_row_object_over_the_uncompressed_size_ceiling() -> None:
    """A single outsized cell can compress to a small on-disk footprint
    (Parquet's own dictionary/RLE encoding collapses a repeated character
    string well) while still fully materialising to its real size once
    decoded -- the row-count ceiling alone never sees this, since the frame
    is one row."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=client, max_uncompressed_bytes=1_000_000
    )
    ref = _ref()
    huge_cell_frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "x" * (20 * 1024 * 1024),
                "time_period": "2020",
                "value": 100.5,
                "unit": "dcid:USDollar",
            }
        ],
    )
    await store.put(ref, frame=huge_cell_frame, trace=_trace(ref), writer="writer-1")

    with pytest.raises(FrameTooLarge, match="uncompressed"):
        await store.get(ref)


async def test_get_raises_frame_integrity_error_for_a_mismatched_envelope_reference() -> None:
    """Stands in for a stored object whose envelope was written for a
    different pair than the one it's filed under -- bucket-side
    tampering, or misfiling under the wrong object name."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    other_ref = FrameRef(spec_id="spec_" + "c" * 32, content_version="cv_" + "d" * 32)
    mismatched_envelope = {
        "ref": {"spec_id": other_ref.spec_id, "content_version": other_ref.content_version},
        "trace": encode_trace(_trace(other_ref)),
    }
    frame_bytes = frame_to_parquet_bytes(
        _frame(),
        metadata={"envelope": json.dumps(mismatched_envelope).encode("utf-8")},
    )
    frame_object_name = _object_name(ref, prefix=_WRITTEN_PREFIX)
    client.objects[frame_object_name] = frame_bytes
    client.metadata[frame_object_name] = {"frame_sha256": hashlib.sha256(frame_bytes).hexdigest()}

    with pytest.raises(FrameIntegrityError, match="different reference"):
        await store.get(ref)


async def test_put_propagates_a_non_precondition_upload_failure() -> None:
    """An upload failure that isn't a 412 (already-exists) race must
    propagate out of `put`, not be swallowed alongside the idempotent case
    `contextlib.suppress(PreconditionFailed)` handles."""

    class _FailingBlob(FakeBlob):
        def upload_from_string(
            self, data: bytes, *, content_type: str, if_generation_match: int
        ) -> None:
            raise RuntimeError("upload failed")

    class _FailingBucket(FakeBucket):
        def blob(self, name: str) -> FakeBlob:
            return _FailingBlob(self._objects, self._metadata_store, name)

    class _FailingClient(_FakeStorageClient):
        def bucket(self, name: str) -> FakeBucket:
            assert name == _BUCKET
            return _FailingBucket(self.objects, self.metadata)

    client = _FailingClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()

    with pytest.raises(RuntimeError, match="upload failed"):
        await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")

    # Nothing landed -- a single insert-only write either lands the whole
    # object or nothing, so `get` sees a plain miss.
    result = await store.get(ref)
    assert result is None


def _object_name(ref: FrameRef, *, prefix: str) -> str:
    return f"{prefix}/{ref.spec_id}/{ref.content_version}.parquet"


def _store_table(client: _FakeStorageClient, name: str, table: pa.Table, ref: FrameRef) -> None:
    """Writes `table` under `name` with a valid envelope and digest, as `put`
    would, so every check before decoding passes."""
    envelope = {
        "ref": {"spec_id": ref.spec_id, "content_version": ref.content_version},
        "trace": encode_trace(_trace(ref)),
    }
    sink = io.BytesIO()
    pq.write_table(
        table.replace_schema_metadata({"envelope": json.dumps(envelope).encode("utf-8")}), sink
    )
    client.objects[name] = sink.getvalue()
    client.metadata[name] = {"frame_sha256": hashlib.sha256(sink.getvalue()).hexdigest()}


def _every_unit_frame() -> Frame:
    """One row for each form a `unit` cell takes: none, a ref, a converted unit, a
    composed unit over a ref and a StatVar, and a composed unit over two converted
    units."""
    forms: list[object] = [
        None,
        "dcid:USDollar",
        {"currency": "USD", "prices": "constant", "base_year": 2015},
        {"numerator": "dcid:USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
        {
            "numerator": {"currency": "EUR", "prices": "current"},
            "denominator": {"currency": "USD", "prices": "constant", "base_year": 2015},
        },
    ]
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:OdaDisbursedAmount",
                "reporter": "dcid:USA",
                "time_period": str(2020 + offset),
                "value": 100.5 - offset,
                "unit": unit,
            }
            for offset, unit in enumerate(forms)
        ],
    )


def _two_member_unit_table(frame: Frame) -> pa.Table:
    """`frame`'s table with `unit` as `struct<ref, request>`, the layout `frames/v2/`
    held."""
    position = frame.table.schema.get_field_index("unit")
    unit = frame.table.column(position).combine_chunks()
    assert isinstance(unit, pa.StructArray)
    ref, request, composed = unit.flatten()
    assert composed.null_count == len(unit)
    two_member = pa.StructArray.from_arrays(
        [ref, request], names=["ref", "request"], mask=unit.is_null()
    )
    return frame.table.set_column(position, "unit", two_member)


def _struct_composed_part(part: str | UnitRequest | StatVarPart) -> dict[str, object]:
    if isinstance(part, str):
        return {"ref": part}
    if isinstance(part, UnitRequest):
        return {"request": part.as_json()}
    return {"stat_var": part.stat_var}


def _struct_composed_cell(cell: object) -> dict[str, object] | None:
    if cell is None:
        return None
    if isinstance(cell, ComposedUnit):
        return {
            "composed": {
                "numerator": _struct_composed_part(cell.numerator),
                "denominator": _struct_composed_part(cell.denominator),
            }
        }
    return _struct_composed_part(cast("str | UnitRequest", cell))


def _struct_composed_unit_table(frame: Frame) -> pa.Table:
    """`frame`'s rows with `unit`'s `composed` member as `struct<numerator,
    denominator>`, each side a `struct<ref, request, stat_var>`: the layout of the
    `frames/v3/` objects written before `composed` became JCS text."""
    request = pa.struct(
        [
            pa.field("currency", pa.string()),
            pa.field("prices", pa.string()),
            pa.field("base_year", pa.int64()),
        ]
    )
    part = pa.struct(
        [
            pa.field("ref", pa.string()),
            pa.field("request", request),
            pa.field("stat_var", pa.string()),
        ]
    )
    unit_type = pa.struct(
        [
            pa.field("ref", pa.string()),
            pa.field("request", request),
            pa.field(
                "composed",
                pa.struct([pa.field("numerator", part), pa.field("denominator", part)]),
            ),
        ]
    )
    position = frame.columns.index("unit")
    cells = [_struct_composed_cell(row[position]) for row in frame.rows]
    return frame.table.set_column(
        frame.table.schema.get_field_index("unit"), "unit", pa.array(cells, type=unit_type)
    )


def _flow_frame(*, kind_suffix: str) -> Frame:
    """Two recipients and a total, each party's kind in `financingProvider{kind_suffix}`
    and `financingRecipient{kind_suffix}`."""
    provider_kind, recipient_kind = (f"{role}{kind_suffix}" for role in _FLOW_ROLES)
    return Frame.build(
        role_keys=[*_FLOW_ROLES, provider_kind, recipient_kind],
        rows=[
            {
                "stat_var": "dcid:X",
                "financingProvider": "dcid:country/FRA",
                "financingRecipient": recipient,
                provider_kind: "party",
                recipient_kind: kind,
                "time_period": "2022",
                "value": value,
                "unit": "dcid:USDollar",
            }
            for recipient, kind, value in [
                ("dcid:country/MAR", "party", 600.0),
                ("dcid:country/IND", "party", 400.0),
                ("dcid:DACAfrica", "total", 5400.0),
            ]
        ],
    )


_FLOW_ROLES = ("financingProvider", "financingRecipient")


async def test_get_renames_a_legacy_kind_column_to_the_party_kind_column() -> None:
    """A flow frame minted before the rename reads as the frame a current mint of the same
    rows builds, and the content-version check sees the stored column."""
    client = _FakeStorageClient()
    ref = _ref()
    legacy = _flow_frame(kind_suffix="_kind")
    current = _flow_frame(kind_suffix="_party_kind")
    assert legacy.columns != current.columns
    checked: list[tuple[str, ...]] = []

    def derive_content_version(frame: Frame) -> str:
        checked.append(frame.columns)
        return ref.content_version

    store = GcsMaterialisationStore(
        bucket_name=_BUCKET,
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=derive_content_version,
    )
    _store_table(client, _object_name(ref, prefix=_WRITTEN_PREFIX), legacy.table, ref)

    result = await store.get(ref)

    assert result is not None
    assert checked == [legacy.columns]
    assert result[0] == current
    assert canonical_frame_bytes(result[0]) == canonical_frame_bytes(current)


async def test_put_writes_the_canonical_table_under_the_v5_prefix_and_get_reads_it_back() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    frame = _every_unit_frame()

    await store.put(ref, frame=frame, trace=_trace(ref), writer="writer-1")
    name = _object_name(ref, prefix="frames/v5")
    stored_schema = pq.read_schema(io.BytesIO(client.objects[name]))
    result = await store.get(ref)

    assert list(client.objects) == [name]
    assert stored_schema == canonical_frame_schema(frame.columns)
    assert result is not None
    assert result[0] == frame
    assert result[0].table.schema.metadata is None
    assert canonical_frame_bytes(result[0]) == canonical_frame_bytes(frame)
    assert frame_sha256(result[0]) == frame_sha256(frame)
    assert result[1] == _trace(ref)


@pytest.mark.parametrize("prefix", ["frames/v4", "frames/v3", "frames/v2", "frames/v1"])
async def test_an_object_held_only_under_an_older_prefix_is_a_miss(prefix: str) -> None:
    """The object holds the canonical table and passes every byte check, so only
    its prefix keeps it out."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    name = _object_name(ref, prefix=prefix)
    _store_table(client, name, _frame().table, ref)
    client.created[name] = datetime(2026, 9, 14, tzinfo=UTC)

    assert await store.open(ref) is None
    assert await store.get(ref) is None
    assert await store.get_trace(ref) is None
    assert await store.list_frames() == []


def _float32_value_table() -> pa.Table:
    table = _frame().table
    position = table.schema.get_field_index("value")
    return table.set_column(position, "value", table.column("value").cast(pa.float32()))


def _text_unit_table() -> pa.Table:
    """`_frame()`'s rows with `unit` as JSON text and no `status`, the layout
    `frames/v1/` held."""
    table = _frame().table.drop_columns("status")
    position = table.schema.get_field_index("unit")
    texts = [
        None if cell is None else json.dumps(cell)
        for cell in _frame().table.column("unit").to_pylist()
    ]
    return table.set_column(position, "unit", pa.array(texts, type=pa.string()))


async def test_get_widens_an_object_whose_unit_is_the_two_member_struct() -> None:
    """The grammar reads the `struct<ref, request>` layout `frames/v2/` held as the
    canonical frame, so the object reads back as the frame it stores."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    frame = _frame()
    _store_table(
        client, _object_name(ref, prefix=_WRITTEN_PREFIX), _two_member_unit_table(frame), ref
    )

    result = await store.get(ref)

    assert result is not None
    assert result[0] == frame
    assert canonical_frame_bytes(result[0]) == canonical_frame_bytes(frame)


@pytest.mark.parametrize(
    "table",
    [
        pytest.param(_text_unit_table, id="text-unit"),
        pytest.param(_float32_value_table, id="float32-value"),
        pytest.param(
            lambda: _struct_composed_unit_table(_every_unit_frame()), id="struct-composed-unit"
        ),
    ],
)
async def test_get_refuses_an_object_whose_schema_is_not_the_canonical_one(
    table: Callable[[], pa.Table],
) -> None:
    """Each object passes every byte check under `frames/v5/` and holds rows the
    grammar reads in some layout: a text-layout object (JSON-text `unit`, no
    `status`), the canonical columns with a `float32` value, and the
    struct-composed `unit` struct. The decoder wraps only the canonical schema
    and the stored `unit` layouts the grammar widens, so each refuses."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    _store_table(client, _object_name(ref, prefix=_WRITTEN_PREFIX), table(), ref)

    with pytest.raises(FrameIntegrityError) as raised:
        await store.get(ref)

    assert raised.value.ref == ref
    assert isinstance(raised.value.__cause__, FrameError)
    assert raised.value.__cause__.category == "schema_violation"


async def test_get_trace_reads_the_trace_without_decoding_a_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=_FakeStorageClient())
    ref = _ref()
    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")

    def _fail_if_called(data: bytes) -> Frame:
        raise AssertionError("reading a trace decodes no frame")

    monkeypatch.setattr(gcs_store, "frame_from_verified_parquet_bytes", _fail_if_called)

    assert await store.get_trace(ref) == _trace(ref)


async def test_get_trace_returns_none_for_a_miss_and_checks_the_stored_bytes() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()

    assert await store.get_trace(ref) is None

    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")
    client.objects[_object_name(ref, prefix=_WRITTEN_PREFIX)] += b"tampered"
    with pytest.raises(FrameIntegrityError, match="sha256"):
        await store.get_trace(ref)


def _mint_record(ref: FrameRef, *, scope: dict[str, object] | None = None) -> MintRecord:
    return MintRecord(
        frame=ref,
        dataset=FrameRef(spec_id=ref.spec_id, content_version="cv_" + "d" * 32),
        options={"format": "parquet", "bundle": False, "layout": "frame"},
        scope=scope or {},
    )


async def test_a_mint_record_is_written_beside_a_frame_the_bucket_already_holds() -> None:
    """The frame's object is insert-only, so the record is an object of its own, and a
    second store over the same bucket reads it back."""
    objects: dict[str, bytes] = {}
    metadata: dict[str, dict[str, str]] = {}
    store = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=_FakeStorageClient(objects, metadata)
    )
    ref = _ref()
    await store.put(ref, frame=_frame(), trace=_trace(ref), writer="writer-1")
    frame_bytes = objects[_object_name(ref, prefix=_WRITTEN_PREFIX)]

    assert await store.get_mint_record(ref) is None
    await store.put_mint_record(_mint_record(ref))

    record_name = f"mints/v5/{ref.spec_id}/{ref.content_version}.json"
    assert objects == {
        _object_name(ref, prefix=_WRITTEN_PREFIX): frame_bytes,
        record_name: encode_mint_record(_mint_record(ref)),
    }
    restarted = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=_FakeStorageClient(objects, metadata)
    )
    assert await restarted.get_mint_record(ref) == _mint_record(ref)


async def test_the_first_mint_record_written_under_a_pair_stands() -> None:
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=_FakeStorageClient())
    ref = _ref()

    await store.put_mint_record(_mint_record(ref))
    await store.put_mint_record(_mint_record(ref, scope={"window": {"kind": "all"}}))

    assert await store.get_mint_record(ref) == _mint_record(ref)


@pytest.mark.parametrize(
    ("stored", "reason"),
    [
        (b"not json", "does not decode"),
        (
            encode_mint_record(
                _mint_record(FrameRef(spec_id="spec_" + "f" * 32, content_version="cv_" + "b" * 32))
            ),
            "names a different reference",
        ),
    ],
    ids=["undecodable", "misfiled"],
)
async def test_a_stored_mint_record_that_is_wrong_raises_frame_integrity_error(
    stored: bytes, reason: str
) -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    client.objects[f"mints/v5/{ref.spec_id}/{ref.content_version}.json"] = stored

    with pytest.raises(FrameIntegrityError, match=reason) as raised:
        await store.get_mint_record(ref)

    assert raised.value.ref == ref


async def test_list_frames_names_every_frame_object_oldest_first_and_downloads_none() -> None:
    """A bucket lists by name, so the order comes from each object's creation time. An
    object under an older layout prefix, a mint record, and a name that is no frame's
    are left out."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    start = datetime(2026, 9, 14, tzinfo=UTC)
    root = _ref()
    derived = FrameRef(spec_id="ops_" + "1" * 32, content_version="ocv_" + "2" * 32)
    both = FrameRef(spec_id="ops_" + "0" * 32, content_version="ocv_" + "3" * 32)
    older = FrameRef(spec_id="ops_" + "4" * 32, content_version="ocv_" + "5" * 32)
    written = {
        _object_name(derived, prefix="frames/v5"): 2,
        _object_name(root, prefix="frames/v5"): 0,
        _object_name(older, prefix="frames/v4"): 1,
        _object_name(both, prefix="frames/v5"): 5,
        _object_name(both, prefix="frames/v3"): 1,
        f"mints/v5/{root.spec_id}/{root.content_version}.json": 0,
        "frames/v5/not-a-frame/ocv_x.parquet": 0,
        "frames/v5/stray.txt": 0,
    }
    for name, day in written.items():
        client.objects[name] = b"never read"
        client.created[name] = start + timedelta(days=day)

    assert await store.list_frames() == [
        FrameListing(ref=root, created_at=start),
        FrameListing(ref=derived, created_at=start + timedelta(days=2)),
        FrameListing(ref=both, created_at=start + timedelta(days=5)),
    ]


def _anchor_record(*, period: str = "2023", rule: str = "half1") -> AnchorRecord:
    return AnchorRecord(
        populations=[{"spec_id": _ref().spec_id, "bindings": {"reporter": ["dcid:USA"]}}],
        roots=[_ref()],
        rule=rule,
        period=period,
        left_out=[{"root": 0, "coordinates": {"reporter": "dcid:USA"}}],
    )


async def test_an_anchor_record_is_one_object_under_its_key_and_the_first_stands() -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    record = _anchor_record()

    assert await store.get_anchor_record(record.anchor_key) is None
    await store.put_anchor_record(record)
    await store.put_anchor_record(_anchor_record(period="2022"))

    assert client.objects == {f"anchors/v5/{record.anchor_key}.json": encode_anchor_record(record)}
    restarted = GcsMaterialisationStore(
        bucket_name=_BUCKET, client=_FakeStorageClient(client.objects, client.metadata)
    )
    assert await restarted.get_anchor_record(record.anchor_key) == record
    assert await restarted.list_frames() == []


@pytest.mark.parametrize(
    ("stored", "reason"),
    [
        (b"not json", "does not decode"),
        (encode_anchor_record(_anchor_record(rule="half2")), "hashes to a different key"),
    ],
    ids=["undecodable", "misfiled"],
)
async def test_a_stored_anchor_record_that_is_wrong_raises_its_integrity_error(
    stored: bytes, reason: str
) -> None:
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    key = _anchor_record().anchor_key
    client.objects[f"anchors/v5/{key}.json"] = stored

    with pytest.raises(AnchorRecordIntegrityError, match=reason) as raised:
        await store.get_anchor_record(key)

    assert raised.value.anchor_key == key


async def test_records_held_only_under_the_older_prefixes_are_misses() -> None:
    """Each record decodes and names the pair it is read under, so only its prefix
    keeps it out."""
    client = _FakeStorageClient()
    store = GcsMaterialisationStore(bucket_name=_BUCKET, client=client)
    ref = _ref()
    anchor = _anchor_record()
    client.objects[f"mints/v1/{ref.spec_id}/{ref.content_version}.json"] = encode_mint_record(
        _mint_record(ref)
    )
    client.objects[f"anchors/v1/{anchor.anchor_key}.json"] = encode_anchor_record(anchor)

    assert await store.get_mint_record(ref) is None
    assert await store.get_anchor_record(anchor.anchor_key) is None
