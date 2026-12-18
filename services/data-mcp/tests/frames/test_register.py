"""Tests for `data_mcp.frames.register`: fetch, parse, and register."""

from __future__ import annotations

import asyncio
import decimal
import hashlib
import io
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.materialisation.frame_codec import (
    frame_to_parquet_bytes,
)
from common.materialisation.frame_name import (
    KIND_COLUMNS,
    frame_ref_for,
    frame_ref_for_options,
    requests_kinds,
)
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.store import FrameIntegrityError, FrameTooLarge, HeldFrame
from common.materialisation.stores import gcs as gcs_store
from common.materialisation.stores.gcs import GcsMaterialisationStore
from common.materialisation.stores.holder import get_store as get_frame_store
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import FRAME_TTL, InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline
from common.service.row_budget import (
    ROW_BUDGET_RETRY_AFTER_S,
    RowBudget,
    row_budget,
    set_row_budget,
)
from data_mcp.frames import parse, register
from data_mcp.frames.register import (
    DegradedReason,
    MaterialisationOutcome,
    register_canonical,
    verify_parse_and_register,
)
from data_mcp.get_data.manifest import Manifest, strip_manifest
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.settings import Settings
from dfo_frame_grammar import (
    ComposedUnit,
    Frame,
    FrameError,
    StatVarPart,
    UnitRequest,
    canonical_frame_schema,
    frame_sha256,
    mint_content_version,
    unit_cell_array,
)
from testkit.clock import FakeClock
from testkit.gcs import FakeBlob, FakeBucket
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.artifacts import content_version_of, digest_of

_SPEC_ID = "spec_" + "1" * 32
_ARTIFACT_DIGEST = "sha256:" + "3" * 64
# The options `get_data` posts for the default rendering.
_OPTIONS: dict[str, object] = {"bundle": False, "format": "parquet", "layout": "frame"}


def _parquet_bytes(
    *,
    role_values: list[str] | None = None,
    time_periods: list[str] | None = None,
    values: list[float] | None = None,
    stat_vars: list[str] | None = None,
) -> bytes:
    """A tiny frame in the canonical layout apis writes a version's canonical
    frame in (`frame_to_parquet_bytes`): `stat_var`, one role column
    (`observationAbout`), `time_period`, `value`, and the null `unit`, facet and
    `status` columns. Every row carries `dcid:Test` unless `stat_vars` names one per
    row. A rendering's decoder (`frame_from_parquet_bytes`) reads it too.
    """
    role_values = role_values if role_values is not None else ["country/FRA"]
    time_periods = time_periods if time_periods is not None else ["2020"]
    values = values if values is not None else [1.5]
    stat_vars = stat_vars or ["dcid:Test"] * len(role_values)
    frame = Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {"stat_var": stat_var, "observationAbout": role, "time_period": period, "value": value}
            for stat_var, role, period, value in zip(
                stat_vars, role_values, time_periods, values, strict=True
            )
        ],
    )
    return frame_to_parquet_bytes(frame)


_CONTENT_VERSION = content_version_of(_parquet_bytes())
_FRAME_REF = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {"artifact_fetch_budget_s": 5.0, "max_frame_rows": 50_000}
    defaults.update(overrides)
    return Settings(**defaults)


async def _register(
    data: bytes | None,
    *,
    artifact_digest: str | None = None,
    manifest: Manifest | None = None,
    settings: Settings | None = None,
    on_load: Callable[[], None] | None = None,
    deadline: CallDeadline | None = None,
    writer: str = "tester",
) -> MaterialisationOutcome:
    """`register_canonical` of the pair `manifest` names (by default one listing
    `artifact_digest`), whose `load_bytes` calls `on_load` and serves `data` checked
    against `artifact_digest` (the digest of `data` by default). With no `data`, a load
    fails the test."""
    manifest = manifest or _manifest(
        artifact_digest=artifact_digest
        or (digest_of(data) if data is not None else _ARTIFACT_DIGEST)
    )
    ref = FrameRef(spec_id=manifest.definition.spec_id, content_version=manifest.content_version)

    async def load(budget_s: float, reason: DegradedReason) -> bytes | MaterialisationOutcome:
        del budget_s, reason
        if data is None:
            raise AssertionError("no load is expected")
        if on_load is not None:
            on_load()
        digest = artifact_digest if artifact_digest is not None else digest_of(data)
        refused = register._digest_refusal(data, artifact_digest=digest, ref=ref)
        return data if refused is None else refused

    return await register_canonical(
        ref,
        load_bytes=load,
        verify=register._mints_content_version(ref),
        trace=lambda _rows_sha256: register._mint_trace(
            manifest, options=_OPTIONS, stamp=None, ref=ref, rendered_content_version=None
        ),
        settings=settings or _settings(),
        writer=writer,
        deadline=deadline,
    )


def _manifest(
    *,
    spec_id: str = _SPEC_ID,
    content_version: str = _CONTENT_VERSION,
    artifact_digest: str = _ARTIFACT_DIGEST,
    trace: dict[str, Any] | None = None,
    renderings: dict[str, dict[str, object]] | None = None,
    stamps: Mapping[str, str] | None = None,
) -> Manifest:
    """A manifest listing one default-rendering artifact under `artifact_digest`, or one
    artifact per `renderings` entry (digest to rendering), in its order, each carrying
    the `enrichment_stamp` `stamps` gives its digest, if any."""
    if renderings is None:
        renderings = {artifact_digest: {"bundle": False, "format": "parquet", "layout": "frame"}}
    payload: dict[str, Any] = {
        "schema_version": 1,
        "content_version": content_version,
        "coverage": {"rows": 1, "dimensions": []},
        "citation": {"text": "OECD DAC2a", "sources": []},
        "trace": trace if trace is not None else {"graph_revision": "g1", "facets": []},
        "warnings": [],
        "artifacts": [
            {
                "artifact_digest": digest,
                "rendering": rendering,
                "bytes": 100,
                "media_type": "application/vnd.apache.parquet",
                "created_at": "2026-08-11T00:00:00+00:00",
                "tier": "working",
                **({"enrichment_stamp": stamps[digest]} if digest in (stamps or {}) else {}),
            }
            for digest, rendering in renderings.items()
        ],
    }
    payload["definition"] = {"schema_version": 1, "spec_id": spec_id, "identity": {}}
    return strip_manifest(payload)


class _RecordingMaterialisationStore:
    """A hand-written fake `common.materialisation.store.MaterialisationStore`:
    pre-seedable, and recording every `open`, `HeldFrame.read`, `put` and
    `put_mint_record` call so a test can assert on the already-held no-op path.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], tuple[Any, Any]] = {}
        self.open_calls: list[FrameRef] = []
        self.reads = 0
        self.put_calls: list[FrameRef] = []
        self.mint_records: list[MintRecord] = []

    async def put_mint_record(self, record: MintRecord) -> None:
        self.mint_records.append(record)

    def seed(self, ref: FrameRef, *, frame: Any = None, trace: Any = None) -> None:
        self._entries[(ref.spec_id, ref.content_version)] = (frame, trace)

    async def put(self, ref: FrameRef, *, frame: Any, trace: Any, writer: str) -> None:
        del writer  # unused by this store, matching InMemoryMaterialisationStore
        self.put_calls.append(ref)
        self._entries[(ref.spec_id, ref.content_version)] = (frame, trace)

    async def open(self, ref: FrameRef) -> HeldFrame | None:
        self.open_calls.append(ref)
        entry = self._entries.get((ref.spec_id, ref.content_version))
        if entry is None:
            return None
        frame, trace = entry

        async def read(*, max_rows: int) -> Any:
            self.reads += 1
            return frame, trace

        return HeldFrame(num_rows=0 if frame is None else frame.num_rows, read=read)

    async def aclose(self) -> None:
        pass


class _FailingGetMaterialisationStore:
    """A fake whose `open` always raises `error`, standing in for a durable store that
    already holds an object under the requested pair but can't serve it back -- the
    cache-check branches this exercises never reach a real `GcsMaterialisationStore`."""

    def __init__(self, error: Exception) -> None:
        self._error = error
        self.put_calls: list[FrameRef] = []

    async def open(self, _ref: FrameRef) -> HeldFrame | None:
        raise self._error

    async def put(self, ref: FrameRef, *, frame: Any, trace: Any, writer: str) -> None:
        del frame, trace, writer
        self.put_calls.append(ref)

    async def aclose(self) -> None:
        pass


class _SlowMaterialisationStore:
    """A fake whose `open` misses and whose `open` and `put` each take a set real delay,
    standing in for a GCS bucket slower than the call deadline allows."""

    def __init__(self, *, get_delay_s: float = 0.0, put_delay_s: float = 0.0) -> None:
        self._get_delay_s = get_delay_s
        self._put_delay_s = put_delay_s
        self.put_calls: list[FrameRef] = []

    async def put_mint_record(self, record: MintRecord) -> None:
        del record

    async def open(self, _ref: FrameRef) -> HeldFrame | None:
        await asyncio.sleep(self._get_delay_s)
        return None

    async def put(self, ref: FrameRef, *, frame: Any, trace: Any, writer: str) -> None:
        del frame, trace, writer
        await asyncio.sleep(self._put_delay_s)
        self.put_calls.append(ref)

    async def aclose(self) -> None:
        pass


class _RowCeilingMaterialisationStore:
    """A fake `MaterialisationStore` with its own row ceiling, independent
    of `settings.max_frame_rows` -- standing in for `GcsMaterialisationStore`'s
    own `_max_frame_rows`, which `frames/register.py`'s admission
    check above never sees or coordinates with (see `common.materialisation.stores.gcs`'s own
    module docstring for why the two constants are never coupled).
    """

    def __init__(self, *, max_frame_rows: int) -> None:
        self._max_frame_rows = max_frame_rows
        self.put_calls: list[FrameRef] = []

    async def open(self, _ref: FrameRef) -> HeldFrame | None:
        return None

    async def put(self, ref: FrameRef, *, frame: Any, trace: Any, writer: str) -> None:
        del writer
        if frame.num_rows > self._max_frame_rows:
            raise FrameTooLarge(
                ref,
                reason=(
                    f"frame has {frame.num_rows} rows, over this store's "
                    f"{self._max_frame_rows}-row ceiling"
                ),
            )
        self.put_calls.append(ref)

    async def aclose(self) -> None:
        pass


async def test_register_canonical_registers_a_real_frame() -> None:
    data = _parquet_bytes()
    manifest = _manifest(artifact_digest=digest_of(data))
    set_frame_store(InMemoryMaterialisationStore())

    outcome = await _register(data, manifest=manifest)

    assert outcome == MaterialisationOutcome(
        status="registered",
        attempts=1,
        refusal=None,
        role_keys=("observationAbout",),
        stat_var_count=1,
        family_summed=False,
        frame_ref=_FRAME_REF,
    )
    stored = await get_frame_store().get(
        FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    )
    assert stored is not None
    frame, trace = stored
    assert frame.num_rows == 1
    assert trace.upstream_trace == manifest.trace
    assert await get_frame_store().get_mint_record(_FRAME_REF) is None


def _family_parquet_bytes() -> bytes:
    """Four rows over three StatVars, as a family retrieval's artifact holds them."""
    return _parquet_bytes(
        role_values=["country/FRA"] * 4,
        time_periods=["2020", "2021", "2020", "2020"],
        values=[1.0, 2.0, 3.0, 4.0],
        stat_vars=["dcid:Grants", "dcid:Grants", "dcid:Loans", "dcid:Equity"],
    )


def _summed_parquet_bytes() -> bytes:
    """Two rows of one series under the family ref, as a summed retrieval's artifact
    holds them."""
    return _parquet_bytes(
        role_values=["country/FRA"] * 2,
        time_periods=["2020", "2021"],
        values=[8.0, 2.0],
        stat_vars=[f"dcid:{_SPEC_ID}"] * 2,
    )


_FRAME_STAT_VARS = pytest.mark.parametrize(
    ("data", "stat_var_count", "family_summed"),
    [(_family_parquet_bytes(), 3, False), (_summed_parquet_bytes(), 1, True)],
    ids=["family", "summed"],
)


@_FRAME_STAT_VARS
async def test_a_fetched_frames_stat_vars_are_read_off_its_rows(
    data: bytes, stat_var_count: int, family_summed: bool
) -> None:
    set_frame_store(InMemoryMaterialisationStore())

    outcome = await _register(
        data,
        manifest=_manifest(
            artifact_digest=digest_of(data), content_version=content_version_of(data)
        ),
    )

    assert outcome.status == "registered"
    assert (outcome.stat_var_count, outcome.family_summed) == (stat_var_count, family_summed)


@_FRAME_STAT_VARS
async def test_a_held_frames_stat_vars_are_read_off_its_rows(
    data: bytes, stat_var_count: int, family_summed: bool
) -> None:
    ref = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    store = _RecordingMaterialisationStore()
    store.seed(ref, frame=parse.frame_from_parquet_bytes(data))
    set_frame_store(store)

    outcome = await _register(None)

    assert outcome.attempts == 0
    assert (outcome.stat_var_count, outcome.family_summed) == (stat_var_count, family_summed)


async def test_already_held_pair_is_a_no_op_fetch() -> None:
    ref = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    store = _RecordingMaterialisationStore()
    store.seed(ref, frame=parse.frame_from_parquet_bytes(_parquet_bytes()))
    set_frame_store(store)

    outcome = await _register(None)

    assert outcome == MaterialisationOutcome(
        status="registered",
        attempts=0,
        refusal=None,
        role_keys=("observationAbout",),
        stat_var_count=1,
        family_summed=False,
        frame_ref=_FRAME_REF,
    )
    # No load and no `put` on this path. The held pair is read once, so it passes every
    # check the store's read makes, and no mint record is written.
    assert store.put_calls == []
    assert store.reads == 1
    assert store.mint_records == []


async def test_cache_check_integrity_failure_refuses_without_refetching() -> None:
    """The store already holds an object under this pair and it fails an integrity
    check on read: the store is content-addressed and insert-only, so falling through
    to re-fetch and re-`put` could never heal it -- refuses instead, and never
    attempts the fetch or the `put`."""
    ref = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    store = _FailingGetMaterialisationStore(FrameIntegrityError(ref, reason="digest mismatch"))
    set_frame_store(store)

    outcome = await _register(None)

    assert outcome.status == "refused"
    assert outcome.attempts == 0
    assert outcome.refusal is not None
    assert outcome.refusal.code == ToolErrorCode.FRAME_INTEGRITY_FAILED
    assert outcome.refusal.retry_mode == RetryMode.DO_NOT_RETRY
    assert store.put_calls == []


async def test_cache_check_too_large_failure_refuses_without_refetching() -> None:
    """Same shape as the integrity-failure case, for the store's own pre-decode size
    ceiling: the held bytes are exactly what was written, just too large for this
    store's contract to serve back, so this is retryable -- with a narrower scope, not
    with the identical call."""
    ref = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    store = _FailingGetMaterialisationStore(FrameTooLarge(ref, reason="stored object is huge"))
    set_frame_store(store)

    outcome = await _register(None)

    assert outcome.status == "refused"
    assert outcome.attempts == 0
    assert outcome.refusal is not None
    assert outcome.refusal.code == ToolErrorCode.OVER_CEILING
    assert outcome.refusal.retry_mode == RetryMode.CORRECT_AND_RETRY
    assert store.put_calls == []


class _FakeGcsClient:
    """`GcsMaterialisationStore`'s narrow client interface over one in-memory bucket."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.metadata: dict[str, dict[str, str]] = {}

    def bucket(self, name: str) -> FakeBucket:
        del name
        return FakeBucket(self.objects, self.metadata)

    def close(self) -> None:
        pass


async def test_a_cache_hit_whose_recomputed_content_version_mismatches_refuses() -> None:
    """With the store's content-version check on, a held pair is read in full on a
    cache hit, so a frame whose recomputed content version disagrees with its reference
    refuses `frame_integrity_failed` rather than reporting the pair registered."""
    ref = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    store = GcsMaterialisationStore(
        bucket_name="frames",
        client=_FakeGcsClient(),
        verify_content_version_on_read=True,
        derive_content_version=lambda _frame: "cv_" + "9" * 32,
    )
    await store.put(
        ref,
        frame=parse.frame_from_parquet_bytes(_parquet_bytes()),
        trace=MaterialisationTrace(
            upstream_trace={}, spec_id=_SPEC_ID, content_version=_CONTENT_VERSION
        ),
        writer="tester",
    )
    set_frame_store(store)

    outcome = await _register(None)

    assert outcome.status == "refused"
    assert outcome.attempts == 0
    assert outcome.refusal is not None
    assert outcome.refusal.code == ToolErrorCode.FRAME_INTEGRITY_FAILED
    assert row_budget().in_flight == 0


# A lowered `MAX_FRAME_ROWS`, under the store's own 250,000-row ceiling, with the
# smallest frame row budget the startup check allows beside it.
_LOWERED_MAX_FRAME_ROWS = 100_000


async def _gcs_store_holding(rows: int, *, record_rows: bool) -> GcsMaterialisationStore:
    """A store holding `rows` copies of `_parquet_bytes`' one row under the manifest's
    pair, with or without the row count `put` records."""
    one_row = parse.frame_from_parquet_bytes(_parquet_bytes())
    frame = Frame.from_table(columns=one_row.columns, table=one_row.table.take([0] * rows))
    client = _FakeGcsClient()
    store = GcsMaterialisationStore(bucket_name="frames", client=client)
    await store.put(
        FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION),
        frame=frame,
        trace=MaterialisationTrace(
            upstream_trace={}, spec_id=_SPEC_ID, content_version=_CONTENT_VERSION
        ),
        writer="tester",
    )
    if not record_rows:
        (metadata,) = client.metadata.values()
        del metadata["frame_rows"]
    return store


async def _materialise_held() -> MaterialisationOutcome:
    """`register_canonical` for the manifest's pair under the lowered ceiling and budget,
    failing on any load."""
    set_row_budget(RowBudget(max_rows=2 * _LOWERED_MAX_FRAME_ROWS))
    return await _register(
        None,
        settings=_settings(
            max_frame_rows=_LOWERED_MAX_FRAME_ROWS,
            frame_rows_in_flight_max=2 * _LOWERED_MAX_FRAME_ROWS,
        ),
    )


async def test_a_cache_hit_with_no_recorded_row_count_resolves_under_a_lowered_ceiling() -> None:
    set_frame_store(await _gcs_store_holding(1, record_rows=False))

    outcome = await _materialise_held()

    assert (outcome.status, outcome.attempts) == ("registered", 0)
    assert row_budget().high_water == _LOWERED_MAX_FRAME_ROWS
    assert row_budget().in_flight == 0


async def test_a_cache_hit_with_no_recorded_row_count_over_the_ceiling_refuses_without_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_frame_store(await _gcs_store_holding(_LOWERED_MAX_FRAME_ROWS + 1, record_rows=False))

    def _fail_if_called(data: bytes) -> Frame:
        raise AssertionError("the decode must not run past the claim")

    monkeypatch.setattr(gcs_store, "frame_from_verified_parquet_bytes", _fail_if_called)

    outcome = await _materialise_held()

    assert (outcome.status, outcome.attempts) == ("refused", 0)
    assert outcome.refusal is not None
    assert outcome.refusal.code == ToolErrorCode.OVER_CEILING
    assert outcome.refusal.fix["detail"] == (
        f"stored frame has {_LOWERED_MAX_FRAME_ROWS + 1} rows, over this read's "
        f"{_LOWERED_MAX_FRAME_ROWS}-row limit"
    )
    assert row_budget().in_flight == 0


async def test_a_cache_hit_with_a_recorded_row_count_over_the_ceiling_refuses_before_downloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_frame_store(await _gcs_store_holding(_LOWERED_MAX_FRAME_ROWS + 1, record_rows=True))

    def _fail_if_called(self: FakeBlob) -> bytes:
        raise AssertionError("nothing is downloaded past the recorded row count")

    monkeypatch.setattr(FakeBlob, "download_as_bytes", _fail_if_called)

    outcome = await _materialise_held()

    assert (outcome.status, outcome.attempts) == ("refused", 0)
    assert outcome.refusal is not None
    assert outcome.refusal.code == ToolErrorCode.OVER_CEILING
    assert outcome.refusal.fix["detail"] == (
        f"the stored frame holds {_LOWERED_MAX_FRAME_ROWS + 1:,} rows, over the "
        f"{_LOWERED_MAX_FRAME_ROWS:,} this service reads"
    )
    assert row_budget().high_water == 0


async def test_a_cache_hit_is_refused_while_the_row_budget_is_full() -> None:
    """A held pair's rows are claimed before it is read, so a full budget refuses the
    retryable `service_unavailable` the load path refuses, with nothing read."""
    ref = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    store = _RecordingMaterialisationStore()
    store.seed(ref, frame=parse.frame_from_parquet_bytes(_parquet_bytes()))
    set_frame_store(store)
    set_row_budget(RowBudget(max_rows=1))

    with row_budget().claim(1):
        outcome = await _register(None)

    assert outcome.status == "refused"
    assert outcome.refusal is not None
    assert outcome.refusal.code == ToolErrorCode.SERVICE_UNAVAILABLE
    assert outcome.refusal.retry_mode == RetryMode.RETRY_AFTER_DELAY
    assert store.reads == 0


class _ThreadedSlowReadStore:
    """A store holding one three-row pair whose `HeldFrame.read` waits in a worker
    thread until `finish` is set."""

    def __init__(self) -> None:
        self.finish = threading.Event()
        self.reading = threading.Event()

    async def open(self, _ref: FrameRef) -> HeldFrame | None:
        async def read(*, max_rows: int) -> Any:
            await asyncio.to_thread(self._read)

        return HeldFrame(num_rows=3, read=read)

    def _read(self) -> None:
        self.reading.set()
        self.finish.wait()

    async def put(self, ref: FrameRef, *, frame: Any, trace: Any, writer: str) -> None:
        raise AssertionError("no write is expected")

    async def put_mint_record(self, record: MintRecord) -> None:
        del record

    async def aclose(self) -> None:
        pass


async def test_a_store_read_that_outruns_the_deadline_keeps_its_rows_claimed_until_it_ends() -> (
    None
):
    store = _ThreadedSlowReadStore()
    set_frame_store(store)
    try:
        async with asyncio.timeout(5.0):
            outcome = await _register(None, deadline=CallDeadline.after(14.05, clock=FakeClock()))

        assert outcome.degraded_reason == "store_unchecked"
        assert store.reading.is_set()
        assert row_budget().in_flight == 3
    finally:
        store.finish.set()
    async with asyncio.timeout(5.0):
        while row_budget().in_flight:
            await asyncio.sleep(0.01)


async def test_a_cache_hit_by_a_second_caller_is_still_a_no_op_fetch() -> None:
    """A second registration of the same pair, from a different `writer`, hits the
    already-held path: no load, no re-registration."""
    data = _parquet_bytes()
    loads = 0

    def count() -> None:
        nonlocal loads
        loads += 1

    store = _RecordingMaterialisationStore()
    set_frame_store(store)

    first = await _register(data, on_load=count, writer="writer-one")
    second = await _register(data, on_load=count, writer="writer-two")

    assert first.status == "registered"
    assert second == MaterialisationOutcome(
        status="registered",
        attempts=0,
        refusal=None,
        role_keys=("observationAbout",),
        stat_var_count=1,
        family_summed=False,
        frame_ref=_FRAME_REF,
    )
    assert loads == 1
    assert store.put_calls == [FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)]


# A done operation lists every rendering apis stores under the pair. Dev listed
# another caller's groupby sum first, then the plain rendering and its statistics.
_SUM_GROUPBY: dict[str, object] = {"by": ["time_period", "crsPurpose"], "op": "sum"}


_TYPED_OPTIONS: dict[str, object] = _OPTIONS | {"columns": ["observationAbout_type"]}


def _bytes_by_digest(count: int) -> dict[str, bytes]:
    """`count` distinct one-row Parquet blobs, keyed by their own digests."""
    blobs = [_parquet_bytes(values=[float(i)]) for i in range(count)]
    return {digest_of(blob): blob for blob in blobs}


async def test_bytes_not_matching_the_artifact_digest_refuse_with_no_store_write() -> None:
    data = _parquet_bytes()
    advertised_digest = _ARTIFACT_DIGEST  # deliberately not `digest_of(data)`
    ref = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    set_frame_store(InMemoryMaterialisationStore())

    outcome = await _register(data, artifact_digest=advertised_digest)

    assert outcome.status == "refused"
    assert outcome.refusal is not None
    assert outcome.refusal.code.value == "upstream_error"
    assert advertised_digest in outcome.refusal.message
    assert digest_of(data) in outcome.refusal.message
    assert await get_frame_store().get(ref) is None


async def test_row_count_over_the_ceiling_refuses_before_any_row_is_parsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _parquet_bytes(
        role_values=["country/A", "country/B", "country/C"],
        time_periods=["2020", "2021", "2022"],
        values=[1.0, 2.0, 3.0],
    )

    def _unreachable(_data: bytes) -> Any:
        raise AssertionError("frame_from_parquet_bytes must not be reached over the ceiling")

    monkeypatch.setattr(register, "frame_from_parquet_bytes", _unreachable)
    set_frame_store(InMemoryMaterialisationStore())

    outcome = await _register(data, settings=_settings(max_frame_rows=1))

    assert outcome.status == "refused"
    assert outcome.refusal is not None
    assert outcome.refusal.code.value == "over_ceiling"


async def test_a_store_row_ceiling_below_the_service_ceiling_refuses_rather_than_raising() -> None:
    """The row_count admission check above only guards against this
    service's own `settings.max_frame_rows`; the store's own row ceiling is
    a second, independently-owned constant that can be lower (see
    `_RowCeilingMaterialisationStore`'s own docstring), so a frame that
    already passed the check above can still be refused inside `store.put`.
    Proves that escapes this function as a clean `over_ceiling` refusal,
    never a raised `FrameTooLarge`.
    """
    data = _parquet_bytes(
        role_values=["country/A", "country/B", "country/C"],
        time_periods=["2020", "2021", "2022"],
        values=[1.0, 2.0, 3.0],
    )
    store = _RowCeilingMaterialisationStore(max_frame_rows=1)
    set_frame_store(store)

    outcome = await _register(
        data,
        manifest=_manifest(
            artifact_digest=digest_of(data), content_version=content_version_of(data)
        ),
        # Well above the store's own 1-row ceiling, so the service-level
        # admission check above passes and `store.put` is what refuses.
        settings=_settings(max_frame_rows=50_000),
    )

    assert outcome.status == "refused"
    assert outcome.attempts == 1
    assert outcome.refusal is not None
    assert outcome.refusal.code.value == "over_ceiling"
    assert outcome.refusal.fix["ceiling_kind"] == "rows"
    assert store.put_calls == []


class _BudgetRecordingStore(InMemoryMaterialisationStore):
    """An in-memory store that records the process's frame rows in flight at each write."""

    def __init__(self) -> None:
        super().__init__()
        self.in_flight_at_put: list[int] = []

    async def put(self, ref: FrameRef, *, frame: Any, trace: Any, writer: str) -> None:
        self.in_flight_at_put.append(row_budget().in_flight)
        await super().put(ref, frame=frame, trace=trace, writer=writer)


async def test_a_fetched_artifact_is_refused_while_the_row_budget_is_full() -> None:
    """Refused `service_unavailable` while another call holds the budget, and
    registered once that call releases, holding its rows through the store write."""
    data = _parquet_bytes(
        role_values=["country/A", "country/B", "country/C"],
        time_periods=["2020", "2021", "2022"],
        values=[1.0, 2.0, 3.0],
    )
    manifest = _manifest(artifact_digest=digest_of(data), content_version=content_version_of(data))
    set_row_budget(RowBudget(max_rows=4))
    store = _BudgetRecordingStore()
    set_frame_store(store)

    with row_budget().claim(2):
        refused = await _register(data, manifest=manifest)
    registered = await _register(data, manifest=manifest)

    assert refused.status == "refused"
    assert refused.refusal is not None
    assert refused.refusal.code is ToolErrorCode.SERVICE_UNAVAILABLE
    assert refused.refusal.retry_mode is RetryMode.RETRY_AFTER_DELAY
    assert refused.refusal.retry_after_s == ROW_BUDGET_RETRY_AFTER_S
    assert refused.refusal.fix == {
        "service": "data-mcp",
        "rows_requested": 3,
        "rows_free": 2,
        "rows_in_flight_max": 4,
    }
    assert registered.status == "registered"
    assert store.in_flight_at_put == [3]
    assert row_budget().in_flight == 0


async def test_corrupt_parquet_bytes_on_a_200_response_refuses_rather_than_raising() -> None:
    """A 2xx GET response can still carry a body that isn't a valid or complete Parquet
    file at all -- `pyarrow.ArrowException`, not a `FrameError`, and not caught by the
    existing `except FrameError` guard unless this module maps it to a refusal itself.
    """
    set_frame_store(InMemoryMaterialisationStore())

    outcome = await _register(b"not a parquet file at all")

    assert outcome.status == "refused"
    assert outcome.refusal is not None
    assert outcome.refusal.code.value == "upstream_error"


async def test_a_parquet_file_missing_a_reserved_column_refuses_rather_than_raising() -> None:
    """A valid Parquet file that never carried `time_period` raises `KeyError` while
    decoding that column -- not a `FrameError`, so this module maps it separately.
    """
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:Test"], type=pa.string()),
            "observationAbout": pa.array(["country/FRA"], type=pa.string()),
            "value": pa.array([1.5], type=pa.float64()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    set_frame_store(InMemoryMaterialisationStore())

    outcome = await _register(buf.getvalue())

    assert outcome.status == "refused"
    assert outcome.refusal is not None
    assert outcome.refusal.code.value == "upstream_error"


async def test_an_expired_held_entry_is_treated_as_not_held_and_heals_on_put() -> None:
    """`store.get()` on an entry past `FRAME_TTL` raises `FrameExpired`; the
    already-held check treats that the same as a genuine miss and falls through to a
    fresh fetch, whose `put` heals the pair -- the store's existing-key branch keeps the
    stored frame and only refreshes `created_at`, sound here because the seeded frame is
    built from the same bytes a fresh fetch would parse (see the module's own `except
    FrameExpired` comment at the already-held check).
    """
    data = _parquet_bytes()
    ref = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)
    loads = 0

    def count() -> None:
        nonlocal loads
        loads += 1

    seed_time = datetime(2026, 1, 1, tzinfo=UTC)
    past_ttl = seed_time + FRAME_TTL + timedelta(seconds=1)
    # `get()` reads `_now()` twice on a successful read (verification, below) -- the
    # sequence below is: seed `put()`, the pipeline's own expired `get()` (one read,
    # raises without deleting), the pipeline's healing `put()`, then the
    # verification `get()`'s own two reads.
    clock = iter([seed_time, past_ttl, past_ttl, past_ttl, past_ttl])
    store = InMemoryMaterialisationStore(now=lambda: next(clock))
    seeded_frame = parse.frame_from_parquet_bytes(data)
    seeded_trace = MaterialisationTrace(
        upstream_trace={}, spec_id=_SPEC_ID, content_version=_CONTENT_VERSION
    )
    await store.put(ref, frame=seeded_frame, trace=seeded_trace, writer="stale-writer")
    set_frame_store(store)

    outcome = await _register(data, on_load=count)

    assert outcome.status == "registered"
    assert outcome.attempts == 1
    assert loads == 1
    stored = await store.get(ref)
    assert stored is not None
    frame, _trace = stored
    assert frame.num_rows == 1


async def _fetch_budget_under(deadline: CallDeadline | None) -> float | None:
    """The `budget_s` `register_canonical` hands its load under `deadline`, or `None`
    when it degrades without starting one."""
    budgets: list[float] = []

    async def load(budget_s: float, reason: DegradedReason) -> MaterialisationOutcome:
        budgets.append(budget_s)
        return MaterialisationOutcome(status="degraded", attempts=0, degraded_reason=reason)

    set_frame_store(InMemoryMaterialisationStore())
    outcome = await register_canonical(
        _FRAME_REF,
        load_bytes=load,
        verify=register._mints_content_version(_FRAME_REF),
        trace=lambda _rows_sha256: MaterialisationTrace(
            upstream_trace={}, spec_id=_SPEC_ID, content_version=_CONTENT_VERSION
        ),
        settings=_settings(artifact_fetch_budget_s=60.0),
        writer="tester",
        deadline=deadline,
    )
    assert outcome.status == "degraded"
    return budgets[0] if budgets else None


async def test_the_fetch_budget_is_cut_to_the_deadline_less_the_store_write_reserve() -> None:
    clock = FakeClock()

    cut = await _fetch_budget_under(CallDeadline.after(35.0, clock=clock))
    capped = await _fetch_budget_under(CallDeadline.after(165.0, clock=clock))
    floor = await _fetch_budget_under(CallDeadline.after(15.0, clock=clock))
    spent = await _fetch_budget_under(CallDeadline.after(14.0, clock=clock))
    unbounded = await _fetch_budget_under(None)

    assert (cut, capped, floor, spent, unbounded) == (25.0, 60.0, 5.0, None, 60.0)


async def test_a_store_read_that_outruns_the_deadline_counts_as_a_miss() -> None:
    """15.05s left: the read must end with the 5s fetch floor plus the 10s write
    reserve left, so it gets 0.05s, runs out, and the fetch still runs."""
    store = _SlowMaterialisationStore(get_delay_s=60.0)
    set_frame_store(store)
    async with asyncio.timeout(5.0):
        outcome = await _register(
            _parquet_bytes(), deadline=CallDeadline.after(15.05, clock=FakeClock())
        )

    assert outcome == MaterialisationOutcome(
        status="registered",
        attempts=1,
        role_keys=("observationAbout",),
        stat_var_count=1,
        family_summed=False,
        frame_ref=_FRAME_REF,
    )
    assert store.put_calls == [FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)]


async def test_a_store_read_that_outruns_the_deadline_degrades_with_no_time_to_fetch() -> None:
    set_frame_store(_SlowMaterialisationStore(get_delay_s=60.0))
    async with asyncio.timeout(5.0):
        outcome = await _register(None, deadline=CallDeadline.after(14.05, clock=FakeClock()))

    assert outcome == MaterialisationOutcome(
        status="degraded", attempts=0, degraded_reason="store_unchecked", frame_ref=_FRAME_REF
    )


async def test_a_store_write_that_outruns_the_deadline_degrades_unconfirmed() -> None:
    """The load leaves 3.05s, and the write must end with 3s left, so it gets 0.05s."""
    data = _parquet_bytes()
    clock = FakeClock()

    def spend() -> None:
        clock.now += 16.95

    store = _SlowMaterialisationStore(put_delay_s=60.0)
    set_frame_store(store)
    async with asyncio.timeout(5.0):
        outcome = await _register(
            data, on_load=spend, deadline=CallDeadline.after(20.0, clock=clock)
        )

    assert outcome == MaterialisationOutcome(
        status="degraded",
        attempts=1,
        degraded_reason="store_write",
        role_keys=("observationAbout",),
        stat_var_count=1,
        family_summed=False,
        frame_ref=_FRAME_REF,
    )
    assert store.put_calls == []


class _ThreadedSlowPutStore(InMemoryMaterialisationStore):
    """An in-memory store whose write waits in a worker thread until `finish` is set, as
    `GcsMaterialisationStore.put` encodes and uploads in one."""

    def __init__(self) -> None:
        super().__init__()
        self.finish = threading.Event()

    async def put(self, ref: FrameRef, *, frame: Any, trace: Any, writer: str) -> None:
        await asyncio.to_thread(self.finish.wait)
        await super().put(ref, frame=frame, trace=trace, writer=writer)


async def test_a_store_write_that_outruns_the_deadline_keeps_its_rows_claimed_until_it_ends() -> (
    None
):
    data = _parquet_bytes(
        role_values=["country/A", "country/B", "country/C"],
        time_periods=["2020", "2021", "2022"],
        values=[1.0, 2.0, 3.0],
    )
    clock = FakeClock()

    def spend() -> None:
        clock.now += 16.95

    store = _ThreadedSlowPutStore()
    set_frame_store(store)
    try:
        async with asyncio.timeout(5.0):
            outcome = await _register(
                data,
                manifest=_manifest(
                    artifact_digest=digest_of(data), content_version=content_version_of(data)
                ),
                on_load=spend,
                deadline=CallDeadline.after(20.0, clock=clock),
            )

        assert outcome.degraded_reason == "store_write"
        assert row_budget().in_flight == 3
    finally:
        store.finish.set()
    async with asyncio.timeout(5.0):
        while row_budget().in_flight:
            await asyncio.sleep(0.01)
    assert await store.get(FrameRef(spec_id=_SPEC_ID, content_version=content_version_of(data)))


_UNIT_STRUCT = pa.struct(
    [("currency", pa.string()), ("prices", pa.string()), ("base_year", pa.int64())]
)


def _unit_struct_parquet(unit: dict[str, object]) -> bytes:
    """A one-row artifact whose `unit` column is the struct apis writes for a converted member."""
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:Test"], type=pa.string()),
            "observationAbout": pa.array(["country/FRA"], type=pa.string()),
            "time_period": pa.array(["2020"], type=pa.string()),
            "value": pa.array([1.5], type=pa.float64()),
            "unit": pa.array([unit], type=_UNIT_STRUCT),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _decoded_unit(unit: dict[str, object]) -> object:
    frame = parse.frame_from_parquet_bytes(_unit_struct_parquet(unit))
    return frame.rows[0][frame.columns.index("unit")]


def test_a_current_price_unit_struct_drops_its_null_base_year() -> None:
    unit = _decoded_unit({"currency": "USD", "prices": "current", "base_year": None})

    assert unit == UnitRequest(currency="USD", prices="current", base_year=None)


def test_a_constant_price_unit_struct_keeps_its_base_year() -> None:
    unit = _decoded_unit({"currency": "USD", "prices": "constant", "base_year": 2021})

    assert unit == UnitRequest(currency="USD", prices="constant", base_year=2021)


def test_a_current_price_unit_struct_with_a_base_year_still_refuses_invalid_unit() -> None:
    with pytest.raises(FrameError) as excinfo:
        _decoded_unit({"currency": "USD", "prices": "current", "base_year": 2021})

    assert excinfo.value.category == "invalid_unit"


def test_a_unit_struct_with_no_currency_still_refuses_invalid_unit() -> None:
    with pytest.raises(FrameError) as excinfo:
        _decoded_unit({"currency": None, "prices": "current", "base_year": None})

    assert excinfo.value.category == "invalid_unit"


def _decoded(
    *,
    row_group_size: int | None = None,
    composed_units: bool = False,
    **columns: pa.Array | None,
) -> Any:
    """`frame_from_parquet_bytes` over a four-row artifact, each column in `columns`
    replacing (or, as `None`, dropping) the string-typed default of that name."""
    table_columns: dict[str, pa.Array] = {
        "stat_var": pa.array(["dcid:Test"] * 4),
        "observationAbout": pa.array([f"country/C{index}" for index in range(4)]),
        "time_period": pa.array(["2020"] * 4),
        "value": pa.array([1.5, -2.0, 0.0, 3.25]),
        "unit": pa.array(["dcid:USDollar"] * 4),
        "status": pa.nulls(4, type=pa.string()),
    }
    for name, column in columns.items():
        if column is None:
            del table_columns[name]
        else:
            table_columns[name] = column
    buf = io.BytesIO()
    pq.write_table(pa.table(table_columns), buf, row_group_size=row_group_size)
    return parse.frame_from_parquet_bytes(buf.getvalue(), composed_units=composed_units)


def _cells(frame: Any, column: str) -> dict[str, object]:
    """`column`'s cell for each `observationAbout` entity."""
    return dict(
        zip(
            frame.table.column("observationAbout").to_pylist(),
            frame.table.column(column).to_pylist(),
            strict=True,
        )
    )


@pytest.mark.parametrize("row_group_size", [None, 1])
def test_decimal_values_convert_as_python_float_does(row_group_size: int | None) -> None:
    """Arrow's own decimal-to-double cast rounds these three wrongly; the decode
    matches `float(Decimal)` for each distinct value, across row groups too."""
    decimals = [
        decimal.Decimal("-68258643466660376553"),
        decimal.Decimal("51438419027618680893"),
        decimal.Decimal("41035029590811307848"),
        decimal.Decimal("51438419027618680893"),
    ]
    frame = _decoded(
        row_group_size=row_group_size, value=pa.array(decimals, type=pa.decimal128(38, 0))
    )

    assert _cells(frame, "value") == {
        f"country/C{index}": float(cell) for index, cell in enumerate(decimals)
    }


def test_decimal256_values_convert_to_float() -> None:
    decimals = [decimal.Decimal(f"{index}.125") for index in range(4)]
    frame = _decoded(value=pa.array(decimals, type=pa.decimal256(60, 3)))

    assert list(_cells(frame, "value").values()) == [0.125, 1.125, 2.125, 3.125]


@pytest.mark.parametrize(
    "value",
    [
        pa.array([decimal.Decimal("1"), None, decimal.Decimal("2"), decimal.Decimal("3")]),
        pa.array([None, 1.0, 2.0, 3.0], type=pa.float64()),
    ],
    ids=["decimal", "float64"],
)
def test_a_null_value_refuses_as_a_schema_violation(value: pa.Array) -> None:
    with pytest.raises(FrameError) as raised:
        _decoded(value=value)

    assert raised.value.category == "schema_violation"


def test_a_zoned_timestamp_period_takes_the_date_in_its_own_zone() -> None:
    """02:00 UTC on 1 January is still 31 December in New York."""
    instant = datetime(2020, 1, 1, 2, tzinfo=UTC)
    frame = _decoded(
        time_period=pa.array([instant] * 4, type=pa.timestamp("us", tz="America/New_York"))
    )

    assert set(_cells(frame, "time_period").values()) == {"2019-12-31"}


def test_a_nanosecond_timestamp_period_keeps_its_date() -> None:
    frame = _decoded(time_period=pa.array([1_600_000_000_000_000_001] * 4, type=pa.timestamp("ns")))

    assert set(_cells(frame, "time_period").values()) == {"2020-09-13"}


@pytest.mark.parametrize(
    ("time_period", "category"),
    [
        (
            pa.array([date(2020, 1, 1), None, date(2020, 1, 2), date(2020, 1, 3)]),
            "schema_violation",
        ),
        (pa.array([253402300800] * 4, type=pa.timestamp("s")), "invalid_time_period"),
        (pa.array([371085174374400] * 4, type=pa.timestamp("s")), "invalid_time_period"),
        (pa.array([-719163] * 4, type=pa.date32()), "invalid_time_period"),
    ],
    ids=["null-date", "year-10000", "2-to-the-32-days", "year-0"],
)
def test_a_malformed_temporal_period_refuses(time_period: pa.Array, category: str) -> None:
    with pytest.raises(FrameError) as raised:
        _decoded(time_period=time_period)

    assert raised.value.category == category


def test_a_zoned_timestamp_period_after_2037_keeps_daylight_saving() -> None:
    """04:30 UTC on 1 July 2040 is 00:30 EDT; Arrow's own zone rules drop daylight
    saving after 2037 and read it as 23:30 EST the day before."""
    instant = datetime(2040, 7, 1, 4, 30, tzinfo=UTC)
    frame = _decoded(
        time_period=pa.array([instant] * 4, type=pa.timestamp("s", tz="America/New_York"))
    )

    assert set(_cells(frame, "time_period").values()) == {"2040-07-01"}


_FIRST_DAY_S = -62_135_596_800  # 0001-01-01T00:00:00Z
_AFTER_LAST_DAY_S = 253_402_300_800  # 10000-01-01T00:00:00Z


@pytest.mark.parametrize(
    ("data_type", "tick", "expected"),
    [
        (pa.timestamp("s"), 371_085_174_374_400, None),
        (pa.timestamp("s"), 185_542_587_187_200, None),
        (pa.timestamp("s"), _AFTER_LAST_DAY_S - 1, "9999-12-31"),
        (pa.timestamp("s"), _AFTER_LAST_DAY_S, None),
        (pa.timestamp("s"), _FIRST_DAY_S, "0001-01-01"),
        (pa.timestamp("s"), _FIRST_DAY_S - 1, None),
        (pa.timestamp("s"), 2**63 - 1, None),
        (pa.timestamp("ms"), 371_085_174_374_400_000, None),
        (pa.timestamp("ms"), _AFTER_LAST_DAY_S * 10**3 - 1, "9999-12-31"),
        (pa.timestamp("ms"), _FIRST_DAY_S * 10**3 - 1, None),
        (pa.timestamp("us"), _AFTER_LAST_DAY_S * 10**6 - 1, "9999-12-31"),
        (pa.timestamp("us"), _AFTER_LAST_DAY_S * 10**6, None),
        (pa.timestamp("us"), _FIRST_DAY_S * 10**6, "0001-01-01"),
        (pa.timestamp("us"), -(2**63), None),
        (pa.timestamp("ns"), 2**63 - 1, "2262-04-11"),
        (pa.timestamp("ns"), -(2**63), "1677-09-21"),
        (pa.timestamp("ns"), -1, "1969-12-31"),
        (pa.timestamp("s", tz="-05:00"), _FIRST_DAY_S + 5 * 3600, "0001-01-01"),
        (pa.timestamp("s", tz="-05:00"), _FIRST_DAY_S + 5 * 3600 - 1, None),
        (pa.timestamp("s", tz="-05:00"), _AFTER_LAST_DAY_S + 3600, None),
        (pa.timestamp("s", tz="+09:00"), _AFTER_LAST_DAY_S - 9 * 3600 - 1, "9999-12-31"),
        (pa.timestamp("s", tz="+09:00"), _AFTER_LAST_DAY_S - 9 * 3600, None),
        (pa.timestamp("ms", tz="America/New_York"), 371_085_174_374_400_000, None),
        (pa.timestamp("us", tz="Asia/Tokyo"), 2**63 - 1, None),
        (pa.timestamp("ns", tz="UTC"), 2**63 - 1, "2262-04-11"),
        (pa.date32(), -719_162, "0001-01-01"),
        (pa.date32(), -719_163, None),
        (pa.date32(), 2_932_896, "9999-12-31"),
        (pa.date32(), 2_932_897, None),
        (pa.date32(), 2**31 - 1, None),
        (pa.date32(), -(2**31), None),
        (pa.date64(), -1, "1969-12-31"),
        (pa.date64(), -719_163 * 86_400_000, None),
        (pa.date64(), 2_932_897 * 86_400_000, None),
        (pa.date64(), 371_085_174_374_400_000, None),
        (pa.date64(), 2**63 - 1, None),
    ],
    ids=[
        "s-2-to-the-32-days",
        "s-2-to-the-31-days",
        "s-last-second",
        "s-year-10000",
        "s-first-second",
        "s-year-0",
        "s-max",
        "ms-2-to-the-32-days",
        "ms-last-millisecond",
        "ms-year-0",
        "us-last-microsecond",
        "us-year-10000",
        "us-first-microsecond",
        "us-min",
        "ns-max",
        "ns-min",
        "ns-before-epoch",
        "minus-5h-first-local-day",
        "minus-5h-year-0",
        "minus-5h-utc-year-10000",
        "plus-9h-last-local-second",
        "plus-9h-year-10000",
        "new-york-ms-2-to-the-32-days",
        "tokyo-us-max",
        "utc-ns-max",
        "date32-first-day",
        "date32-year-0",
        "date32-last-day",
        "date32-year-10000",
        "date32-max",
        "date32-min",
        "date64-before-epoch",
        "date64-year-0",
        "date64-year-10000",
        "date64-2-to-the-32-days",
        "date64-max",
    ],
)
def test_a_temporal_period_decodes_to_its_exact_date_or_refuses(
    data_type: pa.DataType, tick: int, expected: str | None
) -> None:
    """Each stored integer reads as the date Python's `datetime` gives it, in the
    column's zone, and one Python cannot represent refuses. Parquet stores `s` as
    `ms` and `date64` as `date32`, so these call the time_period decode directly."""
    column = pa.chunked_array([pa.array([tick, tick], type=data_type)])

    if expected is None:
        with pytest.raises(FrameError) as raised:
            parse._time_period_text(column)
        assert raised.value.category == "invalid_time_period"
    else:
        decoded = parse._time_period_text(column)
        assert decoded.to_pylist() == [expected, expected]


def test_a_timestamp_period_in_an_unknown_zone_refuses() -> None:
    column = pa.chunked_array([pa.array([0], type=pa.timestamp("s", tz="Mars/Olympus"))])

    with pytest.raises(FrameError) as raised:
        parse._time_period_text(column)

    assert raised.value.category == "invalid_time_period"


def _unit_cells(frame: Any) -> dict[str, object]:
    """The `unit` cell for each `observationAbout` entity, as `Frame.rows` gives it."""
    about, unit = frame.columns.index("observationAbout"), frame.columns.index("unit")
    return {row[about]: row[unit] for row in frame.rows}


def test_a_unit_struct_without_a_base_year_field_decodes_current_prices() -> None:
    frame = _decoded(unit=pa.array([{"currency": "USD", "prices": "current"}] * 4))

    assert set(_unit_cells(frame).values()) == {UnitRequest(currency="USD", prices="current")}


@pytest.mark.parametrize(
    "unit",
    [
        "dcid:USDollar",
        ComposedUnit(
            numerator="dcid:USDollar", denominator=StatVarPart(stat_var="dcid:Count_Person")
        ),
    ],
    ids=["ref", "composed"],
)
def test_a_unit_struct_in_the_frame_tagged_form_refuses_as_an_invalid_unit(
    unit: str | ComposedUnit,
) -> None:
    """An artifact's struct `unit` holds requests; the members of the frame's own
    tagged form are unknown request members."""
    with pytest.raises(FrameError) as raised:
        _decoded(unit=unit_cell_array(unit, 4))

    assert raised.value.category == "invalid_unit"


def test_a_text_unit_column_decodes_refs_and_converted_units_as_dfo_apis_writes_them() -> None:
    """apis writes a ref as its own text and a converted unit as JCS object text.
    The decode targets the recipe layout, and with no cell carrying a recipe or
    a deflation basis the frame holds the default layout."""
    unit = pa.array(
        [
            "dcid:USDollar",
            '{"currency":"EUR","prices":"current"}',
            '{"base_year":2024,"currency":"USD","prices":"constant"}',
            None,
        ]
    )

    frame = _decoded(unit=unit)

    assert _unit_cells(frame) == {
        "country/C0": "dcid:USDollar",
        "country/C1": UnitRequest(currency="EUR", prices="current"),
        "country/C2": UnitRequest(currency="USD", prices="constant", base_year=2024),
        "country/C3": None,
    }
    assert frame.table.schema == canonical_frame_schema(frame.columns)


def test_a_text_unit_keeps_its_deflation_basis_and_a_cell_without_one_reads_as_before() -> None:
    """The recipe layout the decode targets holds `deflation_basis`; a narrower
    layout would drop it, so the frame keeps that layout. A converted unit
    stating none decodes with no basis."""
    unit = pa.array(
        [
            '{"base_year":2024,"currency":"NGN","deflation_basis":"donor","prices":"constant"}',
            '{"base_year":2024,"currency":"NGN","deflation_basis":"recipient","prices":"constant"}',
            '{"base_year":2024,"currency":"NGN","prices":"constant"}',
            "dcid:USDollar",
        ]
    )

    frame = _decoded(unit=unit)

    assert _unit_cells(frame) == {
        "country/C0": UnitRequest(
            currency="NGN", prices="constant", base_year=2024, deflation_basis="donor"
        ),
        "country/C1": UnitRequest(
            currency="NGN", prices="constant", base_year=2024, deflation_basis="recipient"
        ),
        "country/C2": UnitRequest(currency="NGN", prices="constant", base_year=2024),
        "country/C3": "dcid:USDollar",
    }
    assert frame.table.schema == canonical_frame_schema(frame.columns, recipe=True)


def test_a_derived_frame_decodes_composed_units_as_the_runner_writes_them() -> None:
    """The analysis runner writes a quotient's composed unit as the JCS text of its
    `{numerator, denominator}` object, beside refs and converted units."""
    unit = pa.array(
        [
            '{"denominator":"dcid:Person","numerator":"dcid:USDollar"}',
            '{"denominator":{"stat_var":"dcid:Count_Person"},'
            '"numerator":{"base_year":2024,"currency":"USD","prices":"constant"}}',
            "dcid:USDollar",
            None,
        ]
    )

    frame = _decoded(unit=unit, composed_units=True)

    assert _unit_cells(frame) == {
        "country/C0": ComposedUnit(numerator="dcid:USDollar", denominator="dcid:Person"),
        "country/C1": ComposedUnit(
            numerator=UnitRequest(currency="USD", prices="constant", base_year=2024),
            denominator=StatVarPart(stat_var="dcid:Count_Person"),
        ),
        "country/C2": "dcid:USDollar",
        "country/C3": None,
    }


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ('{"denominator":"dcid:Person"', "schema_violation"),
        ('{"denominator":"dcid:Person","numerator":"dcid:USDollar","scale":1}', "invalid_unit"),
        ('{"denominator":"","numerator":"dcid:USDollar"}', "invalid_unit"),
        ('{"numerator":"dcid:USDollar"}', "invalid_unit"),
    ],
    ids=["truncated", "unknown-member", "empty-side", "missing-side"],
)
def test_a_derived_frame_refuses_a_malformed_composed_unit(text: str, category: str) -> None:
    with pytest.raises(FrameError) as raised:
        _decoded(unit=pa.array([text] * 4), composed_units=True)

    assert raised.value.category == category


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ('{"currency":"EUR"', "schema_violation"),
        ("{1}", "schema_violation"),
        ('{"currency":"EUR","prices":"current","base_year":2024}', "invalid_unit"),
        ('{"currency":"EUR","prices":"current","scale":"millions"}', "invalid_unit"),
        (
            '{"denominator":{"stat_var":"dcid:Count_Person"},"numerator":"dcid:USDollar"}',
            "invalid_unit",
        ),
    ],
    ids=["truncated", "invalid-json", "current-with-base-year", "unknown-member", "composed"],
)
def test_a_text_unit_that_opens_an_object_but_is_no_converted_unit_refuses(
    text: str, category: str
) -> None:
    with pytest.raises(FrameError) as raised:
        _decoded(unit=pa.array([text] * 4))

    assert raised.value.category == category


def test_a_parquet_file_missing_value_raises_key_error() -> None:
    with pytest.raises(KeyError):
        _decoded(value=None)


def test_an_empty_parquet_file_missing_time_period_raises_key_error() -> None:
    table = pa.table(
        {"stat_var": pa.array([], type=pa.string()), "value": pa.array([], pa.float64())}
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)

    with pytest.raises(KeyError):
        parse.frame_from_parquet_bytes(buf.getvalue())


@pytest.mark.parametrize("column", ["unit", "measurementMethod", "provenance"])
@pytest.mark.parametrize(
    "arrow_type",
    [pa.float64(), pa.int64(), pa.list_(pa.string()), pa.null()],
    ids=["float64", "int64", "list", "null"],
)
def test_an_all_null_optional_column_of_any_type_decodes_as_none(
    column: str, arrow_type: pa.DataType
) -> None:
    frame = _decoded(**{column: pa.nulls(4, type=arrow_type)})

    cells = _unit_cells(frame) if column == "unit" else _cells(frame, column)
    assert set(cells.values()) == {None}


@pytest.mark.parametrize("column", ["unit", "measurementMethod", "provenance"])
def test_a_non_null_non_text_optional_column_still_refuses(column: str) -> None:
    with pytest.raises(FrameError) as raised:
        _decoded(**{column: pa.array([1.5, None, None, None])})

    assert raised.value.category == "schema_violation"


_FACET_STRUCT = pa.struct([("label", pa.string())])


@pytest.mark.parametrize("column", ["measurementMethod", "provenance"])
def test_an_all_null_struct_facet_column_decodes_as_none(column: str) -> None:
    frame = _decoded(**{column: pa.nulls(4, type=_FACET_STRUCT)})

    assert set(_cells(frame, column).values()) == {None}


def test_an_all_null_struct_unit_column_keeps_its_type_and_decodes() -> None:
    frame = _decoded(unit=pa.nulls(4, type=_UNIT_STRUCT))

    assert set(_unit_cells(frame).values()) == {None}


@pytest.mark.parametrize("column", ["measurementMethod", "provenance"])
def test_a_struct_facet_column_with_a_value_still_refuses(column: str) -> None:
    values = pa.array([{"label": "x"}, None, None, None], type=_FACET_STRUCT)

    with pytest.raises(FrameError) as raised:
        _decoded(**{column: values})

    assert raised.value.category == "schema_violation"


@pytest.mark.parametrize("column", ["stat_var", "time_period"])
def test_an_empty_parquet_file_missing_a_required_column_refuses(column: str) -> None:
    columns = {
        "stat_var": pa.array([], type=pa.string()),
        "observationAbout": pa.array([], type=pa.string()),
        "time_period": pa.array([], type=pa.string()),
        "value": pa.array([], pa.float64()),
    }
    del columns[column]
    buf = io.BytesIO()
    pq.write_table(pa.table(columns), buf)

    with pytest.raises((KeyError, FrameError)):
        parse.frame_from_parquet_bytes(buf.getvalue())


@pytest.mark.parametrize("column", ["observationAbout", "time_period", "unit"])
def test_an_empty_parquet_file_with_an_int_typed_column_refuses(column: str) -> None:
    columns = {
        "stat_var": pa.array([], type=pa.string()),
        "observationAbout": pa.array([], type=pa.string()),
        "time_period": pa.array([], type=pa.string()),
        "value": pa.array([], pa.float64()),
        "unit": pa.array([], type=pa.string()),
    }
    columns[column] = pa.array([], type=pa.int64())
    buf = io.BytesIO()
    pq.write_table(pa.table(columns), buf)

    with pytest.raises(FrameError) as raised:
        parse.frame_from_parquet_bytes(buf.getvalue())

    assert raised.value.category == "schema_violation"


# A frame asked for place types: GDP with no place named, as apis renders it with
# `observationAbout_type` (apis `materialise.enrichment`): every `typeOf` sorted and
# comma-joined, and an empty cell for a place its graph holds no type for.
_EVERY_PLACE_ROWS = [
    ("Earth", "Place"),
    ("country/HIC", "ProvisionalNode"),
    ("country/USA", "Country"),
    ("nuts/FI2", "AdministrativeArea1,Country,EurostatNUTS1,Region"),
    ("undata-geo/G00158000", ""),
]


def _every_place_parquet(
    types: pa.Array | None = None, *, decoded: dict[str, pa.Array] | None = None
) -> bytes:
    count = len(_EVERY_PLACE_ROWS)
    table = pa.table(
        {
            **(decoded or {}),
            "stat_var": pa.array(
                ["dcid:Amount_EconomicActivity_GrossDomesticProduction_Nominal"] * count
            ),
            "observationAbout": pa.array([place for place, _types in _EVERY_PLACE_ROWS]),
            "time_period": pa.array(["2023"] * count),
            "value": pa.array([float(index + 1) for index in range(count)]),
            "unit": pa.array(["USDollar"] * count),
            "measurementMethod": pa.array([None] * count, type=pa.string()),
            "provenance": pa.array(["dc/base/WorldDevelopmentIndicators"] * count),
            "observationAbout_type": (
                pa.array([cell for _place, cell in _EVERY_PLACE_ROWS]) if types is None else types
            ),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def test_a_place_type_column_is_a_role_and_an_empty_cell_reads_untyped() -> None:
    frame = parse.frame_from_parquet_bytes(_every_place_parquet())

    role_keys, stat_var_count = parse.observed_shape(frame)
    types = dict(
        zip(
            frame.table.column("observationAbout").to_pylist(),
            frame.table.column("observationAbout_type").to_pylist(),
            strict=True,
        )
    )

    assert (role_keys, stat_var_count) == (("observationAbout", "observationAbout_type"), 1)
    assert types == {
        "Earth": "Place",
        "country/HIC": "ProvisionalNode",
        "country/USA": "Country",
        "nuts/FI2": "AdministrativeArea1,Country,EurostatNUTS1,Region",
        "undata-geo/G00158000": "untyped",
    }


@pytest.mark.parametrize("described", ["financingRecipient_party_kind", "financingRecipient_type"])
def test_an_empty_flow_party_kind_or_type_cell_reads_untyped(described: str) -> None:
    # apis leaves the kind cell empty for a party it declares no kind for. Filled, the
    # frame registers, and a sum across the parties refuses `place_levels_mixed`.
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:Oda"] * 3),
            "financingProvider": pa.array(["country/FRA"] * 3),
            "financingRecipient": pa.array(["country/KEN", "DACAfrica", "dcid:Unknown"]),
            "time_period": pa.array(["2022"] * 3),
            "value": pa.array([1.0, 2.0, 3.0]),
            described: pa.array(["party", "total", None]),
            "financingProvider_party_kind": pa.array([""] * 3),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)

    frame = parse.frame_from_parquet_bytes(buf.getvalue())

    cells = dict(
        zip(
            frame.table.column("financingRecipient").to_pylist(),
            frame.table.column(described).to_pylist(),
            strict=True,
        )
    )
    assert cells == {"country/KEN": "party", "DACAfrica": "total", "dcid:Unknown": "untyped"}
    assert set(frame.table.column("financingProvider_party_kind").to_pylist()) == {"untyped"}


def test_a_partys_class_and_whole_cells_pass_through_and_an_empty_class_reads_untyped() -> None:
    """apis leaves the class cell empty for a total holding more than one class. The
    decoder writes that cell as `untyped` and every served cell reaches the frame as it
    was served."""
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:Oda"] * 5),
            "financingProvider": pa.array(
                [
                    "country/FRA",
                    "GatesFoundation",
                    "DACOfficialDonors",
                    "DACUnspecified",
                    "DACAllDonors",
                ]
            ),
            "financingRecipient": pa.array(["country/ETH"] * 5),
            "time_period": pa.array(["2021"] * 5),
            "value": pa.array([1.0] * 5),
            "financingProvider_party_kind": pa.array(
                ["party", "party", "total", "residual", "total"]
            ),
            "financingProvider_party_class": pa.array(
                ["official", "private", "official", "residual", ""]
            ),
            "financingProvider_party_whole": pa.array(["false", "false", "true", "false", "false"]),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)

    frame = parse.frame_from_parquet_bytes(buf.getvalue())

    rows = frame.table.select(
        ["financingProvider", "financingProvider_party_class", "financingProvider_party_whole"]
    ).to_pylist()
    assert {row["financingProvider"]: tuple(row.values())[1:] for row in rows} == {
        "country/FRA": ("official", "false"),
        "GatesFoundation": ("private", "false"),
        "DACOfficialDonors": ("official", "true"),
        "DACUnspecified": ("residual", "false"),
        "DACAllDonors": ("untyped", "false"),
    }


def test_a_place_type_column_of_nulls_reads_untyped() -> None:
    nulls = pa.array([None] * len(_EVERY_PLACE_ROWS), type=pa.string())
    frame = parse.frame_from_parquet_bytes(_every_place_parquet(nulls))

    assert set(frame.table.column("observationAbout_type").to_pylist()) == {"untyped"}


def test_a_decoded_code_system_column_survives_beside_the_place_type_column() -> None:
    # A mint that names only `observationAbout_type` in `options.columns` keeps every default
    # column, so the Parquet carries `stat_var_<code system>` beside the type.
    decoded = {"stat_var_sector": pa.array(["Basic health care"] * len(_EVERY_PLACE_ROWS))}
    frame = parse.frame_from_parquet_bytes(_every_place_parquet(decoded=decoded))

    role_keys, stat_var_count = parse.observed_shape(frame)

    assert set(role_keys) == {"observationAbout", "observationAbout_type", "stat_var_sector"}
    assert stat_var_count == 1
    assert set(frame.table.column("stat_var_sector").to_pylist()) == {"Basic health care"}
    assert "untyped" in frame.table.column("observationAbout_type").to_pylist()


def test_the_default_columns_keep_the_mints_own_pair() -> None:
    assert frame_ref_for(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION) == _FRAME_REF


# apis' `tests/datasets_api/test_analysis_roots.py` pins the same pair for the same
# rendering. Each repo checks its own `frame_ref_for` against its own copy, so a change
# to the preimage in one repo shows here only once this constant is compared with apis'.
_SHARED_PAIR = "cv_bb722d06259f357e6961a081f1c1f141"
# The pair of the same version read with the cut alone: `{"columns": [],
# "content_version": ..., "without_party_totals": true}`.
_CUT_ONLY_PAIR = "cv_613c1d4ba3b0c2f1dd76c395584d858c"


@pytest.mark.parametrize("by", [["origin", "time_period"], ["time_period", "origin"]])
def test_a_frame_cut_of_party_totals_is_named_by_the_cut_and_its_groupby_in_any_order(
    by: list[str],
) -> None:
    ref = frame_ref_for(
        spec_id="spec_" + "a" * 32,
        content_version="cv_" + "1" * 32,
        columns=("party_kind",),
        groupby={"by": by, "op": "sum"},
        without_party_totals=True,
    )
    bare = frame_ref_for(
        spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32, without_party_totals=True
    )

    assert ref.content_version == _SHARED_PAIR
    assert bare.content_version == _CUT_ONLY_PAIR


def test_extra_columns_name_a_frame_of_their_own() -> None:
    """The `content_version` is recomputed from the form `frame_ref_for` documents,
    since a change to the derivation would orphan every stored typed frame."""
    typed = frame_ref_for(
        spec_id=_SPEC_ID, content_version=_CONTENT_VERSION, columns=("observationAbout_type",)
    )
    two = frame_ref_for(
        spec_id=_SPEC_ID, content_version=_CONTENT_VERSION, columns=("b_type", "a_type")
    )

    assert typed.spec_id == _SPEC_ID
    assert (
        typed.content_version
        == "cv_"
        + hashlib.sha256(
            b'{"columns":["observationAbout_type"],"content_version":"'
            + _CONTENT_VERSION.encode()
            + b'"}'
        ).hexdigest()[:32]
    )
    assert two == frame_ref_for(
        spec_id=_SPEC_ID, content_version=_CONTENT_VERSION, columns=("a_type", "b_type")
    )
    assert len({_FRAME_REF.content_version, typed.content_version, two.content_version}) == 3


@pytest.mark.parametrize(
    ("columns", "recorded"),
    [
        (("observationAbout_type",), "cv_ec8eccaeb4265cbfca527550b24d3d3b"),
        (("kind",), "cv_5279bdb960ddb0938351c08b4ada5390"),
        (
            ("financingRecipient_type", "financingProvider_type"),
            "cv_3b6c33d24aa1d42e0de5d54574aa1ca5",
        ),
        (("party_kind",), "cv_aa6883b65fa153b6b5fd56e03a5dca14"),
        (KIND_COLUMNS, "cv_f91d484f1789bbcde7595066c052e2fe"),
    ],
)
def test_a_columns_only_pair_keeps_the_recorded_derivation(
    columns: tuple[str, ...], recorded: str
) -> None:
    """Recorded from the derivation before `frame_ref_for` took a groupby: stored
    typed frames depend on it."""
    ref = frame_ref_for(spec_id=_SPEC_ID, content_version="cv_" + "2" * 32, columns=columns)

    assert ref == FrameRef(spec_id=_SPEC_ID, content_version=recorded)


def test_a_groupby_names_a_frame_apart_from_the_plain_and_the_typed_pair() -> None:
    summed = frame_ref_for(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION, groupby=_SUM_GROUPBY)
    summed_typed = frame_ref_for(
        spec_id=_SPEC_ID,
        content_version=_CONTENT_VERSION,
        columns=("observationAbout_type",),
        groupby=_SUM_GROUPBY,
    )
    typed = frame_ref_for(
        spec_id=_SPEC_ID, content_version=_CONTENT_VERSION, columns=("observationAbout_type",)
    )

    assert (
        summed.content_version
        == "cv_"
        + hashlib.sha256(
            b'{"columns":[],"content_version":"'
            + _CONTENT_VERSION.encode()
            # `by` sorted, whatever order the mint sent.
            + b'","groupby":{"by":["crsPurpose","time_period"],"op":"sum"}}'
        ).hexdigest()[:32]
    )
    assert len({ref.content_version for ref in (_FRAME_REF, summed, summed_typed, typed)}) == 4


@pytest.mark.parametrize(
    "groupby", [{"op": "sum"}, {"by": "time_period"}, {"by": [1, "time_period"]}]
)
def test_a_groupby_without_a_list_of_axes_names_no_pair(groupby: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        frame_ref_for(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION, groupby=groupby)


_KIND_OPTIONS: dict[str, object] = _OPTIONS | {"columns": ["party_kind"]}


@pytest.mark.parametrize(
    ("columns", "keyed_by_stamp"),
    [
        (("party_kind",), True),
        (KIND_COLUMNS, True),
        (("party_class",), True),
        (("party_whole",), True),
        (("observationAbout_type",), False),
        ((), False),
    ],
    ids=["kind", "kind-class-whole", "class", "whole", "types", "default"],
)
def test_the_enrichment_stamp_names_only_a_frame_that_asks_for_kinds(
    columns: tuple[str, ...], keyed_by_stamp: bool
) -> None:
    """The kind cells come from apis's code index, which moves with no change to the
    version, so a stamp of it names the frame. Types come from the graph at render time,
    and the default frame is the version's canonical one."""
    refs = {
        stamp: frame_ref_for(
            spec_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            columns=columns,
            enrichment_stamp=stamp,
        )
        for stamp in (None, "stamp-a", "stamp-b")
    }

    assert (refs["stamp-a"] != refs["stamp-b"]) is keyed_by_stamp
    assert (refs["stamp-a"] != refs[None]) is keyed_by_stamp


def test_a_stamped_groupby_sum_of_kinds_is_named_apart_from_the_unstamped_one() -> None:
    refs = {
        frame_ref_for(
            spec_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            columns=("party_kind",),
            groupby=_SUM_GROUPBY,
            enrichment_stamp=stamp,
        ).content_version
        for stamp in (None, "stamp-a", "stamp-b")
    }

    assert len(refs) == 3


@pytest.mark.parametrize(
    ("sent", "rendered"),
    [
        (["time_period", "stat_var"], ["stat_var", "time_period"]),
        (["stat_var", "time_period"], ["time_period", "stat_var"]),
    ],
    ids=["unsorted-sent-sorted-rendered", "sorted-sent-unsorted-rendered"],
)
def test_a_groupby_artifact_is_matched_whatever_order_its_by_was_rendered_in(
    sent: list[str], rendered: list[str]
) -> None:
    """Two orders of one `by` sum the same rows under one pair, so the artifact apis
    rendered under either order is the requested one."""
    digest = "sha256:" + "5" * 64
    manifest = _manifest(renderings={digest: _OPTIONS | {"groupby": {"by": rendered, "op": "sum"}}})

    selected = register.select_requested_artifact(
        manifest, options=_OPTIONS | {"groupby": {"by": sent, "op": "sum"}}
    )

    assert selected is not None
    assert selected.artifact_digest == digest


_SORTED_KINDS = ["party_class", "party_kind", "party_whole"]
_UNSORTED_KINDS = ["party_kind", "party_class", "party_whole"]


@pytest.mark.parametrize(
    ("listed", "requested", "selected_index"),
    [
        pytest.param(
            [_UNSORTED_KINDS], _SORTED_KINDS, 0, id="a-lone-unsorted-file-for-a-sorted-request"
        ),
        pytest.param(
            [_SORTED_KINDS, _UNSORTED_KINDS],
            ["party_kind", "party_class", "party_class", "party_whole"],
            0,
            id="duplicate-columns-count-once",
        ),
        pytest.param([["a", "b"], ["b", "a"]], ["b", "a"], 1, id="pivot-keeps-list-order"),
        pytest.param([[1, 2], [2, 1]], [2, 1], 1, id="non-string-columns-keep-list-order"),
    ],
)
def test_columns_are_sorted_for_a_frame_layout_alone_and_only_when_they_are_names(
    listed: list[list[object]], requested: list[object], selected_index: int
) -> None:
    """A frame layout's names are matched sorted and listed once. Another layout's
    columns, and columns that are no names, are matched in the order written."""
    layout = "pivot" if listed[0] == ["a", "b"] else "frame"
    base = _OPTIONS | {"layout": layout}
    digests = list(_bytes_by_digest(len(listed)))
    manifest = _manifest(
        renderings={
            digest: base | {"columns": columns}
            for digest, columns in zip(digests, listed, strict=True)
        }
    )

    selected = register.select_requested_artifact(manifest, options=base | {"columns": requested})

    assert selected is not None
    assert selected.artifact_digest == digests[selected_index]


def test_a_stamped_manifest_selects_the_artifact_whose_rendering_equals_the_options() -> None:
    """The stamp salts the frame's name and takes no part in the selection: apis lists
    one artifact per rendering, and a rendering is the request's options as sent."""
    digests = list(_bytes_by_digest(3))
    manifest = _manifest(
        renderings=dict(zip(digests, [_OPTIONS, _KIND_OPTIONS, _TYPED_OPTIONS], strict=True)),
        stamps={digests[1]: "stamp-a"},
    )

    selected = register.select_requested_artifact(manifest, options=_KIND_OPTIONS)

    assert selected is not None
    assert selected.artifact_digest == digests[1]


_INCOMPLETE_TYPED: dict[str, object] = _TYPED_OPTIONS | {"metadata": "incomplete"}


@pytest.mark.parametrize(
    ("listed", "selected_index"),
    [
        pytest.param([_INCOMPLETE_TYPED], 0, id="the-incomplete-twin-alone"),
        pytest.param([_INCOMPLETE_TYPED, _TYPED_OPTIONS], 1, id="the-complete-file-first"),
    ],
)
def test_a_request_reads_an_incomplete_twin_when_apis_lists_no_complete_file(
    listed: list[dict[str, object]], selected_index: int
) -> None:
    """apis lists a file rendered after a failed graph read under its rendering plus
    `metadata: "incomplete"`. A request selects it only when no complete file of the
    rendering is listed."""
    digests = list(_bytes_by_digest(len(listed)))
    manifest = _manifest(renderings=dict(zip(digests, listed, strict=True)))

    selected = register.select_requested_artifact(manifest, options=_TYPED_OPTIONS)

    assert selected is not None
    assert selected.artifact_digest == digests[selected_index]


async def test_a_canonical_frame_that_does_not_mint_its_content_version_refuses(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The bytes match their digest, and their frame hashes to another version than the
    pair names. The refusal names the pair, and a warning records it with the token the
    frame re-mints."""
    other = _parquet_bytes(values=[2.5])
    set_frame_store(InMemoryMaterialisationStore())

    outcome = await _register(other)

    assert content_version_of(other) != _CONTENT_VERSION
    assert outcome.status == "refused"
    assert outcome.attempts == 1
    assert outcome.refusal is not None
    assert outcome.refusal.code == ToolErrorCode.UPSTREAM_ERROR
    assert outcome.refusal.retry_mode == RetryMode.DO_NOT_RETRY
    assert _SPEC_ID in outcome.refusal.message
    assert _CONTENT_VERSION in outcome.refusal.message
    assert [
        record.args
        for record in caplog.records
        if record.name == register.__name__ and record.levelname == "WARNING"
    ] == [(_SPEC_ID, _CONTENT_VERSION, content_version_of(other))]
    assert await get_frame_store().get(_FRAME_REF) is None


def _reordered_canonical_parquet(order: list[int]) -> bytes:
    """A two-row canonical frame's table in the canonical schema with its rows taken
    in `order`: the schema `frame_from_verified_parquet_bytes` wraps, and rows no
    `Frame` holds in that order."""
    table = pq.read_table(
        io.BytesIO(
            _parquet_bytes(
                role_values=["country/FRA", "country/KEN"],
                time_periods=["2020", "2020"],
                values=[1.5, 2.5],
            )
        )
    ).replace_schema_metadata(None)
    buf = io.BytesIO()
    pq.write_table(table.take(order), buf)
    return buf.getvalue()


@pytest.mark.parametrize("order", [[1, 0], [0, 0]], ids=["out-of-order", "duplicated"])
async def test_a_canonical_frame_whose_rows_no_frame_holds_refuses(order: list[int]) -> None:
    """The schema is canonical, so the decode wraps the table, and hashing it is
    what finds the rows out of order."""
    data = _reordered_canonical_parquet(order)
    set_frame_store(InMemoryMaterialisationStore())

    outcome = await _register(data)

    assert outcome.status == "refused"
    assert outcome.attempts == 1
    assert outcome.refusal is not None
    assert outcome.refusal.code == ToolErrorCode.UPSTREAM_ERROR
    assert outcome.refusal.retry_mode == RetryMode.DO_NOT_RETRY
    assert await get_frame_store().get(_FRAME_REF) is None


async def _verified(
    data: bytes, *, options: Mapping[str, object], settings: Settings
) -> tuple[MaterialisationOutcome, FrameRef]:
    """`verify_parse_and_register` of `data` read for `options` into the installed store,
    and the pair it registers under: the version's own pair for `_OPTIONS`, else the one
    `frame_ref_for_options` gives the rendering `options` names."""
    digest = digest_of(data)
    manifest = _manifest(renderings={digest: dict(options)})
    canonical = options == _OPTIONS
    columns = options.get("columns")
    ref = (
        _FRAME_REF
        if canonical
        else frame_ref_for_options(
            spec_id=_SPEC_ID,
            content_version=_CONTENT_VERSION,
            options=options,
            enrichment_stamp=None,
            artifact_digest=digest,
        )
    )
    outcome = await verify_parse_and_register(
        fetched=data,
        artifact_digest=digest,
        canonical=canonical,
        ref=ref,
        manifest=manifest,
        options=options,
        stamp=None,
        settings=settings,
        writer="tester",
        store=get_frame_store(),
        kinds_asked=isinstance(columns, list) and requests_kinds(columns),
        write_deadline=None,
    )
    return outcome, ref


def _flow_artifact(role: str, *, kinds: bool) -> bytes:
    """A two-row flow frame whose one party role column is `role`, with that role's
    `{role}_party_kind` column when `kinds`."""
    columns: dict[str, pa.Array] = {
        "stat_var": pa.array(["dcid:Test"] * 2),
        role: pa.array(["country/FRA", "DACCountriesTotal"]),
        "time_period": pa.array(["2020"] * 2),
        "value": pa.array([1.0, 2.0]),
    }
    if kinds:
        columns[f"{role}_party_kind"] = pa.array(["party", "total"])
    buf = io.BytesIO()
    pq.write_table(pa.table(columns), buf)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("role", "kinds", "max_frame_rows", "outcome"),
    [
        ("creditor", False, 50_000, "upstream_error"),
        ("creditor", True, 50_000, "registered"),
        ("financingProvider", False, 1, "over_ceiling"),
    ],
    ids=["creditor-without-kinds", "creditor-with-kinds", "over-ceiling-without-kinds"],
)
async def test_a_kinds_request_needs_the_kinds_of_every_flow_party_role_within_the_ceiling(
    role: str, kinds: bool, max_frame_rows: int, outcome: str
) -> None:
    """apis gives every flow-axis role column its kinds, so a frame naming its party side
    `creditor` needs `creditor_party_kind` as a CRS frame needs `financingProvider_party_kind`.
    A frame over the row ceiling refuses `over_ceiling` whatever its columns, since only a
    narrower scope gets past it."""
    store = InMemoryMaterialisationStore()
    set_frame_store(store)

    result, ref = await _verified(
        _flow_artifact(role, kinds=kinds),
        options=_KIND_OPTIONS,
        settings=_settings(max_frame_rows=max_frame_rows),
    )

    if outcome == "registered":
        assert result.status == "registered"
        assert await store.get(ref) is not None
        return
    assert result.status == "refused"
    assert result.refusal is not None
    assert result.refusal.code.value == outcome
    assert await store.list_frames() == []


def test_a_frame_naming_its_reporting_organisations_reads_with_its_own_roles() -> None:
    """An apis frame of a declared dataset carries `reporting_organisation`, the member
    provenance that reported each row, null where a value folds several. It is a grammar
    column outside the grain, so the frame reads back with the frame's own role keys."""
    frame = Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": "dcid:Test",
                "observationAbout": "country/FRA",
                "time_period": period,
                "value": value,
                "reporting_organisation": reporter,
            }
            for period, value, reporter in (("2020", 1.5, "provenance/North"), ("2021", 2.5, None))
        ],
    )

    read = parse.frame_from_parquet_bytes(frame_to_parquet_bytes(frame))

    assert parse.observed_shape(read) == (("observationAbout",), 1)
    reporter = read.columns.index("reporting_organisation")
    assert [row[reporter] for row in read.rows] == ["provenance/North", None]


def _checking_gcs_store(client: _FakeGcsClient) -> GcsMaterialisationStore:
    """A durable store that recomputes each frame's content version on read, with the
    deriver analysis-mcp registers."""
    return GcsMaterialisationStore(
        bucket_name="frames",
        client=client,
        verify_content_version_on_read=True,
        derive_content_version=lambda frame: mint_content_version(frame_sha256=frame_sha256(frame)),
    )


async def _mint_into(
    store: GcsMaterialisationStore, *, options: dict[str, object], check_on: bool = True
) -> FrameRef:
    """The reference `verify_parse_and_register` registers `_parquet_bytes`' frame under
    in `store`: the version's canonical frame for `_OPTIONS`, else the rendering
    `options` names, minted with the content-version check on or off."""
    set_frame_store(store)
    outcome, ref = await _verified(
        _parquet_bytes(),
        options=options,
        settings=_settings(frame_store_verify_content_version=check_on),
    )
    assert outcome.status == "registered"
    return ref


def _tamper_value(client: _FakeGcsClient, ref: FrameRef) -> None:
    """Rewrites the object held under `ref` with its first `value` cell changed, keeping
    its envelope and recording the new bytes' digest, so only the content-version
    check can find the change."""
    (name,) = (name for name in client.objects if name.endswith(f"/{ref.content_version}.parquet"))
    table = pq.read_table(io.BytesIO(client.objects[name]))
    index = table.schema.get_field_index("value")
    values = table.column(index).to_pylist()
    values[0] += 1
    field = table.schema.field(index)
    table = table.set_column(index, field, pa.array(values, type=field.type))
    sink = io.BytesIO()
    pq.write_table(table, sink)
    client.objects[name] = sink.getvalue()
    client.metadata[name]["frame_sha256"] = hashlib.sha256(sink.getvalue()).hexdigest()


@pytest.mark.parametrize("options", [_OPTIONS, _TYPED_OPTIONS], ids=["canonical", "rendering"])
@pytest.mark.parametrize("tampered", [False, True], ids=["intact", "tampered-row"])
async def test_a_minted_frame_reads_back_through_the_content_version_check(
    options: dict[str, object], tampered: bool
) -> None:
    """A rendering's pair hashes its options and its file's digest, so the check reads the
    frame's own content version from the trace the mint wrote, as it reads the canonical
    frame's from its pair."""
    client = _FakeGcsClient()
    store = _checking_gcs_store(client)
    ref = await _mint_into(store, options=options)
    if tampered:
        _tamper_value(client, ref)
        with pytest.raises(FrameIntegrityError):
            await store.get(ref)
    else:
        assert await store.get(ref) is not None


async def test_a_rendering_minted_with_the_check_off_is_read_back_unchecked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A mint with the check off records no rendered content version, so a reader with
    it on serves the rendering's rows unchecked and logs it."""
    store = _checking_gcs_store(_FakeGcsClient())
    ref = await _mint_into(store, options=_TYPED_OPTIONS, check_on=False)

    with caplog.at_level("WARNING", logger=gcs_store.logger.name):
        assert await store.get(ref) is not None

    assert any(ref.content_version in record.getMessage() for record in caplog.records)
