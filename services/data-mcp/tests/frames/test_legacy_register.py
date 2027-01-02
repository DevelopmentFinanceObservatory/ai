"""Tests for rollback frame artifact selection, validation, and registration."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Mapping
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.materialisation.frame_codec import (
    frame_to_parquet_bytes,
)
from common.materialisation.frame_name import (
    frame_ref_for_options,
    requests_kinds,
)
from common.materialisation.frame_ref import FrameRef
from common.materialisation.store import FrameIntegrityError
from common.materialisation.stores import gcs as gcs_store
from common.materialisation.stores.gcs import GcsMaterialisationStore
from common.materialisation.stores.holder import get_store as get_frame_store
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline
from data_mcp.frames import parse, register
from data_mcp.frames.register import (
    DegradedReason,
    MaterialisationOutcome,
    register_canonical,
)
from data_mcp.get_data.manifest import Manifest
from data_mcp.legacy import frames as legacy_register
from data_mcp.legacy.frames import verify_parse_and_register
from data_mcp.legacy.manifest import strip_manifest
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.settings import Settings
from dfo_frame_grammar import (
    Frame,
    frame_sha256,
    mint_content_version,
)
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.artifacts import content_version_of, digest_of
from .test_register import _SPEC_ID, _FakeGcsClient, _parquet_bytes, _settings

_ARTIFACT_DIGEST = "sha256:" + "3" * 64
_OPTIONS: dict[str, object] = {"bundle": False, "format": "parquet", "layout": "frame"}
_SORTED_KINDS = ["party_class", "party_kind", "party_whole"]
_UNSORTED_KINDS = ["party_kind", "party_class", "party_whole"]

_CONTENT_VERSION = content_version_of(_parquet_bytes())
_FRAME_REF = FrameRef(spec_id=_SPEC_ID, content_version=_CONTENT_VERSION)

_TYPED_OPTIONS: dict[str, object] = _OPTIONS | {"columns": ["observationAbout_type"]}


def _bytes_by_digest(count: int) -> dict[str, bytes]:
    """`count` distinct one-row Parquet blobs, keyed by their own digests."""
    blobs = [_parquet_bytes(values=[float(i)]) for i in range(count)]
    return {digest_of(blob): blob for blob in blobs}


_KIND_OPTIONS: dict[str, object] = _OPTIONS | {"columns": ["party_kind"]}


_INCOMPLETE_TYPED: dict[str, object] = _TYPED_OPTIONS | {"metadata": "incomplete"}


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
        refused = legacy_register._digest_refusal(data, artifact_digest=digest, ref=ref)
        return data if refused is None else refused

    return await register_canonical(
        ref,
        load_bytes=load,
        verify=legacy_register._mints_content_version(ref),
        trace=lambda _rows_sha256: legacy_register._mint_trace(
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

    selected = legacy_register.select_requested_artifact(
        manifest, options=_OPTIONS | {"groupby": {"by": sent, "op": "sum"}}
    )

    assert selected is not None
    assert selected.artifact_digest == digest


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

    selected = legacy_register.select_requested_artifact(
        manifest, options=base | {"columns": requested}
    )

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

    selected = legacy_register.select_requested_artifact(manifest, options=_KIND_OPTIONS)

    assert selected is not None
    assert selected.artifact_digest == digests[1]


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

    selected = legacy_register.select_requested_artifact(manifest, options=_TYPED_OPTIONS)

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
