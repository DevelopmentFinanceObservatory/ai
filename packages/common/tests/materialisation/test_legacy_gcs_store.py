"""Rollback coverage for the common client and record readers."""

from __future__ import annotations

import pytest
from common.materialisation.records.legacy.anchor_record import (
    AnchorRecord,
    AnchorRecordIntegrityError,
    encode_anchor_record,
)
from common.materialisation.records.mint_record import encode_mint_record
from common.materialisation.stores.gcs import GcsMaterialisationStore

from .test_gcs_store import (
    _BUCKET,
    _FakeStorageClient,
    _mint_record,
    _ref,
)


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
