"""Tests for `common.apis.recipe`: the replay key and the root identities it is built from."""

from __future__ import annotations

import hashlib

from dfo_analysis_engine.spec.recipe import replay_key, root_identity

_IDENTITY = "0.3.0|1.0.0|0.2.0"
_NORMAL_FORM = "rnf_" + "c" * 32
_ROOTS = [
    {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32},
    {"spec_id": "spec_" + "b" * 32, "content_version": "cv_" + "2" * 32},
]


def test_the_replay_key_is_sha256_of_its_documented_preimage() -> None:
    """Pinned to bytes written out here: apis indexes the key, so a change to its
    preimage orphans every stored replay."""
    replay_bytes = (
        b'{"execution_identities":["0.2.0|1.0.0|0.2.0","0.3.0|1.0.0|0.2.0"],'
        b'"identity_version":"rpk1","normal_form_hash":"' + _NORMAL_FORM.encode() + b'","roots":['
        b'{"content_version":"cv_' + b"1" * 32 + b'","spec_id":"spec_' + b"a" * 32 + b'"},'
        b'{"content_version":"cv_' + b"2" * 32 + b'","spec_id":"spec_' + b"b" * 32 + b'"}]}'
    )

    assert (
        replay_key(
            normal_form_hash=_NORMAL_FORM,
            root_datasets=_ROOTS,
            execution_identities=[_IDENTITY, "0.2.0|1.0.0|0.2.0", _IDENTITY],
        )
        == f"rpk_{hashlib.sha256(replay_bytes).hexdigest()[:32]}"
    )
    # Root order is part of the key: it says which root holds which version.
    assert replay_key(
        normal_form_hash=_NORMAL_FORM, root_datasets=_ROOTS[::-1], execution_identities=[_IDENTITY]
    ) != replay_key(
        normal_form_hash=_NORMAL_FORM, root_datasets=_ROOTS, execution_identities=[_IDENTITY]
    )


def test_a_roots_enrichment_stamp_enters_the_replay_key_and_no_stamp_keys_on_the_pair() -> None:
    def key(stamp: str | None) -> str:
        root = root_identity(_ROOTS[0], enrichment_stamp=stamp)
        return replay_key(
            normal_form_hash=_NORMAL_FORM, root_datasets=[root], execution_identities=[_IDENTITY]
        )

    assert root_identity(_ROOTS[0], enrichment_stamp=None) == _ROOTS[0]
    assert key("a" * 64) != key("b" * 64)
    assert key(None) == replay_key(
        normal_form_hash=_NORMAL_FORM, root_datasets=_ROOTS[:1], execution_identities=[_IDENTITY]
    )
