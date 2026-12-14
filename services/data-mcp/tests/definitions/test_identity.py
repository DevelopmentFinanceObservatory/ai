"""Tests for `data_mcp.definitions.identity`: canonicalisation and hash verification.

`test_a_real_captured_envelope_round_trips_byte_exactly` is the one test in
this file that isn't self-contained synthetic data -- see its own docstring
for where the fixture came from and why it's trustworthy.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from data_mcp.definitions.identity import (
    IdentityMismatch,
    MalformedSpecId,
    canonicalize,
    spec_id_for,
    verify_read,
    verify_write,
)

_FIXTURES = Path(__file__).parent.parent / "fixtures"

_IDENTITY: dict[str, object] = {
    "identity_version": "spec1",
    "shape": {"kind": "statvar_schema", "population_type": "Person"},
    "slots": [],
    "entities": {},
    "requested_window": {"kind": "all"},
}

# The "unbound" vector of dfo-apis `contract/identity-v2/vectors.json`: a
# version 2 identity as posted and the spec_id apis issues for it, which
# hashes its own projection of the identity, so the local hash differs.
_V2_IDENTITY: dict[str, object] = {
    "identity_version": 2,
    "shape": {
        "measure": "amount",
        "population_type": "FinancialFlow",
        "stat_type": "measuredValue",
        "slots": {"sector": None},
    },
    "family": "test-flow",
    "window": {"kind": "all"},
}
_V2_SPEC_ID = "spec_07e139aef8531190261f70b3aa652f73"


def test_canonicalize_is_stable_under_key_reordering() -> None:
    reordered = {
        "requested_window": _IDENTITY["requested_window"],
        "entities": _IDENTITY["entities"],
        "slots": _IDENTITY["slots"],
        "shape": _IDENTITY["shape"],
        "identity_version": _IDENTITY["identity_version"],
    }
    assert canonicalize(_IDENTITY) == canonicalize(reordered)


def test_spec_id_for_has_the_spec_underscore_plus_32_hex_shape() -> None:
    spec_id = spec_id_for(canonicalize(_IDENTITY))
    assert spec_id.startswith("spec_")
    assert len(spec_id) == len("spec_") + 32
    int(spec_id.removeprefix("spec_"), 16)  # raises ValueError if not hex


def test_verify_write_succeeds_when_identity_reproduces_the_claimed_spec_id() -> None:
    expected = spec_id_for(canonicalize(_IDENTITY))
    canonical_bytes = verify_write(_IDENTITY, expected)
    assert canonical_bytes == canonicalize(_IDENTITY)


def test_verify_write_refuses_when_identity_does_not_reproduce_the_claimed_spec_id() -> None:
    with pytest.raises(IdentityMismatch):
        verify_write(_IDENTITY, "spec_" + "0" * 32)


def test_verify_read_succeeds_on_untampered_bytes() -> None:
    canonical_bytes = canonicalize(_IDENTITY)
    verify_read(canonical_bytes, spec_id_for(canonical_bytes))  # does not raise


def test_verify_read_refuses_a_tampered_stored_value() -> None:
    canonical_bytes = canonicalize(_IDENTITY)
    expected = spec_id_for(canonical_bytes)
    tampered = canonical_bytes.replace(b"Person", b"Entity")

    with pytest.raises(IdentityMismatch):
        verify_read(tampered, expected)


def test_a_real_captured_envelope_round_trips_byte_exactly() -> None:
    """`captured_definition.json` is a real `Spec.definition` object, captured from
    apis' own offline `TestClient` fixture at
    `tests/engine/test_parsed_door.py::make_client` (fake graph/LLM/SDMX, no
    network), posting its `_fertility_kenya_payload()` to `/api/search/resolve`
    on a checkout of apis pinned to `dfo-spec-kit` revision
    `d4b1438e1d9a2aad91cdbf9f933652a952bf7c18` (`uv.lock`'s own pin at capture
    time) -- the same revision `search.models.BaseIdentity` documents as
    carrying the two-arm `shape: {kind: "statvar_schema"|"stat_var", ...}`
    union. This is real production serialisation (`Spec.definition.identity`,
    exactly as `search.engine.app` returns it) minted through the real
    engine and the real `dfo_spec_kit.identity`, not a hand-built document.

    This test is the one that would have caught a canonicalisation mismatch
    a synthetic fixture cannot: it verifies `rfc8785.dumps` plus
    `hashlib.sha256` over apis' actual wire bytes reproduces the actual
    `spec_id` apis minted, which is exactly the guarantee `data_mcp.search.tool`'s
    write path leans on.
    """
    captured = json.loads((_FIXTURES / "definitions" / "captured_definition.json").read_text())

    canonical_bytes = verify_write(captured["identity"], captured["spec_id"])

    assert canonical_bytes == canonicalize(captured["identity"])
    verify_read(canonical_bytes, captured["spec_id"])  # does not raise


def test_a_version_2_identity_is_stored_under_the_spec_id_apis_issued() -> None:
    assert spec_id_for(canonicalize(_V2_IDENTITY)) != _V2_SPEC_ID
    canonical_bytes = verify_write(_V2_IDENTITY, _V2_SPEC_ID)
    assert canonical_bytes == canonicalize(_V2_IDENTITY)
    verify_read(canonical_bytes, _V2_SPEC_ID)  # does not raise


@pytest.mark.parametrize(
    "spec_id", ["spec_07E139AEF8531190261F70B3AA652F73", "spec_07e139", "cv_" + "0" * 32]
)
def test_a_version_2_identity_under_a_malformed_spec_id_is_refused(spec_id: str) -> None:
    with pytest.raises(MalformedSpecId):
        verify_write(_V2_IDENTITY, spec_id)
    with pytest.raises(MalformedSpecId):
        verify_read(canonicalize(_V2_IDENTITY), spec_id)


@pytest.mark.parametrize("version", ["spec1", None, "2", 2.5, True])
def test_any_other_identity_version_is_still_hashed_and_verified(version: object) -> None:
    identity = {**_IDENTITY, "identity_version": version}
    if version is None:
        del identity["identity_version"]
    canonical_bytes = verify_write(identity, spec_id_for(canonicalize(identity)))
    with pytest.raises(IdentityMismatch):
        verify_write(identity, _V2_SPEC_ID)
    with pytest.raises(IdentityMismatch):
        verify_read(canonical_bytes, _V2_SPEC_ID)
