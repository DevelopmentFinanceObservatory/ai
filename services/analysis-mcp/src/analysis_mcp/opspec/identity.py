"""The two identity families of the toolkit, built on dfo-spec-kit's JCS and SHA-256.

`op_spec_hash` (`ops_`) is over the fully expanded op-spec. A result's `content_version` (`ocv_`) is
over that hash, the input content versions and the execution identity, so it names a computation's
lineage, where a frame's `cv_` hashes the frame's bytes alone.

Both preimages are a closed allowlist. JCS orders object members only, so every array member gets an
explicit sort order here, and a duplicate is refused.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from typing import Any

from dfo_analysis_engine.identity.execution_identity import ExecutionIdentity
from dfo_analysis_engine.spec.hashed_fields import revision_content
from dfo_spec_kit.identity import canonicalize

from analysis_mcp.opspec.models import (
    AggregateOpSpec,
    CompareOpSpec,
    FilterOpSpec,
    GrowthOpSpec,
    JoinOpSpec,
    QuotientOfOpSpec,
    RankOpSpec,
    ShareOfOpSpec,
    SumOfOpSpec,
)

OpSpecVariant = (
    AggregateOpSpec
    | CompareOpSpec
    | GrowthOpSpec
    | RankOpSpec
    | ShareOfOpSpec
    | JoinOpSpec
    | FilterOpSpec
    | SumOfOpSpec
    | QuotientOfOpSpec
)

OP_SPEC_IDENTITY_VERSION = "ops1"
OP_SPEC_HASH_PREFIX = "ops_"
OP_SPEC_HASH_PATTERN = re.compile(rf"^{OP_SPEC_HASH_PREFIX}[0-9a-f]{{32}}$")

TOOLKIT_CONTENT_VERSION_IDENTITY_VERSION = "opcv1"
TOOLKIT_CONTENT_VERSION_PREFIX = "ocv_"
TOOLKIT_CONTENT_VERSION_PATTERN = re.compile(rf"^{TOOLKIT_CONTENT_VERSION_PREFIX}[0-9a-f]{{32}}$")

# Every input is a `dfo_frame_grammar` frame, a chained verb result's too, so its version is of the
# `cv_` family.
_INPUT_CONTENT_VERSION_PATTERN = re.compile(r"^cv_[0-9a-f]{32}$")

_DIGEST_HEX_LENGTH = 32


class OpSpecIdentityError(ValueError):
    """`category` is a stable string a caller branches on, so no caller parses the message."""

    def __init__(self, category: str, message: str) -> None:
        self.category = category
        super().__init__(message)


def _sorted_unique_strings(items: Iterable[str], *, description: str) -> list[str]:
    """A duplicate is refused, not collapsed: a repeated entry is contradictory input."""
    normalised = [unicodedata.normalize("NFC", item) for item in items]
    ordered = sorted(normalised)
    for previous, current in pairwise(ordered):
        if previous == current:
            raise OpSpecIdentityError(
                "duplicate_member", f"duplicate entry in {description}: {current!r}"
            )
    return ordered


def _sorted_unique_predicates(predicates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """By canonical JCS bytes, so two thresholds on one column sort as distinct entries."""
    normalised: list[dict[str, Any]] = []
    for predicate in predicates:
        entry = dict(predicate)
        if entry.get("kind") == "category_match":
            entry["values"] = _sorted_unique_strings(
                entry["values"], description="predicate values"
            )
        normalised.append(entry)

    keyed = sorted(((canonicalize(entry), entry) for entry in normalised), key=lambda kv: kv[0])
    result: list[dict[str, Any]] = []
    previous_key: bytes | None = None
    for key, entry in keyed:
        if key == previous_key:
            raise OpSpecIdentityError("duplicate_member", f"duplicate predicate: {entry!r}")
        previous_key = key
        result.append(entry)
    return result


def _normalise_frame_ref(frame_ref: object) -> object:
    if isinstance(frame_ref, Mapping):
        return {
            key: unicodedata.normalize("NFC", value) if isinstance(value, str) else value
            for key, value in frame_ref.items()
        }
    raise OpSpecIdentityError("schema_violation", f"unexpected frame_ref shape: {frame_ref!r}")


def _normalise_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Sort and refuse duplicates in every array a verb's parameters have. An array parameter a verb
    gains must be named here, or its order changes the hash. `numerator_by` pairs with
    `denominator_by` by column name, so sorting it changes no pairing.
    """
    normalised = dict(parameters)
    if "group_by" in normalised:
        normalised["group_by"] = _sorted_unique_strings(
            normalised["group_by"], description="group_by"
        )
    if "entity_by" in normalised:
        normalised["entity_by"] = _sorted_unique_strings(
            normalised["entity_by"], description="entity_by"
        )
    if "rank_by" in normalised:
        normalised["rank_by"] = _sorted_unique_strings(normalised["rank_by"], description="rank_by")
    if "partition_by" in normalised:
        normalised["partition_by"] = _sorted_unique_strings(
            normalised["partition_by"], description="partition_by"
        )
    if "join_keys" in normalised:
        normalised["join_keys"] = _sorted_unique_strings(
            normalised["join_keys"], description="join_keys"
        )
    if "numerator_by" in normalised:
        normalised["numerator_by"] = _sorted_unique_strings(
            normalised["numerator_by"], description="numerator_by"
        )
    if "predicates" in normalised:
        normalised["predicates"] = _sorted_unique_predicates(normalised["predicates"])
    return normalised


def build_op_spec_preimage(op_spec: OpSpecVariant) -> dict[str, Any]:
    """Without the `HASHED_WHEN_SET` fields still at their default, so a parameter a verb gains
    leaves the hash of every call that does not set it unchanged.
    """
    data = revision_content(op_spec)
    verb = data.pop("verb")
    frame_ref = _normalise_frame_ref(data.pop("frame_ref"))
    parameters = _normalise_parameters(data)
    return {
        "identity_version": OP_SPEC_IDENTITY_VERSION,
        "verb": verb,
        "frame_ref": frame_ref,
        "parameters": parameters,
    }


def canonicalize_op_spec(op_spec: OpSpecVariant) -> bytes:
    """These bytes are stored in a result's trace, so a replayer can recompute the hash from it
    alone.
    """
    return canonicalize(build_op_spec_preimage(op_spec))


def mint_op_spec_hash(canonical_bytes: bytes) -> str:
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    return f"{OP_SPEC_HASH_PREFIX}{digest[:_DIGEST_HEX_LENGTH]}"


def op_spec_hash_for(op_spec: OpSpecVariant) -> str:
    return mint_op_spec_hash(canonicalize_op_spec(op_spec))


def recompute_op_spec_hash(canonical_bytes: bytes) -> str:
    """Hashes the stored bytes exactly as given, with no re-parse, as an integrity check."""
    return mint_op_spec_hash(canonical_bytes)


def mint_toolkit_content_version(
    *,
    op_spec_hash: str,
    input_content_versions: Iterable[str],
    execution_identity: ExecutionIdentity,
) -> str:
    """`input_content_versions` has every input frame's `cv_` version. Inputs listed in a different
    order mint the same token.
    """
    if not OP_SPEC_HASH_PATTERN.fullmatch(op_spec_hash):
        raise OpSpecIdentityError(
            "invalid_op_spec_hash", f"not a valid op_spec_hash: {op_spec_hash!r}"
        )
    versions = list(input_content_versions)
    for version in versions:
        if not _INPUT_CONTENT_VERSION_PATTERN.fullmatch(version):
            raise OpSpecIdentityError(
                "invalid_content_version", f"not a valid input content_version: {version!r}"
            )
    ordered_versions = _sorted_unique_strings(versions, description="input_content_versions")

    preimage = {
        "identity_version": TOOLKIT_CONTENT_VERSION_IDENTITY_VERSION,
        "op_spec_hash": op_spec_hash,
        "input_content_versions": ordered_versions,
        "execution_identity": execution_identity.canonical_string(),
    }
    digest = hashlib.sha256(canonicalize(preimage)).hexdigest()
    return f"{TOOLKIT_CONTENT_VERSION_PREFIX}{digest[:_DIGEST_HEX_LENGTH]}"
