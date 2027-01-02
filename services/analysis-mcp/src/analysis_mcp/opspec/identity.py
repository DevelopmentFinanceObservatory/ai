"""Two identity families minted for the toolkit, both built on dfo-spec-kit's
JCS (RFC 8785) + SHA-256 discipline via `dfo_spec_kit.identity.canonicalize`.

`op_spec_hash` (domain separator `ops1`, prefix `ops_`) is minted over the
fully expanded op-spec: verb, frame_ref, and that verb's parameters.
`frame_ref` is always the `{spec_id, content_version}` pair
(`common.materialisation.frame_ref.FrameRef`), content-addressed: two callers
naming the identical pair mint the identical hash, whether the pair names a
Datasets snapshot or a prior toolkit result. Replaying the identical op-spec
against the identical `frame_ref` reproduces the identical hash with no
indirection to restore, which is what makes `recompute_op_spec_hash` an
integrity check. The family is distinct from dfo-spec-kit's `spec1` (dataset
definitions) and `cv2` (frame-grammar content versions): an op-spec is neither
a dataset-spec nor a component-spec, so it has its own separator.

Toolkit result `content_version` (domain separator `opcv1`, prefix `ocv_`) is
minted over `{op_spec_hash, input content_versions, execution identity}`. It
differs from frame-grammar's `cv2` family, a frame's content_version, which
hashes the frame's canonical bytes alone: a toolkit result's content_version
names a computation's lineage back to the op-spec and engine that produced it.
The `ocv_` prefix tells the two families apart, as `spec_`/`cv_` do.

Both preimages are a closed, explicit keyword allowlist, as frame-grammar's
`cv2` preimage is. JCS orders object members; every array member gets an
explicit sort order, and a duplicate that sort exposes is refused.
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

# The format an input content_version must carry, whether it came from a
# Datasets snapshot's `frame_ref` or from resolving a chained verb result's
# `frame_ref` to its stored frame: both name a `dfo_frame_grammar` frame, so
# both mint under frame-grammar's `cv2` family.
_INPUT_CONTENT_VERSION_PATTERN = re.compile(r"^cv_[0-9a-f]{32}$")

_DIGEST_HEX_LENGTH = 32


class OpSpecIdentityError(ValueError):
    """A refusal while building or minting an op-spec/toolkit identity.

    `category` mirrors `dfo_spec_kit.identity.core.IdentityError`: a short,
    stable string a caller branches on, so no caller parses the message.
    """

    def __init__(self, category: str, message: str) -> None:
        self.category = category
        super().__init__(message)


def _sorted_unique_strings(items: Iterable[str], *, description: str) -> list[str]:
    """NFC-normalise, sort by Unicode code point, and refuse a duplicate.

    A duplicate is refused, not collapsed: a repeated entry is contradictory
    input, as two `source_revisions` entries sharing a `source` are in
    frame-grammar's preimage builder.
    """
    normalised = [unicodedata.normalize("NFC", item) for item in items]
    ordered = sorted(normalised)
    for previous, current in pairwise(ordered):
        if previous == current:
            raise OpSpecIdentityError(
                "duplicate_member", f"duplicate entry in {description}: {current!r}"
            )
    return ordered


def _sorted_unique_predicates(predicates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalise each predicate's arrays, then sort and dedup the predicate list.

    Order and duplicates go by each predicate's canonical JCS bytes: two
    predicates that hash identically are one predicate stated twice and are
    refused like any duplicate array member. Different predicates over the
    same column (two thresholds bracketing a range) have different bytes and
    sort as distinct entries.
    """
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
    """Sort and dedup the array-shaped parameter fields.

    `AggregateOpSpec.group_by`, `FilterOpSpec.predicates`,
    `GrowthOpSpec.entity_by`, `RankOpSpec.rank_by` and `partition_by`,
    `JoinOpSpec.join_keys`, and `ShareOfOpSpec`'s and `QuotientOfOpSpec`'s
    `numerator_by` are the only array members any verb's parameters carry. Each
    is named explicitly, as `dfo_frame_grammar`'s preimage builder names
    `source_revisions` and `facets`. `numerator_by` names a set of grouping
    columns, like `group_by` and `rank_by`; its pairing with `denominator_by`
    goes by column name, not position, so sorting it changes no pairing (see
    `ShareOfOpSpec`). `CompareOpSpec`'s and `SumOfOpSpec`'s
    `left_entity`/`right_entity` and `ShareOfOpSpec`'s and `QuotientOfOpSpec`'s
    `numerator_entity`/`denominator_entity`/`denominator_by` are JSON objects,
    and JCS sorts object members.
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
    """The closed `ops1` preimage document for `op_spec`.

    Built from `revision_content(op_spec)`: the model's JSON dump without the
    `HASHED_WHEN_SET` fields still at their default, so a parameter a verb
    gains leaves the hash of every call that does not set it unchanged. The
    dump can be taken wholesale, unlike a trace or lineage object, because
    `op_spec`'s pydantic schema is closed (`extra="forbid"`, a closed verb
    `Literal`, a closed predicate vocabulary): every key reaching the preimage
    is one the schema allows.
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
    """The canonical JCS bytes of `op_spec`'s `ops1` preimage.

    This is the byte string `analysis_mcp.frames.trace.ExecutionRecord.content`
    carries, so a replayer holding only the trace can recompute `op_spec_hash`
    via `recompute_op_spec_hash` without reconstructing an `OpSpec`.
    """
    return canonicalize(build_op_spec_preimage(op_spec))


def mint_op_spec_hash(canonical_bytes: bytes) -> str:
    """`ops_` plus the first 32 lowercase hex characters of SHA-256 of `canonical_bytes`."""
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    return f"{OP_SPEC_HASH_PREFIX}{digest[:_DIGEST_HEX_LENGTH]}"


def op_spec_hash_for(op_spec: OpSpecVariant) -> str:
    """Run the full pipeline from an `OpSpec` to its minted `op_spec_hash`."""
    return mint_op_spec_hash(canonicalize_op_spec(op_spec))


def recompute_op_spec_hash(canonical_bytes: bytes) -> str:
    """Recompute `op_spec_hash` from already-canonicalised bytes, as an integrity check.

    Hashes `canonical_bytes` exactly as given, with no re-parse or
    reconstruction of an `OpSpec`, so a trace's stored
    `execution_record.content` is what a replayer checks against. This is the
    discipline `dfo_frame_grammar.content_version.recompute_content_version`
    applies to a stored frame's canonical bytes.
    """
    return mint_op_spec_hash(canonical_bytes)


def mint_toolkit_content_version(
    *,
    op_spec_hash: str,
    input_content_versions: Iterable[str],
    execution_identity: ExecutionIdentity,
) -> str:
    """Mint a toolkit result's `content_version`: `ocv_` plus 32 hex chars of
    SHA-256 over the canonical `opcv1` preimage built from exactly these
    three named arguments.

    `input_content_versions` names every input frame's `cv_` content version
    (one for a single-frame verb, more for `join`/`compare`). It is sorted and
    deduplicated as `group_by` and `predicates` are: JCS does not sort arrays,
    and inputs listed in a different order must mint the same token.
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
