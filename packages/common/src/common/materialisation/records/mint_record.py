"""The mint record: how a root frame was minted, stored beside the frame under the same pair.

It is a separate object because the frame's object is insert-only and can gain no field. Frames of
`/v2` dataset versions have none. `frame` is the pair the store has the frame under, and `dataset`
the pair apis names, which every rendering shares. `options.groupby.by` stays in the order sent, so
a stored recipe root keeps the normal form it was published under. A record without
`stat_var_count`, `enrichment_stamp` or `artifact_digest` saw no frame or file, or is older than the
member. `rendering_shared` is true on a recipe root whose pair a summed and an unsummed read may
share, so its `options` do not say which its frame was.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Literal

import rfc8785
from pydantic import BaseModel, ConfigDict, Field, field_validator

from common.materialisation.frame_ref import FrameRef

MINT_RECORD_SCHEMA_VERSION = 1

# A mint that sums nothing and selects no columns reads the version's canonical frame, and the
# requested rendering is never fetched. apis renders one on every mint, so this asks for the
# cheapest, a bare parquet file.
DEFAULT_MINT_OPTIONS: Mapping[str, Any] = MappingProxyType(
    {"format": "parquet", "bundle": False, "layout": "frame"}
)


class MintRecord(BaseModel):
    """How the root frame held under `frame` was minted. See the module docstring."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = MINT_RECORD_SCHEMA_VERSION
    frame: FrameRef
    dataset: FrameRef
    options: dict[str, Any]
    scope: dict[str, Any] = Field(default_factory=dict)
    stat_var_count: int | None = Field(default=None, ge=0)
    enrichment_stamp: str | None = Field(default=None, exclude_if=lambda stamp: stamp is None)
    artifact_digest: str | None = Field(default=None, exclude_if=lambda digest: digest is None)
    rendering_shared: bool | None = Field(default=None, exclude_if=lambda shared: shared is None)

    @field_validator("options")
    @classmethod
    def _groupby_has_axes(cls, options: dict[str, Any]) -> dict[str, Any]:
        """Refuses a malformed `by`, and keeps the options as written."""
        if (groupby := options.get("groupby")) is not None:
            groupby_axes(groupby)
        return options


def groupby_axes(groupby: object) -> list[str]:
    """Raises `ValueError` when `groupby` is no mapping or its `by` is no list of strings."""
    by = groupby.get("by") if isinstance(groupby, Mapping) else None
    if isinstance(by, list):
        axes = [axis for axis in by if isinstance(axis, str)]
        if len(axes) == len(by):
            return axes
    raise ValueError(f"a groupby's `by` must be a list of axis names, not {by!r}")


def normal_groupby(groupby: Mapping[str, Any]) -> dict[str, Any]:
    """`by` sorted, the form apis records and names a pair by."""
    return {**groupby, "by": sorted(groupby_axes(groupby))}


class _LenientMintRecord(MintRecord):
    """The decode shape of a stored record: a member a later deployment added is
    dropped, as `trace_codec` does for a stored trace."""

    model_config = ConfigDict(extra="ignore", frozen=True)


def encode_mint_record(record: MintRecord) -> bytes:
    """RFC 8785, so two writers recording the same request write the same bytes."""
    return rfc8785.dumps(record.model_dump(mode="json"))


def read_mint_record(value: object) -> MintRecord:
    """Drops any member a later deployment added. Raises `pydantic.ValidationError`."""
    return MintRecord(**_LenientMintRecord.model_validate(value).model_dump())


def decode_mint_record(data: bytes) -> MintRecord:
    """Raises `ValueError` when `data` is not JSON or does not fit the record's shape."""
    return read_mint_record(json.loads(data))
