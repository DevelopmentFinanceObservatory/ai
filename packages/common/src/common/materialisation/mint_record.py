"""The mint record: how a root frame was minted, kept beside the frame in the
materialisation store as an object of its own.

A root frame is one data-mcp's `get_data` registered from an apis service mint. Its
`MaterialisationTrace` names the pair the frame is held under and nothing about
the request that produced it, and that trace is written inside the frame's
insert-only object, so it can gain no field for a frame the store already holds.
The mint record is written separately, under the same pair, on every `get_data`
call that registers or finds the frame. Three other writers cover a frame no `get_data`
named: `analysis_mcp.runner_tree.record_spec_reads` records the frame a Spec root read,
from the stored recipe's root records, `rendering.record_bare_read` records the pair a
bare `spec_id` resolved to, and `presentation_mcp.client._record_moved_pair` copies a lost frame's rendering to the
pair `frame_ref_for` derives from the version dfo-apis' frame refresh moved it to.
That pair names no file digest, and `get_data` names every rendering by its file's
digest, so no mint stores a frame under it: it keys the moved record alone.

A record holds:

- `frame`: the pair the store holds the frame under. For a mint with
  `options.columns`, `options.groupby` or `options.without_party_totals` set this is
  the pair `frame_name.frame_ref_for` derives, whose
  `content_version` is a one-way hash of the apis `content_version`, the
  columns, the groupby and the cut. For any other mint it is `dataset`, and the frame
  is that version's canonical frame.
- `dataset`: the pair apis names the materialisation by, which every
  rendering of it shares.
- `options`: the mint request's `options` as the mint sent them, with an `enrichment`
  resolved to the columns apis named, so only a bare read's record holds `enrichment`.
  The record holds `groupby.by` in the order sent, as apis renders the artifact the
  record's digest names, and a record decodes with the options as written, so a
  stored recipe root keeps the normal form it was published under. `get_data` sends
  `by` sorted, and a replay sends it as recorded. The pair is named with `by` sorted
  (`frame_ref_for`), and a mint's artifact is matched to its options under the same
  normal form (`data_mcp.frame_materialisation.select_requested_artifact`), so the
  order of `by` never decides which frame a mint reads.
- `scope`: the mint request's `scope` as `get_data` sent it. `dataset.spec_id`
  is the identity apis served after applying it, and each scope member
  replaces a whole member of the identity, so sending the same scope with
  `dataset.spec_id` leaves that identity as it is.
- `stat_var_count`: how many distinct StatVars the frame's rows hold, read off
  the frame (`data_mcp.frame_materialisation.observed_shape`). `None` on a record
  written before the count was kept, on one a bare read wrote
  (`rendering.record_bare_read`), which saw no frame, and on one a frame refresh
  moved (`presentation_mcp.client._record_moved_pair`), which saw none of the
  new version. A record without the
  count stands for good once written. A bare read's is safe, since it holds no
  `groupby`, and a moved frame's since its pair names its rendering.
- `enrichment_stamp`: the `enrichment_stamp` of the artifact the frame was read from
  (`data_mcp.manifest.ArtifactEntry.enrichment_stamp`) when `options.columns` asks for
  a `{role}_party_kind` column, else `None`. It is also `None` on a record written
  before apis sent one and on a frame read from an artifact without one.
  `frame_ref_for` takes it back to reproduce `frame`.
- `artifact_digest`: the digest of the file the frame was read from
  (`data_mcp.manifest.ArtifactEntry.artifact_digest`) when `frame` names a rendering, else
  `None`. It is also `None` on a record written before `frame_ref_for` named frames by it,
  and on one a bare read, a Spec read or a frame refresh wrote, which saw no file.
  `frame_ref_for` takes it back to reproduce `frame`.
- `rendering_shared`: on a recipe root copied from a store mint record, the decision
  dfo-apis' recipe migration wrote on it: true when the root's pair a summed and an
  unsummed read may share (below), false otherwise. `None`, and left out of the
  record, on a root the migration has not judged and on every record a mint writes,
  so a judged root keeps its decision when read and written again.

`encode_mint_record` is the RFC 8785 form of the record, so two writers
recording the same request write the same bytes. `frame`, `dataset`,
`options.columns` and `stat_var_count` are functions of the pair the record is
stored under, the count because a pair names one frame's bytes. Two
requests can still reach one pair with different records: a scope sent with a
base definition and no scope sent with the definition that scope produced.
Either record mints the frame the pair names, and the store keeps the first.

A record written before `frame_ref_for` named a groupby may share its pair with
another: a `groupby` sum and no `groupby` over a dataset one StatVar contributes
to were both held under the version's own pair. While one StatVar contributes, the
summed and the unsummed frame are the same bytes, and the record says only which
request reached the store first. Once a second StatVar contributes the two differ,
and a later mint of such a root cannot tell which one its frame was. A recipe root
copied from such a record carries `rendering_shared` true, which dfo-apis' recipe
migration (`normalise-recipes`) writes from the recorded dataset version and the
pair. A recipe holding such a root never replays: `harness.recipe_replay` refuses it
`root_rendering_ambiguous` before any mint, and its card keeps its last frame. A
replay could only send the recorded options, which do not say which rendering the
frame was, and the runner would store its roots without the mark. A root dfo-apis'
analysis runner recorded states its rendering in `options` and is never judged. A copy the migration has not judged
(`awaits_recipe_migration`) may also hold a request apis' mint refuses or reads
without party kinds: the `kind` column token, which the mint's columns do not name,
or a flow request without the party kind, class and whole columns. The migration
rewrites both to the request `get_data` sends.

`holder.dataset_pair` maps a frame's pair to the dataset pair its record names, the
pair apis holds, for a caller that sends a frame to apis. `rendering.frame_rendering`
answers what a record says about the frame's rows, for a caller that recovers it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Literal

import rfc8785
from pydantic import BaseModel, ConfigDict, Field, field_validator

from common.materialisation.frame_ref import FrameRef

MINT_RECORD_SCHEMA_VERSION = 1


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
        """Refuse a `groupby` whose `by` is no list of axis names. The options are kept as
        written."""
        if (groupby := options.get("groupby")) is not None:
            groupby_axes(groupby)
        return options


def groupby_axes(groupby: object) -> list[str]:
    """The `by` axes of the `options.groupby` `groupby`, in the order it holds them.

    Raises:
        ValueError: When `groupby` is no mapping or its `by` is no list of strings.
    """
    by = groupby.get("by") if isinstance(groupby, Mapping) else None
    if isinstance(by, list):
        axes = [axis for axis in by if isinstance(axis, str)]
        if len(axes) == len(by):
            return axes
    raise ValueError(f"a groupby's `by` must be a list of axis names, not {by!r}")


def normal_groupby(groupby: Mapping[str, Any]) -> dict[str, Any]:
    """`groupby` with its `by` sorted, the form apis records and names a pair by.

    Raises:
        ValueError: When `by` is no list of strings (`groupby_axes`).
    """
    return {**groupby, "by": sorted(groupby_axes(groupby))}


class _LenientMintRecord(MintRecord):
    """The decode shape of a stored record: a member a later deployment added is
    dropped, as `trace_codec` does for a stored trace."""

    model_config = ConfigDict(extra="ignore", frozen=True)


def encode_mint_record(record: MintRecord) -> bytes:
    """The bytes a store writes for `record`: its RFC 8785 form."""
    return rfc8785.dumps(record.model_dump(mode="json"))


# The members of a recipe root dfo-apis' analysis runner records
# (`analysis_roots._root`, pinned as `maintenance._RUNNER_ROOT_KEYS`).
_RUNNER_ROOT_KEYS = frozenset(
    {"schema_version", "frame", "dataset", "options", "scope", "enrichment_stamp"}
)


def awaits_recipe_migration(root: Mapping[str, Any]) -> bool:
    """Whether the recipe root `root`, as stored, is one dfo-apis' recipe migration has
    not made replayable. A root holds one of two shapes. A copy of a store mint record
    carries `stat_var_count`, which every dump of a `MintRecord` holds, and is
    migrated once it carries `rendering_shared`, which the migration writes on every
    copy it judges. A record the analysis runner wrote holds only `_RUNNER_ROOT_KEYS`
    and is never judged. A root of neither shape, such as a copy dumped without its
    count, has not been migrated either. See the module docstring."""
    if "stat_var_count" in root:
        return "rendering_shared" not in root
    return not set(root) <= _RUNNER_ROOT_KEYS


def read_mint_record(value: object) -> MintRecord:
    """The record `value` holds, with any member a later deployment added dropped.

    Raises:
        pydantic.ValidationError: When `value` does not fit the record's shape.
    """
    return MintRecord(**_LenientMintRecord.model_validate(value).model_dump())


def decode_mint_record(data: bytes) -> MintRecord:
    """The record `encode_mint_record` wrote as `data`.

    Raises:
        ValueError: When `data` is not JSON or does not fit the record's shape
            (`pydantic.ValidationError` is a `ValueError`).
    """
    return read_mint_record(json.loads(data))
