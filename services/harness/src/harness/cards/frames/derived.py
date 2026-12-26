"""The frames dfo-apis' analysis runner stores for the verbs, as the harness reads them.

Every analysis verb computes on the runner, which stores the frame it returns
with its recipe, so the materialisation store holds no `ops_` frame. Each
harness reader of a verb's result reads it from dfo-apis
(`analysis_mcp.runner.client`):

- `derived_recipe` is the frame's recipe as the runner stored it, from the
  frame's manifest. `harness.cards.rolling.cards` replays it, and
  `harness.studio.clients.executor.McpExecutor.publish_result` takes its replay
  key.
- `derived_file` is the frame's rows as its Parquet file, with whether its
  values are rank positions (`holds_rank_positions`) and the one ranking its plan
  holds (`plan_ranking`). `make_charts` ranks it
  and checks a select against it (`harness.cards.charts.rows`).
- `derived_ranking` is that ranking alone, from the frame's manifest, for a chart that
  reads no rows.
- `derived_warnings` is the warnings dfo-apis serves with the frame's manifest,
  which `harness.studio.clients.executor.McpExecutor` adds to a card drawn from
  the frame.

Each raises `analysis_mcp.runner.derived.DerivedUnread` for a frame dfo-apis
does not serve.
"""

from __future__ import annotations

import asyncio
import io
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import pyarrow.parquet as pq
from analysis_mcp.runner.derived import read_derived_file, read_derived_manifest
from common.materialisation.frame_ref import FrameRef
from data_mcp.frames.parse import frame_from_parquet_bytes
from dfo_frame_grammar import Frame

__all__ = [
    "DerivedFile",
    "Direction",
    "PlanRanking",
    "derived_file",
    "derived_ranking",
    "derived_recipe",
    "derived_warnings",
    "holds_rank_positions",
    "plan_ranking",
]

_RANK = "rank"


# The order by value a ranking places members in, and a chart draws them in.
type Direction = Literal["ascending", "descending"]


@dataclass(frozen=True, kw_only=True)
class PlanRanking:
    """The one ranking behind a derived frame: the frame's `column` holding the members
    it ranks, the `direction` it ranks their values in, and the frame it gave
    (`ranked_frame`), which holds one value for each member of its `ranked_column`."""

    column: str
    direction: Direction
    ranked_frame: FrameRef
    ranked_column: str


@dataclass(frozen=True, kw_only=True)
class DerivedFile:
    """A derived frame's rows as one Parquet file, with `num_rows` read from its
    footer, whether its values are rank positions, and the one ranking its plan holds,
    None for none or several, before any row is decoded."""

    data: bytes
    num_rows: int
    rank_positions: bool
    ranking: PlanRanking | None = None

    def frame(self) -> Frame:
        """The frame the file holds. The runner serves a derived frame as it serves a
        dataset version, in the frame layout whose `unit` is text, which `get_data`
        decodes the same way (`data_mcp.frames.register`), with a quotient's
        composed unit as JCS object text beside refs and converted units. Decodes the
        whole file."""
        return frame_from_parquet_bytes(self.data, composed_units=True)


async def derived_recipe(ref: FrameRef) -> dict[str, Any] | None:
    """The recipe the runner stored for `ref`, in the form apis' publish door
    stores a recipe (`common.apis.recipe`), which is its manifest's `recipe` with the
    manifest's `anchor` and `left_out`. `None` for a frame stored without a recipe.
    Its `schema_version` is the one the manifest's recipe states, and none when it
    states none: only dfo-apis marks a recipe canonical
    (`common.apis.recipe.recipe_migration`).

    A derived node of the tree is `{frame, op_spec, inputs}` and a root node
    `{frame, root}`, with `root` an index into `roots` (`common.apis.recipe`).
    """
    manifest = await read_derived_manifest(ref)
    recipe = manifest.get("recipe")
    if not isinstance(recipe, Mapping):
        return None
    left_out = manifest.get("left_out")
    return {
        **recipe,
        "anchor": manifest.get("anchor"),
        "left_out": None
        if left_out is None
        else {"series": left_out, "complete": manifest.get("left_out_complete") is not False},
    }


async def derived_warnings(ref: FrameRef) -> list[dict[str, Any]]:
    """The warnings dfo-apis serves in the manifest of the derived frame `ref`
    (`DerivedManifest.warnings`, such as `reporters_summed`), read under the serving
    release's overlap policy, each `{code, severity, message}` as served. An entry
    that is no JSON object is left out. Empty when the manifest states none.

    Raises:
        DerivedUnread: dfo-apis serves no such frame, or the read failed.
    """
    manifest = await read_derived_manifest(ref)
    entries = manifest.get("warnings")
    if not isinstance(entries, list):
        return []
    return [dict(entry) for entry in entries if isinstance(entry, Mapping)]


def holds_rank_positions(tree: Mapping[str, Any]) -> bool:
    """Whether the values of the frame `tree` computes are rank positions, which
    holds when some step is a per-period `rank` with no `limit`, whose rows carry
    each entity's position.

    A verb carries that mark from any of its inputs onward, and every verb that
    would read a position as a quantity refuses it, so a step anywhere in the tree
    marks the frame (`analysis_mcp.frames.resolution.DerivedMarker.ordinal`)."""
    if "root" in tree:
        return False
    op_spec = tree["op_spec"]
    parameters = op_spec["parameters"]
    if (
        op_spec["verb"] == _RANK
        and parameters.get("per_period") is True
        and parameters.get("limit") is None
    ):
        return True
    return any(holds_rank_positions(child) for child in tree["inputs"].values())


def plan_ranking(tree: Mapping[str, Any]) -> PlanRanking | None:
    """The ranking the frame `tree` computes follows: the one `rank` step in the tree,
    when it places the members of one column in one order and the frame still keys its
    rows by that column. None for a tree with no `rank` step or with several, for one
    that ranks each period or each partition apart or ranks combinations of columns, and
    for one whose column a later step drops."""
    ranks = list(_ranks(tree))
    if len({_pair(node["frame"]) for node, _ in ranks}) != 1:
        return None
    node, _ = ranks[0]
    parameters = node["op_spec"]["parameters"]
    if (
        len(parameters.get("rank_by") or ()) != 1
        or parameters.get("partition_by")
        or parameters.get("per_period")
    ):
        return None
    columns = {column for _, column in ranks if column is not None}
    if len(columns) != 1:
        return None
    return PlanRanking(
        column=columns.pop(),
        direction="ascending" if parameters.get("ascending") else "descending",
        ranked_frame=FrameRef(**_pair(node["frame"])._asdict()),
        ranked_column=parameters["rank_by"][0],
    )


class _Pair(NamedTuple):
    spec_id: str
    content_version: str


def _pair(frame: Mapping[str, Any]) -> _Pair:
    return _Pair(str(frame["spec_id"]), str(frame["content_version"]))


def _ranks(tree: Mapping[str, Any]) -> Iterator[tuple[Mapping[str, Any], str | None]]:
    """Each `rank` step of `tree`, once for each path to it, with the column that holds
    the first column it ranks by in the frame `tree` computes, None once a step on the
    path drops it."""
    if "root" in tree:
        return
    op_spec = tree["op_spec"]
    if op_spec["verb"] == _RANK:
        yield tree, next(iter(op_spec["parameters"].get("rank_by") or ()), None)
    for slot, child in tree["inputs"].items():
        for node, column in _ranks(child):
            yield node, None if column is None else _carried(op_spec, slot, column)


def _carried(op_spec: Mapping[str, Any], slot: str, column: str) -> str | None:
    """The column of the frame `op_spec` computes that holds the members of `column` in
    its input at `slot`, None when it keeps none. A step over two frames pairs their
    columns by name and names the pair as its `frame_ref` side does."""
    parameters = op_spec["parameters"]
    match op_spec["verb"]:
        case "aggregate" | "growth" | "rank" as verb:
            keys = {
                "aggregate": ("group_by",),
                "growth": ("entity_by",),
                "rank": ("rank_by", "partition_by"),
            }[verb]
            kept = {name for key in keys for name in parameters.get(key) or ()}
            return column if column in kept else None
        case "join" if slot != "frame_ref" and parameters.get("join_keys"):
            pairs = parameters.get("right_keys") or {name: name for name in parameters["join_keys"]}
        case "share_of" | "quotient_of" if slot != "frame_ref":
            pairs = parameters.get("denominator_by") or {}
        case "share_of" | "quotient_of":
            return column if column in (parameters.get("numerator_by") or ()) else None
        case _:
            return column
    return next((name for name, paired in pairs.items() if paired == column), None)


def _tree(manifest: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The recipe tree a derived frame's `manifest` holds, None for one with no recipe."""
    recipe = manifest.get("recipe")
    return recipe["tree"] if isinstance(recipe, Mapping) else None


async def derived_ranking(ref: FrameRef) -> PlanRanking | None:
    """The one ranking the plan behind the derived frame `ref` holds (`plan_ranking`),
    from its manifest alone.

    Raises:
        DerivedUnread: dfo-apis serves no such frame, or the read failed.
    """
    tree = _tree(await read_derived_manifest(ref))
    return None if tree is None else plan_ranking(tree)


async def derived_file(ref: FrameRef) -> DerivedFile:
    """The rows file of the derived frame `ref`, its manifest's word on whether they are
    rank positions, and the ranking its recipe holds (`plan_ranking`). The manifest and
    the file are read together.

    Raises:
        DerivedUnread: dfo-apis serves no such frame, or the read failed.
    """
    manifest, data = await asyncio.gather(read_derived_manifest(ref), read_derived_file(ref))
    tree = _tree(manifest)
    return DerivedFile(
        data=data,
        num_rows=pq.ParquetFile(io.BytesIO(data)).metadata.num_rows,
        rank_positions=tree is not None and holds_rank_positions(tree),
        ranking=None if tree is None else plan_ranking(tree),
    )
