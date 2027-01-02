"""The ranking a chart of a derived dataset follows: the one `rank` step of the plan behind its
frame.

Later steps can rename or drop the ranked column, and can change the values it ranked, which the
version that has them still states.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from common.apis.client import LiveApisClient
from common.apis.frame_reference import OPS_ID, certified_saved_frame, read_saved_frame
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import record_lookup_client
from common.materialisation.stores.holder import get_store
from common.materialisation.trace import MaterialisationTrace
from data_mcp.upstream.holder import get_client as data_client
from dfo_analysis_engine.definition.as_input import read_as_input
from dfo_analysis_engine.definition.lines import (
    Lines,
    by_items,
    compare_pairs,
    pairs_of,
    tree_lines,
)

logger = logging.getLogger(__name__)

type Direction = Literal["ascending", "descending"]


@dataclass(frozen=True, kw_only=True)
class PlanRanking:
    """The one ranking behind a derived dataset. `ranked_frame` is the version with the values it
    ranked, under `ranked_column`. It is None where the dataset has them itself, and where no
    version does.
    """

    column: str
    direction: Direction
    ranked_column: str
    ranked_frame: FrameRef | None = None


@dataclass(frozen=True, kw_only=True)
class _Rank:
    """`ranked_column` is None for a step that ranks anything but the members of one column in one
    order, and `column` is where they are now, None once a step drops it. `kept` says the values
    are still those ranked.
    """

    step: tuple[str, str]
    direction: Direction
    ranked_column: str | None
    column: str | None
    kept: bool = True
    ranked_frame: FrameRef | None = None


async def plan_ranking(frame: FrameRef) -> PlanRanking | None:
    """The ranking the dataset of `frame` follows, None unless exactly one `rank` step places the
    members of one column the dataset still has in one order.

    A stored frame whose trace names no derivation costs no call. Raises `ApisCallError` when
    dfo-apis did not serve a dataset or version it reads.
    """
    dataset = await _dataset_of(frame)
    client = record_lookup_client()
    if dataset is None or client is None:
        return None
    held = await _held_derivation(dataset)
    if held is not None and not held:
        return None
    try:
        _, ranks = await _dataset_ranks(client, dataset, built=(held or {}).get("inputs"))
    except (KeyError, ValueError):
        # A step or an input stated in a form this reader does not know.
        logger.exception("could not read a ranking from the definition of %s", dataset.spec_id)
        return None
    return _one_ranking(ranks)


def _one_ranking(ranks: Iterable[_Rank]) -> PlanRanking | None:
    ranks = list(ranks)
    followed = [rank for rank in ranks if rank.column is not None]
    if len({rank.step for rank in ranks}) != 1 or len({rank.column for rank in followed}) != 1:
        return None
    first = followed[0]
    assert first.column is not None and first.ranked_column is not None  # filtered above
    kept = all(rank.kept for rank in followed)
    return PlanRanking(
        column=first.column,
        direction=first.direction,
        ranked_column=first.ranked_column,
        ranked_frame=None if kept else first.ranked_frame,
    )


async def _dataset_of(frame: FrameRef) -> FrameRef | None:
    if not OPS_ID.fullmatch(frame.spec_id):
        return frame
    client = data_client()
    held = certified_saved_frame(frame.spec_id, frame.content_version)
    return held or await read_saved_frame(client, frame)


async def _held_derivation(frame: FrameRef) -> Mapping[str, Any] | None:
    """How the version `frame` was made: empty for no derivation, None where the store does not say."""
    try:
        trace = await get_store().get_trace(frame)
    except Exception:
        # Broad on purpose: the store's failures belong to its backend, and dfo-apis answers.
        logger.warning("frame %s unreadable", frame.spec_id, exc_info=True)
        return None
    return (trace.derivation or {}) if isinstance(trace, MaterialisationTrace) else None


async def _dataset_ranks(
    client: LiveApisClient, dataset: FrameRef, *, built: Mapping[str, Any] | None = None
) -> tuple[Lines | None, list[_Rank]]:
    """The lines of `dataset` as an input, and every rank behind it, once for each path of steps to
    it.
    """
    document = await client.read_dataset(dataset_id=dataset.spec_id)
    stated = document.get("as_input")
    lines = None if stated is None else read_as_input(stated)
    definition = document.get("definition") or {}
    steps = definition.get("steps")
    if not steps:
        return lines, []
    if stated is not None and stated["depth"] == 1 and not _ranks_any(steps):
        return lines, []
    if built is None:
        facts = await client.read_dataset_version(
            dataset_id=dataset.spec_id, content_version=dataset.content_version
        )
        built = facts.get("inputs") or {}
    sources = {
        name: _input_version(source, built.get(name))
        for name, source in definition["inputs"].items()
    }
    read = await asyncio.gather(*(_dataset_ranks(client, source) for source in sources.values()))
    inputs = dict(zip(sources, read, strict=True))
    known = {name: of for name, (of, _) in inputs.items() if of is not None}
    if len(known) < len(inputs):
        return lines, []
    ranks = _followed(
        steps,
        lines=tree_lines(steps, known),
        ranks={name: behind for name, (_, behind) in inputs.items()},
        dataset=dataset.spec_id,
    )
    # A version whose values are still those ranked is the one that has them.
    return lines, [
        replace(rank, ranked_frame=dataset) if rank.kept and rank.ranked_frame is None else rank
        for rank in ranks
    ]


def _input_version(source: Any, built: Any) -> FrameRef:
    """The version its definition fixes, else the one the derived version states it read (`built`)."""
    fixed = source if isinstance(source, Mapping) else {"dataset": source, "version": built}
    return FrameRef(spec_id=fixed["dataset"], content_version=fixed["version"])


def _ranks_any(steps: Iterable[Mapping[str, Any]]) -> bool:
    return any(step["op"] == "rank" for step in steps)


def _followed(
    steps: Iterable[Mapping[str, Any]],
    *,
    lines: Mapping[str, Lines],
    ranks: Mapping[str, list[_Rank]],
    dataset: str,
) -> list[_Rank]:
    behind = dict(ranks)
    last: list[_Rank] = []
    for step in steps:
        last = [
            replace(
                rank,
                column=None if rank.column is None else _carried(step, side, rank.column, lines),
                kept=rank.kept and step["op"] == "filter",
            )
            for side in ("input", "of")
            if side in step
            for rank in behind[step[side]]
        ]
        if step["op"] == "rank":
            column = _ranked_column(step, lines[step["input"]])
            last.append(
                _Rank(
                    step=(dataset, step["as"]),
                    direction="ascending" if step["order"] == "asc" else "descending",
                    ranked_column=column,
                    column=column,
                )
            )
        behind[step["as"]] = last
    return last


def _ranked_column(step: Mapping[str, Any], source: Lines) -> str | None:
    """None when the step ranks each period or group apart."""
    if step.get("per_period") or step.get("partition_by"):
        return None
    told_apart = source.keys - source.one_member
    return next(iter(told_apart)) if len(told_apart) == 1 else None


def _carried(
    step: Mapping[str, Any], side: str, column: str, lines: Mapping[str, Lines]
) -> str | None:
    """The column of `step` with the members of `column`, None when it keeps none. A step over two
    datasets names each pair of columns as its `input` does.
    """
    match step["op"]:
        case "filter" | "growth" | "rank":
            return column
        case "aggregate":
            return column if column in by_items(step) else None
        case "share":
            # A share of a pooled total matches no column of it.
            keyed = side == "input" or step.get("match") == "keyed"
            pairs = pairs_of(step.get("by")) if keyed else {}
        case "join":
            pairs = pairs_of(step["by"])
        case "compare":
            pairs = compare_pairs(step, lines)
        case op:
            raise ValueError(f"unknown op {op!r}")
    if side == "input":
        return column if column in pairs else None
    return next((name for name, paired in pairs.items() if paired == column), None)
