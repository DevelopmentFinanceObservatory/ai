"""The labels of breakdown and entity cells, for text a model or a reader sees.

A cell with a dcid shows its label with the dcid after it, so a reader still has the value that a
selection or filter binds. A breakdown cell's label comes only from a `code` node of its axis, and
an entity cell's only from one of `ENTITY_KINDS`. Any other cell keeps its value.

Labels are optional: a batch that fails or runs past the deadline labels none of its cells, and
costs no other batch its labels.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx2
from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES

from common.apis.auth import ApisAuthError
from common.apis.dcid import bare_dcid, has_dot_segment, is_dcid
from common.mcp.echoed_text import MAX_LABEL_CHARS, escape_control_chars, truncate_value

logger = logging.getLogger(__name__)

BREAKDOWN_COLUMN_PREFIX = "stat_var_"

NODE_BATCH_DCIDS = 50
MAX_LABELLED_CELLS = 4 * NODE_BATCH_DCIDS

_TRUNCATED = "...(truncated)"

ENTITY_KINDS = frozenset(
    {
        "country",
        "continent",
        "subregion",
        "continental_union",
        "place_other",
        "organisation",
        "aggregate",
        "group",
    }
)

# A label only names a cell, so a slow graph costs the labels and not the answer's deadline.
NODES_READ_TIMEOUT_S = 2.5
# The extra time is for the identity token, the connection and a batch queued behind the others.
LABELS_READ_DEADLINE_S = NODES_READ_TIMEOUT_S + 0.5

# Slow graph or network faults. Any other failure is a bug and logs an error.
EXPECTED_READ_ERRORS: tuple[type[Exception], ...] = (TimeoutError, httpx2.HTTPError, ApisAuthError)

type Cell = tuple[str, str]
type ReadNodes = Callable[[list[str]], Awaitable[Sequence[Mapping[str, Any]]]]


def breakdown_axis(column: str) -> str | None:
    axis = column.removeprefix(BREAKDOWN_COLUMN_PREFIX)
    return axis if axis and axis != column else None


def entity_role_columns(columns: Iterable[str]) -> tuple[str, ...]:
    """Leaves out enrichment columns and open roles."""
    return tuple(column for column in dict.fromkeys(columns) if column in IDENTITY_KEY_AXES)


def cell_text(label: str | None, value: str) -> str:
    """Cuts a long label, and shows the value a selection binds whole."""
    shown = truncate_value(value)
    if label is None:
        return shown
    suffix = f" ({shown})"
    text = escape_control_chars(label)
    room = max(MAX_LABEL_CHARS - len(suffix), 0)
    if len(text) > room:
        text = text[:room] + _TRUNCATED
    return text + suffix


@dataclass(frozen=True)
class CellLabels:
    """`unread_batches` tells a cell that was not read from one the graph does not name."""

    labels: Mapping[Cell, str] = field(default_factory=dict)
    unread_batches: int = 0

    def label(self, column: str, value: str) -> str | None:
        return self.labels.get((column, value))

    def text(self, column: str, value: str) -> str:
        return cell_text(self.label(column, value), value)


NO_LABELS = CellLabels()


def _labellable(cell: Cell, entity_columns: Collection[str]) -> bool:
    column, value = cell
    dcid = bare_dcid(value)
    if not is_dcid(dcid) or has_dot_segment(dcid):
        return False
    return breakdown_axis(column) is not None or column in entity_columns


def code_label(node: Mapping[str, Any], *, axis: str, stated: str | None = None) -> str | None:
    """`None` for any node but a code of `axis`. `stated`, the dataset's label, wins over the
    node's.
    """
    code = node.get("code")
    label = node.get("label") if stated is None else stated
    if node.get("kind") != "code" or not isinstance(code, Mapping) or not isinstance(label, str):
        return None
    if code.get("property") != axis:
        return None
    system = code.get("code_system")
    system_label = system.get("label") if isinstance(system, Mapping) else None
    if isinstance(system_label, str):
        label = label.removesuffix(f" ({system_label})")
    return label or None


def entity_label(node: Mapping[str, Any]) -> str | None:
    """`None` for a node of no `ENTITY_KINDS`."""
    label = node.get("label")
    if node.get("kind") not in ENTITY_KINDS or not isinstance(label, str):
        return None
    return label or None


async def label_cells(
    cells: Iterable[Cell],
    *,
    read_nodes: ReadNodes,
    entity_columns: Collection[str] = (),
    max_cells: int = MAX_LABELLED_CELLS,
    deadline_at: float | None = None,
    expected: tuple[type[Exception], ...] = (),
) -> CellLabels:
    """Reads breakdown cells first, so entity cells never crowd out a code.

    `deadline_at` is an instant on the running loop's clock. `expected` adds the client's error
    types to `EXPECTED_READ_ERRORS`.
    """
    wanted = [cell for cell in dict.fromkeys(cells) if _labellable(cell, entity_columns)]
    codes = [bare_dcid(value) for column, value in wanted if breakdown_axis(column) is not None]
    entities = [bare_dcid(value) for column, value in wanted if breakdown_axis(column) is None]
    code_dcids = list(dict.fromkeys(codes))[:max_cells]
    held = set(code_dcids)
    entity_dcids = [dcid for dcid in dict.fromkeys(entities) if dcid not in held]
    entity_dcids = entity_dcids[: max_cells - len(code_dcids)]
    batches = [
        list(batch)
        for group in (code_dcids, entity_dcids)
        for batch in itertools.batched(group, NODE_BATCH_DCIDS, strict=False)
    ]
    if not batches:
        return NO_LABELS
    answers, unread = await _read_batches(
        batches,
        read_nodes=read_nodes,
        deadline_at=(
            asyncio.get_running_loop().time() + LABELS_READ_DEADLINE_S
            if deadline_at is None
            else deadline_at
        ),
        expected=(*EXPECTED_READ_ERRORS, *expected),
    )
    nodes = {
        str(node.get("ref")): node
        for answer in answers
        for node in answer
        if isinstance(node, Mapping)
    }
    labels: dict[Cell, str] = {}
    for column, value in wanted:
        node = nodes.get(bare_dcid(value))
        if node is None:
            continue
        axis = breakdown_axis(column)
        label = entity_label(node) if axis is None else code_label(node, axis=axis)
        if label is not None:
            labels[column, value] = label
    return CellLabels(labels, unread_batches=unread)


async def _read_batches(
    batches: list[list[str]],
    *,
    read_nodes: ReadNodes,
    deadline_at: float,
    expected: tuple[type[Exception], ...],
) -> tuple[list[Sequence[Mapping[str, Any]]], int]:
    timeout_s = max(deadline_at - asyncio.get_running_loop().time(), 0.0)

    async def read(batch: list[str]) -> Sequence[Mapping[str, Any]] | str:
        try:
            async with asyncio.timeout_at(deadline_at):
                return await read_nodes(batch)
        except expected as exc:
            return repr(exc)
        except Exception as exc:
            logger.error("graph node labels: a batch read failed", exc_info=exc)
            return f"unexpected {exc!r}"

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(read(batch)) for batch in batches]
    results = [task.result() for task in tasks]
    failures = [result for result in results if isinstance(result, str)]
    if failures:
        logger.warning(
            "graph node labels: %d of %d batch(es) read none within %.2fs, %d unexpected: %s",
            len(failures),
            len(batches),
            timeout_s,
            sum(failure.startswith("unexpected ") for failure in failures),
            "; ".join(dict.fromkeys(failures)),
        )
    return [result for result in results if not isinstance(result, str)], len(failures)
