"""The labels of breakdown and entity cells, for text a model or a reader sees.

A breakdown column `stat_var_<axis>` (`stat_var_crsPurpose`) holds the code each row sums
within. dfo-apis writes that cell as the code's label (`civilian peace-building, conflict
prevention and resolution`) or as the code's dcid (`CRSPurposeCode15220`). Text shows a
dcid cell as its label with the dcid after it (`civilian peace-building, conflict prevention
and resolution (CRSPurposeCode15220)`), so a reader still holds the value a selection or a
filter binds, and a label cell as it is.

A caller may also name the frame's place and party role columns (`entity_columns`, such as
`financingRecipient` with `country/UKR`), which `entity_role_columns` picks out of a frame's
columns: the roles a spec identity places on the place or a flow axis
(`dfo_analysis_engine.place_type.IDENTITY_KEY_AXES`). Text shows such a cell as the node's
name with the dcid after it (`Ukraine (country/UKR)`).

`label_cells` reads the dcid cells through dfo-apis' `POST /api/graph/nodes`, in batches of
`NODE_BATCH_DCIDS`. It keeps a breakdown cell's label only from a `code` node of the cell's
own axis (`code.property`), and an entity cell's only from a place, party or group node
(`ENTITY_KINDS`). Any other cell keeps its value: a label cell, which is no dcid or no node
of those kinds, and a dcid the graph does not hold or could not be read. The graph names a
code with its system after it (`... (CRS Purpose)`). The label drops that suffix, so a dcid
cell reads as the label cell dfo-apis writes from the code index.

A label comes from the graph, so `cell_text` escapes and caps it with the cell value
(`common.mcp.echoed_text`) before any text a model reads shows it.

Each service passes its own `ReadNodes`, its client's post of one batch. At most
`MAX_LABELLED_CELLS` distinct dcids are read per call, breakdown codes before entity cells,
which bounds one answer to `MAX_LABELLED_CELLS / NODE_BATCH_DCIDS` node requests. Codes and
entity dcids go in separate batches, and `label_cells` bounds every batch by one deadline,
by default `LABELS_READ_DEADLINE_S` from the read's start. A batch that fails, answers
something invalid or runs past the deadline labels none of its own cells and costs no other
batch its labels, so text falls back to those cells' values and the answer it labels
stands. Every failed batch is counted in one warning; a failure outside
`EXPECTED_READ_ERRORS` and the caller's own also logs an error with its traceback, so a
bug shows.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx2
from dfo_analysis_engine.place_type import IDENTITY_KEY_AXES

from common.apis.auth import ApisAuthError
from common.apis.dcid import bare_dcid, has_dot_segment, is_dcid
from common.mcp.echoed_text import MAX_LABEL_CHARS, escape_control_chars, truncate_value

logger = logging.getLogger(__name__)

BREAKDOWN_COLUMN_PREFIX = "stat_var_"

# dfo-apis' own limit on one `POST /api/graph/nodes` (`caps.max_node_batch_dcids`).
NODE_BATCH_DCIDS = 50
MAX_LABELLED_CELLS = 4 * NODE_BATCH_DCIDS

NODES_PATH = "/api/graph/nodes"

# What follows a label cut to fit its cell (`cell_text`).
_TRUNCATED = "...(truncated)"

# The node kinds of `POST /api/graph/nodes` whose label names an entity cell: the place
# kinds, the party kinds and membership groups.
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

# How long one nodes read may take. A label only names a cell, so a slow graph costs the
# labels and leaves the answer's own deadline to the answer.
NODES_READ_TIMEOUT_S = 2.5
# How long `label_cells` waits for all its batches: one read's `NODES_READ_TIMEOUT_S`, which
# bounds only the wait for the response, and 0.5 s for what comes before it, the identity
# token, the connection and a batch queued behind the others. A cached token and a warm
# connection take well under 0.1 s; the margin covers a cold token fetch without letting a
# stuck read hold the answer much past the read's own bound.
LABELS_READ_DEADLINE_S = NODES_READ_TIMEOUT_S + 0.5

# The read failures a slow graph or a network fault gives, counted in one warning. A service
# adds its own client's error types (`label_cells(expected=...)`); any other failure is a bug
# and also logs an error with its traceback.
EXPECTED_READ_ERRORS: tuple[type[Exception], ...] = (TimeoutError, httpx2.HTTPError, ApisAuthError)

type Cell = tuple[str, str]
# Reads one batch of at most `NODE_BATCH_DCIDS` bare dcids, answering the node entries the
# route returned, or none when the read failed.
type ReadNodes = Callable[[list[str]], Awaitable[Sequence[Mapping[str, Any]]]]


def breakdown_axis(column: str) -> str | None:
    """The axis a breakdown column names (`crsPurpose` for `stat_var_crsPurpose`), or None
    for any other column."""
    axis = column.removeprefix(BREAKDOWN_COLUMN_PREFIX)
    return axis if axis and axis != column else None


def entity_role_columns(columns: Iterable[str]) -> tuple[str, ...]:
    """Those of a frame's `columns` that are place or party roles, whose cells hold entity
    dcids: the roles a spec identity places on the place or a flow axis
    (`IDENTITY_KEY_AXES`). An enrichment column (`financingProvider_party_class`) or an
    open role holding codes or numbers is none of them."""
    return tuple(column for column in dict.fromkeys(columns) if column in IDENTITY_KEY_AXES)


def cell_text(label: str | None, value: str) -> str:
    """The text of a cell holding `value`: its `label` with the value after it, else the
    value, each escaped and capped (`common.mcp.echoed_text`). A label and its value share the
    `MAX_LABEL_CHARS` cap, the value first, so a long label is cut and the value a selection
    binds is shown whole."""
    shown = truncate_value(value)
    if label is None:
        return shown
    suffix = f" ({shown})"
    text = escape_control_chars(label)
    room = max(MAX_LABEL_CHARS - len(suffix), 0)
    if len(text) > room:
        text = text[:room] + _TRUNCATED
    return text + suffix


def widest_cell_text(value: str) -> int:
    """The most characters `cell_text` writes for `value` under any label: a label cut to
    the room its value leaves, `...(truncated)`, then the value in brackets."""
    return max(MAX_LABEL_CHARS, len(truncate_value(value)) + len(" ()")) + len(_TRUNCATED)


@dataclass(frozen=True)
class CellLabels:
    """The label of each breakdown cell read as a code of its axis, and of each entity
    cell read as a named entity, by `(column, value)`."""

    labels: Mapping[Cell, str] = field(default_factory=dict)

    def label(self, column: str, value: str) -> str | None:
        """The label read for a cell, or None for a cell with none."""
        return self.labels.get((column, value))

    def text(self, column: str, value: str) -> str:
        """The text a cell shows (`cell_text`): its label with its value after it where
        one was read (`basic education (CRSPurposeCode11220)`), else its value."""
        return cell_text(self.label(column, value), value)


NO_LABELS = CellLabels()


def _labellable(cell: Cell, entity_columns: Collection[str]) -> bool:
    column, value = cell
    dcid = bare_dcid(value)
    if not is_dcid(dcid) or has_dot_segment(dcid):
        return False
    return breakdown_axis(column) is not None or column in entity_columns


def code_label(node: Mapping[str, Any], *, axis: str) -> str | None:
    """The label of `node`, a `/api/graph/nodes` entry, when it is a code of `axis`, without
    the ` (<code system>)` the graph adds after it, or None for any other node."""
    code = node.get("code")
    label = node.get("label")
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
    """The label of `node`, a `/api/graph/nodes` entry, when it is a place, party or
    group (`ENTITY_KINDS`), or None for any other node."""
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
    """The labels of those of `cells` that are code dcids of their breakdown axis, or
    place, party or group dcids of one of `entity_columns`.

    Only the first `max_cells` distinct dcids are read, in concurrent batches of
    `NODE_BATCH_DCIDS`: the breakdown cells' in the order `cells` names them, then the
    entity cells', in batches of their own, so entity cells never crowd out or fail a
    code. A cell past them keeps its value.

    Every batch reads by `deadline_at`, an instant on the running loop's clock
    (`loop.time()`), by default `LABELS_READ_DEADLINE_S` from now. A batch that answered
    keeps its labels; one that failed or ran past it labels nothing. One
    warning counts the failed batches; a failure outside `EXPECTED_READ_ERRORS` and
    `expected` also logs an error with its traceback. Cancelling the call cancels and
    collects every batch read.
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
    answers = await _read_batches(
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
    return CellLabels(labels)


async def _read_batches(
    batches: list[list[str]],
    *,
    read_nodes: ReadNodes,
    deadline_at: float,
    expected: tuple[type[Exception], ...],
) -> list[Sequence[Mapping[str, Any]]]:
    """The answers of the `batches` that `read_nodes` read, each by `deadline_at` on the
    loop's clock and on its own, with one warning for those that read none."""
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
    return [result for result in results if not isinstance(result, str)]
