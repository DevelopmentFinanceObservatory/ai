"""Entity bindings a `run_steps` step names by label, resolved to the frame's values.

A digest prints each place and party by its label alone (`analysis_mcp.digest.shared.key_text`),
so a model copies "United States" where the frame holds `country/USA`. Before a step
runs, each entity binding whose value is not one of its frame's values in that column
is matched against those values' labels: exact, case-folded, and with the tag a digest
prints after a private party (`analysis_mcp.digest.shared.PRIVATE_TAG`) read as part of
the label only when no label holds it. One match replaces the value; two refuse
`entity_label_ambiguous`, naming both. A value that is neither one of the column's
values nor any one's label refuses `entity_value_unmatched`, naming it: `filter` keeps
no row for a `category_match` value no row holds, and `compare` and `share_of` refuse
an empty side by its periods alone, so neither names the value. The labels of every
value of the column are read, in batches of `NODE_BATCH_DCIDS` with at most
`BATCHES_IN_FLIGHT` in flight, so a label a digest printed for a frame of any size
resolves. They are read only for a column some binding names a value of that the column
does not hold, and once per frame and column in the process (`_LABELS_CACHE`), since a
content version's values keep their labels; concurrent calls for one frame and column
wait on one read (`_LABEL_READS`, a `common.service.flight.SingleFlight`, so the process
lifecycle keeps the read and its shutdown ends it). While the lifecycle's gate is shut no
read starts, none is joined and no kept label is served: the column refuses
`service_unavailable`, as a failed read does. A column of more than `MAX_LABELLED_VALUES`
values refuses `entity_value_unmatched` with no read, asking for the value as the frame
lists it. A batch that fails twice refuses `service_unavailable` for its column, to
retry after a delay, since a correct label may be among those it could not read.

A binding's key may be a role word, as `share_of_total`'s `part` is (`donor`), which
the op resolves to a column itself. A key the frame declares no dimension for
(`_undeclared`) is read as the first of its role word's columns
(`harness.public_mcp.ops.roles.ROLE_WORDS`) the frame declares, as the op picks it;
the binding keeps its key. A key that names no column either way, or a column whose
read lists part of its values (`truncated`) or names none, sends the value as given,
for the op to answer in its own words. Any other refused column read is the step's
refusal, as a macro's child refusal is.

The bindings: `compare`'s `left_entity` over `frame_ref` and `right_entity` over
`right_frame_ref` (or `frame_ref`); `share_of`'s `numerator_entity` and
`denominator_entity` the same way over `denominator_frame_ref`; `share_of_total`'s `part` over `frame_ref`; and each
`category_match` predicate's `values` over `frame_ref`. A column's values are read once
per step (`describe_frame` with `dimension`, which lists every value), and their labels
through dfo-apis' graph nodes. `chart`'s `show` resolves its values through the same
`LabelResolver` (`harness.public_mcp.tools.chart.run`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from analysis_mcp.digest.shared import PRIVATE_TAG
from analysis_mcp.runner.derived import (
    DerivedUnread,
    RunnerClient,
    read_graph_nodes,
    runner_holder,
)
from common.apis.parsers import DEFAULT_RETRY_AFTER_S
from common.mcp.echoed_text import quoted_value
from common.mcp.refusal import RetryMode
from common.reading.breakdown_labels import (
    LABELS_READ_DEADLINE_S,
    NODE_BATCH_DCIDS,
    label_cells,
)
from common.reading.role_nouns import role_nouns
from common.service.flight import FlightClosedError, SingleFlight
from common.service.lifecycle import LIFECYCLE

from harness.public_mcp.ops.answers import refused_op
from harness.public_mcp.ops.executor import OpExecutor, OpResult
from harness.public_mcp.ops.refusals import retry_sentence
from harness.public_mcp.ops.roles import ROLE_WORDS

logger = logging.getLogger(__name__)

# Each entity-mapping argument and the frame argument it binds against, first found.
_MAPPINGS: Mapping[str, tuple[str, ...]] = {
    "left_entity": ("frame_ref",),
    "right_entity": ("right_frame_ref", "frame_ref"),
    "numerator_entity": ("frame_ref",),
    "denominator_entity": ("denominator_frame_ref", "frame_ref"),
    "part": ("frame_ref",),
}

# The code of a value that is neither one of the column's values nor any one's label.
UNMATCHED = "entity_value_unmatched"


class _NotAColumn:
    """A key the frame declares no dimension for."""


_UNDECLARED = _NotAColumn()


def _undeclared(result: OpResult) -> bool:
    """Whether `describe_frame` refused its `dimension` as none the frame declares, which
    dfo-apis answers as `request_invalid` naming that parameter."""
    child = result.child
    return child is not None and child.code == "request_invalid" and child.argument == "dimension"


type _Read = tuple[str, ...] | OpResult | _NotAColumn | None
type _Key = tuple[str, str, str]

# The labels of a column's values by value, `None` when part of the read failed.
type ReadLabels = Callable[[Sequence[tuple[str, str]], str], Awaitable[Mapping[str, str] | None]]

# The most values of one column whose labels are read. The largest category column in
# the recorded replies is `observationAbout` at 1,917 places
# (`tests/fixtures/cards/chart_parity/`); providers reach 143 there and the
# CRS purpose codes number about 300. A column past this refuses with no read.
MAX_LABELLED_VALUES = 5_000
# How many node batches one label read keeps in flight at once.
BATCHES_IN_FLIGHT = 4
# The longest a label read waits for all its batches: `LABELS_READ_DEADLINE_S` per
# round of `BATCHES_IN_FLIGHT` batches, up to this. A warm batch answers in under
# 0.1 s, so `MAX_LABELLED_VALUES` values read in about 3 s.
MAX_LABELS_READ_S = 15.0
# How many columns' labels the process keeps, the least recently used dropped first.
_CACHED_COLUMNS = 256


def _read_deadline_s(cells: int) -> float:
    """How long a read of `cells` labels waits for all its batches."""
    rounds = math.ceil(math.ceil(cells / NODE_BATCH_DCIDS) / BATCHES_IN_FLIGHT)
    return min(LABELS_READ_DEADLINE_S * max(rounds, 1), MAX_LABELS_READ_S)


async def graph_labels(cells: Sequence[tuple[str, str]], column: str) -> Mapping[str, str] | None:
    """The label of each of `cells` the graph names, by value, or `None` when a batch
    of the read labelled nothing (`CellLabels.unread_batches`): it failed twice
    (`read_graph_nodes` raises `DerivedUnread`) or ran out of time, reading or queued
    for a place in flight. Its values would otherwise read the same as values with no
    label. Every cell is read, in batches with `BATCHES_IN_FLIGHT` in flight, by a
    deadline that grows with their count (`_read_deadline_s`)."""
    in_flight = asyncio.Semaphore(BATCHES_IN_FLIGHT)

    async def read_nodes(dcids: list[str]) -> Any:
        async with in_flight:
            try:
                return await read_graph_nodes(dcids)
            except DerivedUnread:
                return await read_graph_nodes(dcids)

    labels = await label_cells(
        cells,
        read_nodes=read_nodes,
        entity_columns=(column,),
        max_cells=len(cells),
        deadline_at=asyncio.get_running_loop().time() + _read_deadline_s(len(cells)),
        expected=(DerivedUnread,),
    )
    if labels.unread_batches:
        return None
    return {value: label for (_, value), label in labels.labels.items()}


def _whole_values(view: object) -> tuple[str, ...] | None:
    """The values a one-dimension view lists, `None` when it lists only part of them:
    `truncated`, or a `total_count` above the count listed."""
    if not isinstance(view, Mapping) or view.get("truncated") is True:
        return None
    values = view.get("values")
    if not isinstance(values, list):
        return None
    total = view.get("total_count")
    if isinstance(total, int) and total > len(values):
        return None
    return tuple(str(value) for value in values)


def _key(frame: Mapping[str, str], column: str) -> _Key:
    return (frame.get("spec_id", ""), frame.get("content_version", ""), column)


# A process-wide label key: the reader, the dfo-apis client the graph is read through
# (`runner_holder`, `None` before one is set) and the frame column.
type _CacheKey = tuple[ReadLabels, RunnerClient | None, _Key]

# Each column's labels read whole, for the process.
_LABELS_CACHE: OrderedDict[_CacheKey, Mapping[str, str]] = OrderedDict()


def _log_failed_read(cached: _CacheKey, exc: BaseException) -> None:
    """Log a label read that raised, once, whether or not a call still waits on it."""
    logger.warning("labels not read: column=%s", cached[2][2], exc_info=exc)


# The label read under way for each column, which a concurrent call for the column
# joins in place of reading again. A read leaves it when it ends, so a failed one is
# read again by the next call.
_LABEL_READS: SingleFlight[_CacheKey, Mapping[str, str] | None] = SingleFlight(
    on_failure=_log_failed_read
)


async def _read_and_keep(
    read_labels: ReadLabels, cached: _CacheKey, cells: Sequence[tuple[str, str]], column: str
) -> Mapping[str, str] | None:
    """`read_labels` of `cells`, kept in `_LABELS_CACHE` when read whole."""
    read = await read_labels(cells, column)
    if read is not None:
        _LABELS_CACHE[cached] = read
        while len(_LABELS_CACHE) > _CACHED_COLUMNS:
            _LABELS_CACHE.popitem(last=False)
    return read


def _listed(column: str) -> str:
    """The sentence naming the call that lists `column`'s values."""
    return f'Call describe with the frame as ref and dimension "{column}" for its values.'


def _matches(given: str, values: Sequence[str], labels: Mapping[str, str]) -> list[str]:
    """The values whose label is `given`, case-folded; else, for a `given` ending in
    `PRIVATE_TAG`, those whose label is the rest of it."""
    for wanted in (given, given.removesuffix(PRIVATE_TAG)):
        folded = wanted.casefold()
        found = [value for value in values if labels.get(value, "").casefold() == folded]
        if found:
            return found
    return []


class LabelResolver:
    """Resolves the values one call names by label, reading each column's values and
    their labels once."""

    def __init__(
        self, op: str, executor: OpExecutor, read_labels: ReadLabels = graph_labels
    ) -> None:
        self._op = op
        self._executor = executor
        self._read_labels = read_labels
        self._values: dict[_Key, _Read] = {}
        self._labels: dict[_Key, Mapping[str, str] | None] = {}

    def hold(self, frame: Mapping[str, str], column: str, values: Sequence[str]) -> None:
        """Take `values` as every value `column` of `frame` holds, read already."""
        self._values.setdefault(_key(frame, column), tuple(values))

    async def listing(self, frame: Mapping[str, str], column: str) -> tuple[str, ...] | None:
        """Every value `column` of `frame` holds, `None` when the read names none,
        lists part of them, or refuses."""
        read = await self._read(frame, column)
        return read if isinstance(read, tuple) else None

    async def _read(self, frame: Mapping[str, str], column: str) -> _Read:
        """Every value `column` of `frame` holds, the read's refusal, `_UNDECLARED` for
        a column the frame lacks, or `None` when the view names no values or lists only
        part of them."""
        key = _key(frame, column)
        if key not in self._values:
            result = await self._executor.call(
                "describe_frame", {"frame_ref": dict(frame), "dimension": column}
            )
            if result.ok:
                self._values[key] = _whole_values(result.structured_content)
            elif _undeclared(result):
                self._values[key] = _UNDECLARED
            else:
                self._values[key] = result
        return self._values[key]

    async def _column(
        self, frame: Mapping[str, str], key: str
    ) -> tuple[str, tuple[str, ...] | OpResult | None]:
        """The column `key` names, itself or its role word's first column the frame
        declares, with that column's read (`_read`); `key` and `None` when it names
        none, which the op refuses in its own words."""
        read = await self._read(frame, key)
        if not isinstance(read, _NotAColumn):
            return key, read
        for column in ROLE_WORDS.get(key.strip().lower(), ()):
            read = await self._read(frame, column)
            if not isinstance(read, _NotAColumn):
                return column, read
        return key, None

    async def _labels_of(
        self, frame: Mapping[str, str], column: str, values: Sequence[str]
    ) -> Mapping[str, str] | None:
        """The labels of `column`'s `values`, read once per call and, read whole, once
        per process (`_LABELS_CACHE`); a failed read is not kept past the call. A call
        for a frame column another call is reading joins that read (`_LABEL_READS`), so
        its own cancellation leaves the read to the others. `None`, which refuses
        `service_unavailable`, while the process lifecycle's gate is shut, checked
        before any kept label is read, or when the shutdown ended the read."""
        key = _key(frame, column)
        if key not in self._labels:
            self._labels[key] = await self._read_whole(key, column, values)
        return self._labels[key]

    async def _read_whole(
        self, key: _Key, column: str, values: Sequence[str]
    ) -> Mapping[str, str] | None:
        if not LIFECYCLE.admitting:
            logger.warning("labels not read: column=%s: the process is shutting down", column)
            return None
        cached = (self._read_labels, runner_holder.get() if runner_holder.is_set() else None, key)
        cells = [(column, value) for value in values]
        if (held := _LABELS_CACHE.get(cached)) is not None:
            _LABELS_CACHE.move_to_end(cached)
            return held
        if not (key[0] and key[1]):
            return await self._read_labels(cells, column)
        try:
            return await _LABEL_READS.join(
                cached, lambda: _read_and_keep(self._read_labels, cached, cells, column)
            )
        except FlightClosedError:
            logger.warning("labels not read: column=%s: the process is shutting down", column)
            return None

    async def value(self, frame: Mapping[str, str], column: str, given: str) -> str | OpResult:
        """The frame's value `given` names in `column`: itself when the frame holds it,
        when it is empty, or when the column's values cannot be read whole; the one value
        whose label matches it (`_matches`); the refusal naming each value two or more
        labels match, naming `given` when none does (`UNMATCHED`), or saying the labels
        could not be read; or the column read's own refusal."""
        column, values = await self._column(frame, column)
        if isinstance(values, OpResult):
            return values
        # An empty value would match every value with no label.
        if values is None or not given or given in values:
            return given
        if len(values) > MAX_LABELLED_VALUES:
            shown = quoted_value(given)
            singular, plural = role_nouns(column)
            return refused_op(
                self._op,
                code=UNMATCHED,
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=(
                    f'"{column}" holds {len(values):,} {plural}, too many to match {shown} '
                    f"by label. Pass the {singular}'s value as the frame lists it. "
                    + _listed(column)
                ),
                fix={"column": column, "value": given},
            )
        labels = await self._labels_of(frame, column, values)
        return self._matched(column, given, values, labels)

    def _matched(
        self,
        column: str,
        given: str,
        values: Sequence[str],
        labels: Mapping[str, str] | None,
    ) -> str | OpResult:
        """The one of `values` whose label is `given` (`_matches`), or the refusal of
        labels that could not be read (`None`), of no match or of two."""
        shown = quoted_value(given)
        singular, plural = role_nouns(column)
        listed = _listed(column)
        if labels is None:
            refused = refused_op(
                self._op,
                code="service_unavailable",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
                message=(
                    f"The labels of the {plural} could not be read just now, so "
                    f"{shown} could not be matched to one. "
                    + retry_sentence(RetryMode.RETRY_AFTER_DELAY, DEFAULT_RETRY_AFTER_S)
                    + f" Or pass the {singular}'s value in place of its label. {listed}"
                ),
                fix={"column": column, "value": given},
            )
            refusal = {**(refused.refusal or {}), "retry_after_s": DEFAULT_RETRY_AFTER_S}
            return dataclasses.replace(refused, refusal=refusal)
        matches = _matches(given, values, labels)
        if not matches:
            return refused_op(
                self._op,
                code=UNMATCHED,
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=(
                    f"No member matched {shown}: it is not one of the {plural} in this "
                    f"frame, nor the label of any. {listed}"
                ),
                fix={"column": column, "value": given},
            )
        if len(matches) > 1:
            return refused_op(
                self._op,
                code="entity_label_ambiguous",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=(
                    f'{shown} is the label of {len(matches)} {plural} in "{column}": '
                    f"{', '.join(matches)}. Pass the one you mean."
                ),
                fix={"column": column, "values": matches},
            )
        return matches[0]


async def resolve_labels(
    op: str,
    arguments: Mapping[str, Any],
    executor: OpExecutor,
    *,
    read_labels: ReadLabels = graph_labels,
) -> dict[str, Any] | OpResult:
    """`arguments` with each entity binding named by label replaced by the frame's
    value, or the refusal of a label that names two values."""
    resolver = LabelResolver(op, executor, read_labels)
    resolved = dict(arguments)

    def frame_of(names: Sequence[str]) -> Mapping[str, str] | None:
        found = next((arguments[name] for name in names if arguments.get(name)), None)
        return found if isinstance(found, Mapping) else None

    for argument, frames in _MAPPINGS.items():
        binding = arguments.get(argument)
        frame = frame_of(frames)
        if not isinstance(binding, Mapping) or frame is None:
            continue
        bound: dict[str, Any] = {}
        for column, given in binding.items():
            if not isinstance(given, str):
                bound[column] = given
                continue
            value = await resolver.value(frame, str(column), given)
            if isinstance(value, OpResult):
                return value
            bound[column] = value
        resolved[argument] = bound
    predicates = arguments.get("predicates")
    frame = frame_of(("frame_ref",))
    if isinstance(predicates, list) and frame is not None:
        kept: list[Any] = []
        for predicate in predicates:
            if not (
                isinstance(predicate, Mapping)
                and predicate.get("kind") == "category_match"
                and isinstance(predicate.get("column"), str)
                and isinstance(predicate.get("values"), list)
            ):
                kept.append(predicate)
                continue
            values: list[Any] = []
            for given in predicate["values"]:
                value = (
                    await resolver.value(frame, predicate["column"], given)
                    if isinstance(given, str)
                    else given
                )
                if isinstance(value, OpResult):
                    return value
                values.append(value)
            kept.append({**predicate, "values": values})
        resolved["predicates"] = kept
    return resolved
