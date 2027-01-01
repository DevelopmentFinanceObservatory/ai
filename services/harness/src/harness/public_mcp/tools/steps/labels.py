"""Entity bindings a `run_steps` step names by label, resolved to the frame's values.

A digest prints each place by its label alone, so a model copies "United States" where the frame has
`country/USA`. A binding that matches no value, or several, is refused here because the ops would
not name it: `filter` keeps no row, and `compare` and `share_of` refuse an empty side by its periods
alone.

A key that names no column, or a column whose read lists only part of its values, sends the value as
given, for the op to answer.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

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

_MAPPINGS: Mapping[str, tuple[str, ...]] = {
    "left_entity": ("frame_ref",),
    "right_entity": ("right_frame_ref", "frame_ref"),
    "numerator_entity": ("frame_ref",),
    "denominator_entity": ("denominator_frame_ref", "frame_ref"),
    "part": ("frame_ref",),
}

UNMATCHED = "entity_value_unmatched"


class _NotAColumn:
    """A key the frame declares no dimension for."""


_UNDECLARED = _NotAColumn()


def _undeclared(result: OpResult) -> bool:
    """dfo-apis answers an unknown `dimension` as `request_invalid` naming that parameter."""
    child = result.child
    return child is not None and child.code == "request_invalid" and child.argument == "dimension"


type _Read = tuple[str, ...] | OpResult | _NotAColumn | None
type _Key = tuple[str, str, str]

# `None` when part of the read failed.
type ReadLabels = Callable[[Sequence[tuple[str, str]], str], Awaitable[Mapping[str, str] | None]]

# A column with more values refuses with no read. `observationAbout`, the largest recorded, has
# about 1,900.
MAX_LABELLED_VALUES = 5_000
BATCHES_IN_FLIGHT = 4
# The cap on a whole label read, whose deadline grows with its rounds of batches.
MAX_LABELS_READ_S = 15.0
_CACHED_COLUMNS = 256


def _read_deadline_s(cells: int) -> float:
    rounds = math.ceil(math.ceil(cells / NODE_BATCH_DCIDS) / BATCHES_IN_FLIGHT)
    return min(LABELS_READ_DEADLINE_S * max(rounds, 1), MAX_LABELS_READ_S)


async def graph_labels(cells: Sequence[tuple[str, str]], column: str) -> Mapping[str, str] | None:
    """`None` when a batch failed twice or ran out of time, since its values would otherwise read as
    values with no label.
    """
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
    """`None` when the view lists only part of its values."""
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


# `None` stands for the client before one is set.
type _CacheKey = tuple[ReadLabels, RunnerClient | None, _Key]

# Only labels read whole are kept. A content version's values keep their labels.
_LABELS_CACHE: OrderedDict[_CacheKey, Mapping[str, str]] = OrderedDict()


def _log_failed_read(cached: _CacheKey, exc: BaseException) -> None:
    logger.warning("labels not read: column=%s", cached[2][2], exc_info=exc)


# Concurrent calls for a column join one read, which a cancelled call leaves running for the others.
_LABEL_READS: SingleFlight[_CacheKey, Mapping[str, str] | None] = SingleFlight(
    on_failure=_log_failed_read
)


async def _read_and_keep(
    read_labels: ReadLabels, cached: _CacheKey, cells: Sequence[tuple[str, str]], column: str
) -> Mapping[str, str] | None:
    read = await read_labels(cells, column)
    if read is not None:
        _LABELS_CACHE[cached] = read
        while len(_LABELS_CACHE) > _CACHED_COLUMNS:
            _LABELS_CACHE.popitem(last=False)
    return read


def _listed(column: str) -> str:
    return f'Call describe with the frame as ref and dimension "{column}" for its values.'


def _matches(given: str, values: Sequence[str], labels: Mapping[str, str]) -> list[str]:
    folded = given.casefold()
    return [value for value in values if labels.get(value, "").casefold() == folded]


class LabelResolver:
    def __init__(
        self, op: str, executor: OpExecutor, read_labels: ReadLabels = graph_labels
    ) -> None:
        self._op = op
        self._executor = executor
        self._read_labels = read_labels
        self._values: dict[_Key, _Read] = {}
        self._labels: dict[_Key, Mapping[str, str] | None] = {}

    def hold(self, frame: Mapping[str, str], column: str, values: Sequence[str]) -> None:
        """Take `values`, read already, as every value of `column` in `frame`."""
        self._values.setdefault(_key(frame, column), tuple(values))

    async def listing(self, frame: Mapping[str, str], column: str) -> tuple[str, ...] | None:
        """`None` when the read names no values, lists part of them, or refuses."""
        read = await self._read(frame, column)
        return read if isinstance(read, tuple) else None

    async def _read(self, frame: Mapping[str, str], column: str) -> _Read:
        """The values of `column`, a refusal, `_UNDECLARED` for a column the frame lacks, or `None`
        when the view does not list every value.
        """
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
        """The column `key` names, itself or its role word's first column the frame declares, with
        that column's read.
        """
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
        """`None` when they could not be read. The shutdown gate is checked before any kept label is
        served.
        """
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
        """The frame's value `given` names, or a refusal. `given` is returned unchanged when the
        column's values cannot be listed whole.
        """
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
        """`labels` is `None` when they could not be read."""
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
