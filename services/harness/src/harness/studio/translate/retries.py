"""The failed steps of a segment that a later call can still make good."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from harness.studio.translate.details import ChartKey, listed_charts

# A failed step a later try can recover: its wire step id, label and tool.
type _FailedStep = tuple[str, str, str | None]


type _CorrectionKey = tuple[str, bool]


def _correction_key(name: str, args: Mapping[str, Any]) -> _CorrectionKey:
    """What a later completed call must share with a refused one to correct it:
    the tool, and for `get_skill` whether the call reads a file, given a `path`,
    or a skill's first page. A null `path` reads the first page, as an absent
    one does."""
    return (name, name == "get_skill" and args.get("path") is not None)


def _take_corrected[T](
    queue: dict[_CorrectionKey, list[tuple[int, T]]], key: _CorrectionKey, order: int
) -> list[T]:
    """The entries `queue` holds under `key` that a completed call, the
    `order`th made, corrects, taken out of it: those refused before it was
    made. A call made beside a refused one, in the same batch, corrects
    nothing."""
    queued = queue.pop(key, [])
    if kept := [entry for entry in queued if entry[0] >= order]:
        queue[key] = kept
    return [entry for before, entry in queued if before < order]


def _retry_key(name: str, args: Mapping[str, Any]) -> tuple[str, str]:
    """What makes a later call the same step tried again: the same tool with
    the same arguments. A plan hand-off is keyed by its tool alone, since a
    turn plans one question and the agent rewords its brief on a retry."""
    if name == "plan":
        return (name, "")
    return (name, json.dumps(args, sort_keys=True, default=str))


@dataclass
class RetryLedger:
    """The failed steps of one segment that a later call can still make good:
    each kept under the key a later call must share with it (`_retry_key`,
    `_correction_key`)."""

    # The failed steps a later try can still recover, by `_retry_key`:
    # each one's wire step id, label and tool.
    failed: dict[tuple[str, str], list[_FailedStep]] = field(default_factory=dict)
    # Failed steps whose refusal asked for a corrected call, by
    # `_correction_key`, each with the number of calls made before it: a
    # later call under the same key that completes corrects them.
    uncorrected: dict[_CorrectionKey, list[tuple[int, _FailedStep]]] = field(default_factory=dict)
    # Failed `make_charts` steps whose refused charts each asked for a
    # corrected chart, each with the number of calls made before it and
    # the `_chart_key` of those charts: a later call that completes and
    # asks for every one of them again corrects it.
    unredrawn: list[tuple[int, frozenset[ChartKey], _FailedStep]] = field(default_factory=list)
    # Quiet calls refused as ones to correct, by `_correction_key`, each
    # with the number of calls made before it and its failure sentence:
    # shown at the segment's end unless a later call under the key
    # completes.
    held: dict[_CorrectionKey, list[tuple[int, str]]] = field(default_factory=dict)

    def corrected(self, correction: _CorrectionKey, order: int) -> list[_FailedStep]:
        """The shown steps awaiting correction under `correction` that a
        completed call, the `order`th made, corrects (`_take_corrected`), and
        the held refusals it corrects dropped."""
        _take_corrected(self.held, correction, order)
        return _take_corrected(self.uncorrected, correction, order)

    def redrawn(self, args: Mapping[str, Any], order: int) -> list[_FailedStep]:
        """The failed `make_charts` steps that a completed call of it, the
        `order`th made with `args`, corrects: those refused before it was made
        whose refused charts it asks for again, every one."""
        corrected = self.redraws(listed_charts(args), order)
        self.unredrawn = [entry for entry in self.unredrawn if entry[2] not in corrected]
        return corrected

    def redraws(self, listed: frozenset[ChartKey], order: int) -> list[_FailedStep]:
        """The failed `make_charts` steps a call, the `order`th made, asking
        for the charts `listed` draws again: those refused before it was made
        whose refused charts are all among `listed`."""
        return [step for before, keys, step in self.unredrawn if before < order and keys <= listed]
