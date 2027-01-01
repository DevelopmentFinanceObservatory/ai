"""The failed steps of a segment that a later call can still make good."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from harness.studio.translate.details import ChartKey, listed_charts

# Wire step id, label and tool.
type FailedStep = tuple[str, str, str | None]


type CorrectionKey = tuple[str, bool]


def correction_key(name: str, args: Mapping[str, Any]) -> CorrectionKey:
    """What a later completed call must share with a refused one to correct it. A `get_skill` call
    reading a file does not correct one reading a skill's first page, which a null or absent
    `path` reads.
    """
    return (name, name == "get_skill" and args.get("path") is not None)


def _take_corrected[T](
    queue: dict[CorrectionKey, list[tuple[int, T]]], key: CorrectionKey, order: int
) -> list[T]:
    """Take out the entries refused before the `order`th call was made. A call made beside a refused
    one, in the same batch, corrects nothing.
    """
    queued = queue.pop(key, [])
    if kept := [entry for entry in queued if entry[0] >= order]:
        queue[key] = kept
    return [entry for before, entry in queued if before < order]


def retry_key(name: str, args: Mapping[str, Any]) -> tuple[str, str]:
    """The same tool with the same arguments. A plan hand-off is keyed by its tool alone, since a
    turn plans one question and the agent rewords its brief on a retry.
    """
    if name == "plan":
        return (name, "")
    return (name, json.dumps(args, sort_keys=True, default=str))


@dataclass
class RetryLedger:
    """The failed steps of one segment that a later call can still make good."""

    # By `retry_key`.
    failed: dict[tuple[str, str], list[FailedStep]] = field(default_factory=dict)
    # Refusals that asked for a corrected call, each with the number of calls made before it.
    uncorrected: dict[CorrectionKey, list[tuple[int, FailedStep]]] = field(default_factory=dict)
    # `make_charts` steps whose refused charts each asked for a correction, with the number of calls
    # made before them. Only a call asking for every one of those charts again corrects the step.
    unredrawn: list[tuple[int, frozenset[ChartKey], FailedStep]] = field(default_factory=list)
    # Quiet calls refused as ones to correct, with their failure sentences, shown at the segment's
    # end unless a later call under the key completes.
    held: dict[CorrectionKey, list[tuple[int, str]]] = field(default_factory=dict)

    def corrected(self, correction: CorrectionKey, order: int) -> list[FailedStep]:
        """The shown steps the completed `order`th call corrects. The held refusals it corrects are
        dropped.
        """
        _take_corrected(self.held, correction, order)
        return _take_corrected(self.uncorrected, correction, order)

    def redrawn(self, args: Mapping[str, Any], order: int) -> list[FailedStep]:
        """The failed `make_charts` steps the completed `order`th call corrects."""
        corrected = self.redraws(listed_charts(args), order)
        self.unredrawn = [entry for entry in self.unredrawn if entry[2] not in corrected]
        return corrected

    def redraws(self, listed: frozenset[ChartKey], order: int) -> list[FailedStep]:
        """The failed `make_charts` steps, refused before the `order`th call was made, whose refused
        charts are all among `listed`.
        """
        return [step for before, keys, step in self.unredrawn if before < order and keys <= listed]
