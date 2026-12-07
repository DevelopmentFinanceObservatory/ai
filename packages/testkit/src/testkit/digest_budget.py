"""The parts of the digest-budget gate both MCP suites run.

Each suite measures its own corpus and keeps its own ceilings. What they share is
the committed baseline, `{"cases": [{"id": ..., ...}]}` sorted by id, its
regeneration under `DIGEST_BASELINE_UPDATE=1`, and the check that the corpus and
the baseline name the same cases.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def regenerate_baseline_if_requested(path: Path, measurements: Mapping[str, Any]) -> None:
    """Rewrite the baseline at `path` from `measurements` when
    `DIGEST_BASELINE_UPDATE=1`.

    `indent=2` plus a trailing newline matches the `pretty-format-json` pre-commit
    hook's own formatting, so the hook leaves the file alone.
    """
    if os.environ.get("DIGEST_BASELINE_UPDATE") == "1":
        payload = {"cases": sorted(measurements.values(), key=lambda case: case["id"])}
        path.write_text(json.dumps(payload, indent=2) + "\n")


def assert_ids_match(
    measurements: Mapping[str, Any], baseline_by_id: Mapping[str, Any], *, regenerate: str
) -> None:
    """Fail when the corpus and the baseline differ in the case ids they name, either way.

    `regenerate` is the command that rewrites the baseline, named in the message.
    """
    corpus_ids = set(measurements)
    baseline_ids = set(baseline_by_id)
    missing_from_baseline = sorted(corpus_ids - baseline_ids)
    missing_from_corpus = sorted(baseline_ids - corpus_ids)
    assert not missing_from_baseline, (
        f"corpus cases with no baseline row: {missing_from_baseline}. "
        f"Regenerate the baseline: {regenerate}"
    )
    assert not missing_from_corpus, (
        f"baseline rows with no corresponding corpus case: {missing_from_corpus}. "
        f"Regenerate the baseline: {regenerate}"
    )
