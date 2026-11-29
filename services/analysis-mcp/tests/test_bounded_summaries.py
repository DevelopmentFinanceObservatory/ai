"""Every verb's digest, `digest_cells` and `verb_result()` over summaries whose lists
pass `LIST_CAP`.

`fixtures/bounded_summaries.json` holds full summaries, each a `VerbCall.summary`
dfo-apis' engine computed (`runner_record/bounded_summaries.py` names the cases and
records them). `fixtures/bounded_summary_goldens.json` holds what each renders to.
Run with `BOUNDED_GOLDENS_UPDATE=1` to write the goldens again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.digest import digest_cells, render_summary_digest
from analysis_mcp.summary import VerbSummary

_FIXTURES = Path(__file__).resolve().parent / "fixtures"
SUMMARIES_PATH = _FIXTURES / "bounded_summaries.json"
GOLDENS_PATH = _FIXTURES / "bounded_summary_goldens.json"

_SUMMARIES: dict[str, Any] = {
    name: summary
    for name, summary in json.loads(SUMMARIES_PATH.read_text()).items()
    if name != "recorded_with"
}


def _rendered(summary: dict[str, Any]) -> dict[str, Any]:
    parsed = VerbSummary.parse(summary)
    text, cells = digest_cells(parsed)
    assert render_summary_digest(parsed) == text
    return {
        "digest": text,
        "cells": [list(cell) for cell in cells],
        "verb_result": parsed.verb_result().model_dump(mode="json"),
    }


def test_goldens_cover_every_case() -> None:
    if os.environ.get("BOUNDED_GOLDENS_UPDATE") == "1":
        goldens = {name: _rendered(summary) for name, summary in _SUMMARIES.items()}
        GOLDENS_PATH.write_text(json.dumps(goldens, indent=2, sort_keys=True) + "\n")
    assert set(json.loads(GOLDENS_PATH.read_text())) == set(_SUMMARIES)


@pytest.mark.parametrize("name", sorted(_SUMMARIES))
def test_full_summary_renders_its_golden(name: str) -> None:
    assert _rendered(_SUMMARIES[name]) == json.loads(GOLDENS_PATH.read_text())[name]
