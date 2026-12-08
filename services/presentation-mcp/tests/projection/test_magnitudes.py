"""The magnitudes `common.reading.figures` scales match the component schemas'."""

from __future__ import annotations

import json
from pathlib import Path

from common.reading.figures import _MAGNITUDE_WORD_SCALES


def test_figures_reads_every_magnitude_the_component_schemas_accept() -> None:
    """A magnitude the schemas accept and figures cannot scale would print unscaled."""
    release = json.loads(
        (Path(__file__).parents[1] / "fixtures" / "release.json").read_text(encoding="utf-8")
    )
    accepted = {
        magnitude
        for schema in release["component_schemas"].values()
        for magnitude in (
            schema.get("$defs", {})
            .get("structured_unit", {})
            .get("properties", {})
            .get("magnitude", {})
            .get("enum", ())
        )
    }
    assert accepted, "release.json names no structured_unit magnitudes"
    assert accepted <= set(_MAGNITUDE_WORD_SCALES)
