"""`result.VerbResult` and the version map."""

from __future__ import annotations

from analysis_mcp.opspec.types import Verb
from analysis_mcp.summary.result import IMPLEMENTATION_VERSIONS


def test_every_registered_verb_has_an_implementation_version() -> None:
    assert set(IMPLEMENTATION_VERSIONS) == set(Verb)
