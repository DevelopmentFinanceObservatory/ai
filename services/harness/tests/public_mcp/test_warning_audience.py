"""Every warning code dfo-apis or dfo-ai can state has a row in
`common.mcp.warning_audience.WARNING_AUDIENCE`.

The source is the spec-kit registry dfo-ai pins: each entry classified
`warning`, and each entry with an `observations_omission_reason` mapping, of
every lifecycle. dfo-apis proves that registry equals what it serves, so a
spec-kit bump fails here until each new code is classified.
"""

from __future__ import annotations

import pytest
from common.mcp.warning_audience import WARNING_AUDIENCE, WITHHELD_CODES, shows_to_model
from dfo_spec_kit.registry import REGISTRY
from harness.pipeline.contracts import NO_DATA_WARNING, UNSUPPORTED_WARNING

_REGISTERED = sorted(
    entry.code
    for entry in REGISTRY
    if entry.classification == "warning"
    or any(mapping.channel == "observations_omission_reason" for mapping in entry.mappings)
)


def test_the_registry_source_holds_search_and_datasets_warnings() -> None:
    assert {"retrieval_score_weak", "coverage_below_scope"} <= set(_REGISTERED)


@pytest.mark.parametrize("code", sorted(WITHHELD_CODES))
def test_why_a_dataset_has_no_figures_shows_on_every_part(code: str) -> None:
    assert code in WARNING_AUDIENCE
    assert shows_to_model(code)
    assert shows_to_model(code, refused=True)


@pytest.mark.parametrize("code", _REGISTERED)
def test_every_registered_warning_has_an_audience(code: str) -> None:
    assert code in WARNING_AUDIENCE


@pytest.mark.parametrize(
    "code",
    sorted({NO_DATA_WARNING, UNSUPPORTED_WARNING}),
)
def test_every_dfo_ai_warning_has_an_audience(code: str) -> None:
    assert code in WARNING_AUDIENCE
