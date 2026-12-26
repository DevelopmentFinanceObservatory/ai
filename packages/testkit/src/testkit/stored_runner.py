"""Analysis refusal codes that can occur in stored tool results."""

from dfo_spec_kit.registry import REGISTRY

STORED_RUNNER_CODES = frozenset(
    entry.code
    for entry in REGISTRY
    if any(
        mapping.endpoint == "datasets.analysis" and mapping.channel == "problem_details"
        for mapping in entry.mappings
    )
)
