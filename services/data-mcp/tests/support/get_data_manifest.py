"""Helpers the get_data/test_manifest tests share with other test modules."""

from __future__ import annotations

# `move_facts` as dfo-apis states it on a mint manifest
# (`datasets_api.manifest_models.MoveFactsModel`).
# Move facts as a mint manifest states them: every field of dfo-apis'
# `datasets_api.manifest_models.MoveFactsModel`, which forbids any other, with `checked`
# left out as apis leaves it out when true.
MOVE_FACTS = {
    "version": 2,
    "rows": 120,
    "periods": {"count": 3, "first": "2022", "last": "2024", "complete_through": "2023"},
    "units": 1,
    "stat_vars": 1,
    "facets_uniform": True,
    "additive_across_entities": True,
    "dimensionless": False,
    "ordinal": False,
    "composed_unit": False,
    "summed_read": None,
    "sum_all": None,
    "roles": [{"column": "financingProvider", "count": 40, "sum_over": None}],
    "calls": [
        {
            "verb": "rank",
            "arguments": {
                "rank_by": ["financingProvider"],
                "aggregation": "sum",
                "window_start": "2023",
                "window_end": "2023",
            },
            "code": None,
        },
        {
            "verb": "growth",
            "arguments": {
                "window_start": "2022",
                "window_end": "2023",
                "entity_by": ["financingProvider"],
                "change": "relative",
            },
            "code": None,
        },
    ],
}
