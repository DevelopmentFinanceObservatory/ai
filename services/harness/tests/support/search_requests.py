"""The first search part the planner sent for each recorded eval task.

Each must match the task's `recording.json` and the request its recorded `/v2` answer in data-mcp's
`fixtures-v2` answers, so a reader finds the rows bound for those words.
"""

from __future__ import annotations

from typing import Any

RECORDED_SEARCH_PARTS: dict[str, dict[str, Any]] = {
    "aggregate-cumulative-oda-g7-africa": {
        "entities": [{"role": "from", "text": "G7"}, {"role": "to", "text": "Africa"}],
        "time": "since 1965",
        "variable": "Total aid",
    },
    "rank-dac-humanitarian-2019-and-2023": {
        "entities": [{"name": "Development Assistance Committee", "text": "DAC donors"}],
        "open_roles": ["donor"],
        "time": "2019 to 2023",
        "variable": "humanitarian aid",
    },
    "rank-dac-humanitarian-2023": {
        "entities": [{"members": True, "text": "DAC countries"}],
        "open_roles": ["donor"],
        "time": "2023",
        "variable": "humanitarian aid",
    },
    "series-france-oda-africa": {
        "entities": [{"role": "from", "text": "France"}, {"role": "to", "text": "Africa"}],
        "variable": "aid",
    },
    "rank-bottom-five-african-oda-2021": {
        "entities": [{"members": True, "role": "to", "text": "Africa"}],
        "time": "2021",
        "variable": "official development assistance",
    },
    "rank-top-ida-recipients-2022": {
        "entities": [{"role": "from", "text": "International Development Association"}],
        "open_roles": ["recipient"],
        "time": "2022",
        "variable": "gross disbursements",
    },
    "share-g7-africa-of-g7-total-aid": {
        "entities": [{"role": "from", "text": "g7"}, {"role": "to", "text": "Africa"}],
        "time": "since the earliest available year",
        "variable": "aid",
    },
}
