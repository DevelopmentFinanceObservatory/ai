"""The component handles and chart projection shared by AI clients."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

COMPONENT_PATH = "/v2/components"
COMPONENT_ID_RE = r"comp_[0-9A-HJKMNP-TV-Z]{26}"
COMPONENT_ID = re.compile(COMPONENT_ID_RE)
DATASET_ID = re.compile(r"spec_[0-9a-f]{32}")
VERSION_ID = re.compile(r"cv_[0-9a-f]{32}")
STRONG_ETAG = re.compile(r'"[\x21\x23-\x7e]*"')


def chart_projection(body: Mapping[str, Any]) -> dict[str, Any] | None:
    """The assembled presentation revision carried by a native chart."""
    payload = body.get("payload")
    chart = payload.get("chart") if isinstance(payload, dict) else None
    if not isinstance(chart, dict):
        return None
    if not all(
        isinstance(chart.get(key), dict)
        for key in ("stored_intent", "resolved_payload", "fact_summary")
    ):
        return None
    return chart
