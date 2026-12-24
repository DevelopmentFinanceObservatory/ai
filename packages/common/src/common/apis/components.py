"""The component handles and chart projection shared by AI clients."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import httpx2

COMPONENT_PATH = "/v2/components"
COMPONENT_ID_RE = r"comp_[0-9A-HJKMNP-TV-Z]{26}"
COMPONENT_ID = re.compile(COMPONENT_ID_RE)
DATASET_ID = re.compile(r"spec_[0-9a-f]{32}")
VERSION_ID = re.compile(r"cv_[0-9a-f]{32}")
STRONG_ETAG = re.compile(r'"[\x21\x23-\x7e]*"')

# The version drawing, the one first-party drawing a 308 may send a read on to.
VERSION_DRAWING = re.compile(
    r"/internal/presentation/datasets/(?P<dataset>[^/]+)/versions/(?P<version>[^/]+)/drawing"
)


def drawing_redirect(base: httpx2.URL, location: str | None) -> str:
    """The path and query a version drawing's 308 sends a read on to: `location` resolved
    against `base`, kept to `base`'s origin and to a version drawing (`VERSION_DRAWING`).

    Raises:
        ValueError: The 308 names no Location, another origin, or a path that is no
            version drawing, said in the message, which names no host.
    """
    if not location:
        raise ValueError("The drawing answered 308 with no Location.")
    target = base.join(location)
    if (target.scheme, target.host, target.port) != (base.scheme, base.host, base.port):
        raise ValueError("The drawing answered 308 to another origin.")
    if VERSION_DRAWING.fullmatch(target.path) is None:
        raise ValueError(f"The drawing answered 308 to {target.path}, which is no such drawing.")
    return target.raw_path.decode("ascii")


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
