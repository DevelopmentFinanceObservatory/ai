"""The words of a `/v2` warning as a model reads them.

dfo-apis words a member with no label by its id, and a stored calculation's `leave_out` can have any
text as an id. Such a `detail` repeats what the calculation's author wrote, so it is fenced.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.mcp.refusal import fenced_detail


def model_detail(warning: Mapping[str, Any]) -> str | None:
    detail = warning.get("detail")
    if not isinstance(detail, str) or not detail:
        return None
    return fenced_detail(detail) if _names_unlabelled(warning.get("params")) else detail


def _names_unlabelled(value: object) -> bool:
    """Searches at any depth for an `{id, label}` whose label is the id itself."""
    if isinstance(value, Mapping):
        if "id" in value and "label" in value and value["label"] in (None, "", value["id"]):
            return True
        return any(map(_names_unlabelled, value.values()))
    return isinstance(value, list | tuple) and any(map(_names_unlabelled, value))
