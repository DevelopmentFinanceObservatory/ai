"""Every result has every field, `null` where its status does not use it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def resolve_result(text: str, status: str, **fields: Any) -> dict[str, Any]:
    return {
        "input": text,
        "status": status,
        "entity": None,
        "matched": None,
        "reading": None,
        "projection": None,
        "member_count": None,
        "members": None,
        "candidates": None,
        "near_matches": None,
        **fields,
    }


def resolved_result(label: str, ref: str, kind: str = "country", **fields: Any) -> dict[str, Any]:
    return resolve_result(
        label,
        "resolved",
        entity={"ref": ref, "label": label, "kind": kind},
        matched={"text": label, "as": "name"},
        reading="entity",
        **fields,
    )


def members_result(
    label: str, ref: str, kind: str, members: Sequence[tuple[str, str | None]]
) -> dict[str, Any]:
    return resolved_result(
        label,
        ref,
        kind,
        projection="countries",
        member_count=len(members),
        members=[{"ref": member, "label": name} for member, name in members],
    )
