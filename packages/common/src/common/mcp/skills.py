"""The order a search envelope's skills are presented in.

Each spec's `resolved.skills` lists the ids that apply, most specific first.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def ordered_skill_ids(envelope: Mapping[str, Any]) -> list[str]:
    """By first appearance across the parts' specs, then the ids no spec names, in id order."""
    skills = envelope.get("skills") or {}
    if not skills:
        return []
    specs = (spec for part in envelope.get("parts") or [] for spec in _part_specs(part))
    named = skill_ids_named_by(specs, skills)
    return [*named, *sorted(skills.keys() - set(named))]


def skill_ids_named_by(specs: Iterable[Mapping[str, Any]], skills: Mapping[str, Any]) -> list[str]:
    """In first-appearance order. An id `skills` lacks is skipped."""
    named: dict[str, None] = {}
    for spec in specs:
        for skill_id in (spec.get("resolved") or {}).get("skills") or []:
            if skill_id in skills:
                named.setdefault(skill_id, None)
    return list(named)


def _part_specs(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """In the order a digest block renders them, an equivalent reading last."""
    status = part.get("status")
    if status == "definite":
        spec = part.get("spec")
        return [spec] if spec else []
    if status == "candidates":
        return list((part.get("candidates") or {}).get("specs") or [])
    if status == "no_data":
        no_data = part.get("no_data") or {}
        specs = list(no_data.get("nearest_real") or [])
        specs.extend(
            match
            for match in (no_data.get("flagged_match"), no_data.get("alternate_match"))
            if match
        )
        return specs
    return []
