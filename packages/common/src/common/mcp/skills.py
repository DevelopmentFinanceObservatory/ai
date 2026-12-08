"""The order a search envelope's skills are presented in. apis' resolve envelope
carries skills once, in a map keyed by id, and each spec's `resolved.skills` lists the
ids that apply, most specific first. The harness planner's brief reads every skill in
`ordered_skill_ids` order; data-mcp's search digest lists only those the specs it shows
name, through `skill_ids_named_by`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def ordered_skill_ids(envelope: Mapping[str, Any]) -> list[str]:
    """Every id in `envelope`'s `skills` map, in presentation order.

    Ids come in first-appearance order across the specs of each part, in part order,
    so the first result's most specific skill leads. Ids the map carries that no spec
    names follow in id order. A spec's id the map lacks is skipped. A `None` or empty
    map gives an empty list.
    """
    skills = envelope.get("skills") or {}
    if not skills:
        return []
    specs = (spec for part in envelope.get("parts") or [] for spec in _part_specs(part))
    named = skill_ids_named_by(specs, skills)
    return [*named, *sorted(skills.keys() - set(named))]


def skill_ids_named_by(specs: Iterable[Mapping[str, Any]], skills: Mapping[str, Any]) -> list[str]:
    """The ids of `skills` that `specs` name, in first-appearance order, each spec's
    most specific first. An id `skills` lacks is skipped."""
    named: dict[str, None] = {}
    for spec in specs:
        for skill_id in (spec.get("resolved") or {}).get("skills") or []:
            if skill_id in skills:
                named.setdefault(skill_id, None)
    return list(named)


def _part_specs(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every spec a part carries, in the order a digest block renders them, with an
    equivalent reading (`alternate_match`) last."""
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
