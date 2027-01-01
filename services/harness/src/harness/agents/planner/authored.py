from __future__ import annotations

from typing import cast

from harness.plan.model.requirements import HistorySplit, origin_of
from harness.plan.model.text import authored_text
from harness.plan.terms.records import AmbiguousEntityReading


def authored_answer(answer: dict[str, object], split: HistorySplit) -> dict[str, object]:
    """`answer` naming each requirement by the id the model wrote, under the plan's `split`.

    The split of whole-history reads adds copies the model did not write and cannot patch or pin, so
    every field and the prose of `reason` and `repair` name the copy's origin. What is offered or
    withheld for a copy is offered or withheld for its origin, whose pin the copy takes. Entries
    that name the same origin once mapped are joined, the origin's first.
    """
    if not split.names():
        return answer

    def prose(entry: dict[str, object]) -> dict[str, object]:
        return entry | {
            field: authored_text(text, split.names(), sums=split.summing())
            for field in ("reason", "repair")
            if isinstance(text := entry.get(field), str)
        }

    def named(entries: object) -> list[dict[str, object]]:
        return [
            prose(entry | {"requirement_id": origin_of(split, str(entry["requirement_id"]))})
            for entry in cast("list[dict[str, object]]", entries)
        ]

    def own_first(entries: list[tuple[str, dict[str, object]]]) -> list[dict[str, object]]:
        copies = split.origins()
        return [entry for _, entry in sorted(entries, key=lambda pair: pair[0] in copies)]

    def joined(entries: list[dict[str, object]]) -> dict[str, object]:
        fields: dict[str, object] = {}
        for field in ("candidates", "withheld"):
            listed: list[object] = []
            for entry in entries:
                listed += [
                    item
                    for item in cast("list[object]", entry.get(field) or [])
                    if item not in listed
                ]
            if listed:
                fields[field] = listed
        if repairs := [entry["repair"] for entry in entries if entry.get("repair")]:
            fields["repair"] = repairs[0]
        return fields

    mapped = prose(answer)
    if isinstance(requirement_id := answer.get("requirement_id"), str):
        authored_id = origin_of(split, requirement_id)
        mapped["requirement_id"] = authored_id
        if "ambiguous_entities" in answer:
            mapped["ambiguous_entities"] = [
                AmbiguousEntityReading.model_validate(reading)
                .picked_under(authored_id)
                .model_dump(mode="json")
                for reading in cast("list[dict[str, object]]", answer["ambiguous_entities"])
            ]
    if "stale_pins" in answer:
        by_origin: dict[str, list[tuple[str, dict[str, object]]]] = {}
        for pin in cast("list[dict[str, object]]", answer["stale_pins"]):
            step_id = str(pin["requirement_id"])
            by_origin.setdefault(origin_of(split, step_id), []).append((step_id, prose(pin)))
        if isinstance(requirement_id, str) and (
            shared := by_origin.pop(origin_of(split, requirement_id), None)
        ):
            mapped |= joined(own_first([(requirement_id, mapped), *shared]))
        stale_pins: list[dict[str, object]] = []
        for origin, entries in by_origin.items():
            ordered = own_first(entries)
            stale_pins.append(ordered[0] | joined(ordered) | {"requirement_id": origin})
        mapped["stale_pins"] = stale_pins
    if "named_in_place_of_across" in answer:
        groups: list[dict[str, object]] = []
        for group in named(answer["named_in_place_of_across"]):
            if group not in groups:
                groups.append(group)
        mapped["named_in_place_of_across"] = groups
    return mapped
